# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen, explicitly scoped verification for a reviewed capability plan.

Capability retirement changes which checks apply, never the original test oracle.
The repository verifier's executor, snapshots and integrity format are reused
here for the narrower, separately reported contract.
"""

from __future__ import annotations

import copy
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import dependencies
from . import verification as legacy
from .capabilities import CHECK_META, COUNT, candidate_uses, selection_uses, unused_lines
from .check_scope import inspect_check_scope, node_source
from .records import digest
from .repair_policy import (BY_EXIT_STATUS, ORIGINAL_ISSUES, SCOPE_FAILURE, TREE_DEPENDENT, not_criterion,
                            tree_dependent_streams, unstable_checks)
from .repository import blocking, collect_snapshot, note_lines

LIMITATIONS = [
    *legacy.LIMITATIONS,
    "Capability mappings are supplied by the reviewing agent; checks do not prove that the semantic mapping is complete.",
    "Retired checks are out of scope, not passed. Mixed-capability checks require a separately frozen adaptation.",
    "Check counts count command groups, not individual unit test cases.",
]


def _read_record(path: Path) -> dict:
    return legacy.read_sealed(path, "Capability baseline")


def relocate_baseline(path: Path, old: str, new: str) -> str:
    """Re-point a copied capability baseline and its original baseline from directory ``old`` to
    ``new`` and seal both again; returns the new plan digest. Only for a private job fork (see
    job_debug.fork): every frozen result stays as captured, only the paths in it move."""
    import json
    from .records import write_json

    def moved(value):
        return json.loads(json.dumps(value).replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1]))

    def unsealed(record):
        return {key: value for key, value in record.items() if key != "integrity"}

    wrapper = moved(unsealed(_read_record(path)))
    original_file = Path(wrapper["original_baseline"]["path"])
    original = moved(unsealed(legacy.read_sealed(original_file)))
    plan_digest = digest(wrapper["plan"])
    original["capability_plan_sha256"] = plan_digest
    original = legacy.seal(original)
    write_json(original_file, original)
    wrapper.update(plan_sha256=plan_digest,
                   original_baseline={**wrapper["original_baseline"], "sha256": original["integrity"]["digest"]})
    write_json(path, legacy.seal(wrapper))
    return plan_digest


def _save_record(path: Path, payload: dict, label: str = "Capability baseline") -> dict:
    """Seal and write a new record; returns the sealed record. One too large to be read again is
    refused (verification.write_sealed), named in the error by ``label``."""
    return legacy.write_sealed(path, payload, label)


def _destination(root: Path, output: str | Path | None) -> Path:
    path = (
        Path(output)
        if output is not None
        else root / ".nanolize" / "capability-baselines" / (uuid.uuid4().hex + ".json")
    )
    path = path if path.is_absolute() else root / path
    if path.is_symlink():
        raise ValueError("Capability baseline output cannot be a symbolic link")
    path = path.resolve()
    if output is None and not path.is_relative_to(root):
        raise ValueError("Default capability baseline storage must remain inside the repository")
    if path.suffix.lower() != ".json":
        raise ValueError("Capability baseline output must have a .json extension")
    if path.exists():
        raise ValueError("Capability baseline output already exists; refusing to overwrite it")
    return path


def with_directories(manifest: dict | None, check: dict) -> dict:
    """``check``, an owner's delivery check or installation step as it is about to run, with the
    directories the job's manifest declares for its checks outside the repository
    (capabilities.CHECK_DIRECTORIES: ``assets`` to read, ``caches`` to write) where the check
    names none of that kind itself. The manifest's own checks carry them (_all_checks); the
    owner's other checks of the same job ran without, so in the sandbox a delivery check could
    not write the compile cache that the behavior checks beside it wrote, nor read weights kept
    under a temporary directory. That is so where no job's manifest is told to the checks (an
    installation checked by hand, a trial's delivery checks): there such a check names no side
    (verification._for_side) and writes an empty directory of its own in a cache directory's
    place, which is not kept. In a job's worker the manifest's directories are told to every
    check anyway (check_sandbox.declaring) and a delivery check or installation step runs in the
    candidate's block: it reads and writes the candidate's side of each cache directory, which is
    kept and which that candidate's behavior checks share, and never the original's side; the
    fields change nothing there. Outside a sandbox they change nothing either, as for every
    check."""
    declared = {field: list((manifest or {})[name]) for field, name in (("assets", "asset_directories"),
                                                                       ("caches", "cache_directories"))
                if (manifest or {}).get(name)}
    if (manifest or {}).get(dependencies.FIELD):  # and what an install left outside the repository (dependencies)
        declared[dependencies.ON_CHECK] = [dict(entry) for entry in manifest[dependencies.FIELD]]
    return {**{field: value for field, value in declared.items() if field not in check}, **check} if declared else check


def _all_checks(plan: dict) -> list[dict]:
    checks = plan["manifest"]["checks"]
    executable = []
    for check in checks:
        item = {
            key: value
            for key, value in check.items()
            if key not in CHECK_META
        }
        if check.get("test_nodes"):
            item["inputs"] = sorted(
                set(item.get("inputs", [])) | {node_source(node) for node in check["test_nodes"]}
            )
        # What the manifest declares for all its checks outside the repository (capabilities.CHECK_DIRECTORIES)
        # is part of each check as it runs, and so of what a baseline records of it: a baseline captured with
        # another list is one of other checks.
        for field, declared in (("assets", "asset_directories"), ("caches", "cache_directories")):
            if plan["manifest"].get(declared):
                item[field] = list(plan["manifest"][declared])
        # And the directories an install left outside the repository, which a check finds at their paths of
        # the tree it runs in (dependencies): part of the check for the same reason.
        if plan["manifest"].get(dependencies.FIELD):
            item[dependencies.ON_CHECK] = [dict(entry) for entry in plan["manifest"][dependencies.FIELD]]
        executable.append(item)
    return legacy._checks(executable) if executable else []


def _partition(plan: dict) -> dict[str, str]:
    """Each check's scope in the plan's own frozen classification."""
    return {check["name"]: scope for scope, checks in plan["checks"].items() for check in checks}


def _runs(scope: str) -> bool:
    """Whether a check of ``scope`` is run on the original and on a candidate: a retained check, and
    a count check of a selected leaf (capabilities.count_checks), which runs with them and is judged
    apart."""
    return scope in ("retained", COUNT)


def _without_counts(issues: list[dict], counts: set) -> list[dict]:
    """A baseline's ``issues`` without what they say of the count checks ``counts``: a count check
    the original did not pass, or did not pass the same way twice, is no issue of the baseline.
    Its tests are performance criteria, and what the original showed of them is read where they
    are judged (performance.counted: such a criterion is inconclusive). An issue that names only
    count checks is left out; any other keeps its other checks."""
    from .repair_policy import ORIGINAL_ISSUES
    kept = []
    for issue in issues:
        names = issue.get("checks")
        if issue.get("code") not in ORIGINAL_ISSUES or not isinstance(names, list) or not set(names) & counts:
            kept.append(issue)
        elif set(names) - counts:
            kept.append({**issue, "checks": [name for name in names if name not in counts]})
    return kept


def _not_run(check: dict, scope: str) -> dict:
    return {
        "name": check["name"],
        "status": "not_run",
        "exit_code": None,
        "reason": "retired_capability" if scope == "retired" else "needs_adaptation",
    }


def _test_inventory_changes(before: dict, after: dict, plan: dict, written: bool = False) -> list[dict]:
    """The scoped tests ``after`` holds that ``before`` did not, and those it lost. With ``written``
    (``after`` was taken once a candidate's checks ran), a test that was not there before is a file
    the candidate's code wrote, which verification.added_files_issue reports: only a lost test
    changed the inventory."""
    from .capabilities import _source_inventory

    def tests(snapshot):
        production = set(plan["inventory"]) | set(_source_inventory(snapshot))
        return {
            name
            for name, entry in snapshot["files"].items()
            if entry["kind"] == "test" and name not in production
        }

    original, current = tests(before), tests(after)
    added, removed = [] if written else sorted(current - original), sorted(original - current)
    if not added and not removed:
        return []
    issue = legacy._issue(
        "test_inventory_changed",
        "The scoped test inventory is frozen. Author new or adapted tests before capturing the capability baseline.",
        sorted(set(added) | set(removed)),
    )
    issue.update(added=added, removed=removed)
    return [issue]


def _validate_frozen_plan(plan: dict, baseline: dict) -> None:
    """Bind a saved plan to its original baseline and recompute it from its frozen inputs."""
    from .capabilities import replan

    snapshot = baseline["snapshot"]
    if baseline.get("code_size") != plan.get("size_measurement"):
        raise ValueError("Frozen original token measurement or policy is missing or changed")
    if plan.get("root") != snapshot["root"] or plan.get("git_head") != snapshot["git_head"]:
        raise ValueError("Capability plan does not match the original baseline repository state")
    for name, entry in plan["inventory"].items():
        original = snapshot["files"].get(name)
        if original is None or original["sha256"] != entry["sha256"]:
            raise ValueError("Capability inventory does not match the original baseline: " + name)
    # What the snapshot was incomplete for is an input of the plan like its warnings. A snapshot that
    # recorded none (an earlier version's, a bundle's) has nothing to hold the plan's own to.
    from .capabilities import frozen_findings
    findings = frozen_findings(snapshot) if "findings" in snapshot else plan.get("findings")
    if replan(plan, complete=snapshot["complete"], warnings=snapshot["warnings"], findings=findings) != plan:
        raise ValueError("Frozen capability selection is inconsistent with its original inventory")


def load_frozen_baseline(path: Path) -> tuple[dict, Path, dict]:
    """A capability baseline wrapper, its original baseline's path and that original.

    Checks the wrapper's plan digest, the independently referenced original's
    identity, integrity and plan and contract bindings, and that the plan
    recomputes from its frozen inputs. Nothing is executed.
    """
    wrapper = _read_record(path)
    if wrapper.get("schema_version") != 1 or wrapper.get("operation") != "capability_baseline":
        raise ValueError("Expected a capability baseline wrapper")
    plan, reference = wrapper.get("plan"), wrapper.get("original_baseline")
    if (not isinstance(plan, dict) or not isinstance(reference, dict) or "baseline_id" not in wrapper
            or not {"path", "baseline_id", "sha256"} <= reference.keys()):
        raise ValueError("Capability baseline has an invalid original baseline reference")
    if digest(plan) != wrapper.get("plan_sha256"):
        raise ValueError("Frozen capability plan digest does not match")
    original_file = Path(reference["path"])
    if not original_file.is_absolute():
        original_file = path.parent / original_file
    original = legacy._load_baseline(original_file) if _all_checks(plan) else _read_record(original_file)
    if (
        original["integrity"]["digest"] != reference["sha256"]
        or original["baseline_id"] != reference["baseline_id"]
        or original["baseline_id"] != wrapper["baseline_id"]
        or original.get("capability_plan_sha256") != wrapper["plan_sha256"]
        or original.get("operation_contract_digest") != wrapper.get("operation_contract_digest")
        or original["checks"] != _all_checks(plan)
    ):
        raise ValueError(
            "Original baseline reference does not match the frozen capability contract"
        )
    _validate_frozen_plan(plan, original)
    return wrapper, original_file, original


# What an interface may attach beside a plan (generated artifact locations, a notice of the plan tool, the
# scope check's report of the plan: scope_check.attach): no part of the planning contract, so no part of
# the digest a baseline binds its plan by.
PRESENTATION = frozenset({
    "html_path", "plan_path", "operation_contract_digest", "notice", "scope_check", "unmeasured_files"
})
TOKEN_INPUTS_CHANGED = "checks_modified_token_inputs"  # an issue of a baseline: its tree no longer measures as its plan says


def plan_digest(plan: dict) -> str:
    """The digest a baseline captured for ``plan`` holds as its ``plan_sha256``: of the plan without
    what an interface attached beside it (PRESENTATION). A baseline whose ``plan_sha256`` differs
    was captured for another plan."""
    return digest({key: value for key, value in plan.items() if key not in PRESENTATION})


def _policy(root: Path, check_validation: dict | None) -> dict | None:
    """The validation policy ``check_validation`` as a baseline of the tree ``root`` holds it (its
    ``validity`` records it): validated, and with the commit the tree's tests are told apart by
    where the caller named none (leaf_test_validity.upstream_base). None without a policy."""
    from .leaf_test_validity import upstream_base, validate_policy

    policy = validate_policy(check_validation)
    if policy is not None and policy["provenance_ref"] is None:
        policy["provenance_ref"] = upstream_base(root)
    return policy


def _current(root: Path, plan: dict) -> tuple[dict, str | None]:
    """``plan`` as a baseline binds it (a copy without what an interface attached beside it:
    PRESENTATION) and its operation contract's digest, once it is shown to be the plan of the tree
    ``root`` as that is now: planning again from the plan's own frozen inputs gives this plan,
    its operation contract is the current one, and its manifest's understanding is reviewed.
    ValueError says which of them does not hold. What a capture checks before it observes
    anything, and what binds a saved observation to another plan checks as well
    (rebind_capability_baseline): a stale plan gets no baseline either way."""
    from .capabilities import carry_follows_selection, plan_capabilities, require_reviewed_understanding

    if not isinstance(plan, dict):
        raise ValueError("plan must be a capability plan object")
    operation_contract = plan.get("operation_contract_digest")
    # CLI/MCP may attach generated artifact locations, and the plan tool a notice and the scope
    # check's report beside the plan (graph_contract.notice, scope_check.attach). Only these known
    # presentation fields are excluded from the semantic planning contract.
    plan = copy.deepcopy({key: value for key, value in plan.items() if key not in PRESENTATION})
    try:
        expected = plan_capabilities(
            root,
            plan["manifest"],
            retain_percent=plan["retain_percent"],
            locked=plan["locked"],
            excluded=plan["excluded"],
            mode=plan.get("mode"),
            scope_policy=plan.get("scope_policy"),
            _size_target_policy=plan.get("source_budget", {}).get("policy"),
            # A plan saved before carried files followed the selection is compared as it was saved.
            _carry_follows_selection=carry_follows_selection(plan),
            # And a plan saved before plans said how their scopes are cut is compared without that; one
            # that says it, with the rule and the limit it states.
            _says_cut=plan.get("scopes") or False,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Capability plan is missing its frozen planning inputs") from exc
    expected_contract = expected.pop("operation_contract_digest", None)
    if operation_contract is not None and operation_contract != expected_contract:
        raise ValueError("Capability plan operation contract is stale; refresh before capturing")
    if "file_imports" not in plan:
        # A plan made before plans carried the original's import table, or a later contract's plan of a job
        # started then (job_tools.contract._planned): the table says how scopes are cut and nothing of what
        # is captured here, so such a plan is compared without it and stays current. A table the plan
        # carries is compared like the rest.
        expected.pop("file_imports", None)
    if plan != expected:
        raise ValueError(
            "Capability plan is stale or its selection was modified; replan before editing"
        )
    require_reviewed_understanding(plan["manifest"])
    return plan, operation_contract


def capture_capability_baseline(
    path: str | Path,
    plan: dict,
    output: str | Path | None = None,
    allow_execution: bool = False,
    check_validation: dict | None = None,
    *, _require_readiness: bool = True, _deadline: float | None = None, _vary: bool = False,
    _elsewhere: bool | str | Path = False, _prepared: list | None = None, _built: bool = False,
) -> dict:
    """Freeze all original oracles and execute only the retained check groups.

    ``check_validation`` (see leaf_test_validity) also repeats light checks and
    knocks out each selected leaf, storing the evidence as the baseline's
    ``validity``. Test design assesses incomplete drafts with ``_require_readiness``
    off; ``_deadline`` (monotonic) bounds the knockouts. The trial of designed files asks with
    ``_vary`` that each repeated run take another hash seed (verification._repeat_stability).
    ``_elsewhere``: the candidates this baseline is compared with run in another tree than this
    one (the freeze of a job that keeps the original in a worktree of its own), so each output
    check is asked whether its output depends on the tree (verification.observe_baseline). The
    caller gives the tree a candidate will be compared in where it knows it (a job: its
    candidate's worktree), else True: the question is asked in a copy whose path is as long as
    that tree's, so that an output laid out by the path's length shows there. A capture by hand
    does not ask: its checkout is edited and verified in place.
    ``_prepared``: what the owner's preparation recipes left beside the source of this tree, as
    the baseline of a job records it (baseline_guard._prepared, or the record of the baseline whose
    tree this one was made from), for the exports of the knockouts, which are lent it
    (leaf_test_validity._lend_built). A capture that is given none lends what it always lent.
    ``_built``: a job's word that its own preparation ran in this tree (verification.observe_baseline:
    a program it built there that a check starts is recorded as the tree's own). No capture by hand says it.
    """
    from .leaf_test_validity import exempted
    from .execution_readiness import require_execution_readiness

    from .leaf_test_validity import validate_policy

    legacy._require_execution(allow_execution)
    validate_policy(check_validation)  # a policy that is refused is said first, whatever the tree
    root = Path(path).expanduser().resolve(strict=True)
    policy = _policy(root, check_validation)
    destination = _destination(root, output)
    plan, operation_contract = _current(root, plan)
    if _require_readiness:
        # Not as for a job: nothing seals or integrates what is captured here, and a job has audited its
        # plan by its verifier's rules when it was submitted and when its freeze planned it.
        require_execution_readiness(root, plan, require_behavior_checks=True, exempted=exempted(policy), policy=policy,
                                    job=False)
    return _sealed(root, destination, plan, operation_contract, policy,
                   _observe(root, plan, policy, _deadline=_deadline, _vary=_vary, _elsewhere=_elsewhere,
                            _prepared=_prepared, _built=_built))


def _beside(scope_evidence: dict, plan: dict) -> int:
    """The bytes a baseline of ``plan`` holds beside its results and what is frozen there: the scope
    evidence and the code's size (verification.keep_records_readable is given them)."""
    return legacy._record_bytes(scope_evidence) + legacy._record_bytes(plan["size_measurement"])


def _measures_as_planned(root: Path, snapshot: dict, plan: dict) -> bool:
    """Whether the tree ``root``, as ``snapshot`` holds it, measures as ``plan`` says it does (its
    ``size_measurement``, with the files the plan left out as carried)."""
    from .code_size import carried_files, measure_code_size

    return measure_code_size(root, snapshot=snapshot, carried=carried_files(plan["size_measurement"])) == plan["size_measurement"]


def _observe(root: Path, plan: dict, policy: dict | None, *, _deadline: float | None = None, _vary: bool = False,
             _elsewhere: bool | str | Path = False, _prepared: list | None = None, _built: bool = False) -> dict:
    """What a capture of ``plan`` observes of the original in ``root``, as the fields of its sealed
    record that say it: the snapshot, the checks' declarations and results, the issues, the frozen
    inputs, the scope evidence and, with a validation ``policy``, the validity evidence. Every
    check that runs and every knockout is in here, and everything a capture reads of the plan to
    decide what runs: same_observation holds two plans to exactly that (READ_WHOLE,
    READ_OF_SELECTION, SETTLED_IN_MANIFEST, SIZES_OF_CAPABILITY, SETTLED_THROUGH), and a test reads
    this function's plan to see that nothing is read beside it."""
    from .leaf_test_validity import assess

    checks = _all_checks(plan)
    partition = _partition(plan)
    scope_evidence = inspect_check_scope(root, plan)
    blocked_scope = {issue["check"] for issue in scope_evidence["issues"]}
    selected_checks = [
        check
        for check in checks
        if _runs(partition[check["name"]]) and check["name"] not in blocked_scope
    ]
    # Freeze even retired and mixed oracles before executing any selected
    # check. Their definitions are kept, but their programs are never run.
    snapshot = collect_snapshot(root)
    # Test-runner settings decide which collected tests run and how they pass,
    # so they are frozen with the static scope evidence (portable bundles keep
    # it). Only digests are stored: settings may contain local paths.
    scope_evidence["test_runner_config"] = legacy.test_runner_config(root, snapshot)
    # What the classes that the checks import bind in the original: when a check later fails because a
    # candidate's class lacks a member, this says whether the original's has it (repair_policy._named).
    from .static_imports import class_members
    bound = class_members(scope_evidence, root, plan["inventory"])
    if bound:
        scope_evidence["class_members"] = bound
    # What the original's pyproject.toml declares to require: when pip cannot resolve a requirement of a
    # candidate, this says whether the original requires the same (repair_policy._whose). Recorded also
    # where it declares nothing: a baseline without the record says nothing of it.
    from .failure_digest import declared_requirements
    scope_evidence["declared_requirements"] = declared_requirements(root)
    # pytest checks run with a case report; the frozen definitions stay as reviewed.
    runnable = {check["name"]: legacy.with_case_report(check) for check in checks}
    observed, after = legacy.observe_baseline(
        root, checks, [runnable[check["name"]] for check in selected_checks], snapshot,
        repeat_light=(policy["repetitions"], policy["light_seconds"]) if policy else None,
        # What this baseline holds beside its results and what is frozen there: the scope evidence and the
        # code's size.
        beside=lambda: _beside(scope_evidence, plan), vary=_vary,
        elsewhere=_elsewhere, uses=selection_uses(plan), built=_built)
    ran = {result["name"]: result for result in observed["results"]}
    observed["results"] = [
        ran.get(check["name"])
        or ({"name": check["name"], "status": "not_run", "exit_code": None,
             "reason": "check_scope_needs_review"}
            if check["name"] in blocked_scope else _not_run(check, partition[check["name"]]))
        for check in checks
    ]
    if policy is not None:
        observed["validity"] = assess(root, plan, list(runnable.values()), observed, snapshot, policy,
                                      _deadline=_deadline, prepared=_prepared)
    # The count checks ran with the others and their results are kept; what the original showed of
    # them is no issue of this baseline (_without_counts).
    counts = {name for name, scope in partition.items() if scope == COUNT}
    issues = observed["issues"] = _without_counts(observed["issues"], counts) if counts else observed["issues"]
    issues.extend(issue for issue in scope_evidence["issues"] if partition[issue["check"]] == "retained")
    if not _measures_as_planned(root, snapshot, plan):
        issues.append(legacy._issue("checks_modified_token_inputs",  # TOKEN_INPUTS_CHANGED, written out where it is said
            "Checks changed original source/configuration token-budget inputs while running."))
    issues.extend(_test_inventory_changes(snapshot, after, plan))
    return {"snapshot": snapshot, "checks": checks, **observed, "scope_evidence": scope_evidence}


def _sealed(root: Path, destination: Path, plan: dict, operation_contract: str | None, policy: dict | None,
            observation: dict) -> dict:
    """The two sealed records of a baseline of ``plan`` that holds ``observation`` (_observe's
    fields), and the result a capture returns for them. The record binds the plan: its digest, its
    size measurement and its operation contract are the plan's own, whatever plan the observation
    was made with (a capture's: this one; rebind_capability_baseline's: another plan of the same
    tree that observes the same), and so are the selection and the leaf coverage of the result."""
    from .leaf_coverage import leaf_coverage

    checks, issues, scope_evidence = observation["checks"], observation["issues"], observation["scope_evidence"]
    partition = _partition(plan)
    blocked_scope = {issue["check"] for issue in scope_evidence["issues"]}
    selected_checks = [check for check in checks if _runs(partition[check["name"]]) and check["name"] not in blocked_scope]
    # Everything that is read of the observation and the plan, before a file is written: an observation
    # that lacks a part (a saved record's, rebind_capability_baseline) leaves no sealed file behind.
    # Ready by its behavior checks: a count check that ran is none (it shows no capability's behavior).
    ready = "ready" if any(partition[check["name"]] == "retained" for check in selected_checks) and not issues else "unverified"
    said = {
        "selection": plan["selection"],
        "checks": observation["results"],
        "issues": issues,
        "scope_evidence": scope_evidence,
        "limitations": list(LIMITATIONS),
        **({"validity": observation["validity"], "leaf_coverage": leaf_coverage(plan, observation["validity"])}
           if policy is not None else {}),
    }
    size = plan["size_measurement"]
    # Bind the reviewed selection to the independently referenced original
    # record too. Re-signing only the wrapper cannot authorize a new selection.
    baseline_file = root / ".nanolize" / "baselines" / (uuid.uuid4().hex + ".json")
    baseline = _save_record(baseline_file, {
        **observation,  # first: no field of an observation is the record's own id, time or scope
        "schema_version": legacy.SCHEMA_VERSION,
        "baseline_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "requested_scope": ".",
        "limitations": list(LIMITATIONS),
        "code_size": size,
        "capability_plan_sha256": digest(plan),
        "operation_contract_digest": operation_contract,
    }, "Baseline")
    payload = {
        "schema_version": 1,
        "operation": "capability_baseline",
        "baseline_id": baseline["baseline_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "plan_sha256": baseline["capability_plan_sha256"],
        "operation_contract_digest": operation_contract,
        "original_baseline": {
            "path": str(baseline_file),
            "baseline_id": baseline["baseline_id"],
            "sha256": baseline["integrity"]["digest"],
        },
    }
    _save_record(destination, payload)
    return {
        "schema_version": 1,
        "operation": "capability_baseline",
        "status": "baseline_captured",
        "baseline_id": baseline["baseline_id"],
        "baseline_path": str(destination),
        "original_baseline_path": str(baseline_file),
        "verification_status": ready,
        "plan_sha256": payload["plan_sha256"],
        "operation_contract_digest": operation_contract,
        "operation_contract_compatibility": "aligned" if operation_contract else "unknown",
        **said,
    }


# What a capture's observation (_observe) reads of its plan, and how same_observation holds two plans to
# it. A test reads the plan of a whole capture (a Python leaf, a leaf of ES modules, compiled leaves) and fails for a part
# that is read and not named here, so that a new reader of the plan is given a place below before it
# can make two plans observe differently unseen.
# The parts read as they stand: these keys of the plan whole,
READ_WHOLE = ("checks", "git_head", "inventory", "knockout_places", "understanding")
# of its selection what says which capabilities and files the edition holds (the rest counts sizes),
READ_OF_SELECTION = ("kept", "removed", "retained_files", "carry_left_out")
# the manifest but for what a settle writes there (untested.apply: the files the job keeps as the
# original's, and why), and each capability's row but for the size of what an author writes of it.
SETTLED_IN_MANIFEST = ("carry", "carry_reasons", "carry_causes", "carried_capabilities")
SIZES_OF_CAPABILITY = ("own_tokens",)
# What a settle does write, the carried files and the size measurement, a capture reads only inside
# these functions, and the two plans are held to what each of them makes of it: which selected
# capabilities own a file as a knockout counts them (every knockout of every language, what is
# withheld of a build and what is slowed ask this one function; which files of a leaf no knockout
# touches follows from it), which language a leaf is of, which test files of JavaScript and
# TypeScript the retained checks name (a knockout of ES modules marks them), which files the
# selection's run uses (what a snapshot is incomplete for), the bytes a record holds beside its
# results and whether the tree measures as the plan says (the last two: _fits_alike).
SETTLED_THROUGH = ("leaf_test_validity._owners", "leaf_test_validity.leaf_languages", "leaf_test_validity.named_tests",
                   "capabilities.selection_use", "capability_verification._beside",
                   "capability_verification._measures_as_planned")


def _as_it_stands(plan: dict) -> dict:
    """The parts of ``plan`` that a capture's observation reads as they stand (READ_WHOLE,
    READ_OF_SELECTION, the manifest and the capabilities' rows without what a settle changes of
    them): two plans that differ in one of these are observed differently for all this knows."""
    return {
        **{key: plan.get(key) for key in READ_WHOLE},
        "selection": {key: plan["selection"].get(key) for key in READ_OF_SELECTION},
        "manifest": {key: value for key, value in plan["manifest"].items() if key not in SETTLED_IN_MANIFEST},
        "capabilities": [{key: value for key, value in node.items() if key not in SIZES_OF_CAPABILITY}
                         for node in plan["capabilities"]],
    }


def _uses_alike(before: dict, plan: dict) -> bool:
    """Whether the runs of the two plans' selections use the same files (capabilities.selection_use:
    what decides for which findings a snapshot is incomplete). Everything that question reads but
    the carried files is the same in the two plans (_as_it_stands), so it is asked of the files
    only one of them carries (by its manifest, or by its size measurement: both lists count there),
    as a finding of no kind: a finding about a test or a dependency file is used by every selection
    that does not carry the file, so no kind tells two plans apart that this one does not."""
    from .capabilities import carried_paths, selection_use

    first, second = selection_use(before), selection_use(plan)
    changed = set(carried_paths(before, measured=True)) ^ set(carried_paths(plan, measured=True))
    return all((first({"path": name}) is None) == (second({"path": name}) is None) for name in sorted(changed))


def _fits_alike(before: dict, plan: dict, earlier: dict) -> bool:
    """Whether what _observe itself makes of a plan's size measurement comes out for ``plan`` as the
    record ``earlier`` holds it. The tree measured as its plan said when ``earlier`` was captured (no
    issue TOKEN_INPUTS_CHANGED; for ``plan`` _current measures the same before anything is
    sealed). And the record kept every report's cases, and a capture of ``plan`` would: none gave
    its cases up for the record's size (RECORDS_TOO_LARGE), and where a report is large enough to
    give them up at all (verification's ALWAYS_KEPT bounds), the size measurement of ``plan``
    takes no more room in a record than that of ``before`` did, so what fitted beside the one fits
    beside the other. A settle makes the measurement smaller (a kept file's entry loses its lines
    and tokens); a plan whose measurement grew beside a large report is captured."""
    results = earlier["results"]
    if any(issue.get("code") == TOKEN_INPUTS_CHANGED for issue in earlier["issues"]) or any(
            result.get("case_evidence_reason") == legacy.RECORDS_TOO_LARGE for result in results):
        return False

    return (not any(legacy.beyond_always_kept(result) for result in results)
            or legacy._record_bytes(plan["size_measurement"]) <= legacy._record_bytes(before["size_measurement"]))


# How a capture's record says that a check or a knockout pair ended, in two tables.
# FOUND_AGAIN: the ends that a capture of the same plan, made right after on the same tree, in the same
# environment and place, finds again as far as anybody can tell: they say what the check, the leaf or the
# plan is. NOT_FOUND_AGAIN: the ends that the capture's time or its place made, which a capture made
# again tries again, and the ends of which the record does not say which of the two they are.
# A record is bound to another plan only where every result and every pair of it ends in the first table
# (_observed_whole). An end that stands in neither table is not bound either, so a word that a later
# change writes costs its job one capture until somebody places it; and a test reads the words that the
# modules of a capture can write (verification, leaf_test_validity, extension_knockout, check_executor,
# the compiled toolkit) and fails for one that stands in neither. Before, the rule was the other way
# round, a list of five ends that are not bound, and a capture writes more of that kind than the five.
FOUND_AGAIN = {
    # A run of a check on the original, its first and each repeated one, by its status: the check passed
    # or failed by its own exit (a run that a stopping signal ended reads as failed and is none of these:
    # _observed_whole), it printed more than a check may, or it broke a rule of its runtime.
    "status": frozenset({"passed", "failed", "output_limit_exceeded", "runtime_violation"}),
    # Why a check was not run: what the plan says of it, or its owner. (A check that got no GPU is
    # found again only where the scheduler refused its request, _observed_whole.)
    "not_run": frozenset({"retired_capability", "needs_adaptation", "check_scope_needs_review",
                          "original_repository_reference", "excluded_cannot_run_here"}),
    # A knockout pair by its outcome,
    "outcome": frozenset({"killed", "survived", "unconfirmed_kill", "not_assessable", "not_assessed", "error"}),
    # and by its reason, where it has one: what the leaf has to knock out, what the check is (heavy, not
    # passing on the original or in a pristine export, outside the scope), what the knocked tree is (it
    # does not import, it does not build, the build compiles none of the leaf's files, no toolchain is
    # where the matrix runs), what an export of the commit is (a link that leads out of it, a file that
    # is not what the snapshot recorded, an input of the check that it does not hold), and a kill that
    # the confirming run did not show. (heavy_check is a time against the machine, the check's weight
    # over the policy's light limit, and has to be here: it is the one pair without a verdict that an
    # ordinary baseline holds. The weight is the check's run alone where its first run was slow beside
    # others, which is as steady as it can be made; a check close to the limit may still weigh under
    # it in a quieter capture, and a bound record keeps "heavy" for it.) A run in an export that
    # ended otherwise than passed or failed has its status for a reason: the statuses above.
    "reason": frozenset({"kill_not_reproduced", "knockout_breaks_import", "no_function_bodies",
                         "no_exclusive_python_source", "no_exclusive_source", "no_own_compile_unit",
                         "check_not_built_by_verifier", "heavy_check", "baseline_not_passed", "outside_knockout_scope",
                         "no_git_commit", "original_repository_reference", "export_control_not_passed",
                         "project_import_fails_without_built_product", "checks_modified_inputs", "knockout_not_applied",
                         "knockout_units_unavailable", "knockout_units_missing", "knocked_build_failed",
                         "knocked_build_unavailable", "symlink_escapes_export", "frozen_tree_mismatch",
                         "symlinked_source", "frozen_inputs_unavailable"}),
    # Why a module of a built extension was not knocked out under a pair: what the module or the check is.
    "extension": frozenset({"several_built_binaries", "no_import_name", "python_source_beside", "no_python_check",
                            "import_failed", "not_an_extension_module", "loaded_from_another_file", "no_function",
                            "no_python_command", "heavy_check", "control_not_passed"}),
}
NOT_FOUND_AGAIN = {
    # The run ran out of the check's time, or was ended for a limit of the step (its seconds, or what its
    # processes held, which is measured against the machine); the runtime's report could not be read; the
    # command could not be started, which is every error of the start, the moment's too (no process, no
    # memory, no file left; a sandbox whose mounts could not be made) beside a program that is not there;
    # the check's processes still held its output a second after it ended, which is a time against the
    # machine as well.
    "status": frozenset({"timed_out", "limit_exceeded", "runtime_audit_failed", "execution_failed", "output_incomplete"}),
    # The check's batch got no GPU (found again only where the scheduler refused it: no node has them),
    # or what the check reads changed while the capture ran.
    "not_run": frozenset({"no_gpu_within_wait_limit", "verification_inputs_changed"}),
    "outcome": frozenset(),
    # The matrix's budget ended, the pair's batch got no GPU, the build of the knocked tree took longer
    # than a build may, the run in the export could not be compared, or no export could be made. Of the
    # last the record does not say whether the place had no room or the project has a file no export
    # can hold (the pair's detail is the error's own words, which a validity record takes out): a leaf
    # whose knockout can never be written costs its job the capture a binding would have saved.
    "reason": frozenset({"knockout_budget_exhausted", "no_gpu_within_wait_limit", "knocked_build_timed_out",
                         "incomplete", "export_unavailable"}),
    # The probe of a built extension ran out of time, gave no answer, or had no export to ask in.
    "extension": frozenset({"probe_timed_out", "probe_gave_no_answer", "no_export"}),
}


def _observed_whole(earlier: dict) -> bool:
    """Whether everything the record ``earlier`` holds ended in a way that a capture of the same plan
    finds again (FOUND_AGAIN): every check's first run and every repeated run of it, every check that
    was not run, and every knockout pair, by its outcome, its reason and what it says of a built
    extension. A record that says of one of them that its time or its place cut it short is not
    bound, and neither is one that says something nobody placed: a capture made again spends a new
    budget and a new time limit, asks the scheduler again and is not stopped by the same process,
    and the job leaves such things open for exactly that (a leaf whose test only awaits a knockout
    stays an author's; a check that timed out once, or whose repeated run did, is no criterion for
    any candidate; a check that a stopping signal ended twice says nothing of the original).

    Each run is asked by itself, and the runs of one check are asked together: a check whose
    runs did not end alike (its ``stability`` says that the exit or the output was not stable, or
    names cases that showed something else in another run) is not bound, whatever each run's own
    word is. The record then says by its own content that two runs of this check in this tree did
    not observe the same, so it cannot say what a third observes: the baseline calls such a check
    flaky, no criterion for any candidate, and its leaf is without a valid test, where a capture
    made right after may find it stable. Before, each repeated run was asked by its own status,
    and a check that passed and whose repeated run failed was bound.

    Beside the statuses and reasons, these marks of a run are read by their own names: a run that
    a stopping signal ended, as far as its exit status says (check_executor.ended_by_signal: what
    the system sends a process when memory runs out reads as "failed"; only a job of a local pair
    starts such a run again), a second run that a signal ended again (stopped_twice), and a check
    that could not be asked whether its output names its tree (tree_not_asked). A pair says its
    reason unless it has a verdict (killed, survived): one without either is nobody's word. A check
    that got no GPU is found again where its result says that the scheduler refused the request
    (no node has such GPUs: the next request is refused too), and so is a pair of that check that
    says the same; where the queue was busy, or the result names no cause, the next capture asks
    again."""
    from .check_executor import NO_GPU, REFUSED, ended_by_signal, stopped_twice
    from .extension_knockout import UNPROBED

    def again(run):
        return (isinstance(run, dict) and run.get("status") in FOUND_AGAIN["status"] and not stopped_twice(run)
                and ended_by_signal(run) is None)

    def alike(stability):
        # What a capture writes of a check it ran more than once (verification._repeat_stability); a result
        # without it was run once. Anything else under the name is no capture's word.
        return stability is None or (
            isinstance(stability, dict) and stability.get("exit_stable") is True and stability.get("output_stable") is True
            and not stability.get("unstable_cases") and all(again(repeat) for repeat in stability.get("repeats") or ()))

    refused = set()
    for result in earlier["results"]:
        if result.get("status") == "not_run":
            if result.get("reason") == NO_GPU and result.get("cause") == REFUSED:
                refused.add(result.get("name"))
            elif result.get("reason") not in FOUND_AGAIN["not_run"]:
                return False
            continue
        if not again(result) or result.get("tree_not_asked") or not alike(result.get("stability")):
            return False
    for name, row in ((earlier.get("validity") or {}).get("matrix") or {}).items():
        for pair in row.values():
            reason, unprobed = pair.get("reason"), pair.get(UNPROBED)
            if pair.get("outcome") not in FOUND_AGAIN["outcome"] or (
                    reason is None and pair.get("outcome") not in ("killed", "survived")):
                return False
            if reason is not None and reason not in FOUND_AGAIN["reason"] and reason not in FOUND_AGAIN["status"] \
                    and not (reason == NO_GPU and name in refused):
                return False
            if unprobed is not None and (not isinstance(unprobed, dict)
                                         or unprobed.get("reason") not in FOUND_AGAIN["extension"]):
                return False
    return True


def same_observation(before: dict, plan: dict, earlier: dict) -> bool:
    """Whether a capture of ``plan`` would observe of the same tree what the capture of ``before``
    observed (``earlier``: its sealed record). True only where everything _observe reads of a plan
    is the same in the two: the parts it reads as they stand are equal (_as_it_stands), and what
    it makes of the parts a settle writes is (SETTLED_THROUGH, _uses_alike, _fits_alike). Then
    every check that ran would run again as it ran, every knockout of every language would take
    out what it took out, and the record would keep what it kept. And only where everything the
    record holds ended in a way a capture finds again (_observed_whole): what a time limit or a
    place cut short, a capture tries again. The tree and the environment are the caller's to hold equal (the fingerprint:
    baseline_guard.capture), and so is the validation policy (rebind_capability_baseline)."""
    from .leaf_test_validity import _owners, leaf_languages, named_tests

    return (earlier["capability_plan_sha256"] == plan_digest(before)  # the record is the capture of the plan it is compared by
            and _as_it_stands(before) == _as_it_stands(plan)
            and _owners(before) == _owners(plan)
            and leaf_languages(before) == leaf_languages(plan)
            and named_tests(before) == named_tests(plan)
            and _uses_alike(before, plan)
            and _fits_alike(before, plan, earlier)
            and _observed_whole(earlier))


# What a saved record holds that is no part of what it observed and that _sealed does not write
# over: its seal, which the new record gets from its own bytes (a record that held the earlier one
# could not be read again). The record's id, its time, its plan's digest and size and its operation
# contract are the saved plan's too, and _sealed writes each of them after the observation.
_BOUND = ("integrity",)


def rebind_capability_baseline(path: str | Path, plan: dict, saved: dict, output: str | Path | None = None,
                               check_validation: dict | None = None) -> dict | None:
    """What capture_capability_baseline returned for another plan of this tree (``saved``), as the
    baseline of ``plan``: two new sealed records that hold what was observed then, bound to
    ``plan``, and the result a capture of ``plan`` returns for them (_sealed: the one function
    that writes both), with that plan's selection and leaf coverage. No check runs.

    None where a capture of ``plan`` could observe something else than ``saved`` holds, or where
    that cannot be told, so that the caller captures: ``plan`` is not the plan of this tree as
    it is now (_current: what a capture checks first; the capture then says so itself), the
    validation policy is another one, or the two plans differ in anything a capture's
    observation reads (same_observation). Before, "the same" was the checks, their parts, the
    scope issues, the policy, the selected leaves and the Python files each owns alone: a settle
    that changed which JavaScript file or which compiled unit a knockout takes out, which
    language a leaf is of or which files the run uses was bound all the same, and a stale plan
    was sealed without a word.

    Whose call it is: a job that settled what it cannot verify here by keeping it as the original's
    (job_tools.freeze._capture). Such a settle changes the plan's carried files, its size and what
    its leaf coverage calls settled, and nothing a check reads; the capture it owed ran every check
    and every knockout again and, where it could be compared (173 checks, 184 pairs), observed the
    same. The caller has found the original's fingerprint unchanged since ``saved`` was captured
    (baseline_guard.capture); this function reads the two plans and the saved record, and plans
    the tree again to see that ``plan`` is current (_current), once the two plans compare: the
    comparison is cheap, and where nothing is bound the capture that follows plans again itself."""
    root = Path(path).expanduser().resolve(strict=True)
    policy = _policy(root, check_validation)
    destination = _destination(root, output)
    try:
        earlier = legacy.read_sealed(Path(saved["original_baseline_path"]), "Baseline")
        before = legacy.read_sealed(Path(saved["baseline_path"]), "Capability baseline")["plan"]
        observation = {key: value for key, value in earlier.items() if key not in _BOUND}
        same = ((policy is None) == ("validity" not in earlier)
                and (policy is None or earlier["validity"]["policy"] == policy)
                and same_observation(before, {key: value for key, value in plan.items() if key not in PRESENTATION}, earlier))
        if not same:
            return None
        plan, operation_contract = _current(root, plan)
        # Inside: a saved record that lacks what a result is made of (a validity without its matrix, a
        # scope issue without its check) is no capture's either, and _sealed reads all of it before it
        # writes a file.
        return _sealed(root, destination, plan, operation_contract, policy, observation)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _changes_by_capability(changes: list[str], plan: dict) -> list[dict]:
    """How many public names of each selected capability are no longer where the original had them
    with the signature it had (``changes``: _contract_changes' "file:name" entries)."""
    kept, owners = set(plan["selection"]["kept"]), {}
    for node in plan["capabilities"]:
        for filename in node["files"]:
            owners.setdefault(filename, set()).add(node["id"])
    counts = {}
    for entry in changes:
        for capability in owners.get(entry.rsplit(":", 1)[0], ()):
            if capability in kept:
                counts[capability] = counts.get(capability, 0) + 1
    return [{"capability": capability, "public_names": count} for capability, count in sorted(counts.items())]


def _contract_changes(old: dict, current: dict, plan: dict) -> list[str]:
    retired_files = set(plan["inventory"]) - set(plan["selection"]["retained_files"])
    original_contracts = dict(old.get("contracts", {}))
    current_contracts = dict(current.get("contracts", {}))
    # The capability inventory can identify genuine production modules that
    # the legacy filename heuristic called tests (e.g. test_time_augmentation).
    for filename in plan["inventory"]:
        for snapshot, contracts in (
            (old, original_contracts),
            (current, current_contracts),
        ):
            facts = snapshot.get("analysis", {}).get(filename)
            if facts is not None:
                contracts[filename] = facts["contracts"]
    changes = []
    for filename, symbols in original_contracts.items():
        # Only removal of a wholly retired file relaxes its old public API.
        if filename in retired_files and filename not in current["files"]:
            continue
        for name, signature in symbols.items():
            if current_contracts.get(filename, {}).get(name) != signature:
                changes.append(filename + ":" + name)
    return sorted(changes)


def _compare(
    check: dict, previous: dict, current: dict,
    unstable: frozenset | set = frozenset(), flaky: frozenset | set = frozenset(),
    placed: frozenset | set | dict = frozenset(), trees=None,
) -> dict:
    # What the record says the candidate was compared with: for a scenario whose original showed some
    # cases differently in another run, the baseline's result without those cases
    # (verification.judged_baseline), as the comparison read it. Whoever counts lost cases from the
    # record then counts no case that was no criterion. A scenario's such cases are named apart
    # (``unverified_cases``): unverified, never passed.
    reason, compared, unverified = None, previous, []
    trees = legacy.trees_for(previous, trees)  # only for a tree the baseline's mark was decided for
    if previous.get("status") == "not_run" or current["status"] == "not_run":
        status = "unverified"
    elif previous.get("status") != "passed" or previous.get("exit_code") != 0:
        status = (
            "fixed_baseline_failure"
            if current["status"] == "passed" and current.get("exit_code") == 0
            else "preexisting_failure"
        )
    else:
        status, reason = legacy.compare_result(check, previous, current, unstable, flaky, placed, trees)
        compared, unverified = legacy.judged_baseline(check, compared, unstable)
    comparison = {
        "name": check["name"],
        "compare": check["compare"],
        # Both runs as a comparison's record holds them: without the lists of the modules they loaded.
        "baseline": legacy.as_compared(compared),
        "current": legacy.as_compared(current),
        "status": status,
        "equivalence_status": "checks_passed" if status == "passed" else "unproven",
    }
    if reason is not None:
        comparison["reason"] = reason
    if unverified:
        comparison["unverified_cases"] = unverified
    if trees is not None:
        # The two trees the outputs of this check were read with (the original's, the candidate's): what a
        # repair is told of the first difference is looked for the same way (repair_policy._output_difference).
        # Only a check with the baseline's mark has them (trees_for): no other comparison's record holds them.
        comparison["trees"] = list(trees)
    return comparison


def _dependency_changes(old: dict, current: dict, plan: dict) -> list[dict]:
    """Separate approved whole-component retirement from live/unknown dependency edits."""
    paths = {
        name
        for snapshot in (old, current)
        for name, entry in snapshot["files"].items()
        if entry.get("kind") == "dependency"
    }
    kept = set(plan["selection"]["kept"])
    changes = []
    build_files = {
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
        "Makefile",
        "justfile",
        "Cargo.toml",
        "package.json",
    }
    for path in sorted(paths):
        previous, candidate = old["files"].get(path), current["files"].get(path)
        if (previous or {}).get("sha256") == (candidate or {}).get("sha256"):
            continue
        owners = {
            cap["id"]
            for cap in plan["capabilities"]
            if path in cap["files"]
            or any(
                path == prefix or path.startswith(prefix.rstrip("/") + "/")
                for prefix in cap["paths"]
            )
        }
        approved = bool(
            previous
            and not candidate
            and owners
            and owners.isdisjoint(kept)
            and path not in plan["selection"]["retained_files"]
        )
        kind = (
            "approved_retired_component_removal"
            if approved
            else (
                "build_change"
                if Path(path).name in build_files
                else "retained_dependency_change" if owners & kept else "unknown_dependency_change"
            )
        )
        changes.append(
            {
                "path": path,
                "kind": kind,
                "approved": approved,
                "owners": sorted(owners),
                "capabilities": sorted(owners & kept),
                "impact": "component" if owners and "/" in path else "repository",
                "baseline_sha256": (previous or {}).get("sha256"),
                "candidate_sha256": (candidate or {}).get("sha256"),
            }
        )
    return changes


def _capability_results(plan: dict, checks: list[dict], uncertain) -> list[dict]:
    kept, missing = set(plan["selection"]["kept"]), set(plan["unverified_capabilities"])
    issues = (
        uncertain
        if isinstance(uncertain, list)
        else ([{"code": "uncertain_evidence"}] if uncertain else [])
    )
    states, records = {}, {}
    from .capabilities import wholly_carried
    carried = wholly_carried(plan)  # the capabilities that are kept code
    by_name = {check["name"]: check for check in checks}
    nodes = {cap["id"]: cap for cap in plan["capabilities"]}
    manifest = {check["name"]: check for check in plan["manifest"]["checks"]}

    def dependencies(identity):
        pending, closure = [identity], set()
        while pending:
            name = pending.pop()
            if name in closure:
                continue
            closure.add(name)
            node = nodes[name]
            pending.extend(node["depends_on"] + ([node["parent"]] if node["parent"] else []))
        return closure

    from .graph_contract import reaching, verifiers
    # Of a graph-contract manifest: internal -> the external capabilities that reach it, and the
    # capabilities whose checks show its behavior (everything those hold or depend on).
    reached, shown = reaching(plan["capabilities"], kept), verifiers(plan["capabilities"], kept)

    def through_contract(identity):
        """Whether an internal capability without a check of its own holds: every criterion of what
        shows its behavior passed, and there is one. A capability no external one reaches has no
        behavior the external contract shows, so no check could fail for it: it is not held
        against the candidate, and the obligation ledger leaves it out as no obligation. A pinned
        check (capabilities.pinned_checks) is no such criterion: no knockout showed that it depends
        on its own leaf, so its pass shows nothing of what that leaf reaches either, and an
        internal capability that only such checks reach stays unverified, as without them."""
        if not reached[identity]:
            return True
        criteria = ["passed" if check.get("criterion") == "exit_status" else check["status"] for check in checks
                    if check["scope"] == "retained" and check.get("criterion") is not False
                    and manifest[check["name"]].get("pinned") is not True
                    and set(manifest[check["name"]]["capabilities"]) & set(shown[identity])]
        return bool(criteria) and all(value == "passed" for value in criteria)
    for capability in sorted(plan["capabilities"], key=lambda item: (-item["depth"], item["id"])):
        identity = capability["id"]
        associated = [
            check["name"]
            for check in plan["manifest"]["checks"]
            # A count check shows no capability's behavior, and ``checks`` does not hold its comparison.
            if (identity in check["capabilities"] or not check["capabilities"]) and check.get("count") is not True
        ]
        # A check that never was an oracle (it failed or was unstable on the original) is no
        # criterion: the capability is judged by its other checks, and is unverified without any.
        eligible = [
            "passed" if by_name[name].get("criterion") == "exit_status" else by_name[name]["status"]
            for name in associated
            if by_name[name]["scope"] == "retained" and by_name[name].get("criterion") is not False
        ]
        adapted = [
            name
            for name in associated
            if manifest[name].get("adapts")
            and by_name[name]["scope"] == "retained"
            and by_name[name]["status"] == "passed"
        ]
        unresolved = [
            name
            for name in associated
            if by_name[name]["scope"] == "needs_adaptation"
            and not any(manifest[adaptation]["adapts"] == name for adaptation in adapted)
        ]
        children = [
            states[child["id"]]
            for child in plan["capabilities"]
            # A child that is kept code (carried, below) says nothing of what authors wrote in its parent.
            if child["parent"] == identity and child["id"] in kept and states[child["id"]] != "carried"
        ]
        closure = dependencies(identity)
        blockers = []
        for issue in issues:
            related_checks = issue.get("checks", [issue["check"]] if issue.get("check") else [])
            related_caps = set(issue.get("capabilities", []))
            if related_checks and not set(associated).intersection(related_checks):
                continue
            if issue.get("code") in ORIGINAL_ISSUES and eligible:
                continue  # no criterion, and the capability has others: it is judged by those
            if (
                related_caps
                and issue.get("impact") != "repository"
                and closure.isdisjoint(related_caps)
            ):
                continue
            blockers.append(copy.deepcopy(issue))
        if identity not in kept:
            observed = status = "out_of_scope"
        else:
            if "regressed" in eligible or "regressed" in children:
                observed = "regressed"
            elif identity in missing or unresolved:
                observed = "unverified"
            elif not eligible and "fixed_baseline_failure" in [
                    by_name[name]["status"] for name in associated if by_name[name]["scope"] == "retained"]:
                observed = "fixed_baseline_failure"  # its only checks: failed on the original, pass now
            elif capability["files"] and not eligible:
                # No check of its own. An internal capability of a graph-contract manifest is reached
                # through the external contract (through_contract); its selected children hold as well.
                observed = ("passed" if identity in reached and through_contract(identity)
                            and all(value == "passed" for value in children) else "unverified")
            elif any(value != "passed" for value in eligible + children):
                observed = "unverified"
            else:
                observed = "passed"
            # Preserve an observed regression even when other issues prevent positive claims.
            status = (
                "regressed"
                if observed == "regressed"
                else ("unverified" if blockers or observed != "passed" else "passed")
            )
            # Kept code: every file of the capability is the original's in every candidate (the manifest's
            # carry), so what stays unverified of it is no author's work that a check failed to judge. Its
            # state says so, and it does not leave the comparison unverified (the owner's decision: kept code
            # is not a gap, whatever it is kept for). A check of it that the candidate fails is a regression
            # all the same: what was written around it broke it.
            if status == "unverified" and identity in carried:
                status = "carried"
        states[identity] = status
        retained = [by_name[name] for name in associated if by_name[name]["scope"] == "retained"]

        def outcome(side):
            values = [check[side]["status"] for check in retained]
            if identity not in kept:
                return "out_of_scope"
            if not values or all(value == "not_run" for value in values):
                return "not_run"
            if any(value not in {"passed", "not_run"} for value in values):
                return "failed"
            return "partial" if "not_run" in values else "passed"

        records[identity] = {
            "id": identity,
            "status": status,
            "check_status": observed,
            "baseline_status": outcome("baseline"),
            "candidate_status": outcome("current"),
            "checks": associated,
            "blockers": blockers,
            "unresolved_mixed_checks": unresolved,
            "adapted_checks": adapted,
            "blocked_by_children": [
                child["id"]
                for child in plan["capabilities"]
                if child["parent"] == identity
                and child["id"] in kept
                and states[child["id"]] not in {"passed", "out_of_scope"}
            ],
        }
    return [records[cap["id"]] for cap in plan["capabilities"]]


def _evidence_summary(checks: list[dict], issues: list[dict]) -> dict:
    retained = [check for check in checks if check["scope"] == "retained"]

    def outcomes(side):
        states = {"passed", "failed", "not_run"} | {c[side]["status"] for c in retained}
        return {
            state: sum(c[side]["status"] == state for c in retained) for state in sorted(states)
        }

    return {
        "count_unit": "check_groups",
        "baseline": outcomes("baseline"),
        "candidate": outcomes("current"),
        "fixed_baseline_failure": [
            c["name"] for c in retained if c["status"] == "fixed_baseline_failure"
        ],
        "regressed": [c["name"] for c in retained if c["status"] == "regressed"],
        "equivalence_checks_passed": [c["name"] for c in retained if c["status"] == "passed"],
        "blocking_issues": issues,
        "limitations": [
            "Candidate passes and repaired baseline failures are not claims of semantic equivalence.",
            "Mixed original checks remain separate from their frozen adaptations.",
        ],
    }


def _comparison_tokens(root, measured):
    """A measured candidate's total tokens less those of its Python comments and docstrings."""
    try:
        from .code_quality import measure_quality
        from .code_size import _tokenizer
        parts = measure_quality(root, measured["inventory"], _tokenizer())["composition"]
        return max(0, measured["total_tokens"] - parts["python_comment_tokens"] - parts["python_docstring_tokens"])
    except (OSError, ValueError, RuntimeError, KeyError):
        return measured["total_tokens"]


def verify_capability_scope(
    path: str | Path, baseline_path: str | Path, allow_execution: bool = False,
    *, _environment_projection=None, _check_names=None, _baseline_result=None, _scope_failures=None,
    _elsewhere=None, _built: bool = False, _not_built: str | None = None,
) -> dict:
    """Run retained checks against the frozen original; report retirement separately.

    ``_built``: a job's word that this tree is one its own preparation runs in (job_tools.builds). Only
    then is the tree read as a job reads its own: it is not held to the bytes of a program the
    original's preparation built (verification.held_inputs), its environment names such a program by
    its place whatever its build left there, and a check that starts one this tree does not hold was
    not built by the candidate: its comparison has regressed (verification.CANDIDATE_NOT_BUILT), like
    the same command behind a shell, which ends with the shell's status for a program that is not
    there. Without it (a comparison by hand, a verification bundle) nothing rebuilt this tree, and it
    is held to the bytes, the place, the size and the time of every file a command names.

    ``_not_built`` (a job's word too, of a candidate whose preparation did not pass:
    job_tools.freeze.not_built): no check runs. With verification.CANDIDATE_NOT_BUILT the candidate
    does not build, so each retained check has failed and its comparison has regressed for that
    reason: a candidate that does not build is a wrong candidate, not an unmeasured one, whatever an
    earlier build left where a check would find it. With verification.PREPARATION_LIMIT its
    preparation was ended for a limit (its time, its memory): nothing is known of the candidate, no
    check is run, and the comparison is unverified for that issue.

    ``_scope_failures`` (a job's: scope_baseline.failures, {check name: what the check showed in the
    job's scope baseline tree: the cases it lost there, how its run ended}): a retained check that
    regressed here by a verdict of its run and shows nothing beyond that (scope_baseline.explains)
    is not held against this tree. The original fails it the same way once what the selection
    removes is taken out, so its comparison is unverified with the reason
    repair_policy.SCOPE_FAILURE and it is no criterion (``not_criteria``). A check that loses a
    case of its own, ran out of time, could not start or did not carry the verifier's cases stays
    regressed, with the reason it had."""
    from .capabilities import _source_inventory, source_inventory
    from .code_size import measure_code_size
    from .obligations import build_obligation_ledger

    legacy._require_execution(allow_execution)
    root = Path(path).expanduser().resolve(strict=True)
    baseline_file = Path(baseline_path)
    baseline_file = (
        baseline_file if baseline_file.is_absolute() else root / baseline_file
    ).resolve()
    wrapper, original_file, baseline = load_frozen_baseline(baseline_file)
    plan, original_sha256 = wrapper["plan"], wrapper["original_baseline"]["sha256"]
    excluded = {
        file.relative_to(root).as_posix()
        for file in (baseline_file, original_file)
        if file.is_relative_to(root)
    }
    old, checks = baseline["snapshot"], _all_checks(plan)
    before = collect_snapshot(root, exclude_paths=excluded)
    before_size = measure_code_size(root, snapshot=before, original=plan["size_measurement"])
    candidate_source_sha256 = digest(_source_inventory(before))
    candidate_contract_sha256 = digest(
        {
            name: entry["sha256"]
            for name, entry in before["files"].items()
            if entry["kind"] in {"source", "test", "dependency"}
        }
    )
    if before["repository_id"] != old["repository_id"]:
        raise ValueError("Capability baseline belongs to a different repository")
    partition = _partition(plan)
    # The checks that run: the retained ones and, with them, the count checks of the selected leaves
    # (capabilities.count_checks), whose comparisons are kept apart below (``count_checks``).
    selected_checks = [check for check in checks if _runs(partition[check["name"]])]
    # Internal repair scheduling only: never change the frozen plan or baseline.
    # Omitted checks remain explicitly unrun, not borrowed passes.
    if _check_names is not None and (
            not isinstance(_check_names, list) or not _check_names
            or not all(isinstance(name, str) for name in _check_names)
            or len(set(_check_names)) != len(_check_names)
            or not set(_check_names) <= {check["name"] for check in selected_checks}):
        raise ValueError("Repair check selection must name distinct retained checks")
    deferred = {check["name"] for check in selected_checks
                if _check_names is not None and check["name"] not in _check_names}
    # What this tree is held to: every recorded input, by its bytes; in a job's own tree (``_built``) all
    # but the programs the original's preparation built (verification.held_inputs).
    inputs = legacy.held_inputs(baseline["verification_inputs"]) if _built else baseline["verification_inputs"]
    current_inputs = legacy._refresh_inputs(root, inputs)
    blocked = {
        check["name"]
        for check in selected_checks
        if legacy._bound_to_original_root(root, Path(old["root"]), check)
    }
    observed_environments = []
    # The words the baseline recorded as files the original's preparation built (the word a check starts, among
    # its executables, and the words after it, its ``built_files``): in a job's own tree each is asked of Git
    # once for a reading of the environment, together (verification.built_programs), and no other word is asked
    # at all.
    recorded = sorted({*(name for name, value in baseline["environment"].get("executables", {}).items()
                         if isinstance(value, dict) and value.get("built") is True),
                       *(baseline["environment"].get("built_files") or {})}) if _built else []
    programs = {}

    def observe_environment():
        if recorded:
            programs.clear()
            programs.update(legacy.built_programs(root, recorded, known=before["files"], there=False))
        observed = (legacy._environment(root, selected_checks, programs, there=False) if recorded
                    else legacy._environment(root, selected_checks))  # as it always was without a build's program
        observed_environments.append(observed)
        return _environment_projection(observed) if _environment_projection else observed

    environment = observe_environment()
    # Bind protected import names and test-runner settings before any check runs.
    shadow_context = legacy.shadow_context(root, baseline, [observed_environments[0]])
    shadowed = set(legacy.import_shadowing(root, shadow_context))
    # What the tree declares is the frozen original's to say, for every observation of a candidate.
    recorded_settings = baseline["scope_evidence"]["test_runner_config"]
    runner_observations = [legacy.test_runner_config(root, before, recorded_settings)]
    original_environment = copy.deepcopy(baseline["environment"])
    original_environment["executables"] = {
        name: value
        for name, value in original_environment["executables"].items()
        if name in environment["executables"]
    }
    selected_names = {check["name"] for check in selected_checks}
    if "built_files" in original_environment:
        # Of the checks this comparison runs, as its own reading is (verification._environment).
        later = set(legacy.later_words(selected_checks))
        original_environment["built_files"] = {word: place for word, place in original_environment["built_files"].items()
                                               if word in later}
        if not original_environment["built_files"]:
            del original_environment["built_files"]
    for field in ("python_runtimes", "check_environments"):
        if field in original_environment:
            original_environment[field] = {
                name: value
                for name, value in original_environment[field].items()
                if name in selected_names
            }
    scope_evidence = baseline["scope_evidence"]
    scope_blocked = {issue["check"] for issue in scope_evidence["issues"]}
    # What the checks import and this tree cannot provide, read before anything runs (static_imports).
    from .static_imports import missing_imports
    absent, absent_omitted = missing_imports(scope_evidence, root)
    inventory_issues = _test_inventory_changes(old, before, plan)

    def not_run(check, reason):
        return {"name": check["name"], "status": "not_run", "exit_code": None, "reason": reason}

    # The checks whose run on the original got no GPU (check_executor.NO_GPU): nothing was observed of them
    # there, so whatever a candidate's run shows they are unverified (_compare), and running them buys
    # nothing. They are not sent: before, every comparison queued for their GPUs once more.
    from .check_executor import NO_GPU
    unobserved = {result.get("name") for result in baseline["results"]
                  if isinstance(result, dict) and result.get("status") == "not_run" and result.get("reason") == NO_GPU}
    # The checks that would run, and those of them that start nothing here because the candidate was not built:
    # all of them where the job says so of the candidate (``_not_built``), else each that starts a program the
    # original's preparation built and this tree's did not (no file there that can be executed). A retained
    # check among them has failed (verification.unbuilt_result); a count check, which fails no comparison,
    # was not run. A check that names the original's own path is not run for that, as ever.
    sent = [check for check in selected_checks if check["name"] not in scope_blocked | deferred | unobserved]

    def lacking(check):
        place = programs.get(check["argv"][0]) if not legacy.is_compiled(check) else None
        return place is not None and not ((root / place).is_file() and os.access(root / place, os.X_OK))
    unbuilt = [check for check in sent if check["name"] not in blocked and (_not_built or lacking(check))]
    never = {check["name"] for check in unbuilt}
    # Newly discovered tests can patch target modules before the old assertions
    # run. Do not execute a changed discovery set and call its result evidence.
    results = (
        [not_run(check, "test_inventory_changed") for check in selected_checks]
        if inventory_issues
        else [legacy.unbuilt_result(check, _not_built or legacy.CANDIDATE_NOT_BUILT) if partition[check["name"]] == "retained"
              else not_run(check, _not_built or legacy.CANDIDATE_NOT_BUILT) for check in unbuilt]
        + legacy._run_checks_of(
            # The candidate's side: its checks share one directory where a cache directory is declared, as the
            # original's did, and never the original's (check_sandbox.sided).
            "candidate", root,
            # A candidate's runs: each carries the verifier's own cases anew (verification.as_candidate).
            legacy.as_candidate([legacy.with_case_report(check) for check in sent if check["name"] not in never],
                                baseline["results"]),
            inputs,
            blocked,
            # A candidate gets three times the original's own run time where a check declares less.
            timeouts=legacy.candidate_timeouts(selected_checks, baseline["results"]),
            # Checks the baseline saw observe the same in a private copy may run at once there.
            parallel={result["name"] for result in baseline["results"]
                      if isinstance(result, dict) and result.get("parallel_safe") is True},
            # What the baseline observed of those checks: a copy's run counts only when it observed the same.
            expected={result["name"]: {key: result.get(key) for key in (
                "status", "exit_code", "case_status", "stdout_sha256", "stderr_sha256")}
                for result in baseline["results"] if isinstance(result, dict) and result.get("parallel_safe") is True},
        )
        + [not_run(check, "check_scope_needs_review") for check in selected_checks
           if check["name"] in scope_blocked and check["name"] not in deferred]
        + [not_run(check, "deferred_repair_check") for check in selected_checks
           if check["name"] in deferred]
        + [not_run(check, NO_GPU) for check in selected_checks
           if check["name"] in unobserved and check["name"] not in scope_blocked | deferred]
    )
    after = collect_snapshot(root, exclude_paths=excluded)
    shadowed.update(legacy.import_shadowing(root, shadow_context))
    runner_observations.append(legacy.test_runner_config(root, after, recorded_settings))
    # An output that differs with the tree it is printed in (TREE_DEPENDENT) is no oracle for a candidate in
    # another tree. In the very tree the baseline was captured in (a checkout edited in place, as the
    # stand-alone flow does it) the path is the same on both sides: the baseline's issue says nothing of
    # this comparison, and every output check is compared as it always was (verification.verify_repository
    # has the same rule). A bundle's baseline is always elsewhere, and its verifier says so (``_elsewhere``):
    # the record it hands on names the candidate's own root, which says nothing of where the original ran.
    elsewhere = root != Path(old["root"]) if _elsewhere is None else _elsewhere
    # The tree the original ran in and this one, for what a marked check printed in each
    # (verification.compare_result); not for a bundle, which holds neither the tree nor what was printed.
    trees = (old["root"], str(root)) if elsewhere and _elsewhere is None else None
    # A file the candidate's code wrote while its checks ran is its defect (verification.added_files_issue);
    # a frozen input they changed or removed stays one. The candidate's snapshots are incomplete for what
    # stops every reader and for every file that could not be read or parsed but the original's own: one the
    # baseline was captured with, which its selection does not use and the candidate holds unchanged
    # (capabilities.candidate_uses). Judged by ``complete`` alone, no candidate of such an original, not even
    # its untouched tree, was ever verified.
    unread = candidate_uses(plan)
    issues = [issue for issue in baseline["issues"] if elsewhere or issue.get("code") != TREE_DEPENDENT
              ] + legacy._capture_issues(before, after, environment, observe_environment(), candidate=True,
                                         uses=unread)
    if _not_built == legacy.PREPARATION_LIMIT:
        # What the job knows of this candidate and no run here can show: an issue of the whole comparison.
        issues.append(legacy._issue(legacy.PREPARATION_LIMIT, "The candidate's preparation was ended for a limit (its "
                                    "time, its memory, a program that could not be started), so the candidate was not "
                                    "built and nothing is known of it: no check was run."))
    if shadowed:
        issues.append(legacy.shadowing_issue(shadowed))
    # Read before anything ran, like the size below: what the candidate's production code reaches for.
    reached = legacy.machinery_reach(root, before, baseline)
    if reached:
        issues.append(legacy.machinery_issue(reached))
    # Bind the candidate before check execution. Generated observation files are
    # not a new implementation; deletion/editing of any counted input cannot be
    # used to reduce the measured budget.
    stable_size = measure_code_size(root, snapshot=before, original=plan["size_measurement"]) == before_size
    if not stable_size:
        issues.append(legacy._issue("checks_modified_token_inputs",
            "Checks changed candidate source/configuration token-budget inputs while running."))
    issues.extend(inventory_issues)
    issues.extend(_test_inventory_changes(before, after, plan, written=True))
    # A count check that could not run for this is not compared (its criteria are undecided): it is no
    # behavior check, and it names no issue that holds every capability back.
    if any(partition[name] == "retained" for name in blocked):
        issues.append(
            legacy._issue(
                "checks_not_run",
                "Retained checks refer to the original repository's absolute path.",
                sorted(name for name in blocked if partition[name] == "retained"),
            )
        )
    if current_inputs != inputs:
        issues.append(
            legacy._issue(
                "verification_inputs_changed",
                "Original verification scripts or explicit inputs changed, including those of retired checks.",
            )
        )
    if legacy._refresh_inputs(root, inputs) != current_inputs:
        issues.append(
            legacy._issue(
                "checks_modified_verification_inputs",
                "Checks changed frozen verification inputs while running.",
            )
        )
    # Incomplete for this plan's selection: for what stops every reader, or for a file its run uses.
    if blocking(old, selection_uses(plan)):
        issues.append(
            legacy._issue("incomplete_baseline", "The original baseline snapshot was incomplete.")
        )
    if environment != original_environment:
        # The values of the checks' env are stated by whoever verifies a bundle, which is who projects the environment.
        issues.append(legacy._issue("environment_changed", legacy.environment_difference(
            original_environment, environment, baseline.get(legacy.VARIABLES),
            legacy.environment_variables(root, selected_checks, environment), stated=_environment_projection is not None)))
    modified_tests = [
        name
        for name, entry in old["files"].items()
        if entry.get("kind") == "test"
        and name not in plan["inventory"]
        and before["files"].get(name, {}).get("sha256") != entry["sha256"]
    ]
    if modified_tests:
        issues.append(
            legacy._issue(
                "original_tests_changed",
                "Original tests were modified or removed, including retired tests.",
                sorted(modified_tests),
            )
        )
    # What the install holds of the project's own packages in another version than the project's is lent
    # with the rest of it (dependencies.read: the registry's releases, which the original's tests and its
    # dependencies need). An authored file that reaches for one has the released package do its work.
    # (own_releases: what is read, what is a reach, and that the issue names each file's findings.)
    from . import dependencies, own_releases
    reaching = own_releases.reach(root, old.get("git_head"), old, before, plan["manifest"].get(dependencies.FIELD),
                                  own_releases.lent_source(plan))
    if reaching:
        issues.append(own_releases.issue(reaching))
    dependency_changes = _dependency_changes(old, before, plan)
    # Packaging metadata in shared files may change; verifier-owned sections and
    # dedicated pytest files may not. A nested configuration file removed with its
    # wholly retired component is exempt: pytest only reads configuration from
    # the directories above the paths a check names.
    issues.extend(legacy.runner_config_issues(
        scope_evidence["test_runner_config"], runner_observations,
        exempt={change["path"] for change in dependency_changes
                if change["approved"] and "/" in change["path"]},
    ))
    issues.extend(legacy.launcher_config_issues(selected_checks, old, [before, after]))
    missing_sources = sorted(set(plan["selection"]["retained_files"]) - set(before["files"]))
    contract_changes = _contract_changes(old, before, plan)
    current_by_name = {result["name"]: result for result in results}
    # The second line beside own_releases, which reads the authored text: what each check's own processes
    # read of the lent releases while they ran (own_release_watch), however the code that loads one is
    # written. A release the candidate's run read and the original's run of the same check did not, or a run
    # that left no record where the original's did, is a defect of the candidate.
    from . import own_release_watch
    read_more = own_release_watch.compared(baseline["results"], results)
    if read_more:
        issues.append(own_release_watch.issue(read_more))
    manifest_checks = {check["name"]: check for check in plan["manifest"]["checks"]}
    unstable, flaky = unstable_checks(baseline["results"], baseline["issues"])
    # The output checks whose output on the original differs with the tree, each with the streams that
    # do (the baseline's mark and issue); none where this is the baseline's own tree.
    placed = tree_dependent_streams(baseline["results"], baseline["issues"]) if elsewhere else {}
    comparisons, counted = [], []
    for check, previous in zip(checks, baseline["results"]):
        name, scope = check["name"], partition[check["name"]]
        if _runs(scope):
            if _baseline_result:
                # A bundle states some test cases by a digest of their id: read its result with the
                # cases named as this run names them (verification_bundle._local_cases).
                previous = _baseline_result(previous, current_by_name[name])
            comparison = _compare(check, previous, current_by_name[name], unstable, flaky, placed, trees)
            if (_scope_failures and scope == "retained" and comparison["status"] == "regressed"
                    and name in _scope_failures):
                from .scope_baseline import explains
                if explains(_scope_failures[name], comparison):
                    comparison.update(status="unverified", reason=SCOPE_FAILURE)
        else:
            comparison = {
                "name": name,
                "compare": check["compare"],
                "baseline": legacy.as_compared(previous),
                "current": _not_run(check, scope),
                "status": "out_of_scope" if scope == "retired" else "unverified",
            }
        comparison.update(
            scope=scope,
            capabilities=manifest_checks[name]["capabilities"],
            role=manifest_checks[name]["role"],
            test_nodes=manifest_checks[name].get("test_nodes", []),
            adapts=manifest_checks[name].get("adapts"),
        )
        if scope == COUNT:
            # A count check: compared like any check, and no behavior check. Its comparison is kept
            # apart, so nothing below reads it: not this report's status, a capability's result, the
            # obligation ledger or a summary. What it says of the performance criteria its tests are
            # is read from here (performance.counted).
            counted.append(comparison)
            continue
        why = not_criterion(comparison) if scope == "retained" else None
        if why:
            # No criterion at all, or (an output that is unstable or differs with the tree) one by its exit
            # status and cases alone.
            comparison["criterion"] = "exit_status" if why in BY_EXIT_STATUS else False
        comparisons.append(comparison)
    # What the original itself failed or did not do the same way twice is listed apart
    # (not_criteria). The baseline's issues still name those checks, as facts about the original;
    # they do not leave this comparison unverified: it judges the candidate by the checks that
    # are criteria, and a capability left without one is unverified for that reason.
    not_criteria = [{"name": item["name"], "reason": not_criterion(item)} for item in comparisons
                    if item.get("criterion") in (False, "exit_status")]
    issues.extend(legacy.unverified_comparison_issues(comparisons))
    capabilities = _capability_results(plan, comparisons, issues)
    status = (
        "unverified"
        if any(issue.get("code") not in ORIGINAL_ISSUES for issue in issues)
        else (
            "regressed"
            if any(item["status"] == "regressed" for item in comparisons)
            else (
                "unverified"
                if not any(partition[check["name"]] == "retained" for check in selected_checks)
                or any(item["status"] == "unverified" for item in capabilities)
                # A comparison that left a check out is no passed one, also when what it left out is a
                # count check, whose row is none of the comparisons above.
                or deferred
                else "checks_passed"
            )
        )
    )
    actual = source_inventory(root)
    original_lines = plan["baseline"]["source_lines"]
    actual_lines = sum(entry["lines"] for entry in actual.values())
    original_size, measured, budget = plan["size_measurement"], before_size, plan["source_budget"]
    complete = not blocking(before, unread) and not blocking(after, unread)
    complete = complete and original_size["complete"] and measured["complete"] and stable_size
    actual_size = {
        "baseline_source_lines": original_lines,
        "source_lines": actual_lines,
        "source_files": len(actual),
        "retained_percent": (
            100 * measured["total_tokens"] / original_size["total_tokens"]
            if original_size["total_tokens"] else (100.0 if not measured["total_tokens"] else None)
        ),
        "target_percent": plan["retain_percent"],
        "target_source_lines": original_lines * plan["retain_percent"] / 100.0,
        # The original graph is a behavior contract, not a predicted file layout.
        "estimated_source_lines": None,
        "added_files": sorted(set(actual) - set(plan["inventory"])),
        "removed_files": sorted(set(plan["inventory"]) - set(actual)),
        "complete": complete,
        "metric": "tokens",
        "tokenizer": measured["tokenizer"],
        "measurement_sha256": digest(measured),
        "source_retained_percent": (
            100.0 * actual_lines / original_lines if original_lines else 100.0
        ),
        "source_tokens": measured["source_tokens"],
        "configuration_tokens": measured["configuration_tokens"],
        "total_tokens": measured["total_tokens"],
        # What accepted candidates are ranked by (rewrite_stages.ranked_size): the total less Python
        # comments and docstrings, so that deleting documentation never makes a candidate the smaller one.
        "comparison_tokens": _comparison_tokens(root, measured),
        "baseline_tokens": original_size["total_tokens"],
        "target_tokens": budget["target_tokens"],
        "counted_files": sorted(measured["inventory"]),
        "configuration_files": sum(
            entry["category"] == "configuration" for entry in measured["inventory"].values()
        ),
        "measurement_warnings": measured["warnings"],
        "incomplete_counts_are_observed_subtotals": True,
        "target_met": complete and measured["total_tokens"] <= budget["target_tokens"],
    }
    summary = {
        "count_unit": "check_groups",
        "original_total": sum(check["role"] == "original" for check in manifest_checks.values()),
        "retained": sum(scope == "retained" for scope in partition.values()),
        "retired": sum(scope == "retired" for scope in partition.values()),
        "needs_adaptation": sum(scope == "needs_adaptation" for scope in partition.values()),
        "adapted": sum(check["role"] == "adapted" for check in manifest_checks.values()),
        "contract": sum(check["role"] == "contract" and check.get("count") is not True
                        for check in manifest_checks.values()),
        "passed": sum(check["status"] == "passed" for check in comparisons),
        "failed": sum(check["status"] == "regressed" for check in comparisons),
        "fixed_baseline_failure": sum(
            check["status"] == "fixed_baseline_failure" for check in comparisons
        ),
        "not_run": sum(check["current"]["status"] == "not_run" for check in comparisons),
    }
    report = {
        "schema_version": 1,
        "operation": "capability_verification",
        "verification_scope": "targeted" if deferred else "full",
        "mode": plan["mode"],
        "scope_policy": plan["scope_policy"],
        "status": status,
        "baseline_id": wrapper["baseline_id"],
        "baseline_path": str(baseline_file),
        "plan_sha256": wrapper["plan_sha256"],
        "original_baseline_sha256": original_sha256,
        "source_operation_contract_digest": wrapper.get("operation_contract_digest"),
        "operation_contract_compatibility": "unknown",
        "repository_id": before["repository_id"],
        "candidate_source_sha256": candidate_source_sha256,
        "candidate_contract_sha256": candidate_contract_sha256,
        "candidate_git_head": before["git_head"],
        "current_verification_inputs_sha256": digest(current_inputs),
        "verification_input_paths": sorted(
            {path for check_inputs in current_inputs.values() for path in check_inputs}
        ),
        "verification_inputs": current_inputs,
        "plan": plan,
        "selection": plan["selection"],
        "checks": comparisons,
        # The count checks' comparisons, in a job whose manifest has some: no behavior checks (above).
        **({"count_checks": counted} if counted else {}),
        "not_criteria": not_criteria,
        "tests": summary,
        "capability_results": capabilities,
        "scope_evidence": scope_evidence,
        # Advisory and static: it decides no check's result and is listed only when something is missing.
        **({"missing_imports": absent, "missing_imports_omitted": absent_omitted} if absent else {}),
        "dependency_changes": dependency_changes,
        "evidence_summary": _evidence_summary(comparisons, issues),
        "issues": issues,
        "actual_size": actual_size,
        "budget_status": (
            "unverified"
            if not actual_size["complete"]
            else "met" if actual_size["target_met"] else "unmet"
        ),
        "changes": {
            "files": legacy._changed_files(old, before),
            "absent": legacy._absent_files(old, before),
            "held": legacy._held_changes(old, before),
            "public_contracts": contract_changes,
        },
        "contract_validation": {
            "method": "frozen_behavior_checks",
            "original_path_layout_required": False,
            "static_signature_changes": contract_changes,
            # The same changes by the capability that owned the original file: what an author and a
            # delivery report can be told without an original path or a name.
            "signature_changes_by_capability": _changes_by_capability(contract_changes, plan),
            "removed_original_paths": missing_sources,
            "full_equivalence_established": False,
        },
        "packaging_validation": {
            "status": "not_run",
            "dependency_changes_require_review": bool(dependency_changes),
            "candidate_bound_installation_required_for_delivery": True,
        },
        "limitations": [
            *LIMITATIONS,
            "Graph rewrites may replace the original internal file and symbol layout. "
            "Compatibility is checked through frozen behavior tests; untested APIs remain unverified.",
            "Rewritten dependency and build manifests remain visible as review records. "
            "A candidate-bound installation check is separate from behavior tests; "
            "passing installation does not prove dependency compatibility in every environment.",
            # What the snapshot of the original noted and was not held incomplete for, by file, and what
            # it could not read or parse of the files this selection does not use.
            *note_lines(old),
            *unused_lines(plan),
        ],
    }
    if "validity" in baseline:
        from .leaf_coverage import leaf_coverage
        from .leaf_test_validity import knockout_evidence
        report["leaf_coverage"] = leaf_coverage(plan, baseline["validity"])
        report["knockout_evidence"] = knockout_evidence(baseline["validity"])  # the report's check attribution
    report["obligation_ledger"] = build_obligation_ledger(report)
    return report
