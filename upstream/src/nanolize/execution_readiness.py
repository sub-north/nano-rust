# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static readiness for scoped execution; never run or import target code."""

from __future__ import annotations

import os
import posixpath
import subprocess
from pathlib import Path

from . import capability_verification as scoped
from . import verification as legacy
from .capabilities import carried_paths, classify_checks, pinned_checks
from .check_scope import inspect_check_scope

# The issues on which a job fails for certain, whatever its strategy makes of a gap: the capture of
# the baseline stops at a check input that the commit itself makes impossible to fingerprint, and
# the seal of the contract refuses a check that freezes production source. Both read every check
# of the manifest, so no selection avoids them. A job that reports incomplete coverage as a gap of
# its delivery (a controller job, whose audit is advisory: require_execution_readiness) is still
# refused for these.
CERTAIN_FAILURES = frozenset({"check_inputs_unavailable_in_commit", "check_freezes_production_source"})

# The issues an audit raises only of a job whose test design will not write what is missing (``waits``
# in audit_execution_readiness): a selected leaf without a usable check, and no output comparison.
UNDESIGNED = frozenset({"selected_leaf_checks_missing", "behavior_output_contract_missing"})
# What a pair says of its draft job where those are all its audit holds (expected_of_draft): the code of
# the draft job's event in place of ``baseline_unusable`` (job_tools.freeze), and the value of
# ``expected`` beside the draft job's audit in the scope check's class ``readiness``.
DRAFT_EXPECTED = "draft_designs_no_tests"

LIMITATIONS = [
    "Readiness checks declared mappings and frozen-input availability, not passing tests or semantic equivalence.",
    "Output comparison is a declared behavior contract; execution must still establish meaningful, deterministic output on both versions.",
    "Static import inspection can miss dynamic imports and transitive dependencies; uninspected checks remain explicitly listed.",
    "Parent mappings and shared source ownership do not establish coverage of descendant capabilities.",
    "No target module, test collector, installation command or check was executed.",
]


def audit_execution_readiness(
    path: str | Path, plan: dict, require_behavior_checks: bool = True, *, exempted=(), policy=None,
    job: bool = True, built: bool = False,
) -> dict:
    """Audit a concrete selection before submitting or freezing its checks.

    A rewrite needs direct check mappings for every selected source leaf, valid
    adaptations for mixed checks, all production source mapped, and at least one
    retained output comparison mapped to a selected source leaf. Ordinary
    exit-code tests can contribute leaf coverage, but cannot serve as that
    output contract. Any gap blocks; behavior checks are always required.

    With ``job`` (the default) the plan is audited for a rewrite job: one that is about to be
    submitted, or that plans its freeze. What such a job fails on for certain is found here, so
    that none is started on it:

    - The audit reads the checks' inputs in the tree it is given, which for a submission is the
      owner's checkout before any preparation has run. The job captures its baseline in a
      worktree of the plan's commit, after its preparation: an input that is missing here may
      be built there, and an ignored link of the checkout is not there at all. What every such
      worktree holds is what the commit holds. So a check whose inputs cannot be read because
      of a link that the commit holds, and that decides it by its own place and text
      (verification.LinkedInputs: a link on the way to an input, or one in an input directory
      whose text leads out of it or to the link itself), is
      ``check_inputs_unavailable_in_commit``, with the links,
      whatever the check's scope: the baseline freezes the inputs of the retired and the mixed
      checks too, and its capture stops at the first it cannot read. Any other unreadable input
      is ``check_inputs_unavailable`` and is reported for a retained check alone, as it is
      without ``job``: the check covers nothing as the tree stands, which says nothing certain
      of the job.
      ``built`` is the word of a job whose own preparation builds its trees (job_tools.builds),
      given by the job for the audits it makes itself: of its later plans in the original's
      worktree, after its preparation ran there (a freeze after it designs tests or settles what
      it leaves out, a contract its owner authorizes, the coverage a controller observes). The
      inputs are then read as the capture of that job's baseline read them in the same tree
      (verification.job_programs, verification.unread_inputs: one question, which the trial
      before a job asks too): a file a command names that the preparation built is the tree's
      own, and a link the build left to its own product is no input. Without the word (a
      review's audit of the checkout, a submission, a capture by hand, a job without recipes, a
      fixed job's one worktree) every link among a command's files is refused, as every reader
      outside such a job refuses it.
    - The seal refuses a check that would freeze production source as its own oracle
      (rewrite.frozen_production, applied to what every check of the manifest names as read,
      as the baseline the seal reads records it). Such a check is
      ``check_freezes_production_source``, with its files.

    These two are CERTAIN_FAILURES. Without ``job`` (the audit a capture of a baseline makes
    of its own plan: capability_verification.capture_capability_baseline) the tree that is
    audited is the tree that is captured, and the capture that follows fingerprints every check
    and names the input it cannot read; and nothing is sealed or integrated there, so a check may
    freeze production source, which then may not change.

    What is read of a check follows from what is asked of it. A retained check that is still
    usable is fingerprinted whole, as the capture does it: only so is it known to cover what it
    is mapped to. Of every other check a job's audit needs two things, and neither is the
    content of a file: the names of what the check reads, for the seal's rule, and whether a
    link makes its inputs unreadable, for which they are walked without opening a file, each
    input once however many checks name it. Without ``job`` those checks are not read at all.

    What the audit finds without knowing that it is a defect is a note (``notes``, shaped like
    the issues): it blocks nothing and refuses no job, and is there for the owner to read before
    a job is submitted. A file that other tools run or obey (rewrite.acted_on) is in no candidate
    unless the verifier puts the original's there: the seal of the contract freezes it (a
    check's input, a test wherever it lies: _held asks the seal's own rule), or the manifest
    carries it. A retained check of a job whose command names one that is neither is
    the note ``check_names_tool_file``, with the files. The command's words are all that is
    read: a check that opens such a file fails on every candidate, and one that only passes the
    name on (``--ignore=.github``) is untouched, so this is said and nothing is refused.
    This function does not grant permission to execute checks. Leaves in ``exempted``
    (the owner's leaf-test-validity exemptions) are listed instead, never covered; so is a
    leaf kept as the original's because the selected scope needs it (capabilities.carried_for_scope)
    and one the job itself kept whole as the original's at the end of its freeze
    (untested.kept_whole): nobody writes either, so neither is a leaf that lacks a check.

    For a graph-contract manifest (graph_contract) internal capabilities need no check of
    their own. When tests can be designed for it (``policy``, the leaf test policy, keeps
    design on, a command for one test file is known: its test_template, a retained pytest
    check, or for a selection without Python source a retained check that starts vitest; and
    a selected capability is of the ecosystem whose test files that command runs:
    execution._designs_for) its other leaves may still be without a check, and no output comparison
    is required yet: the test design writes their behavior tests, a leaf it leaves without
    one is reported by the leaf coverage and as unverified, and a job that reaches the
    sealing of its contract without any behavior check stops there. Otherwise they block
    as for any manifest.
    """
    if require_behavior_checks is not True:
        raise ValueError("Rewrite readiness always requires behavior checks")
    if not isinstance(plan, dict):
        raise ValueError("Execution readiness requires a complete capability plan")
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Execution readiness requires a repository directory")
    try:
        capabilities = {cap["id"]: cap for cap in plan["capabilities"]}
        kept = set(plan["selection"]["kept"])
        checks = plan["manifest"]["checks"]
        if not kept <= capabilities.keys():
            raise ValueError("Selection references unknown capabilities")
        # Reuse command validation and the verifier's test-node/input rules,
        # without invoking its executor or baseline writer.
        executable = {check["name"]: check for check in scoped._all_checks(plan)}
        partition = classify_checks(checks, kept)
        scope = inspect_check_scope(root, plan)
        inventory = plan["inventory"]
        measured = plan.get("size_measurement") or {}
        # The repository's files, as the plan measured them.
        every = {**(measured.get("inventory") or {}), **(measured.get("excluded_files") or {})}
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Execution readiness requires a complete capability plan") from exc

    parents = {cap.get("parent") for key, cap in capabilities.items() if key in kept}
    leaves = {
        key for key in kept if capabilities[key]["files"] and key not in parents
    }
    by_name = {check["name"]: check for check in checks}
    retained = {check["name"] for check in partition["retained"]}
    retired = {check["name"] for check in partition["retired"]}
    mixed = {check["name"] for check in partition["needs_adaptation"]}
    issues = [dict(issue) for issue in scope["issues"] if issue.get("check") in retained]
    unusable = {issue["check"] for issue in issues}

    for name in sorted(retained):
        check = by_name[name]
        if check.get("role", "original") == "adapted" and name not in unusable:
            original = by_name.get(check.get("adapts"))
            mapped = set(check["capabilities"])
            if (
                original is None
                or original.get("role", "original") != "original"
                or not mapped
                or not mapped <= set(original["capabilities"]) & kept
            ):
                issues.append({
                    "code": "invalid_check_adaptation",
                    "check": name,
                    "capabilities": sorted(mapped),
                    "detail": "An adaptation must map only retained capabilities of its original check.",
                })
                unusable.add(name)

    # What the checks read (see the docstring). Reading is read-only; ``unread`` says why the inputs
    # of a check cannot be read, ``linked`` which links decide it by themselves.
    # One question for all the checks, asked as the capture of a baseline asks it of this tree (with the
    # job's word where a job gives it): the checks the audit counts are opened, the others walked.
    programs = legacy.job_programs(root, list(executable.values()), built)
    names = _input_names(root, executable.values(), programs) if job else {}
    counted = {name for name in executable if name in retained and name not in unusable}
    found = legacy.unread_inputs(root, [check for name, check in executable.items() if job or name in counted],
                                 programs, counted)
    unread = {name: str(error) for name, error in found.items()}
    linked = {name: set(getattr(error, "links", ())) for name, error in found.items()}
    # The links among them that every worktree of the plan's commit holds.
    committed = _committed_links(root, plan.get("git_head"), set().union(*linked.values())) if job else set()
    from . import rewrite
    # The rule of the seal, on the record a baseline would hold of these checks.
    frozen = rewrite.frozen_production(root, {"checks": list(executable.values()), "verification_inputs": names,
                                              "snapshot": {"files": every}}, inventory, carried_paths(plan))[0] if job else {}

    for name in sorted(unread):
        links = sorted(linked[name] & committed)
        if links:
            # Of any check: a baseline is captured only when the inputs of all of them can be read.
            issues.append({
                "code": "check_inputs_unavailable_in_commit",
                "check": name,
                "paths": links,
                "detail": unread[name] + ". The commit that a job rewrites holds the link (" + _listed(links)
                          + "), so the capture of the job's baseline cannot fingerprint the inputs of check " + name
                          + " either, whatever the selection. Name inputs that leave the link out (the files or a "
                          "narrower directory), replace the link in the repository by what it points at, or drop "
                          "the check.",
            })
        elif name in retained and name not in unusable:
            # Missing, escaped or symlinked oracle inputs cannot count as an available validation mapping.
            issues.append({
                "code": "check_inputs_unavailable",
                "check": name,
                "detail": unread[name],
            })
        else:
            continue
        unusable.add(name)

    for name, paths in sorted(frozen.items()):
        check = executable[name]
        # What the owner has to change is named before any file. An input, as the check declares it, that is
        # or holds some of the files: those are frozen whatever the check compares. The other files are frozen
        # because the check compares exit codes and its command names them. Of the files below the inputs the
        # text then names a bounded number, as examples; ``paths`` holds them all.
        brought = {value: found for value in check.get("inputs", ())
                   if (found := set(paths) & rewrite.frozen_files(root, {name: [posixpath.normpath(value)]}))}
        declared = set().union(*brought.values())
        by_command = sorted(set(paths) - declared)
        below = declared - {posixpath.normpath(value) for value in brought}
        said = ("Check " + name + " would freeze production source as its own input (" + _listed([*brought, *by_command])
                + "), and the seal of the contract refuses such a check: every candidate would hold the "
                "original's file there, not its author's. ")
        if by_command:
            # The simplest remedy first: an output comparison freezes nothing that its command names.
            said += ("The check compares exit codes, and such a check freezes every file of the repository that "
                     "its command names: a path among its arguments, and after -m the module's own files "
                     "(pkg.py, or pkg/__main__.py and pkg/__init__.py, at the top of the repository or under "
                     "src). Compare the check's output instead (compare: output), which freezes none of them ("
                     + _listed(by_command) + "); or leave the file out of the command, or drop the check. Where "
                     "the file is the project's own test tooling (the script its tests are started through), keep "
                     "the capability that owns it as the original's instead: its files under carry, the capability "
                     "in carried_capabilities with the reason needed_by_scope. A carried file is the original's in "
                     "every candidate, so a check that names it freezes nothing an author writes. ")
        if brought:
            said += ("A check freezes the files and directories among its inputs (" + _listed(brought)
                     + "): name the files the check needs there, not production source or a directory that "
                     "holds it, or drop the check. ")
        if below:
            said += "The production source below them: " + _listed(below) + ". "
        issues.append({
            "code": "check_freezes_production_source",
            "check": name,
            "paths": paths,
            "detail": said + "A file that is a test is named as tests are named (a tests directory, test_*.py) "
                             "or listed in the project's pytest configuration.",
        })
        unusable.add(name)

    notes = _notes(root, plan, executable, retained, names, policy) if job else []

    usable = retained - unusable
    adaptations = {}
    for name in sorted(mixed):
        required = set(by_name[name]["capabilities"]) & kept
        candidates = sorted(
            candidate for candidate in usable
            if by_name[candidate].get("role") == "adapted"
            and by_name[candidate].get("adapts") == name
        )
        covered = set().union(*(set(by_name[c]["capabilities"]) for c in candidates))
        adaptations[name] = candidates
        if required - covered:
            issues.append({
                "code": "mixed_check_needs_adaptation",
                "check": name,
                "capabilities": sorted(required - covered),
                "detail": "Freeze usable adaptations covering this mixed check's retained capabilities.",
            })

    # A pinned check (capabilities.pinned_checks) is usable and runs, but no knockout showed that it
    # depends on its leaf: it covers no leaf and is no behavior contract a job can start on.
    pinned = pinned_checks(checks)
    leaf_checks = {
        key: sorted(name for name in usable - pinned if key in by_name[name]["capabilities"])
        for key in sorted(leaves)
    }
    from .graph_contract import enabled, internal
    graph = enabled(plan.get("manifest"))
    # The test design will write what is missing (see the docstring): it is on, it has a command for one
    # designed test file (the owner's, the pytest of a retained check, or for a selection without Python
    # source the vitest of one), and that command's test files are of a selected capability's ecosystem.
    # It writes them for the leaves it asks (``designed``) and for no other: a leaf of another ecosystem
    # than the command's is waited for by nothing, and needs its check as without a design.
    from . import execution
    designed = execution._asked_by_design(plan, policy, root) if graph and policy and policy.get("design") else frozenset()
    waits = bool(designed)
    # A capability kept as the original's because the selected scope needs it (needed_by_scope, wholly carried)
    # gets no designed test and nobody writes it: nothing could make it covered, so it is no leaf that lacks a
    # check. Its mapped checks stay retained and run; it is listed as exempted, never as covered.
    from .capabilities import carried_for_scope
    for_scope = carried_for_scope(plan)
    # And a capability the job itself keeps whole as the original's at the end of its freeze, because nothing
    # verifies it here (untested.kept_whole: the plan a job makes once it has settled that). Before, the audit
    # of that plan still asked a check of it: a selected leaf that had none (code for another architecture, a
    # leaf no test could be designed for) left the audit blocked after the job had settled it, the baseline
    # captured for that plan was "no usable oracle" for it (no_behavior_contract) and the contract was sealed
    # on that baseline, though no author writes the leaf and every check of what authors write had passed.
    # Only in such a plan: one of a job that settled nothing names no such capability.
    from .untested import kept_whole
    exempted = {*exempted, *internal(plan.get("manifest")), *for_scope, *kept_whole(plan)}
    exempt = sorted(key for key, names in leaf_checks.items() if not names and key in set(exempted))
    uncovered = sorted(key for key, names in leaf_checks.items() if not names and key not in exempt)
    # Of the leaves without a check, the ones no design will write a test for: these block.
    unwritten = [key for key in uncovered if key not in designed]
    if unwritten:
        issues.append({
            "code": "selected_leaf_checks_missing",
            "capabilities": unwritten,
            "detail": "Selected source leaves need direct usable check mappings; parent and retired checks do not count."
                      + (" The test design writes tests for the other leaves of this selection and not for "
                         "these: the command for one designed test file runs the test files of another "
                         "ecosystem than their source is of." if waits else ""),
        })
    # In a plan whose selection holds no Python source (ecosystems.selection_has_python): the checks that report
    # their cases, which count as an output
    # comparison does (_reports_cases). Counted here by their command alone; whether one is a behavior
    # contract is settled by its run on the original (execution._require_behavior_baseline). For a selection
    # that holds Python source the audit answers as it always did: there a command that only wraps pytest and
    # names a report would otherwise turn a selection without an output comparison ready. A Python project
    # whose selection keeps none of its Python capabilities (its script or its browser code alone) is, for
    # that selection, a job on another language, and is judged as one.
    from . import ecosystems
    reported = set() if ecosystems.selection_has_python(plan) else {
        name for name in usable - pinned if executable[name]["compare"] != "output" and _reports_cases(executable[name])}
    # The leaves an author writes: a leaf kept as the original's for the scope (needed_by_scope) is nobody's to
    # write, so an output check of it alone is no behavior contract of the rewrite. Without such a leaf this is
    # every leaf, as before.
    written = leaves - for_scope
    output_contracts = sorted(
        name for name in usable - pinned
        # A behavior test of a graph-contract manifest (a contract check with its test file, as the
        # test design writes them) pins behavior case by case.
        if (executable[name]["compare"] == "output" or name in reported
            or graph and by_name[name].get("role") == "contract" and by_name[name].get("test_nodes"))
        and set(by_name[name]["capabilities"]) & written
    )
    if not output_contracts and not waits:
        # The way out for a check of another test runner is said where the selection has one: its output
        # holds how long it ran and cannot be compared, and a case report does what an output comparison does.
        other = not ecosystems.selection_has_python(plan) and any(
            set(by_name[name]["capabilities"]) & written for name in usable - pinned)
        issues.append({
            "code": "behavior_output_contract_missing",
            "capabilities": sorted(written),
            "detail": "Map at least one retained compare=output check to a selected source leaf; exit codes alone are not behavior fingerprints."
                      + (" A leaf kept as the original's for the scope (needed_by_scope: "
                         + ", ".join(sorted(for_scope & leaves)[:5]) + ") counts for none: nobody rewrites it."
                         if for_scope & leaves else "")
                      + (" In a selection without Python source a check counts as well when its command names where "
                         "its case report goes (" + legacy.JUNIT_PATH + "), or prints its cases itself (go test "
                         "-json), and its run on the original reports a case that passed: its cases are then "
                         "compared one by one." if other else ""),
        })
    if plan.get("protected_files"):
        issues.append({
            "code": "rewrite_source_mapping_incomplete",
            "paths": list(plan["protected_files"]),
            "detail": "Map all original production source into the functional graph before selecting a rewrite scope.",
        })
    issues.sort(key=lambda issue: (
        issue["code"], issue.get("check", ""), tuple(issue.get("capabilities", [])),
        issue["detail"],
    ))
    return {
        "schema_version": 1,
        "operation": "execution_readiness",
        "status": "blocked" if issues else "ready",
        "require_behavior_checks": True,
        "issues": issues,
        # What is told and blocks nothing (see the docstring).
        "notes": notes,
        "coverage": {
            "selected_source_leaves": sorted(leaves),
            "covered_source_leaves": sorted(leaves - set(uncovered) - set(exempt)),
            "uncovered_source_leaves": uncovered,
            "exempted_source_leaves": exempt,
            "leaf_checks": leaf_checks,
            "usable_checks": sorted(usable),
            "output_contract_checks": output_contracts,
            # Those of them that are counted for their case report and not for an output comparison.
            **({"case_report_checks": sorted(reported & set(output_contracts))} if reported & set(output_contracts) else {}),
            "retired_checks": sorted(retired),
            "mixed_checks": sorted(mixed),
            "adaptations": adaptations,
            "uninspected_checks": sorted(
                check["name"] for check in scope["checks"]
                if check["name"] in usable and check["status"] == "not_inspected"
            ),
        },
        "limitations": list(LIMITATIONS),
    }


def _reports_cases(check):
    """Whether ``check`` is a command that says it reports its cases: it names where the report
    goes (``{junit_path}``), or its runner prints the cases itself (case_reports.kind: ``go test
    -json``). Its cases are read and compared one by one on every candidate, which pins behavior
    as an output comparison does, and for a runner that prints how long it took no output
    comparison can be made at all. The command's words say only that a report is asked for: the
    audit of a plan whose selection holds no Python source counts such a check on that word, and the baseline
    counts it when its run on the original left a report with a case that passed."""
    from . import case_reports
    return any(legacy.JUNIT_PATH in word for word in check["argv"]) or case_reports.kind(check["argv"]) is not None


def expected_of_draft(draft, main):
    """Whether the readiness audit of a pair's draft job (``draft``) is blocked for nothing but what
    the pair is built to leave open there: a draft job designs no tests, so every selected leaf
    without a check of the original is an issue of its audit (UNDESIGNED), and the audit of its
    main job (``main``), made with the leaf test policy, holds none of those, because that job's
    test design writes what is missing. Both are audits as this module returns them or as the
    scope check keeps them (a status and issues with their codes).

    False for anything else: a draft job's audit with another issue beside them (a check that
    cannot be used, a mapping that is wrong) says something of the manifest, and so does a main
    job's audit that holds the same issues (its design is off or has no command for a test file:
    the leaves stay without a check in both jobs)."""
    def codes(audit):
        issues = audit.get("issues") if isinstance(audit, dict) else None
        return {issue.get("code") for issue in issues if isinstance(issue, dict)} if isinstance(issues, list) else None
    mine, theirs = codes(draft), codes(main)
    return bool(mine and theirs is not None and draft.get("status") == "blocked" and mine <= UNDESIGNED
                and main.get("status") in ("ready", "blocked") and not theirs & UNDESIGNED)


def _listed(paths):
    """``paths`` as an issue's text names them: bounded as the seal's own refusal bounds its paths
    (the text goes to the owner's channel and into errors; the issue's ``paths`` holds them all)."""
    from . import rewrite
    return ", ".join(rewrite._limited(paths))


def _input_names(root, checks, built=None):
    """{check: the paths it reads} (verification._input_names), of those of ``checks`` whose inputs
    can be listed in the tree at ``root``. Nothing is fingerprinted or walked. ``built``: a job's
    word of the tree (verification.job_programs), from the audit a job makes; None for every
    reader of a checkout before a job exists."""
    names = {}
    for check in checks:
        try:
            names[check["name"]] = sorted(legacy._input_names(root, check, built))
        except (OSError, UnicodeError, ValueError):
            continue
    return names


def check_notes(path: str | Path, plan: dict) -> list:
    """The ``notes`` of the audit of a job on ``plan`` (audit_execution_readiness), by themselves:
    they are found from the words of the checks' commands, so nothing is fingerprinted for them
    and no commit is asked. For a reader who wants what the owner is told and not the audit (the
    start of a review: execution_server). A plan of which they cannot be read, whatever it lacks
    (its checks, its selection, its inventory, a ``carry`` that is a list), is a ValueError."""
    root = Path(path).expanduser().resolve(strict=True)
    try:
        executable = {check["name"]: check for check in scoped._all_checks(plan)}
        retained = {check["name"] for check in
                    classify_checks(plan["manifest"]["checks"], set(plan["selection"]["kept"]))["retained"]}
        # What a candidate holds is read of the plan too (_held), where a command names a tool file.
        return _notes(root, plan, executable, retained)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Execution readiness requires a complete capability plan") from exc


def _notes(root, plan, executable, retained, names=None, policy=None):
    """The notes of a job on ``plan`` (see audit_execution_readiness): a retained check whose
    command names a file that tools act on and that no candidate holds. ``executable``: the
    manifest's checks as they run, by name; ``names``: what each reads, where the caller has
    listed it (_input_names).

    The repository's tool files are listed once, for all the commands; a test among them is
    frozen wherever it lies. What a candidate holds is asked of the seal only where a command
    names one."""
    from . import rewrite
    measured = plan.get("size_measurement") or {}
    every = {**(measured.get("inventory") or {}), **(measured.get("excluded_files") or {})}
    tools = rewrite.tool_files(path for path, entry in every.items()
                               if not (isinstance(entry, dict) and entry.get("category") == "test"))
    named = {name: found for name in sorted(retained)
             if (found := rewrite.named_tool_files(executable[name]["argv"], tools))} if tools else {}
    held = _held(root, plan, list(executable.values()),
                 _input_names(root, executable.values()) if names is None else names) if named else None
    undesigned = [*_undesigned(plan, policy, root), *_unshelled(plan, root), *_unreached(plan, root)]
    if held is None:
        return undesigned
    kept, notes = set(plan["selection"]["kept"]), list(undesigned)
    mapped = {check["name"]: check["capabilities"] for check in plan["manifest"]["checks"]}
    for name, found in named.items():
        absent = [path for path in found if path not in held]
        if absent:
            notes.append({
                "code": "check_names_tool_file",
                "check": name,
                # The selected capabilities the check is retained for: without them it does not run.
                "capabilities": sorted(set(mapped[name]) & kept),
                "paths": absent,
                "detail": "Check " + name + " names files that other tools run or obey (" + _listed(absent)
                          + "). If the check reads one, it fails on every candidate, because no candidate holds "
                          "an author's file there; a check that only passes the name on (the value of an option "
                          "that leaves the path out) is not affected. Where the check reads the file, name it "
                          "among the check's inputs (every candidate then holds the original's), carry it (the "
                          "manifest's carry), or drop the check.",
            })
    return notes


def _undesigned(plan, policy=None, root=None):
    """The note of a selection for which no test can be designed at all, as a list of one or none:
    no selected capability holds source of an ecosystem a job designs tests for
    (ecosystems.designable). Such a selection is not refused for what a design lacks (a runner
    for the designers, a command for one designed test file: execution._unconfigured_leaf_steps),
    since nothing would be designed with them either. So nothing at the Submit said that the
    design, which its owner may have left on, does nothing here, and what then becomes of a
    capability the freeze finds without a valid test. The note says both. A selection with a
    capability a test can be designed for has no such note: for it the refusals stand.

    So with a selection that holds such source, none of it Python, and nothing to run a designed
    file of it with: no retained check starts the runner of the files a job designs for it (its
    tests are another runner's, or a script runs them), or a check starts it through a launcher
    and no lent dependency directory holds the installed runner. It is not refused either
    (execution._unconfigured_leaf_steps), and the note says which it is.

    And with the leaves that a design with a command does not ask (execution._asked_by_design):
    a leaf is asked for tests of its own ecosystem alone, with the one command for a designed test
    file or with a command of its own. So in a selection of Python and TypeScript leaves with a
    pytest command, where no retained check starts the TypeScript leaves' runner, those leaves get
    no designer, and in a selection without Python source an owner's test_template of another
    runner (``policy``, where the caller has the leaf test policy) asks none of a kind. The note
    names those leaves, all of the selection's or some, where before only the job's record did.

    A leaf that is asked with a command of its own language (execution._apart: a leaf of a compiled
    language that the job can build designed files for, a leaf of TypeScript or JavaScript source
    where a retained check starts its runner) is none of these: it is asked for files of its own
    language, with the one command or without it. What is said here is said of the selection's
    other capabilities, and the note says how many such leaves stand beside them. ``root`` (the
    repository, where the caller has it): which leaves of a compiled language those are is read with
    it, as the job's design step reads them, so that the leaves of a Cargo.toml that is a workspace
    without a package of its own, which no designer is ever asked for, are among the capabilities
    this note is about (what they lack is said by _unshelled's note beside it)."""
    from . import ecosystems, execution
    kept = set(plan["selection"]["kept"])
    parents = {node.get("parent") for node in plan["capabilities"] if node["id"] in kept}
    from .capabilities import carried_for_scope
    for_scope = carried_for_scope(plan)  # no designer by definition: no gap of the design
    served = set(execution._apart(plan, policy, root))
    leaves = [node for node in plan["capabilities"]
              if node["id"] in kept and node.get("files") and node["id"] not in parents and node["id"] not in for_scope
              and node["id"] not in served]
    if not leaves:
        return []
    names = sorted(node["id"] for node in leaves)
    counted = str(len(names)) + " capabilities with source (" + _listed(names) + ")"
    # Asked as the Submit asks it (execution._pytest_asked: leaf by leaf, by each leaf's language): a Python
    # script inside a leaf of a compiled language is no source a pytest file is designed for, so a selection
    # whose only Python files are such scripts is not refused for a pytest command, and the note stands.
    pytest_for, compiled = execution._pytest_asked(plan, served)
    if any(ecosystems.designable(node["files"]) for node in leaves if node["id"] not in compiled):
        from . import execution
        from .leaf_test_design import designed_for
        template = execution._test_template(plan, policy)
        if template is None:
            if pytest_for:
                return []  # refused at the Submit for the want of a pytest command: no note beside a refusal
            opening = ("No test is designed for this selection as it stands: "
                       + _lower(execution._no_test_template(plan, root)) + ". Its " + counted + " get no designer. Where "
                       "the project has such a command, give it as check_validation test_template.")
        else:
            asked = execution._asked_by_design(plan, policy, root)
            names = sorted(node["id"] for node in leaves if node["id"] not in asked)
            if not names:
                return []
            from .leaf_test_design import designed_runners, form_of
            runners = [runner for entry in ecosystems.ECOSYSTEMS.values()
                       if entry.designs and entry.name != ecosystems.PYTHON for runner in designed_runners(entry.name)]
            written = designed_for(template)
            runs = ("is taken for a pytest command (it does not start " + " or ".join(runners) + ")"
                    if written == ecosystems.PYTHON else
                    "runs " + form_of(template)["runner"] + " files")
            listed = str(len(names)) + " (" + _listed(names) + ")"
            opening = (("No test is designed for this selection as it stands: none of its " + counted + " is asked. "
                        if len(names) == len(leaves) else
                        "No test is designed for " + listed + " of the " + str(len(leaves)) + " capabilities with "
                        "source of this selection. ")
                       + "The command for one designed test file " + runs + ", and their source is of another "
                       "ecosystem: a capability is asked for tests of its own ecosystem alone, and nothing gives "
                       "these capabilities a command of their own.")
    else:
        # What no setting of the policy gives these capabilities is a test in the language of their source. Its
        # test_template does decide whether they are asked at all: a capability without source a job designs
        # tests for is asked by a design of pytest files and by no other (leaf_test_design.asked), with the
        # owner's command or a retained pytest check's (execution._test_template). The sentence said that no
        # test is designed whatever the policy says, which is so only of a job without such a command.
        from .leaf_test_design import designed_runners
        others = " or ".join(runner for entry in ecosystems.ECOSYSTEMS.values()
                             if entry.designs and entry.name != ecosystems.PYTHON for runner in designed_runners(entry.name))
        opening = ("No test is designed for this selection in the language of its source, whatever the leaf test "
                   "policy says: none of its " + counted + " holds source of an ecosystem a job designs tests for. "
                   "Those of them without Python, TypeScript or JavaScript source are asked for pytest files where the "
                   "job's command for one designed test file is taken for a pytest command (check_validation "
                   "test_template, unless it starts " + others + "; with no test_template, the command of a retained "
                   "pytest check), and for nothing where the job has no such command.")
    # Of them, the leaves of a compiled language that a job does design for where it has a build shell: said, so
    # that "no test is designed" does not read as a property of their language (_unshelled's note says what to write).
    shellless = sorted({leaf for note in _unshelled(plan, root) for leaf in note["capabilities"]} & set(names))
    # And the leaves of such a language that the job has a build shell for, where the programs that build it are
    # not there for this job: with them a designer of that language is started.
    untooled = {}
    if root is not None:
        from .leaf_test_design import compiled_untooled
        try:
            untooled = {leaf: entry for leaf, entry in compiled_untooled(plan, root).items() if leaf in set(names)}
        except (OSError, ValueError, RuntimeError):
            untooled = {}
    lacking = sorted({name for entry in untooled.values() for name in entry["missing"]})
    return [{
        "code": "design_not_available",
        "capabilities": names,
        "detail": opening + (" (The selection's %d leaves that have a command of their own language are not "
                             "meant: each is asked for test files of that language.)" % len(served)
                             if served else "")
                  + (" Of these capabilities, " + _listed(shellless) + (" is" if len(shellless) == 1 else " are")
                     + " of C, C++, Rust or Go source: a job designs test files of that language for such a "
                     "capability once it has a build shell for it, and the note build_shell_missing says what to "
                     "write." if shellless else "")
                  + (" For " + _listed(sorted(untooled)) + " the job has a build shell, and the programs that build "
                     "their language are not there for this job (missing: " + ", ".join(lacking[:5]) + "): with them "
                     "on the PATH of the project's own checks of that language (their env), a job designs test files "
                     "of that language for these capabilities." if untooled else "")
                  + " A capability counts by the checks the manifest maps to it. One that "
                  "the job's freeze finds without a valid test is settled by the policy for code that cannot be "
                  "verified (untested): by default it is kept as the original's (untested=keep); untested=drop "
                  "leaves it out of this edition, or keeps it as the original's where something that stays needs "
                  "it; untested=rewrite has it rewritten with no test.",
    }]


# How a job comes by the build shell of a compiled language, by language (_unshelled): what its host writes.
_BUILD_SHELLS = {
    "cpp": ("C or C++", "For C and C++ the manifest has to name one, as build_shells.cpp: "
                        "skills/nanolize-run/references/build-shells.md says what to write."),
    "rust": ("Rust", "For Rust it is read from the Cargo.toml at the project's top; where the crate is elsewhere, or "
                     "that file is a workspace without a package of its own, the manifest names it as build_shells.rust "
                     "(crate: the package's name, path: its directory)."),
    "go": ("Go", "For Go it is read from the go.mod at the project's top; where the module is elsewhere, the manifest "
                 "names it as build_shells.go (module: the module's path, path: its directory)."),
}


def _unshelled(plan, root=None):
    """The note of a selection with leaves of a compiled language that the job has no build shell for, as
    a list of one or none. A job designs test files, scenario files and benchmarks for a leaf of C/C++,
    Rust or Go source in the leaf's own language, and knocks the leaf out under them, only where it has
    a build shell for that language (leaf_test_validity.compiled_leaves): without one such a leaf is
    what it was before a job designed for these languages, a capability that counts by its project's
    checks, with no evidence that one of them enters its code. Nothing at the Submit said so, nor
    which word of the manifest changes it. The note names the leaves by language and says what a host
    writes. (In a selection whose one command runs pytest files such a leaf is asked for pytest files,
    as it always was: what it lacks is a file of its own language and a knockout of its own code.)

    ``root`` (the repository, where the caller has it): the shell is then the one the toolkit builds
    with in that tree, as the job's design step reads it. The plan alone takes a Cargo.toml at the
    project's top for a crate, and one that is a workspace without a package of its own gives no
    shell: its leaves are named here, where the plan's other readers count them as designed for.
    Where the tree cannot be read, the plan's answer stands.

    A leaf's language is what leaf_languages says of it. So a leaf that owns Python source beside
    its C++ files is a Python leaf while the manifest names no shell, asked as it always was, and is
    not named here: it becomes a C++ leaf with the shell. A leaf that is kept whole as the original's
    is none of these either (capabilities.wholly_carried: no author writes it), and a plan that names
    no selection has no note."""
    from . import languages
    from .capabilities import wholly_carried
    from .leaf_test_design import compiled_served
    from .leaf_test_validity import leaf_languages
    if not isinstance(plan.get("selection"), dict) or not plan.get("capabilities"):
        return []
    try:
        served = compiled_served(plan, root)
    except (OSError, ValueError, RuntimeError):
        served = compiled_served(plan)
    kept_whole, lacking = wholly_carried(plan), {}
    for leaf, language in sorted(leaf_languages(plan).items()):
        if language in _BUILD_SHELLS and languages.generator(language, "test") == "compiled" \
                and leaf not in served and leaf not in kept_whole:
            lacking.setdefault(language, []).append(leaf)
    if not lacking:
        return []
    return [{
        "code": "build_shell_missing",
        "capabilities": sorted(leaf for leaves in lacking.values() for leaf in leaves),
        "languages": sorted(lacking),
        "detail": " ".join(
            "No test file and no benchmark of their own language is designed for the selection's %s of %s source "
            "(%s), and no check is shown to enter their code by a knockout of it: the job has no build shell for "
            "that language. %s"
            % ("1 capability" if len(leaves) == 1 else "%d capabilities" % len(leaves), _BUILD_SHELLS[language][0],
               _listed(leaves), _BUILD_SHELLS[language][1])
            for language, leaves in sorted(lacking.items()))
        + " Such a capability counts by the checks the manifest maps to it, as it did before a job designed for "
          "these languages, and one that the job's freeze finds without a valid test is settled by the policy for "
          "code that cannot be verified (untested).",
    }]


def _unreached(plan, root=None):
    """The note of a selection with leaves of a compiled language that the job has a build shell for and
    whose own source no knockout reaches, as a list of one or none
    (leaf_test_design.compiled_unreached, read in the repository ``root``: the build shell builds none
    of the leaf's source files by itself, or the language's toolkit cannot say which it builds). A file
    designed for such a leaf could never be shown to enter it, so the job designs none of its language
    for it; the note names the leaves, each with its files, and says what a host can write. A leaf
    that is kept whole as the original's is none of these (no author writes it), nor is one whose
    code is all in headers (nothing of it could be knocked out, and its checks count without that).
    [] without the repository, for a plan that names no selection, and where it cannot be read."""
    from .capabilities import wholly_carried
    from .leaf_test_design import UNREACHED_LEFT, compiled_unreached
    if root is None or not isinstance(plan.get("selection"), dict) or not plan.get("capabilities"):
        return []
    try:
        found = compiled_unreached(plan, root)
    except (OSError, ValueError, RuntimeError):
        return []
    kept_whole = wholly_carried(plan)
    found = {leaf: entry for leaf, entry in found.items() if leaf not in kept_whole}
    if not found:
        return []
    return [{
        "code": "knockout_units_missing",
        "capabilities": sorted(found),
        "languages": sorted({entry["language"] for entry in found.values()}),
        "detail": "No test file of their own language is designed for the selection's %s (%s): no knockout reaches "
                  "the source such a capability owns, so no designed file could be shown to enter its code. %s"
                  % ("1 capability" if len(found) == 1 else "%d capabilities" % len(found), _listed(sorted(found)),
                     " ".join(leaf + ": " + entry["detail"][:-len(UNREACHED_LEFT)].partition(": ")[2]
                              for leaf, entry in sorted(found.items())[:5]))
                  + (" (and %d more)" % (len(found) - 5) if len(found) > 5 else "")
                  + " Such a capability counts by the checks the manifest maps to it, as it did before a job designed "
                    "for these languages, and one that the job's freeze finds without a valid test is settled by the "
                    "policy for code that cannot be verified (untested).",
    }]


def _lower(sentence):
    return sentence[:1].lower() + sentence[1:]


def _held(root, plan, checks, names, snapshot=None):
    """The original's files that every candidate of a job on ``plan`` holds, as the seal of the
    contract decides it: what rewrite.protected_files freezes for ``checks`` and what they read
    (``names``: _input_names) over a snapshot of the tree at ``root``, and what the manifest
    carries (job_tools.freeze seals exactly these). None where the seal refuses the contract or
    the tree cannot be read for it (the snapshot asks Git, which may give no answer): no candidate
    is made of such a contract, and the audit says why where it knows
    (check_freezes_production_source). ``snapshot`` is one of that tree the caller has just
    taken (the scope check's): the seal reads a snapshot's files and their kinds, which are the
    same with the analysis and without, so none is taken here then."""
    from . import rewrite
    from .repository import collect_snapshot, unlisted
    try:
        taken = collect_snapshot(root, analyze=False) if snapshot is None else snapshot
        if unlisted(taken):
            return None  # Git gave no answer in time: the snapshot lists no file, and nothing is known of the tree
        protected = rewrite.protected_files(root, None, plan["inventory"], original={
            "snapshot": taken, "checks": checks, "verification_inputs": names}, carried=carried_paths(plan))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None
    return set(protected) | set(carried_paths(plan))


def _committed_links(root, commit, links):
    """Those of ``links`` (paths in the repository at ``root``) that ``commit`` holds as links:
    every worktree of that commit has them where they are. None where no commit is known (a
    tree that is no repository) or Git gives no answer: it is missing, does not end within its
    limit, or fails. The question refines what the audit says of an input that cannot be read;
    without an answer the problem is not certain, as it was before the audit asked."""
    if not links or not isinstance(commit, str):
        return set()
    from .repository import run_git
    try:
        listed = run_git(root, "ls-tree", "-z", commit, "--", *sorted(links))
    except (OSError, subprocess.SubprocessError):
        return set()
    if listed.returncode != 0:
        return set()
    held = set()
    for entry in os.fsdecode(listed.stdout).split("\0"):
        mode, _, name = entry.partition("\t")
        if mode.startswith("120000 "):
            held.add(name)
    return held & set(links)


class ReadinessBlocked(ValueError):
    """Strict readiness refusal; `issues` maps each code to public capability IDs, never paths or checks.

    ``details`` is for the owner alone: what the audit says of each certain failure
    (CERTAIN_FAILURES), which names the check and its files. The error's own text names neither."""

    def __init__(self, issues):
        self.issues = {}
        for issue in issues:
            self.issues.setdefault(issue["code"], set()).update(issue.get("capabilities", []))
        self.details = [issue["detail"] for issue in issues
                        if issue["code"] in CERTAIN_FAILURES and isinstance(issue.get("detail"), str)]
        super().__init__("Execution readiness blocked: " + ", ".join(sorted(self.issues)))


def require_execution_readiness(
    path: str | Path, plan: dict, require_behavior_checks: bool = True, *, exempted=(), policy=None,
    advisory: bool = False, job: bool = True, built: bool = False,
) -> dict:
    """Return the audit (``job``, ``built``: see audit_execution_readiness), raising a compact error
    when readiness is blocked.

    With ``advisory`` (a controller job, which reports incomplete coverage as a gap of what it
    delivers) only the issues on which the job would fail for certain refuse (CERTAIN_FAILURES):
    the audit of a plan with other issues is returned as it is, blocked, for the job to observe."""
    result = audit_execution_readiness(path, plan, require_behavior_checks, exempted=exempted, policy=policy, job=job,
                                       built=built)
    refusing = [issue for issue in result["issues"] if not advisory or issue["code"] in CERTAIN_FAILURES]
    if refusing:
        raise ReadinessBlocked(refusing)
    return result
