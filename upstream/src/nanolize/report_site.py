# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishable, version-bound graph reports without executing or copying target code."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

from .scope_summary import describe_scope, token_attribution
from .capabilities import source_inventory
from .obligations import STATUSES, build_obligation_ledger
from .public_view import _public_plan, _public_verification, _relative_path
from .report_attribution import (EVIDENCE_CATEGORIES, check_attribution, evidence_summary, local_validation,
                                 side_status)
from .records import digest
from .repository import classify
from . import verification as checks_api
from .workflow import _identity, _read_record


METHODOLOGY = [
    "Informational LOC counts are physical source lines from the frozen original and bound candidate inventories, excluding tests and local state.",
    "Original capability counts include all original descendants; candidate counts include explicitly mapped own files and retained descendants. Excluded descendants do not require candidate mapping. Shared files count once within a node; node counts cannot be added together.",
    "Candidate ownership is explicitly supplied metadata, not proof of semantic ownership. Missing mappings remain unknown, never zero or a claimed reduction.",
    "Function steps inherit their owning capability's code scope, but validation remains unknown without direct step evidence; they are not independently measured or tested.",
    "Local validation statuses use directly targeted checks only. Evidence badges separately describe direct checks and related context. Parent, descendant, import-related and shared evidence never implies a local pass or failure.",
    "A check targets the leaves whose knockout broke its behavior; a leaf it survived, or whose knockout only broke importing, is context. Otherwise checks naming one capability target that capability by default. Broad or unscoped checks need explicit report check_targets; unattributed results remain in the verification summary and evidence.",
    "The author could read the original's source of every checked capability: each author call was lent, read-only, the original files of the capabilities it worked on, of those they depend on and of the ones above them, never a test. A passing check shows that the behavior was kept, not that it was written without sight of the original. Where the job recorded it, the report states how many files each call was lent and opened, and how much of the delivered code repeats the original line for line.",
    "Evidence labels distinguish directly passed check records, mixed direct evidence, related passing evidence and missing evidence. Related passes do not verify this module; check-record counts are not a functional coverage percentage.",
    "Verification describes declared check groups and their observed configurations, not individual unit-test counts or full semantic equivalence.",
    "Failed original baselines, unrun checks, retired scope and incomplete coverage remain distinct. Installation is reported separately.",
    "Only public labels, relative file mappings, hashes and summary observations are included. Source contents, command argv, environment values and captured output are omitted.",
]
_OUTCOMES = {"passed", "failed", "partial", "not_run", "out_of_scope", "timeout", "error"}
_CODE = re.compile(r"[a-z][a-z0-9_]{0,99}\Z")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.<>]{0,199}\Z")
MAX_LENT_CALLS = 200       # author calls a report lists one by one; its totals count every call
MAX_MARKED_FUNCTIONS = 100  # functions over the mark for one function that a report names
_SHA = re.compile(r"[a-fA-F0-9]{40,64}\Z")


def _record(value):
    if isinstance(value, (str, Path)):
        return _read_record(value)
    if not isinstance(value, dict):
        raise ValueError("Report evidence must be an object or a saved JSON record")
    return copy.deepcopy(value)


def _bound(root, verification, installation):
    if verification.get("operation") != "capability_verification":
        raise ValueError("Expected a saved capability_verification result")
    plan = verification.get("plan")
    if not isinstance(plan, dict) or plan.get("operation") != "capability_plan":
        raise ValueError("Verification has no original capability plan")
    identity = _identity(root, plan)
    if not identity["complete"]:
        raise ValueError("Cannot bind a report to an incomplete source inventory")
    for key in ("repository_id", "candidate_source_sha256", "candidate_contract_sha256"):
        if verification.get(key) != identity[key]:
            raise ValueError("Verification has a stale or missing candidate binding: " + key)
    if verification.get("candidate_git_head") != identity["git_head"]:
        raise ValueError("Verification belongs to a different candidate Git revision")
    if verification.get("plan_sha256") != digest(plan):
        raise ValueError("Verification's original plan binding does not match")
    inputs = verification.get("verification_inputs")
    if inputs is not None and digest(checks_api._refresh_inputs(root, inputs)) != verification.get("current_verification_inputs_sha256"):
        raise ValueError("Frozen verification inputs changed after the saved verification")
    if installation is not None:
        if installation.get("operation") != "installation_check":
            raise ValueError("Expected an installation_check evidence record")
        for key in ("repository_id", "candidate_source_sha256", "candidate_contract_sha256"):
            if installation.get(key) != identity[key]:
                raise ValueError("Installation evidence belongs to different candidate code: " + key)
        if installation.get("git_head") != identity["git_head"]:
            raise ValueError("Installation evidence belongs to a different candidate Git revision")
    return identity


def _mapping(value, root, known, inventory, checks, knockouts=None):
    """(capability files, check attribution, ignored mapping files) from the author's report mapping.

    Existing non-source files an author maps (configuration, HTML, packaging) are dropped
    and listed rather than voiding the report; missing, out-of-repository and verifier
    test paths still fail.
    """
    if value is None:
        return {}, check_attribution(checks, known, knockouts=knockouts), []
    value = _record(value)
    if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported report mapping schema_version")
    supplied = value.get("capabilities")
    if (not {"schema_version", "capabilities"} <= set(value)
            or set(value) - {"schema_version", "capabilities", "check_targets"}
            or not isinstance(supplied, dict)):
        raise ValueError("Report mapping accepts schema_version, capability file lists and optional check_targets")
    result, ignored = {}, set()
    for identity, paths in supplied.items():
        if identity not in known or not isinstance(paths, list):
            raise ValueError("Unknown capability or invalid file list in report mapping")
        if any(not _relative_path(name) for name in paths):
            raise ValueError("Report mappings must name candidate repository-relative source files")
        if any(not (root / name).resolve().is_relative_to(root) for name in paths):
            raise ValueError("Report source mapping crosses the repository boundary")
        if any(name not in inventory and (not (root / name).is_file() or classify(name) == "test") for name in paths):
            raise ValueError("Report mappings must name candidate repository-relative source files")
        ignored.update(name for name in paths if name not in inventory)
        result[identity] = {name for name in paths if name in inventory}
    if "check_targets" in value and not isinstance(value["check_targets"], dict):
        raise ValueError("Report check_targets must be an object of check names and capability lists")
    return result, check_attribution(checks, known, value.get("check_targets"), knockouts), sorted(ignored)


def _reduction(before, after):
    return round(100 * (before - after) / before, 3) if before and after is not None else None


def _outcome(value):
    return value if isinstance(value, str) and value in _OUTCOMES else "unknown"


def _cases(observation):
    cases = observation.get("cases") if isinstance(observation, dict) else None
    return {key: cases[key] for key in ("passed", "failed", "errors", "skipped", "executed")
            if type(cases.get(key)) is int} if isinstance(cases, dict) else {}


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _lent(granted, job):
    """One job's lending records (source_reference.granted) as a report states them, oldest first:
    for each author call what kind of call it was, how many original files it was lent, how many
    a limit cut, how many its session opened (None where the runner cannot say) and how much of
    the drafts repeated the original after it. Numbers and the call's kind: no id of a call, a
    capability or a workspace, and no path. A summary without calls gives none."""
    calls = granted.get("calls") if isinstance(granted, dict) else None
    found = []
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict) or _count(call.get("files")) is None:
            continue
        share = call.get("overlap_percent")
        found.append({"job": job,
                      "mode": call["mode"] if isinstance(call.get("mode"), str) and _CODE.fullmatch(call["mode"]) else None,
                      "files": call["files"], "omitted": _count(call.get("omitted")) or 0,
                      "opened": _count(call.get("opened")),
                      "overlap_percent": share if type(share) in (int, float) and 0 <= share <= 100 else None})
    return found


def _consulted(granted, draft):
    """summary.source_consulted: what the job recorded of the original files its author calls were
    lent (``granted``: source_reference.granted of the job) and, for a job that imported a draft
    job's first implementation, of that job's calls (``draft``: the import's ledger entry, whose
    ``lending`` is the draft job's own summary). ``author_calls`` counts every call of both jobs;
    ``files`` is how many distinct files the job itself lent and ``draft_files`` how many the
    draft job did (both lend from the same original, so the two are not added); ``calls`` lists
    the first MAX_LENT_CALLS calls, the draft job's first, as they came first. None when neither
    job recorded a call."""
    lending = draft.get("lending") if isinstance(draft, dict) else None
    sides = [(lending, "draft"), (granted, "main")]
    calls = [call for summary, job in sides for call in _lent(summary, job)]
    counted = [_count(summary.get("author_calls")) or 0 for summary, _ in sides if isinstance(summary, dict)]
    if not calls and not sum(counted):
        return None
    files = {job: _count(summary.get("files")) for summary, job in sides if isinstance(summary, dict)}
    return {"author_calls": max(sum(counted), len(calls)),
            **({"files": files["main"]} if files.get("main") is not None else {}),
            **({"draft_files": files["draft"]} if files.get("draft") is not None else {}),
            "calls": calls[:MAX_LENT_CALLS],
            **({"calls_not_listed": len(calls) - MAX_LENT_CALLS} if len(calls) > MAX_LENT_CALLS else {})}


def _overlap(quality):
    """summary.original_overlap, from a delivery's code quality record (original_overlap.owner_record
    as deliver saved it): how much of the delivered code repeats the original line for line, the
    two values a job marks with (the share of the whole, the share of one function of
    ``function_lines`` compared lines or more), the functions over the second by the delivered
    code's own paths and names, and whether the job refused saves over them (``refused_saves``:
    off unless its owner turned it on, so the two values are marks and no limits). None without
    a measured share (the record of a delivery with too little code to state one has none)."""
    found = quality.get("original_overlap") if isinstance(quality, dict) else None
    if (not isinstance(found, dict) or _count(found.get("compared_lines")) is None
            or type(found.get("percent")) not in (int, float)):
        return None
    share, marked = found["percent"], _count(found.get("functions")) or 0
    listed = [item for item in (found.get("listed_functions") or [])[:marked] if isinstance(item, dict)
              and _relative_path(item.get("path")) and isinstance(item.get("function"), str)
              and _NAME.fullmatch(item["function"]) and _count(item.get("lines")) is not None
              and type(item.get("percent")) in (int, float)]
    return {"percent": share, "compared_lines": found["compared_lines"],
            **{name: found.get(key) if type(found.get(key)) in (int, float) else None
               for name, key in (("mark_percent", "limit_percent"), ("mark_function_percent", "function_limit_percent"))},
            "function_lines": _count(found.get("function_lines")), "functions_marked": marked,
            "marked_functions": [{key: item[key] for key in ("path", "function", "lines", "percent")}
                                 for item in listed[:MAX_MARKED_FUNCTIONS]],
            "refused_saves": bool(_count(found.get("max_rewrites")))}


def _structure_index(value):
    """What a report says of the job's structure index (scope_check.structure_index, a job's): the
    state, where it is one a job can know (bound, unbound, none), and the code of the reason.
    None for no record, for a job that does not know, and for anything that is neither.

    For a job that ran without an index (``none``) the delivery adds what that cost
    (job_tools.deliver.reported_structure_index): ``without_index``, the classes its scope check
    did not make (``missing``) and the ones it made from the import table alone (``reduced``).
    Only names of the check's classes pass, each once and in the check's order; a list that names
    none is left out."""
    if not isinstance(value, dict) or value.get("state") not in ("bound", "unbound", "none"):
        return None
    reason = value.get("reason")
    found = {"state": value["state"], "reason": reason if isinstance(reason, str) and _CODE.fullmatch(reason) else None}
    cost = value.get("without_index")
    if value["state"] == "none" and isinstance(cost, dict):
        from .scope_check import CLASSES
        named = {key: [name for name in CLASSES if isinstance(cost.get(key), list) and name in cost[key]]
                 for key in ("missing", "reduced")}
        if named["missing"] or named["reduced"]:
            found["without_index"] = named
    return found


def _scope_drift(value):
    """What a report says of files of removed capabilities that the delivered code holds again
    (job_tools.deliver.reported_verification puts it beside the verification): how many files, of
    how many capabilities. Two counts above zero and nothing else; None for anything else, and for
    a verification without it."""
    if not isinstance(value, dict):
        return None
    files, capabilities = value.get("files"), value.get("capabilities")
    if type(files) is not int or type(capabilities) is not int or files < 1 or capabilities < 1:
        return None
    return {"files": files, "capabilities": capabilities}


def _runtime_history(value):
    """What a report says of the nanolize codes its job ran on before the one that delivered it
    (job_tools.deliver.reported_verification puts it beside the verification of a job its owner took
    onto other code): for each a version, 12 hex digits of its digest and the time it was left,
    oldest first, with ``started: false`` for a code no worker of which started, and nothing
    else. None for anything else, and for a verification without it."""
    if not isinstance(value, list) or not value or len(value) > 50:
        return None
    if not all(isinstance(entry, dict) and all(isinstance(entry.get(key), str) and len(entry[key]) <= 64
                                               for key in ("version", "digest", "left"))
               and re.fullmatch(r"[0-9a-f]{12}", entry["digest"]) for entry in value):
        return None
    return [{**{key: entry[key] for key in ("version", "digest", "left")},
             **({"started": False} if entry.get("started") is False else {})} for entry in value]


def _build(path, verification, installation=None, mapping=None, source_reference=None, quality=None, left_out=None,
           assertion_values=None, draft=None, structure_index=None):
    """The report, its public plan and public verification, from one reading of the candidate.

    The candidate is read once after the binding check: the job owns its worktree and nothing else
    writes to it while the report is built, so no measurement is repeated. ``source_reference``
    (source_reference.granted, a job's) and ``draft`` (the ledger entry of a draft job's imported
    first implementation, with that job's lending records) put into the summary what the author
    calls were lent of the original and opened (_consulted): numbers, no id and no path.
    ``quality`` (a delivery's code quality record) also gives how much of the delivered code
    repeats the original (_overlap). A verification that an earlier version made (a plan with
    test facts, a record of an author's workspace without original source:
    knowledge.earlier_version) is refused with the message that says so. ``left_out``
    (original_checks.view, a job's) puts beside each capability what became of its original tests
    that the conversion left out of acceptance: counts, no name of a check or a test.
    ``verification["performance"]`` (performance_evidence.public, which the delivery of a job with
    performance acceptance on puts there) becomes the report's ``performance`` and
    ``summary.performance``, and each capability gets the counts of its benchmarks: numbers and
    enums, no file, function or sentence of a benchmark. Of a job that measures what the project
    itself declares it also holds the project's claims (``claims``, performance_evidence.claim_rows:
    the words of the project's own documents with their file and line, what is measured, and how
    each claim ended), which the page lists under what it says of the comparison; and of a project
    that declares none the status ``not_declared``, which the page says in one sentence and never
    as a gap: no capability has counts then. A verification without it gives the
    report it always gave. ``structure_index`` (scope_check.structure_index, a job's) becomes
    ``summary.structure_index``: whether the job's manifest was bound to a structure index, was
    not, or the job had no index, with the reason's code and, for a job without an index, the
    names of the scope check's classes that this cost (_structure_index), and nothing else; the
    page says the last two in one sentence. Without it, and for a job that does not know, the
    summary has no such key. ``verification["scope_drift"]`` (two counts a delivery puts there when
    the delivered code holds files of removed capabilities again) becomes ``summary.scope_drift``,
    which the page says in one line: the record is two counts and names no path and no capability.
    ``verification["runtime_history"]`` (the codes a job ran on before the one that delivered it, of
    a job its owner took onto other nanolize code) becomes ``summary.runtime_history``; the page
    has no line for it.
    """
    root = Path(path).expanduser().resolve(strict=True)
    verification = _record(verification)
    # What a delivery says beside the verification is taken out before the report binds itself to the
    # verification: the binding is of the record the job keeps, with this beside it or without.
    drift = _scope_drift(verification.pop("scope_drift", None))
    codes = _runtime_history(verification.pop("runtime_history", None))
    from .knowledge import earlier_version
    earlier = earlier_version(verification.get("plan"), evidence=verification.get("rewrite_evidence"))
    if earlier:
        raise ValueError(earlier)
    installation = _record(installation) if installation is not None else None
    identity = _bound(root, verification, installation)
    plan = verification["plan"]
    from .code_size import carried_tokens
    # The carried files are in the candidate as the original had them: how many tokens they hold is counted there.
    public_plan = _public_plan(plan, carried_tokens(root, plan.get("size_measurement")))
    scope = describe_scope(plan)
    original, candidate = public_plan["inventory"], source_inventory(root)
    original_size, candidate_size = public_plan.get("size_measurement"), None
    if original_size:
        from .code_size import measure_code_size
        candidate_size = measure_code_size(root, original=plan["size_measurement"])
        actual = verification.get("actual_size", {})
        if (any(candidate_size[key] != actual.get(key) for key in ("metric", "tokenizer", "source_tokens", "configuration_tokens", "total_tokens", "complete"))
                or digest(candidate_size) != actual.get("measurement_sha256")):
            raise ValueError("Candidate code tokens changed after verification")
    nodes = public_plan["capabilities"]
    known = {node["id"] for node in nodes}
    mapped, attribution, ignored_mapping = _mapping(mapping, root, known, candidate, public_plan["manifest"]["checks"],
                                                    verification.get("knockout_evidence"))
    ledger = build_obligation_ledger(verification)
    results = installation.get("results", []) if installation else []
    installation_summary = {
        "status": installation.get("status", "failed") if installation else "not_run",
        "checks_passed": sum(item.get("status") == "passed" for item in results),
        "checks_total": len(results),
        "environment_metadata_complete": bool(installation and installation.get("environment_metadata_complete")),
    }
    public_verification = _public_verification({
        **verification, "obligation_ledger": ledger, "installation_evidence": installation_summary,
    }, public_plan)
    # The performance acceptance's summary, already reduced to what a page may show; None without one.
    performance = public_verification.get("performance")
    benchmarks = (performance or {}).get("capabilities") or {}
    public_results = {item["id"]: item for item in public_verification["capability_results"]}
    records = {item["capability"]: item for item in public_verification["obligation_ledger"]["records"]}
    raw_records = {item["capability"]: item for item in ledger["records"]}
    raw_results = {item["id"]: item for item in verification.get("capability_results", [])}
    raw_checks = {item["name"]: item for item in verification.get("checks", [])}
    safe_checks = {}
    for item in public_verification["checks"]:
        raw = raw_checks[item["name"]]
        safe_checks[item["name"]] = {
            **item, "baseline_status": _outcome(raw.get("baseline", {}).get("status")),
            "candidate_status": _outcome(raw.get("current", {}).get("status")),
            **attribution[item["name"]],
            # JUnit case counts (never case names) show what a passing process still lost.
            **{side + "_cases": cases for side, key in (("baseline", "baseline"), ("candidate", "current"))
               if (cases := _cases(raw.get(key)))},
        }
    children = {node["id"]: [] for node in nodes}
    kept = set(public_plan["selection"]["kept"])
    for node in nodes:
        if node["parent"] is not None:
            children[node["parent"]].append(node["id"])
    computed = {}
    for node in sorted(nodes, key=lambda item: -item["depth"]):
        key = node["id"]
        before_files, after_files = set(node["files"]), set(mapped.get(key, []))
        complete = key in mapped or (key in kept and not node["files"] and bool(children[key]))
        checks = set(public_results.get(key, {}).get("checks", []))
        for child in children[key]:
            result = computed[child]
            before_files.update(result["before"])
            if child in kept:
                after_files.update(result["after"])
                complete &= result["complete"]
            checks.update(result["checks"])
        computed[key] = {"before": before_files, "after": after_files, "complete": complete, "checks": checks}
    report_nodes = []
    for node in nodes:
        key = node["id"]
        facts = computed[key]
        before = sum(original[name]["lines"] for name in facts["before"])
        after = sum(candidate[name]["lines"] for name in facts["after"]) if facts["complete"] else None
        checks = [safe_checks[name] for name in sorted(facts["checks"]) if name in safe_checks]
        blockers = raw_results.get(key, {}).get("blockers", [])
        local_obligations = copy.deepcopy(records[key]["obligations"])
        adaptations = {item["check"]: item.get("verified_by") for item in raw_records[key]["obligations"]
                       if item.get("kind") == "adapted_scope"}
        for obligation in local_obligations:
            if obligation.get("kind") == "adapted_scope":
                observed = adaptations.get(obligation.get("check"))
                if observed in safe_checks:
                    obligation["verified_by"] = observed
                else:
                    obligation["status"] = "unknown"
        validation = local_validation(key, key in kept, list(safe_checks.values()), local_obligations)

        def side(name, key=key, checks=checks):
            """How the checks of this capability and of its descendants came out on one side, summed up
            as a capability's own checks are (report_attribution.local_validation). The context is
            about that whole set, so it is read from the set: a capability that only holds others
            has no check of its own, and its own result says not_run of checks that all passed."""
            return side_status(checks, name, key in kept)
        context = {
            # The capability's own record in the ledger: unknown stays unknown for a capability that
            # nothing verifies directly, whatever its descendants' checks show.
            "status": records[key]["status"],
            "executed": any(item["candidate_status"] in {"passed", "failed", "timeout", "error"} for item in checks),
            "baseline_status": side("baseline"), "candidate_status": side("candidate"),
            "checks": checks, "coverage": "mapped_checks", "scope": "capability_and_descendants",
            "independently_tested": False,
            "blockers": sorted({item["code"] for item in blockers if isinstance(item, dict)
                                and isinstance(item.get("code"), str) and _CODE.fullmatch(item["code"])}),
            "obligations": records[key]["obligations"], "evidence_href": "evidence.json",
        }
        validation.update(
            related_checks=[item for item in checks if key not in item["target_capabilities"]],
            context=context, evidence_href="evidence.json",
        )
        leaf_tests = public_verification.get("leaf_coverage")
        if leaf_tests and key in leaf_tests["missing"] + leaf_tests["exempted"]:
            # Passing checks are not coverage here: say so where the module is read.
            validation["blockers"] = [*validation.get("blockers", []), (
                "No valid leaf test" if key in leaf_tests["missing"] else "Owner-exempted from needing a valid leaf test")
                + ": " + ", ".join(code.replace("_", " ") for code in leaf_tests["why_missing"].get(key, []))]
        validation["evidence"] = evidence_summary(validation)
        left = _left_out(left_out, key, safe_checks)
        if left and left["unverified"]:
            # Said where the module is read, after its evidence is summed up: the checks that are
            # there passed or failed as they did, and these tests were judged by nothing.
            validation["blockers"] = [*validation.get("blockers", []), (
                "%d test functions of original checks left acceptance at conversion and nothing verified them "
                "(%d use only the public interface)" % (left["unverified"], left["public_unverified"]))]
        report_nodes.append({
            "id": key, "parent": node["parent"], "name": node["label"], "kind": "capability",
            **({"original_checks": left} if left else {}),
            # How the capability's performance benchmarks came out against the original: counts.
            **({"performance": benchmarks[key]} if key in benchmarks else {}),
            "selection_reason": scope["reasons"][key],
            "loc": {
                "before": before, "after": after, "reduction_percent": _reduction(before, after),
                "method": "mapped_file_union", "shared": True,
                "before_files": [{"path": name, "lines": original[name]["lines"]} for name in sorted(facts["before"])],
                "after_files": [{"path": name, "lines": candidate[name]["lines"]} for name in sorted(facts["after"])],
                "mapping_status": "mapped" if facts["complete"] else "partial" if facts["after"] else "unmapped",
            },
            "validation": validation,
        })
        if original_size:
            def mapped_tokens(measurement, names):
                inventory = measurement["inventory"]
                return sum(inventory[name]["tokens"] for name in names) if all(name in inventory for name in names) else None
            token_before = mapped_tokens(original_size, facts["before"])
            token_after = mapped_tokens(candidate_size, facts["after"]) if facts["complete"] else None
            report_nodes[-1]["tokens"] = {
                "metric": "source_tokens", "before": token_before, "after": token_after,
                "reduction_percent": _reduction(token_before, token_after),
                "mapping_status": report_nodes[-1]["loc"]["mapping_status"],
                "scope": "Mapped source only; configuration tokens are measured globally, not allocated to modules.",
                "before_files": [{"path": name, "tokens": original_size["inventory"].get(name, {}).get("tokens")} for name in sorted(facts["before"])],
                "after_files": [{"path": name, "tokens": candidate_size["inventory"].get(name, {}).get("tokens")} for name in sorted(facts["after"])],
            }
    before, after = sum(item["lines"] for item in original.values()), sum(item["lines"] for item in candidate.values())
    body = {
        "schema_version": 1, "operation": "nanolize_report",
        "binding": {
            "original_git_head": plan.get("git_head") if isinstance(plan.get("git_head"), str) and _SHA.fullmatch(plan["git_head"]) else None,
            "candidate_git_head": identity["git_head"],
            "candidate_source_sha256": identity["candidate_source_sha256"],
            "candidate_contract_sha256": identity["candidate_contract_sha256"],
            "plan_sha256": verification["plan_sha256"],
            "verification_sha256": digest(verification),
        },
        "summary": {"before": before, "after": after, "reduction_percent": _reduction(before, after),
                    "capabilities": len(nodes), "count_unit": "capabilities",
                    # ``carried`` (kept code) is counted where there is some: a report without it is as it was.
                    "status_counts": {status: count for status in STATUSES
                                      if (count := sum(node["validation"]["status"] == status for node in report_nodes))
                                      or status != "carried"},
                    "evidence_counts": {category: sum(node["validation"]["evidence"]["category"] == category for node in report_nodes)
                                        for category in EVIDENCE_CATEGORIES},
                    "aggregate_status_counts": {status: ledger["summary"][status] for status in STATUSES
                                                if status in ledger["summary"]},
                    "verification_status": public_verification.get("status", "unverified"),
                    "verification_tests": public_verification.get("tests", {}),
                    "unattributed_checks": [item for item in safe_checks.values() if not item["target_capabilities"]],
                    **({"leaf_coverage": public_verification["leaf_coverage"]}
                       if "leaf_coverage" in public_verification else {}),
                    # The original checks the conversion left out of acceptance: totals, counts only.
                    **({"original_checks": left_out["summary"]} if isinstance(left_out, dict) else {}),
                    # What a replay of their tests on the delivered code counted (original_replay.view).
                    **({"original_replay": left_out["replay"]}
                       if isinstance(left_out, dict) and isinstance(left_out.get("replay"), dict) else {}),
                    # What the author calls were lent of the original and opened; how much of the delivery repeats it.
                    **({"source_consulted": consulted} if (consulted := _consulted(source_reference, draft)) else {}),
                    **({"original_overlap": overlap} if (overlap := _overlap(quality)) else {}),
                    # What repairs were told of failed checks (assertion_feedback.given): the calls, the cases whose
                    # assertions were stated and, when there were any, the checks whose first differing output line
                    # was. Counts only.
                    **({"assertion_values": {
                        **{key: assertion_values[key] for key in ("author_calls", "cases")
                           if _count(assertion_values.get(key)) is not None},
                        **({"output_differences": assertion_values["output_differences"]}
                           if _count(assertion_values.get("output_differences")) else {})}}
                       if isinstance(assertion_values, dict)
                       and (assertion_values.get("cases") or assertion_values.get("output_differences")) else {}),
                    # What the performance acceptance measured against the original (a job that has it on).
                    **({"performance": performance} if performance else {}),
                    # Whether the job had a structure index: a state, a reason's code and, for a job without
                    # one, the names of the scope check's classes that this cost (a job that knows).
                    **({"structure_index": indexed} if (indexed := _structure_index(structure_index)) else {}),
                    # Files of removed capabilities in the delivered code again: how many, of how many capabilities.
                    **({"scope_drift": drift} if drift else {}),
                    # The nanolize codes the job ran on before the one that delivered it (a job taken onto other code).
                    **({"runtime_history": codes} if codes else {}),
                    "unmapped_candidate_files": sorted(set(candidate) - set().union(*mapped.values())),
                    "ignored_mapping_files": ignored_mapping},
        "nodes": report_nodes, "scope": scope, "methodology": METHODOLOGY,
        "installation": public_verification["installation_evidence"],
    }
    if "rewrite_progress" in public_verification:
        body["rewrite_progress"] = public_verification["rewrite_progress"]
    if performance:
        body["performance"] = performance
    if original_size:
        body["binding"]["candidate_code_size_sha256"] = digest(candidate_size)
        token_before = original_size["total_tokens"] if original_size["complete"] else None
        token_after = candidate_size["total_tokens"] if candidate_size["complete"] else None
        body["summary"]["code_size"] = {
            "metric": "tokens", "tokenizer": original_size["tokenizer"],
            "before": token_before, "after": token_after, "reduction_percent": _reduction(token_before, token_after),
            "source_before": original_size["source_tokens"], "source_after": candidate_size["source_tokens"],
            "configuration_before": original_size["configuration_tokens"], "configuration_after": candidate_size["configuration_tokens"],
            "observed_before": original_size["total_tokens"], "observed_after": candidate_size["total_tokens"],
            "complete": original_size["complete"] and candidate_size["complete"],
            "target_tokens": public_verification.get("actual_size", {}).get("target_tokens"),
            "budget_status": public_verification.get("budget_status", "unverified"),
            "target_policy": plan.get("source_budget", {}).get("policy", "required"),
        }
        measured = _code_only(quality)
        if measured:  # the size without comments and docstrings, beside the total (a delivery's code-quality record)
            body["summary"]["code_size"].update(measured)
        body["summary"]["size_attribution"] = token_attribution(plan, candidate_size)
        body["methodology"] = body["summary"]["size_attribution"]["limitations"] + [
            "The primary size metric counts frozen-tokenizer tokens in source and configuration, summed independently per file. These are code-size tokens, not model usage.",
            "Module token figures cover mapped source only; global configuration cost is not assigned to modules. Informational LOC remains separate.",
            "Incomplete token measurements show observed subtotals, never a verified reduction or successful budget.", *METHODOLOGY]
    return {**body, "report_id": "nrs_" + digest(body)}, public_plan, public_verification


def _left_out(record, capability, checks):
    """What a report says of one capability's original tests (original_checks.view, a job's): the
    test functions of the checks the conversion left out and the state each ended in, beside the
    original checks that stayed, with the cases those ran on the original where a run counted
    them. None for a capability no left-out check names. A test function is counted as written
    (a parametrized one is one); a case is what a run reported."""
    counts = record.get("capabilities", {}).get(capability) if isinstance(record, dict) else None
    if not counts:
        return None
    retained = [item for item in checks.values()
                if capability in item["target_capabilities"] and item.get("role", "original") == "original"]
    cases = [item["baseline_cases"].get("executed") for item in retained if "baseline_cases" in item]
    replayed = (record.get("replay") or {}).get("capabilities", {}).get(capability)
    return {**counts, "retained_checks": len(retained),
            "retained_cases": sum(cases) if retained and len(cases) == len(retained) and None not in cases else None,
            # What a replay counted of the capability's tests, by group: those that left acceptance (public,
            # coupled) and those that are criteria again (original_replay.view).
            **({"replay": replayed} if replayed else {})}


def _code_only(quality):
    """From a delivery's code quality record (code_quality.delivery_record): the tokens of the
    original and of the delivery without Python comments and docstrings, and the documented share
    of each public surface. Numbers only; {} without a measured record."""
    if not isinstance(quality, dict) or quality.get("status") != "measured":
        return {}
    sides = {}
    for name, key in (("before", "original"), ("after", "delivered")):
        side = quality.get(key) or {}
        parts = side.get("composition") or {}
        values = [side.get("total_tokens"), parts.get("python_comment_tokens"), parts.get("python_docstring_tokens")]
        if not all(type(value) is int for value in values):
            return {}
        sides[name] = values[0] - values[1] - values[2]
    documented = (quality.get("summary") or {}).get("documented_percent") or {}
    return {"code_only": sides,
            "documented_percent": {key: documented.get(key) if type(documented.get(key)) in (int, float) else None
                                   for key in ("original", "delivered")}}


def build_report_data(path, verification, installation=None, mapping=None, source_reference=None, quality=None,
                      left_out=None, assertion_values=None, draft=None, structure_index=None):
    """Return a public summary bound to the current candidate; run no target code."""
    return _build(path, verification, installation, mapping, source_reference, quality, left_out, assertion_values,
                  draft, structure_index)[0]


def write_report_site(path, verification, output_dir, installation=None, mapping=None, source_reference=None, quality=None,
                      left_out=None, assertion_values=None, draft=None, structure_index=None):
    """Create a new immutable static report directory, with no hosting side effect."""
    from .viewer import write_capability_view

    root = Path(path).expanduser().resolve(strict=True)
    destination = Path(output_dir).expanduser().absolute()
    resolved = destination.resolve()
    if resolved.is_relative_to(root) and not resolved.is_relative_to(root / ".nanolize"):
        raise ValueError("Report output must be outside the target repository or inside its ignored .nanolize directory")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing report directory")
    data, plan, public_verification = _build(root, verification, installation, mapping, source_reference, quality,
                                             left_out, assertion_values, draft, structure_index)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    try:
        index = destination / "index.html"
        write_capability_view(plan, index, public_verification, report=data)
        for name, value in [("data.json", data), ("evidence.json", public_verification)]:
            (destination / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["capability_id", "before_lines", "after_lines", "reduction_percent", "mapping_status", "validation_status", "executed",
                             "evidence_category", "direct_checks", "related_checks",
                             "direct_checks_passed", "direct_checks_failed", "direct_checks_inconclusive",
                             "related_checks_passed", "related_checks_failed", "related_checks_inconclusive", "evidence_coverage",
                             "before_source_tokens", "after_source_tokens", "source_token_reduction_percent"])
            for node in data["nodes"]:
                loc, validation = node["loc"], node["validation"]
                evidence = validation["evidence"]
                writer.writerow([node["id"], loc["before"], loc["after"], loc["reduction_percent"], loc["mapping_status"], validation["status"], validation["executed"],
                                 evidence["category"], evidence["direct"]["total"], evidence["related"]["total"],
                                 *[evidence[scope][result] for scope in ("direct", "related") for result in ("passed", "failed", "inconclusive")],
                                 evidence["coverage"], *[node.get("tokens", {}).get(key) for key in ("before", "after", "reduction_percent")]])
        manifest = {"schema_version": 1, "operation": "report_site", "public_safe": True,
                    "report_id": data["report_id"],
                    "files": [{"path": item.name, "sha256": hashlib.sha256(item.read_bytes()).hexdigest()}
                              for item in sorted(destination.iterdir())]}
        manifest_path = destination / "nanolize-report-site.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(destination)
        raise
    return {"schema_version": 1, "operation": "report_site", "status": "generated",
            "directory": str(destination), "site_dir": str(destination), "index_path": str(index),
            "manifest_path": str(manifest_path), "report_id": data["report_id"], "public_safe": True}
