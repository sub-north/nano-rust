# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local report badges without changing verification or obligation semantics."""
from __future__ import annotations

import copy


EVIDENCE_CATEGORIES = (
    "failed", "direct_passed", "direct_partial", "related_passed",
    "related_only", "unverified", "retired",
)


def _check_evidence(check):
    if check.get("scope") != "retained":
        return "inconclusive"
    if check.get("baseline_status") == "passed" and check.get("status") in {"regressed", "failed"}:
        return "failed"
    if (check.get("status") == "passed"
            and check.get("baseline_status") == check.get("candidate_status") == "passed"):
        return "passed"
    return "inconclusive"


def _count_check_records(checks, excluded=()):
    groups, aliases = [], set()
    for check in checks:
        if not isinstance(check, dict):
            continue
        identity = {(key, check[key]) for key in ("evidence_id", "name")
                    if isinstance(check.get(key), str) and check[key]}
        aliases.update(identity)
        outcomes = {_check_evidence(check)}
        separate = []
        for previous, observed in groups:
            if identity.intersection(previous):
                identity.update(previous)
                outcomes.update(observed)
            else:
                separate.append((previous, observed))
        groups = [*separate, (identity, outcomes)]
    groups = [(identity, outcomes) for identity, outcomes in groups if not identity.intersection(excluded)]
    counts = {"total": len(groups), "passed": 0, "failed": 0, "inconclusive": 0}
    for _, outcomes in groups:
        # Conflicting duplicate copies cannot inflate counts or invent a pass.
        result = "failed" if "failed" in outcomes else "inconclusive" if "inconclusive" in outcomes else "passed"
        counts[result] += 1
    return counts, aliases


def evidence_summary(validation):
    """Describe observed checks without promoting context to a local verdict."""
    direct, direct_aliases = _count_check_records(validation.get("checks", []))
    context = validation.get("context") or {}
    related, _ = _count_check_records(validation.get("related_checks", context.get("checks", [])), direct_aliases)
    status = validation.get("status", "unknown")
    category = ("retired" if status == "retired" else
                "failed" if status == "failed" or direct["failed"] else
                "direct_partial" if direct["passed"] and direct["inconclusive"] else
                "direct_passed" if direct["passed"] else
                "related_passed" if related["passed"] else
                "related_only" if related["total"] else "unverified")
    complete = (status == "verified" and not validation.get("blockers")
                and all(item.get("status") in {"verified", "retired"}
                        for item in validation.get("obligations", [])))
    coverage = ("declared_checks_only" if category == "direct_passed" and complete else
                "limited" if direct["total"] or related["total"] else "not_established")
    if category == "retired":
        coverage = "not_established"
    return {"category": category, "direct": direct, "related": related,
            "coverage": coverage, "count_unit": "check_records"}


def check_attribution(checks, known, overrides=None, knockouts=None):
    """Resolve report targets: explicit ones, else declared leaves a knockout confirmed, else a single
    declared capability no knockout refuted; broad or unscoped checks otherwise need review.

    ``knockouts`` is leaf_test_validity.knockout_evidence: check -> leaf -> behavior or refuted.
    A check the test design kept as pinned (``pinned``) targets nothing by default, whatever a
    later knockout showed or did not get to show: it was kept without that evidence, so it is
    context for its leaf, never the leaf's own verdict.
    """
    by_name = {check["name"]: check for check in checks}
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("Report check_targets must be an object of check names and capability lists")
    for name, targets in overrides.items():
        if not isinstance(name, str) or name not in by_name:
            raise ValueError("Unknown check name in report check_targets")
        if (not isinstance(targets, list)
                or any(not isinstance(target, str) or target not in known for target in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("Report check_targets must contain unique known capability IDs")
        declared = set(by_name[name].get("capabilities", []))
        if declared and not set(targets) <= declared:
            raise ValueError("Report check_targets must be a subset of the check's declared capabilities")
    result = {}
    for name, check in by_name.items():
        declared = check.get("capabilities", [])
        tested = {leaf: outcome for leaf, outcome in (knockouts or {}).get(name, {}).items() if leaf in declared}
        confirmed = [leaf for leaf, outcome in tested.items() if outcome == "behavior"]
        targets, attribution = (
            (overrides[name], "report_mapping") if name in overrides else
            ([], "unattributed") if check.get("pinned") is True else
            (confirmed, "knockout_confirmed") if confirmed else
            (declared, "single_capability") if len(declared) == 1 and declared[0] not in tested else
            ([], "unattributed"))
        result[name] = {"target_capabilities": sorted(targets), "attribution": attribution}
    return result


def side_status(checks, side, retained):
    """How the retained ones of ``checks`` came out on one side ("baseline" or "candidate"), summed up into one
    status; out_of_scope for a capability that is not retained. For a capability's own checks
    (local_validation) and for those of a capability with its descendants (report_site)."""
    values = [check[side + "_status"] for check in checks if check.get("scope") == "retained"]
    if not retained:
        return "out_of_scope"
    if not values or all(value == "not_run" for value in values):
        return "not_run"
    if any(value in {"failed", "timeout", "error"} for value in values):
        return "failed"
    if "unknown" in values:
        return "unknown"
    return "passed" if all(value == "passed" for value in values) else "partial"


def local_validation(identity, retained, checks, obligations):
    """Project public check/obligation evidence onto one directly targeted node.

    Child obligations and broad associations remain context. An unknown baseline
    or incomplete coverage cannot become a pass merely because it is local.
    """
    direct = [check for check in checks if identity in check.get("target_capabilities", [])]
    names = {check["name"] for check in direct}
    local_obligations = []
    for obligation in obligations:
        if obligation.get("kind") in {"coverage", "external_contract"} or obligation.get("check") in names:
            item = copy.deepcopy(obligation)
            # An adaptation for another target is not evidence for this node.
            if item.get("verified_by", item.get("check")) not in names and item.get("kind") == "adapted_scope":
                item["status"] = "unknown"
            local_obligations.append(item)
    # An internal capability of a graph-contract manifest is verified through the external contract, not directly.
    if retained and not direct and not any(item.get("kind") == "external_contract" for item in local_obligations):
        local_obligations.append({"kind": "coverage", "status": "unknown", "reason": "no_direct_checks"})
    active = [item["status"] for item in local_obligations if item["status"] != "retired"]
    status = ("retired" if not retained else
              "failed" if "failed" in active else
              "verified" if direct and active and all(value == "verified" for value in active) else
              "partial" if "verified" in active or "partial" in active else "unknown")

    return {
        "status": status,
        "executed": any(check["candidate_status"] in {"passed", "failed", "timeout", "error"} for check in direct),
        "baseline_status": side_status(direct, "baseline", retained),
        "candidate_status": side_status(direct, "candidate", retained),
        "checks": direct, "coverage": "direct_checks", "scope": "capability_only",
        "independently_tested": False, "obligations": local_obligations,
    }
