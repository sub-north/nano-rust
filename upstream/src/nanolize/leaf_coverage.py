# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every selected leaf needs a valid test: coverage and owner exemptions."""

from __future__ import annotations

from . import graph_contract
from .leaf_test_validity import BREAKS_IMPORT, WITHHELD, leaf_tests


def leaf_coverage(plan, validity):
    """Coverage of the selected leaves by valid tests (see leaf_test_validity.test_problems).

    A strict policy blocks authoring while a leaf has no valid test. Owner-exempted
    leaves are listed, never counted as covered. ``why_missing`` gives every uncovered
    leaf's reason codes ("no_check" when no check maps to it); a leaf with a test that
    lacks only a knockout the budget never settled has just "knockout_not_assessed" (see
    awaiting_knockout). Valid leaves no knockout can assess are a warning, and so are the
    leaves whose valid tests were validated by the weaker knockout alone (what a preparation
    built from the leaf's own files was withheld, leaf_test_validity.WITHHELD). A leaf whose
    knockout breaks importing for every check run against it (BREAKS_IMPORT, among its
    reasons whether a check maps to it or not) is not one of them: none of these checks was
    shown to depend on it, so it stays uncovered and a finding of its own names it. That is
    a statement about these checks, not about the leaf: a designed test that calls the leaf
    inside its test functions may still be valid, so test design is asked for it as for any
    other uncovered leaf (and gives up when its own files break importing too).
    """
    policy = validity["policy"]
    tests = leaf_tests(plan, validity)
    valid_tests = {leaf: sorted(name for name, problems in checks.items() if not problems)
                   for leaf, checks in tests.items()}
    exemptions = {item["capability"]: item["reason"] for item in policy["coverage_exemptions"]}
    # A graph-contract manifest's internal capabilities are reached through the external ones' tests.
    for leaf in graph_contract.internal(plan.get("manifest")):
        exemptions.setdefault(leaf, graph_contract.INTERNAL_REASON)
    # A capability kept as the original's because the selected scope needs it (capabilities.carried_for_scope:
    # declared needed_by_scope and wholly carried) gets no designed test and nobody writes it: nothing could
    # make it covered, so it never lacks a valid test. Exempted, not covered; its checks still run.
    from .capabilities import SCOPE_EXEMPTION, carried_for_scope
    for leaf in carried_for_scope(plan):
        exemptions.setdefault(leaf, SCOPE_EXEMPTION)
    uncovered = sorted(leaf for leaf, names in valid_tests.items() if not names)
    missing = [leaf for leaf in uncovered if leaf not in exemptions]
    exempted = [leaf for leaf in uncovered if leaf in exemptions]
    # How the valid tests of each leaf were validated: by the kinds of kill among them.
    kinds = {leaf: {validity["matrix"][name][leaf].get("kill_kind") for name in names}
             for leaf, names in valid_tests.items()}
    unassessable = sorted(leaf for leaf, names in valid_tests.items() if names and not kinds[leaf] & {"behavior", WITHHELD})
    # Valid by the weaker knockout alone: what a preparation built from the leaf's own files was withheld.
    unbuilt = sorted(leaf for leaf, names in valid_tests.items() if names and WITHHELD in kinds[leaf]
                     and "behavior" not in kinds[leaf])
    broken = {leaf for pairs in validity["matrix"].values() for leaf, pair in pairs.items()
              if pair.get("reason") == BREAKS_IMPORT} & set(uncovered)
    # What the job itself keeps as the original's because nothing verifies it here (untested: the manifest's
    # entries with its note) is no author's work, and its owner could not exempt in advance what only the freeze
    # found: a strict policy has nothing to stop for. It stays listed as missing, and the result says it. A
    # capability its host declared carried still stops a strict job unless its owner exempts it.
    from .untested import NOTE
    settled = {entry.get("capability") for entry in (plan.get("manifest") or {}).get("carried_capabilities") or ()
               if isinstance(entry, dict) and entry.get("note") == NOTE}
    blocked = bool(set(missing) - settled) and policy["strict"]
    findings = [{"code": "selected_leaf_valid_checks_missing", "capabilities": missing,
                 "detail": "These selected leaves have no valid test."}] if missing else []
    if exempted:
        findings.append({"code": "selected_leaf_checks_exempted", "capabilities": exempted,
                         "detail": "Owner-exempted, not covered: "
                                   + "; ".join(leaf + ": " + exemptions[leaf] for leaf in exempted)})
    if broken:
        findings.append({"code": "selected_leaf_knockout_breaks_import", "capabilities": sorted(broken),
                         "detail": "With these leaves' functions knocked out every check failed while importing, "
                                   "so none was shown to depend on them: not covered by these checks."})
    if unassessable:
        findings.append({"code": "selected_leaf_knockout_not_assessable", "capabilities": unassessable,
                         "detail": "Valid without dynamic evidence: no knockout of these leaves' own source "
                                   "is possible."})
    if unbuilt:
        findings.append({"code": "selected_leaf_validated_by_withheld_product", "capabilities": unbuilt,
                         "detail": "Valid by the weaker knockout and by nothing stronger: these leaves have no "
                                   "Python function a knockout could replace. A check of each fails once what the "
                                   "preparation built from the leaf's own files is withheld, which shows that it "
                                   "needs the built product, not that it would notice a wrong result of it."})
    return {"status": "blocked" if blocked else "ready", "strict": policy["strict"], "valid_tests": valid_tests,
            "valid": sorted(leaf for leaf, names in valid_tests.items() if names),
            # Only where there are any: the leaves that are valid by the weaker knockout alone, for whoever
            # decides by the coverage (the seal's event, the delivery's result).
            **({"validated_by_withheld_product": unbuilt} if unbuilt else {}),
            "missing": missing, "exempted": exempted,
            "why_missing": {leaf: ["knockout_not_assessed"] if ["knockout_not_assessed"] in tests[leaf].values()
                            else sorted({code for problems in tests[leaf].values() for code in problems}
                                        | ({BREAKS_IMPORT} if leaf in broken else set()))
                            or ["no_check"] for leaf in uncovered},
            "issues": findings[:1] if blocked else [], "warnings": findings[1:] if blocked else findings}


def awaiting_knockout(why_missing):
    """The uncovered leaves (of ``why_missing``) whose test lacks only a knockout the budget never
    settled: validating again with more time may cover them, so test design leaves them alone."""
    return [leaf for leaf, reasons in why_missing.items() if reasons == ["knockout_not_assessed"]]
