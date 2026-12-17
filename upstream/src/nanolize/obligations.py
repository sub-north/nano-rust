# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence-linked completion of the checks explicitly declared for a capability.

This ledger describes finite check obligations, never full semantic equivalence.
It does not invent commands or turn missing coverage into a synthetic pass.
"""
from __future__ import annotations

from .records import digest as _digest

STATUSES = ("verified", "failed", "partial", "unknown", "retired", "carried")


def _ran_nothing(check: dict) -> bool:
    """Whether a check's run on the original or on the candidate has a case report that says no case
    was executed: every case skipped, or none collected. A check without a case report (a program
    compared by its output or its exit status) is judged by what it is compared by, as before."""
    for side in ("baseline", "current"):
        cases = (check.get(side) or {}).get("cases")
        if isinstance(cases, dict) and type(cases.get("executed")) is int and cases["executed"] == 0:
            return True
    return False


def build_obligation_ledger(verification: dict) -> dict:
    """Derive a deterministic ledger from a fresh, version-bound core result."""
    if verification.get("operation") != "capability_verification":
        raise ValueError("Obligations require a capability_verification result")
    plan = verification.get("plan", {})
    nodes = plan.get("capabilities", [])
    kept = set(plan.get("selection", {}).get("kept", []))
    checks = verification.get("checks", [])
    capabilities = {item["id"]: item for item in verification.get("capability_results", [])}
    binding = {
        key: verification.get(key)
        for key in ("baseline_id", "plan_sha256", "candidate_source_sha256",
                    "candidate_contract_sha256", "current_verification_inputs_sha256",
                    "original_baseline_sha256", "source_operation_contract_digest")
    }
    binding["verification_bundle_sha256"] = verification.get("verification_bundle", {}).get("sha256")
    binding["original_git_head"] = plan.get("git_head")
    binding["candidate_git_head"] = verification.get("candidate_git_head")
    from .graph_contract import reaching
    reached = reaching(nodes, kept)  # of a graph-contract manifest: internal -> the external capabilities that reach it
    # Capabilities with a check the test design kept as pinned (capabilities.pinned_checks): the check
    # is an obligation like any other, and the plan still lists such a leaf as unverified when it has
    # no other check, so its coverage obligation stays unknown, with a reason that says why.
    pinned = {identity for check in plan.get("manifest", {}).get("checks", []) if check.get("pinned") is True
              for identity in check.get("capabilities", [])}
    # Selected leaves that the baseline found without a valid test (leaf_coverage, where the result has
    # one), and what its knockouts measured (knockout_evidence: check -> leaf -> behavior or refuted).
    # A leaf is untested when a check that maps to it ran with the leaf's functions knocked out and
    # none of them failed by behavior: the checks that pass were shown not to test it, so they do not
    # verify it, and its coverage stays an open obligation as that of the plan's unverified
    # capabilities does. A leaf none of whose knockouts was assessed (nothing committed to export, the
    # budget ran out, a check too heavy to repeat) is judged by its checks as before: nothing was
    # measured either way, and leaf_coverage reports it.
    missing = set(verification.get("leaf_coverage", {}).get("missing", []))
    measured = verification.get("knockout_evidence", {})
    # The files every candidate holds as the original's (the manifest's carry): a selected capability whose
    # every file is among them is kept code, which no author wrote. What its checks leave open is no open
    # obligation of the rewrite (the owner's decision: kept code is not a gap, whatever the reason it is
    # kept for): its record says ``carried``, it is not required, and a delivery lists it apart. A check of
    # it that the candidate fails is a failure all the same: the code written around it broke it.
    from .capabilities import wholly_carried
    whole = wholly_carried(plan)
    records = {}
    for node in sorted(nodes, key=lambda item: (-item["depth"], item["id"])):
        identity = node["id"]
        state = capabilities.get(identity, {})
        shown = {measured.get(check.get("name"), {}).get(identity)
                 for check in checks if identity in (check.get("capabilities") or ())} - {None}
        untested = identity in missing and shown == {"refuted"}
        obligations = []
        for check in checks:
            if check.get("capabilities") and identity not in check["capabilities"]:
                continue
            scope = check.get("scope", "unknown")
            adaptation = next((item for item in checks
                               if item.get("adapts") == check["name"]
                               and item.get("scope") == "retained"
                               and item.get("status") == "passed"
                               and (not item.get("capabilities")
                                    or identity in item["capabilities"])), None)
            observed = adaptation if scope == "needs_adaptation" and adaptation else check
            # A run that executed none of its cases (all skipped) ended with success and showed
            # nothing: an exit status is not behavior verified.
            idle = _ran_nothing(observed)
            status = ("retired" if identity not in kept or scope == "retired" else
                      "failed" if check.get("status") == "regressed" else
                      "unknown" if idle else
                      "verified" if scope == "needs_adaptation" and adaptation else
                      "verified" if scope == "retained" and check.get("status") == "passed"
                      else "unknown")
            observation = {
                "binding": binding, "name": observed["name"], "compare": observed.get("compare"),
                "baseline": {key: observed.get("baseline", {}).get(key) for key in
                             ("status", "exit_code", "stdout_sha256", "stderr_sha256")},
                "candidate": {key: observed.get("current", {}).get(key) for key in
                              ("status", "exit_code", "stdout_sha256", "stderr_sha256")},
            }
            obligations.append({
                "id": identity + ":check:" + check["name"],
                "kind": "adapted_scope" if scope == "needs_adaptation" and adaptation else "declared_check",
                "check": check["name"], "compare": check.get("compare"),
                "scope": scope, "status": status,
                **({"reason": "no_case_executed"} if idle and status == "unknown" else {}),
                "evidence_id": "ove_" + _digest(observation),
                "adapts": check.get("adapts"),
                "verified_by": adaptation["name"] if scope == "needs_adaptation" and adaptation else check["name"],
            })
        children = sorted(child["id"] for child in nodes
                          if child.get("parent") == identity and child["id"] in kept)
        for child in children:
            obligations.append({"id": identity + ":child:" + child,
                                "kind": "retained_child", "capability": child,
                                "status": records[child]["status"],
                                "evidence_id": records[child]["record_id"]})
        unreached = identity in kept and not obligations and identity in reached and not reached[identity]
        if identity in kept and not obligations and identity in reached:
            # An internal capability of a graph-contract manifest without a check of its own: verified
            # through the external contract, by the checks of what reaches it (capability_verification).
            # One that no selected external capability reaches shows nothing through the contract: it is
            # no obligation (retired, never counted as verified), and its record says why.
            obligations.append({"id": identity + ":external_contract", "kind": "external_contract",
                                "status": ("retired" if unreached else
                                           "verified" if state.get("status") == "passed" else "unknown"),
                                **({"reason": "not_reached_through_external_contract"} if unreached else {}),
                                "evidence_id": "ove_" + _digest({"binding": binding, "capability": identity,
                                                                "through": reached[identity]})})
        if identity in kept and (not obligations or state.get("blockers")
                                 or state.get("unresolved_mixed_checks")
                                 or identity in plan.get("unverified_capabilities", [])
                                 or untested):
            obligations.append({
                "id": identity + ":coverage", "kind": "coverage", "status": "unknown",
                "reason": ("blocking_evidence" if state.get("blockers") else
                           "mixed_checks_need_adaptation" if state.get("unresolved_mixed_checks")
                           else "pinned_without_knockout_evidence" if obligations and identity in pinned
                           else "no_valid_leaf_test" if obligations and untested
                           else "no_complete_declared_coverage"),
                "evidence_id": "ove_" + _digest({"binding": binding, "capability": identity,
                                                "blockers": state.get("blockers", [])}),
            })
        # An internal capability that holds nothing but capabilities no external one reaches is no
        # obligation either.
        unreached = unreached or (identity in kept and node.get("surface") == "internal" and bool(obligations) and all(
            item["kind"] in ("retained_child", "external_contract") and item["status"] == "retired" for item in obligations))
        active = [item["status"] for item in obligations if item["status"] not in ("retired", "carried")]
        status = ("retired" if identity not in kept or unreached else
                  "failed" if "failed" in active or state.get("status") == "regressed" else
                  "verified" if active and all(value == "verified" for value in active)
                  and state.get("status") == "passed" else
                  "partial" if "verified" in active or "partial" in active else "unknown")
        # Kept code, or a capability that holds nothing but kept code: carried, where it is not verified.
        if status in ("partial", "unknown") and (
                identity in whole
                or (not node.get("files") and not active and any(item["status"] == "carried" for item in obligations))):
            status = "carried"
        record = {"capability": identity, "label": node["label"], "status": status,
                  "required": identity in kept and not unreached and status != "carried", "obligations": obligations}
        valid = verification.get("leaf_coverage", {}).get("valid_tests", {}).get(identity)
        if isinstance(valid, list):
            record["valid_tests"] = list(valid)  # checks that are valid evidence for this leaf
        record["record_id"] = "ovr_" + _digest({"binding": binding, **record})
        records[identity] = record
    ordered = [records[node["id"]] for node in nodes]
    summary = {status: sum(item["status"] == status for item in ordered) for status in STATUSES}
    if not summary["carried"]:
        del summary["carried"]  # a ledger without kept code is the ledger it was before the state existed
    retained = [item for item in ordered if item["required"]]
    summary.update(total=len(ordered), retained=len(retained),
                   complete=bool(retained) and all(item["status"] == "verified" for item in retained)
                   and verification.get("status") == "checks_passed")
    body = {"schema_version": 1, "operation": "obligation_ledger", "binding": binding,
            "records": ordered, "summary": summary,
            "limitations": ["Only explicitly mapped checks and their observed cases are covered.",
                            "Retired capabilities are excluded, never counted as verified.",
                            # Said where there is kept code: a ledger without any is the ledger it always was.
                            *(["Carried capabilities are the original's code, excluded and never counted as verified."]
                              if summary.get("carried") else []),
                            "Ledger digests are integrity identities, not signatures."]}
    return {**body, "ledger_id": "ovl_" + _digest(body)}
