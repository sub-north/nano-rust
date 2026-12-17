# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Completion must expose missing, partial and retired capability coverage."""
import copy
import unittest

from nanolize.obligations import build_obligation_ledger


class ObligationTests(unittest.TestCase):
    def result(self):
        return {"operation": "capability_verification", "status": "checks_passed",
                "baseline_id": "original", "plan_sha256": "plan",
                "candidate_source_sha256": "candidate", "candidate_contract_sha256": "contract",
                "current_verification_inputs_sha256": "inputs",
                "plan": {"selection": {"kept": ["core"]}, "git_head": "original-head",
                         "capabilities": [{"id": "core", "label": "Core", "depth": 0, "parent": None},
                                          {"id": "old", "label": "Old", "depth": 0, "parent": None}]},
                "capability_results": [{"id": "core", "status": "passed"},
                                       {"id": "old", "status": "out_of_scope"}],
                "checks": [{"name": "behavior", "capabilities": ["core"], "scope": "retained",
                            "compare": "output", "status": "passed",
                            "baseline": {"status": "passed", "exit_code": 0, "stdout_sha256": "a"},
                            "current": {"status": "passed", "exit_code": 0, "stdout_sha256": "a"}}]}

    def test_verified_and_retired_are_separate_and_deterministic(self):
        result = self.result()
        ledger = build_obligation_ledger(result)
        self.assertEqual(ledger, build_obligation_ledger(copy.deepcopy(result)))
        self.assertTrue(ledger["summary"]["complete"])
        self.assertEqual(ledger["summary"]["verified"], 1)
        self.assertEqual(ledger["summary"]["retired"], 1)

    def test_empty_evidence_does_not_complete_even_if_saved_status_claims_pass(self):
        result = self.result()
        result["checks"] = []
        ledger = build_obligation_ledger(result)
        self.assertFalse(ledger["summary"]["complete"])
        self.assertEqual(ledger["records"][0]["status"], "unknown")

    def test_missing_one_check_remains_partial(self):
        result = self.result()
        missing = copy.deepcopy(result["checks"][0])
        missing.update(name="gpu", status="unverified", current={"status": "not_run"})
        result["checks"].append(missing)
        result["status"] = "unverified"
        result["capability_results"][0]["status"] = "unverified"
        ledger = build_obligation_ledger(result)
        self.assertEqual(ledger["records"][0]["status"], "partial")
        self.assertFalse(ledger["summary"]["complete"])

    def test_a_check_that_executed_none_of_its_cases_verifies_nothing(self):
        # cactus: a capability's only check skipped all five of its cases on the original and on the
        # candidate, ended with success both times, and the ledger called the capability verified.
        result = self.result()
        skipped = {"passed": 0, "failed": 0, "errors": 0, "skipped": 5, "executed": 0}
        result["checks"][0]["baseline"]["cases"] = dict(skipped)
        result["checks"][0]["current"]["cases"] = dict(skipped)
        ledger = build_obligation_ledger(result)
        obligation = ledger["records"][0]["obligations"][0]
        self.assertEqual((ledger["records"][0]["status"], obligation["status"], obligation["reason"]),
                         ("unknown", "unknown", "no_case_executed"))
        self.assertFalse(ledger["summary"]["complete"])
        # Skipped on the candidate alone is no pass either; cases that ran are what they were.
        result["checks"][0]["baseline"]["cases"] = {"passed": 5, "failed": 0, "errors": 0, "skipped": 0, "executed": 5}
        self.assertEqual(build_obligation_ledger(result)["records"][0]["status"], "unknown")
        result["checks"][0]["current"]["cases"] = {"passed": 3, "failed": 0, "errors": 0, "skipped": 2, "executed": 3}
        ran = build_obligation_ledger(result)
        self.assertEqual((ran["records"][0]["status"], ran["summary"]["complete"]), ("verified", True))
        self.assertNotIn("reason", ran["records"][0]["obligations"][0])

    def test_a_leaf_without_a_valid_test_is_an_open_obligation_of_its_capability(self):
        # The same report: the leaf was missing from the leaf coverage (its only check passed with the
        # leaf knocked out), and nothing of that reached the ledger, which is what the delivery's
        # acceptance reads.
        result = self.result()
        result["leaf_coverage"] = {"valid": [], "missing": ["core"], "exempted": [], "valid_tests": {"core": []}}
        result["knockout_evidence"] = {"behavior": {"core": "refuted"}}
        ledger = build_obligation_ledger(result)
        record = ledger["records"][0]
        self.assertEqual((record["status"], [(item["kind"], item["status"], item.get("reason")) for item in record["obligations"]]),
                         ("partial", [("declared_check", "verified", None), ("coverage", "unknown", "no_valid_leaf_test")]))
        self.assertFalse(ledger["summary"]["complete"])
        # A leaf with a valid test, and one its owner exempted from needing one, are judged by their checks as before.
        for coverage in ({"valid": ["core"], "missing": [], "exempted": [], "valid_tests": {"core": ["behavior"]}},
                         {"valid": [], "missing": [], "exempted": ["core"], "valid_tests": {}}):
            with self.subTest(coverage=coverage):
                result["leaf_coverage"] = coverage
                self.assertTrue(build_obligation_ledger(result)["summary"]["complete"])
        # So is a leaf whose knockout was never assessed (no commit to export, the budget ran out): nothing
        # was measured either way, the leaf coverage warns, and the ledger is what the checks say. A
        # check of another capability that survived this leaf's knockout says nothing of the leaf's own,
        # and neither does a check of the leaf that one knockout did break by behavior.
        result["leaf_coverage"] = {"valid": [], "missing": ["core"], "exempted": [], "valid_tests": {"core": []}}
        for evidence in ({}, {"behavior": {}}, {"another": {"core": "refuted"}}, {"behavior": {"core": "behavior"}}):
            with self.subTest(evidence=evidence):
                result["knockout_evidence"] = evidence
                self.assertTrue(build_obligation_ledger(result)["summary"]["complete"])

    def test_environment_blocker_cannot_be_hidden_by_passing_commands(self):
        result = self.result()
        result["capability_results"][0].update(status="unverified", blockers=[{"code": "environment_changed"}])
        result["status"] = "unverified"
        ledger = build_obligation_ledger(result)
        self.assertEqual(ledger["records"][0]["status"], "partial")
        self.assertFalse(ledger["summary"]["complete"])

    def test_binding_changes_evidence_and_ledger_identity(self):
        result = self.result()
        first = build_obligation_ledger(result)
        result["candidate_source_sha256"] = "other-code"
        second = build_obligation_ledger(result)
        self.assertNotEqual(first["ledger_id"], second["ledger_id"])
        self.assertNotEqual(first["records"][0]["obligations"][0]["evidence_id"],
                            second["records"][0]["obligations"][0]["evidence_id"])

    def test_frozen_adaptation_resolves_scope_without_claiming_original_check_ran(self):
        result = self.result()
        original = copy.deepcopy(result["checks"][0])
        original.update(name="mixed", capabilities=["core", "old"], scope="needs_adaptation",
                        status="unverified", current={"status": "not_run"})
        adapted = copy.deepcopy(result["checks"][0])
        adapted.update(name="adapted", adapts="mixed", role="adapted")
        result["checks"].extend([original, adapted])
        ledger = build_obligation_ledger(result)
        obligation = next(item for item in ledger["records"][0]["obligations"] if item.get("check") == "mixed")
        self.assertEqual(obligation["kind"], "adapted_scope")
        self.assertEqual(obligation["verified_by"], "adapted")
        self.assertTrue(ledger["summary"]["complete"])
        self.assertEqual(original["current"]["status"], "not_run")

    def test_repaired_original_failure_is_not_equivalent_evidence(self):
        result = self.result()
        result["checks"][0]["status"] = "fixed_baseline_failure"
        result["capability_results"][0]["status"] = "unverified"
        result["status"] = "unverified"
        ledger = build_obligation_ledger(result)
        self.assertEqual(ledger["records"][0]["status"], "unknown")
        self.assertFalse(ledger["summary"]["complete"])


if __name__ == "__main__":
    unittest.main()
