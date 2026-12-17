# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local attribution keeps missing coverage and cross-target adaptations honest."""
import copy
import unittest

from nanolize.report_attribution import EVIDENCE_CATEGORIES, check_attribution, evidence_summary, local_validation


class ReportAttributionTests(unittest.TestCase):
    def passed(self, name="unit", **changes):
        return {"name": name, "status": "passed", "scope": "retained",
                "baseline_status": "passed", "candidate_status": "passed", **changes}

    def test_evidence_categories_preserve_local_verdict_and_coverage_limits(self):
        validation = {"status": "partial", "checks": [self.passed()],
                      "obligations": [{"kind": "coverage", "status": "unknown"}]}
        original = copy.deepcopy(validation)
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["category"], "direct_passed")
        self.assertEqual(evidence["direct"], {"total": 1, "passed": 1, "failed": 0, "inconclusive": 0})
        self.assertEqual(evidence["coverage"], "limited")
        self.assertEqual(evidence["count_unit"], "check_records")
        self.assertEqual(validation, original)
        validation.update(status="verified", obligations=[{"kind": "declared_check", "status": "verified"}])
        self.assertEqual(evidence_summary(validation)["coverage"], "declared_checks_only")
        validation["checks"].append(self.passed("pending", status="not_run", candidate_status="not_run"))
        self.assertEqual(evidence_summary(validation)["category"], "direct_partial")
        self.assertEqual(evidence_summary(validation)["coverage"], "limited")

    def test_mixed_related_evidence_never_propagates_pass_or_failure(self):
        validation = {"status": "unknown", "checks": [], "related_checks": [
            self.passed(), self.passed("broken", status="regressed", candidate_status="failed"),
        ], "context": {"status": "failed"}}
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["category"], "related_passed")
        self.assertEqual(evidence["related"], {"total": 2, "passed": 1, "failed": 1, "inconclusive": 0})
        self.assertEqual(evidence["direct"]["total"], 0)
        self.assertEqual(validation["status"], "unknown")
        validation["related_checks"].pop(0)
        self.assertEqual(evidence_summary(validation)["category"], "related_only")
        validation["related_checks"] = []
        self.assertEqual(evidence_summary(validation)["category"], "unverified")
        self.assertEqual(evidence_summary(validation)["coverage"], "not_established")

    def test_direct_failures_dominate_while_related_failures_do_not_override_direct_passes(self):
        validation = {"status": "failed", "checks": [self.passed()], "related_checks": [self.passed("other")]}
        self.assertEqual(evidence_summary(validation)["category"], "failed")
        validation.update(status="verified", related_checks=[self.passed("other", status="regressed", candidate_status="failed")])
        self.assertEqual(evidence_summary(validation)["category"], "direct_passed")
        validation["checks"].append(self.passed("direct failure", status="regressed", candidate_status="failed"))
        self.assertEqual(evidence_summary(validation)["category"], "failed")
        validation["status"] = "retired"
        self.assertEqual(evidence_summary(validation)["category"], "retired")
        self.assertEqual(evidence_summary(validation)["coverage"], "not_established")

    def test_baseline_failures_timeouts_unresolved_adaptation_and_unknown_comparisons_are_inconclusive(self):
        variants = [
            {"baseline_status": "failed", "status": "fixed_baseline_failure"},
            {"baseline_status": "failed", "status": "failed", "candidate_status": "failed"},
            {"baseline_status": "not_run", "status": "regressed", "candidate_status": "failed"},
            {"baseline_status": "failed"}, {"candidate_status": "timeout"},
            {"scope": "needs_adaptation"}, {"scope": "retired"},
            {"status": "unknown"}, {"status": "unverified"}, {"status": None},
        ]
        for change in variants:
            with self.subTest(change=change):
                evidence = evidence_summary({"status": "unknown", "checks": [self.passed(**change)]})
                self.assertEqual(evidence["category"], "unverified")
                self.assertEqual(evidence["direct"]["passed"], 0)
                self.assertEqual(evidence["direct"]["inconclusive"], 1)

    def test_check_identity_deduplicates_direct_related_and_aggregate_copies(self):
        direct = self.passed(evidence_id="observation-1")
        related = self.passed("related", evidence_id="observation-2")
        validation = {"status": "partial", "checks": [direct, copy.deepcopy(direct)],
                      "related_checks": [copy.deepcopy(direct), {**direct, "name": "alias"}, related],
                      "context": {"checks": [self.passed("alias"), copy.deepcopy(related)]}}
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["direct"]["total"], 1)
        self.assertEqual(evidence["related"]["total"], 1)
        self.assertEqual(evidence["related"]["passed"], 1)
        validation["checks"].append({**direct, "candidate_status": "not_run", "status": "not_run"})
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["direct"]["total"], 1)
        self.assertEqual(evidence["direct"]["passed"], 0)
        self.assertEqual(evidence["direct"]["inconclusive"], 1)
        self.assertIn(evidence["category"], EVIDENCE_CATEGORIES)

    def test_explicit_related_records_replace_legacy_aggregate_groups_even_when_empty(self):
        validation = {"status": "unknown", "related_checks": [self.passed("test::case")],
                      "context": {"checks": [self.passed("test-file group")]}}
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["related"]["total"], 1)
        self.assertEqual(evidence["category"], "related_passed")
        validation["related_checks"] = []
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["related"]["total"], 0)
        self.assertEqual(evidence["category"], "unverified")
        del validation["related_checks"]
        evidence = evidence_summary(validation)
        self.assertEqual(evidence["related"]["total"], 1)
        self.assertEqual(evidence["category"], "related_passed")

    def test_a_pinned_check_targets_nothing_unless_the_report_maps_it(self):
        # Kept without knockout evidence: no later knockout, run or not, makes it its leaf's own verdict.
        checks = [{"name": "kept", "capabilities": ["core"], "role": "contract", "pinned": True},
                  {"name": "plain", "capabilities": ["core"], "role": "contract"}]
        known, unattributed = {"core"}, {"target_capabilities": [], "attribution": "unattributed"}
        for knockouts in (None, {"kept": {"core": "behavior"}, "plain": {"core": "behavior"}}):
            found = check_attribution(checks, known, knockouts=knockouts)
            self.assertEqual((found["kept"], found["plain"]["target_capabilities"]), (unattributed, ["core"]))
        self.assertEqual(check_attribution(checks, known, {"kept": ["core"]})["kept"]["attribution"], "report_mapping")

    def test_shared_explicit_targets_are_retained_without_expanding_declared_scope(self):
        checks = [{"name": "integration", "capabilities": ["core", "helper"]}]
        known = {"root", "core", "helper"}
        self.assertEqual(check_attribution(checks, known)["integration"]["target_capabilities"], [])
        targets = check_attribution(checks, known, {"integration": ["helper", "core"]})
        self.assertEqual(targets["integration"], {
            "target_capabilities": ["core", "helper"], "attribution": "report_mapping",
        })
        with self.assertRaisesRegex(ValueError, "subset"):
            check_attribution(checks, known, {"integration": ["root"]})

    def test_direct_pass_with_missing_coverage_remains_partial(self):
        checks = [{"name": "unit", "target_capabilities": ["core"], "scope": "retained",
                   "baseline_status": "passed", "candidate_status": "passed"}]
        obligations = [{"kind": "declared_check", "check": "unit", "status": "verified"},
                       {"kind": "coverage", "status": "unknown"}]
        self.assertEqual(local_validation("core", True, checks, obligations)["status"], "partial")

    def test_adaptation_for_another_target_does_not_verify_original_target(self):
        checks = [
            {"name": "original", "target_capabilities": ["core"], "scope": "needs_adaptation",
             "baseline_status": "passed", "candidate_status": "not_run"},
            {"name": "adapted", "target_capabilities": ["helper"], "scope": "retained",
             "baseline_status": "passed", "candidate_status": "passed"},
        ]
        obligations = [{"kind": "adapted_scope", "check": "original", "status": "verified", "verified_by": "adapted"}]
        original = copy.deepcopy(obligations)
        local = local_validation("core", True, checks, obligations)
        self.assertEqual(local["status"], "unknown")
        self.assertEqual(local["obligations"][0]["status"], "unknown")
        self.assertFalse(local["executed"])
        self.assertEqual(obligations, original)
        checks[1]["target_capabilities"].append("core")
        self.assertEqual(local_validation("core", True, checks, obligations)["status"], "verified")

    def test_only_descendant_obligations_never_create_local_green(self):
        local = local_validation("root", True, [], [{"kind": "retained_child", "status": "verified"}])
        self.assertEqual(local["status"], "unknown")
        self.assertFalse(local["executed"])
        self.assertEqual(local["baseline_status"], "not_run")


if __name__ == "__main__":
    unittest.main()
