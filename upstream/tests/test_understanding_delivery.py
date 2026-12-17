# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The offline delivery example on a bound manifest must distinguish behavior and installation."""
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/run_understanding_delivery_demo.py"
SPEC = importlib.util.spec_from_file_location("understanding_delivery_demo", EXAMPLE)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


class UnderstandingDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-delivery-test-")
        cls.addClassCleanup(temporary.cleanup)
        cls.summary = demo.run_demo(Path(temporary.name) / "demo")

    def records(self, scenario):
        observation = self.summary["scenarios"][scenario]
        return observation, json.loads(Path(observation["report"]).read_text())

    def html_verification(self, observation):
        html = Path(observation["html"]).read_text()
        payload = re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertIsNotNone(payload, "Delivery HTML must contain the actual evidence payload")
        return json.loads(payload.group(1))["verification"]

    def test_the_demo_binds_the_recorded_index_and_runs_no_indexer(self):
        self.assertEqual(self.summary["demo_status"], "expected_outcomes_observed")
        self.assertTrue(self.summary["recorded_structure_index_fixture"])
        self.assertFalse(self.summary["indexer_or_model_executed"])
        observation, report = self.records("success")
        understanding = observation["understanding"]
        self.assertEqual((understanding["provider"], understanding["tool"]),
                         ("codegraph", {"version": "1.6.4", "extraction_version": "29"}))
        self.assertTrue(understanding["related_pairs"])
        self.assertEqual(understanding["coverage"]["unindexed_source_files"], 1)  # the shell script
        # The frozen plan carries the block; the binding report stays a file of its own beside the evidence.
        block = report["verification"]["plan"]["understanding"]
        self.assertEqual((block["schema_version"], block["review_status"], block["behavior_verified"]),
                         (2, "owner_reviewed", False))
        self.assertEqual([[item["source"], item["target"]] for item in block["relations"]], understanding["related_pairs"])
        binding = json.loads(Path(observation["binding_report"]).read_text())
        self.assertEqual(set(binding["sites"]), {a + " -> " + b for a, b in understanding["related_pairs"]})
        self.assertNotIn("sites", json.dumps(block))

    def test_reviewed_scope_preserves_frozen_behavior_and_installs_actual_candidate(self):
        observation, report = self.records("success")
        self.assertEqual(report["status"], "checks_passed")
        self.assertEqual(report["budget_status"], "met")
        size = observation["actual_size"]
        self.assertEqual(size["metric"], "tokens")
        self.assertEqual(size["target_percent"], demo.RETAIN)
        self.assertLessEqual(size["total_tokens"], size["target_tokens"])
        self.assertEqual(size["tokenizer"]["encoding"], "cl100k_base")
        self.assertEqual(size, report["verification"]["actual_size"])
        self.assertEqual(set(observation["retained_files"]), set(demo.RETAINED))
        root = Path(self.summary["workspace"]) / "success"
        for name in demo.REMOVED:
            self.assertFalse((root / name).exists(), name)
        readiness = json.loads(Path(observation["readiness"]).read_text())
        self.assertEqual(readiness["status"], "ready")
        self.assertGreaterEqual(len(observation["output_comparisons"]), 2)
        for check in observation["output_comparisons"]:
            self.assertEqual(check["original_stdout_sha256"], check["candidate_stdout_sha256"])
        installed = report["installation"]
        self.assertEqual(installed["status"], "passed")
        self.assertTrue(installed["source_and_contract_unchanged"])
        self.assertEqual(installed["candidate_source_sha256"], report["candidate_source_sha256"])
        self.assertEqual(installed["git_head"], observation["candidate_commit"])
        self.assertEqual([step["status"] for step in observation["installation_steps"]], ["passed"] * 3)
        self.assertEqual(installed["results"][2]["runtime"]["status"], "passed")
        self.assertEqual(self.html_verification(observation)["installation_evidence"]["status"], "passed")

    def test_exit_zero_changed_output_cannot_be_hidden_by_successful_installation(self):
        observation, report = self.records("behavior-regression")
        self.assertEqual(report["status"], "regressed")
        self.assertEqual(report["installation"]["status"], "passed")
        self.assertTrue(observation["exit_zero_output_regression_detected"])
        changed = [check for check in report["verification"]["checks"] if check["status"] == "regressed"]
        self.assertTrue(changed)
        for check in changed:
            # The command still exits with zero; only the frozen output comparison catches the change.
            self.assertEqual(check["current"]["exit_code"], 0)
            self.assertNotEqual(check["baseline"]["stdout_sha256"], check["current"]["stdout_sha256"])
        self.assertTrue(any(check["status"] == "passed" for check in report["verification"]["checks"]))
        self.assertEqual(self.html_verification(observation)["status"], "regressed")

    def test_real_missing_wheel_failure_is_not_a_passing_delivery(self):
        observation, report = self.records("installation-failure")
        self.assertEqual(report["verification"]["status"], "checks_passed")
        self.assertEqual(report["status"], "unverified")
        self.assertEqual(report["delivery"]["installation_status"], "failed")
        self.assertTrue(observation["missing_wheel_installation_failed"])
        build, install, smoke = report["installation"]["results"]
        self.assertEqual(build["status"], "passed")
        self.assertEqual(install["status"], "failed")
        self.assertNotEqual(install["exit_code"], 0)
        self.assertIn("missing-1.0.0-py3-none-any.whl", install["stderr"])
        self.assertEqual(smoke["status"], "not_run")
        self.assertEqual(smoke["reason"], "previous_installation_step_failed")
        self.assertTrue(report["installation"]["source_and_contract_unchanged"])
        self.assertEqual(self.html_verification(observation)["installation_evidence"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
