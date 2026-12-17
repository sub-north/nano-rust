# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured soft targets never replace behavior, installation or task acceptance."""
import json
import subprocess
import unittest
from pathlib import Path

import test_execution as fixture
import test_execution_installation as installation
import test_auto_repair as repair
from nanolize.rewrite_policy import size_target_allows_delivery


class AutomaticSizingTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    writer = repair.AutomaticRepairTests.writer
    installation_checks = installation.ExecutionInstallationTests.installation_checks
    remote = installation.ExecutionInstallationTests.remote
    good = repair.AutomaticRepairTests.good
    bad = repair.AutomaticRepairTests.bad
    large = repair.AutomaticRepairTests.large

    def test_repair_above_target_passes_installs_publishes_and_stops(self):
        self.writer([self.bad, self.large, self.good])
        remote = self.remote()
        controller = self.controller(max_attempts=3, max_optimization_attempts=3,
            installation_checks=self.installation_checks(), publish_remote="authorized")
        job = self.wait(controller, controller.submit(self.selection(controller), "repair-growth"))
        self.assertEqual(job["status"], "succeeded", job)
        result = job["result"]
        self.assertEqual(result["budget_status"], "unmet")
        self.assertEqual(result["size_target_policy"], "advisory")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["rewrite_progress"]["optimization_attempts"], 0)
        self.assertEqual(result["rewrite_progress"]["repair_attempts"], 1)
        self.assertEqual(result["publication_status"], "published")
        self.assertEqual(result["installation"]["status"], "passed")
        self.assertEqual(self.private(job, "count").read_text(), "2")
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), self.large)
        verification = json.loads(self.private(job, "verification.json").read_text())
        self.assertEqual(verification["status"], "checks_passed")
        self.assertEqual(verification["selection"]["removed"], ["extra"])
        self.assertGreater(verification["actual_size"]["retained_percent"], 50)
        published = subprocess.check_output(["git", "--git-dir", str(remote), "rev-parse",
            "refs/heads/" + job["branch"]], text=True).strip()
        self.assertEqual(published, verification["candidate_git_head"])
        receipt = json.loads(self.private(job, "report-site.json").read_text())
        graph = json.loads((Path(receipt["site_dir"]) / "data.json").read_text())
        self.assertEqual(graph["summary"]["code_size"]["budget_status"], "unmet")
        self.assertEqual(graph["summary"]["code_size"]["target_policy"], "advisory")
        self.assert_original_unchanged()

    def test_unresolved_behavior_stops_at_the_configured_limit(self):
        self.writer([self.bad])
        controller = self.controller(max_attempts=2)
        job = self.wait(controller, controller.submit(self.selection(controller), "bounded-failure"))
        # Both rounds fail alike: the first (the best) is restored without an author call and delivered.
        self.assertEqual(job["status"], "delivered_with_failures", job)
        self.assertEqual(job["result"]["attempts"], 3)
        self.assertEqual(job["result"]["repair"]["reason"], "attempt_limit_reached")
        self.assertEqual(job["result"]["verification_status"], "regressed")
        self.assertFalse(job["resume_available"])

    def test_a_measured_miss_is_delivered_but_a_missing_measurement_is_not(self):
        report = {"budget_status": "unmet", "plan": {"mode": "rewrite", "source_budget": {"policy": "advisory"}}}
        self.assertTrue(size_target_allows_delivery(report))
        report["budget_status"] = "unverified"
        self.assertFalse(size_target_allows_delivery(report))
