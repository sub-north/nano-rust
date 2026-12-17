# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live rewrites count configuration even when the measured size target is advisory."""

import json
import sys
import unittest

import test_execution as fixture

from nanolize import execution


class ExecutionTokenBudgetTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private

    def test_live_budget_counts_large_single_line_configuration(self):
        self.runner.write_text(self.runner.read_text() +
            "(root/'runtime.json').write_text(json.dumps({'operations': list(range(2000))}))\n")
        controller = self.controller(max_attempts=1)
        job = self.wait(controller, controller.submit(self.selection(controller), "config-budget"))
        report = json.loads(self.private(job, "verification.json").read_text())
        self.assertEqual(report["status"], "checks_passed")
        self.assertEqual(job["status"], "completed_with_gaps")  # Installation was not configured.
        self.assertEqual(job["result"]["size_target_policy"], "advisory")
        self.assertEqual(job["result"]["rewrite_progress"]["optimization_attempts"], 0)
        self.assertEqual(job["result"]["budget_status"], "unmet")
        size = job["result"]["size"]
        self.assertEqual(size["metric"], "tokens")
        self.assertEqual(size["tokenizer"], controller.plan["baseline"]["tokenizer"])
        self.assertGreater(size["configuration_tokens"], size["baseline_tokens"])
        self.assertGreater(size["total_tokens"], size["target_tokens"])
        self.assertLess(size["source_lines"], size["baseline_source_lines"])

    def test_new_untracked_config_invalidates_review_before_launch(self):
        controller = self.controller(max_attempts=1)
        (self.root / "runtime.json").write_text('{"limit": 10}\n')
        with self.assertRaisesRegex(execution.SourceVersionChanged, "token inventory"):
            controller.submit(self.selection(controller), "changed-config")
        self.assertFalse((self.state / "jobs").exists() and
                         any((self.state / "jobs").glob("*/authoring")))

    def test_preparation_cannot_inflate_original_configuration_budget(self):
        prepare = [{"name": "inflate", "argv": [sys.executable, "-c",
            "from pathlib import Path; Path('runtime.json').write_text('{\"limit\": 10}')"]}]
        controller = self.controller(max_attempts=1, prepare_checks=prepare)
        job = self.wait(controller, controller.submit(self.selection(controller), "prepare-config"))
        self.assertEqual(job["status"], "failed", job)
        failure = self.private(job, "failure.json").read_text()
        self.assertIn("token budget", failure)
        self.assertFalse(self.private(job, "runner-entered").exists())


if __name__ == "__main__":
    unittest.main()
