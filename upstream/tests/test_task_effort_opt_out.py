# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A selection names what is kept and nothing of a task assessment, and a job freezes the selection it got.

task_effort_enabled is refused like any unknown field of a selection, before a job exists, and a
controller takes no task_effort settings. A rewrite job runs its behavior comparison, the owner's
checks and the installation, can publish, and holds no record, event or result of an assessment.
"""

import copy
import json
import subprocess
import sys
import unittest

import test_execution_installation as installation_fixture
import test_rewrite_execution as fixture
from nanolize import execution
from nanolize.modes import validate_selection


class SelectionFieldTests(unittest.TestCase):
    def test_a_schema3_selection_holds_its_five_fields_and_no_task_assessment_choice(self):
        choice = {"schema_version": 3, "manifest_sha256": "a" * 64,
                  "retain_percent": 50, "locked": [], "excluded": []}
        self.assertEqual(validate_selection(choice), "rewrite")
        for flag in (False, True, None, 0, 1, "false", [], {}):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Invalid selection fields for schema_version"):
                validate_selection({**choice, "task_effort_enabled": flag})
        for changed in ({"runner_argv": ["untrusted"]}, {"task_effort": {"enabled": False}},
                        {"schema_version": 1, "task_effort_enabled": False},
                        {"schema_version": 2, "mode": "rewrite", "task_effort_enabled": False}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_selection({**choice, **changed})


class TaskEffortSelectionTests(unittest.TestCase):
    """Whole rewrite jobs of a selection: none of them assesses a task, and none can be asked to."""

    setUp = fixture.RewriteExecutionTests.setUp
    git = fixture.RewriteExecutionTests.git
    wait = fixture.RewriteExecutionTests.wait
    private = fixture.RewriteExecutionTests.private
    write_runner = fixture.RewriteExecutionTests.write_runner
    controller = fixture.RewriteExecutionTests.controller
    selection = fixture.RewriteExecutionTests.selection
    assert_original_unchanged = fixture.RewriteExecutionTests.assert_original_unchanged
    installation_checks = installation_fixture.ExecutionInstallationTests.installation_checks

    def assert_no_task_assessment(self, job):
        """The job froze its baseline and ran the owner's checks, and holds nothing of a task assessment:
        no record, no event and no result."""
        self.assertFalse(self.private(job, "task-effort").exists())
        self.assertFalse(self.private(job, "task-effort-baseline.json").exists())
        phases = {event["phase"] for event in job["events"]}
        self.assertFalse(any(phase.startswith("task_effort") for phase in phases), phases)
        self.assertIn("baseline", phases)
        self.assertIn("candidate_checks", phases)
        self.assertNotIn("task_effort", job["result"])
        self.assertNotIn("task_effort_enabled", job)

    def test_a_job_runs_behavior_and_installation_can_publish_and_freezes_its_selection(self):
        remote = self.base / "published.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "results", str(remote))
        controller = self.controller(max_attempts=1, publish_remote="results",
            installation_python=sys.executable, installation_checks=self.installation_checks(),
            candidate_checks=[{"name": "candidate-contract", "argv": [sys.executable, "-B", "-c",
                "from core import read; assert read({'x':False}, 'x', 9) is False"]}])
        self.assertNotIn("task_effort", controller._config)
        choice = self.selection(controller)
        job = self.wait(controller, controller.submit(choice, "publish"))
        failure = self.private(job, "failure.json")
        self.assertEqual(job["status"], "succeeded", failure.read_text() if failure.exists() else job)
        self.assertEqual(job["result"]["publication_status"], "published")
        self.assertEqual(job["result"]["attempts"], 1)
        self.assertEqual(job["result"]["installation"]["status"], "passed")
        self.assertEqual(job["result"]["budget_status"], "met")
        candidate_checks = json.loads(self.private(job, "candidate-checks.json").read_text())
        self.assertTrue(candidate_checks["all_passed"])
        self.assert_no_task_assessment(job)
        report = json.loads(self.private(job, "verification.json").read_text())
        self.assertEqual(report["status"], "checks_passed")
        self.assertTrue(all(row["status"] == "passed" for row in report["checks"]))
        self.assertTrue(report["obligation_ledger"]["summary"]["complete"])
        self.assertNotIn("task_effort", report)
        config = json.loads(self.private(job, "config.json").read_text())
        self.assertNotIn("task_effort", config)
        self.assertEqual(sorted(config["selection"]), sorted(choice))  # the five fields, and no other
        # The same selection under its key is the same job; another selection under that key is a conflict.
        self.assertEqual(controller.submit(choice, "publish")["job_id"], job["job_id"])
        with self.assertRaises(execution.IdempotencyConflict):
            controller.submit({**choice, "excluded": ["extra"]}, "publish")
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        self.assertEqual(loaded._profile, controller._profile)
        self.assertNotIn("task_effort", loaded._config)
        _, saved = loaded._job(job["job_id"])
        self.assertEqual(saved["selection"], config["selection"])
        execution._validate_checkpoint(saved)
        self.assertEqual(loaded.resume(job["job_id"])["status"], "succeeded")
        # The checkpoint binds the selection as it was saved: a field put into it afterwards is not that selection.
        changed = copy.deepcopy(saved)
        changed["selection"]["task_effort_enabled"] = True
        with self.assertRaisesRegex(ValueError, "selection_sha256"):
            execution._validate_checkpoint(changed)
        self.assert_original_unchanged()

    def test_a_behavior_regression_at_the_attempt_limit_is_delivered_with_its_failures(self):
        self.write_runner(regression=True)
        controller = self.controller(max_attempts=1)
        job = self.wait(controller, controller.submit(self.selection(controller), "bad-behavior"))
        self.assertEqual(job["status"], "delivered_with_failures", job)  # the attempt limit stops repair
        self.assert_no_task_assessment(job)
        report = json.loads(self.private(job, "verification.json").read_text())
        self.assertTrue(any(row["status"] in {"failed", "regressed"} for row in report["checks"]))
        self.assert_original_unchanged()

    def test_neither_a_controller_nor_a_selection_can_ask_for_a_task_assessment(self):
        with self.assertRaisesRegex(TypeError, "task_effort"):
            self.controller(task_effort={"enabled": False})
        controller = self.controller()
        for flag in (True, False, None, 0, 1, "false", {}):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Invalid selection fields for schema_version"):
                controller.submit({**self.selection(controller), "task_effort_enabled": flag}, "enable")
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
