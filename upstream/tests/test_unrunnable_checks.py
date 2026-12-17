# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Change 4.7: checks that cannot be executed where a job's checks run stop it as its freeze starts.

A check may declare the GPUs it needs. Where the job's checks run on a machine without one, the
job waits for its owner before it has created or spent anything, instead of being refused when
submitted or failing those checks in every comparison. The owner excludes them, and the job runs
without them (they run on neither side and are listed as no criteria), or runs the job elsewhere."""
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import check_executor, execution


class UnrunnableChecksTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def job(self):
        """A job one of whose checks needs a GPU, on a machine without one."""
        self.manifest["checks"].append({"name": "render-on-gpu", "capabilities": ["core"], "compare": "exit", "gpus": 1,
                                        "argv": [sys.executable, "-B", "-c", "raise SystemExit(0)"]})
        self.write_runner()
        absent = patch.object(check_executor, "gpu_here", return_value=False)
        absent.start()
        self.addCleanup(absent.stop)
        controller = self.controller()
        job, config = self.direct_job(controller)
        return controller, job, config

    def test_the_job_stops_as_its_freeze_starts_before_anything_is_created(self):
        controller, job, config = self.job()
        # Without the variable the test runner sets: the job is kept local by the rule for a job under the
        # temporary directory, whose reason ends with that directory's path.
        with unittest.mock.patch.dict(os.environ), \
                self.assertRaisesRegex(execution.ChecksUnrunnable, "1 of this job's checks need a GPU") as stopped:
            os.environ.pop(check_executor.ENVIRONMENT, None)
            execution._pipeline(config)
        # What the owner is told goes into the public record: it names no path.
        self.assertIn("kept under the temporary directory: <path>", str(stopped.exception))
        self.assertNotIn(str(self.base), str(stopped.exception))
        # The job stopped in its freeze, after it said where its checks run: the pages show the wait there.
        events = [event["phase"] for event in json.loads(self.private(job, "public.json").read_text())["events"]]
        self.assertEqual(events[-1], "preparing")
        self.assertFalse(self.private(job, "worktree").exists())        # no worktree,
        self.assertFalse(self.private(job, "runner-entered").exists())  # no author call,
        self.assertFalse(self.private(job, "checkpoint.json").exists())
        self.assertFalse(self.private(job, check_executor.STATE).exists())  # and nothing decided: a resume looks again
        found = json.loads(self.private(job, execution.UNRUNNABLE).read_text())
        self.assertEqual((found["checks"], found["needs"], found["excluded"]), (["render-on-gpu"], "gpu", False))
        # A plain resume looks again: on a machine that now has a GPU the check runs like any other.
        with patch.object(check_executor, "gpu_here", return_value=True):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        report = json.loads(self.private(job, "verification.json").read_text())
        gpu = next(check for check in report["checks"] if check["name"] == "render-on-gpu")
        self.assertEqual((gpu["baseline"]["status"], gpu["current"]["status"], gpu["status"]), ("passed",) * 3)
        self.assertEqual(report["not_criteria"], [])
        self.assertFalse(self.private(job, execution.UNRUNNABLE).exists())

    def test_the_owner_excludes_them_and_the_job_runs_without_them_and_says_so(self):
        controller, job, config = self.job()
        with self.assertRaises(execution.ChecksUnrunnable):
            execution._pipeline(config)
        config = {**config, "exclude_unrunnable_checks": True}  # what a resume with exclude_unrunnable saves
        execution._save(self.private(job, "config.json"), config)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 1)  # accepted at once, on the check that can run
        report = json.loads(self.private(job, "verification.json").read_text())
        gpu = next(check for check in report["checks"] if check["name"] == "render-on-gpu")
        # It ran on neither side, and says why; it is no criterion and never a pass.
        self.assertEqual([(gpu[side]["status"], gpu[side]["reason"]) for side in ("baseline", "current")],
                         [("not_run", check_executor.EXCLUDED)] * 2)
        self.assertEqual((gpu["status"], gpu["criterion"]), ("unverified", False))
        self.assertEqual(report["status"], "checks_passed")
        self.assertEqual(report["not_criteria"], [{"name": "render-on-gpu", "reason": "excluded_cannot_run_here"}])
        self.assertEqual(result["result"]["not_criteria"],
                         {"checks": 1, "by_reason": {"excluded_cannot_run_here": ["check-2"]}})
        self.assertNotIn("render-on-gpu", json.dumps(result))  # the public record names no check
        self.assertTrue(json.loads(self.private(job, execution.UNRUNNABLE).read_text())["excluded"])
        # The job stays its owner's: the decision is the job's, not a change of the owner's settings.
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        self.assertEqual(loaded._profile, controller._profile)

    def test_a_resume_takes_the_owners_decision_only_from_a_job_that_waits_for_it(self):
        controller, job, config = self.job()
        with self.assertRaisesRegex(ValueError, "does not wait for a decision"):
            controller.resume(job["job_id"], exclude_unrunnable=True)  # the job has not stopped for it
        directory = self.private(job, ".")
        execution._update_public(directory, lambda record: execution._paused(
            record, "waiting", waits_for="checks_unrunnable"))
        waiting = controller.status(job["job_id"])
        self.assertEqual((waiting["status"], waiting["pause"]["reason"], waiting["actions"]),
                         ("paused", "checks_unrunnable", ["cancel", "resume"]))
        with patch.object(controller, "_launch"):
            resumed = controller.resume(job["job_id"], exclude_unrunnable=True)  # no checkpoint is asked for
        self.assertEqual(resumed["status"], "queued")
        self.assertNotIn("waits_for", resumed)
        self.assertTrue(json.loads(self.private(job, "config.json").read_text())["exclude_unrunnable_checks"])


class WaitingWorkerTests(unittest.TestCase):
    synthetic_worker = __import__("test_execution_control").ExecutionControlTests.synthetic_worker

    def test_the_worker_leaves_such_a_job_paused_without_a_checkpoint_and_names_no_check(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        directory = self.synthetic_worker()
        stopped = execution.ChecksUnrunnable("2 of this job's checks need a GPU and none can be used: its checks run "
                                             "on this machine (configured), which has no GPU")
        with patch.object(execution, "_pipeline", side_effect=stopped), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        record = json.loads((directory / "public.json").read_text())
        self.assertEqual((record["status"], record["waits_for"], record["resume_available"]),
                         ("paused", "checks_unrunnable", True))
        message = record["events"][-1]["message"]
        for expected in ("2 of this job's checks need a GPU", "job-resume --exclude-unrunnable", "no criteria",
                         execution.UNRUNNABLE):
            self.assertIn(expected, message)
        self.assertNotIn("error", record)


if __name__ == "__main__":
    unittest.main()
