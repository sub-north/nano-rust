# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repair, cancellation, budgets and stage recovery against real offline worktree jobs.

Covers crash-consistent checkpoints, refused and allowed resumes, the active-time
job budget, rollback after a failed optimization, the resource watchdog and
locked public status updates. No model, network or real scheduler is used.
"""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

import test_execution as fixture
from test_execution import GOOD, Crash, crash_once, nth
from nanolize import execution, rewrite_stages
from nanolize.execution_backends import LocalBackend
from nanolize.job_tools import read_state
from nanolize.strategies import advice


class ExecutionControlTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    read = fixture.ExecutionTests.read
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged

    def test_bounded_repair_receives_trusted_feedback_and_reuses_original(self):
        self.runner.write_text(
            "from pathlib import Path\nimport json,sys\n"
            "root,job=map(Path,sys.argv[1:3]); prompt=sys.stdin.read()\n"
            "counter=job/'count'; n=int(counter.read_text())+1 if counter.exists() else 1; counter.write_text(str(n))\n"
            "(job/('prompt-'+str(n))).write_text(prompt)\n"
            "body='def read(config, key, default):\\n    return config.get(key) or default\\n' if n==1 else 'def read(config, key, default):\\n    return config.get(key, default)\\n'\n"
            "(root/'core.py').write_text(body); (root/'extra.py').unlink(missing_ok=True)\n"
        )
        controller = self.controller(max_attempts=3)
        job = controller.submit(self.selection(controller), "repair")
        result = self.wait(controller, job)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["attempts"], 2)
        self.assertEqual(self.private(job, "count").read_text(), "2")
        feedback = json.loads(self.private(job, "attempts/1/feedback.json").read_text())
        self.assertTrue(feedback["failed_checks"])
        self.assertIn("feedback.json", self.private(job, "prompt-2").read_text())
        checkpoints = [json.loads(p.read_text()) for p in self.private(job, "checkpoints").glob("*.json")]
        frozen = [p for p in checkpoints if p["phase"] == "frozen"]
        self.assertEqual(len(frozen), 2)
        # Nothing stands between the seal and an author call: no checkpoint waits for a task benchmark.
        self.assertFalse(any("task_effort_preparation" in p["progress"] for p in checkpoints))
        self.assertTrue(all(p["frozen_hashes"] == frozen[0]["frozen_hashes"] for p in checkpoints))
        self.assert_original_unchanged()

    def test_attempt_limit_retains_failed_evidence_without_publication(self):
        self.write_runner("regression")
        # The fixed fixture runner removes the optional file only on its first call.
        self.runner.write_text(self.runner.read_text().replace(".unlink()", ".unlink(missing_ok=True)"))
        controller = self.controller(max_attempts=2)
        result = self.wait(controller, controller.submit(self.selection(controller), "limit"))
        # Both rounds fail alike: repair stops at the limit and the first is restored and delivered.
        self.assertEqual(result["status"], "delivered_with_failures")
        self.assertEqual((result["attempt"], result["result"]["publication_status"]), (3, "not_requested"))
        self.assertTrue(self.private(result, "attempts/2/verification.json").exists())
        self.assert_original_unchanged()

    def test_total_budget_interrupts_a_running_agent_and_retains_checkpoint(self):
        # The budget leaves the agent time to start on any machine. (With two seconds, a slow machine
        # spent them on the freeze and never reached the agent, so the job failed with no checkpoint;
        # a fast one reached it, and since change 5.3 such a job waits. The test passed on one and
        # failed on the other.)
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=12, runner_timeout=20)
        result = self.wait(controller, controller.submit(self.selection(controller), "time-limit"))
        self.assertTrue(self.private(result, "runner-entered").exists(), "the agent was to be running when the budget ended")
        # Change 5.3: out of time with a checkpoint and nothing accepted, the job waits for more run
        # time with all it has (before: failed).
        self.assertEqual((result["status"], result["waits_for"], result["resume_available"]),
                         ("paused", "budget_exhausted", True), result)
        self.assertTrue(self.private(result, "checkpoint.json").exists())
        self.assertTrue(self.private(result, "failure.json").exists())
        self.assert_original_unchanged()

    def test_a_stop_for_the_spent_budget_is_never_recorded_as_a_cancellation(self):
        # Before: the worker recorded whichever error surfaced first, so a deadline that the
        # controller noticed before the worker's own check ended as "cancelled" on a busy machine.
        self.write_runner(delay=20)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "budget-signal")
        self.await_file(self.private(job, "runner-entered"))
        execution._save(self.private(job, "cancel.json"), {"reason": "budget_exhausted", "requested_at": execution._now()})
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGTERM)  # arrives before the worker's next check
        result = self.wait(controller, job)
        # The job has a checkpoint, so it waits for its owner (before: failed, with no way on).
        self.assertEqual((result["status"], result["phase"], result["resume_available"], result["waits_for"]),
                         ("paused", "paused", True, "budget_exhausted"), result)
        self.assertEqual(result["pause"], {"reason": "budget_exhausted", "awaiting": []})
        self.assertNotIn("error", result)

    def test_a_job_out_of_time_is_paused_and_continues_with_what_it_had_once_time_is_added(self):
        # Change 5.3. A 300 s budget leaves no room for a repair call (600 s) once the first
        # candidate regressed. Before: that candidate was delivered with its failures.
        self.write_runner("regression")
        controller = self.controller(job_timeout=300, max_attempts=4)
        job = controller.submit(self.selection(controller), "out-of-time")
        result = self.wait(controller, job)
        self.assertEqual((result["status"], result["waits_for"], result.get("result")),
                         ("paused", "budget_exhausted", None), self.explain(result))
        self.assertIn("add run time", result["events"][-1]["message"])
        # The pages' Resume sends no extra time, so they offer none (B35); a resume with time continues it.
        self.assertEqual((result["actions"], result["resume_available"]), (["cancel"], True))
        kept = {name: self.private(job, name).read_bytes()
                for name in ("attempts/1/verification.json", "attempts/1/runner.json", "baseline.json")}
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        # A resume without what the job waits for starts nothing, and the job keeps waiting.
        with self.assertRaisesRegex(execution.JobBudgetExceeded, "add run time .* or resume with --deliver"):
            loaded.resume(job["job_id"])  # told what its pause said: the ways on that work for it
        self.assertEqual(loaded.status(job["job_id"])["status"], "paused")
        # Releasing its resources again changes nothing about the wait.
        self.assertEqual(loaded.cleanup(job["job_id"])["status"], "paused")
        self.write_runner()
        result = self.wait(loaded, loaded.resume(job["job_id"], extra_seconds=3600))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertNotIn("waits_for", result)
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 3900)
        self.assertEqual(result["result"]["attempts"], 2)  # one repair call; the first call is not made again
        for name, content in kept.items():
            self.assertEqual(self.private(job, name).read_bytes(), content, name)

    def test_a_job_out_of_time_delivers_what_it_has_when_its_owner_asks_for_it(self):
        self.write_runner("regression")
        controller = self.controller(job_timeout=300, max_attempts=4)
        job = controller.submit(self.selection(controller), "deliver-anyway")
        self.assertEqual(self.wait(controller, job)["status"], "paused")
        result = self.wait(controller, controller.resume(job["job_id"], deliver=True))
        self.assertEqual((result["status"], result["result"]["stop_reason"]),
                         ("delivered_with_failures", "time_exhausted"), self.explain(result))
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 300)

    def test_each_way_on_is_offered_and_taken_only_where_it_works(self):
        # Before: a paused job was offered --deliver also where nothing could be delivered, and a
        # resume took the option from any job and saved it without a word.
        self.write_runner("regression")
        controller = self.controller(job_timeout=300, max_attempts=4)
        job = controller.submit(self.selection(controller), "ways-on")
        paused = self.wait(controller, job)
        self.assertEqual((paused["status"], paused["waits_for"]), ("paused", "budget_exhausted"))
        self.assertIn("--deliver", paused["events"][-1]["message"])  # a verified candidate, and time for its delivery
        directory, path = self.private(job, "."), self.private(job, "config.json")
        config = json.loads(path.read_text())
        self.assertTrue(execution._verified_candidate(config))
        # The same job once every second of its time is used: only more time continues it.
        path.write_text(json.dumps({**config, "consumed_before_launch": config["job_timeout"]}))
        spent = execution._budget_pause("budget_exhausted", {**config, "consumed_before_launch": config["job_timeout"]}, directory)
        self.assertTrue(spent.endswith("add run time (nanolize job-resume --add-seconds N, or extra_seconds) to continue."), spent)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaisesRegex(execution.JobBudgetExceeded, "needs run time as well"):
            loaded.resume(job["job_id"], deliver=True)
        self.assertEqual(loaded.status(job["job_id"])["status"], "paused")
        self.assertNotIn("deliver_at_budget", json.loads(path.read_text()))  # a refused resume saves nothing
        path.write_text(json.dumps(config))
        # A job that waits for something else takes no --deliver.
        execution._update_public(directory, lambda record: execution._paused(record, "held"))
        with self.assertRaisesRegex(ValueError, "waits for more run time or tokens"):
            loaded.resume(job["job_id"], deliver=True)
        # A job that verified nothing has nothing to deliver, and is not told otherwise.
        fresh = self.controller(job_timeout=300)
        other, unverified = self.direct_job(fresh, "nothing-verified")
        self.assertFalse(execution._verified_candidate(unverified))
        told = execution._budget_pause("token_budget_exhausted", unverified, self.private(other, "."))
        self.assertIn("add tokens (nanolize job-resume --add-tokens N, or extra_tokens) to continue. No candidate was verified yet", told)
        self.assertNotIn("--deliver", told)
        execution._update_public(self.private(other, "."), lambda record: execution._paused(
            record, "waiting", waits_for="token_budget_exhausted"))
        with self.assertRaisesRegex(ValueError, "No candidate of this job was verified yet"):
            fresh.resume(other["job_id"], deliver=True)

    def test_a_job_the_hard_time_limit_stopped_waits_whichever_side_settles_its_record_first(self):
        # The worker settles such a job as paused. When the owner's side sees the spent budget
        # first (a status poll, a cleanup), it settles it the same way (before: failed, and the
        # pages then showed the pause under the delivery stage).
        self.write_runner(delay=20)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "settled-here")
        self.await_file(self.private(job, "runner-entered"))
        self.assertEqual(self.cancel(controller, job)["status"], "cancelled")  # the worker is gone; a checkpoint stays
        directory = self.private(job, ".")
        # The record as the deadline marks it (a status poll past the deadline, _status): cancelling,
        # cleanup pending, no resume offered. (Before: a record with no resume offered was taken for
        # one whose resume was refused for good, so exactly this record ended failed.)
        execution._save(directory / "cancel.json", {"reason": "budget_exhausted", "requested_at": execution._now()})
        execution._update_public(directory, lambda record: execution._with_event(
            record, "budget_exhausted", "The total job deadline elapsed; waiting for owned compute shutdown confirmation.",
            "cancelling", cleanup_pending=True, resume_available=False))
        settled = controller.cleanup(job["job_id"])
        self.assertEqual((settled["status"], settled["waits_for"], settled["pause"]["reason"], settled["resume_available"]),
                         ("paused", "budget_exhausted", "budget_exhausted", True))
        # The deadline's own mark is the one stop on the way; cleanup adds the pause, not a failure.
        self.assertEqual([event["phase"] for event in settled["events"]].count("budget_exhausted"), 1)
        self.assertEqual(settled["events"][-1]["phase"], "paused")
        self.assertIn("add run time", settled["events"][-1]["message"])
        # A record that was settled another way stays as it is: a resume that was refused for good is
        # not revived as a wait because the spent budget's mark is still there.
        execution._refuse_resume(directory, execution.CheckpointInvalid("Checkpoint integrity changed"))
        refused = controller.status(job["job_id"])
        self.assertEqual((refused["status"], refused["resume_available"]), ("failed", False))
        again = controller.cleanup(job["job_id"])
        self.assertEqual((again["status"], again["resume_available"]), ("failed", False))

        def marked(**mark):
            """The record as the deadline marks it, cleaned up; ``mark``: what else its cancel says."""
            execution._save(directory / "cancel.json", {"reason": "budget_exhausted", "requested_at": execution._now(), **mark})
            execution._update_public(directory, lambda record: execution._with_event(
                record, "budget_exhausted", "The total job deadline elapsed; waiting for owned compute shutdown confirmation.",
                "cancelling", cleanup_pending=True, resume_available=False))
            return controller.cleanup(job["job_id"])

        # Neither does the deadline's mark turn these two into a wait while their record is still open:
        # a job whose resume was refused for good (the refusal is still on file), and one its owner
        # had cancelled before the deadline passed.
        settled = marked()
        self.assertEqual((settled["status"], settled["phase"], settled["resume_available"]), ("failed", "budget_exhausted", False))
        (directory / "resume-refusal.json").unlink()
        settled = marked(after_cancel=True)
        self.assertEqual((settled["status"], settled["phase"], settled["resume_available"]), ("failed", "budget_exhausted", False))
        self.assertEqual(marked()["status"], "paused")  # the control: with neither, it waits

    def test_a_status_poll_that_finds_the_worker_gone_and_the_time_spent_settles_the_job_as_waiting(self):
        # Before: failed, with no way on, until someone released its resources.
        self.write_runner(delay=20)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "worker-gone")
        self.await_file(self.private(job, "runner-entered"))
        self.assertEqual(self.cancel(controller, job)["status"], "cancelled")  # the worker is gone; a checkpoint stays
        directory = self.private(job, ".")
        (directory / "cancel.json").unlink(missing_ok=True)
        config = json.loads((directory / "config.json").read_text())
        (directory / "config.json").write_text(json.dumps({**config, "deadline_epoch": time.time() - 1,
                                                           "launch_generation": "f" * 32}))  # its window is over
        execution._update_public(directory, lambda record: execution._with_event(record, "refactoring", "running", "running"))
        old = time.time() - 60
        os.utime(directory / "public.json", (old, old))  # nothing wrote to its record for a minute: the worker stopped
        controller._workers.clear()
        with patch.object(controller, "_resource", return_value=None):
            found = controller.status(job["job_id"])
        self.assertEqual((found["status"], found["waits_for"], found["resume_available"]), ("paused", "budget_exhausted", True))
        self.assertIn("add run time", found["events"][-1]["message"])

    def test_a_status_poll_turns_neither_an_owners_cancel_nor_a_refused_resume_into_a_wait(self):
        # Before: the poll looked only at the spent time, so a job its owner had cancelled, and one
        # whose resume was refused for good, came back as "paused, add run time".
        self.write_runner(delay=20)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "not-a-wait")
        self.await_file(self.private(job, "runner-entered"))
        self.assertEqual(self.cancel(controller, job)["status"], "cancelled")  # the worker is gone; a checkpoint stays
        directory = self.private(job, ".")
        config = json.loads((directory / "config.json").read_text())
        (directory / "config.json").write_text(json.dumps({**config, "deadline_epoch": time.time() - 1,
                                                           "launch_generation": "f" * 32}))  # its window is over

        def polled():
            execution._update_public(directory, lambda record: execution._with_event(record, "refactoring", "running", "cancelling"))
            old = time.time() - 60
            os.utime(directory / "public.json", (old, old))  # nothing wrote to its record for a minute: the worker stopped
            controller._workers.clear()
            with patch.object(controller, "_resource", return_value=None):
                return controller.status(job["job_id"])

        self.assertNotIn("reason", json.loads((directory / "cancel.json").read_text()))  # the owner's own cancel
        found = polled()
        self.assertEqual((found["status"], found["phase"], found["resume_available"]), ("failed", "budget_exhausted", False))
        self.assertIsNone(found.get("waits_for"))
        # The deadline's cancel, and a resume that was refused for a reason no budget mends.
        execution._save(directory / "cancel.json", {"reason": "budget_exhausted", "requested_at": execution._now()})
        (directory / "resume-refusal.json").write_text(json.dumps({"type": "CheckpointInvalid", "message": "changed"}))
        found = polled()
        self.assertEqual((found["status"], found["resume_available"]), ("failed", False))
        # Refused for the spent budget alone: that is the wait.
        (directory / "resume-refusal.json").write_text(json.dumps({"type": "JobBudgetExceeded", "message": "spent"}))
        found = polled()
        self.assertEqual((found["status"], found["waits_for"], found["resume_available"]), ("paused", "budget_exhausted", True))
        # The deadline's mark over an owner's cancel that was there first: the owner's word stands.
        execution._save(directory / "cancel.json", {"reason": "budget_exhausted", "after_cancel": True, "requested_at": execution._now()})
        found = polled()
        self.assertEqual((found["status"], found["resume_available"]), ("failed", False))

    def test_a_job_whose_node_could_not_be_used_before_it_created_anything_continues_from_the_start(self):
        # Before: such a job was failed for good while its message told the owner to resume it.
        from nanolize import check_executor
        self.write_runner()
        controller = self.controller()
        job, config = self.direct_job(controller, "no-node-yet")
        unavailable = check_executor.CheckExecutorUnavailable("the batch did not start within 120 s in the queue")
        with patch.object(check_executor, "resolved", side_effect=unavailable), self.assertRaises(
                check_executor.CheckExecutorUnavailable):
            execution._pipeline(config)
        directory = self.private(job, ".")
        self.assertFalse((directory / "worktree").exists())
        events = json.loads((directory / "public.json").read_text())["events"]
        self.assertEqual((events[-1]["phase"], events[-1]["message"]),
                         ("preparing", "The job's checks were to run on a compute node, and none could be used."))
        # As its worker leaves it: paused, with nothing to validate. A resume starts it again, and it runs.
        execution._update_public(directory, lambda record: execution._paused(
            record, "waiting", waits_for="check_executor_unavailable"))
        with patch.object(controller, "_launch"):
            self.assertEqual(controller.resume(job["job_id"])["status"], "queued")
        execution._pipeline(json.loads(self.private(job, "config.json").read_text()))
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")

    def test_the_spent_budget_renames_only_a_cancellation_never_another_error_that_coincides_with_it(self):
        base = self.base
        for error, recorded in ((execution.JobCancelled("Worker interrupted"), ("failed", "budget_exhausted")),
                                # Before: an integrity error was recorded as the time or attempt budget running out.
                                (execution.CandidateChangedByChecks("files"), ("cancelled", "cancelled"))):
            with self.subTest(type(error).__name__):
                self.base = base / type(error).__name__
                self.base.mkdir()
                directory = self.synthetic_worker()

                def stopped(config):
                    execution._save(directory / "cancel.json", {"reason": "budget_exhausted",
                                                                "requested_at": execution._now()})
                    raise error
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual((record["status"], record["phase"], record["resume_available"]), (*recorded, False))
                self.assertEqual(json.loads((directory / "failure.json").read_text())["type"], type(error).__name__)

    def test_cancel_and_resume_frozen_checkpoint_restarts_only_unfinished_agent(self):
        self.write_runner(delay=20)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "cancel-frozen")
        self.assertEqual(job["actions"], ["cancel"])  # the controls the pages offer come from the record
        self.await_file(self.private(job, "runner-entered"))
        before = self.private(job, "baseline.json").read_bytes()
        # Cancellation may first report cleanup_pending while the owned process
        # group exits. Assert the terminal contract, not scheduler timing.
        cancelled = self.cancel(controller, job)
        self.assertEqual(cancelled["status"], "cancelled", cancelled)
        self.assertTrue(cancelled["resume_available"])
        self.assertEqual(cancelled["actions"], ["resume"])
        self.assertEqual(controller.cancel(job["job_id"])["actions"], ["resume"], "a late cancel keeps the controls")
        self.write_runner(delay=0)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        # Probe recovery directly: a refused resume() would stop offering this job
        # for good (see test_a_resume_that_can_never_work_stops_being_offered).
        _, config = loaded._job(job["job_id"])
        progress = self.private(job, rewrite_stages.STATE).read_bytes()
        contract = self.private(job, "authoring/.nanolize-rewrite/contract.json")
        contract_bytes = contract.read_bytes()
        contract.write_bytes(contract_bytes + b"\n")
        with self.assertRaisesRegex(ValueError, "Frozen evidence"):
            execution._recover_checkpoint(config)
        contract.write_bytes(contract_bytes)
        feedback = self.private(job, "authoring/.nanolize-rewrite/feedback.json")
        feedback.write_text('{"forged": true}')
        with self.assertRaisesRegex(ValueError, "contract, knowledge or feedback changed"):
            execution._recover_checkpoint(config)
        self.assertEqual(self.private(job, rewrite_stages.STATE).read_bytes(), progress)  # Nothing written.
        feedback.unlink()
        self.assertTrue(loaded.status(job["job_id"])["resume_available"])
        resumed = loaded.resume(job["job_id"])
        result = self.wait(loaded, resumed)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.private(job, "baseline.json").read_bytes(), before)
        self.assert_original_unchanged()

    def test_killed_worker_edited_checkpoint_releases_orphan_and_skips_agent(self):
        checks = [{"name": "delivery", "sandbox": "none", "argv": [sys.executable, "-c",  # it marks the job directory
            "from pathlib import Path; import time; p=Path('{job_dir}/delivery-once'); "
            "wait=not p.exists(); p.write_text('entered'); time.sleep(20 if wait else 0)"]}]
        controller = self.controller(candidate_checks=checks)
        job = controller.submit(self.selection(controller), "edited-crash")
        self.await_file(self.private(job, "delivery-once"))
        checkpoint = json.loads(self.private(job, "checkpoint.json").read_text())
        self.assertEqual(checkpoint["phase"], "edited")
        before = self.private(job, "runner-result.json").read_bytes()
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGKILL)
        controller._workers[job["job_id"]].wait(timeout=5)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["attempt"], 1)
        self.assertEqual(self.private(job, "runner-result.json").read_bytes(), before)
        self.assert_original_unchanged()

    def interrupt_delivery(self, job):
        """Make the record look like a worker killed while delivering a verified candidate."""
        record = self.private(job, "public.json")
        data = json.loads(record.read_text())
        data.update(status="failed", phase="failed", resume_available=True)
        record.write_text(json.dumps(data))

    def test_verified_checkpoint_delivery_is_idempotent_and_restores_the_sealed_candidate(self):
        controller = self.controller()
        job = controller.submit(self.selection(controller), "verified")
        result = self.wait(controller, job)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # A completed job is delivered again idempotently, never rerun.
        self.assertEqual(controller.resume(job["job_id"])["status"], "completed_with_gaps")
        # Simulate an interrupted delivery only after the old worker has exited.
        # A result receipt may be visible just before process shutdown completes.
        self.await_job_exit(controller, job)
        self.interrupt_delivery(job)
        before = self.private(job, "runner-result.json").read_bytes()
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        resumed = loaded.resume(job["job_id"])
        duplicate = loaded.resume(job["job_id"])
        self.assertEqual(duplicate["job_id"], resumed["job_id"])
        self.assertEqual(self.wait(loaded, resumed)["status"], "completed_with_gaps")
        self.assertEqual(self.private(job, "runner-result.json").read_bytes(), before)
        self.await_job_exit(loaded, resumed)
        # The worktree belongs to the job: a change after the verified checkpoint is
        # discarded and exactly the sealed candidate is delivered again.
        self.interrupt_delivery(job)
        core = self.private(job, "worktree/core.py")
        sealed = core.read_text()
        core.write_text(sealed + "\n# changed after checkpoint\n")
        head = self.git("rev-parse", job["branch"])
        resumed = loaded.resume(job["job_id"])
        self.assertEqual(self.wait(loaded, resumed)["status"], "completed_with_gaps")
        self.assertEqual((core.read_text(), self.git("rev-parse", job["branch"])), (sealed, head))
        self.await_job_exit(loaded, resumed)
        # Sealed evidence that changed refuses the resume and stops offering it.
        self.interrupt_delivery(job)
        report = self.private(job, "verification.json")
        report.write_text(report.read_text() + "\n")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "artifacts changed"):
            loaded.resume(job["job_id"])
        self.assertFalse(loaded.status(job["job_id"])["resume_available"])
        self.assert_original_unchanged()

    def test_newer_pending_lease_blocks_duplicate_resume_and_expired_queue_is_not_healthy(self):
        controller = self.controller()
        job = controller.submit(self.selection(controller), "lease-window")
        self.assertEqual(self.wait(controller, job)["status"], "completed_with_gaps")
        config_path = self.private(job, "config.json")
        config = json.loads(config_path.read_text())
        generation = "c" * 32
        owner = job["job_id"] + "-" + generation
        config.update(launch_generation=generation, launch_owner=owner)
        config_path.write_text(json.dumps(config))
        lease = self.private(job, "launches/" + generation + "/lease.json")
        lease.parent.mkdir()
        lease.write_text(json.dumps({"owner": owner, "kind": "slurm", "job_id": "222"}))
        public = self.private(job, "public.json")
        record = json.loads(public.read_text());record.update(status="queued", phase="queued")
        public.write_text(json.dumps(record))

        class PendingBackend:
            kind = "slurm"
            def poll(self, handle, *, owner):
                return {"state": "pending", "terminal": False, "exit_code": None}
            def cancel(self, handle, *, owner):
                return {"state": "cancelled", "terminal": True, "cleanup_pending": False}

        controller._backend = PendingBackend()
        self.assertEqual(controller._resource(self.private(job, "."))["owner"], owner)
        with patch.object(controller, "_launch", side_effect=AssertionError("duplicate scheduler submission")):
            self.assertEqual(controller.resume(job["job_id"])["status"], "queued")
        # The deadline belongs to the current launch window (active-time budget).
        config["deadline_epoch"] = time.time() - 1
        config_path.write_text(json.dumps(config))
        expired = controller.status(job["job_id"])
        self.assertEqual(expired["phase"], "budget_exhausted")
        self.assertEqual(expired["status"], "cancelling")
        self.assertTrue(expired["cleanup_pending"])
        cancel = self.private(job, "cancel.json")
        self.assertEqual((json.loads(cancel.read_text())["reason"], "after_cancel" in json.loads(cancel.read_text())),
                         ("budget_exhausted", False))
        self.assertEqual(controller.cleanup(job["job_id"])["status"], "failed")
        # The deadline's mark keeps an owner's cancel that was there first (before: it wrote over it,
        # and nothing told the two apart any more).
        cancel.write_text(json.dumps({"owner_profile": "fixture-owner", "requested_at": "earlier"}))
        record = json.loads(public.read_text()); record.update(status="cancelling", phase="cancel_requested")
        public.write_text(json.dumps(record))
        self.assertEqual(controller.status(job["job_id"])["phase"], "budget_exhausted")
        mark = json.loads(cancel.read_text())
        self.assertEqual((mark["reason"], mark.get("after_cancel")), ("budget_exhausted", True))

    def test_worker_does_not_claim_failed_cleanup_completed(self):
        directory = self.base / "synthetic-worker"
        directory.mkdir()
        config = {"job_dir": str(directory), "execution_authorized": True,
                  "launch_generation": "d" * 32, "launch_owner": "e" * 32 + "-" + "d" * 32,
                  "created_epoch": time.time(), "job_timeout": 60, "owner_profile": "fixture-owner",
                  "active_lock": str(self.base / "synthetic.lock")}
        execution._save(directory / "public.json", {"job_id": "e" * 32, "status": "running", "events": []})
        execution._save(directory / "config.json", config)
        with patch.object(execution, "_pipeline", side_effect=RuntimeError("controlled failure")), \
             patch.object(execution, "terminate_owned_processes", return_value={"stopped": False}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        result = json.loads((directory / "public.json").read_text())
        self.assertTrue(result["cleanup_pending"])
        self.assertEqual(json.loads((directory / "cleanup.json").read_text())["state"], "cleanup_pending")

    def test_candidate_check_cannot_make_uncommitted_correct_source_publish_as_wrong_head(self):
        self.write_runner("regression")
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "authorized", str(remote))
        correct = "def read(config, key, default):\n    return config.get(key, default)\n"
        checks = [{"name": "must-not-repair-implementation", "argv": [sys.executable, "-c",
                   "from pathlib import Path; Path('core.py').write_text(" + repr(correct) + ")"]}]
        controller = self.controller(candidate_checks=checks, publish_remote="authorized")
        job = controller.submit(self.selection(controller), "mutating-candidate-check")
        result = self.wait(controller, job)
        self.assertEqual(result["status"], "failed", result)
        failure = json.loads(self.private(job, "failure.json").read_text())
        self.assertIn("Candidate checks changed source", failure["message"])
        # Rerunning the same check would change the same files: the refusal is final.
        self.assertFalse(result["resume_available"], result)
        self.assertIn("Not resumable: a check changed committed candidate files", result["error"])
        self.assertIn("return config.get(key) or default", self.git("show", result["branch"] + ":core.py"))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), correct)
        self.assertEqual(subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref"], text=True), "")
        self.assert_original_unchanged()

    def test_candidate_check_cannot_green_uncommitted_tracked_json_resources(self):
        resource = self.root / "behavior.json"
        resource.write_text('{"preserve_falsey": true}\n')
        body = ("import json\nfrom pathlib import Path\n"
                "def read(config, key, default):\n"
                "    if json.loads(Path('behavior.json').read_text())['preserve_falsey']:\n"
                "        return config.get(key, default)\n"
                "    return config.get(key) or default\n")
        (self.root / "core.py").write_text(body)
        self.git("add", "core.py", "behavior.json")
        self.git("commit", "-qm", "Bind a tracked runtime resource")
        self.original_head = self.git("rev-parse", "HEAD")
        self.original_source = (self.root / "core.py").read_bytes()
        self.runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\np=Path(sys.argv[1])\n"
            "(p/'behavior.json').write_text('{\"preserve_falsey\": false}\\n')\n(p/'extra.py').unlink(missing_ok=True)\n")
        remote = self.base / "json-remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "authorized", str(remote))
        checks = [{"name": "must-not-change-resource", "argv": [sys.executable, "-c",
                   "from pathlib import Path; Path('behavior.json').write_text('{\"preserve_falsey\": true}\\n')"]}]
        controller = self.controller(candidate_checks=checks, publish_remote="authorized")
        job = controller.submit(self.selection(controller), "mutating-json")
        result = self.wait(controller, job)
        self.assertEqual(result["status"], "failed", result)
        self.assertIn("resources", json.loads(self.private(job, "failure.json").read_text())["message"])
        self.assertIn("false", self.git("show", result["branch"] + ":behavior.json"))
        self.assertIn("true", self.private(job, "worktree/behavior.json").read_text())
        self.assertEqual(subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref"], text=True), "")
        self.assert_original_unchanged()

    # Crash consistency ------------------------------------------------------

    def test_resume_after_a_crash_at_any_orchestration_step(self):
        named = lambda filename: (lambda path, value: Path(path).name == filename)
        cases = [
            ("runner returned, before integration", ["good"], execution.rewrite, "integrate", None, "2"),
            ("integrated, before commit", ["good"], execution, "_commit", None, "2"),
            ("accepted snapshot, before verified checkpoint", ["good"], execution, "_repair_decision", None, "1"),
            ("feedback written, before verified checkpoint", ["good"], execution, "_checkpoint",
             lambda config, phase, *args, **kwargs: phase == "verified", "1"),
            # Commit 1 is frozen@0 (preparation; the loop reuses it); 2 is edited@1.
            ("checkpoint record, before its seal", ["good"], execution, "_save",
             nth(2, named("checkpoint-seal.json")), "2"),
            ("checkpoint seal, before its record", ["good"], execution, "_save",
             nth(2, named("checkpoint.json")), "1"),
            ("next attempt scheduled, before its checkpoint", ["bad", "good"], execution, "_checkpoint",
             lambda config, phase, frozen, attempt, *args, **kwargs: phase == "frozen" and attempt == 1, "2"),
            ("verified checkpoint, before feedback installation", ["good"], execution,
             "_install_control_feedback", None, "1"),
        ]
        for index, (label, actions, target, name, when, calls) in enumerate(cases):
            with self.subTest(label):
                self.state = self.base / ("crash-state-" + str(index))
                self.scripted_runner(actions)
                controller = self.controller()
                job, config = self.direct_job(controller)
                with crash_once(target, name, when or (lambda *args, **kwargs: True)):
                    with self.assertRaises(Crash):
                        execution._pipeline(config)
                execution._pipeline(config)  # What a relaunched worker runs on resume.
                result = controller.status(job["job_id"])
                self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
                self.assertEqual(self.control(job, "count").read_text(), calls)
                self.assertEqual(self.private(job, "worktree/core.py").read_text(), GOOD)
                self.assert_original_unchanged()

    def test_interrupted_accepted_snapshot_is_kept_aside_not_overwritten(self):
        self.scripted_runner(["good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        with crash_once(execution, "_repair_decision"), self.assertRaises(Crash):
            execution._pipeline(config)
        execution._pipeline(config)
        self.assertEqual(self.read(job, rewrite_stages.STATE)["accepted"]["attempt"], 1)
        self.assertTrue(self.private(job, "accepted/1/core.py").is_file())
        self.assertEqual(len(list(self.private(job, "accepted").glob(".interrupted-1-*"))), 1)

    def test_pending_feedback_is_completed_but_forged_feedback_is_refused(self):
        self.scripted_runner(["good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        with crash_once(execution, "_install_control_feedback"), self.assertRaises(Crash):
            execution._pipeline(config)
        feedback = self.control(job, "feedback.json")
        self.assertFalse(feedback.exists())
        feedback.write_text('{"forged": true}')
        with self.assertRaisesRegex(execution.CheckpointInvalid, "feedback changed"):
            execution._pipeline(config)
        feedback.unlink()
        execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        self.assertEqual(feedback.read_bytes(), self.private(job, "attempts/1/author-feedback.json").read_bytes())

    def test_killed_check_leaving_files_behind_stays_resumable(self):
        # Before: only frozen checkpoints were rewound, so a file a check left behind when
        # the worker was killed during verification refused every resume.
        # The check keeps its mark in the job directory, which only one that runs as the account reaches.
        checks = [{"name": "delivery", "sandbox": "none", "argv": [sys.executable, "-c",
            "from pathlib import Path; import time; marker = Path('{job_dir}/delivery-once'); "
            "first = not marker.exists(); marker.write_text('entered'); "
            "first and (Path('stray-output.txt').write_text('left by a killed check'), time.sleep(20))"]}]
        controller = self.controller(candidate_checks=checks)
        job = controller.submit(self.selection(controller), "killed-check")
        self.await_file(self.private(job, "worktree/stray-output.txt"))
        self.assertEqual(self.read(job, "checkpoint.json")["phase"], "edited")
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGKILL)
        controller._workers[job["job_id"]].wait(timeout=5)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        failed = self.wait(loaded, job)
        self.assertTrue(failed["resume_available"], failed)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertFalse(self.private(job, "worktree/stray-output.txt").exists())
        self.assertTrue(self.read(job, "candidate-checks.json")["all_passed"])
        self.assert_original_unchanged()

    def test_recovery_refuses_before_writing_anything(self):
        # Before: progress, feedback and a worktree reset came before the identity checks.
        self.scripted_runner(["good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        with crash_once(execution, "_commit"), self.assertRaises(Crash):
            execution._pipeline(config)
        state = self.private(job, rewrite_stages.STATE)
        progress = state.read_bytes()
        integrated = self.private(job, "worktree/core.py").read_text()
        changed = {**config, "selection": {**config["selection"], "retain_percent": 75.0}}
        with self.assertRaisesRegex(execution.CheckpointInvalid, "selection_sha256"):
            execution._recover_checkpoint(changed)
        self.assertEqual(state.read_bytes(), progress)
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), integrated)
        execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")

    # Refused and allowed resumes --------------------------------------------

    def cancel_running_job(self, controller, key):
        job = controller.submit(self.selection(controller), key)
        self.await_file(self.private(job, "runner-entered"))
        cancelled = self.cancel(controller, job)
        self.assertEqual(cancelled["status"], "cancelled", cancelled)
        return job, cancelled

    def test_a_resume_that_can_never_work_stops_being_offered(self):
        # Before: the record kept offering a resume that every attempt refused, and
        # cleanup turned a worker's "not resumable" back into "resumable".
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=120, runner_timeout=60)
        job, cancelled = self.cancel_running_job(controller, "tampered")
        self.assertTrue(cancelled["resume_available"])
        frozen = self.private(job, "baseline-result.json")
        frozen.write_text(frozen.read_text().replace("{", "{ ", 1))
        stray = self.private(job, "worktree/stray.txt")
        stray.write_text("left in the job worktree")
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence"):
            loaded.resume(job["job_id"])
        self.assertTrue(stray.exists())  # Refused before any write or reset.
        record = loaded.status(job["job_id"])
        self.assertEqual((record["status"], record["resume_available"]), ("cancelled", False))
        self.assertIn("Resume refused", record["events"][-1]["message"])
        self.assertEqual(self.read(job, "resume-refusal.json")["type"], "CheckpointInvalid")
        with self.assertRaises(execution.ResumeUnavailable):
            loaded.resume(job["job_id"])
        self.assertTrue(self.private(job, "cancel.json").exists())
        self.assertFalse(loaded.cleanup(job["job_id"])["resume_available"])
        self.assert_original_unchanged()

    def test_a_runtime_with_another_tool_contract_stops_the_resume_offer(self):
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=120, runner_timeout=60)
        job, _ = self.cancel_running_job(controller, "contract")
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with patch.object(execution, "_operation_digest", return_value="0" * 64):
            with self.assertRaisesRegex(execution.RuntimeIncompatible, "tool contract"):
                loaded.resume(job["job_id"])
        record = loaded.status(job["job_id"])
        self.assertFalse(record["resume_available"])
        self.assertIn("runtime cannot continue", record["events"][-1]["message"])
        # Checkpoints older than schema 2 can never resume: their tool contract differs too.
        record = self.read(job, "checkpoint.json")
        config = self.read(job, "config.json")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "schema"):
            execution._check_checkpoint_identity(config, {**record, "schema_version": 1})

    def test_a_job_resumes_only_on_the_runtime_that_created_it(self):
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=120, runner_timeout=60)
        job, _ = self.cancel_running_job(controller, "runtime")
        created = self.read(job, "config.json")["runtime"]
        self.assertEqual(created, execution.runtime.identity())
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        other = {"version": "9.9.9", "digest": "f" * 64}
        with patch.object(execution.runtime, "identity", return_value=other):
            self.assertFalse(loaded.status(job["job_id"])["resume_available"])  # Not offered here...
            # The refusal ends with what the owner may do instead (the rest of it is as it was).
            with self.assertRaisesRegex(execution.RuntimeMismatch, created["digest"][:12] + ".*ffffffffffff.*"
                                        "resume it from a session on that version, or start a new run; or, where "
                                        "its operation contract is the one this code runs by, resume it with "
                                        r"adopt_runtime \(nanolize job-resume --adopt-runtime\) to continue it on "
                                        "this code$"):
                loaded.resume(job["job_id"])
            self.assertEqual(self.read(job, "config.json")["runtime"], created)  # a plain resume adopts nothing
        self.assertTrue(self.read(job, "public.json")["resume_available"])  # ...and not ruled out for good.
        with patch.object(execution, "_operation_digest", return_value="0" * 64):
            self.assertFalse(loaded.status(job["job_id"])["resume_available"])  # Another tool contract.
        self.assertTrue(loaded.status(job["job_id"])["resume_available"])
        # A job that recorded no runtime counts as another runtime's job.
        path = self.private(job, "config.json")
        config = json.loads(path.read_text())
        del config["runtime"]
        path.write_text(json.dumps(config))
        self.assertFalse(loaded.status(job["job_id"])["resume_available"])
        with self.assertRaisesRegex(execution.RuntimeMismatch, "recorded no nanolize runtime"):
            loaded.resume(job["job_id"])
        # Nor is it taken onto this code: it says nothing of the code it ran on.
        self.assertNotIn("adopt_runtime_available", loaded.status(job["job_id"]))
        with self.assertRaisesRegex(execution.RuntimeMismatch, "recorded no nanolize runtime"):
            loaded.resume(job["job_id"], adopt_runtime=True)

    def test_the_owners_adopting_resume_takes_a_job_onto_the_code_that_resumes_it(self):
        # Before: a job recorded the code that made it and every resume by other code was refused, so a
        # fix of how the work is done never reached a job its authors had worked on for hours. The owner's
        # adopting resume continues such a job on the code that resumes it, where both run by one
        # operation contract, and the job's configuration, record and result say so.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=300, runner_timeout=60)
        job, _ = self.cancel_running_job(controller, "adopted")
        job_id = job["job_id"]
        before = self.read(job, "config.json")
        created, contract = before["runtime"], before["operation_contract_digest"]
        loaded = execution.ExecutionController.from_saved(self.state, job_id, allow_execution=True)
        other = {"version": "9.9.9", "digest": "f" * 64}
        codes = lambda: [code for event in self.read(job, "public.json")["events"] for code in event.get("codes", [])]  # noqa: E731
        with patch.object(execution.runtime, "identity", return_value=other):
            # The status offers no plain resume, as a record or as an action, and names the adopting one.
            waiting = loaded.status(job_id)
            self.assertEqual((waiting["resume_available"], waiting.get("adopt_runtime_available"), waiting["actions"]),
                             (False, True, []), waiting)
            # A visitor of a public review never adopts, also a job that no stop of its owner keeps from it.
            self.private(job, execution.OWNER_STOP).unlink()
            with self.assertRaisesRegex(execution.RuntimeMismatch, "Only the owner of a job takes it onto other"):
                loaded.resume(job_id, visitor=True, adopt_runtime=True)
            # Another operation contract: refused with both contracts named, and the status names no adoption.
            with patch.object(execution, "_operation_digest", return_value="0" * 64):
                self.assertNotIn("adopt_runtime_available", loaded.status(job_id))
                with self.assertRaisesRegex(
                        execution.RuntimeMismatch,
                        created["digest"][:12] + r"\) under the operation contract " + contract[:12]
                        + r", and this session runs 9\.9\.9 \(ffffffffffff\) under the operation contract "
                        "000000000000: a job is taken onto other code only where both run by the same operation "
                        "contract"):
                    loaded.resume(job_id, adopt_runtime=True)
            # A pair is taken onto other code together: while the draft job of a main job is under way on its
            # own code, the main job's adopting resume is refused before either job is touched. Before, it took
            # back the hold the draft job's worker had not taken yet and adopted the main job alone.
            from nanolize import pair
            draft, settled = self.base / "draft-of-the-pair", loaded._status
            (draft / "requests").mkdir(parents=True)
            (draft / "config.json").write_text(json.dumps({"strategy": {"name": "controller"}, "runtime": created}))
            (draft / "requests" / "hold.json").write_text("{}")
            judged = lambda status: lambda found: {"status": status} if found == "d" * 32 else settled(found)  # noqa: E731
            with patch.object(pair, "role", return_value="main"), patch.object(execution, "_progress", return_value={}), \
                    patch.object(pair, "partner", return_value={"job_id": "d" * 32, "job_dir": draft}):
                with patch.object(loaded, "_status", side_effect=judged("running")), self.assertRaisesRegex(
                        RuntimeError, r"The draft job of this pair \(d{32}\) has not stopped \(its status is running\), and "
                                      "a pair is taken onto other code together, .* when both are paused"):
                    loaded.resume(job_id, adopt_runtime=True)
                self.assertTrue((draft / "requests" / "hold.json").is_file())
                # Asked of the draft job itself too, by whoever resumes it for its main job.
                with patch.object(loaded, "_status", side_effect=judged("running")), \
                        patch("nanolize.job_runner.ledger.enabled", return_value=True), \
                        patch.object(loaded, "resume") as resumed_draft, self.assertRaisesRegex(
                            RuntimeError, "cannot be resumed now. It has not stopped"):
                    loaded._resume_draft(before, False, True)
                self.assertEqual((resumed_draft.called, (draft / "requests" / "hold.json").is_file()), (False, True))
                # A draft job that has stopped, or one of this code, is no reason to refuse.
                with patch.object(loaded, "_status", side_effect=judged("paused")):
                    self.assertIsNone(loaded._draft_under_way(before))
                with patch.object(loaded, "_status", side_effect=judged("running")):
                    self.assertEqual(loaded._draft_under_way(before), ("d" * 32, "running"))
                    (draft / "config.json").write_text(json.dumps({"runtime": other}))
                    self.assertIsNone(loaded._draft_under_way(before))
            # A job that is being cancelled will not pause: its refusal says what is true of it.
            with patch.object(loaded, "_status", side_effect=lambda found: {**settled(found), "status": "cancelling"}), \
                    patch.object(loaded, "_worker_runs", return_value=True), self.assertRaisesRegex(
                        RuntimeError, "is being cancelled and has not stopped: .* this one ends cancelled, and a cancelled "
                                      "job with a checkpoint is resumed with adopt_runtime as any other. Nothing was changed$"):
                loaded.resume(job_id, adopt_runtime=True)
            # No refusal changed the job, and none is final.
            self.assertEqual(self.read(job, "config.json"), before)
            self.assertTrue(self.read(job, "public.json")["resume_available"])
            self.assertNotIn("runtime_adopted", codes())
            resumed = loaded.resume(job_id, adopt_runtime=True)
            self.assertIn(resumed["status"], ("queued", "running"), resumed)
            config = self.read(job, "config.json")
            self.assertEqual({key: config["runtime"][key] for key in ("version", "digest")}, other)
            (left,) = config["runtime"]["history"]
            self.assertEqual({key: left[key] for key in ("version", "digest")}, created)
            self.assertLessEqual(abs(datetime.fromisoformat(left["left"]).timestamp() - time.time()), 60)
            launch = {"runtime", "launch_generation", "launch_owner", *execution._LAUNCH_BUDGET_FIELDS}
            self.assertEqual({key: value for key, value in config.items() if key not in launch},
                             {key: value for key, value in before.items() if key not in launch})  # nothing else
            # One event says it, with both codes and the contract they share. It is written before the worker
            # is started: a resume that dies in the launch leaves no job on a code its record does not name.
            (said,) = [event for event in self.read(job, "public.json")["events"]
                       if event.get("codes") == ["runtime_adopted"]]
            self.assertEqual(said["message"],
                             "The owner took the job onto the nanolize code that resumes it: it ran on "
                             + created["version"] + " (" + created["digest"][:12] + ") and is continued on 9.9.9 "
                             "(ffffffffffff) from here on. The operation contract is unchanged (" + contract[:12]
                             + "): both codes freeze, compare and deliver by it, and what differs is how the work is done.")
            # A worker was launched for it: a new launch, whose lease is the job's current resource.
            self.assertNotEqual(config["launch_generation"], before["launch_generation"])
            self.assertEqual(loaded._resource(self.private(job, "."))["owner"], config["launch_owner"])
            # While it runs, a session of yet another code is offered nothing: its record still says that the
            # job can be resumed (the resume's own event keeps the field), and no resume takes a job that runs.
            with patch.object(execution.runtime, "identity", return_value={"version": "9.9.8", "digest": "c" * 64}):
                running = loaded.status(job_id)
            self.assertTrue(self.read(job, "public.json")["resume_available"])
            self.assertEqual((running["status"] in ("queued", "running"), running["resume_available"],
                              "adopt_runtime_available" in running, "adopt_runtime_available" in running["other_code"]),
                             (True, False, False, False), running)
            # The job is this code's now: an adopting resume of it again adopts nothing, and once it has
            # stopped a plain resume is offered.
            self.assertIn(loaded.resume(job_id, adopt_runtime=True)["status"], ("queued", "running"))
            self.assertEqual(self.read(job, "config.json")["runtime"]["history"], [left])
            stopped = self.cancel(loaded, job)
            self.assertEqual((stopped["status"], stopped["resume_available"], stopped["actions"]),
                             ("cancelled", True, ["resume"]), stopped)
            self.assertNotIn("adopt_runtime_available", stopped)
        # A third code takes it. Its first read of the record says that the job has not stopped (a record its
        # worker settled a moment later) while no worker runs it: the job is judged once more by its record,
        # and that judgement keeps the owner's word. And where the worker of the adopting code cannot be
        # started, the job is that code's all the same and its record says that it has not run on it.
        third, settled, reads, said_at_launch = {"version": "9.9.10", "digest": "e" * 64}, loaded._status, [], []

        def unsettled(job_id):
            reads.append(settled(job_id))
            return {**reads[-1], "status": "running"} if len(reads) == 1 else reads[-1]

        def no_node(config):
            said_at_launch.append(codes().count("runtime_adopted"))
            raise RuntimeError("no node here")

        with patch.object(execution.runtime, "identity", return_value=third), \
                patch.object(loaded, "_status", side_effect=unsettled), \
                patch.object(loaded, "_launch", side_effect=no_node), \
                self.assertRaisesRegex(RuntimeError, "no node here"):
            loaded.resume(job_id, adopt_runtime=True)
        self.assertEqual(reads[0]["status"], "cancelled")
        # The record named the code before its worker was to start: a resume that dies in the launch leaves
        # no job on a code that no event names.
        self.assertEqual(said_at_launch, [2])
        config = self.read(job, "config.json")
        self.assertEqual(({key: config["runtime"][key] for key in ("version", "digest")},
                          [(entry["version"], entry["digest"]) for entry in config["runtime"]["history"]]),
                         (third, [(created["version"], created["digest"]), ("9.9.9", "f" * 64)]))
        record = self.read(job, "public.json")
        self.assertEqual((record["status"], record["resume_available"]), ("failed", True))
        self.assertEqual([event["message"] for event in record["events"] if event.get("codes") == ["runtime_adopted"]][1:], [
            "The owner took the job onto the nanolize code that resumes it: it ran on 9.9.9 (ffffffffffff) and is "
            "continued on 9.9.10 (eeeeeeeeeeee) from here on. The operation contract is unchanged (" + contract[:12]
            + "): both codes freeze, compare and deliver by it, and what differs is how the work is done."])
        self.assertEqual([event["message"] for event in record["events"] if event.get("codes") == ["runtime_adopted_not_started"]], [
            "The worker of the code the job was taken onto, 9.9.10 (eeeeeeeeeeee), could not be started: the job has "
            "not run on that code. It stays that code's and is resumed from it."])
        # It stays its owner's job, also for a session on the code it left: that one loads it, reads it and
        # finds a job of other code (the history lies where no owner profile counts it).
        earlier = execution.ExecutionController.from_saved(self.state, job_id, allow_execution=True)
        self.assertEqual(earlier._profile, loaded._profile)
        seen = earlier.status(job_id)
        self.assertEqual((seen["status"], seen["resume_available"], seen["adopt_runtime_available"]), ("failed", False, True))
        # Its refusal offers no new run for a job that its owner took onward, and no way back: the job goes on there.
        with self.assertRaises(execution.RuntimeMismatch) as left:
            earlier.resume(job_id)
        self.assertRegex(str(left.exception), r"^The job's owner took it onto nanolize 9\.9\.10 \(eeeeeeeeeeee\) at ")
        self.assertNotIn("new run", str(left.exception))
        # The job's delivery says which codes it ran on before the one that delivers it: nothing else that is
        # delivered does (the configuration is not, and the events leave the record's newest hundred).
        # A fourth code takes the job and delivers it. The third never ran it (no worker of it started), and
        # neither the event nor the delivery calls it a code the job ran on.
        self.write_runner()
        with patch.object(execution.runtime, "identity", return_value={"version": "9.9.11", "digest": "d" * 64}):
            loaded.resume(job_id, adopt_runtime=True)
            done = self.wait(loaded, job, timeout=120)
        self.assertIn(done["status"], ("succeeded", "completed_with_gaps"), self.explain(done))
        history = self.read(job, "config.json")["runtime"]["history"]
        self.assertEqual([(entry["version"], entry.get("started")) for entry in history],
                         [(created["version"], None), ("9.9.9", None), ("9.9.10", False)])
        self.assertEqual(done["result"]["runtime_history"], [
            {"version": entry["version"], "digest": entry["digest"][:12], "left": entry["left"],
             **({"started": False} if entry["version"] == "9.9.10" else {})} for entry in history])
        self.assertEqual(codes().count("runtime_adopted"), 3)
        self.assertIn("it was taken onto 9.9.10 (eeeeeeeeeeee) before, of which no worker started, and is continued on "
                      "9.9.11 (dddddddddddd) from here on.", [event["message"] for event in done["events"]
                                                              if event.get("codes") == ["runtime_adopted"]][-1])
        self.await_job_exit(loaded, job)
        self.assert_original_unchanged()

    def test_a_job_taken_onto_other_code_twice_keeps_every_code_it_ran_on(self):
        directory = self.base / "twice"
        for generation in ("g1", "g2"):
            (directory / "launches" / generation).mkdir(parents=True)
        (directory / "launches" / "g1" / "lease.json").write_text("{}")
        config = {"runtime": {"version": "0.1", "digest": "a" * 64}, "operation_contract_digest": "c" * 64,
                  "job_dir": str(directory), "launch_generation": "g1"}
        with patch.object(execution.runtime, "identity", return_value={"version": "0.2", "digest": "b" * 64}):
            first = execution._adopt_runtime(config)
        self.assertEqual(first["runtime"]["history"][0].get("started"), None)  # the code that made the job ran it
        with patch.object(execution.runtime, "identity", return_value={"version": "0.3", "digest": "d" * 64}):
            # What a session of other code is refused with, of a job its owner took onward: that it goes on
            # there, with no offer of a new run (a call by hand is refused with the same words).
            self.assertEqual(execution._other_runtime(first), execution.other_code(first)["note"])
            self.assertIn("The job's owner took it onto nanolize 0.2 (bbbbbbbbbbbb) at ", execution._other_runtime(first))
            self.assertNotIn("new run", execution._other_runtime(first))
            self.assertIn("or start a new run", execution._other_runtime(config))  # a job nobody took anywhere
            # The second code is left before a worker of it was started (the job's last launch is the one it
            # found; or its own launch was never submitted): its entry says so, and so does the event.
            unstarted = execution._adopt_runtime(first)
            self.assertEqual(execution._adopt_runtime({**first, "launch_generation": "g2"})["runtime"]["history"][1]["started"], False)
            self.assertIn("it was taken onto 0.2 (bbbbbbbbbbbb) before, of which no worker started, and is continued on "
                          "0.3 (dddddddddddd) from here on", execution._adoption_said(unstarted))
            self.assertEqual([entry.get("started") for entry in execution.runtime_history(unstarted)], [None, False])
            # With a launch of its own that was submitted, it is a code the job ran on.
            (directory / "launches" / "g2" / "lease.json").write_text("{}")
            second = execution._adopt_runtime({**first, "launch_generation": "g2"})
            self.assertIsNone(execution._other_runtime(second))  # the history is no part of the code it runs on
            said = execution._adoption_said(second)
        self.assertEqual(config["runtime"], {"version": "0.1", "digest": "a" * 64})  # the caller's is not changed
        self.assertEqual([(entry["version"], entry["digest"][:1], entry.get("started")) for entry in second["runtime"]["history"]],
                         [("0.1", "a", None), ("0.2", "b", None)])
        self.assertEqual({key: second["runtime"][key] for key in ("version", "digest")},
                         {"version": "0.3", "digest": "d" * 64})
        self.assertIn("it ran on 0.2 (bbbbbbbbbbbb) and is continued on 0.3 (dddddddddddd) from here on", said)
        self.assertIn("could not be started: the job has not run on that code", execution._adoption_not_started(second))
        # The key of a design call's sessions names the code the job runs on, without what it ran on before.
        self.assertEqual(execution._job_runtime(second), {"version": "0.3", "digest": "d" * 64})
        # A result names the codes before, each by its version, 12 hex digits and the time it was left; a job
        # that was never taken onto other code has none, and its delivery's result and report get no key.
        self.assertEqual([(entry["version"], entry["digest"], entry["left"] == full["left"]) for entry, full in zip(
            execution.runtime_history(second), second["runtime"]["history"])], [("0.1", "a" * 12, True), ("0.2", "b" * 12, True)])
        self.assertEqual(execution.runtime_history(config), [])
        from nanolize.job_tools import deliver
        result = {}
        deliver._runtimes(config, result)
        self.assertEqual((result, deliver.reported_verification({"status": "passed"}, result)), ({}, {"status": "passed"}))
        deliver._runtimes(second, result)
        self.assertEqual(result, {"runtime_history": execution.runtime_history(second)})
        self.assertEqual(deliver.reported_verification({"status": "passed"}, result),
                         {"status": "passed", "runtime_history": execution.runtime_history(second)})

    def test_a_worker_that_ended_and_left_processes_behind_is_not_one_that_runs_the_job(self):
        # Asked before an adopting resume touches anything: a job whose worker is gone is not refused as one
        # that runs, also where processes the worker started are still there (they are ended by the resume).
        controller = execution.ExecutionController.__new__(execution.ExecutionController)
        resource = {"handle": {"pid": 1}, "owner": "job-launch"}
        for observed, runs in (({"terminal": False}, True), ({"terminal": False, "worker_stopped": False}, True),
                               ({"terminal": False, "worker_stopped": True}, False), ({"terminal": True}, False)):
            with self.subTest(observed=observed), patch.object(controller, "_resource", return_value=resource, create=True), \
                    patch.object(controller, "_backend", create=True) as backend:
                backend.poll.return_value = observed
                self.assertEqual(controller._worker_runs(self.base), runs)
                self.assertEqual(backend.method_calls[0].kwargs, {"owner": "job-launch"})
        with patch.object(controller, "_resource", return_value=None, create=True):
            self.assertFalse(controller._worker_runs(self.base))  # no launch of the job was ever submitted

    def test_the_draft_job_of_a_pair_is_taken_onto_the_resuming_code_with_its_main_job(self):
        # The two jobs of a pair stop and go on together: the owner's word on the main job is passed on
        # to the resume of its draft job, which the code alone would refuse as it refuses the main job's.
        from nanolize import pair
        draft = self.base / "draft-job"
        draft.mkdir()
        (draft / "config.json").write_text("{}")
        controller = execution.ExecutionController.__new__(execution.ExecutionController)
        for word in (True, False):
            with self.subTest(adopt_runtime=word), patch.object(pair, "role", return_value="main"), \
                    patch.object(pair, "partner", return_value={"job_id": "d" * 32, "job_dir": draft}), \
                    patch.object(execution, "_progress", return_value={}), \
                    patch.object(controller, "_status", return_value={"status": "paused"}, create=True), \
                    patch.object(controller, "resume", create=True) as resume:
                self.assertIsNone(controller._resume_draft({"job_dir": str(self.base)}, False, word))
            self.assertEqual((resume.call_args.args, resume.call_args.kwargs),
                             (("d" * 32,), {"visitor": False, "adopt_runtime": word}))

    def test_failures_a_resume_would_repeat_end_without_a_resume_offer(self):
        # Before: these failures offered a resume that repeated them.
        base = self.base
        cases = ((execution.CandidateChangedByChecks("files"), False, "Not resumable: a check changed"),
                 (RuntimeError("transient"), True, "could not complete"))
        for index, (error, resumable, text) in enumerate(cases):
            with self.subTest(type(error).__name__):
                self.base = base / ("final-" + str(index))
                self.base.mkdir()
                directory = self.synthetic_worker()
                (directory / "checkpoint.json").write_text("{}")  # A resume point exists.
                with patch.object(execution, "_pipeline", side_effect=error), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual(record["resume_available"], resumable)
                self.assertIn(text, record["error"])

    def test_untracked_files_from_a_candidate_check_are_removed_not_fatal(self):
        # Before: any new file a candidate check wrote failed the job.
        checks = [{"name": "writes-a-report", "argv": [sys.executable, "-c",
                   "from pathlib import Path; Path('check-report.txt').write_text('ok')"]}]
        controller = self.controller(candidate_checks=checks)
        job = self.wait(controller, controller.submit(self.selection(controller), "untracked"))
        self.assertEqual(job["status"], "completed_with_gaps", self.explain(job))
        self.assertFalse(self.private(job, "worktree/check-report.txt").exists())
        self.assertEqual(self.read(job, "attempts/1/warnings.json"),
                         {"untracked_files_removed_after_candidate_checks": 1})
        self.assertNotIn("check-report.txt", self.git("ls-tree", "-r", "--name-only", job["branch"]))
        self.assertNotIn("warning", json.dumps(job))
        self.assert_original_unchanged()

    def test_untracked_files_from_retained_checks_are_removed_not_fatal(self):
        # Before: a retained check writing a report file failed the job, and Resume, offered
        # anyway, failed the same way every time.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c",
            "import runpy; runpy.run_path('tests/test_core.py', run_name='__main__'); open('report.txt', 'w').write('ok')"]
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "retained-untracked"))
        self.assertEqual(job["status"], "completed_with_gaps", self.explain(job))
        self.assertFalse(self.private(job, "worktree/report.txt").exists())
        self.assertEqual(self.read(job, "attempts/1/warnings.json"), {"untracked_files_removed_after_verification": 1})
        self.assertNotIn("report.txt", self.git("ls-tree", "-r", "--name-only", job["branch"]))

    def test_an_unavailable_backend_on_resume_is_not_an_uncertain_submission(self):
        # Before: any early resume failure was reported as an uncertain scheduler
        # submission, so the page hid Resume until a needless cleanup.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=120, runner_timeout=60)
        job, _ = self.cancel_running_job(controller, "backend-down")
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        unavailable = {"kind": "local", "available": False, "supported": True}
        with patch.object(LocalBackend, "probe", return_value=unavailable):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                loaded.resume(job["job_id"])
        record = self.read(job, "public.json")
        self.assertEqual((record["status"], record["cleanup_pending"], record["resume_available"]),
                         ("failed", False, True))
        self.assertNotIn("uncertain", record["events"][-1]["message"])
        self.write_runner(delay=0)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))

    # Active-time budget -----------------------------------------------------

    def age_job(self, job, seconds):
        """Move every wall-clock timestamp back, as if the owner returned later."""
        path = self.private(job, "config.json")
        config = json.loads(path.read_text())
        for key in ("created_epoch", "launch_epoch", "deadline_epoch"):
            if key in config:
                config[key] -= seconds
        path.write_text(json.dumps(config))

    def test_time_spent_cancelled_is_not_charged_to_the_job_budget(self):
        # Before: resume_available was true, but resume raised JobBudgetExceeded.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=60, runner_timeout=30)
        job, cancelled = self.cancel_running_job(controller, "pause")
        self.assertTrue(cancelled["resume_available"])
        self.age_job(job, 7200)
        self.write_runner(delay=0)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        config = self.read(job, "config.json")
        self.assertGreater(config["consumed_before_launch"], 0)
        self.assertLess(config["consumed_before_launch"], 60)
        self.assertAlmostEqual(config["deadline_epoch"] - config["launch_epoch"],
                               60 - config["consumed_before_launch"], places=3)
        self.assertLess(self.read(job, "budget.json")["consumed_seconds"], 60)
        self.assertNotIn("final", self.read(job, "budget.json"))  # No unread fields.
        self.assert_original_unchanged()

    def test_spent_active_budget_is_not_offered_for_resume(self):
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=60, runner_timeout=30)
        job = controller.submit(self.selection(controller), "spent")
        self.await_file(self.private(job, "runner-entered"))
        path = self.private(job, "config.json")
        config = json.loads(path.read_text())
        config["consumed_before_launch"] = config["job_timeout"]  # As if earlier runs used it all.
        path.write_text(json.dumps(config))
        cancelled = self.cancel(controller, job)
        self.assertEqual(cancelled["status"], "cancelled", cancelled)
        self.assertFalse(cancelled["resume_available"])
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaises(execution.JobBudgetExceeded):
            loaded.resume(job["job_id"])
        self.assertEqual(loaded.status(job["job_id"])["status"], "cancelled")

    def test_a_job_that_ran_out_of_time_continues_once_its_owner_adds_time(self):
        # Before: a spent budget ended the job for good, with every author call and comparison it had paid for.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=60, runner_timeout=30)
        job = controller.submit(self.selection(controller), "extended")
        self.await_file(self.private(job, "runner-entered"))
        path = self.private(job, "config.json")
        config = json.loads(path.read_text())
        config["consumed_before_launch"] = config["job_timeout"]  # As if earlier runs used it all.
        path.write_text(json.dumps(config))
        self.assertFalse(self.cancel(controller, job)["resume_available"])
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaises(execution.JobBudgetExceeded):
            loaded.resume(job["job_id"])
        for seconds in (0, -5, float("inf"), 8 * 86400):
            with self.assertRaises(ValueError):
                loaded.resume(job["job_id"], extra_seconds=seconds)
        self.write_runner(delay=0)
        result = self.wait(loaded, loaded.resume(job["job_id"], extra_seconds=600))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 660)
        self.assertIn("budget_extended", [event["phase"] for event in result["events"]])
        # The job stays its owner's: it loads again from what was saved (status, cancel and resume all do).
        again = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        self.assertEqual((again.status(job["job_id"])["status"], again._profile), (result["status"], loaded._profile))
        # A job with its final result takes no more time: nothing is left to continue.
        with self.assertRaises(ValueError):
            loaded._extension(self.read(job, "config.json"), loaded._status(job["job_id"]), 60)
        self.assert_original_unchanged()

    def test_a_refused_resume_adds_no_time(self):
        # Before: the time was added before anything was checked, so every refused resume kept it:
        # three refused resumes with 600 s took a 60 s budget to 1860 s.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=60, runner_timeout=30)
        job = controller.submit(self.selection(controller), "refused")
        self.await_file(self.private(job, "runner-entered"))
        path = self.private(job, "config.json")
        config = json.loads(path.read_text())
        config["consumed_before_launch"] = config["job_timeout"]
        path.write_text(json.dumps(config))
        self.assertFalse(self.cancel(controller, job)["resume_available"])
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        for _ in range(3):
            with patch.object(execution, "_other_runtime", return_value="another runtime"), \
                    self.assertRaises(execution.RuntimeMismatch):
                loaded.resume(job["job_id"], extra_seconds=600)
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 60)
        self.assertNotIn("budget_extended", [event["phase"] for event in loaded.status(job["job_id"])["events"]])
        # Time re-offers a resume only where time was what stopped the job: evidence that no resume
        # continues from stays final, however much time is added.
        execution._refuse_resume(self.private(job, "."), execution.CheckpointInvalid("Checkpoint integrity changed"))
        with self.assertRaises(execution.ResumeUnavailable):
            loaded.resume(job["job_id"], extra_seconds=600)
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 60)
        self.assertFalse(loaded.status(job["job_id"])["resume_available"])
        # Nor to a job that time did not stop: one that reached its attempt limit with budget left
        # would only reach the limit again.
        self.private(job, "resume-refusal.json").unlink()
        config = json.loads(path.read_text())
        config["consumed_before_launch"] = 0
        path.write_text(json.dumps(config))
        self.private(job, "failure.json").write_text(json.dumps({"type": "RejectedOutputLimit", "message": "attempt limit"}))
        self.private(job, "cancel.json").write_text(json.dumps({"reason": "owner"}))
        with self.assertRaises(execution.ResumeUnavailable):
            loaded.resume(job["job_id"], extra_seconds=600)
        self.assertEqual(self.read(job, "config.json")["job_timeout"], 60)
        self.assertTrue(execution.ExecutionController._time_stopped(self.private(job, "."), True))  # its budget spent: time stopped it
        self.assertFalse(execution.ExecutionController._time_stopped(self.private(job, "."), False))

    def test_the_reserve_follows_what_this_job_measured(self):
        directory = self.base / "measured"
        directory.mkdir()
        execution._save(directory / "baseline-result.json", {"checks": [{"name": "a", "status": "passed", "duration_seconds": 40.0}]})
        config = {"job_dir": str(directory), "created_epoch": 1000.0, "job_timeout": 86400, "runner_timeout": 3600}
        self.assertIsNone(execution._measured_wrap_up(directory))
        lines = [{"kind": "op", "tool": "compare_behavior", "status": "ok", "duration_seconds": 5.0, "params": {"check_names": ["check-1"]}},
                 {"kind": "op", "tool": "run_checks", "status": "ok", "duration_seconds": 70.0, "params": {}}]
        (directory / "operations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertIsNone(execution._measured_wrap_up(directory))  # a targeted comparison measures no wrap-up
        self.assertEqual(execution._work_deadline(config), 1000 + 86400 - (300 + 3 * 40))
        # What a check's run took beside its command (an install that is lent to it) is time a comparison
        # takes too: the reserve counts it. A baseline of before has no such number and reads as it did.
        execution._save(directory / "baseline-result.json", {"checks": [
            {"name": "a", "status": "passed", "duration_seconds": 40.0, "staging_seconds": 10.0}]})
        self.assertEqual(execution._work_deadline(config), 1000 + 86400 - (300 + 3 * 50))
        lines += [{"kind": "op", "tool": "compare_behavior", "status": "ok", "duration_seconds": 2000.0, "params": {}},
                  {"kind": "op", "tool": "compare_behavior", "status": "error", "duration_seconds": 9.0, "params": {}},
                  {"kind": "op", "tool": "run_checks", "status": "ok", "duration_seconds": 100.0, "params": {}},
                  {"kind": "op", "tool": "check_installation", "status": "ok", "duration_seconds": 300.0},
                  {"kind": "start", "op": {"tool": "compare_behavior"}}]
        (directory / "operations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertEqual(execution._measured_wrap_up(directory), 2400.0)  # the latest of each, the failed one left out
        self.assertEqual(execution.WRAP_UP_TOOLS, ("run_checks", "check_installation", "compare_performance"))
        # Before: 300 + 2 * 40 = 380 s were kept for a wrap-up this job had measured at 2,400 s.
        self.assertEqual(execution._work_deadline(config), 1000 + 86400 - (300 + 1.5 * 2400))
        # No upper limit. Before: at most a quarter of the budget, so this job, whose wrap-up takes
        # 40 minutes, kept 30 minutes of a two-hour budget and ran into the hard deadline.
        two_hours = {**config, "job_timeout": 7200}
        self.assertEqual(execution._work_deadline(two_hours), 1000 + 7200 - (300 + 1.5 * 2400))
        self.assertGreaterEqual(1000 + 7200 - execution._work_deadline(two_hours), 65 * 60)
        # A budget under twenty minutes keeps the quarter: the fixed 300 s alone would take more of it.
        self.assertEqual(execution._work_deadline({**config, "job_timeout": 600}), 1000 + 600 - 150)
        # A later run of one check is no measurement of the run of all of them. Before: its 3 s
        # replaced the 100 s, and the reserve shrank although the wrap-up had not.
        lines.append({"kind": "op", "tool": "run_checks", "status": "ok", "duration_seconds": 3.0, "params": {"check_names": ["check-1"]}})
        (directory / "operations.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertEqual(execution._measured_wrap_up(directory), 2400.0)

    def test_no_author_call_starts_with_less_time_than_this_jobs_calls_take(self):
        directory = self.base / "typical"
        directory.mkdir()
        execution._save(directory / "baseline-result.json", {"checks": [{"name": "a", "status": "passed", "duration_seconds": 0.0}]})
        config = {"job_dir": str(directory), "created_epoch": 1000.0, "job_timeout": 86400, "runner_timeout": 7200}
        work = execution._work_deadline(config)

        def allowed(seconds_left):
            with patch("time.time", return_value=work - seconds_left):
                return execution._author_time_left(config)

        self.assertEqual((allowed(600), allowed(599)), (True, False))  # before any call has ended: 600 s, as before
        for seconds, code in ((2400.0, 0), (3000.0, 0), (1800.0, 0), (7200.0, 124), (50.0, None)):
            execution._record_usage(config, directory / "authoring", None, seconds, code)
        self.assertEqual(execution._typical_author_seconds(config), 2400.0)  # the median of the calls that ended by themselves
        # Before: a call started with 600 s left, though this job's calls take 40 minutes, and was stopped at the deadline.
        self.assertEqual((allowed(2400), allowed(2399), allowed(700)), (True, False, False))
        short = {**config, "runner_timeout": 900}  # never more than runner_timeout
        with patch("time.time", return_value=execution._work_deadline(short) - 900):
            self.assertTrue(execution._author_time_left(short))
        with patch("time.time", return_value=execution._work_deadline(short) - 899):
            self.assertFalse(execution._author_time_left(short))

    def test_an_unnamed_budget_follows_the_size_of_the_original(self):
        self.assertEqual([execution.default_budgets(tokens) for tokens in (0, 49_999, 50_000, 199_999, 200_000, 499_999, 500_000, 5_000_000)],
                         [{"job_timeout": hours * 3600.0, "runner_timeout": runner * 3600.0}
                          for hours, runner in ((4, 1), (4, 1), (12, 2), (12, 2), (24, 3), (24, 3), (48, 4), (48, 4))])
        small = self.controller()
        job = small.submit(self.selection(small), "sized")
        self.assertEqual((self.read(job, "config.json")["job_timeout"], self.read(job, "config.json")["runner_timeout"]), (14400.0, 3600.0))
        self.wait(small, job)
        named = self.controller(job_timeout=7200, runner_timeout=900)
        self.assertEqual((named._config["job_timeout"], named._config["runner_timeout"]), (7200.0, 900.0))  # the owner's word stands

    @unittest.skipUnless(os.name == "posix", "worker crash uses POSIX signals")
    def test_worker_crash_noticed_after_the_wall_clock_deadline_stays_resumable(self):
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=60, runner_timeout=30)
        job = controller.submit(self.selection(controller), "late-notice")
        self.await_file(self.private(job, "runner-entered"))
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGKILL)
        controller._workers[job["job_id"]].wait(timeout=5)
        self.age_job(job, 7200)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        failed = self.wait(loaded, job)
        self.assertEqual((failed["status"], failed["phase"]), ("failed", "failed"), failed)
        self.assertTrue(failed["resume_available"], failed)
        self.write_runner(delay=0)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assert_original_unchanged()

    # Optimization rollback --------------------------------------------------

    def test_failed_optimization_restores_and_delivers_the_accepted_candidate(self):
        # Before: the broken optimization went to behavior repair and ended failed.
        # The repair policy asks for no optimization, so a controller's agent does: it takes the advice's
        # step in every round but the one where the advice first delivers. The owner named the number of
        # optimization attempts; under the default such a call is refused as one for size alone.
        self.scripted_runner(["good", "bad"])
        controller = self.controller(max_attempts=3, max_optimization_attempts=3, strategy="controller",
                                     controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        job, config = self.direct_job(controller)
        optimized = []

        def agent(role, workspace, prompt, schema, run_dir, **options):
            advised = json.loads((Path(workspace) / "context.json").read_text())["advice"]
            tool, params = advised["step"]["tool"], advised["step"]["params"]
            if (advised.get("next") or {}).get("action") == "deliver" and not optimized:
                optimized.append(advised["next"]["candidate"])
                tool, params = "run_agent", {"role": "optimize"}
            call = {"tool": tool, "arguments_json": json.dumps(params), "request_id": None, "background": None}
            return {"status": "completed", "usage": {"total_tokens": 10}, "result": {"calls": [call], "reason": "test"}}

        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(optimized, ["candidate-1"])
        self.assertEqual(result["result"]["attempts"], 3)
        self.assertEqual(self.control(job, "count").read_text(), "2")
        rounds = [self.read(job, "attempts/%d/runner.json" % index) for index in range(1, 4)]
        self.assertEqual([(item["runner_invoked"], item["phase"]) for item in rounds],
                         [(True, "initial"), (True, "task_optimization"), (False, "restore")])
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), GOOD)
        self.assertIn("return config.get(key, default)", self.git("show", result["branch"] + ":core.py"))
        progress = result["result"]["rewrite_progress"]
        self.assertEqual((progress["behavior_acceptance"], progress["restorations"],
                          progress["failed_optimizations"]), ("passed", 1, 1))
        # A controller job's policy progress is the one its ledger gives (strategies.advice.policy_progress).
        failure = advice.policy_progress(read_state(config))["failed_optimizations"][0]
        self.assertEqual((failure["attempt"], failure["phase"], failure["reason"], failure["failed_checks"]),
                         (2, "task_optimization", "behavior_not_accepted", ["check-1"]))
        self.assertNotIn("task_effort", result["result"])
        self.assert_original_unchanged()

    def test_authoring_stops_early_enough_to_verify_and_deliver(self):
        directory = self.base / "reserve"
        directory.mkdir()
        execution._save(directory / "baseline-result.json", {"checks": [
            {"name": "a", "status": "passed", "duration_seconds": 40.0}, {"name": "b", "status": "not_run"}]})
        config = {"job_dir": str(directory), "created_epoch": 1000.0, "job_timeout": 7200, "runner_timeout": 3600}
        work = 1000 + 7200 - (300 + 3 * 40)  # before a comparison: 300 s plus three times the retained checks' original time
        self.assertEqual(execution._work_deadline(config), work)
        self.assertEqual(execution._work_deadline({**config, "job_timeout": 800}), 1000 + 800 - 200)  # a quarter at most
        for now, runner_timeout, allowed in ((work - 600, 3600, True), (work - 599, 3600, False),
                                             (work - 60, 60, True), (work - 59, 60, False)):
            with patch.object(execution.time, "time", return_value=now):
                self.assertEqual(execution._author_time_left({**config, "runner_timeout": runner_timeout}), allowed)

    def test_a_stop_signal_during_delivery_is_never_swallowed(self):
        # Before: a cancellation or deadline raised while the report or the export was written became a
        # report or export failure, and the job was then written as delivered.
        directory = self.base / "delivery"
        directory.mkdir()
        config = {"job_dir": str(directory), "root": str(self.root), "job_id": "f" * 32}
        with patch("nanolize.report_site.write_report_site", side_effect=execution.JobCancelled("cancelled")):
            with self.assertRaises(execution.JobCancelled):
                execution._deliver_report_site(config, {}, {"status": "not_configured"})
        with patch.object(execution, "write_commit_tree", side_effect=execution.JobBudgetExceeded("deadline")):
            with self.assertRaises(execution.JobBudgetExceeded):
                execution._export_delivery(config, "HEAD", "succeeded")
        # Decision 83, as 77 for the freeze steps: the worker's stops that are RuntimeErrors (its watchdog's, a
        # hold, a terminal record) went into export.json as the copy's own failure, and the job went on.
        for stop in (execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                     execution.JobHeld("The owner held the job"), execution.JobAlreadyTerminal("The job is terminal")):
            with self.subTest(stop=type(stop).__name__), \
                    patch.object(execution, "write_commit_tree", side_effect=stop), self.assertRaises(type(stop)):
                execution._export_delivery(config, "HEAD", "succeeded")
        self.assertEqual([path.name for path in self.base.iterdir() if ".staging-" in path.name], [])
        self.assertFalse((directory / "report-site-error.json").exists())
        self.assertFalse((directory / "export.json").exists())
        # The copy's own failure, a RuntimeError of git's among them, is recorded as before and raises nothing.
        with patch.object(execution, "write_commit_tree", side_effect=RuntimeError("Git operation failed: no space")):
            execution._export_delivery(config, "HEAD", "succeeded")
        self.assertEqual({key: value for key, value in execution._read(directory / "export.json").items()
                          if key in {"status", "error"}}, {"status": "failed", "error": "Git operation failed: no space"})
        self.assertEqual([path.name for path in self.base.iterdir() if ".staging-" in path.name], [])

    def test_a_workers_stop_while_the_report_is_made_or_published_is_never_swallowed(self):
        # The rule of decisions 77 and 83 for the report site: making and publishing it go on from a failure of their
        # own, and took the worker's stops that are RuntimeErrors (its watchdog's, a hold, a terminal record) for one.
        # The delivery then recorded a report failure and went on to the job's terminal record: the stop was lost.
        stops = (execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                 execution.JobHeld("The owner held the job"), execution.JobAlreadyTerminal("The job is terminal"))

        def made(worktree, report, site, **ignored):  # a report site as write_report_site leaves one
            site.mkdir(parents=True)
            (site / "nanolize-report-site.json").write_text("{}")
            return {"status": "generated", "report_id": "r", "site_dir": str(site), "index_path": str(site / "index.html")}

        def job(name):
            directory = self.base / name
            directory.mkdir()
            return directory, {"job_dir": str(directory), "root": str(self.root), "job_id": "f" * 32}
        for number, stop in enumerate(stops):
            directory, config = job("made-" + str(number))
            with self.subTest(step="made", stop=type(stop).__name__), \
                    patch("nanolize.report_site.write_report_site", side_effect=stop), self.assertRaises(type(stop)):
                execution._deliver_report_site(config, {}, {"status": "not_configured"})
            self.assertFalse((directory / "report-site-error.json").exists())
            directory, config = job("published-" + str(number))
            with self.subTest(step="published", stop=type(stop).__name__), \
                    patch("nanolize.report_site.write_report_site", side_effect=made), \
                    patch.object(execution, "_guard"), patch.object(execution, "_event"), \
                    patch("nanolize.report_publication.publish_report_site", side_effect=stop), \
                    self.assertRaises(type(stop)):
                execution._deliver_report_site({**config, "report_repository": "owner/reports"}, {},
                                               {"status": "not_configured"})
            self.assertFalse((directory / "report-publication-error.json").exists())
        # Their own failures, a RuntimeError among them, are recorded as before and raise nothing.
        directory, config = job("own")
        with patch("nanolize.report_site.write_report_site", side_effect=RuntimeError("Git operation failed")):
            self.assertEqual(execution._deliver_report_site(config, {}, {"status": "not_configured"})["status"], "failed")
        self.assertTrue((directory / "report-site-error.json").is_file())
        directory, config = job("own-published")
        with patch("nanolize.report_site.write_report_site", side_effect=made), patch.object(execution, "_guard"), \
                patch.object(execution, "_event"), \
                patch("nanolize.report_publication.publish_report_site", side_effect=RuntimeError("Hosting unavailable")):
            failed = execution._deliver_report_site({**config, "report_repository": "owner/reports"}, {},
                                                    {"status": "not_configured"})
        self.assertEqual((failed["status"], failed["publication_status"]), ("generated", "failed"))
        self.assertTrue((directory / "report-publication-error.json").is_file())

    def test_a_workers_stop_while_the_delivered_code_is_measured_is_never_swallowed(self):
        # Decision 85, the rule of decisions 77 and 83 for the delivery's code-quality record (job_tools.deliver.
        # _code_quality): a delivery never waits on it, and what cannot be measured is recorded as unavailable. It
        # took the worker's stops that are RuntimeErrors (its watchdog's, a hold, a terminal record) for that, and
        # the delivery went on to the job's terminal record without the stop.
        import types
        from nanolize.job_tools import deliver
        directory = self.base / "quality"
        directory.mkdir()
        ctx = types.SimpleNamespace(worktree=directory, job_dir=directory, config={})
        plan = {"size_measurement": {}, "root": str(self.root)}
        for stop in (execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                     execution.JobHeld("The owner held the job"), execution.JobAlreadyTerminal("The job is terminal"),
                     execution.JobCancelled("Owner requested cancellation")):
            with self.subTest(stop=type(stop).__name__), \
                    patch("nanolize.code_size.measure_code_size", side_effect=stop), self.assertRaises(type(stop)):
                deliver._code_quality(ctx, plan)
        self.assertFalse((directory / "code-quality.json").exists())
        # What cannot be measured, a RuntimeError among it, is recorded as before and raises nothing.
        with patch("nanolize.code_size.measure_code_size", side_effect=RuntimeError("Tokenizer unavailable")):
            deliver._code_quality(ctx, plan)
        self.assertEqual(execution._read(directory / "code-quality.json"),
                         {"schema_version": 1, "status": "unavailable", "reason": "RuntimeError"})

    def test_a_workers_stop_while_the_original_tree_is_read_is_no_change_of_it(self):
        # The rule of decisions 77 and 83 where a controller job reads its original worktree before it observes it
        # (job_tools.freeze.original_root: a capture, a comparison). A tree that cannot be read is one that
        # changed, an integrity error that ends the job without a resume; a worker's stop that is a RuntimeError
        # (its watchdog's, a hold, a terminal record) landing while the tree was read was taken for one.
        from nanolize.job_tools import freeze
        directory = self.base / "original"
        (directory / freeze.ORIGINAL).mkdir(parents=True)
        execution._save(directory / "config.json", {"strategy": {"name": "controller"}})
        progress = {"run": {"original": {"commit": "c" * 40, "tree_sha256": "t" * 64}}}
        for stop in (execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                     execution.JobHeld("The owner held the job"), execution.JobAlreadyTerminal("The job is terminal")):
            with self.subTest(stop=type(stop).__name__), \
                    patch.object(execution, "_candidate_tree", side_effect=stop), self.assertRaises(type(stop)):
                freeze.original_root(directory, progress)
        # A tree that cannot be read, a git failure among them, is still a changed one.
        with patch.object(execution, "_candidate_tree", side_effect=RuntimeError("Git operation failed")), \
                self.assertRaisesRegex(execution.CheckpointInvalid, "original worktree changed after it was sealed"):
            freeze.original_root(directory, progress)

    # Watchdog and worker lifecycle -------------------------------------------

    def synthetic_worker(self):
        directory = self.base / "synthetic-worker"
        directory.mkdir()
        config = {"job_dir": str(directory), "execution_authorized": True,
                  "launch_generation": "d" * 32, "launch_owner": "e" * 32 + "-" + "d" * 32,
                  "created_epoch": time.time(), "job_timeout": 60, "owner_profile": "fixture-owner",
                  "active_lock": str(self.base / "synthetic.lock")}
        execution._save(directory / "public.json", {"job_id": "e" * 32, "status": "running", "events": []})
        execution._save(directory / "config.json", config)
        return directory

    def test_watchdog_scans_about_once_a_second_and_writes_only_changes(self):
        directory = self.synthetic_worker()
        scans, writes = [], []
        real_scan, real_save = execution.descendant_identities, execution._save

        def scan(record):
            scans.append(time.monotonic())
            return real_scan(record)

        def save(path, value):
            if Path(path).name == "children.json":
                writes.append(value)
            return real_save(path, value)

        with patch.object(execution, "descendant_identities", side_effect=scan), \
                patch.object(execution, "_save", side_effect=save), \
                patch.object(execution, "_pipeline", side_effect=lambda config: time.sleep(2.6)):
            self.assertEqual(execution._worker(directory / "config.json"), 0)
        self.assertGreaterEqual(len(scans), 2)
        self.assertLessEqual(len(scans), 4)  # Was a /proc scan (and fsync) every 0.1 s.
        self.assertTrue(writes)
        self.assertTrue(all(earlier != later for earlier, later in zip(writes, writes[1:])),
                        "children.json was rewritten without a change")

    def test_watchdog_tolerates_transient_write_errors_but_not_persistent_ones(self):
        real_save, base = execution._save, self.base
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                self.base = base / ("watchdog-" + str(persistent))
                self.base.mkdir()
                directory = self.synthetic_worker()
                remaining = [3]

                def flaky(path, value):
                    if Path(path).name == "children.json" and (persistent or remaining[0]):
                        remaining[0] -= 1
                        raise OSError("transient shared filesystem error")
                    return real_save(path, value)

                with patch.object(execution, "_save", side_effect=flaky), \
                        patch.object(execution, "WATCHDOG_SCAN_INTERVAL", 0.25, create=True), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}), \
                        patch.object(execution, "_pipeline", side_effect=lambda config: time.sleep(8 if persistent else 2.5)):
                    code = execution._worker(directory / "config.json")
                if persistent:
                    self.assertEqual(code, 1)
                    self.assertIn("Owned resource tracking failed", (directory / "failure.json").read_text())
                    # Its own type, which a step that goes on from a RuntimeError of its own lets pass (decision 77).
                    self.assertEqual(json.loads((directory / "failure.json").read_text())["type"],
                                     "ResourceTrackingFailed")
                else:
                    self.assertEqual(code, 0)
                    self.assertFalse((directory / "failure.json").exists())

    def test_a_late_worker_leaves_a_failed_record_unchanged(self):
        # Before: a worker started after its launch was marked failed relabelled the
        # record "cancelled" although nobody cancelled it.
        directory = self.synthetic_worker()
        failed = {"job_id": "e" * 32, "status": "failed", "phase": "failed", "error": "Worker startup failed.",
                  "cleanup_pending": True, "resume_available": False, "events": []}
        execution._save(directory / "public.json", failed)
        execution._save(directory / "failure.json", {"type": "RuntimeError", "message": "Submission is uncertain"})
        with patch.object(execution, "_pipeline", side_effect=AssertionError("a late worker must not run")):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        self.assertEqual(json.loads((directory / "public.json").read_text()), failed)
        self.assertIn("uncertain", (directory / "failure.json").read_text())
        self.assertFalse((directory / "budget.json").exists())

    def test_a_record_turning_terminal_mid_run_is_left_as_recorded(self):
        directory = self.synthetic_worker()

        def pipeline(config):
            execution._event(directory, "failed", "The execution worker could not be started.", status="failed",
                             error="Worker startup failed.", cleanup_pending=True)
            execution._event(directory, "refactoring", "A late worker carries on.")

        with patch.object(execution, "_pipeline", side_effect=pipeline), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        record = json.loads((directory / "public.json").read_text())
        self.assertEqual((record["status"], record["error"], record["cleanup_pending"]),
                         ("failed", "Worker startup failed.", True))
        self.assertFalse((directory / "failure.json").exists())

    # Public status updates --------------------------------------------------

    def queued_job(self):
        controller = self.controller()
        job, _ = self.direct_job(controller, "status-race")
        return controller, job, self.private(job, ".")

    def test_concurrent_public_updates_are_serialized_across_processes(self):
        _, _, directory = self.queued_job()
        code = ("import sys; from nanolize import execution\n"
                "for i in range(20): execution._event(sys.argv[1], 'refactoring', sys.argv[2] + '-' + str(i))\n")
        env = {**os.environ, "PYTHONPATH": str(Path(execution.__file__).resolve().parent.parent)}
        writers = [subprocess.Popen([sys.executable, "-c", code, str(directory), "w" + str(n)], env=env)
                   for n in range(4)]
        self.assertEqual([writer.wait(timeout=60) for writer in writers], [0, 0, 0, 0])
        messages = {event["message"] for event in json.loads((directory / "public.json").read_text())["events"]}
        self.assertEqual({"w%d-%d" % (n, i) for n in range(4) for i in range(20)} - messages, set())

    def test_cancellation_racing_a_terminal_result_never_replaces_it(self):
        controller, job, directory = self.queued_job()
        execution._event(directory, "verifying", "Worker is running.")
        result = {"summary": "fixture result", "attempts": 1}
        real_save = execution._save
        finished = []

        def worker_finishes():
            finished.append(execution._event(directory, "completed", "Done.", status="completed_with_gaps",
                                             result=result, resume_available=False))

        def save(path, value):
            outcome = real_save(path, value)
            if Path(path).name == "cancel.json" and not finished:
                # The worker saves its terminal result while cancel() is mid-update.
                thread = threading.Thread(target=worker_finishes)
                thread.start()
                thread.join(timeout=0.5)
                save.thread = thread
            return outcome

        with patch.object(execution, "_save", side_effect=save):
            controller.cancel(job["job_id"])
            save.thread.join(timeout=10)
            controller.cleanup(job["job_id"])
        final = controller.status(job["job_id"])
        self.assertEqual(final["status"], "completed_with_gaps", final)
        self.assertEqual(final["result"], result)

    def test_worker_stop_after_a_terminal_result_keeps_it_despite_cancellation(self):
        directory = self.synthetic_worker()
        result = {"summary": "fixture result"}

        def finish_then_late_signal(config):
            # The worker saves its result; a cancellation arrives just after it.
            execution._event(directory, "completed", "Done.", status="succeeded", result=result, resume_available=False)
            execution._save(directory / "cancel.json", {"owner_profile": "fixture-owner"})
            raise execution.JobCancelled("late signal")

        with patch.object(execution, "_pipeline", side_effect=finish_then_late_signal), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        record = json.loads((directory / "public.json").read_text())
        self.assertEqual((record["status"], record["result"]), ("succeeded", result))

    def test_released_cleanup_restores_the_terminal_phase(self):
        # Before: the phase stayed "cleanup_pending" after the release.
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "released"))
        self.await_job_exit(controller, job)
        execution._event(self.private(job, "."), "cleanup_pending", "Fixture: shutdown not yet confirmed.",
                         status=job["status"], cleanup_pending=True)
        self.assertEqual(controller.status(job["job_id"])["actions"], ["cleanup"])
        released = controller.cleanup(job["job_id"])
        self.assertEqual((released["status"], released["phase"], released["cleanup_pending"]),
                         ("completed_with_gaps", "completed", False))
        self.assertTrue(released["result"])

    def test_status_and_cancel_never_hang_behind_a_stopped_lock_holder(self):
        # Before: a holder stopped inside public.lock blocked every reader indefinitely.
        controller, job, directory = self.queued_job()
        record = directory / "public.json"
        old = time.time() - 60
        os.utime(record, (old, old))  # Stale, so status() wants to settle it under the lock.
        outcome = {}

        def attempt(name, operation):
            try:
                outcome[name] = operation(job["job_id"])
            except Exception as error:  # noqa: BLE001 - the test inspects it.
                outcome[name] = error

        with (directory / "public.lock").open("a+b") as holder, \
                patch.object(execution, "RECORD_LOCK_TIMEOUT", 0.3):
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
            readers = [threading.Thread(target=attempt, args=(name, operation), daemon=True)
                       for name, operation in (("status", controller.status), ("cancel", controller.cancel))]
            for reader in readers:
                reader.start()
            for reader in readers:
                reader.join(10)
            blocked = [reader.is_alive() for reader in readers]
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        for reader in readers:
            reader.join(10)
        self.assertEqual(blocked, [False, False])
        self.assertEqual(outcome["status"]["status"], "queued")  # Unsettled now; a later poll retries.
        self.assertIsInstance(outcome["cancel"], TimeoutError)
        self.assertFalse((directory / "cancel.json").exists())


if __name__ == "__main__":
    unittest.main()
