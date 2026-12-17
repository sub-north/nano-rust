# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline where something else is under it: a real worker that stops for it and is resumed, how a
worker settles that stop for a single job and for each job of a pair, which resume reaches a draft job that paused
by itself, and the step with its checks on a compute node.

In a module of its own because each class takes a fixture of another test module (the worker's, the pair's, the
scheduler's), and those modules reach test_scope_baseline_job through test_run_dashboard: imported from there,
they would close a circle. Nothing imports this module."""
import contextlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_scope_baseline_job as jobs
import test_check_executor as nodes
import test_execution_control as control
import test_first_baseline_node_kind as kinds
import test_pair_jobs as pairs
from controller_fixture import ControllerAgent
from nanolize import check_executor, execution, scope_baseline

PASS, ScopeJob = jobs.PASS, jobs.ScopeJob


class WorkerTests(ScopeJob):
    """A real worker that stops for its scope baseline, and its resume through the job's controller."""
    EXPORTS = 6
    wait = fixture.ExecutionTests.wait
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit

    def test_a_worker_pauses_for_its_scope_baseline_and_a_resume_through_the_controller_goes_on(self):
        # The path every stopped job takes, and no test took: the tests raised the stop out of a tool call and
        # ended there.
        agent = ControllerAgent(self.base / "controller-agent", (), "follow")
        controller = self.controller(strategy="controller", controller_policy=agent.policy())
        job = controller.submit(self.selection(controller), "scope")

        def stop():  # a failed assertion must not leave a worker running past the test
            if controller.status(job["job_id"])["status"] not in execution.ENDED:
                controller.cancel(job["job_id"])
                self.wait(controller, job, timeout=120)
            self.await_job_exit(controller, job)
        self.addCleanup(stop)
        directory = self.private(job, "")
        paused = self.wait(controller, job, timeout=180)
        self.assertEqual((paused["status"], paused.get("waits_for"), paused["resume_available"], paused.get("error")),
                         ("paused", "scope_failures", True, None), paused)
        self.assertIn("found 6 new scope failures in one run", paused["events"][-1]["message"])
        self.assertIn("more than the 5 a job goes on with by itself", paused["events"][-1]["message"])
        self.assertEqual(json.loads((directory / "failure.json").read_text())["type"], "ScopeFailures")
        self.assertFalse((directory / "checkpoint.json").exists())  # in its freeze: nothing is sealed yet
        self.assertFalse((directory / "authoring").exists())        # and no author was called
        self.await_job_exit(controller, job)
        record = json.loads((directory / scope_baseline.RECORD).read_text())
        self.assertEqual([(run["status"], run.get("stopped"), run["new_findings"]) for run in record["runs"]],
                         [("failed", True, 6)])
        resumed = controller.resume(job["job_id"])
        self.assertEqual((resumed["status"], resumed.get("waits_for")), ("queued", None), resumed)
        self.assertIn("Resuming the job in its freeze", resumed["events"][-1]["message"])
        # The freeze goes on after the steps that ran: the capture reuses its run and stops nothing, and the
        # contract is sealed with the record among its frozen files.
        self.await_file(directory / "checkpoint.json", timeout=180)
        self.assertIn(str(directory / scope_baseline.RECORD), json.loads((directory / "checkpoint.json").read_text())["frozen_hashes"])
        self.assertEqual(len(json.loads((directory / scope_baseline.RECORD).read_text())["runs"]), 1)
        self.assertNotEqual(controller.status(job["job_id"])["status"], "paused")


class SettledTests(unittest.TestCase):
    """How a worker settles a scope baseline that stopped its job (execution._worker), for a single job and for
    each job of a pair. The pipeline is stood in for by the stop itself."""
    synthetic_worker = control.ExecutionControlTests.synthetic_worker

    def setUp(self):
        import tempfile
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.other = self.base / "jobs" / ("f" * 32)

    def settled(self, role=None, *, left=None, hold=None):
        """(the job's record, its partner's record or None, the controller made for its partner) once a worker
        whose freeze raised the stop has ended. ``left``: the run time the job has left, where the test says."""
        from nanolize import pair
        directory = self.synthetic_worker()
        config = json.loads((directory / "config.json").read_text())
        config.update(strategy={"name": "controller"}, job_id="e" * 32)
        if role:
            self.other.mkdir(parents=True)
            execution._save(self.other / "public.json", {"job_id": "f" * 32, "status": "running", "phase": "baseline",
                                                         "events": []})
            config["pair"] = {"role": role, "partner_job_id": "f" * 32, "partner_job_dir": str(self.other),
                              "partner_root": str(self.base / "clone")}
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "worktree").mkdir()  # its freeze is under way
        stop = execution.ScopeFailures(6, 6, "extra")
        with patch.object(execution, "_pipeline", side_effect=stop), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}), \
                patch.object(pair, "controller") as partner, \
                (patch.object(execution, "_budget_remaining", return_value=left) if left is not None else patch.object(
                    execution, "WORKER_EXIT_WAIT", execution.WORKER_EXIT_WAIT)):
            if hold is not None:
                partner.return_value.hold.side_effect = hold
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        read = lambda path: json.loads((path / "public.json").read_text())
        return read(directory), read(self.other) if role else None, partner

    def test_a_draft_job_that_pauses_by_itself_leaves_one_note_on_its_main_jobs_record(self):
        # Before: nothing on the main job's record said that its draft waits. Whoever followed the main job
        # learned it at the import, from the event that the draft was given up.
        record, main, partner = self.settled("draft")
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]),
                         ("paused", "scope_failures", True))
        self.assertEqual([event.get("codes") for event in record["events"] if event.get("codes")], [])  # none on itself
        [note] = main["events"]
        self.assertEqual((note["codes"], main["status"], note["phase"]), (["draft_paused"], "running", "baseline"))
        self.assertIn("The draft job of this pair (" + "e" * 32 + ") paused by itself", note["message"])
        # Before: "A resume of this job resumes it, and so does a resume by its own id".
        self.assertIn("A resume of this job does not resume it: it goes on with what it found when it is resumed by "
                      "its own id (nanolize job-resume), which is its owner's word on that job", note["message"])
        partner.assert_not_called()  # a draft job stops nobody

    def test_a_main_job_that_pauses_asks_its_draft_job_to_hold_and_notes_what_came_of_it(self):
        record, _, partner = self.settled("main")
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "scope_failures"))
        partner.return_value.hold.assert_called_once_with("f" * 32, with_main=True)
        self.assertEqual([event.get("codes") for event in record["events"]][-2:], [None, ["draft_held"]])
        self.assertIn("found 6 new scope failures in one run", record["events"][-2]["message"])
        self.assertIn("was asked to hold after its current step", record["events"][-1]["message"])

    def test_a_draft_job_that_does_not_take_the_hold_is_named_on_the_main_jobs_record(self):
        record, _, _ = self.settled("main", hold=OSError("its record could not be written"))
        self.assertEqual((record["status"], [event.get("codes") for event in record["events"]][-1]),
                         ("paused", ["draft_not_reached"]))
        self.assertIn("did not take the hold (OSError); hold or cancel it by its id", record["events"][-1]["message"])

    def test_a_stop_with_no_run_time_left_ends_the_job_and_offers_no_resume(self):
        # Before: the job ended failed and not resumable with the words of the pause, "or resume this one".
        record, _, _ = self.settled(left=0.0)
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), ("failed", None, False))
        self.assertIn("this job has no run time left, so nothing continues it", record["error"])
        self.assertIn("The job's " + scope_baseline.RECORD + " names what was found. Start a new run", record["error"])
        self.assertNotIn("resume", record["error"])
        # With time left the same stop is the pause, with its own words.
        self.base = self.base / "with-time"
        self.base.mkdir()
        record, _, _ = self.settled()
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "scope_failures"))
        self.assertIn("resume this one", record["events"][-1]["message"])
        # A draft job without run time left: no new run is its owner's to start, its main job goes on.
        self.base = self.base.parent / "a-draft-job"
        self.base.mkdir()
        self.other = self.base / "jobs" / ("f" * 32)
        record, main, _ = self.settled("draft", left=0.0)
        self.assertEqual((record["status"], record["resume_available"], main["events"]), ("failed", False, []))
        self.assertIn("This is the draft job of a pair: its main job goes on and writes the first implementation itself.",
                      record["error"])
        self.assertNotIn("Start a new run", record["error"])


class PairResumeTests(pairs.PairJobs, unittest.TestCase):
    """Which resume reaches a draft job that paused by itself for its scope baseline: what the note on the main
    job's record and the run skill tell a host. The one by its own id, and not its main job's."""

    def paused_draft(self):
        self.submit()
        main, draft = (Path(config["job_dir"]) for config in (self.main, self.draft))
        execution._update_public(draft, lambda record: execution._paused(
            record, "The scope baseline found 6 new scope failures in one run.", waits_for="scope_failures"))
        return main, draft

    @contextlib.contextmanager
    def under_way(self, main):
        """With the main job's worker at work (its freeze, on a node), so that the controller finds the job
        running; gives the mock that takes the launches."""
        running = lambda directory: {"handle": "main", "owner": "owner"} if Path(directory) == main else None
        with patch.object(self.owner, "_resource", side_effect=running), patch.object(self.owner, "_backend") as backend, \
                patch.object(self.owner, "_launch") as launched:
            backend.kind, backend.poll.return_value = "local", {"terminal": False, "state": "running"}
            yield launched

    def test_a_resume_of_the_main_job_leaves_the_draft_job_paused_and_a_resume_by_its_own_id_takes_it_on(self):
        main, draft = self.paused_draft()
        launches = lambda launched: [call.args[0]["job_id"] for call in launched.call_args_list]
        waits = lambda: tuple(self.status(self.draft).get(key) for key in ("status", "waits_for", "resume_available"))
        notes = lambda: [event["message"] for event in self.status(self.main)["events"]
                         if "draft_not_resumed" in event.get("codes", [])]
        # Before: a resume of the main job resumed it. A host that nobody attends leaves a job paused for its scope
        # baseline as it is, and resumes a main job that waits for its compute node, each as it is told: that resume
        # started the draft job, whose authors then wrote for a selection its owner had not seen.
        execution._update_public(main, lambda record: execution._paused(
            record, "The compute node cannot be used.", waits_for="check_executor_unavailable"))
        with patch.object(self.owner, "_launch") as launched:
            answered = self.owner.resume(self.main["job_id"])
        self.assertEqual((launches(launched), answered["status"]), ([self.main["job_id"]], "queued"))
        self.assertEqual(waits(), ("paused", "scope_failures", True))
        [said] = notes()  # on the main job's record: that it stays paused, and how it is resumed
        self.assertIn("The draft job of this pair (" + self.draft["job_id"] + ") stays paused for its scope baseline: a "
                      "resume of this job does not resume it", said)
        self.assertIn("It goes on with what it found when it is resumed by its own id (nanolize job-resume)", said)
        self.assertIn("left paused, this job's import finds it so, and this job writes the first implementation itself", said)
        # Nor does a resume that finds the main job under way, which starts nothing of the main job either, whoever
        # resumes (here the visitor of a public review). (Before: that one started the draft job too.) The record
        # says it once while the sentence stands among its events: such a main job is resumed many times.
        with self.under_way(main) as launched:
            self.owner.resume(self.main["job_id"], visitor=True)
        self.assertEqual((launches(launched), waits(), notes()), ([], ("paused", "scope_failures", True), [said]))
        # Resumed by its own id, which is its owner's word on that job, it goes on.
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.draft["job_id"])
        self.assertEqual((launches(launched), waits()), ([self.draft["job_id"]], ("queued", None, True)))
        self.assertIn("Resuming the job in its freeze", self.status(self.draft)["events"][-1]["message"])
        # Everything else a main job's resume does for its draft job stays: one that paused for anything but its
        # scope baseline (here with the pair's hold) is taken along, also while the main job is under way.
        execution._update_public(draft, lambda record: execution._paused(record, "Held."))
        with self.under_way(main) as launched:
            answered = self.owner.resume(self.main["job_id"])
        self.assertEqual((launches(launched), answered["status"], self.status(self.draft)["status"], notes()),
                         ([self.draft["job_id"]], "queued", "queued", [said]))

    def test_neither_a_step_by_hand_nor_a_cancel_of_the_main_job_brings_such_a_draft_job_back(self):
        from nanolize import job_debug
        main, draft = self.paused_draft()
        self.frozen(self.main)
        execution._update_public(main, lambda record: execution._paused(record, "Held."))
        # By hand the import is refused while the draft job has not ended, and its refusal said that a resume of the
        # main job brings the draft job back. Not this one: the refusal says what does.
        [taken] = job_debug.step(main, 1, allow_execution=True)
        self.assertEqual((taken["tool"], taken["result"]["outcome"]), ("import_draft", "blocked"), taken)
        self.assertIn("has not ended for this pair (paused): it is paused for its scope baseline and goes on when it is "
                      "resumed by its own id, not by a resume of this job", taken["result"]["reason"])
        self.assertNotIn("brings it back", taken["result"]["reason"])
        self.assertEqual((self.status(self.draft)["status"], self.status(self.draft).get("waits_for")),
                         ("paused", "scope_failures"))
        # What the rule reads is the paused record, and a cancel ends the pause. A cancel of the main job reaches the
        # draft job, which is in its freeze and has no checkpoint: it ends without a resume offered, so the main
        # job's resume, which takes a cancelled draft job along where it can, cannot bring this one back.
        self.owner.cancel(self.main["job_id"])
        ended = self.status(self.draft)
        self.assertEqual((ended["status"], ended.get("waits_for"), ended["resume_available"]), ("cancelled", None, False))
        execution._event(main, "cancelled", "Stopped.", status="cancelled", resume_available=True)
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.main["job_id"]])
        self.assertEqual(self.status(self.draft)["status"], "cancelled")
        self.assertIn("was not resumed (ResumeUnavailable)", self.status(self.main)["events"][-1]["message"])

    def test_a_resume_by_the_draft_jobs_own_id_resumes_it_alone(self):
        main, draft = self.paused_draft()
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.draft["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.draft["job_id"]])
        self.assertEqual(self.status(self.draft)["status"], "queued")
        # Its owner's cancel by its own id is recorded as the owner's stop of this job: what a later resume of the
        # main job leaves as it is (test_pair_jobs pins that).
        self.owner.cancel(self.draft["job_id"])
        self.assertTrue((draft / execution.OWNER_STOP).is_file())


class NodeTests(kinds.OnNodes, ScopeJob):
    """The step in a job whose checks run on a compute node: the suite's scheduler, whose node is this machine.
    A worker runs the freeze up to its first capture."""

    def started(self):
        # Each check may take half an hour by what it declares, and takes a moment: a batch that asks by the
        # checks' limits asks for more than half an hour, one that asks by what was measured for some minutes.
        for check in self.manifest["checks"]:
            check["timeout"] = 1800
        # No allocation stays for the job's next batch (keep_alive 0): each batch is a submission of its own,
        # which the scheduler counts and can refuse.
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS},
                                     check_executor={"kind": "slurm", "queue_timeout": 1, "keep_alive": 0})
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        return config

    def scheduled(self, **at_the_step):
        """The suite's scheduler, and what it had been sent when the step began ([requests, sbatch calls]).
        ``at_the_step``: what the scheduler does from then on (its faults)."""
        scheduler, real, began = self.cluster(nodes.Scheduler()), scope_baseline.build, []

        def build(*arguments, **options):
            began[:] = [len(scheduler.requests), len(scheduler.ran("sbatch"))]
            vars(scheduler).update(at_the_step)
            return real(*arguments, **options)
        patcher = patch.object(scope_baseline, "build", build)
        patcher.start()
        self.addCleanup(patcher.stop)
        return scheduler, began

    def test_the_steps_batches_run_on_the_node_and_ask_for_the_time_the_baseline_measured(self):
        scheduler, began = self.scheduled()
        status, record = self.launch(self.started())
        self.assertEqual((status, record["status"]), (0, "running"), record.get("error"))
        found = self.captured()["result"]["scope_baseline"]
        self.assertEqual((found["run"]["status"], found["run"]["checks"], found["run"]["failed"], found["checks"]),
                         ("failed", 3, 1, 1))
        # Three batches of the step went to the node: every retained check in the tree, what failed there a
        # second time, and that once more on the unchanged original. The recipes and the tree are this machine's.
        sent = scheduler.requests[began[0]:]
        self.assertEqual([request["function"] for request in sent], ["_run_checks"] * 3)
        # Each asks for a time by what the job measured of these checks (some minutes), not by their limits: the
        # capture's own batch, which had nothing measured yet, asked for the most a batch may take.
        times = [int(next(part for part in argv if part.startswith("--time=")).split("=")[1])
                 for argv in scheduler.ran("sbatch")]
        asked = times[began[1]:]
        self.assertEqual(len(asked), 3)
        self.assertTrue(all(check_executor.MEASURED_MARGIN <= minutes < 30 for minutes in asked), times)
        self.assertEqual(times[began[1] - 1], check_executor.MAX_BATCH_MINUTES, times)
        self.assertEqual(json.loads((self.job_dir / scope_baseline.RECORD).read_text())["runs"][0]["status"], "failed")

    def test_a_node_that_cannot_be_used_for_the_steps_batch_leaves_the_run_out_and_fails_nothing(self):
        scheduler, began = self.scheduled(refuse=True)  # the scheduler refuses every batch from the step on
        status, record = self.launch(self.started())
        self.assertEqual((status, record["status"], record.get("waits_for")), (0, "running", None), record.get("error"))
        result = self.captured()["result"]
        self.assertEqual((result["outcome"], result["scope_baseline"]["run"]["status"], result["scope_baseline"]["run"]["reason"]),
                         ("ready", "unavailable", "check_node_unavailable"))
        self.assertEqual(len(self.events("scope_baseline_unavailable")), 1)
        self.assertIn("could not be made (check_node_unavailable)", self.events("scope_baseline_unavailable")[0])
        self.assertFalse((self.job_dir / scope_baseline.TREE).exists())  # removed: no design tries a file in it
        self.assertEqual(scope_baseline.failures(self.job_dir), {})
        # The capture itself is on record, and the job's checks stay on the node: nothing moved them here for it.
        self.assertEqual(self.place()["kind"], "slurm")


if __name__ == "__main__":
    unittest.main()
