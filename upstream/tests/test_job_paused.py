# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The paused status of controller jobs: a job that waits for its owner has not failed.

An owner hold and a wait for the owner's answer end the worker and leave a controller job
``paused`` with the reason it waits: resumable once nothing it waits for is left, and cancellable.
An unavailable author runner is an error, so that job stays failed with a resume offer, and fixed
jobs keep the record they always had. PausedWorkerTests run real workers (controller_fixture's
offline agent); the other classes build their jobs in this process.
"""
import io
import json
import re
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import test_controller_worker as worker
import test_execution as fixture
import test_run_dashboard as pages
import test_run_watch as watching

from nanolize import execution, execution_server, job_debug, run_dashboard, run_watch
from nanolize.job_tools import freeze, invoke, read_journal
from nanolize.strategies import fixed

HOLD = {"reason": "owner_hold", "awaiting": []}
ASKED = {"reason": "awaiting_clarification", "awaiting": ["clarification-1"]}


class PausedWorkerTests(unittest.TestCase):
    """What a real worker leaves when a hold or an owner wait ends it."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit
    start = worker.ControllerWorkerTests.start
    stop = staticmethod(worker.ControllerWorkerTests.stop)
    finish = worker.ControllerWorkerTests.finish

    def test_an_owner_hold_pauses_a_controller_job_which_can_then_be_resumed_or_cancelled(self):
        self.write_runner(delay=1.5)
        controller, job, _ = self.start()
        directory = self.private(job, "")
        self.await_file(directory / "authoring/.nanolize-rewrite/runner-entered", timeout=60)
        controller.hold(job["job_id"])
        held = self.finish(controller, job, "paused")
        self.assertEqual((held["phase"], held["pause"], held["resume_available"]), ("paused", HOLD, True), held)
        self.assertNotIn("error", held)  # a pause is no failure
        self.assertIn("Held by the owner", held["events"][-1]["message"])
        self.assertEqual(json.loads((directory / "failure.json").read_text())["type"], "JobHeld")
        self.await_job_exit(controller, job)
        held = controller.status(job["job_id"])
        self.assertEqual((held["status"], held["actions"]), ("paused", ["cancel", "resume"]))  # the worker is gone: still no failure
        cancelled = self.cancel(controller, job)
        self.assertEqual((cancelled["status"], cancelled["resume_available"], cancelled["actions"]),
                         ("cancelled", True, ["resume"]), cancelled)
        self.assertNotIn("pause", cancelled)

    def test_the_owners_adopting_resume_continues_a_held_job_on_other_code_from_another_machine(self):
        # The use the adopting resume is for: the owner holds a job, and resumes it with a fixed nanolize
        # from another machine. Before, the resume was refused for the code alone (RuntimeMismatch).
        from nanolize.job_runner import holding
        self.write_runner(delay=6)
        controller, job, _ = self.start()
        job_id, directory = job["job_id"], self.private(job, "")
        self.await_file(directory / "authoring/.nanolize-rewrite/runner-entered", timeout=60)
        controller.hold(job_id)
        before = json.loads((directory / "config.json").read_text())
        other = {"version": "9.9.9", "digest": "f" * 64}
        # The adopting resume comes when the job has stopped. Sent while its worker still runs it (the author
        # call the hold waits for), it is refused before anything is touched. Before that rule it took the
        # pending hold back, as a resume of a running job does, adopted nothing and answered "running": the
        # job ran on, on its old code, unheld, and nothing said so.
        with patch.object(execution.runtime, "identity", return_value=other), self.assertRaisesRegex(
                RuntimeError, r"has not stopped: its worker runs it on nanolize .*\), and this session runs 9\.9\.9 "
                              r"\(ffffffffffff\)\. .* hold it \(nanolize job-hold\) and resume it with adopt_runtime "
                              "when its status is paused"):
            controller.resume(job_id, adopt_runtime=True)
        self.assertTrue(holding(directory))  # the hold stands, and so does the owner's stop
        self.assertEqual(json.loads((directory / execution.OWNER_STOP).read_text())["action"], "hold")
        self.assertEqual(json.loads((directory / "config.json").read_text()), before)
        self.finish(controller, job, "paused")
        self.await_job_exit(controller, job)
        self.assertEqual(json.loads((directory / "config.json").read_text()), before)
        # The held worker said that it ended, beside its lease: a reader that cannot see its process
        # takes the launch for ended at once. The lease is made another machine's, as a resume from
        # another node finds it.
        lease = directory / "launches" / before["launch_generation"] / "lease.json"
        self.assertTrue(lease.with_name("exited.json").is_file())
        handle = json.loads(lease.read_text())
        handle["machine"] = {"host": "another-node", "boot_id": "0" * 8, "pid_namespace": "pid:[1]"}
        lease.write_text(json.dumps(handle))
        with patch.object(execution.runtime, "identity", return_value=other):
            held = controller.status(job_id)
            # Paused by the owner's hold, waiting for nothing else; no plain resume, the adopting one named.
            self.assertEqual((held["status"], held["pause"], held.get("waits_for"), held["resume_available"],
                              held.get("adopt_runtime_available"), held["actions"]),
                             ("paused", HOLD, None, False, True, ["cancel"]), held)
            with self.assertRaisesRegex(execution.RuntimeMismatch, "resume it with adopt_runtime"):
                controller.resume(job_id)
            started = time.monotonic()
            resumed = controller.resume(job_id, adopt_runtime=True)
            self.assertLess(time.monotonic() - started, 15)  # no watch of a heartbeat: the worker said it ended
            self.assertNotIn("pause", resumed)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual({key: config["runtime"][key] for key in ("version", "digest")}, other)
        self.assertEqual([{key: entry[key] for key in ("version", "digest")} for entry in config["runtime"]["history"]],
                         [before["runtime"]])
        result = self.finish(controller, job)  # the job goes on to its end on the worker the resume started
        adopted = [event["message"] for event in result["events"] if event.get("codes") == ["runtime_adopted"]]
        self.assertEqual(len(adopted), 1, result["events"])
        self.assertIn("and is continued on 9.9.9 (ffffffffffff) from here on. The operation contract is unchanged", adopted[0])
        # The delivery's result says which code the job ran on before the one that delivered it.
        self.assertEqual(result["result"]["runtime_history"], [{
            "version": before["runtime"]["version"], "digest": before["runtime"]["digest"][:12],
            "left": config["runtime"]["history"][0]["left"]}])

    def await_start(self, directory, tool, timeout=60):
        """Wait until the worker's journal says that ``tool`` has started."""
        deadline = time.monotonic() + timeout
        while not any(entry["kind"] == "start" and entry["op"]["tool"] == tool for entry in read_journal(directory)):
            self.assertLess(time.monotonic(), deadline, tool + " never started")
            time.sleep(0.05)

    def test_an_owner_hold_pauses_a_controller_job_in_its_freeze_and_a_resume_goes_on_after_the_steps_that_ran(self):
        # Two jobs held during their freeze ran on for more than an hour (2026-11-17): a worker took a hold only once
        # the job had a checkpoint, which the seal writes; the job went through its whole freeze and held after the
        # seal. The freeze is the mainline's (no controller round is held before the first comparison), so the hold
        # comes while the mainline captures the baseline (the check takes a while), with one freeze step done.
        # Before that rule the hold came while the agent answered the round after create_workspace.
        slow = "import runpy, time; time.sleep(1.5); runpy.run_path('tests/test_core.py', run_name='__main__')"
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", slow]
        controller, job, agent = self.start()
        job_id, directory = job["job_id"], self.private(job, "")
        self.await_start(directory, "capture_baseline")
        answer = controller.hold(job_id)
        self.assertEqual(answer["hold"], {"requested": True, "takes_effect": "current_step"})
        held = self.finish(controller, job, "paused")
        self.assertEqual((held["phase"], held["pause"], held["resume_available"]), ("paused", HOLD, True), held)
        self.assertNotIn("error", held)
        self.assertIn("Held by the owner", held["events"][-1]["message"])
        self.assertFalse(execution._has_checkpoint(directory))  # paused in its freeze, with no checkpoint
        journal = lambda: worker.ControllerWorkerTests.journal(self, job)  # noqa: E731
        # The step the hold arrived in finished, and the seal after it was not taken.
        self.assertEqual([(entry["tool"], entry["status"], entry["caller"]) for entry in journal()],
                         [("create_workspace", "ok", fixed.CALLER), ("capture_baseline", "ok", fixed.CALLER)])
        self.await_job_exit(controller, job)
        self.assertEqual(controller.status(job_id)["actions"], ["cancel", "resume"])
        resumed = controller.resume(job_id)
        self.assertNotIn("pause", resumed)
        self.assertIn("Resuming the job in its freeze", resumed["events"][-1]["message"])
        self.finish(controller, job)  # the mainline goes on with the freeze; the agent, once asked, follows the advice
        self.assertTrue(execution._has_checkpoint(directory))
        ran = [entry["tool"] for entry in journal() if entry["status"] == "ok" and entry["tool"] in freeze.NEXT_ORDER]
        # Each freeze step ran once for the job, whichever launch ran it; none was run again after the resume.
        self.assertEqual(sorted(ran), sorted(set(ran)))
        self.assertTrue({"create_workspace", "capture_baseline", "seal_contract"} <= set(ran), ran)
        # No round was held in either launch's freeze: the agent's first round, numbered 1, came in the resumed
        # launch once the first comparison had returned.
        chosen = [(entry["session"], entry["tool"], entry["ref"]) for entry in journal() if "ref" in entry]
        self.assertEqual(chosen, [(2, "select_candidate", {"round": 1, "index": 0}),
                                  (2, "deliver", {"round": 2, "index": 0})])
        self.assertEqual(sorted(agent.contexts()), [1, 2])

    def test_a_clarification_wait_ends_the_worker_and_pauses_the_job_until_the_owner_answers(self):
        # The agent asks in its first round, which comes once the mainline's first comparison has returned. (Its
        # script began with a freeze batch, the job's first steps before the rule of the first comparison; under
        # the rule that batch was a round of refused calls, and the test passed all the same.)
        ask = [["request_clarification", {"question": "Should a present but false value win?", "wait": True}]]
        controller, job, _ = self.start([ask], policy=worker.ATTENDED)
        job_id, directory = job["job_id"], self.private(job, "")
        waiting = self.finish(controller, job, "paused")
        self.assertEqual((waiting["phase"], waiting["pause"], waiting["resume_available"], waiting["actions"]),
                         ("paused", ASKED, False, ["cancel"]), waiting)
        # The mainline's steps to the first comparison, then the question, the one call of the one round: every line.
        asked = worker.ControllerWorkerTests.journal(self, job)
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in asked],
                         [*[(name, fixed.CALLER) for name in worker.FIRST], ("request_clarification", worker.CHOSEN)])
        self.assertEqual((asked[-1]["status"], asked[-1]["ref"]), ("stopped", {"round": 1, "index": 0}))
        self.assertNotIn("error", waiting)
        self.assertIn("answer the controller's question (nanolize job-answer)", waiting["events"][-1]["message"])
        self.assertEqual(json.loads((directory / "failure.json").read_text())["type"], "AwaitingOwner")
        self.await_job_exit(controller, job)  # the wait holds no compute
        with self.assertRaisesRegex(execution.AwaitingAnswer, "clarification-1"):
            controller.resume(job_id)
        self.assertEqual(controller.status(job_id)["status"], "paused")  # the refusal changed nothing
        job_debug.answer(directory, "clarification-1", "Yes: a present value is returned even when it is false.")
        answered = controller.status(job_id)
        self.assertEqual((answered["status"], answered["pause"], answered["resume_available"], answered["actions"]),
                         ("paused", HOLD, True, ["cancel", "resume"]))
        resumed = controller.resume(job_id)
        self.assertNotIn("pause", resumed)
        self.assertIn(resumed["status"], {"queued", "running"})


class FrozenJob(unittest.TestCase):
    """A real job frozen in this process (no worker), in the state a worker's hold would leave."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def frozen(self, strategy="controller"):
        # Its owner attends it (worker.ATTENDED), so a question asked with wait pauses it.
        options = ({"controller_policy": {"runner_argv": [sys.executable, "-c", "pass"], **worker.ATTENDED}}
                   if strategy == "controller" else {})
        controller = self.controller(strategy=strategy, **options)
        job, config = self.direct_job(controller, key=strategy)
        for tool in (freeze.order(config)):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        return controller, job, config

    def paused(self, ask=False):
        """A controller job paused at its frozen contract; with ``ask`` its controller waits for an answer."""
        controller, job, config = self.frozen()
        directory = self.private(job, "")
        if ask:
            with self.assertRaises(execution.AwaitingOwner):
                invoke(config, "request_clarification", {"question": "Is zero a value?", "wait": True})
        execution._update_public(directory, lambda record: execution._paused(record, "Paused."))  # as the worker settles it
        return controller, job["job_id"], directory


class UnattendedJobTests(FrozenJob):
    def test_a_job_nobody_attends_never_pauses_to_wait_for_an_answer(self):
        # Two runs paused for a question although an agent, not a person, had launched them. Nobody attends
        # a job unless its owner says so: the job never pauses for its owner, a request with wait is put
        # on record like one without it, and its result says that nothing waits.
        from nanolize.strategies import controller as policy
        runner = {"runner_argv": [sys.executable, "-c", "pass"]}
        self.assertIs(policy.normalize_policy(runner)["owner_attends"], False)  # the default, stored with the job
        self.assertIs(policy.normalize_policy({**runner, "owner_attends": True})["owner_attends"], True)
        with self.assertRaisesRegex(ValueError, "owner_attends must be true or false"):
            policy.normalize_policy({**runner, "owner_attends": "no"})
        controller = self.controller(strategy="controller", controller_policy=runner)  # the setting is left out
        job, config = self.direct_job(controller, key="unattended")
        self.assertIs(config["strategy"]["owner_attends"], False)
        for tool in freeze.order(config):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        from nanolize.job_tools import manage
        directory = self.private(job, "")
        asked = invoke(config, "request_clarification", {"question": "Is zero a value?", "wait": True})
        self.assertEqual((asked["outcome"], asked["request_id"]), ("asked", "clarification-1"))  # no block: no round is lost
        self.assertIn("Nobody attends this job", asked["note"])
        recorded = json.loads((directory / "clarifications.json").read_text())["clarification-1"]
        self.assertEqual((recorded["question"], recorded["waiting"], manage.waiting(directory)),
                         ("Is zero a value?", False, []))
        again = invoke(config, "request_clarification", {"question": "Is zero a value?"})
        self.assertEqual((again["outcome"], again["request_id"]), ("asked", "clarification-1"))
        self.assertNotIn("note", again)  # nothing was asked to wait
        # The other wait for the owner, an authorization, pauses nothing either.
        revision = {"reason": "Observe the export", "checks": [{"name": "export-contract", "capabilities": ["core"],
                                                                "compare": "exit", "argv": [sys.executable, "-c", "pass"]}]}
        requested = invoke(config, "request_revision", {"revision": revision, "wait": True}, caller="strategy:controller")
        self.assertEqual((requested["outcome"], requested["authorized"]), ("requested", False))
        self.assertIn("Nobody attends this job", requested["note"])
        from nanolize.job_tools import ledger, read_state
        self.assertIsNone(ledger.head(read_state(config).progress).get("awaiting"))
        self.assertEqual(controller.status(job["job_id"]).get("pause"), None)
        # An owner's own request by hand still waits for the owner's own authorization: nothing changes there.
        # A job saved before the setting existed (no key), a fixed job and a saved true stay attended.
        self.assertTrue(manage.attended({"strategy": {"owner_attends": True}}) and manage.attended({})
                        and manage.attended({"strategy": {"name": "controller"}})
                        and not manage.attended({"strategy": {"owner_attends": False}}))

    def test_the_guide_and_the_documentation_say_that_only_an_attended_job_pauses_for_a_wait(self):
        # Review: with owner_attends false by default, four places of docs/job-tools.md and the guide's
        # paragraph on the contract still said that wait pauses the job, without the condition.
        from nanolize import prompts
        guide = prompts.text("controller.guide")
        self.assertNotIn("and with wait the job pauses until then. A new contract", guide)
        self.assertIn("only the owner authorizes, and with wait the job pauses until then when job.owner_attends is "
                      "true (see Questions). A new contract", guide)
        text = (Path(__file__).resolve().parents[1] / "docs" / "job-tools.md").read_text()
        for unconditional in ("`wait` pauses the job until the owner authorizes |",
                              "(with `wait` the job pauses until it is answered)",
                              "With `wait` the\n  controller's request (or an owner's through a running worker) stops the worker",
                              "`request_clarification` with `wait` and\n  `request_revision` with `wait` end the worker"):
            self.assertNotIn(unconditional, text)
        # Every line that says a wait pauses or ends the worker names the setting within its paragraph.
        paragraphs = [part for part in text.split("\n- ") + text.split("\n| ") if "`wait`" in part
                      and ("pause" in part.split("\n\n")[0] or "end the worker" in part.split("\n\n")[0])]
        self.assertGreaterEqual(len(paragraphs), 4)
        for part in paragraphs:
            self.assertIn("owner_attends", part.split("\n\n")[0], part[:200])

    def test_every_round_is_told_whether_the_owner_attends_the_job(self):
        # The context said it only when nobody attended; now that this is the default, a round always reads
        # the value: false for a job that left the setting out, true for one that set it and for a job saved
        # before the setting existed (job_tools.manage.attended).
        from nanolize.job_tools import read_state
        from nanolize.strategies import controller as policy
        _, _, config = self.frozen()  # FrozenJob.frozen starts an attended job
        saved = {key: value for key, value in config["strategy"].items() if key != "owner_attends"}
        for strategy, attends in (({**saved, "owner_attends": False}, False), ({**saved, "owner_attends": True}, True),
                                  (saved, True)):
            with self.subTest(strategy=strategy.get("owner_attends")):
                state = read_state({**config, "strategy": strategy})
                context = policy._context(state, policy.peek(state), 1, 60.0, None)
                self.assertIs(context["job"]["owner_attends"], attends)


class PausedJobTests(FrozenJob):
    def test_a_job_waiting_for_an_answer_can_be_cancelled_and_still_needs_the_answer_to_resume(self):
        controller, job_id, directory = self.paused(ask=True)
        self.assertEqual((controller.status(job_id)["pause"], controller.status(job_id)["actions"]), (ASKED, ["cancel"]))
        cancelled = controller.cancel(job_id)
        self.assertEqual((cancelled["status"], cancelled["actions"]), ("cancelled", []), cancelled)
        self.assertNotIn("pause", cancelled)
        with self.assertRaisesRegex(execution.AwaitingAnswer, "clarification-1"):
            controller.resume(job_id)
        job_debug.answer(directory, "clarification-1", "Yes.")
        self.assertEqual(controller.status(job_id)["actions"], ["resume"])
        self.assertEqual(controller.cancel(job_id)["status"], "cancelled")  # a job that ended is not cancelled again
        self.assertEqual(len([event for event in controller.status(job_id)["events"] if event["phase"] == "cancel_requested"]), 1)

    def test_the_owners_answer_given_on_the_page_is_the_commands_answer(self):
        """ExecutionController.answer is what the run page's answer box reaches (over the review): it records what
        `nanolize job-answer` records, runs nothing, and leaves the job paused for its owner's resume."""
        from nanolize.job_tools import manage
        controller, job_id, directory = self.paused(ask=True)
        before = controller.status(job_id)["events"]
        answered = controller.answer(job_id, "clarification-1", "  Yes: zero\n is a value.  ")
        self.assertEqual((answered["status"], answered["actions"]), ("paused", ["cancel", "resume"]), answered)
        self.assertNotEqual(answered.get("pause"), ASKED)  # it waits for no answer any more
        stored = json.loads((directory / manage.CLARIFICATIONS).read_text())["clarification-1"]
        self.assertEqual((stored["answer"], stored["waiting"]), ("Yes: zero is a value.", False))
        self.assertEqual(answered["events"], before)  # an answer is no event and starts nothing
        controller.answer(job_id, "clarification-1", "Yes: zero is a value.")  # said again: the same record
        for request, text, said in (("clarification-1", "No.", "already has a different answer"),
                                    ("clarification-9", "Yes.", "No such clarification request"),
                                    ("clarification-1", "  ", "1 to 4000 characters"),
                                    (None, "Yes.", "names its question"), ("clarification-1", None, "names its question")):
            with self.subTest(request=request, text=text), self.assertRaisesRegex(ValueError, said):
                controller.answer(job_id, request, text)
        with self.assertRaises(FileNotFoundError):  # no such job: the review answers that one is not found
            controller.answer("f" * 32, "clarification-1", "Yes.")

    def test_a_resume_that_can_never_succeed_turns_a_paused_job_into_a_failed_one(self):
        controller, job_id, directory = self.paused()
        self.assertEqual(controller.status(job_id)["actions"], ["cancel", "resume"])
        (directory / "baseline-result.json").write_text("{}")  # sealed evidence changed
        with self.assertRaises(execution.CheckpointInvalid):
            controller.resume(job_id)
        refused = controller.status(job_id)
        self.assertEqual((refused["status"], refused["phase"], refused["resume_available"], refused["actions"]),
                         ("failed", "failed", False, []), refused)
        self.assertIn("Resume refused", refused["error"])
        self.assertNotIn("pause", refused)

    def test_job_tools_run_by_hand_on_a_paused_job_and_leave_it_paused(self):
        controller, job_id, directory = self.paused(ask=True)
        before = controller.status(job_id)["events"]
        state = job_debug.call(directory, "get_run_state", allow_execution=True)
        self.assertNotEqual(state.get("outcome"), "blocked", state)
        after = controller.status(job_id)
        self.assertEqual((after["status"], after["pause"], after["actions"]), ("paused", ASKED, ["cancel"]), after)
        self.assertEqual(after["events"], before)  # a query by hand changes nothing, its record neither
        self.assertNotIn("error", after)

    def test_a_fork_of_a_controller_job_is_paused_and_a_fork_of_a_fixed_job_keeps_its_failed_record(self):
        _, _, directory = self.paused()
        fork = json.loads((Path(job_debug.fork(directory)["fork"]) / "public.json").read_text())
        self.assertEqual((fork["status"], fork["phase"], fork["resume_available"]), ("paused", "paused", True))
        self.assertNotIn("error", fork)
        _, job, _ = self.frozen(strategy="fixed")
        fork = json.loads((Path(job_debug.fork(self.private(job, ""))["fork"]) / "public.json").read_text())
        self.assertEqual((fork["status"], fork["error"], fork["resume_available"]), ("failed", job_debug.HELD, True))

    def test_the_review_service_keeps_serving_while_a_job_waits_for_its_owner(self):
        controller, job_id, directory = self.paused(ask=True)
        service = {"public": False, "public_max_jobs": 1}
        self.assertFalse(controller.status(job_id)["resume_available"])
        self.assertFalse(execution_server._jobs_done(controller, service, time.time() - 60))
        controller.cancel(job_id)
        (directory / "checkpoint.json").unlink()
        (directory / "checkpoint-seal.json").unlink()  # nothing to resume from: this job has ended for good
        execution._update_public(directory, lambda record: {**record, "resume_available": False})
        self.assertTrue(execution_server._jobs_done(controller, service, time.time() - 60))


class HoldAnswerTests(FrozenJob):
    """What the owner is told who asks a job to hold. A fixed job's worker stops for a hold only once the
    job has a checkpoint, and the first one is written when the contract is sealed: a job held during its
    freeze (two reported jobs, one for almost two hours) ran on while every text said "after its current
    step". A controller job holds between two steps of its freeze (two more reported jobs, which had to be
    cancelled): its answer says "current step" at any time, and that is true."""

    def running(self, directory):
        # No worker runs these jobs: the record is made fresh, as a worker at work keeps it.
        execution._update_public(directory, lambda record: {**record, "status": "running"})

    def test_a_hold_asked_of_a_controller_job_in_its_freeze_takes_effect_after_its_current_step(self):
        from nanolize import job_runner
        from nanolize.job_tools import read_state
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        job, config = self.direct_job(controller, key="early-controller")
        job_id, directory = job["job_id"], self.private(job, "")
        self.assertNotEqual(invoke(config, "create_workspace")["outcome"], "blocked")
        self.running(directory)
        self.assertFalse(execution._has_checkpoint(directory))
        answer = controller.hold(job_id)
        # Before: first_checkpoint, and the event said that the freeze runs to its end first.
        self.assertEqual(answer["hold"], {"requested": True, "takes_effect": "current_step"})
        said = answer["events"][-1]["message"]
        self.assertTrue(said.startswith("The owner asked the job to hold after its current step."), said)
        self.assertIn("a resume goes on after the steps that ended", said)
        self.assertNotIn("cancel it", said)
        self.assertEqual(controller.status(job_id)["hold"], answer["hold"])
        # What the worker does between two steps: it takes the hold and stops (before: nothing, without a checkpoint).
        with self.assertRaises(execution.JobHeld):
            job_runner._held(read_state(config))
        self.assertTrue(job_runner.holding(directory))  # taken: a resume waits for this worker to stop

    def test_the_worker_of_a_fixed_job_leaves_a_hold_until_its_first_checkpoint(self):
        from nanolize import job_runner
        from nanolize.job_tools import read_state
        controller = self.controller(strategy="fixed")
        job, config = self.direct_job(controller, key="early-fixed-worker")
        directory = self.private(job, "")
        self.running(directory)
        controller.hold(job["job_id"])
        self.assertIsNone(job_runner._held(read_state(config)))  # its freeze is one step that nothing continues
        self.assertTrue(job_runner.holding(directory))

    def test_a_hold_asked_before_the_first_checkpoint_says_that_the_freeze_runs_to_its_end_first(self):
        controller = self.controller(strategy="fixed")
        job, _ = self.direct_job(controller, key="early")
        job_id, directory = job["job_id"], self.private(job, "")
        self.assertFalse(execution._has_checkpoint(directory))
        answer = controller.hold(job_id)
        self.assertEqual(answer["hold"], {"requested": True, "takes_effect": "first_checkpoint"})
        said = answer["events"][-1]["message"]
        self.assertIn("It has no checkpoint yet", said)
        self.assertIn("holds once its contract is sealed", said)
        self.assertIn("cancel it", said)  # the one way to stop a job during its freeze
        self.assertNotIn("after its current step", said)
        self.assertEqual(controller.status(job_id)["hold"], answer["hold"])  # a later status read says it too
        # Asked again, nothing is added: the hold waits, and the answer still says for what.
        again = controller.hold(job_id)
        self.assertEqual((again["hold"], len(again["events"])), (answer["hold"], len(answer["events"])))

    def test_a_hold_that_waits_for_the_first_checkpoint_says_current_step_once_the_contract_is_sealed(self):
        controller = self.controller(strategy="fixed")
        job, config = self.direct_job(controller, key="sealed-later")
        job_id, directory = job["job_id"], self.private(job, "")
        self.assertEqual(controller.hold(job_id)["hold"]["takes_effect"], "first_checkpoint")
        for tool in freeze.order(config):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        self.running(directory)
        self.assertTrue(execution._has_checkpoint(directory))
        self.assertEqual(controller.status(job_id)["hold"], {"requested": True, "takes_effect": "current_step"})

    def test_a_hold_asked_of_a_job_with_a_checkpoint_takes_effect_after_its_current_step(self):
        for strategy in ("controller", "fixed"):
            with self.subTest(strategy=strategy):
                controller, job, _ = self.frozen(strategy=strategy)
                self.running(self.private(job, ""))
                answer = controller.hold(job["job_id"])
                self.assertEqual(answer["hold"], {"requested": True, "takes_effect": "current_step"})
                self.assertEqual(answer["events"][-1]["message"], "The owner asked the job to hold after its current step.")

    def test_a_job_that_nobody_holds_or_that_no_longer_runs_states_no_hold(self):
        controller, job, _ = self.frozen()
        directory = self.private(job, "")
        self.running(directory)
        self.assertNotIn("hold", controller.status(job["job_id"]))
        controller.hold(job["job_id"])
        execution._update_public(directory, lambda record: execution._paused(record, "Paused."))  # as the worker settles it
        paused = controller.status(job["job_id"])
        self.assertEqual((paused["status"], paused["pause"]), ("paused", HOLD))
        self.assertNotIn("hold", paused)  # the hold took effect: the record says paused, and why
        self.assertNotIn("hold", controller.hold(job["job_id"]))  # a job that waits takes no hold

    def test_every_text_that_offers_the_hold_names_the_first_checkpoint(self):
        from nanolize import cli, operations
        (described,) = [tool["description"] for tool in operations.operation_catalog() if tool["name"] == "hold_execution_job"]
        # The first checkpoint is a fixed job's matter; a controller job holds between two steps of its freeze.
        for said in ("no checkpoint until its contract is sealed", "hold.takes_effect", "cancel it",
                     "A controller job (the default) also holds in its freeze, between two of its steps"):
            self.assertIn(said, " ".join(described.split()))
        output = io.StringIO()
        with patch("sys.stdout", output), self.assertRaises(SystemExit):
            cli.main(["--help"])  # where a command's one line of help is shown
        self.assertIn("hold stops it after its current step, resumable, a controller job also between two steps of its "
                      "freeze (a fixed job without a checkpoint yet: once its contract is sealed)",
                      " ".join(output.getvalue().split()))
        root = Path(__file__).resolve().parents[1]
        fixed, between = "a fixed job still in its freeze holds once its contract is sealed", "between two steps of its freeze"
        for name, texts in (("skills/simplify-code/SKILL.md", (fixed, between)), ("docs/manual.md", (fixed, between)),
                            ("docs/manual.zh-CN.md", ("仍在冻结阶段的 fixed 任务要到契约封存后才暂停", "冻结阶段的两个步骤之间也能暂停")),
                            ("docs/job-tools.md", (fixed, between))):
            for said in texts:
                self.assertTrue(said in " ".join((root / name).read_text().split()), name + " does not say: " + said)


class StandInWorker:
    """What the backend says of the worker of a job that no worker runs (FrozenJob): that it runs,
    until it has left. ``leaves`` says when: after that many more polls it settles the job's record
    (``settle``), the last thing a worker that stops does, and every later poll finds it gone.
    ``launch`` is the start of a new worker (ExecutionController._start), which runs."""

    def __init__(self):
        self.gone, self.polls, self.settle = False, None, None

    def leaves(self, after, settle=lambda: None):
        self.polls, self.settle = after, settle

    def poll(self, handle, *, owner):
        if not self.gone and self.polls is not None:
            if not self.polls:
                self.settle()
                self.gone = True
            self.polls -= 1
        return {"state": "finished" if self.gone else "running", "terminal": self.gone, "worker_stopped": self.gone,
                "exit_code": 1 if self.gone else None}

    def launch(self, config):
        self.gone, self.polls = False, None


class UnsettledRecordResumeTests(FrozenJob):
    """A resume that read the record of a job in its freeze before the job's worker had settled it.

    A controller job holds between two steps of its freeze, where it has no checkpoint yet. Its worker
    takes the hold and writes the paused record a moment later (5 ms with the job's state on a local
    disk, 40 to 50 ms on network storage). A resume that read the record in between read "running",
    waited for the worker to exit and then validated a checkpoint the job does not have: the job was
    recorded failed ("the saved checkpoint or its frozen evidence changed"), and nothing resumed it
    any more. A job that paused by itself ended the same way when its worker settled the record and
    exited between the resume's read of the record and its look at the worker.

    A job that has a checkpoint went on with the first read as well. One that ended between the two
    reads with no resume offered was started again, and one that paused for more run time was told
    that its time is spent and recorded failed for it, as a job that had not been waiting is."""

    def running(self, steps=(), key="in-freeze"):
        """A controller job in its freeze, after ``steps`` of it, with the record and the lease of a
        launch (ExecutionController._launch) whose worker is a StandInWorker. Returns
        (controller, job_id, directory, config, worker, started), ``started`` being the controller's _start."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        job, config = self.direct_job(controller, key=key)
        directory = self.private(job, "")
        for tool in steps:
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        generation = "d" * 32
        config = {**config, "launch_generation": generation, "launch_owner": job["job_id"] + "-" + generation}
        execution._save(directory / "config.json", config)
        (directory / "launches" / generation).mkdir(parents=True)
        execution._save(directory / "launches" / generation / "lease.json", {"owner": config["launch_owner"]})
        execution._update_public(directory, lambda record: {**record, "status": "running"})
        self.assertFalse(execution._has_checkpoint(directory))
        worker = StandInWorker()
        for target, name, stand_in in ((controller._backend, "poll", worker.poll), (controller, "_start", worker.launch)):
            patched = patch.object(target, name, side_effect=stand_in)
            started = patched.start()
            self.addCleanup(patched.stop)
        return controller, job["job_id"], directory, config, worker, started

    def settled(self, directory, change):
        """What a worker that stops does last: ``change`` on the job's record."""
        return lambda: execution._update_public(directory, change)

    def test_a_resume_that_read_running_while_the_worker_took_the_hold_goes_on_from_the_paused_record(self):
        from nanolize import job_runner
        from nanolize.job_tools import read_state
        controller, job_id, directory, config, worker, started = self.running(steps=("create_workspace",))
        controller.hold(job_id)
        with self.assertRaises(execution.JobHeld):  # the worker, between two steps of the freeze: it takes the hold
            job_runner._held(read_state(config))
        # It settles its record only after that. The resume reads "running" meanwhile, finds the worker at
        # work with the hold taken and waits for it.
        worker.leaves(3, self.settled(directory, lambda record: execution._paused(
            record, "Held by the owner between two steps; resume the job to continue.")))
        # Before: CheckpointInvalid ("Checkpoint integrity changed"), and the job failed, "Resume refused: the
        # saved checkpoint or its frozen evidence changed; start a new run."
        resumed = controller.resume(job_id)
        self.assertEqual((resumed["status"], resumed.get("error")), ("queued", None), resumed)
        self.assertEqual([event["phase"] for event in resumed["events"]][-2:], ["paused", "queued"])
        self.assertIn("Resuming the job in its freeze", resumed["events"][-1]["message"])
        started.assert_called_once()
        self.assertFalse((directory / "resume-refusal.json").exists())
        self.assertFalse(job_runner.holding(directory))  # the hold went with the resume

    def test_a_resume_that_read_running_just_before_the_job_paused_by_itself_goes_on_from_the_paused_record(self):
        # No hold: the job's runner failed the trial of its first step. The worker settled the record and
        # exited between the resume's read of the record and its look at the worker.
        controller, job_id, directory, _, worker, started = self.running()
        worker.leaves(1, self.settled(directory, lambda record: execution._paused(
            record, "The runner failed its trial.", waits_for="runner_trial_failed")))
        resumed = controller.resume(job_id)  # before: CheckpointInvalid, and the job failed for good
        self.assertEqual((resumed["status"], resumed.get("error")), ("queued", None), resumed)
        # As any resume of a job that waits for its runners' trial: what the record waits for is read with it.
        self.assertIn("the trial of its runners is made again", resumed["events"][-1]["message"])
        started.assert_called_once()
        self.assertFalse((directory / "resume-refusal.json").exists())

    def test_such_a_resume_of_a_job_that_ended_meanwhile_is_answered_as_any_resume_of_an_ended_job(self):
        final = "This job's outcome is final and it cannot be resumed; start a new run"
        for status in ("failed", "cancelled"):
            with self.subTest(left=status):
                controller, job_id, directory, _, worker, started = self.running(steps=("create_workspace",), key=status)
                worker.leaves(1, self.settled(directory, lambda record: execution._with_event(
                    record, status, "Execution stopped; private candidate and evidence are retained for owner review.",
                    status, error="The execution pipeline could not complete.", resume_available=False)))
                with self.assertRaisesRegex(execution.ResumeUnavailable, final):  # before: CheckpointInvalid
                    controller.resume(job_id)
                left = controller.status(job_id)
                self.assertEqual((left["status"], left["error"], left["events"][-1]["phase"]),
                                 (status, "The execution pipeline could not complete.", status))
                started.assert_not_called()
                # Before: a refusal on record that says the job's checkpoint changed, of a job that never had one.
                self.assertFalse((directory / "resume-refusal.json").exists())
        with self.subTest(left="a worker that was killed"):
            # It settled nothing. Its record is settled as any read of the status settles it, not by the resume.
            controller, job_id, directory, _, worker, started = self.running(steps=("create_workspace",), key="killed")
            worker.leaves(1)
            # Before: "This job's outcome is final", of a record that said "Execution worker is no longer
            # running." and nothing of why no resume was offered (test_a_job_interrupted_in_its_freeze_...).
            with self.assertRaisesRegex(execution.FreezeInterrupted, "^" + re.escape(execution.FREEZE_INTERRUPTED) + "$"):
                controller.resume(job_id)
            left = controller.status(job_id)
            self.assertEqual((left["status"], left["error"]), ("failed", execution.FREEZE_INTERRUPTED))
            self.assertNotIn("Resume refused", " ".join(event["message"] for event in left["events"]))
            self.assertFalse((directory / "resume-refusal.json").exists())

    def test_a_job_interrupted_in_its_freeze_says_so_and_that_no_resume_continues_it(self):
        # Seen on LongLive: the login machine restarted twice, and each time the main job's worker died in
        # the middle of the test design, long before the job's first checkpoint. The record said "Execution
        # worker is no longer running." and "The execution worker stopped before final evidence was saved.",
        # as it does of a job that a resume continues, and the refusal of the resume said only that the
        # outcome is final.
        controller, job_id, directory, _, worker, started = self.running(steps=("create_workspace",), key="interrupted")
        worker.leaves(0)
        left = controller.status(job_id)
        self.assertEqual((left["status"], left["phase"], left["error"], left["interrupted"], left["resume_available"]),
                         ("failed", "failed", execution.FREEZE_INTERRUPTED, "freeze", False))
        self.assertIn("Interrupted during the freeze", left["error"])
        self.assertIn("cannot be resumed", left["error"])
        self.assertIn("start a new job", left["error"])
        self.assertEqual(left["events"][-1]["message"],
                         "The execution worker stopped during the freeze, before the contract was sealed.")
        self.assertEqual(left["actions"], [])  # no Resume is offered
        with self.assertRaises(execution.FreezeInterrupted) as refused:
            controller.resume(job_id)
        self.assertEqual(str(refused.exception), execution.FREEZE_INTERRUPTED)
        self.assertIsInstance(refused.exception, execution.ResumeUnavailable)  # what callers of a resume catch
        # More run time continues nothing either, and the refusal says the same.
        with self.assertRaises(execution.FreezeInterrupted):
            controller.resume(job_id, extra_seconds=600)
        started.assert_not_called()
        self.assertEqual(execution_server._control_refusal(refused.exception), execution.FREEZE_INTERRUPTED)
        # The run page is given the field, and says the sentence in its own words (job-paused.test.cjs).
        self.assertIn("interrupted", run_dashboard.JOB_FIELDS)
        for name in ("run-dashboard.js",):
            self.assertIn(json.dumps(execution.FREEZE_INTERRUPTED),
                          (Path(run_dashboard.__file__).parent / "assets" / name).read_text(encoding="utf-8"))

    def test_only_an_interruption_in_the_freeze_is_called_one(self):
        with self.subTest(job="that had not begun its freeze: no worktree yet"):
            # Review A-8: "Interrupted during the freeze … the job's worker stopped before the contract was
            # sealed" was said of a job whose worker only waited for its repository, and of a record that
            # never got a launch. Nothing resumed those before either; they keep the words they had.
            controller, job_id, directory, _, worker, started = self.running(key="not-begun")
            self.assertFalse((directory / "worktree").exists())
            worker.leaves(0)
            left = controller.status(job_id)
            self.assertEqual((left["status"], left["error"], left["resume_available"]),
                             ("failed", "Execution worker is no longer running.", False))
            self.assertEqual(left["events"][-1]["message"], "The execution worker stopped before final evidence was saved.")
            self.assertNotIn("interrupted", left)
            with self.assertRaisesRegex(execution.ResumeUnavailable, "This job's outcome is final") as refused:
                controller.resume(job_id)
            self.assertNotIsInstance(refused.exception, execution.FreezeInterrupted)
        with self.subTest(job="cancelled by its owner in its freeze, its worker gone before it settled"):
            controller, job_id, directory, _, worker, started = self.running(steps=("create_workspace",), key="cancelled")
            execution._save(directory / "cancel.json", {"requested_at": "now"})
            worker.leaves(0)
            left = controller.status(job_id)
            self.assertEqual((left["status"], left["error"]), ("cancelled", "Execution worker is no longer running."))
            self.assertNotIn("interrupted", left)
            with self.assertRaisesRegex(execution.ResumeUnavailable, "This job's outcome is final") as refused:
                controller.resume(job_id)
            self.assertNotIsInstance(refused.exception, execution.FreezeInterrupted)
        with self.subTest(job="with a checkpoint, its worker killed"):
            controller, job_id, directory, _, worker, started = self.sealed("sealed-killed")
            worker.leaves(0)
            left = controller.status(job_id)
            self.assertEqual((left["status"], left["error"], left["resume_available"]),
                             ("failed", "Execution worker is no longer running.", True))
            self.assertEqual(left["events"][-1]["message"], "The execution worker stopped before final evidence was saved.")
            self.assertNotIn("interrupted", left)
            self.assertIn("resume", left["actions"])

    def test_such_a_resume_of_a_job_whose_record_is_not_settled_yet_asks_to_be_made_again_and_records_nothing(self):
        # The worker is gone and the record still says that the job runs: here the status read could not take
        # the record's lock in time, which the next read does (ExecutionController._status).
        controller, job_id, directory, _, worker, started = self.running(steps=("create_workspace",))
        worker.leaves(1)
        before = json.loads((directory / "public.json").read_text())
        with patch.object(execution, "_update_public", side_effect=TimeoutError("the record's lock is held")), \
                self.assertRaisesRegex(RuntimeError, "still says running although no worker runs it; resume it again"):
            controller.resume(job_id)  # before: it went on to validate a checkpoint the job does not have
        self.assertEqual(json.loads((directory / "public.json").read_text()), before)
        started.assert_not_called()
        self.assertFalse((directory / "resume-refusal.json").exists())

    def sealed(self, key):
        """running(), with the job's contract sealed since: a job that has a checkpoint."""
        controller, job_id, directory, config, worker, started = self.running(key=key)
        for tool in freeze.order(config):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        self.assertTrue(execution._has_checkpoint(directory))
        return controller, job_id, directory, config, worker, started

    def test_such_a_resume_of_a_job_with_a_checkpoint_that_ended_meanwhile_starts_nothing(self):
        # The job's worker ended the job and exited between the resume's read of the record and its look
        # at the worker. Before: the resume went on with "running", validated the checkpoint, which is
        # whole, and started the job again ("Validated checkpoint accepted; resuming only unfinished stages.").
        controller, job_id, directory, _, worker, started = self.sealed("ended")
        worker.leaves(1, self.settled(directory, lambda record: execution._with_event(
            record, "failed", "Execution stopped; private candidate and evidence are retained for owner review.",
            "failed", error="The configured attempt limit was reached.", resume_available=False)))
        with self.assertRaisesRegex(execution.ResumeUnavailable, "This job's outcome is final"):
            controller.resume(job_id)
        left = controller.status(job_id)
        self.assertEqual((left["status"], left["error"], left["resume_available"], left["events"][-1]["phase"]),
                         ("failed", "The configured attempt limit was reached.", False, "failed"))
        started.assert_not_called()
        self.assertFalse((directory / "resume-refusal.json").exists())
        # One that was delivered meanwhile is answered with its record, as a resume that finds it delivered is.
        controller, job_id, directory, _, worker, started = self.sealed("delivered")
        worker.leaves(1, self.settled(directory, lambda record: execution._with_event(
            record, "completed", "Delivered with gaps.", "completed_with_gaps", resume_available=False)))
        answer = controller.resume(job_id)  # before: status queued, and a worker started on a delivered job
        self.assertEqual((answer["status"], answer["events"][-1]["message"]), ("completed_with_gaps", "Delivered with gaps."))
        started.assert_not_called()

    def test_such_a_resume_of_a_job_that_paused_for_a_budget_meanwhile_says_what_it_lacks_and_leaves_it_waiting(self):
        for waits, error, said in (("budget_exhausted", execution.JobBudgetExceeded, "add run time"),
                                   ("token_budget_exhausted", execution.TokenBudgetExceeded, "add tokens")):
            with self.subTest(waits=waits):
                controller, job_id, directory, config, worker, started = self.sealed(waits)
                if waits == "budget_exhausted":  # as the worker's last heartbeat left it: the job's time is spent
                    execution._save(directory / "budget.json", {"consumed_seconds": float(config["job_timeout"]) + 1})
                worker.leaves(1, self.settled(directory, lambda record: execution._paused(
                    record, execution._budget_pause(waits, config, directory), waits_for=waits)))
                # Before, for run time: the error of a job whose time is spent ("The total job time budget was
                # exhausted; add run time to continue"), and with it the record failed, "Resume refused: the job
                # time budget is exhausted.", no resume offered. For tokens: the job was started without any.
                with self.assertRaisesRegex(execution.JobBudgetExceeded, "nothing accepted can be delivered.* "
                                            + said) as refused:
                    controller.resume(job_id)
                self.assertIs(type(refused.exception), error)
                left = controller.status(job_id)
                self.assertEqual((left["status"], left["waits_for"], left["resume_available"], left.get("error")),
                                 ("paused", waits, True, None), left)
                started.assert_not_called()
                self.assertFalse((directory / "resume-refusal.json").exists())
        # The job that waits for run time goes on once its owner adds some, as any such job.
        controller, job_id, directory, config, worker, started = self.sealed("more-time")
        execution._save(directory / "budget.json", {"consumed_seconds": float(config["job_timeout"]) + 1})
        worker.leaves(1, self.settled(directory, lambda record: execution._paused(
            record, execution._budget_pause("budget_exhausted", config, directory), waits_for="budget_exhausted")))
        with self.assertRaises(execution.JobBudgetExceeded):
            controller.resume(job_id)
        self.assertEqual(controller.resume(job_id, extra_seconds=600)["status"], "queued")
        started.assert_called_once()

    def test_such_a_resume_of_a_job_with_a_checkpoint_validates_it_and_refuses_one_that_changed(self):
        # Unchanged by the second read: a job that stopped with a resume offered has its checkpoint validated.
        from nanolize import job_runner
        from nanolize.job_tools import read_state
        held = "Held by the owner between two steps; resume the job to continue."
        controller, job_id, directory, config, worker, started = self.sealed("held")
        controller.hold(job_id)
        with self.assertRaises(execution.JobHeld):  # the worker takes the hold, and settles its record after that
            job_runner._held(read_state(config))
        worker.leaves(3, self.settled(directory, lambda record: execution._paused(record, held)))
        resumed = controller.resume(job_id)
        self.assertEqual((resumed["status"], resumed["events"][-1]["message"]),
                         ("queued", "Validated checkpoint accepted; resuming only unfinished stages."))
        started.assert_called_once()
        self.assertFalse(job_runner.holding(directory))
        # A checkpoint whose sealed evidence changed is refused, and the refusal ends the job that waited.
        controller, job_id, directory, config, worker, started = self.sealed("changed")
        (directory / "baseline-result.json").write_text("{}")
        worker.leaves(1, self.settled(directory, lambda record: execution._paused(record, held)))
        with self.assertRaises(execution.CheckpointInvalid):
            controller.resume(job_id)
        refused = controller.status(job_id)
        self.assertEqual((refused["status"], refused["resume_available"]), ("failed", False), refused)
        self.assertIn("Resume refused: the saved checkpoint or its frozen evidence changed", refused["error"])
        self.assertEqual(json.loads((directory / "resume-refusal.json").read_text())["type"], "CheckpointInvalid")
        started.assert_not_called()


class WorkerSettlementTests(unittest.TestCase):
    """How the worker records the error that stopped it, on a synthetic job with a checkpoint."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "job"
        self.directory.mkdir()

    def settle(self, error, strategy="controller", before=None, checkpoint=True):
        config = {"job_dir": str(self.directory), "execution_authorized": True, "launch_generation": "d" * 32,
                  "launch_owner": "e" * 32 + "-" + "d" * 32, "created_epoch": time.time(), "job_timeout": 60,
                  "owner_profile": "fixture-owner", "active_lock": str(self.directory.parent / "synthetic.lock")}
        if strategy != "fixed":  # as strategies.normalize saves them
            config["strategy"] = {"name": "controller"}
        execution._save(self.directory / "config.json", config)
        if checkpoint:
            execution._save(self.directory / "checkpoint.json", {})  # a checkpoint to resume from
        execution._save(self.directory / "public.json", before or {"job_id": "e" * 32, "status": "running", "events": [],
                                                                    "error": "An earlier launch failed."})
        with patch.object(execution, "_pipeline", side_effect=error), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(self.directory / "config.json"), 1)
        return json.loads((self.directory / "public.json").read_text())

    def test_a_hold_and_an_owner_wait_pause_a_controller_job_without_an_error(self):
        for error, message, strategy in ((execution.JobHeld("held"), "Held by the owner between two steps", "controller"),
                                         (execution.AwaitingOwner("asked"), "Waiting for the owner to answer", "controller")):
            with self.subTest(error=type(error).__name__, strategy=strategy):
                record = self.settle(error, strategy=strategy)
                self.assertEqual((record["status"], record["phase"], record["resume_available"]), ("paused", "paused", True))
                self.assertNotIn("error", record)  # nor the error an earlier launch left
                self.assertIn(message, record["events"][-1]["message"])
                # A job that waits for an answer says which setting made it wait and that a job without it
                # never pauses (two reported jobs stood for an hour before anyone saw that they waited); a
                # hold is the owner's own doing.
                self.assertEqual("owner_attends true" in record["events"][-1]["message"], type(error) is execution.AwaitingOwner)
                self.assertEqual("started without the setting never pauses" in record["events"][-1]["message"],
                                 type(error) is execution.AwaitingOwner)
        # The wait for an authorization keeps its message word for word (test_next_contract pins it).
        record = self.settle(execution.AwaitingAuthorization("asked"), strategy="controller")
        self.assertNotIn("owner_attends", record["events"][-1]["message"])

    def test_an_unavailable_author_runner_stays_a_failure_the_owner_can_resume(self):
        record = self.settle(execution.RunnerOutputRejected("The rewrite runner could not run", "runner_unavailable"))
        self.assertEqual((record["status"], record["phase"], record["resume_available"]), ("failed", "failed", True))
        self.assertIn("could not run: its account is at a usage or rate limit, or the model service refused", record["error"])

    def test_a_held_fixed_job_keeps_the_record_it_always_had(self):
        record = self.settle(execution.JobHeld("held"), strategy="fixed")
        self.assertEqual((record["status"], record["phase"], record["resume_available"], record["error"]),
                         ("failed", "failed", True, "Held by the owner between two steps; resume the job to continue."))
        self.assertEqual(record["events"][-1]["message"],
                         "Execution stopped; private candidate and evidence are retained for owner review.")

    def test_a_held_job_that_was_cancelled_or_has_no_time_left_is_not_paused(self):
        execution._save(self.directory / "cancel.json", {"requested_at": "now"})
        self.assertEqual(self.settle(execution.JobHeld("held"))["status"], "cancelled")
        (self.directory / "cancel.json").unlink()
        execution._save(self.directory / "budget.json", {"launch_generation": "d" * 32, "consumed_seconds": 60})
        spent = self.settle(execution.JobHeld("held"))
        self.assertEqual((spent["status"], spent["resume_available"]), ("failed", False))  # nothing could resume it

    def test_a_worker_stopped_by_a_signal_in_its_freeze_records_the_interruption(self):
        # What a worker raises at a SIGTERM that neither a cancellation nor its own watchdog sent: the
        # machine shuts down, the session or the allocation ends, nanolize stop.
        signal = execution.JobCancelled("Worker interrupted; candidate and evidence retained")
        with self.subTest(job="that had not begun its freeze: no worktree yet"):
            # Review A-8: a SIGTERM during the trial of the runners, the job's first step, or during the wait
            # for its repository was told "An interrupted freeze cannot be resumed", while the same
            # interruption by a kill, settled by a status read, is offered a resume of the trial.
            record = self.settle(signal, checkpoint=False)
            self.assertEqual((record["status"], record["error"], record["resume_available"]), ("cancelled", "Job cancelled.", False))
            self.assertNotIn("interrupted", record)
        (self.directory / "worktree").mkdir()  # the freeze begins with the job's worktree
        record = self.settle(signal, checkpoint=False)
        # Before: ("cancelled", "Job cancelled.", no resume), though nobody had cancelled the job, and
        # "private candidate and evidence are retained for owner review", of a job that had no candidate.
        self.assertEqual((record["status"], record["error"], record["interrupted"], record["resume_available"]),
                         ("cancelled", execution.FREEZE_INTERRUPTED, "freeze", False))
        self.assertEqual(record["events"][-1]["message"],
                         "The execution worker was stopped during the freeze, before the contract was sealed.")
        with self.subTest(job="that has a checkpoint"):  # cancelled, with its resume: as before
            record = self.settle(signal)
            self.assertEqual((record["status"], record["error"], record["resume_available"]), ("cancelled", "Job cancelled.", True))
            self.assertNotIn("interrupted", record)
            (self.directory / "checkpoint.json").unlink()
        with self.subTest(job="that its owner cancelled in its freeze"):
            execution._save(self.directory / "cancel.json", {"requested_at": "now"})
            record = self.settle(execution.JobCancelled("Owner requested cancellation"), checkpoint=False)
            self.assertEqual((record["status"], record["error"], record["resume_available"]), ("cancelled", "Job cancelled.", False))
            self.assertNotIn("interrupted", record)
            (self.directory / "cancel.json").unlink()
        with self.subTest(job="whose freeze failed by itself"):
            record = self.settle(RuntimeError("the baseline could not be captured"), checkpoint=False)
            self.assertEqual((record["status"], record["error"]), ("failed", "The execution pipeline could not complete."))
            self.assertNotIn("interrupted", record)

    def test_a_catalog_that_cannot_be_used_is_said_in_the_record(self):
        # A job reads the catalog of what its agents are told at its start (job_runner.run). Before, a fault
        # of it ended the job as "The execution pipeline could not complete.", like any error without a name.
        from nanolize import prompts
        fault = prompts.PromptCatalogError("prompts.json is not valid JSON at line 3, column 1: Expecting value")
        record = self.settle(fault, checkpoint=False)
        self.assertEqual((record["status"], record["resume_available"]), ("failed", False))
        self.assertIn("could not be read: prompts.json is not valid JSON at line 3, column 1", record["error"])
        self.assertIn("a fault of this nanolize installation, not of the job's work", record["error"])
        self.assertEqual(json.loads((self.directory / "failure.json").read_text())["type"], "PromptCatalogError")

    def test_a_worker_says_beside_its_lease_that_it_ended(self):
        # Review A-10: its last write, by which a reader on another machine knows at once that it is gone
        # (execution_backends.exited), where its heartbeat stayed new for another 30 s.
        from nanolize import execution_backends
        mark = self.directory / "launches" / ("d" * 32) / execution_backends.EXITED
        for error in (execution.JobHeld("held"), execution.JobCancelled("Worker interrupted"), RuntimeError("it failed")):
            mark.unlink(missing_ok=True)
            self.settle(error)
            self.assertEqual(json.loads(mark.read_text()), {"owner": "e" * 32 + "-" + "d" * 32}, type(error).__name__)
        self.assertTrue(execution_backends.exited({"children_path": str(mark.with_name("children.json"))}))

    def test_a_late_worker_leaves_a_paused_job_as_it_is(self):
        paused = {"job_id": "e" * 32, "status": "paused", "phase": "paused", "resume_available": True, "events": []}
        self.assertEqual(self.settle(AssertionError("a late worker must not run"), before=paused), paused)
        with self.assertRaises(execution.JobAlreadyTerminal):  # nor may its events revive the record
            execution._event(self.directory, "refactoring", "A late worker carries on.")


class PausedPageTests(unittest.TestCase):
    """The run page's stage model, its status operation and run-watch on a paused job."""
    setUp = watching.RunWatchTests.setUp
    PHASES = ["queued", "preparing", "baseline", "refactoring", "awaiting_owner", "paused"]

    def record(self, pause=ASKED):
        return {**pages.job_record("paused", self.PHASES), "pause": pause, "resume_available": not pause["awaiting"],
                "actions": ["cancel"] if pause["awaiting"] else ["cancel", "resume"]}

    def save(self, record):
        (self.state / "jobs" / "jobs" / watching.JOB / "public.json").write_text(json.dumps(record))

    def test_the_stage_a_paused_job_stopped_in_is_paused_and_the_later_ones_still_follow(self):
        model = run_dashboard.stage_model({"stages": {"discover": {"status": "done"}, "scope": {"status": "done"}},
                                           "review": None, "job": self.record()})
        self.assertEqual(model["states"], ["done", "done", "done", "paused", "pending", "pending"])
        self.assertEqual((model["current"], model["terminal"], model["paused"]), (3, False, True))
        running = run_dashboard.stage_model({"stages": {}, "review": None, "job": pages.job_record("running", self.PHASES[:4])})
        self.assertEqual((running["states"][3], running["paused"]), ("active", False))
        self.assertIn("04 Rewrite ‖", run_watch.stage_bar(model["states"], run_watch.Style(False)))

    def test_the_page_and_its_status_operation_carry_why_the_job_is_paused(self):
        view = run_dashboard.run_view(self.state, watching.RUN, job_status=lambda *_: self.record())
        self.assertEqual((view["job"]["status"], view["job"]["pause"], view["job"]["actions"]), ("paused", ASKED, ["cancel"]))
        with patch.object(run_dashboard, "_control", return_value={"status": "ready"}), \
                patch.object(run_dashboard, "run_view", return_value=view):
            status = run_dashboard.run_dashboard_status(self.state, watching.RUN)
        self.assertEqual((status["job"]["status"], status["job"]["pause"], status["current_stage"]), ("paused", ASKED, "rewrite"))

    def test_the_page_keeps_serving_a_paused_job_as_an_unfinished_one(self):
        directory = self.state / "jobs" / "jobs" / watching.JOB
        server = types.SimpleNamespace(_job_dir=lambda: directory)
        self.save(self.record())
        self.assertFalse(run_dashboard.DashboardServer.finished(server))
        self.save(pages.job_record("cancelled", self.PHASES[:4] + ["cancelled"]))
        self.assertTrue(run_dashboard.DashboardServer.finished(server))

    def test_run_watch_ends_on_a_paused_job_and_says_that_it_waits_for_its_owner(self):
        self.save(self.record())
        out = io.StringIO()
        with patch.object(run_watch.time, "sleep", side_effect=AssertionError("the watch kept waiting on a paused job")):
            result = run_watch.watch(self.state, watching.RUN, codex_home=self.home, color=False, out=out)
        self.assertEqual((result["terminal"], result["paused"]), (False, True))
        self.assertIn("04 Rewrite ‖", out.getvalue())
        from nanolize import cli
        self.assertEqual(cli._render({"operation": "run_watch", **result}),
                         "Watch ended: the job is paused and waits for its owner (job-status says why).")


if __name__ == "__main__":
    unittest.main()
