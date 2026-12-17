# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's calls and the job's lifecycle: a job always has exactly one writer.

A step by hand runs the call its controller chose to run in the background in the foreground, and
releases the job only once it has ended. While a background operation runs, the worker waits for
it serving the owner's requests, so the owner can cancel it at any time. What an owner's call
raises once it runs stops the job, as the controller's own call would, and the owner is told so.
A resume and a call by hand never interleave, and an authorization of a cancelled job leaves it
paused, ready for calls by hand and a resume.
"""
import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_job_calls_by_hand as by_hand
import test_job_paused as paused
from controller_fixture import ControllerAgent
from test_job_background import AUTHOR, WAIT, Job, await_true
from test_job_requests import OwnerCall

from nanolize import effort, execution, job_debug, job_runner, strategies
from nanolize.job_tools import background, contract, freeze, invoke, read_journal
from nanolize.strategies import Step
from nanolize.strategies.controller import CALLER


class Frozen(Job):
    """A frozen controller job in this process (no worker) whose author waits at the gate."""

    def frozen(self, rounds=()):
        agent = ControllerAgent(self.base / "agent", rounds=rounds)
        self.gate = self.base / "gate"
        self.gate.mkdir()
        self.gated_runner()
        controller = self.controller(strategy="controller", controller_policy=agent.policy(max_parallel_agents=2))
        _, self.config = self.direct_job(controller)
        self.job_dir = Path(self.config["job_dir"])
        self.addCleanup(self.release)
        self.addCleanup(background.stop, self.job_dir)
        for name in freeze.NEXT_ORDER:
            self.assertNotEqual(invoke(self.config, name)["outcome"], "blocked", name)

    def record(self):
        return json.loads((self.job_dir / "public.json").read_text())

    def line(self, operation_id):
        return next(entry for entry in read_journal(self.job_dir)
                    if entry["kind"] == "op" and entry.get("id") == operation_id)


class StepByHandTests(Frozen, unittest.TestCase):
    def test_a_step_by_hand_runs_a_call_its_controller_chose_for_the_background_in_the_foreground(self):
        self.frozen(rounds=[[[AUTHOR, {}, "bg-author", True]]])
        execution._update_public(self.job_dir, lambda record: execution._paused(record, "Held."))
        steps = []
        stepping = threading.Thread(target=lambda: steps.append(job_debug.step(self.job_dir, allow_execution=True)))
        stepping.start()
        self.authors(1)
        # While the author runs: the owner's call holds the job, and no operation runs in the background.
        self.assertEqual((execution._by_hand(self.job_dir), background.busy(self.job_dir), self.record()["status"]),
                         (True, False, "running"))
        self.release()
        stepping.join(WAIT)
        self.assertFalse(stepping.is_alive())
        step, = steps[0]
        self.assertEqual((step["tool"], step["caller"], step["result"]["outcome"]), (AUTHOR, CALLER, "completed"))
        line = self.line("bg-author")
        self.assertEqual((line["status"], line["ref"]), ("ok", {"round": 1, "index": 0}))
        start = next(entry for entry in read_journal(self.job_dir) if entry["kind"] == "start"
                     and entry["op"].get("id") == "bg-author")
        self.assertNotIn("background", start["op"])
        # Released only once the call ended: nothing runs, nothing holds the job, and it is paused again.
        self.assertEqual((background.busy(self.job_dir), execution._by_hand(self.job_dir), self.record()["status"]),
                         (False, False, "paused"))


class OwnerCancelTests(Frozen, unittest.TestCase):
    def test_the_owner_cancels_a_background_operation_while_the_batchs_next_call_and_an_owner_call_wait_for_it(self):
        self.frozen()
        chosen = threading.Event()

        def next_step(state):  # a controller batch [author in the background, record_unknown]
            ran = {op.get("id") for op in state.history}
            if "bg-author" not in ran:
                return Step(AUTHOR, {}, caller=CALLER, ref={"round": 1, "index": 0}, request_id="bg-author",
                            background=True)
            if "note" not in ran:
                chosen.set()
                return Step("record_unknown", {"question": "Is zero a value?"}, caller=CALLER,
                            ref={"round": 1, "index": 1}, request_id="note")
            return strategies.DONE
        owner = {}

        def the_owner():
            try:
                if not chosen.wait(WAIT):
                    return
                await_true(self, lambda: any(self.gate.glob("*.start")), "the author")
                # An owner call that changes the job waits for the operation, as the batch's next call does ...
                owner["note"] = OwnerCall(self.job_dir, "record_unknown", {"question": "Is None a value?"},
                                          request_id="owner-note")
                await_true(self, lambda: any((self.job_dir / job_runner.REQUESTS).glob("*.json")), "the owner's call")
                # ... while a request the journal answers is answered at once ...
                owner["replay"] = OwnerCall(self.job_dir, AUTHOR, {}, request_id="bg-author")
                owner["replay"].join(WAIT)
                # ... and the owner's cancel behind them is answered while the operation runs.
                owner["cancel"] = OwnerCall(self.job_dir, "cancel_operation", {"operation_id": "bg-author"})
                owner["cancel"].join(WAIT)
                owner["in_time"] = not owner["cancel"].is_alive()
            finally:
                self.release()  # whatever happened, the author may end
        thread = threading.Thread(target=the_owner)
        thread.start()
        with patch.object(strategies, "load", return_value=SimpleNamespace(next_step=next_step)):
            while job_runner._advance(self.config, hold=True):
                pass
        thread.join(WAIT)
        self.assertTrue(owner.get("in_time"), "the owner's cancel was not served while the operation ran")
        self.assertEqual(owner["replay"].answer(self), {"outcome": "running", "operation_id": "bg-author"})
        cancelled = owner["cancel"].answer(self)
        self.assertEqual((cancelled["outcome"], cancelled["status"]), ("cancelled", "cancelled"))
        self.assertEqual((self.line("bg-author")["status"], self.line("bg-author")["error"]),
                         ("cancelled", "OperationCancelled"))
        self.assertEqual(owner["note"].answer(self)["outcome"], "recorded")
        # Both waiting calls ran once the operation had ended: the owner's first, then the batch's.
        seqs = [self.line(name)["seq"] for name in ("bg-author", "owner-note", "note")]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(list((self.job_dir / job_runner.REQUESTS).glob("*")), [])

    def test_the_owner_cancels_a_background_operation_while_the_held_worker_waits_for_it_to_end(self):
        self.frozen()

        def next_step(state):
            if "bg-author" not in {op.get("id") for op in state.history}:
                return Step(AUTHOR, {}, caller=CALLER, ref={"round": 1, "index": 0}, request_id="bg-author",
                            background=True)
            job_runner.hold(self.job_dir)  # the owner's hold: the worker stops once the author has ended
            return strategies.DONE
        owner = {}

        def the_owner():
            try:
                await_true(self, lambda: (self.job_dir / job_runner.REQUESTS / job_runner.HELD).is_file()
                           and any(self.gate.glob("*.start")), "the worker to take the hold")
                owner["cancel"] = OwnerCall(self.job_dir, "cancel_operation", {"operation_id": "bg-author"})
                owner["cancel"].join(WAIT)
                owner["in_time"] = not owner["cancel"].is_alive()
            finally:
                self.release()
        thread = threading.Thread(target=the_owner)
        thread.start()
        with patch.object(strategies, "load", return_value=SimpleNamespace(next_step=next_step)), \
                self.assertRaises(execution.JobHeld):
            while job_runner._advance(self.config, hold=True):
                pass
        thread.join(WAIT)
        self.assertTrue(owner.get("in_time"), "the owner's cancel was not served while the held worker waited")
        self.assertEqual(owner["cancel"].answer(self)["outcome"], "cancelled")
        self.assertEqual(self.line("bg-author")["status"], "cancelled")


class OwnerErrorTests(paused.FrozenJob):
    def ask(self, config, tool, params, request_id="owner-call"):
        """The owner's call as the worker finds it in the job's requests; returns its answer's path."""
        directory = Path(config["job_dir"]) / job_runner.REQUESTS
        execution._save(directory / "ticket.call.json", {"request_id": request_id, "tool": tool, "params": params,
                                                          "background": False, "caller": "owner",
                                                          "time": execution._now()})
        return directory / "ticket.answer.json"

    def test_what_an_owners_call_raises_once_it_runs_stops_the_worker_and_the_owner_is_told_so(self):
        _, job, config = self.frozen()
        for error in (effort.BenchmarkIntegrityError("Deferred task solution or inputs changed"),
                      execution.SourceVersionChanged("The requirements no longer plan on the original source"),
                      ValueError("A bug in a tool")):
            answer = self.ask(config, "save_contract", {"reason": "Diagnose"}, "owner-" + type(error).__name__)
            with patch.object(contract, "save_contract", side_effect=error), self.assertRaises(type(error)):
                job_runner.serve(config)  # the worker stops, as on the controller's own call
            with self.assertRaisesRegex(RuntimeError, r"The job's worker stopped on this call \("
                                        + type(error).__name__ + r"\): " + str(error)):
                job_runner._answered(answer)

    def test_a_call_refused_before_it_runs_is_answered_as_a_refusal_and_the_worker_goes_on(self):
        _, job, config = self.frozen()
        invoke(config, "get_run_state", request_id="looked")
        for tool, params, request_id, refusal, message in (
                ("no_such_tool", {}, "owner-1", ValueError, "Unknown job tool"),
                ("save_contract", {"reason": 7}, "owner-2", ValueError, ""),
                ("save_contract", {"reason": "Diagnose"}, "op-1", ValueError, "A request id is"),
                ("save_contract", {"reason": "Diagnose"}, "looked", execution.IdempotencyConflict, "already names")):
            answer = self.ask(config, tool, params, request_id)
            job_runner.serve(config)  # returns: the job goes on
            with self.assertRaisesRegex(refusal, message) as raised:
                job_runner._answered(answer)
            self.assertIs(type(raised.exception), refusal)
        self.assertFalse([entry for entry in read_journal(Path(config["job_dir"]))
                          if entry["kind"] == "op" and entry["tool"] == "save_contract"])


class OwnerTurnTests(paused.FrozenJob):
    def test_a_call_by_hand_or_an_authorization_while_a_resume_validates_the_job_is_refused(self):
        controller, job_id, directory = self.paused()
        by_hand.stopped_launch(directory)
        validating, done = threading.Event(), threading.Event()
        real, resuming = execution._original, []

        def slow_original(config):  # the resume's validation of the original takes a while
            if threading.current_thread() in resuming:
                validating.set()
                done.wait(WAIT)
            return real(config)
        resumed = {}
        with patch.object(execution, "_original", side_effect=slow_original), \
                patch.object(controller, "_launch") as launch, patch.object(job_debug, "LOCK_WAIT", 0.1):
            resumer = threading.Thread(target=lambda: resumed.update(record=controller.resume(job_id)))
            resuming.append(resumer)
            resumer.start()
            try:
                self.assertTrue(validating.wait(WAIT))
                with self.assertRaisesRegex(RuntimeError, "A resume, cancel or hold of this job is in progress"):
                    job_debug.call(directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)
                with self.assertRaisesRegex(RuntimeError, "A resume, cancel or hold of this job is in progress"):
                    job_debug.authorize(directory, by_hand.CallsByHandTests.revision(self), expected_revision="initial",
                                        allow_execution=True)
            finally:
                done.set()
                resumer.join(WAIT)
        launch.assert_called_once()  # the resume went through and launched its worker
        self.assertIn("record", resumed)
        events = [event["message"] for event in json.loads((directory / "public.json").read_text())["events"]]
        self.assertNotIn("The owner is running job tools by hand.", events)
        self.assertNotIn("save_contract", [entry["tool"] for entry in read_journal(directory) if entry["kind"] == "op"])


class AuthorizeCancelledTests(paused.FrozenJob):
    def test_an_authorization_of_a_cancelled_job_leaves_it_paused_for_calls_by_hand_and_a_resume(self):
        controller, job_id, directory = self.paused()
        by_hand.stopped_launch(directory)
        cancelled = controller.cancel(job_id)
        self.assertEqual((cancelled["status"], cancelled["actions"]), ("cancelled", ["resume"]), cancelled)
        job_debug.authorize(directory, by_hand.CallsByHandTests.revision(self), expected_revision="initial",
                            allow_execution=True)
        self.assertEqual(controller.status(job_id)["status"], "paused")
        saved = job_debug.call(directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)
        self.assertEqual(saved["outcome"], "saved")
        after = controller.status(job_id)
        self.assertEqual((after["status"], after["actions"]), ("paused", ["cancel", "resume"]), after)
        controller.cleanup(job_id)  # releasing resources leaves a paused job paused
        self.assertEqual(controller.status(job_id)["status"], "paused")
        self.assertFalse((directory / "cancel.json").exists())  # it is no longer being cancelled
        with patch.object(controller, "_launch") as launch:
            controller.resume(job_id)
        launch.assert_called_once()



class CancelDuringByHandTests(paused.FrozenJob):
    def test_a_cancel_that_comes_during_a_call_by_hand_leaves_the_job_cancelled_and_resumable(self):
        controller, job_id, directory = self.paused()
        by_hand.stopped_launch(directory)
        entered, release, results = threading.Event(), threading.Event(), []
        real = contract.save_contract

        def slow(*args, **kwargs):
            entered.set()
            release.wait(WAIT)
            return real(*args, **kwargs)
        with patch.object(contract, "save_contract", side_effect=slow):
            calling = threading.Thread(target=lambda: results.append(job_debug.call(
                directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)))
            calling.start()
            try:
                self.assertTrue(entered.wait(WAIT))
                # A cancel is never refused; the job is cancelling until the call by hand has ended (B30).
                self.assertEqual(controller.cancel(job_id)["status"], "cancelling")
            finally:
                release.set()
                calling.join(WAIT)
        self.assertEqual(results[0]["outcome"], "saved")
        # The call's end keeps the cancel: cancelled, with the resume any cancelled job is offered.
        after = controller.status(job_id)
        self.assertEqual((after["status"], after["resume_available"], after["actions"]),
                         ("cancelled", True, ["resume"]), after)
        self.assertEqual(after["events"][-1]["message"], "Manual tool calls ended; the owner cancelled the job meanwhile.")
        with self.assertRaisesRegex(ValueError, "held or paused job"):  # as on any cancelled job
            job_debug.call(directory, "save_contract", {"reason": "Again"}, allow_execution=True)
        with patch.object(controller, "_launch") as launch:
            controller.resume(job_id)
        launch.assert_called_once()
        self.assertFalse((directory / "cancel.json").exists())


if __name__ == "__main__":
    unittest.main()
