# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's requests to a running controller job: a call its worker runs between two steps, the
hold, and a resume that meets a worker on its way out; and what manual calls leave on a stopped job."""
from contextlib import redirect_stdout
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import test_controller_worker as worker
import test_execution as fixture
from controller_fixture import SCRIPT, ControllerAgent
from test_job_background import Job, await_true

from nanolize import cli, execution, job_debug, job_runner, mcp_server
from nanolize.job_tools import invoke, read_journal


class OwnerCall(threading.Thread):
    """``job_debug.call`` in a thread of its own: an owner waiting for a running job's worker."""

    def __init__(self, job_dir, tool, params=None, **options):
        super().__init__(daemon=True)
        self.arguments = (job_dir, tool, params)
        self.options = {"allow_execution": True, **options}
        self.result = self.error = None
        self.start()

    def run(self):
        try:
            self.result = job_debug.call(*self.arguments, **self.options)
        except BaseException as error:  # noqa: B036 - the test reads it
            self.error = error

    def answer(self, test):
        self.join(120)
        test.assertFalse(self.is_alive(), "the owner's call was never answered")
        if self.error is not None:
            raise self.error
        return self.result


class RequestTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_job_exit = fixture.ExecutionTests.await_job_exit
    start = worker.ControllerWorkerTests.start
    stop = staticmethod(worker.ControllerWorkerTests.stop)
    finish = worker.ControllerWorkerTests.finish
    gated_runner = Job.gated_runner
    release = Job.release

    def gated(self, rounds=()):
        """A running controller job whose author waits at the gate; returns (controller, job, job_dir)."""
        self.gate = self.base / "gate"
        self.gate.mkdir()
        self.gated_runner()
        self.addCleanup(self.release)
        controller, job, _ = self.start(rounds)
        await_true(self, lambda: any(self.gate.glob("*.start")), "the author call")
        return controller, job, self.private(job, "")

    def requests(self, job_dir):
        return sorted(path.name for path in (job_dir / job_runner.REQUESTS).glob("*"))

    def test_an_owner_call_on_a_running_job_is_run_by_its_worker_between_two_steps(self):
        controller, job, job_dir = self.gated()
        await_true(self, lambda: len(self.requests(job_dir)) == 0 and job_runner.working(
            json.loads((job_dir / "config.json").read_text())), "a running worker")
        looked = OwnerCall(job_dir, "get_run_state")
        # The worker serves calls oldest first: the second is made once the first is waiting.
        await_true(self, lambda: len([name for name in self.requests(job_dir) if name.endswith(".call.json")]) == 1,
                   "the first call to wait for the worker")
        noted = OwnerCall(job_dir, "record_unknown", {"question": "Is zero a value?"}, request_id="owner-note",
                          background=True)
        await_true(self, lambda: len([name for name in self.requests(job_dir) if name.endswith(".call.json")]) == 2,
                   "both calls to wait for the worker")
        self.assertFalse(any(entry.get("caller") == "owner" for entry in read_journal(job_dir)))  # mid-step: nothing ran
        self.release()
        state = looked.answer(self)
        # After the author's step, before the step that saves its drafts.
        self.assertEqual((state["outcome"], state["job"]["phase"], state["job"]["author_attempts"], state["candidate"]),
                         ("ok", "frozen", 1, None))
        self.assertEqual(noted.answer(self), {"outcome": "running", "operation_id": "owner-note"})
        self.finish(controller, job)
        ops = [entry for entry in read_journal(job_dir) if entry["kind"] == "op"]
        owner = [entry for entry in ops if entry["caller"] == "owner"]
        self.assertEqual([(entry["tool"], entry["status"], entry["session"]) for entry in owner],
                         [("get_run_state", "ok", 1), ("record_unknown", "ok", 1)])
        self.assertTrue(owner[0]["id"].startswith("owner-"))  # named, so it runs once whatever the worker does
        self.assertEqual(owner[1]["id"], "owner-note")
        tools = [entry["tool"] for entry in ops]
        self.assertLess(tools.index("run_agent"), tools.index("get_run_state"))
        self.assertLess(tools.index("get_run_state"), tools.index("save_candidate"))
        self.assertEqual(self.requests(job_dir), [])  # every ticket answered and its answer taken
        # The same request again: the journal answers it, also once the job ended.
        config = json.loads((job_dir / "config.json").read_text())
        self.assertEqual(invoke(config, "record_unknown", {"question": "Is zero a value?"},
                                request_id="owner-note")["unknown_id"], "unknown-1")

    def test_a_call_the_worker_refuses_is_answered_with_its_error_and_the_job_goes_on(self):
        controller, job, job_dir = self.gated()
        conflicting = OwnerCall(job_dir, "get_run_state", request_id="owner-twice")
        again = OwnerCall(job_dir, "get_operation_history", request_id="owner-twice")
        await_true(self, lambda: len([name for name in self.requests(job_dir) if name.endswith(".call.json")]) == 2,
                   "both calls to wait for the worker")
        self.release()
        answers = []
        for call in (conflicting, again):
            try:
                answers.append(call.answer(self)["outcome"])
            except execution.IdempotencyConflict as error:
                answers.append(str(error))
        ran, refused = sorted(answers, key=len)  # the first served under the id ran, the other is refused
        self.assertIn(ran, {"ok", "page"})
        self.assertIn("already names another call", refused)
        with self.assertRaisesRegex(ValueError, "Unknown job tool"):
            job_debug.call(job_dir, "no_such_tool", allow_execution=True)  # refused before the worker sees it
        self.finish(controller, job)

    def test_a_call_no_worker_took_before_the_job_stopped_is_withdrawn(self):
        controller, job, job_dir = self.gated()
        waiting = OwnerCall(job_dir, "get_run_state")
        await_true(self, lambda: any(name.endswith(".call.json") for name in self.requests(job_dir)), "the call")
        self.cancel(controller, job)
        with self.assertRaisesRegex(ValueError, "held or paused job"):  # then it is a call by hand on a cancelled job
            waiting.answer(self)
        self.assertEqual(self.requests(job_dir), [])
        self.assertFalse(any(entry.get("caller") == "owner" for entry in read_journal(job_dir)))

    def test_a_hold_is_a_request_and_a_resume_before_the_worker_took_it_withdraws_it(self):
        controller, job, job_dir = self.gated()
        controller.hold(job["job_id"])
        self.assertEqual(self.requests(job_dir), [job_runner.HOLD])
        self.assertFalse((job_dir / "hold.json").exists())
        self.assertEqual(controller.resume(job["job_id"])["status"], "running")  # the owner's newer word
        self.assertEqual(self.requests(job_dir), [])
        self.release()
        self.finish(controller, job)
        self.assertNotIn("paused", [event["phase"] for event in json.loads((job_dir / "public.json").read_text())["events"]])

    def test_a_resume_that_meets_the_worker_on_its_way_out_waits_and_starts_a_new_one(self):
        controller, job, job_dir = self.gated()
        controller.hold(job["job_id"])
        self.release()
        held = self.finish(controller, job, "paused")
        self.assertTrue(held["resume_available"], held)
        self.await_job_exit(controller, job)
        self.assertEqual(self.requests(job_dir), [job_runner.HELD])  # taken by the worker that stopped for it
        real, calls = controller._backend.poll, []

        def leaving(handle, *, owner):  # the stopped worker has settled its record and has not exited yet
            calls.append(handle["pid"])
            if len(calls) <= 3:
                return {"state": "running", "terminal": False, "worker_stopped": False, "exit_code": None}
            return real(handle, owner=owner)
        with patch.object(controller._backend, "poll", side_effect=leaving):
            resumed = controller.resume(job["job_id"])
        self.assertGreater(len(calls), 3)
        self.assertIn(resumed["status"], {"queued", "running"})  # a new worker, not the status the old one left
        self.assertEqual(self.requests(job_dir), [])
        self.finish(controller, resumed)
        self.assertEqual([entry["reason"] for entry in read_journal(job_dir) if entry["kind"] == "session"],
                         ["start", "resume"])

    def slow_round(self):
        """A controller job in its second round, whose agent takes a second to stop: the worker's
        cleanup of the round outlasts the old 0.3 s from SIGTERM to SIGKILL, and a second stop (the
        owner's SIGTERM after the round found cancel.json itself, or the watchdog's) lands in it."""
        agent = ControllerAgent(self.base / "controller-agent", [[["prepare_environment", {}]],
                                                                 {"pause": 60, "calls": "follow"}])
        agent.script.write_text(SCRIPT.replace("import json, pathlib, sys, time", "import json, pathlib, signal, sys, time\n"
                                               "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1), sys.exit(1)))"))
        controller = self.controller(strategy="controller", controller_policy=agent.policy())
        job = controller.submit(self.selection(controller), "controller")
        self.addCleanup(self.stop, controller, job["job_id"])
        agent.await_round(2)
        return controller, job

    def saved_receipt(self, job):
        receipt = json.loads(self.private(job, "controller/0002/run/run.json").read_text())
        # Saved by the worker as its round ended, not rebuilt afterwards from what the round left.
        self.assertEqual((receipt["status"], receipt.get("recovered"), receipt["cleanup"]["state"]),
                         ("cancelled", None, "released"))

    def test_a_round_that_finds_the_cancellation_itself_keeps_its_receipt_through_the_next_signal(self):
        controller, job = self.slow_round()
        # The first half of the owner's cancel: the round's own check usually finds it before the
        # watchdog does, and the watchdog's SIGTERM then arrives while the round cleans up.
        execution._save(self.private(job, "cancel.json"), {"owner_profile": controller._profile,
                                                           "requested_at": execution._now()})
        self.assertEqual(self.wait(controller, job)["status"], "cancelled")
        self.await_job_exit(controller, job)
        self.saved_receipt(job)

    def test_a_cancel_during_a_controller_round_keeps_the_rounds_receipt(self):
        controller, job = self.slow_round()
        cancelled = self.cancel(controller, job)
        self.assertEqual(cancelled["status"], "cancelled", cancelled)
        self.await_job_exit(controller, job)  # on a busy machine the record can settle before the worker has gone
        self.saved_receipt(job)


class ManualCallTests(unittest.TestCase):
    """What a call by hand leaves on a stopped job's record (job_debug._manual)."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def stopped(self, strategy, error, status="failed"):
        options = {"strategy": strategy}
        if strategy == "controller":
            from controller_fixture import ControllerAgent
            options["controller_policy"] = ControllerAgent(self.base / "agent").policy()
        job, config = self.direct_job(self.controller(**options), key=strategy + "-" + status)
        job_dir = Path(config["job_dir"])
        execution._update_public(job_dir, lambda record: execution._with_event(
            record, "failed", "Execution stopped.", status, error=error, resume_available=True))
        return job_dir

    def record(self, job_dir):
        record = json.loads((job_dir / "public.json").read_text())
        return record["status"], record.get("error"), record["resume_available"]

    def test_a_job_an_error_stopped_keeps_its_status_and_error_after_calls_by_hand(self):
        for strategy in ("controller", "fixed"):
            job_dir = self.stopped(strategy, "Execution worker is no longer running.")
            self.assertEqual("strategy" in json.loads((job_dir / "config.json").read_text()), strategy == "controller")
            first = job_debug.call(job_dir, "get_run_state", allow_execution=True, request_id="look")
            self.assertEqual(self.record(job_dir), ("failed", "Execution worker is no longer running.", True), strategy)
            self.assertEqual(job_debug.call(job_dir, "get_run_state", allow_execution=True, request_id="look"), first)
            self.assertEqual(self.record(job_dir), ("failed", "Execution worker is no longer running.", True), strategy)
            self.assertEqual(json.loads((job_dir / "public.json").read_text())["events"][-1]["message"],
                             "Execution stopped." if strategy == "controller"  # a query leaves its record alone
                             else "Manual tool calls ended; the job keeps its earlier stop.")

    def test_a_held_job_stays_held_after_calls_by_hand(self):
        job_dir = self.stopped("fixed", job_debug.HELD)
        job_debug.call(job_dir, "get_run_state", allow_execution=True)
        self.assertEqual(self.record(job_dir)[:2], ("failed", job_debug.HELD))
        job_dir = self.stopped("controller", None, status="paused")
        job_debug.call(job_dir, "get_run_state", allow_execution=True)
        self.assertEqual(self.record(job_dir), ("paused", None, True))


class InterfaceTests(unittest.TestCase):
    """job-call, its control alias and MCP hand background to the one core function."""

    def cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main([*args, "--json"]), 0, output.getvalue())
        return json.loads(output.getvalue())

    def test_job_call_its_control_alias_and_mcp_pass_background(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(job_debug, "call", return_value={"outcome": "running", "operation_id": "x"}) as call:
            params = Path(directory, "params.json")
            params.write_text("{}")
            self.cli("job-call", directory, "run_checks", "--background", "--allow-execution")
            self.cli("control", directory, "run_checks", "--arguments", str(params), "--background",
                     "--request-id", "x")
            mcp_server.job_operation(directory, "call", "run_checks", background=True, allow_execution=True)
            self.cli("job-call", directory, "run_checks", "--allow-execution")
        self.assertEqual([item.kwargs.get("background") for item in call.call_args_list], [True, True, True, None])
        self.assertEqual(call.call_args_list[1].kwargs["request_id"], "x")
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps({"job_dir": directory}))
            with self.assertRaisesRegex(ValueError, "background call runs in the job's worker"):
                job_debug.call(directory, "get_run_state", allow_execution=True, background=True)


if __name__ == "__main__":
    unittest.main()
