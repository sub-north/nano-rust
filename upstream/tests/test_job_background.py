# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background operations: a call that returns once its operation started, observed while it runs,
replayed under its request id, and cancelled without touching any process but its own."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_execution as fixture
from controller_fixture import ControllerAgent
from test_job_protocol import bare_job

from nanolize import execution, execution_backends, job_runner, job_tools, strategies
from nanolize.execution_backends import process_identity, process_matches
from nanolize.job_tools import background, freeze, invoke, ledger, manage, read_journal, read_state

WAIT = 60  # seconds a test waits for something that happens at once on an idle machine


AUTHOR = "run_agent"  # the controller's author call: it only writes drafts


def reaped(process):
    """Cleanup for a process a test started: end it and reap it."""
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdout, process.stderr):
        if stream:
            stream.close()


def await_true(test, condition, what):
    deadline = time.monotonic() + WAIT
    while not condition():
        if time.monotonic() > deadline:
            test.fail("Timed out waiting for " + what)
        time.sleep(0.02)


class Job:
    """A frozen job of the controller's tool set, driven in this process (no worker), whose author waits for a gate."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def start(self):
        agent = ControllerAgent(self.base / "agent")
        self.gate = self.base / "gate"
        self.gate.mkdir()
        self.gated_runner()
        controller = self.controller(strategy="controller", controller_policy=agent.policy(max_parallel_agents=2))
        _, self.config = self.direct_job(controller)
        self.job_dir = Path(self.config["job_dir"])
        self.addCleanup(self.release)
        self.addCleanup(background.stop, self.job_dir)
        for name in freeze.NEXT_ORDER:  # the freeze of the final tool set
            self.assertNotEqual(invoke(self.config, name)["outcome"], "blocked", name)

    def gated_runner(self):
        """An author that writes its draft, says it started (its pid, in the gate), then waits for the gate."""
        self.runner.write_text("\n".join([
            "from pathlib import Path", "import os, sys, time",
            "root = Path(sys.argv[1]); sys.stdin.read()",
            "(root / 'core.py').write_text('def read(config, key, default):\\n    return config.get(key, default)\\n')",
            "gate = Path(" + repr(str(self.gate)) + ")",
            "(gate / (str(os.getpid()) + '.start')).write_text(root.parent.name)",
            "deadline = time.monotonic() + 120",
            "while not (gate / 'release').exists() and time.monotonic() < deadline:",
            "    time.sleep(0.02)", ""]))

    def release(self):
        (self.gate / "release").write_text("go")

    def authors(self, count):
        """The started authors' processes, once ``count`` of them started."""
        await_true(self, lambda: len(list(self.gate.glob("*.start"))) >= count, str(count) + " author(s)")
        return [process_identity(int(path.stem)) for path in self.gate.glob("*.start")]

    def status(self, operation_id):
        return invoke(self.config, "get_operation_status", {"operation_id": operation_id})["operation"]

    def ended(self, operation_id):
        """The operation's line, once its call has ended and its thread has finished (see background.settle)."""
        await_true(self, lambda: not background.busy(self.job_dir), operation_id + " to end")
        return self.status(operation_id)


class BackgroundTests(Job, unittest.TestCase):
    def test_a_background_call_is_observed_while_it_runs_and_its_request_replays_its_result(self):
        self.start()
        tool = AUTHOR
        started = invoke(self.config, tool, request_id="async-author", background=True)
        self.assertEqual(started, {"outcome": "running", "operation_id": "async-author"})
        self.authors(1)
        # While it runs: found by its id, listed as running, and the same request answers "running".
        running = self.status("async-author")
        self.assertEqual((running["tool"], running["status"], running["caller"]), (tool, "running", "owner"))
        self.assertEqual([item["id"] for item in invoke(self.config, "get_operation_history",
                                                        {"status": "running"})["items"]], ["async-author"])
        self.assertEqual(invoke(self.config, tool, request_id="async-author", background=True), started)
        self.assertEqual(invoke(self.config, tool, request_id="async-author"), started)  # not waited for either
        with self.assertRaises(execution.IdempotencyConflict):
            invoke(self.config, "get_run_state", request_id="async-author")
        self.release()
        done = self.ended("async-author")
        self.assertEqual((done["status"], done["outcome"]), ("ok", "completed"))
        # Its line is the one the thread journaled when it ended; the request now replays that result.
        line = next(entry for entry in read_journal(self.job_dir) if entry["kind"] == "op" and entry.get("id") == "async-author")
        self.assertEqual(invoke(self.config, tool, request_id="async-author"), line["result"])
        self.assertEqual(line["result"]["outcome"], "completed")
        self.assertEqual(read_state(self.config).progress["author_call"]["status"], "completed")
        read_journal(self.job_dir, strict=True)

    def test_a_call_that_changes_the_job_waits_while_queries_answer_beside_the_operation(self):
        self.start()
        operation = invoke(self.config, AUTHOR, background=True)["operation_id"]
        self.authors(1)
        lock = background.lock(self.job_dir)
        self.assertFalse(lock.acquire(blocking=False))  # the operation holds the job while it runs
        answers = {}
        threads = [threading.Thread(target=lambda: answers.update(
                       query=invoke(self.config, "get_run_state"))),
                   threading.Thread(target=lambda: answers.update(
                       note=invoke(self.config, "record_unknown", {"question": "Is zero a value?"})))]
        for thread in threads:
            thread.start()
        threads[0].join(WAIT)
        self.assertFalse(threads[0].is_alive())  # a query does not wait, and its progress check is skipped
        self.assertEqual(answers["query"]["outcome"], "ok")
        self.assertNotIn("note", answers)
        self.assertNotIn("record_unknown", [op["tool"] for op in read_state(self.config).history])
        self.release()
        threads[1].join(WAIT)
        self.assertEqual(answers["note"]["outcome"], "recorded")
        tools = [(op["tool"], op["status"]) for op in read_state(self.config).history]
        # The waiting call ran after the operation ended: its line follows the operation's.
        self.assertLess(tools.index((AUTHOR, "ok")), tools.index(("record_unknown", "ok")))
        self.assertEqual(self.status(operation)["status"], "ok")

    def test_a_cancelled_author_call_keeps_its_drafts_and_the_job_still_checks_its_controls(self):
        self.start()
        tool = AUTHOR
        invoke(self.config, tool, request_id="slow-author", background=True)
        author, = self.authors(1)
        sealed = read_state(self.config).progress
        cancelled = invoke(self.config, "cancel_operation", {"operation_id": "slow-author"})
        self.assertEqual({key: cancelled[key] for key in ("outcome", "operation_id", "status")},
                         {"outcome": "cancelled", "operation_id": "slow-author", "status": "cancelled"})
        self.assertFalse(process_matches(author))
        line = self.status("slow-author")
        self.assertEqual((line["status"], line["error"]), ("cancelled", "OperationCancelled"))
        # The draft the author wrote stays; the job's state is what its checkpoint sealed before the call.
        draft = self.job_dir / "authoring" / "core.py"
        self.assertIn("config.get(key, default)", draft.read_text())
        state = read_state(self.config)
        ledger.check_progress(state)
        self.assertEqual(state.progress, sealed)
        self.assertEqual(state.phase, "frozen")
        # The call was counted before its author started, and stays on record as one that never returned.
        self.assertEqual((state.progress["author_attempts"], state.progress["author_call"]["status"]), (1, "running"))
        execution._validate_checkpoint(self.config)
        with self.assertRaisesRegex(execution.IdempotencyConflict, r"without a result \(cancelled"):
            invoke(self.config, tool, request_id="slow-author")
        # Its frozen controls are still checked: a changed contract is refused before any resume.
        (self.job_dir / "authoring" / ".nanolize-rewrite" / "contract.json").write_text("{}")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "changed"):
            execution._validate_checkpoint(self.config)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "changed"):
            execution._recover_checkpoint(self.config)

    def test_a_cancel_that_comes_while_a_call_integrates_returns_the_job_to_its_sealed_checkpoint(self):
        self.start()
        self.release()
        self.assertEqual(invoke(self.config, AUTHOR)["outcome"], "completed")
        sealed = read_state(self.config).progress
        real = execution._commit

        def cancelled_meanwhile(worktree):  # the drafts are in the worktree; nothing of it is sealed yet
            background.cancel(self.job_dir, "late-save")
            return real(worktree)
        with patch.object(execution, "_commit", side_effect=cancelled_meanwhile):
            invoke(self.config, "save_candidate", {"reason": "Simpler lookup"}, request_id="late-save", background=True)
            done = self.ended("late-save")
        self.assertEqual((done["status"], done["error"]), ("cancelled", "OperationCancelled"))
        # The integration it began was not sealed: it is undone, as a resume would; the drafts stay.
        self.assertIsNone(background.failure(self.job_dir))
        state = read_state(self.config)
        ledger.check_progress(state)
        self.assertEqual((state.progress, state.phase), (sealed, "frozen"))
        self.assertIsNone(ledger.candidate(state))
        execution._validate_checkpoint(self.config)
        self.assertIn("config.get(key, default)", (self.job_dir / "authoring" / "core.py").read_text())
        self.assertNotIn("config.get(key, default)", (self.job_dir / "worktree" / "core.py").read_text())
        self.assertEqual(invoke(self.config, "save_candidate", {"reason": "Simpler lookup"})["outcome"], "done")

    def test_cancelling_a_workspace_batch_ends_only_its_own_author_processes(self):
        self.start()
        ids = [invoke(self.config, "create_implementation_workspace", {"reason": "Independent draft"})["workspace_id"]
               for _ in range(2)]
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        self.addCleanup(reaped, unrelated)
        started = invoke(self.config, "run_workspace_agents", {"requests": [{"workspace_id": value} for value in ids]},
                         request_id="parallel", background=True)
        self.assertEqual(started, {"outcome": "running", "operation_id": "parallel"})
        authors = self.authors(2)
        self.assertEqual(sorted(path.read_text() for path in self.gate.glob("*.start")), sorted(ids))
        # A process this thread starts meanwhile (as a controller round does) belongs to no operation.
        beside = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        self.addCleanup(reaped, beside)
        self.assertEqual(self.status("parallel")["status"], "running")
        # The workspaces' status answers beside the batch: a query takes no operation lock.
        shown = invoke(self.config, "get_workspace_status")
        self.assertEqual(sorted(item["id"] for item in shown["workspaces"]), sorted(ids))
        stopped = invoke(self.config, "cancel_operation", {"operation_id": "parallel"})
        self.assertEqual((stopped["outcome"], stopped["status"], stopped["processes_signalled"]), ("cancelled", "cancelled", 2))
        self.assertTrue(all(not process_matches(author) for author in authors))
        self.assertIsNone(unrelated.poll())
        self.assertIsNone(beside.poll())
        # Both attempts were sealed before the authors started; both drafts stay where their authors left them.
        state = read_state(self.config)
        ledger.check_progress(state)
        self.assertEqual(state.progress["author_attempts"], 2)
        for value in ids:
            draft = self.job_dir / "implementation-workspaces" / value / "authoring" / "core.py"
            self.assertIn("config.get(key, default)", draft.read_text())
        for value in ids:  # each draft can still be saved as a candidate
            kept = invoke(self.config, "save_workspace_candidate", {"workspace_id": value, "reason": "Retain draft"})
            self.assertNotEqual(kept["outcome"], "blocked", kept)
        self.assertEqual(json.loads((self.job_dir / "rewrite-progress.json").read_text())["author_attempts"], 2)

    def test_cancel_reports_an_operation_that_ended_and_refuses_one_in_the_foreground(self):
        job, config = bare_job(self)
        note = invoke(config, "record_unknown", {"question": "Is zero a value?"}, request_id="note")
        self.assertEqual(note["outcome"], "recorded")
        ended = invoke(config, "cancel_operation", {"operation_id": "note"})
        self.assertEqual((ended["outcome"], ended["status"]), ("ended", "ok"))
        self.assertEqual(invoke(config, "cancel_operation", {"operation_id": "op-99"})["outcome"], "not_found")
        self.assertEqual(invoke(config, "cancel_operation", {"operation_id": "op-0"})["outcome"], "blocked")
        refused = []

        def while_it_runs(ctx, evidence):  # the call running in this (the foreground) thread
            running, = [op["id"] for op in read_state(config).history if op["status"] == "running"]
            refused.append(invoke(config, "cancel_operation", {"operation_id": running}))
            return []
        with patch.object(manage, "_evidence", side_effect=while_it_runs):
            invoke(config, "record_unknown", {"question": "Is None a value?"})
        self.assertEqual(refused[0]["outcome"], "blocked")
        self.assertIn("runs in the foreground", refused[0]["reason"])

    def test_a_background_call_needs_a_controller_job(self):
        job, config = bare_job(self, strategy="fixed")
        with self.assertRaisesRegex(ValueError, "Only a controller job"):
            invoke(config, "record_unknown", {"question": "Is zero a value?"}, background=True)
        self.assertEqual([entry["kind"] for entry in read_journal(job)], ["session"])
        # A query answers at once whatever its caller asked.
        job, config = bare_job(self)
        self.assertEqual(invoke(config, "get_run_state", background=True)["outcome"], "ok")


class CancellationPointTests(unittest.TestCase):
    def test_a_cancelled_operation_stops_where_it_waits_for_or_polls_its_process_and_starts_no_other(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-cancel-")
        self.addCleanup(directory.cleanup)
        seen, running = [], threading.Event()

        def body(started):
            started("op-1")
            process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            running.set()
            for step in (process.wait, process.poll, lambda: subprocess.Popen([sys.executable, "-c", "pass"])):
                try:
                    step()
                    seen.append("went on")
                except execution.OperationCancelled:
                    seen.append("cancelled")
            return {}
        self.assertEqual(background.start(directory.name, body), ("op-1", None))
        self.assertTrue(running.wait(WAIT))
        self.assertEqual(background.cancel(directory.name, "op-1"), {"signalled": 1, "stopped": True, "ended": True})
        self.assertEqual(seen, ["cancelled", "cancelled", "cancelled"])
        self.assertEqual(background.running(directory.name), [])


class JournalTests(unittest.TestCase):
    def test_threads_appending_at_once_number_every_line_once(self):
        job, config = bare_job(self)
        barrier = threading.Barrier(8)

        def append(number):
            barrier.wait()
            for index in range(25):
                job_tools._append(job, {"kind": "op", "tool": "probe", "thread": number, "index": index})
        threads = [threading.Thread(target=append, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT)
        self.assertEqual([entry["seq"] for entry in read_journal(job, strict=True)], list(range(1, 202)))


class WorkerTests(Job, unittest.TestCase):
    """What a job's worker does with background operations (job_runner.run), its strategy scripted."""

    def run_job(self, *steps):
        """job_runner.run with a strategy that answers ``steps`` in turn (a Step, DONE, or a function of the
        state). The gate opens the first time the worker waits, so an operation ends only if the worker waits."""
        answers = iter(steps)
        real = time.sleep

        def next_step(state):
            answer = next(answers)
            return answer(state) if callable(answer) else answer

        def waiting(seconds):
            self.release()
            real(seconds)
        with patch.object(strategies, "load", return_value=SimpleNamespace(next_step=next_step)), \
                patch.object(execution, "_recover_checkpoint", return_value=None), \
                patch.object(job_runner, "time", SimpleNamespace(sleep=waiting, monotonic=time.monotonic)):
            job_runner.run(self.config)

    def launch(self, then=strategies.DONE):
        """A strategy step that starts the author call in the background (as the controller will), then answers ``then``."""
        def step(state):
            invoke(self.config, AUTHOR, request_id="async-author", background=True)
            self.authors(1)
            if isinstance(then, BaseException):
                raise then
            if then == "hold":
                job_runner.hold(self.job_dir)
                return strategies.DONE
            return then
        return step

    def test_a_run_ends_only_once_its_background_operations_have_ended(self):
        self.start()
        self.run_job(self.launch(), strategies.DONE)
        self.assertFalse(background.busy(self.job_dir))
        self.assertEqual(self.status("async-author")["status"], "ok")

    def test_a_stopping_worker_stops_its_background_operations_and_their_lines_say_so(self):
        self.start()
        with self.assertRaises(execution.JobCancelled):
            self.run_job(self.launch(execution.JobCancelled("Owner requested cancellation")))
        author = process_identity(int(next(self.gate.glob("*.start")).stem))
        self.assertTrue(author is None or not process_matches(author))
        line = self.status("async-author")
        self.assertEqual((line["status"], line["error"]), ("stopped", "OperationCancelled"))

    def test_an_error_a_background_operation_raised_stops_the_run_at_the_next_step(self):
        self.start()
        with patch.object(execution, "_run_runner", side_effect=KeyError("a bug")):
            invoke(self.config, AUTHOR, request_id="async-author", background=True)
            await_true(self, lambda: not background.busy(self.job_dir), "the operation to end")
        self.assertEqual(self.status("async-author")["status"], "error")
        with self.assertRaisesRegex(KeyError, "a bug"):
            self.run_job()
        self.assertIsNone(background.failure(self.job_dir))  # raised once

    def test_a_hold_waits_for_the_background_operations_then_stops_the_worker(self):
        self.start()
        with self.assertRaises(execution.JobHeld):
            self.run_job(self.launch("hold"))
        self.assertEqual(self.status("async-author")["status"], "ok")  # it ended before the worker stopped
        hold = self.job_dir / job_runner.REQUESTS / job_runner.HOLD
        self.assertFalse((self.job_dir / "hold.json").exists())  # a controller job's hold is one of its requests
        self.assertFalse(hold.exists())
        self.assertTrue(hold.with_name(job_runner.HELD).is_file())  # taken: the worker is stopping for it
        self.assertTrue(job_runner.holding(self.job_dir))
        job_runner.release(self.job_dir)
        self.assertFalse(job_runner.holding(self.job_dir))


class TerminationTests(unittest.TestCase):
    def test_a_killed_process_counts_as_stopped_once_the_kernel_has_ended_it(self):
        process = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, "
                                    "signal.SIG_IGN); print('ready', flush=True); time.sleep(120)"],
                                   stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(reaped, process)
        process.stdout.readline()
        identity = process_identity(process.pid)
        threading.Thread(target=process.wait, daemon=True).start()  # reaps it as soon as it ends
        real = os.kill

        def slow_kernel(pid, number):  # SIGKILL takes effect a moment after it was sent
            if number == signal.SIGKILL:
                threading.Timer(0.3, real, (pid, number)).start()
            else:
                real(pid, number)
        with patch.object(execution_backends.os, "kill", side_effect=slow_kernel):
            released = execution_backends.terminate_owned_processes(identity, grace=0.05)
        self.assertEqual(released, {"stopped": True, "signalled": 1})
        self.assertFalse(process_matches(identity))

    def test_a_cancelled_worker_gets_time_to_stop_before_its_tree_is_killed(self):
        script = ("import signal, sys, time\n"
                  "def stop(*_):\n"
                  "    time.sleep(1)\n"  # its own cleanup, longer than the tree's grace
                  "    open(sys.argv[1], 'w').write('clean')\n"
                  "    sys.exit(0)\n"
                  "signal.signal(signal.SIGTERM, stop)\n"
                  "print('ready', flush=True)\n"
                  "time.sleep(120)\n")
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory, "cleaned")
            backend = execution_backends.LocalBackend()
            worker = subprocess.Popen([sys.executable, "-c", script, str(marker)], stdout=subprocess.PIPE)
            self.addCleanup(reaped, worker)
            worker.stdout.readline()
            threading.Thread(target=worker.wait, daemon=True).start()
            handle = {"kind": "local", "owner": "probe", **process_identity(worker.pid)}
            outcome = backend.cancel(handle, owner="probe")
            self.assertTrue(outcome["terminal"])
            self.assertEqual(marker.read_text(), "clean")


if __name__ == "__main__":
    unittest.main()
