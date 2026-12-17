# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The operation protocol of job tools: a call a caller names (request_id) happens once, and an
operation that started can be found while it runs and after its worker died."""
from contextlib import redirect_stdout
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_controller_worker as worker
import test_execution as fixture
import test_job_tools as tools
from nanolize import cli, execution, job_debug, job_tools, mcp_server
from nanolize.execution_backends import process_matches
from nanolize.job_tools import (INTERRUPTED, JOURNAL, begin_session, invoke, ledger, manage, operation_id, read_journal,
                                recorded, read_state)
# The ledger's fields of an op line, which a fixed job's lines carry as an internal detail since phase 5.
LEDGER = {"candidate", "artifacts", "binding"}


def bare_job(test, strategy="controller"):
    """A job directory with nothing but a journal: enough for the tools that need no contract."""
    directory = tempfile.TemporaryDirectory(prefix="nanolize-protocol-")
    test.addCleanup(directory.cleanup)
    job = Path(directory.name)
    config = {"job_id": "a" * 32, "job_dir": str(job), "root": str(job),
              **({"strategy": {"name": "controller"}} if strategy == "controller" else {})}
    begin_session(job, "start")
    return job, config


class RequestIdTests(unittest.TestCase):
    def setUp(self):
        self.job, self.config = bare_job(self)

    def call(self, tool, request_id=None, /, **params):
        return invoke(self.config, tool, params, request_id=request_id)

    def ops(self):
        return [entry for entry in read_journal(self.job) if entry["kind"] == "op"]

    def test_the_same_request_returns_the_recorded_result_and_runs_nothing(self):
        first = self.call("record_unknown", "note-1", question="Is zero a value?")
        self.assertEqual(first, {"outcome": "recorded", "unknown_id": "unknown-1", "status": "open"})
        journal = (self.job / JOURNAL).read_bytes()
        self.assertEqual(self.call("record_unknown", "note-1", question="Is zero a value?"), first)
        self.assertEqual(list(json.loads((self.job / manage.FILE).read_text())), ["unknown-1"])  # recorded once
        self.assertEqual((self.job / JOURNAL).read_bytes(), journal)  # a replay is no operation
        # The request id is the operation's id: history and status find it under that name.
        self.assertEqual([entry["id"] for entry in self.ops()], ["note-1"])
        shown = self.call("get_operation_status", operation_id="note-1")
        self.assertEqual((shown["outcome"], shown["operation"]["id"], shown["operation"]["result"]),
                         ("found", "note-1", first))
        listed = self.call("get_operation_history", operation_id="note-1")
        self.assertEqual([item["id"] for item in listed["items"]], ["note-1"])
        # Without a name every call is its own operation, as before.
        self.assertEqual(self.call("record_unknown", question="Is zero a value?")["unknown_id"], "unknown-2")

    def test_another_call_under_the_same_request_id_is_a_conflict(self):
        self.call("record_unknown", "note-1", question="Is zero a value?", capabilities=["core"])
        journal = (self.job / JOURNAL).read_bytes()
        for tool, params in (("record_unknown", {"question": "Is None a value?", "capabilities": ["core"]}),
                             ("record_unknown", {"question": "Is zero a value?"}),
                             ("record_unknown", {"question": "Is zero a value?", "capabilities": ["core"], "status": "open"}),
                             ("request_clarification", {"question": "Is zero a value?", "capabilities": ["core"]}),
                             ("get_run_state", {})):
            with self.assertRaisesRegex(execution.IdempotencyConflict, "note-1 already names another call"):
                invoke(self.config, tool, params, request_id="note-1")
        self.assertEqual((self.job / JOURNAL).read_bytes(), journal)
        self.assertEqual(list(json.loads((self.job / manage.FILE).read_text())), ["unknown-1"])

    def test_a_recorded_refusal_is_returned_as_it_was(self):
        blocked = self.call("run_checks", "checks-early")  # its state is not met: there is no candidate
        refused = self.call("get_operation_status", "status-odd", operation_id="op-0")  # the tool refuses its parameters
        self.assertEqual((blocked["outcome"], refused["outcome"]), ("blocked", "blocked"))
        journal = (self.job / JOURNAL).read_bytes()
        self.assertEqual(self.call("run_checks", "checks-early"), blocked)
        self.assertEqual(self.call("get_operation_status", "status-odd", operation_id="op-0"), refused)
        self.assertEqual((self.job / JOURNAL).read_bytes(), journal)

    def test_a_query_too_large_for_the_journal_is_replayed_whole(self):
        for index in range(60):
            self.call("record_unknown", question="Question " + str(index) + " " + "x" * 300)
        first = self.call("get_operation_history", "query-1", limit=200)
        self.assertEqual(len(first["items"]), 60)
        line = self.ops()[-1]
        self.assertEqual((line["id"], line["result"]["stored"]), ("query-1", "result-1"))  # only its summary is journaled
        self.assertEqual(self.call("get_operation_history", "query-1", limit=200), first)
        self.assertEqual(self.call("get_operation_status", operation_id="query-1")["operation"]["result"],
                         {"outcome": "page", "total": 60, "offset": 0, "next_offset": None, "through": line["seq"] - 1,
                          "stored": "result-1"})
        with self.assertRaises(execution.IdempotencyConflict):
            self.call("get_operation_history", "query-1", limit=3)
        for number in range(2, 6):
            self.call("get_operation_history", "query-" + str(number), limit=200)
        self.assertLess(len(json.dumps(self.ops()[-1])), ledger.STORED)  # a page never embeds earlier pages
        # Changed bytes of the stored page are an integrity error, never a replayed result.
        (self.job / ledger.ROOT / "result-1.json").write_text("{}")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "artifact changed"):
            self.call("get_operation_history", "query-1", limit=200)

    def test_an_operation_that_raised_has_no_result_to_replay(self):
        with patch.object(manage, "_evidence", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.call("record_unknown", "note-1", question="Is zero a value?")
        self.assertEqual([(entry["id"], entry["status"], entry["error"]) for entry in self.ops()],
                         [("note-1", "error", "OSError")])
        journal = (self.job / JOURNAL).read_bytes()
        with self.assertRaisesRegex(execution.IdempotencyConflict, r"ended without a result \(error: OSError\).*new request id"):
            self.call("record_unknown", "note-1", question="Is zero a value?")  # it could run now, but an id runs once
        self.assertEqual((self.job / JOURNAL).read_bytes(), journal)
        self.assertFalse((self.job / manage.FILE).exists())
        self.assertEqual(self.call("record_unknown", "note-2", question="Is zero a value?")["unknown_id"], "unknown-1")

    def test_a_request_id_is_a_bounded_name_that_is_never_a_journal_id(self):
        for value in ("op-7", "op-next", "", "two words", "../escape", "x" * 101, "line\n", 7, True):
            with self.assertRaisesRegex(ValueError, "request id"):
                self.call("get_run_state", value)
        self.assertEqual(self.ops(), [])
        self.assertEqual(self.call("get_run_state", "x" * 100)["outcome"], "ok")
        self.assertEqual(self.call("get_run_state", "OP-7_a")["outcome"], "ok")
        state = read_state(self.config)
        self.assertIsNone(recorded(state, "get_run_state", {}, "free-name"))
        self.assertEqual(recorded(state, "get_run_state", None, "OP-7_a")["outcome"], "ok")

    def test_a_fixed_job_records_an_id_only_for_a_call_that_names_itself(self):
        job, fixed = bare_job(self, strategy="fixed")
        invoke(fixed, "record_unknown", {"question": "Is zero a value?"})
        named = invoke(fixed, "record_unknown", {"question": "Is None a value?"}, request_id="note-1")
        self.assertEqual(invoke(fixed, "record_unknown", {"question": "Is None a value?"}, request_id="note-1"), named)
        lines = [json.loads(line) for line in (job / JOURNAL).read_text().splitlines()]
        self.assertEqual([(entry["kind"], entry.get("id")) for entry in lines],
                         [("session", None), ("op", None), ("op", "note-1")])
        self.assertEqual(set(lines[1]) - LEDGER, {"kind", "seq", "session", "tool", "caller", "params", "started_at",
                                                  "status", "outcome", "result", "duration_seconds"})  # a fixed job's line
        self.assertEqual(invoke(fixed, "get_operation_status", {"operation_id": "op-2"})["operation"]["tool"],
                         "record_unknown")


# A worker that is killed while record_unknown runs: the tool has started and never returns.
DYING_WORKER = """
import json, os, sys
from unittest.mock import patch
from nanolize.job_tools import invoke, manage
with patch.object(manage, "_evidence", side_effect=lambda *args: os._exit(9)):
    invoke(json.loads(sys.argv[1]), "record_unknown", {"question": "Is zero a value?"}, request_id=sys.argv[2] or None)
"""


class OperationStatusTests(unittest.TestCase):
    """A controller job journals a line when a tool starts, so the operation can be found before its
    line of results exists: running while its worker lasts, interrupted once that is gone."""

    def setUp(self):
        self.job, self.config = bare_job(self)

    def lines(self):
        return [json.loads(line) for line in (self.job / JOURNAL).read_text().splitlines()]

    def operations(self):
        return [(operation_id(op), op["tool"], op["status"]) for op in read_state(self.config).history]

    def status(self, operation):
        return invoke(self.config, "get_operation_status", {"operation_id": operation})

    def cut_off(self, tool="record_unknown", **params):
        """Call ``tool`` so that its start line is written and its op line never is (the disk fills up)."""
        real = job_tools._append

        def append(job_dir, entry):
            if entry["kind"] == "op" and entry["tool"] == tool:
                raise OSError("No space left on device")
            return real(job_dir, entry)
        with patch.object(job_tools, "_append", side_effect=append), self.assertRaises(OSError):
            invoke(self.config, tool, params)

    def test_a_started_operation_is_running_until_its_op_line_takes_its_place(self):
        seen = {}

        def while_it_runs(ctx, evidence):
            seen["operations"] = self.operations()
            seen["status"] = self.status("op-2")
            seen["page"] = invoke(self.config, "get_operation_history", {"status": "running"})
            return []
        with patch.object(manage, "_evidence", side_effect=while_it_runs):
            result = invoke(self.config, "record_unknown", {"question": "Is zero a value?"},
                            caller="strategy:controller", ref={"round": 1, "index": 0})
        self.assertEqual(seen["operations"], [("op-2", "record_unknown", "running")])
        running = seen["status"]["operation"]
        self.assertEqual(seen["status"]["outcome"], "found")
        self.assertEqual({key: running[key] for key in ("id", "seq", "tool", "caller", "status", "outcome", "ref",
                                                        "params", "result", "duration_seconds")},
                         {"id": "op-2", "seq": 2, "tool": "record_unknown", "caller": "strategy:controller",
                          "status": "running", "outcome": "running", "ref": {"round": 1, "index": 0},
                          "params": {"question": "Is zero a value?"}, "result": {}, "duration_seconds": None})
        self.assertEqual([item["id"] for item in seen["page"]["items"]], ["op-2"])
        # The start line, the two queries made meanwhile (one line each), then the operation's own line.
        start, *queries, done = self.lines()[1:]
        self.assertEqual((start["kind"], start["seq"], start["op"]["tool"], start["op"]["ref"], start["process"]["pid"]),
                         ("start", 2, "record_unknown", {"round": 1, "index": 0}, os.getpid()))
        self.assertEqual(set(start), {"kind", "seq", "op", "process"})  # nothing a reader of op lines selects by
        self.assertEqual([(entry["kind"], entry["seq"], entry.get("id")) for entry in queries],
                         [("op", 3, None), ("op", 4, None)])
        self.assertEqual((done["kind"], done["seq"], done["id"], done["status"], done["result"]),
                         ("op", 5, "op-2", "ok", result))
        self.assertEqual({key: done[key] for key in start["op"]}, start["op"])  # the same call, now with its result
        # Every operation once, in journal order; the id stays the one it started under.
        self.assertEqual(self.operations(), [("op-3", "get_operation_status", "ok"),
                                             ("op-4", "get_operation_history", "ok"), ("op-2", "record_unknown", "ok")])
        self.assertEqual(self.status("op-2")["operation"]["result"], result)
        self.assertEqual(self.status("op-5")["outcome"], "not_found")
        self.assertEqual(invoke(self.config, "get_operation_history", {"status": "running"})["total"], 0)
        read_journal(self.job, strict=True)

    def test_only_a_tool_that_runs_in_a_controller_job_gets_a_start_line(self):
        invoke(self.config, "get_run_state")  # a query
        invoke(self.config, "run_checks")  # blocked: its state is not met
        self.assertEqual([(entry["kind"], entry.get("id")) for entry in self.lines()[1:]], [("op", None), ("op", None)])
        refused = invoke(self.config, "record_unknown", {"question": "Is zero a value?", "unknown_id": "unknown-9"})
        self.assertEqual(refused["outcome"], "blocked")  # refused by the tool itself, which had started
        self.assertEqual([(entry["kind"], entry.get("id"), entry.get("status")) for entry in self.lines()[3:]],
                         [("start", None, None), ("op", "op-4", "blocked")])
        job, config = bare_job(self, strategy="fixed")
        invoke(config, "record_unknown", {"question": "Is zero a value?"})
        line, = [json.loads(text) for text in (job / JOURNAL).read_text().splitlines()[1:]]
        self.assertEqual(set(line) - LEDGER, {"kind", "seq", "session", "tool", "caller", "params", "started_at",
                                              "status", "outcome", "result", "duration_seconds"})  # no start line, no id

    def test_an_operation_whose_worker_died_is_interrupted_and_the_journal_goes_on(self):
        died = subprocess.run([sys.executable, "-c", DYING_WORKER, json.dumps(self.config), ""], timeout=120,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(died.returncode, 9)
        start = self.lines()[-1]
        self.assertEqual((start["kind"], start["seq"]), ("start", 2))
        self.assertFalse(process_matches(start["process"]))
        # No later session says so: the process that started it is gone.
        self.assertEqual(self.operations(), [("op-2", "record_unknown", "interrupted")])
        shown = self.status("op-2")["operation"]
        self.assertEqual((shown["status"], shown["outcome"], shown["result"], shown["params"]),
                         ("interrupted", "interrupted", {"reason": INTERRUPTED}, {"question": "Is zero a value?"}))
        self.assertEqual(invoke(self.config, "get_operation_history", {"status": "interrupted"})["total"], 1)
        self.assertFalse((self.job / manage.FILE).exists())  # nothing is inferred or finished for it
        # The next launch reads the journal as it is and extends it; the interrupted operation stays one operation.
        self.assertEqual(begin_session(self.job, "resume"), 2)
        again = invoke(self.config, "record_unknown", {"question": "Is zero a value?"})
        self.assertEqual(again["unknown_id"], "unknown-1")
        self.assertEqual([entry["seq"] for entry in read_journal(self.job, strict=True)], list(range(1, 8)))
        self.assertEqual(self.operations(), [("op-2", "record_unknown", "interrupted"), ("op-3", "get_operation_status", "ok"),
                                             ("op-4", "get_operation_history", "ok"), ("op-6", "record_unknown", "ok")])

    def test_a_later_session_ends_what_an_earlier_one_started_whatever_its_process(self):
        self.cut_off(question="Is zero a value?")
        start = self.lines()[-1]
        self.assertEqual((start["kind"], start["process"]["pid"]), ("start", os.getpid()))
        self.assertEqual(self.operations(), [("op-2", "record_unknown", "running")])  # its process (this one) lives
        other_host = {**start, "process": {**start["process"], "host": "elsewhere", "pid": 1}}
        dead = {**start, "process": {**start["process"], "start": "1"}}
        unknown = {**start, "process": None}
        for line, status in ((dead, "interrupted"), (other_host, "running"), (unknown, "running")):
            (self.job / JOURNAL).write_text("".join(json.dumps(entry) + "\n" for entry in [*self.lines()[:-1], line]))
            self.assertEqual(self.operations(), [("op-2", "record_unknown", status)], line["process"])
            begin_session(self.job, "resume")  # a launch, or the fork the journal was copied into
            self.assertEqual(self.operations(), [("op-2", "record_unknown", "interrupted")], line["process"])
            (self.job / JOURNAL).write_text("".join(json.dumps(entry) + "\n" for entry in self.lines()[:-1]))

    def test_a_cut_off_op_line_leaves_the_operation_interrupted_for_the_next_launch(self):
        self.cut_off(question="Is zero a value?")
        with (self.job / JOURNAL).open("a") as stream:
            stream.write('{"id": "op-2", "kind": "op", "outcome": "open", "result": {"outcome": "op')  # the crash
        self.assertEqual(len(read_journal(self.job, strict=True)), 2)
        self.assertEqual(begin_session(self.job, "resume"), 2)  # drops the cut-off line, then continues the numbering
        self.assertEqual([(entry["kind"], entry["seq"]) for entry in read_journal(self.job, strict=True)],
                         [("session", 1), ("start", 2), ("session", 3)])
        self.assertEqual(self.operations(), [("op-2", "record_unknown", "interrupted")])
        invoke(self.config, "record_unknown", {"question": "Is zero a value?"})
        self.assertEqual(self.operations(), [("op-2", "record_unknown", "interrupted"), ("op-4", "record_unknown", "ok")])

    def test_a_named_request_is_running_while_it_runs_and_spent_once_interrupted(self):
        seen = []

        def while_it_runs(ctx, evidence):
            seen.append(invoke(self.config, "record_unknown", {"question": "Is zero a value?"}, request_id="note-1"))
            with self.assertRaises(execution.IdempotencyConflict):
                invoke(self.config, "record_unknown", {"question": "Is None a value?"}, request_id="note-1")
            return []
        with patch.object(manage, "_evidence", side_effect=while_it_runs):
            first = invoke(self.config, "record_unknown", {"question": "Is zero a value?"}, request_id="note-1")
        self.assertEqual(seen, [{"outcome": "running", "operation_id": "note-1"}])  # the same request, not a second run
        self.assertEqual(list(json.loads((self.job / manage.FILE).read_text())), ["unknown-1"])
        self.assertEqual(invoke(self.config, "record_unknown", {"question": "Is zero a value?"}, request_id="note-1"), first)
        self.assertEqual([(entry["kind"], operation_id(entry.get("op") or entry)) for entry in self.lines()[1:]],
                         [("start", "note-1"), ("op", "note-1")])
        died = subprocess.run([sys.executable, "-c", DYING_WORKER, json.dumps(self.config), "note-2"], timeout=120,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(died.returncode, 9)
        self.assertEqual(self.status("note-2")["operation"]["status"], "interrupted")
        with self.assertRaisesRegex(execution.IdempotencyConflict, r"without a result \(interrupted\).*new request id"):
            invoke(self.config, "record_unknown", {"question": "Is zero a value?"}, request_id="note-2")
        with self.assertRaisesRegex(execution.IdempotencyConflict, "already names another call"):
            invoke(self.config, "get_run_state", request_id="note-2")
        self.assertEqual(list(json.loads((self.job / manage.FILE).read_text())), ["unknown-1"])


class InterfaceTests(unittest.TestCase):
    """job-call, its control alias and MCP hand the caller's request id to the one core function."""

    def cli(self, *args, status=0):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main([*args, "--json"]), status, output.getvalue())
        return json.loads(output.getvalue())

    def test_job_call_its_control_alias_and_mcp_pass_the_request_id(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(job_debug, "call", return_value={"outcome": "ok"}) as call:
            params = Path(directory, "params.json")
            params.write_text('{"limit": 5}')
            self.cli("job-call", directory, "get_operation_history", "--params", '{"limit": 5}', "--request-id",
                     "page-1", "--allow-execution")
            self.cli("control", directory, "get_operation_history", "--arguments", str(params), "--request-id",
                     "page-1", "--allow-execution")
            mcp_server.job_operation(directory, "call", "get_operation_history", {"limit": 5}, allow_execution=True,
                                     request_id="page-1")
            self.assertEqual([(entry.args, entry.kwargs) for entry in call.call_args_list],
                             [((directory, "get_operation_history", {"limit": 5}),
                               {"allow_execution": True, "request_id": "page-1"})] * 3)
        with patch.object(job_debug, "call", side_effect=execution.IdempotencyConflict("page-1 names another call")):
            refused = self.cli("job-call", "job", "get_run_state", "--request-id", "page-1", status=2)
            self.assertEqual((refused["error"], refused["message"]), ("IdempotencyConflict", "page-1 names another call"))
            with self.assertRaisesRegex(mcp_server.ToolError, "IdempotencyConflict: page-1 names another call"):
                mcp_server.job_operation("job", "call", "get_run_state", request_id="page-1")


class DrivenRequestTests(unittest.TestCase):
    """Named calls of real stage tools on a fork of a held controller job (see test_job_tools.JobToolTests)."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    drive = tools.JobToolTests.drive
    jobs = tools.JobToolTests.jobs
    held = tools.JobToolTests.held

    def test_a_named_stage_call_runs_once_and_another_call_under_its_name_is_refused(self):
        job_dir, _ = self.held()
        fork = Path(job_debug.fork(job_dir)["fork"])
        entered = fork / "authoring/.nanolize-rewrite/runner-entered"
        with self.assertRaisesRegex(PermissionError, "allow_execution"):
            job_debug.call(fork, "run_agent", request_id="author-1")
        self.assertFalse(entered.exists())
        first = job_debug.call(fork, "run_agent", request_id="author-1", allow_execution=True)
        self.assertEqual((first["outcome"], first["attempt"]), ("completed", 1))
        entered.unlink()
        progress = (fork / "rewrite-progress.json").read_bytes()
        self.assertEqual(job_debug.call(fork, "run_agent", request_id="author-1", allow_execution=True), first)
        self.assertFalse(entered.exists())  # no second author call
        self.assertEqual((fork / "rewrite-progress.json").read_bytes(), progress)
        with self.assertRaises(execution.IdempotencyConflict):
            job_debug.call(fork, "run_checks", request_id="author-1", allow_execution=True)
        with self.assertRaises(execution.IdempotencyConflict):
            job_debug.call(fork, "run_agent", {"instructions": "Try again."}, request_id="author-1", allow_execution=True)
        # A call the job stopped in (here: to wait for the owner) raised; its name is spent, not replayed.
        ask = {"question": "Is a missing key an error?", "wait": True}
        with self.assertRaises(execution.AwaitingOwner):
            job_debug.call(fork, "request_clarification", ask, request_id="ask-1", allow_execution=True)
        with self.assertRaisesRegex(execution.IdempotencyConflict, r"without a result \(stopped: AwaitingOwner\)"):
            job_debug.call(fork, "request_clarification", ask, request_id="ask-1", allow_execution=True)
        ops = [entry for entry in read_journal(fork) if entry["kind"] == "op" and entry["caller"] == "owner"]
        self.assertEqual([(entry["id"], entry["tool"], entry["status"]) for entry in ops],
                         [("author-1", "run_agent", "ok"), ("ask-1", "request_clarification", "stopped")])
        self.assertEqual(len(read_journal(fork, strict=True)), len(read_journal(fork)))


class DrivenStatusTests(unittest.TestCase):
    """A controller job whose worker dies inside a call of its batch (see test_job_tools.JobToolTests)."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    drive = tools.JobToolTests.drive
    jobs = tools.JobToolTests.jobs
    follow = staticmethod(tools.JobToolTests.follow)

    def test_a_call_a_dead_worker_left_reaches_the_next_launch_as_interrupted_once(self):
        def ask(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in tools.FREEZE]
            return [("run_agent", {"instructions": "Keep zero."}), ("save_candidate", {"reason": "Its drafts"}),
                    ("compare_behavior", {})]
        real, dead = job_tools._append, []

        def append(job_dir, entry):  # a killed worker writes nothing more
            if dead:
                raise OSError("the worker is gone")
            return real(job_dir, entry)

        def die(*args, **kwargs):
            dead.append(True)
            raise fixture.Crash("killed while the author ran")
        with patch.object(execution, "_run_runner", side_effect=die), \
                patch.object(job_tools, "_append", side_effect=append), self.assertRaises(fixture.Crash):
            self.drive(ask)
        job_dir = self.jobs("checkpoint.json")
        config = json.loads((job_dir / "config.json").read_text())
        last = read_journal(job_dir, strict=True)[-1]
        self.assertEqual((last["kind"], last["op"]["tool"], last["op"]["ref"]), ("start", "run_agent", {"round": 2, "index": 0}))
        contexts = []

        def after(context):
            contexts.append(context)
            return self.follow(context)
        with patch("nanolize.effort_runner.run_agent", side_effect=lambda role, workspace, *rest, **kw: {
                "status": "completed", "usage": {"total_tokens": 1}, "result": {"calls": [
                    {"tool": tool, "arguments_json": json.dumps(params)} for tool, params in
                    after(json.loads((Path(workspace) / "context.json").read_text()))], "reason": "r"}}):
            execution._pipeline(config)
        self.assertEqual(json.loads((job_dir / "public.json").read_text())["status"], "completed_with_gaps")
        # The round after the launch is told what happened to each call of the batch, once each.
        self.assertEqual([(item["tool"], item["status"], item["ref"]["index"]) for item in contexts[0]["last_results"]],
                         [("run_agent", "interrupted", 0), ("save_candidate", "skipped", 1), ("compare_behavior", "skipped", 2)])
        interrupted = contexts[0]["last_results"][0]
        self.assertEqual((interrupted["id"], interrupted["params"], interrupted["result"]),
                         ("op-" + str(last["seq"]), {"instructions": "Keep zero."}, {"reason": INTERRUPTED}))
        state = read_state(config)
        batch = [(op["ref"]["index"], op["tool"], op["status"], op["session"]) for op in state.history
                 if (op.get("ref") or {}).get("round") == 2]
        self.assertEqual(batch, [(0, "run_agent", "interrupted", 1), (1, "save_candidate", "skipped", 2),
                                 (2, "compare_behavior", "skipped", 2)])
        # Whoever reads the journal's op lines (the ledger index, the run page) sees the finished operations, once each.
        lines = [entry for entry in read_journal(job_dir, strict=True) if entry["kind"] == "op"]
        self.assertEqual([op for op in state.history if op["status"] != "interrupted"], lines)
        self.assertEqual(len({operation_id(op) for op in state.history}), len(state.history))
        self.assertEqual(ledger.index(state.history), ledger.index(lines))
        authors = [(op["status"], op.get("candidate")) for op in state.history if op["tool"] == "run_agent"]
        self.assertEqual(authors, [("interrupted", None), ("ok", None)])
        history = invoke(config, "get_operation_history", {"name": "run_agent"})
        finished = next(op for op in lines if op["tool"] == "run_agent")
        self.assertEqual([(item["status"], item["id"]) for item in history["items"]],
                         [("interrupted", interrupted["id"]), ("ok", operation_id(finished))])

    def test_a_fixed_job_journals_only_sessions_and_whole_operations(self):
        controller = self.controller()  # the fixture's default: strategy fixed
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        lines = [json.loads(line) for line in self.private(job, JOURNAL).read_text().splitlines()]
        self.assertEqual([entry["kind"] for entry in lines], ["session"] + ["op"] * len(tools.FIXED_ORDER))
        self.assertEqual({key for entry in lines[1:] for key in entry},
                         {"kind", "seq", "session", "tool", "caller", "params", "started_at", "status", "outcome",
                          "result", "duration_seconds", "candidate", "artifacts", "binding"})  # no id, no start line,
        # no process: as before this protocol (the ledger's fields are an internal detail since phase 5)
        self.assertEqual([operation_id(op) for op in read_state(config).history],
                         ["op-" + str(entry["seq"]) for entry in lines[1:]])


@unittest.skipUnless(os.name == "posix", "the worker is killed with a POSIX signal")
class KilledWorkerTests(unittest.TestCase):
    """A real job worker killed inside a tool, and the worker that resumes its job (see test_controller_worker)."""
    setUp = worker.ControllerWorkerTests.setUp
    git = worker.ControllerWorkerTests.git
    write_runner = worker.ControllerWorkerTests.write_runner
    controller = worker.ControllerWorkerTests.controller
    selection = worker.ControllerWorkerTests.selection
    wait = worker.ControllerWorkerTests.wait
    private = worker.ControllerWorkerTests.private
    await_file = worker.ControllerWorkerTests.await_file
    await_job_exit = worker.ControllerWorkerTests.await_job_exit
    assert_original_unchanged = worker.ControllerWorkerTests.assert_original_unchanged
    start = worker.ControllerWorkerTests.start
    stop = staticmethod(worker.ControllerWorkerTests.stop)

    def test_the_resumed_worker_tells_the_controller_which_call_the_killed_one_left(self):
        # The delivery check marks the job directory with each of its runs and takes long in the second. The first
        # is the mainline's (no round is held before the first comparison, and its steps name no round); the
        # second is the call round 1 chooses, in which the worker is killed. Before that rule the agent chose
        # every step, and the kill came in the job's first run of the check.
        runs = ("from pathlib import Path; import time; job = Path('{job_dir}'); "
                "count = len(list(job.glob('delivery-run-*'))) + 1; "
                "(job / ('delivery-run-' + str(count))).write_text('entered'); "
                "time.sleep(30 if count == 2 else 0)")
        again = [["run_checks", {}]]  # rounds 1 and 2: the delivery checks once more, then the agent follows the advice
        controller, job, agent = self.start([again, again], candidate_checks=[
            {"name": "delivery", "sandbox": "none", "argv": [sys.executable, "-c", runs]}])
        self.await_file(self.private(job, "delivery-run-2"), timeout=60)  # round 1's run_checks has started
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGKILL)
        controller._workers[job["job_id"]].wait(timeout=5)
        job_dir = self.private(job, "")
        start = read_journal(job_dir, strict=True)[-1]
        self.assertEqual((start["kind"], start["op"]["tool"], start["op"]["ref"]),
                         ("start", "run_checks", {"round": 1, "index": 0}))
        self.assertFalse(process_matches(start["process"]))
        left = job_debug.describe(job_dir)["operations"][-1]  # what job-state shows the owner
        self.assertEqual((left["id"], left["tool"], left["status"], left["ref"]),
                         ("op-" + str(start["seq"]), "run_checks", "interrupted", start["op"]["ref"]))
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        self.assertTrue(self.wait(loaded, job)["resume_available"])
        result = self.wait(loaded, loaded.resume(job["job_id"]), timeout=120)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.await_job_exit(loaded, job)  # the journal read below is whole once the worker has exited (worker's finish)
        told = [[(item["tool"], item["status"], item["id"]) for item in context["last_results"]]
                for context in agent.contexts().values()
                if any(item["status"] == "interrupted" for item in context["last_results"])]
        self.assertEqual(told, [[("run_checks", "interrupted", left["id"])]])  # the first round of the new launch
        self.assertEqual(sorted(number for number, context in agent.contexts().items()
                                if any(item["status"] == "interrupted" for item in context["last_results"])), [2])
        checks = [(op["status"], op["session"], op["caller"]) for op in
                  read_state(json.loads((job_dir / "config.json").read_text())).history if op["tool"] == "run_checks"]
        self.assertEqual(checks, [("ok", 1, worker.ADVISED), ("interrupted", 1, worker.CHOSEN), ("ok", 2, worker.CHOSEN)])
        journal = read_journal(job_dir, strict=True)
        self.assertEqual([(entry["status"], entry["session"]) for entry in journal
                          if entry["kind"] == "op" and entry["tool"] == "run_checks"], [("ok", 1), ("ok", 2)])
        self.assertFalse([entry for entry in journal if entry["kind"] == "op" and entry["status"] == "skipped"])
        self.assert_original_unchanged()


if __name__ == "__main__":
    unittest.main()
