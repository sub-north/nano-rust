# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job stages as tools: the journal, strategies, atomic calls on forks and held jobs, and the controller."""
from contextlib import redirect_stdout
import io
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
from nanolize import execution, job_debug, job_runner, job_tools, strategies
from nanolize.job_tools import JobState, read_journal, read_state
from nanolize.strategies import controller as advice
from nanolize.job_tools import decide, freeze
from nanolize.job_tools.freeze import NEXT_ORDER as FREEZE
from nanolize.strategies import advice as advice_module, fixed

FIXED_ORDER = [*freeze.SHARED_ORDER, "run_agent", "save_candidate", "run_checks", "compare_behavior",
               "check_installation", "evaluate_acceptance", "deliver"]
# The freeze the mainline takes for the fixture's job, which has no leaf test policy: without the steps that policy
# turns off (plan S6; before, it took every step of FREEZE).
MAINLINE = [name for name in FREEZE if name not in freeze.SWITCHED]
# The calls of a controller job that follows the advice: the freeze, an author call and the save of its drafts, the
# comparison (the fixture's owner configured no delivery or installation checks), the selection and the delivery.
FOLLOWED = [*MAINLINE, "run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"]
# The same with every freeze step, as an agent that chooses the whole freeze calls them.
FROZEN_BY_AGENT = [*FREEZE, *FOLLOWED[len(MAINLINE):]]
REASON = {"reason": "The agent's choice"}
# controller_policy of a job whose owner answers while it runs: only such a job pauses for a question asked with wait.
ATTENDED = {"owner_attends": True}


def op(tool, outcome="done", status="ok", params=None, **result):
    return {"kind": "op", "tool": tool, "status": status, "outcome": outcome, "result": {"outcome": outcome, **result},
            "params": params or {}}


# A full comparison of a candidate on record. A controller job holds no round before one has returned
# (advice.compared, controller.admission; tests/test_first_comparison.py), so a state that tests a rule of the
# rounds holds this line in its history.
COMPARED = op("compare_behavior", "checks_passed", scope="full")


def state(phase=None, attempt=0, ops=(), progress=None, config=None, decisions=()):
    checkpoint = {"phase": phase, "attempt": attempt, "candidate_tree": {"head": "0" * 40}} if phase else None
    progress = {"phase": "initial", "author_attempts": 0, **(progress or {})}
    # The state head names the candidate the worktree holds: the attempt an edited or verified checkpoint
    # sealed, else the last verified one (ledger.candidate).
    current = attempt if phase in {"edited", "verified"} else progress.get("verified_attempt")
    if current and "run" not in progress:
        progress["run"] = {"candidate": "candidate-" + str(current)}
    return JobState(config or {"job_dir": "/nonexistent", "job_id": "a" * 32}, checkpoint, progress,
                    tuple(ops), tuple(ops), 1, tuple(decisions))


class FixedStrategyTests(unittest.TestCase):
    """Every state has one next step, decided from the checkpoint, progress and this session's journal;
    after a decision the fixed strategy takes the advice (strategies.advice) in plugin's way."""

    def test_freeze_runs_its_tools_in_order(self):
        done = []
        for name in freeze.SHARED_ORDER:
            self.assertEqual(fixed.next_step(state(ops=done)).tool, name)
            done.append(op(name))

    def test_a_candidate_is_verified_then_decided(self):
        done = [op("save_candidate")]
        for name in decide.VERIFY:
            self.assertEqual(fixed.next_step(state("edited", 1, done)).tool, name)
            done.append(op(name))
        self.assertEqual(fixed.next_step(state("edited", 1, done)), adopt())
        # A resumed session starts the verification over; a verified checkpoint it did not decide on is decided again.
        self.assertEqual(fixed.next_step(state("edited", 1, [])).tool, "run_checks")
        self.assertEqual(fixed.next_step(state("verified", 1, [])), adopt())

    def test_the_drafts_of_an_author_call_are_saved_and_put_back_when_refused(self):
        call = {"attempt": 2, "mode": "behavior_repair", "status": "completed", "charge": "after"}
        step = fixed.next_step(state("frozen", 1, [op("run_agent", "completed")], {"author_call": call}))
        self.assertEqual((step.tool, step.params["restore_drafts"]), ("save_candidate", True))

    def test_the_decision_chooses_the_next_tool(self):
        cases = [({"action": "deliver", "reason": "no_executed_failures"},
                  ("deliver", {"reason": "no_executed_failures", "adopt": True})),
                 ({"action": "behavior_repair", "reason": "retrying_failed_checks"},
                  ("run_agent", {"role": "repair", "charge": "after"})),
                 ({"action": "restore_best", "reason": "repair_stalled", "restore": "candidate-2"},
                  ("restore_candidate", {"candidate_id": "candidate-2", "reason": "repair_stalled"}))]
        for advised, expected in cases:
            with patch.object(advice_module, "advise", return_value={"next": advised}):
                step = fixed.next_step(state("verified", 3, [op("evaluate_acceptance", "deliver", params={"adopt": True})]))
            self.assertEqual((step.tool, step.params), expected)
        self.assertEqual(fixed.next_step(state("verified", 1, [op("deliver", "succeeded")])), strategies.DONE)

    def test_rejected_output_is_decided_and_a_final_rejection_resumes_as_decided(self):
        rejected = [op("save_candidate", "rejected", attempt=2, reason="integration_rejected", codes=[])]
        self.assertEqual(fixed.next_step(state("frozen", 1, rejected)), adopt())
        final = {"final_rejection": {"attempt": 2, "reason": "integration_rejected"}, "verified_attempt": 1}
        with patch.object(advice_module, "advise", return_value={"next": {"action": "deliver", "reason": "x"}}):
            self.assertEqual(fixed.next_step(state("frozen", 2, [], final)).tool, "deliver")
        # Without anything to deliver the advice stops the job, as plugin's pipeline does.
        stop = strategies.Stop(execution.RejectedOutputLimit("No attempt left", "integration_rejected"))
        with patch.object(advice_module, "advise", return_value={"next": {"action": "fail", "reason": "x"}}), \
                patch.object(advice_module, "step", return_value=stop):
            self.assertIs(fixed.next_step(state("frozen", 2, [], final)), stop)

    def test_blocked_and_failed_operations_do_not_advance_the_strategy(self):
        ops = [op("save_candidate"), op("run_checks", status="blocked"), op("run_checks", status="error")]
        self.assertEqual(fixed.next_step(state("edited", 1, ops)).tool, "run_checks")


def adopt():
    return strategies.Step("evaluate_acceptance", {"adopt": True}, caller=fixed.CALLER)


class ControllerPolicyTests(unittest.TestCase):
    def test_policy_defaults_bounds_and_runner(self):
        self.assertEqual(strategies.normalize()["name"], "controller")  # new jobs are controller jobs
        settings = advice.normalize_policy(None)
        # Parallel mode is kept with a job only once its owner switches it on (test_parallel_switch).
        defaults = {key: value for key, value in advice.DEFAULTS.items() if key != "parallel"}
        self.assertEqual(({key: settings[key] for key in defaults}, "parallel" in settings), (defaults, False))
        with self.assertRaisesRegex(ValueError, "Unknown controller_policy"):
            advice.normalize_policy({"max_calls": 3})
        with self.assertRaisesRegex(ValueError, "needs controller_policy.runner_argv"):
            advice.normalize_policy({}, ["/usr/bin/python3"])
        for bad in ({"max_rounds": 0}, {"max_failures": 99}, {"total_tokens": 0}, {"run_timeout": -1},
                    {"run_timeout": 10}, {"total_seconds": 5}):  # a round below 30 s could never be asked
            with self.assertRaises(ValueError):
                advice.normalize_policy(bad)
        self.assertEqual(advice.normalize_policy({"total_seconds": 60, "total_tokens": 5})["total_seconds"], 60.0)
        with self.assertRaisesRegex(ValueError, "controller_policy applies only"):
            strategies.normalize("fixed", {"max_rounds": 1})

    def test_each_call_is_decoded_and_checked_against_its_tool(self):
        calls, dropped, errors = advice.parse([{"tool": "run_agent", "arguments_json": '{"instructions": "Keep zero."}'},
                                               {"tool": "get_knowledge", "arguments_json": ""}])
        self.assertEqual((calls, dropped, errors), ([{"tool": "run_agent", "params": {"instructions": "Keep zero."}},
                                                     {"tool": "get_knowledge", "params": {}}], [], []))
        for call, problem in (({"tool": "nope", "arguments_json": "{}"}, "unknown tool"),
                              ({"tool": "deliver", "arguments_json": "{"}, "deliver"),
                              ({"tool": "deliver", "arguments_json": "[]"}, "JSON object"),
                              ({"tool": "run_agent", "arguments_json": '{"mode": "x"}'}, "run_agent")):
            # The calls before the invalid one still run; it and the calls after it are dropped with a reason.
            calls, dropped, errors = advice.parse([{"tool": "get_knowledge", "arguments_json": "{}"}, call,
                                                   {"tool": "run_checks", "arguments_json": "{}"}])
            self.assertEqual(calls, [{"tool": "get_knowledge", "params": {}}])
            self.assertEqual([(item["tool"], item["status"]) for item in dropped],
                             [(call["tool"], "invalid"), ("run_checks", "skipped")])
            self.assertEqual((len(errors), dropped[0]["reason"]), (1, errors[0]))
            self.assertIn(problem, errors[0])
        schema = advice.answer_schema()  # for no job in particular: the tools every job has that a controller sees (plan S8)
        self.assertEqual(set(schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"]),
                         {spec.name for spec in advice.visible_tools()})
        self.assertEqual({spec.name for spec in advice.visible_tools()},
                         {spec.name for spec in job_tools.tools() if job_tools.offered(spec, None)} - set(advice.HIDDEN_TOOLS))
        # Each error names the parameter at fault, so the next round can correct it.
        calls, _, errors = advice.parse([{"tool": "run_agent", "arguments_json": '{"role": "later"}'},
                                         {"tool": "create_implementation_workspace", "arguments_json": "{}"}])
        self.assertEqual((calls, errors), ([], [
            "call 1 (run_agent): parameter role: Result is outside the permitted values",
            "call 2 (create_implementation_workspace): missing parameter reason"]))
        # A value that is too long says by how much: one job lost a batch's save and comparison to author
        # instructions over a limit the refusal did not name.
        long = json.dumps({"role": "reviewer", "instructions": "x" * 4001})
        _, _, errors = advice.parse([{"tool": "run_agent", "arguments_json": long}])
        self.assertEqual(errors, ["call 1 (run_agent): parameter instructions: Result string length is outside the "
                                  "permitted range (4001 characters; at most 4000)"])

    def test_an_answer_no_writer_can_save_is_invalid_not_a_crash(self):
        huge = '{"limit": ' + "9" * 400 + "}"  # larger than any float
        half = '{"question": "caf\\ud83d"}'     # half an emoji, as a length limit can cut one
        calls, dropped, errors = advice.parse([{"tool": "record_unknown", "arguments_json": half},
                                               {"tool": "get_knowledge", "arguments_json": huge}])
        self.assertEqual((calls, [item["status"] for item in dropped]), ([], ["invalid", "invalid"]))
        self.assertIn("not valid Unicode", errors[0])
        # A huge integer is an integer, here out of its parameter's range (a controller's integers are all bounded
        # since plan S8 hid get_operation_history), not a crash.
        self.assertIn("call 2 (get_knowledge): parameter limit", errors[1])
        from nanolize.effort_runner import _validate
        _validate(10 ** 400, {"type": "number"})
        with self.assertRaises(ValueError):
            _validate(10 ** 400, {"type": "integer", "maximum": 5})
        self.assertEqual(advice._text("stop\ud83d here"), "stop here")
        # One line for every line splitter, and still the same JSON.
        line = advice._line({"text": "a\u2028b\u2029c\x85d"})
        self.assertEqual((line.splitlines(), json.loads(line)), ([line], {"text": "a\u2028b\u2029c\x85d"}))

    def test_unusable_rounds_count_in_this_launch_and_a_refused_first_call_is_unusable(self):
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32,
                  "strategy": advice.normalize_policy({"runner_argv": ["agent"]})}

        def admitted(rounds, ops, session=1):
            decisions = [{"kind": "decision", "session": 1, "outcome": outcome,
                          "result": {"round": number, "outcome": outcome, "duration_seconds": 1, "tokens": 1}}
                         for number, outcome in enumerate(rounds, 1)]
            # The job compared a candidate before these rounds (COMPARED): only then is any round held.
            job = JobState(config, {"phase": "frozen", "attempt": 0}, {"phase": "initial", "author_attempts": 0},
                           (), (COMPARED, *ops), session, tuple(decisions))
            with patch.object(advice, "_seconds_left", return_value=3600):
                return advice.admission(job)[0]
        refused = {**op("run_checks", "blocked", status="blocked"), "ref": {"round": 3, "index": 0}}
        ran = {**op("run_checks"), "ref": {"round": 3, "index": 0}}
        self.assertEqual(admitted(["invalid", "unavailable", "applied"], [refused]), "disabled")
        self.assertIsNone(admitted(["invalid", "unavailable", "applied"], [ran]))
        # A round that only asks, notes or reads history moves nothing; parallel authors do.
        looked = {**op("get_run_state", "ok"), "ref": {"round": 3, "index": 0}}
        authored = {**op("run_workspace_agents"), "ref": {"round": 3, "index": 0}}
        self.assertEqual(admitted(["invalid", "unavailable", "applied"], [looked]), "disabled")
        self.assertIsNone(admitted(["invalid", "unavailable", "applied"], [authored]))
        self.assertIsNone(admitted(["invalid", "unavailable", "invalid"], [], session=2))  # a resume asks again

    def test_only_a_failure_record_written_during_a_launch_says_it_ended_on_a_hold(self):
        import os
        import tempfile
        from datetime import datetime, timezone
        from nanolize.job_tools import _append
        with tempfile.TemporaryDirectory() as directory:
            job = state(config={"job_dir": directory, "job_id": "a" * 32})
            for session, started in ((1, 1000), (2, 2000)):
                _append(directory, {"kind": "session", "session": session,
                                    "time": datetime.fromtimestamp(started, timezone.utc).isoformat()})
            record = Path(directory, "failure.json")
            self.assertFalse(advice._left_on_hold(job, 1))  # a worker that was killed leaves no record
            for error, written, held in (("JobHeld", 1500, True), ("JobHeld", 999, False),  # an earlier launch's
                                         ("JobHeld", 2000, False),  # the next launch's: it held before its first step
                                         ("JobCancelled", 1500, False)):  # a signal can cut a call off
                execution._save(record, {"type": error, "message": "stopped"})
                os.utime(record, (written, written))
                self.assertEqual(advice._left_on_hold(job, 1), held, (error, written))
            self.assertFalse(advice._left_on_hold(job, 2))  # the latest launch has no end yet

    def test_a_delivered_job_is_never_asked_and_the_context_lists_earlier_rounds(self):
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32,
                  "strategy": advice.normalize_policy({"runner_argv": ["agent"]})}
        run = {"candidate": "candidate-1", "selected": {"id": "candidate-1", "reason": "r"}, "delivered": True}
        delivered = state("verified", 1, [op("deliver", "succeeded")], {"run": run}, config=config)
        with patch.object(advice, "consult", side_effect=AssertionError("asked")):
            self.assertEqual(advice.next_step(delivered), strategies.DONE)
        self.assertEqual(advice.peek(delivered), strategies.DONE)
        self.assertEqual(advice._previous(state(decisions=[{"kind": "decision", "result": {
            "round": 1, "outcome": "invalid", "errors": ["call 1 (x): unknown tool"], "calls": []}}])),
            [{"round": 1, "outcome": "invalid", "errors": ["call 1 (x): unknown tool"], "reason": None, "tools": [],
              "dropped": []}])

    def decided(self, *outcomes, policy=None, ops=(COMPARED,)):
        """admission's verdict on a job whose rounds had ``outcomes`` (outcome, tokens) and whose journal holds
        ``ops``: by default one full comparison, without which no round is held at all."""
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32,
                  "strategy": advice.normalize_policy({"runner_argv": ["agent"], **(policy or {})})}
        decisions = [{"kind": "decision", "session": 1, "outcome": outcome,
                      "result": {"round": number, "outcome": outcome, "duration_seconds": 1, "tokens": tokens}}
                     for number, (outcome, tokens) in enumerate(outcomes, 1)]
        with patch.object(advice, "_seconds_left", return_value=3600):
            return advice.admission(state("frozen", ops=ops, config=config, decisions=decisions))[0]

    def test_admission_bounds_rounds_failures_and_tokens(self):
        self.assertIsNone(self.decided())
        # Before a full comparison has returned no round is held, whatever the bounds leave: nothing on record, a
        # comparison of some checks only (a screen), one that was blocked.
        for ops in ((), (op("compare_behavior", "checks_passed", scope="targeted"),),
                    (op("compare_behavior", "blocked", status="blocked", scope="full"),)):
            self.assertEqual(self.decided(ops=ops), "before_first_comparison", ops)
        self.assertEqual(self.decided(("applied", 1), ("applied", 1), policy={"max_rounds": 2}, ops=()),
                         "before_first_comparison")
        self.assertIn("before_first_comparison", advice.MAINLINE)
        self.assertIsNone(self.decided(("applied", 10), ("invalid", 10), ("unavailable", None)))
        self.assertEqual(self.decided(("invalid", 1), ("unavailable", None), ("invalid", 1)), "disabled")
        self.assertIsNone(self.decided(("invalid", 1), ("invalid", 1), ("applied", 1), ("invalid", 1)))
        self.assertEqual(self.decided(("applied", 1), ("applied", 1), policy={"max_rounds": 2}), "budget_exhausted")
        # Without a token budget unknown usage is fine; with one it cannot be enforced.
        self.assertEqual(self.decided(("applied", None), policy={"total_tokens": 100}), "usage_unknown")
        self.assertEqual(self.decided(("applied", 60), ("applied", 50), policy={"total_tokens": 100}), "budget_exhausted")

    def test_a_batch_runs_in_order_until_a_call_is_blocked(self):
        batch = {"round": 4, "calls": [{"tool": "run_checks", "params": {}}, {"tool": "compare_behavior", "params": {}},
                                       {"tool": "check_installation", "params": {}}]}
        decision = {"kind": "decision", "session": 1, "outcome": "applied", "result": batch}
        ran = lambda tool, index, status="ok": {**op(tool, status=status), "ref": {"round": 4, "index": index}}  # noqa: E731
        pending = advice._pending(state("edited", 1, [ran("run_checks", 0)], decisions=[decision]))
        self.assertEqual((pending.tool, pending.ref, pending.caller), ("compare_behavior", {"round": 4, "index": 1},
                                                                       advice.CALLER))
        self.assertIsNone(advice._pending(state("edited", 1, [ran("run_checks", 0), ran("compare_behavior", 1, "blocked")],
                                                decisions=[decision])))
        self.assertIsNone(advice._pending(state("edited", 1, [ran(name, index) for index, name in
                                                              enumerate(["run_checks", "compare_behavior",
                                                                         "check_installation"])], decisions=[decision])))
        self.assertIsNone(advice._pending(state("edited", 1, [], decisions=[{**decision, "session": 0}])))  # resumed: ask again

    def test_a_batch_ends_where_a_save_made_no_candidate(self):
        # The calls after a save were chosen for the candidate it makes. When its output is rejected there
        # is none: a comparison would run on the code from before and read as the new candidate's.
        calls = [{"tool": name, "params": {}} for name in ("save_candidate", "compare_behavior", "check_installation")]
        decision = {"kind": "decision", "session": 1, "outcome": "applied", "result": {"round": 2, "calls": calls}}
        ran = lambda tool, index, outcome="done": {**op(tool, outcome), "ref": {"round": 2, "index": index}}  # noqa: E731
        saved = state("edited", 1, [ran("save_candidate", 0)], decisions=[decision])
        self.assertEqual(advice._pending(saved).tool, "compare_behavior")
        for name in advice.SAVES:
            batch = {"round": 2, "calls": [{"tool": name, "params": {}}, *calls[1:]]}
            refused = state("frozen", 0, [ran(name, 0, "rejected")], decisions=[{**decision, "result": batch}])
            self.assertIsNone(advice._pending(refused), name)
        # So does an author call whose output was rejected: the drafts are back as they were, and the
        # save after it would archive the code from before as one more candidate, to be compared again.
        author = {"round": 2, "calls": [{"tool": "run_agent", "params": {}}, *calls]}
        self.assertIsNone(advice._pending(state("frozen", 0, [ran("run_agent", 0, "rejected")],
                                                decisions=[{**decision, "result": author}])))
        self.assertEqual(advice._pending(state("frozen", 0, [ran("run_agent", 0, "completed")],
                                               decisions=[{**decision, "result": author}])).tool, "save_candidate")

class IntegrityTests(unittest.TestCase):
    """Whatever a caller chose, the fixed pipeline's next step can run (the controller's fallback)."""

    def setUp(self):
        job_tools._load()



class LedgerTests(unittest.TestCase):
    """The run ledger's own rules: immutable numbered artifacts, a journal that is their index."""

    def setUp(self):
        import tempfile
        directory = tempfile.TemporaryDirectory(prefix="nanolize-ledger-")
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)

    def test_artifacts_are_numbered_in_order_and_changed_bytes_are_refused(self):
        from nanolize.job_tools import _append, ledger
        first = ledger.put(self.job, "checks", {"all_passed": False})
        second = ledger.put(self.job, "verification", {"status": "regressed"})
        self.assertEqual([first["id"], second["id"]], ["checks-1", "verification-2"])  # ids sort by time
        _append(self.job, {**op("run_checks"), "started_at": "t", "candidate": "candidate-1",
                           "artifacts": [first], "binding": {"candidate": "candidate-1"}})
        history = read_journal(self.job)
        self.assertEqual(ledger.index(history), [{**first, "seq": 1, "time": "t", "tool": "run_checks",
                                                   "candidate": "candidate-1", "binding": {"candidate": "candidate-1"}}])
        self.assertEqual(ledger.get(self.job, history, "checks-1"), {"all_passed": False})
        with self.assertRaises(KeyError):
            ledger.get(self.job, history, "verification-2")  # saved, but no operation names it
        (self.job / "artifacts" / "checks-1.json").write_text('{"all_passed": true}')
        with self.assertRaisesRegex(execution.CheckpointInvalid, "artifact changed: checks-1"):
            ledger.get(self.job, history, "checks-1")

    def test_a_large_result_is_stored_and_the_journal_keeps_its_summary(self):
        from nanolize.job_tools import ledger
        small = {"outcome": "passed", "checks": 2}
        self.assertEqual(ledger.journaled(self.job, small), (small, []))
        page = {"outcome": "page", "total": 900, "next_offset": 50, "items": [{"text": "x" * 500}] * 50}
        saved, stored = ledger.journaled(self.job, page)
        self.assertEqual(saved, {"outcome": "page", "total": 900, "next_offset": 50, "stored": "result-1"})
        self.assertEqual(json.loads((self.job / "artifacts" / "result-1.json").read_text()), page)
        self.assertEqual([item["kind"] for item in stored], ["result"])

    def test_a_cut_off_last_line_is_dropped_and_other_damage_is_changed_evidence(self):
        from nanolize.job_tools import JOURNAL, _append
        _append(self.job, op("run_checks"))
        journal = self.job / JOURNAL
        with journal.open("a") as stream:
            stream.write('{"kind": "op", "tool": "compare_beh')  # a crash while writing this line
        self.assertEqual(len(read_journal(self.job, strict=True)), 1)
        _append(self.job, op("compare_behavior"))  # must not join the cut-off line
        self.assertEqual([entry["tool"] for entry in read_journal(self.job, strict=True)], ["run_checks", "compare_behavior"])
        self.assertEqual([entry["seq"] for entry in read_journal(self.job)], [1, 2])
        lines = journal.read_text().splitlines()
        intact = journal.read_bytes()
        _append(self.job, op("check_installation"))
        whole = journal.read_bytes().splitlines(keepends=True)
        for damage, readable in ((b"".join([whole[0][:-9] + b"\n", *whole[1:]]), 2),   # a damaged line
                                 (b"".join([whole[0], whole[2]]), 2),                    # a removed line
                                 (b"".join([whole[0], whole[1], whole[1], whole[2]]), 4),  # a repeated line
                                 (b"".join([whole[0], b"\xff\xfe not text\n", whole[1], whole[2]]), 3)):  # not UTF-8
            journal.write_bytes(damage)
            self.assertEqual(len(read_journal(self.job)), readable)  # a fixed job reads what it can, as before
            with self.assertRaisesRegex(execution.CheckpointInvalid, "journal changed"):
                read_journal(self.job, strict=True)
        journal.write_bytes(intact)
        self.assertEqual(len(read_journal(self.job, strict=True)), 2)
        journal.write_bytes(b"".join([whole[0][:-9] + b"\n", *whole[1:]]))  # a damaged line, which a fixed job skips
        _append(self.job, op("evaluate_acceptance"))
        self.assertEqual([entry["seq"] for entry in read_journal(self.job)], [2, 3, 4])  # never one seq twice

    def test_the_catalog_hands_out_copies_of_the_parameter_schemas(self):
        listed = {item["name"]: item for item in job_tools.catalog()}["run_agent"]
        listed["params"]["properties"].clear()
        self.assertIn("instructions", {item["name"]: item for item in job_tools.catalog()}["run_agent"]["params"]["properties"])


class RunPageTests(unittest.TestCase):
    def test_the_run_page_reads_controller_rounds_from_the_journal(self):
        import tempfile
        from nanolize import run_dashboard
        from nanolize.job_tools import _append
        self.assertNotIn("controller", run_dashboard.PHASE_STAGE)  # each round keeps the job's current stage
        self.assertNotIn("awaiting_owner", run_dashboard.PHASE_STAGE)
        self.assertEqual(run_dashboard.PHASE_STAGE["workspace_agents"], "rewrite")
        with tempfile.TemporaryDirectory() as directory:
            _append(directory, {"kind": "decision", "outcome": "applied", "result": {
                "round": 1, "outcome": "applied", "calls": [{"tool": "prepare_environment", "params": {}},
                                                            {"tool": "design_leaf_tests", "params": {}}],
                "tokens": 10, "duration_seconds": 2.5, "reason": "x" * 400}})
            _append(directory, {"kind": "decision", "outcome": "budget_exhausted", "result": {
                "round": 2, "outcome": "budget_exhausted", "calls": []}})
            for index, tool in enumerate(["prepare_environment", "design_leaf_tests"]):  # the calls that ran
                _append(directory, {**op(tool), "caller": advice.CALLER, "ref": {"round": 1, "index": index}})
            _append(directory, {**op("capture_baseline"), "caller": fixed.CALLER})
            progress = run_dashboard._job_progress(directory, {"strategy": {"name": "controller", "max_rounds": 100}})
            self.assertEqual(progress["strategy"], {
                "name": "controller", "max_rounds": 100, "rounds": 1, "applied": 1, "calls": 2, "fixed_steps": 1,
                "tokens": 10, "cached_input_tokens": 0, "seconds": 2.5, "decisions": [
                    {"round": 1, "outcome": "applied", "tools": ["prepare_environment", "design_leaf_tests"]},
                    {"round": 2, "outcome": "budget_exhausted", "tools": []}]})
            self.assertEqual(run_dashboard._job_progress(directory, {})["strategy"], {"name": "fixed"})



def binding(candidate):
    """A controller job's binding of evidence to ``candidate``, numbered: its commit and its content."""
    return {"candidate": "candidate-%d" % candidate, "commit": "%040d" % candidate, "content_sha256": "%064d" % candidate}


def bound_binding(state):
    """The binding of a memory test's job state (ledger.binding's stand-in): binding(N) of its current candidate N."""
    from nanolize.job_tools import ledger
    current = ledger.candidate(state)
    return binding(int(current.rsplit("-", 1)[1])) if current else {"candidate": None, "commit": None,
                                                                     "content_sha256": None}


class MemoryTests(unittest.TestCase):
    """The cross-round memory replays the run ledger (real artifacts, real classification of owner
    delivery checks) into issues that persist across candidates."""

    CHECKS = [{"name": "a", "capabilities": ["core"]}, {"name": "b", "capabilities": ["core"]},
              {"name": "c", "capabilities": ["extra"]}]

    def setUp(self):
        import tempfile
        directory = tempfile.TemporaryDirectory(prefix="nanolize-memory-")
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        (self.job / "plan.json").write_text(json.dumps({"manifest": {"checks": []}, "selection": {"kept": ["core", "extra"]}}))
        (self.job / "authoring").mkdir()
        (self.job / "authoring" / "core.py").write_text("draft\n")
        self.config = {"job_dir": str(self.job), "job_id": "a" * 32, "candidate_checks": self.CHECKS,
                       "installation_checks": [], "strategy": {"name": "controller"}}
        # This bare job binds candidate N's evidence to binding(N) (observe, compare), and its state binds its
        # current candidate the same way: an issue's status compares the two (controller_memory._of_current_code, as
        # acceptance does), and the checks here have no argv for a real binding's check environment.
        bound = patch("nanolize.job_tools.ledger.binding", side_effect=bound_binding)
        bound.start()
        self.addCleanup(bound.stop)

    def observe(self, candidate, **results):
        """One run of the owner's delivery checks on ``candidate``: name=True/False per observed check
        (None: the check ran but gave no verdict, such as a timeout)."""
        from nanolize.job_tools import _append, ledger
        record = {"all_passed": all(results.values()), "results": [
            {"name": name, "status": "timed_out", "exit_code": None} if passed is None else
            {"name": name, "status": "passed" if passed else "failed", "exit_code": 0 if passed else 1}
            for name, passed in results.items()]}
        _append(self.job, {**op("run_checks"), "started_at": "t", "candidate": "candidate-%d" % candidate,
                           "artifacts": [ledger.put(self.job, "checks", record)],
                           "binding": binding(candidate)})

    def author(self, attempt, mode="behavior_repair", status="integrated"):
        from nanolize.job_tools import _append, ledger
        receipt = {"attempt": attempt, "mode": mode, "source": "author", "status": status, "exit_code": 0,
                   "changes": {"counts": {"added": 0, "removed": 0, "modified": 1}}, "generated_sha256": "0" * 64}
        _append(self.job, {**op("run_author"), "started_at": "t", "artifacts": [ledger.put(self.job, "agent", receipt)]})

    def compare(self, candidate, current, status="regressed", issues=()):
        """One full comparison report on ``candidate``, for a manifest of one check that passed on the
        original in 20 of its 30 seconds: ``current`` is the candidate's result."""
        from nanolize.job_tools import _append, ledger
        plan = json.loads((self.job / "plan.json").read_text())
        plan["manifest"]["checks"] = [{"name": "v", "capabilities": ["core"]}]
        (self.job / "plan.json").write_text(json.dumps(plan))
        check = {"name": "v", "compare": "exit", "scope": "retained", "capabilities": ["core"], "status": status,
                 "baseline": {"status": "passed", "exit_code": 0, "duration_seconds": 20}, "current": current}
        report = {"status": "unverified" if issues else status, "verification_scope": "full", "checks": [check],
                  "issues": [{"code": code, "message": code, "paths": []} for code in issues]}
        _append(self.job, {**op("compare_behavior"), "started_at": "t", "candidate": "candidate-%d" % candidate,
                           "artifacts": [ledger.put(self.job, "verification", report)],
                           "binding": binding(candidate)})

    def views(self, current, phase="verified", drafts_match=True, **selection):
        from nanolize import controller_memory, rewrite
        sealed = rewrite.authoring_snapshot(self.job / "authoring")
        if not drafts_match:
            (self.job / "authoring" / "core.py").write_text("changed\n")
        job = state(phase, current, config=self.config)
        history = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")
        job = JobState(self.config, {**job.checkpoint, "authoring_files": sealed}, job.progress, history, history, 1)
        return controller_memory.feedback(self.config, job, **selection)

    def test_issue_statuses_follow_the_current_candidate_and_drafts(self):
        self.observe(1, a=False, b=False)
        self.observe(2, a=False, b=True)
        self.observe(3, a=False)  # delivery checks stop at the first failure: b was not observed again
        views = self.views(3)
        issues = {item["current_obligation_id"]: item for item in views["handoff"]["issues"]}
        a, b = issues["candidate-check-1"], issues["candidate-check-2"]
        self.assertEqual((a["status"], a["failure_count"], a["reopened_count"]), ("unresolved", 3, 0))
        self.assertEqual((a["first_seen"]["candidate"], a["observed_candidates"]),
                         ("candidate-1", ["candidate-1", "candidate-2", "candidate-3"]))
        # b passed on candidate 2, not on the current one: it needs a fresh observation.
        self.assertEqual((b["status"], b["last_resolution"]["candidate"]), ("awaiting_retest", "candidate-2"))
        self.assertEqual(views["handoff"]["issue_counts"], {"unresolved": 1, "awaiting_retest": 1})
        self.assertTrue(views["handoff"]["current"]["draft_matches_candidate"])
        self.assertNotIn("observations", a)  # the summary; the complete list keeps every observation
        complete = {item["id"]: item for item in views["issues"]}
        self.assertEqual([item["status"] for item in complete[a["id"]]["observations"]], ["failed"] * 3)
        self.assertTrue(a["id"].startswith("checks-") and a["first_seen"]["artifact"] == "checks-1")
        self.assertNotIn("argv", json.dumps(views))
        # Changed drafts make every observation of this candidate old.
        changed = self.views(3, drafts_match=False)["handoff"]
        self.assertEqual(changed["issue_counts"], {"awaiting_retest": 2})
        self.assertEqual(changed["changes_since_candidate"]["counts"], {"added": 0, "removed": 0, "modified": 1})

    def test_a_pass_on_the_current_candidate_resolves_and_a_later_failure_reopens(self):
        self.observe(1, a=False)
        self.author(2)
        self.observe(2, a=True)
        resolved = self.views(2)
        self.assertEqual(resolved["handoff"]["issues"][0]["status"], "verified_resolved")
        self.assertEqual(resolved["repair_history"]["reopened_issue_ids"], [])
        self.author(3)
        self.observe(3, a=False)
        views = self.views(3)
        issue = views["handoff"]["issues"][0]
        self.assertEqual((issue["status"], issue["failure_count"], issue["reopened_count"]), ("unresolved", 2, 1))
        self.assertEqual(issue["last_resolution"]["candidate"], "candidate-2")  # a reminder, never a current pass
        self.assertEqual(views["repair_history"], {
            "omitted_issues": 0, "repeated_failure_issue_ids": [issue["id"]], "reopened_issue_ids": [issue["id"]],
            "history_tool": "get_feedback_history", "filters": ["capabilities", "issue_ids"]})
        # The author's context: every observation, the repair to preserve and the calls made in between.
        context = views["repair_context"]
        self.assertEqual((context["selection"], context["target_issue_ids"]), ("outstanding_observations", [issue["id"]]))
        self.assertEqual([item["status"] for item in context["issues"][0]["observations"]], ["failed", "passed", "failed"])
        self.assertEqual(context["preserve_repair_issue_ids"], [issue["id"]])
        self.assertEqual(context["retest_obligation_ids"], ["candidate-check-1"])
        self.assertEqual([item["attempt"] for item in context["intervening_attempts"]], [2, 3])
        self.assertFalse(context["attempts_establish_causation"])

    def test_the_latest_observation_is_the_latest_in_the_journal_and_only_a_pass_resolves(self):
        for _ in range(8):  # artifact ids reach two digits: "checks-10" sorts before "checks-9" as text
            self.observe(1, a=False)
        self.observe(1, a=False, b=False)  # checks-9
        self.observe(1, a=True, b=None)    # checks-10: a passes; b ran without a verdict
        issues = {item["current_obligation_id"]: item for item in self.views(1)["issues"]}
        a, b = issues["candidate-check-1"], issues["candidate-check-2"]
        # Nine failing runs on one candidate (a resumed job verifies it again) are one failure, not nine.
        self.assertEqual((a["status"], a["last_observation"]["artifact"], a["failure_count"], len(a["observations"])),
                         ("verified_resolved", "checks-10", 1, 10))
        self.assertEqual(a["observations"][0]["detail"], {"failure_kind": "check_failed", "exit_code": 1})
        # An observation without a verdict resolves nothing and is not a failure either.
        self.assertEqual((b["status"], b["last_observation"]["status"], b["failure_count"], "last_resolution" in b),
                         ("awaiting_retest", "unverified", 1, False))

    def test_verifying_one_candidate_again_is_not_a_repeated_failure(self):
        self.observe(1, a=False)
        self.observe(1, a=False)  # the worker was stopped and the resumed session verified the candidate again
        views = self.views(1)
        self.assertEqual((views["issues"][0]["failure_count"], views["repair_history"]["repeated_failure_issue_ids"]), (1, []))
        self.observe(2, a=False)
        views = self.views(2)
        self.assertEqual(views["repair_history"]["repeated_failure_issue_ids"], [views["issues"][0]["id"]])

    def test_a_comparison_without_a_verdict_on_the_current_candidate_resolves_nothing(self):
        passed = {"status": "passed", "exit_code": 0}
        self.compare(1, {"status": "failed", "exit_code": 1})
        # No verdict: a timeout (the original took more than half the limit), and every check of a
        # report whose original tests changed.
        for current, issues in (({"status": "timed_out", "exit_code": None}, ()), (passed, ["original_tests_changed"])):
            self.compare(2, current, "unverified", issues)
            issue, = self.views(2)["issues"]
            self.assertEqual((issue["status"], issue["last_observation"]["status"], "last_resolution" in issue),
                             ("awaiting_retest", "unverified", False))
        self.compare(2, passed, "passed")
        self.assertEqual(self.views(2)["issues"][0]["status"], "verified_resolved")

    def test_a_check_without_capabilities_concerns_every_selected_one_and_ids_add_to_capabilities(self):
        self.config["candidate_checks"] = [{"name": "a"}, {"name": "b", "capabilities": ["extra"]}]
        self.observe(1, a=False, b=False)
        views = self.views(1)
        ids = {item["current_obligation_id"]: item["id"] for item in views["issues"]}
        everything = next(item for item in views["issues"] if item["id"] == ids["candidate-check-1"])
        self.assertEqual(everything["capabilities"], ["core", "extra"])
        self.assertEqual(self.views(1, capabilities=["core"])["repair_context"]["target_issue_ids"], [ids["candidate-check-1"]])
        # Naming an issue adds it to the capabilities' issues; it is never silently dropped.
        both = self.views(1, capabilities=["core"], issue_ids=[ids["candidate-check-2"]])["repair_context"]
        self.assertEqual(set(both["target_issue_ids"]), set(ids.values()))

    def test_the_repair_context_follows_the_selection_and_keeps_related_repairs(self):
        self.observe(1, a=False, b=False, c=False)
        self.observe(2, a=False, b=True, c=False)
        views = self.views(2)
        ids = {item["current_obligation_id"]: item["id"] for item in views["issues"]}
        # Without a selection: the issues whose last observation did not pass, plus related ones.
        self.assertEqual(set(views["repair_context"]["target_issue_ids"]), {ids["candidate-check-1"], ids["candidate-check-3"]})
        chosen = self.views(2, issue_ids=[ids["candidate-check-1"]])["repair_context"]
        self.assertEqual((chosen["selection"], chosen["target_issue_ids"], chosen["capabilities"]),
                         ("explicit", [ids["candidate-check-1"]], ["core"]))
        # b shares the capability and passed: it is listed so that the repair keeps it; c is unrelated.
        self.assertEqual([item["id"] for item in chosen["issues"]], [ids["candidate-check-1"], ids["candidate-check-2"]])
        self.assertEqual((chosen["preserve_repair_issue_ids"], chosen["other_issue_count"]), ([ids["candidate-check-2"]], 1))
        by_capability = self.views(2, capabilities=["extra"])["repair_context"]
        self.assertEqual(by_capability["target_issue_ids"], [ids["candidate-check-3"]])
        self.assertNotIn("stdout", json.dumps(chosen))
        for wrong in ({"issue_ids": ["candidate-check-1"]}, {"issue_ids": []}, {"capabilities": ["unselected"]},
                      {"issue_ids": [ids["candidate-check-1"]] * 2}):
            with self.assertRaisesRegex(ValueError, "must be a nonempty list of distinct"):
                self.views(2, **wrong)

    def test_the_summary_is_bounded_but_the_authors_context_is_not(self):
        from nanolize import controller_memory
        self.config["candidate_checks"] = [{"name": "check%03d" % n, "capabilities": ["core"]} for n in range(90)]
        from nanolize.job_tools import _append, ledger
        for n in range(90):  # each run observes one failing check
            record = {"all_passed": False, "results": [{"name": "check%03d" % n, "status": "failed", "exit_code": 1}]}
            _append(self.job, {**op("run_checks"), "started_at": "t", "candidate": "candidate-1",
                               "artifacts": [ledger.put(self.job, "checks", record)], "binding": {}})
        views = self.views(1)
        handoff = views["handoff"]
        self.assertEqual((len(handoff["issues"]), handoff["total_issues"], handoff["omitted_issues"]),
                         (controller_memory.ISSUE_LIMIT, 90, 10))
        self.assertEqual(views["repair_history"]["omitted_issues"], 10)
        self.assertEqual((len(views["issues"]), len(views["repair_context"]["issues"])), (90, 90))

    def test_a_frozen_checkpoint_keeps_the_verified_drafts_and_unreadable_drafts_are_unknown(self):
        from nanolize import controller_memory, rewrite
        self.observe(2, a=False)
        sealed = rewrite.authoring_snapshot(self.job / "authoring")
        (self.job / "checkpoints").mkdir()
        (self.job / "checkpoints" / "2-verified.json").write_text(json.dumps({"authoring_files": sealed}))
        history = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")
        # After rejected output the checkpoint is frozen: it seals no drafts, the verified candidate's count.
        frozen = JobState(self.config, {"phase": "frozen", "attempt": 3, "candidate_tree": {"head": "0" * 40},
                                        "authoring_files": {}}, {"phase": "behavior_repair", "verified_attempt": 2,
                                                                 "run": {"candidate": "candidate-2"}},
                          history, history, 1)
        result = controller_memory.handoff(self.config, frozen)
        self.assertEqual((result["current"]["candidate"], result["current"]["draft_matches_candidate"],
                          result["issues"][0]["status"]), ("candidate-2", True, "unresolved"))
        self.assertEqual(result["changes_since_candidate"]["counts"], {"added": 0, "removed": 0, "modified": 0})
        # Unreadable drafts are unknown, never an error that stops every round.
        with patch("nanolize.rewrite.authoring_snapshot", side_effect=ValueError("a symbolic link")):
            unreadable = controller_memory.handoff(self.config, frozen)
        self.assertEqual((unreadable["current"]["draft_matches_candidate"], unreadable["changes_since_candidate"],
                          unreadable["issues"][0]["status"]), (False, None, "awaiting_retest"))

    def test_an_interrupted_author_call_is_incomplete_and_borrows_no_earlier_result(self):
        from nanolize import controller_memory
        self.author(1, mode="initial")
        self.observe(1, a=False)
        self.assertEqual(self.views(1)["handoff"]["previous_attempt"], {
            "attempt": 1, "mode": "initial", "exit_code": 0, "author_called": True, "status": "integrated"})
        history = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")

        def previous(call):
            """The handoff once the sealed progress names the next call, of which no receipt exists."""
            job = JobState(self.config, {"phase": "frozen", "attempt": 1, "candidate_tree": {"head": "0" * 40},
                                         "authoring_files": {}},
                           {"phase": "behavior_repair", "author_call": call, "run": {"candidate": "candidate-1"}},
                           history, history, 1)
            return controller_memory.handoff(self.config, job)["previous_attempt"]
        # Sealed as running before its author started, then the worker was killed.
        self.assertEqual(previous({"attempt": 2, "mode": "behavior_repair", "status": "running"}), {
            "attempt": 2, "mode": "behavior_repair", "exit_code": None, "author_called": True, "status": "incomplete"})
        # Sealed once it ended, then stopped before its receipt was saved: that call, not the one before it.
        self.assertEqual(previous({"attempt": 2, "mode": "behavior_repair", "status": "failed", "exit_code": 7}), {
            "attempt": 2, "mode": "behavior_repair", "exit_code": 7, "author_called": True, "status": "failed"})

    def test_changed_evidence_is_an_integrity_error_not_a_resolved_issue(self):
        self.observe(1, a=False)
        (self.job / "artifacts" / "checks-1.json").write_text(json.dumps({"all_passed": True, "results": []}))
        with self.assertRaises(execution.CheckpointInvalid):
            self.views(1)


class JobToolTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private
    await_job_exit = fixture.ExecutionTests.await_job_exit
    direct_job = fixture.ExecutionTests.direct_job
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    parts_contract = repair.StalledRepairTests.parts_contract
    body_runner = repair.StalledRepairTests.body_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner

    def journal(self, job):
        return [entry for entry in read_journal(self.private(job, "")) if entry["kind"] == "op"]

    def delivered(self, controller, job):
        """The record of a job its worker delivered, once that worker has exited: it journals the step that
        ended the job after the terminal record, and a read of the job's files in between misses that line."""
        result = self.wait(controller, job)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.await_job_exit(controller, job)
        return result

    def test_a_fixed_job_is_its_tools_in_order_and_unchanged_outside_the_journal(self):
        controller = self.controller()
        self.assertNotIn("strategy", controller._config)  # fixed jobs keep their configuration
        result = self.delivered(controller, controller.submit(self.selection(controller), "fixed"))
        ops = self.journal(result)
        self.assertEqual([entry["tool"] for entry in ops], FIXED_ORDER)
        self.assertEqual({(entry["caller"], entry["status"], entry["session"]) for entry in ops},
                         {("strategy:fixed", "ok", 1)})
        self.assertNotIn("strategy", result["result"])
        # One tool set: a fixed job has the controller's tools.
        names = [item["name"] for item in job_tools.catalog(read_state(self.config_of(result)))]
        self.assertEqual(names, [item["name"] for item in job_tools.catalog(read_state(
            {**self.config_of(result), "strategy": {"name": "controller"}}))])

    def config_of(self, job):
        return json.loads(self.private(job, "config.json").read_text())

    def test_a_fork_reruns_one_stage_without_touching_the_original_job(self):
        controller = self.controller()
        job = self.delivered(controller, controller.submit(self.selection(controller), "fork"))
        original = self.private(job, "")
        before = {path: path.read_bytes() for path in original.rglob("*") if path.is_file()
                  and "worktree" not in path.relative_to(original).parts}
        forked = job_debug.fork(original, self.base / "fork")
        fork_dir = Path(forked["fork"])
        self.assertEqual(json.loads((fork_dir / "config.json").read_text())["fork_of"]["job_dir"], str(original))
        self.assertFalse((fork_dir / "export.json").exists())  # the original's delivery copy is not the fork's
        described = job_debug.describe(fork_dir)
        adopt = {"tool": "evaluate_acceptance", "params": {"adopt": True}, "caller": "strategy:fixed"}
        self.assertEqual((described["checkpoint"]["phase"], described["next"]), ("verified", adopt))
        # The shared worktree holds the candidate: its original baseline is not captured again.
        blocked = job_debug.call(fork_dir, "capture_baseline", allow_execution=True)
        self.assertEqual(blocked["outcome"], "blocked")
        with self.assertRaisesRegex(PermissionError, "allow_execution"):
            job_debug.call(fork_dir, "evaluate_acceptance", {"adopt": True})
        deliver = {"reason": "As decided", "adopt": True}
        self.assertEqual(job_debug.call(fork_dir, "deliver", deliver, allow_execution=True)["outcome"], "blocked")  # undecided
        delivered = job_debug.step(fork_dir, 3, allow_execution=True)
        self.assertEqual([item.get("tool") or "done" for item in delivered], ["evaluate_acceptance", "deliver", "done"])
        self.assertFalse((fork_dir / "export.json").exists())  # a fork never writes a delivery copy
        self.assertEqual(len(list(self.root.parent.glob(self.root.name + "-nanolized-*"))), 1)
        with self.assertRaisesRegex(ValueError, "fork"):
            job_debug.call(original, "evaluate_acceptance", {"adopt": True}, allow_execution=True)  # a finished job is debugged on a fork
        after = {path: path.read_bytes() for path in original.rglob("*") if path.is_file()
                 and "worktree" not in path.relative_to(original).parts}
        self.assertEqual(after, before)
        self.assert_original_unchanged()

    def test_hold_stops_after_a_step_then_single_steps_and_resume_finish_the_job(self):
        self.write_runner(delay=1.5)
        controller = self.controller()
        job = controller.submit(self.selection(controller), "hold")
        directory = self.private(job, "")
        deadline = time.monotonic() + 60
        while not (directory / "authoring/.nanolize-rewrite/runner-entered").exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        controller.hold(job["job_id"])
        held = self.wait(controller, job)
        self.assertEqual((held["status"], held["resume_available"]), ("failed", True), held)
        self.assertIn("Held by the owner", held["error"], (directory / "failure.json").read_text())
        self.assertEqual(json.loads((directory / "checkpoint.json").read_text())["phase"], "edited")
        self.assertEqual(job_debug.describe(directory)["next"]["tool"], "run_checks")
        taken = job_debug.step(directory, 1, allow_execution=True)
        self.assertEqual(taken[0]["tool"], "run_checks")
        self.assertEqual(job_debug.call(directory, "compare_behavior", allow_execution=True)["scope"], "full")
        result = self.delivered(controller, controller.resume(job["job_id"]))
        ops = self.journal(result)
        # The resumed session verified the candidate again from its sealed edited checkpoint.
        self.assertEqual([entry["tool"] for entry in ops if entry["session"] == 2][:2], ["run_checks", "compare_behavior"])
        self.assertFalse((directory / "hold.json").exists())

    def drive(self, answer, bodies=None, **options):
        """A controller job whose agent is ``answer(context)`` (no model call); offline author bodies."""
        if bodies:
            self.parts_contract()
            self.body_runner(bodies)
        policy = {"runner_argv": [sys.executable, "-c", "pass"], **options.pop("policy", {})}
        reason = options.pop("reason", "test")
        controller = self.controller(strategy="controller", controller_policy=policy, **options)
        job, config = self.direct_job(controller)
        contexts = []

        def agent(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            self.assertEqual(role, "controller")
            workspace = Path(workspace)
            context = json.loads((workspace / "context.json").read_text())
            self.assertEqual(context["phase"] if "phase" in context else context["job"]["phase"] != "unfrozen",
                             (workspace / "contract.json").is_file())
            self.assertFalse(any(path.suffix == ".py" for path in workspace.rglob("*")))  # source-free
            lines = prompt.splitlines()
            # A round's second answer, asked after a refused first one: the same prompt, then what was wrong.
            correcting = lines[-1].startswith("Correction. ") and bool(lines.pop())
            self.assertEqual(json.loads(lines[-1]), context)  # a round needs no file read to decide
            self.assertTrue(all((workspace / name).is_file() for name in ("history.jsonl", "issues.jsonl")))
            if not correcting:
                contexts.append(context)
            reply = answer(context)
            if reply is None:
                return {"status": "failed", "usage": {"total_tokens": None}, "result": None}
            calls = [{"tool": tool, "arguments_json": json.dumps(params)} for tool, params in reply]
            return {"status": "completed", "usage": {"total_tokens": 10}, "result": {"calls": calls, "reason": reason}}

        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            execution._pipeline(config)
        return job, controller.status(job["job_id"]), contexts

    def relaunch(self, config, answer):
        """Launch the job again, as a resume does, with ``answer(context)`` as its agent (self.workspace
        is the round's workspace while it answers); returns the contexts of the rounds it was asked."""
        contexts = []

        def agent(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            self.workspace = Path(workspace)
            contexts.append(json.loads((self.workspace / "context.json").read_text()))
            calls = [{"tool": tool, "arguments_json": json.dumps(params)} for tool, params in answer(contexts[-1])]
            return {"status": "completed", "usage": {"total_tokens": 10}, "result": {"calls": calls, "reason": "test"}}
        execution._event(config["job_dir"], "queued", "Resumed.", status="queued", reopen=True)
        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            execution._pipeline(config)
        return contexts

    def decisions(self, job_dir):
        return [entry for entry in read_journal(job_dir) if entry["kind"] == "decision"]

    @staticmethod
    def follow(context):
        """The advice's step, one call per round."""
        step = context["advice"]["step"]
        return [(step["tool"], step["params"])]

    def test_the_controller_drives_a_job_in_batches(self):
        batches = [[(tool, {}) for tool in FREEZE],
                   [("run_agent", {}), ("save_candidate", REASON), ("compare_behavior", {})],
                   [("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("deliver", REASON)]]
        job, result, contexts = self.drive(lambda context: batches[context["round"] - 1])
        self.assertEqual(result["status"], "completed_with_gaps", result)  # the fixture's job has no installation
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], FROZEN_BY_AGENT)
        # The agent chose every call, delivery included.
        self.assertEqual({entry["caller"] for entry in ops}, {advice.CALLER})
        self.assertEqual([entry["ref"] for entry in ops[:2]], [{"round": 1, "index": 0}, {"round": 1, "index": 1}])
        self.assertEqual(ops[-1]["ref"], {"round": 3, "index": 1})
        self.assertEqual(len(contexts), 3)
        self.assertEqual(contexts[0]["advice"]["step"]["tool"], "create_workspace")
        self.assertEqual([item["tool"] for item in contexts[1]["last_results"]], list(FREEZE))
        self.assertIsNone(contexts[0]["handoff"])
        self.assertIsNone(contexts[0]["advice"]["next"])  # nothing to advise on before the contract is frozen
        # The round after the comparison sees the advice to deliver the compared candidate.
        self.assertEqual((contexts[2]["advice"]["next"]["action"], contexts[2]["advice"]["next"]["candidate"]),
                         ("deliver", "candidate-1"))
        self.assertEqual([item["outcome"] for item in contexts[2]["previous_rounds"]], ["applied", "applied"])
        summary = result["result"]["strategy"]
        self.assertEqual((summary["rounds"], summary["applied"], summary["calls"], summary["fixed_steps"]),
                         (3, 3, len(FROZEN_BY_AGENT), 0))
        events = [event["message"] for event in result["events"] if event["phase"] == "controller"]
        self.assertEqual(len(events), 6)  # each round starts and ends with an event
        self.assertIn("choosing", events[0])
        self.assertIn("create_workspace", events[1])

    def test_checks_chosen_for_a_candidate_do_not_run_when_its_save_is_rejected(self):
        # Integration refuses the first drafts (they carry a test file): the comparison the same batch put
        # after the save would have run on the code from before and read as the new candidate's.
        self.scripted_runner(["tests", "good"])
        attempt = [("run_agent", {}), ("save_candidate", REASON), ("compare_behavior", {})]

        def answer(context):
            return [(tool, {}) for tool in FREEZE] if context["round"] == 1 else \
                attempt if context["round"] in (2, 3) else self.follow(context)
        job, result, contexts = self.drive(answer, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        second = [(entry["tool"], entry["status"], entry["outcome"]) for entry in read_journal(self.private(job, ""))
                  if entry["kind"] == "op" and (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual(second, [("run_agent", "ok", "completed"), ("save_candidate", "ok", "rejected"),
                                  ("compare_behavior", "skipped", "skipped")])
        skipped = contexts[2]["last_results"][-1]
        self.assertEqual((skipped["tool"], skipped["status"]), ("compare_behavior", "skipped"))
        self.assertIn("was rejected, so what this call was chosen for does not exist", json.dumps(skipped))
        # The next round's same batch saves the corrected drafts, and its comparison runs.
        third = [(entry["tool"], entry["outcome"]) for entry in self.journal(job) if entry["ref"]["round"] == 3]
        self.assertEqual([tool for tool, _ in third], ["run_agent", "save_candidate", "compare_behavior"])
        self.assertEqual(third[1][1], "done")

    def test_a_controller_job_keeps_each_observation_and_author_call_in_its_ledger(self):
        from nanolize.job_tools import ledger
        job, result, _ = self.drive(self.follow, [repair.B4, repair.B3], max_attempts=2)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        job_dir = self.private(job, "")
        history = read_journal(job_dir)
        kinds = [(item["tool"], item["kind"], item["candidate"]) for item in ledger.index(history)]
        round_ = lambda n, before: [("run_agent", "agent", before), ("save_candidate", "candidate", before),  # noqa: E731
                                    ("compare_behavior", "verification", n)]
        self.assertEqual(kinds, [("capture_baseline", "baseline", None)] + round_("candidate-1", None)
                         + round_("candidate-2", "candidate-1") + [("deliver", "delivery", "candidate-2")])
        # A candidate's record is named by the candidate; every other artifact by the job's artifact count.
        self.assertEqual([item["id"] for item in ledger.index(history)][:5],
                         ["baseline-1", "agent-2", "candidate-1", "verification-3", "agent-4"])
        # Both comparisons stay, although the second candidate's report replaced the job's verification.json.
        first, second = (ledger.get(job_dir, history, name) for name in ("verification-3", "verification-5"))
        self.assertEqual((first["status"], second["status"]), ("regressed", "regressed"))
        self.assertNotEqual(first["candidate_git_head"], second["candidate_git_head"])
        compared = next(entry for entry in history if entry.get("tool") == "compare_behavior")
        self.assertEqual(compared["binding"], {
            "candidate": "candidate-1", "commit": first["candidate_git_head"], "contract": "initial",
            "owner_revision": "initial", "environment_revision": 0, "original_environment_revision": 0,
            "tree_sha256": compared["binding"]["tree_sha256"],
            "content_sha256": compared["binding"]["content_sha256"], "environment": compared["binding"]["environment"]})
        receipt = ledger.get(job_dir, history, "agent-2")
        self.assertEqual((receipt["attempt"], receipt["role"], receipt["mode"], receipt["source"], receipt["status"]),
                         (1, "implement", "initial", "author", "completed"))
        self.assertEqual(receipt["changes"]["counts"]["added"] + receipt["changes"]["counts"]["modified"], 1)
        repaired = ledger.get(job_dir, history, "agent-4")
        self.assertEqual((repaired["mode"], repaired["changes"]["counts"]), (
            "behavior_repair", {"added": 0, "removed": 0, "modified": 1}))
        operations = job_debug.describe(job_dir, all_operations=True)["operations"]
        author = len(MAINLINE)  # the author call follows the mainline's freeze
        self.assertEqual([operations[author]["artifacts"], operations[author + 1]["artifacts"]],
                         [["agent-2"], ["candidate-1"]])

    def test_a_fixed_job_keeps_its_ledger_as_an_internal_detail(self):
        from nanolize import run_dashboard
        from nanolize.job_tools import ledger
        controller = self.controller()
        with patch.object(ledger, "STORED", 10):  # however large a stage's result is, it stays in the journal
            job, config = self.direct_job(controller)
            execution._pipeline(config)
        compared = next(entry for entry in self.journal(job) if entry["tool"] == "compare_behavior")
        self.assertIn("failed_checks", compared["result"])
        # Since phase 5 its tools keep the run ledger (plan.md 6, phase 5), which no page or deliverable shows.
        self.assertTrue(self.private(job, "artifacts").is_dir())
        self.assertEqual(compared["artifacts"][0]["kind"], "verification")
        self.assertNotIn("ledger", run_dashboard._job_progress(self.private(job, ""), config))

    def test_a_fixed_job_rejects_a_draft_name_that_is_not_utf8_and_goes_on(self):
        self.scripted_runner(["commit", "plain"])  # a commit in the authoring repository is rejected
        with self.runner.open("a") as script:  # the rejected call also leaves a draft whose name is not UTF-8
            script.write("import os\nodd = os.path.join(os.fsencode(str(root)), b'odd\\xff.py')\n"
                         "if n == 1: open(odd, 'wb').write(b'x = 1\\n')\nelif os.path.exists(odd): os.unlink(odd)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)  # once: UnicodeEncodeError, from a receipt's digest of the drafts
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        self.assertEqual([(entry["tool"], entry["outcome"]) for entry in self.journal(job)
                          if entry["tool"] in {"run_agent", "save_candidate"}],
                         [("run_agent", "rejected"), ("run_agent", "completed"), ("save_candidate", "done")])

    def test_a_stop_during_a_workspace_batch_keeps_the_finished_calls_on_record(self):
        from nanolize.job_tools import ledger
        ran, run = [], execution._run_runner

        def runner(config, deadline, **options):
            ran.append(options["authoring"])
            if len(ran) == 2:
                raise execution.JobCancelled("The owner cancelled the job")
            return run(config, deadline, **options)

        def answer(context):
            ids = [item["id"] for item in context["workspaces"]["items"]]
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE] + [("create_implementation_workspace", {"reason": "one"}),
                                                          ("create_implementation_workspace", {"reason": "two"})]
            return [("run_workspace_agents", {"requests": [{"workspace_id": value} for value in ids], "max_parallel": 1})]
        with patch.object(execution, "_run_runner", side_effect=runner), self.assertRaises(execution.JobCancelled):
            self.drive(answer, max_attempts=5)
        job_dir = self.jobs("operations.jsonl")
        history = read_journal(job_dir)
        stopped = history[-1]
        self.assertEqual((stopped["tool"], stopped["status"], [item["kind"] for item in stopped["artifacts"]]),
                         ("run_workspace_agents", "stopped", ["agent"]))
        receipt = ledger.get(job_dir, history, stopped["artifacts"][0]["id"])
        self.assertEqual((receipt["source"], receipt["status"], receipt["changes"]["counts"]["added"]),
                         ("workspace_author", "completed", 1))  # the same shape as every author receipt

    def test_more_stops_while_a_workspace_author_ends_never_leave_its_receipt_behind_the_line(self):
        import os
        import signal
        import threading
        from nanolize.job_tools import ledger, workspaces
        run, author, lock, began, ended = execution._run_runner, workspaces._author, threading.Lock(), [], []
        second, first_ended, handled, release = (threading.Event() for _ in range(4))
        self.addCleanup(release.set)

        def runner(config, deadline, **options):
            with lock:
                began.append(options["authoring"])
            if len(began) == 2:  # the second author still runs when the stops arrive
                second.set()
                release.wait(60)
            return run(config, deadline, **options)

        def traced(*args):
            ended.append(author(*args))
            first_ended.set()
            return ended[-1]

        def on_signal(*_):  # the worker's handler: a stop raised wherever the job is
            handled.set()
            raise execution.JobCancelled("Worker interrupted; candidate and evidence retained")

        def stop_thrice():
            second.wait(60)
            first_ended.wait(60)
            for _ in range(3):
                handled.clear()
                os.kill(os.getpid(), signal.SIGUSR1)
                handled.wait(60)
                time.sleep(0.5)  # the job waits for the author that still runs
            release.set()

        def answer(context):
            ids = [item["id"] for item in context["workspaces"]["items"]]
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE] + [("create_implementation_workspace", {"reason": "one"}),
                                                          ("create_implementation_workspace", {"reason": "two"})]
            return [("run_workspace_agents", {"requests": [{"workspace_id": value} for value in ids], "max_parallel": 2})]
        self.addCleanup(signal.signal, signal.SIGUSR1, signal.signal(signal.SIGUSR1, on_signal))
        threading.Thread(target=stop_thrice, daemon=True).start()
        with patch.object(execution, "_run_runner", side_effect=runner), patch.object(workspaces, "_author", traced), \
                self.assertRaises(execution.JobCancelled):
            self.drive(answer, max_attempts=5, policy={"max_parallel_agents": 2})
        job_dir = self.jobs("operations.jsonl")
        history = [entry for entry in read_journal(job_dir) if entry["kind"] == "op"]
        # Before: the second stop cut the wait short, so the line named only the first receipt and
        # the second author saved its receipt (and its workspace's call) after the line.
        self.assertEqual((history[-1]["tool"], history[-1]["status"], len(history[-1]["artifacts"]), len(ended)),
                         ("run_workspace_agents", "stopped", 2, 2))
        self.assertEqual({path.stem for path in (job_dir / "artifacts").glob("*.json")},
                         {item["id"] for item in ledger.index(history)})

    def test_a_fork_never_names_an_artifact_it_did_not_copy(self):
        import shutil
        from nanolize.job_tools import _append, ledger
        job, _, _ = self.drive(self.follow)
        source, copy = self.private(job, ""), shutil.copytree

        def copy_while_the_worker_writes(*args, **kwargs):
            # copytree calls itself for every directory, so the worker keeps saving observations
            # (an artifact, then its journal line) all through the copy.
            result = copy(*args, **kwargs)
            _append(source, {**op("run_checks"), "artifacts": [ledger.put(source, "checks", {"all_passed": True})]})
            return result
        with patch.object(job_debug.shutil, "copytree", side_effect=copy_while_the_worker_writes):
            fork = Path(job_debug.fork(source, self.base / "fork")["fork"])
        named = {item["id"] for item in ledger.index(read_journal(fork, strict=True))}
        written = {item["id"] for item in ledger.index(read_journal(source, strict=True))}
        self.assertGreater(len(written), len(named))  # the worker did write while the fork was copied
        self.assertLessEqual(named, {path.stem for path in (fork / "artifacts").glob("*.json")})
        for artifact in named:  # every artifact the fork's journal names is there, with its bytes
            ledger.get(fork, read_journal(fork), artifact)

    def test_a_fork_is_refused_while_the_worker_seals_another_checkpoint(self):
        import shutil
        from nanolize.job_tools import ledger

        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            if context["round"] == 3:
                job_runner.hold(self.jobs("config.json"))
            return [("run_agent", {})]
        with self.assertRaises(execution.JobHeld):
            self.drive(answer)
        source, copy, saved = self.jobs("config.json"), shutil.copytree, []
        config = json.loads((source / "config.json").read_text())

        def copy_after_the_worker_saved(*args, **kwargs):
            if not saved:  # the fork has taken the journal; the worker goes on before the checkpoint is copied
                saved.append(job_tools.invoke(config, "save_candidate", REASON, caller=advice.CALLER))
            return copy(*args, **kwargs)
        # Before: a fork at the edited checkpoint whose journal ended at run_agent, so its ledger indexed
        # none of what that checkpoint seals (and the fork reported the frozen checkpoint).
        with patch.object(job_debug.shutil, "copytree", side_effect=copy_after_the_worker_saved), \
                self.assertRaisesRegex(ValueError, "sealed another checkpoint while it was copied"):
            job_debug.fork(source, self.base / "fork")
        self.assertEqual(saved[0]["outcome"], "done")
        self.assertFalse((self.base / "fork").exists())
        forked = job_debug.fork(source, self.base / "fork")  # the job is at rest: the next fork has all of it
        indexed = [item["kind"] for item in ledger.index(
            [entry for entry in read_journal(forked["fork"], strict=True) if entry["kind"] == "op"])]
        self.assertEqual((forked["checkpoint"], indexed), ("edited", ["baseline", "agent", "candidate"]))

    def test_a_call_chosen_after_the_delivery_is_skipped_not_interrupted(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            return [("run_agent", {}), ("save_candidate", REASON), ("compare_behavior", {}),
                    ("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("deliver", REASON),
                    ("get_knowledge", {})]
        job, result, contexts = self.drive(answer)
        self.assertEqual((result["status"], len(contexts)), ("completed_with_gaps", 2))
        last = [entry for entry in self.journal(job) if entry.get("ref")][-1]
        # The same launch settles this batch: the delivery ended the job before the call (a query, which
        # journals no start line) could run, and nothing cut it off.
        self.assertEqual((last["tool"], last["status"], last["session"], last["result"]["reason"]),
                         ("get_knowledge", "skipped", 1, advice.SKIPPED))

    def test_an_invalid_call_drops_only_itself_and_the_calls_after_it(self):
        def answer(context):
            if context["round"] == 1:
                return [("create_workspace", {}), ("capture_baseline", {"depth": 2}), ("seal_contract", {})]
            return self.follow(context)
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        receipts = [(entry["tool"], entry["status"], entry["ref"]["index"]) for entry in self.journal(job)[:3]]
        self.assertEqual(receipts, [("create_workspace", "ok", 0), ("capture_baseline", "invalid", 1),
                                    ("seal_contract", "skipped", 2)])
        # The next round sees every call of the batch: what ran, what was wrong, what was not tried.
        self.assertEqual([item["status"] for item in contexts[1]["last_results"]], ["ok", "invalid", "skipped"])
        self.assertIn("unknown parameter depth", contexts[1]["last_results"][1]["result"]["reason"])
        dropped = contexts[1]["previous_rounds"][0]
        self.assertEqual((dropped["outcome"], dropped["tools"], dropped["dropped"]), (
            "applied", ["create_workspace"], [["capture_baseline", "invalid"], ["seal_contract", "skipped"]]))
        self.assertEqual(contexts[1]["advice"]["step"]["tool"], "capture_baseline")  # no leaf test policy (plan S6)
        ran = [entry for entry in self.journal(job) if entry["status"] == "ok"]
        self.assertEqual([entry["tool"] for entry in ran], FOLLOWED)
        self.assertEqual(result["result"]["strategy"]["calls"], len(FOLLOWED))  # receipts are not calls

    def test_a_batch_cut_off_by_a_stop_gets_its_receipts_when_the_job_resumes(self):
        def ask(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            return [("record_unknown", {"question": "Is zero a value?"}),
                    ("request_clarification", {"question": "Is zero a value?", "wait": True}),
                    ("get_knowledge", {}), ("run_agent", {"instructions": "Keep zero."}), ("save_candidate", REASON)]
        with self.assertRaises(execution.AwaitingOwner):
            self.drive(ask, policy=ATTENDED)
        job_dir = self.jobs("clarifications.json")
        config = json.loads((job_dir / "config.json").read_text())
        job_debug.answer(job_dir, "clarification-1", "Yes.")
        execution._event(job_dir, "queued", "Resumed.", status="queued", reopen=True)
        contexts = []

        def after(context):
            contexts.append(context)
            return self.follow(context)
        with patch("nanolize.effort_runner.run_agent", side_effect=lambda role, workspace, *rest, **kw: {
                "status": "completed", "usage": {"total_tokens": 1}, "result": {"calls": [
                    {"tool": tool, "arguments_json": json.dumps(params)} for tool, params in
                    after(json.loads((Path(workspace) / "context.json").read_text()))], "reason": "r"}}):
            execution._pipeline(config)
        batch = [(entry["tool"], entry["status"], entry["session"]) for entry in read_journal(job_dir)
                 if entry.get("kind") == "op" and (entry.get("ref") or {}).get("round") == 2]
        # The owner wait ended the batch, so not even the query, which journals no start line, may have run.
        self.assertEqual(batch, [("record_unknown", "ok", 1), ("request_clarification", "stopped", 1),
                                 ("get_knowledge", "skipped", 2), ("run_agent", "skipped", 2),
                                 ("save_candidate", "skipped", 2)])
        # The round after the resume is told what never ran, with the instructions it had chosen.
        skipped = [item for item in contexts[0]["last_results"] if item["status"] == "skipped"]
        self.assertEqual([(item["tool"], item["params"]) for item in skipped],
                         [("get_knowledge", {}), ("run_agent", {"instructions": "Keep zero."}), ("save_candidate", REASON)])

    def test_results_stay_in_the_context_until_a_usable_answer_and_owner_calls_stay_private(self):
        def answer(context):
            if context["round"] == 1:  # the seal before its baseline (before plan S6: the baseline before the facts)
                return [("create_workspace", {}), ("seal_contract", {}), ("capture_baseline", {})]
            return None if context["round"] == 2 else self.follow(context)
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # Round 2 had no answer; round 3 still sees round 1's refusal and receipt, then the fixed step.
        self.assertEqual([(item["tool"], item["status"]) for item in contexts[2]["last_results"]], [
            ("create_workspace", "ok"), ("seal_contract", "blocked"), ("capture_baseline", "skipped"),
            ("capture_baseline", "ok")])
        from nanolize.job_tools import history
        by_hand = {**op("compare_behavior", "blocked", status="blocked", reason="Not a retained check: core-contract"),
                   "seq": 9, "caller": "owner", "params": {"check_names": ["core-contract"]}}
        self.assertIn("core-contract", json.dumps(history.view(by_hand)))  # the owner sees their own call
        self.assertNotIn("core-contract", json.dumps(history.view(by_hand, advice.CALLER)))

    def test_a_context_too_large_to_send_takes_the_fixed_step_and_a_large_result_is_a_file(self):
        with patch.object(advice, "MAX_PROMPT", 100):
            job, result, contexts = self.drive(self.follow, policy={"max_failures": 2})
        self.assertEqual((result["status"], contexts), ("completed_with_gaps", []))  # never sent, never a failed job
        errors = [entry["result"].get("errors") for entry in read_journal(self.private(job, "")) if entry["kind"] == "decision"]
        self.assertEqual(errors, [["context_too_large"], ["context_too_large"], None])

    def test_a_round_that_ran_no_agent_spends_none_of_the_token_budget(self):
        line = advice._line

        def too_large_once(context):  # round 1's context does not fit the prompt
            return line(context) + " " * (advice.MAX_PROMPT if context["round"] == 1 else 0)
        with patch.object(advice, "_line", side_effect=too_large_once):
            job, result, contexts = self.drive(self.follow, policy={"total_tokens": 10 ** 6})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        first, second = self.decisions(self.private(job, ""))[:2]
        self.assertEqual((first["outcome"], first["result"]["errors"], first["result"]["tokens"]),
                         ("unavailable", ["context_too_large"], 0))
        # Before: unknown usage, so a job with a token budget never asked its controller again.
        self.assertEqual((second["outcome"], contexts[0]["round"]), ("applied", 2))

    def test_a_round_stopped_before_its_agent_started_spends_none_of_the_token_budget(self):
        prepare = advice._workspace

        def cancelled_in_round_two(state, workspace, default, number, seconds_left):
            context = prepare(state, workspace, default, number, seconds_left)
            if number == 2:  # the round's first event then refuses to go on
                execution._save(state.job_dir / "cancel.json", {"reason": "owner", "requested_at": execution._now()})
            return context
        with patch.object(advice, "_workspace", side_effect=cancelled_in_round_two), \
                self.assertRaises(execution.JobCancelled):
            self.drive(lambda context: [(tool, {}) for tool in FREEZE], policy={"total_tokens": 10 ** 6})
        job_dir = self.jobs("cancel.json")
        (job_dir / "cancel.json").unlink()  # as a resume does
        contexts = self.relaunch(json.loads((job_dir / "config.json").read_text()), self.follow)
        rounds = [(entry["result"]["round"], entry["outcome"], entry["result"].get("errors"), entry["result"].get("tokens"))
                  for entry in self.decisions(job_dir)]
        # Before: unknown usage, so the job stopped asking its controller one round later.
        self.assertEqual(rounds[1:3], [(2, "unavailable", ["the round was interrupted"], 0), (3, "applied", [], 10)])
        self.assertEqual(([context["round"] for context in contexts], {outcome for _, outcome, _, _ in rounds[3:]}),
                         (list(range(3, len(rounds) + 1)), {"applied"}))

    def test_a_parameter_name_that_cannot_be_saved_is_an_invalid_call_and_the_next_round_is_asked(self):
        def answer(context):
            if context["round"] == 1:  # half an emoji, as a length limit can cut one
                return [("create_workspace", {}), ("capture_baseline", {"caf\ud83d": 1})]
            return self.follow(context)
        # Before: the name was quoted in the error, and no later context of the job could be saved.
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        refused = self.journal(job)[1]
        self.assertEqual((refused["tool"], refused["status"], refused["result"]["reason"]), (
            "capture_baseline", "invalid", "call 2 (capture_baseline): arguments contain text that is not valid Unicode"))
        self.assertEqual(contexts[1]["previous_rounds"][0]["errors"], [refused["result"]["reason"]])
        self.assertEqual([entry["outcome"] for entry in self.decisions(self.private(job, ""))], ["applied"] * len(contexts))

    def test_a_context_that_cannot_be_saved_is_an_unusable_round_never_a_failed_job(self):
        # As an earlier version journaled it: an error that quotes half a character.
        with patch.object(advice, "_check", side_effect=ValueError("unknown parameter caf\ud83d")):
            job, result, contexts = self.drive(self.follow, policy={"total_tokens": 10 ** 6})
        self.assertEqual((result["status"], len(contexts)), ("completed_with_gaps", 1))
        rounds = [(entry["outcome"], entry["result"].get("errors"), entry["result"].get("tokens"))
                  for entry in self.decisions(self.private(job, ""))]
        # The refused first answer was corrected once (it was refused again): the round holds both answers' tokens.
        self.assertEqual(rounds, [("invalid", ["call 1 (create_workspace): unknown parameter caf\ud83d"], 20),
                                  ("unavailable", ["context_not_unicode"], 0),
                                  ("unavailable", ["context_not_unicode"], 0), ("disabled", None, None)])
        self.assertEqual([entry["tool"] for entry in self.journal(job) if entry["status"] == "ok"], FOLLOWED)

    def test_an_answer_the_real_agent_run_cannot_save_is_an_invalid_result_and_the_advised_step_follows(self):
        script = self.base / "agent.py"  # its reason ends with half an emoji, as JSON text
        answer = (r'{"calls": [{"tool": "create_workspace", "arguments_json": "{}", "request_id": null, '
                  r'"background": null, "when": null}], "reason": "caf\ud83d", "follow": null}')
        script.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).write_text(" + repr(answer)
                          + ")\nprint('{\"type\": \"turn.completed\", \"usage\": {\"input_tokens\": 1, \"output_tokens\": 1}}')\n")
        policy = {"runner_argv": [sys.executable, "-I", "-B", str(script), "{result_path}"], "max_failures": 1}
        controller = self.controller(strategy="controller", controller_policy=policy)
        job, config = self.direct_job(controller)
        execution._pipeline(config)  # before: UnicodeEncodeError while the run saved its receipt
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        asked, after = self.decisions(self.private(job, ""))
        # An answer that has not the answer's form is corrected once in its round; this agent gives the same
        # answer again, so the round is what it was before, with the tokens of both answers.
        self.assertEqual((asked["outcome"], asked["result"]["errors"], asked["result"]["tokens"], after["outcome"]),
                         ("unavailable", ["invalid_result"], 4, "disabled"))
        self.assertEqual((asked["result"]["correction"]["tokens"], asked["result"]["correction"]["answer"]),
                         (2, "unavailable"))
        self.assertIn("surrogates not allowed", asked["result"]["correction"]["errors"][0])
        receipt = json.loads(self.private(job, "controller/0001/run/run.json").read_text())
        self.assertEqual((receipt["status"], receipt["result"]), ("invalid_result", None))
        self.assertIn("surrogates not allowed", receipt["error"])

    def test_text_an_agent_wrote_reaches_later_rounds_as_text_that_can_be_saved_on_one_line(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            if context["round"] == 2:  # every line separator a prompt reader may split on
                return [("run_agent", {"instructions": "Keep zero. Keep\x85None. "})]
            return self.follow(context)
        job, result, contexts = self.drive(answer, reason="half\ud83d a character and a line")
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(contexts[2]["last_results"][0]["params"], {"instructions": "Keep zero. Keep\x85None. "})
        self.assertEqual(contexts[1]["previous_rounds"][0]["reason"], "half a character and a line")

    def test_rounds_that_only_create_workspaces_are_not_unusable(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            if context["round"] <= 4:  # a workspace's id is known only once it exists
                return [("create_implementation_workspace", {"reason": "alternative %d" % context["round"]})]
            return self.follow(context)
        job, result, contexts = self.drive(answer, policy={"max_failures": 2})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(len(contexts[4]["workspaces"]["items"]), 3)
        self.assertEqual({entry["outcome"] for entry in self.decisions(self.private(job, ""))}, {"applied"})

    def killed(self, calls, dies):
        """A job whose worker dies in round 2's batch of ``calls`` (tools, or (tool, params)), as it is about to journal a line
        ``dies(line)`` accepts, launched again; returns the job's operations of round 2 as (tool,
        status, session), the relaunch's contexts and the job's config."""
        append = job_tools._append

        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            return [call if isinstance(call, tuple) else (call, {}) for call in calls]

        def append_or_die(job_dir, entry):
            if dies(entry):
                raise KeyboardInterrupt("the worker is killed")
            return append(job_dir, entry)
        with patch.object(job_tools, "_append", side_effect=append_or_die), self.assertRaises(KeyboardInterrupt):
            self.drive(answer)
        config = json.loads((self.jobs("checkpoint.json") / "config.json").read_text())
        contexts = self.relaunch(config, self.follow)
        return [(op["tool"], op["status"], op["session"]) for op in job_tools.read_state(config).history
                if (op.get("ref") or {}).get("round") == 2], contexts, config

    def test_a_call_the_worker_died_in_is_interrupted_and_the_calls_after_it_are_skipped(self):
        # The author ran and sealed its call; the worker died before the call's line.
        batch, contexts, config = self.killed(["run_agent", ("save_candidate", REASON), "compare_behavior"],
                                              lambda line: line.get("kind") == "op" and line["tool"] == "run_agent")
        # Before: all three "skipped: the batch ended before this call ran", although the author call did run.
        # Its start line shows it, and nothing is journaled on behalf of the dead worker.
        self.assertEqual(batch, [("run_agent", "interrupted", 1), ("save_candidate", "skipped", 2),
                                 ("compare_behavior", "skipped", 2)])
        self.assertNotIn("run_agent", [entry["tool"] for entry in read_journal(config["job_dir"])
                                       if entry["kind"] == "op" and entry["session"] == 2])
        told = contexts[0]["last_results"]
        self.assertEqual([item["status"] for item in told], ["interrupted", "skipped", "skipped"])
        self.assertEqual(told[0]["result"]["reason"], job_tools.INTERRUPTED)
        # The state shows what the call did: its drafts wait for a save.
        self.assertEqual((contexts[0]["job"]["author_attempts"], contexts[0]["advice"]["step"]["tool"]),
                         (1, "save_candidate"))
        page = job_tools.invoke(config, "get_operation_history", {"status": "interrupted"})
        self.assertEqual([item["tool"] for item in page["items"]], ["run_agent"])

    def test_a_query_the_worker_died_in_has_no_start_line_and_is_receipted_as_interrupted(self):
        batch, contexts, _ = self.killed(["run_agent", "get_knowledge", ("save_candidate", REASON)],
                                         lambda line: line.get("kind") == "op" and line["tool"] == "get_knowledge")
        self.assertEqual(batch, [("run_agent", "ok", 1), ("get_knowledge", "interrupted", 2),
                                 ("save_candidate", "skipped", 2)])
        self.assertEqual([item["status"] for item in contexts[0]["last_results"]], ["ok", "interrupted", "skipped"])

    def test_a_call_whose_start_line_was_never_written_never_started_and_is_skipped(self):
        batch, _, _ = self.killed(["run_agent", ("save_candidate", REASON), "compare_behavior"],
                                  lambda line: line.get("kind") == "start" and line["op"]["tool"] == "save_candidate")
        self.assertEqual(batch, [("run_agent", "ok", 1), ("save_candidate", "skipped", 2),
                                 ("compare_behavior", "skipped", 2)])

    def test_results_a_round_is_not_shown_are_counted(self):
        with patch.object(advice, "RESULTS", 2):
            job, result, contexts = self.drive(lambda context: [(tool, {}) for tool in FREEZE]
                                               if context["round"] == 1 else self.follow(context))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual((contexts[0]["omitted_results"], contexts[0]["last_results"]), (0, []))
        self.assertEqual(([item["tool"] for item in contexts[1]["last_results"]], contexts[1]["omitted_results"]),
                         (list(FREEZE[-2:]), len(FREEZE) - 2))

    def test_a_call_the_owner_made_by_hand_shows_the_controller_only_its_outcome(self):
        job_dir, config = self.held()
        by_hand = job_tools.invoke(config, "compare_behavior", {"check_names": ["core-contract"]})  # a real check name
        self.assertEqual(by_hand["outcome"], "blocked")
        private = next(entry for entry in read_journal(job_dir) if entry.get("caller") == "owner")
        job_debug.answer(job_dir, "clarification-1", "Yes.")
        files, listed = [], []

        def answer(context):
            files.extend(path.read_text() for path in self.workspace.rglob("*") if path.is_file())
            listed.append([json.loads(line) for line in (self.workspace / "history.jsonl").read_text().splitlines()])
            return self.follow(context)
        contexts = self.relaunch(config, answer)
        hidden = {"tool": "compare_behavior", "caller": "owner", "status": "blocked", "params": None,
                  "result": {"outcome": "blocked"}}
        shown = next(item for item in contexts[0]["last_results"] if item["caller"] == "owner")
        self.assertEqual({key: shown[key] for key in hidden}, hidden)
        self.assertEqual(shown["id"], job_tools.operation_id(private))
        # history.jsonl lists the call the same way, also in later rounds; the controller has no history query (plan
        # S8), so these are all it reads of the call.
        self.assertTrue(all(shown in rows for rows in listed))
        self.assertNotIn("core-contract", json.dumps(contexts) + "".join(files))

    def test_a_large_result_reaches_the_next_round_as_a_workspace_file(self):
        from nanolize.job_tools import ledger

        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE] + [("get_knowledge", {})]
            return self.follow(context)
        with patch.object(ledger, "STORED", 300):
            job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        page = contexts[1]["last_results"][-1]
        self.assertEqual((page["tool"], page["result"]["operation"], page["result"]["file"]),
                         ("get_knowledge", "knowledge_query", "results/" + page["result"]["stored"] + ".json"))
        self.assertNotIn("matches", page["result"])
        saved = json.loads(self.private(job, "controller/0002/workspace/" + page["result"]["file"]).read_text())
        self.assertEqual((saved["operation"], type(saved["matches"])), ("knowledge_query", list))

    def test_a_wrong_issue_selection_is_refused_before_it_costs_an_author_call(self):
        chosen = []

        def answer(context):
            step = self.follow(context)
            issues = (context["handoff"] or {}).get("issues") or []
            if step[0][0] == "run_agent" and issues and not chosen:
                chosen.append(issues[0]["id"])
                return [("run_agent", {"role": "repair", "issue_ids": ["check-1"]})]  # an alias is not an issue id
            if step[0][0] == "run_agent" and chosen:
                return [("run_agent", {"role": "repair", "instructions": "Keep present falsy values.",
                                       "issue_ids": chosen[:1]})]
            return step
        job, result, contexts = self.drive(answer, [repair.B4], max_attempts=2)
        refused, = [entry for entry in self.journal(job) if entry["status"] == "blocked"]
        self.assertIn("issue ids that are not on record: check-1", refused["result"]["reason"])
        self.assertEqual(json.loads(self.private(job, "authoring/.nanolize-rewrite/count").read_text()), 2)
        seen = json.loads(self.private(job, "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual(seen["controller_request"]["issue_ids"], chosen)
        self.assertEqual((seen["repair_context"]["selection"], seen["repair_context"]["target_issue_ids"]),
                         ("explicit", chosen))
        # The other failing issue shares the capability: its history comes along as related.
        self.assertEqual(len(seen["repair_context"]["issues"]), 2)
        self.assertTrue(all("repair_history" in context for context in contexts))

    def test_a_rejected_author_call_keeps_its_receipt(self):
        from nanolize.job_tools import ledger
        self.scripted_runner(["commit", "plain"])  # a commit in the authoring repository, then plain correct code
        job, result, _ = self.drive(self.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        job_dir, history = self.private(job, ""), read_journal(self.private(job, ""))
        rejected = next(entry for entry in history if entry.get("tool") == "run_agent"
                        and entry["outcome"] == "rejected")
        receipt, = (ledger.get(job_dir, history, item["id"]) for item in rejected["artifacts"])
        self.assertEqual((receipt["attempt"], receipt["source"], receipt["status"], receipt["reason"]),
                         (1, "author", "rejected", rejected["result"]["reason"]))

    def test_workspace_authors_get_the_issues_they_are_asked_about(self):
        asked = []

        def answer(context):
            step, items = self.follow(context), context["workspaces"]["items"]
            issues = (context["handoff"] or {}).get("issues") or []
            if step[0][0] == "run_agent" and issues and not items:
                return [("create_implementation_workspace", {"reason": "repair one issue"})]
            if step[0][0] == "run_agent" and items and not asked:
                asked.append(issues[0]["id"])
                return [("run_workspace_agents", {"requests": [{"workspace_id": items[0]["id"], "role": "repair",
                                                                "issue_ids": asked}]})]
            return step
        job, result, _ = self.drive(answer, [repair.B4], max_attempts=3)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        feedback, = self.private(job, "implementation-workspaces").glob("*/authoring/.nanolize-rewrite/feedback.json")
        context = json.loads(feedback.read_text())["repair_context"]
        self.assertEqual((context["selection"], context["target_issue_ids"]), ("explicit", asked))

    def test_unusable_answers_take_the_advised_step_and_then_the_job_follows_the_advice(self):
        def answer(context):
            return None if context["round"] == 2 else [("run_agent", {"mode": "fast"})]
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(len(contexts), 3)
        self.assertEqual([entry["outcome"] for entry in read_journal(self.private(job, "")) if entry["kind"] == "decision"],
                         ["invalid", "unavailable", "invalid", "disabled"])
        ops = self.journal(job)
        ran = [entry for entry in ops if entry["status"] == "ok"]
        self.assertEqual(({entry["caller"] for entry in ran}, [entry["tool"] for entry in ran]), ({fixed.CALLER}, FOLLOWED))
        # An answer whose first call is invalid runs nothing, and that call still gets its receipt.
        self.assertEqual([(entry["tool"], entry["status"], entry["ref"]) for entry in ops if entry["status"] != "ok"],
                         [("run_agent", "invalid", {"round": 1, "index": 0}), ("run_agent", "invalid", {"round": 3, "index": 0})])
        refused = contexts[1]["previous_rounds"][0]
        self.assertEqual((refused["round"], refused["outcome"], refused["tools"]), (1, "invalid", []))
        self.assertIn("run_agent", refused["errors"][0])
        # The parameters its tools table shows: not the fixed pipeline's charge, which parse refuses (decision 29).
        self.assertIn("unknown parameter mode (parameters: capabilities, instructions, issue_ids, role, scope)",
                      refused["errors"][0])

    def test_guidance_and_the_issue_handoff_reach_the_author(self):
        instructions = "Keep falsy values that are present in the config."

        def answer(context):
            step = self.follow(context)
            if step == [("run_agent", {"role": "repair"})]:
                return [("run_agent", {"role": "repair", "instructions": instructions, "capabilities": ["core"]})]
            return step
        job, result, contexts = self.drive(answer, [repair.B4], max_attempts=3)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        seen = json.loads(self.private(job, "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual(seen["controller_request"], {"role": "repair", "instructions": instructions,
                                                      "capabilities": ["core"], "issue_ids": []})
        self.assertEqual(seen["repair_strategy"]["phase"], "behavior_repair")  # the repair the evidence calls for
        handoff = seen["handoff"]
        self.assertEqual(handoff["current"]["attempt"], 1)
        self.assertEqual(handoff["issue_counts"], {"unresolved": 2})  # B4 fails both behavior checks
        self.assertEqual({item["current_obligation_id"] for item in handoff["issues"]}, {"check-1", "check-2"})
        self.assertEqual({item["first_seen"]["candidate"] for item in handoff["issues"]}, {"candidate-1"})
        # The repair call's context: both failing issues with every observation, and the first call's receipt.
        context = seen["repair_context"]
        self.assertEqual((context["selection"], context["capabilities"], sorted(context["target_issue_ids"])),
                         ("explicit", ["core"], sorted(item["id"] for item in handoff["issues"])))
        self.assertEqual([[item["evidence"] for item in issue["observations"]] for issue in context["issues"]],
                         [["verification"], ["verification"]])
        self.assertEqual(seen["repair_history"]["repeated_failure_issue_ids"], [])
        prompt = self.private(job, "authoring/.nanolize-rewrite/prompt-2").read_text()
        self.assertIn("feedback.controller_request", prompt)  # the controller author paragraph
        first = json.loads(self.private(job, "authoring/.nanolize-rewrite/seen-1.json").read_text())
        self.assertEqual((first["handoff"]["issues"], first["repair_context"]["issues"]), ([], []))  # nothing observed yet
        self.assertEqual(first["controller_request"]["role"], "implement")
        self.assertEqual([context["handoff"]["total_issues"] for context in contexts if context["handoff"]][-1], 2)
        # Neither the author nor the controller ever gets raw evidence: private paths, commands or output.
        sealed = [path.read_text() for path in self.private(job, "author-calls").glob("author-request-*.json")]
        self.assertGreater(len(sealed), 1)
        for text in [*sealed, *map(json.dumps, contexts)]:
            for private in (str(self.private(job, "")), str(self.root), "argv", "stdout"):
                self.assertNotIn(private, text)

    def test_a_controller_stop_delivers_the_best_candidate_with_its_failures(self):
        def answer(context):
            advised = context["advice"]["next"] or {}
            if advised.get("action") == "behavior_repair" and len(context["advice"]["candidates"]) == 2:
                return [("restore_candidate", {"candidate_id": context["advice"]["best"], "reason": "controller_stopped"})]
            return self.follow(context)
        job, result, _ = self.drive(answer, [repair.B4], max_attempts=9)
        self.assertEqual((result["status"], result["result"]["rewrite_progress"]["stop_reason"]),
                         ("delivered_with_failures", "controller_stopped"))
        self.assertEqual(json.loads(self.private(job, "authoring/.nanolize-rewrite/count").read_text()), 2)
        restored = [entry["params"] for entry in self.journal(job) if entry["tool"] == "restore_candidate"]
        self.assertEqual(restored, [{"candidate_id": "candidate-1", "reason": "controller_stopped"}])
        self.assertEqual(result["result"]["candidate"], "candidate-3")  # the restored best, verified again

    def test_parallel_workspaces_author_alternatives_and_one_is_saved_and_restored(self):
        from nanolize.job_tools import ledger

        def answer(context):
            n = context["round"]
            if n == 1:
                return [(tool, {}) for tool in FREEZE]
            if n == 2:
                return [("create_implementation_workspace", {"reason": "first idea"}),
                        ("create_implementation_workspace", {"reason": "second idea"})]
            ids = [item["id"] for item in context["workspaces"]["items"]]
            if n == 3:
                return [("run_workspace_agents", {"requests": [{"workspace_id": ids[0], "instructions": "Keep it small."},
                                                               {"workspace_id": ids[1]}]})]
            if n == 4:  # one author call is left: the owner's limit refuses a batch of two as a whole
                return [("run_workspace_agents", {"requests": [{"workspace_id": ids[0]}, {"workspace_id": ids[1]}]})]
            if n == 5:
                return [("save_workspace_candidate", {"workspace_id": ids[0], **REASON}),
                        ("restore_candidate", {"candidate_id": "candidate-1", **REASON})]
            return self.follow(context)
        job, result, contexts = self.drive(answer, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        ops = self.journal(job)
        self.assertNotIn("run_agent", [entry["tool"] for entry in ops])
        agents = [entry for entry in ops if entry["tool"] == "run_workspace_agents"]
        self.assertEqual([entry["status"] for entry in agents], ["ok", "blocked"])
        self.assertEqual([call["status"] for call in agents[0]["result"]["calls"]], ["completed", "completed"])
        self.assertIn("leaves 1 more author call", agents[1]["result"]["reason"])
        progress = json.loads(self.private(job, "rewrite-progress.json").read_text())
        self.assertEqual(progress["author_attempts"], 2)  # both workspace calls count; saving and restoring call no author
        records = sorted(Path(self.private(job, "implementation-workspaces")).glob("*/record.json"))
        self.assertEqual([len(json.loads(path.read_text())["calls"]) for path in records], [1, 1])
        feedback = [json.loads(path.read_text()) for path in
                    Path(self.private(job, "implementation-workspaces")).glob("*/authoring/.nanolize-rewrite/feedback.json")]
        self.assertIn({"role": "implement", "instructions": "Keep it small.", "capabilities": [], "issue_ids": []},
                      [item.get("controller_request") for item in feedback])
        # Each workspace author's handoff describes its own drafts (empty, as the workspace started), not the job's.
        self.assertEqual(sorted(item["handoff"]["changes_since_candidate"]["counts"]["added"] for item in feedback), [0, 0])
        self.assertTrue(all(item["repair_context"]["current"] == item["handoff"]["current"] for item in feedback))
        self.assertEqual([item["kind"] for item in agents[0]["artifacts"]], ["agent", "agent"])  # one receipt per call
        self.assertEqual(contexts[3]["workspaces"]["spare_author_calls"], 1)
        self.assertEqual(sorted(contexts[3]["workspaces"]["items"][0]["last_files"]["added"])[:1], ["core.py"])
        made = [(item["id"], item["made"]["by"]) for item in ledger.candidates(job_tools.read_state(
            json.loads(self.private(job, "config.json").read_text())))]
        self.assertEqual(made, [("candidate-1", "workspace"), ("candidate-2", "restore")])
        self.assertEqual(result["result"]["candidate"], "candidate-2")

    def test_a_clarification_can_hold_the_job_until_the_owner_answers(self):
        question = "Should a present but false value win over the default?"

        def ask(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            return [("request_clarification", {"question": question, "capabilities": ["core"], "wait": True})]
        with self.assertRaises(execution.AwaitingOwner):
            self.drive(ask, policy=ATTENDED)
        job_dir = next(self.state.rglob("clarifications.json")).parent
        from nanolize.job_tools import manage
        self.assertEqual(manage.waiting(job_dir), ["clarification-1"])
        config = json.loads((job_dir / "config.json").read_text())
        # As the worker records a held job: failed, resumable; resuming waits for the answer.
        execution._update_public(job_dir, lambda record: execution._with_event(
            record, "failed", "held", "failed", error="held", resume_available=True))
        controller = self.controller(strategy="controller",  # the job's own owner: the same policy
                                     controller_policy={"runner_argv": [sys.executable, "-c", "pass"], **ATTENDED})
        self.assertNotIn("resume", controller.status(config["job_id"])["actions"])  # the page offers no resume yet
        with self.assertRaisesRegex(execution.AwaitingAnswer, "waits for the owner"):
            controller.resume(config["job_id"])
        from nanolize.execution_server import _control_refusal
        self.assertIn("answer it", _control_refusal(execution.AwaitingAnswer("x")))
        self.assertNotIn("final", _control_refusal(execution.AwaitingAnswer("x")))
        waiting = job_debug.describe(job_dir)["clarifications"]
        self.assertEqual([(item["request_id"], item["waiting"], item["question"]) for item in waiting],
                         [("clarification-1", True, question)])
        with self.assertRaisesRegex(ValueError, "No such"):
            job_debug.answer(job_dir, "clarification-9", "Yes.")
        job_debug.answer(job_dir, "clarification-1", "Yes: a present value is returned even when it is false.")
        self.assertEqual(manage.waiting(job_dir), [])
        self.assertIn("resume", controller.status(config["job_id"])["actions"])
        with self.assertRaisesRegex(ValueError, "different answer"):
            job_debug.answer(job_dir, "clarification-1", "No.")
        execution._event(job_dir, "queued", "Resumed.", status="queued", reopen=True)  # as resume reopens it
        contexts = []

        def after(context):
            contexts.append(context)
            return self.follow(context)
        with patch("nanolize.effort_runner.run_agent", side_effect=lambda role, workspace, *rest, **kw: {
                "status": "completed", "usage": {"total_tokens": 1}, "result": {"calls": [
                    {"tool": tool, "arguments_json": json.dumps(params)} for tool, params in
                    after(json.loads((Path(workspace) / "context.json").read_text()))], "reason": "r"}}):
            execution._pipeline(config)
        self.assertEqual(contexts[0]["clarifications"]["clarification-1"]["answer"][:4], "Yes:")
        request, = (job_dir / "author-calls").glob("author-request-*.json")  # named by its content
        seen = json.loads(request.read_text())  # what the author got
        self.assertEqual(seen["clarifications"][0]["question"], question)
        self.assertEqual(json.loads((job_dir / "public.json").read_text())["status"], "completed_with_gaps")

    def jobs(self, name):
        return next((self.state / "jobs").glob("*/" + name)).parent

    def held(self, **options):
        """A controller job held at its frozen contract while its controller waits for an owner answer."""
        def ask(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            return [("request_clarification", {"question": "Is zero a value?", "wait": True})]
        with self.assertRaises(execution.AwaitingOwner):
            self.drive(ask, **{**options, "policy": {**ATTENDED, **options.get("policy", {})}})
        job_dir = self.jobs("clarifications.json")
        return job_dir, json.loads((job_dir / "config.json").read_text())

    def test_parameters_a_tool_refuses_are_blocked_and_the_job_continues(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            if context["round"] == 2:
                return [("run_agent", {"capabilities": ["nope"]})]
            if context["round"] == 3:  # no candidate of that id was ever saved
                return [("run_agent", {}), ("save_candidate", REASON),
                        ("restore_candidate", {"candidate_id": "candidate-9", **REASON})]
            return self.follow(context)
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        blocked = [(entry["tool"], entry["result"]["reason"]) for entry in self.journal(job) if entry["status"] == "blocked"]
        self.assertEqual([tool for tool, _ in blocked], ["run_agent", "restore_candidate"])
        self.assertIn("outside the selection: nope", blocked[0][1])
        self.assertIn("Unknown candidate: candidate-9", blocked[1][1])
        self.assertEqual(contexts[3]["advice"]["step"]["tool"], "compare_behavior")
        self.assertEqual(json.loads(self.private(job, "rewrite-progress.json").read_text())["author_attempts"], 1)

    def test_after_workspace_authors_the_advised_steps_still_run(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE] + [("create_implementation_workspace", {"reason": "alternative"})]
            if context["round"] == 2:
                return [("run_workspace_agents", {"requests": [{"workspace_id": context["workspaces"]["items"][0]["id"]}]})]
            if context["round"] == 3:  # sealed before the workspace author ran: neither a resume nor a stop refunds it
                sealed = json.loads((self.jobs("checkpoint.json") / "checkpoint.json").read_text())
                self.assertEqual(sealed["progress"]["author_attempts"], 1)
            return None  # the agent is unavailable from here on: the advice takes every step
        job, result, _ = self.drive(answer, max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        ops = self.journal(job)
        self.assertEqual([entry for entry in ops if entry["status"] != "ok"], [])
        author = next(entry for entry in ops if entry["tool"] == "run_agent")
        self.assertEqual(author["caller"], fixed.CALLER)  # the attempt the workspace author left
        self.assertEqual(json.loads(self.private(job, "rewrite-progress.json").read_text())["author_attempts"], 2)

    def test_workspaces_refuse_links_tampered_inputs_redirected_controls_and_empty_saves(self):
        from nanolize.job_tools import ledger
        job_dir, config = self.held(max_attempts=5)

        def call(tool, **params):
            return job_tools.invoke(config, tool, params)
        first = call("create_implementation_workspace", reason="links")["workspace_id"]
        second = call("create_implementation_workspace", reason="empty")["workspace_id"]
        for requests, problem in (([{"workspace_id": "workspace-000000000000"}], "Unknown workspace"),
                                  ([{"workspace_id": first}, {"workspace_id": first}], "each workspace once")):
            self.assertIn(problem, call("run_workspace_agents", requests=requests)["reason"])
        self.assertIn("holds no generated file", call("save_workspace_candidate", workspace_id=second, **REASON)["reason"])
        authoring = job_dir / "implementation-workspaces" / first / "authoring"
        (authoring / "core.py").write_text("def read(config, key, default):\n    return default\n")
        (authoring / "linked.py").symlink_to(job_dir / "config.json")  # would copy a file from outside
        self.assertIn("holds links", call("save_workspace_candidate", workspace_id=first, **REASON)["reason"])
        (authoring / "linked.py").unlink()
        record = job_dir / "implementation-workspaces" / first / "record.json"
        data = json.loads(record.read_text())
        data["calls"].append({"status": "rejected", "problem": "changed the frozen inputs", "tampered": True})
        record.write_text(json.dumps(data))
        self.assertIn("frozen inputs changed", call("run_workspace_agents", requests=[{"workspace_id": first}])["reason"])
        self.assertIn("frozen inputs changed", call("save_workspace_candidate", workspace_id=first, **REASON)["reason"])
        control = job_dir / "implementation-workspaces" / second / "authoring" / ".nanolize-rewrite"
        control.rename(control.with_name("moved"))
        control.symlink_to(job_dir / "authoring" / ".nanolize-rewrite")  # would redirect the feedback write
        installed = sorted((job_dir / "authoring" / ".nanolize-rewrite").rglob("*"))
        self.assertIn("redirected", call("run_workspace_agents", requests=[{"workspace_id": second}])["reason"])
        self.assertEqual(sorted((job_dir / "authoring" / ".nanolize-rewrite").rglob("*")), installed)
        self.assertEqual(json.loads((job_dir / "rewrite-progress.json").read_text())["author_attempts"], 0)
        self.assertEqual(json.loads((job_dir / "checkpoint.json").read_text())["progress"]["author_attempts"], 0)
        self.assertEqual(ledger.candidates(job_tools.read_state(config)), [])  # nothing was saved

    def test_a_link_a_workspace_author_leaves_rejects_only_that_call(self):
        self.runner.write_text("\n".join([
            "from pathlib import Path", "import os, sys", "root = Path(sys.argv[1]); sys.stdin.read()",
            "(root / 'core.py').write_text('def read(config, key, default):\\n    return config.get(key, default)\\n')",
            "if 'implementation-workspaces' in str(root): os.symlink(root / 'core.py', root / 'linked.py')"]) + "\n")

        def answer(context):
            workspace = (context["workspaces"]["items"] or [{}])[0].get("id")
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE] + [("create_implementation_workspace", {"reason": "alternative"})]
            if context["round"] == 2:
                return [("run_workspace_agents", {"requests": [{"workspace_id": workspace}]})]
            if context["round"] == 3:
                return [("save_workspace_candidate", {"workspace_id": workspace, **REASON})]
            return self.follow(context)
        job, result, _ = self.drive(answer, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        ops = self.journal(job)
        agents = next(entry for entry in ops if entry["tool"] == "run_workspace_agents")
        self.assertEqual((agents["outcome"], agents["result"]["calls"][0]["status"]), ("partial", "rejected"))
        self.assertIn("links", agents["result"]["calls"][0]["problem"])
        saved = next(entry for entry in ops if entry["tool"] == "save_workspace_candidate")
        self.assertEqual(saved["status"], "blocked")
        self.assertIn("holds links", saved["result"]["reason"])
        # The job's own author, which the advice then called, wrote no link: its candidate is delivered.
        self.assertEqual(result["result"]["candidate"], "candidate-1")

    def test_a_repair_the_advice_did_not_suggest_seals_the_authors_repair_strategy(self):
        overridden = []

        def answer(context):
            if not overridden and (context["advice"]["next"] or {}).get("action") == "restore_best":
                overridden.append(context["job"]["author_attempts"])
                return [("run_agent", {"role": "repair"})]
            return self.follow(context)
        job, result, _ = self.drive(answer, [repair.B4], max_attempts=6)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        self.assertTrue(overridden, "the repair stalled and the controller repaired instead of restoring")
        after = overridden[0] + 1
        seen = json.loads(self.private(job, "authoring/.nanolize-rewrite/seen-" + str(after) + ".json").read_text())
        self.assertEqual((seen["repair_strategy"]["phase"], seen["repair_strategy"]["local_code_growth_allowed"]),
                         ("behavior_repair", True))  # not the restore the advice had suggested

    def test_a_hold_during_a_controller_round_stops_before_its_first_call(self):
        def answer(context):
            if context["round"] == 2:
                job_runner.hold(self.jobs("config.json"))
                return [("run_agent", {})]
            return [(tool, {}) for tool in FREEZE]
        with self.assertRaises(execution.JobHeld):
            self.drive(answer)
        ops = [entry for entry in read_journal(self.jobs("config.json")) if entry.get("kind") == "op"]
        self.assertEqual([entry["tool"] for entry in ops], list(FREEZE))

    def test_job_state_in_a_fresh_process_skips_neutral_operations(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in FREEZE]
            if context["round"] == 2:
                return [("run_agent", {}), ("save_candidate", REASON), ("compare_behavior", {})]
            return [("record_unknown", {"question": "Is a present None a value?"}),
                    ("request_clarification", {"question": "Is None a value?", "wait": True})]
        with self.assertRaises(execution.AwaitingOwner):
            self.drive(answer, [repair.B4], max_attempts=3, policy=ATTENDED)
        job_dir = self.jobs("clarifications.json")
        code = "import json, sys; from nanolize import job_debug; print(json.dumps(job_debug.describe(sys.argv[1])['next']))"
        process = subprocess.run([sys.executable, "-c", code, str(job_dir)], capture_output=True, text=True,
                                 timeout=120, cwd=job_dir)
        self.assertEqual(json.loads(process.stdout or "{}").get("tool"), "run_agent", process.stderr)

class InterfaceTests(unittest.TestCase):
    def test_job_answer_takes_inline_text_or_a_file(self):
        import tempfile
        from nanolize import cli, mcp_server
        with tempfile.TemporaryDirectory() as directory, patch.object(
                job_debug, "answer", side_effect=lambda job, request, text, expected_revision=None: {
                    "request_id": request, "answer": text}) as answer:
            path = Path(directory, "answer.txt")
            path.write_text("From a file.")
            long = "A present value wins over the default. " * 10  # longer than any file name
            for args, expected in ((["--answer", long], long), (["--answer-file", str(path)], "From a file."),
                                   (["--answer", str(path)], str(path))):  # text that names a file stays text
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["job-answer", directory, "clarification-1", *args, "--json"]), 0)
                self.assertEqual(answer.call_args.args[1:], ("clarification-1", expected))
            mcp_server.job_operation(directory, "answer", params={"request_id": "clarification-2", "answer": "Yes."})
            self.assertEqual(answer.call_args.args[1:], ("clarification-2", "Yes."))

    def test_new_jobs_default_to_the_controller_at_every_entry_point(self):
        import inspect
        from nanolize import cli, execution_server, mcp_server
        for function in (execution_server.start_execution_review, mcp_server.start_execution_review,
                         execution.ExecutionController):
            self.assertEqual(inspect.signature(function).parameters["strategy"].default, "controller")
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            for flags, expected in (([], "controller"), (["--strategy", "fixed"], "fixed")):
                with redirect_stdout(io.StringIO()):
                    cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state",
                              "--allow-execution", *flags, "--json"])
                self.assertEqual(start.call_args.kwargs["strategy"], expected)
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True)
            self.assertEqual(start.call_args.kwargs["strategy"], "controller")


if __name__ == "__main__":
    unittest.main()
