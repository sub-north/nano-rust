# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conditional calls and references within one controller answer (plan S3, controller-tools-design 4.1-4.4).

A call may carry ``when: {"call": N, "outcome": [words]}``: it runs only when call N of the same
answer ended with one of the words (its result's outcome, blocked, or the status of its receipt),
else it gets the receipt not_triggered and the batch goes on. A string argument that is exactly
"$N.field" is that field of call N's result, put in before the call runs; one that cannot be
resolved leaves the call skipped. After a call that changes the job failed, the calls without a
condition are skipped and those with one are still judged. parse refuses a condition or reference
that names a later call or a field the call does not return. The receipts are written as the batch
goes on (next_step); peek writes none.
"""
import json
import unittest
from unittest.mock import patch

import test_job_tools as tools
import test_next_loop as loop
from test_next_loop import FREEZE, rounds

from nanolize import effort_runner, job_debug, job_runner, run_dashboard, run_flow, strategies
from nanolize.job_tools import JobState, begin_session, history, invoke, read_journal, read_state
from nanolize.strategies import Step, advice, controller

FROZEN = [(name, {}) for name in FREEZE]


def call(tool, params=None, when=None, request_id=None, background=None):
    """One call of an answer as the controller's runner writes it."""
    return {"tool": tool, "arguments_json": json.dumps(params or {}), "request_id": request_id,
            "background": background, "when": when}


def answer(*calls, follow=None):
    """A round's receipt with ``calls`` (see call)."""
    return {"status": "completed", "usage": {"total_tokens": 10},
            "result": {"calls": list(calls), "reason": "test", "follow": follow}}


def on(number, *words):
    return {"call": number, "outcome": list(words)}


class Conditions(loop.Loop):
    def round_(self, number):
        """(tool, status, the params it ran with) of every line of round ``number``, in journal order."""
        return [(entry["tool"], entry["status"], entry["params"]) for entry in self.ops()
                if (entry.get("ref") or {}).get("round") == number]

    def statuses(self, number):
        """(tool, status) of round ``number``'s calls by their index (a background call's line comes when it ends)."""
        lines = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number]
        return [(entry["tool"], entry["status"]) for entry in sorted(lines, key=lambda entry: entry["ref"]["index"])]


class ConditionTests(Conditions, unittest.TestCase):
    def test_a_condition_that_is_not_met_gets_a_receipt_and_the_batch_goes_on(self):
        result = self.drive(rounds(FROZEN, answer(
            call("run_agent", {"role": "implement"}),
            call("save_candidate", {"reason": "first"}, on(1, "completed")),
            call("compare_behavior", {}, on(2, "done")),
            call("run_agent", {"role": "repair"}, on(3, "regressed", "unverified")),   # not met: checks_passed
            call("get_knowledge"),                                                     # no condition: runs
            call("select_candidate", {"candidate_id": "$2.candidate_id", "reason": "passes"}, on(3, "checks_passed")),
            call("deliver", {"reason": "after a repair"}, on(4, "completed")))))      # call 4 was not triggered
        self.assertEqual(result["status"], "completed_with_gaps", result)
        ran = self.round_(2)
        self.assertEqual([(tool, status) for tool, status, _ in ran], [
            ("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "ok"), ("run_agent", "not_triggered"),
            ("get_knowledge", "ok"), ("select_candidate", "ok"), ("deliver", "not_triggered")])
        self.assertEqual(ran[5][2], {"candidate_id": "candidate-1", "reason": "passes"})  # the reference, resolved
        lines = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual([entry["ref"]["index"] for entry in lines], list(range(7)))  # each once, in order
        self.assertEqual(lines[3]["result"]["reason"], "Its condition was not met: call 3 ended checks_passed, and it "
                                                       "runs only after regressed or unverified")
        self.assertEqual(lines[6]["outcome"], "not_triggered")
        self.assertIn("call 4 ended not_triggered", lines[6]["result"]["reason"])
        # The batch moved the job: the round is usable, and the next one saw every receipt.
        state = read_state(self.config)
        self.assertFalse(controller._unusable(state, self.ops("decision")[1]["result"]))
        self.assertEqual([item["status"] for item in self.contexts[2]["last_results"]],
                         ["ok", "ok", "ok", "not_triggered", "ok", "ok", "not_triggered"])
        # A receipt that never ran: no author call of the advice, no call of the run summary.
        self.assertEqual(advice.policy_progress(state)["author_attempts"], 1)
        summary = strategies.public_summary(self.config, read_journal(self.job_dir))
        self.assertEqual(summary["calls"], len(FREEZE) + 5 + 1)  # the freeze, five calls that ran, the delivery
        # The history, the run page and the round table name it.
        found = invoke(self.config, "get_operation_history", {"status": "not_triggered"})
        self.assertEqual([item["tool"] for item in found["items"]], ["run_agent", "deliver"])
        self.assertIn("not_triggered", history.STATUSES)
        steps = run_flow.job_steps({"job": {"status": "completed_with_gaps"}}, read_journal(self.job_dir), self.config)
        skipped = [step for step in steps if step.get("kind") == "tool" and step.get("outcome") == "not_triggered"]
        self.assertEqual([(step["tool"], step["state"], step["tone"]) for step in skipped],
                         [("run_agent", "skipped", "neutral"), ("deliver", "skipped", "neutral")])
        rounds_, _ = run_dashboard._controller_rounds(read_journal(self.job_dir), state.history)
        self.assertEqual([item["status"] for item in rounds_[1]["calls"]],
                         ["ok", "ok", "ok", "not_triggered", "ok", "ok", "not_triggered"])

    def test_after_a_failed_call_only_the_calls_with_a_condition_are_judged(self):
        self.drive(rounds(FROZEN, answer(
            call("deliver", {"reason": "too early"}),                           # blocked: no candidate
            call("run_agent", {"role": "implement"}),                           # skipped
            call("run_agent", {"role": "implement"}, on(1, "blocked")),         # the failure branch runs
            call("save_candidate", {"reason": "first"}, on(3, "completed")),
            call("compare_behavior"),                                           # still skipped
            call("compare_behavior", {}, on(4, "done")))))
        self.assertEqual(self.statuses(2), [("deliver", "blocked"), ("run_agent", "skipped"), ("run_agent", "ok"),
                                            ("save_candidate", "ok"), ("compare_behavior", "skipped"),
                                            ("compare_behavior", "ok")])
        lines = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual({lines[index]["result"]["reason"] for index in (1, 4)}, {controller.SKIPPED})
        # The first call that changes the job was refused: the round is unusable, as before, whatever ran after it.
        self.assertTrue(controller._unusable(read_state(self.config), self.ops("decision")[1]["result"]))

    def test_a_reference_that_cannot_be_resolved_leaves_its_call_skipped(self):
        self.drive(rounds(FROZEN, answer(
            call("run_agent", {"role": "implement"}),
            call("save_candidate", {"reason": "first"}),
            call("list_candidate_files", {"candidate_id": "$2.candidate_id"}),
            call("save_candidate", {"reason": "never"}, on(1, "failed")),                    # not triggered
            call("compare_candidates", {"a": "$2.candidate_id", "b": "$4.candidate_id"}),     # a look: ends nothing
            call("compare_behavior"),
            call("select_candidate", {"candidate_id": "$4.candidate_id", "reason": "x"}),    # changes the job: a failure
            call("get_knowledge"))), max_attempts=2)
        ran = self.round_(2)
        self.assertEqual([(tool, status) for tool, status, _ in ran], [
            ("run_agent", "ok"), ("save_candidate", "ok"), ("list_candidate_files", "ok"),
            ("save_candidate", "not_triggered"), ("compare_candidates", "skipped"), ("compare_behavior", "ok"),
            ("select_candidate", "skipped"), ("get_knowledge", "skipped")])
        self.assertEqual(ran[2][2], {"candidate_id": "candidate-1"})
        self.assertEqual(ran[4][2], {"a": "$2.candidate_id", "b": "$4.candidate_id"})  # a receipt keeps them as chosen
        lines = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual(lines[4]["result"]["reason"], "A reference could not be resolved, so nothing ran: "
                                                       "$4.candidate_id (call 4 ended not_triggered without candidate_id)")
        self.assertEqual(lines[7]["result"]["reason"], controller.SKIPPED)
        listed = next(item for item in self.contexts[2]["last_results"] if item["tool"] == "list_candidate_files")
        self.assertEqual(listed["result"]["candidate_id"], "candidate-1")

    def test_a_condition_or_reference_to_a_background_call_waits_for_it(self):
        self.write_runner(delay=1)
        self.drive(rounds(FROZEN, answer(
            call("run_agent", {"role": "implement"}, background=True),
            call("get_knowledge"),                                              # a query: runs beside it
            call("save_candidate", {"reason": "its drafts"}, on(1, "completed")),
            call("list_candidate_files", {"candidate_id": "$3.candidate_id"}),
            call("run_agent", {"role": "repair"}, on(1, "failed")))))           # judged once it ended: not met
        self.assertEqual(self.statuses(2), [("run_agent", "ok"), ("get_knowledge", "ok"), ("save_candidate", "ok"),
                                            ("list_candidate_files", "ok"), ("run_agent", "not_triggered")])
        author = next(entry for entry in self.ops() if entry["tool"] == "run_agent")
        save = next(entry for entry in self.ops() if entry["tool"] == "save_candidate")
        self.assertLess(author["seq"], save["seq"])  # the author's line came first: the condition read its outcome

    def test_peek_names_the_call_that_runs_next_and_writes_nothing(self):
        self.submit()
        begin_session(self.job_dir, "test")
        agent = self.agent(rounds(FROZEN, answer(
            call("get_knowledge"), call("run_agent", {"role": "implement"}, on(1, "never")),
            call("get_knowledge", {"limit": 5}))))
        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            job_runner.step(self.config, len(FREEZE) + 1)  # the freeze and round 2's first call
            journal = read_journal(self.job_dir)
            peeked = controller.peek(read_state(self.config))
            self.assertEqual((peeked.tool, peeked.ref, peeked.params),
                             ("get_knowledge", {"round": 2, "index": 2}, {"limit": 5}))
            self.assertEqual(job_debug.describe(self.job_dir)["next"]["tool"], "get_knowledge")
            self.assertEqual(read_journal(self.job_dir), journal)  # no receipt yet
            taken = job_runner.step(self.config, 1)
        self.assertEqual(taken[0]["tool"], "get_knowledge")
        self.assertEqual(self.statuses(2), [("get_knowledge", "ok"), ("run_agent", "not_triggered"),
                                            ("get_knowledge", "ok")])


class ParseTests(unittest.TestCase):
    def errors(self, *calls):
        return controller.parse(list(calls))[2]

    def test_a_condition_and_a_reference_name_an_earlier_call_and_a_field_it_returns(self):
        runnable, dropped, errors = controller.parse([
            call("run_agent", {"role": "implement"}), call("save_candidate", {"reason": "r"}, on(1, "completed")),
            call("select_candidate", {"candidate_id": "$2.candidate_id", "reason": "r"}, on(2, "done")),
            call("run_workspace_agents", {"requests": [{"workspace_id": "$4.workspace_id"}]})])
        self.assertEqual(errors[0], "call 4 (run_workspace_agents): reference $4.workspace_id names call 4, but a "
                                    "reference names an earlier call of this answer (1 to 3)")
        self.assertEqual(runnable, [
            {"tool": "run_agent", "params": {"role": "implement"}},
            {"tool": "save_candidate", "params": {"reason": "r"}, "when": {"call": 1, "outcome": ["completed"]}},
            {"tool": "select_candidate", "params": {"candidate_id": "$2.candidate_id", "reason": "r"},
             "when": {"call": 2, "outcome": ["done"]}}])
        self.assertEqual([item["status"] for item in dropped], ["invalid"])
        for calls, wrong in (
                ([call("get_knowledge", when=on(1, "ok"))], "when.call is 1, but a condition names an earlier call of this "
                                                           "answer, and the first call has none"),
                ([call("get_knowledge"), call("get_knowledge", when=on(2, "ok"))], "(1 to 1)"),
                ([call("get_knowledge"), call("get_knowledge", when=on(0, "ok"))], "when.call is 0"),
                ([call("get_knowledge"), call("get_knowledge", when={"call": 1})], "when is null or an object"),
                ([call("get_knowledge"), call("get_knowledge", when={"call": 1, "outcome": []})], "1 to 10 outcome words"),
                ([call("get_knowledge"), call("get_knowledge", when=on(1, *["ok"] * 11))], "1 to 10 outcome words"),
                ([call("get_knowledge"), call("get_knowledge", when={"call": 1, "outcome": [3]})], "1 to 10 outcome words"),
                ([call("get_knowledge"), call("get_knowledge", when={"call": "1", "outcome": ["ok"]})], "when.call is 1,"),
                ([call("get_knowledge"), call("get_knowledge", when={"call": 1, "outcome": ["ok"], "else": 2})],
                 "when is null or an object"),
                ([call("run_agent"), call("list_candidate_files", {"candidate_id": "$1.candidate_id"})],
                 "reference $1.candidate_id: call 1 (run_agent) returns no candidate_id a later call can use"),
                # The owner's decision 63: an author call's attempt is a number no parameter takes, so no reference.
                ([call("run_agent"), call("record_unknown", {"question": "Which?", "evidence": ["$1.attempt"]})],
                 "reference $1.attempt: call 1 (run_agent) returns no attempt a later call can use"),
                ([call("get_knowledge"), call("list_candidate_files", {"candidate_id": "$1.candidate_id"})],
                 "call 1 (get_knowledge) returns no candidate_id a later call can use"),
                ([call("run_agent"), call("list_candidate_files", {"candidate_id": "$0.attempt"})], "names call 0"),
                ([call("list_candidate_files", {"candidate_id": "$1.candidate_id"})],
                 "and the first call has none")):
            with self.subTest(wrong=wrong):
                found = self.errors(*calls)
                self.assertEqual(len(found), 1, found)
                self.assertIn(wrong, found[0])
        # Only a whole string is a reference: text that only contains one is text.
        runnable, _, errors = controller.parse([call("run_agent"), call("run_agent", {"instructions": "see $1.attempt"})])
        self.assertEqual((errors, runnable[1]["params"]), ([], {"instructions": "see $1.attempt"}))
        # A reference after an invalid call is checked against what the answer named (no call of it runs).
        _, dropped, errors = controller.parse([call("nope"), call("list_candidate_files", {"candidate_id": "$1.x"})])
        self.assertEqual([item["status"] for item in dropped], ["invalid", "invalid"])

    def test_every_call_names_its_condition_and_the_fields_a_reference_may_name_are_returned(self):
        schema = controller.answer_schema()
        item = schema["properties"]["calls"]["items"]
        self.assertIn("when", item["required"])
        self.assertEqual(item["properties"]["when"], controller.CONDITION)
        base = {name: None for name in schema["required"]}
        effort_runner._validate({**base, "calls": [call("get_knowledge"), call("get_knowledge", when=on(1, "ok"))],
                                 "reason": "r"}, schema)
        with self.assertRaises(ValueError):
            effort_runner._validate({**base, "calls": [call("get_knowledge", when=on(1, *["ok"] * 11))], "reason": "r"},
                                    schema)
        with self.assertRaises(ValueError):  # every call names it, null for none (strict structured output)
            effort_runner._validate({**base, "reason": "r", "calls": [
                {key: value for key, value in call("get_knowledge").items() if key != "when"}]}, schema)
        self.assertIn("when is null, or", controller.ANSWER_FORM)
        # The fields of the design's table (4.2), each returned by its tools, those S7 added (implementation
        # plan, item 15: the freeze's artifact; ids a string parameter takes),
        # of the tools a controller may call (plan S8: run_benchmark is hidden),
        # and a parallel split's new candidate (P5). Not run_agent's attempt, a number no parameter takes (the owner's
        # decision 63).
        self.assertEqual(controller.REFERABLE, {
            "save_candidate": ("candidate_id",), "restore_candidate": ("candidate_id",),
            "merge_candidate_parts": ("candidate_id",), "select_candidate": ("candidate_id",),
            "save_workspace_candidate": ("candidate_id",), "run_parallel_agents": ("candidate_id",),
            "create_implementation_workspace": ("workspace_id",),
            "compare_behavior": ("artifact",), "run_checks": ("artifact",), "check_installation": ("artifact",),
            "capture_baseline": ("artifact",),
            "request_revision": ("request_id",), "request_clarification": ("request_id",),
            "record_unknown": ("unknown_id",)})


class WalkTests(unittest.TestCase):
    """controller._walk on rounds made of journal lines: it writes nothing."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32,
              "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}

    def walk(self, calls, ops, session=1, settled=False):
        batch = {"round": 2, "calls": calls}
        decision = {"kind": "decision", "session": 1, "outcome": "applied", "seq": 1, "result": batch}
        state = JobState(self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                         tuple(ops), tuple(ops), session, (decision,))
        return state, batch, controller._walk(state, batch, settled)

    def line(self, tool, index, status="ok", outcome="done", **result):
        return {**tools.op(tool, outcome, status=status, **result), "ref": {"round": 2, "index": index}, "seq": 10 + index}

    def test_the_walk_decides_receipts_in_order_up_to_the_next_call(self):
        calls = [{"tool": "run_agent", "params": {}}, {"tool": "save_candidate", "params": {"reason": "r"},
                                                       "when": on(1, "completed")},
                 {"tool": "get_run_state", "params": {}},
                 {"tool": "select_candidate", "params": {"candidate_id": "$2.candidate_id", "reason": "r"}}]
        _, _, (receipts, step, waits) = self.walk(calls, [self.line("run_agent", 0, outcome="failed")])
        self.assertEqual([(index, status) for index, _, status, _ in receipts], [(1, "not_triggered")])
        self.assertEqual((step.tool, step.ref, waits), ("get_run_state", {"round": 2, "index": 2}, False))
        ran = [self.line("run_agent", 0, outcome="completed"), self.line("save_candidate", 1, candidate_id="candidate-4"),
               self.line("get_run_state", 2, outcome="ok")]
        _, _, (receipts, step, waits) = self.walk(calls, ran)
        self.assertEqual((receipts, step.params, waits), ([], {"candidate_id": "candidate-4", "reason": "r"}, False))
        # A call still running in the background: the call that reads it waits, as it was chosen.
        running = [self.line("run_agent", 0, status="running", outcome="running")]
        _, _, (receipts, step, waits) = self.walk(calls, running)
        self.assertEqual((receipts, step.tool, step.params, waits), ([], "save_candidate", {"reason": "r"}, True))
        _, _, (receipts, step, waits) = self.walk(calls, running, settled=True)  # no thread runs it any more
        self.assertEqual([(index, status) for index, _, status, _ in receipts], [(1, "not_triggered")])
        # A read-only call that was refused ends nothing, a rejected author call does.
        refused = [self.line("run_agent", 0, outcome="completed"), self.line("save_candidate", 1, "blocked", "blocked")]
        _, _, (receipts, step, _) = self.walk(calls, refused)
        self.assertEqual([(index, status) for index, _, status, _ in receipts], [(2, "skipped"), (3, "skipped")])
        self.assertIsNone(step)
        rejected = [self.line("run_agent", 0, outcome="rejected")]
        _, _, (receipts, step, _) = self.walk(calls, rejected)
        self.assertEqual([(status, reason) for _, _, status, reason in receipts],
                         [("not_triggered", "Its condition was not met: call 1 ended rejected, and it runs only after "
                                            "completed"), ("skipped", controller.NO_CANDIDATE),
                          ("skipped", controller.NO_CANDIDATE)])

    def test_a_cut_batch_may_have_run_the_query_it_would_have_run_next(self):
        calls = [{"tool": "run_agent", "params": {}}, {"tool": "save_candidate", "params": {"reason": "r"},
                                                       "when": on(1, "never")},
                 {"tool": "get_run_state", "params": {}}]
        state, batch, _ = self.walk(calls, [self.line("run_agent", 0, outcome="completed"),
                                            self.line("save_candidate", 1, "not_triggered", "not_triggered")], session=2)
        self.assertTrue(controller._goes_on(state, batch, 2))
        # Not after a call that stopped the worker, even one that only reads or communicates.
        state, batch, _ = self.walk(calls[:1] + [{"tool": "record_unknown", "params": {"question": "q"}}, calls[2]],
                                    [self.line("run_agent", 0, outcome="completed"),
                                     self.line("record_unknown", 1, "interrupted", "interrupted")], session=2)
        self.assertFalse(controller._goes_on(state, batch, 2))


if __name__ == "__main__":
    unittest.main()
