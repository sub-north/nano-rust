# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Round rules and the tools table of a controller job (plan S2).

- A refused call that only reads or communicates (a neutral tool but the three workspace tools)
  no longer ends its batch; a refused call that changes the job still does.
- A round whose calls only read or communicate is usable; one after a round that moved nothing
  either (an unusable one, or another such round) counts as unusable, so looks cannot spin.
- A round whose only change is a save of the code the job already held is unusable:
  save_candidate says so (unchanged).
- An answer holds 24 calls.
- The tools table leaves out what the controller cannot use (charge, adopt; no role, since a
  reviewer's report comes back in its call's result), and a question to an owner who does not
  attend says that it is only recorded.
- The context names the mainline's stage and what the budget has left.
"""
import sys
import unittest
from unittest.mock import patch

import test_job_tools as tools
import test_next_loop as loop
from test_next_loop import FREEZE, MAINLINE, REASON, follow, rounds

from nanolize import effort_runner, execution, job_tools, prompts
from nanolize.job_tools import JobState, lookup, read_state
from nanolize.strategies import controller

SAVE = ("save_candidate", {"reason": "An implementation"})
# A call that only reads, once the contract is sealed (plan S8 hides get_run_state, which these tests used).
LOOK = ("get_knowledge", {"capability_id": "core", "limit": 1})


def decision(number, outcome="applied"):
    return {"kind": "decision", "session": 1, "outcome": outcome, "result": {"round": number, "outcome": outcome}}


def line(tool, number, index=0, status="ok", outcome="done", **result):
    return {**tools.op(tool, outcome, status=status, **result), "ref": {"round": number, "index": index}}


class BatchTests(loop.Loop, unittest.TestCase):
    def test_a_refused_call_that_only_reads_does_not_end_its_batch(self):
        result = self.drive(rounds(
            [("get_knowledge", {"capability_id": "core"}), *[(name, {}) for name in FREEZE]],  # no knowledge yet
            [(*LOOK, "look-1"), ("capture_baseline", {}, "look-1")],  # the id is taken below
            [("run_agent", {"role": "implement"}, "look-1"), LOOK, SAVE]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        ran = lambda number: [(entry["tool"], entry["status"]) for entry in self.ops()  # noqa: E731
                              if (entry.get("ref") or {}).get("round") == number]
        self.assertEqual(ran(1), [("get_knowledge", "blocked"), *[(name, "ok") for name in FREEZE]])
        self.assertIn("no frozen knowledge yet", self.contexts[1]["last_results"][0]["result"]["reason"])
        # Two calls of one answer never share an id: the second is invalid, the first ran under it.
        self.assertEqual(ran(2), [("get_knowledge", "ok"), ("capture_baseline", "invalid")])
        self.assertIn("request_id look-1 names an earlier call of this answer", self.ops("decision")[1]["result"]["errors"][0])
        # A request id that names another call is refused for a call that changes the job: it ends the batch.
        self.assertEqual(ran(3), [("run_agent", "invalid"), ("get_knowledge", "skipped"),
                                  ("save_candidate", "skipped")])
        self.assertEqual(self.outcomes()[:3], ["applied", "applied", "applied"])

    def test_a_refused_question_or_query_lets_the_calls_after_it_run(self):
        result = self.drive(rounds(
            [(name, {}) for name in FREEZE],
            # A look under an id that names another call is invalid; the author call after it runs.
            [("create_workspace", {}, "taken")],
            [("cancel_operation", {"operation_id": "x y"}), (*LOOK, "taken"),
             ("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        third = [(entry["tool"], entry["status"]) for entry in self.ops() if (entry.get("ref") or {}).get("round") == 3]
        self.assertEqual(third, [("cancel_operation", "blocked"), ("get_knowledge", "invalid"), ("run_agent", "ok"),
                                 ("save_candidate", "ok"), ("compare_behavior", "ok")])
        # The round moved the job: usable, so the next round was asked and saw every result.
        self.assertEqual([item["status"] for item in self.contexts[3]["last_results"]],
                         ["blocked", "invalid", "ok", "ok", "ok"])

    def test_a_refused_call_that_changes_the_job_still_ends_its_batch(self):
        self.drive(rounds([(name, {}) for name in FREEZE],
                          [LOOK, ("deliver", REASON), ("run_agent", {"role": "implement"}), LOOK]))
        second = [(entry["tool"], entry["status"]) for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual(second, [("get_knowledge", "ok"), ("deliver", "blocked"), ("run_agent", "skipped"),
                                  ("get_knowledge", "skipped")])
        state = read_state(self.config)
        self.assertTrue(controller._unusable(state, self.ops("decision")[1]["result"]))  # its first such call was refused

    def test_an_answer_holds_twenty_four_calls(self):
        schema = controller.answer_schema()
        self.assertEqual((controller.MAX_CALLS, schema["properties"]["calls"]["maxItems"]), (24, 24))
        call = {name: None for name in schema["properties"]["calls"]["items"]["required"]}
        answer = {name: None for name in schema["required"]}

        def calls(count):
            return {**answer, "calls": [{**call, "tool": "get_knowledge", "arguments_json": "{}"}] * count,
                    "reason": "looks"}
        effort_runner._validate(calls(24), schema)
        with self.assertRaisesRegex(ValueError, r"\(25 items; (1 to|at most) 24\)"):
            effort_runner._validate(calls(25), schema)
        self.assertIn("calls (1 to 24" if schema["properties"]["calls"]["minItems"] else "calls (0 to 24",
                      controller.ANSWER_FORM)
        self.assertEqual(len(controller.parse([{"tool": "get_knowledge", "arguments_json": "{}"}] * 24)[0]), 24)


class UnusableTests(unittest.TestCase):
    """controller._unusable and admission on rounds made of journal lines."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32,
              "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}

    def state(self, decisions, ops, session=1):
        return JobState(self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                        tuple(ops), tuple(ops), session, tuple(decisions))

    def failures(self, rounds_, ops, max_failures=3):
        """admission's verdict on rounds ``rounds_`` (their outcomes) whose calls are ``ops``."""
        config = {**self.CONFIG, "strategy": {**self.CONFIG["strategy"], "max_failures": max_failures}}
        decisions = [{**decision(number, outcome), "result": {**decision(number, outcome)["result"], "duration_seconds": 1,
                                                              "tokens": 1}} for number, outcome in enumerate(rounds_, 1)]
        # The rounds came after the job's first full comparison (tools.COMPARED): no round is held before it.
        state = JobState(config, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                         tuple(ops), (tools.COMPARED, *ops), 1, tuple(decisions))
        with patch.object(controller, "_seconds_left", return_value=3600):
            return controller.admission(state)[0]

    def test_a_round_of_looks_is_usable_once_and_each_one_after_it_counts_as_a_failure(self):
        moved, looked = line("run_agent", 1, outcome="completed"), line("get_run_state", 2, outcome="ok")
        state = self.state([decision(1), decision(2)], [moved, looked])
        self.assertEqual([controller._effect(state, entry["result"]) for entry in state.decisions], ["moved", "looked"])
        self.assertFalse(controller._unusable(state, state.decisions[1]["result"]))
        again = [moved, looked, line("evaluate_acceptance", 3, outcome="incomplete"),
                 line("get_knowledge", 4, status="blocked", outcome="blocked")]
        state = self.state([decision(number) for number in (1, 2, 3, 4)], again)
        self.assertEqual([controller._unusable(state, entry["result"]) for entry in state.decisions],
                         [False, False, True, True])
        self.assertIsNone(self.failures(["applied"] * 3, again[:3]))  # one failure in a row
        self.assertEqual(self.failures(["applied"] * 4, again, max_failures=2), "disabled")
        # A round that moves the job ends the series: the next round of looks is usable again.
        back = [*again, line("save_candidate", 5), line("get_run_state", 6, outcome="ok")]
        state = self.state([decision(number) for number in range(1, 7)], back)
        self.assertEqual([controller._unusable(state, entry["result"]) for entry in state.decisions],
                         [False, False, True, True, False, False])

    def test_a_round_of_looks_after_a_round_without_a_usable_answer_counts_as_a_failure(self):
        # Kept from before: looks after a round that moved nothing never break a series of failures.
        looked = line("get_run_state", 3, outcome="ok")
        self.assertEqual(self.failures(["invalid", "unavailable", "applied"], [looked]), "disabled")
        state = self.state([decision(1, "invalid"), decision(2)], [line("get_run_state", 2, outcome="ok")])
        self.assertTrue(controller._unusable(state, state.decisions[1]["result"]))
        # The first round of a launch may look: a round of an earlier launch is not before it.
        earlier = {**decision(1, "invalid"), "session": 0}
        state = self.state([earlier, decision(2)], [line("get_run_state", 2, outcome="ok")])
        self.assertFalse(controller._unusable(state, state.decisions[1]["result"]))

    def test_the_first_call_that_changes_the_job_decides_whether_a_round_was_refused(self):
        refused = [line("get_knowledge", 1, 0, "blocked", "blocked"), line("deliver", 1, 1, "blocked", "blocked"),
                   line("run_agent", 1, 2, "skipped", "skipped")]
        self.assertEqual(controller._effect(self.state([decision(1)], refused), decision(1)["result"]), "refused")
        moved = [line("get_knowledge", 1, 0, "blocked", "blocked"), line("run_agent", 1, 1, outcome="completed"),
                 line("deliver", 1, 2, "blocked", "blocked")]
        self.assertEqual(controller._effect(self.state([decision(1)], moved), decision(1)["result"]), "moved")
        replayed = [line("create_workspace", 1, 0, "skipped", "skipped")]  # a request the journal holds runs nothing
        self.assertEqual(controller._effect(self.state([decision(1)], replayed), decision(1)["result"]), "refused")
        workspace = [line("create_implementation_workspace", 1, outcome="created")]  # neutral, and it moves the job
        self.assertEqual(controller._effect(self.state([decision(1)], workspace), decision(1)["result"]), "moved")

    def test_a_round_whose_only_change_is_an_unchanged_save_is_unusable(self):
        same = [line("get_run_state", 1, 0, outcome="ok"), line("save_candidate", 1, 1, unchanged=True)]
        self.assertTrue(controller._unusable(self.state([decision(1)], same), decision(1)["result"]))
        new = [line("save_candidate", 1, 0, unchanged=False)]
        self.assertFalse(controller._unusable(self.state([decision(1)], new), decision(1)["result"]))
        both = [line("save_candidate", 1, 0, unchanged=True), line("compare_behavior", 1, 1, outcome="checks_passed")]
        self.assertFalse(controller._unusable(self.state([decision(1)], both), decision(1)["result"]))
        restored = [line("restore_candidate", 1, 0)]  # a restore of the same files is a choice, not a save of nothing
        self.assertFalse(controller._unusable(self.state([decision(1)], restored), decision(1)["result"]))

    def test_a_delegated_save_of_unchanged_code_counts_as_the_same_save_made_by_a_call(self):
        # Review: a look whose delegation's only step was a save of the code the job held read as a round of looks
        # (usable once), where the same look and save as calls is unusable (decision 8): the rule now holds wherever
        # the save was made. A delegated step that moved the job still makes the round usable (decision 30).
        record = {**decision(1)["result"], "calls": [{"tool": "get_knowledge"}],
                  "follow": {"until": "rewrite", "max_steps": None}}
        entry = {**decision(1), "result": record}
        look = line("get_knowledge", 1, 0, outcome="ok")

        def delegated(tool, number, outcome="done", **result):
            return {**tools.op(tool, outcome, **result), "ref": {"round": 1, "follow": number}}
        cases = {"delegated": [look, delegated("save_candidate", 1, unchanged=True)],
                 "called": [look, line("save_candidate", 1, 1, unchanged=True)],
                 "then moved": [look, delegated("save_candidate", 1, unchanged=True),
                                delegated("compare_behavior", 2, "checks_passed")],
                 "no step": [look]}
        found = {name: (controller._effect(self.state([entry], ops), record),
                        controller._unusable(self.state([entry], ops), record)) for name, ops in cases.items()}
        self.assertEqual(found, {"delegated": ("unchanged", True), "called": ("unchanged", True),
                                 "then moved": ("moved", False), "no step": ("looked", False)})


class UnchangedSaveTests(loop.Loop, unittest.TestCase):
    def test_save_candidate_says_whether_it_saved_the_code_the_job_held(self):
        result = self.drive(rounds([(name, {}) for name in FREEZE], [("run_agent", {"role": "implement"}), SAVE],
                                   [SAVE], [SAVE, ("compare_behavior", {})]), max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        saves = [entry for entry in self.ops() if entry["tool"] == "save_candidate"]
        self.assertEqual([(entry["ref"]["round"], entry["result"]["candidate_id"], entry["result"]["unchanged"])
                          for entry in saves], [(2, "candidate-1", False), (3, "candidate-2", True),
                                                (4, "candidate-3", True)])
        state = read_state(self.config)
        rounds_ = {entry["result"]["round"]: entry["result"] for entry in self.ops("decision")}
        self.assertEqual([controller._effect(state, rounds_[number]) for number in (2, 3, 4)],
                         ["moved", "unchanged", "moved"])
        self.assertTrue(controller._unusable(state, rounds_[3]))


class ToolTableTests(loop.Loop, unittest.TestCase):
    def test_the_table_leaves_out_what_the_controller_cannot_use(self):
        table = {spec.name: controller._definition(spec) for spec in job_tools.tools()}
        self.assertNotIn("charge", table["run_agent"]["params"])
        # Every role: a reviewer's report comes back in its call's result, so the role is no longer left out.
        self.assertEqual(table["run_agent"]["params"]["role"]["enum"], ["implement", "repair", "optimize", "reviewer"])
        requests = table["run_workspace_agents"]["params"]["requests"]["items"]["properties"]
        self.assertEqual(requests["role"]["enum"], ["implement", "repair", "optimize", "reviewer"])
        self.assertNotIn("adopt", table["deliver"]["params"])
        self.assertNotIn("adopt", table["evaluate_acceptance"]["params"])
        self.assertFalse(any("note" in item for item in table.values()))  # an attended job's
        # The registry keeps every option: the fixed strategy and the owner's calls use them.
        self.assertIn("reviewer", lookup("run_agent").params["properties"]["role"]["enum"])
        self.assertIn("charge", lookup("run_agent").params["properties"])
        self.assertIn("adopt", lookup("deliver").params["properties"])
        # A call that still names charge or adopt is invalid when the answer is read (decision 29,
        # test_flexible_hidden); one of the reviewer role runs.
        calls, _, errors = controller.parse([{"tool": "run_agent", "arguments_json": '{"role": "reviewer"}'},
                                             {"tool": "run_agent", "arguments_json": '{"charge": "after"}'}])
        self.assertEqual((calls, errors), ([{"tool": "run_agent", "params": {"role": "reviewer"}}],
                                           ["call 2 (run_agent): parameter charge is " + controller.CONCEALED["charge"]]))

    def test_a_question_to_an_owner_who_does_not_attend_says_it_is_only_recorded(self):
        self.drive(rounds([(name, {}) for name in FREEZE], then=lambda context: None), policy={"max_failures": 1})
        noted = {item["name"]: item.get("note") for item in self.contexts[0]["tools"]}
        self.assertEqual({name for name, note in noted.items() if note == controller.UNATTENDED},
                         {"request_clarification", "request_revision"})
        self.assertIn("only recorded", controller.UNATTENDED)
        self.setUp()
        self.drive(rounds([(name, {}) for name in FREEZE], then=lambda context: None),
                   policy={"max_failures": 1, "owner_attends": True})
        self.assertFalse(any(item.get("note") == controller.UNATTENDED for item in self.contexts[0]["tools"]))

    def test_a_job_without_owner_delivery_checks_says_that_run_checks_has_nothing_to_run(self):
        # A run on tqdm: the owner had configured no delivery check, the context did not say so, and the
        # controller planned run_checks before each delivery. It came back not_run (not_configured), once after
        # taking the place of a call that mattered. The context now counts the owner's checks and the table
        # says on the tool that it has nothing to run by itself.
        self.drive(rounds([(name, {}) for name in FREEZE], then=lambda context: None), policy={"max_failures": 1})
        context = self.contexts[0]
        self.assertEqual((context["job"]["delivery_checks"], context["job"]["installation_checks"]), (0, 0))
        noted = {item["name"]: item.get("note") for item in context["tools"]}
        self.assertEqual(noted["run_checks"], controller.NO_DELIVERY_CHECKS)
        self.assertEqual([name for name, note in noted.items() if note == controller.NO_DELIVERY_CHECKS], ["run_checks"])
        for word in ("job.delivery_checks is 0", "not_run", "check_names"):
            self.assertIn(word, controller.NO_DELIVERY_CHECKS)
        self.assertIn("job.delivery_checks says how many there are", prompts.text("controller.guide"))
        # A job whose owner configured some: they are counted, and the tool carries no note.
        self.setUp()
        passing = [sys.executable, "-c", "pass"]
        self.drive(rounds([(name, {}) for name in FREEZE], then=lambda context: None), policy={"max_failures": 1},
                   candidate_checks=[{"name": "gate", "argv": passing}, {"name": "second gate", "argv": passing}])
        context = self.contexts[0]
        self.assertEqual(context["job"]["delivery_checks"], 2)
        self.assertNotIn("note", next(item for item in context["tools"] if item["name"] == "run_checks"))
        # The table's own form: the note is the job's, never the tool's.
        self.assertNotIn("note", controller._definition(lookup("run_checks")))
        self.assertEqual(controller._definition(lookup("run_checks"), checked=False)["note"], controller.NO_DELIVERY_CHECKS)


class ContextTests(loop.Loop, unittest.TestCase):
    def test_the_context_names_the_stage_and_what_the_budget_has_left(self):
        result = self.drive(follow, max_attempts=2, max_optimization_attempts=1, max_total_tokens=10 ** 6)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        stages = [(context["advice"]["step"]["tool"], context["stage"]) for context in self.contexts]
        self.assertEqual(stages, [*[(name, "freeze") for name in MAINLINE], ("run_agent", "rewrite"),
                                  ("save_candidate", "rewrite"), ("compare_behavior", "verify"),
                                  ("select_candidate", "rewrite"), ("deliver", "deliver")])
        budgets = [context["budget"] for context in self.contexts]
        self.assertEqual({key for budget in budgets for key in budget},
                         {"rounds_used", "max_rounds", "seconds_for_this_round", "tokens_used", "max_total_tokens",
                          "author_attempts_left", "behavior_repairs_left", "optimization_attempts_left"})
        self.assertEqual({budget["max_total_tokens"] for budget in budgets}, {10 ** 6})
        # Each answered round reported 10 tokens (the fixture's author reports none).
        self.assertEqual([budget["tokens_used"] for budget in budgets], [10 * number for number in range(len(budgets))])
        author = len(MAINLINE)  # the round that called the author; the next one saw the attempt spent
        self.assertEqual([budget["author_attempts_left"] for budget in budgets],
                         [2] * (author + 1) + [1] * (len(budgets) - author - 1))
        self.assertEqual({budget["optimization_attempts_left"] for budget in budgets}, {1})
        self.assertEqual(budgets[-1]["tokens_used"], execution._tokens_used(self.config) - 10)  # before its own answer

    def test_a_stop_has_no_stage_and_an_unbounded_budget_says_null(self):
        state = loop.tools.state("edited", 1, config={"job_dir": "/nonexistent", "job_id": "a" * 32,
                                                       "max_attempts": None})
        from nanolize.strategies import DONE, Stop
        self.assertIsNone(controller._stage(state, Stop(execution.BaselineUnusable("x"), overridable=True)))
        self.assertIsNone(controller._stage(state, DONE))
        self.assertEqual(controller._stage(loop.tools.state(), Stop(execution.BaselineUnusable("x"))), "freeze")
        with patch.object(execution, "_tokens_used", return_value=0):
            spare = controller._spare(state)
        self.assertEqual(spare, {"tokens_used": 0, "max_total_tokens": None, "author_attempts_left": None,
                                 "behavior_repairs_left": 6, "optimization_attempts_left": 0})


if __name__ == "__main__":
    unittest.main()
