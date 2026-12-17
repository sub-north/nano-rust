# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller does not see (plan S8; the owner's decisions 29 and 30).

- The registry's tools whose answers a round already holds, or that another tool's result now stands
  for (controller.HIDDEN_TOOLS: the five state and history queries, measure_code, audit_coverage,
  evaluate_acceptance, run_benchmark and the two steps of a pair, which
  its mainline takes by itself), are in neither the controller's
  tools table nor its answer schema, and an answer that calls one has that call invalid, with where
  the same is now. No setting of the owner's shows more tools: controller_policy task_trials is refused.
  One job has another table: the draft job of a pair in parallel mode, which holds rounds, is shown
  finish_draft and not the two tools every draft job refuses (select_candidate, deliver), nor
  compare_performance, which has no contract to measure against there.
- A call that names what the tools table leaves out of a tool (charge, adopt) is invalid when the
  answer is read (29). The reviewer role was left out the same way while no tool returned a
  reviewer's report; the call's result now carries it (review), so the table shows the role and a
  call of it runs, in run_agent and in each request of run_workspace_agents.
- A round with calls whose delegation then took a step that changed the job is usable (30).
- The context says what evaluate_acceptance said (decision 47): its acceptance summary names the
  checks that are no criterion or that the owner declared unstable, with why, and the baseline
  problems' texts.
- What a controller reads names the file or the context field that replaces a hidden tool, while
  the owner's texts keep the tool; the owner still calls every tool (MCP job_operation, job-call),
  and the run page shows those calls.
"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
import test_next_loop as loop
from test_next_loop import FREEZE, REASON, follow, rounds

from nanolize import cli, controller_memory, execution, job_tools, mcp_server, prompts, run_flow, runner_trial
from nanolize.job_tools import JobState, acceptance, begin_session, freeze, invoke, read_journal, read_state, recorded
from nanolize.job_tools import pair as pair_tools
from nanolize.strategies import Step, advice, controller

FROZEN = [(name, {}) for name in FREEZE]
SAVE = ("save_candidate", {"reason": "An implementation"})
# A call of each hidden tool with parameters its own schema takes: only its being hidden refuses it.
CALLS = {"get_run_state": {}, "get_operation_status": {"operation_id": "op-1"}, "get_operation_history": {"limit": 5},
         "get_feedback_history": {}, "get_workspace_status": {}, "measure_code": {}, "audit_coverage": {},
         "evaluate_acceptance": {}, "run_benchmark": {"check_names": ["check-1"]},
         "import_draft": {}, "finish_draft": {}}
# The task-trial tools: no job has them, whoever calls and whatever its owner's settings say.
TASK_TRIALS = ("design_tasks", "save_task_suite", "run_task_trial", "grade_task_trial", "compare_task_trials")


def receipt(*calls, follow=None):
    """A round's receipt whose answer holds ``calls`` ((tool, params)) and ``follow``."""
    return {"status": "completed", "usage": {"total_tokens": 10},
            "result": {"calls": [{"tool": tool, "arguments_json": json.dumps(params), "request_id": None,
                                  "background": None, "when": None} for tool, params in calls],
                       "reason": "test", "follow": follow}}


def refused(name):
    """What parse says of a call of the hidden tool ``name``."""
    return name + " is not in your tools table: " + controller.HIDDEN_TOOLS[name]


def enum(schema):
    return schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"]


class TableTests(unittest.TestCase):
    def test_eleven_tools_are_hidden_and_each_says_where_the_same_is_now(self):
        self.assertEqual(sorted(controller.HIDDEN_TOOLS), sorted(CALLS))
        self.assertEqual(len(CALLS), 11)
        # The tools every job has: one that belongs to a switch of the owner's (compare_performance) is shown to
        # the jobs that have the switch on, hidden tools or not.
        registry = [spec.name for spec in job_tools.tools() if job_tools.offered(spec, None)]
        self.assertTrue(set(CALLS) <= set(registry))  # the registry keeps every one
        self.assertEqual([spec.name for spec in controller.visible_tools()],
                         [name for name in registry if name not in CALLS])
        self.assertEqual(enum(controller.answer_schema()), sorted(name for name in registry if name not in CALLS))
        judged = {"performance": {}}
        self.assertEqual([spec.name for spec in controller.visible_tools(config=judged)],
                         [spec.name for spec in job_tools.tools() if spec.name not in CALLS])
        self.assertEqual(sorted(set(enum(controller.answer_schema(config=judged))) - set(enum(controller.answer_schema()))),
                         ["compare_performance"])
        # 40 tools are registered: a controller sees 28 of them, and 29 in a job with performance acceptance.
        self.assertEqual((len(job_tools.tools()), len(controller.visible_tools()),
                          len(controller.visible_tools(judged))), (40, 28, 29))
        # In the words of the plan's table (S8): the round's context and the workspace's files, or what replaces it.
        where = controller.HIDDEN_TOOLS
        self.assertTrue(all("context" in where[name] for name in ("get_run_state", "get_operation_status",
                                                                  "get_operation_history", "get_feedback_history",
                                                                  "get_workspace_status")))
        self.assertTrue(all("history.jsonl" in where[name] for name in ("get_operation_status", "get_operation_history",
                                                                        "get_workspace_status")))
        self.assertIn("issues.jsonl", where["get_feedback_history"])
        # The fields S7 returns: compare_behavior's size, capture_baseline's usable, problems, leaves without a valid
        # test and knockouts not evaluated, seal_contract's caps, the context's acceptance, run_checks' timing.
        self.assertTrue(all(word in where["measure_code"] for word in ("compare_behavior", "(size")))
        self.assertTrue(all(word in where["audit_coverage"] for word in (
            "capture_baseline", "usable", "problems", "leaves_without_valid_test", "knockouts_not_evaluated",
            "seal_contract", "caps")))
        self.assertTrue(all(word in where["evaluate_acceptance"] for word in (
            "context's acceptance", "not_criteria", "known_unstable", "best_reachable", "deliver(reason, require)")))
        self.assertIn("run_checks(check_names, timing=true)", where["run_benchmark"])
        self.assertTrue(all(len("call 24 (" + name + "): " + refused(name)) < 340 for name in where))  # parse keeps 300
        # The table names no tool it leaves out; the guide may say of the two steps of a pair that the mainline
        # takes them, and names no other tool the table leaves out.
        table = json.dumps([controller._definition(spec, False) for spec in controller.visible_tools()])
        guide = prompts.text("controller.guide")
        self.assertEqual([name for name in CALLS if name in table], [])
        self.assertEqual([name for name in CALLS if name in guide and name not in ("import_draft", "finish_draft")], [])

    def test_no_job_has_a_task_trial_tool_and_the_setting_task_trials_is_refused(self):
        self.assertEqual([name for name in TASK_TRIALS if job_tools.lookup(name) is not None], [])
        self.assertFalse(set(TASK_TRIALS) & ({spec.name for spec in job_tools.tools()} | set(controller.HIDDEN_TOOLS)
                                             | set(controller.REFERABLE) | set(enum(controller.answer_schema()))))
        self.assertFalse(hasattr(controller, "TASK_TRIALS"))
        # The tools a controller sees depend on its job's configuration alone, not on a setting of its strategy that
        # shows more tools (the one case that differs is a pair's draft job in parallel mode, below).
        for config in (None, {}, {"strategy": controller.normalize_policy({}, ("codex",))}):
            self.assertEqual(controller.hidden_tools(config), controller.HIDDEN_TOOLS)
        self.assertNotIn("task_trials", controller.normalize_policy({}, ("codex",)))
        for value in (True, False):
            with self.assertRaisesRegex(ValueError, "Unknown controller_policy settings: task_trials"):
                controller.normalize_policy({"task_trials": value}, ("codex",))
        # Nothing the owner reads about the settings names it.
        self.assertNotIn("task_trials", mcp_server.start_execution_review.__doc__)
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit):
            cli.main(["review", "--help"])
        self.assertNotIn("task_trials", " ".join(output.getvalue().split()))

    def test_only_the_draft_job_of_a_pair_in_parallel_mode_has_another_table(self):
        """hidden_tools(config) by the job's part in a pair and its owner's parallel mode. A draft job holds rounds
        only in that mode (controller.admission), and there the end of the job is its agent's decision while the two
        tools every draft job refuses (job_tools.pair.DRAFT_REFUSES) are left out of what it is shown."""
        on = {"name": "controller", "parallel": {**controller.PARALLEL, "enabled": True}}
        off = {"name": "controller", "parallel": dict(controller.PARALLEL)}
        job = lambda role, strategy: {"strategy": strategy, **({"pair": {"role": role}} if role else {})}
        # Any job (no configuration), a single job and a main job in parallel mode, and a draft job without the mode
        # (off, or saved without the setting): every one of HIDDEN_TOOLS, with its own words.
        for config in (None, job(None, on), job("main", on), job("draft", off), job("draft", {"name": "controller"})):
            with self.subTest(config=config):
                self.assertEqual(controller.hidden_tools(config), controller.HIDDEN_TOOLS)
                self.assertEqual(len(controller.visible_tools(config)), 28)
        # A draft job in parallel mode: finish_draft is shown, and select_candidate and deliver are not. Nor is
        # compare_performance, which a job has where its owner turned performance acceptance on: a draft job
        # freezes no benchmark to measure against.
        draft, delivery = job("draft", on), ("select_candidate", "deliver")
        hidden = controller.hidden_tools(draft)
        self.assertEqual(hidden, {**{name: where for name, where in controller.HIDDEN_TOOLS.items()
                                     if name != "finish_draft"}, **dict.fromkeys(delivery, controller.NOT_IN_A_DRAFT),
                                  "compare_performance": controller.NOT_MEASURED_IN_A_DRAFT})
        self.assertEqual(set(delivery), set(pair_tools.DRAFT_REFUSES))
        shown, everywhere = ([spec.name for spec in controller.visible_tools(config)] for config in (draft, None))
        self.assertEqual((len(shown), set(shown) - set(everywhere), set(everywhere) - set(shown)),
                         (27, {"finish_draft"}, set(delivery)))
        self.assertEqual(enum(controller.answer_schema(draft)), sorted(shown))
        # With performance acceptance on, the same 27: every other job with it sees 29, compare_performance among them.
        judged = lambda config: {**(config or {}), "performance": {}}
        self.assertEqual([spec.name for spec in controller.visible_tools(judged(draft))], shown)
        for config in (None, job(None, on), job("main", on), job("draft", off), job("draft", {"name": "controller"})):
            with self.subTest(judged=config):
                names = [spec.name for spec in controller.visible_tools(judged(config))]
                self.assertEqual((len(names), set(names) - set(everywhere)), (29, {"compare_performance"}))
                self.assertEqual(controller.hidden_tools(judged(config)), controller.HIDDEN_TOOLS)
        _, dropped, errors = controller.parse([{"tool": "compare_performance", "arguments_json": "{}"}], judged(draft))
        self.assertEqual((dropped[0]["status"], errors), ("invalid", [
            "call 1 (compare_performance): compare_performance is not in your tools table: "
            + controller.NOT_MEASURED_IN_A_DRAFT]))
        self.assertIn("its main job measures the candidate it imports", controller.NOT_MEASURED_IN_A_DRAFT)
        # Without the owner's setting no job has the tool, a draft job like any other.
        self.assertEqual(controller.parse([{"tool": "compare_performance", "arguments_json": "{}"}], draft)[2],
                         ["call 1 (compare_performance): unknown tool"])
        # A call of one of the two is invalid there, and says whole why (parse keeps 300 characters of a reason) and
        # what ends the job instead.
        for name in delivery:
            _, dropped, errors = controller.parse([{"tool": name, "arguments_json": "{}"}], draft)
            self.assertEqual((dropped[0]["status"], errors), ("invalid", [
                "call 1 (" + name + "): " + name + " is not in your tools table: " + controller.NOT_IN_A_DRAFT]))
        self.assertIn("finish_draft ends this job and hands the candidate over", controller.NOT_IN_A_DRAFT)
        self.assertEqual(controller.parse([{"tool": "finish_draft", "arguments_json": "{}"}], draft)[1], [])
        # The same call in any other job: the tool is its mainline's.
        self.assertEqual(controller.parse([{"tool": "finish_draft", "arguments_json": "{}"}], job("draft", off))[2],
                         ["call 1 (finish_draft): " + refused("finish_draft")])

    def test_a_call_of_a_hidden_tool_is_invalid_with_where_the_same_is_now(self):
        for name, params in CALLS.items():
            with self.subTest(tool=name):
                call = {"tool": name, "arguments_json": json.dumps(params)}
                runnable, dropped, errors = controller.parse([call])
                self.assertEqual((runnable, errors), ([], ["call 1 (" + name + "): " + refused(name)]))
                self.assertEqual(dropped, [{"tool": name, "status": "invalid", "reason": errors[0]}])
        # Later in an answer: the calls before it run, it is invalid and the rest are skipped (the invalid-call path).
        runnable, dropped, errors = controller.parse([
            {"tool": "compare_behavior", "arguments_json": "{}"}, {"tool": "measure_code", "arguments_json": "{}"},
            {"tool": "deliver", "arguments_json": json.dumps(REASON)}])
        self.assertEqual([call["tool"] for call in runnable], ["compare_behavior"])
        self.assertEqual([(item["tool"], item["status"]) for item in dropped], [("measure_code", "invalid"),
                                                                              ("deliver", "skipped")])
        self.assertEqual(errors, ["call 2 (measure_code): " + refused("measure_code")])
        # A reference to a hidden call's field is never reached: that call is invalid itself.
        _, dropped, _ = controller.parse([{"tool": "run_benchmark", "arguments_json": '{"check_names": ["check-1"]}'},
                                          {"tool": "flag_check", "arguments_json": json.dumps(
                                              {"check": "check-1", "reason": "r", "evidence": ["$1.artifact"]})}])
        self.assertEqual([item["status"] for item in dropped], ["invalid", "invalid"])
        self.assertNotIn("run_benchmark", controller.REFERABLE)
        # A call of a tool no job has is an unknown tool: nothing is hidden behind it, so nothing says where to look.
        for name in TASK_TRIALS:
            wrong = "call 1 (" + name + "): unknown tool"
            self.assertEqual(controller.parse([{"tool": name, "arguments_json": "{}"}]),
                             ([], [{"tool": name, "status": "invalid", "reason": wrong}], [wrong]))

    def test_the_trial_answers_with_a_tool_the_controller_sees(self):
        self.assertNotIn(runner_trial.TOOL, controller.HIDDEN_TOOLS)
        self.assertIn(runner_trial.TOOL, enum(controller.answer_schema()))
        self.assertIn('tool "' + runner_trial.TOOL + '"', runner_trial.controller_prompt())


class ConcealedTests(unittest.TestCase):
    """Decision 29: what the tools table leaves out of a tool is refused when the answer is read."""

    def errors(self, tool, params):
        return controller.parse([{"tool": tool, "arguments_json": json.dumps(params)}])[2]

    def test_charge_and_adopt_are_refused_with_why_and_the_reviewer_role_is_taken(self):
        for value in ("before", "after"):
            self.assertEqual(self.errors("run_agent", {"role": "implement", "charge": value}),
                             ["call 1 (run_agent): parameter charge is " + controller.CONCEALED["charge"]])
        for value in (False, True):
            self.assertEqual(self.errors("deliver", {**REASON, "adopt": value}),
                             ["call 1 (deliver): parameter adopt is " + controller.CONCEALED["adopt"]])
        # evaluate_acceptance is hidden itself: that is what its call is refused for.
        self.assertEqual(self.errors("evaluate_acceptance", {"adopt": True}),
                         ["call 1 (evaluate_acceptance): " + refused("evaluate_acceptance")])
        # No role is left out: a reviewer's report comes back in its call's result, so the role is called as any other.
        self.assertEqual((controller.HIDDEN_ROLES, "reviewer" in controller.CONCEALED), ((), False))
        self.assertEqual(self.errors("run_agent", {"role": "reviewer"}), [])
        requests = [{"workspace_id": "first"}, {"workspace_id": "second", "role": "reviewer"}]
        self.assertEqual(self.errors("run_workspace_agents", {"requests": requests, "max_parallel": 2}), [])
        # What the table shows still parses: the other roles, a delivery's require, no charge.
        for tool, params in (("run_agent", {"role": "repair"}), ("deliver", {**REASON, "require": "best_reachable"}),
                             ("run_workspace_agents", {"requests": [{"workspace_id": "first", "role": "optimize"}]})):
            self.assertEqual(self.errors(tool, params), [], tool)
        # The registry keeps them: the fixed strategy and the owner's calls take them.
        self.assertIn("reviewer", job_tools.lookup("run_agent").params["properties"]["role"]["enum"])
        self.assertIn("charge", job_tools.lookup("run_agent").params["properties"])
        self.assertIn("adopt", job_tools.lookup("deliver").params["properties"])

    def test_a_refused_parameter_names_only_the_parameters_the_table_shows(self):
        # Review: an unknown parameter's refusal listed the registry's parameters, charge and adopt among them, which
        # the table leaves out and parse refuses: a misspelled require sent the controller on to adopt, and the
        # correction or the round was spent on a second refusal.
        for tool, params, unknown in (("deliver", {**REASON, "requir": "best_reachable"}, "requir"),
                                      ("run_agent", {"role": "repair", "instruction": "Fix it"}, "instruction")):
            shown = sorted(controller._definition(job_tools.lookup(tool))["params"])
            self.assertNotIn("charge" if tool == "run_agent" else "adopt", shown)
            self.assertEqual(self.errors(tool, params), ["call 1 (" + tool + "): unknown parameter " + unknown
                                                         + " (parameters: " + ", ".join(shown) + ")"])
        # A tool the table shows whole is named whole, as before.
        self.assertEqual(self.errors("save_candidate", {"reason": "r", "depth": 1}),
                         ["call 1 (save_candidate): unknown parameter depth (parameters: reason, restore_drafts)"])


class RoundTests(loop.Loop, unittest.TestCase):
    def drive_receipts(self, answer, **options):
        """A job whose agent's receipt for each round is ``answer(context)``; returns the schema of each answer."""
        schemas = []

        def run(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            self.contexts.append(json.loads((Path(workspace) / "context.json").read_text()))
            schemas.append(schema)
            return answer(self.contexts[-1])
        self.submit(**options)
        with patch("nanolize.effort_runner.run_agent", side_effect=run):
            execution._pipeline(self.config)
        return schemas

    def lines(self, number):
        return [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number]

    def test_a_round_sees_no_hidden_tool_and_its_call_of_one_is_corrected_or_invalid(self):
        def answer(context):
            if context["round"] == 1:  # refused before any call ran: once more, in the same round
                return [("get_run_state", {})] if self.correcting is None else FROZEN
            if context["round"] == 2:
                return [("run_agent", {"role": "implement"}), SAVE, ("measure_code", {}), ("compare_behavior", {})]
            return follow(context)
        result = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        for context in self.contexts:
            self.assertEqual([item["name"] for item in context["tools"]],
                             [spec.name for spec in controller.visible_tools()])
        first = self.ops("decision")[0]["result"]
        self.assertEqual(first["correction"]["errors"], ["call 1 (get_run_state): " + refused("get_run_state")])
        self.assertIn(refused("get_run_state"), self.asked[1][2])  # the correction the agent read
        self.assertEqual([call["tool"] for call in first["calls"]], list(FREEZE))
        # Later in a batch: the calls before it ran, it has a receipt saying where to look, and the rest skipped.
        self.assertEqual([(entry["tool"], entry["status"]) for entry in self.lines(2)],
                         [("run_agent", "ok"), ("save_candidate", "ok"), ("measure_code", "invalid"),
                          ("compare_behavior", "skipped")])
        self.assertEqual(self.lines(2)[2]["result"]["reason"], "call 3 (measure_code): " + refused("measure_code"))
        shown = {item["tool"]: item for item in self.contexts[2]["last_results"]}
        self.assertEqual(shown["measure_code"]["result"]["reason"], "call 3 (measure_code): " + refused("measure_code"))
        self.assertEqual(self.contexts[2]["previous_rounds"][-1]["dropped"], [["measure_code", "invalid"],
                                                                              ["compare_behavior", "skipped"]])
        # The round moved the job (its author call and save ran): usable.
        self.assertFalse(controller._unusable(read_state(self.config), self.ops("decision")[1]["result"]))

    def test_the_reviewer_role_in_a_batch_runs_and_says_what_its_report_is(self):
        result = self.drive(rounds(FROZEN, [("run_agent", {"role": "implement"}), ("run_agent", {"role": "reviewer"}),
                                            SAVE]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([(entry["tool"], entry["status"]) for entry in self.lines(2)],
                         [("run_agent", "ok"), ("run_agent", "ok"), ("save_candidate", "ok")])
        reviewed = self.lines(2)[1]["result"]
        # The fixture's author writes no report: the result says so, which a controller could not tell before.
        self.assertEqual((reviewed["role"], reviewed["mode"], reviewed["review"]), ("reviewer", "review", {"status": "missing"}))
        self.assertEqual(self.author_calls(), 2)  # a reviewer's call is an author attempt like any other

    def test_a_round_whose_delegation_changed_the_job_is_usable_whatever_its_calls_did(self):
        # Decision 30. One unusable round disables the controller (max_failures 1). The third round only looks, after a
        # round that only looked: by its calls it is unusable, and the round after it is asked only when its
        # delegation's author call made it usable. Its batch runs to its end: one that does not (a delivery tried too
        # early and refused, say) takes no step of its delegation (decision 62, test_flexible_follow.CutShortTests).
        look = ("get_knowledge", {"capability_id": "core", "limit": 1})
        outcomes = {}
        for until in ("rewrite", "freeze"):  # freeze: the mainline's next step (the author call) is after it
            self.setUp()

            def answer(context):
                if context["round"] == 1:
                    return receipt(*FROZEN)
                if context["round"] == 2:
                    return receipt(look)
                if context["round"] == 3:
                    return receipt(look, follow={"until": until, "max_steps": 1})
                return receipt(*follow(context))
            self.drive_receipts(answer, policy={"max_failures": 1})
            state = read_state(self.config)
            third = self.ops("decision")[2]["result"]
            outcomes[until] = ([(entry["tool"], entry["status"], entry["ref"]) for entry in self.lines(3)],
                               controller._effect(state, third), controller._unusable(state, third),
                               self.outcomes()[3])
        self.assertEqual(outcomes["rewrite"], (
            [("get_knowledge", "ok", {"round": 3, "index": 0}), ("run_agent", "ok", {"round": 3, "follow": 1})],
            "moved", False, "applied"))
        # A delegation that took no step leaves the round as its calls made it: a second round of looks, unusable.
        self.assertEqual(outcomes["freeze"], ([("get_knowledge", "ok", {"round": 3, "index": 0})], "looked", True,
                                              "disabled"))

    def test_a_recorded_request_and_the_controllers_refusals_name_what_it_reads(self):
        result = self.drive(rounds([("create_workspace", {}, "env"), *FROZEN[1:]], [("create_workspace", {}, "env")]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        (skipped,) = self.lines(2)
        self.assertEqual(skipped["status"], "skipped")
        self.assertTrue(skipped["result"]["reason"].endswith("Its result is the operation's: its line in history.jsonl "
                                                             "shows it"), skipped)
        # The controller's memory names its workspace's file; an author's (and the owner's tool) the history tool.
        handoffs = [context["handoff"] for context in self.contexts if context["handoff"]]
        self.assertTrue(handoffs)
        for context in self.contexts:
            for view in (context["handoff"], context["repair_history"]):
                if view:
                    self.assertEqual((view.get("history_file"), "history_tool" in view, "filters" in view),
                                     ("issues.jsonl", False, False))
        views = controller_memory.feedback(self.config, read_state(self.config))
        self.assertEqual((views["handoff"]["history_tool"], views["repair_history"]["history_tool"],
                          views["repair_history"]["filters"]),
                         ("get_feedback_history", "get_feedback_history", ["capabilities", "issue_ids"]))


class AcceptanceTests(loop.Loop, unittest.TestCase):
    """Decision 47: why a gap is there, which evaluate_acceptance said, the context's acceptance says."""

    def test_the_summary_names_the_checks_that_are_no_criterion_or_known_unstable_and_the_problems(self):
        long = "Behavior baseline did not pass its retained checks: " + ", ".join("check-%d" % n for n in range(1, 200))
        report = {"profile": "delivery", "outcome": "incomplete", "failed": False, "binding": {"candidate": None},
                  "gaps": ["original_coverage_incomplete"],
                  "details": {"original_coverage_incomplete": {"failed": False, "closable": False, "coverage": "ready",
                                                               "baseline_problems": [long, "Short."]}},
                  "not_criteria": [{"check": "check-%d" % n, "reason": "failed_on_original"} for n in range(1, 61)],
                  "known_unstable": [{"id": "check-70", "issue_id": "verification-x", "failed": ["verification-1"],
                                      "passed": ["verification-2"], "known_unstable": True}]}
        found = acceptance.summary({}, report)
        (gap,) = found["gaps"]
        # Each problem's text as capture_baseline names it (cut), the lists of checks as long as the others.
        self.assertEqual(gap["baseline_problems"], [long[:freeze.PROBLEM_TEXT] + " ...", "Short."])
        self.assertEqual(found["not_criteria"], report["not_criteria"][:acceptance.LISTED])
        self.assertEqual(found["known_unstable"], [{"check": "check-70", "reason": acceptance.DECLARED_UNSTABLE}])
        bare = acceptance.summary({}, {**report, "not_criteria": [], "known_unstable": []})
        self.assertFalse({"not_criteria", "known_unstable"} & set(bare))  # said only when there are some

    def test_a_job_whose_original_fails_a_check_says_why_in_its_context(self):
        self.manifest["checks"][0]["argv"][-1] += "; raise SystemExit(1)"  # fails on the original: no criterion
        self.submit()
        begin_session(self.job_dir, "test")
        for name in FREEZE:
            invoke(self.config, name)
        invoke(self.config, "compare_behavior")  # the original's code, before any candidate
        state = read_state(self.config)
        with patch.object(controller, "_seconds_left", return_value=3600):
            context = controller._context(state, advice.step(state), 1, 600, None)
        summary = context["acceptance"]
        self.assertEqual(summary["not_criteria"], [{"check": "check-1", "reason": "failed_on_original"}])
        coverage = next(gap for gap in summary["gaps"] if gap["gap"] == "original_coverage_incomplete")
        sealed = next(entry for entry in self.ops() if entry["tool"] == "seal_contract")["result"]
        self.assertEqual(coverage["baseline_problems"], sealed["problems"])  # the texts, as the seal named them
        self.assertTrue(sealed["problems"])
        self.assertNotIn("task_trials", context)  # no job's context has a section of task trials


class TextTests(loop.Loop, unittest.TestCase):
    """The words a refusal or a result sends its reader to: the controller's, or anyone else's."""

    def frozen(self):
        self.submit()
        begin_session(self.job_dir, "test")
        for name in FREEZE:
            invoke(self.config, name)

    def test_a_refusal_names_the_controllers_file_or_context_field_and_the_owners_tool(self):
        self.frozen()
        calls = {"cancel_operation": [({"operation_id": "x y"}, "reason"), ({"operation_id": "op-999"}, "hint")],
                 "list_candidate_files": [({"candidate_id": "candidate-9"}, "reason")],
                 "record_unknown": [({"question": "Is it?", "evidence": ["checks-99"]}, "reason")],
                 "run_agent": [({"role": "repair", "issue_ids": ["issue-x"]}, "reason")]}
        said = {}
        for caller in (controller.CALLER, "owner"):
            for name, cases in calls.items():
                for params, key in cases:
                    said[caller, name, key] = invoke(self.config, name, params, caller=caller)[key]
        expected = {("cancel_operation", "reason"): ("history.jsonl lists them", "get_operation_history lists them"),
                    ("cancel_operation", "hint"): ("history.jsonl lists the recorded operations",
                                                   "get_operation_history lists the recorded operations"),
                    ("list_candidate_files", "reason"): ("(the context's artifact_index lists the saved candidates)",
                                                         "(get_run_state lists the saved candidates)"),
                    ("record_unknown", "reason"): ("(the context's artifact_index lists those on record)",
                                                   "(get_run_state lists the artifact index)"),
                    ("run_agent", "reason"): ("(use the ids in handoff.issues or issues.jsonl)",
                                              "(use the ids in handoff.issues or get_feedback_history)")}
        for (name, key), (mine, theirs) in expected.items():
            with self.subTest(tool=name, key=key):
                self.assertIn(mine, said[controller.CALLER, name, key])
                self.assertIn(theirs, said["owner", name, key])
                self.assertFalse(any(hidden in said[controller.CALLER, name, key] for hidden in CALLS))
        self.assertEqual(self.author_calls(), 0)  # each was refused before anything was spent

    def test_a_conflicting_request_id_names_where_the_recorded_operation_is_shown(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {"job_dir": directory, "job_id": "a" * 32, "strategy": controller.normalize_policy({}, ("codex",))}
            ended = {**tools.op("create_workspace", "error", status="error"), "id": "env", "seq": 1, "session": 1}
            state = JobState(config, None, {}, (ended,), (ended,), 1, ())
            with self.assertRaisesRegex(execution.IdempotencyConflict, "get_operation_status shows what was recorded"):
                recorded(state, "create_workspace", {}, "env")
            step = Step("create_workspace", {}, caller=controller.CALLER, ref={"round": 1, "index": 0},
                        request_id="env")
            self.assertFalse(controller._runnable(state, step))
            (line,) = read_journal(directory)
        self.assertEqual((line["status"], line["ref"]), ("invalid", {"round": 1, "index": 0}))
        self.assertIn("ended without a result (error); history.jsonl shows what was recorded", line["result"]["reason"])

    def test_the_owner_still_calls_every_hidden_tool_and_the_run_page_shows_the_calls(self):
        self.frozen()
        execution._update_public(self.job_dir, lambda record: execution._paused(record, "Paused."))  # calls by hand
        job, first = str(self.job_dir), job_tools.operation_id(self.ops()[0])
        calls = {**CALLS, "get_operation_status": {"operation_id": first}}
        results = {name: mcp_server.job_operation(job, "call", name, params, allow_execution=True)
                   for name, params in calls.items()}
        for name, result in results.items():
            self.assertNotIn("tools table", json.dumps(result), name)
            self.assertNotEqual(result.get("outcome"), "invalid", name)
        self.assertEqual(results["get_run_state"]["outcome"], "ok")
        self.assertEqual(results["get_operation_status"]["outcome"], "found")
        self.assertEqual(results["measure_code"]["outcome"], "measured")
        output = io.StringIO()  # the command line's job-call too
        with redirect_stdout(output):
            self.assertEqual(cli.main(["job-call", job, "get_feedback_history", "--allow-execution", "--json"]), 0)
        self.assertEqual(json.loads(output.getvalue())["outcome"], "page")
        by_owner = [entry["tool"] for entry in self.ops() if entry["caller"] == "owner"]  # the freeze, then these
        self.assertEqual(by_owner[len(FREEZE):], [*CALLS, "get_feedback_history"])
        steps = run_flow.job_steps({"job": {"status": "paused"}}, read_journal(self.job_dir), self.config)
        shown = [step["tool"] for step in steps if step.get("kind") == "tool" and step.get("by") == "owner"]
        self.assertEqual(shown, by_owner)


if __name__ == "__main__":
    unittest.main()
