# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance in the rounds of a controller job: what a review of the merge found untested.

Performance acceptance (a job whose owner holds its candidates to the original's performance) and the
flexible controller round with its parallel mode were written apart. Where they meet in one job, the
review of the merge examined each meeting and wrote a test for those that nothing covered:

- a condition of a later call of one answer reads the comparison's outcome, and no reference can name
  its artifact;
- a delegation goes on from a contract without a criterion and delivers with the gap, asks after an
  inconclusive comparison (and a delegated delivery waits for the measurement), and a job nobody
  answers repairs by the advice until the owner's limit;
- a candidate that a parallel group made has no measurement until it is measured itself, a speculate
  group on a slower candidate is one performance repair, and a merge with the files of a measured
  candidate keeps that measurement;
- the round's context of a job with the parallel mode and performance acceptance on has both sections
  and both lines' tools, and with one of the two off, what belongs to it is gone;
- a widened job with performance on keeps both sides' settings, and evidence that saw frozen inputs
  change calls no author for a slower candidate either.

Scripted agents and offline authors; the measurement kernel is a stand-in. No model.
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_flexible_follow as following
import test_leaf_test_design as design
import test_next_freeze as next_freeze
import test_next_loop as loop
import test_parallel_mainline as mainline
import test_performance_evidence as records
import test_performance_flexible as flexible
import test_performance_policy as policy
import test_regressions_freeze as frozen
from test_flexible_follow import delegate
from test_next_loop import MAINLINE, rounds
from test_parallel_mainline import scoped
from test_performance_flexible import CONTRACT, GAP, PASSED, SETTINGS, SLOWER, UNMEASURED

from nanolize import execution as ex
from nanolize import job_tools, performance, performance_evidence, prompts, scopes
from nanolize.job_tools import ledger, read_state
from nanolize.strategies import advice, controller

ON = {"performance": SETTINGS}
UNSURE = records.record(records.benchmark(1, "inconclusive", capability="core", reason="too_noisy"), status="inconclusive")
SECOND = loop.GOOD + "# faster\n"  # other code than the first author's: a candidate of its own
NOT_ON = "The parallel mode is not on (the owner's strategy.parallel.enabled)"
# test_parallel_mainline's author, which in a performance repair writes other code than the candidate holds.
FASTER = ("if (feedback.get('repair_strategy') or {}).get('phase') == 'performance_repair': "
          "(root / 'core.py').write_text(%r + '# faster ' + str(n) + '\\n')\n" % mainline.GOOD)


def said(tool, params=None, when=None):
    """One call of an answer, as the controller's agent returns it."""
    return {"tool": tool, "arguments_json": json.dumps(params or {}), "request_id": None, "background": None,
            "when": when}


class AnswerTests(unittest.TestCase):
    def test_a_condition_of_a_later_call_reads_the_comparisons_outcome(self):
        calls = [said("compare_performance"),
                 said("run_agent", {"role": "repair"}, {"call": 1, "outcome": ["failed"]}),
                 said("select_candidate", {"candidate_id": "candidate-1", "reason": "as fast"},
                      {"call": 1, "outcome": ["passed", "no_criteria"]})]
        runnable, dropped, errors = controller.parse(calls, ON)
        self.assertEqual((len(runnable), dropped, errors), (3, [], []))
        for outcome, fates in (("failed", ("run", "not_triggered")), ("passed", ("not_triggered", "run")),
                               ("no_criteria", ("not_triggered", "run")), ("inconclusive", ("not_triggered",) * 2),
                               ("not_evaluated", ("not_triggered",) * 2)):
            seen = {0: {"tool": "compare_performance", "status": "ok", "outcome": outcome,
                        "result": {"outcome": outcome, "artifact": "performance-7"}}}
            first = controller._fate(runnable[1], seen, False)
            seen[1] = {"tool": "run_agent", "status": first[0], "outcome": first[0], "result": {}}
            self.assertEqual((first[0], controller._fate(runnable[2], seen, False)[0]), fates, outcome)

    def test_a_reference_cannot_name_the_comparisons_artifact(self):
        # The comparison is the one evidence tool whose artifact a later call of the same answer cannot name
        # (controller.REFERABLE, as docs/job-tools.md lists it): such a call is refused when the answer is
        # read, and the comparison before it still runs.
        for tool in ("compare_behavior", "run_checks", "check_installation"):
            self.assertEqual(controller.REFERABLE[tool], ("artifact",))
        self.assertIn("artifact", performance_evidence.result(SLOWER, "performance-7"))
        calls = [said("compare_performance"),
                 said("record_unknown", {"question": "Why slower?", "evidence": ["$1.artifact"]},
                      {"call": 1, "outcome": ["failed"]})]
        runnable, dropped, errors = controller.parse(calls, ON)
        self.assertEqual(([item["tool"] for item in runnable], [item["status"] for item in dropped], errors),
                         (["compare_performance"], ["invalid"],
                          ["call 2 (record_unknown): reference $1.artifact: call 1 (compare_performance) returns no "
                           "artifact a later call can use"]))


class Judged(following.Follow):
    """test_next_loop's controller job (the agent is ``answer(context)``) whose owner turned performance
    acceptance on, as test_performance_job turns it on: in the job's configuration, right after the submit."""
    settings = SETTINGS

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(performance, "contract", return_value=CONTRACT))

    def direct_job(self, controller_, key="direct"):
        job, config = fixture.ExecutionTests.direct_job(self, controller_, key)
        config["performance"] = dict(self.settings)
        ex._save(Path(config["job_dir"]) / "config.json", config)
        return job, config

    def agent(self, answer):
        """Loop.agent without its assertion that the schema is the one of a job without the switch."""
        def run(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            context = json.loads((Path(workspace) / "context.json").read_text())
            self.contexts.append(context)
            reply = answer(context)
            if isinstance(reply, dict):
                return reply
            if reply is None:
                return {"status": "failed", "usage": {"total_tokens": None}, "result": None}
            return {"status": "completed", "usage": {"total_tokens": 10},
                    "result": {"calls": [said(*item) for item in reply], "reason": "test"}}
        return run

    def measured(self, *found, **options):
        """The job driven with the kernel's comparisons returning ``found`` in turn."""
        answer = options.pop("answer")
        with patch.object(performance, "compare", side_effect=list(found)) as compare:
            result = self.drive(answer, **options)
        return result, compare


class DelegationTests(Judged, unittest.TestCase):
    def test_a_delegation_goes_on_from_a_contract_without_a_criterion_and_delivers_with_the_gap(self):
        # The contract of a design that accepted no performance file, as the freeze writes it (the kernel's own
        # comparison then says no_criteria and runs nothing).
        none = performance.build_contract(self.root, SETTINGS, "0" * 40, None, [], {"core": "designer_declined"}, 0.0)
        with patch.object(performance, "contract", return_value=none):
            result = self.drive(rounds(delegate("deliver", 20), then=lambda context: self.fail("asked again")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        steps = self.followed(1)[len(MAINLINE):]
        self.assertEqual(steps, [(name, "ok") for name in ("run_agent", "save_candidate", "compare_behavior",
                                                            "compare_performance", "select_candidate", "deliver")])
        measured = next(entry for entry in self.ops() if entry["tool"] == "compare_performance")
        self.assertEqual(measured["outcome"], "no_criteria")
        # The delivery required best_reachable: the gap is one no tool closes after the seal, so it is made.
        deliver = self.ops()[-1]
        self.assertEqual(deliver["params"]["require"], "best_reachable")
        self.assertEqual(result["result"]["acceptance"]["gaps"], ["installation_not_passed", UNMEASURED])
        detail = result["result"]["acceptance"]["details"][UNMEASURED]
        self.assertEqual((detail["status"], detail["failed"], detail["closable"]), ("no_criteria", False, False))

    def test_a_delegation_asks_after_an_inconclusive_comparison_and_a_delivery_waits_for_the_measurement(self):
        result, compare = self.measured(
            UNSURE, PASSED, max_attempts=2,
            answer=rounds(delegate("deliver", 20),            # stops after the inconclusive comparison
                          delegate("deliver", 20),            # the advice delivers; best_reachable holds it back
                          [("compare_performance", {})],      # made again: it may be
                          delegate("deliver", 20)))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.followed(1)[-1], ("compare_performance", "ok"))
        second = self.contexts[1]
        self.assertEqual(second["advice"]["next"]["action"], "deliver")
        gap = next(item for item in second["acceptance"]["gaps"] if item["gap"] == UNMEASURED)
        self.assertEqual((gap["status"], gap["closable"]), ("inconclusive", True))
        self.assertEqual(self.followed(2), [("select_candidate", "ok"), ("deliver", "blocked")])
        self.assertEqual(compare.call_count, 2)
        self.assertEqual(self.followed(4), [("deliver", "ok")])
        self.assertFalse(set(performance_evidence.GAPS) & set(result["result"]["acceptance"]["gaps"]))

    def test_a_job_nobody_answers_repairs_for_performance_until_the_owners_limit_and_delivers_with_the_gap(self):
        self.settings = {**SETTINGS, "max_repairs": 1}
        bodies = [loop.GOOD, SECOND, SECOND + "# again\n"]
        result, compare = self.measured(SLOWER, SLOWER, SLOWER, bodies=bodies, max_attempts=5,
                                        answer=lambda context: None, policy={"max_failures": 1})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        tools = [entry["tool"] for entry in self.ops()][len(MAINLINE):]
        self.assertEqual(tools, ["run_agent", "save_candidate", "compare_behavior", "compare_performance",
                                 "run_agent", "save_candidate", "compare_behavior", "compare_performance",
                                 "select_candidate", "deliver"])
        modes = [entry["result"]["mode"] for entry in self.ops() if entry["tool"] == "run_agent"]
        self.assertEqual((modes, compare.call_count), (["initial", "performance_repair"], 2))
        detail = result["result"]["acceptance"]["details"][GAP]
        self.assertEqual((detail["status"], detail["closable"], detail["repairs"]), ("failed", False, {"used": 1, "max": 1}))


class GroupTests(flexible.Job, unittest.TestCase):
    """test_performance_flexible's job: test_parallel_agents' controller job with performance acceptance on."""

    def test_a_candidate_a_split_made_has_no_measurement_until_it_is_measured_itself(self):
        first = self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=8)
        split = self.group("split", "good util", "util", role="repair")
        self.assertEqual((split["outcome"], split["mode"]), ("done", "performance_repair"))
        merged = split["candidate_id"]
        state = self.job_state()
        self.assertEqual((ledger.candidate(state), ledger.current(state, "performance")), (merged, (None, None)))
        self.assertEqual(advice.advise(state)["next"]["missing"], ["verification"])
        # Asked for before its behavior is compared, nothing is measured; then the kernel gets the merged commit.
        early, kernel = self.measure(PASSED)
        self.assertEqual((early["outcome"], early["reason"], kernel.call_count),
                         ("not_evaluated", "behavior_acceptance_pending", 0))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        state = self.job_state()
        self.assertEqual((advice.advise(state)["next"]["missing"], advice.step(state).tool),
                         (["performance"], "compare_performance"))
        result, kernel = self.measure(PASSED)
        self.assertEqual((result["outcome"], kernel.call_count), ("passed", 1))
        self.assertEqual(kernel.call_args.kwargs["candidate"], {"root": str(self.job_dir / "worktree"), "commit": self.head()})
        entry, record = ledger.current(self.job_state(), "performance")
        self.assertEqual((entry["candidate"], record), (merged, PASSED))
        rows = {row["candidate"]: row["performance"] for row in advice.advise(self.job_state())["candidates"]}
        self.assertEqual((rows[first], rows[merged]), ("failed", "passed"))

    def test_a_speculate_group_on_a_slower_candidate_is_one_performance_repair_and_its_versions_are_judged_as_such(self):
        self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=8)
        before = self.counts()
        group = self.group("speculate", "good util", "bad", role="repair")
        self.assertEqual((group["outcome"], group["mode"], len(group["candidates"])), ("done", "performance_repair", 2))
        self.assertEqual(self.counts(), (before[0] + 1, before[1], before[2] + 1))
        keeps, breaks = group["candidates"]
        # The job's candidate is still the slower one: the versions are no candidates of the job yet.
        self.assertEqual(advice.advise(self.job_state())["next"]["action"], "performance_repair")
        tried = self.call("restore_candidate", candidate_id=keeps, reason="The first version")["candidate_id"]
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(advice.advise(self.job_state())["next"]["missing"], ["performance"])
        self.assertEqual(self.measure(PASSED)[0]["outcome"], "passed")
        advised = advice.advise(self.job_state())
        rows = {row["candidate"]: (row["mode"], row["source"], row["performance"]) for row in advised["candidates"]}
        self.assertEqual((advised["next"]["action"], rows[tried], advised["accepted"]),
                         ("deliver", ("performance_repair", "workspace", "passed"), tried))
        # The other version breaks the behavior: a performance repair that did is undone, by the version that passed.
        other = self.call("restore_candidate", candidate_id=breaks, reason="The second version")["candidate_id"]
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual((advised["action"], advised["reason"], advised["restore"], advised["candidate"]),
                         ("restore", "restoring_accepted_candidate", tried, other))
        # Trying both versions spent nothing more: the group is the one performance repair.
        self.assertEqual((advice.policy_progress(self.job_state())["performance_repair_attempts"], self.counts()),
                         (1, (before[0] + 1, before[1], before[2] + 1)))

    def test_a_merge_with_the_files_of_a_measured_candidate_keeps_its_measurement(self):
        first = self.slower(max_attempts=8)  # core.py as "good" writes it: measured slower
        second = self.candidate("bad util")  # other code
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        # The second's helper beside the first's core: code no candidate had.
        merged = self.call("merge_candidate_parts", reason="The first's core", discard_drafts=True,
                           parts=[{"candidate_id": first, "paths": ["core.py"]}])
        self.assertEqual(merged["outcome"], "done", merged)
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.measure(PASSED)[0]["outcome"], "passed")
        third = self.candidate("bad")  # the core changes again, the helper stays
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        # Merged back to the files of the measured merge: a new candidate, the same code, its measurement.
        again = self.call("merge_candidate_parts", reason="The first's core again", discard_drafts=True,
                          parts=[{"candidate_id": first, "paths": ["core.py"]}])
        self.assertEqual(again["outcome"], "done", again)
        self.assertNotIn(again["candidate_id"], (first, second, merged["candidate_id"], third))
        entry, record = ledger.current(self.job_state(), "performance")
        self.assertEqual((entry["candidate"], record), (merged["candidate_id"], PASSED))
        self.assertNotIn("performance", advice.advise(self.job_state())["next"].get("missing") or [])
        repeated, kernel = self.measure(SLOWER)
        self.assertEqual((repeated["outcome"], repeated["repeated"], kernel.call_count), ("passed", True, 0))


class ContextTests(mainline.Job, unittest.TestCase):
    """test_parallel_mainline's job (core and extra, each a scope; the parallel mode on) whose owner also turned
    performance acceptance on."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(performance, "contract", return_value=CONTRACT))
        self.enterContext(patch.object(mainline, "RUNNER", mainline.RUNNER + FASTER))

    def direct_job(self, controller_, key="direct"):
        job, config = mainline.Job.direct_job(self, controller_, key)
        config["performance"] = dict(SETTINGS)
        ex._save(Path(config["job_dir"]) / "config.json", config)
        return job, config

    def context(self, config=None):
        state = read_state(config or self.on)
        return controller._context(state, advice.step(state), 1, 600, None)

    def test_the_context_has_both_sections_and_the_tools_of_both(self):
        self.begin(scoped([], []), max_attempts=6)
        context = self.context()
        self.assertEqual(context["parallel"], {"enabled": True, "max_agents": 8, "speculation": 2, "widen": False,
                                               "layers": True, "groups": 0, "speculate_groups": 0})
        self.assertEqual(context["job"]["performance"], {"tolerance_percent": 20, "max_repairs": 2, "repairs_used": 0,
                                                          "repairs_left": 2, "criteria": CONTRACT["summary"]["criteria"]})
        tools = {item["name"]: item["blocked"] for item in context["tools"]}
        self.assertEqual((tools["compare_performance"], tools["run_parallel_agents"]), (None, None))
        # The table is every tool the job has but the ones the branch hides, and so is the answer's schema.
        hidden = set(controller.hidden_tools())
        offered = {spec.name for spec in job_tools.tools() if job_tools.offered(spec, self.on)}
        self.assertEqual(set(tools), offered - hidden)
        self.assertEqual({"get_run_state", "evaluate_acceptance", "run_benchmark", "measure_code", "audit_coverage"}
                         - hidden, set())
        schema = controller.answer_schema(self.on)
        self.assertEqual(set(schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"]), set(tools))
        # No tool of the job, shown or hidden, runs a task, and the context has no section of task trials.
        self.assertFalse([name for name in offered if "task" in name])
        self.assertNotIn("task_trials", context)
        # The prompt: the guide, main's paragraph (one newline), the branch's (two), then the context on one line.
        prompt = controller._prompt(context)
        head = (prompts.text("controller.guide") + "\n" + prompts.text("controller.guide.performance") + "\n\n"
                + prompts.text("controller.parallel") + "\n")
        self.assertTrue(prompt.startswith(head))
        self.assertEqual(prompt[len(head):], controller._line(context))
        # The first step is the parallel mainline's, and the acceptance names main's gap as one still to close.
        self.assertEqual((context["advice"]["step"]["tool"], context["stage"]), ("run_parallel_agents", "rewrite"))
        gap = next(item for item in context["acceptance"]["gaps"] if item["gap"] == UNMEASURED)
        self.assertEqual((gap["failed"], gap["closable"], gap["status"]), (False, True, "not_measured"))

    def test_after_a_split_and_a_failed_measurement_the_context_counts_the_group_and_names_the_gap(self):
        self.begin(scoped([], []), max_attempts=6)
        with patch.object(performance, "compare", return_value=SLOWER):
            for _ in range(3):  # the split, the comparison, the measurement
                self.walk_one()
        context = self.context()
        self.assertEqual((context["parallel"]["groups"], context["parallel"]["speculate_groups"]), (1, 0))
        self.assertEqual((context["advice"]["next"]["action"], context["advice"]["step"]),
                         ("performance_repair", {"tool": "run_agent", "params": {"role": "repair"}}))
        gap = next(item for item in context["acceptance"]["gaps"] if item["gap"] == GAP)
        self.assertEqual((gap["failed"], gap["closable"], gap["status"], gap["slower"], gap["repairs"]),
                         (False, True, "failed", ["perf-1"], {"used": 0, "max": 2}))
        row = context["advice"]["candidates"][-1]
        self.assertEqual((row["source"], row["performance"], row["accepted"]), ("merge", "failed", True))
        self.assertEqual([item["tool"] for item in context["last_results"]][-3:],
                         ["run_parallel_agents", "compare_behavior", "compare_performance"])

    def test_with_one_of_the_two_off_its_section_and_its_tool_are_gone_and_the_others_stay(self):
        self.begin(scoped([], []), max_attempts=6)
        # Parallel mode off (no setting, or off), performance on.
        layer = {"tool": "run_parallel_agents", "params": {
            "group": "split", "requests": [{"role": "implement", "scope": name} for name in ("scope-1", "scope-2")],
            "reason": advice.LAYER.format(number=1, count=1)}}
        for config in self.off:
            context = self.context(config)
            tools = {item["name"]: item["blocked"] for item in context["tools"]}
            self.assertNotIn("parallel", context)
            self.assertEqual((tools["run_parallel_agents"], tools["compare_performance"]), (NOT_ON, None))
            self.assertIn("performance", context["job"])
            # The mainline's step is the layer of the two scopes all the same: the layers of a first implementation
            # need no mode (job_tools.layering), and that one form of the tool runs without it, while its row keeps
            # the tool's own reason. Before: one author call for the whole selection, which a selection of one
            # scope still is.
            self.assertEqual(context["advice"]["step"], layer)
            with patch.object(scopes, "_scopes", lambda plan, max_tokens=None: scoped([])):
                self.assertEqual(self.context(config)["advice"]["step"],
                                 {"tool": "run_agent", "params": {"role": "implement"}})
            prompt = controller._prompt(context)
            self.assertTrue(prompt.startswith(prompts.text("controller.guide") + "\n"
                                              + prompts.text("controller.guide.performance") + "\n{"))
        # Performance off, parallel mode on: a job without the switch has no such tool, and names none.
        plain = {key: value for key, value in self.on.items() if key != "performance"}
        context = self.context(plain)
        self.assertEqual(("compare_performance" in [item["name"] for item in context["tools"]],
                          "performance" in context["job"], "parallel" in context), (False, False, True))
        self.assertFalse(set(performance_evidence.GAPS) & {item["gap"] for item in context["acceptance"]["gaps"]})
        self.assertTrue(controller._prompt(context).startswith(prompts.text("controller.guide") + "\n\n"
                                                               + prompts.text("controller.parallel") + "\n{"))
        _, dropped, errors = controller.parse([{"tool": "compare_performance", "arguments_json": "{}"}], plain)
        self.assertEqual(errors, ["call 1 (compare_performance): unknown tool"])
        # A hidden tool is refused with where to look instead, in either job.
        for config in (self.on, plain):
            _, _, errors = controller.parse([{"tool": "run_benchmark", "arguments_json": "{}"}], config)
            self.assertIn("run_benchmark is not in your tools table", errors[0])


class SettingsTests(frozen.DesignJob):
    """The controller's settings where both sides added some (ExecutionController.__init__): main's performance
    setting, the branch's wider concurrency of parallel mode with widen."""

    def test_a_widened_job_with_performance_on_keeps_both_sides_settings(self):
        self.repository()
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        validation = {**design.POLICY, "strict": False, "runner_argv": [sys.executable, "-c", "pass"],
                      "test_template": template}
        owner = self.controller(strategy="controller", max_optimization_attempts=5,
                                controller_policy={"runner_argv": next_freeze.PASS, "parallel": {"enabled": True}},
                                check_validation=dict(validation), performance=True)
        config = owner._config
        # What the mode widens is the knockout exports checked at once, and the checks at once on this machine.
        self.assertEqual(ex.WIDENED, {"max_workers": 16})
        self.assertEqual((config["check_validation"].get("runner_workers"), config["check_validation"]["max_workers"]),
                         (None, ex.WIDENED["max_workers"]))
        self.assertEqual((config["performance"]["tolerance_percent"], config["max_optimization_attempts"]), (20, 5))
        self.assertIn("freeze_estimate", config)
        self.assertLessEqual(config["check_executor"]["workers"], ex.WIDE_CHECK_WORKERS)
        self.assertNotIn("task_effort", config)  # a job's configuration has no setting of a task assessment
        with self.assertRaisesRegex(ValueError, "performance needs the leaf test design"):
            self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS,
                                                                      "parallel": {"enabled": True}},
                            check_validation={**validation, "design": False}, performance={"scope": "leaves"})


class DecisionTests(unittest.TestCase):
    """execution._repair_decision where main's performance repairs meet the branch's rules: an installation
    whose excluded steps did not run is no failure, and evidence that saw frozen inputs change stops repair
    and restores the saved accepted candidate."""

    def decide(self, found, state, installed=None):
        decision = ex._repair_decision(policy.ON, policy.PLAN, found, True, installed or policy.INSTALLED, 3,
                                       progress=state, time_left=True, tokens_left=True)
        return decision["next_action"], decision["reason"], decision["retry"], decision["stop_reason"]

    def test_a_slower_candidate_under_the_branchs_rules(self):
        slower = policy.report(performance=policy.measured())
        # The branch: installation not_run is a gap, no failure. main: a slower accepted candidate is repaired.
        self.assertEqual(self.decide(slower, policy.progress(), {"status": "not_run"}),
                         ("performance_repair", "retrying_performance", True, None))
        unsafe = {**slower, "issues": [{"code": sorted(ex.FROZEN_INPUT_ISSUES)[0]}]}
        saved = {"accepted": {"attempt": 1}}
        seen = {name: self.decide(unsafe, state) for name, state in (
            ("nothing accepted", policy.progress()),
            ("performance repair, one accepted", policy.progress("performance_repair", **saved)),
            ("optimization, one accepted", policy.progress("task_optimization", **saved)),
            ("restored", policy.progress("restore", **saved)))}
        # No author is called on such evidence, whatever the performance comparison in it says.
        self.assertEqual({found[2] and found[0] not in (None, "restore") for found in seen.values()}, {False})
        self.assertEqual(seen["nothing accepted"][1:], ("frozen_evidence_changed", False, None))
        self.assertEqual({seen[name][3] for name in ("performance repair, one accepted", "optimization, one accepted")},
                         {"frozen_inputs_changed"})
        self.assertEqual(seen["restored"][2:], (False, None))


if __name__ == "__main__":
    unittest.main()
