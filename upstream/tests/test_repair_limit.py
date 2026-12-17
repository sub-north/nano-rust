# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's limit on behavior repairs, what a job nobody attends does about a check that passes
and fails on the same code, and how performance repairs are counted and refused.

- max_behavior_repairs (default 6, None for none) is held against the job's repair_attempts: the
  repair calls for failed checks and for the owner's delivery checks. A performance repair, an
  optimization and a call of role implement are not counted; a parallel group is charged as one call.
- At the limit a further repair is refused with the numbers and the repair policy stops
  (repair_limit_reached) and restores the best candidate. Once it would deliver the candidate as it
  is, the gaps of observed failures are not closable, so a delivery that requires the best reachable
  status is made, as delivered_with_failures; while a saved candidate that does better is still to be
  restored, or a call's output is not the job's candidate yet, nothing is written off, and a failed
  delivery check or installation never is.
- In a job nobody attends the gap unstable_observations is not closable: it holds no such delivery.
- A request for more performance repairs than are left is refused with what it needs and what is left."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_advice as policy
import test_auto_repair as repair
import test_execution as fixture
import test_flexible_follow as following
import test_next_candidates as candidates
import test_next_loop as loop
from nanolize import execution, performance_evidence, prompts, repair_policy, rewrite_stages
from nanolize.job_tools import Context, Refused, acceptance, authoring, deliver, ledger
from nanolize.strategies import DONE, Step, Stop, advice, controller
from check_scenes import beside_the_tree

COMPARISON, RETAINED, UNSTABLE = acceptance.COMPARISON, acceptance.RETAINED, "unstable_observations"
PERFORMANCE = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
OBLIGATIONS = "behavior_obligations_incomplete"
# A second retained check, which every body passes: naming the first one alone is then a screen.
IMPORTS = {"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"], "capabilities": ["app"],
           "compare": "exit"}
BEHAVIOR = "The owner's limit on behavior repairs does not allow this request: "
SPEED = "The owner's limit on performance repairs does not allow this request: "


class SettingTests(unittest.TestCase):
    def test_a_job_that_does_not_name_the_limit_has_the_default(self):
        self.assertEqual(repair_policy.DEFAULT_MAX_BEHAVIOR_REPAIRS, 6)
        # A job's configuration made before the setting has no key, and neither has a progress of then.
        self.assertEqual(repair_policy.behavior_repair_limit({}), 6)
        self.assertEqual(repair_policy.behavior_repairs_left({}, {}), 6)
        self.assertEqual(repair_policy.behavior_repairs_left({}, {"repair_attempts": 4}), 2)
        self.assertEqual(repair_policy.behavior_repairs_left({}, {"repair_attempts": 9}), 0)
        self.assertEqual(repair_policy.behavior_repairs_left({"max_behavior_repairs": 2}, {"repair_attempts": 1}), 1)
        # None is no limit: nothing counts down.
        self.assertIsNone(repair_policy.behavior_repair_limit({"max_behavior_repairs": None}))
        self.assertIsNone(repair_policy.behavior_repairs_left({"max_behavior_repairs": None}, {"repair_attempts": 30}))

    def test_the_limit_is_none_or_a_whole_number_up_to_twenty(self):
        for value in (None, 0, 1, 6, 20):
            self.assertEqual(execution._max_behavior_repairs(value), value)
        for value in (-1, 21, 2.0, "6", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_behavior_repairs"):
                execution._max_behavior_repairs(value)

    def test_the_stop_at_the_limit_is_a_repair_stop_and_no_wait_for_a_budget(self):
        self.assertIn("repair_limit_reached", repair_policy.STOP_REASONS)
        self.assertNotIn("repair_limit_reached", repair_policy.BUDGET_STOPS)
        self.assertEqual(execution._STOP_TEXT["repair_limit_reached"],
                         "Repair stopped at the owner's limit on behavior repairs")

    def test_the_mcp_tool_reads_null_as_the_default_and_off_as_no_limit(self):
        from nanolize import mcp_server
        self.assertEqual([mcp_server._behavior_repairs(value) for value in (None, "off", 0, 9)], [6, None, 0, 9])
        receipt = {"status": "ready"}
        for given, limit in (({}, 6), ({"max_behavior_repairs": None}, 6), ({"max_behavior_repairs": "off"}, None),
                             ({"max_behavior_repairs": 3}, 3)):
            with self.subTest(given=given), patch("nanolize.execution_server.start_execution_review",
                                                  return_value=receipt) as operation:
                self.assertEqual(mcp_server.start_execution_review("tree", "caps.json", "state", allow_execution=True,
                                                                   **given), receipt)
            self.assertEqual(operation.call_args.kwargs["max_behavior_repairs"], limit)
        # The tool's description says that the limit is each job's: a run of two jobs (a pair) whose draft job repairs
        # in parallel mode may make that many repair calls in each (tests/test_first_implementation_plan.py).
        self.assertIn("(a parallel group of authors is one; each job of a pair counts its own against the limit)",
                      " ".join(mcp_server.start_execution_review.__doc__.split()))
        # A value the tool does not know is refused in its own words: the job's refusal speaks of None, here the default.
        self.assertEqual(mcp_server._behavior_repairs("12"), 12)
        for bad in ("OFF", "none", "", -1, 21, True, 6.5):
            with self.subTest(bad=bad), patch("nanolize.execution_server.start_execution_review") as operation, \
                    self.assertRaisesRegex(mcp_server.ToolError, 'null \\(the default of 6\\), a whole number from 0 to 20, or "off"'):
                mcp_server.start_execution_review("tree", "caps.json", "state", allow_execution=True,
                                                  max_behavior_repairs=bad)
            operation.assert_not_called()

    def test_the_review_command_takes_a_number_or_off(self):
        from nanolize import cli
        self.assertEqual((cli._behavior_repairs(None), cli._behavior_repairs("off"), cli._behavior_repairs("0"),
                          cli._behavior_repairs("9")), (6, None, 0, 9))
        with self.assertRaisesRegex(ValueError, "--max-behavior-repairs is off or a whole number"):
            cli._behavior_repairs("many")


class SpendTests(unittest.TestCase):
    """authoring.spend: what the limit refuses, and in which words."""

    def setUp(self):
        for name in ("_author_time_left", "_tokens_left"):
            self.enterContext(patch.object(execution, name, return_value=True))
        self.config = {"max_attempts": None, "max_optimization_attempts": 3}

    def spent(self, repairs, **more):
        return {**rewrite_stages.initial_state(), "author_attempts": repairs + 1, "repair_attempts": repairs, **more}

    def test_a_job_that_names_no_limit_gets_six_repairs_and_the_seventh_is_refused_with_the_numbers(self):
        state = self.spent(0)
        for _ in range(6):
            authoring.spend(self.config, state, ["repair"], ["behavior_repair"])
        self.assertEqual(state["repair_attempts"], 6)
        before = copy.deepcopy(state)
        with self.assertRaises(Refused) as refused:
            authoring.spend(self.config, state, ["repair"], ["behavior_repair"])
        self.assertEqual(str(refused.exception), BEHAVIOR + "it needs 1, 0 are left (6 of 6 used)")
        self.assertEqual(state, before)  # refused before anything was charged

    def test_no_limit_refuses_no_repair(self):
        config, state = {**self.config, "max_behavior_repairs": None}, self.spent(0)
        for _ in range(25):
            authoring.spend(config, state, ["repair"])  # without modes each role's own: a behavior repair
        self.assertEqual((state["repair_attempts"], state["author_attempts"]), (25, 26))

    def test_a_limit_of_none_allowed_refuses_the_first_repair(self):
        with self.assertRaisesRegex(Refused, r"it needs 1, 0 are left \(0 of 0 used\)"):
            authoring.spend({**self.config, "max_behavior_repairs": 0}, self.spent(0), ["repair"], ["behavior_repair"])

    def test_a_delivery_repair_counts_and_no_other_kind_of_author_call_does(self):
        config, state = {**self.config, **PERFORMANCE, "max_behavior_repairs": 1}, self.spent(0)
        # A workspace's request to write another version (role implement), an optimization and a performance repair.
        authoring.spend(config, state, ["implement", "optimize", "repair"],
                        ["initial", "task_optimization", "performance_repair"])
        self.assertEqual((state["repair_attempts"], state["performance_repair_attempts"]), (0, 1))
        authoring.spend(config, state, ["repair"], ["delivery_repair"])
        self.assertEqual(state["repair_attempts"], 1)
        for mode in ("behavior_repair", "delivery_repair"):
            with self.subTest(mode=mode), self.assertRaisesRegex(Refused, r"it needs 1, 0 are left \(1 of 1 used\)"):
                authoring.spend(config, state, ["repair"], [mode])
        # At the limit the other kinds still run: it is a limit on repairs, not on author calls.
        authoring.spend(config, state, ["implement", "repair"], ["initial", "performance_repair"])
        self.assertEqual((state["repair_attempts"], state["performance_repair_attempts"]), (1, 2))

    def test_a_batch_that_needs_more_repairs_than_are_left_is_refused_whole(self):
        config, state = {**self.config, "max_behavior_repairs": 3}, self.spent(2)
        before = copy.deepcopy(state)
        with self.assertRaises(Refused) as refused:
            authoring.spend(config, state, ["repair", "implement", "repair"], ["behavior_repair", "initial", "behavior_repair"])
        self.assertEqual(str(refused.exception), BEHAVIOR + "it needs 2, 1 is left (2 of 3 used)")
        self.assertEqual(state, before)
        # A parallel group is charged as one call of its role, however many authors it has (run_parallel_agents).
        authoring.spend(config, state, ["repair"], ["behavior_repair"])
        self.assertEqual(state["repair_attempts"], 3)

    def test_a_refund_gives_a_repair_back_to_the_limit(self):
        config, state = {**self.config, "max_behavior_repairs": 1}, self.spent(0)
        authoring.spend(config, state, ["repair"], ["behavior_repair"])
        authoring.refund(state, ["repair"], ["behavior_repair"])  # stopped at the time limit with drafts
        authoring.spend(config, state, ["repair"], ["behavior_repair"])
        self.assertEqual(state["repair_attempts"], 1)

    def test_the_drafts_of_the_last_allowed_repair_are_not_sent_back_for_a_rewrite(self):
        config = {**self.config, "max_behavior_repairs": 2}
        self.assertTrue(authoring._rewrite_possible(config, self.spent(1), "behavior_repair"))
        for mode in ("behavior_repair", "delivery_repair"):
            self.assertFalse(authoring._rewrite_possible(config, self.spent(2), mode), mode)
        # The drafts of a first implementation are rewritten by a call of role implement, which the limit does not count.
        self.assertTrue(authoring._rewrite_possible(config, self.spent(2), "initial"))
        self.assertTrue(authoring._rewrite_possible({**config, "max_behavior_repairs": None}, self.spent(9), "behavior_repair"))

    def test_a_request_for_more_performance_repairs_than_are_left_says_what_it_needs_and_what_is_left(self):
        # The run that was refused: two workspaces each asked to repair, one performance repair left of two.
        config, state = {**self.config, **PERFORMANCE}, self.spent(0, performance_repair_attempts=1)
        before = copy.deepcopy(state)
        with self.assertRaises(Refused) as refused:
            authoring.spend(config, state, ["repair", "repair"], ["performance_repair", "performance_repair"])
        self.assertEqual(str(refused.exception), SPEED + "it needs 2, 1 is left (1 of 2 used)")
        self.assertEqual(state, before)
        authoring.spend(config, state, ["repair"], ["performance_repair"])  # one request, or one group: it is left
        with self.assertRaises(Refused) as refused:
            authoring.spend(config, state, ["repair"], ["performance_repair"])
        self.assertEqual(str(refused.exception), SPEED + "it needs 1, 0 are left (2 of 2 used)")

    def test_the_controllers_context_says_how_many_performance_repairs_are_left(self):
        told = performance_evidence.controller_context({**self.config, **PERFORMANCE},
                                                       {"performance_repair_attempts": 1}, {"summary": {"criteria": 4}})
        self.assertEqual(told, {"tolerance_percent": 20, "max_repairs": 2, "repairs_used": 1, "repairs_left": 1,
                                "criteria": 4})
        self.assertEqual(performance_evidence.controller_context({**self.config, **PERFORMANCE},
                                                                 {"performance_repair_attempts": 5}, None)["repairs_left"], 0)
        self.assertIsNone(performance_evidence.controller_context(self.config, {}, None))


class PolicyTests(unittest.TestCase):
    """The repair policy at the limit, on written-out attempts (test_advice's)."""
    replay, advise = policy.PolicyTests.replay, policy.PolicyTests.advise

    def test_repair_stops_at_the_limit_and_the_best_candidate_is_restored_and_delivered(self):
        attempt = policy.attempt
        # Failing items: 2, 1 (the best), 2. The second repair is the last the owner allows.
        steps = [attempt(1, "initial", "a", "b"), attempt(2, "behavior_repair", "a"), attempt(3, "behavior_repair", "a", "b")]
        progress, decisions = self.replay(steps, max_behavior_repairs=2)
        self.assertEqual(decisions, [("behavior_repair", "retrying_failed_checks", None)] * 2
                         + [("restore_best", "repair_limit_reached", "repair_limit_reached")])
        self.assertEqual((progress["repair_attempts"], progress["author_attempts"], progress["best"]), (2, 3, {"attempt": 2}))
        # Without the stop a third repair follows: under the default, and where the owner set no limit.
        for limit in ({}, {"max_behavior_repairs": None}):
            self.assertEqual(self.replay(steps, **limit)[1][-1], ("behavior_repair", "retrying_failed_checks", None))
        restored = [*steps, attempt(4, "restore_best", "a", source="restore")]
        self.assertEqual(self.replay(restored, max_behavior_repairs=2)[1][-1],
                         (None, "repair_limit_reached", "repair_limit_reached"))
        advised = self.advise(restored, max_behavior_repairs=2)
        self.assertEqual({key: advised["next"][key] for key in ("action", "reason", "stop_reason", "candidate")},
                         {"action": "deliver", "reason": "repair_limit_reached", "stop_reason": "repair_limit_reached",
                          "candidate": "candidate-4"})

    def test_the_last_allowed_repair_that_holds_is_accepted_without_a_stop(self):
        attempt = policy.attempt
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair")]
        progress, decisions = self.replay(steps, max_behavior_repairs=1)
        self.assertEqual(decisions[-1], (None, "no_executed_failures", None))
        self.assertEqual((progress.get("stop_reason"), progress["accepted"]["attempt"]), (None, 2))

    def test_a_delivery_repair_is_counted_and_an_initial_call_or_an_optimization_is_not(self):
        attempt = policy.attempt
        steps = [attempt(1, "initial", "a"), attempt(2, "delivery_repair", "a"), attempt(3, "task_optimization", "a"),
                 {"authors": ["initial", "performance_repair", None]}]
        self.assertEqual(self.replay(steps)[0]["repair_attempts"], 1)

    def test_at_the_limit_a_candidate_made_without_a_repair_that_fails_less_is_the_best(self):
        attempt = policy.attempt
        # Failing items: 2 (the best), 2 after the one repair, then 1 for a version a workspace wrote anew.
        steps = [attempt(1, "initial", "a", "b"), attempt(2, "behavior_repair", "a", "b"),
                 {"authors": ["initial"]}, attempt(3, "initial", "a", source="workspace")]
        progress, decisions = self.replay(steps, max_behavior_repairs=1)
        # Before: the round of a candidate whose next action is no repair was not counted, so the advice
        # was to give the third up for the first, which fails more.
        self.assertEqual(decisions[1:], [("restore_best", "repair_limit_reached", "repair_limit_reached"),
                                         (None, "repair_limit_reached", "repair_limit_reached")])
        self.assertEqual((progress["best"], progress["repair_attempts"]), ({"attempt": 3}, 1))
        # One that fails as much as the best is still given up for it.
        steps[-1] = attempt(3, "initial", "a", "b", source="workspace")
        self.assertEqual(self.replay(steps, max_behavior_repairs=1)[1][-1],
                         ("restore_best", "repair_limit_reached", "repair_limit_reached"))

    def test_a_delivery_repair_is_stopped_by_the_limit_too(self):
        # An owner's delivery check fails while every behavior check passes; an attempt limit makes the policy bounded.
        def failing(number, mode):
            step = policy.attempt(number, mode)
            step["evidence"]["passed"] = False
            return step
        steps = [failing(1, "initial"), failing(2, "delivery_repair")]
        self.assertEqual(self.replay(steps, max_attempts=10, max_behavior_repairs=1)[1],
                         [("delivery_repair", "retrying_delivery_checks", None),
                          (None, "repair_limit_reached", "repair_limit_reached")])
        self.assertEqual(self.replay(steps, max_attempts=10)[1][-1], ("delivery_repair", "retrying_delivery_checks", None))

    def test_a_charged_call_that_left_no_receipt_is_read_as_a_repair_where_the_job_counted_one_more(self):
        # A group or workspace batch whose worker died after its charge was sealed: its line names no mode.
        def charged(**progress):
            steps = [{"authors": ["initial"]}, {"authors": ["behavior_repair"]}, {"authors": [None]}]
            state = SimpleNamespace(config={"strategy": {"name": "controller"}}, progress={"author_attempts": 3, **progress})
            return [step["authors"] for step in advice._charged(state, steps, [steps[2]])]
        self.assertEqual(charged(repair_attempts=2)[2], ["behavior_repair"])
        self.assertEqual(charged(repair_attempts=1)[2], [None])  # the job counted no more than the steps name
        # The advice then counts what authoring.spend holds against the limit, and stops where it refuses.
        self.assertEqual(charged(repair_attempts=1, performance_repair_attempts=1)[2], ["performance_repair"])

    def test_the_mainline_writes_no_repair_request_again_whose_kind_is_spent(self):
        # A job that judges performance: the evidence says which kind a repair call would be (authoring.role_mode).
        def callable_(mode, repairs, speeding):
            state = SimpleNamespace(config={**PERFORMANCE, "max_behavior_repairs": 1},
                                    progress={"repair_attempts": repairs, "performance_repair_attempts": speeding})
            with patch.object(authoring, "authorable", return_value=None), patch.object(advice, "Context"), \
                    patch.object(authoring, "role_mode", return_value=mode) as read:
                return advice._callable(state, "repair"), read.called
        behavior, speed = "behavior_repair", "performance_repair"
        self.assertEqual(callable_(behavior, 0, 0), (True, False))  # one of either kind is left: the kind is not read
        self.assertEqual([callable_(behavior, 1, 0)[0], callable_(speed, 1, 0)[0]], [False, True])  # behavior repairs spent
        self.assertEqual([callable_(behavior, 0, 2)[0], callable_(speed, 0, 2)[0]], [True, False])  # performance repairs spent
        self.assertEqual([callable_(behavior, 1, 2)[0], callable_(speed, 1, 2)[0]], [False, False])

    def test_a_job_that_keeps_its_own_progress_holds_the_limit_against_it(self):
        # A fixed job's decision reads rewrite-progress.json: six repairs spent under the default limit.
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = {"job_dir": str(directory), "max_attempts": None}
        saved = {**rewrite_stages.initial_state(), "phase": "behavior_repair", "author_attempts": 7,
                 "repair_attempts": 6, "verified_attempt": 7, "best": {"attempt": 4}}

        def decide(**progress):
            execution._save(directory / rewrite_stages.STATE, {**saved, **progress})
            with patch.object(execution, "_author_time_left", return_value=True):
                found = execution._repair_decision(config, policy.PLAN, policy.report("a"), True,
                                                   {"status": "not_configured"}, 7)
            return found["retry"], found["next_action"], found["reason"], found["stop_reason"]
        self.assertEqual(decide(), (True, "restore_best", "repair_limit_reached", "repair_limit_reached"))
        self.assertEqual(decide(repair_attempts=5), (True, "behavior_repair", "retrying_failed_checks", None))
        config["max_behavior_repairs"] = None
        self.assertEqual(decide(repair_attempts=19), (True, "behavior_repair", "retrying_failed_checks", None))


class FixedJobTests(unittest.TestCase):
    """A fixed job at the limit, run to its end with an offline author (test_auto_repair's)."""
    setUp = repair.StalledRepairTests.setUp
    git = repair.StalledRepairTests.git
    write_runner = repair.StalledRepairTests.write_runner
    controller = repair.StalledRepairTests.controller
    selection = repair.StalledRepairTests.selection
    private = repair.StalledRepairTests.private
    control = repair.StalledRepairTests.control
    read = repair.StalledRepairTests.read
    explain = repair.StalledRepairTests.explain
    direct_job = repair.StalledRepairTests.direct_job
    parts_contract = repair.StalledRepairTests.parts_contract
    body_runner = repair.StalledRepairTests.body_runner
    run_stalled = repair.StalledRepairTests.run_stalled

    def test_the_limit_stops_repair_and_the_job_delivers_what_still_fails(self):
        # Fewer failing tests every round, so nothing stalls: without the limit a fourth call would repair again.
        _, job, result = self.run_stalled([repair.B4, repair.B3, repair.B2, repair.B1], max_behavior_repairs=2)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual(self.control(job, "count").read_text(), "3")  # the first implementation and two repairs
        values = result["result"]
        self.assertEqual((values["repair"]["reason"], values["stop_reason"]), ("repair_limit_reached",) * 2)
        self.assertTrue(values["summary"].startswith("Repair stopped at the owner's limit on behavior repairs; "),
                        values["summary"])
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), repair.B2)  # the last one is the best
        record = self.read(job, "unresolved-failures.json")
        self.assertEqual((record["stop_reason"], record["total"] > 0), ("repair_limit_reached", True))
        self.assertEqual([event["codes"] for event in result["events"] if event["phase"] == "repair_stopped"],
                         [["repair_limit_reached"]])
        self.assertEqual(self.read(job, rewrite_stages.STATE)["repair_attempts"], 2)
        # The key is kept only when the owner names another number than the default.
        self.assertEqual(self.read(job, "config.json")["max_behavior_repairs"], 2)

    def test_a_refused_repair_at_the_limit_is_not_made_again_and_the_event_says_why(self):
        # The one repair the owner allows ends with an error and writes nothing: refused output. Below the limit
        # the author is called again for it; at the limit that call would be one repair too many.
        self.parts_contract()
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "if n > 1: sys.exit(3)\n"
            f"(root / 'core.py').write_text({repair.B4!r})\n")
        controller = self.controller(max_behavior_repairs=1)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual(self.control(job, "count").read_text(), "2")
        rejected = [event["message"] for event in result["events"] if event["phase"] == "output_rejected"]
        self.assertEqual(len(rejected), 1, rejected)
        self.assertIn("the owner's limit on behavior repairs is spent, so the last verified candidate is delivered.",
                      rejected[0])
        self.assertEqual(result["result"]["repair"]["reason"], "repair_limit_reached")

    def test_a_job_made_before_the_limit_runs_the_repair_it_had_adopted_when_it_is_resumed(self):
        # The job adopted a second repair under no limit and its worker died in that call. Resumed by code under
        # which it is over the limit, the replayed advice would stop where the job's state allows neither a
        # restore nor a delivery. Before: "Strategy chose a tool its state does not allow" on every resume.
        self.parts_contract()
        self.body_runner([repair.B4, repair.B3, repair.B2, repair.B1])
        controller = self.controller()
        job, config = self.direct_job(controller)
        self.assertNotIn("max_behavior_repairs", config)
        real, calls = execution._run_runner, []

        def dying(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise fixture.Crash("the second repair")
            return real(*args, **kwargs)
        with patch.object(repair_policy, "DEFAULT_MAX_BEHAVIOR_REPAIRS", 20), \
                patch.object(execution, "_run_runner", dying), self.assertRaises(fixture.Crash):
            execution._pipeline(config)
        progress = self.read(job, rewrite_stages.STATE)
        self.assertEqual((progress["phase"], progress["repair_attempts"]), ("behavior_repair", 1))
        with patch.object(repair_policy, "DEFAULT_MAX_BEHAVIOR_REPAIRS", 1):
            execution._pipeline(config)
            result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        # The adopted repair ran, and the decision on its candidate, which reads the job's own count, stopped.
        self.assertEqual(self.control(job, "count").read_text(), "3")
        self.assertEqual((result["result"]["stop_reason"], self.read(job, rewrite_stages.STATE)["repair_attempts"]),
                         ("repair_limit_reached", 2))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), repair.B2)

    def test_a_job_whose_owner_names_no_limit_keeps_no_key_and_no_limit_keeps_none(self):
        self.assertNotIn("max_behavior_repairs", self.controller()._config)
        self.assertNotIn("max_behavior_repairs", self.controller(max_behavior_repairs=6)._config)
        self.assertIsNone(self.controller(max_behavior_repairs=None)._config["max_behavior_repairs"])
        self.assertEqual(self.controller(max_behavior_repairs=0)._config["max_behavior_repairs"], 0)
        with self.assertRaisesRegex(ValueError, "max_behavior_repairs must be None or an integer between 0 and 20"):
            self.controller(max_behavior_repairs=21)


class ControllerJobTests(candidates.NextJob, unittest.TestCase):
    """A controller job at the limit, one tool call at a time (test_next_candidates' offline author)."""

    def report(self):
        plan, evidence = acceptance.bound_evidence(Context(self.config, self.job_state(), "owner"))
        return acceptance.evaluate_acceptance(self.config, plan, "delivery", **evidence)

    def gaps(self):
        report = self.report()
        return {name: (detail["failed"], detail["closable"]) for name, detail in report["details"].items()}

    def budget(self):
        return controller._spare(self.job_state())

    def repaired(self, instructions):
        """A repair call and the save of its drafts; returns the comparison's outcome."""
        called = self.call("run_agent", role="repair", instructions=instructions)
        self.assertEqual((called["outcome"], called["mode"]), ("completed", "behavior_repair"), called)
        self.assertEqual(self.call("save_candidate", reason="A repair")["outcome"], "done")
        return self.call("compare_behavior")["outcome"]

    def test_at_the_limit_a_repair_is_refused_and_the_best_candidate_is_restored_and_delivered_with_its_failures(self):
        self.start(max_behavior_repairs=1)
        first = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        # Before the limit: the failure is one a repair can still close, and the report names no limit.
        self.assertEqual((self.gaps()[COMPARISON], self.gaps()[RETAINED]), ((True, True), (False, True)))
        self.assertFalse([name for name, detail in self.report()["details"].items() if "behavior_repairs" in detail])
        self.assertEqual(self.budget()["behavior_repairs_left"], 1)
        self.assertTrue(advice._callable(self.job_state(), "repair"))
        held = self.call("deliver", reason="Not yet", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertEqual(self.repaired("bad util"), "regressed")  # the one repair the owner allows, which did not hold
        self.assertEqual((self.progress()["repair_attempts"], self.budget()["behavior_repairs_left"]), (1, 0))
        refused = self.call("run_agent", role="repair")
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", BEHAVIOR + "it needs 1, 0 are left (1 of 1 used)"))
        self.assertEqual(self.progress()["author_attempts"], 2)  # nothing was charged
        # The mainline makes no repair request again that would be refused (a refused step of it ends the job).
        self.assertEqual([advice._callable(self.job_state(), role) for role in ("repair", "implement")], [False, True])
        # The policy stops, and the candidate with the fewest failures (the first: the repair did no better) is
        # restored first. Until then a tool can still do better than the candidate the job holds: nothing is
        # written off, and a delivery of the newest candidate that requires the best reachable status is held.
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual((advised["action"], advised["restore"], advised["reason"], advised["stop_reason"]),
                         ("restore_best", first, "repair_limit_reached", "repair_limit_reached"))
        self.assertIsNone(acceptance.repairs_spent(self.job_state()))
        self.assertEqual((self.gaps()[COMPARISON], self.gaps()[RETAINED]), ((True, True), (False, True)))
        held = self.call("deliver", reason="The newest one", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertEqual(self.call("restore_candidate", candidate_id=first, reason="repair_limit_reached")["outcome"], "done")
        self.call("compare_behavior")
        # Now the policy would deliver: no repair is left and nothing better to restore.
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual((advised["action"], advised["reason"], advised["stop_reason"]),
                         ("deliver", "repair_limit_reached", "repair_limit_reached"))
        self.assertEqual(acceptance.repairs_spent(self.job_state()), {"used": 1, "max": 1})
        report = self.report()
        self.assertEqual([self.gaps()[name] for name in (COMPARISON, RETAINED, OBLIGATIONS)],
                         [(True, False), (False, False), (False, False)])
        self.assertEqual([report["details"][name]["behavior_repairs"] for name in (COMPARISON, RETAINED, OBLIGATIONS)],
                         [{"used": 1, "max": 1}] * 3)
        # What the controller's context says of it every round: a delivery would be made, with failures.
        summary = controller._acceptance(self.job_state())
        self.assertEqual((summary["status"], summary["best_reachable"]), ("delivered_with_failures", True))
        self.assertEqual(next(gap for gap in summary["gaps"] if gap["gap"] == COMPARISON)["behavior_repairs"],
                         {"used": 1, "max": 1})
        delivered = self.call("deliver", reason="No repair is left", require="best_reachable")
        self.assertEqual(delivered["outcome"], "delivered_with_failures", delivered)
        self.assertEqual(delivered["gaps"][:2], [COMPARISON, RETAINED])
        record = ledger.latest(self.job_state(), "delivery")[1]
        self.assertEqual(record["acceptance"]["details"][COMPARISON]["failed_checks"], ["check-1"])
        self.assertEqual(record["acceptance"]["details"][COMPARISON]["behavior_repairs"], {"used": 1, "max": 1})

    def test_a_workspace_batch_is_refused_whole_at_the_limit_and_another_version_is_still_written(self):
        self.start(max_behavior_repairs=1)
        first = self.candidate("bad")
        self.call("compare_behavior")
        made = [self.call("create_implementation_workspace", reason="A way", candidate_id=first)["workspace_id"]
                for _ in range(2)]
        refused = self.call("run_workspace_agents", requests=[{"workspace_id": identity, "role": "repair",
                                                               "instructions": "good"} for identity in made])
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", BEHAVIOR + "it needs 2, 1 is left (0 of 1 used)"))
        self.assertEqual((self.progress()["repair_attempts"], self.progress()["author_attempts"]), (0, 1))
        # One repair, and one request to write another version, which is no repair.
        batch = self.call("run_workspace_agents", requests=[
            {"workspace_id": made[0], "role": "repair", "instructions": "good"},
            {"workspace_id": made[1], "role": "implement", "instructions": "good util"}])
        self.assertEqual([call["mode"] for call in batch["calls"]], ["behavior_repair", "initial"])
        self.assertEqual((self.progress()["repair_attempts"], self.progress()["author_attempts"]), (1, 3))
        # At the limit a request of role implement still runs, and a repair request does not.
        again = self.call("run_workspace_agents", requests=[{"workspace_id": made[1], "role": "implement",
                                                             "instructions": "good"}])
        self.assertEqual([call["mode"] for call in again["calls"]], ["initial"])
        refused = self.call("run_workspace_agents", requests=[{"workspace_id": made[0], "role": "repair"}])
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", BEHAVIOR + "it needs 1, 0 are left (1 of 1 used)"))
        self.assertEqual(self.progress()["repair_attempts"], 1)

    def test_at_the_limit_a_failed_delivery_check_is_not_written_off(self):
        # A delivery check that did not pass may have been inconclusive, and another run of it is no repair.
        failing = [{"name": "smoke", "argv": [sys.executable, "-c", "raise SystemExit(1)"]}]
        self.start(max_behavior_repairs=0, candidate_checks=failing)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("run_checks")["outcome"], "failed")
        self.assertEqual(acceptance.repairs_spent(self.job_state()), {"used": 0, "max": 0})
        report = self.report()
        self.assertEqual(self.gaps()["owner_delivery_checks_not_passed"], (True, True))
        self.assertFalse([name for name, detail in report["details"].items() if "behavior_repairs" in detail])
        held = self.call("deliver", reason="Nothing more to try", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertEqual(self.call("deliver", reason="As it is")["outcome"], "delivered_with_failures")

    def test_a_repair_whose_output_is_not_the_jobs_candidate_yet_keeps_the_failure_closable(self):
        self.start(max_behavior_repairs=1)
        first = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        workspace = self.call("create_implementation_workspace", reason="A repair", candidate_id=first)["workspace_id"]
        batch = self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "role": "repair",
                                                             "instructions": "good"}])
        self.assertEqual([call["mode"] for call in batch["calls"]], ["behavior_repair"])
        self.assertEqual(self.budget()["behavior_repairs_left"], 0)
        # The one repair is spent and the policy, which knows the job's own candidates alone, would deliver the
        # first. Its output waits in the workspace: before, the failed comparison was written off here, and a
        # delivery that requires the best reachable status delivered the first candidate with its failures.
        self.assertEqual(advice.advise(self.job_state())["next"]["action"], "deliver")
        self.assertIsNone(acceptance.repairs_spent(self.job_state()))
        self.assertEqual(self.gaps()[COMPARISON], (True, True))
        saved = self.call("save_workspace_candidate", workspace_id=workspace, reason="The repair")
        self.assertIsNone(acceptance.repairs_spent(self.job_state()))  # saved, and still not the job's candidate
        held = self.call("deliver", reason="Too early", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertEqual(self.call("restore_candidate", candidate_id=saved["candidate_id"], reason="The repair")["outcome"],
                         "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        delivered = self.call("deliver", reason="The repair held", require="best_reachable")
        self.assertEqual(delivered["outcome"], "completed_with_gaps", delivered)

    def test_a_call_that_leaves_nothing_to_adopt_does_not_reopen_the_failure(self):
        self.start(max_behavior_repairs=0)
        first = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        spent = {"used": 0, "max": 0}
        self.assertEqual(acceptance.repairs_spent(self.job_state()), spent)
        # A reviewer writes no code. Before: its call was taken for output still to come, for good.
        self.assertEqual(self.call("run_agent", role="reviewer", instructions="report")["outcome"], "completed")
        self.assertEqual(acceptance.repairs_spent(self.job_state()), spent)
        # A workspace call that ended with an error and wrote nothing left nothing to adopt either.
        workspace = self.call("create_implementation_workspace", reason="Another way", candidate_id=first)["workspace_id"]
        batch = self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "role": "implement",
                                                             "instructions": "nothing"}])
        self.assertFalse(any(batch["calls"][0]["changes"].values()), batch)
        self.assertEqual(acceptance.repairs_spent(self.job_state()), spent)
        delivered = self.call("deliver", reason="No repair is left", require="best_reachable")
        self.assertEqual(delivered["outcome"], "delivered_with_failures", delivered)

    def test_the_path_the_guide_names_for_an_intermittent_check_ends_in_a_delivery(self):
        # A behavior check that fails whenever a file beside the tree exists, whatever the code: it passes and
        # then fails on the same candidate, in a job nobody attends.
        beside_the_tree(self)
        flag = self.base / "intermittent"
        code = "import pathlib, sys; sys.exit(1 if pathlib.Path(%r).exists() else 0)" % str(flag)
        self.manifest["checks"].append({"name": "sometimes", "argv": [sys.executable, "-B", "-c", code],
                                        "capabilities": ["core"], "compare": "exit"})
        self.start(policy={"owner_attends": False, "evidence_reuse": False})
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        flag.write_text("")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        gaps = self.gaps()
        self.assertEqual((gaps[UNSTABLE], gaps[COMPARISON]), ((False, False), (True, True)))
        self.assertEqual(advice.advise(self.job_state())["next"]["action"], "behavior_repair")
        # One more repair, whose author is told that the check is intermittent; it fails again.
        self.assertEqual(self.repaired("util the check is intermittent"), "regressed")
        self.assertIn("intermittent", self.seen(2)["controller_request"]["instructions"])
        # No further repair of it: the best candidate is restored and delivered by the agent itself. The advice
        # still names a repair, and a delivery that requires the best reachable status is held while repairs are left.
        advised = advice.advise(self.job_state())
        self.assertEqual((advised["next"]["action"], self.budget()["behavior_repairs_left"]), ("behavior_repair", 5))
        best = advised["accepted"] or advised["best"]
        self.assertEqual(self.call("restore_candidate", candidate_id=best, reason="controller_stopped")["outcome"], "done")
        self.call("compare_behavior")
        held = self.call("deliver", reason="As a delegation would", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        delivered = self.call("deliver", reason="An intermittent check, repaired once")
        self.assertEqual(delivered["outcome"], "delivered_with_failures", delivered)
        record = ledger.latest(self.job_state(), "delivery")[1]
        self.assertEqual(record["acceptance"]["details"][COMPARISON]["failed_checks"], ["check-2"])

    def test_a_saved_candidate_that_failed_less_keeps_the_failure_closable(self):
        # The first candidate keeps the behavior and fails the owner's delivery check; the repair of that check,
        # the one the owner allows, breaks the behavior. The policy ranks repair rounds of the behavior alone
        # and would deliver the second candidate; the first one failed no behavior check.
        failing = [{"name": "smoke", "argv": [sys.executable, "-c", "raise SystemExit(1)"]}]
        self.start(max_behavior_repairs=1, candidate_checks=failing)
        first = self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("run_checks")["outcome"], "failed")
        called = self.call("run_agent", role="repair", instructions="bad")
        self.assertEqual(called["mode"], "delivery_repair")
        self.assertEqual(self.call("save_candidate", reason="A repair")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.call("run_checks")
        advised = advice.advise(self.job_state())
        self.assertEqual((advised["next"]["action"], advised["next"]["stop_reason"]), ("deliver", "repair_limit_reached"))
        self.assertEqual([(row["candidate"], row["failures"]) for row in advised["candidates"]], [(first, 0), ("candidate-2", 1)])
        self.assertIsNone(acceptance.repairs_spent(self.job_state()))
        self.assertEqual(self.gaps()[COMPARISON], (True, True))
        held = self.call("deliver", reason="The newest one", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))

    def test_a_delivery_without_failures_is_still_held_back_at_the_limit(self):
        self.start(max_behavior_repairs=0)
        self.candidate("bad")
        self.call("compare_behavior")
        held = self.call("deliver", reason="Only without failures", require="no_failures")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertIn(COMPARISON + " (failed)", held["reason"])

    def test_at_the_limit_a_comparison_that_was_not_made_can_still_be_closed(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_behavior_repairs=0)
        self.candidate("bad")
        # No full comparison of this code yet, then only a screen of it: a comparison closes that, whatever the
        # limit, and nothing is delivered before it.
        for compared in (False, True):
            if compared:
                self.assertEqual(self.call("compare_behavior", check_names=["check-1"])["outcome"], "regressed")
            detail = self.report()["details"][COMPARISON]
            self.assertEqual((detail["reason"], detail["closable"], "behavior_repairs" in detail),
                             ("not_compared", True, False), compared)
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(self.gaps()[COMPARISON], (True, False))

    def test_without_a_limit_a_failing_candidate_stays_closable_and_held(self):
        self.start(max_behavior_repairs=None)
        self.assertIsNone(self.config["max_behavior_repairs"])
        self.candidate("bad")
        self.call("compare_behavior")
        self.assertEqual(self.repaired("bad util"), "regressed")
        self.assertEqual((self.gaps()[COMPARISON], self.gaps()[RETAINED]), ((True, True), (False, True)))
        self.assertIsNone(self.budget()["behavior_repairs_left"])
        held = self.call("deliver", reason="Not yet", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "delivered_with_failures"))
        self.assertEqual(self.call("run_agent", role="repair")["outcome"], "completed")  # a second repair runs

    def test_the_context_names_the_limit_and_what_is_left_of_it(self):
        self.start()
        self.assertNotIn("max_behavior_repairs", self.config)  # the default is no key of the configuration
        self.assertEqual(self.budget()["behavior_repairs_left"], 6)
        state = self.job_state()
        context = controller._context(state, advice.step(state), 1, 600, None)
        self.assertEqual((context["job"]["max_behavior_repairs"], context["job"]["repair_attempts"],
                          context["budget"]["behavior_repairs_left"]), (6, 0, 6))

    def flaky(self):
        """An owner delivery check that fails on its first run and passes on every later one."""
        counter = self.base / "flaky-count"
        code = ("import pathlib, sys; p = pathlib.Path(%r); n = int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(n + 1)); sys.exit(1 if n == 0 else 0)") % str(counter)
        return [{"name": "smoke", "argv": [sys.executable, "-c", code]}]

    def unstable(self, **options):
        """A job whose candidate passed its comparison and whose delivery check failed, then passed, on that code."""
        beside_the_tree(self)  # the check keeps its counter beside the tree
        self.start(candidate_checks=self.flaky(), **options)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual([self.call("run_checks")["outcome"] for _ in range(2)], ["failed", "passed"])
        return self.gaps()[UNSTABLE]

    def test_where_nobody_attends_an_unstable_check_is_a_gap_that_holds_no_delivery(self):
        self.assertEqual(self.unstable(policy={"owner_attends": False}), (False, False))
        delivered = self.call("deliver", reason="Nobody will declare it", require="best_reachable")
        self.assertEqual(delivered["outcome"], "completed_with_gaps", delivered)
        self.assertIn(UNSTABLE, delivered["gaps"])

    def test_where_the_owner_attends_an_unstable_check_still_holds_the_delivery(self):
        self.assertEqual(self.unstable(policy={"owner_attends": True}), (False, True))
        held = self.call("deliver", reason="Only the owner can declare it", require="best_reachable")
        self.assertEqual((held["outcome"], held["status"]), ("blocked", "completed_with_gaps"))
        self.assertIn(UNSTABLE + " (closable)", held["reason"])


class DelegatedDeliveryTests(loop.Loop, unittest.TestCase):
    """A controller job whose agent delegates to the mainline (test_next_loop's, test_flexible_follow's)."""

    def test_a_delegation_delivers_a_failing_candidate_once_no_repair_is_left(self):
        # The owner allows no repair. Before the limit existed, and still while a repair is left, the delegation's
        # delivery (require best_reachable) is held back by the failed comparison and the agent is asked again.
        result = self.drive(lambda context: following.delegate(), [repair.B4], max_behavior_repairs=0)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        # Asked before the freeze and once more after the first full comparison: that delegation delivered.
        self.assertEqual([context["round"] for context in self.contexts], [1, 2])
        context = self.contexts[1]
        self.assertEqual((context["job"]["max_behavior_repairs"], context["budget"]["behavior_repairs_left"]), (0, 0))
        self.assertEqual({key: context["advice"]["next"][key] for key in ("action", "reason", "stop_reason")},
                         {"action": "deliver", "reason": "repair_limit_reached", "stop_reason": "repair_limit_reached"})
        self.assertEqual((context["acceptance"]["status"], context["acceptance"]["best_reachable"]),
                         ("delivered_with_failures", True))
        delivery = next(entry for entry in self.ops() if entry["tool"] == "deliver")
        self.assertEqual((delivery["status"], delivery["params"]["require"]), ("ok", "best_reachable"))
        self.assertEqual(sum(entry["tool"] == "run_agent" for entry in self.ops()), 1)  # no repair was called

    def test_a_delegation_delivers_the_best_candidate_once_it_is_restored(self):
        seen = []

        def answer(context):
            advised = context["advice"]["next"]
            if advised is None:  # before the freeze
                return following.delegate()
            gap = next(item for item in context["acceptance"]["gaps"] if item["gap"] == COMPARISON)
            seen.append((advised["action"], context["acceptance"]["best_reachable"], gap["closable"]))
            if advised["action"] == "behavior_repair":  # the one repair the owner allows, which does worse
                return [("run_agent", {"role": "repair"}), ("save_candidate", {"reason": "A repair"}),
                        ("compare_behavior", {})]
            if advised["action"] == "restore_best":  # the restore is the agent's decision; the rest is the mainline's
                return following.delegate("deliver", None, following.call(
                    "restore_candidate", {"candidate_id": advised["restore"], "reason": advised["reason"]}))
            return following.delegate()
        # Failing items: 4 for the first candidate, 5 after the repair.
        result = self.drive(answer, [repair.B3, repair.B4], max_behavior_repairs=1)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        # Held while the repair is left, and while the better first candidate is still to be restored.
        self.assertEqual(seen, [("behavior_repair", False, True), ("restore_best", False, True)])
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), repair.B3)
        delivery = next(entry for entry in self.ops() if entry["tool"] == "deliver")
        self.assertEqual((delivery["status"], delivery["params"]["require"], delivery["caller"]),
                         ("ok", "best_reachable", "strategy:controller"))

    def test_with_a_repair_left_the_delegation_asks_before_it_repairs(self):
        asked = []

        def answer(context):
            if context["advice"]["next"] is None:  # before the freeze: the mainline runs up to the first comparison
                return following.delegate()
            asked.append((context["advice"]["next"]["action"], context["acceptance"]["best_reachable"],
                          context["budget"]["behavior_repairs_left"]))
            return following.delegate() if len(asked) == 1 else [("deliver", {"reason": "As it is"})]
        result = self.drive(answer, [repair.B4], max_behavior_repairs=1)
        # The delegation stops before the repair, the advice's decision, and delivers nothing by itself.
        self.assertEqual((result["status"], asked), ("delivered_with_failures", [("behavior_repair", False, 1)] * 2))
        self.assertEqual(sum(entry["tool"] == "run_agent" for entry in self.ops()), 1)


class ClosableTests(unittest.TestCase):
    """acceptance.closable on written-out gaps."""

    def test_a_failed_comparison_and_what_waits_for_it_are_closable_until_the_gap_says_the_repairs_are_spent(self):
        closable = acceptance.closable
        failed = {"failed": True, "reason": "regressed", "failed_checks": ["check-1"]}
        for name in (COMPARISON, RETAINED):
            self.assertTrue(closable({}, name, failed), name)
            self.assertTrue(closable({}, name, {**failed, "behavior_repairs": {"used": 1, "max": 6}}), name)
            self.assertFalse(closable({}, name, {**failed, "behavior_repairs": {"used": 6, "max": 6}}), name)
            self.assertFalse(closable({}, name, {**failed, "behavior_repairs": {"used": 0, "max": 0}}), name)
        spent = {"behavior_repairs": {"used": 6, "max": 6}}
        self.assertFalse(closable({}, OBLIGATIONS, {"causes": ["failed", "comparison_not_passed"], **spent}))
        # A performance comparison that measured nothing because behavior is not accepted waits for the same repair.
        waiting = {"status": "not_measured", "reason": "behavior_acceptance_pending", "repairs": {"used": 0, "max": 2}}
        # (The gap of what was not measured: nothing ran slower.)
        self.assertEqual((closable(PERFORMANCE, performance_evidence.UNMEASURED, waiting),
                          closable(PERFORMANCE, performance_evidence.UNMEASURED, {**waiting, **spent})), (True, False))
        # No other gap reads the key: not a failed owner delivery check or installation (another run may pass).
        self.assertTrue(closable({}, "owner_delivery_checks_not_passed", {"failed_checks": ["candidate-check-1"], **spent}))
        self.assertTrue(closable({"installation_checks": [{"name": "smoke"}]}, "installation_not_passed",
                                 {"status": "failed", **spent}))
        for name in ("code_size_not_measured", "candidate_not_selected", "unresolved_unknowns"):
            self.assertTrue(closable({}, name, dict(spent)), name)

    def evaluate(self, report, repairs=None, config=None, profile="behavior", **evidence):
        """The acceptance of a candidate with the comparison ``report`` (test_advice's)."""
        given = dict(binding={"candidate": "candidate-1"}, verification=report, checks=None, installation=None,
                     coverage={"outcome": "ready", "issues": []}, baseline={"verification_status": "ready"},
                     selected="candidate-1", unstable=[], repairs=repairs)
        found = acceptance.evaluate_acceptance(config or {}, policy.PLAN, profile, **{**given, **evidence})
        return {name: (detail["failed"], detail["closable"], detail.get("behavior_repairs"))
                for name, detail in found["details"].items()}

    def test_the_report_writes_off_only_observed_failures_and_only_when_told_the_repairs_are_spent(self):
        spent = {"used": 6, "max": 6}
        # A check that failed beside one that timed out: the retained checks cannot pass while the first fails.
        mixed = policy.report("a", hung=("b",))
        self.assertEqual(self.evaluate(mixed), {COMPARISON: (True, True, None), RETAINED: (True, True, None)})
        self.assertEqual(self.evaluate(mixed, spent), {COMPARISON: (True, False, spent), RETAINED: (True, False, spent)})
        # A comparison that passed, and a screen: nothing to write off (a full comparison still closes the second).
        self.assertEqual(self.evaluate(policy.report(), spent), {})
        screen = self.evaluate(policy.report("a", deferred=("b",)), spent)
        self.assertEqual(screen[COMPARISON], (True, True, None))
        # The owner's delivery checks are never written off: one that did not pass may have timed out.
        config = {"candidate_checks": [{"name": "smoke", "argv": ["true"]}]}
        for status in ("failed", "timed_out"):
            checks = {"all_passed": False, "results": [{"name": "smoke", "status": status, "exit_code": 1}]}
            self.assertEqual(self.evaluate(policy.report(), spent, config, checks=checks),
                             {"owner_delivery_checks_not_passed": (True, True, None)}, status)
            beside = self.evaluate(policy.report("a"), spent, config, checks=checks)
            self.assertEqual((beside[COMPARISON], beside["owner_delivery_checks_not_passed"]),
                             ((True, False, spent), (True, True, None)), status)

    def test_a_performance_comparison_that_waits_for_behavior_stays_with_the_failed_comparison(self):
        spent = {"used": 6, "max": 6}

        def judged(report, repairs):
            found = self.evaluate(report, repairs, dict(PERFORMANCE), "delivery", performance=None)
            return found[performance_evidence.UNMEASURED]
        self.assertEqual(judged(policy.report("a"), None), (False, True, None))
        self.assertEqual(judged(policy.report("a"), spent), (False, False, spent))
        # Behavior passed: nothing waits on a repair, and the measurement can still be made.
        self.assertEqual(judged(policy.report(), spent), (False, True, None))

    def spent(self, rows, files, first=None, pending=False, action="deliver"):
        """acceptance.repairs_spent for a controller job at its limit of one repair, whose advice lists the
        candidates ``rows`` ((id, failing items of its full comparison)) with the generated ``files`` and
        would take ``action`` on the last of them; ``first``: the mainline's step before the advice."""
        state = SimpleNamespace(config={"strategy": {"name": "controller"}, "max_behavior_repairs": 1},
                                progress={"repair_attempts": 1}, checkpoint={"attempt": len(rows)}, history=[])
        advised = {"next": {"action": action, "candidate": rows[-1][0]},
                   "candidates": [{"candidate": name, "failures": count, "scope": "full"} for name, count in rows]}
        records = [{"id": name, "archive": {"files": held}} for name, held in files.items()]
        with patch.object(advice, "_preliminary", return_value=first), patch.object(advice, "advise", return_value=advised), \
                patch.object(acceptance.ledger, "candidates", return_value=records), \
                patch.object(acceptance, "_pending", return_value=pending):
            return acceptance.repairs_spent(state)

    def test_repairs_are_spent_when_no_other_code_the_job_saved_failed_less(self):
        used = {"used": 1, "max": 1}
        rows = [("candidate-1", 1), ("candidate-2", 2), ("candidate-3", 2)]
        one, two = {"core.py": "a" * 64}, {"core.py": "b" * 64}
        # The third is the first restored, and an intermittent check counted one more on it: the same code, which
        # no restore makes better. Before: the first one's count held the failure closable for good.
        self.assertEqual(self.spent(rows, {"candidate-1": one, "candidate-2": two, "candidate-3": one}), used)
        # Other files that failed less are a candidate still to restore.
        self.assertIsNone(self.spent(rows, {"candidate-1": one, "candidate-2": two, "candidate-3": two}))
        self.assertEqual(self.spent([("candidate-1", 2), ("candidate-2", 2)], {"candidate-1": one, "candidate-2": two}), used)
        same = {"candidate-1": one, "candidate-2": one}
        self.assertIsNone(self.spent(rows[:2], same, action="restore_best"))
        self.assertIsNone(self.spent(rows[:2], same, pending=True))
        # Each code counts by the newest full comparison of it: the first restored compared worse (4), so the
        # second was restored, and the first one's early count (2) is of code whose newest comparison is no better.
        # Before: that early count, of other files than the current candidate's, held the failure closable for good.
        again = [("candidate-1", 2), ("candidate-2", 3), ("candidate-3", 4), ("candidate-4", 3)]
        self.assertEqual(self.spent(again, {"candidate-1": one, "candidate-2": two, "candidate-3": one,
                                            "candidate-4": two}), used)
        self.assertIsNone(self.spent(again[:3], {"candidate-1": one, "candidate-2": two, "candidate-3": one}))

    def pending(self, *operations):
        """acceptance._pending for a job whose current candidate, candidate-2, was made by operation 5 and
        that ran ``operations`` after it."""
        made = {"seq": 5, "tool": "save_candidate", "status": "ok", "artifacts": [{"kind": "candidate", "id": "candidate-2"}]}
        history = [made, *({"seq": 6 + index, **operation} for index, operation in enumerate(operations))]
        state = SimpleNamespace(history=history, progress={}, config={})
        with patch.object(authoring, "unsaved", return_value=None), \
                patch.object(acceptance.ledger, "candidate", return_value="candidate-2"):
            return acceptance._pending(state)

    def test_output_is_pending_in_every_operation_that_started_and_not_only_in_one_that_returned(self):
        wrote = {"mode": "behavior_repair", "status": "completed", "changes": {"added": 0, "removed": 0, "modified": 1}}
        nothing = {**wrote, "changes": {"added": 0, "removed": 0, "modified": 0}}
        saved = [{"kind": "candidate", "id": "candidate-3"}]

        def batch(status, calls):
            return {"tool": "run_workspace_agents", "status": status, "result": None if calls is None else {"calls": calls}}
        self.assertFalse(self.pending())
        self.assertTrue(self.pending(batch("ok", [wrote])))
        self.assertFalse(self.pending(batch("ok", [nothing, {**wrote, "mode": "review"}, {**wrote, "status": "rejected"}])))
        # A batch that stopped the job once one of its calls had ended (another's session was refused), was held or
        # lost its worker: its line keeps the calls that ended, and they stay charged. Before: only a line that
        # returned was read, so the repair that had finished was written off with the failure.
        for status in ("stopped", "error", "cancelled", "interrupted", "running"):
            self.assertTrue(self.pending(batch(status, [wrote])), status)
            self.assertFalse(self.pending(batch(status, [nothing])), status)
            self.assertTrue(self.pending(batch(status, None)), status)  # what it left is not known
            group = {"tool": "run_parallel_agents", "status": status}
            self.assertTrue(self.pending(group), status)
            # A group's line keeps what each session left once they ended (a session the service refused stops
            # the job after that): judged like a batch's calls. Before: pending whatever the line said.
            self.assertTrue(self.pending({**group, "result": {"requests": [nothing, wrote]}}), status)
            self.assertFalse(self.pending({**group, "result": {"requests": [nothing, {**wrote, "status": "rejected"}]}}), status)
            # Reviewers write no code, also in a batch that did not return.
            reviewers = {"params": {"requests": [{"workspace_id": "w1", "role": "reviewer"}] * 2}}
            self.assertFalse(self.pending({**batch(status, None), **reviewers}), status)
            self.assertTrue(self.pending({**batch(status, None), "params": {"requests": [
                {"workspace_id": "w1", "role": "reviewer"}, {"workspace_id": "w2", "role": "repair"}]}}), status)
        # A group that returned is pending by the versions it saved; one that saved none left nothing.
        self.assertFalse(self.pending({"tool": "run_parallel_agents", "status": "ok", "result": {"outcome": "no_candidate"}}))
        self.assertTrue(self.pending({"tool": "run_parallel_agents", "status": "ok", "artifacts": saved}))
        self.assertTrue(self.pending({"tool": "save_workspace_candidate", "status": "stopped", "artifacts": saved}))
        # A call that never started (refused, invalid, skipped) left nothing.
        for status in ("blocked", "invalid", "skipped", "not_triggered"):
            self.assertFalse(self.pending(batch(status, None), {"tool": "run_parallel_agents", "status": status}), status)

    def test_only_a_step_the_mainline_takes_before_the_advice_holds_the_report(self):
        used, rows, files = {"used": 1, "max": 1}, [("candidate-1", 2)], {"candidate-1": {"core.py": "a" * 64}}
        unusable = execution.BaselineUnusable("No stable output comparison remains")
        # A baseline that is no usable oracle stops the mainline, and the job's agent may deliver with that gap.
        self.assertEqual(self.spent(rows, files, first=Stop(unusable, overridable=True)), used)
        self.assertEqual(self.spent(rows, files, first=DONE), used)  # delivered: the report its delivery read
        self.assertIsNone(self.spent(rows, files, first=Stop(unusable)))
        self.assertIsNone(self.spent(rows, files, first=Step("save_candidate", {"reason": "Drafts"}, caller="test")))

    def test_repairs_are_spent_only_in_a_controller_job_with_a_sealed_contract(self):
        progress = {"repair_attempts": 9}
        fixed = SimpleNamespace(config={"strategy": {"name": "fixed"}}, progress=progress, checkpoint={"attempt": 3})
        unsealed = SimpleNamespace(config={"strategy": {"name": "controller"}}, progress=progress, checkpoint=None)
        unlimited = SimpleNamespace(config={"strategy": {"name": "controller"}, "max_behavior_repairs": None},
                                    progress=progress, checkpoint={"attempt": 3})
        below = SimpleNamespace(config={"strategy": {"name": "controller"}}, progress={"repair_attempts": 5},
                                checkpoint={"attempt": 3})
        # None of them reads the advice (a state without a job directory would fail there).
        for state in (fixed, unsealed, unlimited, below):
            self.assertIsNone(acceptance.repairs_spent(state))

    def test_an_unstable_observation_is_closable_only_where_an_owner_attends(self):
        closable = acceptance.closable
        self.assertTrue(closable({}, UNSTABLE, {}))  # a fixed job, and one made before the setting
        self.assertTrue(closable({"strategy": {"owner_attends": True}}, UNSTABLE, {}))
        self.assertFalse(closable({"strategy": {"owner_attends": False}}, UNSTABLE, {}))


class GuideTests(unittest.TestCase):
    """What the controller's guide says of the three."""

    def test_the_guide_says_one_thing_about_what_a_limit_ends_in(self):
        guide = prompts.text("controller.guide")
        self.assertIn("When the author attempts or the behavior repairs run out, restore the best candidate you have "
                      "and deliver it with what it still fails.", guide)
        self.assertIn("do not deliver a failing candidate only because the time or the tokens end", guide)
        self.assertNotIn("when time or attempts run out", guide)
        for name in ("job.max_behavior_repairs", "budget.behavior_repairs_left", "repair_limit_reached"):
            self.assertIn(name, guide)
        # What best_reachable asks is said once, as the delivery decides it, in the guide and in a held delivery.
        self.assertNotIn("no failure and no gap with closable true", guide)
        self.assertIn("a failed comparison has closable false only at the limit on behavior repairs with nothing better "
                      "left to restore", guide)
        self.assertIn("at attempt_limit_reached too, it is held", guide)
        self.assertIn("At repair_limit_reached a delegation's delivery is made once the failed comparison's gap carries "
                      "behavior_repairs and is not closable", guide)
        self.assertIn("a failed comparison has it only at the limit on behavior repairs, with nothing better left to "
                      "restore", deliver.REQUIRE["best_reachable"])
        # Every call of role repair that is no performance repair counts, the one after a refused save too.
        self.assertIn("whatever it is for (failed checks, the owner's delivery checks, drafts that a save refused and "
                      "that the call writes again)", guide)
        self.assertIn("a gap that carries behavior_repairs (used and max) is not closable because the limit on behavior "
                      "repairs is reached and the job has nothing better than the candidate it holds", guide)
        self.assertIn("while other saved code failed fewer items in the newest full comparison of it", guide)
        self.assertIn("while an author batch or group ended without returning and its line does not say what its authors "
                      "left", guide)
        self.assertIn("save it and restore or merge it before that restore", guide)
        self.assertIn("A failed owner delivery check or installation step is never written off this way", guide)

    def test_the_guide_says_what_to_do_about_an_unstable_check_where_nobody_attends(self):
        guide = prompts.text("controller.guide")
        self.assertIn("give it at most one more repair call, and say in its instructions that the check is "
                      "intermittent", guide)
        self.assertIn("when the newest full comparison of the code passed, deliver, and the delivery lists the gap", guide)
        # The step it names is one the tools allow: the agent's own delivery, which requires nothing.
        self.assertIn("restore the best candidate (advice.accepted, else advice.best) and deliver it yourself with "
                      "deliver's default require (any)", guide)
        self.assertIn("A pass you get by running it again is still no pass", guide)
        self.assertIn("unstable_observations in a job nobody attends (job.owner_attends false)", guide)

    def test_the_guide_says_how_each_tool_counts_performance_repairs(self):
        guide = prompts.text("controller.guide.performance")
        self.assertIn("each repair request of a run_workspace_agents batch is one performance repair (two workspaces "
                      "that each repair are two)", guide)
        self.assertIn("a group of them given to run_parallel_agents (where the job has it) is one performance repair", guide)
        self.assertIn("job.performance.repairs_left", guide)
        self.assertNotIn("one for each call of run_workspace_agents", guide)


if __name__ == "__main__":
    unittest.main()
