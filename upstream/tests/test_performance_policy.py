# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The repair policy of a job that holds its candidates to the original's performance: behavior first,
then performance, then size. Units of the policy on written-out evidence; test_performance_job and
test_performance_fixed run whole jobs."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_advice as written
from nanolize import execution, job_tools, performance_evidence, prompts, rewrite_stages
from nanolize.job_tools import Refused, authoring, decide
from nanolize.strategies import advice, controller

PLAN = written.PLAN
SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
OFF = {"job_dir": "/nonexistent", "max_attempts": None, "max_optimization_attempts": 2}
ON = {**OFF, "performance": SETTINGS}
# A job whose owner names a number of optimization attempts of their own: its controller may call an author to
# optimize before any performance repair (advice.size_only). The policy itself schedules no optimization.
OWN = {**ON, "max_optimization_attempts": 3}
INSTALLED = {"status": "not_configured"}


def measured(status="failed", *slower, **percent):
    """A comparison's record with the criteria ``slower`` (ids) 40% slower than the original, or by
    ``percent`` (perf_1=90.0 for perf-1)."""
    names = [*slower, *[name.replace("_", "-") for name in percent]] or (["perf-1"] if status == "failed" else [])
    return {"status": status, "benchmarks": [
        {"id": name, "kind": "time", "capability": "core", "criterion": True, "status": "slower",
         "slower_percent": percent.get(name.replace("-", "_"), 40.0), "allowed_percent": 20} for name in names]}


def report(*failing, performance=None, **observed):
    """written.report with a performance comparison folded in, as a job that judges performance has it."""
    found = written.report(*failing, **observed)
    return found if performance is None else {**found, "performance": performance}


def step(number, mode, *failing, performance=None, **fields):
    """written.attempt whose evidence has the comparison folded in."""
    made = written.attempt(number, mode, *failing, **fields)
    if performance is not None and made["evidence"]:
        made["evidence"]["report"]["performance"] = performance
    return made


def progress(phase="initial", **fields):
    return {"phase": phase, "author_attempts": 1, "optimization_attempts": 0, **fields}


class DecisionTests(unittest.TestCase):
    """execution._repair_decision with a given progress: a function of its arguments."""

    def decide(self, found, state=None, config=ON):
        decision = execution._repair_decision(config, PLAN, found, True, INSTALLED, 3, progress=state or progress(),
                                              time_left=True, tokens_left=True)
        return decision["next_action"], decision["reason"], decision["retry"], decision["stop_reason"]

    def test_a_candidate_that_keeps_the_behavior_and_is_slower_gets_a_performance_repair(self):
        slower = report(performance=measured())
        self.assertEqual(self.decide(slower), ("performance_repair", "retrying_performance", True, None))
        # One that holds the original's performance needs no author: the policy schedules no optimization,
        # whatever number of them the owner allows.
        for config in (ON, OWN):
            self.assertEqual(self.decide(report(performance=measured("passed")), config=config),
                             (None, "no_executed_failures", False, None))
        decision = execution._repair_decision(ON, PLAN, slower, True, INSTALLED, 3, progress=progress(), time_left=True)
        self.assertEqual(decision["performance"], {"status": "failed", "failed": ["perf-1"]})

    def test_behavior_and_delivery_come_before_performance(self):
        self.assertEqual(self.decide(report("a", performance=measured()))[:2], ("behavior_repair", "retrying_failed_checks"))
        decision = execution._repair_decision({**ON, "repair_mode": "bounded", "max_attempts": 5}, PLAN,
                                              report(performance=measured()), False, INSTALLED, 3,
                                              progress=progress(), time_left=True, tokens_left=True)
        self.assertEqual(decision["next_action"], "delivery_repair")  # the owner's delivery checks failed

    def test_a_measurement_that_shows_no_slower_benchmark_asks_for_no_repair(self):
        for status in ("inconclusive", "no_criteria", "not_evaluated", "passed"):
            with self.subTest(status):
                self.assertEqual(self.decide(report(performance=measured(status))), (None, "no_executed_failures", False, None))
        self.assertEqual(self.decide(report()), (None, "no_executed_failures", False, None))  # nothing measured yet

    def test_the_owners_limit_on_performance_repairs_ends_them_without_a_stop_and_the_candidate_is_delivered(self):
        slower = report(performance=measured())
        self.assertEqual(self.decide(slower, progress(performance_repair_attempts=1))[0:3],
                         ("performance_repair", "retrying_performance", True))
        # Spent: no stop, and nothing else to try. The candidate is delivered, and the decision says which limit
        # ended the repairs; the optimizations the owner allows, spent or not, are no step of the policy's.
        for spent in (0, 2):
            self.assertEqual(self.decide(slower, progress(performance_repair_attempts=2, optimization_attempts=spent)),
                             (None, "performance_repair_limit_reached", False, None))
        none_allowed = {**ON, "performance": {**SETTINGS, "max_repairs": 0}}
        self.assertEqual(self.decide(slower, config=none_allowed), (None, "performance_repair_limit_reached", False, None))
        self.assertEqual(self.decide(slower, progress(author_attempts=4), {**ON, "max_attempts": 4}),
                         ("performance_repair", "attempt_limit_reached", False, None))

    def test_an_optimization_that_slows_a_benchmark_the_remembered_candidate_passed_is_undone(self):
        slower = report(performance=measured())
        kept = {"attempt": 1, "tokens": 10, "performance": "passed"}
        self.assertEqual(self.decide(slower, progress("task_optimization", accepted=kept)),
                         ("restore", "restoring_accepted_candidate", True, None))
        # What was remembered did not pass either: nothing better to return to, so the repair is for speed.
        for known in ("failed", "not_measured"):
            self.assertEqual(self.decide(slower, progress("task_optimization", accepted={**kept, "performance": known}))[0],
                             "performance_repair")
        self.assertEqual(self.decide(slower, progress("task_optimization"))[0], "performance_repair")
        # An optimization that kept the performance and broke behavior is undone as it always was.
        self.assertEqual(self.decide(report("a", performance=measured("passed")),
                                     progress("task_optimization", accepted=kept))[0], "restore")

    def test_an_optimization_of_a_slower_candidate_is_undone_when_a_benchmark_does_worse_than_before_it(self):
        kept = {"attempt": 3, "tokens": 10, "performance": "failed", "slower": {"perf-1": 40.0, "perf-4": None}}
        state = progress("task_optimization", accepted=kept, performance_repair_attempts=2)

        def decided(found):
            decision = execution._repair_decision(ON, PLAN, report(performance=found), True, INSTALLED, 4, progress=state,
                                                  time_left=True, tokens_left=True)
            return decision["next_action"], decision["performance"].get("slowed")
        # As slow as it was (inside the benchmark's allowed difference of what it ran before): the optimization stays.
        self.assertEqual(decided(measured(perf_1=40.0)), (None, None))
        self.assertEqual(decided(measured(perf_1=60.0)), (None, None))  # 1.6 / 1.4 is 14% slower than before it
        # Slower still by more than that, or a benchmark that did not fail before it: undone.
        self.assertEqual(decided(measured(perf_1=75.0)), ("restore", ["perf-1"]))
        self.assertEqual(decided(measured(perf_1=40.0, perf_2=30.0)), ("restore", ["perf-2"]))
        raised = {"status": "failed", "benchmarks": [{"id": "perf-1", "kind": "time", "capability": "core",
                                                      "criterion": True, "status": "error", "error_type": "ValueError"}]}
        self.assertEqual(decided(raised), ("restore", ["perf-1"]))  # it ran slower before; now it cannot run
        counted = {"status": "failed", "benchmarks": [{"id": "perf-4", "kind": "count", "capability": "core",
                                                       "criterion": True, "status": "slower", "reason": "bound_exceeded"}]}
        self.assertEqual(decided(counted), (None, None))  # a count that failed before fails again: no worse
        # A remembered candidate that was never measured gives nothing to tell this one from.
        self.assertEqual(execution._repair_decision(
            ON, PLAN, report(performance=measured(perf_1=90.0)), True, INSTALLED, 4,
            progress=progress("task_optimization", accepted={"attempt": 3, "tokens": 10, "performance": "not_measured"},
                              performance_repair_attempts=2), time_left=True, tokens_left=True)["next_action"], None)

    def test_a_benchmark_the_remembered_measurement_left_undecided_does_not_undo_an_optimization(self):
        # The remembered candidate's comparison: perf-1 too noisy to decide, perf-2 85% slower. The repairs are
        # spent, and an optimization that touched neither benchmark is measured: perf-1 now reads 29.8% slower.
        before = {"status": "failed", "benchmarks": [
            {"id": "perf-1", "kind": "time", "capability": "core", "criterion": True, "status": "inconclusive",
             "reason": "too_noisy"},
            {"id": "perf-2", "kind": "time", "capability": "core", "criterion": True, "status": "slower",
             "slower_percent": 85.0, "allowed_percent": 20}]}
        kept = {"attempt": 3, "tokens": 10, "performance": "failed", "slower": performance_evidence.slower_by(before)}
        decision = execution._repair_decision(
            ON, PLAN, report(performance=measured(perf_1=29.8, perf_2=85.3)), True, INSTALLED, 4,
            progress=progress("task_optimization", accepted=kept, performance_repair_attempts=2),
            time_left=True, tokens_left=True)
        # Before: restore, slowed ["perf-1"]: the first decided reading of perf-1 was taken for the optimization's
        # doing, and the second optimization was undone for it too.
        self.assertEqual((decision["next_action"], decision["reason"], decision["performance"].get("slowed")),
                         (None, "performance_repair_limit_reached", None))
        self.assertEqual(kept["slower"], {"perf-2": 85.0, "perf-1": None})
        self.assertEqual(performance_evidence.worse(ON, report(performance=measured(perf_1=29.8, perf_2=85.3)), kept), [])
        # A benchmark the remembered candidate passed is still told from it.
        self.assertEqual(performance_evidence.worse(ON, report(performance=measured(perf_2=85.0, perf_3=30.0)), kept),
                         ["perf-3"])

    def test_a_performance_repair_that_breaks_behavior_is_undone(self):
        kept = {"attempt": 1, "tokens": 10, "performance": "failed"}
        self.assertEqual(self.decide(report("a"), progress("performance_repair", accepted=kept, performance_repair_attempts=1)),
                         ("restore", "restoring_accepted_candidate", True, None))
        # One that keeps the behavior stays, also when it is still slower: the next repair starts from it.
        self.assertEqual(self.decide(report(performance=measured()),
                                     progress("performance_repair", accepted=kept, performance_repair_attempts=1))[0],
                         "performance_repair")

    def test_a_job_without_the_switch_decides_as_if_the_report_held_no_comparison(self):
        states = (progress(), progress("task_optimization", accepted={"attempt": 1, "tokens": 10}),
                  progress("behavior_repair", author_attempts=3), progress("restore", stop_reason="repair_stalled"))
        founds = (report("a"), report("a", "b"), report(hung=("b",)), report())
        for state in states:
            for found in founds:
                with self.subTest(state=state["phase"], status=found["status"]):
                    plain = execution._repair_decision(OFF, PLAN, found, True, INSTALLED, 3, progress=dict(state),
                                                       time_left=True, tokens_left=True)
                    carrying = execution._repair_decision(OFF, PLAN, {**found, "performance": measured()}, True,
                                                          INSTALLED, 3, progress=dict(state), time_left=True,
                                                          tokens_left=True)
                    self.assertEqual(carrying, plain)
                    self.assertNotIn("performance", plain)


class ReplayTests(unittest.TestCase):
    """The policy on a job's written-out attempts (strategies.advice.replay)."""

    def replay(self, steps, config=ON):
        state, decisions = advice.replay(config, PLAN, steps, True)
        return state, [decision and (decision["next_action"], decision["reason"]) for decision in decisions]

    def test_performance_repairs_are_counted_apart_and_the_repaired_candidate_is_remembered_before_a_smaller_one(self):
        state, decisions = self.replay([
            step(1, "initial", performance=measured(), tokens=10),
            step(2, "performance_repair", performance=measured("passed"), tokens=14)])
        self.assertEqual(decisions, [("performance_repair", "retrying_performance"), (None, "no_executed_failures")])
        self.assertEqual((state["performance_repair_attempts"], state["author_attempts"]), (1, 2))
        # The repair grew the code, and it is still the candidate a later undoing returns to.
        self.assertEqual(state["accepted"], {"attempt": 2, "tokens": 14, "performance": "passed", "slower": {}})

    def test_two_repairs_that_leave_it_slower_end_in_a_delivery(self):
        state, decisions = self.replay([
            step(1, "initial", performance=measured(), tokens=10),
            step(2, "performance_repair", performance=measured(), tokens=12),
            step(3, "performance_repair", performance=measured(), tokens=15)])
        self.assertEqual(decisions[-1], (None, "performance_repair_limit_reached"))
        self.assertEqual(state["performance_repair_attempts"], 2)
        self.assertNotIn("stop_reason", state)
        # Each accepted repair became the candidate a later undoing returns to, though it grew.
        self.assertEqual(state["accepted"], {"attempt": 3, "tokens": 15, "performance": "failed", "slower": {"perf-1": 40.0}})

    def test_after_spent_repairs_an_optimization_that_slows_a_failing_benchmark_further_is_undone(self):
        # The optimization is the controller's own call: after a performance repair one may start (advice.size_only).
        steps = [step(1, "initial", performance=measured(), tokens=10),
                 step(2, "performance_repair", performance=measured(), tokens=12),
                 step(3, "performance_repair", performance=measured(), tokens=13),
                 step(4, "task_optimization", performance=measured(perf_1=95.0), tokens=9),
                 step(5, "restore", source="restore", performance=measured(), tokens=13)]  # candidate 3's bytes again
        state, decisions = self.replay(steps)
        self.assertEqual(decisions[2:4], [(None, "performance_repair_limit_reached"),
                                          ("restore", "restoring_accepted_candidate")])
        self.assertEqual(state["failed_optimizations"], [{
            "attempt": 4, "phase": "task_optimization", "reason": "performance_not_preserved", "failed_checks": [],
            "failed_benchmarks": ["perf-1"]}])
        self.assertEqual((state["accepted"]["attempt"], state["reverted_performance"]), (3, ["perf-1"]))

    def test_a_failing_candidate_needs_no_measurement_to_be_decided(self):
        broken = written.attempt(2, "performance_repair", "a")  # no comparison folded in: none was made
        state, decisions = self.replay([step(1, "initial", performance=measured()), broken])
        self.assertEqual(decisions[-1], ("restore", "restoring_accepted_candidate"))
        self.assertEqual(state["accepted"]["attempt"], 1)

    def test_an_optimization_that_was_undone_for_performance_is_kept_with_the_benchmarks_it_slowed(self):
        state, decisions = self.replay([
            step(1, "initial", performance=measured("passed")),
            step(2, "task_optimization", performance=measured("failed", "perf-2", "perf-5"), tokens=8),
            step(3, "restore", source="restore", performance=measured("passed"))], OWN)
        self.assertEqual(decisions[:2], [(None, "no_executed_failures"),  # the optimization is the controller's call
                                         ("restore", "restoring_accepted_candidate")])
        self.assertEqual(state["failed_optimizations"], [{
            "attempt": 2, "phase": "task_optimization", "reason": "performance_not_preserved", "failed_checks": [],
            "failed_benchmarks": ["perf-2", "perf-5"]}])
        self.assertEqual((state["reverted_performance"], state["reverted_failures"]), (["perf-2", "perf-5"], []))
        self.assertEqual(state["accepted"]["attempt"], 1)  # the smaller, slower one never took its place

    def test_an_optimization_that_broke_behavior_is_kept_as_before_and_names_no_benchmark(self):
        state, _ = self.replay([
            step(1, "initial", performance=measured("passed")), step(2, "task_optimization", "a"),
            step(3, "restore", source="restore", performance=measured("passed"))], OWN)
        self.assertEqual(state["failed_optimizations"][0]["reason"], "behavior_not_accepted")
        self.assertNotIn("failed_benchmarks", state["failed_optimizations"][0])
        self.assertEqual(state["reverted_performance"], [])

    def test_a_job_without_the_switch_replays_as_if_no_comparison_had_been_made(self):
        def steps(carrying):
            found = measured() if carrying else None
            return [step(1, "initial", performance=found), step(2, "task_optimization", "a", performance=found),
                    step(3, "restore", source="restore", performance=found)]
        self.assertEqual(self.replay(steps(True), OFF), self.replay(steps(False), OFF))
        state, _ = self.replay(steps(True), OFF)
        self.assertFalse([key for key in state if "performance" in key])
        self.assertNotIn("performance", state["accepted"])


class StageTests(unittest.TestCase):
    def test_performance_ranks_the_remembered_candidate_before_its_size(self):
        kept = {"attempt": 1, "tokens": 100, "performance": "failed"}
        smaller, larger = {"total_tokens": 80}, {"total_tokens": 150}
        self.assertTrue(rewrite_stages.replaces(None, larger, "initial", 1, "failed"))
        self.assertTrue(rewrite_stages.replaces(kept, larger, "performance_repair", 2, "passed"))
        faster = {**kept, "performance": "passed"}
        self.assertFalse(rewrite_stages.replaces(faster, smaller, "task_optimization", 2, "failed"))
        self.assertFalse(rewrite_stages.replaces(faster, smaller, "task_optimization", 2, "not_measured"))
        # Between two of the same kind the size decides, and an accepted optimization replaces as before.
        self.assertTrue(rewrite_stages.replaces(kept, smaller, "behavior_repair", 2, "failed"))
        self.assertFalse(rewrite_stages.replaces(kept, larger, "restore", 2, "not_measured"))
        self.assertTrue(rewrite_stages.replaces(faster, larger, "task_optimization", 2, "passed"))
        # So does an accepted performance repair that is still slower: the next one that breaks behavior
        # returns to it, not to the candidate before both.
        self.assertTrue(rewrite_stages.replaces(kept, larger, "performance_repair", 2, "failed"))
        # A candidate that does worse on a benchmark than the remembered one never takes its place: it is undone.
        self.assertFalse(rewrite_stages.replaces(kept, smaller, "task_optimization", 2, "failed", True))
        self.assertFalse(rewrite_stages.replaces(kept, smaller, "initial", 1, "passed"))  # the same attempt again

    def test_a_job_without_the_switch_remembers_by_size_alone_and_keeps_no_class(self):
        kept = {"attempt": 1, "tokens": 100}
        self.assertTrue(rewrite_stages.replaces(kept, {"total_tokens": 80}, "behavior_repair", 2))
        self.assertFalse(rewrite_stages.replaces(kept, {"total_tokens": 100}, "behavior_repair", 2))
        self.assertTrue(rewrite_stages.replaces(kept, {"total_tokens": 150}, "task_optimization", 2))
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(rewrite_stages, "snapshot", side_effect=lambda _, kind, attempt: {"attempt": attempt}):
            state = {"phase": "initial"}
            found = {"candidate_git_head": "0" * 40, "actual_size": {"complete": True, "total_tokens": 100}}
            rewrite_stages.remember(Path(directory), state, found, 1)
            self.assertEqual(state["accepted"], {"attempt": 1, "candidate_git_head": "0" * 40, "tokens": 100})
            rewrite_stages.remember(Path(directory), state, {**found, "actual_size": {"complete": True, "total_tokens": 120}},
                                    2, "passed")
            self.assertEqual((state["accepted"]["attempt"], state["accepted"]["performance"]), (2, "passed"))

    def test_the_stage_feedback_names_performance_only_in_a_job_that_judges_it(self):
        state = {**rewrite_stages.initial_state(), "reverted_performance": ["perf-3"]}
        plain = rewrite_stages.feedback(state, "task_optimization")
        self.assertEqual(plain["priority"], ["retained_behavior", "source_configuration_tokens"])
        self.assertNotIn("reverted_performance", plain)
        judged = rewrite_stages.feedback(state, "task_optimization", performance=True)
        self.assertEqual(judged, {**plain, "priority": ["retained_behavior", "performance", "source_configuration_tokens"],
                                  "reverted_performance": ["perf-3"]})
        repair = rewrite_stages.feedback(state, "performance_repair", performance=True)
        self.assertEqual((repair["local_code_growth_allowed"], repair["defer_unrelated_simplification"],
                          repair["instruction"]), (True, True, prompts.text("author.feedback.performance_repair")))

    def test_the_public_progress_gains_its_three_fields_only_when_given_them(self):
        state = rewrite_stages.initial_state()
        plain = rewrite_stages.public_progress(state, accepted=True, budget_status="met", max_optimization_attempts=2)
        self.assertFalse([key for key in plain if "performance" in key])
        fields = {"performance_acceptance": "not_preserved", "performance_repair_attempts": 2, "max_performance_repairs": 2}
        self.assertEqual(rewrite_stages.public_progress(state, accepted=True, budget_status="met",
                                                        max_optimization_attempts=2, performance=fields), {**plain, **fields})


class CountingTests(unittest.TestCase):
    """authoring.spend and refund: the three kinds of author work after the first implementation."""

    def setUp(self):
        for name in ("_author_time_left", "_tokens_left"):
            self.enterContext(patch.object(execution, name, return_value=True))
        self.config = {**ON, "max_attempts": 10}

    def test_a_performance_repair_is_charged_to_its_own_counter_and_is_no_behavior_repair(self):
        state = rewrite_stages.initial_state()
        authoring.spend(self.config, state, ["repair"], ["performance_repair"])
        self.assertEqual((state["author_attempts"], state["repair_attempts"], state["performance_repair_attempts"]), (1, 0, 1))
        authoring.spend(self.config, state, ["repair", "repair", "optimize"],
                        ["behavior_repair", "performance_repair", "task_optimization"])
        self.assertEqual((state["author_attempts"], state["repair_attempts"], state["performance_repair_attempts"],
                          state["optimization_attempts"]), (4, 1, 2, 1))
        with self.assertRaisesRegex(Refused, r"limit on performance repairs does not allow this request: it needs 1, "
                                             r"0 are left \(2 of 2 used\)"):
            authoring.spend(self.config, state, ["repair"], ["performance_repair"])
        self.assertEqual(state["author_attempts"], 4)  # refused before anything was charged
        authoring.spend(self.config, state, ["repair"], ["behavior_repair"])  # behavior repairs have a limit of their own
        authoring.refund(state, ["repair", "repair"], ["performance_repair", "behavior_repair"])
        self.assertEqual((state["author_attempts"], state["repair_attempts"], state["performance_repair_attempts"]), (3, 1, 1))

    def test_without_modes_a_call_is_charged_as_it_always_was_and_no_counter_appears(self):
        state = rewrite_stages.initial_state()
        # Three optimizations, a number of the owner's: under the default one that could only be for size is
        # refused while the job has made no performance repair (advice.size_only).
        with self.assertRaisesRegex(Refused, "could only be for size"):
            authoring.spend(self.config, state, ["optimize"])
        self.assertEqual(state, rewrite_stages.initial_state())  # refused before anything was charged
        authoring.spend({**self.config, "max_optimization_attempts": 3}, state, ["implement", "repair", "optimize"])
        authoring.refund(state, ["repair"])
        self.assertEqual(state, {**rewrite_stages.initial_state(), "author_attempts": 2, "optimization_attempts": 1})


class ReserveTests(unittest.TestCase):
    """The time kept for verifying and delivering the final candidate (execution._work_deadline)."""

    def setUp(self):
        self.job = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def journal(self, tool, seconds, outcome="passed", **result):
        job_tools._append(self.job, {"kind": "op", "session": 1, "tool": tool, "status": "ok", "outcome": outcome,
                                     "params": {}, "result": result, "duration_seconds": seconds})

    def test_only_a_call_that_measured_counts_as_what_a_measurement_takes(self):
        self.journal("compare_behavior", 100, "checks_passed")
        self.journal("compare_performance", 0.01, "not_evaluated")  # recorded why nothing ran
        self.assertEqual(execution._wrap_up(self.job), {"compare_behavior": 100})
        self.journal("compare_performance", 50, "failed")
        self.journal("compare_performance", 0.02, "failed", repeated=True)  # answered with the record it had
        self.journal("compare_performance", 0.01, "no_criteria")
        self.assertEqual(execution._wrap_up(self.job), {"compare_behavior": 100, "compare_performance": 50})
        self.assertEqual(execution._measured_wrap_up(self.job), 150)

    def test_until_a_job_has_measured_once_what_validating_the_benchmarks_took_stands_for_it(self):
        from nanolize import performance
        with patch.object(performance, "contract", return_value={"validation_seconds": 40.0}) as contract:
            self.assertEqual(execution._performance_reserve(ON, self.job, {}), 40.0)
            self.assertEqual(execution._performance_reserve(ON, self.job, {"compare_performance": 12}), 0)
            self.assertEqual(execution._performance_reserve(OFF, self.job, {}), 0)
            self.assertEqual(contract.call_count, 1)  # a job without the switch reads no contract
        for found in ({"validation_seconds": "long"}, {}, None):
            with patch.object(performance, "contract", return_value=found):
                self.assertEqual(execution._performance_reserve(ON, self.job, {}), 0)
        with patch.object(performance, "contract", side_effect=ValueError("not a contract")):
            self.assertEqual(execution._performance_reserve(ON, self.job, {}), 0)


class FixedStepTests(unittest.TestCase):
    def test_a_job_that_judges_performance_measures_it_after_the_installation_check_as_the_last_step(self):
        self.assertEqual(decide.verify_steps(ON), ("run_checks", "compare_behavior", "check_installation",
                                                   "compare_performance"))
        self.assertEqual(decide.VERIFY, ("run_checks", "compare_behavior", "check_installation"))
        self.assertEqual(decide.verify_steps(OFF), decide.VERIFY)
        self.assertEqual(decide.verify_steps(None), decide.VERIFY)
        done = [{"tool": "run_checks"}, {"tool": "compare_behavior", "result": {"cleared": False}},
                {"tool": "check_installation"}]
        self.assertEqual(decide.unverified(done, ON), ["compare_performance"])
        self.assertEqual(decide.unverified(done, OFF), [])
        self.assertEqual(decide.unverified(done), [])
        self.assertEqual(advice.ROLES["performance_repair"], "repair")
        self.assertEqual(list(advice.OBSERVE), ["checks", "verification", "installation", "performance"])


class ControllerToolTests(unittest.TestCase):
    """A job's controller is shown, and may call, compare_performance only when its owner turned
    performance acceptance on."""

    def setUp(self):
        job_tools._load()

    def names(self, config):
        return controller.answer_schema(config=config)["properties"]["calls"]["items"]["properties"]["tool"]["enum"]

    def test_the_tool_is_offered_to_the_jobs_that_have_it_and_to_no_other(self):
        spec = job_tools.lookup("compare_performance")
        self.assertTrue(job_tools.offered(spec, ON))
        for config in (OFF, {}, None):
            self.assertFalse(job_tools.offered(spec, config))
        self.assertIn("compare_performance", self.names(ON))
        self.assertEqual(self.names(OFF), self.names(None))
        self.assertEqual(sorted(set(self.names(ON)) - set(self.names(OFF))), ["compare_performance"])
        self.assertTrue(all(job_tools.offered(other, None) for other in job_tools.tools() if other is not spec))
        self.assertIn("compare_performance", [item["name"] for item in job_tools.catalog()])  # by hand, it is known

    def test_an_answer_that_calls_the_tool_in_a_job_without_it_names_an_unknown_tool(self):
        calls = [{"tool": "compare_performance", "arguments_json": "{}", "request_id": None, "background": None}]
        runnable, dropped, errors = controller.parse(calls, config=OFF)
        self.assertEqual((runnable, dropped[0]["status"], errors), ([], "invalid", ["call 1 (compare_performance): unknown tool"]))
        self.assertEqual(controller.parse(calls)[2], errors)  # no job given: the tools of every job
        self.assertEqual(controller._judged({"status": "completed", "result": {"calls": calls, "reason": "r"}}, False, config=OFF)["outcome"],
                         "invalid")
        runnable, dropped, errors = controller.parse(calls, config=ON)
        self.assertEqual((runnable, dropped, errors), ([{"tool": "compare_performance", "params": {}}], [], []))

    def test_the_rounds_context_lists_the_tool_only_in_a_job_that_has_it(self):
        def listed(config):
            state = job_tools.JobState(config, None, {}, (), ())
            return [item["name"] for item in controller._tools(state)]
        self.assertIn("compare_performance", listed(ON))
        self.assertNotIn("compare_performance", listed(OFF))
        self.assertEqual(len(listed(ON)), len(listed(OFF)) + 1)

    def test_the_guide_gains_its_paragraph_only_when_the_context_says_the_job_judges_performance(self):
        context = {"round": 1, "tools": [], "job": {"phase": "frozen"}}
        plain = controller._prompt(context)
        self.assertEqual(plain, prompts.text("controller.guide") + "\n" + controller._line(context))
        judged = copy.deepcopy(context)
        judged["job"]["performance"] = {"tolerance_percent": 20, "max_repairs": 2, "repairs_used": 0, "criteria": 3}
        self.assertEqual(controller._prompt(judged), prompts.text("controller.guide") + "\n"
                         + prompts.text("controller.guide.performance") + "\n" + controller._line(judged))
        self.assertNotIn("performance", json.dumps(context))


if __name__ == "__main__":
    unittest.main()
