# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the parallel mainline and a controller's delegation meet performance acceptance and the
reviewer role: what a review of the merged advice found (each test failed before its fix), and two
walks that nothing covered.

- The mainline writes a split's request again only when the call can start: a repair request on a
  candidate whose performance comparison failed is a performance repair, and the owner's limit on
  those refuses it once they are spent. A step of the mainline that is refused ends the job.
- A performance repair that a stop ended before its line held a result is still one the job
  charged: the advice counts it, and advises no repair that the tool refuses.
- A reviewer writes nothing: its call neither ends the layers of a first implementation nor drops
  the requests of a split that wait to be written again.
- A delegation stops after a measurement that failed and before the performance repair, and goes on
  from one that passed up to the delivery.
- The parallel mainline of a job that judges performance writes its layers, compares, measures
  once, and repairs for performance with one author call at a time.
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_flexible_follow as follow
import test_next_loop as loop
import test_parallel_mainline as mainline
import test_performance_flexible as flexible
import test_performance_job as judged
from test_flexible_follow import call, delegate
from test_next_loop import MAINLINE, rounds
from test_parallel_mainline import scoped, short
from nanolize import execution as ex
from nanolize import job_runner, performance, prompts
from nanolize.job_tools import invoke, ledger, read_state
from nanolize.strategies import Step, advice, controller

NO_ANSWER = {"status": "failed", "usage": {"total_tokens": None}, "result": None}
FASTER = loop.GOOD + "# faster\n"


class Judging:
    """A job of another fixture whose owner turned performance acceptance on (``settings``)."""
    settings = judged.SETTINGS

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(performance, "contract", return_value=judged.CONTRACT))

    def direct_job(self, owner, key="direct"):
        job, config = fixture.ExecutionTests.direct_job(self, owner, key)
        config["performance"] = dict(self.settings)
        ex._save(Path(config["job_dir"]) / "config.json", config)
        return job, config


class RerunLimitTests(flexible.Job, unittest.TestCase):
    """Parallel mode, and one performance repair allowed."""
    settings = {**flexible.SETTINGS, "max_repairs": 1}

    def test_the_mainline_writes_no_repair_request_again_that_the_performance_repair_limit_refuses(self):
        self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=8)
        # The one performance repair the owner allows, as a split: request 1 adds a file, request 2 changes none.
        split = self.group("split", "util", "good", role="repair")
        self.assertEqual((split["outcome"], split["mode"], [bool(item["candidate_id"]) for item in split["requests"]]),
                         ("partial", "performance_repair", [True, False]), split)
        self.assertEqual(self.progress()["performance_repair_attempts"], 1)
        # The controller verified the split's candidate itself: behavior kept, still slower.
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.measure()[0]["outcome"], "failed")
        state = self.job_state()
        self.assertEqual(ledger.candidate(state), split["candidate_id"])
        # The request that saved nothing would be written again by a repair call, which is a performance repair
        # here and one too many: the tool would refuse it ("The owner's limit on performance repairs does not allow
        # this request"), and a step of the mainline that is refused ends the job ("Strategy chose a tool its
        # state does not allow"). So the mainline writes no such request again.
        reruns = advice._authored(state)["reruns"]
        self.assertEqual([(request["role"], request["instructions"]) for request in reruns], [("repair", "good")])
        self.assertFalse(advice._callable(state, "repair"))
        self.assertIsNone(advice._rerun(state, reruns))
        # While a repair is left such a request is written again, and another role's call is not held to this limit.
        with patch.dict(self.config["performance"], {"max_repairs": 2}):
            self.assertTrue(advice._callable(self.job_state(), "repair"))
            self.assertEqual(advice._rerun(self.job_state(), reruns), Step("run_agent", reruns[0], caller=advice.CALLER))
        self.assertTrue(advice._callable(self.job_state(), "implement"))
        # The job's step is the advice's own: the repairs are spent, so the candidate is delivered as it is.
        advised = advice.advise(state)["next"]
        self.assertEqual((advised["action"], advised["reason"]), ("deliver", "performance_repair_limit_reached"))
        step, action = advice.mainline(state)
        self.assertIsInstance(step, Step)
        self.assertEqual((step.tool, action), ("select_candidate", "deliver"))
        with patch("nanolize.effort_runner.run_agent", return_value=NO_ANSWER):
            job_runner._advance(self.config, hold=False)
        last = self.job_state().history[-1]
        self.assertEqual((last["tool"], last["status"]), ("select_candidate", "ok"))


class UnreceiptedTests(flexible.Job, unittest.TestCase):
    """A performance repair, charged and sealed before its author starts, that a stop then ended: its line
    holds no result (a group) or no receipt (one call), so nothing on it says its mode."""
    settings = {**flexible.SETTINGS, "max_repairs": 1}

    def counted(self):
        ex._recover_checkpoint(self.config)  # what a resume does first
        state = read_state(self.config)
        charged = state.progress.get("performance_repair_attempts", 0)
        replayed = advice.policy_progress(state).get("performance_repair_attempts", 0)
        step = advice.step(state)
        taken = invoke(self.config, step.tool, step.params, caller=step.caller)
        return charged, replayed, advice.advise(state)["next"]["action"], taken.get("outcome")

    def stopped(self, tool, **params):
        self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        with patch.object(ex, "_run_runner", side_effect=ex.JobStopped("The owner stopped the job")), \
                self.assertRaises(ex.JobStopped):
            self.call(tool, **params)
        return self.counted()

    def test_a_group_of_performance_repairs_that_a_stop_ended_is_counted_as_the_job_charged_it(self):
        charged, replayed, action, outcome = self.stopped(
            "run_parallel_agents", group="split", reason="In parallel",
            requests=[{"role": "repair", "instructions": text} for text in ("util", "good")])
        # Before: the advice counted none, advised one more performance repair, and its step was blocked.
        self.assertEqual((charged, replayed), (1, 1))
        self.assertNotEqual((action, outcome), ("performance_repair", "blocked"))
        self.assertNotEqual(outcome, "blocked")

    def test_a_single_performance_repair_that_a_stop_ended_is_counted_as_the_job_charged_it(self):
        charged, replayed, action, outcome = self.stopped("run_agent", role="repair")
        self.assertEqual((charged, replayed), (1, 1))
        self.assertNotEqual(outcome, "blocked")

    def test_a_behavior_repair_without_a_receipt_stays_one(self):
        # Nothing was charged as a performance repair: the call's role names its mode, as before.
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        with patch.object(ex, "_run_runner", side_effect=ex.JobStopped("The owner stopped the job")), \
                self.assertRaises(ex.JobStopped):
            self.call("run_agent", role="repair")
        ex._recover_checkpoint(self.config)
        state = read_state(self.config)
        modes = [mode for step in advice.recorded(state) for mode in step["authors"]]
        self.assertEqual((state.progress.get("performance_repair_attempts", 0), modes[-1]), (0, "behavior_repair"))


class ReviewerTests(mainline.Job, unittest.TestCase):
    """A controller may call a reviewer (its report comes back in the call's result); a reviewer changes no file."""

    def reviewed(self):
        before = self.drafts()
        review = self.call("run_agent", role="reviewer")
        self.assertEqual((review["outcome"], review["mode"], self.drafts() == before), ("completed", "review", True))

    def test_a_reviewer_call_between_two_layers_does_not_end_the_layers(self):
        self.begin(max_attempts=8)  # core and extra are a scope each; scope-2 builds on scope-1
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-1"))
        self.walk_one()
        self.assertEqual(self.walk_one()["outcome"], "done")  # save_candidate
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))  # the next layer
        self.reviewed()
        walked = advice._authored(read_state(self.on))
        self.assertEqual((walked["layered"], sorted(walked["written"])), (True, ["scope-1"]))
        # The reviewer wrote nothing: the second layer is still to be written. Before, the mainline compared a
        # candidate that lacked it.
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))
        # Any other call of the controller's that writes drafts still takes over, as before.
        self.assertEqual(self.call("run_agent", role="repair")["outcome"], "completed")
        self.assertFalse(advice._authored(read_state(self.on))["layered"])

    def test_a_reviewer_call_after_a_split_keeps_the_requests_to_write_again(self):
        self.begin(scoped((), ()), max_attempts=8)
        self.flag("share")  # both scopes' authors write shared.py: the later request loses it
        split = self.walk_one()
        self.assertEqual((split["outcome"], split["rerun"]), ("partial", [2]))
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))  # written again first
        self.reviewed()
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))

    def test_only_a_call_that_is_a_reviewers_alone_is_passed_over(self):
        def line(tool, **params):
            return {"tool": tool, "params": params}
        self.assertTrue(advice._reviews(line("run_agent", role="reviewer")))
        self.assertTrue(advice._reviews(line("run_workspace_agents", requests=[{"workspace_id": "a", "role": "reviewer"}] * 2)))
        for other in (line("run_agent"), line("run_agent", role="repair"),
                      line("run_workspace_agents", requests=[{"workspace_id": "a", "role": "reviewer"}, {"workspace_id": "b"}]),
                      line("run_workspace_agents", requests=[]), line("run_parallel_agents", requests=[{"role": "repair"}] * 2),
                      line("save_candidate", reason="r"), {"tool": "run_agent"}):
            self.assertFalse(advice._reviews(other), other)


class PerformanceFollow(Judging, follow.Follow):
    settings = {**judged.SETTINGS, "max_repairs": 1}

    def agent(self, answer):
        def run(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            context = json.loads((Path(workspace) / "context.json").read_text())
            self.assertTrue(prompt.startswith(prompts.text("controller.guide") + "\n"
                                              + prompts.text("controller.guide.performance")))
            self.assertEqual(schema, controller.answer_schema(self.config))
            self.contexts.append(context)
            return answer(context)
        return run


class DelegationTests(PerformanceFollow, unittest.TestCase):
    def test_a_delegation_stops_at_a_failed_measurement_and_before_the_repair_and_goes_on_from_a_passed_one(self):
        measured = [judged.SLOWER, judged.PASSED]
        with patch.object(performance, "compare", side_effect=lambda *arguments, **options: measured.pop(0)):
            result = self.drive(rounds(
                delegate("deliver", 20),   # stops after the measurement that failed
                delegate("deliver"),       # the advice decides a performance repair: no step
                delegate("deliver", None, call("run_agent", {"role": "repair"}), call("save_candidate", {"reason": "Faster"})),
                then=lambda context: self.fail("asked again")), bodies=[loop.GOOD, FASTER], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)  # the fixture's job has no installation
        self.assertEqual(self.followed(1), [*[(name, "ok") for name in MAINLINE], ("run_agent", "ok"),
                                            ("save_candidate", "ok"), ("compare_behavior", "ok"),
                                            ("compare_performance", "ok")])
        self.assertEqual(self.followed(2), [])
        self.assertEqual(self.contexts[1]["advice"]["next"]["action"], "performance_repair")
        self.assertEqual(self.followed(3), [("compare_behavior", "ok"), ("compare_performance", "ok"),
                                            ("select_candidate", "ok"), ("deliver", "ok")])
        self.assertEqual(measured, [])  # the repaired candidate, with new code, was measured


class WalkTests(Judging, mainline.Job, unittest.TestCase):
    def test_the_parallel_mainline_measures_once_and_repairs_for_performance_one_call_at_a_time(self):
        self.begin(scoped((), ()), max_attempts=6)
        measured = []

        def compare(*arguments, **options):
            measured.append(len(measured))
            return judged.SLOWER
        with patch.object(performance, "compare", side_effect=compare):
            taken = self.walk()
        # Two scopes of one layer in a split; then the comparison and the measurement; then the two
        # performance repairs the owner allows, each one author call (never a split: a failed benchmark is no
        # issue of a scope); then the delivery with the gap. The fixture's author writes the same files in a
        # repair, so the repaired candidates are the same code and keep the one measurement.
        self.assertEqual(taken, [("split", ["scope-1", "scope-2"]), "compare_behavior", "compare_performance",
                                 ("run_agent", "repair", None), "save_candidate", ("run_agent", "repair", None),
                                 "save_candidate", "select_candidate", "deliver"])
        self.assertEqual(len(measured), 1)
        state = read_state(self.on)
        self.assertEqual([state.progress.get(key, 0) for key in ("author_attempts", "repair_attempts",
                                                                 "performance_repair_attempts")], [3, 0, 2])
        self.assertEqual(advice.policy_progress(state)["performance_repair_attempts"], 2)


if __name__ == "__main__":
    unittest.main()
