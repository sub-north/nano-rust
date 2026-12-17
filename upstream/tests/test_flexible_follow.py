# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delegation to the mainline (plan S4, controller-tools-design 4.5, 4.6 and 4.8).

An answer may carry follow {"until": stage, "max_steps": n}: once its calls all have their line
(at once when it holds none, which only such an answer may), the job takes advice.step without
asking the controller until a stop condition holds: the mainline stops or the job is delivered; the
next step's stage comes after until; the advice decides a repair, an optimization, a restore, a
fail or a pause (or a delivery, unless until is deliver); max_steps steps ran; the last step was
blocked, had its output rejected or ended with an outcome the mainline does not go on from; the
owner acted, or the job was held or resumed. Its steps are the controller's calls of that round
(ref {"round": n, "follow": k}), take no round and are no unusable round; a delivery it reaches
requires best_reachable.
"""
import json
import sys
import unittest
from unittest.mock import patch

import test_auto_repair as repair
import test_job_tools as tools
import test_next_loop as loop
from test_next_loop import FOLLOWED, FREEZE, MAINLINE, REASON, rounds

from nanolize import effort_runner, execution, job_debug, job_runner
from nanolize.job_tools import JobState, OWNER, begin_session, read_journal, read_state
from nanolize.strategies import Step, Stop, advice, controller

FROZEN = [(name, {}) for name in FREEZE]


def call(tool, params=None, when=None, request_id=None, background=None):
    return {"tool": tool, "arguments_json": json.dumps(params or {}), "request_id": request_id,
            "background": background, "when": when}


def delegate(until="deliver", max_steps=None, *calls):
    """A round's receipt whose answer holds ``calls`` and delegates to the mainline up to ``until``."""
    return {"status": "completed", "usage": {"total_tokens": 10},
            "result": {"calls": list(calls), "reason": "test", "follow": {"until": until, "max_steps": max_steps}}}


class Follow(loop.Loop):
    def lines(self, number):
        """(tool, status, ref) of round ``number``'s lines, in journal order."""
        return [(entry["tool"], entry["status"], entry["ref"]) for entry in self.ops()
                if (entry.get("ref") or {}).get("round") == number]

    def followed(self, number):
        """(tool, status) of the steps the delegation of round ``number`` took, with their numbers checked."""
        steps = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number
                 and "follow" in entry["ref"]]
        self.assertEqual([entry["ref"]["follow"] for entry in steps], list(range(1, len(steps) + 1)))
        self.assertEqual({entry["caller"] for entry in steps} or {controller.CALLER}, {controller.CALLER})
        return [(entry["tool"], entry["status"]) for entry in steps]


class DelegationTests(Follow, unittest.TestCase):
    def test_an_answer_that_only_delegates_runs_the_mainline_to_its_delivery(self):
        result = self.drive(rounds(delegate("deliver", 20), then=lambda context: self.fail("asked again")),
                            policy={"max_rounds": 1})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.outcomes(), ["applied"])  # one round; the steps take none
        self.assertEqual(self.followed(1), [(name, "ok") for name in FOLLOWED])
        deliver = self.ops()[-1]
        self.assertEqual((deliver["params"]["require"], deliver["result"]["outcome"]),
                         ("best_reachable", "completed_with_gaps"))
        self.assertEqual(result["result"]["acceptance"]["gaps"], ["installation_not_passed"])  # none a tool can close
        summary = result["result"]["strategy"]
        self.assertEqual((summary["rounds"], summary["calls"], summary["fixed_steps"]), (1, len(FOLLOWED), 0))
        record = self.ops("decision")[0]["result"]
        self.assertEqual((record["calls"], record["follow"]), ([], {"until": "deliver", "max_steps": 20}))
        events = [event["message"] for event in result["events"] if event["phase"] == "controller"]
        self.assertIn("Controller round 1: the mainline (advice.step) up to deliver.", events)

    def test_until_bounds_the_stage_and_the_next_round_sees_how_far_it_went(self):
        result = self.drive(rounds(delegate("freeze"), delegate("rewrite"), delegate("verify"), delegate("deliver")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.followed(1), [(name, "ok") for name in MAINLINE])          # run_agent is a rewrite step
        self.assertEqual(self.followed(2), [("run_agent", "ok"), ("save_candidate", "ok")])  # compare_behavior verifies
        self.assertEqual(self.followed(3), [("compare_behavior", "ok")])  # then the advice decides a delivery
        self.assertEqual(self.followed(4), [("select_candidate", "ok"), ("deliver", "ok")])
        self.assertEqual([(context["stage"], context["follow"]) for context in self.contexts[1:]], [
            ("rewrite", {"round": 1, "until": "freeze", "max_steps": 10, "steps": len(MAINLINE)}),
            ("verify", {"round": 2, "until": "rewrite", "max_steps": 10, "steps": 2}),
            ("rewrite", {"round": 3, "until": "verify", "max_steps": 10, "steps": 1})])
        self.assertNotIn("follow", self.contexts[0])
        self.assertEqual(self.contexts[3]["advice"]["next"]["action"], "deliver")
        self.assertEqual(self.contexts[3]["previous_rounds"][-1]["follow"], {"until": "verify", "max_steps": None})
        # The steps a delegation took are the results the next round reads.
        self.assertEqual([item["tool"] for item in self.contexts[1]["last_results"]], list(MAINLINE))
        self.assertEqual([item["ref"] for item in self.contexts[2]["last_results"]],
                         [{"round": 2, "follow": 1}, {"round": 2, "follow": 2}])

    def test_max_steps_bounds_a_delegation(self):
        self.drive(rounds(delegate("deliver", 2), delegate("deliver", 1)))
        self.assertEqual(self.followed(1), [(name, "ok") for name in MAINLINE[:2]])
        self.assertEqual(self.followed(2), [(MAINLINE[2], "ok")])

    def test_calls_run_first_and_the_delegation_goes_on_from_where_they_left_the_job(self):
        self.drive(rounds(delegate("rewrite", None, *[call(name) for name in FREEZE])))
        self.assertEqual(self.lines(1), [*[(name, "ok", {"round": 1, "index": index}) for index, name in enumerate(FREEZE)],
                                         ("run_agent", "ok", {"round": 1, "follow": 1}),
                                         ("save_candidate", "ok", {"round": 1, "follow": 2})])

    def test_a_delegation_never_decides_a_repair_and_stops_where_the_outcome_is_no_normal_one(self):
        result = self.drive(rounds(
            delegate("deliver"),                                   # stops after the comparison that regressed
            delegate("deliver"),                                   # the advice decides a repair: no step
            [("run_agent", {"role": "repair"}), ("save_candidate", {"reason": "the repair"})],
            delegate("deliver")), bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.followed(1), [*[(name, "ok") for name in MAINLINE], ("run_agent", "ok"),
                                            ("save_candidate", "ok"), ("compare_behavior", "ok")])
        self.assertEqual(self.ops()[len(MAINLINE) + 2]["outcome"], "regressed")
        self.assertEqual(self.followed(2), [])
        self.assertEqual(self.contexts[1]["advice"]["next"]["action"], "behavior_repair")
        self.assertEqual(self.followed(4), [("compare_behavior", "ok"), ("select_candidate", "ok"), ("deliver", "ok")])
        state = read_state(self.config)
        decisions = {entry["result"]["round"]: entry["result"] for entry in self.ops("decision")}
        self.assertEqual([controller._effect(state, decisions[number]) for number in (1, 2, 3, 4)],
                         ["moved", "nothing", "moved", "moved"])
        self.assertTrue(controller._unusable(state, decisions[2]))  # a delegation that took no step moved nothing

    def test_a_delivery_that_falls_short_of_best_reachable_ends_the_delegation(self):
        # The only attempt regressed: the advice delivers what there is, which a gap a repair could close stops.
        result = self.drive(rounds(delegate("deliver"), delegate("deliver"),
                                   [("deliver", {"reason": "what there is", "require": "no_failures"})],
                                   [("deliver", {"reason": "what there is"})]), bodies=[repair.B4], max_attempts=1)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        self.assertEqual(self.followed(2), [("select_candidate", "ok"), ("deliver", "blocked")])
        blocked = [entry for entry in self.ops() if entry["tool"] == "deliver" and entry["status"] == "blocked"]
        self.assertEqual([(entry["params"].get("require"), entry["result"]["require"]) for entry in blocked],
                         [("best_reachable", "best_reachable"), ("no_failures", "no_failures")])
        self.assertEqual(self.contexts[2]["last_results"][-1]["status"], "blocked")  # the controller was asked again

    def test_an_answer_without_calls_needs_follow_and_a_malformed_follow_is_corrected(self):
        empty = {"status": "completed", "usage": {"total_tokens": 10}, "result": {"calls": [], "reason": "x", "follow": None}}
        verdict = controller._judged(empty, False)
        self.assertEqual((verdict["outcome"], verdict["errors"]), (
            "invalid", ["an answer without calls delegates to the mainline: it needs follow"]))
        self.assertIsNotNone(controller._refused(empty, verdict))  # corrected once, in its round
        stages = "follow.until is one of freeze, rewrite, verify, deliver"
        for follow, wrong in (({"until": "later", "max_steps": None}, stages),
                              # The mainline has four stages: none of tasks or of effort.
                              ({"until": "tasks", "max_steps": None}, stages),
                              ({"until": "effort", "max_steps": None}, stages),
                              ({"until": "deliver", "max_steps": 0}, "max_steps is null or an integer from 1 to 20"),
                              ({"until": "deliver", "max_steps": 21}, "from 1 to 20"),
                              ({"until": "deliver"}, "follow is null or an object with until and max_steps")):
            with self.subTest(follow=follow):
                receipt = {**empty, "result": {"calls": [call("get_knowledge")], "reason": "x", "follow": follow}}
                verdict = controller._judged(receipt, False)
                self.assertEqual((verdict["outcome"], verdict["calls"], [item["status"] for item in verdict["dropped"]]),
                                 ("invalid", [], ["skipped"]))
                self.assertIn(wrong, verdict["errors"][0])
        for until in controller.STAGES:
            applied = controller._judged({**empty, "result": {**empty["result"], "follow": {"until": until,
                                                                                             "max_steps": None}}}, False)
            self.assertEqual((applied["outcome"], applied["calls"], applied["follow"]),
                             ("applied", [], {"until": until, "max_steps": None}))
        self.assertEqual(controller.STAGES, ("freeze", "rewrite", "verify", "deliver"))
        # Without follow an answer keeps the form of before (an answer from before follow existed reads as null).
        old = controller._judged({**empty, "result": {"calls": [call("get_knowledge")], "reason": "x"}}, False)
        self.assertEqual(old["outcome"], "applied")  # a tool the controller sees (plan S8 hides get_run_state)
        self.assertNotIn("follow", old)
        schema = controller.answer_schema()
        self.assertEqual((schema["required"], schema["properties"]["calls"]["minItems"], schema["properties"]["follow"]),
                         (["calls", "reason", "follow"], 0, controller.FOLLOW))
        effort_runner._validate({"calls": [], "reason": "r", "follow": {"until": "verify", "max_steps": None}}, schema)
        with self.assertRaises(ValueError):
            effort_runner._validate({"calls": [], "reason": "r", "follow": {"until": "verify", "max_steps": 21}}, schema)
        for until in ("tasks", "effort"):
            with self.assertRaises(ValueError):
                effort_runner._validate({"calls": [], "reason": "r", "follow": {"until": until, "max_steps": None}}, schema)
        self.assertIn("an answer without calls needs it", controller.ANSWER_FORM)

    def test_a_delegation_that_stops_at_once_asks_again_in_the_same_launch(self):
        self.drive(rounds(FROZEN, delegate("freeze")), policy={"max_failures": 2})
        self.assertEqual(self.followed(2), [])  # run_agent is a rewrite step: nothing to take
        self.assertEqual(self.contexts[2]["round"], 3)  # asked again at once
        state = read_state(self.config)
        self.assertTrue(controller._unusable(state, self.ops("decision")[1]["result"]))

    def test_a_look_whose_delegation_only_saved_the_code_the_job_held_moved_nothing(self):
        # Review: the repair author wrote candidate-1's files again, and round 4 looked and delegated: its delegation
        # saved those drafts (unchanged) and stopped at the advice's delivery. The round read as a round of looks,
        # usable, so a fifth round was asked before max_failures 1 disabled the controller; the same look and save as
        # calls is unusable (decision 8), and so is this round now.
        look = call("get_knowledge", {"capability_id": "core", "limit": 1})
        self.drive(rounds(FROZEN, [("run_agent", {"role": "implement"}), ("save_candidate", {"reason": "first"}),
                                   ("compare_behavior", {})], [("run_agent", {"role": "repair"})],
                          delegate("rewrite", None, look), then=lambda context: self.fail("asked again")),
                   bodies=[loop.GOOD, loop.GOOD], max_attempts=3, policy={"max_failures": 1})
        save = self.ops()[-3]  # the delegated save, then the advice's selection and delivery
        self.assertEqual((save["tool"], save["ref"], save["result"]["unchanged"]),
                         ("save_candidate", {"round": 4, "follow": 1}, True))
        self.assertEqual(self.followed(4), [("save_candidate", "ok")])
        state, fourth = read_state(self.config), self.ops("decision")[3]["result"]
        self.assertEqual((controller._effect(state, fourth), controller._unusable(state, fourth)), ("unchanged", True))
        self.assertEqual(self.outcomes(), ["applied", "applied", "applied", "applied", "disabled"])

    def test_peek_shows_the_step_a_delegation_takes_and_writes_nothing(self):
        self.submit()
        begin_session(self.job_dir, "test")
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(rounds(delegate("deliver")))):
            job_runner.step(self.config, 2)
            journal = read_journal(self.job_dir)
            peeked = controller.peek(read_state(self.config))
            self.assertEqual((peeked.tool, peeked.caller, peeked.ref), (MAINLINE[2], controller.CALLER,
                                                                        {"round": 1, "follow": 3}))
            self.assertEqual(job_debug.describe(self.job_dir)["next"], {"tool": MAINLINE[2], "params": {},
                                                                         "caller": controller.CALLER})
            self.assertEqual(read_journal(self.job_dir), journal)
            taken = job_runner.step(self.config, 1)
        self.assertEqual((taken[0]["tool"], taken[0]["caller"]), (MAINLINE[2], controller.CALLER))


class CutShortTests(Follow, unittest.TestCase):
    """The owner's decision 62: a batch that did not run to its end (a call that changes the job failed or was
    refused, or a call was invalid) takes no step of its delegation, as a later call without a condition would not
    run; the round ends and the controller reads the results in the next. A batch that ran to its end delegates."""

    def test_a_delivery_its_require_held_back_ends_the_batch_and_its_follow_is_not_taken(self):
        # Before, the delegation went on from the held-back delivery and delivered with best_reachable what the
        # answer's own require had refused (completed_with_gaps, in this round).
        result = self.drive(rounds(
            FROZEN,
            delegate("deliver", None, call("run_agent", {"role": "implement"}), call("save_candidate", {"reason": "x"}),
                     call("compare_behavior"), call("deliver", {**REASON, "require": "succeeded"})),
            [("deliver", REASON)], then=lambda context: self.fail("asked after the delivery")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([(tool, status) for tool, status, _ in self.lines(2)],
                         [("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "ok"),
                          ("deliver", "blocked")])
        self.assertEqual(self.followed(2), [])
        # The round ended there: the next one read the held-back delivery, and its delegation took no step.
        third = self.contexts[2]
        self.assertEqual((third["round"], third["last_results"][-1]["tool"], third["last_results"][-1]["status"]),
                         (3, "deliver", "blocked"))
        self.assertEqual(third["follow"], {"round": 2, "until": "deliver", "max_steps": 10, "steps": 0})
        state, record = read_state(self.config), self.ops("decision")[1]["result"]
        self.assertEqual(controller._cut_short(state, record), "deliver ended blocked")
        self.assertEqual(controller._effect(state, record), "moved")  # its calls moved the job: a usable round
        self.assertEqual(self.lines(3)[0][:2], ("deliver", "ok"))

    def test_an_invalid_call_ends_the_batch_and_its_follow_is_not_taken(self):
        # Before, the calls before the invalid one ran and the delegation then compared, selected and delivered.
        result = self.drive(rounds(
            FROZEN,
            delegate("deliver", None, call("run_agent", {"role": "implement"}), call("save_candidate", {"reason": "x"}),
                     call("compare_behavior", {"bogus": 1}),
                     call("select_candidate", {"candidate_id": "candidate-1", **REASON})),
            delegate("deliver")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([(tool, status) for tool, status, _ in self.lines(2)],
                         [("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "invalid"),
                          ("select_candidate", "skipped")])
        self.assertEqual(self.followed(2), [])
        state, record = read_state(self.config), self.ops("decision")[1]["result"]
        self.assertEqual(controller._cut_short(state, record), "compare_behavior was invalid")
        self.assertIn("unknown parameter bogus", self.contexts[2]["previous_rounds"][-1]["errors"][0])
        # Asked again, the controller delegated the rest.
        self.assertEqual(self.followed(3), [("compare_behavior", "ok"), ("select_candidate", "ok"), ("deliver", "ok")])

    def test_a_batch_that_ran_to_its_end_delegates_also_with_a_call_not_triggered_and_a_refused_look(self):
        result = self.drive(rounds(
            FROZEN,
            delegate("deliver", None, call("cancel_operation", {"operation_id": "x y"}),  # a look, refused
                     call("run_agent", {"role": "implement"}),
                     call("save_candidate", {"reason": "x"}, {"call": 2, "outcome": ["completed"]}),
                     call("deliver", REASON, {"call": 1, "outcome": ["ok"]})),  # not triggered: call 1 was refused
            then=lambda context: self.fail("asked again")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([(tool, status) for tool, status, ref in self.lines(2) if "index" in ref],
                         [("cancel_operation", "blocked"), ("run_agent", "ok"), ("save_candidate", "ok"),
                          ("deliver", "not_triggered")])
        self.assertEqual(self.followed(2), [("compare_behavior", "ok"), ("select_candidate", "ok"), ("deliver", "ok")])


class FaultTests(unittest.TestCase):
    """What the one correction of a refused answer is told."""

    def test_a_malformed_follow_and_an_invalid_call_are_both_named_for_the_one_correction(self):
        # Review: a malformed follow replaced the errors of the calls, so the correction named the follow alone; a
        # corrected answer that kept the invalid call was refused again for it, and the round was lost.
        answer = {"status": "completed", "usage": {"total_tokens": 10}, "result": {
            "calls": [call("run_agent", {"role": "implement", "bogus": 1}), call("save_candidate", {"reason": "r"})],
            "reason": "x", "follow": {"until": "later", "max_steps": None}}}
        verdict = controller._judged(answer, False)
        self.assertEqual((verdict["outcome"], verdict["calls"], [item["status"] for item in verdict["dropped"]]),
                         ("invalid", [], ["skipped", "skipped"]))
        errors = controller._refused(answer, verdict)
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("follow.until is one of", errors[0])
        self.assertTrue(errors[1].startswith("call 1 (run_agent): unknown parameter bogus"), errors[1])
        # A malformed follow alone is all there is to correct.
        answer["result"]["calls"][0] = call("run_agent", {"role": "implement"})
        self.assertEqual(len(controller._refused(answer, controller._judged(answer, False))), 1)


class StopTests(unittest.TestCase):
    """controller._stopped on decision and journal lines."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32,
              "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}
    LATEST = {"kind": "decision", "session": 1, "outcome": "applied", "seq": 5,
              "result": {"round": 1, "outcome": "applied", "calls": [], "follow": {"until": "verify", "max_steps": 3}}}

    def state(self, ops, config=None):
        return JobState(config or self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                        tuple(ops), tuple(ops), 1, (self.LATEST,))

    def step(self, tool, number, outcome="done", status="ok", seq=None, **result):
        return {**tools.op(tool, outcome, status=status, **result), "ref": {"round": 1, "follow": number},
                "seq": seq or 5 + number, "caller": controller.CALLER}

    def stopped(self, ops, default=Step("compare_behavior"), action="verify", config=None):
        return controller._stopped(self.state(ops, config), self.LATEST, default, action)

    def test_a_batch_that_did_not_run_to_its_end_takes_no_step_of_its_delegation(self):
        # The owner's decision 62 (_cut_short): a call that ended the batch, or an invalid call of the answer; not a call
        # whose condition was not met, nor a refused call that only reads or communicates.
        def line(tool, index, outcome="done", status="ok"):
            return {**tools.op(tool, outcome, status=status), "ref": {"round": 1, "index": index}, "seq": 2 + index}

        def latest(*tools_, dropped=()):
            return {**self.LATEST, "result": {**self.LATEST["result"], "calls": [{"tool": name} for name in tools_],
                                              "dropped": list(dropped)}}

        def cut(record, *ops):
            return controller._cut_short(self.state(ops), record["result"])
        looked = line("get_knowledge", 0, "blocked", "blocked")
        self.assertEqual(cut(latest("get_knowledge", "deliver"), looked, line("deliver", 1, "blocked", "blocked")),
                         "deliver ended blocked")
        self.assertIsNone(cut(latest("get_knowledge", "deliver"), looked,
                              line("deliver", 1, "not_triggered", "not_triggered")))
        self.assertEqual(cut(latest("run_agent", "save_candidate"), line("run_agent", 0, "rejected"),
                             line("save_candidate", 1, "skipped", "skipped")), "run_agent ended rejected")
        self.assertEqual(cut(latest("compare_behavior"), line("compare_behavior", 0, "regressed")), None)
        invalid = latest("run_agent", dropped=[{"tool": "compare_behavior", "status": "invalid", "reason": "call 2: x"}])
        self.assertEqual(cut(invalid, line("run_agent", 0, "completed"), line("compare_behavior", 1, "invalid", "invalid")),
                         "compare_behavior was invalid")
        # _stopped says so first: the delegation takes no step at all.
        record = latest("get_knowledge", "deliver")
        self.assertEqual(controller._stopped(self.state([looked, line("deliver", 1, "blocked", "blocked")]), record,
                                             Step("compare_behavior"), "verify"),
                         "its batch did not run to its end: deliver ended blocked")
        self.assertIsNone(controller._stopped(self.state([looked, line("deliver", 1, "not_triggered", "not_triggered")]),
                                              record, Step("compare_behavior"), "verify"))

    def test_each_stop_condition(self):
        self.assertIsNone(self.stopped([]))
        self.assertIsNone(self.stopped([self.step("run_agent", 1, "completed")], Step("save_candidate"), None))
        self.assertEqual(self.stopped([], Stop(execution.BaselineUnusable("x"), overridable=True)),
                         "the mainline takes no further step")
        self.assertEqual(self.stopped([], Step("select_candidate"), "deliver"), "the advice decides deliver")
        self.assertEqual(self.stopped([], Step("deliver"), "deliver"), "deliver is of stage deliver, after verify")
        for action in sorted(controller.DECISIONS):
            with self.subTest(action=action):
                self.assertEqual(self.stopped([], Step("run_agent"), action), "the advice decides " + action)
        # A step that comes before the advice (no action) is no decision, whatever the advice would say next.
        self.assertIsNone(self.stopped([], Step("save_candidate"), None))
        ran = [self.step("run_agent", 1, "completed"), self.step("save_candidate", 2), self.step("compare_behavior", 3,
                                                                                                    "checks_passed")]
        self.assertEqual(self.stopped(ran), "it took 3 steps")
        self.assertEqual(self.stopped([self.step("run_agent", 1, "blocked", "blocked")]), "run_agent ended blocked")
        self.assertEqual(self.stopped([self.step("run_agent", 1, "rejected")]), "run_agent ended rejected")
        self.assertEqual(self.stopped([self.step("compare_behavior", 1, "regressed")]), "compare_behavior ended regressed")
        self.assertEqual(self.stopped([self.step("check_installation", 1, "failed")]), "check_installation ended failed")

    def test_the_owner_acting_stops_it_and_a_query_of_theirs_does_not(self):
        owner = {**tools.op("restore_candidate", "done"), "caller": "owner", "seq": 6}
        self.assertEqual(self.stopped([owner]), "the owner acted")
        authorized = {"kind": OWNER, "tool": "authorize", "caller": "owner", "status": "ok", "seq": 7}
        self.assertEqual(self.stopped([authorized]), "the owner acted")
        looked = {**tools.op("get_run_state", "ok"), "caller": "owner", "seq": 6}
        self.assertIsNone(self.stopped([looked]))
        earlier = {**tools.op("restore_candidate", "done"), "caller": "owner", "seq": 4}  # before the answer
        self.assertIsNone(self.stopped([earlier]))

    def test_the_normal_outcomes_of_the_mainline(self):
        def normal(tool, outcome, config=None, **result):
            state = self.state([], config)
            return advice.normal(state, {**tools.op(tool, outcome, **result)})
        self.assertEqual(advice.NORMAL["compare_behavior"], ("checks_passed",))
        for tool, outcomes in advice.NORMAL.items():
            for outcome in outcomes:
                self.assertTrue(normal(tool, outcome), (tool, outcome))
            self.assertFalse(normal(tool, "blocked"))
        for tool, outcome in (("capture_baseline", "unverified"), ("check_installation", "failed"),
                              ("run_checks", "failed"), ("select_candidate", "rejected"), ("deliver", "succeeded")):
            self.assertFalse(normal(tool, outcome), (tool, outcome))
        self.assertFalse({"prepare_tasks", "compare_task_effort"} & set(advice.NORMAL))  # no step of the mainline
        self.assertFalse(normal("seal_contract", "done", baseline="unusable", problems=["no oracle"]))
        # Test design: not_run only when the leaf test policy turns the step off.
        self.assertTrue(normal("design_leaf_tests", "not_run"))  # no policy
        on = {**self.CONFIG, "check_validation": {"design": True}}
        self.assertFalse(normal("design_leaf_tests", "not_run", on))
        self.assertTrue(normal("design_leaf_tests", "not_run", {**self.CONFIG, "check_validation": {"design": False}}))

    def test_a_screen_that_cleared_is_an_outcome_the_mainline_goes_on_from(self):
        # Decision 41: the mainline screens a repaired candidate's failed checks first, and a screen that cleared ends
        # unverified, which was no outcome a delegation went on from: it stopped there, and the controller was asked
        # for the full comparison the mainline takes next (as the fixed pipeline does).
        def normal(**result):
            return advice.normal(self.state([]), tools.op("compare_behavior", "unverified", **result))
        self.assertTrue(normal(scope="targeted", cleared=True))
        self.assertFalse(normal(scope="targeted", cleared=False))  # it found something to repair, or something unsafe
        self.assertFalse(normal(scope="full", cleared=False))  # a full comparison something left unverified
        self.assertFalse(normal(scope="targeted"))  # a line that does not say
        self.assertEqual(advice.NORMAL["compare_behavior"], ("checks_passed",))  # the table is unchanged


class ResumeTests(unittest.TestCase):
    """A delegation held during one of its steps: the resumed job asks the controller again."""
    setUp = loop.WorkerTests.setUp
    git = loop.WorkerTests.git
    write_runner = loop.WorkerTests.write_runner
    controller = loop.WorkerTests.controller
    selection = loop.WorkerTests.selection
    wait = loop.WorkerTests.wait
    cancel = loop.WorkerTests.cancel
    private = loop.WorkerTests.private
    await_file = loop.WorkerTests.await_file
    await_job_exit = loop.WorkerTests.await_job_exit
    launch = loop.WorkerTests.launch
    halt = staticmethod(loop.WorkerTests.halt)
    finish = loop.WorkerTests.finish
    journal = loop.WorkerTests.journal
    body_runner = loop.WorkerTests.body_runner
    failing_first = loop.WorkerTests.failing_first

    def test_a_held_delegation_is_not_finished_by_the_resumed_job_which_asks_again(self):
        # Before the rule of the first comparison the delegation was the job's first round, and the hold came
        # during its author call, the first implementation. That call is the mainline's now, with no round
        # behind it, and a delegation that starts after the first comparison stops before the author calls
        # left to it (a repair). So the job's first round, asked for the repair of a first implementation that
        # failed, calls the repair itself and delegates what follows; the hold comes during the delegation's
        # delivery checks.
        # The check marks the job directory with each run and takes a while in its second (the first is the
        # mainline's, on the first implementation).
        runs = ("from pathlib import Path; import time; job = Path('{job_dir}'); "
                "count = len(list(job.glob('delivery-run-*'))) + 1; "
                "(job / ('delivery-run-' + str(count))).write_text('entered'); "
                "time.sleep(1.5 if count == 2 else 0)")
        self.failing_first()
        answer = {"calls": [["run_agent", {"role": "repair"}]], "delegate": {"until": "deliver", "max_steps": 20}}
        owner, job, agent = self.launch([answer], max_attempts=3, candidate_checks=[
            {"name": "delivery", "sandbox": "none", "argv": [sys.executable, "-c", runs]}])
        directory = self.private(job, "")
        self.await_file(directory / "delivery-run-2", timeout=60)  # the delegation's run_checks has started
        owner.hold(job["job_id"])
        held = self.finish(owner, job, "paused")
        self.assertTrue(held["resume_available"], held)
        self.await_job_exit(owner, job)
        self.finish(owner, owner.resume(job["job_id"]))
        ops = self.journal(job)
        # What round 1 chose and its delegation took: the step the hold arrived in finished.
        first = [(entry["tool"], entry["ref"]) for entry in ops if entry["session"] == 1 and "ref" in entry]
        self.assertEqual(first, [("run_agent", {"round": 1, "index": 0}), ("save_candidate", {"round": 1, "follow": 1}),
                                 ("run_checks", {"round": 1, "follow": 2})])
        resumed = next(entry for entry in ops if entry["session"] == 2)
        self.assertEqual((resumed["tool"], resumed["ref"]), ("compare_behavior", {"round": 2, "index": 0}))
        contexts = agent.contexts()
        self.assertEqual(contexts[2]["follow"], {"round": 1, "until": "deliver", "max_steps": 20, "steps": 2})
        verified = ["run_agent", "save_candidate", "run_checks", "compare_behavior"]  # a candidate and its evidence
        self.assertEqual([entry["tool"] for entry in ops], [*MAINLINE, *verified, *verified, "select_candidate", "deliver"])
        # The mainline's steps to the first comparison had no round behind them.
        self.assertEqual([entry["caller"] for entry in ops if "ref" not in entry], [loop.ADVICE] * (len(MAINLINE) + 4))


if __name__ == "__main__":
    unittest.main()
