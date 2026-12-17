# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run page of a flexible controller job (implementation plan S11, the run page for step 2).

The page shows what the job's records already hold of the new ways a controller works, and changes
nothing a job does:

- the new tools (list_candidate_files, compare_candidates, flag_check) by their stage, and the tools
  the controller does not see as before when the owner calls them;
- a call's condition (when) and the receipt of one whose condition was not met (not_triggered);
- the steps of the mainline a round delegated (ref.follow), under that round, with how far it let
  the mainline go and why it stopped (run_flow.delegations, read from the records in the order
  strategies.controller._stopped tests them);
- the deliveries deliver(require) held back, with what they required, would have been and their
  gaps; the selection a delivery made itself (decision 28); the evidence each flagged check cites;
- the evidence of a candidate's code observed on another candidate with the same content
  (decision 26), as the job's ledger counts it;
- every call of a design that ran more than once, and why one did not run;
- what the controller reads of its budgets: author calls and optimization rounds left, and how long
  the freeze may still be explored before the seal.

The journals of the first tests are written by hand in the shape job_tools and the controller write
them; the later ones drive real jobs and compare the page with what the job's own code decided."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import unittest.mock

import test_auto_repair as repair
import test_flexible_follow as follow
import test_flexible_freeze as designing
import test_leaf_test_design as design
import test_next_candidates as next_job
import test_next_loop as loop
import test_regressions_freeze as frozen
import test_run_flow as page
from test_next_loop import MAINLINE, rounds

from nanolize import run_dashboard as rd
from nanolize import run_flow
from nanolize.job_tools import _operations, freeze, invoke, ledger, read_journal, read_state, tools
from nanolize.strategies import controller

CONTROLLER = page.CONTROLLER
TIME = page.TIME
# The tools a controller's tools table leaves out once S8 hides them: the page still names each, and an
# owner's call of one is a step as any other (plan S8: the registry and the run page do not change).
HIDDEN = ("get_run_state", "get_operation_status", "get_operation_history", "get_feedback_history", "get_workspace_status",
          "measure_code", "audit_coverage", "evaluate_acceptance", "run_benchmark")


def decision(seq, number, calls=(), follow_=None, default=None, advice=None, outcome="applied", session=1):
    """A controller round's decision line: ``calls`` are (tool, params[, when]) of its answer."""
    chosen = [{"tool": call[0], "params": call[1], **({"when": call[2]} if len(call) > 2 and call[2] else {})} for call in calls]
    return {"kind": "decision", "seq": seq, "session": session, "tool": "controller", "caller": controller.CALLER,
            "time": TIME % (seq % 60), "outcome": outcome,
            "result": {"round": number, "outcome": outcome, "calls": chosen if outcome == "applied" else [], "dropped": [],
                       "default": default or (chosen[0]["tool"] if chosen else "create_workspace"),
                       **({"advice": {"action": advice}} if advice else {}), "tokens": 110,
                       **({"follow": follow_} if follow_ else {})}}


def step(seq, tool, outcome="done", number=None, *, index=None, follow_=None, status="ok", caller=controller.CALLER, **extra):
    """A tool's op line: a call of round ``number`` (its index) or a step of the mainline it delegated (follow_)."""
    ref = {"round": number, **({"index": index} if index is not None else {}), **({"follow": follow_} if follow_ else {})}
    return {"kind": "op", "seq": seq, "session": extra.pop("session", 1), "tool": tool, "caller": caller, "status": status,
            "outcome": outcome, "params": extra.pop("params", {}), "result": extra.pop("result", {}),
            "started_at": TIME % (seq % 60), "duration_seconds": 1.0, **({"ref": ref} if number is not None else {}), **extra}


def stopped(journal, status="running", config=CONTROLLER):
    """Why each round's delegation stopped, by round, as run_flow.delegations reads it from ``journal``."""
    found = run_flow.delegations(journal, _operations(journal, 1), status, config)
    return {number: item["stopped"] for number, item in found.items()}


class CatalogTests(unittest.TestCase):
    def test_the_new_tools_have_their_stage_and_the_tools_the_controller_does_not_see_stay(self):
        catalog = run_flow.catalog(rd.STAGES)
        entry = lambda name: {key: catalog["tools"][name][key] for key in ("stage", "actor", "moves", "query")}
        # Two lookups of saved candidates, counted apart, and a note for the owner that moves nothing.
        self.assertEqual(entry("list_candidate_files"), {"stage": "rewrite", "actor": "worker", "moves": False, "query": True})
        self.assertEqual(entry("compare_candidates"), {"stage": "rewrite", "actor": "worker", "moves": False, "query": True})
        self.assertEqual(entry("flag_check"), {"stage": "verify", "actor": "worker", "moves": False, "query": False})
        self.assertEqual([catalog["tools"][name]["title"] for name in ("list_candidate_files", "compare_candidates", "flag_check")],
                         ["List a candidate's files", "Compare two candidates", "Flag a check"])
        # Every tool of the registry stays named, also those a controller's tools table may leave out.
        self.assertEqual(set(catalog["tools"]), {spec.name for spec in tools()})
        for name in HIDDEN:
            self.assertTrue(catalog["tools"][name]["title"], name)
            journal = [page.session(1), step(2, name, "ok", caller="owner")]
            [called] = [item for item in page.flow(page.job(), journal)["steps"] if item["kind"] == "tool"]
            self.assertEqual((called["tool"], called["by"], called["stage"], called["state"]),
                             (name, "owner", catalog["tools"][name]["stage"], "done"), name)

    def test_the_new_parameters_a_step_shows_are_ids_counts_and_flags(self):
        journal = [page.session(1), decision(2, 1, [("compare_candidates", {"a": "candidate-1", "b": "candidate-2"}),
                                                    ("flag_check", {"check": "check-2", "reason": "PRIVATE REASON"}),
                                                    ("design_leaf_tests", {"leaves": ["core", "extra"]}),
                                                    ("restore_candidate", {"candidate_id": "candidate-1", "reason": "x",
                                                                           "discard_drafts": True}),
                                                    ("deliver", {"reason": "PRIVATE", "require": "best_reachable"})]),
                   step(3, "compare_candidates", "ok", 1, index=0, params={"a": "candidate-1", "b": "candidate-2"}),
                   step(4, "flag_check", "recorded", 1, index=1, params={"check": "check-2", "reason": "PRIVATE REASON"}),
                   step(5, "design_leaf_tests", "not_run", 1, index=2, params={"leaves": ["core", "extra"]},
                        result={"outcome": "not_run", "reason": "no_target", "plan_changed": False}),
                   step(6, "restore_candidate", "done", 1, index=3, params={"candidate_id": "candidate-1", "reason": "x",
                                                                            "discard_drafts": True}),
                   step(7, "deliver", "blocked", 1, index=4, status="blocked", params={"reason": "PRIVATE", "require": "best_reachable"},
                        result={"outcome": "blocked", "require": "best_reachable", "status": "completed_with_gaps",
                                "reason": "Not delivered: require best_reachable asks for ...", "gaps": []})]
        built = page.flow(page.job(), journal)
        details = {item["tool"]: item["detail"] for item in built["steps"] if item["kind"] == "tool"}
        self.assertEqual(details["compare_candidates"], {"a": "candidate-1", "b": "candidate-2"})
        self.assertEqual(details["flag_check"], {"check": "check-2"})
        self.assertEqual(details["design_leaf_tests"], {"leaves": 2, "reason": "no_target"})
        self.assertEqual(details["restore_candidate"], {"candidate_id": "candidate-1", "discard_drafts": True})
        self.assertEqual(details["deliver"], {"require": "best_reachable", "status": "completed_with_gaps"})
        self.assertNotIn("PRIVATE", json.dumps(built))


class OutcomeTests(unittest.TestCase):
    def test_a_screen_that_cleared_reads_as_its_checks_passing_and_keeps_its_outcome(self):
        cleared = {"outcome": "unverified", "scope": "targeted", "failures": 0, "unsafe": False, "failed_checks_total": 0}
        journal = [page.session(1), decision(2, 1, [("compare_behavior", {"check_names": ["check-1"]})] * 4),
                   step(3, "compare_behavior", "unverified", 1, index=0, params={"check_names": ["check-1"]}, result=cleared),
                   step(4, "compare_behavior", "regressed", 1, index=1, result={**cleared, "outcome": "regressed", "failures": 1,
                                                                               "failed_checks_total": 1}),
                   step(5, "compare_behavior", "unverified", 1, index=2, result={**cleared, "unsafe": True}),
                   step(6, "compare_behavior", "unverified", 1, index=3, result={"outcome": "unverified", "scope": "full",
                                                                               "failures": 0, "unsafe": False, "failed_checks_total": 0})]
        steps = [item for item in page.flow(page.job(), journal)["steps"] if item["kind"] == "tool"]
        self.assertEqual([(item["outcome"], item["tone"], item["detail"].get("cleared")) for item in steps],
                         [("unverified", "good", True), ("regressed", "bad", None), ("unverified", "warn", None),
                          ("unverified", "warn", None)])
        # The fixed pipeline's result says it itself (cleared).
        fixed = [page.session(1), step(2, "compare_behavior", "unverified", caller="strategy:fixed",
                                       result={"outcome": "unverified", "scope": "targeted", "cleared": True, "failures": 0})]
        [screen] = [item for item in page.flow(page.job(), fixed, config=page.FIXED)["steps"] if item["kind"] == "tool"]
        self.assertEqual((screen["tone"], screen["detail"]["cleared"]), ("good", True))

    def test_a_performance_comparison_and_an_optimization_read_as_what_they_were(self):
        journal = [page.session(1), decision(2, 1, [("compare_performance", {}), ("run_agent", {"role": "optimize"}),
                                                    ("save_candidate", {}), ("compare_performance", {})]),
                   step(3, "compare_performance", "failed", 1, index=0),
                   step(4, "run_agent", "completed", 1, index=1, params={"role": "optimize"}, result={"mode": "task_optimization"}),
                   step(5, "save_candidate", "done", 1, index=2), step(6, "compare_performance", "passed", 1, index=3)]
        built = page.flow(page.job(), journal)
        steps = [item for item in built["steps"] if item["kind"] == "tool"]
        self.assertEqual([(item["tool"], item["tone"], item["detail"].get("role")) for item in steps],
                         [("compare_performance", "bad", None), ("run_agent", "good", "optimize"), ("save_candidate", "good", None),
                          ("compare_performance", "good", None)])
        # The optimization is an author call: the run goes back to the rewrite for it, and compares again.
        self.assertEqual([(visit["stage"], visit["lap"]) for visit in built["visits"]][-3:],
                         [("verify", 0), ("rewrite", 1), ("verify", 1)])


class ConditionTests(unittest.TestCase):
    """A call's condition, and the receipt of a call whose condition was not met (S3's not_triggered)."""

    JOURNAL = [page.session(1),
               decision(2, 1, [("compare_behavior", {}), ("run_agent", {"role": "repair"}, {"call": 1, "outcome": ["regressed", "a word with spaces"]}),
                               ("deliver", {"reason": "x"}, {"call": 1, "outcome": ["checks_passed"]})]),
               step(3, "compare_behavior", "checks_passed", 1, index=0),
               step(4, "run_agent", "not_triggered", 1, index=1, status="not_triggered",
                    result={"reason": "Its condition was not met: call 1 ended checks_passed, and it runs only after regressed"})]

    def test_a_call_names_its_condition_and_one_not_triggered_is_a_receipt_of_its_own(self):
        built = page.flow(page.job(), self.JOURNAL)
        calls = {item["tool"]: item for item in built["steps"] if item["kind"] == "tool"}
        self.assertNotIn("when", calls["compare_behavior"])
        # Words that are no enum (a free text) are left out, as everything a step shows.
        self.assertEqual(calls["run_agent"]["when"], {"call": 1, "outcome": ["regressed"]})
        self.assertEqual((calls["run_agent"]["status"], calls["run_agent"]["state"], calls["run_agent"]["tone"]),
                         ("not_triggered", "skipped", "neutral"))
        # It never ran: it takes the run to no stage of its own, and joins the visit the run is in.
        self.assertFalse(calls["run_agent"]["moves"])
        self.assertEqual(built["visits"][calls["run_agent"]["visit"]]["stage"], "verify")
        self.assertNotIn("rewrite", [visit["stage"] for visit in built["visits"]])
        # The call that waits its turn names its condition too.
        self.assertEqual((calls["deliver"]["state"], calls["deliver"]["when"]), ("queued", {"call": 1, "outcome": ["checks_passed"]}))
        self.assertNotIn("a word with spaces", json.dumps(built))
        # The round table names them as well.
        [item], _ = rd._controller_rounds(self.JOURNAL, _operations(self.JOURNAL, 1))
        self.assertEqual(item["calls"], [{"tool": "compare_behavior", "status": "ok"},
                                         {"tool": "run_agent", "status": "not_triggered", "when": {"call": 1, "outcome": ["regressed"]}},
                                         {"tool": "deliver", "status": "pending", "when": {"call": 1, "outcome": ["checks_passed"]}}])

    def test_a_round_of_as_many_calls_as_an_answer_may_hold_shows_every_one(self):
        calls = [("get_run_state", {})] * controller.MAX_CALLS
        journal = [page.session(1), decision(2, 1, calls), step(3, "get_run_state", "snapshot", 1, index=0)]
        built = page.flow(page.job(), journal)
        [round_] = [item for item in built["steps"] if item["kind"] == "round"]
        self.assertEqual(len(round_["tools"]), controller.MAX_CALLS)
        self.assertEqual(len([item for item in built["steps"] if item.get("state") == "queued"]), controller.MAX_CALLS - 1)
        [item], _ = rd._controller_rounds(journal, _operations(journal, 1))
        self.assertEqual(len(item["calls"]), controller.MAX_CALLS)


class DelegationTests(unittest.TestCase):
    """The steps of the mainline a round delegated, and why the delegation stopped, on journals."""

    FROZEN = [step(3, "create_workspace", "created", 1, follow_=1), step(4, "capture_baseline", "ready", 1, follow_=2),
              step(5, "seal_contract", "done", 1, follow_=3)]

    def test_the_steps_are_marked_and_grouped_under_the_round_that_delegated(self):
        journal = [page.session(1), decision(2, 1, follow_={"until": "freeze", "max_steps": None}), *self.FROZEN,
                   decision(6, 2, [("run_agent", {"role": "implement"})])]
        built = page.flow(page.job(), journal)
        steps = [item for item in built["steps"] if item["kind"] == "tool"]
        self.assertEqual([(item["tool"], item["round"], item["index"], item.get("follow"), item["by"]) for item in steps],
                         [("create_workspace", 1, None, 1, "controller"), ("capture_baseline", 1, None, 2, "controller"),
                          ("seal_contract", 1, None, 3, "controller"), ("run_agent", 2, 0, None, "controller")])
        rounds_ = [item for item in built["steps"] if item["kind"] == "round"]
        self.assertEqual(rounds_[0]["tools"], [])  # a round that only delegated
        self.assertEqual(rounds_[0]["follow"], {"until": "freeze", "max_steps": controller.FOLLOW_STEPS, "steps": 3,
                                                "stopped": {"reason": "stage", "tool": "run_agent", "stage": "rewrite"}})
        self.assertNotIn("follow", rounds_[1])
        # The round table: the round shows its delegation, not an empty row.
        table, _ = rd._controller_rounds(journal, _operations(journal, 1), "running", CONTROLLER)
        self.assertEqual((table[0]["calls"], table[0]["follow"]), ([], {
            "until": "freeze", "max_steps": controller.FOLLOW_STEPS, "taken": 3,
            "steps": [{"tool": "create_workspace", "status": "ok", "outcome": "created"},
                      {"tool": "capture_baseline", "status": "ok", "outcome": "ready"},
                      {"tool": "seal_contract", "status": "ok", "outcome": "done"}],
            "stopped": {"reason": "stage", "tool": "run_agent", "stage": "rewrite"}}))
        self.assertNotIn("follow", table[1])

    def test_a_long_jobs_journal_is_read_once_whatever_the_number_of_rounds(self):
        # The page is polled every second, and a job may hold a thousand rounds. delegations read the whole journal three
        # times for each round that delegated (its steps, what came between it and the next round, cut_short's lines),
        # and a view made it twice (job_steps, _controller_rounds): 3.5 s a call at 1000 rounds of 9 operations. Each is
        # read once now; what each round's delegation did and why it stopped is the same.
        class Counted(list):
            def __init__(self, items):
                super().__init__(items)
                self.reads = 0

            def __iter__(self):
                self.reads += 1
                return super().__iter__()
        journal, seq = [page.session(1)], 1
        for number in range(1, 41):
            journal += [decision(seq + 1, number, [("compare_behavior", {})], follow_={"until": "verify", "max_steps": None},
                                 default="compare_behavior", advice="verify"),
                        step(seq + 2, "compare_behavior", "regressed", number, index=0),
                        step(seq + 3, "run_checks", "passed", number, follow_=1)]
            seq += 3
        lines, history = Counted(journal), Counted(_operations(journal, 1))
        found = run_flow.delegations(lines, history, "running", CONTROLLER)
        self.assertEqual((lines.reads, history.reads), (2, 2))  # before: 41 and 120
        self.assertEqual(len(found), 40)
        self.assertEqual([item["stopped"] for item in found.values()][:2], [{"reason": "asked", "tool": "compare_behavior"}] * 2)
        self.assertIsNone(found[40]["stopped"])  # the newest round's delegation goes on
        self.assertEqual([[op["tool"] for op in item["steps"]] for item in found.values()], [["run_checks"]] * 40)

    def test_why_a_delegation_stopped_is_read_in_the_order_the_controller_tests_it(self):
        follows = lambda until="deliver", max_steps=None: {"until": until, "max_steps": max_steps}
        start = [page.session(1), decision(2, 1, follow_=follows())]
        # The owner's call that is no query, or an authorization, stops it first; a query of theirs does not.
        owner = [*start, *self.FROZEN[:1], step(10, "run_checks", "passed", caller="owner"), decision(11, 2, default="capture_baseline")]
        self.assertEqual(stopped(owner)[1], {"reason": "owner"})
        looked = [*start, *self.FROZEN[:1], step(10, "get_run_state", "snapshot", caller="owner"), decision(11, 2, default="capture_baseline")]
        self.assertEqual(stopped(looked)[1]["reason"], "asked")
        authorized = [*start, {"kind": "owner", "seq": 10, "session": 1, "tool": "authorize", "caller": "owner"}, decision(11, 2)]
        self.assertEqual(stopped(authorized)[1], {"reason": "owner"})
        # A new launch asks again: a delegation belongs to its session.
        resumed = [*start, *self.FROZEN[:1], page.session(10, "resume", 2), decision(11, 2, default="capture_baseline", session=2)]
        self.assertEqual(stopped(resumed)[1], {"reason": "resumed"})
        # It took as many steps as it may.
        bounded = [page.session(1), decision(2, 1, follow_=follows("deliver", 2)), *self.FROZEN[:2], decision(6, 2, default="seal_contract")]
        self.assertEqual(stopped(bounded)[1], {"reason": "steps", "steps": 2})
        # Its last step was refused, had its output rejected or ended with an outcome the mainline does not go on from.
        regressed = [*start, *self.FROZEN, step(6, "run_agent", "completed", 1, follow_=4), step(7, "save_candidate", "done", 1, follow_=5),
                     step(8, "compare_behavior", "regressed", 1, follow_=6), decision(9, 2, default="run_agent", advice="behavior_repair")]
        self.assertEqual(stopped(regressed)[1], {"reason": "outcome", "tool": "compare_behavior", "word": "regressed"})
        refused = [*start, step(3, "create_workspace", "blocked", 1, follow_=1, status="blocked"), decision(4, 2)]
        self.assertEqual(stopped(refused)[1], {"reason": "outcome", "tool": "create_workspace", "word": "blocked"})
        rejected = [*start, *self.FROZEN, step(6, "run_agent", "rejected", 1, follow_=4), decision(7, 2, default="run_agent")]
        self.assertEqual(stopped(rejected)[1], {"reason": "outcome", "tool": "run_agent", "word": "rejected"})
        # The design's not_run is a normal outcome only where the leaf test policy turns design off.
        designed = [*start, *self.FROZEN[:2], step(5, "design_leaf_tests", "not_run", 1, follow_=3), decision(6, 2, default="seal_contract")]
        self.assertEqual(stopped(designed)[1]["reason"], "asked")
        self.assertEqual(stopped(designed, config={**CONTROLLER, "check_validation": {"facts": False, "design": True}})[1],
                         {"reason": "outcome", "tool": "design_leaf_tests", "word": "not_run"})
        # Otherwise the round asked next says what the mainline's step was: a stop, a step past until, a decision of the advice.
        self.assertEqual(stopped([*start, *self.FROZEN, decision(6, 2, default="stop")])[1], {"reason": "stop"})
        past = [page.session(1), decision(2, 1, follow_=follows("freeze")), *self.FROZEN, decision(6, 2, default="run_agent")]
        self.assertEqual(stopped(past)[1], {"reason": "stage", "tool": "run_agent", "stage": "rewrite"})
        repair_ = [*start, *self.FROZEN, decision(6, 2, default="run_agent", advice="behavior_repair")]
        self.assertEqual(stopped(repair_)[1], {"reason": "decision", "action": "behavior_repair"})
        verified = [page.session(1), decision(2, 1, follow_=follows("verify")), *self.FROZEN,
                    decision(6, 2, default="select_candidate", advice="deliver")]
        self.assertEqual(stopped(verified)[1], {"reason": "decision", "action": "deliver"})
        asked = [*start, *self.FROZEN, decision(6, 2, default="select_candidate", advice="deliver")]
        self.assertEqual(stopped(asked)[1], {"reason": "asked", "tool": "select_candidate"},
                         "a delivery is no decision of a delegation up to deliver")
        # Without a next round: the job ended, waits for its owner, or the delegation goes on. A job that ended
        # ended there, whatever its last step was: a delivery ends the job before any stop condition is tested.
        going = [*start, *self.FROZEN]
        self.assertEqual(stopped(going, "succeeded")[1], {"reason": "ended", "status": "succeeded"})
        delivered = [*start, *self.FROZEN, step(6, "deliver", "completed_with_gaps", 1, follow_=4)]
        self.assertEqual(stopped(delivered, "completed_with_gaps")[1], {"reason": "ended", "status": "completed_with_gaps"})
        self.assertEqual(stopped([*start, *self.FROZEN[:2], step(5, "seal_contract", "done", 1, follow_=3, status="error")], "failed")[1],
                         {"reason": "ended", "status": "failed"})
        self.assertEqual(stopped(going, "paused")[1], {"reason": "paused"})
        self.assertIsNone(stopped(going, "running")[1])
        self.assertIsNone(stopped(going, None)[1])
        # An answer that did not delegate, or whose follow cannot be read, has none.
        self.assertEqual(stopped([page.session(1), decision(2, 1, [("create_workspace", {})]),
                                  decision(3, 2, follow_={"until": "nowhere", "max_steps": None})]), {})

    def test_a_batch_that_did_not_run_to_its_end_takes_no_step_of_its_follow(self):
        # The owner's decision 62 (controller._cut_short, which _stopped tests first): a call that changes the job
        # was blocked (or failed, or got a receipt instead of running, or an author call or a save had its output
        # rejected), or the answer held an invalid call: its follow takes no step, and the page says why.
        until = {"until": "deliver", "max_steps": None}
        blocked = [page.session(1), decision(2, 1, [("create_workspace", {}), ("deliver", {"reason": "Too early"}),
                                                    ("run_agent", {})], follow_=until),
                   step(3, "create_workspace", "created", 1, index=0), step(4, "deliver", "blocked", 1, index=1, status="blocked"),
                   step(5, "run_agent", "skipped", 1, index=2, status="skipped"), decision(6, 2, default="capture_baseline")]
        self.assertEqual(stopped(blocked)[1], {"reason": "cut", "tool": "deliver", "word": "blocked"})
        rejected = [page.session(1), decision(2, 1, [("create_workspace", {}), ("run_agent", {}),
                                                     ("save_candidate", {"reason": "The drafts"})], follow_=until),
                    step(3, "create_workspace", "created", 1, index=0), step(4, "run_agent", "rejected", 1, index=1),
                    step(5, "save_candidate", "skipped", 1, index=2, status="skipped"), decision(6, 2, default="run_agent")]
        self.assertEqual(stopped(rejected)[1], {"reason": "cut", "tool": "run_agent", "word": "rejected"})
        # An invalid call: the calls before it ran, it and every call after it were dropped (parse).
        invalid = [page.session(1), decision(2, 1, [("create_workspace", {})], follow_=until),
                   step(3, "create_workspace", "created", 1, index=0), decision(4, 2, default="capture_baseline")]
        invalid[1]["result"]["dropped"] = [{"tool": "get_run_state", "status": "invalid", "reason": "not in your tools table"},
                                           {"tool": "run_agent", "status": "skipped", "reason": "An earlier call was invalid"}]
        self.assertEqual(stopped(invalid)[1], {"reason": "cut", "tool": "get_run_state", "word": "invalid"})
        # A batch that ran to its end delegates: a refused look and a call whose condition was not met end nothing.
        whole = [page.session(1), decision(2, 1, [("list_candidate_files", {"candidate_id": "candidate-9"}), ("create_workspace", {}),
                                                  ("deliver", {"reason": "Too early"}, {"call": 2, "outcome": ["blocked"]})],
                                           follow_=until),
                 step(3, "list_candidate_files", "blocked", 1, index=0, status="blocked"),
                 step(4, "create_workspace", "created", 1, index=1), step(5, "deliver", "not_triggered", 1, index=2, status="not_triggered"),
                 step(6, "capture_baseline", "ready", 1, follow_=1), step(7, "seal_contract", "done", 1, follow_=2),
                 decision(8, 2, default="run_agent", advice="initial")]
        self.assertIsNone(run_flow.cut_short(whole[1]["result"], _operations(whole, 1)))
        self.assertEqual(stopped(whole)[1], {"reason": "asked", "tool": "run_agent"})
        # A journal of a nanolize from before the decision, whose delegation went on after such a batch: read as before.
        older = [*blocked[:-1], step(6, "capture_baseline", "ready", 1, follow_=1), decision(7, 2, default="seal_contract")]
        self.assertEqual(stopped(older)[1], {"reason": "asked", "tool": "seal_contract"})

    def test_the_stop_is_read_from_what_the_controller_had_read_when_it_asked_the_next_round(self):
        # The controller decides the stop on the journal it makes the next round's context from (that record's
        # through): a call of the owner's served while that round's agent answered (job_runner.serve beside it)
        # comes after, and is not why the delegation stopped. It used to read as "the owner acted".
        frozen = [page.session(1), decision(2, 1, follow_={"until": "freeze", "max_steps": None}), *self.FROZEN]
        beside = [*frozen, step(6, "cancel_operation", "not_found", caller="owner"), decision(7, 2, default="run_agent")]
        beside[-1]["result"]["through"] = 5
        self.assertEqual(stopped(beside)[1], {"reason": "stage", "tool": "run_agent", "stage": "rewrite"})
        beside[-1]["result"]["through"] = 6  # the owner's call was there before the context: the owner acted first
        self.assertEqual(stopped(beside)[1], {"reason": "owner"})
        del beside[-1]["result"]["through"]  # a record from before through: the next round's own line bounds it, as before
        self.assertEqual(stopped(beside)[1], {"reason": "owner"})
        # A next line the controller's admission wrote (its rounds, failures or token budget spent) asked nobody and
        # names no advice: nothing ran since the delegating round's context, so its advice says the decision. Both
        # used to read as "the controller was asked again".
        until = {"until": "deliver", "max_steps": None}
        idle = [page.session(1), decision(2, 1, follow_=until, advice="behavior_repair"),
                decision(3, 2, default="run_agent", outcome="budget_exhausted")]
        self.assertEqual(stopped(idle)[1], {"reason": "decision", "action": "behavior_repair"})
        # After steps (or calls) that context is older than the stop: only that nobody was asked is known.
        moved = [page.session(1), decision(2, 1, follow_=until, advice="initial"), *self.FROZEN,
                 decision(6, 2, default="run_agent", outcome="disabled")]
        self.assertEqual(stopped(moved)[1], {"reason": "not_asked", "outcome": "disabled", "tool": "run_agent"})
        # A round that was asked, also one without a usable answer, saw the advice itself.
        asked = [*moved[:-1], decision(6, 2, default="run_agent", outcome="invalid")]
        self.assertEqual(stopped(asked)[1], {"reason": "asked", "tool": "run_agent"})

    def test_the_running_step_of_a_delegation_says_it_is_the_mainlines(self):
        journal = [page.session(1), decision(2, 1, follow_={"until": "rewrite", "max_steps": None}), *self.FROZEN,
                   page.start(6, "run_agent", 1, role="implement")]
        journal[-1]["op"]["ref"] = {"round": 1, "follow": 4}
        built = page.flow(page.job(phases=("queued", "controller", "refactoring")), journal)
        focus = built["steps"][built["focus"]["step"]]
        self.assertEqual((focus["tool"], focus["state"], focus["follow"], built["focus"]["by"]), ("run_agent", "active", 4, "controller"))
        [round_] = [item for item in built["steps"] if item["kind"] == "round"]
        self.assertEqual((round_["follow"]["steps"], round_["follow"]["stopped"]), (4, None), "it goes on")


class DelegationRunTests(follow.Follow, unittest.TestCase):
    """The stop reasons the page reads, on the journals of real delegations (test_flexible_follow's)."""

    def delegated(self, result):
        journal = read_journal(self.job_dir)
        session = max(entry.get("session", 0) for entry in journal if entry.get("kind") == "session")
        found = run_flow.delegations(journal, _operations(journal, session), result["status"], self.config)
        return {number: ([op["tool"] for op in item["steps"]], item["stopped"]) for number, item in found.items()}

    def test_until_and_the_advices_decisions_stop_a_delegation_where_the_controller_stopped_it(self):
        result = self.drive(rounds(follow.delegate("freeze"), follow.delegate("rewrite"), follow.delegate("verify"),
                                   follow.delegate("deliver")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.delegated(result), {
            1: (list(MAINLINE), {"reason": "stage", "tool": "run_agent", "stage": "rewrite"}),
            2: (["run_agent", "save_candidate"], {"reason": "stage", "tool": "compare_behavior", "stage": "verify"}),
            3: (["compare_behavior"], {"reason": "decision", "action": "deliver"}),
            4: (["select_candidate", "deliver"], {"reason": "ended", "status": "completed_with_gaps"})})
        # The page's round steps and round table say the same, with the steps each took.
        view = page.view(result | {"job_id": "a" * 32})
        built = run_flow.build(view, read_journal(self.job_dir), self.config)
        shown = {item["round"]: item["follow"] for item in built["steps"] if item["kind"] == "round"}
        self.assertEqual({number: (item["until"], item["steps"], item["stopped"]["reason"]) for number, item in shown.items()},
                         {1: ("freeze", len(MAINLINE), "stage"), 2: ("rewrite", 2, "stage"), 3: ("verify", 1, "decision"),
                          4: ("deliver", 2, "ended")})
        self.assertEqual([item.get("follow") for item in built["steps"] if item["kind"] == "tool" and item["round"] == 4], [1, 2])

    def test_max_steps_stops_a_delegation(self):
        result = self.drive(rounds(follow.delegate("deliver", 2), follow.delegate("deliver", 1)))
        found = self.delegated(result)
        self.assertEqual(found[1], (list(MAINLINE[:2]), {"reason": "steps", "steps": 2}))
        self.assertEqual(found[2], ([MAINLINE[2]], {"reason": "steps", "steps": 1}))

    def test_an_outcome_the_mainline_does_not_go_on_from_and_a_repair_stop_a_delegation(self):
        result = self.drive(rounds(follow.delegate("deliver"), follow.delegate("deliver"),
                                   [("run_agent", {"role": "repair"}), ("save_candidate", {"reason": "the repair"})],
                                   follow.delegate("deliver")), bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        found = self.delegated(result)
        self.assertEqual(found[1][1], {"reason": "outcome", "tool": "compare_behavior", "word": "regressed"})
        self.assertEqual(found[2], ([], {"reason": "decision", "action": "behavior_repair"}))  # it took no step
        self.assertEqual(found[4], (["compare_behavior", "select_candidate", "deliver"],
                                    {"reason": "ended", "status": "completed_with_gaps"}))
        self.assertNotIn(3, found, "an answer of calls alone delegated nothing")


class HeldDeliveryTests(unittest.TestCase):
    def test_a_delivery_its_require_held_back_shows_what_it_required_would_have_been_and_its_gaps(self):
        gaps = [{"gap": "installation_not_passed", "failed": False, "closable": False},
                {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False, "excluded": ["candidate-check-2", "and 3 more"]},
                {"gap": "original_coverage_incomplete", "failed": False, "closable": True,
                 "stale": "it was captured under contract initial, and contract-4 is in force"},
                {"gap": "current_full_behavior_comparison_missing_or_failed", "failed": True, "closable": True},
                {"gap": "a gap\nwith text", "failed": True}, "no gap"]
        journal = [page.session(1), decision(2, 3, [("deliver", {"reason": "x", "require": "succeeded"})]),
                   {"kind": "start", "seq": 3, "process": None, "op": {"kind": "op", "session": 1, "tool": "deliver", "caller": controller.CALLER,
                                                                         "params": {}, "started_at": "t", "ref": {"round": 3, "index": 0}}},
                   step(4, "deliver", "blocked", 3, index=0, status="blocked", id="op-3",
                        result={"outcome": "blocked", "require": "succeeded", "status": "completed_with_gaps",
                                "reason": "Not delivered: require succeeded asks for a succeeded delivery", "gaps": gaps}),
                   # Not held back by require: the tools table's refusal, or an undeliverable comparison.
                   step(5, "deliver", "blocked", status="blocked", caller="owner", result={"reason": "No candidate to deliver"}),
                   step(6, "deliver", "blocked", status="blocked", caller="owner",
                        result={"outcome": "blocked", "reason": "No full behavior comparison"})]
        [held] = rd._held(_operations(journal, 1))
        self.assertEqual(held, {"id": "op-3", "round": 3, "caller": controller.CALLER, "require": "succeeded",
                                "status": "completed_with_gaps", "gaps": [
                                    {"gap": "installation_not_passed", "failed": False, "closable": False},
                                    {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False,
                                     "excluded": ["candidate-check-2"]},
                                    {"gap": "original_coverage_incomplete", "failed": False, "closable": True,
                                     "stale": "it was captured under contract initial, and contract-4 is in force"},
                                    {"gap": "current_full_behavior_comparison_missing_or_failed", "failed": True, "closable": True}]})
        self.assertNotIn("Not delivered", json.dumps(held))


    def test_a_gap_names_the_delivery_checks_whose_batch_got_no_gpu(self):
        # G4: such a check did not run and is no failure; the page says which checks, as it says which ones
        # the owner excluded. Before: the page had no word for it (the job paused instead).
        gap = {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False,
               "no_gpu": ["candidate-check-1", "candidate-check-3", "no id\nat all"], "not_run": ["candidate-check-1"]}
        shown = {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False,
                 "no_gpu": ["candidate-check-1", "candidate-check-3"]}
        journal = [page.session(1), decision(2, 3, [("deliver", {"reason": "x", "require": "succeeded"})]),
                   {"kind": "start", "seq": 3, "process": None, "op": {"kind": "op", "session": 1, "tool": "deliver", "caller": controller.CALLER,
                                                                         "params": {}, "started_at": "t", "ref": {"round": 3, "index": 0}}},
                   step(4, "deliver", "blocked", 3, index=0, status="blocked", id="op-3",
                        result={"outcome": "blocked", "require": "succeeded", "status": "completed_with_gaps",
                                "reason": "Not delivered", "gaps": [gap]})]
        [held] = rd._held(_operations(journal, 1))
        self.assertEqual(held["gaps"], [shown])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "context.json"
            path.write_text(json.dumps({"acceptance": {"status": "completed_with_gaps", "best_reachable": True, "gaps": [gap]}}))
            self.assertEqual(rd._round_context(path)["acceptance"]["gaps"], [shown])
        script = (Path(rd.__file__).parent / "assets" / "run-dashboard.js").read_text()
        self.assertIn('(gap.no_gpu || []).length ? T("their batch got no GPU: {ids}", {ids: gap.no_gpu.join(", ")})', script)
        self.assertIn('"their batch got no GPU: {ids}": "所在批次没有申请到 GPU：{ids}"', script)


class LedgerRunTests(next_job.NextJob, unittest.TestCase):
    """A controller job driven tool by tool (test_next_candidates' NextJob), read as its run page reads it."""

    def page(self):
        progress = rd._job_progress(self.job_dir, self.config)
        return progress, {row["id"]: row for row in progress["ledger"]["candidates"]}

    def test_a_candidate_row_shows_the_evidence_of_its_code_the_tools_count_with_the_candidate_it_was_observed_on(self):
        self.start(max_attempts=3)
        first = self.candidate()
        compared = self.call("compare_behavior")
        self.candidate("bad util")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the passing files")["candidate_id"]
        # Nothing ran on the restored candidate yet: its row is read from the checkpoint and the state head.
        _, rows = self.page()
        self.assertEqual(rows[restored]["reused_evidence"], {"verification": {"artifact": compared["artifact"], "candidate": first}})
        self.assertEqual((rows[restored]["verification"]["status"], rows[restored]["accepted"]), ("checks_passed", True))
        self.assertNotIn("reused_evidence", rows[first])
        self.assertEqual((rows["candidate-2"]["verification"], rows["candidate-2"].get("reused_evidence")), (None, None))
        self.assert_agrees()
        # The delivery reads the same evidence, and selects the candidate itself (decision 28).
        delivered = self.call("deliver", reason="Its files passed the full comparison")
        self.assertEqual(delivered["reused_evidence"], rows[restored]["reused_evidence"])
        progress, rows = self.page()
        self.assertEqual(rows[restored]["reused_evidence"], delivered["reused_evidence"])
        self.assertEqual(progress["ledger"]["head"]["selected"], {"id": restored, "reason": "Its files passed the full comparison",
                                                                 "by": "deliver"})
        self.assertTrue(rows[restored]["selected"])

    def test_without_evidence_reuse_a_row_shows_only_what_was_observed_on_its_candidate(self):
        self.start(max_attempts=3, policy={"evidence_reuse": False})
        first = self.candidate()
        self.call("compare_behavior")
        self.candidate("bad util")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the passing files")["candidate_id"]
        _, rows = self.page()
        self.assertEqual((rows[restored]["verification"], rows[restored]["accepted"]), (None, None))
        self.assertFalse(any("reused_evidence" in row for row in rows.values()))
        self.assert_agrees()

    def test_a_delivery_require_held_back_is_on_the_page_as_the_tool_returned_it(self):
        self.start(max_attempts=3)
        self.candidate()
        self.call("compare_behavior")
        held = self.call("deliver", reason="Only a success", require="succeeded")
        self.assertEqual((held["outcome"], held["require"]), ("blocked", "succeeded"))
        progress, _ = self.page()
        [shown] = progress["ledger"]["held"]
        self.assertEqual((shown["require"], shown["status"], shown["caller"], shown["round"]), ("succeeded", held["status"], "owner", None))
        self.assertEqual(shown["gaps"], [{"gap": gap["gap"], "failed": gap["failed"], "closable": gap["closable"]} for gap in held["gaps"]])
        self.assertIsNone(progress["ledger"]["head"]["selected"], "nothing was selected or delivered")

    def assert_agrees(self):
        """Every row shows, of each kind, the evidence the ledger counts for its code, naming the candidate it was
        observed on where that is another; without any, what was observed on the candidate itself."""
        state, (_, rows) = read_state(self.config), self.page()
        for identifier, row in rows.items():
            for kind in rd.EVIDENCE:
                entry = (ledger.current(state, kind) if identifier == ledger.candidate(state)
                         else ledger.of_candidate(state, kind, identifier))[0]
                expected = entry and entry["candidate"] != identifier and {"artifact": entry["id"], "candidate": entry["candidate"]}
                self.assertEqual((row.get("reused_evidence") or {}).get(kind), expected or None, (identifier, kind))


class DesignCallTests(frozen.DesignJob):
    """A controller job that designs again before its seal (test_flexible_freeze's scripted designer)."""

    def designer(self, test):
        """The scripted designer answers with ``test`` for leaf extra from the next session on."""
        (self.base / "facts.py").write_text(design.RUNNER.replace(repr(design.JOB_TEST), repr(test)))

    def test_every_call_of_a_design_is_shown_with_its_leaves_its_results_and_why_one_did_not_run(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["core"]})["reason"], "no_target")
        self.designer(designing.WEAK)  # refused: extra stays without a valid test
        self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["extra"]})["outcome"], "done")
        self.designer(design.JOB_TEST)
        designed = invoke(config, "design_leaf_tests")
        self.assertEqual((designed["plan_changed"], designed["recapture_owed"]), (True, True))
        # The design ended at its commit: until the capture that is the next step, its row says one is owed.
        owed = rd._job_progress(directory, config)["freeze"]["design_calls"][2]
        self.assertEqual((owed.get("recapture_owed"), owed.get("baseline")), (True, None))
        self.assertNotEqual(invoke(config, "capture_baseline")["outcome"], "blocked")
        self.assertEqual(invoke(config, "design_leaf_tests")["reason"], "no_target")
        self.assertNotIn("earlier_version", rd._job_progress(directory, config))  # a job of this version, as it was submitted
        shown = rd._job_progress(directory, config)["freeze"]
        self.assertEqual([(call["outcome"], call.get("reason"), call["leaves"], call.get("record")) for call in shown["design_calls"]],
                         [("not_run", "no_target", ["core"], None), ("done", None, ["extra"], 0), ("done", None, None, 1),
                          ("not_run", "no_target", None, None)])
        # Only for the call that accepted a test was the original's baseline captured again; after it no leaf lacks a valid test.
        captured = [(call.get("baseline"), call.get("missing_leaves")) for call in shown["design_calls"]]
        self.assertEqual(captured[:2] + captured[3:], [(None, None)] * 3)
        newest = [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"][-1]
        self.assertEqual(captured[2], (newest, 0))
        self.assertEqual(shown["leaf_tests"]["missing"], 0)
        calls = shown["designed_tests"]["calls"]
        self.assertEqual([(call["designed_for"], call["accepted"]) for call in calls], [(["extra"], 0), (["extra"], 1)])
        self.assertTrue(calls[0]["rejected"])
        self.assertEqual((shown["designed_tests"]["accepted"], shown["designed_tests"]["leaves"]), (1, 1))


class FreezeRecordTests(unittest.TestCase):
    def setUp(self):
        self.job_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.job_dir)

    def test_a_design_of_one_call_reads_as_before_and_one_of_several_names_each_call(self):
        one = {"schema_version": 1, "accepted": [{"capability": "core", "path": "/private/x"}], "rejected": [], "runner_failures": [],
               "leaves": ["core"]}
        (self.job_dir / "designed-tests.json").write_text(json.dumps(one))
        # Every summary, a job's and each call's, also counts the refused files no designer was asked to correct
        # and the scenario functions taken out of accepted files (main's counts, kept beside the calls).
        more = {"unrevised": 0, "unrevised_cases": 0, "cut": 0}
        self.assertEqual(rd._designed_tests(self.job_dir), {"recorded": True, "accepted": 1, "pinned": 0, "rejected": 0, "leaves": 1,
                                                            "finished": 0, "lost": {}, **more})
        second = {"schema_version": 1, "accepted": [], "rejected": [{"why": ["x"]}], "runner_failures": [{"status": "timeout"}],
                  "leaves": ["extra", "/not an id"]}
        merged = {"schema_version": 1, "accepted": one["accepted"], "rejected": second["rejected"],
                  "runner_failures": second["runner_failures"], "leaves": ["core", "extra"], "calls": [one, second]}
        (self.job_dir / "designed-tests.json").write_text(json.dumps(merged))
        shown = rd._designed_tests(self.job_dir)
        self.assertEqual({key: shown[key] for key in ("accepted", "rejected", "leaves", "lost")},
                         {"accepted": 1, "rejected": 1, "leaves": 1, "lost": {"timeout": 1}})
        self.assertEqual(shown["calls"], [
            {"recorded": True, "accepted": 1, "pinned": 0, "rejected": 0, "leaves": 1, "finished": 0, "lost": {}, **more,
             "designed_for": ["core"], "designed_for_total": 1},
            {"recorded": True, "accepted": 0, "pinned": 0, "rejected": 1, "leaves": 0, "finished": 0, "lost": {"timeout": 1},
             **more, "designed_for": ["extra"], "designed_for_total": 2}])
        self.assertNotIn("/private", json.dumps(shown))

    def test_each_design_call_is_shown_with_its_own_record_or_with_none(self):
        # The records of designed-tests.json name no call: a call that ended done is paired with the record of its
        # turn. Two ways that pairing used to slip, each call then shown with the record of another.
        def record(leaf):
            return {"schema_version": 1, "accepted": [{"capability": leaf, "path": "t.py"}], "rejected": [],
                    "runner_failures": [], "leaves": [leaf]}

        def shown(leaves, ended):
            """The design calls the page shows for one record a leaf, and the calls of the journal: each leaf's call
            ended as ``ended`` says (ok and done, or an error after it wrote its record)."""
            records = [record(leaf) for leaf in leaves]
            (self.job_dir / "designed-tests.json").write_text(json.dumps({**records[-1], "calls": records}))
            journal = [page.session(1)] + [step(2 + index, "design_leaf_tests", "done" if status == "ok" else None, 1, index=index,
                                                status=status, params={"leaves": [leaf]})
                                           for index, (leaf, status) in enumerate(zip(leaves, ended))]
            return rd._design_calls(_operations(journal, 1), rd._designed_tests(self.job_dir))

        def paired(calls, designed):
            return [(call["leaves"][0], designed["calls"][call["record"]]["designed_for"][0] if "record" in call else None)
                    for call in calls]
        # More calls than the summary keeps records of (the newest MAX_ITEMS): each shown call has its own.
        leaves = ["leaf-" + str(number) for number in range(1, rd.MAX_ITEMS + 2)]
        calls = shown(leaves, ["ok"] * len(leaves))
        designed = rd._designed_tests(self.job_dir)
        self.assertEqual((len(designed["calls"]), designed["calls_total"]), (rd.MAX_ITEMS, rd.MAX_ITEMS + 1))
        self.assertEqual(paired(calls, designed), [(leaf, leaf) for leaf in leaves[-rd.MAX_ITEMS:]])
        # A call that wrote its record and then raised capturing the baseline again (execution saves the record first):
        # the records and the calls that ended done no longer pair, and no call is shown with another's record.
        calls = shown(["first", "second", "third"], ["ok", "error", "ok"])
        self.assertEqual(paired(calls, rd._designed_tests(self.job_dir)), [("first", None), ("second", None), ("third", None)])
        self.assertEqual([call["outcome"] for call in calls], ["done", "error", "done"])
        # As they pair, each is its own.
        self.assertEqual(paired(shown(["first", "second"], ["ok", "ok"]), rd._designed_tests(self.job_dir)),
                         [("first", "first"), ("second", "second")])

    def test_the_calls_of_a_design_are_a_controller_jobs_only(self):
        from nanolize.job_tools import begin_session
        begin_session(self.job_dir, "test")
        self.assertNotIn("design_calls", rd._job_progress(self.job_dir, {})["freeze"])
        self.assertNotIn("design_calls", rd._job_progress(self.job_dir, {"strategy": {"name": "fixed"}})["freeze"])
        self.assertEqual(rd._job_progress(self.job_dir, CONTROLLER)["freeze"]["design_calls"], [])


class BudgetTests(unittest.TestCase):
    PROGRESS = {"freeze": {"checkpoint": None}, "counters": {"author_attempts": 2, "optimization_attempts": 1, "author_tokens": 2040},
                "limits": {"max_attempts": 5, "max_optimization_attempts": 3, "job_timeout": 7200, "deadline_epoch": 9000.0,
                           "max_total_tokens": 50000},
                "strategy": {"name": "controller", "rounds": 3, "max_rounds": 100, "tokens": 330}}

    def test_a_controller_jobs_budgets_say_what_its_controller_reads_of_them(self):
        config = {"strategy": {"name": "controller", "freeze_reserve": 0.25}}  # a job saved by an earlier build
        built = page.flow(page.job(), page.REPAIRED, config=config, progress=self.PROGRESS)
        budgets = built["budgets"]
        self.assertEqual(budgets["author_calls"], {"used": 2, "limit": 5, "left": 3})
        self.assertEqual(budgets["optimizations"], {"used": 1, "limit": 3, "left": 2})
        self.assertEqual(budgets["tokens"], {"used": 2370, "limit": 50000})
        # No time of the freeze is counted down (before: until the seal, how long a later test design was allowed).
        self.assertNotIn("freeze", budgets)
        # No author call is left once the owner's limit is spent; an unbounded one has none to count.
        spent = {**self.PROGRESS, "counters": {"author_attempts": 7}}
        self.assertEqual(page.flow(page.job(), page.REPAIRED, progress=spent)["budgets"]["author_calls"], {"used": 7, "limit": 5, "left": 0})
        unbounded = {**self.PROGRESS, "limits": {**self.PROGRESS["limits"], "max_attempts": None}}
        self.assertNotIn("left", page.flow(page.job(), page.REPAIRED, progress=unbounded)["budgets"]["author_calls"])

    def test_a_fixed_jobs_budgets_are_what_they_were(self):
        progress = {**self.PROGRESS, "strategy": {"name": "fixed"}}
        budgets = page.flow(page.job(), page.REPAIRED, config=page.FIXED, progress=progress)["budgets"]
        self.assertEqual(set(budgets), {"rounds", "author_calls", "tokens", "seconds", "tool_calls"})
        self.assertEqual(budgets["author_calls"], {"used": 2, "limit": 5})


class ServerCacheTests(unittest.TestCase):
    def test_a_finished_jobs_view_is_kept_only_once_the_call_that_ended_it_has_its_line(self):
        # A delivery writes the job's terminal record, then returns, and its journal line follows: a view read in
        # between shows that call running, and was kept for 15 s, so the page showed the delivery running.
        server = rd.DashboardServer(tempfile.mkdtemp(), "a" * 32, control_token="unused")
        self.addCleanup(server.server_close)
        running = {"job": {"status": "completed_with_gaps"}, "flow": {"steps": [{"kind": "tool", "state": "active"}]}}
        ended = {"job": {"status": "completed_with_gaps"}, "flow": {"steps": [{"kind": "tool", "state": "done"}]}}
        views = [running, ended, {"job": {"status": "running"}, "flow": {"steps": []}}]
        with unittest.mock.patch.object(rd, "run_view", side_effect=lambda *args: views.pop(0)):
            self.assertIs(server.view(), running)
            self.assertEqual(server.cache, (0.0, None))
            self.assertIs(server.view(), ended)
            self.assertIs(server.cache[1], ended)
            self.assertIs(server.view(), ended, "kept: nothing more is read")
        self.assertEqual(len(views), 1)


class SelectionTests(unittest.TestCase):
    def test_the_state_heads_selection_says_when_the_delivery_made_it(self):
        job_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, job_dir)
        from nanolize.job_tools import begin_session
        begin_session(job_dir, "test")
        for selected, shown in (({"id": "candidate-2", "reason": "Delivered", "by": "deliver"},
                                 {"id": "candidate-2", "reason": "Delivered", "by": "deliver"}),
                                ({"id": "candidate-2", "reason": "Chosen"}, {"id": "candidate-2", "reason": "Chosen"}),
                                ({"id": "candidate-2", "reason": "Chosen", "by": "not an enum!"}, {"id": "candidate-2", "reason": "Chosen"})):
            (job_dir / "rewrite-progress.json").write_text(json.dumps({"run": {"candidate": "candidate-2", "selected": selected}}))
            self.assertEqual(rd._ledger(job_dir, CONTROLLER, read_journal(job_dir), {})["head"]["selected"], shown)


class ResultFactTests(unittest.TestCase):
    """What a controller job's tools return beyond their records (plan S7), as the page's model holds it."""

    def test_a_step_shows_each_tools_new_result_as_numbers_flags_enums_and_ids(self):
        results = [
            ("compare_behavior", "regressed", {"scope": "full", "size": {"total_tokens": 16, "target_tokens": 166, "baseline_tokens": 332,
                                                                         "retained_percent": 4.8, "complete": True, "status": "met"},
                                               "unverified": {"missing_result": ["check-2", "check-3"], "a reason with text": ["check-4"]}}),
            ("run_checks", "passed", {"seconds": {"check-1": 1.25, "candidate-check-1": 0.4, "a check name": 3}}),
            ("design_leaf_tests", "done", {"plan_changed": True, "recapture_owed": True,
                                           "committed": {"tests": 2, "scenarios": 1, "performance": 0, "a text": "PRIVATE"},
                                           "sessions": {"started": 3, "completed": 2, "failed": {"timeout": 1}}}),
            ("capture_baseline", "ready", {"usable": False, "problems": ["PRIVATE PROBLEM TEXT"], "knockouts_not_evaluated": 2,
                                           "leaves_without_valid_test": ["extra"], "missing_leaves": 1, "docstring_example_cases": 0,
                                           # (``kept`` counts the designed tests that stay: none of what was dropped.)
                                           "designed_tests_dropped": {"tests": 3, "performance": 1, "kept": 5,
                                                                      "reason": "designed_tests_fail_baseline"},
                                           "fingerprint_complete": False, "recapture_after_preparation": True,
                                           "unmeasured": {"unfollowed_directory_symlink": 1, "a reason with text": "PRIVATE"}}),
            ("seal_contract", "done", {"caps": [{"gap": "installation_not_passed", "reason": "not_configured"}]}),
            ("create_workspace", "created", {"readiness": "ready", "readiness_issues": [], "freeze_steps": ["create_workspace"]}),
            # A capture whose result names what no page may show: a count that is a path, causes that are sentences.
            ("capture_baseline", "ready", {"designed_tests_dropped": {
                "tests": 2, "performance": "PRIVATE", "kept": "src/private/path.py", "reason": "a reason with text",
                "also": ["breaks_retained_check", "PRIVATE TEXT", {"a": "mapping"}]}}),
            ("run_checks", "not_run", {"reason": "not_configured", "checks": 0})]
        journal = [page.session(1), decision(2, 1, [(name, {}) for name, _, _ in results])]
        journal += [step(3 + index, name, outcome, 1, index=index, result=result) for index, (name, outcome, result) in enumerate(results)]
        built = page.flow(page.job(), journal)
        details = [item["detail"] for item in built["steps"] if item["kind"] == "tool"]
        self.assertEqual(details[0], {"scope": "full", "size": {"total_tokens": 16, "target_tokens": 166, "baseline_tokens": 332,
                                                                "retained_percent": 4.8, "complete": True, "status": "met"},
                                      "unverified": {"missing_result": 2}})
        self.assertEqual(details[1]["seconds"], {"check-1": 1.25, "candidate-check-1": 0.4})
        # A design ends at its commit: the files it committed, and that the baseline is owed a capture.
        self.assertEqual((details[2]["committed"], details[2]["recapture_owed"], details[2]["sessions"]),
                         (3, True, {"started": 3, "completed": 2, "failed": {"timeout": 1}}))
        # The capture: its verdict, the designed files it dropped with a changed original, the files it could not measure.
        self.assertEqual({key: details[3][key] for key in ("usable", "knockouts_not_evaluated", "missing_leaves", "dropped", "unmeasured")}, {
            "usable": False, "knockouts_not_evaluated": 2, "missing_leaves": 1, "dropped": 4, "unmeasured": 1})
        # And why they went, with how many designed tests stay.
        self.assertEqual((details[3]["dropped_why"], details[3]["kept"]), (["designed_tests_fail_baseline"], 5))
        # Only numbers and code words: a count that is no number is none, and a cause that is no code word is left out.
        self.assertEqual({key: details[6].get(key) for key in ("dropped", "dropped_why", "kept")},
                         {"dropped": 2, "dropped_why": ["breaks_retained_check"], "kept": None})
        self.assertEqual(details[4]["caps"], 1)
        self.assertEqual(details[5]["readiness"], "ready")
        # A run of the owner's delivery checks in a job whose owner configured none had nothing to do: counted apart.
        unconfigured = [item for item in built["steps"] if item["kind"] == "tool"][-1]
        self.assertEqual((unconfigured["off"], unconfigured["moves"]), (True, False))
        self.assertNotIn("PRIVATE", json.dumps(built))
        self.assertNotIn("a check name", json.dumps(built))
        # A fixed job's steps read as before: none of these.
        fixed = [page.session(1), step(2, "compare_behavior", "regressed", caller="strategy:fixed", result=results[0][2])]
        [compared] = [item for item in page.flow(page.job(), fixed, config=page.FIXED)["steps"] if item["kind"] == "tool"]
        self.assertEqual(compared["detail"], {"scope": "full"})

    def test_the_freeze_results_and_the_caps_are_read_for_stage_03(self):
        history = _operations([page.session(1),
            step(2, "create_workspace", "created", result={"readiness": "ready", "readiness_issues": ["mixed_checks", "a code!"],
                                                           "freeze_steps": ["create_workspace", "capture_baseline", "seal_contract"],
                                                           "leaf_test_policy": {"facts": True, "design": False, "strict": True,
                                                                                "knockout_scope": "leaf", "scenarios": None}}),
            step(3, "capture_baseline", "ready", result={"usable": True, "problems": [], "missing_leaves": 2}),
            step(4, "design_leaf_tests", "done", result={"outcome": "done", "plan_changed": True, "recapture_owed": True,
                                                         "committed": {"tests": 2, "scenarios": 0, "performance": 0}}),
            step(5, "capture_baseline", "ready", result={"usable": False, "problems": ["x" * 400, "two"], "missing_leaves": 1,
                                                         "leaves_without_valid_test": ["extra"], "knockouts_not_evaluated": 0,
                                                         "docstring_example_cases": 3, "fingerprint_complete": False,
                                                         "unmeasured": {"unfollowed_directory_symlink": 1, "link_out_of_tree": 1},
                                                         "recapture_after_preparation": True}),
            step(6, "seal_contract", "done", result={"caps": [
                {"gap": "installation_not_passed", "reason": "not_configured"},
                {"gap": "original_coverage_incomplete", "reason": "baseline_unusable", "problems": ["one problem"]},
                {"gap": "behavior_obligations_incomplete", "reason": "no_valid_test", "capabilities": ["extra", "and 2 more"]},
                {"gap": "original_checks_not_verified", "reason": "original_tests_unverified", "tests": 4, "checks": 2},
                "no cap"]})], 1)
        found = rd._freeze_results(history)
        self.assertEqual(found["workspace"], {"readiness": "ready", "readiness_issues": ["mixed_checks"],
                                              "freeze_steps": ["create_workspace", "capture_baseline", "seal_contract"],
                                              # No switch for writing test facts: a policy that names one is read without it.
                                              "leaf_test_policy": {"design": False, "strict": True, "knockout_scope": "leaf"}})
        self.assertNotIn("fact_calls", found)
        usability = found["usability"]  # the newest capture's
        # Files of the original the capture could not measure into its fingerprint: how many in all.
        self.assertEqual((usability["unmeasured"], usability["recapture_after_preparation"]), (2, True))
        self.assertEqual([rd._unmeasured(value) for value in ({"a": 2, "b": 1, "c": "x", "d": -1}, [{"name": "x"}, {}], None, 3)], [3, 2, 0, 0])
        self.assertEqual((usability["usable"], len(usability["problems"][0]), usability["problems_total"],
                          usability["leaves_without_valid_test"], usability["docstring_example_cases"]), (False, 300, 2, ["extra"], 3))
        # A cap's checks or capabilities are listed by id (a count, or a text such as "and 2 more", is left out).
        self.assertEqual(found["caps"], [
            {"gap": "installation_not_passed", "reason": "not_configured"},
            {"gap": "original_coverage_incomplete", "reason": "baseline_unusable", "problems": ["one problem"]},
            {"gap": "behavior_obligations_incomplete", "reason": "no_valid_test", "capabilities": ["extra"]},
            {"gap": "original_checks_not_verified", "reason": "original_tests_unverified", "tests": 4}])

    def test_a_design_that_committed_tests_is_shown_with_the_capture_that_followed_it(self):
        def design(seq, **result):
            return step(seq, "design_leaf_tests", "done", result={"outcome": "done", **result})

        def capture(seq, artifact, **result):
            return step(seq, "capture_baseline", "ready", result={"usable": True, "artifact": artifact, **result})
        committed = {"plan_changed": True, "recapture_owed": True, "committed": {"tests": 2, "scenarios": 1, "performance": 0}}
        history = _operations([page.session(1),
            capture(2, "baseline-1", missing_leaves=3),
            design(3, plan_changed=False),                                  # designers ran, nothing accepted
            design(4, **committed),                                        # the first design that committed files
            design(5, **{**committed, "committed": {"tests": 1}}),         # a second one before any capture: one capture pays for both
            capture(6, "baseline-2", missing_leaves=1),
            design(7, **committed),
            step(8, "capture_baseline", "error", status="error"),          # a capture that did not end leaves it owed
            capture(9, "baseline-1", missing_leaves=3, designed_tests_dropped={"tests": 2, "performance": 1}),
            design(10, **committed),
            # A capture that took some designed files out and kept others says how many stay and why some went
            # (a cause that is no code word is not handed on).
            capture(11, "baseline-4", missing_leaves=0, designed_tests_dropped={
                "tests": 2, "performance": 0, "kept": 7, "reason": "designed_tests_fail_baseline",
                "also": ["breaks_retained_check", "PRIVATE TEXT"], "a text": "PRIVATE"}),
            design(12, **committed),
            # What no page may show is not handed on: a count that is a path, and more further causes than four.
            capture(13, "baseline-5", missing_leaves=0, designed_tests_dropped={
                "tests": 1, "kept": "src/private/path.py", "reason": "designed_tests_fail_baseline",
                "also": ["cause_%d" % number for number in range(6)]}),
            design(14, **committed)], 1)                                   # nothing followed it yet
        rows = rd._design_calls(history, None)
        self.assertEqual([{key: row.get(key) for key in ("baseline", "missing_leaves", "recapture_owed", "dropped")} for row in rows], [
            {"baseline": None, "missing_leaves": None, "recapture_owed": None, "dropped": None},
            # Review: the first of two designs before one capture kept saying that its baseline is owed.
            {"baseline": "baseline-2", "missing_leaves": 1, "recapture_owed": None, "dropped": None},
            {"baseline": "baseline-2", "missing_leaves": 1, "recapture_owed": None, "dropped": None},
            {"baseline": "baseline-1", "missing_leaves": 3, "recapture_owed": None, "dropped": {"tests": 2, "performance": 1}},
            {"baseline": "baseline-4", "missing_leaves": 0, "recapture_owed": None, "dropped": {
                "tests": 2, "performance": 0, "kept": 7, "reason": "designed_tests_fail_baseline", "also": ["breaks_retained_check"]}},
            {"baseline": "baseline-5", "missing_leaves": 0, "recapture_owed": None, "dropped": {
                "tests": 1, "reason": "designed_tests_fail_baseline", "also": ["cause_0", "cause_1", "cause_2", "cause_3"]}},
            {"baseline": None, "missing_leaves": None, "recapture_owed": True, "dropped": None}])
        # Two designs before a capture that dropped their files: both rows say so.
        gone = _operations([page.session(1), design(2, **committed), design(3, **committed),
                            capture(4, "baseline-1", missing_leaves=3, designed_tests_dropped={"tests": 4})], 1)
        self.assertEqual([row.get("dropped") for row in rd._design_calls(gone, None)], [{"tests": 4}, {"tests": 4}])
        self.assertFalse(any("without_valid_test" in leaf for row in rd._design_calls(_operations([page.session(1), design(
            2, plan_changed=False, per_leaf=[{"leaf": "core", "accepted": 1, "pinned": 0, "rejected": {}, "without_valid_test": True}])], 1), None)
            for leaf in row["per_leaf"]))

    def test_a_job_of_an_earlier_version_is_marked_for_the_page(self):
        # Review: the page showed such a job with this version's sentences about the author and never said so.
        earlier = {"manifest": {"knowledge": {"contracts": [{"id": "fact.1", "tested_by": ["c"], "cases": []}]}}}
        self.assertTrue(rd._earlier(earlier))
        self.assertFalse(rd._earlier({"manifest": {"knowledge": {"contracts": [{"id": "c-1"}]}}}))
        self.assertFalse(rd._earlier({}))
        # Its configuration marks it too: the setting for when source is lent, the switch for writing facts.
        self.assertTrue(rd._earlier({}, {"source_reference": "never"}))
        self.assertTrue(rd._earlier({}, {"check_validation": {"facts": False, "design": True}}))
        self.assertFalse(rd._earlier({}, {"check_validation": {"design": True}, "original_overlap": {"mode": "on"}}))
        self.assertFalse(rd._earlier({}, None))
        with tempfile.TemporaryDirectory() as name:
            job = Path(name)
            self.assertNotIn("earlier_version", rd._job_progress(job, {}))
            self.assertIs(rd._job_progress(job, {"source_reference": "on_failed_check"})["earlier_version"], True)
            (job / "plan.json").write_text(json.dumps(earlier))
            self.assertIs(rd._job_progress(job, {})["earlier_version"], True)

    def test_a_long_steps_progress_reaches_the_page_as_enums_and_numbers(self):
        record = {"job_id": "j", "status": "running", "events": [], "step_progress": {
            "tool": "capture_baseline", "updated": "2026-11-18T10:00:00Z", "stage": "knockouts", "note": "PRIVATE /home/x",
            "knockouts": {"pairs": "declared", "leaves": 40, "leaves_done": 12, "kills_to_confirm": 3,
                          "budget_ends": "2026-11-18T11:00:00Z", "note": "PRIVATE"}}}
        # (When the knockouts' time ends is a time, read as one and written as one: the page says how long they may still run.)
        self.assertEqual(rd._job_view(record)["step_progress"], {"tool": "capture_baseline", "stage": "knockouts", "knockouts": {
            "leaves": 40, "leaves_done": 12, "kills_to_confirm": 3, "pairs": "declared", "budget_ends": "2026-11-18T11:00:00+00:00"}})
        self.assertNotIn("PRIVATE", json.dumps(rd._job_view(record)))
        self.assertEqual(rd._job_view({**record, "step_progress": {"tool": "design_leaf_tests", "stage": "review", "round": 2}})[
            "step_progress"], {"tool": "design_leaf_tests", "stage": "review", "round": 2})
        # A design's designers: how many leaves they write tests for, in how many sessions (numbers alone).
        self.assertEqual(rd._job_view({**record, "step_progress": {"tool": "design_leaf_tests", "stage": "designers", "round": 1,
                                                                   "leaves": 12, "sessions": 14, "note": "PRIVATE"}})["step_progress"],
                         {"tool": "design_leaf_tests", "stage": "designers", "round": 1, "leaves": 12, "sessions": 14})
        self.assertNotIn("sessions", rd._job_view({**record, "step_progress": {"tool": "capture_baseline", "stage": "checks", "sessions": 3}})[
            "step_progress"])
        # On a compute node the knockouts are one batch: where they run and how many leaves.
        self.assertEqual(rd._job_view({**record, "step_progress": {"tool": "capture_baseline", "stage": "knockouts", "knockouts": {
            "place": "compute_node", "leaves": 40, "budget_ends": "2026-11-18T11:00:00Z"}}})["step_progress"]["knockouts"],
            {"leaves": 40, "place": "compute_node", "budget_ends": "2026-11-18T11:00:00+00:00"})
        # What is no time is no end of the budget.
        self.assertEqual(rd._job_view({**record, "step_progress": {"tool": "capture_baseline", "stage": "knockouts", "knockouts": {
            "leaves": 40, "budget_ends": "PRIVATE /home/x"}}})["step_progress"]["knockouts"], {"leaves": 40})
        for none in (None, {}, {"stage": "checks"}, {"tool": "a tool with spaces"}, "running"):
            self.assertNotIn("step_progress", rd._job_view({**record, "step_progress": none}))
        self.assertNotIn("PRIVATE", json.dumps(rd._job_view(record)))

    def test_a_rounds_context_gives_where_the_job_stood_against_delivery_and_its_caps(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "context.json"
            path.write_text(json.dumps({"tools": [{"name": "SECRET TOOL TABLE"}], "acceptance": {
                "status": "completed_with_gaps", "best_reachable": True,
                "gaps": [{"gap": "installation_not_passed", "failed": False, "closable": False, "status": "not_configured"},
                         {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False,
                          "excluded": ["candidate-check-1"], "not_run": ["candidate-check-1"]}]},
                "caps": [{"gap": "installation_not_passed", "reason": "not_configured"}]}))
            self.assertEqual(rd._round_context(path), {
                "acceptance": {"status": "completed_with_gaps", "best_reachable": True, "gaps": [
                    {"gap": "installation_not_passed", "failed": False, "closable": False},
                    {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False, "excluded": ["candidate-check-1"]}]},
                "caps": [{"gap": "installation_not_passed", "reason": "not_configured"}]})
            path.write_text(json.dumps({"acceptance": {"status": "blocked", "reason": "No candidate to deliver: save one",
                                                       "best_reachable": False, "gaps": []}}))
            self.assertEqual(rd._round_context(path), {"acceptance": {"status": "blocked", "best_reachable": False,
                                                                      "reason": "No candidate to deliver: save one", "gaps": []}})

    def test_a_selection_the_delivery_makes_itself_is_no_gap_left_to_close_beside_best_reachable(self):
        # While nothing is selected the context lists candidate_not_selected as closable, yet the delivery selects the
        # current candidate itself and status and best_reachable are judged after that (controller._acceptance). The
        # rounds table used to read "best reachable · 1 closable", and stage 06 "best reachable: yes" beside a gap
        # "a tool can still close it".
        with tempfile.TemporaryDirectory() as name:
            workspace = Path(name) / "controller" / "0001" / "workspace"
            workspace.mkdir(parents=True)
            path = workspace / "context.json"
            unselected = {"gap": "candidate_not_selected", "failed": False, "closable": True, "candidate": "candidate-2",
                          "selected": None}
            gaps = [{"gap": "installation_not_passed", "failed": False, "closable": False, "status": "not_configured"},
                    unselected]
            path.write_text(json.dumps({"acceptance": {"status": "completed_with_gaps", "best_reachable": True, "gaps": gaps}}))
            journal = [page.session(1), decision(2, 1, [("deliver", {"reason": "Nothing more to close"})])]
            [round_], _ = rd._controller_rounds(journal, _operations(journal, 1), "running", CONTROLLER, Path(name))
            self.assertEqual(round_["acceptance"], {"status": "completed_with_gaps", "best_reachable": True, "gaps": 2,
                                                    "failed": 0, "closable": 0})
            self.assertEqual(round_["context"]["acceptance"]["gaps"][1], {"gap": "candidate_not_selected", "failed": False,
                                                                          "closable": True, "by_delivery": True})
            # Another candidate selected stays a gap select_candidate closes; without a candidate no delivery closes it.
            for other in ({**unselected, "selected": "candidate-1"}, {**unselected, "candidate": None}):
                path.write_text(json.dumps({"acceptance": {"status": "blocked", "best_reachable": False, "gaps": [other]}}))
                self.assertEqual(rd._round_context(path)["acceptance"]["gaps"],
                                 [{"gap": "candidate_not_selected", "failed": False, "closable": True}])

    def test_a_held_back_delivery_names_the_excluded_checks_and_the_stale_baseline_where_the_report_has_them(self):
        from nanolize.job_tools import deliver
        report = {"gaps": ["owner_delivery_checks_not_passed", "original_coverage_incomplete", "installation_not_passed"], "details": {
            "owner_delivery_checks_not_passed": {"failed": False, "closable": False, "excluded": ["candidate-check-2"],
                                                 "not_run": ["candidate-check-2"], "failed_checks": []},
            "original_coverage_incomplete": {"failed": False, "closable": True, "stale": "it was captured under contract initial"},
            "installation_not_passed": {"failed": False, "closable": False, "status": "not_configured"}}}
        self.assertEqual(deliver.held_gaps(report), [
            {"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False, "excluded": ["candidate-check-2"]},
            {"gap": "original_coverage_incomplete", "failed": False, "closable": True, "stale": "it was captured under contract initial"},
            {"gap": "installation_not_passed", "failed": False, "closable": False}])


class RoundContextRunTests(follow.Follow, unittest.TestCase):
    def test_each_round_says_where_the_job_stood_against_delivery_and_the_newest_gives_the_caps(self):
        result = self.drive(rounds(follow.delegate("freeze"), follow.delegate("deliver", 20)))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        progress = rd._job_progress(self.job_dir, self.config, status=result["status"])
        rounds_ = progress["ledger"]["rounds"]
        # Round 1 was asked before the job had planned its contract: its context has no acceptance yet.
        self.assertNotIn("acceptance", rounds_[0])
        self.assertEqual(rounds_[1]["acceptance"]["status"], self.contexts[1]["acceptance"]["status"])
        self.assertEqual(rounds_[1]["acceptance"]["gaps"], len(self.contexts[1]["acceptance"]["gaps"]))
        self.assertNotIn("context", rounds_[1], "the whole context is read once, for the ledger")
        newest = progress["ledger"]["acceptance"]
        self.assertEqual((newest["round"], newest["status"], newest["best_reachable"]),
                         (2, self.contexts[1]["acceptance"]["status"], self.contexts[1]["acceptance"]["best_reachable"]))
        self.assertEqual([gap["gap"] for gap in newest["gaps"]], [gap["gap"] for gap in self.contexts[1]["acceptance"]["gaps"]])
        # The caps the context showed are the seal's, which stage 03 reads from the seal itself.
        self.assertEqual([cap["gap"] for cap in progress["ledger"]["caps"]], [cap["gap"] for cap in self.contexts[1]["caps"]])
        self.assertEqual(progress["freeze"]["caps"], progress["ledger"]["caps"])
        self.assertIn("installation_not_passed", [cap["gap"] for cap in progress["freeze"]["caps"]])
        self.assertEqual(progress["freeze"]["workspace"]["freeze_steps"], list(MAINLINE))
        self.assertIs(progress["freeze"]["usability"]["usable"], True)

    def test_a_rounds_context_its_agent_left_unreadable_costs_only_that_rounds_column(self):
        # The context lies in the round's own workspace, which its agent may have written into (consult then
        # refuses the round): a file that is no JSON object, a link or no JSON at all reads as no context, and
        # the page is still made (it used to raise, and the page server answered 503 on every poll).
        result = self.drive(rounds(follow.delegate("freeze"), follow.delegate("deliver", 20)))
        path = self.job_dir / "controller" / "0002" / "workspace" / "context.json"
        for written in ("{ the agent's notes", "[1, 2]", "a link"):
            with self.subTest(written=written):
                path.unlink()
                if written == "a link":
                    path.symlink_to(self.job_dir / "plan.json")
                else:
                    path.write_text(written)
                self.assertEqual(rd._round_context(path), {})
                progress = rd._job_progress(self.job_dir, self.config, status=result["status"])
                self.assertNotIn("acceptance", progress["ledger"]["rounds"][1])
                self.assertNotIn("acceptance", progress["ledger"])  # round 1 was asked before the contract was planned
                self.assertEqual(len(progress["ledger"]["rounds"]), 2)


class CountedReadTests(unittest.TestCase):
    def test_the_candidate_rows_read_the_journal_once_whatever_the_number_of_candidates(self):
        # Each row of the candidates table shows the evidence the job's tools count for its code (_counted): the newest
        # comparison, run of the owner's checks and installation, for each of the newest 40 candidates. Each read went
        # through the whole journal again, 120 times a view of a page polled every second (0.9 s at 9000 operations).
        class Counted(list):
            def __init__(self, items):
                super().__init__(items)
                self.reads = 0

            def __iter__(self):
                self.reads += 1
                return super().__iter__()

            def __reversed__(self):
                self.reads += 1
                return super().__reversed__()
        bindings = {number: {"candidate": "candidate-" + str(number), "commit": "c" + str(number), "tree_sha256": "t" + str(number),
                             "contract": "initial", "owner_revision": None, "environment_revision": 0,
                             "original_environment_revision": 0, "content_sha256": "same" if number in (1, 3) else str(number),
                             "environment": "e"} for number in range(1, 11)}
        history = Counted([{"seq": number, "tool": "compare_behavior", "status": "ok", "candidate": "candidate-" + str(number),
                            "binding": bindings[number], "artifacts": [{"id": "verification-" + str(number), "kind": "verification"}]}
                           for number in range(1, 11)])
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / ledger.ROOT).mkdir()
            for number in range(1, 11):
                (Path(name) / ledger.ROOT / ("verification-" + str(number) + ".json")).write_text(
                    json.dumps({"verification_scope": "full"}))
            counted = rd._counted(Path(name), CONTROLLER, history, {}, None)
            found = {(number, kind): counted("candidate-" + str(number), kind) for number in range(1, 11)
                     for kind in ("verification", "checks", "installation")}
        self.assertLessEqual(history.reads, 2)  # before: 31, once for each candidate and kind
        self.assertEqual(found[2, "verification"], {"artifact": "verification-2", "candidate": "candidate-2", "seq": 2})
        # candidate-3 holds candidate-1's files: each reads the newest comparison of that code up to its own last line.
        self.assertEqual(found[3, "verification"]["artifact"], "verification-3")
        self.assertEqual(found[1, "verification"]["artifact"], "verification-1")
        self.assertIsNone(found[2, "checks"])


if __name__ == "__main__":
    unittest.main()
