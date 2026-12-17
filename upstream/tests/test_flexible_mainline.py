# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The mainline stays the mainline (plan section 7, its second and third tests).

- A controller that answers the old way (no when, no follow, no reference) leaves the journal it left
  before the flexible tools: every line in order, with its tool, caller, round and index,
  parameters, status and outcome, a receipt's or refusal's reason, a delivery's gaps and a round's
  answer. The golden's baseline was recorded with the code before them (3ec4642, the plan's
  baseline). The differences the plan intends are its intended section, scenario by scenario, as
  the lines that leave and the lines that come, each with why (INTENDED): the round rules of S2
  (a refused look ends no batch; a round of looks is usable once, which rounds_of_looks showed until
  S8 made its looks invalid calls), two changes of S5 (deliver
  selects the current candidate when none is; a restore over unsaved drafts needs discard_drafts)
  and S6's freeze order, which leaves out the steps the leaf test policy turns off (the scenarios'
  fixture has no check_validation: the mainline freezes with create_workspace, capture_baseline and
  seal_contract, and a controller that calls the two others still gets not_run), S7's run_checks,
  which without check_names runs the owner's delivery checks alone (the fixture has none: not_run),
  and S8's hidden tools: an old-way answer that calls get_run_state, measure_code or
  evaluate_acceptance has that call invalid, with where the same is now, and a recorded request's
  receipt names history.jsonl. Four more the plan decides in its work packages but section 7 does
  not list: S1's evidence of the same code (a restored candidate with compared files is not
  compared again), S5's earlier refusal of a delivery without a full comparison, S2's unchanged
  save (a round whose only change is one is unusable) and S6's second test design before the seal.
  A tool's result keeps only its outcome, reason and a delivery's gaps here: S1, S2 and S5 added
  result fields by design (closable, unchanged, reused_evidence). The tools table, which the plan's
  fourth difference changes, is in no journal. Every other scenario is the same line for line.
  One difference is no plan's but the later change that took the step that wrote test facts out of
  every job (an author reads the original's source): the freeze has four steps where the baseline's
  had write_test_facts second. The scripts follow the order of the code they run on (FROZEN, SECOND
  and THIRD are freeze.NEXT_ORDER's), so the baseline's scripts are these scripts on the baseline's
  code and its recording stands; with this code an answer that freezes is one call shorter, and the
  scripts that called write_test_facts by its place call capture_baseline (NO_FACT_STEP).
- A job whose controller only delegates to the mainline (follow) takes the steps of a job whose
  controller never answers; its delivery requires best_reachable (S4).

To record the baseline again, run OldWayTests with the code of the baseline (an export of 3ec4642
whose tests directory holds this file and the golden) and NANOLIZE_RECORD_FLEXIBLE_MAINLINE=baseline,
and copy the golden back here. After a change the plan intends, run OldWayTests with this code and
NANOLIZE_RECORD_FLEXIBLE_MAINLINE=intended, name the scenario's reason in INTENDED and review the
golden's diff.
"""
import difflib
import json
import os
import re
import unittest
from pathlib import Path

import test_auto_repair as repair
import test_next_loop as loop
from test_next_loop import FREEZE, REASON, follow, rounds

from nanolize.job_tools import freeze, read_journal

FLEXIBLE_GOLDEN = Path(__file__).with_name("flexible_mainline_golden.json")
RECORDING = os.environ.get("NANOLIZE_RECORD_FLEXIBLE_MAINLINE")  # baseline, intended or None
# The freeze in one answer, and the step after create_workspace: those of the code the scripts run on, so the baseline's
# scripts (recorded on a freeze of five steps, the second write_test_facts) are these scripts on that code.
FROZEN = [(name, {}) for name in FREEZE]
SECOND, THIRD = FREEZE[1:3]
GONE = ("write_test_facts",)  # the baseline's freeze step that no job has any more
DIGEST = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{40})(?![0-9a-f])")
SAVE = ("save_candidate", {"reason": "An implementation"})
LOOKS = [("get_run_state", {}), ("evaluate_acceptance", {})]

# The scenarios: (keyword options for drive, the agent's answers as rounds(...) takes them, then).
SCENARIOS = {
    "follows_the_advice": ({}, (), "follow"),
    "batches": ({}, (FROZEN, [("run_agent", {"role": "implement", "instructions": "Keep falsy values."}), SAVE,
                              ("compare_behavior", {}), ("measure_code", {})],
                     [("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("evaluate_acceptance", {}),
                      ("deliver", REASON)]), "follow"),
    "repairs": ({"bodies": [repair.B4, loop.GOOD], "max_attempts": 3}, (), "follow"),
    "refused_change_ends_its_batch": ({}, ([("deliver", REASON), ("create_workspace", {})],), "follow"),
    "invalid_calls": ({}, (None, [(SECOND, {"unknown": 1})], [("capture_baseline", {}),
                                                               ("design_leaf_tests", {})]), "follow"),
    "request_ids": ({}, ([("create_workspace", {}, "env")], [("create_workspace", {}, "env"), (SECOND, {})],
                         [("get_run_state", {}, "env")],
                         [(SECOND, {}, "facts"), (THIRD, {}, "facts")],
                         [(SECOND, {}, "op-3")]), "follow"),
    "never_answers": ({"policy": {"max_failures": 2}}, (), "silent"),
    "rounds_of_looks": ({"policy": {"max_failures": 2}}, (), "looks"),
    "refused_look": ({}, ([("get_knowledge", {"capability_id": "core"}), *FROZEN],), "follow"),
    "delivers_unselected": ({}, (FROZEN, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})],
                                 [("deliver", REASON)]), "follow"),
    # One optimization, a number of the owner's: under the default the optimize call is refused as one that
    # could only be for size (advice.size_only), and no drafts would wait for the restore.
    "restores_over_drafts": ({"max_attempts": 2, "max_optimization_attempts": 1},
                             (FROZEN, [("run_agent", {"role": "implement"}), SAVE],
                              [("run_agent", {"role": "optimize"})],
                              [("restore_candidate", {"candidate_id": "candidate-1", "reason": "Back"})]), "follow"),
    "runs_checks": ({}, (FROZEN, [("run_agent", {"role": "implement"}), SAVE, ("run_checks", {}),
                                  ("compare_behavior", {})]), "follow"),
    # Added by the review: S1's evidence of the same code, S5's refusal of a delivery without a full comparison, S2's
    # unchanged save and S6's second test design, where an old-way answer meets them.
    "restores_compared_files": ({"bodies": [loop.GOOD, repair.B4], "max_attempts": 3},
                                (FROZEN, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})],
                                 [("run_agent", {"role": "repair"}), SAVE, ("compare_behavior", {})],
                                 [("restore_candidate", {"candidate_id": "candidate-1", "reason": "Back"})]), "follow"),
    "delivers_uncompared": ({}, (FROZEN, [("run_agent", {"role": "implement"}), SAVE], [("deliver", REASON)]), "follow"),
    "saves_unchanged_drafts": ({"bodies": [loop.GOOD, loop.GOOD], "max_attempts": 3, "policy": {"max_failures": 1}},
                               (FROZEN, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})],
                                [("run_agent", {"role": "repair"})], [SAVE]), "follow"),
    "designs_twice": ({}, ([*FROZEN[:-1], ("design_leaf_tests", {}), FROZEN[-1]],), "follow"),
}

# Why an old-way answer's journal changes in a scenario, by the work package of the plan that intends it.
# The golden's intended section holds the change itself (the lines that leave and those that come).
# After the plan: no job has a step that writes test facts (freeze.NEXT_ORDER has four steps, the baseline's five).
# A script that freezes in one answer (FROZEN) is one call shorter than the baseline's.
NO_FACT_STEP = ("no job has a step that writes test facts any more, so the answer that freezes is one call shorter: "
                "its write_test_facts lines leave, and the calls after it in that answer have an index one lower")
# S6 (plan section 7, change 5): the fixture's job has no leaf test policy, so the mainline's freeze leaves out
# design_leaf_tests (freeze.order, advice._freeze); with write_test_facts, which no freeze has: two steps fewer
# wherever the advice freezes.
POLICY_OFF = ("S6: the job's leaf test policy is off (no check_validation), so the mainline's freeze does not take "
              "design_leaf_tests (plan section 7, change 5), nor write_test_facts, a step no job has any more")
# S8 (plan section 7, change 7): the tools a controller does not see (controller.HIDDEN_TOOLS) are not in its tools
# table, and a call of one is invalid, with where the same is now.
HIDDEN = "S8: {tools} not in a controller's tools table (plan section 7, change 7): a call of one is invalid"
INTENDED = {
    "rounds_of_looks": HIDDEN.format(tools="get_run_state and evaluate_acceptance are") + ", so an answer of "
                       "these looks is invalid (corrected once, then lost) and the advice takes its step after "
                       "each such round, until max_failures of them disable the controller (the rounds of looks "
                       "S2 made usable once are tests/test_flexible_rounds.py's, with get_knowledge); and "
                       + POLICY_OFF + " once the advice freezes",
    "follows_the_advice": POLICY_OFF + ": two rounds fewer for a controller that answers the advice's step",
    "refused_change_ends_its_batch": POLICY_OFF + ": two rounds fewer once the controller follows the advice",
    "repairs": POLICY_OFF + ": two rounds fewer before the author is called; the repair rounds are the same",
    "invalid_calls": POLICY_OFF + ": the advice's step after an invalid answer is capture_baseline, and the "
                     "controller's own design_leaf_tests still runs (not_run); the invalid answer calls the freeze's "
                     "second step with a parameter it does not have (SECOND), which is capture_baseline where the "
                     "baseline's code had write_test_facts, so its receipt names capture_baseline and its parameters",
    "never_answers": POLICY_OFF + ": the advice takes neither step when the controller does not answer",
    "request_ids": POLICY_OFF + ": the advice names capture_baseline where it named write_test_facts, and one "
                   "round fewer before the seal; the script's own calls of the freeze's second and third steps "
                   "(SECOND, THIRD) are capture_baseline's and design_leaf_tests' where the baseline's code had "
                   "write_test_facts and capture_baseline, so the receipts name those, and the call that ran under "
                   "the id facts is a capture (ready, where write_test_facts returned not_run); "
                   "and " + HIDDEN.format(tools="get_run_state is") + ", so the round that called it alone is "
                   "invalid (the advice captures the baseline after it, and seals it after the round with "
                   "the malformed id), and a recorded request's receipt says history.jsonl shows its result",
    "refused_look": "S2: a refused look ends no batch, so the freeze its answer chose runs in that round and the "
                    "rounds that took it one step at a time are no longer needed; the mainline's calls are the same "
                    "but write_test_facts: " + NO_FACT_STEP,
    "batches": HIDDEN.format(tools="measure_code and evaluate_acceptance are") + " (compare_behavior's size, and "
               "the context's acceptance and deliver(require), say what they did), so the calls of its "
               "answer before it run, the delivery after evaluate_acceptance is skipped, and the next round "
               "delivers as the advice says; and " + NO_FACT_STEP,
    "delivers_unselected": "S5: deliver selects the current candidate when none is selected (plan section 7, change "
                           "1): no candidate_not_selected gap; and " + NO_FACT_STEP,
    "restores_over_drafts": "S5: a restore over drafts no save took is blocked without discard_drafts (plan section 7, "
                            "change 2); the advice saves the drafts first, which takes one more round; and "
                            + NO_FACT_STEP,
    "runs_checks": "S7: a controller job's run_checks without check_names runs the owner's delivery checks alone (plan "
                   "section 7, change 6); the fixture's owner configured none, so it returns not_run (not_configured) "
                   "where it ran every retained behavior check and passed; and " + NO_FACT_STEP,
    # The plan decides these in its work packages, and its section 7 does not list them.
    "restores_compared_files": "S1: evidence belongs to the code (ledger.current; evidence_reuse is true by default, "
                               "decision 27): the restored candidate holds candidate-1's files, so the advice takes "
                               "candidate-1's full comparison and selects and delivers it without comparing it again; "
                               "and " + NO_FACT_STEP,
    "delivers_uncompared": "S5: the tools table blocks deliver while the current code has no full comparison (a truer "
                           "blocked reason), so the call is refused before it starts (no start line), with the reason "
                           "the comparison rule of S1 words; and " + NO_FACT_STEP,
    "saves_unchanged_drafts": "S2: a round whose only change is a save of the code the job held is unusable (decision "
                              "8), so with max_failures 1 the controller is disabled after it and the advice selects "
                              "and delivers; and S1: the new candidate holds candidate-1's files, so it is not "
                              "compared again; and " + NO_FACT_STEP,
    "designs_twice": "S6: a controller job may design tests again before the seal, so the answer's second "
                     "design_leaf_tests is no longer blocked as one that ran already, which ended the batch: it "
                     "returns not_run (the fixture's leaf test policy is off), the seal of the same answer runs, and "
                     "the round that sealed after it is no longer needed; and " + NO_FACT_STEP,
}


def _line(entry, root):
    """One journal line as the comparison keeps it: a JSON array, its kind first."""
    kind = entry.get("kind")
    if kind in ("op", "owner"):
        result = entry.get("result") or {}
        kept = {key: result[key] for key in ("reason", "gaps") if key in result and (
            key == "gaps" or entry.get("status") != "ok")}
        line = [kind, entry.get("ref"), entry["tool"], entry.get("caller"), entry.get("status"), entry.get("outcome"),
                entry.get("params"), kept]
    elif kind == "start":
        line = ["start", entry["op"].get("ref"), entry["op"]["tool"]]
    elif kind == "decision":
        record = entry.get("result") or {}
        line = ["decision", record.get("round"), record.get("outcome"), record.get("default"),
                (record.get("advice") or {}).get("action"),
                [[call["tool"], call["params"], call.get("request_id"), call.get("background", False)]
                 for call in record.get("calls") or []],
                [[call["tool"], call["status"]] for call in record.get("dropped") or []], record.get("errors") or []]
    else:
        line = [kind, entry.get("reason")]
    return DIGEST.sub("<digest>", json.dumps(line, sort_keys=True).replace(root, "<job>"))


class OldWayTests(loop.Loop, unittest.TestCase):
    """Old-way answers (no when, no follow, no references) and the journal they leave."""

    def journal(self, name):
        options, answers, then = SCENARIOS[name]
        later = {"follow": follow, "silent": lambda context: None, "looks": lambda context: LOOKS}[then]
        self.setUp()
        self.drive(rounds(*answers, then=later), **options)
        return [_line(entry, str(self.base)) for entry in read_journal(self.job_dir)]

    def test_an_old_way_answer_leaves_the_journal_it_left_before_but_what_the_plan_intends(self):
        found = {name: self.journal(name) for name in SCENARIOS}
        golden = json.loads(FLEXIBLE_GOLDEN.read_text()) if FLEXIBLE_GOLDEN.is_file() else {"baseline": {}, "intended": {}}
        if RECORDING == "baseline":
            FLEXIBLE_GOLDEN.write_text(json.dumps({**golden, "baseline": found}, indent=1, sort_keys=True) + "\n")
            return
        changes = {name: [[tag, golden["baseline"][name][first:last], lines[start:end]] for tag, first, last, start, end
                          in difflib.SequenceMatcher(None, golden["baseline"][name], lines, autojunk=False).get_opcodes()
                          if tag != "equal"] for name, lines in found.items()}
        if RECORDING == "intended":
            golden["intended"] = {name: change for name, change in changes.items() if change}
            FLEXIBLE_GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
            return
        self.assertEqual(sorted(golden["intended"]), sorted(INTENDED))  # each change the plan intends says why
        for name in SCENARIOS:
            with self.subTest(scenario=name):
                self.assertEqual(changes[name], golden["intended"].get(name, []))
        # What S2's round rules keep: the calls that ran (but the looks) are the same, in the same order; only the
        # rounds that chose them differ. In rounds_of_looks the advice freezes, without the steps S6 leaves out.
        def ran(lines, left_out=()):
            return [(line[2], line[6]) for line in map(json.loads, lines)
                    if line[0] == "op" and line[4] == "ok" and line[2] not in dict(LOOKS) and line[2] not in left_out]
        self.assertEqual(ran(found["refused_look"]), ran(golden["baseline"]["refused_look"], GONE))
        self.assertEqual(ran(found["rounds_of_looks"]), ran(golden["baseline"]["rounds_of_looks"],
                                                           (*freeze.SWITCHED, *GONE)))


class DelegationTests(loop.Loop, unittest.TestCase):
    """A controller that only delegates to the mainline takes the steps of one that never answers."""

    def calls(self, answer, **options):
        self.setUp()
        result = self.drive(answer, **options)
        ops = [entry for entry in self.ops() if entry["status"] not in ("not_triggered", "skipped", "invalid")]
        return result["status"], [(entry["tool"], entry["params"]) for entry in ops], {entry["caller"] for entry in ops}

    def test_a_job_that_only_delegates_takes_the_steps_of_a_job_whose_controller_never_answers(self):
        delegate = {"status": "completed", "usage": {"total_tokens": 10},
                    "result": {"calls": [], "reason": "the mainline", "follow": {"until": "deliver", "max_steps": 20}}}
        # With a repair, the delegation stops at the comparison that regressed and takes no step of the repair
        # it may not decide; asked again, the controller only delegates, its rounds move nothing, and after
        # max_failures of them the advice takes the repair and the rest, as for a controller that never answers.
        for options, require, callers in (({}, ["best_reachable"], {loop.controller.CALLER}),
                                          ({"bodies": [repair.B4, loop.GOOD], "max_attempts": 3}, [None],
                                           {loop.controller.CALLER, loop.ADVICE})):
            with self.subTest(options=sorted(options)):
                silent = self.calls(lambda context: None, policy={"max_failures": 2}, **options)
                delegated = self.calls(lambda context: delegate, **options)
                self.assertEqual(silent[0], delegated[0])
                # The same calls in the same order; a delegated delivery requires best_reachable.
                steps = [(tool, {key: value for key, value in params.items() if not (tool == "deliver" and key == "require")})
                         for tool, params in delegated[1]]
                self.assertEqual(steps, silent[1])
                self.assertEqual([params.get("require") for tool, params in delegated[1] if tool == "deliver"], require)
                self.assertEqual((silent[2], delegated[2]), ({loop.ADVICE}, callers))


if __name__ == "__main__":
    unittest.main()
