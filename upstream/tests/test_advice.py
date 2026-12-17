# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The repair policy as advice: plugin's decisions and progress rebuilt from the job's ledger.

These are the policy's own units. test_next_advice runs whole scenarios: a controller job that
takes the advice's steps and the fixed job of the same scenario decide alike."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nanolize import execution, rewrite_stages
from nanolize.strategies import advice

# Two retained checks of two independent capabilities, so candidates can fail different sets.
PLAN = {"selection": {"kept": ["core", "extra"]}, "manifest": {
    "capabilities": [{"id": "core"}, {"id": "extra"}],
    "checks": [{"name": "a", "capabilities": ["core"], "compare": "exit", "timeout": 30},
               {"name": "b", "capabilities": ["extra"], "compare": "exit", "timeout": 30}]}}
PASSED = {"status": "passed", "exit_code": 0, "duration_seconds": 1}


# Four retained checks, for comparisons that leave some of them out.
WIDE = {"selection": PLAN["selection"], "manifest": {"capabilities": PLAN["manifest"]["capabilities"], "checks": [
    {"name": name, "capabilities": ["core"], "compare": "exit", "timeout": 30} for name in "abcd"]}}


def report(*failing, tokens=10, scope="full", hung=(), deferred=(), names="ab"):
    """A comparison of the checks ``names`` in which those named ``failing`` regressed and those in
    ``hung`` timed out where the original took over half the limit (inconclusive, nothing to repair).
    ``deferred`` are the checks a targeted comparison left out, recorded as it records them."""
    def check(name):
        current = ({"status": "not_run", "exit_code": None, "reason": "deferred_repair_check"} if name in deferred else
                   {"status": "failed", "exit_code": 1} if name in failing else
                   {"status": "timed_out", "exit_code": None} if name in hung else PASSED)
        return {"name": name, "scope": "retained", "status": "passed" if current is PASSED else
                "unverified" if name in deferred else "regressed",
                "baseline": {**PASSED, "duration_seconds": 20} if name in hung else PASSED, "current": current}
    return {"status": "regressed" if failing or hung else "unverified" if deferred else "checks_passed",
            "verification_scope": "targeted" if deferred else scope,
            "budget_status": "met", "actual_size": {"complete": True, "total_tokens": tokens},
            "checks": [check(name) for name in names]}


def attempt(number, mode="behavior_repair", *failing, source="author", decided=None, rejected=None, missing=(),
            comparisons=1, **observed):
    """One step of advice.recorded: a candidate with its evidence (the newest of its ``comparisons``), or
    (``rejected``) refused output."""
    evidence = None if rejected or missing else {
        "report": report(*failing, **observed), "passed": True, "installation": {"status": "not_configured"}}
    return {"attempt": number, "mode": mode, "source": source, "authors": [mode] if source == "author" else [],
            "decided": decided, "rejected": rejected, "candidate": None if rejected else advice.candidate_id(number),
            "evidence": evidence, "missing": list(missing), **({} if rejected else {"comparisons": comparisons})}


def screen(number, ran, *failing, **step):
    """A candidate of the four checks compared on the checks ``ran`` alone, of which ``failing`` regressed."""
    return attempt(number, step.pop("mode", "behavior_repair"), *failing, names="abcd",
                   deferred=set("abcd") - set(ran), **step)


def stalled_rounds(steps):
    """The stalled rounds after each step, and the policy's last decision."""
    config = {"job_dir": "/nonexistent", "max_attempts": None}
    counts = [advice.replay(config, WIDE, steps[:upto])[0].get("stalled_rounds", 0) for upto in range(1, len(steps) + 1)]
    last = advice.replay(config, WIDE, steps)[1][-1]
    return counts, last and (last["next_action"], last["reason"])


class PolicyTests(unittest.TestCase):
    """The policy on written-out attempts. The configuration names no job directory, so a decision
    that read the saved progress or the clock would fail."""

    def replay(self, steps, time_left=True, **config):
        progress, decisions = advice.replay({"job_dir": "/nonexistent", "max_attempts": None, **config}, PLAN, steps,
                                            time_left)
        return progress, [decision and (decision["next_action"], decision["reason"], decision.get("stop_reason"))
                          for decision in decisions]

    def advise(self, steps, time_left=True, **config):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        execution._save(directory / "plan.json", PLAN)
        state = SimpleNamespace(config={"job_dir": str(directory), "max_attempts": None, **config}, history=(),
                                job_dir=directory)
        with patch.object(advice, "recorded", return_value=steps):
            return advice.advise(state, time_left=time_left)

    def test_the_progress_is_rebuilt_by_taking_each_candidate_through_the_policy(self):
        # Failing items: 1 (the first candidate's round counts: it is the best), 2, 1.
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair", "a", "b"),
                 attempt(3, "behavior_repair", "b")]
        progress, decisions = self.replay(steps)
        self.assertEqual(decisions, [("behavior_repair", "retrying_failed_checks", None)] * 3)
        self.assertEqual(progress, {"phase": "behavior_repair", "author_attempts": 3, "optimization_attempts": 0,
                                    "repair_attempts": 2, "verified_attempt": 3, "best": {"attempt": 1}, "best_failures": 1,
                                    "best_screen": None, "stalled_rounds": 2, "check_failures": {"b": 1}})

    def test_a_stop_that_was_acted_on_binds_the_restored_candidate(self):
        # Candidate 2 repairs check a but hangs check b: nothing is left to repair, so repair stops and
        # the best (candidate 1) is restored. No decision is on record; the restore shows the stop was taken.
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair", hung=("b",)),
                 attempt(3, "restore_best", "a", source="restore")]
        progress, decisions = self.replay(steps)
        self.assertEqual(decisions, [("behavior_repair", "retrying_failed_checks", None),
                                     ("restore_best", "inconclusive_checks", "inconclusive_checks"),
                                     (None, "inconclusive_checks", "inconclusive_checks")])  # delivered as it is
        self.assertEqual((progress["stop_reason"], progress["best"], progress["stalled_rounds"]),
                         ("inconclusive_checks", {"attempt": 1}, 1))  # no round is counted after the stop

    def test_a_stop_the_next_step_ignored_does_not_bind_the_advice_that_follows(self):
        # The policy stopped at candidate 2 as above, but an author was called again and fixed everything.
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair", hung=("b",)), attempt(3, "behavior_repair")]
        progress, decisions = self.replay(steps)
        self.assertEqual(decisions[1:], [("restore_best", "inconclusive_checks", "inconclusive_checks"),
                                         (None, "no_executed_failures", None)])
        self.assertEqual((progress.get("stop_reason"), progress["best"], progress["accepted"]),
                         (None, {"attempt": 3}, {"attempt": 3, "tokens": 10}))

    def test_a_recorded_decision_outranks_the_stop_the_policy_computes(self):
        # As recorded after candidate 2: no stop (a controller restored the best and repair goes on), or its own stop.
        def steps(recorded):
            return [attempt(1, "initial", "a"), attempt(2, "behavior_repair", hung=("b",), decided=recorded),
                    attempt(3, "restore_best", "a", source="restore")]
        progress, decisions = self.replay(steps({"stop_reason": None}))
        self.assertEqual(decisions[2], ("behavior_repair", "retrying_failed_checks", None))
        self.assertEqual((progress.get("stop_reason"), progress["stalled_rounds"]), (None, 2))
        progress, decisions = self.replay(steps({"stop_reason": "controller_stopped"}))
        self.assertEqual(decisions[1:], [("restore_best", "controller_stopped", "controller_stopped"),
                                         (None, "controller_stopped", "controller_stopped")])

    def test_no_repair_round_is_counted_after_a_stop(self):
        # A recorded stop that an author call followed all the same: its round moves neither the best nor the count.
        stopped = {"stop_reason": "controller_stopped"}
        steps = [attempt(1, "initial", "a", "b"), attempt(2, "behavior_repair", "a", decided=stopped),
                 attempt(3, "behavior_repair", "a", "b")]
        progress, decisions = self.replay(steps)
        self.assertEqual((progress["best"], progress["best_failures"], progress["stalled_rounds"]),
                         ({"attempt": 2}, 1, 0))
        self.assertEqual(decisions[2], ("restore_best", "controller_stopped", "controller_stopped"))

    def test_only_the_newest_attempt_is_decided_with_the_time_that_is_left(self):
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair", "a", "b")]
        progress, decisions = self.replay(steps, time_left=False)
        self.assertEqual(decisions, [("behavior_repair", "retrying_failed_checks", None),
                                     ("restore_best", "time_exhausted", "time_exhausted")])
        self.assertEqual(self.replay(steps[:1], time_left=False)[1], [(None, "time_exhausted", "time_exhausted")])

    def test_author_calls_spent_since_the_newest_decision_count_in_it(self):
        steps = [attempt(1, "initial", "a")]
        self.assertEqual(self.replay(steps, max_attempts=3)[1], [("behavior_repair", "retrying_failed_checks", None)])
        # Two workspace calls (one of a stopped batch, its mode unknown) take the remaining attempts.
        batches = [{"authors": ["behavior_repair"]}, {"authors": [None]}]
        progress, decisions = self.replay(steps + batches, max_attempts=3)
        self.assertEqual(decisions, [(None, "attempt_limit_reached", "attempt_limit_reached")])
        self.assertEqual((progress["author_attempts"], progress["optimization_attempts"]), (3, 0))

    def test_rejected_output_is_decided_from_the_newest_evidence_and_spends_an_author_call(self):
        steps = [attempt(1, "initial", "a"), attempt(2, "behavior_repair", rejected="integration_rejected")]
        self.assertEqual(self.replay(steps)[1][1], ("behavior_repair", "retrying_failed_checks", None))
        advised = self.advise(steps, max_attempts=2)  # both attempts are spent: the verified candidate is delivered
        self.assertEqual(advised["next"], {"action": "deliver", "reason": "attempt_limit_reached",
                                           "stop_reason": "attempt_limit_reached", "candidate": "candidate-1",
                                           "behavior_accepted": False, "restore": None})
        self.assertEqual([row["candidate"] for row in advised["candidates"]], ["candidate-1"])
        # Before any candidate was verified only the limits decide.
        first = [attempt(1, "initial", rejected="runner_failed_without_output")]
        advised = [self.advise(first, **options)["next"]
                   for options in ({}, {"max_attempts": 1}, {"time_left": False})]
        self.assertEqual([(step["action"], step["reason"], step["candidate"]) for step in advised],
                         [("initial", "retrying_rejected_output", None), ("fail", "attempt_limit_reached", None),
                          ("fail", "time_exhausted", None)])

    def test_the_smallest_accepted_candidate_is_kept_and_an_accepted_optimization_replaces_it(self):
        steps = [attempt(1, "initial", tokens=10), attempt(2, "task_optimization", tokens=12),
                 attempt(3, "restore", tokens=12, source="restore"), attempt(4, "behavior_repair", tokens=8)]
        self.assertEqual([self.replay(steps[:count])[0]["accepted"] for count in (1, 2, 3, 4)],
                         [{"attempt": 1, "tokens": 10}, {"attempt": 2, "tokens": 12}, {"attempt": 2, "tokens": 12},
                          {"attempt": 4, "tokens": 8}])

    def test_no_optimization_is_advised_and_one_that_broke_behavior_gives_way_to_the_accepted_candidate(self):
        # The policy delivers a candidate it accepts, whatever number of optimizations the owner allows. An
        # optimization is a call the job's agent asked for (the attempt of mode task_optimization): one that
        # broke behavior is not repaired, the accepted candidate is restored, and that one is delivered.
        steps = [attempt(1, "initial"), attempt(2, "task_optimization", "a"), attempt(3, "restore", source="restore")]
        for allowed in (1, advice.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, 5):
            advised = [self.advise(steps[:count], max_optimization_attempts=allowed)["next"] for count in (1, 2, 3)]
            self.assertEqual([(step["action"], step["reason"], step["stop_reason"], step["restore"]) for step in advised],
                             [("deliver", "no_executed_failures", None, None),
                              ("restore", "restoring_accepted_candidate", None, "candidate-1"),
                              ("deliver", "no_executed_failures", None, None)], allowed)

    def test_an_optimization_call_may_start_after_a_performance_repair_or_where_the_owner_named_a_number(self):
        default = {"max_optimization_attempts": advice.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS}
        # In a job with the default number that made no performance repair the call could only be for size.
        for progress in (None, {}, {"performance_repair_attempts": 0}, {"optimization_attempts": 1}):
            self.assertEqual(advice.size_only(default, progress), advice.SIZE_ONLY, progress)
        self.assertNotIn("task", advice.SIZE_ONLY)
        self.assertIsNone(advice.size_only(default, {"performance_repair_attempts": 1}))
        for number in (0, 1, 3):
            self.assertIsNone(advice.size_only({"max_optimization_attempts": number}, {}), number)

    def test_a_candidate_without_evidence_is_verified_first_with_the_repairs_screen(self):
        steps = [attempt(1, "initial", "b"), attempt(2, "behavior_repair", missing=["verification", "installation"])]
        self.assertEqual(self.advise(steps)["next"], {
            "action": "verify", "reason": "evidence_missing", "stop_reason": None, "candidate": "candidate-2",
            "missing": ["verification", "installation"], "screen": ["check-2"]})  # by its place in the contract
        self.assertEqual(self.replay(steps)[1][1], None)
        # Only a behavior repair is screened: any other candidate is compared in full.
        steps[1] = attempt(2, "restore_best", source="restore", missing=["checks"])
        self.assertIsNone(self.advise(steps)["next"]["screen"])
        self.assertEqual(self.advise([])["next"], {"action": "initial", "reason": "no_candidate", "stop_reason": None,
                                                    "candidate": None})

    def test_each_candidate_is_listed_with_its_failing_items_and_the_saved_ones_are_named(self):
        steps = [attempt(1, "initial", "a", "b"), attempt(2, "behavior_repair", "a"),
                 attempt(3, "behavior_repair", "a"), attempt(4, "behavior_repair", scope="targeted"),
                 attempt(5, "behavior_repair", rejected="integration_rejected"),
                 attempt(6, "behavior_repair", missing=["checks", "verification", "installation"])]
        advised = self.advise(steps)
        self.assertEqual([(row["candidate"], row["source"], row["failures"], row["scope"], row["accepted"])
                          for row in advised["candidates"]],
                         [("candidate-1", "author", 2, "full", False), ("candidate-2", "author", 1, "full", False),
                          ("candidate-3", "author", 1, "full", False), ("candidate-4", "author", 0, "targeted", False),
                          ("candidate-6", "author", None, None, None)])
        self.assertEqual(self.advise(steps[:3])["stalled_rounds"], 1)
        # A screen that clears leaves checks unrun: it resets the count but is neither the best nor accepted.
        self.assertEqual((advised["best"], advised["accepted"], advised["stalled_rounds"]), ("candidate-2", None, 0))
        signatures = [row["signature"] for row in advised["candidates"]]
        self.assertEqual(signatures[1:], [signatures[2], signatures[1], None, None])  # the same failing set; none
        self.assertNotEqual(signatures[0], signatures[1])

    def test_a_narrower_screen_that_repaired_nothing_is_a_stalled_round(self):
        # All four checks fail in the first, full comparison; each repair is then compared on fewer of
        # them and repairs nothing. Before: a check a screen left out was not counted, so each screen's
        # count (3, 2, 1) was lower than every count so far and set the stalled rounds back to 0.
        steps = [attempt(1, "initial", *"abcd", names="abcd"), screen(2, "abc", *"abc"), screen(3, "ab", *"ab"),
                 screen(4, "a", "a")]
        self.assertEqual(stalled_rounds(steps), ([0, 1, 2, 3], ("restore_best", "repair_stalled")))
        config = {"job_dir": "/nonexistent", "max_attempts": None}
        progress, _ = advice.replay(config, WIDE, steps)
        # The counts themselves are what they were: each screen's own items, and the first candidate the best.
        self.assertEqual((progress["best"], progress["best_failures"], progress["best_screen"]), ({"attempt": 1}, 4, 1))
        with patch.object(advice, "recorded", return_value=steps):
            directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
            execution._save(directory / "plan.json", WIDE)
            advised = advice.advise(SimpleNamespace(config={**config, "job_dir": str(directory)}, history=(),
                                                    job_dir=directory), time_left=True)
        self.assertEqual(([row["failures"] for row in advised["candidates"]], advised["stalled_rounds"]), ([4, 3, 2, 1], 3))
        # A screen that repaired a check it ran is progress, whatever it left out; it is still never the best.
        repaired = advice.replay(config, WIDE, [*steps[:3], screen(4, "ab", "a")])[0]
        self.assertEqual((repaired["stalled_rounds"], repaired["best_screen"], repaired["best"]), (0, 1, {"attempt": 1}))

    def test_after_a_restore_or_a_workspaces_drafts_nothing_observed_before_is_held_against_a_screen(self):
        # Review round 1 (M-4). The controller goes back to an earlier candidate and repairs from it. What
        # the abandoned candidate failed says nothing of the new line, so its screens are counted as they
        # were before the stall measure kept observations. Candidate 2 (b c d fail) is the best; candidate 3
        # is compared on a and b alone and a regressed; candidate 2 is restored (not compared again); its
        # repair is compared on c and d: c is repaired. Before: a was still counted from candidate 3, so the
        # round was stalled, the next one too, and the advice restored candidate 2 where the job had progressed.
        steps = [attempt(1, "initial", *"abcd", names="abcd"), attempt(2, "behavior_repair", *"bcd", names="abcd"),
                 screen(3, "ab", *"ab"), attempt(4, "restore", source="restore", missing=["verification"]),
                 screen(5, "cd", "d"), screen(6, "cd", "d")]
        self.assertEqual(stalled_rounds(steps), ([0, 0, 1, 1, 0, 1], ("behavior_repair", "retrying_failed_checks")))
        # The same when nothing in the new line's first screen was repaired: whether it repaired anything is
        # not known from another candidate's record, so it is counted as it was before. Candidate 3 here
        # repaired a (b c fail on its screen of a b c); candidate 2 is restored and its repair compared on a.
        for source in ("restore", "workspace"):
            with self.subTest(source=source):
                steps = [attempt(1, "initial", *"abcd", names="abcd"), attempt(2, "behavior_repair", *"abc", names="abcd"),
                         screen(3, "abc", *"bc"), attempt(4, source, source=source, missing=["verification"]),
                         screen(5, "a", "a")]
                self.assertEqual(stalled_rounds(steps)[0], [0, 0, 0, 0, 0])  # before: the last one was stalled
        # A candidate whose evidence is incomplete is no round, and what was changed in it is not known
        # either: the screen of the candidate after it is counted as it was before.
        steps = [attempt(1, "initial", *"abcd", names="abcd"), attempt(2, missing=["verification"]), screen(3, "ab", *"ab")]
        self.assertEqual(stalled_rounds(steps)[0], [0, 0, 0])
        # A full comparison of the restored candidate is an observation of the new line: from it on a
        # screen that repaired nothing is a stalled round again.
        steps = [attempt(1, "initial", *"abcd", names="abcd"), attempt(2, "behavior_repair", *"abc", names="abcd"),
                 screen(3, "abc", *"bc"), attempt(4, "restore", *"abc", source="restore", names="abcd"),
                 screen(5, "a", "a")]
        self.assertEqual(stalled_rounds(steps)[0], [0, 0, 0, 1, 2])  # 1 < 2, the lowest screen so far: no repair

    def test_a_candidate_compared_more_than_once_is_not_held_to_the_record_by_its_newest_screen(self):
        # Review round 1 (M-3). The policy reads a candidate's newest comparison alone. A controller that
        # repairs one check a round compares each candidate twice: the check it just repaired (it passes;
        # a screen that cleared is no evidence), then the next failing check alone. Truly 4, 3, 2 and 1
        # checks fail. Before: the repair was seen on a comparison the policy does not read, the newest
        # one showed no check with fewer failing items, so every round was stalled and the advice after
        # the fourth candidate was to restore the first, the worst one. Such a round is now counted as it
        # was before the measure kept observations (0, 1, 2 and another repair, as on main).
        full = attempt(1, "initial", *"abcd", names="abcd")
        twice = [full, screen(2, "b", "b", comparisons=2), screen(3, "c", "c", comparisons=2),
                 screen(4, "d", "d", comparisons=2)]
        self.assertEqual(stalled_rounds(twice), ([0, 0, 1, 2], ("behavior_repair", "retrying_failed_checks")))
        # The same where how often a candidate was compared is not known.
        unknown = [full, *({key: value for key, value in step.items() if key != "comparisons"} for step in twice[1:])]
        self.assertEqual(stalled_rounds(unknown)[0], [0, 0, 1, 2])
        # Compared once, the same screens repaired nothing that the policy knows of: stalled rounds.
        once = [full, screen(2, "b", "b"), screen(3, "c", "c"), screen(4, "d", "d")]
        self.assertEqual(stalled_rounds(once), ([0, 1, 2, 3], ("restore_best", "repair_stalled")))
        # After such a candidate nothing is known of the checks until a full comparison: the next
        # candidate's screen of a check that always passed (d) is counted as it was. Before: no check of
        # it had fewer failing items than the record held, so it was a stalled round.
        steps = [attempt(1, "initial", *"abc", names="abcd"), screen(2, "b", "b", comparisons=2), screen(3, "d")]
        self.assertEqual(stalled_rounds(steps)[0], [0, 0, 0])
        # A full comparison is a whole observation however often the candidate was compared before it
        # (a fixed job's screen that cleared, then every check): the record starts from it.
        steps = [full, attempt(2, "behavior_repair", *"abc", names="abcd", comparisons=2), screen(3, "a", "a")]
        self.assertEqual(stalled_rounds(steps)[0], [0, 0, 1])

    def test_alternating_means_the_last_three_authored_full_comparisons_failed_a_b_a(self):
        def alternating(*failing, then=()):
            steps = [attempt(index + 1, "behavior_repair", *names) for index, names in enumerate(failing)]
            return self.advise(steps + list(then))["alternating"]
        self.assertTrue(alternating("a", "b", "a"))
        self.assertTrue(alternating("ab", "a", "b", "a"))
        self.assertFalse(alternating("a", "b", "b"))  # stuck, not trading
        self.assertFalse(alternating("a", "a", "a"))
        self.assertFalse(alternating("a", "b"))
        self.assertFalse(alternating("a", "", "a"))  # a pass in between is not a second failing set
        self.assertFalse(alternating("", "a", ""))
        # A restored candidate repeats an earlier one's failures, and a screen leaves checks unrun.
        self.assertFalse(alternating("a", "b", then=[attempt(3, "restore_best", "a", source="restore")]))
        self.assertFalse(alternating("a", "b", then=[attempt(3, "behavior_repair", "a", scope="targeted")]))
        self.assertTrue(alternating("a", "b", "a", then=[attempt(4, "restore_best", "b", source="restore")]))


def round_before(progress, count, targeted):
    """The stall rule as it was before it kept observations (main at 4a1f832), to compare with."""
    best, lowest = progress.get("best_failures"), progress.get("best_screen")
    if targeted:
        if all(value is None or count < value for value in (best, lowest)):
            progress.update(best_screen=count, stalled_rounds=0)
            return False
    elif best is None or count < best:
        progress.update(best_failures=count, best_screen=None, stalled_rounds=0)
        return True
    progress["stalled_rounds"] = progress.get("stalled_rounds", 0) + 1
    return False


class RoundProgressTests(unittest.TestCase):
    """execution._round_progress: the stall measure of the repair rounds, on written-out failing items."""

    @staticmethod
    def failures(**items):
        return [{"check": name or None, "capabilities": [], "tests": [], "problem": "exit status 1 (original 0)",
                 "count": count} for name, count in items.items() if count]

    def test_a_screen_that_shows_no_check_with_fewer_failing_items_is_a_stalled_round(self):
        progress = {}
        self.assertTrue(execution._round_progress(progress, self.failures(A=10, B=10, C=10, D=10), None))
        self.assertEqual((progress["best_failures"], progress["stalled_rounds"]), (40, 0))
        # Nothing repaired on a narrower screen: a stalled round. Before: 30 < 40 reset the count.
        self.assertFalse(execution._round_progress(progress, self.failures(A=10, B=10, C=10), {"A", "B", "C"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (1, 30))
        # A repaired some tests: a check the screen ran has fewer items, and its count is the lowest so far.
        self.assertFalse(execution._round_progress(progress, self.failures(A=7), {"A"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (0, 7))
        # Nothing but that one case changes: a screen of B with 8 items is not below the lowest count
        # so far (7), so it is a stalled round as it always was, although B has fewer items than before.
        self.assertFalse(execution._round_progress(progress, self.failures(B=8), {"B"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (1, 7))
        self.assertEqual(progress["check_failures"], {"A": 7, "B": 8, "C": 10, "D": 10})
        # A regression in a check the screen ran is no repair, however few items the screen counts.
        self.assertFalse(execution._round_progress(progress, self.failures(A=6), {"A"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (0, 6))
        self.assertFalse(execution._round_progress(progress, self.failures(C=5, D=11), {"C", "D"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (1, 6))
        # A screen never becomes the best, and a check that passes on a screen is counted no longer.
        self.assertFalse(execution._round_progress(progress, [], {"A", "B", "C"}))
        self.assertEqual((progress["best_failures"], progress["best_screen"], progress["stalled_rounds"],
                          progress["check_failures"]), (40, 0, 0, {"D": 11}))

    def test_without_a_full_round_before_it_a_screen_is_counted_as_it_always_was(self):
        progress = {}
        # No check was observed before the first comparison: a screen is taken at its count.
        self.assertFalse(execution._round_progress(progress, self.failures(A=3), {"A"}))
        self.assertEqual((progress["best_screen"], progress["stalled_rounds"]), (3, 0))
        self.assertNotIn("check_failures", progress)  # a screen alone says nothing of the checks it left out
        self.assertFalse(execution._round_progress(progress, self.failures(B=2), {"B"}))
        self.assertEqual((progress["best_screen"], progress["stalled_rounds"]), (2, 0))
        # A full round is the record of every check; a caller that takes the record out gets the old rule back.
        self.assertTrue(execution._round_progress(progress, self.failures(B=2, **{"": 1}), None))
        self.assertEqual((progress["best_failures"], progress["best_screen"], progress["check_failures"]),
                         (3, None, {"B": 2, "": 1}))
        # A candidate's defect is observed by every comparison: one that is gone is a repair.
        self.assertFalse(execution._round_progress(progress, self.failures(A=1), {"A"}))
        self.assertEqual((progress["stalled_rounds"], progress["check_failures"]), (0, {"B": 2, "A": 1}))
        del progress["check_failures"]
        self.assertFalse(execution._round_progress(progress, self.failures(C=0), {"C"}))
        self.assertEqual((progress["stalled_rounds"], progress["best_screen"]), (0, 0))

    def test_the_measure_differs_from_the_rule_before_only_where_a_screen_repaired_nothing(self):
        # Every sequence of four rounds over three checks with 0 to 2 failing items each, a round being a
        # full comparison or a screen of some of the checks: the best, the lowest screen and the answer are
        # those of the rule before, and the stalled rounds differ only by rounds the rule before counted as
        # progress although no check the screen ran had fewer items than when it was last observed.
        import itertools
        import random
        checks, chosen = "abc", random.Random(15)
        scopes = [None] + [set(names) for size in (1, 2, 3) for names in itertools.combinations(checks, size)]
        turned = 0
        for _ in range(4000):
            now, before, vetoes, previous = {}, {}, 0, 0
            for _ in range(4):
                scope = chosen.choice(scopes)
                items = {name: chosen.randrange(3) for name in (checks if scope is None else sorted(scope))}
                record = now.get("check_failures")
                answers = (execution._round_progress(now, self.failures(**items), scope),
                           round_before(before, sum(items.values()), scope is not None))
                self.assertEqual(answers[0], answers[1])
                self.assertEqual([now.get(key) for key in ("best_failures", "best_screen")],
                                 [before.get(key) for key in ("best_failures", "best_screen")])
                if before["stalled_rounds"] == 0 and now["stalled_rounds"] != 0:
                    vetoes += 1
                    self.assertTrue(scope is not None and record is not None
                                    and all(items[name] >= record.get(name, 0) for name in scope), (scope, items, record))
                    self.assertEqual(now["stalled_rounds"], previous + 1)
                else:
                    self.assertEqual(now["stalled_rounds"] == 0, before["stalled_rounds"] == 0)
                self.assertGreaterEqual(now["stalled_rounds"], before["stalled_rounds"])
                previous = now["stalled_rounds"]
            turned += bool(vetoes)
        self.assertGreater(turned, 100)  # the case occurs in the sample

    def test_the_screen_of_a_comparison_is_the_checks_it_did_not_defer(self):
        self.assertIsNone(execution._screened_checks(report("a")))
        self.assertEqual(execution._screened_checks(report("a", names="abcd", deferred="cd")), {"a", "b"})


class DecisionArgumentTests(unittest.TestCase):
    """execution._repair_decision with a given progress and time: a function of its arguments."""

    def setUp(self):
        self.job = Path(self.enterContext(tempfile.TemporaryDirectory()))
        execution._save(self.job / "baseline-result.json", {"checks": [{"name": "a", "duration_seconds": 1}]})
        self.config = {"job_dir": str(self.job), "max_attempts": 2, "job_timeout": 7200, "runner_timeout": 3600,
                       "created_epoch": time.time()}

    def decide(self, saved=None, **given):
        if saved is not None:
            execution._save(self.job / rewrite_stages.STATE, {**rewrite_stages.initial_state(), **saved})
        return execution._repair_decision(self.config, PLAN, report("a"), True, {"status": "not_configured"}, 1,
                                          **given)

    def test_a_given_progress_and_time_replace_the_saved_progress_and_the_clock(self):
        fresh = {"phase": "behavior_repair", "author_attempts": 1, "optimization_attempts": 0}
        # The saved progress has used both attempts and recorded a stop; the given one has not.
        decision = self.decide({"author_attempts": 2, "stop_reason": "controller_stopped"}, progress=fresh,
                               time_left=True)
        self.assertEqual((decision["next_action"], decision["reason"], decision["stop_reason"]),
                         ("behavior_repair", "retrying_failed_checks", None))
        self.assertEqual(self.decide(progress={**fresh, "author_attempts": 2}, time_left=True)["reason"],
                         "attempt_limit_reached")
        self.assertEqual(self.decide(progress=fresh, time_left=False)["reason"], "time_exhausted")
        # Neither the job directory nor the clock is read, and the given progress is not changed.
        self.config = {"job_dir": "/nonexistent", "max_attempts": 2}
        self.assertEqual(self.decide(progress=fresh, time_left=True)["reason"], "retrying_failed_checks")
        self.assertEqual(fresh, {"phase": "behavior_repair", "author_attempts": 1, "optimization_attempts": 0})

    def test_without_them_the_decision_is_the_one_from_the_saved_progress_and_the_clock(self):
        cases = ({"phase": "initial", "author_attempts": 1}, {"phase": "behavior_repair", "author_attempts": 2},
                 {"phase": "behavior_repair", "author_attempts": 1, "best": {"attempt": 1}, "stalled_rounds": 3},
                 {"phase": "restore_best", "author_attempts": 1, "stop_reason": "repair_stalled"})
        reasons = []
        for saved in cases:
            with self.subTest(saved):
                default = self.decide(saved)
                self.assertEqual(default, self.decide(progress=execution._progress(self.config), time_left=True))
                reasons.append(default["reason"])
        self.assertEqual(reasons, ["retrying_failed_checks", "attempt_limit_reached", "repair_stalled",
                                   "repair_stalled"])
        # The clock still decides when no time is given: this job's budget leaves none for an author call.
        self.config = {**self.config, "job_timeout": 40}
        self.assertEqual(self.decide(cases[0])["reason"], "time_exhausted")
        self.assertEqual(self.decide(progress=execution._progress(self.config))["reason"], "time_exhausted")


if __name__ == "__main__":
    unittest.main()
