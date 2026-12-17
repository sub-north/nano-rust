# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The performance measurement: the statistic, one file's rounds, the slowdown, and whole batches."""
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_worker, leaf_test_validity, performance

SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
ARMS = {name: Path(name) for name in performance.ARMS}
CHECK = {"name": "performance-core-1", "argv": [sys.executable, "-B", "bench_core.py"], "timeout": 60}


class StatisticTests(unittest.TestCase):
    """What the times of one function in the three arms say (pure functions on given samples)."""

    def test_the_noise_is_the_largest_difference_of_the_original_against_itself_and_the_ratio_a_median(self):
        rounds = [(1.0, 1.02, 1.30), (1.0, 0.97, 1.26), (1.0, 1.0, 1.24)]  # ratios 1.3, 1.26, 1.24
        self.assertEqual(performance.statistic(rounds, 20), {
            "ratio": 1.26, "slower_percent": 26.0, "noise_percent": 5.2, "allowed_percent": 20, "widened": False, "rounds": 3,
            "every_round": True})  # the originals are steady and the candidate is slower in each round
        self.assertNotIn("every_round", performance.statistic([(1.0, 1.02, 1.30), (1.0, 0.97, 1.1)], 20))
        self.assertEqual(performance.statistic([(1.0, 1.0, 0.5)], 20)["slower_percent"], -50.0)  # faster is a negative number

    def test_an_arm_whose_own_time_differs_between_rounds_is_noise_too(self):
        # Both runs of the original held up alike in every round, the candidate's in one: between the
        # two originals nothing differs, and by that alone the candidate would read as twice as fast.
        held_up = [(4.8, 4.8, 2.0), (4.8, 4.8, 4.7), (4.8, 4.8, 2.0)]
        found = performance.statistic(held_up, 20)
        self.assertEqual((found["noise_percent"], found["widened"], found["allowed_percent"]), (135.0, True, 169))
        self.assertEqual(performance.within(found), "too_noisy")
        # The other way round it would read as code that got slower; it is as noisy.
        self.assertEqual(performance.statistic([(2.0, 2.0, 4.8), (2.0, 2.0, 2.0), (2.0, 2.0, 4.8)], 20)["noise_percent"], 140.0)
        # An arm that is steady from round to round adds nothing, however far the candidate is from the original.
        self.assertEqual(performance.statistic([(1.0, 1.0, 3.0), (1.0, 1.0, 3.0)], 20)["noise_percent"], 0.0)
        # With the processor time steady, that clock decides.
        decided = performance.decided(held_up, [(2.0, 2.0, 1.95), (2.0, 2.02, 1.95), (2.0, 2.0, 1.95)], 20)
        self.assertEqual((decided["clock"], decided["ratio"], decided["noise_percent"]), ("processor", 0.975, 1.0))

    def test_the_allowed_difference_is_the_owners_tolerance_until_the_noise_exceeds_it(self):
        def allowed(again):
            found = performance.statistic([(1.0, again, 1.0)], 20)
            return found["allowed_percent"], found["widened"]
        self.assertEqual(allowed(1.2), (20, False))    # noise equal to the tolerance: not widened
        self.assertEqual(allowed(0.8), (20, False))    # in either direction
        self.assertEqual(allowed(1.21), (27, True))    # 1.25 x 21, rounded up
        self.assertEqual(allowed(1.4), (50, True))
        self.assertEqual(allowed(1.8), (100, True))

    def test_a_function_is_within_over_or_beyond_what_a_measurement_can_say(self):
        def within(again, candidate):
            return performance.within(performance.statistic([(1.0, again, candidate)], 20))
        self.assertEqual(within(1.0, 1.2), "passed")       # exactly the allowed difference is allowed
        self.assertEqual(within(1.0, 1.21), "over")
        self.assertEqual(within(1.4, 1.45), "passed")      # widened to 50%: 45% slower is within it
        self.assertEqual(within(1.4, 1.6), "over")
        self.assertEqual(within(1.8, 5.0), "over")         # the cap itself still decides
        self.assertEqual(within(1.81, 5.0), "too_noisy")   # beyond it nothing is decided, however slow

    def test_a_function_needs_no_further_round_when_every_round_is_well_within_its_limit(self):
        def settled(rounds):
            return performance.settled(rounds, rounds, 20)
        self.assertTrue(settled([(1.0, 1.0, 1.09), (1.0, 1.0, 0.7), (1.0, 1.01, 1.0)]))
        self.assertFalse(settled([(1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.1)]))  # one round at half the limit
        self.assertFalse(settled([(1.0, 3.0, 1.0)]))  # noise beyond the cap settles nothing
        # On the clock that decides: seconds that jump about settle nothing by themselves, steady processor time does.
        self.assertTrue(performance.settled([(1.0, 1.6, 1.4)], [(1.0, 1.0, 1.05)], 20))
        self.assertFalse(performance.settled([(1.0, 1.6, 1.0)], [(1.0, 1.0, 1.15)], 20))

    def test_the_seconds_that_pass_decide_unless_they_are_noisier_than_the_tolerance_and_than_the_processor_time(self):
        steady, slower = [(1.0, 1.05, 1.0)], [(1.0, 1.0, 1.5)]
        found = performance.decided(steady, slower, 20)
        self.assertEqual((found["clock"], found["ratio"], found["noise_percent"]), ("wall", 1.0, 5.0))  # a steady wall clock decides
        self.assertEqual(found["clocks"], {"wall": {"ratio": 1.0, "noise_percent": 5.0},
                                           "processor": {"ratio": 1.5, "noise_percent": 0.0}})
        # A machine that holds processes up: the seconds differ by several times, the processor time does not.
        busy = [(1.0, 4.0, 0.3), (1.0, 0.2, 2.0), (1.0, 1.1, 5.0)]
        found = performance.decided(busy, [(1.0, 1.02, 1.5), (1.0, 0.99, 1.5), (1.0, 1.0, 1.5)], 20)
        self.assertEqual((found["clock"], found["ratio"], found["noise_percent"], found["allowed_percent"], found["widened"]),
                         ("processor", 1.5, 3.0, 20, False))
        self.assertEqual(performance.within(found), "over")
        # Where the processor time is the noisier one, the seconds stay, with their allowed difference widened.
        found = performance.decided([(1.0, 1.3, 1.0)], [(1.0, 1.9, 1.0)], 20)
        self.assertEqual((found["clock"], found["allowed_percent"], found["widened"]), ("wall", 38, True))

    def test_a_criterion_is_slower_only_when_two_measurements_say_so(self):
        def found(candidate, again=1.0):
            return performance.statistic([(1.0, again, candidate)], 20)
        self.assertEqual(performance.judged(found(1.1))[::2], ("passed", None))
        self.assertEqual(performance.judged(found(1.5))[::2], ("slower", None))
        self.assertEqual(performance.judged(found(1.5, again=3.0))[::2], ("inconclusive", None))
        status, kept, confirmed = performance.judged(found(1.5), found(1.4))
        self.assertEqual((status, kept["ratio"], confirmed), ("slower", 1.4, True))  # the smaller ratio is reported
        status, kept, confirmed = performance.judged(found(1.5), found(1.1))
        self.assertEqual((status, kept["ratio"], confirmed), ("passed", 1.1, False))
        status, _, confirmed = performance.judged(found(1.5), found(1.5, again=3.0))
        self.assertEqual((status, confirmed), ("inconclusive", False))
        # The measurement that cleared it is the one whose numbers are reported: here the second one,
        # whose noise widened its allowance to 44%, not the first one's "30% against 20".
        status, kept, confirmed = performance.judged(found(1.3), performance.statistic([(1.0, 1.35, 1.4)], 20))
        self.assertEqual((status, confirmed, kept["slower_percent"], kept["allowed_percent"], kept["widened"]),
                         ("passed", False, 40.0, 44, True))
        # And where nothing cleared it, the one whose noise decides nothing.
        status, kept, _ = performance.judged(found(1.5), found(1.5, again=3.0))
        self.assertEqual((status, kept["noise_percent"], performance.within(kept)), ("inconclusive", 200.0, "too_noisy"))

    def test_a_candidate_that_is_slower_in_every_round_is_slower_however_much_its_own_time_varies(self):
        # Before: the candidate's own variation counted as noise of the machine, so a regression of
        # varying size widened its own allowance (30%, 62%, 31% slower: allowed 31, median 31, passed).
        steady = [(1.0, 1.0, 1.30), (1.0, 1.0, 1.62), (1.0, 1.0, 1.31)]
        found = performance.statistic(steady, 20)
        self.assertEqual((found["noise_percent"], found["allowed_percent"], found["widened"], performance.within(found)),
                         (0.0, 20, False, "over"))
        self.assertEqual(performance.within(performance.statistic([(1.0, 1.0, 1.5), (1.0, 1.0, 2.9), (1.0, 1.0, 2.0)], 20)), "over")
        # A candidate that waits longer, by a varying amount, on a quiet machine: the seconds decide.
        # Before: its own variation made the seconds count as unsteady and the processor time passed it.
        waiting = performance.decided([(1.0, 1.0, 2.0), (1.0, 1.0, 3.0), (1.0, 1.0, 2.5)], [(1.0, 1.0, 1.0)] * 3, 20)
        self.assertEqual((waiting["clock"], waiting["ratio"], performance.within(waiting)), ("wall", 2.5, "over"))
        self.assertNotIn("every_round", waiting)
        # Not where the originals themselves are unsteady, and not where one round is within the limit.
        self.assertEqual(performance.within(performance.statistic([(1.0, 1.5, 1.6), (1.0, 1.0, 1.6)], 20)), "passed")  # allowed 63
        self.assertTrue(performance.statistic([(1.0, 1.0, 1.5), (1.0, 1.0, 1.1), (1.0, 1.0, 1.5)], 20)["widened"])

    def test_a_tolerance_the_owner_sets_wide_still_decides_and_the_leaf_is_slowed_by_twice_as_much(self):
        # Before: a tolerance above 100% was taken (the range ends at 500) and then every measurement
        # was "too noisy", equal code included, because the cap on a widened allowance was held against
        # the owner's own; and with the leaf always made twice as slow nothing could notice it.
        wide = performance.normalize({"tolerance_percent": 150})
        equal, slowed = performance.statistic([(1.0, 1.0, 1.0)], 150), performance.statistic([(1.0, 1.0, 4.0)], 150)
        self.assertEqual((performance.within(equal), equal["allowed_percent"], equal["widened"]), ("passed", 150, False))
        self.assertEqual(performance.within(slowed), "over")
        self.assertTrue(performance.settled([(1.0, 1.0, 1.2)], [(1.0, 1.0, 1.2)], 150))
        self.assertEqual([performance.slowdown_factor(performance.normalize({"tolerance_percent": percent}))
                          for percent in (1, 20, 50, 60, 100, 150, 500)], [1.0, 1.0, 1.0, 1.2, 2.0, 3.0, 10.0])
        self.assertEqual(performance.slowdown_factor(wide), 3.0)  # four times as long: 300% slower against 150 allowed
        case = {"function": "bench_x", "reason": "slowdown_not_detected", "slowed_percent": 12.0, "allowed_percent": 150}
        self.assertIn("with the functions of this leaf that are made slower taking 4 times as long this workload ran 12% slower",
                      performance.explained(case, wide))
        # Noise still has its cap: an allowance that noise widened beyond it decides nothing.
        self.assertEqual(performance.within(performance.statistic([(1.0, 3.0, 1.0)], 150)), "too_noisy")


class Script:
    """In the place of performance._run: what a run of the file reports in each arm.

    ``times``: function -> arm -> its time (one number, or a list with one for each of that arm's
    runs). ``processor``: the same for the processor time (the seconds, unless given).
    ``calibration``: function -> the case the calibrating run reports for it. ``errors``: (arm,
    function) -> the type it raises there, in every run or from the run numbered ``errors_from``
    on. ``ends``: arm -> (function, what the run ended as): the arm's run ends in that function,
    stopped at its limit (``timed_out``) or with its process (``failed``), and reports neither it
    nor the ones behind it; from the run numbered ``ends_from`` on, up to the one numbered
    ``ends_until`` (not included; None: every later run). ``unloaded``: arm -> the type
    that kept the file from loading there. ``statuses``: arm -> what its run ended as.
    ``reports``: (arm, function) -> the case a measuring run reports for it in the place of its times.

    ``now`` is a clock for the measurement: 0 until ``time_ends_after`` runs were made, then far
    beyond every deadline, however often it is read."""

    def __init__(self, times, statuses=None, calibration=None, errors=None, duration=2.0, processor=None, ends=None,
                 unloaded=None, errors_from=0, ends_from=0, time_ends_after=None, ends_until=None, reports=None):
        self.times, self.statuses, self.calibration = times, statuses or {}, calibration
        self.errors, self.duration, self.runs, self.counts = errors or {}, duration, [], {}
        self.processor = processor or times
        self.ends, self.unloaded, self.errors_from, self.ends_from = ends or {}, unloaded or {}, errors_from, ends_from
        self.time_ends_after, self.ends_until, self.reports = time_ends_after, ends_until, reports or {}

    def now(self):
        return 0.0 if self.time_ends_after is None or len(self.runs) < self.time_ends_after else 1e9

    def __call__(self, tree, check, options, limit, side="original"):
        arm = Path(tree).name
        self.runs.append((arm, options, limit))
        status = self.statuses.get(arm, "passed")
        if options.get("calls") is None:
            return ({"status": status, "duration_seconds": self.duration},
                    {"loaded": True, "complete": True, "error": None, "cases": self.calibration})
        number = self.counts[arm] = self.counts.get(arm, -1) + 1
        if arm in self.unloaded:
            return ({"status": "failed", "duration_seconds": self.duration},
                    {"loaded": False, "complete": False, "error": {"type": self.unloaded[arm], "importing": True}, "cases": {}})
        cases = {}
        for name in options["only"]:
            if arm in self.ends and number >= self.ends_from and self.ends[arm][0] == name \
                    and (self.ends_until is None or number < self.ends_until):
                status = self.ends[arm][1]
                break
            if (arm, name) in self.reports:
                cases[name] = {"name": name, **self.reports[arm, name]}
                continue
            if (arm, name) in self.errors and number >= self.errors_from:
                cases[name] = {"name": name, "error": {"type": self.errors[arm, name], "importing": False}}
                continue
            value, used = (table[name][arm] for table in (self.times, self.processor))
            value, used = (item[min(number, len(item) - 1)] if isinstance(item, list) else item for item in (value, used))
            cases[name] = {"name": name, "calls": options["calls"][name], "seconds": [value] * options["calls"][name],
                           "processor_seconds": [used] * options["calls"][name]}
        return ({"status": status, "duration_seconds": self.duration},
                {"loaded": True, "complete": True, "error": None, "cases": cases})

    def order(self):
        return [arm for arm, options, _ in self.runs if options.get("calls") is not None]

    def asked(self):
        """Which functions each measuring run was told to call."""
        return [options["only"] for _, options, _ in self.runs if options.get("calls") is not None]


def flat(original=1.0, again=1.0, candidate=1.0):
    return {"original": original, "original_again": again, "candidate": candidate}


class FileMeasurementTests(unittest.TestCase):
    """One file's measurement, with the runs' reports given."""

    def measure(self, script, functions=("bench_a",), calls=None, calibrate=False, decisive=("bench_a",), confirm=True,
                seconds=3600, limit=60, settings=SETTINGS, slowed=None):
        calls = {name: 4 for name in functions} if calls is None else calls
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            return performance._time_file(ARMS, CHECK, list(functions), calls, settings, seconds, limit,
                                          calibrate, set(decisive), confirm, slowed=slowed)

    def test_the_arms_run_in_turns_and_another_one_goes_first_in_every_round(self):
        script = Script({"bench_a": flat(candidate=1.15)})  # near its limit: every round is run
        found = self.measure(script)["cases"]["bench_a"]
        self.assertEqual(script.order(), ["original", "original_again", "candidate", "original_again", "candidate", "original",
                                          "candidate", "original", "original_again", "original", "original_again", "candidate",
                                          "original_again", "candidate", "original"])
        first = found["first"]
        self.assertEqual((found["status"], first["rounds"], first["slower_percent"], "second" in found), ("measured", 5, 15.0, False))
        self.assertEqual(first["seconds"], {"original": 1.0, "original_again": 1.0, "candidate": 1.15})
        self.assertEqual(first["samples"]["candidate"], [1.15] * 5)
        # Every run is told how often to call each function and which functions to call.
        self.assertTrue(all(options == {"calls": {"bench_a": 4}, "only": ["bench_a"]} for _, options, _ in script.runs))

    def test_on_a_machine_that_holds_processes_up_the_processor_time_decides_and_the_record_says_so(self):
        held_up = {"original": [1.0, 1.0, 4.0, 1.0, 1.0], "original_again": [1.0, 3.5, 1.0, 1.0, 0.3], "candidate": [1.5, 5.0, 1.5, 0.4, 1.5]}
        script = Script({"bench_a": held_up}, processor={"bench_a": flat(candidate=1.5)})
        first = self.measure(script, confirm=False)["cases"]["bench_a"]["first"]
        self.assertEqual((first["clock"], first["ratio"], first["noise_percent"], first["allowed_percent"], first["widened"]),
                         ("processor", 1.5, 0.0, 20, False))
        self.assertEqual(first["clocks"]["wall"]["noise_percent"], 1150.0)  # the candidate's own seconds: 0.4 to 5.0
        self.assertEqual(performance.within(first), "over")  # by the seconds alone nothing could have been decided
        self.assertEqual(first["samples"]["candidate"], [1.5] * 5)  # each round's time on the clock that decided
        self.assertEqual(first["seconds"], {"original": 1.0, "original_again": 1.0, "candidate": 1.5})  # the seconds that passed
        # A steady wall clock decides, whatever the processor time says: a workload that waits is held to its waiting.
        script = Script({"bench_a": flat(candidate=1.5)}, processor={"bench_a": flat()})
        first = self.measure(script, confirm=False)["cases"]["bench_a"]["first"]
        self.assertEqual((first["clock"], first["ratio"], first["clocks"]["processor"]["ratio"]), ("wall", 1.5, 1.0))
        # Also where the wait differs from round to round: the originals are steady, and it is slower in every one.
        script = Script({"bench_a": {"original": 1.0, "original_again": 1.0, "candidate": [2.0, 3.0, 2.5, 2.2, 2.9]}},
                        processor={"bench_a": flat()})
        first = self.measure(script, confirm=False)["cases"]["bench_a"]["first"]
        self.assertEqual((first["clock"], first["ratio"], first["noise_percent"], first["widened"], performance.within(first)),
                         ("wall", 2.5, 0.0, False, "over"))

    def test_a_file_whose_functions_are_all_well_within_their_limit_is_done_after_three_rounds(self):
        script = Script({"bench_a": flat(candidate=1.05), "bench_b": flat(candidate=0.9)})
        found = self.measure(script, functions=("bench_a", "bench_b"))
        self.assertEqual(len(script.order()), 9)
        self.assertEqual([found["cases"][name]["first"]["rounds"] for name in ("bench_a", "bench_b")], [3, 3])
        # One function near its limit keeps the whole file running: a round runs the file, not a function.
        script = Script({"bench_a": flat(candidate=1.05), "bench_b": flat(candidate=1.12)})
        self.measure(script, functions=("bench_a", "bench_b"))
        self.assertEqual(len(script.order()), 15)

    def test_a_criterion_slower_than_allowed_is_measured_a_second_time_in_the_same_batch(self):
        script = Script({"bench_a": {"original": 1.0, "original_again": 1.0, "candidate": [1.5] * 5 + [1.4] * 5}})
        found = self.measure(script)["cases"]["bench_a"]
        self.assertEqual(len(script.order()), 30)
        self.assertEqual((found["first"]["ratio"], found["second"]["ratio"]), (1.5, 1.4))
        status, kept, confirmed = performance.judged(found["first"], found["second"])
        self.assertEqual((status, confirmed, kept["ratio"], kept["seconds"]["candidate"]), ("slower", True, 1.4, 1.4))  # the smaller ratio
        # A second measurement that is within the limit clears it, and is not cut short at three rounds
        # unless it is well within. Its numbers are the ones reported.
        script = Script({"bench_a": {"original": 1.0, "original_again": 1.0, "candidate": [1.5] * 5 + [1.0] * 5}})
        found = self.measure(script)["cases"]["bench_a"]
        self.assertEqual((len(script.order()), found["second"]["rounds"]), (24, 3))
        status, kept, confirmed = performance.judged(found["first"], found["second"])
        self.assertEqual((status, confirmed, kept["ratio"], kept["seconds"]["candidate"]), ("passed", False, 1.0, 1.0))
        # Only what was slower is measured again: the file's other functions were decided by the first measurement.
        script = Script({"bench_a": flat(candidate=1.5), "bench_b": flat(candidate=1.15)})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual(script.asked(), [["bench_a", "bench_b"]] * 15 + [["bench_a"]] * 15)
        self.assertEqual(("second" in found["bench_a"], "second" in found["bench_b"]), (True, False))
        # What decides nothing is not measured twice: a function that is no criterion, and a trial at freeze.
        for more in ({"decisive": ()}, {"confirm": False}):
            script = Script({"bench_a": flat(candidate=1.5)})
            self.assertNotIn("second", self.measure(script, **more)["cases"]["bench_a"])
            self.assertEqual(len(script.order()), 15)

    def test_a_confirming_measurement_that_cannot_be_made_confirms_nothing(self):
        # The time ends after the first measurement's fifteen runs: the file is measured again where there is time.
        script = Script({"bench_a": flat(candidate=1.5)}, time_ends_after=15)
        self.assertEqual(self.measure(script, seconds=5), {"reason": "budget_exhausted", "run_seconds": 2.0, "cases": {}})
        # The candidate's run is stopped in the function while it is measured again: a stopped benchmark, not a slower one.
        script = Script({"bench_a": flat(candidate=1.5)}, ends={"candidate": ("bench_a", "timed_out")}, ends_from=5)
        self.assertEqual(self.measure(script)["cases"]["bench_a"], {"status": "timed_out", "calls": 4})

    def test_one_run_on_the_original_first_fixes_how_often_each_function_is_called(self):
        calibration = {"bench_a": {"name": "bench_a", "calls": 12, "seconds": [0.01] * 12},
                       "bench_broken": {"name": "bench_broken", "error": {"type": "ValueError", "importing": False}},
                       "bench_slow": {"name": "bench_slow", "too_slow": 7.25}}
        script = Script({"bench_a": flat()}, calibration=calibration)
        found = self.measure(script, functions=("bench_a", "bench_broken", "bench_slow", "bench_absent"), calls={}, calibrate=True)
        arm, options, limit = script.runs[0]
        self.assertEqual((arm, options, limit), ("original", {"calls": None, "sample_seconds": performance.SAMPLE_SECONDS,
                                                               "max_call_seconds": performance.MAX_CALL_SECONDS}, 60))
        self.assertEqual({name: item["status"] for name, item in found["cases"].items()}, {
            "bench_a": "measured", "bench_broken": "fails_on_original", "bench_slow": "too_slow", "bench_absent": "not_reported"})
        self.assertEqual((found["cases"]["bench_a"]["calls"], found["cases"]["bench_broken"]["error_type"],
                          found["cases"]["bench_slow"]["call_seconds"], found["run_seconds"]), (12, "ValueError", 7.25, 2.0))
        # The rounds call only what the calibration kept, as often as it said.
        self.assertEqual(script.runs[1][1], {"calls": {"bench_a": 12}, "only": ["bench_a"]})

    def test_a_file_that_cannot_be_calibrated_has_a_reason_and_no_case(self):
        def calibrated(status="passed", loaded=True, error=None, ends=None):
            script = Script({}, time_ends_after=ends)

            def run(tree, check, options, limit, side="original"):
                script.runs.append((Path(tree).name, options, limit))
                return ({"status": status, "duration_seconds": 1.0},
                        {"loaded": loaded, "complete": False, "error": error, "cases": {}})
            with patch.object(performance, "_run", run), patch.object(performance.time, "monotonic", script.now):
                return performance._time_file(ARMS, CHECK, ["bench_a"], {}, SETTINGS, 60, 60, True, set(), False)
        self.assertEqual(calibrated(loaded=False, error={"type": "ImportError", "importing": True}),
                         {"reason": "fails_on_original", "run_seconds": 1.0, "cases": {}, "error_type": "ImportError"})
        self.assertEqual(calibrated(status="timed_out")["reason"], "too_slow")
        self.assertEqual(calibrated(status="runtime_violation")["reason"], "runtime_audit")
        self.assertEqual(calibrated()["cases"], {"bench_a": {"status": "not_reported"}})
        # A first run that the batch's time ended in was not too slow: the file is measured again where there is time.
        self.assertEqual(calibrated(status="timed_out", ends=1), {"reason": "budget_exhausted", "run_seconds": 1.0, "cases": {}})

    def test_a_function_that_raises_on_the_candidate_is_an_error_with_the_type_it_raised(self):
        script = Script({"bench_a": flat(), "bench_b": flat()}, errors={("candidate", "bench_a"): "RecursionError"})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found["bench_a"], {"status": "error", "calls": 4, "error_type": "RecursionError"})
        self.assertEqual(found["bench_b"]["status"], "measured")  # the other function of the file is measured all the same
        # In whatever round it raises: a round in which it did not is no measurement of it.
        script = Script({"bench_a": flat()}, errors={("candidate", "bench_a"): "KeyError"}, errors_from=1)
        self.assertEqual(self.measure(script)["cases"]["bench_a"], {"status": "error", "calls": 4, "error_type": "KeyError"})
        # One that raises on the original says nothing about the candidate.
        script = Script({"bench_a": flat()}, errors={("original_again", "bench_a"): "ValueError"})
        self.assertEqual(self.measure(script)["cases"]["bench_a"], {"status": "original_failed", "calls": 4})

    def test_a_run_that_ends_in_a_function_says_that_of_it_alone_and_the_others_are_measured_without_it(self):
        both = {"bench_a": flat(), "bench_b": flat()}
        # The candidate's run is stopped in the second function, from its second run on. Before: the
        # first function was "passed, rounds 1" from the one round that happened to be over.
        script = Script(both, ends={"candidate": ("bench_b", "timed_out")}, ends_from=1)
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found["bench_b"], {"status": "timed_out", "calls": 4})
        self.assertEqual((found["bench_a"]["status"], found["bench_a"]["first"]["rounds"]), ("measured", 3))
        self.assertEqual(script.asked()[-1], ["bench_a"])  # measured again, without the function the run ended in
        # A function that decides nothing hangs before a criterion. Before: the criterion behind it was
        # timed_out although it never ran, and the comparison failed on it.
        script = Script(both, ends={"candidate": ("bench_a", "timed_out")})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_b",))["cases"]
        self.assertEqual((found["bench_a"]["status"], found["bench_b"]["status"], found["bench_b"]["first"]["ratio"]),
                         ("timed_out", "measured", 1.0))
        # The candidate's process ends in a function: that one could not run there.
        script = Script(both, ends={"candidate": ("bench_a", "failed")})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_b",))["cases"]
        self.assertEqual((found["bench_a"], found["bench_b"]["status"]),
                         ({"status": "error", "calls": 4, "error_type": "not_reported"}, "measured"))
        # An original's run that ends in a function says nothing about the candidate.
        script = Script(both, ends={"original_again": ("bench_a", "timed_out")})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual((found["bench_a"], found["bench_b"]["status"]), ({"status": "original_failed", "calls": 4}, "measured"))
        # A file that does not load on the candidate: no function of it ran there, and each says why.
        script = Script(both, unloaded={"candidate": "ImportError"})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found, {name: {"status": "error", "calls": 4, "error_type": "ImportError"} for name in both})
        self.assertEqual(len(script.order()), 3)  # one round showed it
        # A run whose imports the audit does not trust measured other code: nothing of it counts.
        script = Script(both, statuses={"candidate": "runtime_violation"})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found, {name: {"status": "runtime_audit", "calls": 4} for name in both})

    def test_one_run_that_is_stopped_is_looked_at_again_before_its_function_is_timed_out(self):
        both = {"bench_a": flat(), "bench_b": flat()}
        # Equal code on a machine that holds processes up: one run of the candidate, the second, is
        # stopped at its limit in a function; every other run takes what the original's take. Before:
        # that function was timed_out, a failed benchmark, with no second look, where a function that
        # comes out slower is believed only after a second measurement.
        script = Script(both, ends={"candidate": ("bench_a", "timed_out")}, ends_from=1, ends_until=2)
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual([(found[name]["status"], found[name]["first"]["ratio"], found[name]["first"]["rounds"])
                          for name in both], [("measured", 1.0, 3)] * 2)
        # The same functions were measured once more, from their first round: nothing is judged from
        # the round that was over when the run was stopped.
        self.assertEqual(script.asked(), [["bench_a", "bench_b"]] * (5 + 9))
        # A run that is stopped in it again: the function hangs there, and the others go on without it.
        script = Script(both, ends={"candidate": ("bench_a", "timed_out")}, ends_from=1)
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual((found["bench_a"], found["bench_b"]["status"]), ({"status": "timed_out", "calls": 4}, "measured"))
        self.assertEqual(script.asked(), [["bench_a", "bench_b"]] * (5 + 3) + [["bench_b"]] * 9)
        # Each function has its own second look: a run stopped in another one does not use it up.
        script = Script(both, ends={"candidate": ("bench_a", "timed_out"), "original": ("bench_b", "timed_out")},
                        ends_from=1, ends_until=2)
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual([found[name]["status"] for name in both], ["measured", "measured"])
        # In the confirming measurement too: the candidate is slower in the first, and one run of the
        # second is stopped. The second is made again and then says what it says.
        slower = {"bench_a": flat(candidate=1.5)}
        script = Script(slower, ends={"candidate": ("bench_a", "timed_out")}, ends_from=6, ends_until=7)
        found = self.measure(script)["cases"]["bench_a"]
        self.assertEqual((found["status"], performance.within(found["first"]), performance.within(found["second"])),
                         ("measured", "over", "over"))
        # An original's run that is stopped once is no reason to say nothing of the function either.
        script = Script(both, ends={"original": ("bench_a", "timed_out")}, ends_from=0, ends_until=1)
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual([found[name]["status"] for name in both], ["measured", "measured"])
        # A process that ends in a function is not a run that was held up: that stays an error at once.
        script = Script(both, ends={"candidate": ("bench_a", "failed")}, ends_from=1, ends_until=2)
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_b",))["cases"]
        self.assertEqual(found["bench_a"], {"status": "error", "calls": 4, "error_type": "not_reported"})

    def test_a_function_whose_runs_report_no_time_was_not_measured(self):
        # A measuring run asks for no "too slow": only a process that writes its own report says it.
        # Before: ValueError (max() of nothing), which ended a comparison without a record.
        both = {"bench_a": flat(), "bench_b": flat()}
        script = Script(both, reports={("candidate", "bench_a"): {"too_slow": 9.0}})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
        self.assertEqual((found["bench_a"], found["bench_b"]["status"]),
                         ({"status": "error", "calls": 4, "error_type": "not_reported"}, "measured"))
        script = Script(both, reports={("original_again", "bench_a"): {"too_slow": 9.0}})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual((found["bench_a"], found["bench_b"]["status"]), ({"status": "original_failed", "calls": 4}, "measured"))

    def test_the_candidate_may_take_three_times_the_originals_run_and_ten_seconds(self):
        script = Script({"bench_a": flat()}, duration=4.0)
        self.measure(script, limit=50)
        self.assertEqual({arm: limit for arm, _, limit in script.runs}, {"original": 50, "original_again": 50, "candidate": 22.0})
        # The original slowed on purpose is no candidate: its run may take the factor's share longer,
        # and never less than an original's own. Before: a leaf of very short functions, whose slowed
        # run took thirty times as long, was stopped at the candidate's limit and its benchmarks were
        # told that they were too slow on the original.
        script = Script({"bench_a": flat()}, duration=4.0)
        self.measure(script, limit=50, slowed=1.0, confirm=False)
        self.assertEqual({arm: limit for arm, _, limit in script.runs}["candidate"], 50)  # 3 x 2 x 4 + 10 is less
        script = Script({"bench_a": flat()}, duration=20.0)
        self.measure(script, limit=50, slowed=3.0, confirm=False)
        self.assertEqual({arm: limit for arm, _, limit in script.runs}["candidate"], 250.0)  # 3 x (1 + 3) x 20 + 10

    def test_a_measurement_the_time_cuts_short_says_nothing(self):
        nothing = {"reason": "budget_exhausted", "run_seconds": None, "cases": {}}
        script = Script({"bench_a": flat()}, time_ends_after=0)
        self.assertEqual(self.measure(script, seconds=5), nothing)
        self.assertEqual(script.runs, [])
        self.assertEqual(self.measure(Script({}, calibration={}, time_ends_after=0), calls={}, calibrate=True, seconds=5), nothing)
        # Time that ends between two rounds: what was measured is not taken for a whole measurement,
        # and the file comes back as one to measure again.
        script = Script({"bench_a": flat(candidate=1.15)}, time_ends_after=6)
        self.assertEqual(self.measure(script, seconds=5), {**nothing, "run_seconds": 2.0})


SLOWED = '''"""The module's docstring."""
from __future__ import annotations


def work(amount):
    """Spends time."""
    CLOCK.spend(amount)


def outer(amount):
    work(amount)
    inner(amount)


def inner(amount):
    work(amount)


def generator():
    yield 1


def items(count, amount):
    """Yields count items, each after spending amount."""
    for index in range(count):
        CLOCK.spend(amount)
        received = yield index
        if received is not None:
            CLOCK.spend(received)
    return "done"


def relayed(count, amount):
    result = yield from items(count, amount)
    yield result


def total(count, amount):
    return sum(items(count, amount))


async def coroutine():
    return 1


class Box:
    def get(self, amount):
        def nested():
            work(amount)
        nested()
        return 2


def documented():
    """Only a docstring."""
'''


class Clock:
    """A clock that tells the time the code under test spent: every look at it takes a thousandth."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.001
        return self.now

    def spend(self, amount):
        self.now += amount


class SlowdownTests(unittest.TestCase):
    """leaf_test_validity._Slowdown: the time spent in a leaf's functions is spent again."""

    def setUp(self):
        self.transformer = leaf_test_validity._Slowdown(1.0)
        self.text = ast.unparse(self.transformer.slow(ast.parse(SLOWED)))
        saved = {name: getattr(sys, name) for name in ("_nanolize_slow_state", "_nanolize_slow_cost") if hasattr(sys, name)}

        def restore():
            for name in ("_nanolize_slow_state", "_nanolize_slow_cost"):
                if name in saved:
                    setattr(sys, name, saved[name])
                elif hasattr(sys, name):
                    delattr(sys, name)
        self.addCleanup(restore)
        for name in saved:
            delattr(sys, name)
        self.clock = Clock()
        self.module = types.ModuleType("slowed")
        self.module.CLOCK = self.clock
        exec(compile(self.text, "slowed", "exec"), self.module.__dict__)
        # The clock of the test in the helper's place, and nothing taken off for the marking itself.
        self.module._nanolize_clock = self.clock
        sys._nanolize_slow_cost = 0.0

    def spent(self, call):
        started = self.clock.now
        call()
        return self.clock.now - started

    def test_the_time_spent_in_a_function_of_the_leaf_is_spent_again(self):
        self.assertAlmostEqual(self.spent(lambda: self.module.work(10)), 20, delta=0.05)
        self.assertEqual(self.module.work(1), None)
        self.assertEqual(self.module.Box().get(5), 2)  # what a function returns is what it returned

    def test_functions_of_the_leaf_that_call_each_other_are_slowed_once(self):
        self.assertAlmostEqual(self.spent(lambda: self.module.outer(10)), 40, delta=0.05)  # 20 inside, spent again: not 60
        self.assertAlmostEqual(self.spent(lambda: self.module.Box().get(10)), 20, delta=0.05)  # a function defined in a method

    def test_a_function_that_raises_is_slowed_like_one_that_returns_and_leaves_no_mark(self):
        def failing(amount):
            self.clock.spend(amount)
            raise ValueError("no")
        self.module.CLOCK = types.SimpleNamespace(spend=failing)
        with self.assertRaises(ValueError):
            started = self.clock.now
            self.module.work(10)
        self.assertAlmostEqual(self.clock.now - started, 20, delta=0.05)
        self.module.CLOCK = self.clock
        self.assertAlmostEqual(self.spent(lambda: self.module.work(10)), 20, delta=0.05)  # the next call is an outermost one again

    def test_another_thread_has_its_own_outermost_function(self):
        seen = []
        real = self.module._nanolize_slow_exit
        self.module._nanolize_slow_exit = lambda started: (seen.append(threading.get_ident()), real(started))[1]

        def in_a_thread(amount):
            if threading.current_thread() is threading.main_thread():  # the thread's own call starts no further one
                thread = threading.Thread(target=self.module.work, args=(1,))
                thread.start()
                thread.join()
        self.module.CLOCK = types.SimpleNamespace(spend=in_a_thread)
        self.module.work(1)
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(set(seen)), 2)  # the thread's own call was an outermost one, and so was this thread's

    @unittest.skipUnless(hasattr(os, "register_at_fork"), "needs fork")
    def test_a_process_forked_inside_a_function_of_the_leaf_starts_without_the_mark(self):
        # Before: the child started with a copy of the mark and took every function of the leaf for one
        # called below another, so a leaf that hands its work to forked workers was not slowed at all.
        read, write = os.pipe()

        def fork_and_tell(amount):
            child = os.fork()
            if child == 0:
                os.write(write, b"marked" if sys._nanolize_slow_state.active else b"clear")
                os._exit(0)
            os.waitpid(child, 0)
        self.module.CLOCK = types.SimpleNamespace(spend=fork_and_tell)
        self.module.work(1)  # the fork happens inside a function of the leaf: this process is marked there
        os.close(write)
        self.assertEqual(os.read(read, 10), b"clear")
        os.close(read)
        self.assertFalse(sys._nanolize_slow_state.active)

    def test_what_marking_costs_counts_as_slowdown_already_paid_and_no_call_owes_for_another(self):
        sys._nanolize_slow_cost = 0.5
        # A call of 10 that cost 0.5 to mark spends 9.5 again: the marking is part of what it pays.
        self.assertAlmostEqual(self.spent(lambda: self.module.work(10)), 10 + 9.5, delta=0.05)
        # A thousand calls that each take 0.1 and cost 0.5 to mark spend nothing again ...
        self.assertAlmostEqual(self.spent(lambda: [self.module.work(0.1) for _ in range(1000)]), 1000 * 0.1, delta=5)
        # ... and what they paid too much is not taken off the next call. Before, it was carried: a
        # benchmark of very many short calls left a debt, and the functions measured after it in the
        # same process were not slowed at all.
        self.assertAlmostEqual(self.spent(lambda: self.module.work(1000)), 1000 + 1000 - 0.5, delta=0.1)
        self.assertFalse(hasattr(sys._nanolize_slow_state, "balance"))

    def test_a_generator_is_slowed_for_its_own_time_and_not_for_its_consumers(self):
        def consume():
            for _ in self.module.items(3, 1):
                self.clock.spend(10)  # what the consumer does between two items
        # Three items of 1 each, spent again; three times 10 of the consumer, spent once.
        self.assertAlmostEqual(self.spent(consume), 3 * 2 + 30, delta=0.2)
        self.assertFalse(sys._nanolize_slow_state.active)
        # What is sent in arrives, and what the generator returns is returned.
        generator = self.module.items(2, 1)
        self.assertEqual((next(generator), generator.send(5)), (0, 1))
        with self.assertRaises(StopIteration) as stopped:
            next(generator)
        self.assertEqual(stopped.exception.value, "done")
        self.assertEqual(list(self.module.relayed(2, 1)), [0, 1, "done"])  # a generator it delegates to times itself
        self.assertAlmostEqual(self.spent(lambda: list(self.module.relayed(2, 1))), 2 * 2, delta=0.2)
        # Consumed by a function of the leaf, it is slowed with that function, once.
        self.assertEqual(self.module.total(3, 1), 3)
        self.assertAlmostEqual(self.spent(lambda: self.module.total(3, 1)), 3 * 2, delta=0.2)
        # One that is given up before its end leaves no mark: the next call is an outermost one.
        generator = self.module.items(5, 1)
        next(generator)
        generator.close()
        self.assertFalse(sys._nanolize_slow_state.active)
        self.assertAlmostEqual(self.spent(lambda: self.module.work(10)), 20, delta=0.05)

    def test_async_functions_are_left_alone_and_docstrings_stay_first(self):
        tree = ast.parse(self.text)
        functions = {node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        original = {node.name: node for node in ast.walk(ast.parse(SLOWED))
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.assertEqual(ast.unparse(functions["coroutine"]), ast.unparse(original["coroutine"]))
        self.assertEqual(self.transformer.bodies, 10)  # work, outer, inner, generator, items, relayed, total, get, nested, documented
        self.assertEqual(ast.get_docstring(tree), "The module's docstring.")
        self.assertEqual((type(tree.body[1]).__name__, tree.body[1].module), ("ImportFrom", "__future__"))
        self.assertEqual(ast.get_docstring(functions["work"]), "Spends time.")
        self.assertEqual(self.module.documented(), None)  # a function that is only its docstring still runs
        self.assertEqual(list(self.module.generator()), [1])

    def test_a_leaf_of_async_functions_alone_has_nothing_that_can_be_slowed(self):
        transformer = leaf_test_validity._Slowdown()
        source = "import os\nTABLE = [number * 2 for number in range(3)]\n\n\nasync def fetch():\n    return 1\n"
        self.assertEqual(ast.unparse(transformer.slow(ast.parse(source))), ast.unparse(ast.parse(source)))
        self.assertEqual(transformer.bodies, 0)

    def test_a_slowed_function_uses_about_twice_the_processor_time_and_waiting_is_not_slowed(self):
        source = ("import time\n\n\ndef work():\n    total = 0\n    for number in range(300000):\n        total += number\n"
                  "    return total\n\n\ndef wait():\n    time.sleep(0.05)\n")
        plain, slowed = types.ModuleType("really_plain"), types.ModuleType("really_slowed")
        exec(compile(source, "really_plain", "exec"), plain.__dict__)
        exec(compile(ast.unparse(leaf_test_validity._Slowdown(1.0).slow(ast.parse(source))), "really_slowed", "exec"),
             slowed.__dict__)

        def used(function):
            best = None
            for _ in range(3):
                started = time.thread_time()
                function()
                spent = time.thread_time() - started
                best = spent if best is None or spent < best else best
            return best
        # On the real clock only what holds on any machine, however busy: the slowed function uses
        # clearly more processor time than the plain one (about twice; the exact factor is pinned on
        # a clock of the test's own, above).
        self.assertGreater(used(slowed.work) / used(plain.work), 1.3)
        # A call that only waits used no processor time: nothing is used again, however long it
        # waited (read in processor time, which does not count how long the machine made it wait).
        self.assertLess(used(slowed.wait), 0.03)


FSTRINGS = '''
def shown(row, width, items):
    plain = f"only text {{braces}}"
    named = f"{row['name']}: {row['count']}"
    formatted = f"{row['name']!r:>{width}}|{row['count']:05d}|{len(items)=}|{row['name']!s:{'^'}{width}}"
    nested = f"{', '.join(f'<{item}>' for item in items)}"
    return plain, named, formatted, nested
'''


# A string with a tab in a replacement field, as a source for 3.11 has it (the character itself), and
# an f-string beside it whose field holds no escape.
ESCAPED = "\ndef joined(items):\n    return f\"{'\t'.join(items)}|{len(items)}\", f\"{', '.join(items)}\"\n"


class WrittenTests(unittest.TestCase):
    """The text of a rewritten module is read by the project's interpreter, which may be an older
    one than the verifier's (leaf_test_validity.written)."""

    def outcome(self, text):
        names = {}
        exec(compile(text, "written", "exec"), names)
        return names["shown"]({"name": "abc", "count": 7}, 9, [1, "two"])

    def test_an_fstring_that_would_reuse_its_quote_is_written_as_the_same_format_call(self):
        # As an interpreter from 3.12 on writes them: every f-string with a value in it counts as one
        # that an older interpreter cannot read.
        with patch.object(leaf_test_validity, "_reuses_quote", return_value=True):
            text = leaf_test_validity.written(ast.parse(FSTRINGS))
        self.assertFalse(any(isinstance(node, ast.JoinedStr) for node in ast.walk(ast.parse(text))), text)
        self.assertIn("'{}: {}'.format(row['name'], row['count'])", text)
        self.assertIn("'{!r:>{}}|{:05d}|len(items)={!r}|{!s:{}{}}'.format(row['name'], width, row['count'], len(items), "
                      "row['name'], '^', width)", text)
        self.assertEqual(self.outcome(text), self.outcome(FSTRINGS))
        self.assertEqual(self.outcome(FSTRINGS), ("only text {braces}", "abc: 7", "    'abc'|00007|len(items)=2|   abc   ",
                                                  "<1>, <two>"))

    def test_only_what_an_older_interpreter_cannot_read_is_rewritten(self):
        for text, reuses in (("f'{a}'", False), ("f'{row[\"name\"]}'", False), ("f\"{row['name']}\"", False),
                             ("f'{row['name']}'", True), ('f"{d["k"]} and {x}"', True),
                             ("f'it\\'s {a}'", False),             # an escaped quote in the text is no quote of a field
                             ("f'''{d['k']}'''", False),           # three quotes outside, one inside: read by every interpreter
                             ("f'''{f'''x'''}'''", True)):
            self.assertEqual(leaf_test_validity._reuses_quote(text), reuses, text)
        # On this interpreter: what its own unparser writes readably stays an f-string, and the text
        # says what the source says.
        text = leaf_test_validity.written(ast.parse(FSTRINGS))
        self.assertEqual(self.outcome(text), self.outcome(FSTRINGS))
        if sys.version_info < (3, 12):
            self.assertEqual(text, ast.unparse(ast.parse(FSTRINGS)) + "\n")  # nothing to rewrite: its unparser never writes one so
        # A format specification that a template cannot say is left as it is.
        odd = ast.parse("f'{a:{b!r}}'")
        with patch.object(leaf_test_validity, "_reuses_quote", return_value=True):
            self.assertTrue(any(isinstance(node, ast.JoinedStr) for node in ast.walk(ast.parse(leaf_test_validity.written(odd)))))

    def test_an_fstring_whose_field_would_be_written_with_a_backslash_is_written_as_the_same_format_call(self):
        # An unparser from 3.12 on writes a string in a field with its escapes; one from 3.13 on does so
        # without reusing the quote, so the rule for the quote did not catch it. Before, under such a
        # verifier: f"{'\t'.join(items)}", which 3.11 refuses ("f-string expression part cannot
        # include a backslash"), and the slowed or knocked-out file did not load.
        tree = ast.parse(ESCAPED)
        self.assertEqual([leaf_test_validity._escape_in_field(node) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)],
                         [True, False])
        with patch.object(leaf_test_validity, "_writes_escapes", return_value=True):
            text = leaf_test_validity.written(ast.parse(ESCAPED))
        strings = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.JoinedStr)]
        self.assertFalse(any(leaf_test_validity._escape_in_field(node) for node in strings), text)
        self.assertIn("'{}|{}'.format('\\t'.join(items), len(items))", text)
        names, plain = {}, {}
        exec(compile(text, "written", "exec"), names)
        exec(compile(ESCAPED, "source", "exec"), plain)
        self.assertEqual(names["joined"](["a", "b"]), plain["joined"](["a", "b"]))
        self.assertEqual(plain["joined"](["a", "b"]), ("a\tb|2", "a, b"))
        # An interpreter that writes the character itself changes nothing.
        with patch.object(leaf_test_validity, "_writes_escapes", return_value=False), \
                patch.object(leaf_test_validity, "_reuses_quote", return_value=False):
            self.assertEqual(leaf_test_validity.written(ast.parse(ESCAPED)), ast.unparse(ast.parse(ESCAPED)) + "\n")

    @unittest.skipUnless(sys.version_info < (3, 12) and any(map(shutil.which, ("python3.12", "python3.13", "python3.14"))),
                         "needs this interpreter older than 3.12 and one from 3.12 on beside it")
    def test_what_a_newer_verifier_writes_is_read_by_an_older_interpreter(self):
        source = Path(leaf_test_validity.__file__).resolve().parents[1]
        script = ("import ast, sys; sys.path.insert(0, sys.argv[1]); from nanolize import leaf_test_validity as v; "
                  "slow = v._Slowdown(1.0); sys.stdout.write(v.written(slow.slow(ast.parse(sys.argv[2]))))")
        for newer in filter(None, map(shutil.which, ("python3.12", "python3.13", "python3.14"))):
            with self.subTest(verifier=newer):
                done = subprocess.run([newer, "-B", "-c", script, str(source), FSTRINGS + ESCAPED],
                                      capture_output=True, text=True, timeout=120)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("_nanolize_slow_exit", done.stdout)  # the slowed text, as that verifier wrote it
                compile(done.stdout, "written by " + newer, "exec")  # and this interpreter reads it
                self.assertEqual(self.outcome(done.stdout), self.outcome(FSTRINGS))
                names = {}
                exec(compile(done.stdout, "written by " + newer, "exec"), names)
                self.assertEqual(names["joined"](["a", "b"]), ("a\tb|2", "a, b"))

    @unittest.skipUnless(sys.version_info < (3, 12) and shutil.which("python3.12"), "needs this interpreter older than 3.12 and a 3.12 beside it")
    def test_what_a_verifier_on_3_12_writes_is_read_by_an_older_interpreter(self):
        # Before: 3.12 wrote f'{row['name']}', the slowed (or knocked out) file did not compile on 3.11,
        # and every benchmark of the leaf failed "when the leaf's functions were made slower".
        source = Path(leaf_test_validity.__file__).resolve().parents[1]
        script = ("import ast, sys; sys.path.insert(0, sys.argv[1]); from nanolize import leaf_test_validity as v; "
                  "slow = v._Slowdown(1.0); sys.stdout.write(v.written(slow.slow(ast.parse(sys.argv[2]))))")
        done = subprocess.run([shutil.which("python3.12"), "-B", "-c", script, str(source), FSTRINGS],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("_nanolize_slow_exit", done.stdout)  # the slowed text, as that verifier wrote it
        compile(done.stdout, "written by 3.12", "exec")    # and this interpreter reads it
        self.assertEqual(self.outcome(done.stdout), self.outcome(FSTRINGS))


# The project the measurements below run on keeps its own time. A verdict must not depend on how busy
# the machine is that runs these tests, so the three clocks a measurement reads in the benchmark's
# process (the seconds that pass, the processor time of the process and of the thread) are one
# counter there, which a workload moves by saying how long it took. Everything else is real: the
# exports, the processes, the runner, its report, the slowdown, the statistic. Every look at the
# counter moves it a little, so that the slowdown, which works until time has passed, ends.
STEADY = '''"""A clock for this project's benchmarks: time passes only when a workload says so."""
import time

NOW = [0.0]


def _read():
    NOW[0] += 0.0000001
    return NOW[0]


def install():
    time.perf_counter = time.process_time = time.thread_time = _read


def spend(seconds):
    NOW[0] += seconds
'''
CORE = '''from pkg import steady


def work(seconds=0.02):
    """Takes the time it is told."""
    steady.spend(seconds)


def broken():
    raise ValueError("no")


def each(items, callback):
    for item in items:
        callback(item)
'''
OTHER = "from pkg import steady\n\n\ndef wait():\n    steady.spend(0.02)\n"
BENCH = '''from pkg import steady

steady.install()  # before the project is imported: what is loaded from here on reads this clock

from pkg import core, other  # noqa: E402


def bench_inside():
    """A call of 0.02 seconds in the leaf."""
    core.work()


def bench_outside():
    """A call of 0.02 seconds in another module, and nothing of this leaf."""
    other.wait()


def bench_raises():
    """Raises on the original."""
    core.broken()
'''
COUNT = '''from pkg import core


def test_one_call_for_each_item():
    """Calls of the callback for five items."""
    calls = []
    core.each(range(5), calls.append)
    assert len(calls) <= 5
'''
OTHER_BENCH = '''from pkg import steady

steady.install()

from pkg import other  # noqa: E402


def bench_other():
    """A call of 0.02 seconds in the other leaf."""
    other.wait()
'''
BENCH_PATH = "tests/nanolize_contracts/core/bench_core.py"
OTHER_BENCH_PATH = "tests/nanolize_contracts/other/bench_other.py"
COUNT_PATH = "tests/nanolize_contracts/core/count_core.py"
PLAN = {"selection": {"kept": ["core", "other"]},
        "capabilities": [{"id": "core", "files": ["pkg/core.py"], "parent": None},
                         {"id": "other", "files": ["pkg/other.py"], "parent": None}]}
TEMPLATE = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}", "-p", "no:cacheprovider"],
            "env": {"PYTHONPATH": "."}, "timeout": 60}
QUICK = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
FUNCTIONS = [{"name": "bench_inside", "measures": "A call of 0.02 seconds in the leaf."},
             {"name": "bench_outside", "measures": "A call of 0.02 seconds in another module, and nothing of this leaf."},
             {"name": "bench_raises", "measures": "Raises on the original."}]


def git(root, *arguments):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments], cwd=root,
                          check=True, capture_output=True, text=True)
    return done.stdout.strip()


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


class Repository(unittest.TestCase):
    """A small project with one leaf, a benchmark file and a count file, committed. Its workloads
    take the time they say (STEADY), so what is measured on it is the same on every machine."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.base = Path(cls.temporary.name)
        cls.root = cls.base / "tree"
        cls.root.mkdir()
        git(cls.root, "init", "-q", ".")
        write(cls.root, {"pkg/__init__.py": "", "pkg/steady.py": STEADY, "pkg/core.py": CORE, "pkg/other.py": OTHER,
                         BENCH_PATH: BENCH, COUNT_PATH: COUNT, OTHER_BENCH_PATH: OTHER_BENCH})
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.head = git(cls.root, "rev-parse", "HEAD")
        cls.check = performance.benchmark_check(TEMPLATE, [sys.executable, "-B"], "performance-core-1", "core", BENCH_PATH)
        cls.other_check = performance.benchmark_check(TEMPLATE, [sys.executable, "-B"], "performance-other-1", "other",
                                                      OTHER_BENCH_PATH)
        cls.count = {**TEMPLATE, "name": "performance-core-2",
                     "argv": [item.replace("{test_file}", COUNT_PATH) for item in TEMPLATE["argv"]],
                     "role": "contract", "capabilities": ["core"], "test_nodes": [COUNT_PATH]}

    @classmethod
    def commit(cls, branch, files):
        """A commit on ``branch`` that changes ``files`` of the original; the checkout is left at the original."""
        git(cls.root, "checkout", "-q", "-b", branch, cls.head)
        write(cls.root, files)
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", branch)
        commit = git(cls.root, "rev-parse", "HEAD")
        git(cls.root, "checkout", "-q", cls.head)
        return commit


class TrialAndComparisonTests(Repository):
    """The freeze side and the evidence side on a real repository, where the checks run here."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.files = [{"path": BENCH_PATH, "capability": "core", "check": cls.check, "functions": FUNCTIONS}]
        cls.trial = performance.trial(cls.root, PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 600)
        counted = {"path": COUNT_PATH, "kind": "count", "capability": "core", "check": cls.count,
                   "cases": [{"function": "test_one_call_for_each_item", "measures": "Calls of the callback for five items."}]}
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"],
                                                  [{**cls.trial["files"][0], "kind": "time"}, counted],
                                                  {"other": "designer_declined"}, cls.trial["seconds"])
        cls.config = {"performance": dict(QUICK)}

    def compare(self, commit, contract=None, seconds=600):
        return performance.compare(self.config, {}, contract or self.contract, original={"root": self.root, "commit": self.head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + seconds)

    def test_a_second_start_of_a_measurement_run_is_recorded_on_the_side_whose_tree_it_ran_in(self):
        # In a job of a local pair a run that ends as a stopping signal ends one is started once more, and the job
        # keeps which side it was. Before, every such run of a benchmark file was kept as the original's, also one
        # in the candidate's tree: a candidate that stops its own measurement was counted as the original.
        from nanolize import verification
        with tempfile.TemporaryDirectory(prefix="nanolize-side-") as directory:
            config = {**self.config, "job_dir": directory, "pair": {"role": "main", "place": "here"}}
            real, calls = verification._run_check_once, []

            def stopped_first(root, check, *more, **named):
                # Every run's first start reads as stopped (it is not made), its second start is the real run.
                calls.append(check["name"])
                if len(calls) % 2:
                    return {"name": check["name"], "status": "failed", "exit_code": 143, "duration_seconds": 0.0,
                            "stdout": "", "stderr": ""}
                return real(root, check, *more, **named)
            only_time = {**self.contract, "files": [item for item in self.contract["files"] if item["kind"] == "time"]}
            with check_executor.active(config), patch.object(verification, "_run_check_once", stopped_first):
                record = performance.compare(config, {}, only_time, original={"root": self.root, "commit": self.head},
                                             candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 600)
            rows = check_executor.reruns(config)
        self.assertEqual(record["status"], "passed")
        self.assertEqual(({row["gate"] for row in rows}, {row["second"] for row in rows}), ({"performance"}, {"passed"}))
        sides = [row["side"] for row in rows]
        # Of the three arms of each round two are the original's tree and one the candidate's.
        self.assertEqual((len(sides) % 3, sides.count("candidate") * 3, sides.count("original") * 3),
                         (0, len(sides), 2 * len(sides)))
        self.assertGreater(sides.count("candidate"), 0)

    def test_a_workload_inside_the_leaf_is_a_criterion_and_one_outside_is_not(self):
        measured, = self.trial["files"]
        cases = {case["function"]: case for case in measured["cases"]}
        self.assertEqual((measured["reason"], self.trial["place"]["kind"]), (None, "local"))
        inside, outside, raises = (cases[name] for name in ("bench_inside", "bench_outside", "bench_raises"))
        # The project's workloads take the time they say, so every number is the same on every machine:
        # ten calls of 0.02 s make the 0.2 s of a sample; with the leaf slowed the call inside it takes
        # twice as long and the one outside it as long as before.
        measured_numbers = {"calls": 10, "original_seconds": 0.0200001, "noise_percent": 0.0, "allowed_percent": 20,
                            "widened": False, "clock": "wall"}
        self.assertEqual(inside, {"function": "bench_inside", "measures": "A call of 0.02 seconds in the leaf.",
                                  "criterion": True, **measured_numbers, "slowed_percent": 100.0})
        self.assertEqual(outside, {"function": "bench_outside",
                                   "measures": "A call of 0.02 seconds in another module, and nothing of this leaf.",
                                   "criterion": False, "reason": "slowdown_not_detected", **measured_numbers,
                                   "slowed_percent": 0.0})
        self.assertEqual(raises, {"function": "bench_raises", "measures": "Raises on the original.", "criterion": False,
                                  "reason": "fails_on_original", "error_type": "ValueError"})
        self.assertEqual(measured["check"], self.check)
        # One line for the designer about each function that is no criterion.
        self.assertEqual(performance.explained(outside, QUICK),
                         "bench_outside: slowdown_not_detected: with the functions of this leaf that are made slower taking "
                         "twice as long this workload ran 0% slower; a candidate may be 20% slower. Time a workload that "
                         "spends its time in this leaf, in what is made slower of it: each function written with def and "
                         "not with async def in the Python files that are this leaf's alone, a method and a generator too, "
                         "and, in a job with an external contract, each such function the contract gives this leaf in a "
                         "file it shares; the body of an async function is not made slower itself, nor is a lambda, nor "
                         "what a module runs while it is imported or a class body runs, and what they call of those "
                         "functions is.")
        self.assertEqual(performance.explained(raises, QUICK),
                         "bench_raises: fails_on_original: the function raised ValueError on the original.")
        # The trees that were measured are gone, and the checkout is as it was.
        self.assertEqual(git(self.root, "status", "--porcelain"), "")

    def test_the_contract_numbers_the_cases_and_counts_what_each_leaf_has(self):
        contract = self.contract
        self.assertEqual([(case["id"], case["function"], case["criterion"]) for item in contract["files"] for case in item["cases"]],
                         [("perf-1", "bench_inside", True), ("perf-2", "bench_outside", False), ("perf-3", "bench_raises", False),
                          ("perf-4", "test_one_call_for_each_item", True)])
        self.assertEqual(contract["settings"], {**QUICK, "slowdown_factor": 1.0})
        self.assertEqual(contract["original_git_head"], self.head)
        self.assertEqual(contract["leaves"], {"core": {"criteria": 2}, "other": {"criteria": 0, "reason": "designer_declined"}})
        self.assertEqual(contract["summary"], {"benchmarks": 4, "criteria": 2, "widened": 0, "leaves": 2,
                                               "leaves_without_criteria": 1,
                                               "not_criteria": {"fails_on_original": 1, "slowdown_not_detected": 1}})
        self.assertEqual([item["kind"] for item in contract["files"]], ["time", "count"])
        self.assertNotIn("role", contract["files"][1]["check"])  # a file's check is one the verifier takes: no manifest words
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(performance.contract(directory))  # a job without one
            performance.write_contract(directory, contract)
            self.assertEqual(performance.contract(directory), contract)
            self.assertEqual(sorted(os.listdir(directory)), [performance.CONTRACT])
            (Path(directory) / performance.CONTRACT).write_text(json.dumps({"schema_version": 1, "files": "none"}))
            with self.assertRaisesRegex(ValueError, "performance contract cannot be read"):
                performance.contract(directory)

    def test_the_original_against_itself_passes(self):
        record = self.compare(self.head)
        self.assertEqual((record["status"], record["operation"], record["place"]["kind"]), ("passed", "performance_comparison", "local"))
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual([by_id[name]["status"] for name in ("perf-1", "perf-2", "perf-3", "perf-4")],
                         ["passed", "measured", "not_measured", "passed"])
        steady = {"original": 0.0200001, "original_again": 0.0200001, "candidate": 0.0200001}
        self.assertEqual(by_id["perf-1"], {
            "id": "perf-1", "kind": "time", "capability": "core", "criterion": True, "status": "passed",
            "file": BENCH_PATH, "function": "bench_inside", "measures": "A call of 0.02 seconds in the leaf.",
            "ratio": 1.0, "slower_percent": 0.0, "noise_percent": 0.0, "allowed_percent": 20, "widened": False,
            "rounds": 3,  # well within its limit in each of three rounds: no further round, and no second measurement
            "clock": "wall", "clocks": {"wall": {"ratio": 1.0, "noise_percent": 0.0},
                                         "processor": {"ratio": 1.0, "noise_percent": 0.0}},
            "calls": 10, "seconds": steady, "samples": {arm: [0.0200001] * 3 for arm in steady}})
        self.assertEqual((by_id["perf-2"]["status"], by_id["perf-2"]["reason"], by_id["perf-2"]["ratio"]),
                         ("measured", "slowdown_not_detected", 1.0))  # no criterion: measured and reported all the same
        self.assertEqual(record["summary"], {"benchmarks": 4, "criteria": 2, "passed": 2, "slower": 0, "error": 0, "timed_out": 0,
                                             "inconclusive": 0, "not_criteria": 2, "widened": 0, "largest_slower_percent": None})
        self.assertEqual((record["tolerance_percent"], record["repetitions"], record["original_git_head"], record["candidate_git_head"]),
                         (20, 3, self.head, self.head))

    def test_a_slower_candidate_fails_whatever_it_put_where_the_benchmarks_are(self):
        commit = self.commit("slower", {
            "pkg/core.py": CORE.replace("seconds=0.02", "seconds=0.05").replace(
                "        callback(item)\n", "        callback(item)\n        callback(item)\n"),
            # Files a candidate cannot write in a job; here they would make every benchmark pass.
            BENCH_PATH: "def bench_inside():\n    pass\n\n\ndef bench_outside():\n    pass\n",
            COUNT_PATH: "def test_one_call_for_each_item():\n    pass\n"})
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual(record["status"], "failed", by_id)
        # 0.05 s where the original takes 0.02: two and a half times, said by both measurements.
        self.assertEqual({key: by_id["perf-1"][key] for key in ("status", "confirmed", "ratio", "slower_percent", "noise_percent",
                                                               "allowed_percent", "widened", "rounds", "clock")},
                         {"status": "slower", "confirmed": True, "ratio": 2.5, "slower_percent": 150.0, "noise_percent": 0.0,
                          "allowed_percent": 20, "widened": False, "rounds": 3, "clock": "wall"})
        self.assertEqual(by_id["perf-1"]["seconds"], {"original": 0.0200001, "original_again": 0.0200001, "candidate": 0.0500001})
        self.assertEqual((by_id["perf-2"]["status"], by_id["perf-2"]["ratio"]), ("measured", 1.0))
        self.assertNotIn("confirmed", by_id["perf-2"])
        self.assertEqual((by_id["perf-4"]["status"], by_id["perf-4"]["reason"]), ("slower", "bound_exceeded"))
        self.assertEqual(record["summary"], {"benchmarks": 4, "criteria": 2, "passed": 0, "slower": 2, "error": 0, "timed_out": 0,
                                             "inconclusive": 0, "not_criteria": 2, "widened": 0, "largest_slower_percent": 150.0})
        self.assertEqual(record["candidate_git_head"], commit)
        self.assertEqual(git(self.root, "status", "--porcelain"), "")

    def test_a_workload_that_raises_on_the_candidate_is_a_failed_benchmark(self):
        commit = self.commit("raising", {"pkg/core.py": CORE.replace("    steady.spend(seconds)\n", "    raise RuntimeError('gone')\n")})
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["error_type"]), ("failed", "error", "RuntimeError"))
        self.assertEqual(record["summary"]["error"], 1)

    def test_nothing_runs_without_a_contract_without_a_criterion_or_on_other_files_than_the_frozen_ones(self):
        self.assertEqual(self.compare(self.head, contract=None) if False else performance.compare(
            self.config, {}, None, original={}, candidate={}, deadline=0),
            {"schema_version": 1, "operation": "performance_comparison", "status": "not_evaluated", "reason": "no_contract"})
        none = json.loads(json.dumps(self.contract))
        for item in none["files"]:
            for case in item["cases"]:
                case["criterion"] = False
        with patch.object(performance, "_batch", side_effect=AssertionError("nothing is measured")):
            record = self.compare(self.head, contract=none)
        self.assertEqual((record["status"], record["benchmarks"], record["summary"]["criteria"]), ("no_criteria", [], 0))
        changed = json.loads(json.dumps(self.contract))
        changed["files"][0]["sha256"] = "0" * 64
        self.assertEqual(self.compare(self.head, contract=changed),
                         {"schema_version": 1, "operation": "performance_comparison", "status": "not_evaluated",
                          "reason": "contract_files_changed"})

    def test_a_comparison_without_time_is_inconclusive_and_never_a_failure(self):
        record = self.compare(self.head, seconds=-1)
        self.assertEqual(record["status"], "inconclusive")
        self.assertEqual({item["status"] for item in record["benchmarks"] if item["criterion"]}, {"inconclusive"})
        self.assertEqual({item["reason"] for item in record["benchmarks"] if item["criterion"]}, {"budget_exhausted"})

    def test_a_leaf_without_source_of_its_own_cannot_be_slowed_so_its_file_is_not_measured(self):
        shared = {"selection": {"kept": ["core", "other"]},
                  "capabilities": [{"id": "core", "files": ["pkg/core.py"], "parent": None},
                                   {"id": "other", "files": ["pkg/core.py", "pkg/other.py"], "parent": None}]}
        with patch.object(performance, "_time_file", side_effect=AssertionError("nothing is run")):
            found = performance.trial(self.root, shared, self.files, QUICK, {"light_seconds": 60}, time.time() + 600)
        measured, = found["files"]
        self.assertEqual(measured["reason"], "no_exclusive_python_source")
        self.assertEqual({(case["criterion"], case["reason"]) for case in measured["cases"]}, {(False, "no_exclusive_python_source")})
        self.assertIn("no Python source file of its own", performance.explained(measured["cases"][0], QUICK))

    def test_a_candidate_whose_tree_holds_a_directory_where_a_benchmark_file_is_is_measured_all_the_same(self):
        # Before: writing the original's file there raised, the candidate's export counted as one that
        # could not be made, and a slower candidate was "inconclusive" instead of slower.
        git(self.root, "checkout", "-q", "-b", "directory", self.head)
        (self.root / BENCH_PATH).unlink()
        write(self.root, {BENCH_PATH + "/inner.py": "x = 1\n", "pkg/core.py": CORE.replace("seconds=0.02", "seconds=0.05")})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "a directory where the benchmark file is")
        commit = git(self.root, "rev-parse", "HEAD")
        git(self.root, "checkout", "-q", self.head)
        by_id = {item["id"]: item for item in self.compare(commit)["benchmarks"]}
        self.assertEqual((by_id["perf-1"]["status"], by_id["perf-1"]["ratio"]), ("slower", 2.5))

    def test_a_contract_that_names_what_no_contract_names_is_not_read(self):
        def changed(change):
            value = json.loads(json.dumps(self.contract))
            change(value)
            return value
        for label, change in (
                ("an absolute path", lambda value: value["files"][0].update(path="/etc/hostname")),
                ("a path that leaves the project", lambda value: value["files"][0].update(path="tests/../../outside.py")),
                ("a check the verifier refuses", lambda value: value["files"][0]["check"].update(timeout=-1)),
                ("no number of calls", lambda value: value["files"][0]["cases"][0].update(calls=0)),
                ("calls that are no number", lambda value: value["files"][0]["cases"][0].update(calls="ten"))):
            with self.subTest(label):
                damaged = changed(change)
                with tempfile.TemporaryDirectory() as directory:
                    (Path(directory) / performance.CONTRACT).write_text(json.dumps(damaged))
                    with self.assertRaisesRegex(ValueError, "^The job's performance contract cannot be read: "):
                        performance.contract(directory)
                    with self.assertRaises(ValueError):
                        performance.write_contract(directory, damaged)
                # A comparison given such a contract says so and measures nothing; it does not raise.
                with patch.object(performance, "_batch", side_effect=AssertionError("nothing is measured")):
                    self.assertEqual(self.compare(self.head, contract=damaged),
                                     {"schema_version": 1, "operation": "performance_comparison", "status": "not_evaluated",
                                      "reason": "contract_not_readable"})
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / performance.CONTRACT).write_bytes(b"\xff\xfe not text")
            with self.assertRaisesRegex(ValueError, "^The job's performance contract cannot be read: "):
                performance.contract(directory)

    def test_a_count_case_is_found_by_its_test_function_and_a_report_that_cannot_be_trusted_passes_nothing(self):
        for reported, function in (("tests/x.py::test_a", "test_a"), ("tests/x.py::Class::test_a[1]", "test_a"),
                                   ("tests/x.py::test_a[a::b]", "test_a"), ("tests/x.py::test_a[x[0]::y]", "test_a")):
            self.assertEqual(performance._function(reported), function, reported)
        case = {"function": "test_a", "criterion": True}

        def counted(candidate, original=None):
            passed = {"status": "passed", "case_status": {"tests/x.py::test_a[a::b]": "passed"}}
            return performance._counted(case, {"reason": None, "original": original or passed, "candidate": candidate})
        self.assertEqual(counted({"status": "passed", "case_status": {"tests/x.py::test_a[a::b]": "passed"}}), {"status": "passed"})
        self.assertEqual(counted({"status": "failed", "case_status": {"tests/x.py::test_a[a::b]": "failed"}}),
                         {"status": "slower", "reason": "bound_exceeded"})
        # The verifier's own cases showed that the candidate's report turns failures into passes.
        self.assertEqual(counted({"status": "failed", "tripwire": "tripped", "case_status": {"tests/x.py::test_a[a::b]": "passed"}}),
                         {"status": "slower", "reason": "bound_exceeded"})
        self.assertEqual(counted({"status": "passed", "case_status": {}}), {"status": "slower", "reason": "cases_not_executed"})

    def test_a_slowed_run_that_does_not_end_is_said_as_that_and_not_as_a_workload_that_is_too_slow(self):
        # Before: the original slowed on purpose was held to a candidate's limit, and a function whose
        # slowed run was stopped there was told that one call took longer than five seconds on the original.
        found = performance._criterion({"status": "timed_out", "calls": 15}, None)
        self.assertEqual(found, {"criterion": False, "reason": "slowed_run_stopped", "calls": 15})
        sentence = performance.explained({"function": "bench_x", **found}, QUICK)
        self.assertEqual(sentence, "bench_x: slowed_run_stopped: with the leaf's functions made slower the file's run did not "
                                   "end in its time: the workload calls very short functions of the leaf very often. Time a "
                                   "workload that makes fewer and longer calls.")
        self.assertEqual(performance._criterion({"status": "error", "calls": 3, "error_type": "KeyError"}, None)["reason"],
                         "fails_when_slowed")
        self.assertNotIn("how long", performance.explained({"function": "bench_x", "reason": "fails_when_slowed"}, QUICK))
        self.assertNotIn("generators", performance.explained({"function": "bench_x", "reason": "no_function_bodies"}, QUICK))
        for reason in ("original_failed", "symlink_escapes_export", "frozen_tree_mismatch", "symlinked_source"):
            self.assertNotIn("could not be measured", performance.explained({"function": "bench_x", "reason": reason}, QUICK))

    def test_no_export_is_made_for_a_leaf_whose_files_the_batchs_time_does_not_reach(self):
        # Before: with the time over, the slowed export of every remaining leaf was still made, each
        # taking seconds of a batch the scheduler ends two minutes later.
        asked = [{"path": BENCH_PATH, "kind": "time", "capability": "core", "check": self.check, "functions": ["bench_inside"]},
                 {"path": OTHER_BENCH_PATH, "kind": "time", "capability": "other", "check": self.other_check,
                  "functions": ["bench_other"]}]
        exports, real, over = [], leaf_test_validity.export, []

        def exported(root, commit, snapshot, tree, deadline, **more):
            exports.append(tree.name)
            return real(root, commit, snapshot, tree, deadline, **more)

        def measured(*arguments, **more):
            over.append(True)  # the batch's time ends while the first file is measured
            return {"reason": "budget_exhausted", "run_seconds": None, "cases": {}}
        clock = time.monotonic
        with patch.object(leaf_test_validity, "export", exported), patch.object(performance, "_time_file", measured), \
                patch.object(performance.time, "monotonic", lambda: clock() + (1e9 if over else 0)):
            found = performance._measure_here(self.root, {"root": str(self.root), "commit": self.head}, {"slow": 1.0}, asked,
                                              {"core": ["pkg/core.py"], "other": ["pkg/other.py"]}, QUICK, clock() + 600, True, None)
        self.assertEqual(exports, ["original", "original_again", "slowed-0"])
        self.assertEqual(found["files"], {BENCH_PATH: {"reason": "budget_exhausted", "run_seconds": None, "cases": {}},
                                          OTHER_BENCH_PATH: {"reason": "budget_exhausted"}})

    def test_the_file_whose_runs_changed_an_original_arm_says_so_and_the_files_behind_it_are_measured_again(self):
        # Before: found once at the end, every file of the batch was told that its run had changed the project's files.
        asked = [{"path": BENCH_PATH, "kind": "time", "capability": "core", "check": self.check, "functions": ["bench_inside"],
                  "calls": {"bench_inside": 3}},
                 {"path": OTHER_BENCH_PATH, "kind": "time", "capability": "core", "check": self.other_check,
                  "functions": ["bench_other"], "calls": {"bench_other": 3}}]
        measured, real = [], leaf_test_validity._altered

        def changed(tree, before, directories):
            return Path(tree).name == "original" and len(measured) == 1 or real(tree, before, directories)

        def timed(arms, check, functions, *more, **options):
            measured.append(functions)
            return {"reason": None, "run_seconds": 1.0, "cases": {functions[0]: {"status": "measured"}}}
        with patch.object(leaf_test_validity, "_altered", changed), patch.object(performance, "_time_file", timed):
            found = performance._measure_here(self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head},
                                              asked, {}, QUICK, time.monotonic() + 600, False, None)
        self.assertEqual(measured, [["bench_inside"]])  # the second file is not measured in arms that were changed
        self.assertEqual(found["files"], {BENCH_PATH: {"reason": "checks_modified_inputs"},
                                          OTHER_BENCH_PATH: {"reason": "budget_exhausted"}})

    def test_each_arm_of_a_measurement_has_the_side_of_its_tree(self):
        # Review: a benchmark file's check carries no cache directory and no side, so each run found the
        # declared directory itself. The exports are given their sides when they are made: both arms of the
        # original the original's, the judged arm its candidate's (the block of the tool that measures it), a
        # slowed original one of its own; and nothing is left placed when the measurement has ended.
        from nanolize import check_sandbox
        asked = [{"path": BENCH_PATH, "kind": "time", "capability": "core", "check": self.check, "functions": ["bench_inside"],
                  "calls": {"bench_inside": 3}}]
        seen = {}

        def timed(arms, check, functions, *more, **options):
            seen.update({name: check_sandbox._PLACED[str(Path(tree).resolve())]["side"] for name, tree in arms.items()
                         if "/" not in name})
            return {"reason": None, "run_seconds": 1.0, "cases": {functions[0]: {"status": "measured"}}}
        declared = {"cache_directories": [str(self.base / "kernels")]}
        with patch.object(performance, "_time_file", timed), check_sandbox.sided("candidate", declared, key="c0ffee") as judged:
            scope = judged.split("/")[0]
            performance._measure_here(self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head},
                                      asked, {}, QUICK, time.monotonic() + 600, False, None)
            self.assertEqual(seen, {"original": scope + "/original", "original_again": scope + "/original",
                                    "candidate": judged})
            seen.clear()
            performance._measure_here(self.root, {"root": str(self.root), "commit": self.head}, {"slow": 1.0}, asked,
                                      {"core": ["pkg/core.py"]}, QUICK, time.monotonic() + 600, True, None)
        self.assertEqual((seen["original"], seen["original_again"]), (scope + "/original",) * 2)
        self.assertRegex(seen["candidate"], "^" + scope + "/slowed-[0-9a-f]{12}$")
        self.assertEqual(check_sandbox._PLACED, {})

    def test_a_measurement_that_raises_leaves_no_arm_placed_either(self):
        # An error that is none of the tree's is raised out of a measurement (a fault of the verifier). The
        # exports had their sides by then, and they are left like those of a measurement that ended: before,
        # they stayed placed in the process, where the next measurement's last look found them.
        from nanolize import check_sandbox
        asked = [{"path": BENCH_PATH, "kind": "time", "capability": "core", "check": self.check, "functions": ["bench_inside"],
                  "calls": {"bench_inside": 3}}]
        before = dict(check_sandbox._PLACED)
        self.addCleanup(lambda: [check_sandbox._PLACED.pop(tree, None) for tree in set(check_sandbox._PLACED) - set(before)])
        seen = []

        def failing(arms, check, functions, *more, **options):
            seen.extend(str(Path(tree).resolve()) in check_sandbox._PLACED for name, tree in arms.items() if "/" not in name)
            raise KeyError("a fault of the verifier")
        for third in ({"commit": self.head}, {"slow": 1.0}):
            with patch.object(performance, "_time_file", failing), self.assertRaises(KeyError):
                performance._measure_here(self.root, {"root": str(self.root), "commit": self.head}, third, asked,
                                          {"core": ["pkg/core.py"]}, QUICK, time.monotonic() + 600, "slow" in third, None)
            self.assertEqual(seen, [True] * 3, third)  # the three arms were placed when the error came
            seen.clear()
            self.assertEqual(check_sandbox._PLACED, before, third)

    def test_a_machine_without_git_measures_nothing(self):
        with patch.object(performance.shutil, "which", return_value=None):
            self.assertIsNone(performance.measure(str(self.root), {"root": str(self.root), "commit": self.head},
                                                  {"commit": self.head}, [], {}, QUICK, 10))


REAL_CORE = '''def work(count=60000):
    """Adds up the numbers below count."""
    total = 0
    for number in range(count):
        total += number
    return total
'''
REAL_BENCH = '''from pkg import core


def bench_work():
    """Adding up 60,000 numbers."""
    core.work()
'''


class RealClockTests(unittest.TestCase):
    """The whole path once on the machine's own clocks. Nothing measured is pinned here (how noisy
    a machine is, which clock decides, how many rounds a measurement takes, whether an allowed
    difference is widened): that is pinned above on given samples and on a clock of the project's
    own. Here only what must hold however busy the machine is."""

    def test_equal_code_is_never_slower_and_code_five_times_slower_never_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tree"
            root.mkdir()
            git(root, "init", "-q", ".")
            write(root, {"pkg/__init__.py": "", "pkg/core.py": REAL_CORE, BENCH_PATH: REAL_BENCH})
            git(root, "add", "-A")
            git(root, "commit", "-q", "-m", "original")
            head = git(root, "rev-parse", "HEAD")
            write(root, {"pkg/core.py": REAL_CORE.replace("count=60000", "count=300000")})
            git(root, "commit", "-q", "-a", "-m", "five times the work")
            slower = git(root, "rev-parse", "HEAD")
            git(root, "checkout", "-q", head)
            plan = {"selection": {"kept": ["core"]}, "capabilities": [{"id": "core", "files": ["pkg/core.py"], "parent": None}]}
            check = performance.benchmark_check(TEMPLATE, [sys.executable, "-B"], "performance-core-1", "core", BENCH_PATH)
            files = [{"path": BENCH_PATH, "capability": "core", "check": check,
                      "functions": [{"name": "bench_work", "measures": "Adding up 60,000 numbers."}]}]
            trial = performance.trial(root, plan, files, SETTINGS, {"light_seconds": 60}, time.time() + 900)
            case, = trial["files"][0]["cases"]
            # A criterion with what was measured, or a reason that says why not: never neither.
            if case["criterion"]:
                self.assertGreater(case["slowed_percent"], case["allowed_percent"])
            else:
                self.assertIn(case["reason"], {"too_noisy", "slowdown_not_detected", "budget_exhausted"}, case)
            contract = performance.build_contract(root, SETTINGS, head, trial["place"], [{**trial["files"][0], "kind": "time"}],
                                                  {}, trial["seconds"])

            def compared(commit):
                record = performance.compare({"performance": dict(SETTINGS)}, plan, contract, original={"root": root, "commit": head},
                                             candidate={"root": root, "commit": commit}, deadline=time.time() + 900)
                counted = record["summary"]
                self.assertEqual(sum(counted[status] for status in ("passed", "slower", "error", "timed_out", "inconclusive")),
                                 counted["criteria"])
                return record, (record["benchmarks"] or [None])[0]

            record, benchmark = compared(head)
            self.assertNotEqual(record["status"], "failed")
            if not case["criterion"]:  # nothing became a criterion on this machine: nothing is compared
                self.assertEqual((record["status"], benchmark), ("no_criteria", None))
                return
            self.assertNotIn(benchmark["status"], {"slower", "error", "timed_out"}, benchmark)  # equal code is never slower
            record, benchmark = compared(slower)
            self.assertNotIn(benchmark["status"], {"passed", "error"}, benchmark)  # five times the work never passes
            self.assertIn(record["status"], {"failed", "inconclusive"})


class BatchTests(Repository):
    """Where a measurement runs: the job's node as one batch, or here."""

    def asked(self):
        return [{"path": BENCH_PATH, "kind": "time", "capability": "core", "check": self.check, "functions": ["bench_inside"],
                 "calls": {"bench_inside": 3}, "decisive": ["bench_inside"]}]

    def test_the_node_worker_may_be_asked_for_a_measurement(self):
        self.assertEqual(check_worker.FUNCTIONS["measure"], "performance")

    def test_a_measurement_is_one_batch_on_the_node_with_every_arm_in_it(self):
        import test_check_executor as scheduling
        job = self.base / "job"
        job.mkdir()
        config = {"job_dir": str(job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 0}}
        (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "auto", "confirmed": True,
                                                            "reason": "test", "node": scheduling.HERE}))
        scheduler = scheduling.Scheduler()
        with patch.dict(os.environ), patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}), \
                patch.object(check_executor, "_command", scheduling.unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            clock = scheduling.Clock()
            executor = check_executor.SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock)
            with patch.object(check_executor, "remote", return_value=executor), patch.object(
                    performance, "_measure_here", side_effect=AssertionError("measured in the job's process")):
                found, place, reason = performance._batch(
                    self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head}, self.asked(), {}, QUICK,
                    time.time() + 600, False, None)
        self.assertEqual([request["function"] for request in scheduler.requests], ["measure"])
        self.assertEqual((reason, place["kind"], place["node"]["machine"]), (None, "slurm", os.uname().machine))
        measured = found[BENCH_PATH]["cases"]["bench_inside"]
        self.assertEqual((measured["status"], measured["calls"], sorted(measured["first"]["samples"])),
                         ("measured", 3, sorted(performance.ARMS)))
        self.assertTrue(any(option.startswith("--time=") for option in scheduler.ran("sbatch")[0]))

    def remote(self, answers, calls):
        class Remote:
            def batch_seconds(self, seconds):
                return 60 * 240

            def call(self, function, seconds, **arguments):
                calls.append((function, seconds, arguments))
                answer = answers.pop(0)
                return answer(arguments) if callable(answer) else answer
        return Remote()

    def batch(self, files, deadline=None, calibrate=False):
        return performance._batch(self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head}, files, {},
                                  QUICK, time.time() + 3600 if deadline is None else deadline, calibrate, None)

    def test_the_batch_is_told_how_long_it_has_and_carries_its_checks_for_the_scheduler(self):
        calls, node = [], {"machine": "x86_64", "system": "Linux", "python": "3.11.9", "cpu": "a cpu"}
        files = [{**self.asked()[0], "check": {**self.check, "gpus": 2}, "run_seconds": 7}]
        answer = {"node": node, "seconds": 1.0, "reason": None, "files": {BENCH_PATH: {"reason": None, "cases": {}}}}
        with patch.object(check_executor, "remote", return_value=self.remote([answer], calls)):
            found, place, reason = self.batch(files, deadline=time.time() + 10 * 3600)
        (function, seconds, arguments), = calls
        self.assertEqual((function, found, place, reason), ("measure", answer["files"], {"kind": "slurm", "node": node}, None))
        # The exports, and the runs of two measurements of three rounds and three arms, each allowed
        # three times the 7 s the file took on the original.
        self.assertEqual(seconds, 300 + 2 * 3 * 3 * 7 * 3)
        # What it is told it has is what it asked for: an allocation that stays for the next batch takes a
        # request by that time, and a batch told more would run into the allocation's end.
        self.assertEqual(arguments["budget"], seconds)
        self.assertEqual(arguments["checks"], [{**self.check, "gpus": 2}])  # where the scheduler reads the GPUs a batch needs
        self.assertEqual((arguments["root"], arguments["original"], arguments["third"], arguments["calibrate"]),
                         (str(self.root), {"root": str(self.root), "commit": self.head}, {"commit": self.head}, False))
        json.dumps(arguments)  # a request is JSON
        # The time a node is asked for is never more than the job has left.
        calls.clear()
        with patch.object(check_executor, "remote", return_value=self.remote([answer], calls)):
            self.batch(files, deadline=time.time() + 100)
        self.assertLessEqual(calls[0][1], 100)

    def command(self, gpus=0):
        """A command claim of the project's own script (performance_commands), as a batch is asked for it: the
        script prints how long one call of the leaf's workload is said to take."""
        from nanolize import performance_commands
        claim, = performance_commands.listed([{
            "id": "core-speed", "measures": "Seconds one call of the core workload takes.", "gpus": gpus, "timeout": 60,
            "argv": [sys.executable, "-B", "-c", "import pkg.core, inspect; print('seconds: 0.02')"],
            "env": {"PYTHONPATH": "."}, "scripts": [BENCH_PATH],
            "numbers": [{"name": "call_seconds", "regex": "seconds: ([0-9.]+)", "direction": "lower"}]}], self.root)
        row, = performance_commands.pending([claim], {}, 20, self.root)
        return performance_commands, row

    def test_a_batch_of_command_claims_is_one_measurement_on_the_node_with_both_sides_in_it(self):
        import test_check_executor as scheduling
        commands, row = self.command()
        job = self.base / "job-commands"
        job.mkdir()
        config = {"job_dir": str(job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 0}}
        (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "auto", "confirmed": True,
                                                            "reason": "test", "node": scheduling.HERE}))
        scheduler = scheduling.Scheduler()
        with patch.dict(os.environ), patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}), \
                patch.object(check_executor, "_command", scheduling.unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            clock = scheduling.Clock()
            executor = check_executor.SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock)
            with patch.object(check_executor, "remote", return_value=executor), patch.object(
                    commands, "measure_here", side_effect=AssertionError("measured in the job's process")):
                found, place, reason = performance._batch(
                    self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head},
                    [commands.asked(row, False)], {}, QUICK, time.time() + 600, False, None)
        self.assertEqual([request["function"] for request in scheduler.requests], ["measure"])
        self.assertEqual((reason, place["kind"]), (None, "slurm"))
        runs = found[commands.path("core-speed")]["runs"]
        self.assertEqual({side: [(run["status"], run["numbers"]) for run in runs[side]] for side in runs},
                         {side: [("passed", {"call_seconds": 0.02})] * 3 for side in ("original", "candidate")})
        self.assertFalse(any(option.startswith("--gpus") for option in scheduler.ran("sbatch")[0]))  # it declares none
        # A claim that declares GPUs asks the scheduler for as many, on the one node a batch is, where a batch of
        # benchmark files on a GPU asks for one. (Asked of the executor: no batch is sent for it.)
        _, on_gpus = self.command(gpus=4)
        request = {"function": "measure", "arguments": {"files": [commands.asked(on_gpus, False)]}}
        self.assertEqual((executor._gpu_files(request), executor._gpus(request)), (True, 4))
        self.assertEqual(executor._gpus({"function": "measure", "arguments": {"files": [{"device": "gpu", "check": {"gpus": 8}}]}}), 1)

    def test_a_batch_of_command_claims_asks_a_node_for_what_their_repeats_may_take(self):
        commands, row = self.command()
        calls, node = [], {"machine": "x86_64", "system": "Linux", "python": "3.11.9", "cpu": "a cpu"}
        name = commands.path("core-speed")
        answer = {"node": node, "seconds": 1.0, "reason": None, "files": {name: {"reason": None, "runs": {"original": []}}}}
        for calibrate, timed, wanted in ((True, None, 3 * 60),          # the freeze: three runs of the original, each up to its limit
                                         (False, None, 3 * (60 + 60)),  # a comparison of a claim that was never timed
                                         (False, 4.0, 3 * (60 + 60)),   # 2 x 4 s + 60 s is more than the limit of 60 s
                                         (False, 0.0, 3 * (60 + 60))):
            calls.clear()
            asked = commands.asked({**row, **({"run_seconds": timed} if timed is not None else {})}, calibrate)
            with patch.object(check_executor, "remote", return_value=self.remote([dict(answer)], calls)):
                found, place, reason = self.batch([asked], deadline=time.time() + 10 * 3600, calibrate=calibrate)
            (function, seconds, arguments), = calls
            self.assertEqual((function, seconds, reason), ("measure", 300 + wanted, None), (calibrate, timed))
            self.assertEqual(arguments["checks"], [row["check"]])
            json.dumps(arguments)
        # Timed at 10 s under a limit of 600 s, a comparison asks for twice that and a minute for each run of the
        # original, and for the limit for each run of the candidate: how long that one takes is not known.
        long = commands.asked({**row, "check": {**row["check"], "timeout": 600}, "run_seconds": 10.0}, False)
        self.assertEqual(long["batch_seconds"], 3 * (80 + 600))
        self.assertEqual(commands.asked({**row, "check": {**row["check"], "timeout": 600}, "run_seconds": 10.0}, True)["batch_seconds"],
                         3 * 80)

    def test_a_file_the_batchs_time_did_not_reach_is_sent_again_with_arms_of_its_own(self):
        calls, node = [], {"machine": "x86_64"}
        second = {**self.asked()[0], "path": "tests/nanolize_contracts/core/bench_more.py"}
        first_answer = {"node": node, "seconds": 1.0, "reason": None,
                        "files": {BENCH_PATH: {"reason": None, "cases": {}}, second["path"]: {"reason": "budget_exhausted"}}}
        second_answer = {"node": node, "seconds": 1.0, "reason": None, "files": {second["path"]: {"reason": None, "cases": {"x": 1}}}}
        with patch.object(check_executor, "remote", return_value=self.remote([first_answer, second_answer], calls)):
            found, _, reason = self.batch([self.asked()[0], second])
        self.assertEqual([[item["path"] for item in arguments["files"]] for _, _, arguments in calls],
                         [[BENCH_PATH, second["path"]], [second["path"]]])
        self.assertEqual((found[second["path"]], reason), ({"reason": None, "cases": {"x": 1}}, None))
        # A batch that reached nothing is not sent a third time.
        calls.clear()
        nothing = {"node": node, "seconds": 1.0, "reason": None, "files": {BENCH_PATH: {"reason": "budget_exhausted"}}}
        with patch.object(check_executor, "remote", return_value=self.remote([nothing, nothing, nothing], calls)):
            found, _, _ = self.batch(self.asked())
        self.assertEqual((len(calls), found), (1, {BENCH_PATH: {"reason": "budget_exhausted"}}))

    def test_a_node_that_cannot_export_leaves_the_measurement_to_the_jobs_process_and_the_place_says_so(self):
        calls = []
        here = {"node": {"machine": "here"}, "seconds": 1.0, "reason": None, "files": {BENCH_PATH: {"reason": None, "cases": {}}}}
        with patch.object(check_executor, "remote", return_value=self.remote([None], calls)), \
                patch.object(performance, "_measure_here", return_value=here) as measured:
            found, place, reason = self.batch(self.asked())
        self.assertEqual((len(calls), measured.call_count, place, reason), (1, 1, {"kind": "worker", "node": {"machine": "here"}}, None))
        # Where the job's checks run here, nothing is sent and the place is local.
        with patch.object(check_executor, "remote", return_value=None), patch.object(performance, "_measure_here", return_value=here):
            self.assertEqual(self.batch(self.asked())[1]["kind"], "local")
        # A first batch on a node and a second one here: the place is the last batch's, kind and machine together.
        calls.clear()
        second = {**self.asked()[0], "path": "tests/nanolize_contracts/core/bench_more.py"}
        first = {"node": {"machine": "node"}, "seconds": 1.0, "reason": None,
                 "files": {BENCH_PATH: {"reason": None, "cases": {}}, second["path"]: {"reason": "budget_exhausted"}}}
        later = {"node": {"machine": "here"}, "seconds": 1.0, "reason": None, "files": {second["path"]: {"reason": None, "cases": {}}}}
        budgets = []

        def measured_here(root, original, third, files, sources, settings, deadline, calibrate, snapshot):
            budgets.append(deadline - time.monotonic())
            return later
        with patch.object(check_executor, "remote", return_value=self.remote([first, None], calls)), \
                patch.object(performance, "_measure_here", measured_here):
            _, place, _ = self.batch([self.asked()[0], second], deadline=time.time() + 500)
        self.assertEqual(place, {"kind": "worker", "node": {"machine": "here"}})
        self.assertLessEqual(budgets[0], 500)  # the time that is left when it starts, not what was left before the node was asked
        # What stops every file is the batch's reason, and nothing is asked again.
        calls.clear()
        refused = {"node": {"machine": "n"}, "seconds": 1.0, "reason": "export_unavailable", "files": {}}
        with patch.object(check_executor, "remote", return_value=self.remote([refused], calls)):
            self.assertEqual(self.batch(self.asked())[2], "export_unavailable")
        self.assertEqual(len(calls), 1)

    def test_no_time_sends_nothing(self):
        calls = []
        with patch.object(check_executor, "remote", return_value=self.remote([], calls)):
            found, place, reason = self.batch(self.asked(), deadline=time.time() - 1)
        self.assertEqual((calls, found, reason), ([], {BENCH_PATH: {"reason": "budget_exhausted"}}, None))


if __name__ == "__main__":
    unittest.main()
