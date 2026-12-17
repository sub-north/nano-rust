# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The statistics of a task-effort report against a printed table, cases worked by hand and a simulation."""
import json
import math
import random
import statistics
import unittest

from nanolize import effort_stats as stats

# Student's t as a printed table has it: (probability below, degrees of freedom, value to three decimals).
TABLE = ((0.975, 1, 12.706), (0.975, 2, 4.303), (0.975, 3, 3.182), (0.975, 4, 2.776), (0.975, 5, 2.571),
         (0.975, 10, 2.228), (0.975, 30, 2.042), (0.975, 120, 1.980), (0.95, 5, 2.015), (0.995, 10, 3.169))
# One real task, three runs a side, in weighted tokens.
ORIGINAL, CANDIDATE = [187634, 379647, 392056], [274449, 388200, 554887]
COMPARED = {"runs", "geometric_means", "ratio", "log_ratio", "log_variances", "standard_error",
            "degrees_of_freedom", "low", "high", "reading"}
COMBINED = {"tasks", "ratio", "log_ratio", "standard_error", "degrees_of_freedom", "low", "high", "reading"}
RUN = {"uncached_input": 1000, "cached_input": 9000, "cache_write": 400, "output": 300}


def powers(*logs):
    """Values with the given natural logs, so that the mean and the variance of the logs are known by hand."""
    return [math.exp(log) for log in logs]


def read_as_lower(rng, variances, runs, saving, studies):
    """The share of simulated studies in which the second side, which truly costs (1 - saving) times the
    first, is read as lower: lognormal costs, one task per log-variance, several tasks combined."""
    seen = 0
    for _ in range(studies):
        tasks = []
        for variance in variances:
            first = [50000 * rng.lognormvariate(0, math.sqrt(variance)) for _ in range(runs)]
            second = [50000 * (1 - saving) * rng.lognormvariate(0, math.sqrt(variance)) for _ in range(runs)]
            tasks.append(stats.compare(first, second))
        found = tasks[0] if len(tasks) == 1 else stats.combine(tasks)
        seen += found["reading"] == "lower"
    return seen / studies


class StudentTests(unittest.TestCase):
    def test_the_quantile_matches_the_table(self):
        for p, df, value in TABLE:
            with self.subTest(p=p, df=df):
                self.assertEqual(round(stats.t_quantile(p, df), 3), value)

    def test_the_quantile_holds_from_one_to_a_million_degrees_of_freedom(self):
        self.assertAlmostEqual(stats.t_quantile(0.975, 1), 12.7062047, places=6)
        self.assertAlmostEqual(stats.t_quantile(0.9995, 1), 636.619249, places=5)
        self.assertAlmostEqual(stats.t_quantile(0.975, 1e6), 1.9599664, places=6)
        # With so many degrees of freedom the normal quantile z and its first correction are exact
        # to more decimals than are asked for here.
        for p in (0.6, 0.975, 0.9995):
            z = statistics.NormalDist().inv_cdf(p)
            with self.subTest(p=p):
                self.assertAlmostEqual(stats.t_quantile(p, 1e6), z + (z ** 3 + z) / 4e6, places=7)

    def test_the_quantile_follows_the_closed_forms_of_one_and_two_degrees_of_freedom(self):
        # One degree of freedom is the Cauchy distribution, tan(pi (p - 1/2)); two give
        # (2p - 1) / sqrt(2p (1 - p)).
        for p in (0.001, 0.2, 0.50001, 0.6, 0.9, 0.975, 0.9995):
            with self.subTest(p=p):
                self.assertAlmostEqual(stats.t_quantile(p, 1) / math.tan(math.pi * (p - 0.5)), 1, places=9)
                two = (2 * p - 1) / math.sqrt(2 * p * (1 - p))
                self.assertAlmostEqual(stats.t_quantile(p, 2) / two, 1, places=9)

    def test_the_quantile_is_symmetric_about_zero(self):
        self.assertEqual(stats.t_quantile(0.5, 7), 0.0)
        for df in (1, 3.7, 30, 1e6):
            for p in (0.6, 0.9, 0.975, 0.9995):
                with self.subTest(p=p, df=df):
                    upper = stats.t_quantile(p, df)
                    self.assertGreater(upper, 0)
                    self.assertAlmostEqual(stats.t_quantile(1 - p, df) / upper, -1, places=9)

    def test_a_fractional_df_lies_between_its_whole_neighbours(self):
        self.assertAlmostEqual(stats.t_quantile(0.975, 3.7), 2.867521, places=6)
        for df in (1.5, 2.5, 3.7, 3.9, 17.3):
            with self.subTest(df=df):
                self.assertGreater(stats.t_quantile(0.975, math.floor(df)), stats.t_quantile(0.975, df))
                self.assertGreater(stats.t_quantile(0.975, df), stats.t_quantile(0.975, math.ceil(df)))
        # The reach only shrinks as the degrees of freedom grow, and only grows with the probability.
        by_df = [stats.t_quantile(0.975, 1 + step / 8) for step in range(240)]
        self.assertEqual(by_df, sorted(set(by_df), reverse=True))
        by_p = [stats.t_quantile(step / 400, 3.7) for step in range(1, 400)]
        self.assertEqual(by_p, sorted(set(by_p)))

    def test_the_cdf_follows_the_closed_forms_of_one_and_two_degrees_of_freedom(self):
        for t in (-40, -3.2, -1e-3, 0, 0.4, 1.7, 2, 12.7, 700):
            with self.subTest(t=t):
                self.assertAlmostEqual(stats.t_cdf(t, 1), 0.5 + math.atan(t) / math.pi, places=13)
                self.assertAlmostEqual(stats.t_cdf(t, 2), 0.5 + t / (2 * math.sqrt(2 + t * t)), places=13)
        # A far tail keeps its digits: it is not what is left of one after a subtraction.
        self.assertAlmostEqual(stats.t_cdf(-1e6, 1) / (math.atan(1e-6) / math.pi), 1, places=12)
        self.assertEqual([stats.t_cdf(t, 9) for t in (-math.inf, 0, math.inf)], [0.0, 0.5, 1.0])

    def test_the_cdf_and_the_quantile_undo_each_other(self):
        for df in (1, 2.5, 3.9, 12, 150, 1e4, 1e6):
            for p in (0.0005, 0.025, 0.3, 0.5, 0.8, 0.975, 0.9995):
                with self.subTest(p=p, df=df):
                    self.assertAlmostEqual(stats.t_cdf(stats.t_quantile(p, df), df), p, places=10)

    def test_very_many_degrees_of_freedom_give_the_normal_distribution(self):
        normal = statistics.NormalDist()
        for df, places in ((1e9, 8), (math.inf, 12)):
            with self.subTest(df=df):
                self.assertAlmostEqual(stats.t_quantile(0.975, df), normal.inv_cdf(0.975), places=places)
                self.assertAlmostEqual(stats.t_quantile(0.025, df), normal.inv_cdf(0.025), places=places)
                self.assertAlmostEqual(stats.t_cdf(1.3, df), normal.cdf(1.3), places=places)
        # Where the normal distribution takes over there is no step a report could show: the
        # quantile keeps its first correction for the degrees of freedom, (z^3 + z) / (4 df).
        below, above = stats._NORMAL_BEYOND * 0.99, stats._NORMAL_BEYOND * 1.01
        self.assertAlmostEqual(stats.t_quantile(0.9995, below), stats.t_quantile(0.9995, above), places=6)
        self.assertAlmostEqual(stats.t_cdf(1.7, below), stats.t_cdf(1.7, above), places=7)
        z = normal.inv_cdf(0.9995)
        self.assertAlmostEqual(stats.t_quantile(0.9995, above), z + (z ** 3 + z) / (4 * above), places=12)
        # A far tail keeps its digits there too. The normal tail beyond t lies between
        # density / t * (1 - 1 / t^2) and density / t.
        tail, bound = stats.t_cdf(-12.7062, above), normal.pdf(12.7062) / 12.7062
        self.assertLess(bound * (1 - 1 / 12.7062 ** 2), tail)
        self.assertLess(tail, bound)
        self.assertEqual(stats.t_cdf(12.7062, above), 1.0)

    def test_the_far_tail_is_found_and_a_quantile_no_float_holds_is_infinite(self):
        # Cauchy again: far out the quantile at p is -1 / (pi p).
        self.assertAlmostEqual(stats.t_quantile(1e-200, 1) * math.pi * 1e-200, -1, places=9)
        self.assertEqual(stats.t_quantile(0.975, 0.001), math.inf)
        self.assertEqual(stats.t_quantile(0.025, 0.001), -math.inf)

    def test_a_probability_or_df_outside_the_distribution_is_refused(self):
        for p, df in ((0, 3), (1, 3), (-0.1, 3), (1.5, 3), (math.nan, 3),
                      (0.9, 0), (0.9, -2), (0.9, math.nan)):
            with self.subTest(p=p, df=df), self.assertRaises(ValueError):
                stats.t_quantile(p, df)
        for t, df in ((1, 0), (1, -2), (1, math.nan), (math.nan, 3)):
            with self.subTest(t=t, df=df), self.assertRaises(ValueError):
                stats.t_cdf(t, df)


class CompareTests(unittest.TestCase):
    def assert_no_interval(self, found):
        self.assertEqual((found["low"], found["high"], found["reading"]), (None, None, None))

    def test_a_real_task_gives_its_ratio_and_interval(self):
        found = stats.compare(ORIGINAL, CANDIDATE)
        self.assertEqual(set(found), COMPARED)
        self.assertEqual(found["runs"], [3, 3])
        self.assertEqual([round(found[name], 2) for name in ("ratio", "low", "high")], [1.28, 0.53, 3.11])
        self.assertAlmostEqual(found["ratio"], 1.283987, places=6)
        self.assertAlmostEqual(found["low"], 0.530564, places=6)
        self.assertAlmostEqual(found["high"], 3.107304, places=6)
        self.assertAlmostEqual(found["degrees_of_freedom"], 3.891965, places=6)
        self.assertAlmostEqual(found["standard_error"], 0.314839, places=6)
        self.assertEqual(found["reading"], "no_difference")
        self.assertEqual([round(mean) for mean in found["geometric_means"]], [303398, 389560])
        self.assertAlmostEqual(found["geometric_means"][1] / found["geometric_means"][0], found["ratio"])
        self.assertAlmostEqual(math.exp(found["log_ratio"]), found["ratio"])

    def test_every_number_is_a_plain_float_that_nothing_has_rounded(self):
        found = stats.compare(ORIGINAL, CANDIDATE)
        single = ("ratio", "log_ratio", "standard_error", "degrees_of_freedom", "low", "high")
        for number in [found[name] for name in single] + found["geometric_means"] + found["log_variances"]:
            self.assertIs(type(number), float)
            self.assertNotEqual(number, round(number, 6))
        self.assertEqual(json.loads(json.dumps(found)), found)

    def test_logs_known_by_hand_give_the_welch_interval(self):
        # Logs 0, 1, 2 (mean 1, variance 1) against logs 1, 2, 3 (mean 2, variance 1): the log ratio
        # is 1, its error sqrt(1/3 + 1/3), and two equal spreads of three runs leave 4 degrees of
        # freedom, where the table has 2.776445.
        found = stats.compare(powers(0, 1, 2), powers(1, 2, 3))
        self.assertAlmostEqual(found["log_ratio"], 1)
        self.assertAlmostEqual(found["ratio"], math.e)
        self.assertAlmostEqual(found["geometric_means"][0], math.e)
        self.assertAlmostEqual(found["geometric_means"][1], math.e ** 2)
        self.assertAlmostEqual(found["log_variances"][0], 1)
        self.assertAlmostEqual(found["log_variances"][1], 1)
        self.assertAlmostEqual(found["standard_error"], math.sqrt(2 / 3))
        self.assertAlmostEqual(found["degrees_of_freedom"], 4)
        self.assertAlmostEqual(math.log(found["low"]), 1 - 2.776445 * math.sqrt(2 / 3), places=6)
        self.assertAlmostEqual(math.log(found["high"]), 1 + 2.776445 * math.sqrt(2 / 3), places=6)
        self.assertEqual(found["reading"], "no_difference")

    def test_unequal_spreads_lower_the_degrees_of_freedom(self):
        # Variances 1 and 4 over three runs each: the terms are 1/3 and 4/3, the error sqrt(5/3) and
        # the degrees of freedom (5/3)^2 / ((1/9 + 16/9) / 2) = 50/17, under the 4 of equal spreads.
        found = stats.compare(powers(0, 1, 2), powers(0, 2, 4))
        self.assertAlmostEqual(found["log_ratio"], 1)
        self.assertAlmostEqual(found["standard_error"], math.sqrt(5 / 3))
        self.assertAlmostEqual(found["degrees_of_freedom"], 50 / 17)
        reach = stats.t_quantile(0.975, 50 / 17) * math.sqrt(5 / 3)
        self.assertAlmostEqual(math.log(found["low"]), 1 - reach)
        self.assertAlmostEqual(math.log(found["high"]), 1 + reach)

    def test_runs_that_all_cost_the_same_leave_a_ratio_that_is_its_own_interval(self):
        found = stats.compare([100, 100, 100], [50, 50, 50])
        self.assertAlmostEqual(found["ratio"], 0.5, places=12)
        self.assertEqual((found["low"], found["high"]), (found["ratio"], found["ratio"]))
        self.assertEqual(found["log_variances"], [0.0, 0.0])
        self.assertEqual(found["standard_error"], 0.0)
        self.assertIsNone(found["degrees_of_freedom"])
        self.assertEqual(found["reading"], "lower")
        same = stats.compare([70, 70, 70], [70, 70, 70, 70])
        self.assertEqual((same["ratio"], same["low"], same["high"]), (1.0, 1.0, 1.0))
        self.assertEqual(same["reading"], "no_difference")

    def test_no_spread_on_one_side_leaves_the_degrees_of_freedom_of_the_other(self):
        # Welch's formula with one term at zero: (v/3)^2 / ((v/3)^2 / 2) = 2, where the table has 4.302653.
        found = stats.compare([200, 200, 200, 200], powers(0, 1, 2))
        self.assertEqual(found["log_variances"][0], 0.0)
        self.assertAlmostEqual(found["standard_error"], math.sqrt(1 / 3))
        self.assertAlmostEqual(found["degrees_of_freedom"], 2)
        reach = 4.302653 * math.sqrt(1 / 3)
        self.assertAlmostEqual(math.log(found["high"]) - found["log_ratio"], reach, places=6)
        self.assertAlmostEqual(found["log_ratio"] - math.log(found["low"]), reach, places=6)

    def test_there_is_no_interval_below_three_valid_runs_a_side(self):
        ten = powers(*(step / 10 for step in range(10)))
        for first, second in ((powers(0, 1), ten), (powers(0, 1, 2), powers(1, 3)), (ten, powers(0, 1))):
            with self.subTest(runs=(len(first), len(second))):
                found = stats.compare(first, second)
                self.assertEqual(found["runs"], [len(first), len(second)])
                self.assertIsNotNone(found["ratio"])
                self.assertGreater(found["standard_error"], 0)
                self.assertGreater(found["degrees_of_freedom"], 0)
                self.assert_no_interval(found)
        # One value on a side: a ratio, and nothing to say about its error.
        for first, second in (([5], [10]), ([5], [10, 11, 12]), ([10, 11, 12], [5])):
            with self.subTest(runs=(len(first), len(second))):
                found = stats.compare(first, second)
                self.assertIsNotNone(found["ratio"])
                self.assertIn(None, found["log_variances"])
                self.assertIsNone(found["standard_error"])
                self.assertIsNone(found["degrees_of_freedom"])
                self.assert_no_interval(found)
        self.assertAlmostEqual(stats.compare([5], [10])["ratio"], 2)
        self.assertEqual(stats.compare(ten, ten)["reading"], "no_difference")  # three or more: an interval

    def test_a_side_without_a_value_leaves_no_ratio(self):
        found = stats.compare([], [3, 4, 5])
        self.assertEqual(found["runs"], [0, 3])
        self.assertEqual((found["ratio"], found["log_ratio"]), (None, None))
        self.assertIsNone(found["geometric_means"][0])
        self.assertAlmostEqual(found["geometric_means"][1], 60 ** (1 / 3))
        self.assertIsNone(found["log_variances"][0])
        self.assertGreater(found["log_variances"][1], 0)
        self.assertEqual((found["standard_error"], found["degrees_of_freedom"]), (None, None))
        self.assert_no_interval(found)
        self.assertEqual(stats.compare([], [])["geometric_means"], [None, None])

    def test_a_value_that_is_not_positive_leaves_no_ratio(self):
        for bad in (0, -5, 0.0, math.nan, math.inf):
            for found in (stats.compare([100, bad, 120], [90, 95, 99]),
                          stats.compare([90, 95, 99], [bad, 100, 120])):
                with self.subTest(bad=bad):
                    self.assertEqual(found["runs"], [3, 3])
                    self.assertEqual((found["ratio"], found["log_ratio"]), (None, None))
                    self.assertEqual(sum(mean is None for mean in found["geometric_means"]), 1)
                    self.assertEqual(sum(variance is None for variance in found["log_variances"]), 1)
                    self.assertEqual((found["standard_error"], found["degrees_of_freedom"]), (None, None))
                    self.assert_no_interval(found)

    def test_swapping_the_sides_inverts_the_ratio_and_its_interval(self):
        one, other = stats.compare(ORIGINAL, CANDIDATE), stats.compare(CANDIDATE, ORIGINAL)
        self.assertAlmostEqual(one["ratio"] * other["ratio"], 1)
        self.assertAlmostEqual(one["low"] * other["high"], 1)
        self.assertAlmostEqual(one["high"] * other["low"], 1)
        clear = stats.compare([100, 104, 98, 101], [60, 61, 59, 62])
        self.assertEqual(clear["reading"], "lower")
        self.assertLess(clear["high"], 0.7)
        self.assertEqual(stats.compare([60, 61, 59, 62], [100, 104, 98, 101])["reading"], "higher")

    def test_the_unit_of_the_cost_does_not_matter(self):
        found = stats.compare(ORIGINAL, CANDIDATE)
        scaled = stats.compare([value / 1000 for value in ORIGINAL], [value / 1000 for value in CANDIDATE])
        for name in ("ratio", "low", "high", "standard_error", "degrees_of_freedom"):
            self.assertAlmostEqual(scaled[name], found[name], places=9)

    def test_a_higher_level_widens_the_interval_and_a_level_outside_0_to_1_is_refused(self):
        found = [stats.compare(ORIGINAL, CANDIDATE, level) for level in (0.8, 0.9, 0.95, 0.99)]
        self.assertEqual(found[2], stats.compare(ORIGINAL, CANDIDATE))
        self.assertEqual(found[2], stats.compare(ORIGINAL, CANDIDATE, stats.LEVEL))
        for narrow, wide in zip(found, found[1:]):
            self.assertLess(wide["low"], narrow["low"])
            self.assertGreater(wide["high"], narrow["high"])
            self.assertEqual(wide["ratio"], narrow["ratio"])
        for level in (0, 1, -0.5, 1.5):
            with self.subTest(level=level), self.assertRaises(ValueError):
                stats.compare(ORIGINAL, CANDIDATE, level)

    def test_the_interval_covers_the_true_ratio_about_as_often_as_its_level(self):
        # Lognormal costs with a log spread of 0.33, the second side at 0.8 of the first.
        rng = random.Random(8)
        for runs in (3, 10):
            covered = 0
            for _ in range(4000):
                first = [300000 * rng.lognormvariate(0, 0.33) for _ in range(runs)]
                second = [240000 * rng.lognormvariate(0, 0.33) for _ in range(runs)]
                found = stats.compare(first, second)
                covered += found["low"] <= 0.8 <= found["high"]
            with self.subTest(runs=runs):
                self.assertGreaterEqual(covered / 4000, 0.93)
                self.assertLessEqual(covered / 4000, 0.98)


class ReadingTests(unittest.TestCase):
    def test_an_interval_reads_by_where_it_lies_against_one(self):
        self.assertEqual(stats.reading(0.5, 0.9), "lower")
        self.assertEqual(stats.reading(1.1, 2.0), "higher")
        self.assertEqual(stats.reading(0.8, 1.3), "no_difference")

    def test_an_end_at_exactly_one_reaches_it(self):
        self.assertEqual(stats.reading(0.7, 1.0), "no_difference")
        self.assertEqual(stats.reading(1.0, 1.4), "no_difference")
        self.assertEqual(stats.reading(1.0, 1.0), "no_difference")
        self.assertEqual(stats.reading(1, 1), "no_difference")
        self.assertEqual(stats.reading(0.7, math.nextafter(1.0, 0.0)), "lower")
        self.assertEqual(stats.reading(math.nextafter(1.0, 2.0), 1.4), "higher")

    def test_no_interval_reads_as_nothing(self):
        for low, high in ((None, None), (None, 1.2), (0.8, None)):
            self.assertIsNone(stats.reading(low, high))


class GeometricMeanTests(unittest.TestCase):
    def test_the_mean_is_taken_on_the_log_scale(self):
        self.assertAlmostEqual(stats.geometric_mean([2, 8]), 4)
        self.assertAlmostEqual(stats.geometric_mean((1, 10, 100)), 10)
        self.assertAlmostEqual(stats.geometric_mean(value for value in (7.5,)), 7.5)

    def test_no_value_or_one_that_is_not_positive_leaves_no_mean(self):
        for values in ([], [3, 0], [3, -1], [0.0], [3, math.nan]):
            with self.subTest(values=values):
                self.assertIsNone(stats.geometric_mean(values))


class CombineTests(unittest.TestCase):
    def test_one_task_combined_is_that_task(self):
        tasks = (stats.compare(ORIGINAL, CANDIDATE), stats.compare(powers(0, 1, 2), powers(0, 2, 4, 5)),
                 stats.compare([100, 100, 100], [50, 50, 50]), stats.compare(powers(0, 1), powers(1, 2, 3)))
        for task in tasks:
            with self.subTest(task=task):
                found = stats.combine([task])
                self.assertEqual(set(found), COMBINED)
                self.assertEqual(found["tasks"], 1)
                self.assertEqual({name: found[name] for name in COMBINED - {"tasks"}},
                                 {name: task[name] for name in COMBINED - {"tasks"}})

    def test_two_identical_tasks_keep_the_ratio_and_narrow_the_interval(self):
        task = stats.compare(ORIGINAL, CANDIDATE)
        found = stats.combine([task, task])
        self.assertEqual(found["tasks"], 2)
        self.assertAlmostEqual(found["ratio"], task["ratio"], places=12)
        self.assertAlmostEqual(found["standard_error"], task["standard_error"] / math.sqrt(2))
        self.assertAlmostEqual(found["degrees_of_freedom"], 2 * task["degrees_of_freedom"])
        self.assertGreater(found["low"], task["low"])
        self.assertLess(found["high"], task["high"])
        self.assertLess(found["low"], found["ratio"])
        self.assertGreater(found["high"], found["ratio"])

    def test_two_tasks_give_the_mean_the_error_and_the_degrees_of_freedom_worked_out_by_hand(self):
        # Task one, logs 0, 1, 2 against 1, 2, 3: log ratio 1, side terms 1/3 and 1/3.
        # Task two, logs 0, 2, 4 against 1, 2, 3: log ratio 0, side terms 4/3 and 1/3.
        # Together: mean log ratio 1/2, variance of that mean (2/3 + 5/3) / 2^2, and over the four
        # sides (7/3)^2 / ((1/9 + 1/9 + 16/9 + 1/9) / 2) = 98/19 degrees of freedom, where Student's
        # t has 2.5470926 (between the table's 2.571 for 5 and 2.447 for 6).
        found = stats.combine([stats.compare(powers(0, 1, 2), powers(1, 2, 3)),
                               stats.compare(powers(0, 2, 4), powers(1, 2, 3))])
        self.assertEqual(found["tasks"], 2)
        self.assertAlmostEqual(found["log_ratio"], 0.5)
        self.assertAlmostEqual(found["ratio"], math.exp(0.5))
        self.assertAlmostEqual(found["standard_error"], math.sqrt(7 / 3) / 2)
        self.assertAlmostEqual(found["degrees_of_freedom"], 98 / 19)
        self.assertAlmostEqual(math.log(found["low"]), 0.5 - 2.5470926 * math.sqrt(7 / 3) / 2, places=6)
        self.assertAlmostEqual(math.log(found["high"]), 0.5 + 2.5470926 * math.sqrt(7 / 3) / 2, places=6)
        self.assertEqual(found["reading"], "no_difference")

    def test_every_task_has_the_same_weight_whatever_it_costs_or_how_often_it_ran(self):
        halved, doubled = stats.compare([1000, 1000, 1000], [500, 500, 500]), stats.compare([8] * 9, [16] * 9)
        found = stats.combine([halved, doubled])
        self.assertAlmostEqual(found["ratio"], 1)
        self.assertEqual((found["standard_error"], found["degrees_of_freedom"]), (0.0, None))
        self.assertEqual((found["low"], found["high"]), (found["ratio"], found["ratio"]))
        # A task without spread adds nothing to the error, and halves it as one of two tasks.
        spread = stats.compare(ORIGINAL, CANDIDATE)
        found = stats.combine([halved, spread])
        self.assertAlmostEqual(found["standard_error"], spread["standard_error"] / 2)
        self.assertAlmostEqual(found["degrees_of_freedom"], spread["degrees_of_freedom"])

    def test_a_task_without_a_ratio_is_left_out(self):
        task = stats.compare(ORIGINAL, CANDIDATE)
        for missing in (stats.compare([], CANDIDATE), stats.compare(ORIGINAL, [0, 5, 9])):
            self.assertEqual(stats.combine([missing, task, missing]), stats.combine([task]))
            self.assertEqual(stats.combine([missing]), stats.combine([]))
        self.assertEqual(stats.combine([]), {"tasks": 0, **dict.fromkeys(COMBINED - {"tasks"})})

    def test_the_interval_is_withheld_when_a_task_has_fewer_than_three_runs_on_a_side(self):
        full, short = stats.compare(ORIGINAL, CANDIDATE), stats.compare(powers(0, 1), powers(1, 2, 3))
        found = stats.combine([full, short])
        self.assertEqual(found["tasks"], 2)
        self.assertAlmostEqual(found["log_ratio"], (full["log_ratio"] + short["log_ratio"]) / 2)
        self.assertAlmostEqual(found["standard_error"],
                               math.hypot(full["standard_error"], short["standard_error"]) / 2)
        self.assertGreater(found["degrees_of_freedom"], 0)
        self.assertEqual((found["low"], found["high"], found["reading"]), (None, None, None))
        # A task with one run on a side has no error of its own: the mean is all there is.
        found = stats.combine([full, stats.compare([5], [10, 11, 12])])
        self.assertIsNotNone(found["ratio"])
        self.assertEqual((found["standard_error"], found["degrees_of_freedom"]), (None, None))
        self.assertEqual((found["low"], found["high"], found["reading"]), (None, None, None))

    def test_a_higher_level_widens_the_interval_and_a_level_outside_0_to_1_is_refused(self):
        tasks = [stats.compare(ORIGINAL, CANDIDATE), stats.compare(powers(0, 1, 2), powers(1, 2, 3))]
        usual, wide = stats.combine(tasks), stats.combine(tasks, 0.99)
        self.assertLess(wide["low"], usual["low"])
        self.assertGreater(wide["high"], usual["high"])
        for level in (0, 1, 2):
            with self.subTest(level=level), self.assertRaises(ValueError):
                stats.combine(tasks, level)


class PooledVarianceTests(unittest.TestCase):
    def test_sides_are_pooled_by_their_degrees_of_freedom(self):
        # Variance 1 (logs 0, 1, 2) and variance 4 (logs 0, 2, 4), two degrees of freedom each.
        self.assertAlmostEqual(stats.pooled_variance([powers(0, 1, 2), powers(0, 2, 4)]), (2 * 1 + 2 * 4) / 4)
        # Variance 2 with one degree of freedom (logs 0, 2) and variance 1 with two.
        self.assertAlmostEqual(stats.pooled_variance([powers(0, 2), powers(0, 1, 2)]), (1 * 2 + 2 * 1) / 3)
        found = stats.compare(ORIGINAL, CANDIDATE)
        self.assertAlmostEqual(stats.pooled_variance([ORIGINAL, CANDIDATE]), sum(found["log_variances"]) / 2)

    def test_a_difference_between_the_sides_is_not_spread(self):
        self.assertAlmostEqual(stats.pooled_variance([powers(0, 1, 2), powers(5, 6, 7)]), 1)

    def test_a_side_with_one_value_says_nothing_about_spread(self):
        self.assertAlmostEqual(stats.pooled_variance([powers(0, 1, 2), [7]]), 1)
        self.assertAlmostEqual(stats.pooled_variance(iter([iter(powers(0, 1, 2)), iter([7])])), 1)
        for samples in ([], [[7]], [[7], [9]]):
            with self.subTest(samples=samples):
                self.assertIsNone(stats.pooled_variance(samples))

    def test_a_task_without_a_ratio_has_no_variance_to_plan_with(self):
        # compare() has no ratio where a side has no value or one that is not positive, so such a
        # task is in no combined figure; with a variance it would still count among the tasks
        # the runs are planned for.
        for first, second in ((powers(0, 1, 2), []), ([1, 0, math.exp(2)], powers(0, 1, 2)),
                              (powers(0, 1, 2), [5, -3, 7]), ([math.nan, 2, 3], powers(0, 1, 2))):
            with self.subTest(first=first, second=second):
                self.assertIsNone(stats.compare(first, second)["ratio"])
                self.assertIsNone(stats.pooled_variance([first, second]))
                self.assertIsNone(stats.pooled_variance([second, first]))


class DetectableSavingTests(unittest.TestCase):
    def test_one_task_at_three_runs_follows_the_rule(self):
        # One task has two sides that carry the spread, so at 3 runs (f = 2) the interval has on
        # average 2 * (2 * 2 + 2) / (2 + 2) = 3 degrees of freedom, where the table has 3.182446.
        # Standard errors the saving must lie out: 3.182446 * (1 - 1/12) + 0.841621 *
        # sqrt(1 + 3.182446^2 / 6) = 2.917242 + 0.841621 * 1.639510 = 4.297089 (the normal figure
        # is 1.959964 + 0.841621 = 2.801585). One standard error is sqrt(2 * 0.15 / 3) = 0.316228,
        # so the log of the ratio must reach -1.358859: a saving of 1 - exp(-1.358859).
        self.assertAlmostEqual(stats.detectable_saving([0.15], 3), 0.743046, places=6)
        self.assertIs(type(stats.detectable_saving([0.15], 3)), float)

    def test_three_tasks_alike_see_a_smaller_saving(self):
        # Six sides: 2 * (2 * 6 + 2) / 4 = 7 degrees of freedom, where the table has 2.364624.
        # 2.364624 * (1 - 1/28) + 0.841621 * sqrt(1 + 2.364624^2 / 14) = 2.280173 + 0.841621 *
        # 1.182958 = 3.275776 standard errors of sqrt(2 * 0.15 / 3 / 3) = 0.182574 each: 0.598072.
        self.assertAlmostEqual(stats.detectable_saving([0.15] * 3, 3), 0.450129, places=6)
        self.assertAlmostEqual(stats.detectable_saving([0.15, None, 0.15, 0.15], 3), 0.450129, places=6)

    def test_tasks_of_unequal_spread_count_for_fewer_sides(self):
        # Variances 0.4, 0.1 and 0.1 are shares of 2/3, 1/6 and 1/6, the sum of their squares is
        # 1/2 and so 2 / (1/2) = 4 sides carry the spread, as of two tasks alike: 2 * (2 * 4 + 2)
        # / 4 = 5 degrees of freedom, where the table has 2.570582. 2.570582 * (1 - 1/20) +
        # 0.841621 * sqrt(1 + 2.570582^2 / 10) = 2.442053 + 0.841621 * 1.288716 = 3.526664
        # standard errors of sqrt(2 * 0.6 / 3) / 3 = 0.210819 each: 0.743486.
        self.assertAlmostEqual(stats.detectable_saving([0.4, 0.1, 0.1], 3), 0.524546, places=6)
        # Three tasks of 0.2 each have the same error and the 7 degrees of freedom of six sides:
        # 3.275776 * 0.210819 = 0.690596.
        self.assertAlmostEqual(stats.detectable_saving([0.2, 0.2, 0.2], 3), 1 - math.exp(-0.690596), places=5)
        # A task without any spread adds no side: the 3 degrees of freedom and 4.297089 standard
        # errors of one task, each of them sqrt(2 * 0.6 / 3) / 2.
        alone = 1 - math.exp(-4.297089 * math.sqrt(0.4) / 2)
        self.assertAlmostEqual(stats.detectable_saving([0.6, 0.0], 3), alone, places=5)

    def test_many_runs_come_to_the_normal_figure(self):
        # The rule's standard errors fall towards z(0.975) + z(0.80) = 2.801585 as the runs grow.
        for runs, places in ((1000, 3), (100000, 5)):
            normal = 1 - math.exp(-2.801585 * math.sqrt(2 * 0.15 / runs))
            self.assertAlmostEqual(stats.detectable_saving([0.15], runs), normal, places=places)
            self.assertGreater(stats.detectable_saving([0.15], runs), normal)

    def test_more_runs_more_tasks_less_power_and_a_lower_level_see_a_smaller_saving(self):
        by_runs = [stats.detectable_saving([0.15], runs) for runs in range(3, 60)]
        self.assertEqual(by_runs, sorted(set(by_runs), reverse=True))
        by_tasks = [stats.detectable_saving([0.15] * tasks, 5) for tasks in range(1, 12)]
        self.assertEqual(by_tasks, sorted(set(by_tasks), reverse=True))
        usual = stats.detectable_saving([0.15], 10)
        self.assertEqual(usual, stats.detectable_saving([0.15], 10, stats.POWER, stats.LEVEL))
        self.assertLess(stats.detectable_saving([0.15], 10, power=0.5), usual)
        self.assertGreater(stats.detectable_saving([0.15], 10, power=0.9), usual)
        self.assertLess(stats.detectable_saving([0.15], 10, level=0.9), usual)
        self.assertGreater(stats.detectable_saving([0.15], 10, level=0.99), usual)

    def test_nothing_is_seen_without_a_variance_or_below_the_runs_an_interval_needs(self):
        self.assertIsNone(stats.detectable_saving([], 10))
        self.assertIsNone(stats.detectable_saving([None, None], 10))
        for runs in (0, 1, 2):
            self.assertIsNone(stats.detectable_saving([0.15], runs))
        self.assertEqual(stats.detectable_saving([0.0], 3), 0.0)  # no spread: any saving is seen
        for refused in ({"power": 0}, {"power": 1}, {"power": 1.5}, {"level": 0}, {"level": 1}):
            with self.subTest(refused=refused), self.assertRaisesRegex(ValueError, "lies between 0 and 1"):
                stats.detectable_saving([0.15], 10, **refused)

    def test_the_table_of_the_real_task(self):
        # The saving seen with 80% power at 3, 10, 20 and 40 runs a side, at the pooled log
        # variance 0.148685 of the real task (a spread of 0.39).
        variance = stats.pooled_variance([ORIGINAL, CANDIDATE])
        found = [stats.detectable_saving([variance], runs) for runs in (3, 10, 20, 40)]
        for saving, expected in zip(found, (0.741508, 0.401946, 0.296047, 0.217033)):
            self.assertAlmostEqual(saving, expected, places=6)
        # As a table shows them, the smallest whole percentage that is seen: one percent less is not.
        self.assertEqual([math.ceil(saving * 100) for saving in found], [75, 41, 30, 22])
        for runs, percent in zip((3, 10, 20, 40), (75, 41, 30, 22)):
            needed = stats.runs_needed([variance], differences=(percent / 100, (percent - 1) / 100))["runs"]
            self.assertLessEqual(needed[str(percent)], runs)
            self.assertGreater(needed[str(percent - 1)], runs)


class RunsNeededTests(unittest.TestCase):
    def assert_fewest(self, variances, found, **settings):
        """The runs are the fewest at which each saving is seen: one run fewer sees only a larger one."""
        for percent, runs in found["runs"].items():
            saving = float(percent) / 100
            self.assertLessEqual(stats.detectable_saving(variances, runs, **settings), saving)
            if runs > stats.MIN_RUNS:
                self.assertGreater(stats.detectable_saving(variances, runs - 1, **settings), saving)

    def test_one_task_follows_the_rule(self):
        # A saving of 30% is ln(0.7) = -0.356675 on the log scale, with the variance 0.15.
        # 19 runs: 18 * (18 * 2 + 2) / 20 = 34.2 degrees of freedom, where Student's t has 2.031807;
        #   2.031807 * (1 - 1/136.8) + 0.841621 * sqrt(1 + 2.031807^2 / 68.4) = 2.883601 standard
        #   errors of sqrt(0.3 / 19) = 0.125656 each: 0.362342, further out than the saving.
        # 20 runs: 19 * 40 / 21 = 36.19 degrees of freedom, 2.027723; 2.878912 standard errors of
        #   sqrt(0.3 / 20) = 0.122474 each: 0.352593, within reach.
        # For many runs the rule comes to the normal figure and z(0.975)^2 / 4 = 0.96 more:
        # 212.1 and 47.3 (2 * 7.848880 * 0.15 / ln(1 - d)^2) become 213.1 and 48.2.
        found = stats.runs_needed([0.15])
        self.assertEqual(set(found), {"spread", "runs"})
        self.assertEqual(found["runs"], {"10": 214, "20": 49, "30": 20})
        self.assertAlmostEqual(found["spread"], math.sqrt(0.15))
        self.assert_fewest([0.15], found)

    def test_more_tasks_need_fewer_runs_each(self):
        # Four tasks of that spread, 30%: 5 runs give 4 * (4 * 8 + 2) / 6 = 22.67 degrees of
        # freedom (2.070342) and 2.928018 standard errors of sqrt(2 * 0.6 / 5) / 4 = 0.122474 each,
        # 0.358608 and just out of reach; 6 runs give 30 (2.042272) and 2.895636 * 0.111803 = 0.323742.
        found = stats.runs_needed([0.15] * 4)
        self.assertEqual(found["runs"], {"10": 54, "20": 13, "30": 6})
        self.assertAlmostEqual(found["spread"], math.sqrt(0.15))
        self.assert_fewest([0.15] * 4, found)
        # Tasks count by the mean of their variances, one without a variance is passed over, and
        # variances of 0.04 and 0.02 (shares 2/3 and 1/3) carry the spread on 2 / (5/9) = 3.6 sides.
        # 30%: 3 runs give 2 * (2 * 3.6 + 2) / 4 = 4.6 degrees of freedom (2.639292) and 3.611487
        # standard errors of sqrt(2 * 0.06 / 3) / 2 = 0.1 each, 0.361149 and out of reach; 4 runs
        # give 7.68 (2.322836) and 3.225560 * 0.086603 = 0.279342.
        found = stats.runs_needed([0.04, None, 0.02])
        self.assertEqual(found["runs"], {"10": 22, "20": 6, "30": 4})
        self.assertAlmostEqual(found["spread"], math.sqrt(0.03))
        self.assert_fewest([0.04, 0.02], found)

    def test_never_fewer_runs_than_an_interval_needs(self):
        self.assertEqual(stats.runs_needed([1e-6])["runs"], {"10": 3, "20": 3, "30": 3})
        self.assertEqual(stats.runs_needed([0.0]), {"spread": 0.0, "runs": {"10": 3, "20": 3, "30": 3}})
        self.assertEqual(stats.MIN_RUNS, 3)

    def test_nothing_is_said_without_a_variance(self):
        self.assertIsNone(stats.runs_needed([]))
        self.assertIsNone(stats.runs_needed([None, None]))

    def test_the_spread_of_the_real_task_asks_for_some_two_hundred_runs_to_see_a_tenth(self):
        # Pooled log variance 0.148685, a spread of 0.39. The normal figures 210.3, 46.9 and 18.3
        # (2 * 7.848880 * 0.148685 / ln(1 - d)^2) and 0.96 more: 211.2, 47.8 and 19.3.
        variance = stats.pooled_variance([ORIGINAL, CANDIDATE])
        found = stats.runs_needed([variance])
        self.assertEqual(round(found["spread"], 2), 0.39)
        self.assertEqual(found["runs"], {"10": 212, "20": 48, "30": 20})
        self.assert_fewest([variance], found)

    def test_other_differences_power_and_level_are_planned_for_alike(self):
        # z(0.995) + z(0.90) = 2.575829 + 1.281552 = 3.857381, squared 14.879388; twice that times
        # 0.15 is 4.463816, over ln(0.95)^2 = 0.002631 it is 1696.6, and z(0.995)^2 / 4 = 1.66 more
        # is 1698.3. A difference that is no whole percentage keeps its own name.
        settings = {"power": 0.9, "level": 0.99}
        found = stats.runs_needed([0.15], differences=(0.05, 0.5, 0.104, 0.005), **settings)
        self.assertEqual(found["runs"], {"5": 1699, "50": 12, "10.4": 372, "0.5": 177662})
        self.assert_fewest([0.15], found, **settings)
        self.assertGreater(stats.runs_needed([0.15], power=0.9)["runs"]["10"], 214)
        usual = stats.runs_needed([0.15], stats.DIFFERENCES, stats.POWER, stats.LEVEL)
        self.assertEqual(usual, stats.runs_needed([0.15]))
        for refused in ({"differences": (0.1, 0)}, {"differences": (1,)}, {"differences": (-0.2,)},
                        {"power": 1}, {"power": 0}, {"level": 1}, {"level": 0}):
            with self.subTest(refused=refused), self.assertRaisesRegex(ValueError, "lies between 0 and 1"):
                stats.runs_needed([0.15], **refused)


class PlanningSimulationTests(unittest.TestCase):
    """The planning figures against what the module's own interval reads from simulated studies."""

    def test_a_detectable_saving_is_read_as_one_about_as_often_as_planned(self):
        rng = random.Random(5)
        for tasks, runs, studies in ((1, 3, 4000), (1, 5, 4000), (1, 10, 3500), (1, 20, 3000), (1, 40, 2500),
                                     (3, 3, 3000), (3, 10, 2500), (3, 40, 1500)):
            saving = stats.detectable_saving([0.15] * tasks, runs)
            seen = read_as_lower(rng, [0.15] * tasks, runs, saving, studies)
            with self.subTest(tasks=tasks, runs=runs):
                self.assertGreaterEqual(seen, 0.78)
                self.assertLessEqual(seen, 0.83)

    def test_the_runs_planned_reach_the_power_where_the_normal_figure_fell_short(self):
        # A spread of 0.2 and a saving of 30%: the normal distribution plans 2 * 7.848880 * 0.04 /
        # ln(0.7)^2 = 4.94, so 5 runs a side, where the interval reads the saving in two studies of
        # three; the rule plans 7.
        rng = random.Random(6)
        self.assertEqual(stats.runs_needed([0.04])["runs"]["30"], 7)
        self.assertGreaterEqual(read_as_lower(rng, [0.04], 7, 0.30, 2500), 0.80)
        self.assertLess(read_as_lower(rng, [0.04], 5, 0.30, 2500), 0.72)

    def test_tasks_of_unequal_spread_are_planned_by_the_sides_that_carry_it(self):
        rng = random.Random(7)
        unequal = [0.3, 0.03, 0.03]
        seen = read_as_lower(rng, unequal, 3, stats.detectable_saving(unequal, 3), 1500)
        self.assertGreaterEqual(seen, 0.78)
        self.assertLessEqual(seen, 0.85)
        # Planned as if the three tasks varied alike, the same studies would fall well short.
        alike = stats.detectable_saving([0.12] * 3, 3)
        self.assertLess(read_as_lower(rng, unequal, 3, alike, 1500), 0.75)


class WeightTests(unittest.TestCase):
    def test_without_a_value_the_weights_are_a_copy_of_the_defaults(self):
        found = stats.weights()
        self.assertEqual(found, {"uncached_input": 1.0, "cached_input": 0.1,
                                 "cache_write": 1.25, "output": 5.0})
        self.assertEqual(tuple(found), stats.CATEGORIES)
        found["output"] = 99
        self.assertEqual(stats.weights(None)["output"], 5.0)
        self.assertEqual(stats.DEFAULT_WEIGHTS["output"], 5.0)

    def test_a_named_category_replaces_its_default_and_the_others_keep_theirs(self):
        found = stats.weights({"output": 4, "cached_input": 0})
        self.assertEqual(found, {"uncached_input": 1.0, "cached_input": 0.0,
                                 "cache_write": 1.25, "output": 4.0})
        self.assertEqual(tuple(found), stats.CATEGORIES)
        self.assertEqual({type(value) for value in found.values()}, {float})
        self.assertEqual(stats.weights({}), stats.DEFAULT_WEIGHTS)
        self.assertEqual(stats.weights(stats.weights({"cache_write": 2.5}))["cache_write"], 2.5)
        self.assertEqual(str(stats.weights({"output": -0.0})["output"]), "0.0")  # not "-0.0"

    def test_a_weight_no_cost_can_be_built_on_is_refused_with_its_reason(self):
        refused = (({"reasoning": 2}, "Unknown token category.*reasoning"),
                   ({"output": True}, "output must be a number"),
                   ({"output": "5"}, "output must be a number"),
                   ({"output": None}, "output must be a number"),
                   ({"cached_input": math.nan}, "cached_input must be a finite number"),
                   ({"cached_input": math.inf}, "cached_input must be a finite number"),
                   ({"cached_input": 10 ** 400}, "cached_input must be a finite number"),
                   ({"cache_write": -1}, "cache_write must not be negative"),
                   ({"cache_write": -0.5, "output": 1}, "cache_write must not be negative"),
                   (dict.fromkeys(stats.CATEGORIES, 0), "weight above zero"),
                   ([("output", 5)], "must be a mapping"),
                   (5, "must be a mapping"))
        for value, reason in refused:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, reason):
                stats.weights(value)
        self.assertEqual(stats.DEFAULT_WEIGHTS, stats.weights())

    def test_the_default_weights_turn_a_run_into_one_number(self):
        # 1000 * 1 + 9000 * 0.1 + 400 * 1.25 + 300 * 5 = 1000 + 900 + 500 + 1500
        found = stats.weighted_tokens(RUN, stats.weights())
        self.assertEqual(found, 3900.0)
        self.assertIs(type(found), float)

    def test_other_weights_weigh_the_same_run_anew(self):
        # 1000 * 1 + 9000 * 0 + 400 * 1 + 300 * 3 = 1000 + 0 + 400 + 900
        other = stats.weights({"cached_input": 0, "cache_write": 1, "output": 3})
        self.assertEqual(stats.weighted_tokens(RUN, other), 2300.0)
        # Every token alike: 1000 + 9000 + 400 + 300.
        self.assertEqual(stats.weighted_tokens(RUN, dict.fromkeys(stats.CATEGORIES, 1.0)), 10700.0)
        self.assertEqual(stats.weighted_tokens(RUN, stats.weights()), 3900.0)  # the run itself is as it was

    def test_a_category_a_run_does_not_name_counts_zero(self):
        self.assertEqual(stats.weighted_tokens({"output": 10, "reasoning": 7}, stats.weights()), 50.0)
        found = stats.weighted_tokens({}, stats.weights())
        self.assertEqual(found, 0.0)
        self.assertIs(type(found), float)


if __name__ == "__main__":
    unittest.main()
