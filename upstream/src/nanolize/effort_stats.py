# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The statistics of a task-effort report: what one side of a task costs against the other.

A run's cost is one number, its token categories each times a weight. The costs of repeated runs
are skewed and differ by factors rather than by amounts, so they are compared on the log scale: a
side's typical cost is its geometric mean, two sides are compared by the ratio of those means, and
the ratio comes with an interval that says how far so few runs can be trusted (Welch's t interval
on the logs, which does not assume that both sides vary alike). How many runs a difference needs,
and which difference a number of runs can show, is planned for that same interval. Nothing here is
rounded: the report rounds what it shows.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import statistics
import sys

CATEGORIES = ("uncached_input", "cached_input", "cache_write", "output")
# One token of each category, counted in uncached input tokens.
DEFAULT_WEIGHTS = {"uncached_input": 1.0, "cached_input": 0.1, "cache_write": 1.25, "output": 5.0}
LEVEL = 0.95  # confidence level of every interval
MIN_RUNS = 3  # no interval below this many valid runs on a side
DIFFERENCES = (0.10, 0.20, 0.30)  # the savings runs_needed() plans for
POWER = 0.80  # the chance of seeing a saving that runs_needed() and detectable_saving() plan for

_NORMAL = statistics.NormalDist()
# Beyond this many degrees of freedom Student's t is the normal distribution to seven decimals
# (its quantile, which keeps the first correction for df, to more), and the difference of
# log-gammas below would begin to lose its own.
_NORMAL_BEYOND = 1e7
# log t of the smallest and the largest quantile looked for: below 4e-18 the tail is one half to
# the last digit of a float, and e^709 is about the largest float there is.
_LOG_T = (-40.0, 709.0)


def weights(value=None) -> dict[str, float]:
    """The weight of every token category. A caller names only the categories it weighs
    differently. A weight a cost cannot be built on is refused, not repaired: an unknown category,
    anything but a finite number at or above zero, or no weight above zero at all."""
    if value is None:
        return dict(DEFAULT_WEIGHTS)
    if not isinstance(value, Mapping):
        raise ValueError("Token weights must be a mapping from a token category to a number")
    unknown = [str(name) for name in value if name not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unknown token category in the weights: {', '.join(unknown)}"
                         f" (the categories are {', '.join(CATEGORIES)})")
    result = dict(DEFAULT_WEIGHTS)
    for name, weight in value.items():
        # True and False are numbers to Python; as a weight they are a mistake.
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"The weight of {name} must be a number, not {weight!r}")
        if not abs(weight) <= sys.float_info.max:
            raise ValueError(f"The weight of {name} must be a finite number, not {weight!r}")
        if weight < 0:
            raise ValueError(f"The weight of {name} must not be negative: {weight!r}")
        result[name] = float(weight) + 0.0  # a weight of -0.0 is the zero it says
    if not any(result.values()):
        raise ValueError("At least one token category needs a weight above zero")
    return result


def weighted_tokens(categories, weights) -> float:
    """One run's cost as one number: each category's tokens times its weight, so that runs which
    split their tokens differently can be compared. A category the run does not name counts zero."""
    return math.fsum(categories.get(name, 0) * weights[name] for name in CATEGORIES)


def _beta_fraction(a, b, x):
    """The continued fraction of the incomplete beta function (modified Lentz). Called with x
    below (a + 1) / (a + b + 2), where a few dozen terms settle it for every df up to the limit."""
    floor = 1e-300  # a denominator that passes through zero is moved off it, never divided by
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > floor else floor)
    value = d
    for m in range(1, 1000):
        for term in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + term * d
            d = 1.0 / (d if abs(d) > floor else floor)
            c = 1.0 + term / c
            c = c if abs(c) > floor else floor
            value *= d * c
        if abs(d * c - 1.0) < 1e-14:
            return value
    raise ArithmeticError("The incomplete beta fraction did not settle")


def _log_beta(df):
    """ln B(df / 2, 1 / 2), the constant of Student's density; it depends on df alone."""
    return math.lgamma(df / 2) + math.lgamma(0.5) - math.lgamma(df / 2 + 0.5)


def _tail(t, df, log_beta):
    """(the chance of a value above t, t times the density at t) for t >= 0 and df up to the limit.

    The far tail is computed as itself and the middle as what it leaves of one half, each from the
    side where the fraction settles fast, so a small tail is never the difference of two numbers
    near one half and a small t never disappears into one."""
    ratio = t * t / df
    if ratio == 0:
        return 0.5, 0.0
    a = df / 2
    if ratio == math.inf:  # t^2 / df is past the largest float: the tail's leading term, from logs
        front = math.exp(a * (math.log(df) - 2 * math.log(t)) - log_beta)
        return 0.5 * front / a, front
    # x^a * (1 - x)^(1/2) / B(a, 1/2) with x = df / (df + t^2): the factor both forms share, and
    # exactly t times the density.
    front = math.exp(-a * math.log1p(ratio) - 0.5 * math.log1p(1 / ratio) - log_beta)
    if ratio * (a + 1) > 1.5:  # the same as x < (a + 1) / (a + b + 2), without rounding x to 1
        return 0.5 * front * _beta_fraction(a, 0.5, 1 / (1 + ratio)) / a, front
    return 0.5 - front * _beta_fraction(0.5, a, ratio / (1 + ratio)), front


def t_cdf(t, df) -> float:
    """The chance that Student's t with `df` degrees of freedom is at or below `t`. `df` need not
    be whole: the degrees of freedom of an interval over unequal spreads rarely are."""
    if not df > 0 or math.isnan(t):
        raise ValueError(f"Student's t needs a number and a df above 0, not {t!r} and {df!r}")
    if df > _NORMAL_BEYOND:
        tail = 0.5 * math.erfc(abs(t) / math.sqrt(2))  # the normal tail, as itself here too
    else:
        tail = _tail(abs(t), df, _log_beta(df))[0]
    return 1.0 - tail if t > 0 else tail


def t_quantile(p, df) -> float:
    """The value Student's t with `df` degrees of freedom stays below with probability `p`: how
    many standard errors an interval reaches to each side. The fewer the runs behind `df`, the
    further it reaches, which is what keeps an interval from three runs honest."""
    if not 0 < p < 1 or not df > 0:
        raise ValueError(f"A t quantile needs 0 < p < 1 and a df above 0, not {p!r} and {df!r}")
    if p == 0.5:
        return 0.0
    # Solved for the smaller of the two tails, so that both halves give the same digits.
    tail = p if p < 0.5 else 1.0 - p
    point = -_NORMAL.inv_cdf(tail)
    point += (point ** 3 + point) / (4 * df)  # the normal quantile with its first correction for df
    if df <= _NORMAL_BEYOND:
        point = _tail_point(tail, df, point)
    return -point if p < 0.5 else point


def _tail_point(tail, df, start):
    """The t above zero that has the chance `tail` (below one half) of a value beyond it; infinite
    when no float is that large.

    Newton's method on log(tail) against log(t): that curve is a straight line wherever the tail
    falls as a power of t, where a step on the plain curve would crawl. The answer is kept between
    the nearest points known to lie on either side of it, and a step that would leave them is
    replaced by the step to their middle, so a poor start cannot send the search astray."""
    log_beta = _log_beta(df)
    low, high = _LOG_T
    if _tail(math.exp(high), df, log_beta)[0] >= tail:
        return math.inf
    at = min(max(math.log(start), low), high)
    for _ in range(200):
        beyond, slope = _tail(math.exp(at), df, log_beta)
        low, high = (at, high) if beyond > tail else (low, at)
        step = math.log(beyond / tail) * beyond / slope if beyond > 0 and slope > 0 else math.inf
        # A step this small has arrived; any other has to stay between the two points.
        if not abs(step) <= 1e-12 and not low < at + step < high:
            step = (low + high) / 2 - at
        at += step
        if abs(step) <= 1e-12:
            break
    return math.exp(at)


def _logs(values):
    """The natural logs of a side's values. None when the side has no value, or one that is not a
    positive finite number: a ratio means nothing for it."""
    values = list(values)
    if not values or not all(0 < value < math.inf for value in values):
        return None
    return [math.log(value) for value in values]


def geometric_mean(values) -> float | None:
    """A side's typical value, the mean taken on the log scale: there a run that cost twice as much
    weighs as much as one that cost half. None when the side has no such mean."""
    logs = _logs(values)
    return None if logs is None else math.exp(statistics.fmean(logs))


def _upper(level):
    """The probability below the upper end of a two-sided interval of this confidence level."""
    if not 0 < level < 1:
        raise ValueError(f"A confidence level lies between 0 and 1, not {level!r}")
    return 0.5 + level / 2


def _freedom(terms):
    """Satterthwaite's degrees of freedom of an error summed from `terms`, each a (variance of a
    side's mean log, runs of that side): (sum c)^2 / sum(c^2 / (n - 1)). Taken on the terms' shares
    of their sum, so that very small variances do not vanish when squared. None without spread."""
    total = math.fsum(term for term, _ in terms)
    if not total > 0:
        return None
    return 1 / math.fsum((term / total) ** 2 / (runs - 1) for term, runs in terms)


def _interval(result, upper):
    """The interval of a log ratio that has its standard error and its degrees of freedom. A
    ratio without any spread behind it is its own interval."""
    reach = 0.0
    if result["degrees_of_freedom"] is not None:
        reach = t_quantile(upper, result["degrees_of_freedom"]) * result["standard_error"]
    low, high = math.exp(result["log_ratio"] - reach), math.exp(result["log_ratio"] + reach)
    return {"low": low, "high": high, "reading": reading(low, high)}


def compare(first, second, level=LEVEL) -> dict:
    """second ÷ first as a ratio of geometric means, with a Welch interval on the logs.

    `first` and `second` hold one positive number per valid run of that side. A side without a
    value, or with one that is not positive, leaves no ratio. The interval is held back until both
    sides have MIN_RUNS values: with fewer, a side's spread rests on a single difference and the
    interval would say next to nothing."""
    upper = _upper(level)
    sides = [list(first), list(second)]
    logs = [_logs(side) for side in sides]
    means = [None if side is None else statistics.fmean(side) for side in logs]
    variances = [statistics.variance(side) if side and len(side) > 1 else None for side in logs]
    result = {"runs": [len(side) for side in sides],
              "geometric_means": [None if mean is None else math.exp(mean) for mean in means],
              "ratio": None, "log_ratio": None, "log_variances": variances,
              "standard_error": None, "degrees_of_freedom": None,
              "low": None, "high": None, "reading": None}
    if None in means:
        return result
    result["log_ratio"] = means[1] - means[0]
    result["ratio"] = math.exp(result["log_ratio"])
    if None in variances:
        return result
    terms = [(variance / runs, runs) for variance, runs in zip(variances, result["runs"])]
    result["standard_error"] = math.sqrt(math.fsum(term for term, _ in terms))
    result["degrees_of_freedom"] = _freedom(terms)
    if min(result["runs"]) >= MIN_RUNS:
        result.update(_interval(result, upper))
    return result


def reading(low, high) -> str | None:
    """What an interval allows one to say: 'lower' when all of it is below 1, 'higher' when all of
    it is above 1, 'no_difference' when it reaches 1 (an end at exactly 1 reaches it), and None
    when there is no interval."""
    if low is None or high is None:
        return None
    return "lower" if high < 1 else "higher" if low > 1 else "no_difference"


def combine(comparisons, level=LEVEL) -> dict:
    """Several tasks as one figure: the mean of the tasks' log ratios, every task with the same
    weight, so that no task counts for more because it costs more or was run more often.

    The error is combined from the tasks' own errors and the degrees of freedom from all their
    sides. A task without a ratio is left out (the caller lists it apart), and there is an interval
    only when every task that is used has MIN_RUNS values on both sides."""
    upper = _upper(level)
    used = [item for item in comparisons if item["ratio"] is not None]
    result = {"tasks": len(used), "ratio": None, "log_ratio": None, "standard_error": None,
              "degrees_of_freedom": None, "low": None, "high": None, "reading": None}
    if not used:
        return result
    result["log_ratio"] = math.fsum(item["log_ratio"] for item in used) / len(used)
    result["ratio"] = math.exp(result["log_ratio"])
    errors = [item["standard_error"] for item in used]
    if None in errors:
        return result
    # The variance of the mean of k independent log ratios: the sum of their variances over k^2.
    result["standard_error"] = math.hypot(*errors) / len(used)
    result["degrees_of_freedom"] = _freedom([
        (variance / runs, runs) for item in used
        for variance, runs in zip(item["log_variances"], item["runs"])])
    if all(min(item["runs"]) >= MIN_RUNS for item in used):
        result.update(_interval(result, upper))
    return result


def pooled_variance(samples) -> float | None:
    """One log-variance for a task from its sides: each side's own variance, weighted by its
    degrees of freedom, so that a difference between the sides is not mistaken for spread. A side
    with one value says nothing about spread, and the result is None when no side does. It is
    also None when a side has no value or one that is not positive: compare() has no ratio for
    such a task, so the task is not among those the runs are planned for either."""
    weighted, freedom = [], 0
    for sample in samples:
        logs = _logs(sample)
        if logs is None:
            return None
        if len(logs) > 1:
            weighted.append((len(logs) - 1) * statistics.variance(logs))
            freedom += len(logs) - 1
    return math.fsum(weighted) / freedom if freedom else None


def _plan(variances, power, level):
    """What both planning figures start from: the tasks' variances that are known and the
    probability below the interval's upper end, for a power and a level that are probabilities."""
    if not 0 < power < 1:
        raise ValueError(f"A power lies between 0 and 1, not {power!r}")
    return [variance for variance in variances if variance is not None], _upper(level)


def _reach(known, runs, power, upper):
    """How far from zero the log of the tasks' ratio has to lie for the interval at `runs` runs a
    side to read it as a difference with the chance `power`; `known` are the tasks' log-variances.

    The interval reads a difference when the estimate lies further out than the interval reaches:
    t standard errors, as the runs themselves estimate that error. An estimate over its estimated
    error follows a noncentral t distribution, and by that distribution's normal approximation the
    true difference has to lie t (1 - 1 / (4 df)) + z_power sqrt(1 + t^2 / (2 df)) true standard
    errors out. That is more than the z_level + z_power of a spread known beforehand, and the more
    so the fewer the runs. df is what Satterthwaite's formula gives on average when the two sides
    of a task vary alike: f (f sides + 2) / (f + 2) with f = runs - 1, where `sides` counts the
    sides that carry the spread (2k for k tasks that vary alike, fewer when a few tasks carry most
    of it). It is under the f sides of a variance pooled over all sides because the formula is fed
    variances that are themselves estimates."""
    total = math.fsum(known)
    if not total > 0:
        return 0.0
    sides = 2 / math.fsum((variance / total) ** 2 for variance in known)
    freedom = (runs - 1) * ((runs - 1) * sides + 2) / (runs + 1)
    t = t_quantile(upper, freedom)
    margin = _NORMAL.inv_cdf(power) * math.sqrt(1 + t * t / (2 * freedom))
    errors = max(t * (1 - 1 / (4 * freedom)) + margin, 0.0)
    # The mean log ratio of k tasks at the same weight has the variance (2 / runs) * mean / k.
    return errors * math.sqrt(2 * total / runs) / len(known)


def detectable_saving(variances, runs, power=POWER, level=LEVEL) -> float | None:
    """The saving that is seen with `power` at `runs` runs a side, at the spread measured so far:
    the smallest d for which the second side at (1 - d) times the first is read as lower that
    often. It answers runs_needed() the other way round and rests on the same rule (_reach).
    `variances` holds one pooled log-variance per task. None when no variance is known, and below
    MIN_RUNS runs, where there is no interval to read anything from."""
    known, upper = _plan(variances, power, level)
    if not known or runs < MIN_RUNS:
        return None
    return -math.expm1(-_reach(known, runs, power, upper))


def runs_needed(variances, differences=DIFFERENCES, power=POWER, level=LEVEL) -> dict | None:
    """Runs a side for `power` to see each difference, at the spread measured so far.

    `variances` holds one pooled log-variance per task; a task without one is passed over. A
    difference d means that the second side costs (1 - d) times the first. The figure is the
    fewest runs a side at which the interval this module reports reads such a difference as one
    with that chance: the runs at which ln(1 - d) lies as far from zero as _reach() asks for. It
    counts on Student's t at the degrees of freedom the interval will have, not on the normal
    distribution, which promises too much of a handful of runs. Never fewer than MIN_RUNS, below
    which there is no interval. None when no variance is known; otherwise `spread`, the standard
    deviation of a run's log that the figures rest on, and `runs` for each difference by its
    percentage."""
    known, upper = _plan(variances, power, level)
    if not known:
        return None
    mean = math.fsum(known) / len(known)
    normal = max(_NORMAL.inv_cdf(upper) + _NORMAL.inv_cdf(power), 0.0)
    runs = {}
    for difference in differences:
        if not 0 < difference < 1:
            raise ValueError(f"A difference to plan for lies between 0 and 1, not {difference!r}")
        target = -math.log1p(-difference)
        # Student's t reaches further than the normal distribution, so the figure for a spread
        # known beforehand is never too many: start there and add runs until the difference is
        # within reach.
        needed = max(MIN_RUNS, math.floor(2 * normal ** 2 * mean / len(known) / target ** 2))
        while _reach(known, needed, power, upper) > target:
            needed += 1
        runs[format(difference * 100, "g")] = needed
    return {"spread": math.sqrt(mean), "runs": runs}
