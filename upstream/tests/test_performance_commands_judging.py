# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a built claim's three arms are judged, which processors a measurement runs on, what a trial's batch
of command claims may take, where a number is found, and which lines of a failed build are kept.

A claim with a build is compared in three arms: the original is built twice. Before, the candidate was held
against the first of the two builds and the noise was read from the first to the second: where the first
build was the slower one a candidate got a slower original AND a wider allowance, and with builds 40% apart
one that was 90% slower passed. And two measurements on one machine that each declare processors confined
their runs to the same first ones. Stand-in runs and a directory of locks of the test's own: nothing here
waits for a machine, and nothing touches another session's measurement.
"""
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_trial, performance, performance_commands as commands, performance_evidence
from nanolize import scope_baseline

import test_performance_commands_build as built

BUILD = [{"argv": ["make"], "timeout": 60}]
BUILT = {"status": "built", "seconds": 1.0, "steps": []}
SETTINGS = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}


def run(figure, name="seconds", **more):
    return {"status": "passed", "exit_code": 0, "seconds": 1.0, "numbers": {name: figure}, "missing": [], "output_truncated": False,
            **more}


def row(tolerance=20, build=True, direction="lower", first=1.0):
    """A frozen claim with one number: a time (lower is better) or a rate, whose original was steady at ``first``."""
    kept, = commands.listed([{"id": "bench", "measures": "The benchmark.", "argv": ["build/bench"], "scripts": ["bench.c"], "gpus": 0,
                              "numbers": [{"name": "seconds", "regex": "([0-9.]+) s", "direction": direction,
                                           "tolerance_percent": tolerance}], **({"build": BUILD} if build else {})}])
    pending, = commands.pending([kept], {}, 20)
    frozen = commands.frozen(pending, {"reason": None, "runs": {"original": [run(first)] * 3},
                                       **({"builds": {"original": BUILT}} if build else {})})
    frozen["numbers"][0]["id"] = "perf-1"
    return frozen


def measured(claim):
    """``claim`` (pending's) as a contract keeps it once its original was measured, its number with an id."""
    frozen = commands.frozen(claim, {"reason": None, "runs": {"original": [run(500.0, "rows_per_second")] * 3}})
    frozen["numbers"][0]["id"] = "perf-1"
    return frozen


def judged(frozen, first, again, candidate):
    """The number's entry of a comparison whose arms gave these figures (lists: an arm's repeats; None: no second build)."""
    def arm(figures):
        return [run(figure) for figure in (figures if isinstance(figures, list) else [figures] * 3)]
    found = {"reason": None, "runs": {"original": arm(first), "candidate": arm(candidate),
                                      **({"original_again": arm(again)} if again is not None else {})},
             **({"builds": {"original": BUILT, "original_again": BUILT, "candidate": BUILT}} if again is not None else {})}
    entry, = commands.compared(frozen, found)
    return entry


class JudgingTests(unittest.TestCase):
    """The three arms of a built claim: the noise of the two builds, and what the candidate is held against."""

    APART = (0, 5, 6, 10, 15, 20, 21, 30, 40, 60, 80)  # by how many percent the two builds of the original differ

    def test_the_noise_and_the_judgement_are_the_same_whichever_build_was_the_first(self):
        for tolerance in (5, 20):
            frozen = row(tolerance)
            for apart in (*self.APART, 81, 150):
                worse = 1 + apart / 100
                for slower in (0, 5, 10, 25, 50, 100, 200):
                    one = judged(frozen, 1.0, worse, 1 + slower / 100)   # the second build is the slower one
                    other = judged(frozen, worse, 1.0, 1 + slower / 100)  # the first is
                    with self.subTest(tolerance=tolerance, apart=apart, slower=slower):
                        for key in ("status", "reason", "noise_percent", "allowed_percent", "widened", "slower_percent"):
                            self.assertEqual(one.get(key), other.get(key), key)
                        self.assertEqual(one["noise_percent"], float(apart))  # the worse build against the better one
                        # The candidate is held against the better build, and the entry says which that was.
                        self.assertEqual((one["held_against"], other["held_against"]),
                                         ("original", "original_again" if apart else "original"))
                        self.assertEqual((other["original"], other["original_again"]), (worse, 1.0))  # each build's own figure

    def test_no_slowdown_beyond_what_is_allowed_against_the_better_build_passes_and_an_equal_candidate_never_fails(self):
        self.assertEqual((performance.WIDEN, performance.MAX_ALLOWED_PERCENT), (1.25, 100))
        for tolerance in (5, 20):
            frozen = row(tolerance)
            for apart in self.APART:
                # What is allowed: the tolerance where the builds agree within it, else their noise widened.
                allowed = tolerance if apart <= tolerance else math.ceil(1.25 * apart)
                for first, again in ((1.0, 1 + apart / 100), (1 + apart / 100, 1.0)):
                    passing = [slower for slower in range(0, 300)
                               if judged(frozen, first, again, 1 + slower / 100)["status"] == "passed"]
                    with self.subTest(tolerance=tolerance, apart=apart, first=first):
                        # Every true slowdown up to the allowed one passes, and none beyond it: the largest that
                        # passes was 180% for builds 80% apart and a tolerance of 5, where the first was the slower.
                        self.assertEqual(passing, list(range(0, allowed + 1)))
                        entry = judged(frozen, first, again, 1 + (allowed + 1) / 100)
                        self.assertEqual((entry["status"], entry["allowed_percent"], entry.get("widened")),
                                         ("slower", allowed, True if allowed > tolerance else None))
                        # A candidate as fast as the better build, and one as fast as the worse, are no failures.
                        self.assertEqual({judged(frozen, first, again, figure)["status"] for figure in (first, again)}, {"passed"})
        # Builds further apart than a measurement can decide by: nothing is said, in either order, never a pass.
        for first, again in ((1.0, 1.81), (1.81, 1.0)):
            entry = judged(row(5), first, again, 1.0)
            self.assertEqual((entry["status"], entry["reason"], entry["noise_percent"], entry["allowed_percent"], entry["slower_percent"]),
                             ("inconclusive", "too_noisy", 81.0, 102, 0.0))

    def test_a_rate_is_read_the_same_way_round(self):
        frozen = row(20, direction="higher", first=100.0)
        for first, again in ((100.0, 80.0), (80.0, 100.0)):
            with self.subTest(first=first):
                fine, slow = judged(frozen, first, again, 90.0), judged(frozen, first, again, 70.0)
                # 100/s against 80/s: the worse is 25% worse than the better, read as a time is.
                self.assertEqual((fine["noise_percent"], fine["allowed_percent"], fine["widened"]), (25.0, 32, True))
                self.assertEqual((fine["status"], fine["slower_percent"], slow["status"], slow["slower_percent"]),
                                 ("passed", 11.1, "slower", 42.9))  # against the 100/s of the better build
                self.assertEqual(fine["held_against"], "original" if first == 100.0 else "original_again")

    def test_the_repeats_of_both_builds_have_to_be_steady(self):
        frozen = row(20)
        limit = frozen["numbers"][0]["max_spread_percent"]
        steady, wild = [1.0, 1.0, 1.0], [1.0, 1.0 + 2 * limit / 100, 1.0]
        for first, again in ((steady, wild), (wild, steady)):
            entry = judged(frozen, first, again, 1.0)
            self.assertEqual((entry["status"], entry["reason"]), ("inconclusive", "too_noisy"), (first, again))
        entry = judged(frozen, steady, wild, 1.0)
        self.assertEqual((entry["spread_percent"], entry["original_again_spread_percent"]), (0.0, 2.0 * limit))
        self.assertEqual(judged(frozen, steady, steady, 1.0)["status"], "passed")

    def test_the_record_and_the_views_say_which_build_the_candidate_was_held_against(self):
        frozen = row(20)
        entry = judged(frozen, 1.5, 1.0, 1.1)  # the first build was the slow one
        self.assertEqual({key: entry[key] for key in ("status", "original", "original_again", "held_against", "candidate",
                                                      "slower_percent", "noise_percent", "allowed_percent", "widened")},
                         {"status": "passed", "original": 1.5, "original_again": 1.0, "held_against": "original_again",
                          "candidate": 1.1, "slower_percent": 10.0, "noise_percent": 50.0, "allowed_percent": 63, "widened": True})
        listed, = commands.results({"commands": [frozen]}, [entry], {commands.path("bench"): {"reason": None, "runs": {}}})
        number, = listed["numbers"]
        self.assertEqual({key: number[key] for key in ("original", "original_again", "held_against", "original_again_spread_percent")},
                         {"original": 1.5, "original_again": 1.0, "held_against": "original_again", "original_again_spread_percent": 0.0})
        # A view shows the figure the percentage is of, and says which build that was; a tool's answer, which
        # shows no figure of the original, says the build alone.
        shown, = performance_evidence.command_rows([{**listed, "status": "measured"}])
        self.assertEqual({key: shown["numbers"][0].get(key) for key in ("original", "candidate", "slower_percent", "held_against")},
                         {"original": 1.0, "candidate": 1.1, "slower_percent": 10.0, "held_against": "original_again"})
        answer, = performance_evidence.command_rows([{**listed, "status": "measured"}], sentences=False, figures=False)
        self.assertEqual((answer["numbers"][0]["held_against"], "original" in answer["numbers"][0]), ("original_again", False))
        # Held against the first build: its figure, as it always was shown. A word that is none is not shown.
        first, = commands.results({"commands": [frozen]}, [judged(frozen, 1.0, 1.5, 1.1)], {commands.path("bench"): {"reason": None, "runs": {}}})
        shown, = performance_evidence.command_rows([{**first, "status": "measured"}])
        self.assertEqual((shown["numbers"][0]["original"], shown["numbers"][0]["held_against"]), (1.0, "original"))
        odd, = performance_evidence.command_rows([{**listed, "status": "measured", "numbers": [{**number, "held_against": "/a/path"}]}])
        self.assertEqual((odd["numbers"][0]["original"], "held_against" in odd["numbers"][0]), (1.5, False))

    def test_a_number_that_reads_slower_decides_nothing_where_another_measurement_ran_on_its_processors(self):
        def entry(candidate, again=None, **said):
            frozen = row(20, build=again is not None)
            found = {"reason": None, "runs": {"original": [run(1.0)] * 3, "candidate": [run(candidate), run(candidate, **said), run(candidate)],
                                              **({"original_again": [run(again)] * 3} if again is not None else {})},
                     **({"builds": {"original": BUILT, "original_again": BUILT, "candidate": BUILT}} if again is not None else {})}
            made, = commands.compared(frozen, found)
            return made
        # One run of the batch says that another measurement ran on its processors: what reads slower decides nothing.
        slower = entry(1.5, cpus_shared=True, cpus_contended=True)
        self.assertEqual((slower["status"], slower["reason"], slower["cpus_contended"], slower["slower_percent"], slower["allowed_percent"]),
                         ("inconclusive", "too_noisy", True, 50.0, 20))
        self.assertEqual((slower["original"], slower["candidate"]), (1.0, 1.5))  # its figures are kept
        built_twice = entry(1.5, again=1.0, cpus_contended=True)
        self.assertEqual((built_twice["status"], built_twice["reason"], built_twice["held_against"]), ("inconclusive", "too_noisy", "original"))
        # On any arm's run: the original's too.
        frozen = row(20, build=False)
        other, = commands.compared(frozen, {"reason": None, "runs": {"original": [run(1.0, cpus_contended=True)] + [run(1.0)] * 2,
                                                                     "candidate": [run(1.5)] * 3}})
        self.assertEqual((other["status"], other["reason"]), ("inconclusive", "too_noisy"))
        # Without it the number is slower, as it always was; so it is where the runs say only that their
        # processors may have been shared (a place without locks), and where the word is not true.
        for said in ({}, {"cpus_shared": True}, {"cpus_contended": "yes"}):
            plain = entry(1.5, **said)
            self.assertEqual((plain["status"], "reason" in plain, "cpus_contended" in plain), ("slower", False, False), said)
        # A number that passes stands, and one that failed in another way too: only a figure that is worse may be
        # what the other measurement took.
        passed = entry(1.1, cpus_contended=True)
        self.assertEqual((passed["status"], "cpus_contended" in passed), ("passed", False))
        failed, = commands.compared(frozen, {"reason": None, "runs": {"original": [run(1.0, cpus_contended=True)] * 3, "candidate": [
            {**run(None), "status": "failed", "exit_code": 3}]}})
        self.assertEqual((failed["status"], failed["reason"], "cpus_contended" in failed), ("error", "command_failed", False))
        stopped, = commands.compared(frozen, {"reason": None, "runs": {"original": [run(1.0, cpus_contended=True)] * 3, "candidate": [
            {**run(None), "status": "timed_out", "exit_code": None}]}})
        self.assertEqual((stopped["status"], "cpus_contended" in stopped), ("timed_out", False))
        # The record of the comparison is then inconclusive, never failed: it is made again.
        self.assertEqual(performance._status([slower]), "inconclusive")
        self.assertEqual(performance._status([entry(1.5)]), "failed")

    def test_a_claim_without_a_build_has_two_arms_and_none_of_the_keys(self):
        entry = judged(row(20, build=False), 1.0, None, 1.3)
        self.assertEqual((entry["status"], entry["slower_percent"], entry["allowed_percent"]), ("slower", 30.0, 20))
        self.assertFalse({"noise_percent", "widened", "original_again", "held_against", "original_again_spread_percent"} & set(entry))
        shown, = performance_evidence.command_rows([{**commands.results({"commands": [row(20, build=False)]}, [entry], {
            commands.path("bench"): {"reason": None, "runs": {}}})[0], "status": "measured"}])
        self.assertFalse({"noise_percent", "held_against"} & set(shown["numbers"][0]))


class Locks(unittest.TestCase):
    """A directory of processors' locks of the test's own (the system's temporary directory, for this test), and a
    process that may use the four processors 3, 5, 7 and 9."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        for patcher in (patch.object(tempfile, "tempdir", str(self.base)),
                        patch.object(commands.os, "sched_getaffinity", lambda pid: {9, 3, 5, 7}, create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.directory = self.base / (commands.PROCESSORS % os.getuid())


@unittest.skipUnless(hasattr(os, "getuid") and sys.platform != "win32", "needs file locks")
class ProcessorsTests(Locks):
    """A measurement of a claim that declares processors holds the ones its runs are confined to."""

    def test_two_measurements_at_once_have_processors_of_their_own(self):
        with commands.processors(2) as first:
            self.assertEqual(first, {"cpus": [3, 5], "shared": False})
            with commands.processors(2) as second:
                self.assertEqual(second, {"cpus": [7, 9], "shared": False})  # none of the first's
                # A third finds too few free, and it does not wait (no time is given): it runs on the first
                # processors, as every measurement did before, and says that they are not its own.
                with commands.processors(1) as third:
                    self.assertEqual(third, {"cpus": [3], "shared": True})
            # The second's are free again, and three of the two free ones are not: a measurement that asks for
            # three holds the two free ones as its own and takes the third from the first's (it ran on the first
            # three of the process's, both of the first's among them, while a free one idled).
            with commands.processors(3) as again:
                self.assertEqual(again, {"cpus": [3, 7, 9], "shared": True})
                # None is free now. What the next one takes is first a processor no measurement runs on as
                # another's yet, and only then one that a measurement already shares.
                with commands.processors(2) as next_one:
                    self.assertEqual(next_one, {"cpus": [5, 7], "shared": True})
                with commands.processors(4) as all_four:
                    self.assertEqual(all_four, {"cpus": [3, 5, 7, 9], "shared": True})
            with commands.processors(2) as again:
                self.assertEqual(again, {"cpus": [7, 9], "shared": False})
        with commands.processors(8) as every:  # more than there are: all there are, its own
            self.assertEqual(every, {"cpus": [3, 5, 7, 9], "shared": False})
        # The directory is the account's alone. It holds one empty file for each processor that was asked about,
        # and beside it the mark of a processor that a measurement ran on as another's, which the last holder
        # found without a holder and cleared.
        status = os.stat(self.directory)
        self.assertEqual((oct(status.st_mode & 0o777), status.st_uid), ("0o700", os.getuid()))
        self.assertEqual((sorted(os.listdir(self.directory)), {path.stat().st_size for path in self.directory.iterdir()}),
                         (["3", "3.shared", "5", "5.shared", "7", "7.shared", "9", "9.shared"], {0}))

    def test_a_measurement_that_runs_on_anothers_processors_tells_the_one_that_holds_them(self):
        with commands.processors(2) as holder:
            self.assertEqual((holder, commands.contended(holder)), ({"cpus": [3, 5], "shared": False}, False))
            with commands.processors(2) as beside:  # one with processors of its own beside it tells nobody anything
                self.assertEqual((beside, commands.contended(beside), commands.contended(holder)),
                                 ({"cpus": [7, 9], "shared": False}, False, False))
            with commands.processors(3) as taker:  # two are free and its own; the third is the holder's
                self.assertEqual(taker, {"cpus": [3, 7, 9], "shared": True})
                self.assertEqual((commands.contended(taker), commands.contended(holder)), (True, True))
                self.assertEqual({name: (self.directory / name).stat().st_size for name in os.listdir(self.directory) if "." in name},
                                 {"3.shared": 1})  # on the processor it took, and on no other
            # The other has ended: one did run on the holder's processors while it had them, and its record keeps that.
            self.assertEqual((holder, commands.contended(holder)), ({"cpus": [3, 5], "shared": False}, True))
        # Whoever holds those processors next finds marks that say nothing of it.
        with commands.processors(4) as later:
            self.assertEqual((later, commands.contended(later)), ({"cpus": [3, 5, 7, 9], "shared": False}, False))
        self.assertFalse(commands.contended(None))
        with patch.object(commands, "_processor_locks", return_value=None):  # a place without locks: nothing is known
            self.assertFalse(commands.contended({"cpus": [3, 5], "shared": True}))

    def test_a_look_for_processors_to_share_leaves_the_marks_of_the_others_as_they_are(self):
        with commands.processors(2) as first, commands.processors(2) as second:
            with commands.processors(3) as taker:  # none is free: one of the second's among the three it takes
                self.assertEqual(taker, {"cpus": [3, 5, 7], "shared": True})
            self.assertEqual((commands.contended(first), commands.contended(second)), (True, True))
            # The next one looks at all four for one to share, and takes one of the first's. What the look found
            # on the second's it left there: the second still reads that a measurement ran on its processors.
            with commands.processors(1) as other:
                self.assertEqual((other, commands.contended(second)), ({"cpus": [3], "shared": True}, True))
            self.assertEqual((commands.contended(first), commands.contended(second)), (True, True))

    def test_a_processor_that_a_measurement_still_runs_on_as_anothers_is_not_free_when_its_holder_has_ended(self):
        with contextlib.ExitStack() as taker:
            with commands.processors(2) as holder:
                self.assertEqual(holder, {"cpus": [3, 5], "shared": False})
                self.assertEqual(taker.enter_context(commands.processors(3)), {"cpus": [3, 7, 9], "shared": True})
            # The holder has ended and the taker still runs on 3: nobody holds its lock, and it is no free processor.
            with commands.processors(1) as one:
                self.assertEqual(one, {"cpus": [5], "shared": False})
                # And the look of one that would have held it left the mark as it is: the next that finds none
                # free takes a processor nobody shares yet.
                with commands.processors(1) as another:
                    self.assertEqual((another, (self.directory / "3.shared").stat().st_size), ({"cpus": [5], "shared": True}, 1))
        with commands.processors(1) as one:  # the taker has ended: free again, and its mark cleared
            self.assertEqual((one, commands.contended(one)), ({"cpus": [3], "shared": False}, False))

    def test_a_holders_runs_say_that_another_measurement_ran_on_their_processors_from_the_run_it_came_in(self):
        kept, = commands.listed([built.claim(cpus=2)])
        claim, = commands.pending([kept], {}, 20)
        asked = commands.asked(claim, True)
        came = contextlib.ExitStack()
        self.addCleanup(came.close)

        def process(tree, check, **more):
            if check.get("_arrives"):
                came.enter_context(commands.processors(4))  # while the run is made: two are free, two are this run's
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                    "duration_seconds": 0.1}
        with patch.object(commands.core, "_run_process", process), commands.processors(2) as holder:
            before = commands._run(Path("."), asked, claim["check"], taken=holder)
            during = commands._run(Path("."), asked, {**claim["check"], "_arrives": True}, taken=holder)
            came.close()
            after = commands._run(Path("."), asked, claim["check"], taken=holder)
        self.assertFalse({"cpus_shared", "cpus_contended"} & set(before))
        for found in (during, after):  # looked at when the run is over, and kept for the runs after it
            self.assertEqual((found["cpus"], found["cpus_shared"], found["cpus_contended"]), (2, True, True))
        # A run on processors that only may be shared (a place without locks) says that, and not that one did.
        with patch.object(commands.core, "_run_process", process), patch.object(commands, "_processor_locks", return_value=None):
            unknown = commands._run(Path("."), asked, claim["check"], taken={"cpus": [3, 5], "shared": True})
        self.assertEqual((unknown["cpus_shared"], "cpus_contended" in unknown), (True, False))
        # The claim's row of the comparison's record says it, and a view, by the word true alone.
        frozen = measured(claim)
        listed, = commands.results({"commands": [frozen]}, [], {commands.path(claim["id"]): {"reason": None, "runs": {
            "original": [before, during], "candidate": [after]}}})
        self.assertEqual((listed["cpus_shared"], listed["cpus_contended"]), (True, True))
        self.assertIs(performance_evidence.command_rows([listed])[0]["cpus_contended"], True)
        self.assertNotIn("cpus_contended", performance_evidence.command_rows([{**listed, "cpus_contended": "yes"}])[0])
        plain, = commands.results({"commands": [frozen]}, [], {commands.path(claim["id"]): {"reason": None, "runs": {
            "original": [before, unknown]}}})
        self.assertEqual((plain["cpus_shared"], "cpus_contended" in plain), (True, False))
        self.assertNotIn("cpus_contended", performance_evidence.command_rows([plain])[0])

    def test_a_measurement_waits_for_processors_of_its_own_and_holds_none_while_it_waits(self):
        got, waiting = [], threading.Event()
        real = time.sleep

        def sleep(seconds):
            waiting.set()  # the waiter gave back what it held and waits for its next look
            real(seconds)

        def waiter():
            with commands.processors(3, time.monotonic() + 30) as taken:
                got.append(taken)
        with patch.object(commands, "PROCESSOR_LOOK", 0.02), patch.object(commands.time, "sleep", sleep):
            with commands.processors(2) as holder:  # two of four are free: fewer than the waiter wants
                thread = threading.Thread(target=waiter)
                thread.start()
                self.assertTrue(waiting.wait(20))
                # While it waits it holds none of the two free ones: another measurement that needs them has them.
                seen = []
                for _ in range(20):
                    with commands.processors(2) as other:
                        seen.append(other)
                    real(0.01)
                self.assertIn({"cpus": [7, 9], "shared": False}, seen)
                self.assertEqual(got, [])  # and it has not started
            thread.join(20)
        self.assertEqual((holder, got), ({"cpus": [3, 5], "shared": False}, [{"cpus": [3, 5, 7], "shared": False}]))

    def test_a_measurement_that_cannot_have_its_processors_in_its_time_says_so(self):
        with patch.object(commands, "PROCESSOR_LOOK", 0.02), commands.processors(4):
            began = time.monotonic()
            with commands.processors(2, began + 0.3) as taken:
                waited = time.monotonic() - began
            self.assertEqual(taken, {"cpus": [3, 5], "shared": True})
            self.assertTrue(0.3 <= waited < 5, waited)
            with commands.processors(2, began - 1) as taken:  # a time that is over: one look, no wait
                self.assertEqual(taken, {"cpus": [3, 5], "shared": True})
        # Its runs' records keep it, and the claim's row of the comparison's record, and a view.
        kept, = commands.listed([built.claim(cpus=2)])
        claim, = commands.pending([kept], {}, 20)

        started = []

        def process(tree, check, **more):
            started.append(check.get("_cpus"))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                    "duration_seconds": 0.1}
        with patch.object(commands.core, "_run_process", process):
            shared = commands._run(Path("."), commands.asked(claim, True), claim["check"], taken={"cpus": [3, 5], "shared": True})
            own = commands._run(Path("."), commands.asked(claim, True), claim["check"], taken={"cpus": [7, 9], "shared": False})
        self.assertEqual(started, [[3, 5], [7, 9]])  # a run is started on the processors its measurement holds
        self.assertEqual((shared["cpus"], shared["cpus_shared"], own["cpus"], "cpus_shared" in own), (2, True, 2, False))
        frozen = measured(claim)
        listed, = commands.results({"commands": [frozen]}, [], {commands.path(claim["id"]): {"reason": None, "runs": {
            "original": [own, shared], "candidate": [own]}}})
        self.assertEqual((listed["cpus"], listed["cpus_shared"], "cpus_had" in listed), (2, True, False))
        shown, = performance_evidence.command_rows([listed])
        self.assertEqual((shown["cpus"], shown["cpus_shared"]), (2, True))
        plain, = commands.results({"commands": [frozen]}, [], {commands.path(claim["id"]): {"reason": None, "runs": {"original": [own]}}})
        self.assertFalse({"cpus_shared", "cpus_had"} & set(plain))
        self.assertFalse({"cpus_shared", "cpus_had"} & set(performance_evidence.command_rows([plain])[0]))
        self.assertNotIn("cpus_shared", performance_evidence.command_rows([{**listed, "cpus_shared": "yes"}])[0])  # the word true alone
        # A claim the comparison did not run says nothing of what runs had.
        unrun, = commands.results({"commands": [frozen]}, [], {commands.path(claim["id"]): {"reason": "budget_exhausted", "runs": {
            "original": [shared]}}})
        self.assertFalse({"cpus_shared", "cpus_had"} & set(unrun))

    def test_the_one_run_of_a_trial_holds_its_processors_too(self):
        seen = []

        def one(tree, command, made, limit=None, side=None, **more):
            with commands.processors(2) as other:
                seen.append((more.get("taken"), other, "taken" in more))
            return {"status": "passed", "exit_code": 0, "seconds": 0.1, "numbers": {"rows_per_second": 5.0}, "missing": [],
                    "output_truncated": False}
        with tempfile.TemporaryDirectory() as tree, patch.object(commands, "_run", one):
            kept, = commands.listed([built.claim(cpus=2)])
            self.assertEqual(commands.run_once(Path(tree), kept)["numbers"], {"rows_per_second": 5.0})
            plain, = commands.listed([built.claim()])
            commands.run_once(Path(tree), plain)
        self.assertEqual(seen, [({"cpus": [3, 5], "shared": False}, {"cpus": [7, 9], "shared": False}, True),
                                (None, {"cpus": [3, 5], "shared": False}, False)])

    def test_a_holder_that_is_killed_gives_its_processors_back(self):
        script = ("import os, sys, tempfile, time\n"
                  "tempfile.tempdir = sys.argv[1]\n"
                  "os.sched_getaffinity = lambda pid: {3, 5, 7, 9}\n"
                  "from nanolize import performance_commands as commands\n"
                  "with commands.processors(4) as taken:\n"
                  "    print(taken['cpus'], taken['shared'], flush=True)\n"
                  "    time.sleep(120)\n")
        holder = subprocess.Popen([sys.executable, "-c", script, str(self.base)], stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        try:
            self.assertEqual(holder.stdout.readline().strip(), "[3, 5, 7, 9] False")
            with commands.processors(2) as taken:
                self.assertEqual(taken, {"cpus": [3, 5], "shared": True})  # another process holds them all
            holder.send_signal(signal.SIGKILL)
            holder.wait(30)
            with commands.processors(2) as taken:
                self.assertEqual(taken, {"cpus": [3, 5], "shared": False})  # given back by the kernel: no lock goes stale
        finally:
            holder.kill()
            holder.wait(30)
            holder.stdout.close()

    def test_a_claim_without_processors_takes_no_lock_and_reads_no_directory(self):
        refuse = AssertionError("a claim without cpus asked for processors")
        with patch.object(commands, "_processor_locks", side_effect=refuse), \
                patch.object(commands.os, "sched_getaffinity", side_effect=refuse, create=True):
            with commands.processors(None) as taken:
                self.assertIsNone(taken)
            with commands.processors(0) as taken:
                self.assertIsNone(taken)
            # Its runs in a batch are started as they always were: nothing of processors reaches a run.
            ran = []

            def one(tree, item, made, limit=None, side=None):
                ran.append(tree)
                return {"status": "passed", "numbers": {}}
            item = {"repeats": 2, "check": {"name": "c", "argv": ["x"], "timeout": 60}, "scripts": []}
            with patch.object(commands, "_run", one):
                commands._runs({"original": "A", "candidate": "X"}, item, {"original": None, "candidate": None}, time.monotonic() + 60)
            self.assertEqual("".join(ran), "AXXA")
        self.assertFalse(self.directory.exists())

    def test_a_place_without_locks_runs_on_the_first_processors_and_says_that_they_are_not_its_own(self):
        began = time.monotonic()
        with patch.object(commands, "_processor_locks", return_value=None):
            with commands.processors(2, time.monotonic() + 30) as taken:  # nothing to wait for: it does not wait
                self.assertEqual(taken, {"cpus": [3, 5], "shared": True})
        # A directory of that name that others can enter, or that is none, is no place for the locks.
        self.assertEqual(commands._processor_locks(), self.directory)
        os.chmod(self.directory, 0o755)
        self.assertIsNone(commands._processor_locks())
        os.chmod(self.directory, 0o700)
        with patch.object(commands.os, "getuid", return_value=os.getuid() + 1):  # another account's directory of this name
            (self.base / (commands.PROCESSORS % (os.getuid() + 1))).mkdir(mode=0o700)
            self.assertIsNone(commands._processor_locks())
        os.rmdir(self.directory)
        os.symlink(self.base, self.directory)
        self.assertIsNone(commands._processor_locks())
        # A file system without locks: what was taken is given back, and the run is as before.
        os.unlink(self.directory)
        import fcntl
        with patch.object(fcntl, "flock", side_effect=OSError(38, "no locks here")):
            with commands.processors(2, time.monotonic() + 30) as taken:
                self.assertEqual(taken, {"cpus": [3, 5], "shared": True})
        self.assertLess(time.monotonic() - began, 20)  # neither waited for a lock that no wait would bring
        # A system that cannot say which processors a process may use: the runs are where the scheduler puts them.
        with patch.object(commands.os, "sched_getaffinity", side_effect=OSError("not here"), create=True):
            with commands.processors(2) as taken:
                self.assertIsNone(taken)

    def test_the_runs_of_a_claim_hold_one_set_of_processors_on_every_arm_and_give_them_back(self):
        seen = []

        def one(tree, item, made, limit=None, side=None, taken=None):
            with commands.processors(2) as other:  # what another measurement would get while this run is made
                seen.append((tree, taken, other))
            return {"status": "passed", "numbers": {}}
        item = {"repeats": 2, "check": {"name": "c", "argv": ["x"], "timeout": 1}, "scripts": [], "cpus": 2}
        with patch.object(commands, "_run", one):
            commands._runs({"original": "A", "candidate": "X"}, item, {"original": None, "candidate": None}, time.monotonic() + 600)
        self.assertEqual([tree for tree, _, _ in seen], ["A", "X", "X", "A"])
        self.assertEqual({json.dumps(taken) for _, taken, _ in seen}, {json.dumps({"cpus": [3, 5], "shared": False})})
        self.assertEqual({json.dumps(other) for _, _, other in seen}, {json.dumps({"cpus": [7, 9], "shared": False})})
        with commands.processors(4) as every:
            self.assertEqual(every, {"cpus": [3, 5, 7, 9], "shared": False})  # given back when the claim's runs are over

    def test_a_claim_waits_for_its_processors_only_as_long_as_the_batch_can_spare(self):
        asked = []
        real = commands.processors

        def processors(cpus, until=None):
            asked.append((cpus, None if until is None else until - time.monotonic()))
            return real(cpus, until)
        item = {"repeats": 3, "check": {"name": "c", "argv": ["x"], "timeout": 100}, "scripts": [], "cpus": 2}
        trees, sides = {"original": "A", "candidate": "X"}, {"original": None, "candidate": None}
        with patch.object(commands, "processors", processors), patch.object(commands, "_run", return_value={"status": "passed", "numbers": {}}):
            # What its runs may take is three repeats on two sides of 100 s each. A batch with ten minutes more:
            # it waits PROCESSOR_WAIT at most. One with 40 s more: those. One with less than the runs' time: not at all.
            for left, expected in ((1200, commands.PROCESSOR_WAIT), (640, 40), (600, 0), (100, 0)):
                asked.clear()
                commands._runs(trees, item, sides, time.monotonic() + left)
                (cpus, wait), = asked
                self.assertEqual(cpus, 2)
                self.assertAlmostEqual(wait, expected, delta=2, msg=left)
        self.assertEqual(commands.PROCESSOR_WAIT, 120.0)

    def test_a_run_says_how_many_processors_it_asked_for_where_it_had_fewer(self):
        kept, = commands.listed([built.claim(argv=["build/bench", "-t", "{cpus}"], cpus=8)])
        claim, = commands.pending([kept], {}, 20)
        started = []

        def process(tree, check, **more):
            started.append((check["argv"], check.get("_cpus")))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                    "duration_seconds": 0.1}
        with patch.object(commands.core, "_run_process", process), patch.object(check_executor, "cpu_quota", return_value=4):
            with commands.processors(8) as taken:
                found = commands._run(Path("."), commands.asked(claim, True), claim["check"], taken=taken)
        # A place with four processors: the run has those, its ``{cpus}`` is four, and the record says both numbers.
        self.assertEqual((started, found["cpus"], found["cpus_asked"], "cpus_shared" in found),
                         ([(["build/bench", "-t", "4"], [3, 5, 7, 9])], 4, 8, False))
        listed, = commands.results({"commands": [measured(claim)]}, [],
                                   {commands.path(claim["id"]): {"reason": None, "runs": {"original": [found], "candidate": [found]}}})
        self.assertEqual((listed["cpus"], listed["cpus_had"]), (8, 4))
        shown, = performance_evidence.command_rows([listed])
        self.assertEqual((shown["cpus"], shown["cpus_had"]), (8, 4))
        for odd in (8, 0, "4", True):  # a view shows a number of processors below the one asked for, and nothing else
            self.assertNotIn("cpus_had", performance_evidence.command_rows([{**listed, "cpus_had": odd}])[0])
        # A run that had what it asked for says no second number.
        with patch.object(commands.core, "_run_process", process), patch.object(check_executor, "cpu_quota", return_value=4):
            enough = commands._run(Path("."), commands.asked({**claim, "cpus": 2}, True), claim["check"], taken={"cpus": [3, 5], "shared": False})
        self.assertEqual((enough["cpus"], "cpus_asked" in enough), (2, False))


class TrialTimeTests(unittest.TestCase):
    """The batch of a trial's command claims has the claims' own time, however long, and never the trial's."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name).resolve() / "tree"
        (self.tree / "bench").mkdir(parents=True)
        (self.tree / "bench" / "bench.c").write_text(built.BENCH)
        long_build = [{"argv": ["cmake", "-B", "build"], "timeout": 600}, {"argv": ["cmake", "--build", "build"], "timeout": 1800}]
        self.plan = {"manifest": {"performance_commands": commands.listed([built.claim(build=long_build, timeout=1200)])}}
        self.found = {"prepare_checks": [], "run_seconds": check_trial.RUN_SECONDS, "queue_seconds": 600}
        # Both sides are built by their steps' limits and run once by the claim's: far more than the trial's own time.
        self.own = 2 * (600 + 1800) + 2 * 1200

    def test_a_node_is_asked_for_the_claims_limits_and_the_margin(self):
        sent = []

        def on_node(settings, found, directory, tree, checks, queue, run, heard=None, measure=None):
            sent.append((run, measure["budget"]))
            return None, {"cause": "queue_time_limit", "message": "no node"}
        with patch.object(check_trial, "_on_node", on_node), \
                patch.object(scope_baseline, "_git", return_value=subprocess.CompletedProcess([], 0, b"c" * 40 + b"\n", b"")):
            check_trial._commands(self.plan, self.found, {"kind": "slurm"}, {"kind": "slurm"}, Path("/trial"), self.tree, "a" * 40,
                                  Path("/trial/reduced/tree"), None, 45)
        self.assertEqual(check_trial.RUN_SECONDS, 900)
        self.assertEqual(sent, [(check_trial.COMMAND_MARGIN + self.own, check_trial.COMMAND_MARGIN + self.own - 120)])
        self.assertGreater(sent[0][0], 8 * check_trial.RUN_SECONDS)

    def test_a_batch_that_runs_here_has_the_same_time(self):
        given = []

        def measure_here(root, original, third, files, deadline, calibrate, snapshot):
            given.append(deadline - time.monotonic())
            return {"reason": None, "files": {item["path"]: {"reason": None, "runs": {"original": [], "candidate": []}} for item in files}}
        with patch.object(commands, "measure_here", measure_here), \
                patch.object(scope_baseline, "_git", return_value=subprocess.CompletedProcess([], 0, b"c" * 40 + b"\n", b"")):
            check_trial._commands(self.plan, self.found, {"kind": "local"}, {"kind": "local"}, Path("/trial"), self.tree, "a" * 40,
                                  Path("/trial/reduced/tree"), None, 45)
        left, = given
        self.assertAlmostEqual(left, check_trial.COMMAND_MARGIN + self.own, delta=5)


class NumberSourceTests(unittest.TestCase):
    """A number says where it is found by exactly one of regex, json and measured: in a declaration and in a contract."""

    def test_a_declared_number_that_names_no_source_or_two_is_refused(self):
        base = {"name": "rows_per_second", "direction": "higher"}
        for more, words in (({}, "says how the number is found by exactly one of regex and json"),
                            ({"regex": "([0-9.]+) rows/s", "json": "rate"}, "says how the number is found by exactly one of regex and json"),
                            ({"measured": "wall_seconds", "regex": "([0-9.]+) s", "direction": "lower"},
                             "is measured by the verifier and is an object .* it names neither regex nor json"),
                            ({"measured": "wall_seconds", "json": "seconds", "direction": "lower"},
                             "is measured by the verifier and is an object .* it names neither regex nor json")):
            with self.subTest(more=sorted(more)), self.assertRaisesRegex(ValueError, words):
                commands.listed([built.claim(numbers=[{**base, **more}])])
        for one in ({"regex": "([0-9.]+) rows/s"}, {"json": "rate"}, {"measured": "wall_seconds", "direction": "lower"}):
            kept, = commands.listed([built.claim(numbers=[{**base, **one}])])
            self.assertEqual(sum(key in kept["numbers"][0] for key in ("regex", "json", "measured")), 1)

    def test_a_contracts_number_that_names_no_source_or_two_is_refused(self):
        pending, = commands.pending(commands.listed([built.claim()]), {}, 20)
        frozen = commands.frozen(pending, {"reason": None, "runs": {"original": [run(500.0, "rows_per_second")] * 3}})
        frozen["numbers"][0]["id"] = "perf-1"
        good = performance.build_contract(".", SETTINGS, "0" * 40, None, [], {}, 0.0, commands=[frozen])
        self.assertEqual(performance._checked(json.loads(json.dumps(good))), good)
        number = good["commands"][0]["numbers"][0]
        self.assertEqual([key for key in ("regex", "json", "measured") if key in number], ["regex"])
        without = {key: value for key, value in number.items() if key != "regex"}
        for figure in (without, {**number, "json": "rate"}, {**number, "measured": "wall_seconds"},
                       {**number, "json": "rate", "measured": "wall_seconds"}):
            with self.subTest(figure=sorted(set(figure) & {"regex", "json", "measured"})), self.assertRaisesRegex(
                    ValueError, "a number of a command claim of the contract lacks its id, name, direction, criterion, pattern"):
                performance._checked({**good, "commands": [{**good["commands"][0], "numbers": [figure]}]})
        for one in ({"json": "rate"}, {"measured": "wall_seconds"}):
            performance._checked({**good, "commands": [{**good["commands"][0], "numbers": [{**without, **one}]}]})


class ErrorLinesTests(unittest.TestCase):
    """What a record keeps of a failed build's output beside its end: the compiler's message before a line that
    only holds the word."""

    MESSAGE = ["FAILED: CMakeFiles/lib.dir/src/llama-context.cpp.o",
               "/usr/bin/c++ -DNDEBUG -O3 -Wall -Werror=return-type -ferror-limit=0 -o CMakeFiles/lib.dir/src/llama-context.cpp.o "
               "-c src/llama-context.cpp",
               "src/llama-context.cpp:42:5: error: 'missing_name' was not declared in this scope",
               "   42 |     missing_name = 1;", "      |     ^~~~~~~~~~~~"]

    def output(self, name):
        """A parallel build: 80 progress lines, the step that failed, and 60 more lines of the jobs that still ran."""
        lines = ["[%d/160] Building CXX object CMakeFiles/lib.dir/src/%s-%d.cpp.o" % (index, name, index) for index in range(1, 81)]
        lines += self.MESSAGE
        lines += ["[%d/160] Building CXX object CMakeFiles/lib.dir/src/%s-%d.cpp.o with a long line of flags %s"
                  % (index, name, index, "-DX " * 15) for index in range(81, 141)]
        return "\n".join([*lines, "ninja: build stopped: subcommand failed."])

    def test_a_project_whose_sources_are_named_after_errors_keeps_the_compilers_message(self):
        expected = [*self.MESSAGE[2:], "[81/160] Building CXX object CMakeFiles/lib.dir/src/%s-81.cpp.o with a long line of flags "
                    + "-DX " * 15]
        for name in ("unit", "error"):  # src/error-1.cpp: every progress line holds the word
            with self.subTest(name=name):
                text = self.output(name)
                self.assertNotIn("missing_name", text[-commands.TAIL:])  # the end that is kept does not hold it
                self.assertEqual(commands.error_lines(text), [line % name if "%s" in line else line for line in expected])

    def test_what_is_a_message_and_what_only_holds_the_word(self):
        for line in ("src/a.c:12:5: error: unknown type name 'x'", "src/a.c:12: error unknown", "a.cpp(12): error C2065: 'x'",
                     "cc: error: no such file or directory: 'x.c'", "fatal error: x.h: No such file or directory",
                     "/usr/bin/ld: bench.o: undefined reference to `kernel_cost'", "ld: undefined symbol: kernel_cost",
                     "make: *** [Makefile:3: build/bench] Error 1", "CMake Error at CMakeLists.txt:4 (add_executable):",
                     "error[E0432]: unresolved import `crate::kernel`", "collect2: error: ld returned 1 exit status"):
            self.assertTrue(commands._ERROR_MESSAGE.search(line), line)
        for line in ("[1/160] Building CXX object src/error-1.cpp.o", "src/error.c:12:3: warning: unused variable",
                     "In file included from src/error.h:3:", "Error handling tests passed", "/usr/bin/c++ -Werror=return-type -c x.cpp"):
            self.assertFalse(commands._ERROR_MESSAGE.search(line), line)
        # A linker's failure that never says the word is kept by its own words, with what follows it.
        text = "\n".join(["cc -o build/bench bench.o", "/usr/bin/ld: bench.o: in function `main':",
                          "bench.c:(.text+0x11): undefined reference to `kernel_cost'", "done with errors"])
        self.assertEqual(commands.error_lines(text), ["bench.c:(.text+0x11): undefined reference to `kernel_cost'", "done with errors"])
        # An output with no message keeps the lines that hold the word, as before; one with neither keeps none.
        self.assertEqual(commands.error_lines("step one\nan error occurred\nstep two\n"), ["an error occurred", "step two"])
        self.assertEqual(commands.error_lines("all\nfine\n"), [])
        # At most MAX_ERROR_KEPT lines, each cut, the first message with what the compiler shows behind it.
        many = "\n".join("src/a.c:%d:1: error: %s" % (index, "x" * 400) for index in range(100))
        kept = commands.error_lines(many)
        self.assertEqual((len(kept), {len(line) for line in kept}, kept[0][:22]),
                         (commands.MAX_ERROR_KEPT, {commands.MAX_ERROR_LINE}, "src/a.c:0:1: error: xx"))
        self.assertEqual(kept, [line[:commands.MAX_ERROR_LINE] for line in many.splitlines()[:commands.MAX_ERROR_KEPT]])  # each once
        # Messages with other lines between them: the three lines behind the first count among the twenty.
        apart = "\n".join("src/a.c:%d:1: error: x\nnote one\nnote two\nnote three" % index for index in range(40))
        kept = commands.error_lines(apart)
        self.assertEqual((len(kept), kept[:5], kept[-1]),
                         (commands.MAX_ERROR_KEPT, ["src/a.c:0:1: error: x", "note one", "note two", "note three", "src/a.c:1:1: error: x"],
                          "src/a.c:16:1: error: x"))


class PageTests(unittest.TestCase):
    """What a host is told of them (the skill's page on the owner's checks)."""

    def test_the_page_says_whose_the_processors_are_and_which_build_a_candidate_is_held_against(self):
        root = Path(__file__).resolve().parents[1]
        page = " ".join((root / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8").split())
        for words in ("In a step of `build` it is all the processors the batch has, whatever `cpus` says of the runs",
                      "The processors are the measurement's own while its runs last: two measurements on one machine",
                      "says `cpus_shared` where its runs had to share theirs after all, and `cpus_had` where the place had fewer",
                      "by how much the worse of the two is worse than the better). The candidate is held against the better of the two "
                      "(`held_against` says which build that was)",
                      "holds the free ones as its own and takes only what is missing from another measurement's",
                      "(`cpus_contended` on the row, of the one that took them and of the one that held them)",
                      "A number of such a claim that reads slower decides nothing (`too_noisy`, with `cpus_contended`)",
                      "A criterion that says `widened` could not tell a difference smaller than its `allowed_percent`"):
            self.assertIn(words, page)
        document = " ".join((root / "docs" / "graph-rewrite.md").read_text(encoding="utf-8").split())
        for words in ("the lowest N that no other measurement of the account holds on the machine",
                      "the candidate's median is held against the better of the two builds' (`held_against`: `original` or "
                      "`original_again`)", "a build step's: all the batch has, since a step is not confined",
                      "holds the free ones as its own and takes what is missing from the others, first those no measurement shares yet",
                      "A criterion that reads `slower` while a run of its claim says `cpus_contended` decides nothing"):
            self.assertIn(words, document)
        self.assertNotIn("then runs on the first N as before", document)
        events = " ".join((root / "skills" / "nanolize-run" / "references" / "events-and-results.md").read_text(encoding="utf-8").split())
        for words in ("or the number read slower while another measurement ran on the processors of the claim's runs, and the benchmark "
                      "then says `cpus_contended`", "`cpus_contended` says that another measurement did run on them"):
            self.assertIn(words, events)


if __name__ == "__main__":
    unittest.main()
