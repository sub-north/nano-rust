# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What makes the numbers of a command claim steadier (performance_commands: ``cpus``, the original built twice,
the spread without the farthest repeat).

Measured on a shared node: a multi-threaded benchmark repeated to 7% to 16% where the scheduler moved it and to
0.7% to 2% on fixed processors; two builds of the same code differed by 8% and by 18%; and one run in eight or
ten was 16% slow, which three repeats rarely meet and five were undone by.
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nanolize import check_executor, performance, performance_commands as commands, verification

import test_performance_commands_build as built

AFFINITY = hasattr(os, "sched_setaffinity")


run = built.run


def runs(*figures):
    return [run({"rows_per_second": figure}) for figure in figures]


class ProcessorTests(unittest.TestCase):
    """A claim that declares processors: every run is confined to the same ones, and the batch asks for them."""

    def test_a_claim_may_declare_its_processors_and_one_that_does_not_has_no_such_key(self):
        kept, = commands.listed([built.claim(cpus=8)])
        self.assertEqual(kept["cpus"], 8)
        row, = commands.pending([kept], {}, 20)
        self.assertEqual((row["cpus"], commands.asked(row, True)["cpus"], commands.asked(row, False)["cpus"]), (8, 8, 8))
        plain, = commands.pending(commands.listed([built.claim()]), {}, 20)
        self.assertFalse("cpus" in plain or "cpus" in commands.asked(plain, False) or "cpus" in commands.listed([built.claim()])[0])
        for value in (0, -1, commands.MAX_CPUS + 1, "8", 8.0, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "kernel-speed: cpus must be an integer from 1 to 1024: the processors every run"):
                commands.listed([built.claim(cpus=value)])
        self.assertEqual(commands.review_notes([kept], 20)[1], "Performance command kernel-speed: rows_per_second (higher is better, up "
                         "to 20% worse allowed). Runs: 3 on each side, without a GPU, on the same 8 processors, at most 60 s each.")
        listed, = commands.results({"commands": [{**row, "status": "measured"}]}, [])
        self.assertEqual(listed["cpus"], 8)

    def test_the_processors_are_the_first_n_this_process_may_use_and_the_placeholder_is_their_number(self):
        with patch.object(commands.os, "sched_getaffinity", lambda pid: {9, 3, 5, 12, 7}, create=True):
            self.assertEqual((commands.confined(3), commands.confined(1), commands.confined(8)), ([3, 5, 7], [3], [3, 5, 7, 9, 12]))
        with patch.object(commands.os, "sched_getaffinity", side_effect=OSError("not here"), create=True):
            self.assertIsNone(commands.confined(3))  # a system that cannot say: the runs are where the scheduler puts them
        with patch.object(check_executor, "cpu_quota", return_value=6):
            self.assertEqual((commands.cores(), commands.cores(4), commands.cores(8)), (6, 4, 6))  # never more than it has

    def test_a_run_of_such_a_claim_is_started_confined_and_says_to_how_many(self):
        kept, = commands.listed([built.claim(argv=["build/bench", "-t", "{cpus}"], cpus=2)])
        row, = commands.pending([kept], {}, 20)
        started = []

        def process(tree, check, **more):
            started.append((check["argv"], check.get("_cpus")))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                    "duration_seconds": 0.1}
        with patch.object(commands.core, "_run_process", process), patch.object(commands, "confined", return_value=[4, 6]), \
                patch.object(check_executor, "cpu_quota", return_value=16):
            found = commands._run(Path("."), commands.asked(row, True), row["check"])
            self.assertEqual((started, found["cpus"]), ([(["build/bench", "-t", "2"], [4, 6])], 2))
            # A claim without processors is started as it was.
            started.clear()
            plain, = commands.pending(commands.listed([built.claim()]), {}, 20)
            self.assertNotIn("cpus", commands._run(Path("."), commands.asked(plain, True), plain["check"]))
            self.assertEqual(started, [(["build/bench"], None)])
        # Where the system cannot confine a run, it is started all the same and its record names no processors.
        with patch.object(commands.core, "_run_process", process), patch.object(commands, "confined", return_value=None):
            self.assertNotIn("cpus", commands._run(Path("."), commands.asked(row, True), row["check"]))

    def test_a_step_of_a_build_gets_the_processors_the_step_has_whatever_the_claim_says_of_its_runs(self):
        started = []

        def process(tree, check, **more):
            started.append((check["argv"], check.get("_cpus")))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "", "stderr": "", "duration_seconds": 0.1}
        # A step is not confined: ``-j {cpus}`` builds with all the batch has, sixteen here, where the claim's
        # runs are held to four (before, the build of such a claim ran four jobs on sixteen processors).
        for cpus in ({"cpus": 4}, {}):
            kept, = commands.listed([built.claim(**cpus, build=[{"argv": ["make", "-j", "{cpus}"]}])])
            item = commands.asked(commands.pending([kept], {}, 20)[0], True)
            started.clear()
            with patch.object(commands.core, "_run_process", process), patch.object(check_executor, "cpu_quota", return_value=16):
                commands._built(Path("/tree"), item, "original", None, time.monotonic() + 60, {})
            self.assertEqual(started, [(["make", "-j", "16"], None)])  # the number, and no confinement: a build is no timed run

    @unittest.skipUnless(AFFINITY and len(os.sched_getaffinity(0)) > 1, "needs processor affinity and two processors")
    def test_a_confined_process_and_what_it_starts_run_on_those_processors_and_the_verifier_keeps_its_own(self):
        before = os.sched_getaffinity(0)
        one = sorted(before)[-1]
        script = ("import os, subprocess, sys\n"
                  "print(sorted(os.sched_getaffinity(0)))\n"
                  "print(subprocess.run([sys.executable, '-c', 'import os; print(sorted(os.sched_getaffinity(0)))'], "
                  "capture_output=True, text=True).stdout.strip())\n")
        check, = verification._checks([{"name": "confined", "argv": [sys.executable, "-c", script], "timeout": 60}])
        with tempfile.TemporaryDirectory() as directory:
            result = verification._run_process(Path(directory), {**check, "_cpus": [one]})
            self.assertEqual((result["status"], result["stdout"].split("\n")[:2]), ("passed", [str([one])] * 2))
            self.assertEqual(os.sched_getaffinity(0), before)  # the verifier's own thread has its processors back
            free = verification._run_process(Path(directory), check)
            self.assertEqual(free["stdout"].split("\n")[0], str(sorted(before)))  # a check without them is not confined
        self.assertIsNone(verification._confine(None))
        self.assertIsNone(verification._confine([]))
        self.assertIsNone(verification._confine([10 ** 6]))  # processors the system has not: nothing is done
        self.assertEqual(os.sched_getaffinity(0), before)

    def test_a_batch_asks_the_scheduler_for_the_processors_its_claims_declare(self):
        def asked(settings, request, pool=1):
            executor = SimpleNamespace(settings=settings, _pool=lambda request: pool)
            return check_executor.SlurmExecutor._cpus(executor, request)
        claims = {"function": "measure", "arguments": {"files": [{"cpus": 8}, {"cpus": 2}, {}, "x"]}}
        self.assertEqual((asked({}, claims), asked({"cpus": 4}, claims), asked({"cpus": 16}, claims)), (8, 8, 16))
        # Any other batch, and a measurement of claims that declare none, asks for what it asked.
        self.assertEqual((asked({}, {"function": "measure", "arguments": {"files": [{}]}}),
                          asked({"cpus": 4}, {"function": "_run_checks", "arguments": {"files": [{"cpus": 8}]}}),
                          asked({"workers": 3}, {"function": "measure", "arguments": {}}),
                          asked({}, {"function": "knockouts"}, pool=5)), (1, 4, 3, 5))


class ArmsTests(unittest.TestCase):
    """A claim with a build is compared in three arms: what the original's two builds differ by is noise."""

    BUILT = {"status": "built", "seconds": 1.0, "steps": [{"status": "passed", "exit_code": 0, "seconds": 1.0}]}

    def row(self, **more):
        row, = commands.pending(commands.listed([built.claim(build=built.BUILD, **more)]), {}, 20)
        row = commands.frozen(row, {"reason": None, "builds": {"original": self.BUILT}, "runs": {"original": runs(500.0, 500.0, 500.0)}})
        row["numbers"][0]["id"] = "perf-1"
        return row

    def judged(self, original, again, candidate, **more):
        found = {"reason": None, "builds": {name: self.BUILT for name in ("original", "original_again", "candidate")},
                 "runs": {"original": original, "original_again": again, "candidate": candidate}}
        entry, = commands.compared(self.row(**more), found)
        return entry

    def test_the_three_programs_run_in_turns_another_first_in_every_repeat(self):
        ran = []

        def one(tree, item, made, limit=None, side=None):
            ran.append(tree)
            return run({"rows_per_second": 500.0})
        trees = {"original": "A", "original_again": "B", "candidate": "X"}
        sides = dict.fromkeys(trees)
        item = {"repeats": 4, "check": {"name": "c", "argv": ["x"], "timeout": 60}, "scripts": []}
        with patch.object(commands, "_run", one), patch.object(commands, "_built", return_value=self.BUILT):
            found = commands._runs(trees, {**item, "build": [{}]}, sides, time.monotonic() + 60)
            self.assertEqual("".join(ran), "ABX" "BXA" "XAB" "ABX")
            self.assertEqual((sorted(found["builds"]), [len(found["runs"][name]) for name in trees]),
                             (["candidate", "original", "original_again"], [4, 4, 4]))
            # A claim without a build has two arms, in the same batch too, and so has a trial's claim.
            for more in ({}, {"build": [{}], "apart": True}):
                ran.clear()
                found = commands._runs(trees, {**item, **more}, sides, time.monotonic() + 60)
                self.assertEqual(("".join(ran), sorted(found["runs"])), ("AX" "XA" "AX" "XA", ["candidate", "original"]))

    def test_a_batch_makes_a_second_tree_of_the_original_only_for_a_job_s_comparison_of_a_built_claim(self):
        from nanolize import leaf_test_validity as validity
        row = self.row()
        plain, = commands.pending(commands.listed([{**built.claim(), "id": "plain"}]), {}, 20)

        def trees(files, calibrate=False):
            made = []

            def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
                made.append(("built " if tree.parent.name == "built" else "") + tree.name)
                (tree / "bench").mkdir(parents=True)
                (tree / "bench" / "bench.c").write_text(built.BENCH)  # the claims' script, which a batch reads
                return None
            with tempfile.TemporaryDirectory() as directory, patch.object(validity, "export", export), \
                    patch.object(commands, "_runs", return_value={"reason": None, "runs": {}}):
                answer = commands.measure_here(Path(directory), {"root": "/original", "commit": "a" * 40}, {"commit": "c" * 40},
                                               files, time.monotonic() + 60, calibrate, None)
            self.assertIsNone(answer["reason"], answer)
            return made
        # The claims that are built have trees of their own (lent nothing: test_performance_commands_review).
        self.assertEqual(trees([commands.asked(row, False), commands.asked(plain, False)]),
                         ["original", "built original", "built original_again", "candidate", "built candidate"])
        self.assertEqual(trees([commands.asked(row, False)]), ["built original", "built original_again", "built candidate"])
        self.assertEqual(trees([commands.asked(plain, False)]), ["original", "candidate"])  # no claim of the batch is built
        self.assertEqual(trees([commands.asked(row, False, apart=True)]), ["built original", "built candidate"])  # a trial builds it once
        self.assertEqual(trees([commands.asked(row, True)], calibrate=True), ["built original"])  # the freeze

    def test_the_noise_of_the_two_builds_widens_what_is_allowed_and_too_much_of_it_decides_nothing(self):
        # The two builds agree: the candidate is held to the number's tolerance, as in two arms, against the
        # better of the two (a rate: the 505 of the second build).
        steady = self.judged(runs(500.0, 500.0, 500.0), runs(505.0, 505.0, 505.0), runs(390.0, 390.0, 390.0))
        self.assertEqual({key: steady.get(key) for key in ("status", "original", "original_again", "held_against", "noise_percent",
                                                           "allowed_percent", "widened", "slower_percent")},
                         {"status": "slower", "original": 500.0, "original_again": 505.0, "held_against": "original_again",
                          "noise_percent": 1.0, "allowed_percent": 20, "widened": None, "slower_percent": 29.5})
        self.assertEqual(steady["samples"]["original_again"], [505.0] * 3)
        # They differ by more than the tolerance: the allowed difference is that noise times performance.WIDEN, and
        # the record says so. The same candidate passes then, and one that is slower than that is still slower.
        self.assertEqual((performance.WIDEN, performance.MAX_ALLOWED_PERCENT), (1.25, 100))
        # (The noise is by how much the worse build is worse than the better: 500 rows a second against 375 is a
        # third more time for a row, whichever of the two was built first: test_performance_commands_judging.)
        noisy = self.judged(runs(500.0, 500.0, 500.0), runs(375.0, 375.0, 375.0), runs(390.0, 390.0, 390.0))
        self.assertEqual((noisy["status"], noisy["noise_percent"], noisy["allowed_percent"], noisy["widened"]), ("passed", 33.3, 42, True))
        slower = self.judged(runs(500.0, 500.0, 500.0), runs(375.0, 375.0, 375.0), runs(300.0, 300.0, 300.0))
        self.assertEqual((slower["status"], slower["slower_percent"], slower["allowed_percent"]), ("slower", 66.7, 42))
        # A second build that is faster is noise as well, and the one the candidate is held against.
        faster = self.judged(runs(500.0, 500.0, 500.0), runs(650.0, 650.0, 650.0), runs(400.0, 400.0, 400.0))
        self.assertEqual((faster["allowed_percent"], faster["held_against"], faster["slower_percent"]), (38, "original_again", 62.5))
        # More than a measurement can decide by: nothing is said of the candidate.
        wild = self.judged(runs(500.0, 500.0, 500.0), runs(50.0, 50.0, 50.0), runs(100.0, 100.0, 100.0))
        self.assertEqual((wild["status"], wild["reason"], wild["noise_percent"], wild["allowed_percent"], wild["widened"]),
                         ("inconclusive", "too_noisy", 900.0, 1125, True))
        # An owner's own tolerance above that limit is never too wide to decide by.
        wide = self.judged(runs(500.0, 500.0, 500.0), runs(500.0, 500.0, 500.0), runs(200.0, 200.0, 200.0), numbers=[
            {"name": "rows_per_second", "regex": r"speed: ([0-9.]+) rows/s", "direction": "higher", "tolerance_percent": 200}])
        self.assertEqual((wide["status"], wide["allowed_percent"], "widened" in wide), ("passed", 200, False))
        listed, = commands.results({"commands": [self.row()]}, [noisy], {commands.path("kernel-speed"): {"reason": None, "runs": {}}})
        self.assertEqual({key: listed["numbers"][0][key] for key in ("noise_percent", "allowed_percent", "widened", "original_again")},
                         {"noise_percent": 33.3, "allowed_percent": 42, "widened": True, "original_again": 375.0})
        self.assertEqual(performance._summary([noisy])["widened"], 1)  # the record's summary counts it

    def test_a_second_build_that_fails_or_prints_no_number_decides_nothing(self):
        for again in (runs(500.0, None, 500.0), [run({"rows_per_second": None}, "failed")], []):
            with self.subTest(again=len(again)):
                entry = self.judged(runs(500.0, 500.0, 500.0), again, runs(390.0, 390.0, 390.0))
                self.assertEqual((entry["status"], entry["reason"]), ("inconclusive", "original_failed"))
        zero = self.judged(runs(500.0, 500.0, 500.0), runs(0.0, 0.0, 0.0), runs(390.0, 390.0, 390.0))
        self.assertEqual((zero["status"], zero["reason"]), ("inconclusive", "not_positive"))
        # Two arms, as for a claim without a build: no noise is read and the tolerance decides.
        plain, = commands.compared(self.row(), {"reason": None, "runs": {"original": runs(500.0, 500.0, 500.0),
                                                                         "candidate": runs(390.0, 390.0, 390.0)}})
        self.assertEqual((plain["status"], plain["allowed_percent"], "noise_percent" in plain), ("slower", 20, False))


class SpreadTests(unittest.TestCase):
    """From five repeats on, the spread of a number's repeats is taken without the one farthest from the median."""

    def test_the_farthest_of_five_repeats_does_not_count_for_the_spread_and_four_repeats_are_read_as_they_were(self):
        self.assertEqual(commands.STEADY_REPEATS, 5)
        five = [100.0, 101.0, 99.0, 84.0, 100.5]  # one run in five was 16% slow
        self.assertEqual((commands.steady(five), commands.spread_percent(five)), ([100.0, 101.0, 99.0, 100.5], 2.0))
        self.assertEqual((commands.steady(five[:4]), commands.spread_percent(five[:4])), (five[:4], 17.09))  # all four count
        self.assertEqual(commands.spread_percent([100.0, 101.5, 99.0]), 2.5)
        # The median is of all of them, and one value is left out, however many are far.
        self.assertEqual(commands.spread_percent([100.0, 100.0, 100.0, 80.0, 120.0]), 20.0)
        self.assertEqual(commands.steady([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), [1.0] * 5)
        self.assertEqual(commands.spread_percent([1.0, 2.0, 3.0, 4.0, 100.0]), 100.0)  # (4 - 1) / 3, the median of all five
        self.assertIsNone(commands.spread_percent([0.0] * 5))

    def test_a_number_with_one_slow_repeat_in_five_is_a_criterion_and_its_record_says_how_the_spread_was_taken(self):
        row, = commands.pending(commands.listed([built.claim(repeats=5)]), {}, 20)
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": runs(100.0, 101.0, 99.0, 84.0, 100.5)}})
        number, = frozen["numbers"]
        self.assertEqual({key: number.get(key) for key in ("criterion", "spread_percent", "spread_without_farthest", "original", "samples")},
                         {"criterion": True, "spread_percent": 2.0, "spread_without_farthest": True, "original": 100.0,
                          "samples": [100.0, 101.0, 99.0, 84.0, 100.5]})
        # Two slow repeats in five are not steady, and three repeats are read as they always were.
        twice = commands.frozen(row, {"reason": None, "runs": {"original": runs(100.0, 101.0, 84.0, 84.0, 100.5)}})["numbers"][0]
        self.assertEqual((twice["criterion"], twice["reason"], twice["spread_percent"]), (False, "not_stable", 17.0))
        three, = commands.pending(commands.listed([built.claim(repeats=3)]), {}, 20)
        slow = commands.frozen(three, {"reason": None, "runs": {"original": runs(100.0, 84.0, 100.5)}})["numbers"][0]
        self.assertEqual((slow["criterion"], slow["spread_percent"], "spread_without_farthest" in slow), (False, 16.5, False))
        # In a comparison's batch the same holds of the original's repeats: one slow run in five decides nothing no more.
        number["id"] = "perf-1"
        entry, = commands.compared(frozen, {"reason": None, "runs": {"original": runs(100.0, 101.0, 99.0, 84.0, 100.5),
                                                                     "candidate": runs(98.0, 99.0, 97.0, 98.0, 80.0)}})
        self.assertEqual((entry["status"], entry["spread_percent"], entry["candidate_spread_percent"], entry["spread_without_farthest"]),
                         ("passed", 2.0, 2.04, True))


class SkillTests(unittest.TestCase):
    """What a host is told of them."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_page_and_the_skill_say_when_to_name_processors_and_how_a_built_claim_is_compared(self):
        page = " ".join((self.ROOT / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8").split())
        for words in ("`cpus` confines every run of the command to the same N processors of the node, on both sides, and makes "
                      "the batch ask the scheduler for at least N",
                      "from five repeats on, the spread of a number's repeats is taken without the one farthest from their median",
                      "A claim with a `build` is compared in three arms: the original is built twice",
                      "Do not set a tolerance below 20% for the numbers of a compiled program"):
            self.assertIn(words, page)
        skill = " ".join((self.ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text(encoding="utf-8").split())
        self.assertIn("A multi-threaded benchmark on the processor also names `cpus`, the processors its runs are confined to, "
                      "and five `repeats`", skill)


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class BuiltTwiceTests(built.Project):
    """The comparison of a built claim on the small C project: three trees, three programs."""

    def test_a_comparison_builds_the_original_in_two_trees_and_a_freeze_and_a_claim_without_a_build_in_one(self):
        started, real = [], commands.core._run_process

        def process(tree, check, **more):
            started.append((Path(tree).name, check["name"], check.get("_cpus")))
            return real(tree, check, **more)
        # A claim with a build and one whose command builds for itself, in one batch.
        plain = {**built.claim(argv=["sh", "-c", "mkdir -p own && cc -O1 -o own/bench bench/bench.c lib/kernel.c && own/bench"]),
                 "id": "plain"}
        with patch.object(commands.core, "_run_process", process):
            manifest, found, contract = self.frozen(built.claim(build=built.BUILD, cpus=1), plain)
            self.assertEqual({tree for tree, _, _ in started}, {"original"})  # the freeze: one tree
            self.assertEqual([row["status"] for row in found["rows"]], ["measured", "measured"])
            started.clear()
            slow = self.commit("slow-again", {"lib/kernel.c": built.KERNEL % 4000})
            record = self.compare(manifest, contract, slow)
        builds = [(tree, name) for tree, name, _ in started if "build" in name]
        self.assertEqual(builds, [(tree, "performance-build-kernel-speed-%d" % step)
                                  for tree in ("original", "original_again", "candidate") for step in (1, 2)])
        ran = [tree for tree, name, _ in started if name == "performance-command-kernel-speed"]
        self.assertEqual(ran, ["original", "original_again", "candidate", "original_again", "candidate", "original",
                               "candidate", "original", "original_again"])
        self.assertEqual([tree for tree, name, _ in started if name == "performance-command-plain"],
                         ["original", "candidate", "candidate", "original", "original", "candidate"])  # two arms
        # The built claim's runs are confined to the one processor it declares, the same on every arm; its build
        # and the other claim's runs are not.
        held = {cpus and tuple(cpus) for tree, name, cpus in started if name == "performance-command-kernel-speed"}
        self.assertEqual(len(held), 1)
        if AFFINITY:
            # One processor of this process's, which the measurement held for its runs: the lowest that no other
            # measurement of the account held then (performance_commands.processors).
            self.assertTrue(held <= {(number,) for number in os.sched_getaffinity(0)}, held)
        self.assertEqual({cpus for tree, name, cpus in started if name != "performance-command-kernel-speed"}, {None})
        first, second = record["benchmarks"]
        self.assertEqual((first["status"], first["original"], first["original_again"], first["candidate"], first["noise_percent"]),
                         ("slower", 500.0, 500.0, 250.0, 0.0))
        self.assertEqual((second["status"], second["candidate"], "original_again" in second), ("slower", 250.0, False))


if __name__ == "__main__":
    unittest.main()
