# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance for a leaf of Go source, built for real: a toy Go module of two packages through
the measurement kernel (performance.trial, build_contract, compare), with nothing replaced, and a whole job.

Go is slowed by a factor: every function of the leaf's own files takes its time again, through a statement
the toolkit puts at the start of each function body in the copies it builds. So the trial marks the slowed
arm with the factor and, since that statement itself costs, both arms of the original with the same files at
a factor of zero (the three arms then differ by the factor alone). What that statement decided is counted,
and the trial asks each measured workload once more, alone, what was counted while it ran.

What is held here is what only a build shows. The workload that runs the leaf's function takes clearly longer
in the slowed arm and is a criterion; the one that runs the other package's function made no call into the
leaf's file and says so (``leaf_not_entered``: counted, whatever its times were); a candidate that does the
work three times is slower by two measurements. The marks cost at every call into the leaf's file, so a
workload of very many short calls takes many times as long in the trial's builds as in the project's own:
its contract (how often it is called in a run, what one call takes) is calibrated on the original as it is
built, which is what every comparison runs, the trial's marked arms by a run of their own, and the marks
are off again when the file is done. The job, on a module of one leaf: a Submit without any command for a
pytest file, the design step that writes the test file, the benchmark file and the contract, and the
comparison of a candidate of equal code.

What the clock decides is held with wide margins (a tolerance of 50%), never as a number, and a measurement
the machine was too noisy to decide is made once more. The classes skip themselves where ``go`` is not on PATH.
A Go build of a fresh tree takes its time, so there is one trial and one comparison, and one job.
tests/test_performance_compiled.py holds what needs no toolchain."""
import time
import unittest

import test_performance_compiled as toy
import test_performance_compiled_cpp as built
import test_performance_measure as measure

from nanolize import benchmark_generators, compiled, performance
from nanolize.job_tools import freeze, ledger, read_state

GO = compiled.toolkit("go").available()["ok"]
QUICK = {"tolerance_percent": 50, "repetitions": 3, "max_repairs": 2}


def summing(package, multiplier):
    """A Go file of one function whose calls take about a millisecond for a million terms: its time is what the
    slowdown spends again."""
    return ("package %s\n\n// Sum sums count terms.\nfunc Sum(count uint64) uint64 {\n\tvar value, total uint64 = 1, 0\n"
            "\tfor index := uint64(0); index < count; index++ {\n\t\tvalue = value*%s + 1442695040888963407\n"
            "\t\ttotal ^= value >> 33\n\t}\n\treturn total\n}\n") % (package, multiplier)


# The leaf's file also holds a function of a few nanoseconds, for a workload that makes very many calls into it.
CORE = summing("core", "6364136223846793005") + (
    "\n// Step is one step of a sequence.\n//\n//go:noinline\nfunc Step(value uint64) uint64 {\n"
    "\treturn value*6364136223846793005 + 1442695040888963407\n}\n")
PROJECT = {"go.mod": "module example.test/calc\n\ngo 1.21\n", "core/sum.go": CORE, "other/sum.go": summing("other", "2862933555777941757")}
PATH = "tests/nanolize_contracts/core/bench_core.go"
BENCH = ('//go:build nanolize\n\npackage bench\n\nimport (\n\t"example.test/calc/core"\n\t"example.test/calc/other"\n\t"nanolize"\n)\n\n'
         "var sink uint64\n\nfunc init() {\n\t// Sums a million terms in the core package.\n"
         '\tnanolize.Bench("core_sum", func() { sink = core.Sum(1000000) })\n'
         "\t// Makes three hundred thousand steps of a sequence, each a call into the core package.\n"
         '\tnanolize.Bench("core_steps", func() {\n\t\tvalue := uint64(1)\n\t\tfor index := 0; index < 300000; index++ {\n'
         "\t\t\tvalue = core.Step(value)\n\t\t}\n\t\tsink = value\n\t})\n"
         "\t// Sums a million terms in the other package, and nothing of this leaf.\n"
         '\tnanolize.Bench("other_sum", func() { sink = other.Sum(1000000) })\n}\n')
PLAN = {"selection": {"kept": ["core", "other"]},
        "capabilities": [{"id": "core", "files": ["core/sum.go"], "parent": None},
                         {"id": "other", "files": ["other/sum.go"], "parent": None}]}


@unittest.skipUnless(GO, "no go on PATH")
class TrialAndComparisonTests(toy.Tree):
    """One trial of a benchmark file of the leaf, its contract, and the comparison of a slower candidate."""
    FILES, BENCHES = PROJECT, {PATH: BENCH}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        shell = compiled.shell_of({}, "go", cls.root)
        cls.check = performance.benchmark_check({"timeout": 120}, None, "performance-core-1", "core", PATH,
                                                compiled={"language": "go", "shell": shell})
        cls.files = [{"path": PATH, "capability": "core", "check": cls.check, "functions": [
            {"name": "bench_core_sum", "measures": "Sums a million terms in the core package."},
            {"name": "bench_core_steps", "measures": "Makes three hundred thousand steps of a sequence, each a call into the core package."},
            {"name": "bench_other_sum", "measures": "Sums a million terms in the other package, and nothing of this leaf."}]}]
        for _ in range(2):
            with toy.Watched("go") as cls.watched:
                cls.trial = performance.trial(cls.root, PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 1500)
            cls.tried, = cls.trial["files"]
            # A machine that holds processes up so much that two runs of the original differ beyond what a
            # measurement allows for decides nothing, and the kernel says so: the file is tried once more.
            if not any(case.get("reason") == "too_noisy" for case in cls.tried["cases"]):
                break
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"],
                                                  [{**cls.tried, "kind": "time"}], {"other": "designer_declined"},
                                                  cls.trial["seconds"])

    def test_the_toolkit_of_go_slows_by_a_factor_and_names_the_leafs_file_as_what_it_slows(self):
        self.assertTrue(benchmark_generators.ROWS["compiled"].by_factor("go"))
        self.assertTrue(benchmark_generators.ROWS["compiled"].counts(self.check))
        self.assertEqual(performance._units(self.root, PLAN, self.files), {"core": {"language": "go", "slow": ["core/sum.go"]}})

    def test_the_contract_is_calibrated_on_the_original_as_it_is_built_and_the_marked_arms_by_a_run_of_their_own(self):
        nothing, at = {"slow": [], "knock": []}, lambda factor: {"slow": ["core/sum.go"], "knock": [], "factor": factor}  # noqa: E731
        kinds = self.watched.kinds()
        # The first run of the file is the original as the project builds it: no mark. Then the two arms of the
        # original are marked at a factor of zero, one run of the marked original calibrates the trial, and every
        # measuring run of an original arm is of the marked one. When the file is done, the marks are off again.
        self.assertEqual(kinds[:2], [("original", "plain", nothing), ("original", "marked", at(0.0))])
        self.assertEqual({(arm, marks.get("factor")) for arm, kind, marks in kinds[2:] if kind == "measure"},
                         {("original", 0.0), ("original_again", 0.0), ("candidate", 1.0)})
        self.assertEqual((self.watched.marks[-1], self.watched.left[-1]),
                         ({"original": nothing, "original_again": nothing, "candidate": at(1.0)},
                          {"original": nothing, "original_again": nothing, "candidate": at(1.0)}))
        # The workload of very many short calls: each call into the leaf's file costs the mark, so in the trial's
        # builds one call of the workload takes several times what it takes in the project's own. It is a
        # benchmark all the same (not too slow), and a criterion: its calls take their time twice.
        steps, found = self.tried["cases"][1], self.watched.found[-1]["cases"]["bench_core_steps"]
        self.assertEqual((steps["function"], steps["criterion"], steps.get("reason")), ("bench_core_steps", True, None), steps)
        self.assertGreaterEqual(found["calls"], 3 * found["trial_calls"], found)
        # What the contract keeps of it is the plain program's: the calls of the calibration on the original as
        # it is, and what one call takes there, so that a comparison's sample of it is of the runner's length;
        # with the calls of the marked calibration it would be a small part of that.
        self.assertEqual((steps["calls"], steps["original_seconds"]), (found["calls"], found["original_seconds"]))
        # (Wide margins: the runner fixes the calls by one call of its own, on a machine that others load.)
        sample = steps["calls"] * steps["original_seconds"]
        self.assertGreater(sample, performance.BUILT_SAMPLE_SECONDS / 8, steps)
        self.assertLess(sample, 5 * performance.BUILT_SAMPLE_SECONDS, steps)
        self.assertLess(found["trial_calls"] * steps["original_seconds"], sample / 3, found)
        # The measuring runs were given the trial's own calls, on all three arms.
        asked = {(arm, options["calls"]["bench_core_steps"]) for arm, options, _ in self.watched.runs
                 if options.get("calls") is not None and "bench_core_steps" in options["calls"] and not options.get("counts")}
        self.assertEqual(asked, {(arm, found["trial_calls"]) for arm in performance.ARMS})
        self.assertGreater(self.watched.found[-1]["marked_seconds"], 0)
        # Where this process's processors were allotted to it (a scheduler's allocation), every run of the file,
        # the two that calibrate among them, was confined to the one processor that the measurement of a built
        # file holds; on a machine that every process shares, none was. Both calibrations asked the runner for
        # a sample of half a second.
        held = {tuple(cpus) if cpus is not None else None for cpus in self.watched.confined}
        if performance._allotted():
            self.assertEqual((len(held), {len(cpus) for cpus in held}), (1, {performance.BUILT_CPUS}), held)
        else:
            self.assertEqual(held, {None})
        self.assertEqual([options["sample_seconds"] for _, options, _ in self.watched.runs[:2]], [performance.BUILT_SAMPLE_SECONDS] * 2)

    def test_the_arms_of_the_trial_differ_by_the_factor_alone(self):
        marks = {arm: marks for arm, kind, marks in self.watched.kinds() if kind == "measure"}  # as each measuring run found its tree
        at = lambda factor: {"slow": ["core/sum.go"], "knock": [], "factor": factor}  # noqa: E731
        self.assertEqual(marks, {"original": at(0.0), "original_again": at(0.0), "candidate": at(1.0)})

    def test_a_workload_in_the_leaf_is_a_criterion_and_one_that_never_enters_it_says_so_by_the_counts(self):
        inside, _, outside = self.tried["cases"]
        self.assertEqual((self.tried["reason"], self.trial["place"]["kind"]), (None, "local"), self.tried)
        # With the function of core/sum.go taking its time twice, the workload that calls it takes clearly longer.
        self.assertEqual((inside["function"], inside["criterion"], inside["language"]), ("bench_core_sum", True, "go"), inside)
        self.assertGreater(inside["slowed_percent"], inside["allowed_percent"], inside)
        # The one that calls the other package's function is no criterion, and not because of its times: the
        # slowed program counted no call into the leaf's file while it ran. It keeps what was measured of it.
        self.assertEqual((outside["function"], outside["criterion"], outside["reason"], outside["language"]),
                         ("bench_other_sum", False, "leaf_not_entered", "go"), outside)
        self.assertGreaterEqual(outside["calls"], 1)
        self.assertIn("slowed_percent", outside)
        found = self.watched.found[-1]["cases"]
        self.assertEqual((found["bench_core_sum"]["status"], "entered" in found["bench_core_sum"]), ("measured", False))
        self.assertEqual((found["bench_other_sum"]["status"], found["bench_other_sum"]["entered"]), ("measured", False))
        # Each measured workload was asked once, alone, on the slowed arm: the leaf's own made calls into the
        # file, at the trial's factor; the other made none.
        (first, _, second) = self.watched.counting
        self.assertEqual([(arm, options["only"], options["calls"], status) for arm, options, status, _ in (first, second)],
                         [("candidate", ["bench_core_sum"], {"bench_core_sum": 1}, "passed"),
                          ("candidate", ["bench_other_sum"], {"bench_other_sum": 1}, "passed")])
        self.assertGreaterEqual(first[3]["calls"], 1, first)
        self.assertEqual((second[3]["calls"], first[3]["factor"], second[3]["factor"]), (0, 1000000, 1000000), (first, second))
        self.assertEqual(performance.explained(outside, QUICK),
                         "bench_other_sum: leaf_not_entered: the slowed build counted no call into this leaf's own source "
                         "files while this workload ran, so it does not run the leaf's code: what it calls is defined in "
                         "other files. Time work that calls a function those files define.")
        self.assertEqual(measure.git(self.root, "status", "--porcelain", "--ignored"), "")

    def test_the_contract_says_the_language_and_which_workload_decides(self):
        item, = self.contract["files"]
        self.assertEqual((item["path"], item["language"], item["check"]), (PATH, "go", self.check))
        self.assertEqual([(case["id"], case["function"], case["criterion"], case.get("reason")) for case in item["cases"]],
                         [("perf-1", "bench_core_sum", True, None), ("perf-2", "bench_core_steps", True, None),
                          ("perf-3", "bench_other_sum", False, "leaf_not_entered")])
        self.assertIs(performance._checked(self.contract), self.contract)

    def sampled(self, benchmark):
        """A comparison's record of the workload of short calls: measured with the contract's calls, which are the
        plain program's, so that the timed calls of a run take about what the runner samples."""
        self.assertEqual(benchmark["calls"], self.contract["files"][0]["cases"][1]["calls"], benchmark)
        sample = benchmark["calls"] * benchmark["seconds"]["original"]
        self.assertGreater(sample, performance.BUILT_SAMPLE_SECONDS / 8, benchmark)
        self.assertLess(sample, 5 * performance.BUILT_SAMPLE_SECONDS, benchmark)

    def test_a_candidate_that_does_the_work_three_times_is_slower_by_two_measurements(self):
        commit = self.commit("slower", {"core/sum.go": CORE.replace("index < count;", "index < 3*count;")})
        for _ in range(2):
            record = performance.compare({"performance": dict(QUICK)}, PLAN, self.contract,
                                         original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": commit}, deadline=time.time() + 1500)
            if record["status"] != "inconclusive":  # (too noisy to decide: once more)
                break
        by_id = {item["id"]: item for item in record["benchmarks"]}
        # A comparison marks nothing: the candidate's own code is what is slower.
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["confirmed"], by_id["perf-1"]["language"]),
                         ("failed", "slower", True, "go"), by_id)
        self.assertGreater(by_id["perf-1"]["slower_percent"], 100, by_id["perf-1"])
        # The workload of short calls, whose function the candidate left as it was, passes; the one that never
        # enters the leaf is measured and decides nothing.
        self.assertEqual((by_id["perf-2"]["status"], by_id["perf-3"]["status"], by_id["perf-3"]["reason"], by_id["perf-3"]["language"]),
                         ("passed", "measured", "leaf_not_entered", "go"), by_id)
        self.sampled(by_id["perf-2"])


# What the designer of the leaf core writes: a test of Go's own that enters the leaf's code, and a benchmark file
# with one workload in the leaf.
FOLDER = "tests/nanolize_contracts/core/"
CORE_TEST = ('//go:build nanolize\n\npackage core_test\n\nimport (\n\t"testing"\n\n\t"example.test/calc/core"\n)\n\n'
             "func TestSum(t *testing.T) {\n\tif core.Sum(0) != 0 || core.Sum(3) == core.Sum(4) {\n"
             '\t\tt.Fatal("the sum of no term, and two sums that differ")\n\t}\n}\n')
CORE_BENCH = ('//go:build nanolize\n\npackage bench\n\nimport (\n\t"example.test/calc/core"\n\t"nanolize"\n)\n\n'
              "var sink uint64\n\nfunc init() {\n\t// Sums a million terms in the core package.\n"
              '\tnanolize.Bench("core_sum", func() { sink = core.Sum(1000000) })\n}\n')


@unittest.skipUnless(GO, "no go on PATH")
class JobTests(built.Job):
    """A whole controller job on a Go module with performance acceptance on (every selected leaf is measured):
    its Submit, its freeze with the design step, a candidate and the comparison of its performance. The manifest
    names no build shell: the module's go.mod says how it is built."""
    FILES, COMMON, SHELLS = {"core/sum.go": CORE}, {"go.mod": PROJECT["go.mod"]}, None
    ANSWERS = {"core": [{"write": {"sum_test.go": CORE_TEST, "bench_core.go": CORE_BENCH}}]}
    AUTHORED = {"go.mod": PROJECT["go.mod"], "core/sum.go": CORE + "\n// written again\n"}

    def test_a_job_on_a_go_leaf_designs_its_benchmark_file_freezes_the_contract_and_compares_a_candidate(self):
        self.designed(scope="leaves")
        # The design step wrote the test file and the benchmark file, and says the language of each.
        record = self.read("designed-tests.json")
        self.assertEqual((record["rejected"], record["runner_failures"]), ([], []), record)
        self.assertEqual([(item["path"], item["capability"], item["language"]) for item in record["accepted"]],
                         [(FOLDER + "sum_test.go", "core", "go")])
        row, = record["performance"]
        self.assertEqual((row["path"], row["capability"], row["kind"], row["functions"], row["criteria"], row["language"]),
                         (PATH, "core", "time", 1, 1, "go"), row)
        # The contract: the file with its language, its check the toolkit's command, its workload a criterion
        # (the slowed build counted its calls into the leaf's file: nothing says that it never entered).
        contract = performance.contract(self.job_dir)
        item, = contract["files"]
        self.assertEqual((item["path"], item["language"], item["check"]["argv"][0], performance.language(item["check"])),
                         (PATH, "go", compiled.MARKER, "go"))
        self.assertEqual([(case["id"], case["function"], case["criterion"]) for case in item["cases"]],
                         [("perf-1", "bench_core_sum", True)])
        self.assertEqual((contract["leaves"], contract["summary"]["criteria"]), ({"core": {"criteria": 1}}, 1))
        session, = self.sessions()
        self.assertEqual((session["payload"]["performance"]["language"], session["payload"]["performance"]["file"]),
                         ("go", "bench_<name>.go"))
        # The rest of the freeze, and a candidate of equal code: its behavior is accepted, and its performance is
        # compared on the contract's benchmark.
        self.assertEqual(freeze.order(self.config), ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"))
        for name in ("capture_baseline", "seal_contract"):
            self.step(name)
        self.assertEqual(self.step("run_agent", {"role": "implement"})["outcome"], "completed")
        candidate = self.step("save_candidate", {"reason": "The first implementation"})["candidate_id"]
        self.assertEqual(self.step("compare_behavior")["outcome"], "checks_passed")
        result = self.step("compare_performance")
        if result["outcome"] == "inconclusive":  # the machine was too noisy to decide: such a comparison may be made again
            result = self.step("compare_performance")
        self.assertEqual((result["outcome"], result["criteria"], result["passed"], result["place"]), ("passed", 1, 1, "local"), result)
        entry, compared = ledger.latest(read_state(self.config), "performance")
        benchmark, = compared["benchmarks"]
        self.assertEqual((entry["candidate"], compared["status"], benchmark["id"], benchmark["status"], benchmark["language"],
                          benchmark["file"]), (candidate, "passed", "perf-1", "passed", "go", PATH), compared)


if __name__ == "__main__":
    unittest.main()
