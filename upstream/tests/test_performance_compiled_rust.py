# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance for a leaf of Rust source, built for real: a toy crate of two modules through the
measurement kernel (performance.trial, build_contract, compare), with nothing replaced.

Rust is slowed by a factor, as Go is: every function of the leaf's own files takes its time again, through a
value the toolkit puts at the start of each function body in the copy it builds, and the two arms of the
original are built with the same files marked at a factor of zero. What that value decided is counted, and
the trial asks each measured workload once more, alone, what was counted while it ran. What is held here is
what only a build shows: the workload that calls the leaf's function takes clearly longer in the slowed arm
and is a criterion, the one that calls the neighbour module's function made no call into the leaf's file and
says so (``leaf_not_entered``: counted, whatever its times were), the builds of the original are the ones
marked at zero, a candidate of equal code passes and one that does the work three times is slower by two
measurements. The marks cost at every call into the leaf's file, so a workload of very many short calls takes
many times as long in the trial's builds as in the project's own: its contract (how often it is called in a
run, what one call takes) is calibrated on the original as it is built, which is what every comparison runs,
and the trial's marked arms by a run of their own.

And one design round: a scripted designer builds and runs its draft with the command in its workspace, and the
file it leaves there is tried by the real kernel and handed back for the contract.

What the clock decides is held with wide margins (a tolerance of 50%), never as a number, and a measurement
the machine was too noisy to decide is made once more. The classes skip themselves where cargo, rustc and a C
compiler (the linker) are not on PATH. A build of a fresh tree takes its time, so there is one trial and one
round. Where a sandbox program works a check runs with a home directory of its own, so the checks here name
the directories in which rustup's cargo finds its toolchain (rust_homes), as a host's check of a Rust project
does: without them the build fails on the original before anything of the crate is compiled.
tests/test_performance_compiled.py holds what needs no toolchain."""
import json
import time
import unittest
from unittest.mock import patch

import test_performance_compiled as toy
import test_performance_compiled_cpp as built
import test_performance_measure as measure
from test_compiled_knockout_real import rust_homes
from test_leaf_test_validity import POLICY

from nanolize import benchmark_generators, compiled, effort_runner, leaf_test_design, performance
from nanolize.capabilities import plan_capabilities
from nanolize.leaf_test_validity import validate_policy

RUST = compiled.toolkit("rust").available()["ok"]
QUICK = {"tolerance_percent": 50, "repetitions": 3, "max_repairs": 2}


def summing(multiplier, modulus):
    """A Rust file of one function whose call takes some milliseconds for three million terms: its time is what
    the slowdown spends again."""
    return ("pub fn sum(n: i64) -> i64 {\n    let mut total: i64 = 0;\n    let mut i: i64 = 0;\n    while i < n {\n"
            "        total += (i * %d) %% %d;\n        i += 1;\n    }\n    total\n}\n") % (multiplier, modulus)


# The leaf's file also holds a function of a few nanoseconds, for a workload that makes very many calls into it.
CORE = summing(7, 13) + ("\n#[inline(never)]\npub fn step(value: u64) -> u64 {\n"
                         "    value.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)\n}\n")
PROJECT = {"Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
           "src/lib.rs": "pub mod core;\npub mod other;\n", "src/core.rs": CORE, "src/other.rs": summing(5, 11)}
PATH = "tests/nanolize_contracts/core/bench_core.rs"
BENCH = ("use toy::core;\nuse toy::other;\n\npub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
         "        // Sums three million terms in the core module.\n"
         '        ("core_sum", Box::new(|| { std::hint::black_box(core::sum(std::hint::black_box(3000000))); })),\n'
         "        // Makes three hundred thousand steps of a sequence, each a call into the core module.\n"
         '        ("core_steps", Box::new(|| { let mut value: u64 = 1; for _ in 0..300000 { value = core::step(value); } '
         'std::hint::black_box(value); })),\n'
         "        // Sums three million terms in the other module, and nothing of this leaf.\n"
         '        ("other_sum", Box::new(|| { std::hint::black_box(other::sum(std::hint::black_box(3000000))); })),\n'
         "    ]\n}\n")
PLAN = {"selection": {"kept": ["core", "other"]},
        "capabilities": [{"id": "core", "files": ["src/core.rs"], "parent": None},
                         {"id": "other", "files": ["src/other.rs"], "parent": None}]}


@unittest.skipUnless(RUST, "no cargo, rustc and C compiler on PATH")
class TrialAndComparisonTests(toy.Tree):
    """One trial of a benchmark file of the leaf, its contract, and the comparison of two candidates."""
    FILES, BENCHES = PROJECT, {PATH: BENCH}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        shell = compiled.shell_of({}, "rust", cls.root)
        cls.check = performance.benchmark_check({"timeout": 120, "env": rust_homes()}, None, "performance-core-1", "core", PATH,
                                                compiled={"language": "rust", "shell": shell})
        cls.files = [{"path": PATH, "capability": "core", "check": cls.check, "functions": [
            {"name": "bench_core_sum", "measures": "Sums three million terms in the core module."},
            {"name": "bench_core_steps", "measures": "Makes three hundred thousand steps of a sequence, each a call into the core module."},
            {"name": "bench_other_sum", "measures": "Sums three million terms in the other module, and nothing of this leaf."}]}]
        for _ in range(2):
            with toy.Watched("rust") as cls.watched:
                cls.trial = performance.trial(cls.root, PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 1500)
            cls.tried, = cls.trial["files"]
            # A machine that holds processes up so much that two runs of the original differ beyond what a
            # measurement allows for decides nothing, and the kernel says so: the file is tried once more.
            if not any(case.get("reason") == "too_noisy" for case in cls.tried["cases"]):
                break
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"],
                                                  [{**cls.tried, "kind": "time"}], {"other": "designer_declined"},
                                                  cls.trial["seconds"])

    def compare(self, commit):
        """The comparison of ``commit`` with the original; once more where the machine was too noisy to decide."""
        for _ in range(2):
            record = performance.compare({"performance": dict(QUICK)}, PLAN, self.contract,
                                         original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": commit}, deadline=time.time() + 1500)
            if record["status"] != "inconclusive":
                break
        return record

    def test_the_toolkit_of_rust_slows_by_a_factor_and_names_the_leafs_file_as_what_it_slows(self):
        self.assertTrue(benchmark_generators.ROWS["compiled"].by_factor("rust"))
        self.assertTrue(benchmark_generators.ROWS["compiled"].counts(self.check))
        self.assertEqual(performance._units(self.root, PLAN, self.files), {"core": {"language": "rust", "slow": ["src/core.rs"]}})

    def test_the_contract_is_calibrated_on_the_original_as_it_is_built_and_the_marked_arms_by_a_run_of_their_own(self):
        nothing, at = {"slow": [], "knock": []}, lambda factor: {"slow": ["src/core.rs"], "knock": [], "factor": factor}  # noqa: E731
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
        at = lambda factor: {"slow": ["src/core.rs"], "knock": [], "factor": factor}  # noqa: E731
        self.assertEqual(marks, {"original": at(0.0), "original_again": at(0.0), "candidate": at(1.0)})

    def test_a_workload_in_the_leaf_is_a_criterion_and_one_that_never_enters_it_says_so_by_the_counts(self):
        inside, _, outside = self.tried["cases"]
        self.assertEqual((self.tried["reason"], self.trial["place"]["kind"]), (None, "local"), self.tried)
        # With the function of src/core.rs taking its time twice, the workload that calls it takes clearly longer.
        self.assertEqual((inside["function"], inside["criterion"], inside["language"]), ("bench_core_sum", True, "rust"), inside)
        self.assertGreater(inside["slowed_percent"], inside["allowed_percent"], inside)
        # The one that calls the neighbour module's function is no criterion, and not because of its times: the
        # slowed program counted no call into the leaf's file while it ran. It keeps what was measured of it.
        self.assertEqual((outside["function"], outside["criterion"], outside["reason"], outside["language"]),
                         ("bench_other_sum", False, "leaf_not_entered", "rust"), outside)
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
        self.assertEqual((item["path"], item["language"], item["check"]), (PATH, "rust", self.check))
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

    def test_a_candidate_of_equal_code_passes_and_one_that_does_the_work_three_times_is_slower(self):
        record = self.compare(self.commit("equal", {"src/core.rs": CORE + "// the same code, written again\n"}))
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-2"]["status"], by_id["perf-1"]["language"]),
                         ("passed", "passed", "passed", "rust"), by_id)
        self.sampled(by_id["perf-2"])
        # The workload that is no criterion is measured and reported all the same, with why it decides nothing.
        self.assertEqual((by_id["perf-3"]["status"], by_id["perf-3"]["reason"]), ("measured", "leaf_not_entered"), by_id)
        record = self.compare(self.commit("slower", {"src/core.rs": CORE.replace("while i < n {", "while i < 3 * n {")}))
        by_id = {item["id"]: item for item in record["benchmarks"]}
        # A comparison marks nothing and counts nothing: the candidate's own code is what is slower.
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["confirmed"], by_id["perf-1"]["language"]),
                         ("failed", "slower", True, "rust"), by_id)
        self.assertGreater(by_id["perf-1"]["slower_percent"], 100, by_id["perf-1"])
        self.assertEqual((by_id["perf-2"]["status"], by_id["perf-3"]["status"]), ("passed", "measured"), by_id)


# What the designer of the leaf core writes: a benchmark file with one workload in the leaf.
CORE_BENCH = ("use toy::core;\n\npub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
              "        // Sums three million terms in the core module.\n"
              '        ("core_sum", Box::new(|| { std::hint::black_box(core::sum(std::hint::black_box(3000000))); })),\n'
              "    ]\n}\n")


@unittest.skipUnless(RUST, "no cargo, rustc and C compiler on PATH")
class DesignTests(built.Project):
    """design_tests for the benchmark file of a Rust leaf: the designer's own run of its draft and the kernel's
    trial are real; the run before the sessions is a stand-in (tests/test_compiled_design_job.py holds it). The
    manifest names no build shell: the crate's Cargo.toml says how it is built."""
    FILES, SHELLS, ENV = {"src/core.rs": CORE}, None, rust_homes()
    COMMON = {name: text for name, text in PROJECT.items() if name != "src/core.rs"}

    def test_a_designers_draft_builds_and_runs_and_the_file_it_left_is_tried_and_handed_back(self):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        records = leaf_test_design.compiled_designs(plan, tree)
        self.assertEqual({leaf: record["language"] for leaf, record in records.items()}, {"core": "rust"})
        runner = effort_runner.normalize_runner_config({"runner_argv": self.leaf_runner()})
        self.answers.write_text(json.dumps({"core": [{"write": {"bench_core.rs": CORE_BENCH}, "try": True}]}))
        measured = {}
        with patch.object(leaf_test_design, "_compiled_probe", lambda tree, record, until=None, files=(), edition=None: (None, None)):
            accepted, rejected, failures, head = leaf_test_design.design_tests(
                tree, base, plan, ["core"], validate_policy({**POLICY, "strict": False, "budget_seconds": 1500}), None, directory,
                identity, runner, None, 1, time.time() + 3000, compiled=records, gpu=False, covered=["core"],
                performance=QUICK, measure=["core"], measured=measured)
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        session, = self.sessions()
        # The session's own run of its draft: built against its copy of the crate, the workload run, its report written.
        told = session["payload"]["performance"]
        self.assertEqual((told["language"], told["file"], told["draft_command"], told["tolerance_percent"]),
                         ("rust", "bench_<name>.rs", ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"], 50))
        self.assertEqual(session["drafts"], {"bench_core.rs": {"exit": compiled.PASSED, "stderr": "", "report": True}}, session["drafts"])
        # The file it left is read as it lies there, tried by the kernel, and handed back with its language.
        entry, = measured["files"]
        path = "tests/nanolize_contracts/core/bench_core.rs"
        self.assertEqual((entry["path"], entry["kind"], entry["capability"], entry["content"], performance.language(entry["check"])),
                         (path, "time", "core", CORE_BENCH, "rust"))
        case, = entry["cases"]
        self.assertEqual((case["function"], case["criterion"], case["measures"]),
                         ("bench_core_sum", True, "Sums three million terms in the core module."), case)
        self.assertGreater(case["slowed_percent"], case["allowed_percent"], case)
        self.assertEqual((measured["place"]["kind"], measured["leaves"], (tree / path).read_text()), ("local", {}, CORE_BENCH))
        self.assertEqual(measure.git(tree, "rev-parse", "HEAD"), head)
        # As the job freezes it: a contract whose file says its language.
        contract = performance.build_contract(tree, QUICK, head, measured["place"],
                                              [{key: value for key, value in item.items() if key != "content"}
                                               for item in measured["files"]], measured["leaves"], measured["seconds"])
        self.assertEqual((contract["files"][0]["language"], contract["summary"]["criteria"]), ("rust", 1))


if __name__ == "__main__":
    unittest.main()
