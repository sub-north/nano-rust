# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark files of a JavaScript or TypeScript leaf in the measuring kernel: the generator's row, the arms
of a trial and of a comparison, and the contract, on a small project whose test runner is a stand-in.

The stand-in is a program at the place vitest's is (node_modules/vitest/vitest.mjs), started by the real
Node: it loads the test file it is given as vitest does (a TypeScript file as a module, its ``test`` from
the package "vitest") and runs the tests the file registers. The project's workloads say how long they
work (test_es_slowdown.CLOCK: the clocks are the test's), so nothing here waits for a machine. A project
under a real vitest or Jest is measured where NANOLIZE_TEST_NODE_MODULES names an install."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import (benchmark_generators, check_executor, ecosystems, es_bench, es_benchmarks, es_slowdown, languages,
                      leaf_test_validity, performance)
from nanolize import verification as core
import test_performance_measure as measure
from test_es_slowdown import CLOCK, busy

NODE = shutil.which("node")
MODULES = os.environ.get("NANOLIZE_TEST_NODE_MODULES")
PLACE = "tests/nanolize_contracts/leaf/"
BENCH_PATH = PLACE + "bench_leaf.timed.ts"
OTHER_PATH = "tests/nanolize_contracts/other/bench_other.timed.ts"
CALLS_PATH = PLACE + "bench_calls.timed.ts"
OFTEN_PATH = PLACE + "bench_often.timed.ts"
# The toy projects' paths are written out here; they are the names the toolkit gives a benchmark file.
assert BENCH_PATH == PLACE + es_bench.file_name("leaf"), es_bench.file_name("leaf")
TEMPLATE = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                     "--outputFile={junit_path}"], "env": {"CI": "1"}, "timeout": 60}
JEST = {"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots", "tests/nanolize_contracts",
                 "--testMatch", "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"], "timeout": 60}
PYTEST = {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
QUICK = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
# The values a sentence of a trial may name, each written as the place a table held for it: a row of the tables
# of sentences renders its entry of the prompt catalog from such values, so a row given these is the sentence.
FIELDS = {name: "{" + name + "}" for name in ("slowed", "allowed", "limit", "times", "error")}
PLAN = {"selection": {"kept": ["leaf", "other"]},
        "capabilities": [{"id": "leaf", "files": ["src/leaf.ts"], "parent": None},
                         {"id": "other", "files": ["src/other.ts"], "parent": None}],
        "inventory": {"src/leaf.ts": {}, "src/other.ts": {}}}

# The stand-in for vitest: its program, the package a test file imports ``test`` from, and how it reads a
# TypeScript file (as the module it is: the project's files hold no types).
PROGRAM = """import { register } from "node:module";
import { pathToFileURL } from "node:url";
import * as fs from "node:fs";
register("./loader.mjs", import.meta.url);
const words = process.argv.slice(2);
const file = words.find((word) => /\\.test\\.[a-z]+$/.test(word));
const report = (words.find((word) => word.startsWith("--outputFile=")) || "=").split("=")[1];
if (fs.existsSync("clock.mjs")) { await import(pathToFileURL(process.cwd() + "/clock.mjs").href); }
globalThis.nanolizeStandInTests = [];
let failed = 0;
try {
  await import(pathToFileURL(process.cwd() + "/" + file).href);
  for (const [, body] of globalThis.nanolizeStandInTests) {
    try { await body(); } catch (error) { failed += 1; console.error(String(error && error.stack || error)); }
  }
} catch (error) { failed += 1; console.error(String(error && error.stack || error)); }
if (report) { fs.writeFileSync(report, "<testsuites></testsuites>"); }
process.exit(failed || !globalThis.nanolizeStandInTests.length ? 1 : 0);
"""
LOADER = """import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
export async function load(url, context, nextLoad) {
  if (url.endsWith(".ts")) {
    return { format: "module", shortCircuit: true, source: readFileSync(fileURLToPath(url), "utf8") };
  }
  return nextLoad(url, context);
}
"""
PACKAGE = """export const test = (name, body) => { globalThis.nanolizeStandInTests.push([name, body]); };
export const vi = { useRealTimers() {}, importActual(name) { return import(name); } };
"""
LEAF = """export function work(n) { nanolizeTick(n); return n; }
export function broken() { throw new TypeError("as written"); }
export async function later(n) { nanolizeTick(n); return n; }
export function tiny() { return 1; }
"""
OTHER = "export function wait(n) { nanolizeTick(n); return n; }\n"
MORE = "export function more() { return 3; }\n"
BENCH = """import { work, broken } from "../../../src/leaf.ts";
import { wait } from "../../../src/other.ts";

// A call of 20 milliseconds in the leaf.
export function bench_inside() { work(20000); }

/** A call of 20 milliseconds in another module, and nothing of this leaf. */
export const bench_outside = () => { wait(20000); };

// Throws on the original.
export function bench_throws() { broken(); }
"""
OTHER_BENCH = """import { wait } from "../../../src/other.ts";

// A call of 20 milliseconds in the other leaf.
export function bench_other() { wait(20000); }
"""
# A workload that enters the leaf twenty thousand times for nothing and works elsewhere for 20 milliseconds.
CALLS_BENCH = """import { tiny } from "../../../src/leaf.ts";

// Twenty thousand calls of a function of the leaf that does nothing, around work of 20 milliseconds elsewhere.
export function bench_calls() {
  for (let index = 0; index < 20000; index += 1) { tiny(); }
  nanolizeTick(20000);
}
"""
# The same with four hundred thousand such calls: marked, one call of the workload takes many times its time.
OFTEN_BENCH = CALLS_BENCH.replace("index < 20000", "index < 400000").replace("bench_calls", "bench_often").replace(
    "Twenty thousand calls", "Four hundred thousand calls")
FUNCTIONS = [{"name": "bench_inside", "measures": "A call of 20 milliseconds in the leaf."},
             {"name": "bench_outside", "measures": "A call of 20 milliseconds in another module, and nothing of this leaf."},
             {"name": "bench_throws", "measures": "Throws on the original."}]
STAND_IN = {"node_modules/vitest/vitest.mjs": PROGRAM, "node_modules/vitest/loader.mjs": LOADER,
            "node_modules/vitest/index.mjs": PACKAGE,
            "node_modules/vitest/package.json": json.dumps({"name": "vitest", "type": "module", "exports": "./index.mjs"})}


git = measure.git


write = measure.write


class RowTests(unittest.TestCase):
    """The row "node" of the table of benchmark generators, function by function."""

    def setUp(self):
        self.row = benchmark_generators.of(languages.NODE)
        self.vitest, self.jest = ecosystems.forms(ecosystems.NODE)

    def test_a_leaf_of_es_modules_has_the_row_of_its_own_generator(self):
        self.assertIsInstance(self.row, es_benchmarks.Node)
        self.assertEqual((self.row.name, self.row.native, self.row.needs_command, self.row.count_files, self.row.no_unit),
                         ("node", False, True, False, "no_exclusive_source"))
        self.assertIs(benchmark_generators.ROWS[benchmark_generators.NODE], self.row)
        # A file is found by the language it names; a prepared check by what the measurement put on it.
        self.assertIs(benchmark_generators.for_file({"path": BENCH_PATH, "language": "node", "check": {"argv": ["node"]}}), self.row)
        self.assertIs(benchmark_generators.for_check({"argv": ["node"], "_generator": "node"}), self.row)
        self.assertTrue(benchmark_generators.for_check({"argv": ["node", "x"]}).native)
        self.assertTrue(benchmark_generators.of("python").native)

    def test_the_record_of_a_design_is_the_form_of_its_designed_tests(self):
        self.assertEqual(es_benchmarks.record(TEMPLATE), {"language": "node", "form": self.vitest})
        self.assertEqual(es_benchmarks.record(JEST), {"language": "node", "form": self.jest})
        # A command that starts neither test runner runs no benchmark of an ES module; nor does no command.
        for template in (PYTEST, {"argv": ["npx", "mocha", "{test_file}"]}, None):
            self.assertIsNone(es_benchmarks.record(template))

    def test_a_benchmark_file_is_named_after_the_test_runner_of_the_design(self):
        vitest, jest = es_benchmarks.record(TEMPLATE), es_benchmarks.record(JEST)
        self.assertEqual([self.row.file_name("node", record) for record in (None, vitest, jest)],
                         ["bench_<name>.timed.ts", "bench_<name>.timed.ts", "bench_<name>.timed.js"])
        self.assertEqual(self.row.payload("node", jest), {"language": "node", "file": "bench_<name>.timed.js", "runner": "jest"})
        for path, record, expected in (
                (BENCH_PATH, vitest, True), (BENCH_PATH, jest, False), (BENCH_PATH, None, True),
                (PLACE + "bench_leaf.timed.js", jest, True), (PLACE + "bench_leaf.timed.js", vitest, False),
                (PLACE + "bench_leaf.timed.js", None, True),
                (PLACE + "deeper/bench_leaf.timed.ts", vitest, False), ("tests/nanolize_contracts/other/bench_leaf.timed.ts", vitest, False),
                (PLACE + "deeper/bench_leaf.timed.ts", None, False), ("tests/nanolize_contracts/other/bench_leaf.timed.ts", None, False),
                (PLACE + "bench_leaf.py", None, False), (PLACE + "bench_leaf.timed.test.ts", None, False),
                (PLACE + "leaf.test.ts", vitest, False), (PLACE + "bench_Leaf.timed.ts", vitest, False), (None, vitest, False)):
            with self.subTest(path=path, record=record and record["form"]["runner"]):
                self.assertEqual(self.row.is_file(path, "leaf", "node", record), expected)

    def test_the_check_is_the_one_command_with_the_file_and_a_run_puts_the_runners_test_file_there(self):
        check = self.row.check(TEMPLATE, "performance-leaf-1", "leaf", BENCH_PATH, None, es_benchmarks.record(TEMPLATE))
        self.assertEqual(check, {"name": "performance-leaf-1", "env": {"CI": "1"}, "timeout": 60, "compare": "exit",
                                 "inputs": [BENCH_PATH],
                                 "argv": ["node", "node_modules/vitest/vitest.mjs", "run", BENCH_PATH, "--reporter=junit",
                                          "--outputFile={junit_path}"]})
        self.assertEqual(TEMPLATE["env"], {"CI": "1"})  # the template is not changed
        core._checks([check])  # a check the verifier takes, so one a contract may keep
        # The devices are hidden from a workload of the processor, and a file of gpu claims asks for one GPU.
        on_cpu = self.row.check({**TEMPLATE, "inputs": ["data"], "gpus": 2}, "n", "leaf", BENCH_PATH, "cpu")
        self.assertEqual((on_cpu["env"], on_cpu["inputs"], on_cpu["gpus"]),
                         ({"CI": "1", "CUDA_VISIBLE_DEVICES": ""}, ["data", BENCH_PATH], 2))
        on_gpu = self.row.check({**TEMPLATE, "gpus": 2}, "n", "leaf", BENCH_PATH, "gpu")
        self.assertEqual((on_gpu["env"], on_gpu["gpus"]), ({"CI": "1"}, 1))
        # One run: the runner's test file where the benchmark file stands, and the two variables the runner reads.
        options = {"calls": {"bench_inside": 5}, "only": ["bench_inside"]}
        prepared = {**core._checks([check])[0], "_generator": "node", "_file": BENCH_PATH}
        self.assertEqual(self.row.run(prepared, "/scratch/run/times.json", options), {
            "argv": ["node", "node_modules/vitest/vitest.mjs", "run", PLACE + "bench_leaf.timed.test.ts", "--reporter=junit",
                     "--outputFile=/scratch/run/times.json.cases"],
            "env": {"CI": "1", es_bench.REPORT: "/scratch/run/times.json", es_bench.OPTIONS: json.dumps(options, sort_keys=True)}})
        # Also where the command names the file inside a word, and under Jest.
        inside = self.row.check({"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "--dir=.", "--include={test_file}",
                                          "--outputFile={junit_path}"]}, "n", "leaf", BENCH_PATH)
        self.assertEqual(self.row.run({**inside, "_file": BENCH_PATH}, "/r/t.json", {})["argv"][4],
                         "--include=" + PLACE + "bench_leaf.timed.test.ts")
        jest = self.row.check(JEST, "n", "leaf", PLACE + "bench_leaf.timed.js")
        self.assertEqual(self.row.run({**jest, "_file": PLACE + "bench_leaf.timed.js"}, "/r/t.json", {})["argv"][2],
                         PLACE + "bench_leaf.timed.test.js")

    def test_the_kernels_run_of_a_prepared_check_is_the_rows(self):
        check = {**self.row.check(TEMPLATE, "n", "leaf", BENCH_PATH), "_generator": "node", "_file": BENCH_PATH}
        seen = []

        with tempfile.TemporaryDirectory() as tree:
            runner = Path(tree) / es_bench.runner_file(BENCH_PATH, es_bench.form_of(TEMPLATE))

            def once(where, again):
                # The run's test file is in the tree while the run lasts, as the verifier writes it.
                seen.append((again, str(where), runner.read_text() == es_bench.runner_text(BENCH_PATH, es_bench.form_of(TEMPLATE))))
                return {"status": "passed", "duration_seconds": 0.1}
            with patch.object(core, "_run_check_once", once):
                performance._run(tree, check, {"calls": None}, 30)
            (ran, where, there), = seen
            self.assertEqual((where, there, os.path.lexists(runner)), (tree, True, False))  # and gone when the run ended
        self.assertEqual(ran["argv"][3], PLACE + "bench_leaf.timed.test.ts")
        report = ran["env"][es_bench.REPORT]
        self.assertEqual((os.path.isabs(report), ran["argv"][5], json.loads(ran["env"][es_bench.OPTIONS]), ran["env"]["CI"]),
                         (True, "--outputFile=" + report + ".cases", {"calls": None}, "1"))
        self.assertIn(str(Path(report).parent), ran["_writable"])
        self.assertEqual(ran["timeout"], 30)

    def test_the_benchmarks_of_a_file_are_its_exported_functions_with_the_comment_above_each(self):
        text = ('import { parse } from "../../../src/leaf";\n'
                "// Parses a list of a thousand numbers.\n// claim: parse-speed\n"
                "export function bench_parse(data) { parse(data); }\n"
                "export const setup_parse = () => \"1,2\";\n"
                "/**\n * Parses nothing.\n * claim: first\n * claim: last\n */\n"
                "export async function bench_empty() { await parse(\"\"); }\n"
                "export function* bench_gen() { yield 1; }\n"
                "function bench_hidden() {}\n")
        self.assertEqual(self.row.benchmarks({"content": text, "path": BENCH_PATH, "language": "node"}), [
            ("bench_parse", "Parses a list of a thousand numbers.", None, "parse-speed"),
            ("bench_empty", "Parses nothing.", None, "last"),
            ("bench_gen", "", "is a generator", None), ("bench_hidden", "", "is not exported", None)])
        self.assertEqual(self.row.benchmarks({"content": "export function bench_a() {}\n"}), [("bench_a", "", None, None)])
        self.assertIsNone(self.row.benchmarks({"content": "export function bench_a() {", "path": BENCH_PATH}))

    def test_the_sentences_of_a_trial_are_those_of_an_es_module(self):
        plain, claimed = self.row.sentences(), self.row.sentences(True)
        self.assertEqual(set(plain), {"slowdown_not_detected", "fails_on_original", "no_function_bodies", "no_exclusive_source",
                                      "not_reported", "fails_when_slowed", "too_slow_marked"})
        self.assertIn("async function or a generator", plain["slowdown_not_detected"](FIELDS))
        self.assertIn("this capability", claimed["slowdown_not_detected"](FIELDS))
        self.assertEqual({key: claimed[key] for key in plain if key != "slowdown_not_detected"},
                         {key: plain[key] for key in plain if key != "slowdown_not_detected"})
        case = {"function": "bench_a", "reason": "fails_on_original", "error_type": "TypeError", "language": "node"}
        self.assertEqual(performance.explained(case, QUICK),
                         "bench_a: fails_on_original: the function threw TypeError on the original, or the file did not load there.")
        self.assertIn("the function raised TypeError", performance.explained({**case, "language": None}, QUICK))
        slow = {"function": "bench_a", "reason": "slowdown_not_detected", "slowed_percent": 3.0, "allowed_percent": 20,
                "language": "node"}
        self.assertIn("taking twice as long this workload ran 3% slower; a candidate may be 20% slower",
                      performance.explained(slow, QUICK))
        self.assertIn("this capability's own functions", performance.explained(slow, QUICK, claimed=True))
        # A reason the row has no sentence of its own for is said as it is of every benchmark.
        self.assertEqual(performance.explained({"function": "bench_a", "reason": "too_slow", "language": "node"}, QUICK),
                         performance.explained({"function": "bench_a", "reason": "too_slow"}, QUICK))


class Repository(unittest.TestCase):
    """A small TypeScript project of two leaves under the stand-in for vitest, committed."""

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("needs a node on PATH")
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.base = Path(cls.temporary.name)
        cls.root = cls.base / "tree"
        cls.root.mkdir()
        git(cls.root, "init", "-q", ".")
        write(cls.root, {**STAND_IN, "clock.mjs": CLOCK, "package.json": json.dumps({"name": "sample", "type": "module"}),
                         "src/leaf.ts": LEAF, "src/other.ts": OTHER, BENCH_PATH: BENCH, OTHER_PATH: OTHER_BENCH,
                         CALLS_PATH: CALLS_BENCH, OFTEN_PATH: OFTEN_BENCH})
        git(cls.root, "add", "-A", "--force")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.head = git(cls.root, "rev-parse", "HEAD")
        row = benchmark_generators.of(languages.NODE)
        cls.check = row.check(TEMPLATE, "performance-leaf-1", "leaf", BENCH_PATH)
        cls.other_check = row.check(TEMPLATE, "performance-other-1", "other", OTHER_PATH)

    @classmethod
    def commit(cls, branch, files):
        """A commit on ``branch`` that changes ``files`` of the original; the checkout is left at the original."""
        git(cls.root, "checkout", "-q", "-b", branch, cls.head)
        write(cls.root, files)
        git(cls.root, "add", "-A", "--force")
        git(cls.root, "commit", "-q", "-m", branch)
        commit = git(cls.root, "rev-parse", "HEAD")
        git(cls.root, "checkout", "-q", cls.head)
        return commit


def factors(tree):
    """{file: the factor its functions are wrapped with, None for a file as the project has it} of the two
    source files of an arm, and whether the arm holds the runner's test file as the verifier writes it."""
    import re
    found = {}
    for name in ("src/leaf.ts", "src/other.ts"):
        marked = re.search(r"factor: ([0-9.]+)", (Path(tree) / name).read_text())
        found[name] = float(marked.group(1)) if marked else None
    return found


@contextlib.contextmanager
def watched(arms, runs=None, marked=None):
    """Stand-ins that note what each arm of a file's measurement holds when the file's turn comes
    (performance._time_file: ``runner`` says whether anything stands where the run's test file is written),
    what the two arms of the original hold when the file is done (``after``) with what the kernel found of it
    (``answer``), and, in ``runs``, whether each run found there the test file as the verifier writes it; then
    measure."""
    real, once = performance._time_file, core._run_check_once

    def time_file(trees, check, *arguments, **named):
        runner = Path(es_bench.runner_file(check["_file"], es_bench.form_of(check)))
        arms.append({"file": check["_file"], **{
            arm: {**factors(tree), "runner": os.path.lexists(Path(tree) / runner), "bench": (Path(tree) / check["_file"]).read_text()}
            for arm, tree in trees.items() if not arm.endswith("/before") and tree is not None}})
        answer = real(trees, check, *arguments, **named)
        # When the file is done: what the two arms of the original hold again, and what the kernel found of the file.
        arms[-1].update(after={arm: factors(trees[arm]) for arm in ("original", "original_again")}, answer=answer)
        return answer

    def run_once(tree, check, *arguments, **named):
        if runs is not None and "_file" in check:
            runner = Path(tree) / es_bench.runner_file(check["_file"], es_bench.form_of(check))
            runs.append(not runner.is_symlink() and runner.is_file()
                        and runner.read_text() == es_bench.runner_text(check["_file"], es_bench.form_of(check)))
            if marked is not None:
                # (the file, the arm's side, whether the run calibrates, what it finds of the two source files)
                calibrates = json.loads(check["env"][es_bench.OPTIONS]).get("calls") is None
                marked.append((check["_file"], Path(tree).name.split("-")[0], calibrates, factors(tree)))
        return once(tree, check, *arguments, **named)
    with patch.object(performance, "_time_file", time_file), patch.object(core, "_run_check_once", run_once):
        yield


class TrialAndComparisonTests(Repository):
    """The freeze side and the evidence side on the project, where the checks run here."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.files = [{"path": BENCH_PATH, "capability": "leaf", "check": cls.check, "functions": FUNCTIONS, "language": "node"}]
        cls.trial = performance.trial(cls.root, PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 600)
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"],
                                                  [{**cls.trial["files"][0], "kind": "time"}], {"other": "designer_declined"},
                                                  cls.trial["seconds"])
        cls.config = {"performance": dict(QUICK)}

    def compare(self, commit, contract=None, seconds=600):
        return performance.compare(self.config, {}, contract or self.contract, original={"root": self.root, "commit": self.head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + seconds)

    def test_a_workload_inside_the_leaf_is_a_criterion_and_one_outside_is_not(self):
        item, = self.trial["files"]
        self.assertIsNone(item["reason"], item)
        cases = {case["function"]: case for case in item["cases"]}
        self.assertEqual({name: (case["criterion"], case.get("reason")) for name, case in cases.items()},
                         {"bench_inside": (True, None), "bench_outside": (False, "slowdown_not_detected"),
                          "bench_throws": (False, "fails_on_original")})
        # The leaf's functions spent their time again: twice as long, by the test's own clock.
        self.assertAlmostEqual(cases["bench_inside"]["slowed_percent"], 100, delta=2)
        self.assertAlmostEqual(cases["bench_outside"]["slowed_percent"], 0, delta=2)
        self.assertAlmostEqual(cases["bench_inside"]["original_seconds"], 0.02, delta=0.001)
        self.assertEqual(cases["bench_throws"]["error_type"], "TypeError")
        self.assertEqual({case["language"] for case in item["cases"]}, {"node"})
        # What a designer reads of the two that decide nothing, in the words of an ES module.
        lines = [performance.explained(case, QUICK) for case in item["cases"] if not case["criterion"]]
        self.assertIn("what an async function or a generator of the leaf does itself", lines[0])
        self.assertIn("the function threw TypeError on the original", lines[1])

    def test_the_arms_of_a_trial_differ_by_the_factor_of_one_leaf_and_each_run_has_the_runners_test_file(self):
        files = [*self.files, {"path": OTHER_PATH, "capability": "other", "check": self.other_check, "language": "node",
                               "functions": [{"name": "bench_other", "measures": "A call of 20 milliseconds in the other leaf."}]}]
        arms, runs, marked = [], [], []
        with watched(arms, runs, marked):
            trial = performance.trial(self.root, PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 600)
        self.assertEqual([[case["criterion"] for case in item["cases"]] for item in trial["files"]], [[True, False, False], [True]])
        by_file = {arm["file"]: arm for arm in arms}
        self.assertEqual(set(by_file), {BENCH_PATH, OTHER_PATH})
        plain = {"src/leaf.ts": None, "src/other.ts": None}
        for path, own in ((BENCH_PATH, "src/leaf.ts"), (OTHER_PATH, "src/other.ts")):
            seen = by_file[path]
            self.assertEqual(set(seen) - {"file", "after", "answer"}, {"original", "original_again", "candidate"})
            # When a file's turn comes both arms of the original are the original as it is (the file before it
            # left them so), and the third arm holds the file's own leaf slowed and nothing else of the batch.
            for arm in ("original", "original_again"):
                self.assertEqual({name: seen[arm][name] for name in plain}, plain, (path, arm))
            self.assertEqual({name: seen["candidate"][name] for name in plain}, {**plain, own: 1.0}, path)
            # No arm holds the runner's test file when a file's turn comes: it is in a tree for one run.
            self.assertEqual({seen[arm]["runner"] for arm in ("original", "original_again", "candidate")}, {False}, path)
            # What each run of the file found. The first, which calibrates its contract: the original as it is.
            # The second, which calibrates the trial's own arms: the original with the file's own leaf marked and
            # spending nothing. A measuring run in an arm of the original: the same, the other leaf as it is. In
            # the third arm: the leaf slowed. So the three arms differ by the factor of one leaf alone.
            found = [(side, calibrates, state) for file, side, calibrates, state in marked if file == path]
            self.assertEqual(found[:2], [("original", True, plain), ("original", True, {**plain, own: 0.0})], path)
            self.assertEqual([calibrates for _, calibrates, _ in found].count(True), 2, path)
            measuring = [(side, state) for side, calibrates, state in found if not calibrates]
            self.assertEqual({side for side, _ in measuring}, {"original", "original_again", "slowed"})
            for side, state in measuring:
                self.assertEqual(state, {**plain, own: 1.0 if side == "slowed" else 0.0}, (path, side))
            # When the file is done both arms of the original are the original again.
            self.assertEqual(seen["after"], {"original": plain, "original_again": plain}, path)
        # Every run found the test file there as the verifier writes it.
        self.assertGreater(len(runs), 6)
        self.assertEqual(set(runs), {True})
        # The checkout the design works in holds neither a wrapped function nor a test file of the runner's.
        self.assertEqual(factors(self.root), {"src/leaf.ts": None, "src/other.ts": None})
        self.assertFalse((self.root / PLACE / "bench_leaf.timed.test.ts").exists())
        self.assertEqual(git(self.root, "status", "--porcelain"), "")

    def test_the_contract_keeps_the_file_with_its_language_and_its_check_as_words(self):
        self.contract and performance._checked(json.loads(json.dumps(self.contract)))
        item, = self.contract["files"]
        self.assertEqual((item["path"], item["language"], item["kind"], item["capability"]), (BENCH_PATH, "node", "time", "leaf"))
        self.assertEqual(item["check"]["argv"], ["node", "node_modules/vitest/vitest.mjs", "run", BENCH_PATH, "--reporter=junit",
                                                 "--outputFile={junit_path}"])
        self.assertNotIn("_file", json.dumps(self.contract))
        self.assertEqual([(case["id"], case["function"], case["criterion"]) for case in item["cases"]],
                         [("perf-1", "bench_inside", True), ("perf-2", "bench_outside", False), ("perf-3", "bench_throws", False)])
        self.assertEqual(self.contract["leaves"], {"leaf": {"criteria": 1}, "other": {"criteria": 0, "reason": "designer_declined"}})
        # A contract whose file names a language that is not its check's is not read.
        for wrong in ("python", "cpp", 5):
            with self.assertRaises(ValueError, msg=wrong):
                performance._checked({**self.contract, "files": [{**item, "language": wrong}]})

    def test_the_original_against_itself_passes_and_its_arms_are_the_original_as_it_is(self):
        arms = []
        with watched(arms):
            record = self.compare(self.head)
        self.assertEqual(record["status"], "passed", record)
        found = {item["function"]: item for item in record["benchmarks"]}
        self.assertEqual({name: (item["status"], item.get("language")) for name, item in found.items()},
                         {"bench_inside": ("passed", "node"), "bench_outside": ("measured", "node"),
                          "bench_throws": ("not_measured", "node")})
        self.assertAlmostEqual(found["bench_inside"]["slower_percent"], 0, delta=2)
        seen, = arms
        # No arm of a comparison is wrapped: nothing is slowed there. Nor does one hold the runner's test file.
        self.assertEqual({arm: (seen[arm]["src/leaf.ts"], seen[arm]["src/other.ts"], seen[arm]["runner"])
                          for arm in ("original", "original_again", "candidate")},
                         dict.fromkeys(("original", "original_again", "candidate"), (None, None, False)))

    def test_a_slower_candidate_fails_whatever_it_put_where_the_benchmark_and_the_runners_file_are(self):
        runner = PLACE + "bench_leaf.timed.test.ts"
        slower = self.commit("slower", {
            "src/leaf.ts": LEAF.replace("nanolizeTick(n); return n; }\nexport function broken", "nanolizeTick(n * 1.6); return n; }\nexport function broken"),
            # A benchmark file of its own that does no work, and a test file of its own where the runner's is written.
            BENCH_PATH: "export function bench_inside() {}\nexport function bench_outside() {}\n",
            runner: 'import { test } from "vitest";\ntest("mine", () => {});\n'})
        arms, runs = [], []
        with watched(arms, runs):
            record = self.compare(slower)
        self.assertEqual(record["status"], "failed", record)
        found = {item["function"]: item for item in record["benchmarks"]}
        # (The workload outside the leaf is no criterion: it is measured and decides nothing.)
        self.assertEqual((found["bench_inside"]["status"], found["bench_outside"]["status"]), ("slower", "measured"))
        self.assertAlmostEqual(found["bench_inside"]["slower_percent"], 60, delta=3)
        seen, = arms
        # The candidate's own file at the runner's place was taken out before the arm's commit (so no run changes
        # the arm), the benchmark file is the original's, and every run had the verifier's test file.
        self.assertEqual((seen["candidate"]["runner"], seen["candidate"]["bench"], set(runs)), (False, BENCH, {True}))
        # A link at the runner's place is replaced too, and nothing is written through it.
        self.commit("linked", {"notes.txt": "a candidate of equal code\n"})
        git(self.root, "checkout", "-q", "linked")
        os.symlink("../../../src/leaf.ts", self.root / runner)
        git(self.root, "add", "-A", "--force")
        git(self.root, "commit", "-q", "-m", "a link")
        linked = git(self.root, "rev-parse", "HEAD")
        git(self.root, "checkout", "-q", self.head)
        self.assertEqual(self.compare(linked)["status"], "passed")

    def test_a_workload_that_throws_on_the_candidate_is_a_failed_benchmark(self):
        throwing = self.commit("throwing", {"src/leaf.ts": LEAF.replace("nanolizeTick(n); return n; }\nexport function broken",
                                                                         'throw new RangeError("gone"); }\nexport function broken')})
        record = self.compare(throwing)
        found = {item["function"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], found["bench_inside"]["status"], found["bench_inside"].get("error_type")),
                         ("failed", "error", "RangeError"))
        self.assertEqual(found["bench_outside"]["status"], "measured")

    def test_a_leaf_with_nothing_a_slowdown_can_wrap_is_not_measured_and_says_why(self):
        def tried(plan, files=None, changed=None):
            head = self.commit("try-%d" % len(git(self.root, "branch").splitlines()), changed) if changed else None
            if head:
                git(self.root, "checkout", "-q", head)
            try:
                found = performance.trial(self.root, plan, files or self.files, QUICK, {"light_seconds": 60}, time.time() + 600)
            finally:
                git(self.root, "checkout", "-q", self.head)
            return [(item["reason"], [case.get("reason") for case in item["cases"]]) for item in found["files"]]
        # No JavaScript or TypeScript file of its own: the leaf's file is shared, or it is no ES module.
        shared = {**PLAN, "capabilities": [{"id": "leaf", "files": ["src/leaf.ts"], "parent": None},
                                           {"id": "other", "files": ["src/leaf.ts", "src/other.ts"], "parent": None}]}
        self.assertEqual(tried(shared), [("no_exclusive_source", ["no_exclusive_source"] * 3)])
        typed = {**PLAN, "capabilities": [{"id": "leaf", "files": ["src/types.d.ts"], "parent": None}, PLAN["capabilities"][1]]}
        self.assertEqual(tried(typed), [("no_exclusive_source", ["no_exclusive_source"] * 3)])
        line = performance.explained({"function": "bench_inside", "reason": "no_exclusive_source", "language": "node"}, QUICK)
        self.assertIn("no JavaScript or TypeScript source file of its own", line)
        # Only functions a slowdown leaves: nothing is wrapped, and no arm is measured.
        waiting = tried(PLAN, changed={"src/leaf.ts": "export async function work(n) { nanolizeTick(n); return n; }\n"
                                       "export async function broken() {}\n"})
        self.assertEqual(waiting, [("no_function_bodies", ["no_function_bodies"] * 3)])
        # A module of the leaf that is a link: nothing is written through it.
        os.symlink("other.ts", self.root / "src" / "linked.ts")
        try:
            linked = {**PLAN, "capabilities": [{"id": "leaf", "files": ["src/leaf.ts", "src/linked.ts"], "parent": None},
                                               PLAN["capabilities"][1]]}
            git(self.root, "add", "-A", "--force")
            git(self.root, "commit", "-q", "-m", "a linked module")
            self.assertEqual(tried(linked), [("symlinked_source", ["symlinked_source"] * 3)])
        finally:
            git(self.root, "checkout", "-q", "-B", "with-link")
            git(self.root, "checkout", "-q", self.head)
        self.assertEqual((self.root / "src" / "other.ts").read_text(), OTHER)


    def test_what_marking_a_call_costs_is_not_taken_for_a_slowdown_of_the_leaf(self):
        # A workload that only enters the leaf, very often, and works elsewhere: almost none of its time is the
        # leaf's. Marking a function costs every call of it a little (here: the clock readings of the mark), so
        # against an original that is not marked the slowed arm reads much slower, by the mark and not by the
        # factor. Both arms of the original are marked while the file is tried: the arms differ by the factor alone.
        files = [{"path": CALLS_PATH, "capability": "leaf", "check": {**self.check, "name": "performance-leaf-2",
                                                                      "argv": [word.replace(BENCH_PATH, CALLS_PATH) for word in self.check["argv"]],
                                                                      "inputs": [CALLS_PATH]},
                  "functions": [{"name": "bench_calls", "measures": "Calls of nothing, and work elsewhere."}], "language": "node"}]
        case, = performance.trial(self.root, PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 600)["files"][0]["cases"]
        self.assertEqual((case["criterion"], case["reason"]), (False, "slowdown_not_detected"), case)
        self.assertLess(case["slowed_percent"], 5)
        # (With the original as the project has it, the same workload would be taken for one that notices its leaf.)
        with patch.object(es_benchmarks.Marks, "on", lambda self: None):
            unmarked, = performance.trial(self.root, PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 600)["files"][0]["cases"]
        self.assertGreater(unmarked["slowed_percent"], 20, unmarked)

    def test_a_file_is_calibrated_on_the_original_as_it_is_whatever_its_marked_call_takes(self):
        # A workload that enters a function of the leaf four hundred thousand times, around work of 20 milliseconds
        # elsewhere. Marked, each of those calls reads the clocks, and one call of the workload takes many times
        # its time (here: by the readings of the test's clock). What a contract keeps of a file is the plain
        # program's, which every comparison runs: with a longest call of a tenth of a second allowed, the plain
        # call (20 ms) passes and the marked one (over 200 ms) would not.
        files = [{"path": OFTEN_PATH, "capability": "leaf", "language": "node",
                  "check": {**self.check, "name": "performance-leaf-3", "inputs": [OFTEN_PATH],
                            "argv": [word.replace(BENCH_PATH, OFTEN_PATH) for word in self.check["argv"]]},
                  "functions": [{"name": "bench_often", "measures": "Very many calls of nothing, and work elsewhere."}]}]

        def tried(arms=None, marked=None):
            with patch.object(performance, "MAX_CALL_SECONDS", 0.1), watched([] if arms is None else arms, [], marked):
                return performance.trial(self.root, PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 600)
        arms, marked = [], []
        trial = tried(arms, marked)
        case, = trial["files"][0]["cases"]
        # Not too slow, and no criterion for another reason: it does not notice its leaf slowed.
        self.assertEqual((case["criterion"], case["reason"]), (False, "slowdown_not_detected"), case)
        # The contract's calibration found the original as it is; the trial's own, and every measuring run in an
        # arm of the original, found the leaf marked.
        self.assertEqual([(side, state["src/leaf.ts"]) for _, side, calibrates, state in marked if calibrates],
                         [("original", None), ("original", 0.0)])
        self.assertEqual({state["src/leaf.ts"] for _, side, calibrates, state in marked if not calibrates and side != "slowed"}, {0.0})
        # How often the function is called, and what one call of it takes on the original, are the plain program's:
        # a trial in which nothing is ever marked says the same of both (one that calibrated on a marked original
        # would fix fewer calls and a longer one, its call being many times as long), and the contract keeps them
        # for every comparison.
        with patch.object(es_benchmarks.Marks, "on", lambda self: None):
            plain, = tried()["files"][0]["cases"]
        self.assertEqual((case["calls"], case["original_seconds"]), (plain["calls"], plain["original_seconds"]), (case, plain))
        self.assertGreater(case["calls"], 5)
        self.assertAlmostEqual(case["original_seconds"], 0.02, delta=0.001)
        contract = performance.build_contract(self.root, QUICK, self.head, trial["place"], [{**trial["files"][0], "kind": "time"}],
                                              {}, trial["seconds"])
        kept, = contract["files"][0]["cases"]
        self.assertEqual((kept["function"], kept["calls"], kept["original_seconds"]),
                         ("bench_often", plain["calls"], plain["original_seconds"]))
        # The trial's own arms were measured with calls of their own, from the run of the marked original: fewer,
        # a marked call being many times the plain one (M: ten times and more here), and the file says what that
        # run took, for the next request of a node.
        found, answer = arms[0]["answer"]["cases"]["bench_often"], arms[0]["answer"]
        self.assertLess(found["trial_calls"], found["calls"], found)
        self.assertGreater(found["first"]["seconds"]["original"] / found["original_seconds"], 5, found)
        self.assertIn("marked_seconds", answer)
        self.assertEqual(arms[0]["after"], dict.fromkeys(("original", "original_again"), {"src/leaf.ts": None, "src/other.ts": None}))

    def test_a_run_that_leaves_no_report_is_no_run_that_passed(self):
        # A test runner that ends with status 0 and never ran the verifier's runner (a setup of the project that
        # replaced what the runner writes with; here: a ``test`` that registers nothing of what it is given).
        silent = {"node_modules/vitest/index.mjs": 'export const test = (name, body) => { globalThis.nanolizeStandInTests.push([name, () => {}]); };\n'
                                                   "export const vi = { useRealTimers() {} };\n"}
        commit = self.commit("silent", silent)
        record = self.compare(commit)
        found = {item["function"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], found["bench_inside"]["status"]), ("failed", "error"), record)
        self.assertNotIn("passed", {item["status"] for item in record["benchmarks"]})
        # The same on the original: nothing of the file is accepted, and no function of it is a criterion.
        git(self.root, "checkout", "-q", commit)
        try:
            item, = performance.trial(self.root, PLAN, self.files, QUICK, {"light_seconds": 60}, time.time() + 600)["files"]
        finally:
            git(self.root, "checkout", "-q", self.head)
        self.assertEqual((item["reason"], {case["criterion"] for case in item["cases"]}), ("fails_on_original", {False}), item)


class MixedSelectionTests(unittest.TestCase):
    """A selection that holds Python source and a leaf of TypeScript source, through the kernel: each leaf's
    benchmark file is tried in the one batch, the TypeScript leaf's under its test runner with its modules
    marked, the Python leaf's as a Python benchmark file always was (the Python project of the measurement's
    own tests, whose workloads say how long they work)."""
    PLAN = {"selection": {"kept": ["leaf", "other", "core"]},
            "capabilities": [*PLAN["capabilities"], {"id": "core", "files": ["pkg/core.py"], "parent": None}],
            "inventory": {**PLAN["inventory"], "pkg/core.py": {}}}

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("needs a node on PATH")
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name) / "tree"
        cls.root.mkdir()
        git(cls.root, "init", "-q", ".")
        write(cls.root, {**STAND_IN, "clock.mjs": CLOCK, "package.json": json.dumps({"name": "sample", "type": "module"}),
                         "src/leaf.ts": LEAF, "src/other.ts": OTHER, BENCH_PATH: BENCH,
                         "pkg/__init__.py": "", "pkg/steady.py": measure.STEADY, "pkg/core.py": measure.CORE,
                         "pkg/other.py": measure.OTHER, measure.BENCH_PATH: measure.BENCH})
        git(cls.root, "add", "-A", "--force")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.files = [
            {"path": BENCH_PATH, "capability": "leaf", "functions": FUNCTIONS, "language": "node",
             "check": benchmark_generators.of(languages.NODE).check(TEMPLATE, "performance-leaf-1", "leaf", BENCH_PATH)},
            {"path": measure.BENCH_PATH, "capability": "core", "functions": measure.FUNCTIONS,
             "check": performance.benchmark_check(measure.TEMPLATE, [sys.executable, "-B"], "performance-core-1", "core",
                                                  measure.BENCH_PATH)}]

    def test_the_files_of_both_leaves_are_tried_in_one_batch_each_as_its_language_has_it(self):
        seen, real = [], performance._time_file

        def time_file(trees, check, *arguments, **named):
            # What the arms hold when a file's turn comes, and whether the kernel was handed marks for its trial.
            seen.append((check["name"], named.get("marks") is not None, {
                arm: (factors(trees[arm])["src/leaf.ts"], (Path(trees[arm]) / "pkg/core.py").read_text() == measure.CORE)
                for arm in performance.ARMS}))
            return real(trees, check, *arguments, **named)
        with patch.object(performance, "_time_file", time_file):
            trial = performance.trial(self.root, self.PLAN, self.files, QUICK, {"light_seconds": 60}, time.time() + 900)
        node, python = trial["files"]
        self.assertEqual((node["reason"], python["reason"]), (None, None), trial)
        # The TypeScript leaf's file: as in a project of ES modules alone.
        self.assertEqual([(case["function"], case["criterion"], case.get("reason"), case.get("language")) for case in node["cases"]],
                         [("bench_inside", True, None, "node"), ("bench_outside", False, "slowdown_not_detected", "node"),
                          ("bench_throws", False, "fails_on_original", "node")])
        # The Python leaf's file: as in a Python project.
        self.assertEqual([(case["function"], case["criterion"], case.get("reason"), case.get("language")) for case in python["cases"]],
                         [("bench_inside", True, None, None), ("bench_outside", False, "slowdown_not_detected", None),
                          ("bench_raises", False, "fails_on_original", None)])
        # Each file's third arm holds its own leaf slowed and the other leaf as the original has it; the two arms
        # of the original are the original when a file's turn comes; only the TypeScript leaf's trial has marks.
        plain = (None, True)
        self.assertEqual(seen, [
            ("performance-leaf-1", True, {"original": plain, "original_again": plain, "candidate": (1.0, True)}),
            ("performance-core-1", False, {"original": plain, "original_again": plain, "candidate": (None, False)})])
        # The checkout holds nothing of either slowdown.
        self.assertEqual(git(self.root, "status", "--porcelain"), "")


class UnitsTests(unittest.TestCase):
    """What a trial slows of a leaf of ES modules, as plain data."""

    def setUp(self):
        self.row = benchmark_generators.of(languages.NODE)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def test_the_units_of_a_leaf_are_the_modules_a_knockout_of_it_replaces_functions_in(self):
        self.assertEqual(self.row.units(self.tree, PLAN, "leaf", []), {"language": "node", "slow": ["src/leaf.ts"]})
        self.assertEqual(self.row.changed({"language": "node", "slow": ["src/leaf.ts"]}), ("src/leaf.ts",))
        self.assertEqual((self.row.changed(None), self.row.changed({"language": "node", "slow": []})), ((), ()))
        # Nothing of a leaf that owns no ES module alone: a declaration file, a file it shares, another language's.
        nodes = [{"id": "leaf", "files": ["src/types.d.ts", "src/both.ts", "data/table.json", "tool/gen.sh"], "parent": None},
                 {"id": "other", "files": ["src/both.ts", "src/other.ts"], "parent": None}]
        self.assertEqual(self.row.units(self.tree, {**PLAN, "capabilities": nodes}, "leaf", []), {"language": "node", "slow": []})
        # In a selection that holds Python source too, a knockout rewrites the ES modules of a leaf that is Node's
        # by its own source, and so does a slowdown; the Python leaf beside it has nothing here.
        python = {**PLAN, "capabilities": [*PLAN["capabilities"], {"id": "tool", "files": ["tool/gen.py"], "parent": None}],
                  "selection": {"kept": ["leaf", "other", "tool"]}}
        self.assertEqual((self.row.units(self.tree, python, "leaf", [])["slow"], self.row.units(self.tree, python, "tool", [])["slow"]),
                         (["src/leaf.ts"], []))
        # A Python file of a Node leaf is nothing this generator slows.
        script = {**python, "capabilities": [{"id": "leaf", "files": ["src/leaf.ts", "src/more.ts", "tool/build.py"], "parent": None},
                                             *python["capabilities"][1:]]}
        self.assertNotIn("tool/build.py", self.row.units(self.tree, script, "leaf", [])["slow"])

    def test_the_places_of_the_structure_index_and_the_exports_of_a_contract_travel_with_the_units(self):
        places = {"src/leaf.ts": [[1, 16, "work"], [2, 16, "broken"]], "src/other.ts": [[1, 16, "wait"]]}
        placed = {**PLAN, leaf_test_validity.PLACES: places}
        self.assertEqual(self.row.units(self.tree, placed, "leaf", []),
                         {"language": "node", "slow": ["src/leaf.ts"], "placed": {"src/leaf.ts": [[1, 16, "work"], [2, 16, "broken"]]}})
        # A graph contract: the exports that are the leaf's own in a file it shares are slowed, and nothing else there.
        nodes = [{"id": "leaf", "files": ["src/leaf.ts", "src/both.ts"], "parent": None},
                 {"id": "other", "files": ["src/both.ts", "src/other.ts"], "parent": None}]
        manifest = {"capabilities": [{"id": "leaf", "surface": "external", "interface": ["Export work of src/both.ts (function)",
                                                                                         "Export run of src/leaf.ts (function)"]},
                                     {"id": "other", "surface": "external", "interface": ["Export wait of src/both.ts (function)"]}]}
        unit = self.row.units(self.tree, {**PLAN, "capabilities": nodes, "manifest": manifest}, "leaf", [])
        self.assertEqual(unit, {"language": "node", "slow": ["src/both.ts", "src/leaf.ts"], "exports": {"src/both.ts": ["work"]}})
        # Plain data: what a compute node is sent of it is what it was.
        for found in (unit, self.row.units(self.tree, placed, "leaf", [])):
            self.assertEqual(json.loads(json.dumps(found)), found)

    def test_the_slowed_arm_holds_the_leaf_slowed_and_nothing_else_of_the_batch(self):
        write(self.tree, {"src/leaf.ts": LEAF, "src/other.ts": OTHER, "src/both.ts": "export function work() { return 1; }\n"
                                                                                    "export function wait() { return 2; }\n"})
        units = {"leaf": {"language": "node", "slow": ["src/both.ts", "src/leaf.ts"], "exports": {"src/both.ts": ["work"]}},
                 "other": {"language": "node", "slow": ["src/other.ts"]}}
        self.assertIsNone(self.row.slow(self.tree, {}, "leaf", units, {"slow": 1.0}))
        self.assertEqual((factors(self.tree), (self.tree / "src/other.ts").read_text()), ({"src/leaf.ts": 1.0, "src/other.ts": None}, OTHER))
        shared = (self.tree / "src/both.ts").read_text()
        self.assertIn("export function wait() { return 2; }", shared)  # the other capability's export is as it was
        self.assertRegex(shared, r"export function work\(\) \{ /\* eslint-disable \*/ const __nanolize_started")
        # An arm of the original is exported as the original is: the row gives it nothing there.
        write(self.tree, {"src/leaf.ts": LEAF, "src/other.ts": OTHER})
        self.assertIsNone(self.row.original(self.tree, units, {"slow": 1.0}))
        self.assertEqual(((self.tree / "src/leaf.ts").read_text(), (self.tree / "src/other.ts").read_text()), (LEAF, OTHER))
        # A leaf of which nothing can be marked: the export does not stand, and says why.
        write(self.tree, {"src/leaf.ts": "export async function work() {}\nexport const TABLE = [1];\n", "src/other.ts": OTHER})
        self.assertEqual(self.row.slow(self.tree, {}, "leaf", {"leaf": {"language": "node", "slow": ["src/leaf.ts"]},
                                                               "other": units["other"]}, {"slow": 1.0}), "no_function_bodies")

    def arms(self, files=None):
        """Three trees as a trial's exports of a small project, and the prepared check of the leaf's file."""
        trees = {}
        for name in performance.ARMS:
            trees[name] = self.tree.parent / name
            write(trees[name], files or {"src/leaf.ts": LEAF, "src/other.ts": OTHER, "src/more.ts": MORE})
        return trees, {**self.row.check(TEMPLATE, "n", "leaf", BENCH_PATH), "_generator": "node", "_file": BENCH_PATH}

    def test_the_marks_of_a_trial_mark_both_arms_of_the_original_for_the_leaf_and_leave_them_as_they_were(self):
        trees, check = self.arms()
        plain = {"src/leaf.ts": None, "src/other.ts": None}
        unit = {"language": "node", "slow": ["src/leaf.ts", "src/more.ts", "src/gone.ts"]}
        marks = self.row.trial_arms(trees, "leaf", unit, {"slow": 1.0})
        # In the shape the kernel asks a trial's marks in: how long a marked run and a marked call may take are
        # the kernel's own numbers, as for a Go or Rust leaf.
        self.assertIsInstance(marks, benchmark_generators.Marked)
        self.assertEqual((marks.run_times, marks.max_call_seconds), (performance.MARKED_RUN_TIMES, performance.MARKED_CALL_SECONDS))
        # Nothing is marked yet: the run that calibrates a file's contract comes first and finds the original as it is.
        self.assertEqual([factors(tree) for tree in trees.values()], [plain] * 3)
        for _ in range(2):  # (for each file of the leaf)
            self.assertIsNone(marks.on())
            for name in ("original", "original_again"):
                # The leaf's modules marked and spending nothing, the other leaf's as they are.
                self.assertEqual(factors(trees[name]), {"src/leaf.ts": 0.0, "src/other.ts": None}, name)
                self.assertIn("__nanolize_started", (trees[name] / "src/more.ts").read_text())
                self.assertFalse((trees[name] / "src/gone.ts").exists())  # a module that is no file there is none made
            # The third arm is none of the two: it was slowed when it was exported.
            self.assertEqual(factors(trees["candidate"]), plain)
            marks.off()
            for name in ("original", "original_again"):  # the original again, byte for byte
                self.assertEqual(((trees[name] / "src/leaf.ts").read_bytes(), (trees[name] / "src/more.ts").read_bytes(),
                                  (trees[name] / "src/other.ts").read_bytes()), (LEAF.encode(), MORE.encode(), OTHER.encode()), name)
        # Arms that are not marked are left as they are by the call that makes them the original again.
        marks.off()
        self.assertEqual((trees["original"] / "src/leaf.ts").read_text(), LEAF)
        # Marking that ends in the middle (the second arm cannot be written): what was written is taken back.
        made = es_benchmarks.Node._marked

        def failing(tree, *arguments):
            if Path(tree).name == "original_again":
                (Path(tree) / "src/leaf.ts").write_text("half written")
                raise OSError("no room")
            return made(tree, *arguments)
        with patch.object(es_benchmarks.Node, "_marked", staticmethod(failing)):
            again = self.row.trial_arms(trees, "leaf", unit, {"slow": 1.0})
            with self.assertRaises(OSError):
                again.on()
            again.off()
        self.assertEqual([(trees[name] / "src/leaf.ts").read_text() for name in ("original", "original_again")], [LEAF, LEAF])
        # A leaf of which the trial was told no module has no marks: its arms are calibrated as any measurement's.
        for nothing in (None, {"language": "node", "slow": []}):
            self.assertIsNone(self.row.trial_arms(trees, "empty", nothing, {"slow": 1.0}))
        # A run marks nothing: the row has only its runner's file in a tree for one (a comparison's arms never are marked).
        with self.row.around(trees["original"], check):
            self.assertEqual(factors(trees["original"]), plain)

    def test_a_marked_trial_has_calls_and_limits_of_its_own_and_the_contract_the_plain_programs(self):
        # The kernel's measurement of one file with the row's marks, the runs' results given: a workload that calls
        # a function of the leaf very often. Plain, a run takes 2 s and a call half a millisecond; marked, a run
        # takes 150 s and a call 50 ms (a hundred times).
        trees, check = self.arms()
        unit = {"language": "node", "slow": ["src/leaf.ts"]}
        self.assertIsNone(self.row.slow(trees["candidate"], {}, "leaf", {"leaf": unit}, {"slow": 1.0}))
        runs = []

        def run(tree, check, options, limit):
            arm, state = Path(tree).name, factors(tree)["src/leaf.ts"]
            runs.append((arm, options.get("calls"), state, limit, options.get("max_call_seconds")))
            if options.get("calls") is None:
                calls, each, took = (400, 0.0005, 2.0) if state is None else (3, 0.05, 150.0)
            else:
                calls, each, took = options["calls"]["bench_often"], 0.1 if arm == "candidate" else 0.05, 140.0
            return ({"status": "passed", "duration_seconds": took},
                    {"loaded": True, "complete": True, "error": None, "cases": {"bench_often": {
                        "name": "bench_often", "calls": calls, "seconds": [each] * calls, "processor_seconds": [each] * calls}}})
        marks = self.row.trial_arms(trees, "leaf", unit, {"slow": 1.0})
        with patch.object(performance, "_run", run):
            answer = performance._time_file(trees, check, ["bench_often"], {}, QUICK, time.monotonic() + 3600, 60, True,
                                            {"bench_often"}, False, slowed=1.0, marks=marks)
        # The contract's calibration: the original as it is, within the file's own limit, a call held to the rule
        # of every benchmark. Then the trial's: the original marked, in the time a marked run may take, a call
        # held to what a marked call may take.
        self.assertEqual(runs[:2], [("original", None, None, 60, performance.MAX_CALL_SECONDS),
                                    ("original", None, 0.0, performance.MARKED_RUN_TIMES * 2.0 + 10, performance.MARKED_CALL_SECONDS)])
        measuring = runs[2:]
        self.assertEqual({arm for arm, *_ in measuring}, set(performance.ARMS))
        # Every measuring run asks for the marked run's calls, finds its arm marked (the third one slowed), and an
        # arm of the original may take three times the marked run and ten seconds: no run of 140 s is stopped at
        # the 60 s of the plain program, which would read as an original that failed.
        self.assertEqual({(calls["bench_often"], state if arm != "candidate" else None) for arm, calls, state, _, _ in measuring},
                         {(3, 0.0), (3, None)})
        self.assertEqual({limit for arm, _, _, limit, _ in measuring if arm != "candidate"}, {3 * 150.0 + 10})
        found = answer["cases"]["bench_often"]
        self.assertEqual((answer["reason"], answer["run_seconds"], answer["marked_seconds"], found["status"]), (None, 2.0, 150.0, "measured"))
        # What the contract keeps is the plain program's; the trial measured with its own calls.
        self.assertEqual((found["calls"], found["original_seconds"], found["trial_calls"], found["first"]["seconds"]["original"]),
                         (400, 0.0005, 3, 0.05))
        case = performance._criterion(found, None)
        self.assertEqual((case["criterion"], case["calls"], case["original_seconds"], case["slowed_percent"]), (True, 400, 0.0005, 100.0))
        # When the file is done both arms are the original again.
        self.assertEqual([(trees[name] / "src/leaf.ts").read_text() for name in ("original", "original_again")], [LEAF, LEAF])
        # A workload whose marked call is longer than a marked call may be is told what the marks cost.
        line = performance.explained({"function": "bench_often", "reason": "too_slow", "marked": True, "language": "node"}, QUICK)
        self.assertIn("marks every function of this leaf's own modules", line)
        self.assertIn("longer than 60 seconds", line)
        self.assertNotEqual(line, performance.explained({"function": "bench_often", "reason": "too_slow", "language": "node"}, QUICK))

    def test_the_toolkits_slowdown_is_handed_each_units_modules_places_and_exports_with_its_factor(self):
        calls = []

        def slow_tree(tree, names, placed=None, unslowed=None, exports=None, slowed=None, mixed=None, factor=1.0):
            calls.append((Path(tree).name, list(names), placed, exports, factor))
            return 1

        def mark_tree(tree, names, placed=None, unslowed=None, exports=None, slowed=None, mixed=None):
            calls.append((Path(tree).name, list(names), placed, exports, "marked"))
            return 1
        placed, exports = {"src/leaf.ts": [[1, 16, "work"]]}, {"src/both.ts": ["work"]}
        units = {"leaf": {"language": "node", "slow": ["src/both.ts", "src/leaf.ts"], "placed": placed, "exports": exports},
                 "other": {"language": "node", "slow": ["src/other.ts"]}}
        row = self.row
        trees = {name: self.tree.parent / name for name in ("original", "original_again")}
        for tree in trees.values():
            write(tree, {"src/leaf.ts": LEAF, "src/both.ts": "export function work() { return 1; }\n"})
        with patch.object(es_slowdown, "slow_tree", slow_tree), patch.object(es_slowdown, "mark_tree", mark_tree):
            self.assertIsNone(row.slow(self.tree, {}, "leaf", units, {"slow": 0.5}))
            marks = row.trial_arms(trees, "leaf", units["leaf"], {"slow": 0.5})
            for _ in range(3):  # three files of the leaf: the modules of an arm are marked once, and written afterwards
                marks.on()
                marks.off()
        mine = ["src/both.ts", "src/leaf.ts"]
        # The leaf by the trial's factor in the arm that slows it; in an arm of the original the same modules,
        # places and exports by the toolkit's call for the original that a slowed arm is compared with.
        self.assertEqual(calls, [(self.tree.name, mine, placed, exports, 0.5), ("original", mine, placed, exports, "marked"),
                                 ("original_again", mine, placed, exports, "marked")])

    def test_the_runners_test_file_is_in_a_tree_for_one_run_and_its_place_is_cleared_in_every_arm(self):
        check = self.row.check(TEMPLATE, "n", "leaf", BENCH_PATH)
        files = [{"path": BENCH_PATH, "check": check}, {"path": OTHER_PATH, "check": check}]
        runners = {path: self.tree / es_bench.runner_file(path, es_bench.form_of(TEMPLATE)) for path in (BENCH_PATH, OTHER_PATH)}
        # An arm before its commit: whatever stands where a run's test file is written is taken out, a file of
        # the tree's own, a link and a directory alike, and nothing is written through a link.
        (self.tree / "kept.txt").write_text("kept")
        runners[BENCH_PATH].parent.mkdir(parents=True, exist_ok=True)
        os.symlink(self.tree / "kept.txt", runners[BENCH_PATH])
        (runners[OTHER_PATH] / "inside").mkdir(parents=True)
        self.assertIsNone(self.row.arm(self.tree, files))
        self.assertEqual(([os.path.lexists(runner) for runner in runners.values()], (self.tree / "kept.txt").read_text()),
                         ([False, False], "kept"))
        # A file whose path leads out of the tree stops the export (the kernel reads that as export_unavailable).
        with self.assertRaises(ValueError):
            self.row.arm(self.tree, [{"path": "../outside/bench_a.timed.ts", "check": check}])
        # Around a run: the file is there as the verifier writes it, over what a run before it left, and gone
        # afterwards, also where the run raised.
        prepared = {**check, "_generator": "node", "_file": BENCH_PATH}
        runners[BENCH_PATH].write_text("what code under test left for the next run")
        with self.row.around(self.tree, prepared):
            self.assertEqual(runners[BENCH_PATH].read_text(), es_bench.runner_text(BENCH_PATH, es_bench.form_of(TEMPLATE)))
            self.assertFalse(os.path.lexists(runners[OTHER_PATH]))  # of the run's own file alone
        self.assertFalse(os.path.lexists(runners[BENCH_PATH]))
        with self.assertRaises(RuntimeError):
            with self.row.around(self.tree, prepared):
                raise RuntimeError("the run")
        self.assertFalse(os.path.lexists(runners[BENCH_PATH]))
        # A path that leads out of the tree: nothing is written, there or elsewhere, and the run goes on to find
        # no test file (no report: no run that passed).
        outside = {**check, "_file": "../outside/bench_a.timed.ts",
                   "argv": [word.replace(BENCH_PATH, "../outside/bench_a.timed.ts") for word in check["argv"]]}
        with self.row.around(self.tree, outside):
            self.assertFalse((self.tree.parent / "outside").exists())
        self.assertFalse((self.tree.parent / "outside").exists())
        # The native row and the compiled row have nothing in a tree for a run.
        for name in ("native", "compiled"):
            before = sorted(str(path) for path in self.tree.rglob("*"))
            with benchmark_generators.ROWS[name].around(self.tree, prepared):
                self.assertEqual(sorted(str(path) for path in self.tree.rglob("*")), before)


class BatchTests(Repository):
    """A measurement on the job's compute node: what it is sent of a Node file is what the kernel needs there."""

    def test_a_trial_on_a_node_is_sent_the_units_and_each_files_language(self):
        calls = []

        class Remote:
            def batch_seconds(self, seconds):
                return 60 * 240

            def call(self, function, seconds, **arguments):
                calls.append(json.loads(json.dumps(arguments)))  # a request is JSON
                return performance.measure(**calls[-1])
        files = [{"path": BENCH_PATH, "capability": "leaf", "check": self.check, "functions": FUNCTIONS[:2], "language": "node"}]
        with patch.object(check_executor, "remote", return_value=Remote()):
            trial = performance.trial(self.root, PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 600)
        sent, = calls
        self.assertEqual((sent["third"]["units"], sent["sources"]),
                         ({"leaf": {"language": "node", "slow": ["src/leaf.ts"]}}, {"leaf": ["src/leaf.ts"]}))
        self.assertEqual([(item["path"], item["language"]) for item in sent["files"]], [(BENCH_PATH, "node")])
        self.assertEqual(sent["checks"], [performance._plain(self.check)])
        self.assertEqual((trial["place"]["kind"], [case["criterion"] for case in trial["files"][0]["cases"]]), ("slurm", [True, False]))


class EvidenceTests(unittest.TestCase):
    """What the views show of the language of a benchmark's file: a name of the table of languages, counts and
    nothing of a file."""

    @classmethod
    def setUpClass(cls):
        import test_performance_evidence as records
        from nanolize import performance_evidence
        cls.records, cls.evidence = records, performance_evidence
        benchmark = records.benchmark
        cls.record = records.record(
            benchmark(1, "slower", slower_percent=43.0, allowed_percent=20, widened=False, clock="wall", language="node"),
            benchmark(2, "passed", language="node"), benchmark(3, "error", error_type="RangeError", capability="writer", language="cpp"),
            benchmark(4, "passed"), benchmark(5, "passed", language="klingon"), benchmark(6, "passed", language=7),
            benchmark(7, "measured", criterion=False, reason="slowdown_not_detected", language="node"))

    def test_every_view_counts_the_benchmarks_by_the_language_of_their_file(self):
        evidence, records = self.evidence, self.records
        spoken = {"cpp": 1, "node": 3}
        answer = evidence.result(self.record, "a")
        self.assertEqual(answer["languages"], spoken)
        self.assertEqual([(item["id"], item.get("language")) for item in answer["failed"]], [("perf-1", "node"), ("perf-3", "cpp")])
        self.assertEqual(evidence.attempt_summary(self.record)["languages"], spoken)
        public = evidence.public(records.ON, records.PLAN, self.record, records.CONTRACT)
        self.assertEqual(public["languages"], spoken)
        self.assertEqual(evidence.public_view(public)["languages"], spoken)
        # No view names a file, a function or a sentence for it.
        for view in (answer, evidence.attempt_summary(self.record), public):
            for private in records.PRIVATE:
                self.assertNotIn(private, json.dumps(view))
        # A page reads only names of the table with a count; anything else of another process's record is left out.
        for raw, shown in (({"node": 2, "klingon": 1, "cpp": 0, "go": "3", "rust": 1.5, "python": 4}, {"node": 2, "python": 4}),
                           ("node", None), (["node"], None), ({"klingon": 1}, None), ({}, None)):
            self.assertEqual(evidence.public_view({**public, "languages": raw}).get("languages"), shown, raw)

    def test_a_record_of_python_benchmarks_says_nothing_of_a_language(self):
        evidence, records = self.evidence, self.records
        for view in (evidence.result(records.FAILED, "a"), evidence.attempt_summary(records.FAILED),
                     evidence.public(records.ON, records.PLAN, records.FAILED, records.CONTRACT)):
            self.assertNotIn("languages", view)
            self.assertNotIn('"language"', json.dumps(view))
        self.assertEqual(evidence._languages(None), {})

    def test_a_claims_row_names_the_language_of_its_benchmark_files(self):
        evidence = self.evidence
        contract = {"files": [{"language": "node", "cases": [{"claim": "claim-1"}, {"claim": "claim-2"}, {"function": "bench_x"}]},
                              {"language": "cpp", "cases": [{"claim": "claim-2"}]}, {"cases": [{"claim": "claim-3"}]},
                              {"language": "klingon", "cases": [{"claim": "claim-4"}]}, "not a file"]}
        # One language for a claim: a claim whose files are of two has none, nor has one of Python files.
        self.assertEqual(evidence._claim_languages(contract), {"claim-1": "node"})
        self.assertEqual((evidence._claim_languages(None), evidence._claim_languages({})), ({}, {}))
        row = {"id": "claim-1", "status": "measured", "device": "cpu", "compared": True, "outcome": "passed", "language": "node"}
        self.assertEqual(evidence.claim_rows([row])[0]["language"], "node")
        self.assertEqual(evidence.claim_outcomes([row])[0]["language"], "node")
        for other in ({**row, "language": "klingon"}, {**row, "language": ["node"]}, {**row, "status": "not_measured"},
                      {key: value for key, value in row.items() if key != "language"}):
            self.assertNotIn("language", evidence.claim_rows([other])[0], other)
        # The delivery's view of a job that measures what the project declares: the language from the contract's files.
        from test_performance_declared_design import claim, settings
        claims = [claim(1, "reader"), claim(2, "reader")]
        frozen = {**self.records.CONTRACT, "claims": [{**claims[0], "status": "measured", "benchmarks": ["perf-1"], "criteria": 1},
                                                     {**claims[1], "status": "not_measured", "reason": "designer_declined"}],
                  "files": [{"language": "node", "cases": [{"id": "perf-1", "claim": "claim-1"}]}]}
        public = evidence.public({"performance": settings(*claims)}, self.records.PLAN, None, frozen)
        self.assertEqual([(item["id"], item.get("language")) for item in public["claims"]], [("claim-1", "node"), ("claim-2", None)])
        self.assertEqual([item.get("language") for item in evidence.public_view(public)["claims"]], ["node", None])


def installed(name):
    return bool(NODE and MODULES and Path(MODULES, name, "package.json").is_file())


LEAF_TS = """export function parse(text: string): number[] {
  const out: number[] = [];
  let value = 0;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    if (code === 44) { out.push(value); value = 0; } else { value = value * 10 + (code - 48); }
  }
  out.push(value);
  return out;
}
"""
OTHER_TS = """export function render(values: number[]): string {
  let text = "";
  for (const value of values) { text += String(value) + ","; }
  return text;
}
"""
BENCH_TS = """import { parse } from "../../../src/leaf";
import { render } from "../../../src/other";

// Parses a list of twenty thousand numbers: the leaf's work.
export function bench_parse(data: string) { parse(data); }
export function setup_parse(): string { return Array.from({ length: 20000 }, (_, index) => index % 977).join(","); }

// Renders a list of twenty thousand numbers: another leaf's work.
export function bench_render(data: number[]) { render(data); }
export const setup_render = () => Array.from({ length: 20000 }, (_, index) => index % 977);
"""


def plain(text):
    """The same module as CommonJS, without types: what a Jest project of plain JavaScript holds."""
    import re
    text = re.sub(r": (?:string|number\[\]|number)", "", text)
    text = re.sub(r'import \{ ([^}]+) \} from "([^"]+)";', r'const { \1 } = require("\2");', text)
    text = re.sub(r"export function (\w+)", r"exports.\1 = function \1", text)
    return re.sub(r"export const (\w+)", r"exports.\1", text)


class RealRunnerTests(unittest.TestCase):
    """The kernel's measurement of one file under a real vitest and a real Jest, where an install is named
    (NANOLIZE_TEST_NODE_MODULES): the arms are copies of a small project, made as a trial's exports are by the
    row's own functions, and each run is a check of the verifier's. These two read the machine's clocks."""

    @staticmethod
    def lent():
        """What the test runners keep in the install the arms are lent, as it is now: [(path, size, changed)]."""
        return sorted((str(path), path.stat().st_size, path.stat().st_mtime_ns) for name in (".vite", ".vitest", ".cache")
                      for path in Path(MODULES, name).rglob("*") if path.is_file())

    def measured(self, template, suffix, files):
        row = benchmark_generators.of(languages.NODE)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        path = PLACE + es_bench.file_name("leaf", es_bench.form_of(template))
        leaf, other = "src/leaf" + suffix, "src/other" + suffix
        units = {"leaf": {"language": "node", "slow": [leaf]}, "other": {"language": "node", "slow": [other]}}
        check = row.check(template, "performance-leaf-1", "leaf", path)
        arms = {}
        # What a test runner keeps between runs goes beside the arms, never through the link into the install.
        kept = str(base / "kept-by-the-test-runner")
        config = "export default { cacheDir: %s, test: { cache: { dir: %s } } };\n" % (json.dumps(kept + "/vite"), json.dumps(kept + "/vitest"))
        lent = self.lent()
        self.addCleanup(lambda: self.assertEqual(self.lent(), lent))  # nothing was written into the install
        for arm in performance.ARMS:
            arms[arm] = base / arm
            write(arms[arm], {**files, "vite.config.mjs": config,
                              "package.json": json.dumps({"name": "sample", "private": True, "jest": {"cacheDirectory": kept + "/jest"},
                                                          **({"type": "module"} if suffix == ".ts" else {})})})
            os.symlink(MODULES, arms[arm] / "node_modules")
            # As a trial's exports are made: the originals as the project has them, the third with the leaf slowed.
            self.assertIsNone(row.slow(arms[arm], {}, "leaf", units, {"slow": 1.0}) if arm == "candidate" else None)
            row.arm(arms[arm], [{"path": path, "check": check}])
        # The leaf's turn, as the kernel has it: the file's contract is calibrated on the original as it is, then the
        # two arms of the original are marked for the leaf and calibrated by a run of their own.
        prepared = {**core._checks([check])[0], "_generator": "node", "_file": path}
        with patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}):
            found = performance._time_file(arms, prepared, ["bench_parse", "bench_render"], {}, {**QUICK, "repetitions": 5},
                                           time.monotonic() + 900, 120, True, set(), False, slowed=1.0,
                                           marks=row.trial_arms(arms, "leaf", units["leaf"], {"slow": 1.0}))
        self.assertIsNone(found["reason"], found)
        self.assertEqual({name: (arms[name] / leaf).read_text() for name in ("original", "original_again")},
                         dict.fromkeys(("original", "original_again"), files[leaf]))  # the original again when the file is done
        cases = {name: performance._criterion(found["cases"].get(name), None) for name in ("bench_parse", "bench_render")}
        if any(case.get("reason") == "too_noisy" for case in cases.values()):
            self.skipTest("the machine is busy: two runs of the original differed by more than a measurement allows")
        return cases

    def held(self, cases):
        # The leaf's own workload notices the leaf slowed; its neighbour's, whose leaf is wrapped and not slowed, does not.
        self.assertEqual((cases["bench_parse"]["criterion"], cases["bench_render"]["criterion"],
                          cases["bench_render"].get("reason")), (True, False, "slowdown_not_detected"), cases)
        self.assertGreater(cases["bench_parse"]["slowed_percent"], 50, cases)

    @unittest.skipUnless(installed("vitest"), "needs node and a vitest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_typescript_project_under_vitest(self):
        template = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                             "--outputFile={junit_path}"], "env": {"CI": "1"}, "timeout": 120}
        path = PLACE + es_bench.file_name("leaf", es_bench.form_of(template))
        self.held(self.measured(template, ".ts", {"src/leaf.ts": LEAF_TS, "src/other.ts": OTHER_TS, path: BENCH_TS}))

    @unittest.skipUnless(installed("jest"), "needs node and a Jest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_commonjs_project_under_jest(self):
        path = PLACE + es_bench.file_name("leaf", es_bench.form_of(JEST))
        self.assertTrue(path.endswith(".js"))
        self.held(self.measured({**JEST, "timeout": 120}, ".js",
                                {"src/leaf.js": plain(LEAF_TS), "src/other.js": plain(OTHER_TS), path: plain(BENCH_TS)}))


if __name__ == "__main__":
    unittest.main()
