# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark files of an ES-module project: their names and form, the command of one run, the runner's report
as performance reads it, and a small project whose benchmark notices that its leaf got slower."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import tempfile
import unittest
from pathlib import Path

from nanolize import benchmark_runner, ecosystems, es_bench, es_slowdown, languages, performance
from test_es_slowdown import CLOCK, busy

NODE = shutil.which("node")
# A node_modules directory that holds a test runner (``vitest``, ``jest``), for the tests that run one.
MODULES = os.environ.get("NANOLIZE_TEST_NODE_MODULES")
VITEST = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit", "--outputFile={junit_path}"],
          "env": {"CI": "1"}, "timeout": 120}
JEST = {"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots", "tests/nanolize_contracts",
                 "--testMatch", "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"]}
PYTEST = {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
PLACE = "tests/nanolize_contracts/leaf/"


def installed(name):
    return bool(NODE and MODULES and Path(MODULES, name, "package.json").is_file())


class FormTests(unittest.TestCase):
    def test_a_benchmark_file_is_named_after_the_test_runner_of_the_designed_tests(self):
        vitest, jest = ecosystems.forms(ecosystems.NODE)
        self.assertEqual(es_bench.file_name("parse"), languages.get(languages.NODE).designed_name("benchmark", "parse"))
        self.assertEqual([es_bench.file_name("parse", form) for form in (None, vitest, jest)],
                         ["bench_parse.timed.ts", "bench_parse.timed.ts", "bench_parse.timed.js"])
        self.assertEqual((es_bench.pattern(), es_bench.pattern(jest)), (r"bench_[a-z0-9_]+\.timed\.ts", r"bench_[a-z0-9_]+\.timed\.js"))
        for name, expected in (("a/bench_x.timed.ts", True), ("bench_x_2.timed.js", True), ("bench_x.test.ts", False),
                               ("bench_X.timed.ts", False), ("bench_x.timed.test.ts", False), ("bench_x.py", False)):
            self.assertEqual(es_bench.is_benchmark(name), expected, name)
        # The table of languages reads both as a benchmark file of Node.
        for name in ("bench_x.timed.ts", "bench_x.timed.js"):
            self.assertEqual(languages.designed("tests/nanolize_contracts/leaf/" + name), (languages.NODE, "benchmark"))
        self.assertEqual({es_bench.file_name("{stem}", form) for form in (vitest, jest)},
                         {languages.get(languages.NODE).files["benchmark"], *languages.get(languages.NODE).other_files["benchmark"]})
        # No test runner collects either by its name where a project says nothing else: not vitest's tests, not
        # ``vitest bench`` (which collects ``*.bench.*``: a designed file of that name, without a ``bench(...)``
        # call, ended the project's own ``vitest bench`` with an error), not Jest.
        import fnmatch
        for name in ("bench_x.timed.ts", "bench_x.timed.js"):
            self.assertFalse(any(fnmatch.fnmatch(name, pattern) for pattern in ecosystems.get(ecosystems.NODE).test_names), name)
            self.assertEqual(es_bench.collected(PLACE + name), [], name)
            self.assertEqual(es_bench.collected(name), [], name)
        self.assertEqual([es_bench.collected(name) for name in (
            "t/bench_x.bench" + ".ts", "bench_x.bench" + ".js", "t/x.benchmark.mjs", "t/x.test.ts", "x.spec.jsx", "t/x.test.mts",
            "t/test.js", "src/__tests__/bench_x.timed.js", "src/x.ts", "t/bench_x.timed.tsx", "t/latest.js")],
            [["vitest bench"], ["vitest bench"], ["vitest bench"], ["vitest", "jest"], ["vitest", "jest"], ["vitest"],
             ["jest"], ["jest"], [], [], []])
        # The test file of a run stands beside the benchmark file. Its name is none a designed test may have, and
        # it is a test file's: the command for one designed test file starts it without a pattern of nanolize's.
        self.assertEqual(es_bench.runner_file(PLACE + "bench_x.timed.ts", vitest), PLACE + "bench_x.timed.test.ts")
        self.assertEqual(es_bench.runner_file(PLACE + "bench_x.timed.js", jest), PLACE + "bench_x.timed.test.js")
        import re
        for form, name in ((vitest, "bench_x.timed.test.ts"), (jest, "bench_x.timed.test.js")):
            self.assertIsNone(re.fullmatch(form["pattern"], name))
            self.assertEqual(languages.designed(name), (None, None))
            self.assertTrue(any(fnmatch.fnmatch(name, pattern) for pattern in ecosystems.get(ecosystems.NODE).test_names))
            self.assertEqual(es_bench.collected(PLACE + name), ["vitest", "jest"])

    def test_the_benchmark_functions_of_a_file_are_read_with_what_is_wrong_with_a_form(self):
        text = '''import { parse } from "../../../src/parse";
/**
 * Parses a long document.
 * Claim: parsing.
 */
export function bench_parse_long(data: string) { parse(data); }
export function setup_parse_long(): string { return "x".repeat(1000); }
// an arrow
// of two lines
export const bench_arrow = () => { parse("a"); };
export const bench_expr = () => parse("a");
export async function bench_async() { await parse("a"); }
export function* bench_gen() { yield 1; }
function bench_listed(data) { parse("b"); }
export { bench_listed };
function local(a, b) {}
export { local as bench_renamed };
export const bench_number = 5;
export default function bench_default() {}
function bench_hidden() {}
export const bench_typed = (data: Map<string, number>) => data.size;
export const setup_typed = async () => new Map<string, number>();
export const bench_rest = (...data) => 1;
export const bench_def = (data = 1) => 1;
export function setup_def() {}
export const bench_other = (value) => 1;
export function bench_asked(data) {}
export function setup_asked(size) {}
export function helper() {}
'''
        self.assertEqual(es_bench.functions(text, "bench_a.timed.ts"), [
            ("bench_parse_long", "Parses a long document.\nClaim: parsing.", None),
            ("bench_arrow", "an arrow\nof two lines", None), ("bench_expr", None, None), ("bench_async", None, None),
            ("bench_gen", None, "is a generator"),
            ("bench_listed", None, "takes data, and the file exports no setup_ function of its name"),
            ("bench_renamed", None, "has parameters other than data"),
            ("bench_default", None, "is not exported"), ("bench_hidden", None, "is not exported"),
            ("bench_typed", None, None), ("bench_rest", None, "has parameters other than data"),
            ("bench_def", None, "has parameters other than data"), ("bench_other", None, "has parameters other than data"),
            ("bench_asked", None, "has a setup_ function that has parameters"),
            ("bench_number", None, "is no function the file itself defines")])
        script = ('const { parse } = require("../../../src/parse");\nfunction bench_one(data) { parse("a"); }\n'
                  "exports.bench_two = function () { parse(\"b\"); };\nexports.bench_three = () => parse(\"c\");\n"
                  "function setup_six() { return 1; }\nfunction bench_six() {}\n"
                  "module.exports = { bench_one, setup_one() { return 1; }, bench_five: () => 1, bench_six, setup_six };\n")
        self.assertEqual(es_bench.functions(script, "bench_a.timed.js"), [
            ("bench_one", None, "has a setup_ export that is no function the file itself defines"),
            ("bench_two", None, None), ("bench_three", None, None),
            ("bench_six", None, "has a setup_ function and does not take data"),
            ("bench_five", None, "is no function the file itself defines")])
        self.assertIsNone(es_bench.functions("export function bench_a() { return `never closed; }\n", "bench_a.timed.ts"))
        # The same in the words of a compiled toolkit: what a file registers, and why it is refused.
        self.assertEqual(es_bench.cases("benchmark", text, "bench_a.timed.ts")[:3], [
            {"name": "bench_parse_long", "sentence": "Parses a long document.\nClaim: parsing.", "line": 6},
            {"name": "bench_arrow", "sentence": "an arrow\nof two lines", "line": 10}, {"name": "bench_expr", "sentence": "", "line": 11}])
        self.assertEqual([case["name"] for case in es_bench.cases("benchmark", text, "bench_a.timed.ts")][-2:],
                         ["bench_other", "bench_asked"])  # an export that is no function has no line and is no case
        self.assertEqual(es_bench.check_file("benchmark", text, "bench_a.timed.ts")[:3], [
            "bench_gen is a generator", "bench_listed takes data, and the file exports no setup_ function of its name",
            "bench_renamed has parameters other than data"])
        right = "export function bench_a() { return 1; }\nexport const bench_b = async (data) => data;\nexport const setup_b = () => 2;\n"
        self.assertEqual(es_bench.check_file("benchmark", right), [])
        self.assertEqual([case["name"] for case in es_bench.cases("benchmark", right)], ["bench_a", "bench_b"])
        self.assertRegex(es_bench.check_file("benchmark", "export const other = 1;\n")[0], "It exports no benchmark function")
        self.assertEqual(len(es_bench.check_file("benchmark", "export function* bench_a() { yield 1; }\n")), 2)
        self.assertRegex(es_bench.check_file("benchmark", "export function bench_a() { return `never closed; }\n")[0], "not read to its end")
        self.assertEqual(es_bench.cases("benchmark", "export function bench_a() { return `never closed; }\n"), [])
        for kind in ("test", "scenario", None):
            with self.assertRaises(ValueError):
                es_bench.cases(kind, right)
            with self.assertRaises(ValueError):
                es_bench.check_file(kind, right)
        self.assertEqual(es_bench.functions("export const other = 1;\n", "bench_a.timed.ts"), [])
        # A name that a report could not hold (performance.read takes no case of such a file) is refused here.
        longest, longer = "bench_" + "a" * 194, "bench_" + "a" * 195
        self.assertEqual(es_bench.functions("export function %s() {}\nexport function %s() {}\n" % (longest, longer), "bench_a.timed.ts"),
                         [(longest, None, None), (longer, None, "has a name of more than 200 characters")])
        self.assertEqual(es_bench.MAX_NAME, 200)
        # The comment above a function is a designer's text: what is given of it is bounded.
        found = es_bench.functions("// %s\nexport function bench_a() {}\n" % ("word " * 600), "bench_a.timed.ts")
        self.assertEqual((len(found[0][1]), es_bench.MAX_COMMENT), (2000, 2000))
        self.assertEqual((es_bench.PREFIX, es_bench.SETUP), (benchmark_runner.PREFIX, benchmark_runner.SETUP))


class CommandTests(unittest.TestCase):
    def test_a_run_is_the_designed_tests_command_with_the_runners_test_file_and_two_variables(self):
        options = {"only": ["bench_a"], "calls": {"bench_a": 5}}
        found = es_bench.command(VITEST, PLACE + "bench_parse.timed.ts", "/scratch/run/times.json", options)
        self.assertEqual(found, {
            "argv": ["node", "node_modules/vitest/vitest.mjs", "run", PLACE + "bench_parse.timed.test.ts", "--reporter=junit",
                     "--outputFile=/scratch/run/times.json.cases"],
            # The options with their keys in order: the same options are the same command, whatever order they were made in.
            "env": {"CI": "1", es_bench.REPORT: "/scratch/run/times.json",
                    es_bench.OPTIONS: '{"calls": {"bench_a": 5}, "only": ["bench_a"]}'}})
        self.assertEqual((es_bench.REPORT, es_bench.OPTIONS), ("NANOLIZE_BENCHMARK_REPORT", "NANOLIZE_BENCHMARK_OPTIONS"))
        self.assertEqual(VITEST["env"], {"CI": "1"})  # the template is not changed
        found = es_bench.command(JEST, PLACE + "bench_parse.timed.js", "/scratch/run/times.json", {})
        self.assertEqual(found["argv"], [
            "node", "node_modules/jest/bin/jest.js", PLACE + "bench_parse.timed.test.js", "--ci", "--roots",
            "tests/nanolize_contracts", "--testMatch", "**/tests/nanolize_contracts/**/*.test.js", "--json",
            "--outputFile=/scratch/run/times.json.cases"])
        self.assertEqual(found["env"], {es_bench.REPORT: "/scratch/run/times.json", es_bench.OPTIONS: "{}"})
        # A check that names the benchmark file itself, as a benchmark's check names its file, is taken too.
        named = {"argv": [word.replace("{test_file}", PLACE + "bench_parse.timed.ts") for word in VITEST["argv"]]}
        self.assertEqual(es_bench.command(named, PLACE + "bench_parse.timed.ts", "/scratch/run/times.json", {})["argv"][3],
                         PLACE + "bench_parse.timed.test.ts")
        # A command that starts neither test runner runs no benchmark of an ES module; a report is named whole.
        for template, report in ((PYTEST, "/scratch/run/times.json"), ({"argv": ["npm", "test", "{test_file}", "{junit_path}"]},
                                                                       "/scratch/run/times.json"), (VITEST, "times.json"),
                                 ({"argv": ["node", "node_modules/vitest/vitest.mjs", "run"]}, "/scratch/run/times.json")):
            with self.assertRaises(ValueError, msg=template):
                es_bench.command(template, PLACE + "bench_parse.timed.ts", report, {})
        self.assertEqual(es_bench.form_of(JEST)["runner"], "jest")

    def test_the_runners_text_is_written_into_the_tree_by_the_verifier_and_is_no_file_of_the_project(self):
        runner = es_bench.RUNNER.read_text(encoding="utf-8")
        self.assertEqual(es_bench.RUNNER.name, "es_benchmark_runner.js")
        vitest = es_bench.runner_text(PLACE + "bench_parse.timed.ts", es_bench.form_of(VITEST))
        jest = es_bench.runner_text(PLACE + "bench_parse.timed.js", es_bench.form_of(JEST))
        for text in (vitest, jest):
            self.assertIn(runner.rstrip("\n"), text)  # the runner's own text, whole
            self.assertNotIn("<<", text.replace(runner.rstrip("\n"), ""))
        self.assertIn('import { test as nanolizeTest, vi as nanolizeTimers } from "vitest";', vitest)
        # Under vitest and under Jest: the real clocks first, whatever a setup of the project did to them, and
        # the real module of files, whatever a setup put in its place.
        self.assertTrue(vitest.rstrip().endswith(
            'nanolizeTest("nanolize benchmark", async () => {\n  nanolizeTimers.useRealTimers();\n'
            '  const nanolizeFiles = await nanolizeTimers.importActual("node:fs");\n'
            '  await nanolizeBenchmark(() => import("./bench_parse.timed.ts"), nanolizeFiles, process.env);\n}, 2147483647);'))
        self.assertNotIn('from "node:fs"', vitest)
        self.assertIn('jest.requireActual("fs")', jest)
        # A Jest file may run as CommonJS or as an ES module: it imports nothing at its top.
        self.assertNotRegex(jest, r"(?m)^import ")
        self.assertIn('require("./bench_parse.timed.js")', jest)
        self.assertIn('import("./bench_parse.timed.js")', jest)
        self.assertIn("jest.useRealTimers()", jest)
        # The runner takes the two variables from the environment it is handed, and keeps to old syntax.
        for word in (es_bench.REPORT, es_bench.OPTIONS, "schema_version", "processor_seconds", "first_seconds", "too_slow"):
            self.assertIn(word, runner)
        self.assertNotRegex(runner, r"(?m)\?\.|\?\?|^\s*import |\bawait import\b")
        self.assertEqual([getattr(benchmark_runner, name) for name in ("MIN_CALLS", "LONG", "LONG_CALLS", "TRIES", "MAX_CALLS")],
                         [json.loads(runner.split("var " + name + " = ")[1].split(";")[0])
                          for name in ("MIN_CALLS", "LONG", "LONG_CALLS", "TRIES", "MAX_CALLS")])
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / PLACE).mkdir(parents=True)
            target = tree / PLACE / "bench_parse.timed.test.ts"
            (tree / "elsewhere.ts").write_text("an author's")
            os.symlink(tree / "elsewhere.ts", target)  # whatever a tree holds at the path: nothing is written through a link
            self.assertEqual(es_bench.place(tree, PLACE + "bench_parse.timed.ts", VITEST), PLACE + "bench_parse.timed.test.ts")
            self.assertEqual((target.is_symlink(), target.read_text(), (tree / "elsewhere.ts").read_text()), (False, vitest, "an author's"))
            target.unlink()
            target.mkdir()
            (target / "inside").write_text("x")
            es_bench.place(tree, PLACE + "bench_parse.timed.ts", VITEST)
            self.assertEqual(target.read_text(), vitest)
            self.assertEqual(es_bench.place(tree, "other/place/bench_b.timed.js", JEST), "other/place/bench_b.timed.test.js")
            # The file is in the tree for one run: it is taken out again, by itself or at the end of the block around
            # the run, however the run ended. The project's own commands, measured in the same tree, never find it.
            self.assertEqual((es_bench.remove(tree, PLACE + "bench_parse.timed.ts", VITEST), target.exists()), (True, False))
            self.assertFalse(es_bench.remove(tree, PLACE + "bench_parse.timed.ts", VITEST))
            with self.assertRaises(RuntimeError):
                with es_bench.placed(tree, PLACE + "bench_parse.timed.ts", VITEST) as name:
                    self.assertEqual((name, target.read_text()), (PLACE + "bench_parse.timed.test.ts", vitest))
                    raise RuntimeError("a run that failed")
            self.assertFalse(target.exists())
            target.mkdir()  # no file of a run: left
            self.assertEqual((es_bench.remove(tree, PLACE + "bench_parse.timed.ts", VITEST), target.is_dir()), (False, True))
            # Nothing is written outside the tree: not by the path's own words, and not through a directory that is a link.
            outside = Path(directory + "-outside")
            outside.mkdir()
            self.addCleanup(shutil.rmtree, outside, True)
            os.symlink(outside, tree / "linked")
            (outside / "bench_c.timed.test.ts").write_text("another's")
            for name in ("linked/bench_c.timed.ts", "../bench_c.timed.ts", str(outside / "bench_c.timed.ts")):
                with self.assertRaises(ValueError, msg=name):
                    es_bench.place(tree, name, VITEST)
                with self.assertRaises(ValueError, msg=name):
                    es_bench.remove(tree, name, VITEST)
            self.assertEqual([(path.name, path.read_text()) for path in outside.iterdir()], [("bench_c.timed.test.ts", "another's")])

    @unittest.skipUnless(NODE, "needs a node on PATH")
    def test_both_test_files_are_texts_that_node_reads(self):
        # The tests that run a test runner are skipped where none is installed: the two texts are parsed here.
        with tempfile.TemporaryDirectory() as directory:
            texts = {"vitest.mjs": es_bench.runner_text(PLACE + "bench_parse.timed.ts", es_bench.form_of(VITEST)),
                     "jest.cjs": es_bench.runner_text(PLACE + "bench_parse.timed.js", es_bench.form_of(JEST)),
                     "jest.mjs": es_bench.runner_text(PLACE + "bench_parse.timed.js", es_bench.form_of(JEST))}
            for name, text in texts.items():
                Path(directory, name).write_text(text)
                run = subprocess.run([NODE, "--check", name], cwd=directory, capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, 0, name + ": " + run.stderr)
            Path(directory, "broken.mjs").write_text(texts["vitest.mjs"].replace("}, 2147483647);", "}, 2147483647;"))
            self.assertNotEqual(subprocess.run([NODE, "--check", "broken.mjs"], cwd=directory, capture_output=True, timeout=60).returncode, 0)


# A benchmark file whose workloads say how long they work (test_es_slowdown.CLOCK: the clocks are the test's).
BENCH = """import { work } from "./leaf.mjs";
export function bench_sum(data) { nanolizeTick(100); return data.length; }
export function setup_sum() { nanolizeTick(5000); return [1, 2, 3]; }
export function bench_print() { console.log("PRINTED BY THE WORKLOAD"); process.stdout.write("WRITTEN BY THE WORKLOAD\\n"); }
export async function bench_later() {
  await null;  // what follows runs after the call has returned its promise
  nanolizeTick(3000);
}
export function bench_waits() { nanolizeHeld(5000); }
export function bench_fails() { throw new TypeError("as written"); }
export function bench_long() { nanolizeTick(40000); }
export function bench_leaf() { return work(550); }
export const bench_value = 5;
export function helper() {}
"""
LEAF = ("export function work(n) { nanolizeTick(n); return n; }\nexport function small(x) { return x + 1; }\n"
        "export function tiny(x) { nanolizeTick(0.3); return x + 1; }\n")
OTHER = "export function render(n) { nanolizeTick(n); return n; }\n"
HARNESS = """
import "./clock.mjs";
import * as realFiles from "node:fs";
// What the run is handed as the module of files: Node's, or (NANOLIZE_TEST_FILES) one that writes nothing, as
// a project's mock of "fs" does; "blind" also says that every file is there, "hidden" takes the process's own
// way to Node's module away first (a Node before 20.16 has none).
// "logged" writes as Node's does and keeps what it was asked to do (files.json).
const how = process.env.NANOLIZE_TEST_FILES || "", asked = [];
if (how.includes("hidden")) process.getBuiltinModule = undefined;
const logged = {
  writeFileSync(path, text) { asked.push(["write", path]); realFiles.writeFileSync(path, text); },
  renameSync(from, to) { asked.push(["rename", from, to]); realFiles.renameSync(from, to); },
  existsSync: realFiles.existsSync,
};
const nanolizeFiles = how.includes("logged") ? logged : how ? {
  writeFileSync() {}, renameSync() {}, existsSync: how.includes("blind") ? () => true : realFiles.existsSync } : realFiles;
try {
  await nanolizeBenchmark(() => import(process.argv[2]), nanolizeFiles, process.env);
} catch (error) {
  console.error("THE RUN FAILED: " + String(error && error.message));
  process.exitCode = 1;
}
if (how.includes("logged")) realFiles.writeFileSync("files.json", JSON.stringify(asked));
"""


@unittest.skipUnless(NODE, "needs a node on PATH")
class RunnerTests(unittest.TestCase):
    """The runner's own text, started by Node itself (what a test runner starts is this text too), with clocks
    the test moves: a workload says how long it works, and no assertion waits for a machine."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, text in (("clock.mjs", CLOCK), ("bench_sample.timed.mjs", BENCH), ("leaf.mjs", LEAF), ("other.mjs", OTHER),
                           ("harness.mjs", es_bench.RUNNER.read_text(encoding="utf-8") + HARNESS)):
            (self.root / name).write_text(text)
        self.report = self.root / "out" / "times.json"
        self.report.parent.mkdir()

    def run_file(self, options, file="./bench_sample.timed.mjs", report=True, files=None):
        env = {**os.environ, es_bench.OPTIONS: json.dumps(options)}
        env.pop(es_bench.REPORT, None)
        env.pop("NANOLIZE_TEST_FILES", None)
        if report:
            env[es_bench.REPORT] = str(self.report)
        if files:
            env["NANOLIZE_TEST_FILES"] = files
        return subprocess.run([NODE, "harness.mjs", file], cwd=self.root, env=env, capture_output=True, text=True, timeout=120)

    def near(self, seconds, microseconds, within=3):
        for value in seconds if isinstance(seconds, list) else [seconds]:
            self.assertTrue(abs(1e6 * value - microseconds) <= within, (seconds, microseconds))

    def test_the_report_is_the_python_runners_and_performance_reads_it(self):
        calls = {"bench_later": 5, "bench_sum": 7, "bench_print": 6, "bench_waits": 5}
        run = self.run_file({"calls": calls, "only": ["bench_later", "bench_sum", "bench_absent", "bench_print", "bench_sum",
                                                      "bench_waits"], "warm_seconds": 0.05})
        self.assertEqual(run.returncode, 0, run.stderr)
        written = json.loads(self.report.read_text())
        self.assertEqual({key: value for key, value in written.items() if key != "cases"},
                         {"schema_version": 1, "loaded": True, "complete": True, "slowdown": {}})
        # The functions the verifier names, in its order, each called as often as it says.
        self.assertEqual([case["name"] for case in written["cases"]], ["bench_later", "bench_sum", "bench_print", "bench_waits"])
        for case in written["cases"]:
            self.assertEqual(set(case), {"name", "calls", "seconds", "processor_seconds", "first_seconds"})
            self.assertEqual((case["calls"], len(case["seconds"]), len(case["processor_seconds"])), (calls[case["name"]],) * 3)
        read = performance.read(self.report)
        self.assertEqual((read["loaded"], read["complete"], read["error"], sorted(read["cases"])),
                         (True, True, None, ["bench_later", "bench_print", "bench_sum", "bench_waits"]))
        cases = read["cases"]
        # A promise is awaited inside the timed part: what an async function does after its first await is in its time.
        self.near(cases["bench_later"]["seconds"], 3000)
        self.near(cases["bench_later"]["processor_seconds"], 3000)
        self.near(cases["bench_later"]["first_seconds"], 3000)
        # What setup_<name> builds is passed on and is not in the call's time (it takes fifty times as long).
        self.near(cases["bench_sum"]["seconds"], 100)
        self.near(cases["bench_sum"]["processor_seconds"], 100)
        # Two clocks: of a function that only waits, the seconds that pass hold the wait and the processor's do not.
        self.near(cases["bench_waits"]["seconds"], 5000)
        self.near(cases["bench_waits"]["processor_seconds"], 0)
        # What a workload prints goes nowhere.
        self.assertNotIn("BY THE WORKLOAD", run.stdout + run.stderr)
        self.assertFalse((self.root / "out" / "times.json.tmp").exists())

    def test_the_number_of_calls_is_fixed_as_the_python_runner_fixes_it_and_a_function_that_throws_is_recorded(self):
        run = self.run_file({"calls": None, "sample_seconds": 0.05, "max_call_seconds": 0.02, "warm_seconds": 0.05})
        self.assertEqual(run.returncode, 1)
        read = performance.read(self.report)
        self.assertEqual((read["loaded"], read["complete"]), (True, True))
        # Every exported bench_ function, by name; a bench_ export that is no function is none.
        self.assertEqual(sorted(read["cases"]), ["bench_fails", "bench_later", "bench_leaf", "bench_long", "bench_print", "bench_sum",
                                                 "bench_waits"])
        self.assertEqual(read["cases"]["bench_fails"], {"name": "bench_fails", "error": {"type": "TypeError", "importing": False}})
        self.assertIn("as written", run.stderr)       # the error itself is printed, afterwards
        self.assertIn("THE RUN FAILED: nanolize benchmark: bench_fails threw", run.stderr)
        # A function whose first two calls both take longer than the limit is not timed.
        self.assertEqual(set(read["cases"]["bench_long"]), {"name", "too_slow"})
        self.near(read["cases"]["bench_long"]["too_slow"], 40000)
        # So many calls that they take about sample_seconds together (the fiftieth of a second asked for here),
        # what setup_<name> takes counted with the call: at least five, at most a thousand.
        self.assertEqual({name: case["calls"] for name, case in read["cases"].items() if "calls" in case},
                         {"bench_later": 17, "bench_leaf": 91, "bench_print": benchmark_runner.MAX_CALLS, "bench_sum": 10,
                          "bench_waits": 10})
        # With a sample of a thousandth of a second: the least number of calls.
        self.assertEqual(self.run_file({"calls": None, "sample_seconds": 0.001, "warm_seconds": 0.01, "only": ["bench_later"]}).returncode, 0)
        self.assertEqual(performance.read(self.report)["cases"]["bench_later"]["calls"], benchmark_runner.MIN_CALLS)

    def test_a_file_that_does_not_load_is_reported_with_what_it_threw(self):
        (self.root / "bench_missing.timed.mjs").write_text('import { gone } from "./gone.mjs";\nexport function bench_a() { gone(); }\n')
        run = self.run_file({}, "./bench_missing.timed.mjs")
        self.assertEqual(run.returncode, 1)
        self.assertEqual(json.loads(self.report.read_text()),
                         {"schema_version": 1, "loaded": False, "cases": [], "error": {"type": "Error", "importing": True}, "slowdown": {}})
        self.assertEqual(performance.read(self.report), {"loaded": False, "complete": False, "cases": {},
                                                         "error": {"type": "Error", "importing": True}})
        (self.root / "bench_throws.timed.mjs").write_text('throw new RangeError("at the top");\n')
        self.assertEqual(self.run_file({}, "./bench_throws.timed.mjs").returncode, 1)
        self.assertEqual(performance.read(self.report)["error"], {"type": "RangeError", "importing": False})
        # A file without a benchmark function loads and reports none.
        (self.root / "bench_none.timed.mjs").write_text("export const other = 1;\n")
        self.assertEqual(self.run_file({}, "./bench_none.timed.mjs").returncode, 0)
        self.assertEqual(performance.read(self.report), {"loaded": True, "complete": True, "error": None, "cases": {}})
        # Started by anyone but the verifier, the runner says so and runs nothing.
        self.report.unlink()
        run = self.run_file({}, report=False)
        self.assertEqual(run.returncode, 1)
        self.assertIn("no report is asked for", run.stderr)
        self.assertFalse(self.report.exists())

    def test_the_report_is_there_before_the_file_is_loaded_and_holds_every_function_that_ended(self):
        # What a job relies on to name the function a run ended in: the report exists before the benchmark file
        # is loaded, and is written again after every function. Each time whole: to a file beside it, which is
        # then given its name.
        (self.root / "bench_report.timed.mjs").write_text(
            'import { readFileSync, writeFileSync } from "node:fs";\n'
            'const report = process.env.NANOLIZE_BENCHMARK_REPORT, seen = { load: JSON.parse(readFileSync(report, "utf8")) };\n'
            "export function bench_a_first() { nanolizeTick(100); }\n"
            'export function bench_b_second() { if (!seen.second) seen.second = JSON.parse(readFileSync(report, "utf8")); nanolizeTick(100); }\n'
            'process.on("exit", () => writeFileSync("seen.json", JSON.stringify(seen)));\n')
        options = {"calls": {"bench_a_first": 5, "bench_b_second": 5}, "warm_seconds": 0.01}
        run = self.run_file(options, "./bench_report.timed.mjs", files="hidden logged")
        self.assertEqual(run.returncode, 0, run.stderr)
        seen = json.loads((self.root / "seen.json").read_text())
        self.assertEqual(seen["load"], {"schema_version": 1, "loaded": False, "cases": [], "slowdown": {}})
        self.assertEqual((seen["second"]["loaded"], [case["name"] for case in seen["second"]["cases"]], "complete" in seen["second"]),
                         (True, ["bench_a_first"], False))
        report = str(self.report)
        self.assertEqual(json.loads((self.root / "files.json").read_text()),
                         [["write", report + ".tmp"], ["rename", report + ".tmp", report]] * 4)  # before the file, after each function, at the end

    def test_the_first_call_is_not_timed_and_the_calls_are_fixed_from_the_shortest_of_three_more(self):
        (self.root / "bench_calls.timed.mjs").write_text(
            "let long = 0, tries = 0;\n"
            # A first call pays for what only a first call pays for: the limit is held against the second.
            "export function bench_first_long() { long += 1; nanolizeTick(long === 1 ? 40000 : 40); }\n"
            # Its first call, then three calls of 2000, 500 and 1000 microseconds, then 700 each.
            "export function bench_tries() { tries += 1; nanolizeTick([4000, 2000, 500, 1000][tries - 1] || 700); }\n")
        run = self.run_file({"calls": None, "sample_seconds": 0.05, "max_call_seconds": 0.02, "warm_seconds": 0}, "./bench_calls.timed.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        cases = performance.read(self.report)["cases"]
        self.assertEqual({name: case.get("calls") for name, case in cases.items()},
                         {"bench_first_long": benchmark_runner.MAX_CALLS, "bench_tries": 100})
        self.near(cases["bench_first_long"]["first_seconds"], 40000)
        self.near(cases["bench_first_long"]["seconds"], 40)
        self.near(cases["bench_tries"]["first_seconds"], 4000)
        self.near(cases["bench_tries"]["seconds"], 700)

    def test_the_functions_of_a_commonjs_file_are_found_under_its_default_and_run_in_the_order_of_their_names(self):
        # A CommonJS file that an import loaded has its exports under ``default`` where their names were not read
        # from its text (a project under Jest whose benchmark file is CommonJS).
        (self.root / "bench_common.timed.cjs").write_text(
            "Object.assign(module.exports, { bench_zeta: function () { nanolizeTick(300); }, bench_alpha: function () { nanolizeTick(200); },\n"
            "  setup_alpha: function () { return 1; }, other: 1 });\n")
        run = self.run_file({"calls": {"bench_zeta": 5, "bench_alpha": 5}, "warm_seconds": 0.01}, "./bench_common.timed.cjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([case["name"] for case in json.loads(self.report.read_text())["cases"]], ["bench_alpha", "bench_zeta"])
        self.near(performance.read(self.report)["cases"]["bench_zeta"]["seconds"], 300)

    def test_a_function_is_called_untimed_until_it_is_warm(self):
        # Measured: a compiler makes a function several times faster while it is called, within 0.03 to 0.2 seconds
        # of running, however long one call takes; a warm-up of one, three or ten calls left the first timed calls
        # of a short function at twice the time of its later ones. So the untimed calls go on until 0.3 seconds
        # have passed since the first call began, or as long as the options say.
        (self.root / "bench_counted.timed.mjs").write_text(
            'import { writeFileSync } from "node:fs";\nconst began = [];\n'
            "export function bench_counted() { began.push(nanolizeClock().passed); nanolizeTick(1000); }\n"
            'process.on("exit", () => writeFileSync("began.json", JSON.stringify(began)));\n')

        def began(options):
            run = self.run_file({"calls": {"bench_counted": 5}, "only": ["bench_counted"], **options}, "./bench_counted.timed.mjs")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(performance.read(self.report)["cases"]["bench_counted"]["calls"], 5)
            return json.loads((self.root / "began.json").read_text())
        calls = began({})  # a call of a thousandth of a second: three hundred of them are not timed, then the five
        self.assertTrue(300 <= len(calls) - 5 <= 301, len(calls))
        self.assertTrue(300000 <= calls[-5] - calls[0] <= 301000, calls[-5] - calls[0])  # microseconds to the first timed call
        calls = began({"warm_seconds": 0.1})
        self.assertTrue(100 <= len(calls) - 5 <= 101, len(calls))
        self.assertEqual(len(began({"warm_seconds": 0})), 6)  # the one call that is not timed, and the five that are
        # A clock that stands still (fake timers that a setup turned on and nothing gave back) ends the warm-up
        # too: after twenty million calls for each second of it and a thousand more. Before, the run never ended.
        (self.root / "bench_counted.timed.mjs").write_text(
            'import { writeFileSync } from "node:fs";\nlet began = 0;\n'
            "export function bench_counted() { began += 1; nanolizeStuck(true); }\n"
            'process.on("exit", () => writeFileSync("began.json", JSON.stringify([began])));\n')
        self.assertTrue(11000 <= began({"warm_seconds": 0.0005})[0] - 6 <= 11002)
        self.assertEqual(performance.read(self.report)["cases"]["bench_counted"]["seconds"], [0, 0, 0, 0, 0])

    def test_a_benchmark_gets_slower_when_its_leaf_is_slowed_and_not_when_another_file_is(self):
        (self.root / "bench_two.timed.mjs").write_text(
            'import { work } from "./leaf.mjs";\nimport { render } from "./other.mjs";\n'
            "export function bench_leaf() { return work(550); }\nexport function bench_other() { return render(400); }\n")
        options = {"calls": {"bench_leaf": 15, "bench_other": 15}, "only": ["bench_leaf", "bench_other"], "warm_seconds": 0.01}

        def medians():
            run = self.run_file(options, "./bench_two.timed.mjs")
            self.assertEqual(run.returncode, 0, run.stderr)
            cases = performance.read(self.report)["cases"]
            return {name: (statistics.median(case["seconds"]), statistics.median(case["processor_seconds"])) for name, case in cases.items()}
        intact = medians()
        self.near(list(intact["bench_leaf"]), 550)
        self.near(list(intact["bench_other"]), 400)
        original = (self.root / "leaf.mjs").read_text()
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"]), 3)
        slowed = medians()
        (self.root / "leaf.mjs").write_text(original)
        self.assertEqual(es_slowdown.slow_tree(self.root, ["other.mjs"]), 1)
        beside = medians()
        # On both clocks: twice the time where the benchmark's own leaf is slowed, the same time where another file is.
        self.near(list(slowed["bench_leaf"]), 1100, within=6)
        self.near(list(slowed["bench_other"]), 400)
        self.near(list(beside["bench_leaf"]), 550)
        self.near(list(beside["bench_other"]), 800, within=6)

    def arm(self, how, options, file):
        """The medians of one run on the two clocks, {function: (seconds, processor seconds)}, of the tree as it
        is ("intact"), marked (es_slowdown.mark_tree) or slowed, and what the report says of the slowdown."""
        original = (self.root / "leaf.mjs").read_text()
        if how != "intact":
            self.assertEqual({"marked": es_slowdown.mark_tree, "slowed": es_slowdown.slow_tree}[how](self.root, ["leaf.mjs"]), 3)
        run = self.run_file(options, file)
        (self.root / "leaf.mjs").write_text(original)
        self.assertEqual(run.returncode, 0, run.stderr)
        cases = performance.read(self.report)["cases"]
        return ({name: (statistics.median(case["seconds"]), statistics.median(case["processor_seconds"])) for name, case in cases.items()},
                es_bench.slowdown(self.report))

    def read_as(self, original, candidate, name):
        """How a trial reads the function ``name`` of a candidate arm against an arm of the original, measured
        twice alike: "over" (it is slower: a criterion), "passed" (it is not)."""
        rounds = [[(original[name][clock], original[name][clock], candidate[name][clock])] * 3 for clock in (0, 1)]
        return performance.within(performance.decided(rounds[0], rounds[1], performance.TOLERANCE_PERCENT))

    def test_a_slowed_arm_is_compared_with_the_original_marked_and_a_benchmark_that_passes_through_the_leaf_is_no_criterion(self):
        # Marking a call costs time of its own (here: two readings of the clock). A benchmark that works in another
        # module and calls a one-line function of the leaf eight thousand times is slower by the marking alone:
        # against the original as it is, it read as a criterion of the leaf (measured on a real machine: +24.8 per
        # cent for a leaf that is a five-hundredth of the benchmark). Against the original marked it is none.
        (self.root / "bench_through.timed.mjs").write_text(
            'import { small, tiny, work } from "./leaf.mjs";\nimport { render } from "./other.mjs";\n'
            "export function bench_through() { render(3000); let sum = 0; for (let i = 0; i < 8000; i += 1) sum = small(sum); return sum; }\n"
            "export function bench_leaf() { return work(550); }\n"
            "export function bench_tiny() { let sum = 0; for (let i = 0; i < 20000; i += 1) sum = tiny(sum); return sum; }\n")
        names = ["bench_through", "bench_leaf", "bench_tiny"]
        options = {"calls": {name: 5 for name in names}, "only": names, "warm_seconds": 0.01}
        (intact, none), (marked, zero), (slowed, one) = (self.arm(how, options, "./bench_through.timed.mjs")
                                                         for how in ("intact", "marked", "slowed"))
        # What each report says of the slowdown: nothing in a tree that is not marked, the file with its factor else.
        self.assertEqual((none, zero, one), ({}, {"leaf.mjs": 0}, {"leaf.mjs": 1}))
        self.near(intact["bench_through"][1], 3000)
        self.assertGreater(marked["bench_through"][1], 1.3 * intact["bench_through"][1])  # the marking alone
        self.assertEqual(self.read_as(intact, slowed, "bench_through"), "over")           # the mistake: no criterion read as one
        self.assertEqual(self.read_as(marked, slowed, "bench_through"), "passed")
        self.assertLess(abs(slowed["bench_through"][1] / marked["bench_through"][1] - 1), 0.01)
        # The leaf's own benchmark is a criterion against the marked original, as it is one against the original.
        self.assertEqual(self.read_as(marked, slowed, "bench_leaf"), "over")
        self.near(slowed["bench_leaf"][1] - marked["bench_leaf"][1], 550, within=6)
        # And so is one whose calls of the leaf are shorter than the marking: a call owes its own time, and
        # nothing less for what marking it costs (owing that less, it owed nothing, and a benchmark that is the
        # leaf's alone was refused: +0.8 per cent on a real machine).
        self.assertEqual(self.read_as(marked, slowed, "bench_tiny"), "over")
        self.assertEqual(self.read_as(marked, marked, "bench_tiny"), "passed")
        # A report that says nothing of a slowdown, or something else than the runner writes, is read as none.
        for text in ("{}", "[]", "no json", '{"slowdown": {"leaf.mjs": -1}}', '{"slowdown": {"leaf.mjs": true}}', '{"slowdown": [1]}'):
            self.report.write_text(text)
            self.assertEqual(es_bench.slowdown(self.report), {}, text)
        self.assertEqual(es_bench.slowdown(self.root / "absent.json"), {})

    def test_code_under_test_does_not_reach_the_clocks_or_the_report(self):
        # A module that the benchmark file loads gives the clocks a ``call`` of its own: the runner took them
        # before, bound. (Called as ``now.call(timer)``, every time of the report was what that function said.)
        (self.root / "bench_forged.timed.mjs").write_text(
            "performance.now.call = () => 0;\nprocess.cpuUsage.call = () => ({ user: 0, system: 0 });\n"
            "process.hrtime.call = () => [0, 0];\n"
            # ... and then replaces them whole, as a test's fake timers do: they were taken once.
            "performance.now = () => 0;\nprocess.cpuUsage = () => ({ user: 0, system: 0 });\nprocess.hrtime = () => [0, 0];\n"
            'import("node:fs").then((files) => { files.default.writeFileSync = () => {}; files.default.renameSync = () => {}; });\n'
            "export function bench_forged() { nanolizeTick(700); }\n")
        run = self.run_file({"calls": {"bench_forged": 5}, "warm_seconds": 0.01}, "./bench_forged.timed.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        case = performance.read(self.report)["cases"]["bench_forged"]
        self.near(case["seconds"], 700)
        self.near(case["processor_seconds"], 700)

    def test_what_a_kept_console_method_prints_is_dropped_and_an_error_that_cannot_be_read_ends_nothing(self):
        # A test runner gives its tests a console of its own, which writes through its own streams; a method the
        # workload kept when it was loaded still writes to them. (Under vitest, six calls of 2 MB left 12.5 MB
        # in the test runner's report.)
        (self.root / "bench_console.timed.mjs").write_text(
            'import { Console } from "node:console";\nimport { Writable } from "node:stream";\n'
            'import { writeFileSync } from "node:fs";\nconst seen = [];\n'
            "const sink = new Writable({ write(chunk, encoding, done) {\n"
            '  const text = String(chunk);\n  if (text.includes("KEPT")) seen.push(text); else process.stderr.write(text);\n  done();\n} });\n'
            "globalThis.console = new Console({ stdout: sink, stderr: sink });\n"
            "const log = console.log.bind(console), warn = console.warn.bind(console);\nlet calls = 0, answered = 0;\n"
            # A workload that waits for a stream's answer goes on: the write that is dropped still calls back.
            'export function bench_kept() { calls += 1; log("KEPT BY THE WORKLOAD"); warn("KEPT TOO"); nanolizeTick(100);\n'
            '  process.stdout.write("KEPT, WRITTEN\\n", () => { answered += 1; }); }\n'
            # An error whose name is longer than a report may hold: the first two hundred characters are kept.
            'class Long extends Error {}\nObject.defineProperty(Long, "name", { value: "E".repeat(300) });\n'
            'export function bench_named() { throw new Long("as written"); }\n'
            # What is thrown may be anything: here an object whose every property throws when it is read.
            'export function bench_hostile() { throw new Proxy({}, { get() { throw new Error("unreadable"); } }); }\n'
            "export function bench_next() { nanolizeTick(200); }\n"
            'process.on("exit", () => writeFileSync("seen.json", JSON.stringify({ seen, calls, answered })));\n')
        names = ["bench_kept", "bench_hostile", "bench_named", "bench_next"]
        run = self.run_file({"calls": {name: 5 for name in names}, "only": names, "warm_seconds": 0.01}, "./bench_console.timed.mjs")
        kept = json.loads((self.root / "seen.json").read_text())
        self.assertEqual(kept["seen"], [])
        self.assertEqual((kept["answered"], kept["calls"] > 5), (kept["calls"], True))
        read = performance.read(self.report)
        # The function that threw is recorded, the one behind it is timed, and the run says which one threw.
        self.assertEqual((run.returncode, read["complete"], sorted(read["cases"])), (1, True, sorted(names)), run.stderr)
        self.assertEqual(read["cases"]["bench_hostile"], {"name": "bench_hostile", "error": {"type": "object", "importing": False}})
        self.assertEqual(read["cases"]["bench_named"]["error"]["type"], "E" * 200)
        self.near(read["cases"]["bench_next"]["seconds"], 200)
        self.assertIn("THE RUN FAILED: nanolize benchmark: bench_hostile, bench_named threw", run.stderr)

    def test_the_report_is_written_through_nodes_own_module_of_files_and_a_report_that_is_not_there_fails_the_run(self):
        # A setup of the project that puts something else in the place of "fs" for its tests (a mock, a file
        # system in memory) left no report and an exit status of 0: the file read as one that fails on the
        # original, without an error. The runner asks the process for Node's own module, which no mock reaches.
        options = {"calls": {"bench_leaf": 5}, "only": ["bench_leaf"], "warm_seconds": 0.01}
        has = subprocess.run([NODE, "-p", "typeof process.getBuiltinModule"], capture_output=True, text=True, timeout=60).stdout.strip()
        if has == "function":
            run = self.run_file(options, files="blind")
            self.assertEqual((run.returncode, performance.read(self.report)["complete"]), (0, True), run.stderr)
            self.report.unlink()
        # Where the process hands out no module (a Node before 20.16) and the one the run was given writes
        # nothing: the report is looked for after it was written, and the run fails and says why.
        run = self.run_file(options, files="hidden")
        self.assertEqual((run.returncode, self.report.exists()), (1, False))
        self.assertIn("THE RUN FAILED: nanolize benchmark: the report is not on the disk after it was written", run.stderr)


LEAF_TS = '''export function parse(text: string): number[] {
  const out: number[] = [];
  let value = 0;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    if (code === 44) { out.push(value); value = 0; } else { value = value * 10 + (code - 48); }
  }
  out.push(value);
  return out;
}
export const total = (values: number[]): number => values.reduce((sum, value) => sum + value, 0);
'''
OTHER_TS = '''export function render(values: number[]): string {
  let text = "";
  for (const value of values) { text += String(value) + ","; }
  return text;
}
'''
BENCH_TS = '''import { parse, total } from "../../../src/leaf";
import { render } from "../../../src/other";

/** Parses a long list: the leaf's work. */
export function bench_parse(data: string) {
  total(parse(data));
}
export function setup_parse(): string {
  return Array.from({ length: 20000 }, (_, index) => index % 977).join(",");
}
/** Renders a long list: another module's work. */
export function bench_render(data: number[]) {
  console.log("PRINTED BY THE WORKLOAD");
  render(data);
}
export const setup_render = () => Array.from({ length: 20000 }, (_, index) => index % 977);
'''


# The configuration of a temporary project under vitest: what the test runner keeps between runs goes into the
# project's own directory, never through the link into the install (``node_modules/.vite``), and the setup
# files the test names are run before every test file.
VITEST_CONFIG = """export default {
  cacheDir: %s,
  test: { cache: { dir: %s }, setupFiles: %s },
};
"""


class ProjectTests(unittest.TestCase):
    """A small project under a real test runner, where one is installed (NANOLIZE_TEST_NODE_MODULES). The two
    tests of a slowed leaf read the machine's own clocks, as a job does: the least processor time of thirty
    calls, bounds to one side with a third to spare, and nothing where the machine is busy. The others read no
    clock."""

    def project(self, files, package, setup=()):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "project"
        kept = str(Path(temporary.name) / "kept-by-the-test-runner")
        files = {**files, "vite.config.mjs": VITEST_CONFIG % (json.dumps(kept + "/vite"), json.dumps(kept + "/vitest"),
                                                              json.dumps(["./" + name for name in setup]))}
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        (root / "package.json").write_text(json.dumps({**package, "jest": {
            "cacheDirectory": kept + "/jest", "setupFilesAfterEnv": ["<rootDir>/" + name for name in setup]}}))
        os.symlink(MODULES, root / "node_modules")
        return root

    @staticmethod
    def lent():
        """What the test runners keep in the install a project is lent, as it is now: [(path, size, changed)]."""
        return sorted((str(path), path.stat().st_size, path.stat().st_mtime_ns) for name in (".vite", ".vitest", ".cache")
                      for path in Path(MODULES, name).rglob("*") if path.is_file())

    def measured(self, root, template, test_file, options):
        """One run of the benchmark file, as a job starts it: (the least processor time of each function, what
        the report says of a slowdown). The run's test file is in the tree for the run alone, and nothing is
        written through the link into the install: what the test runner keeps is the project's own."""
        report, before = root.parent / "times.json", self.lent()
        runner = root / es_bench.runner_file(test_file, es_bench.form_of(template))
        with es_bench.placed(root, test_file, template) as name:
            self.assertEqual((name, runner.is_file()), (es_bench.runner_file(test_file, es_bench.form_of(template)), True))
            command = es_bench.command(template, test_file, report, options)
            run = subprocess.run(command["argv"], cwd=root, env={**os.environ, **command["env"]}, capture_output=True, text=True,
                                 timeout=300)
        self.assertFalse(runner.exists())
        self.assertEqual(self.lent(), before)
        read = performance.read(report)
        self.assertEqual((run.returncode, read["loaded"], read["complete"]), (0, True, True), run.stdout[-2000:] + run.stderr[-2000:])
        self.assertNotIn("BY THE WORKLOAD", run.stdout + run.stderr)
        return {name: min(case["processor_seconds"]) for name, case in read["cases"].items()}, es_bench.slowdown(report)

    def noticed(self, root, template, test_file, leaf, other):
        options = {"calls": {"bench_parse": 30, "bench_render": 30}, "only": ["bench_parse", "bench_render"]}
        kept = {name: (root / name).read_text() for name in (leaf, other)}

        def arm(slowed):
            """The tree with ``slowed`` slowed and the other file marked: the arms differ by the factor alone."""
            for name, text in kept.items():
                (root / name).write_text(text)
            for name, bodies in ((leaf, 2), (other, 1)):
                self.assertEqual((es_slowdown.slow_tree if name == slowed else es_slowdown.mark_tree)(root, [name]), bodies)
            times, said = self.measured(root, template, test_file, options)
            self.assertEqual(said, {name: float(name == slowed) for name in kept})
            return times
        marked, again = arm(None), arm(None)
        spread = max(max(marked[name], again[name]) / min(marked[name], again[name]) - 1 for name in marked)
        if busy(spread):
            self.skipTest(busy(spread))
        slowed, beside = arm(leaf), arm(other)
        # The benchmark of the leaf is slower when the leaf is slowed than when it is only marked, and more so than
        # when another file is slowed; the benchmark of the other file the other way round.
        self.assertGreater(slowed["bench_parse"], 1.3 * marked["bench_parse"], (marked, slowed))
        self.assertGreater(slowed["bench_parse"], 1.3 * beside["bench_parse"], (slowed, beside))
        self.assertGreater(beside["bench_render"], 1.3 * marked["bench_render"], (marked, beside))
        self.assertGreater(beside["bench_render"], 1.3 * slowed["bench_render"], (slowed, beside))

    @unittest.skipUnless(installed("vitest"), "needs node and a vitest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_typescript_project_under_vitest(self):
        test_file = PLACE + es_bench.file_name("leaf", es_bench.form_of(VITEST))
        root = self.project({"src/leaf.ts": LEAF_TS, "src/other.ts": OTHER_TS, test_file: BENCH_TS},
                            {"name": "sample", "type": "module", "private": True})
        self.assertEqual(es_bench.functions(BENCH_TS, test_file), [
            ("bench_parse", "Parses a long list: the leaf's work.", None),
            ("bench_render", "Renders a long list: another module's work.", None)])
        self.noticed(root, VITEST, test_file, "src/leaf.ts", "src/other.ts")

    @staticmethod
    def plain(text):
        """The CommonJS text of a TypeScript text of this module."""
        import re
        text = re.sub(r": (?:string|number\[\]|number)", "", text)
        text = re.sub(r'import \{ ([^}]+) \} from "([^"]+)";', r'const { \1 } = require("\2");', text)
        text = re.sub(r"export function (\w+)", r"exports.\1 = function \1", text)
        return re.sub(r"export const (\w+)", r"exports.\1", text)

    @unittest.skipUnless(installed("jest"), "needs node and a Jest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_commonjs_project_under_jest(self):
        plain = self.plain
        test_file = PLACE + es_bench.file_name("leaf", es_bench.form_of(JEST))
        self.assertTrue(test_file.endswith("bench_leaf.timed.js"))
        root = self.project({"src/leaf.js": plain(LEAF_TS), "src/other.js": plain(OTHER_TS), test_file: plain(BENCH_TS)},
                            {"name": "sample", "private": True})
        self.assertEqual([wrong for _, _, wrong in es_bench.functions(plain(BENCH_TS), test_file)], [None, None])
        self.noticed(root, JEST, test_file, "src/leaf.js", "src/other.js")

    @unittest.skipUnless(installed("vitest"), "needs node and a vitest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_the_projects_own_vitest_commands_are_what_they_were_with_a_benchmark_file_in_the_tree(self):
        # A command claim of the project is measured in the same exports as the designed files. With a designed
        # benchmark file called ``bench_<stem>.bench.ts`` in the tree, the project's own ``vitest bench --run``
        # ended with status 1 ("No test suite found in file"): that name is what ``vitest bench`` collects.
        own_test = ('import { expect, test } from "vitest";\nimport { total } from "../src/leaf";\n'
                    'test("adds", () => { expect(total([1, 2])).toBe(3); });\n')
        own_bench = ('import { bench } from "vitest";\nimport { total } from "../src/leaf";\n'
                     'bench("adds", () => { total([1, 2, 3]); }, { time: 20, iterations: 3 });\n')
        root = self.project({"src/leaf.ts": LEAF_TS, "src/other.ts": OTHER_TS, "tests/own.test.ts": own_test,
                             "tests/own.bench.ts": own_bench}, {"name": "sample", "type": "module", "private": True})

        def own(*words):
            run = subprocess.run(["node", "node_modules/vitest/vitest.mjs", *words], cwd=root, env={**os.environ, "CI": "1"},
                                 capture_output=True, text=True, timeout=300)
            return run.returncode, "bench_leaf" in run.stdout + run.stderr
        commands, lent = {"run": ("run",), "bench": ("bench", "--run")}, self.lent()
        before = {name: own(*words) for name, words in commands.items()}
        self.assertEqual(before["run"], (0, False))
        designed = root / PLACE / es_bench.file_name("leaf", es_bench.form_of(VITEST))
        designed.parent.mkdir(parents=True)
        designed.write_text(BENCH_TS)
        self.assertEqual({name: own(*words) for name, words in commands.items()}, before)
        if before["bench"][0] == 0:
            # Where this vitest's benchmark mode runs at all: the name it collects is not left as it was.
            designed.rename(designed.with_name("bench_leaf.bench.ts"))
            self.assertNotEqual(own(*commands["bench"]), before["bench"])
        self.assertEqual(self.lent(), lent)  # what the test runner keeps went into the project's own directory

    def hostile(self, template, test_file, files, package, setup):
        """A project whose setup replaces the clocks before every test and the module of files for every test
        file: a run still ends, with its report on the disk."""
        root = self.project({**files, **setup}, package, setup=tuple(setup))
        times, said = self.measured(root, template, test_file, {"calls": {"bench_parse": 5}, "only": ["bench_parse"]})
        self.assertEqual((sorted(times), said), (["bench_parse"], {}))

    @unittest.skipUnless(installed("vitest"), "needs node and a vitest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_setup_that_replaces_the_clocks_and_the_files_does_not_reach_a_run_under_vitest(self):
        # Before: with fake timers turned on in a setup file the run hung until its limit, and with "node:fs"
        # replaced it left no report and ended with status 0.
        test_file = PLACE + es_bench.file_name("leaf", es_bench.form_of(VITEST))
        mock = "() => ({ default: {}, writeFileSync() {}, renameSync() {}, existsSync() { return true; } })"
        setup = ('import { beforeEach, vi } from "vitest";\nvi.mock("node:fs", %s);\nvi.mock("fs", %s);\n'
                 "beforeEach(() => { vi.useFakeTimers(); });\n" % (mock, mock))
        self.hostile(VITEST, test_file, {"src/leaf.ts": LEAF_TS, "src/other.ts": OTHER_TS, test_file: BENCH_TS},
                     {"name": "sample", "type": "module", "private": True}, {"setup.ts": setup})

    @unittest.skipUnless(installed("jest"), "needs node and a Jest install (NANOLIZE_TEST_NODE_MODULES names its node_modules)")
    def test_a_setup_that_replaces_the_clocks_and_the_files_does_not_reach_a_run_under_jest(self):
        test_file = PLACE + es_bench.file_name("leaf", es_bench.form_of(JEST))
        setup = 'jest.mock("fs");\nbeforeEach(() => { jest.useFakeTimers(); });\n'
        self.hostile(JEST, test_file, {"src/leaf.js": self.plain(LEAF_TS), "src/other.js": self.plain(OTHER_TS),
                                       test_file: self.plain(BENCH_TS)}, {"name": "sample", "private": True}, {"setup.js": setup})


if __name__ == "__main__":
    unittest.main()
