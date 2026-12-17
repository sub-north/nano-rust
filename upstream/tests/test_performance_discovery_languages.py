# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The finder of performance claims reads benchmark code of other languages than Python (performance_discovery).

The ways of writing a benchmark are data (benchmark_idioms.json): for each idiom the files it stands in, the
needles a file has to hold, the pattern of a line, the reason and the group that is the task's name. The rules
held here: no language is parsed and nothing is run; a file is read by its lines only where it holds a needle;
the source files of other languages are opened after the documents, the configuration and the Python files, those
whose path is named for measuring first; the project's build and its shell scripts are read for what they name;
"perf" in perform is no word for measuring, a build file is no document, and result data is no benchmark code;
and a candidate that a file's content gave says which idiom it is and, where the line names it, the task.
"""
import dataclasses
import json
import re
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nanolize import languages
from nanolize import performance_discovery as discovery

from test_performance_discovery import Fixture

TABLE = json.loads(Path(discovery.__file__).with_name("benchmark_idioms.json").read_text(encoding="utf-8"))

# One minimal sample for each idiom of the table: the file, its text, and what is listed of it for the idiom
# as (line, task). The paths say nothing of measuring, so that it is the content that gives the candidates.
SAMPLES = {
    "google-benchmark": ("src/strings.cc", (
        "#include <benchmark/benchmark.h>\n"
        "static void BM_StringCreation(benchmark::State& state) {\n"
        "  for (auto _ : state) std::string empty_string;\n"
        "}\n"
        "BENCHMARK(BM_StringCreation);\n"
        "BENCHMARK_TEMPLATE(BM_Sequential, std::vector<int>)->Range(1 << 0, 1 << 10);\n"
        "BENCHMARK_F(MyFixture, FooTest)(benchmark::State& st) {\n"
        "}\n"
        "BENCHMARK_CAPTURE(BM_takes_args, int_string_test, 42, std::string(\"abc\"));\n"
        "#define BENCHMARK(x) nothing\n"
        "// BENCHMARK(in_a_comment)\n"
        "benchmark::RegisterBenchmark(\"registered by name\", BM_StringCreation);\n"),
        [(5, "BM_StringCreation"), (6, "BM_Sequential"), (7, "MyFixture, FooTest"), (9, "BM_takes_args"),
         (12, "registered by name")]),
    "google-benchmark-main": ("src/strings_main.cc", "#include <benchmark/benchmark.h>\nBENCHMARK_MAIN();\n", [(2, None)]),
    "catch2-benchmark": ("src/fibonacci.cpp", (
        "TEST_CASE(\"Fibonacci\") {\n"
        "    BENCHMARK(\"Fibonacci 20\") {\n"
        "        return Fibonacci(20);\n"
        "    };\n"
        "    BENCHMARK_ADVANCED(\"advanced\")(Catch::Benchmark::Chronometer meter) {\n"
        "    };\n"
        "}\n"), [(2, "Fibonacci 20"), (5, "advanced")]),
    "nanobench-include": ("src/doubles.cpp", (
        "#define ANKERL_NANOBENCH_IMPLEMENT\n"
        "#include <nanobench.h>\n"
        "int main() {\n"
        "    ankerl::nanobench::Bench().run(\"some double ops\", [&] {\n"
        "        d += 1.0 / d;\n"
        "    });\n"
        "}\n"), [(2, None)]),
    "nanobench": ("src/doubles.cpp", None, [(4, "some double ops")]),
    "benchmark-macro": ("src/adler32.cc", (
        "#define BENCHMARK_ADLER32(name, fptr) \\\n"
        "    BENCHMARK_DEFINE_F(adler32, name)(benchmark::State& state) { \\\n"
        "        Bench(state, fptr); \\\n"
        "    }\n"
        "BENCHMARK_ADLER32(c, adler32_c);\n"), [(5, None)]),
    "qt-benchmark": ("src/tst_string.cpp", (
        "void TestQString::simple() {\n"
        "    QString str1 = QLatin1String(\"This is a test string\");\n"
        "    QBENCHMARK {\n"
        "        str1.localeAwareCompare(str2);\n"
        "    }\n"
        "}\n"), [(3, None)]),
    "function-name": ("src/sampling.cpp", (
        "static void bench(sampler * s, const char * name, int n_iter) {\n"
        "    const int64_t t_start = time_us();\n"
        "}\n"
        "static void benchmark_function(size_t size, const std::function<float(void)> & func) {\n"
        "}\n"
        "void bench_declared(int n);\n"
        "static void run() {\n"
        "    bench(s, \"x\", 3);\n"
        "    return bench_result(x);\n"
        "}\n"), [(1, "bench"), (4, "benchmark_function")]),
    "program-mode": ("src/ops_main.cpp", (
        "static void usage(char ** argv) {\n"
        "    printf(\"Usage: %s [mode] [options]\\n\", argv[0]);\n"
        "    printf(\"  test     (default) compare with the reference\\n\");\n"
        "    printf(\"  perf     performance evaluation\\n\");\n"
        "}\n"
        "int main(int argc, char ** argv) {\n"
        "    if (strcmp(argv[1], \"perf\") == 0) { mode = MODE_PERF; }\n"
        "    if (arg == \"--bench\") { run_bench = true; }\n"
        "    std::string perform = \"perf\";\n"
        "}\n"), [(4, "perf"), (7, "perf"), (8, "--bench")]),
    "rust-bench": ("src/sort.rs", (
        "#![feature(test)]\n"
        "extern crate test;\n"
        "#[bench]\n"
        "fn sorts_a_thousand(b: &mut test::Bencher) {\n"
        "    b.iter(|| sort(&mut data()));\n"
        "}\n"), [(3, "sorts_a_thousand")]),
    "criterion": ("src/fib.rs", (
        "use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};\n"
        "fn fibonacci(c: &mut Criterion) {\n"
        "    c.bench_function(\"fib 20\", |b| b.iter(|| fib(20)));\n"
        "    let mut group = c.benchmark_group(\"sizes\");\n"
        "    group.bench_with_input(BenchmarkId::new(\"recursive\", 20), &20, |b, n| b.iter(|| fib(*n)));\n"
        "}\n"), [(3, "fib 20"), (4, "sizes"), (5, "recursive")]),
    "criterion-group": ("src/fib_main.rs", "criterion_group!(benches, fibonacci);\ncriterion_main!(benches);\n",
                        [(1, None), (2, None)]),
    "divan": ("src/parts.rs", (
        "#[divan::bench]\n"
        "fn part_one() -> u64 {\n"
        "    1\n"
        "}\n"
        "#[divan::bench(args = [1, 2, 4])]\n"
        "#[inline(never)]\n"
        "fn part_two(n: u64) -> u64 {\n"
        "    n\n"
        "}\n"), [(1, "part_one"), (5, "part_two")]),
    "divan-main": ("src/parts_main.rs", "fn main() {\n    divan::main();\n}\n", [(2, None)]),
    "divan-group": ("src/groups.rs", "#[divan::bench_group(sample_count = 10)]\nmod sorting {\n}\n", [(1, "sorting")]),
    "iai-callgrind": ("src/callgrind.rs", "#[library_benchmark]\n#[bench::short(10)]\nfn bench_push(n: usize) {\n}\n",
                      [(1, "bench_push")]),
    "go-benchmark": ("pkg/parse_test.go", (
        "package uuid\n"
        "import \"testing\"\n"
        "func BenchmarkParse(b *testing.B) {\n"
        "\tfor i := 0; i < b.N; i++ {\n"
        "\t}\n"
        "}\n"
        "func TestParse(t *testing.T) {}\n"
        "func benchmarkHelper(b *testing.B, n int) {}\n"), [(3, "BenchmarkParse")]),
    "go-sub-benchmark": ("pkg/sizes_test.go", (
        "package uuid\n"
        "func run(b *testing.B) {\n"
        "\tb.Run(\"small\", func(b *testing.B) {\n"
        "\t})\n"
        "\tt.Run(\"a test\", func(t *testing.T) {\n"
        "\t})\n"
        "}\n"), [(3, "small")]),
    "jmh": ("src/main/java/org/acme/Hello.java", (
        "package org.acme;\n"
        "import org.openjdk.jmh.annotations.Benchmark;\n"
        "import org.openjdk.jmh.annotations.BenchmarkMode;\n"
        "public class Hello {\n"
        "    @Benchmark\n"
        "    @BenchmarkMode(Mode.AverageTime)\n"
        "    public void measureName(Blackhole bh) {\n"
        "    }\n"
        "    @Benchmark public int inline() { return 1; }\n"
        "}\n"), [(5, "measureName"), (9, "inline")]),
    "benchmarkdotnet": ("src/Md5VsSha256.cs", (
        "public class Md5VsSha256 {\n"
        "    [Benchmark]\n"
        "    public byte[] Sha256() => sha256.ComputeHash(data);\n"
        "    [Benchmark(Baseline = true)]\n"
        "    [Arguments(1)]\n"
        "    public byte[] Md5() => md5.ComputeHash(data);\n"
        "    [BenchmarkCategory(\"hash\")]\n"
        "    public void Other() {}\n"
        "}\n"), [(2, "Sha256"), (4, "Md5")]),
    "benchmarkdotnet-run": ("src/Program.cs", (
        "public class Program {\n"
        "    public static void Main(string[] args) {\n"
        "        var summary = BenchmarkRunner.Run<Md5VsSha256>();\n"
        "    }\n"
        "}\n"), [(3, "Md5VsSha256")]),
    "deno-bench": ("src/url.ts", (
        "Deno.bench(\"URL parsing\", () => {\n"
        "  new URL(\"https://deno.land\");\n"
        "});\n"
        "Deno.bench(function hello() {});\n"
        "Deno.bench({ name: \"by object\", fn() {} });\n"), [(1, "URL parsing"), (4, "hello"), (5, "by object")]),
    "js-bench": ("src/hotpath.ts", (
        "import { bench, describe } from 'vitest';\n"
        "describe('sort', () => {\n"
        "\tbench('50 x 50 lines', () => {\n"
        "\t\trun();\n"
        "\t});\n"
        "\tbench.skip(\"skipped one\", () => {});\n"
        "\tbench(\n"
        "\t\t'named on the next line',\n"
        "\t\t() => {}\n"
        "\t);\n"
        "\tworkbench('not one', x);\n"
        "});\n"), [(3, "50 x 50 lines"), (6, "skipped one"), (7, "named on the next line")]),
    "js-bench-suite": ("src/suite.js", (
        "const Benchmark = require('benchmark');\n"
        "const suite = new Benchmark.Suite();\n"
        "suite\n"
        "  .add('RegExp#test', function () {\n"
        "    /o/.test('Hello World!');\n"
        "  })\n"
        "  .run();\n"
        "const bench = new Bench({ time: 100 });\n"
        "bench.add('faster task', () => {});\n"), [(2, None), (4, "RegExp#test"), (8, None), (9, "faster task")]),
    "shell-script": ("tools/compare.sh", (
        "#!/usr/bin/env bash\n"
        "# ./bench is what the lines below build and start\n"
        "echo \"the benchmarks of both commits\"\n"
        "RESULTS=\"bench-results.txt\"\n"
        "./build/bin/llama-bench -o json\n"), [(5, None)]),
    "cmake-option": ("CMakeLists.txt", (
        "cmake_minimum_required(VERSION 3.14)\n"
        "# the performance of the build\n"
        "option(FOO_BUILD_BENCHMARKS \"Build the benchmarks\" OFF)\n"
        "option(FOO_METRICS \"enable kernel perf metrics output\" OFF)\n"
        "add_subdirectory(benchmarks)\n"
        "add_executable(foo_bench extra/main.cpp)\n"
        "add_test(NAME perf_smoke COMMAND foo_bench --quick)\n"
        "set(TARGET foo-perf)\n"
        "foo_add_test(bench_parse.cpp LABEL \"main\")\n"
        "add_benchmark(parse)\n"
        "target_link_libraries(foo_bench PRIVATE foo)\n"
        "message(STATUS \"performing the configuration\")\n"
        "add_executable(foo main.cpp)\n"
        "add_executable(${TARGET} main.cpp bench.cpp)\n"), [(3, None)]),
    "cmake-subdirectory": ("CMakeLists.txt", None, [(5, None)]),
    "cmake-target": ("CMakeLists.txt", None, [(6, "foo_bench"), (14, None)]),
    "cmake-test": ("CMakeLists.txt", None, [(7, "perf_smoke")]),
    "cmake-target-name": ("CMakeLists.txt", None, [(8, "foo-perf")]),
    "cmake-test-command": ("CMakeLists.txt", None, [(9, None), (10, None)]),
    "package-script": ("package.json", (
        "{\n"
        "  \"name\": \"pkg\",\n"
        "  \"scripts\": {\n"
        "    \"test\": \"vitest run\",\n"
        "    \"bench\": \"vitest bench\",\n"
        "    \"test:perf\": \"node scripts/measure.js\"\n"
        "  },\n"
        "  \"devDependencies\": {\n"
        "    \"eslint-plugin-perfectionist\": \"5.13.0\",\n"
        "    \"tinybench\": \"^2.5.0\"\n"
        "  }\n"
        "}\n"), [(5, "bench"), (6, "test:perf")]),
    "cargo-bench-dependency": ("Cargo.toml", (
        "[package]\n"
        "name = \"fast\"\n"
        "[dev-dependencies]\n"
        "criterion = \"0.5\"\n"
        "[[bench]]\n"
        "name = \"fib\"\n"
        "harness = false\n"), [(4, None)]),
    "cargo-bench-target": ("Cargo.toml", None, [(5, "fib")]),
    "gradle-build": ("build.gradle.kts", (
        "plugins {\n"
        "    id(\"me.champeau.jmh\") version \"0.7.2\"\n"
        "}\n"
        "// performs nothing, benchmarks nothing\n"
        "dependencies {\n"
        "    jmh(\"org.openjdk.jmh:jmh-core:1.37\")\n"
        "}\n"), [(2, None), (6, None)]),
    "maven-build": ("pom.xml", (
        "<project>\n"
        "  <modules>\n"
        "    <module>benchmarks</module>\n"
        "  </modules>\n"
        "  <dependency>\n"
        "    <artifactId>jmh-core</artifactId>\n"
        "  </dependency>\n"
        "  <description>performs well</description>\n"
        "</project>\n"), [(3, None)]),
}


def of(result, kind=None, idiom=None):
    """(file, line, idiom, task) of the candidates of ``kind`` (of ``idiom``), in the result's order."""
    return [(item["file"], item["line"], item.get("idiom"), item.get("task")) for item in result["candidates"]
            if (kind is None or item["kind"] == kind) and (idiom is None or item.get("idiom") == idiom)]


def reasons(result):
    return {(item["file"], item["line"]): item["reason"] for item in result["candidates"]}


class TableTests(unittest.TestCase):
    def test_every_idiom_has_a_sample_here_and_names_what_a_candidate_needs(self):
        names = [entry["name"] for entry in TABLE["idioms"]]
        self.assertEqual(sorted(names), sorted(SAMPLES))
        self.assertEqual(len(names), len(set(names)))
        for entry in TABLE["idioms"]:
            with self.subTest(idiom=entry["name"]):
                self.assertTrue(entry["needles"] and entry["reason"] and entry["pattern"])
                self.assertIn(entry.get("kind", "benchmark"), ("benchmark", "automation"))
        # The first set the plan names, by one idiom at least for each language.
        spoken = {language for entry in TABLE["idioms"] for language in entry.get("languages", ())}
        self.assertEqual(spoken, {"cpp", "rust", "go", "java", "kotlin", "csharp", "node", "shell"})
        self.assertEqual({name for entry in TABLE["idioms"] for name in entry.get("files", {}).get("names", ())},
                         {"cmakelists.txt", "package.json", "deno.json", "deno.jsonc", "cargo.toml", "build.gradle",
                          "build.gradle.kts", "pom.xml"})

    def test_a_language_that_the_job_has_generators_for_has_the_same_files_here(self):
        # The two tables name a language alike, and what one takes for its source the other reads.
        for name in ("python", "node", "cpp", "rust", "go"):
            with self.subTest(language=name):
                entry = languages.get(name)
                self.assertLessEqual({suffix for suffix in (*entry.suffixes, *entry.headers) if suffix.count(".") == 1},
                                     set(TABLE["languages"][name]))

    def test_a_table_that_cannot_be_read_is_refused_with_what_is_wrong(self):
        def table(**changes):
            entry = {"name": "one", "languages": ["go"], "needles": ["x"], "pattern": "(x)", "reason": "an x"}
            entry.update(changes)
            return {"languages": {"go": [".go"]}, "results": {"suffixes": [".csv"]},
                    "idioms": [{key: value for key, value in entry.items() if value is not None}]}

        self.assertEqual(discovery._table(table())[1][".go"][0].name, "one")
        # The name below a match is looked for in four lines where the idiom says no other number.
        self.assertEqual([discovery._table(table(below="fn (?P<task>\\w+)", **more))[1][".go"][0].reach for more in ({}, {"reach": 9})],
                         [discovery.BELOW, 9])
        self.assertEqual(discovery.BELOW, 4)
        for changes, words in (({"pattern": "("}, "no pattern that can be read"),
                               ({"pattern": None}, "no pattern that can be read"),
                               ({"task": [2]}, "names a group its pattern has not"),
                               ({"below": "fn (\\w+)"}, "names a group its pattern has not"),
                               ({"reach": 2}, "names a group its pattern has not"),
                               ({"until": "^x"}, "names a group its pattern has not"),
                               ({"below": "fn (?P<task>\\w+)", "reach": 0}, "names a group its pattern has not"),
                               ({"below": "fn (?P<task>\\w+)", "until": "("}, "no pattern that can be read"),
                               ({"reason": "names {word}"}, "names a group its pattern has not"),
                               ({"most": -1}, "names a group its pattern has not"),
                               ({"within": ["a"]}, "names a group its pattern has not"),
                               ({"needles": []}, "the needles of one must be a list of words"),
                               ({"beside": "x"}, "the beside of one must be a list of words"),
                               ({"members": "scripts"}, "the members of one must be a list of words"),
                               ({"runner": "no"}, "a reason, a bound or a mark that cannot be read"),
                               ({"languages": None, "files": {"names": ["a.txt"], "paths": ["src"]}},
                                "either in the files of languages or in files named by names and suffixes"),
                               ({"languages": ["cobol"]}, "names the language cobol, which the table has not"),
                               ({"files": {"names": ["a.txt"]}}, "either in the files of languages or in files"),
                               ({"languages": None}, "either in the files of languages or in files"),
                               ({"languages": None, "files": {"names": ["Makefile"]}}, "names and suffixes are lower case"),
                               ({"kind": "statement"}, "a kind (benchmark or automation)"),
                               ({"sometimes": True}, "no field but those the table's text names: sometimes")):
            with self.subTest(changes=changes), self.assertRaises(ValueError) as refused:
                discovery._table(table(**changes))
            self.assertIn(words, str(refused.exception))
            self.assertTrue(str(refused.exception).startswith("benchmark_idioms.json: "))
        for suffixes in ([".go"], ["go"], [".GO"]):  # a suffix is what a file's name ends in, lower case
            with self.subTest(suffixes=suffixes), self.assertRaises(ValueError) as refused:
                discovery._table({**table(), "languages": {"go": [".go"], "golang": suffixes}})
            self.assertIn("must be lower case, start with a dot and be one language's", str(refused.exception))
        # The second list of needles and the members of a JSON file are kept as the table says them.
        entry = discovery._table(table(beside=["y"], members=["scripts"]))[1][".go"][0]
        self.assertEqual((entry.needles, entry.beside, entry.members), ((b"x",), (b"y",), ("scripts",)))
        twice = table()
        twice["idioms"] *= 2
        with self.assertRaises(ValueError) as refused:
            discovery._table(twice)
        self.assertIn("needs a name of its own", str(refused.exception))


# For each needle of each idiom a text that holds that needle and no other of the idiom, and that the idiom lists.
NEEDLES = {
    "google-benchmark": {"BENCHMARK": "BENCHMARK(BM_x);", "RegisterBenchmark": "benchmark::RegisterBenchmark(\"x\", f);"},
    "google-benchmark-main": {"BENCHMARK_MAIN": "BENCHMARK_MAIN();"},
    "catch2-benchmark": {"BENCHMARK": "BENCHMARK(\"x\") {"},
    "nanobench-include": {"nanobench": "#include <nanobench.h>"},
    "nanobench": {"nanobench": "ankerl::nanobench::Bench().run(\"x\", [&] {"},
    "benchmark-macro": {"BENCHMARK_": "BENCHMARK_ONE(a);"},
    "qt-benchmark": {"QBENCHMARK": "QBENCHMARK {"},
    "function-name": {"bench": "static void bench(int n) {"},
    "program-mode": {
        "bench": "if (strcmp(argv[1], \"bench\") == 0) {",
        "Bench": "puts(\" -b#    : Benchmark file(s)\");",
        "BENCH": "puts(\" -b#    : BENCHMARK file(s)\");",
        "\"perf": "if (strcmp(argv[1], \"perf\") == 0) {",
        "-perf": "if (arg == \"--perf\") {",
        " perf ": "printf(\"  perf     performance evaluation\\n\");",
        " perf-": "printf(\"  perf-all     every evaluation\\n\");",
        " perf_": "printf(\"  perf_all     every evaluation\\n\");",
        " perf=": "printf(\"  perf=N     so many evaluations\\n\");",
        " perf\\": "printf(\"  perf\\tevaluation\\n\");",
    },
    "rust-bench": {"#[bench]": "#[bench]\nfn x(b: &mut Bencher) {}"},
    "criterion-group": {"criterion_group!": "criterion_group!(benches, f);", "criterion_main!": "criterion_main!(benches);"},
    "criterion": {"bench_function": "c.bench_function(\"x\", f);", "bench_with_input": "g.bench_with_input(id, &n, f);",
                  "benchmark_group": "let g = c.benchmark_group(\"x\");"},
    "divan": {"divan::bench": "#[divan::bench]\nfn x() {}"},
    "divan-group": {"divan::bench_group": "#[divan::bench_group]\nmod x {}"},
    "divan-main": {"divan::main": "divan::main();"},
    "iai-callgrind": {"library_benchmark": "#[library_benchmark]\nfn x() {}"},
    "go-benchmark": {"testing.B": "func BenchmarkX(b *testing.B) {"},
    "go-sub-benchmark": {"testing.B": "b.Run(\"x\", func(b *testing.B) {"},
    "jmh": {"@Benchmark": "@Benchmark\npublic void x() {}"},
    "benchmarkdotnet": {"Benchmark": "[Benchmark]\npublic void X() {}"},
    "benchmarkdotnet-run": {"BenchmarkRunner": "BenchmarkRunner.Run<X>();",
                            "BenchmarkSwitcher": "BenchmarkSwitcher.FromAssembly(a).Run(args);"},
    "deno-bench": {"Deno.bench": "Deno.bench(\"x\", () => {});"},
    "js-bench": {"bench(": "bench('x', () => {});"},
    "js-bench-suite": {"new Bench(": "const b = new Bench();", "Benchmark.Suite": "const s = Benchmark.Suite('x');",
                       "new Suite": "const s = new Suite(); // of benchmark.js", "new Benchmark(": "new Benchmark('x', f);"},
    "shell-script": {"bench": "./bench", "perf": "./perf", "BENCH": "./BENCH", "PERF": "./PERF", "Bench": "./Bench",
                     "Perf": "./Perf", "asv ": "asv run"},
    "cmake-target": {"add_executable": "add_executable(x_bench x.c)", "add_custom_target": "add_custom_target(run_bench)",
                     "ADD_EXECUTABLE": "ADD_EXECUTABLE(x_bench x.c)", "ADD_CUSTOM_TARGET": "ADD_CUSTOM_TARGET(run_bench)"},
    "cmake-test": {"add_test": "add_test(NAME perf COMMAND x)", "ADD_TEST": "ADD_TEST(NAME perf COMMAND x)"},
    "cmake-target-name": {"TARGET": "set(TARGET x-bench)"},
    "cmake-subdirectory": {"add_subdirectory": "add_subdirectory(bench)", "ADD_SUBDIRECTORY": "ADD_SUBDIRECTORY(bench)"},
    "cmake-option": {"option": "option(X_BENCH \"\" OFF)", "OPTION": "OPTION(X_BENCH \"\" OFF)"},
    "cmake-test-command": {"bench": "x_bench(a)", "perf": "x_perf(a)", "BENCH": "X_BENCH(a)", "PERF": "X_PERF(a)",
                           "Bench": "x_Bench(a)", "Perf": "x_Perf(a)"},
    "package-script": {"bench": "{\"scripts\": {\"bench\": \"x\"}}", "perf": "{\"scripts\": {\"perf\": \"x\"}}",
                       "Bench": "{\"scripts\": {\"Bench\": \"x\"}}", "Perf": "{\"scripts\": {\"Perf\": \"x\"}}",
                       "BENCH": "{\"scripts\": {\"BENCH\": \"x\"}}", "PERF": "{\"scripts\": {\"PERF\": \"x\"}}"},
    "cargo-bench-target": {"[[bench]]": "[[bench]]\nname = \"x\""},
    "cargo-bench-dependency": {"criterion": "criterion = \"0.5\"", "divan": "divan = \"0.1\"", "iai": "iai = \"0.1\"",
                               "bencher": "bencher = \"0.1\""},
    "gradle-build": {"jmh": "id(\"me.champeau.jmh\")", "JMH": "task JMH {", "Jmh": "tasks.register<JmhTask>(\"x\")",
                     "bench": "task bench {", "perf": "task perf {", "Bench": "task runBench {", "Perf": "task runPerf {",
                     "BENCH": "task BENCH {", "PERF": "task PERF {"},
    "maven-build": {"jmh": "<module>jmh-x</module>", "JMH": "<id>JMH</id>", "bench": "<module>bench</module>",
                    "perf": "<id>perf</id>", "Bench": "<module>Bench</module>", "Perf": "<id>Perf</id>",
                    "BENCH": "<id>BENCH</id>", "PERF": "<id>PERF</id>"},
}


class NeedleTests(unittest.TestCase):
    def test_every_needle_of_an_idiom_is_one_that_a_file_is_read_for(self):
        # A needle that the table lacks leaves a file unread that the idiom's own pattern would list: each needle
        # has a text here that the idiom lists, and does not read where it is asked without that needle.
        self.assertEqual({entry["name"]: sorted(entry["needles"]) for entry in TABLE["idioms"]},
                         {name: sorted(texts) for name, texts in NEEDLES.items()})
        for name, texts in NEEDLES.items():
            idiom = next(item for item in discovery._idioms(SAMPLES[name][0]) if item.name == name)
            for needle, text in texts.items():
                with self.subTest(idiom=name, needle=needle):
                    data = text.encode()
                    found, _, _, _ = discovery._idiomatic((idiom,), data, text.split("\n"))
                    self.assertEqual([hit[3] for hits in found.values() for hit in hits], [name])
                    others = tuple(other for other in idiom.needles if other != needle.encode())
                    found, _, _, read = discovery._idiomatic((dataclasses.replace(idiom, needles=others),), data, text.split("\n"))
                    self.assertEqual((found, read), ({}, False))

    def test_an_idiom_with_a_second_list_of_needles_is_read_only_where_the_file_holds_one_of_each(self):
        (idiom,) = [item for item in discovery._idioms("a.js") if item.name == "js-bench-suite"]
        self.assertEqual(idiom.beside, (b"new Bench(", b"enchmark"))
        for text, listed in (("const suite = new Suite('root');", False),              # a test framework's suite
                             ("const suite = new Suite('root'); // a benchmark", True),
                             ("import { Suite } from 'benchmark';\nnew Suite()", True),
                             ("const b = new Bench();", True),                          # tinybench: its own class says it
                             ("// benchmarks\nregistry.add('first', suite);", False)):  # no needle of the first list
            with self.subTest(text=text):
                found, _, _, read = discovery._idiomatic((idiom,), text.encode(), text.split("\n"))
                self.assertEqual((bool(found), read), (listed, listed))


class IdiomTests(Fixture):
    def test_a_file_of_every_suffix_that_the_table_names_for_a_language_is_read_as_that_languages(self):
        lines = {"cpp": "BENCHMARK(BM_x);\n", "rust": "#[bench]\nfn x(b: &mut Bencher) {}\n", "go": "func BenchmarkX(b *testing.B) {\n",
                 "java": "@Benchmark\npublic void x() {}\n", "kotlin": "@Benchmark\nfun x() {}\n",
                 "csharp": "[Benchmark]\npublic void X() {}\n", "node": "bench('x', () => {});\n", "shell": "./bench\n"}
        self.assertEqual(set(lines), set(TABLE["languages"]) - {"python"})
        files = {f"src/{language}/file{suffix}": lines[language] for language in lines for suffix in TABLE["languages"][language]}
        self.assertEqual(len(files), 30)  # with .cu and .cuh, which languages.json reads as C++ too
        self.write(files)
        self.commit()
        result = self.found()
        self.assertEqual(sorted(row[0] for row in of(result) if row[2]), sorted(files))
        self.assertEqual(result["summary"]["files_read_by_language"],
                         {"cpp": 15, "csharp": 1, "go": 1, "java": 1, "kotlin": 1, "node": 8, "rust": 1, "shell": 2})

    def test_one_sample_of_each_idiom_is_listed_with_its_idiom_and_its_task(self):
        self.write({path: text for path, text, _ in SAMPLES.values() if text is not None})
        self.commit()
        result = self.found()
        kinds = {entry["name"]: entry.get("kind", "benchmark") for entry in TABLE["idioms"]}
        for idiom, (path, _, expected) in SAMPLES.items():
            with self.subTest(idiom=idiom):
                self.assertEqual(of(result, kinds[idiom], idiom), [(path, line, idiom, task) for line, task in expected])
        # Nothing else is listed: no path of a sample is named for measuring, and every candidate says its idiom.
        self.assertEqual([item for item in result["candidates"] if "idiom" not in item], [])
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        told = reasons(result)
        for place, reason in {
            ("src/strings.cc", 5): "a benchmark registered with BENCHMARK or RegisterBenchmark (Google Benchmark's forms)",
            ("src/adler32.cc", 5): "a benchmark registered through a macro of the project's own (its name starts with BENCHMARK_)",
            ("src/doubles.cpp", 2): "nanobench is included",
            ("src/doubles.cpp", 4): "a run of nanobench with its name",
            ("src/fibonacci.cpp", 2): "a benchmark of Catch2 (BENCHMARK with a name in quotes)",
            ("src/sort.rs", 3): "a benchmark of Rust's test crate (#[bench])",
            ("pkg/parse_test.go", 3): "a benchmark function of Go's testing package (func BenchmarkXxx(b *testing.B))",
            ("src/main/java/org/acme/Hello.java", 5): "a benchmark by the annotation @Benchmark (JMH, kotlinx-benchmark)",
            ("src/Md5VsSha256.cs", 2): "a benchmark of BenchmarkDotNet (the attribute [Benchmark])",
            ("src/hotpath.ts", 3): "a benchmark by a call of bench (the form of vitest, tinybench and mitata), with its name "
                                   "where it is written there",
            ("src/url.ts", 1): "a benchmark of Deno (Deno.bench)",
            # What a reason says of the line: the word for measuring that it holds, in lower case.
            ("CMakeLists.txt", 3): "an option of the CMake build names bench",
            ("CMakeLists.txt", 5): "a directory of the CMake build names bench",
            ("CMakeLists.txt", 6): "a target of the CMake build names bench",
            ("CMakeLists.txt", 7): "a test of the CMake build names perf",
            ("CMakeLists.txt", 8): "a target's name in the CMake build names perf",
            ("CMakeLists.txt", 9): "a command of the CMake build that is named for tests or for measuring names bench",
            ("CMakeLists.txt", 14): "a target of the CMake build names bench",
            ("package.json", 6): "a script of the package names perf",
            ("Cargo.toml", 4): "a benchmark framework among Cargo's dependencies: criterion",
            ("Cargo.toml", 5): "a benchmark target of Cargo ([[bench]])",
            ("build.gradle.kts", 2): "the Gradle build names jmh",
            ("pom.xml", 3): "the Maven build names benchmarks (1 of 2 such lines of the file are listed)",
            # What a script starts: the program, or the tool with what it is asked for.
            ("tools/compare.sh", 5): "a shell script starts llama-bench",
        }.items():
            self.assertEqual(told[place], reason)
        # The text of such a candidate is its line.
        self.assertIn(("benchmark", "src/strings.cc", 5, "BENCHMARK(BM_StringCreation);"), self.rows(result))
        self.assertEqual(result["summary"]["files_read_by_language"],
                         {"cpp": 8, "csharp": 2, "go": 2, "java": 1, "node": 3, "rust": 7, "shell": 1})

    def test_a_kotlin_file_and_a_cmake_module_are_read_as_the_java_file_and_the_lists_file_are(self):
        self.write({"src/Sample.kt": "@State(Scope.Benchmark)\nclass Sample {\n    @Benchmark\n    fun sum(): Int = 1 + 2\n}\n",
                    "cmake/targets.cmake": "add_custom_target(run-benchmarks COMMAND foo)\nADD_TEST(NAME BenchSmoke COMMAND foo)\n",
                    "deno.json": "{\n  \"tasks\": {\n    \"bench\": \"deno bench\"\n  }\n}\n"})
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("src/Sample.kt", 3, "jmh", "sum"),
                                      ("cmake/targets.cmake", 1, "cmake-target", "run-benchmarks"),
                                      ("cmake/targets.cmake", 2, "cmake-test", "BenchSmoke"),
                                      ("deno.json", 3, "package-script", "bench")])
        self.assertEqual(result["summary"]["files_read_by_language"], {"kotlin": 1})

    def test_a_file_is_read_by_its_lines_only_where_it_holds_a_needle(self):
        # A run with a name is nanobench's only in a file that names nanobench, and a case that is added
        # is a suite's only in a file that makes one.
        long = "// " + "x" * discovery.MAX_LINE + "\n"
        self.write({"src/plain.cpp": "void f() {\n    runner.run(\"all the tests\", [&] {});\n}\n" + long,
                    "src/nano.cpp": "// with nanobench\nvoid f() {\n    b.run(\"a task\", [&] {});\n}\n",
                    "src/set.js": "names.add('one', 1);\n" + long,
                    "src/tiny.js": "const b = new Bench();\nb.add('one', () => {});\n",
                    # A word that only starts as perf does is no needle of a program's mode: a C file is not read
                    # for it, however often it performs.
                    "src/perform.c": "/* to perform the work, and a perfect run */\nint perform(void);\n" + long,
                    # A suite is one of benchmark.js only in a file that speaks of benchmarks: a test framework has
                    # suites too.
                    "src/mocha.js": "const suite = new Suite('root');\nregistry.add('first', suite);\n" + long,
                    "src/suite.js": "const { Suite } = require('benchmark');\nconst suite = new Suite();\n"})
        self.commit()
        read, real = [], discovery._idiomatic

        def asked(*arguments):
            found = real(*arguments)
            read.append(found[-1])
            return found

        with patch.object(discovery, "_idiomatic", asked):
            result = self.found()
        self.assertEqual(of(result), [("src/nano.cpp", 3, "nanobench", "a task"),
                                      ("src/suite.js", 2, "js-bench-suite", None),
                                      ("src/tiny.js", 1, "js-bench-suite", None),
                                      ("src/tiny.js", 2, "js-bench-suite", "one")])
        # In the order they are opened in: src/mocha.js, src/nano.cpp, src/perform.c, src/plain.cpp, src/set.js,
        # src/suite.js, src/tiny.js.
        self.assertEqual(read, [False, True, False, False, False, True, True])
        # A file that holds no needle is not read by its lines, so its long line is nothing that was left out.
        self.assertEqual((result["complete"], result["warnings"]), (True, []))

    def test_a_line_gives_one_candidate_of_a_kind_by_the_first_idiom_that_it_matches(self):
        # Deno's own call is not also a call of bench, and a case added to a suite named bench is the suite's.
        self.write({"src/mixed.ts": "import { Bench } from 'tinybench';\nconst bench = new Bench();\n"
                                    "bench.add('a case', () => {});\nDeno.bench('by deno', () => {});\n"
                                    "bench('by vitest', () => {});\n"})
        self.commit()
        self.assertEqual(of(self.found()), [("src/mixed.ts", 2, "js-bench-suite", None),
                                            ("src/mixed.ts", 3, "js-bench-suite", "a case"),
                                            ("src/mixed.ts", 4, "deno-bench", "by deno"),
                                            ("src/mixed.ts", 5, "js-bench", "by vitest")])

    def test_the_name_under_an_annotation_is_looked_for_in_the_lines_the_idiom_reaches_and_no_further(self):
        reach = next(entry["reach"] for entry in TABLE["idioms"] if entry["name"] == "jmh")
        notes = "".join(f"    @Note{number:02d}\n" for number in range(reach))
        self.write({"src/Near.java": "class Near {\n    @Benchmark\n" + notes[:-len("    @Note00\n")] + "    public void near() {}\n}\n",
                    "src/Far.java": "class Far {\n    @Benchmark\n" + notes + "    public void far() {}\n}\n",
                    "src/long.rs": "#[bench]\n// fn not_read " + "x" * discovery.MAX_LINE + "\nfn after_a_long_line(b: &mut Bencher) {}\n",
                    "src/wide_test.go": "func BenchmarkWide(b *testing.B) { // " + "x" * discovery.MAX_LINE + "\n"
                                        "func BenchmarkNarrow(b *testing.B) {\n"})
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("src/Far.java", 2, "jmh", None), ("src/Near.java", 2, "jmh", "near"),
                                      ("src/long.rs", 1, "rust-bench", "after_a_long_line"),
                                      ("src/wide_test.go", 2, "go-benchmark", "BenchmarkNarrow")])
        # A line too long to read is no line of an idiom, and is said for a file that was read by its lines, as
        # for a document.
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, [f"2 files hold lines longer than {discovery.MAX_LINE} characters, which were not read: "
                                  "src/long.rs (1 line), src/wide_test.go (1 line)"]))

    def test_an_idiom_that_lists_so_many_lines_of_a_file_says_how_many_there_are(self):
        modes = "".join(f"    if (strcmp(argv[{number}], \"--bench\") == 0) {{}}\n" for number in range(5))
        self.write({"src/main.c": "int main(int argc, char ** argv) {\n" + modes + "}\n",
                    "tools/one.sh": "./bench\n", "tools/two.sh": "./bench\n./perf\n"})
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("src/main.c", 2, "program-mode", "--bench"), ("src/main.c", 3, "program-mode", "--bench"),
                                      ("src/main.c", 4, "program-mode", "--bench"),
                                      ("tools/one.sh", 1, "shell-script", None), ("tools/two.sh", 1, "shell-script", None)])
        told = reasons(result)
        self.assertEqual(told[("src/main.c", 2)], "a mode or an option of the program that is named for measuring (this line "
                                                  "alone says so: read the program's usage) (3 of 5 such lines of the file are listed)")
        self.assertEqual((told[("tools/one.sh", 1)], told[("tools/two.sh", 1)]),
                         ("a shell script starts bench", "a shell script starts bench (1 of 2 such lines of the file are listed)"))
        # By design and said in each reason: no bound of the result was reached.
        self.assertEqual((result["complete"], result["warnings"]), (True, []))

    def test_the_scripts_of_a_package_file_are_those_its_json_has_whatever_its_layout(self):
        long = "x" * (discovery.MAX_LINE + 100)
        self.write({
            # The whole file on one line: the script that names measuring, and not the first of the line.
            "a/package.json": '{"name": "x", "scripts": {"test": "vitest", "bench": "vitest bench"}}\n',
            # No script names it: the dependencies are no scripts, on one line and on a line with the scripts.
            "b/package.json": '{"name":"x","scripts":{"test":"jest","lint":"eslint ."},"devDependencies":{"benchmark":"^2.1.4"}}\n',
            "c/package.json": '{\n  "name": "x",\n  "scripts": {"test": "jest"}, "devDependencies": {"tinybench": "1"}\n}\n',
            # The end of the scripts on a line that is too long to read as a line: the file is read whole. Of a
            # script no more is read than of a line: a word behind that is none of it.
            "d/package.json": '{\n  "scripts": {\n    "test": "jest",\n    "late": "' + long + ' bench",\n'
                              '    "lint": "' + long + '" },\n  "devDependencies": {\n'
                              '    "benchmark": "^2.1.4",\n    "eslint-plugin-perf": "1"\n  }\n}\n',
            # A name that says it and a command that says it; a script that lints the benchmarks is none. The same
            # name stands before and behind the scripts, and the line is the one inside them.
            "e/package.json": '{\n  "perf": "no script",\n  "scripts": {\n    "test": "vitest run && vitest bench --run",\n'
                              '    "lint": "eslint benchmarks",\n    "perf": "node measure.js"\n  },\n'
                              '  "config": {\n    "perf": 1\n  }\n}\n',
            # Two scripts of one line are two candidates.
            "f/package.json": '{"scripts": {"bench": "a",\n  "perf:all": "b", "PERF": "c"}}\n',
            # A name whose colon stands on the next line is not found in the text: the line is the file's first.
            # So for a name that is written with an escape it need not have; a letter that is no ASCII is found
            # as it is and escaped.
            "g/package.json": '{\n  "scripts":\n  {\n    "bench"\n      : "vitest bench",\n    "p\\u0065rf": "node perf.js",\n'
                              '    "bench:caf\u00e9": "a",\n    "bench:caf\\u00e9s": "b"\n  },\n'
                              '  "config": {\n    "bench": "no script"\n  }\n}\n',
            # The tasks of Deno, of which one may be an object with its command.
            "h/deno.json": '{"tasks": {"bench": {"command": "deno bench", "description": "times it"},\n'
                           '  "check": {"description": "checks the benchmark files", "command": "deno check"},\n'
                           '  "list": ["deno bench"],\n  "speed": {"command": "deno bench --json"}}}\n',
            # A name inside a task is no task: the line is the task's own.
            "k/deno.json": '{"tasks": {"bench": "deno bench",\n  "all": {"command": "deno task check", "bench": "no task"}}}\n',
            # A name that stands twice has the command of the last, and its line.
            "l/package.json": '{"scripts": {"bench": "echo no",\n  "test": "jest",\n  "bench": "vitest bench"}}\n',
            # Scripts that are no object, and a file that is no object.
            "i/package.json": '{"scripts": ["bench"], "tasks": "perf"}\n', "j/package.json": '["scripts", {"bench": "x"}]\n',
        })
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("a/package.json", 1, "package-script", "bench"),
                                      ("e/package.json", 4, "package-script", "test"),
                                      ("e/package.json", 6, "package-script", "perf"),
                                      ("f/package.json", 1, "package-script", "bench"),
                                      ("f/package.json", 2, "package-script", "PERF"),
                                      ("f/package.json", 2, "package-script", "perf:all"),
                                      ("g/package.json", 1, "package-script", "bench"),
                                      ("g/package.json", 1, "package-script", "perf"),
                                      ("g/package.json", 7, "package-script", "bench:caf\u00e9"),
                                      ("g/package.json", 8, "package-script", "bench:caf\u00e9s"),
                                      ("h/deno.json", 1, "package-script", "bench"),
                                      ("h/deno.json", 4, "package-script", "speed"),
                                      ("k/deno.json", 1, "package-script", "bench"),
                                      ("l/package.json", 3, "package-script", "bench")])
        # What is shown is the line from the script's name on, and the script itself where its line is not found.
        self.assertEqual([row[3] for row in self.rows(result)], [
            '"bench": "vitest bench"}}', '"test": "vitest run && vitest bench --run",', '"perf": "node measure.js"',
            '"bench": "a",', '"PERF": "c"}}', '"perf:all": "b", "PERF": "c"}}', '"bench": "vitest bench"',
            '"perf": "node perf.js"', '"bench:caf\u00e9": "a",', '"bench:caf\\u00e9s": "b"',
            '"bench": {"command": "deno bench", "description": "times it"},', '"speed": {"command": "deno bench --json"}}}',
            '"bench": "deno bench",', '"bench": "vitest bench"}}'])
        # A file that is read as JSON is not read by its lines: the long line of d/package.json is nothing left out.
        self.assertEqual((result["complete"], result["warnings"]), (True, []))

    def test_a_package_file_that_does_not_parse_is_read_by_the_lines_of_its_scripts(self):
        long = "x" * (discovery.MAX_LINE + 100)
        self.write({"package.json": '{"name": "x", "scripts": {"bench": "vitest bench", "test": "vitest"},\n'
                                    ' "dependencies": {"benchmark": "^2.1.4"},}\n',
                    "ui/package.json": '{\n  "benchmark": "nothing",\n  "scripts": {\n    "perf": "node perf.js",\n  },\n'
                                       '  "dependencies": {\n    "tinybench": "' + long + '"\n  }\n}\n',
                    "deno.jsonc": '{\n  // what the project runs\n  "tasks": {\n    "bench": "deno bench"\n  }\n}\n'})
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("deno.jsonc", 4, "package-script", "bench"), ("package.json", 1, "package-script", "bench"),
                                      ("ui/package.json", 4, "package-script", "perf")])
        self.assertEqual(result["warnings"], [f"1 file holds lines longer than {discovery.MAX_LINE} characters, which were not "
                                              "read: ui/package.json (1 line)"])

    def test_what_python_holds_says_its_idiom_and_its_task_too_and_a_name_alone_says_neither(self):
        self.write({"benchmarks/bench_sort.py": "import timeit\n\ndef bench_sort():\n    pass\n\n"
                                                "class Suite:\n    def time_sort(self):\n        pass\n\n"
                                                "def time_all():\n    pass\n",
                    "tests/test_speed.py": "def test_fast(benchmark):\n    benchmark(sorted, [])\n",
                    "tools/broken_bench.py": "import pyperf\ndef bench_it(:\n",
                    "asv.conf.json": '{"benchmark_dir": "benchmarks"}\n'})
        self.commit()
        self.assertEqual(of(self.found(), "benchmark"), [
            ("asv.conf.json", 1, "asv", None),
            ("benchmarks/", 1, None, None),
            ("benchmarks/bench_sort.py", 1, None, None),
            ("benchmarks/bench_sort.py", 1, "timeit", None),
            ("benchmarks/bench_sort.py", 3, "function-name", "bench_sort"),
            ("benchmarks/bench_sort.py", 6, "asv", None),
            ("benchmarks/bench_sort.py", 10, "asv", "time_all"),
            ("tests/test_speed.py", 1, None, None),
            ("tests/test_speed.py", 1, "pytest-benchmark", "test_fast"),
            ("tools/broken_bench.py", 1, None, None),
            ("tools/broken_bench.py", 1, "pyperf", None),
            ("tools/broken_bench.py", 2, "function-name", "bench_it")])


class OrderTests(Fixture):
    FILES = {"README.md": "It is faster.\n", "zz/tool.py": "import timeit\n",
             "src/core.cc": "BENCHMARK(BM_core);\n", "tests/core_test.cc": "BENCHMARK(BM_tested);\n",
             "perf/suite.cc": "BENCHMARK(BM_suite);\n", "CMakeLists.txt": "add_executable(core_bench perf/suite.cc)\n"}

    def test_other_languages_are_opened_last_those_named_for_measuring_first_then_the_tests_then_the_rest(self):
        self.write(self.FILES)
        self.commit()
        everything = [("perf/suite.cc", 1, "google-benchmark", "BM_suite"), ("src/core.cc", 1, "google-benchmark", "BM_core"),
                      ("tests/core_test.cc", 1, "google-benchmark", "BM_tested"), ("zz/tool.py", 1, "timeit", None)]
        result = self.found()
        self.assertEqual([row for row in of(result, "benchmark") if row[2]], everything)
        self.assertEqual((result["complete"], result["summary"]["files_read"], result["summary"]["files_read_by_language"]),
                         (True, 6, {"cpp": 3, "python": 1}))
        # The documents and the build first, then the Python file; of the C++ files then as many as the bound leaves.
        for bound, read in ((2, []), (3, [3]), (4, [0, 3]), (5, [0, 2, 3])):
            with self.subTest(bound=bound), patch.object(discovery, "MAX_READ", bound):
                result = self.found()
                self.assertEqual([row for row in of(result, "benchmark") if row[2]], [everything[index] for index in read])
                self.assertEqual(result["warnings"], [f"Not every file was read: reading stopped after {bound} files were read"])
                self.assertEqual(of(result, "automation"), [("CMakeLists.txt", 1, "cmake-target", "core_bench")])
                self.assertEqual(self.rows(result, "statement"), [("statement", "README.md", 1, "It is faster.")])
                # What a name alone says needs no reading.
                self.assertIn(("perf/", 1, None, None), of(result))

    def test_a_script_that_the_automation_names_is_opened_with_the_first_and_its_reason_names_who_runs_it(self):
        self.write({".github/workflows/ci.yml": "jobs:\n  build:\n    steps:\n      - run: bash ./ci/run.sh\n"
                                                "      - run: ./tests.sh\n        working-directory: tools/server/tests\n"
                                                "      - run: ./build.sh && scripts/missing.sh\n",
                    "ci/run.sh": "./build/llama-bench -o json\n", "aa/first.sh": "./perf\n",
                    "tools/server/tests/tests.sh": "pytest --benchmark-only\n",
                    "one/build.sh": "make bench\n", "two/build.sh": "make bench\n",
                    "Makefile": "check:\n\tsh aa/first.sh\n\tbash ci/run.sh\n"})
        self.commit()
        result = self.found()
        told = reasons(result)
        self.assertEqual({file: told[(file, 1)] for file in ("aa/first.sh", "ci/run.sh", "tools/server/tests/tests.sh",
                                                             "one/build.sh", "two/build.sh")}, {
            "aa/first.sh": "a shell script starts perf (named in Makefile)",
            # The first file of the automation that names it, by the order they are read in: the Makefile does too.
            "ci/run.sh": "a shell script starts llama-bench (named in .github/workflows/ci.yml)",
            # A step that runs in a directory names a script by the end of its path, where one script alone ends so.
            "tools/server/tests/tests.sh": "a shell script starts pytest --benchmark-only (named in .github/workflows/ci.yml)",
            "one/build.sh": "a shell script starts make bench", "two/build.sh": "a shell script starts make bench"})
        # Opened before the scripts that nothing names: tests/z.sh stands below the tests, zz.sh nowhere.
        self.write({"tests/z.sh": "./bench\n", "zz.sh": "./bench\n"})
        self.commit()
        # .github/workflows/ci.yml, Makefile, then of the scripts those the automation names, by their paths.
        for bound, read in ((2, []), (3, ["aa/first.sh"]), (5, ["aa/first.sh", "ci/run.sh", "tools/server/tests/tests.sh"]),
                            (6, ["aa/first.sh", "ci/run.sh", "tests/z.sh", "tools/server/tests/tests.sh"]),
                            (7, ["aa/first.sh", "ci/run.sh", "one/build.sh", "tests/z.sh", "tools/server/tests/tests.sh"])):
            with self.subTest(bound=bound), patch.object(discovery, "MAX_READ", bound):
                self.assertEqual([row[0] for row in of(self.found(), "automation", "shell-script")], read)

    def test_a_comment_of_the_automation_and_a_line_too_long_to_read_name_no_script(self):
        self.write({".github/workflows/ci.yml": "jobs:\n  build:\n    steps:\n      # see tools/old.sh for the history\n"
                                                "      - run: bash ci/run.sh\n"
                                                "      - run: bash long/only.sh " + "x" * discovery.MAX_LINE + "\n",
                    "Makefile": "check:\n\t# sh tools/older.sh\n",
                    "ci/run.sh": "./bench\n", "tools/old.sh": "./bench\n", "tools/older.sh": "./bench\n", "long/only.sh": "./bench\n"})
        self.commit()
        told = reasons(self.found())
        self.assertEqual({file: told[(file, 1)] for file in ("ci/run.sh", "tools/old.sh", "tools/older.sh", "long/only.sh")}, {
            "ci/run.sh": "a shell script starts bench (named in .github/workflows/ci.yml)",
            "tools/old.sh": "a shell script starts bench", "tools/older.sh": "a shell script starts bench",
            "long/only.sh": "a shell script starts bench"})

    def test_a_source_file_of_another_language_that_is_too_large_is_named(self):
        self.write({"README.md": "It is faster.\n" + "x" * 5000, "src/big.cc": "BENCHMARK(BM_big);\n" + "// x\n" * 1500,
                    "src/huge.go": "package x\n" + "// x\n" * 1500, "src/small.cc": "BENCHMARK(BM_small);\n",
                    "big.cmake": "add_executable(bench main.c)\n" + "# x\n" * 1500})
        self.commit()
        with patch.object(discovery, "MAX_FILE_BYTES", 4096):
            result = self.found()
        self.assertEqual(of(result), [("src/small.cc", 1, "google-benchmark", "BM_small")])
        # A document and a file of the build are counted as they were; the source files are named.
        self.assertEqual((result["complete"], result["warnings"]), (False, [
            "2 files were not read: larger than 4096 bytes",
            "2 source files of other languages were not read: larger than 4096 bytes: src/big.cc, src/huge.go"]))
        self.write({f"src/more{number}.rs": "// x\n" * 1500 for number in range(5)})
        self.commit()
        with patch.object(discovery, "MAX_FILE_BYTES", 4096):
            self.assertEqual(self.found()["warnings"][1], "7 source files of other languages were not read: larger than 4096 "
                             "bytes: src/big.cc, src/huge.go, src/more0.rs, src/more1.rs, src/more2.rs and 2 more")

    def test_a_file_that_gave_an_idioms_candidate_and_differs_from_the_commit_is_named(self):
        self.write({"src/core.cc": "BENCHMARK(BM_core);\n", "src/plain.cc": "int x;\n", "CMakeLists.txt": "add_test(NAME bench COMMAND x)\n",
                    "run.sh": "./bench\n"})
        self.commit()
        head = self.git("rev-parse", "HEAD")[:12]
        self.assertEqual(self.found()["warnings"], [])
        for name in ("src/core.cc", "src/plain.cc", "CMakeLists.txt", "run.sh"):
            (self.root / name).write_text((self.root / name).read_text() + "\n")
        self.assertEqual(self.found()["warnings"], [
            f"3 files that gave candidates differ from the commit {head} (changed or added, and not committed): "
            "CMakeLists.txt, run.sh, src/core.cc. What is listed of them is the working tree's, and a claim is held "
            "against the commit"])


class ClockTests(Fixture):
    """The time is asked while a file is read by its lines: whatever a pattern of the table and a file of the
    project do, the reading passes its bound by no more than one line's search."""

    def read(self, files, at):
        """(the result for ``files``, how often the clock was asked inside a file) where the time is over at
        the ``at``-th such asking."""
        self.write(files)
        self.commit()
        clock, askings, real = SimpleNamespace(now=0.0), [], discovery._idiomatic

        def idiomatic(idioms, data, lines, late):
            def asked():
                askings.append(len(askings) + 1)
                if askings[-1] == at:
                    clock.now = discovery.MAX_SECONDS + 1
                return late()
            return real(idioms, data, lines, asked)

        with patch.object(discovery, "time", SimpleNamespace(monotonic=lambda: clock.now)), \
                patch.object(discovery, "_idiomatic", idiomatic):
            return self.found(), len(askings)

    FILES = {"src/many.cc": "".join(f"BENCHMARK(BM_{number});\n" for number in range(1000)), "src/next.cc": "BENCHMARK(BM_next);\n"}

    def test_the_clock_is_asked_every_so_many_lines_and_the_files_lines_are_read_no_further_when_the_time_is_over(self):
        # Asked at the first line, at line 257 and at line 513 of the first idiom that reads the file: there the
        # time is over, and 512 lines were searched.
        result, askings = self.read(self.FILES, 3)
        self.assertEqual((discovery.ASK, askings), (256, 3))
        self.assertEqual([(file, line) for file, line, _, _ in of(result)], [("src/many.cc", line) for line in range(1, 21)])
        self.assertEqual((result["complete"], result["warnings"], result["summary"]["files_read"]), (False, [
            f"Not every file was read: reading stopped after {discovery.MAX_SECONDS:g} seconds had passed",
            "src/many.cc: 20 of 512 benchmark candidates are listed"], 1))

    def test_the_clock_is_asked_before_a_long_line(self):
        wide = "".join(f"BENCHMARK(BM_{number}); // " + "x" * discovery.ASK + "\n" for number in range(30))
        result, askings = self.read({"src/wide.cc": wide, "src/zz.cc": "BENCHMARK(BM_next);\n"}, 3)
        self.assertEqual(askings, 3)
        self.assertEqual(of(result), [("src/wide.cc", 1, "google-benchmark", "BM_0"), ("src/wide.cc", 2, "google-benchmark", "BM_1")])
        self.assertEqual(result["warnings"],
                         [f"Not every file was read: reading stopped after {discovery.MAX_SECONDS:g} seconds had passed"])

    def test_a_reading_that_keeps_its_time_is_complete(self):
        result, askings = self.read(self.FILES, 0)
        reading = [idiom.name for idiom in discovery._idioms("src/many.cc")
                   if any(needle in self.FILES["src/many.cc"].encode() for needle in idiom.needles)]
        self.assertEqual(reading[0], "google-benchmark")
        # Four askings for each idiom that reads the thousand lines, one for each that reads the other file's line.
        self.assertEqual(askings, 5 * len(reading))
        self.assertEqual((len(of(result)), result["complete"], result["warnings"]),
                         (21, False, ["src/many.cc: 20 of 1000 benchmark candidates are listed"]))


class ListTests(Fixture):
    """Under the bound of a kind the candidates that a name, a document, Python's forms and the task configuration
    gave are listed as they are without the table of idioms; what the table gave takes the places they leave."""

    PYTHON = {"tox.ini": "[testenv:bench]\ncommands = python tools/benchmark.py\n",
              "setup.cfg": "[tool:pytest]\naddopts = --benchmark-skip\n"}
    SCRIPTS = {f"ci/{letter}.sh": "./bench\n" for letter in "abcd"}
    SAID = ("candidates are listed, and those that the table of idioms gave (other languages, the build, shell scripts) "
            "take the places that the others leave: ")

    def automation(self, result):
        return [(item["file"], item["line"]) for item in result["candidates"] if item["kind"] == "automation"]

    def test_what_the_table_gave_takes_the_places_of_a_kind_that_the_others_leave(self):
        self.write(self.PYTHON)
        self.commit()
        alone = self.found()
        self.assertEqual(self.automation(alone), [("setup.cfg", 2), ("tox.ini", 1), ("tox.ini", 2)])
        self.write(self.SCRIPTS)
        self.commit()
        everything = [*((name, 1) for name in self.SCRIPTS), ("setup.cfg", 2), ("tox.ini", 1), ("tox.ini", 2)]
        result = self.found()
        self.assertEqual((self.automation(result), result["complete"], result["warnings"]), (everything, True, []))
        # Five places: the three of the task configuration, and the first two scripts by their paths. The list
        # keeps its order, by path.
        with patch.dict(discovery.MAX_OF_KIND, {"automation": 5}):
            result = self.found()
        self.assertEqual(self.automation(result), [("ci/a.sh", 1), ("ci/b.sh", 1), ("setup.cfg", 2), ("tox.ini", 1), ("tox.ini", 2)])
        self.assertEqual([item for item in result["candidates"] if "idiom" not in item], alone["candidates"])
        self.assertEqual((result["complete"], result["summary"]["automation"], result["warnings"]), (False, 5, [
            "At most 5 automation " + self.SAID + "2 of them, of 2 files, are not listed (ci/c.sh: 1, ci/d.sh: 1)"]))
        # Exactly the places the others take: none is left.
        with patch.dict(discovery.MAX_OF_KIND, {"automation": 3}):
            result = self.found()
        self.assertEqual((self.automation(result), result["warnings"]), ([("setup.cfg", 2), ("tox.ini", 1), ("tox.ini", 2)], [
            "At most 3 automation " + self.SAID + "4 of them, of 4 files, are not listed (ci/a.sh: 1, ci/b.sh: 1, ci/c.sh: 1, "
            "ci/d.sh: 1)"]))
        # Fewer places than the others have: they are cut as they are without the table, and said as they are.
        with patch.dict(discovery.MAX_OF_KIND, {"automation": 2}):
            result = self.found()
        self.assertEqual((self.automation(result), result["warnings"]), ([("setup.cfg", 2), ("tox.ini", 1)], [
            "At most 2 automation candidates are listed: the list ends in tox.ini, with 1 of its 2",
            "At most 2 automation " + self.SAID + "4 of them, of 4 files, are not listed (ci/a.sh: 1, ci/b.sh: 1, ci/c.sh: 1, "
            "ci/d.sh: 1)"]))
        # Many files of which nothing is listed: five are named.
        self.write({f"ci/more{number}.sh": "./perf\n" for number in range(4)})
        self.commit()
        with patch.dict(discovery.MAX_OF_KIND, {"automation": 3}):
            self.assertEqual(self.found()["warnings"], [
                "At most 3 automation " + self.SAID + "8 of them, of 8 files, are not listed (ci/a.sh: 1, ci/b.sh: 1, ci/c.sh: 1, "
                "ci/d.sh: 1, ci/more0.sh: 1 and 3 more)"])

    def test_a_file_that_a_name_lists_is_not_pushed_out_by_the_lines_of_the_files_before_it(self):
        # Three files that their names list and that hold four benchmarks each, and one that only its lines list.
        benchmarks = "package x\n" + "".join(f"func Benchmark{number}(b *testing.B) {{}}\n" for number in range(1, 5))
        self.write({**{f"x{number}_timing_test.go": benchmarks for number in (1, 2, 3)},
                    "z_test.go": "package x\nfunc BenchmarkZ(b *testing.B) {}\nfunc BenchmarkY(b *testing.B) {}\n"})
        self.commit()
        with patch.dict(discovery.MAX_OF_KIND, {"benchmark": 8}), patch.dict(discovery.MAX_OF_FILE, {"benchmark": 3}):
            result = self.found()
        # Every name is listed; a file lists three candidates, its name among them; the lines fill the five
        # places that the names leave, by path.
        self.assertEqual(of(result), [
            ("x1_timing_test.go", 1, None, None),
            ("x1_timing_test.go", 2, "go-benchmark", "Benchmark1"), ("x1_timing_test.go", 3, "go-benchmark", "Benchmark2"),
            ("x2_timing_test.go", 1, None, None),
            ("x2_timing_test.go", 2, "go-benchmark", "Benchmark1"), ("x2_timing_test.go", 3, "go-benchmark", "Benchmark2"),
            ("x3_timing_test.go", 1, None, None), ("x3_timing_test.go", 2, "go-benchmark", "Benchmark1")])
        self.assertEqual(result["warnings"], [
            "x1_timing_test.go: 3 of 5 benchmark candidates are listed",
            "x2_timing_test.go: 3 of 5 benchmark candidates are listed",
            "At most 8 benchmark " + self.SAID + "5 of them, of 2 files, are not listed: the list of them ends in "
            "x3_timing_test.go, with 1 of its 4, and holds nothing of the 1 file after it (z_test.go: 2)"])
        # The bound of a kind alone: all three names, and of the lines as many as there are places.
        with patch.dict(discovery.MAX_OF_KIND, {"benchmark": 6}):
            result = self.found()
        self.assertEqual([(file, line) for file, line, _, _ in of(result)], [
            ("x1_timing_test.go", 1), ("x1_timing_test.go", 2), ("x1_timing_test.go", 3), ("x1_timing_test.go", 4),
            ("x2_timing_test.go", 1), ("x3_timing_test.go", 1)])
        self.assertEqual(result["warnings"], [
            "At most 6 benchmark " + self.SAID + "11 of them, of 4 files, are not listed: the list of them ends in "
            "x1_timing_test.go, with 3 of its 4, and holds nothing of the 3 files after it (x2_timing_test.go: 4, "
            "x3_timing_test.go: 4, z_test.go: 2)"])

    def test_of_a_files_candidates_the_first_are_kept_and_the_others_are_counted(self):
        # Thirty registrations and, between them, five functions named for measuring: two idioms of one kind.
        lines = []
        for number in range(30):
            lines.append(f"BENCHMARK(BM_{number});")
            if number % 6 == 5:
                lines.append(f"static void bench_{number}(int n) {{")
        text = "\n".join(lines) + "\n"
        self.assertEqual(discovery.MAX_OF_FILE["benchmark"], 20)
        found, more, _, _ = discovery._idiomatic(discovery._idioms("src/many.cc"), text.encode(), text.split("\n"))
        self.assertEqual(([hit[0] for hit in found["benchmark"]], more), (list(range(1, 21)), {"benchmark": 15}))
        self.assertEqual([hit[3] for hit in found["benchmark"]][5:8], ["google-benchmark", "function-name", "google-benchmark"])
        with patch.dict(discovery.MAX_OF_FILE, {"benchmark": 4}):
            found, more, _, _ = discovery._idiomatic(discovery._idioms("src/many.cc"), text.encode(), text.split("\n"))
        self.assertEqual(([hit[0] for hit in found["benchmark"]], more), ([1, 2, 3, 4], {"benchmark": 31}))
        # An idiom's own bound is no bound of the file: the lines beyond it are said in the reason, and are none
        # of the candidates that are left out.
        modes = "".join(f"    if (strcmp(argv[{number}], \"--bench\") == 0) {{}}\n" for number in range(5))
        found, more, _, _ = discovery._idiomatic(discovery._idioms("src/main.c"), modes.encode(), modes.split("\n"))
        self.assertEqual(([hit[0] for hit in found["benchmark"]], more), ([1, 2, 3], {"benchmark": 0}))
        # Of a line that is counted and not kept nothing more is looked for: not the name below it.
        (rust,) = [item for item in discovery._idioms("a.rs") if item.name == "rust-bench"]
        looked = []
        below = SimpleNamespace(search=lambda part: looked.append(part) or rust.below.search(part))
        benches = "".join(f"#[bench]\nfn bench_{number}(b: &mut Bencher) {{}}\n" for number in range(30))
        found, more, _, _ = discovery._idiomatic((dataclasses.replace(rust, below=below),), benches.encode(), benches.split("\n"))
        self.assertEqual((len(found["benchmark"]), more, len(looked), found["benchmark"][-1][4]), (20, {"benchmark": 10}, 40, "bench_19"))
        # A file's candidates stand by line, and those of one line by their reasons, whoever gave them.
        self.write({"src/many.cc": text, "bench_one.cc": "BENCHMARK(BM_one);\nBENCHMARK(BM_two);\n"})
        self.commit()
        result = self.found()
        self.assertEqual(of(result)[:3], [("bench_one.cc", 1, "google-benchmark", "BM_one"), ("bench_one.cc", 1, None, None),
                                          ("bench_one.cc", 2, "google-benchmark", "BM_two")])
        self.assertEqual(([row[1] for row in of(result)[3:]], result["warnings"]),
                         (list(range(1, 21)), ["src/many.cc: 20 of 35 benchmark candidates are listed"]))


class BuildDirectoryTests(Fixture):
    def test_a_file_of_the_build_that_git_tracks_below_build_is_read_for_the_builds_idioms_alone(self):
        # lz4 and zstd keep their CMake build below build/. Everything else below such a directory, and every
        # file below the other directories of what is built, installed or taken from elsewhere, stays unread.
        self.write({"CMakeLists.txt": "add_subdirectory(build/cmake)\n",
                    "build/cmake/CMakeLists.txt": "add_executable(lz4_bench bench.c)\n",
                    "build/cmake/bench.cmake": "add_test(NAME perf COMMAND lz4_bench)\n",
                    "build/js/package.json": '{"scripts": {"bench": "node bench.js"}}\n',
                    "build/bench.c": "static void bench(int n) {\n}\n", "build/README.md": "It is faster.\n",
                    "build/Makefile": "bench:\n\t./bench\n", "build/run_bench.sh": "./bench\n",
                    "build/benchmarks/results.py": "import timeit\n",
                    "dist/CMakeLists.txt": "add_executable(dist_bench bench.c)\n",
                    "vendor/lib/CMakeLists.txt": "add_executable(vendor_bench bench.c)\n",
                    "build/vendor/CMakeLists.txt": "add_executable(both_bench bench.c)\n",
                    "node_modules/pkg/package.json": '{"scripts": {"bench": "node bench.js"}}\n'})
        self.commit()
        result = self.found()
        self.assertEqual(of(result), [("build/cmake/CMakeLists.txt", 1, "cmake-target", "lz4_bench"),
                                      ("build/cmake/bench.cmake", 1, "cmake-test", "perf"),
                                      ("build/js/package.json", 1, "package-script", "bench")])
        self.assertEqual((result["summary"]["files"], result["summary"]["files_read"], result["complete"], result["warnings"]),
                         (4, 4, True, []))
        # A directory that is no working tree of Git is walked as it was: nothing below build/ is looked at.
        (self.root / ".git").rename(self.base / "git")
        plain = self.found()
        self.assertEqual((of(plain), plain["summary"]["files"]), ([], 1))


class PrecisionTests(Fixture):
    def test_perf_in_perform_is_no_word_for_measuring_and_in_performance_it_is(self):
        self.write({".github/workflows/ci.yml": "steps:\n  - name: Next, perform the following task\n"
                                                "  - name: it performs, it performed, a perfect run, with Perforce\n"
                                                "  - run: make performance\n  - run: make perf\n"
                                                "  - name: a performant build\n  - run: ./perftest\n",
                    "tools/performer.py": "x = 1\n", "tools/perfect_hash.py": "x = 1\n", "tools/perforce.py": "x = 1\n",
                    "tools/performance.py": "x = 1\n", "tools/perf_run.py": "x = 1\n", "tools/perftest.py": "x = 1\n",
                    "transforms/perform/apply.py": "x = 1\n"})
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result, "automation"), [
            ("automation", ".github/workflows/ci.yml", 4, "- run: make performance"),
            ("automation", ".github/workflows/ci.yml", 5, "- run: make perf"),
            ("automation", ".github/workflows/ci.yml", 6, "- name: a performant build"),
            ("automation", ".github/workflows/ci.yml", 7, "- run: ./perftest")])
        self.assertEqual([row[1] for row in self.rows(result, "benchmark")],
                         ["tools/perf_run.py", "tools/performance.py", "tools/perftest.py"])
        for word, says in (("perform", None), ("performs.py", None), ("performed", None), ("Perfect", None), ("perforated", None),
                           ("perforce", None), ("performance", "perf"), ("Performant", "perf"), ("perf", "perf"),
                           ("perfs", "perf"), ("test-quantize-perf.cpp", "perf"), ("perform_bench", "bench")):
            with self.subTest(word=word):
                self.assertEqual(discovery._says_benchmark(word), says)

    def test_a_line_that_only_performs_names_no_test_file_for_measuring(self):
        files = {"tests/test_load.py": "def benchmark_load():\n    pass\n"}
        for line, sits in (("Then perform the checks in tests/test_load.py.", " (in a test file)"),
                           ("Its performance is checked in tests/test_load.py.", " (named in README.md)")):
            with self.subTest(line=line):
                self.write({**files, "README.md": line + "\n"})
                self.commit()
                self.assertEqual(reasons(self.found())[("tests/test_load.py", 1)], "a function named benchmark_*" + sits)

    def test_the_label_of_the_machine_a_job_runs_on_is_no_task(self):
        self.write({".github/workflows/ci.yml": "jobs:\n  high-perf:\n    runs-on: [self-hosted, perf]\n"
                                                "  other:\n    runs-on: cpu-performance\n    steps:\n      - run: make bench\n"
                                                "  matrix:\n    include:\n      - runs-on: benchmark-runner\n"
                                                "        runs-on-perf: no label\n"})
        self.commit()
        self.assertEqual(self.rows(self.found(), "automation"), [
            ("automation", ".github/workflows/ci.yml", 2, "high-perf:"),
            ("automation", ".github/workflows/ci.yml", 7, "- run: make bench"),
            ("automation", ".github/workflows/ci.yml", 11, "runs-on-perf: no label")])

    def test_a_file_of_the_build_is_no_document_whatever_its_suffix(self):
        self.write({"CMakeLists.txt": "# a much faster build with low overhead\nproject(x)\n", "notes.txt": "It is faster.\n",
                    "docs/CMakeLists.txt": "# throughput\n"})
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result), [("statement", "notes.txt", 1, "It is faster.")])
        self.assertEqual([discovery._document(name) for name in ("CMakeLists.txt", "docs/CMakeLists.txt", "notes.txt",
                                                                 "docs/usage.txt")], [None, None, 1, 3])

    def test_result_data_in_a_directory_named_for_measuring_is_no_benchmark_code(self):
        self.write({"benches/dgx/run1.html": "<html></html>\n", "benches/dgx/bench_table.csv": "a,b\n", "benches/data.json": "{}\n",
                    "benchmarks/bench_sort.py": "x = 1\n", "benchmarks/results.json": "{}\n",
                    "benchmarks/asv.conf.json": '{"benchmark_dir": "."}\n', "benchmarks/package.json": "{}\n",
                    "perf/only.cc": "int x;\n", "docs/benchmark.html": "<html></html>\n", "results/bench.csv": "a,b\n"})
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result, "benchmark"), [
            ("benchmark", "benches/", 1, "data.json, dgx/bench_table.csv, dgx/run1.html"),
            ("benchmark", "benchmarks/", 1, "asv.conf.json, bench_sort.py, package.json"),
            ("benchmark", "benchmarks/asv.conf.json", 1, "benchmark_dir: ."),
            ("benchmark", "benchmarks/bench_sort.py", 1, "benchmarks/bench_sort.py"),
            # Outside such a directory a file is listed for its name, as it was.
            ("benchmark", "docs/benchmark.html", 1, "docs/benchmark.html"),
            ("benchmark", "perf/", 1, "only.cc"),
            ("benchmark", "results/bench.csv", 1, "results/bench.csv")])
        told = reasons(result)
        # The files of configuration that a directory of JavaScript benchmarks holds are no data, and of a
        # directory of many files of data the first are shown, with a mark that more follow.
        many = {f"timing/run{number:02}.csv": "a,b\n" for number in range(discovery.MAX_OF_DIRECTORY + 1)}
        self.write({"speed/package-lock.json": "{}\n", "speed/deno.json": "{}\n", "speed/tsconfig.json": "{}\n",
                    "speed/jsconfig.json": "{}\n", "speed/out.json": "{}\n", **many})
        self.commit()
        rows = {row[1]: row[3] for row in self.rows(self.found(), "benchmark")}
        self.assertEqual((rows["speed/"], reasons(self.found())[("speed/", 1)]),
                         ("deno.json, jsconfig.json, package-lock.json, tsconfig.json",
                          "a directory whose name says speed: 4 files, and 1 file of data (results or inputs) that is no code (.json)"))
        self.assertEqual(rows["timing/"], ", ".join(sorted(name[len("timing/"):] for name in many)[:discovery.MAX_OF_DIRECTORY]) + ", ...")
        self.assertEqual((told[("benches/", 1)], told[("benchmarks/", 1)], told[("perf/", 1)]),
                         ("a directory whose name says bench: it holds data (results or inputs) and no code (3 files: .csv, .html, .json)",
                          "a directory whose name says benchmark: 3 files, and 1 file of data (results or inputs) that is no code (.json)",
                          "a directory whose name says perf: 1 file"))


class LayoutTests(Fixture):
    def test_a_repository_laid_out_as_llama_cpp_is(self):
        # A benchmark program below tools/ that the build names by a variable, a perf mode inside a test
        # program, timing loops inside ordinary tests, a script that compares two commits and that nothing
        # names, CI that runs a shell script, a web interface with vitest benchmarks, and results of old runs.
        self.write({
            "README.md": "# llama\n\nState-of-the-art performance on a wide range of hardware.\n",
            "CMakeLists.txt": "cmake_minimum_required(VERSION 3.14)\nproject(llama C CXX)\n"
                              "# TODO: analyze performance impact\nadd_subdirectory(tools)\nadd_subdirectory(tests)\n",
            "tools/CMakeLists.txt": "if (LLAMA_BUILD_TOOLS)\n    add_subdirectory(llama-bench)\nendif()\n",
            "tools/llama-bench/CMakeLists.txt": "set(TARGET llama-bench)\nadd_executable(${TARGET} main.cpp)\n"
                                                "target_link_libraries(${TARGET} PRIVATE llama)\n",
            "tools/llama-bench/llama-bench.cpp": "int llama_bench_main(int argc, char ** argv) {\n    return 0;\n}\n",
            "tools/llama-bench/main.cpp": "int main(int argc, char ** argv) {\n    return llama_bench_main(argc, argv);\n}\n",
            "tests/CMakeLists.txt": "llama_build_and_test(test-sampling.cpp)\nllama_build_and_test(test-quantize-perf.cpp LINK ggml)\n",
            "tests/test-backend-ops.cpp": "static void usage(char ** argv) {\n"
                                          "    printf(\"Usage: %s [mode] [options]\\n\\n\", argv[0]);\n"
                                          "    printf(\"  test     (default) compare with CPU backend for correctness\\n\");\n"
                                          "    printf(\"  perf     performance evaluation\\n\");\n}\n"
                                          "int main(int argc, char ** argv) {\n"
                                          "    if (strcmp(argv[1], \"perf\") == 0) {\n        mode = MODE_PERF;\n    }\n}\n",
            "tests/test-sampling.cpp": "static void bench(llama_sampler * cnstr, const char * cnstr_name, int n_iter) {\n}\n"
                                       "static void test_perf() {\n    bench(make(), \"top-k\", 16);\n}\n",
            "tests/test-quantize-perf.cpp": "int main() {\n    return 0;\n}\n",
            "src/llama.cpp": "// It performs the decoding.\nint llama_decode() {\n    return 0;\n}\n",
            # As the project's own: the tool is a variable with a default, the program is started through it, and
            # the lines that start a program named for measuring are those of the comparison.
            "scripts/compare-commits.sh": "#!/usr/bin/env bash\ntool=${3:-llama-bench}\n./scripts/compare-llama-bench.py --check\n"
                                          "dir=\"build-bench\"\ncmake --build ${dir} -t $tool\n${dir}/bin/$tool | sqlite3 db\n"
                                          "./scripts/compare-llama-bench.py -b $1 -c $2 --tool $tool\n",
            "scripts/bench-models.sh": "#!/usr/bin/env bash\nRESULTS=\"bench-models-results.txt\"\n"
                                       "printf -- \"- \\`llama-bench\\`\\n\" | tee -a \"$RESULTS\"\n"
                                       "./bin/llama-bench \\\n    -m \"${HFF}\" -fa 1 | tee -a \"$RESULTS\"\n",
            # Scripts that name a file or a switch for measuring and start nothing that measures.
            "scripts/sync-ggml.sh": "#!/bin/bash\ncp -rpv ../ggml/tests/test-quantize-perf.cpp ./tests/test-quantize-perf.cpp\n",
            "scripts/sync-ggml-am.sh": "#!/bin/bash\ncat > $SRC_LLAMA/files <<EOF\n    tests/test-quantize-fns.cpp \\\n"
                                       "    tests/test-quantize-perf.cpp \\\nEOF\n",
            "ci/run.sh": "#!/usr/bin/env bash\nif [ -z ${GG_BUILD_LOW_PERF} ]; then\n    ctest\nfi\n",
            ".github/workflows/build.yml": "jobs:\n  ubuntu:\n    runs-on: [self-hosted, perf]\n    steps:\n"
                                           "      - name: Next, perform the following task\n"
                                           "        run: GG_BUILD_LOW_PERF=1 bash ./ci/run.sh ./tmp/results\n",
            "ui/package.json": "{\n  \"scripts\": {\n    \"test\": \"vitest run\",\n    \"bench\": \"vitest bench\"\n  },\n"
                               "  \"devDependencies\": {\n    \"eslint-plugin-perfectionist\": \"5.13.0\"\n  }\n}\n",
            "ui/tests/unit/hotpath.bench.ts": "import { bench, describe } from 'vitest';\n\ndescribe('diff', () => {\n"
                                              "\tbench('50 x 50 lines', () => {\n\t\tdiff(a, b);\n\t});\n});\n",
            "benches/dgx-spark/run.html": "<html></html>\n", "benches/dgx-spark/run.json": "{}\n",
        })
        self.commit()
        result = self.found()
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        self.assertEqual(self.rows(result, "statement"),
                         [("statement", "README.md", 3, "State-of-the-art performance on a wide range of hardware.")])
        told = reasons(result)
        self.assertEqual([(file, line, idiom, task, told[(file, line)]) for file, line, idiom, task in of(result, "benchmark")], [
            ("benches/", 1, None, None,
             "a directory whose name says bench: it holds data (results or inputs) and no code (2 files: .html, .json)"),
            ("scripts/bench-models.sh", 1, None, None, "its name says bench"),
            ("tests/test-backend-ops.cpp", 4, "program-mode", "perf",
             "a mode or an option of the program that is named for measuring (this line alone says so: read the "
             "program's usage) (in a test file)"),
            ("tests/test-backend-ops.cpp", 7, "program-mode", "perf",
             "a mode or an option of the program that is named for measuring (this line alone says so: read the "
             "program's usage) (in a test file)"),
            ("tests/test-quantize-perf.cpp", 1, None, None, "its name says perf"),
            ("tests/test-sampling.cpp", 1, "function-name", "bench",
             "a function named bench* (a timing loop of the project's own, as far as its name says) (in a test file)"),
            ("tools/llama-bench/", 1, None, None, "a directory whose name says bench: 3 files"),
            ("tools/llama-bench/llama-bench.cpp", 1, None, None, "its name says bench"),
            ("ui/tests/unit/hotpath.bench.ts", 1, None, None, "its name says bench"),
            ("ui/tests/unit/hotpath.bench.ts", 4, "js-bench", "50 x 50 lines",
             "a benchmark by a call of bench (the form of vitest, tinybench and mitata), with its name where it is written there"),
        ])
        self.assertEqual([(file, line, idiom, task, told[(file, line)]) for file, line, idiom, task in of(result, "automation")], [
            (".github/workflows/build.yml", 6, None, None, "the project's automation names perf"),
            ("scripts/bench-models.sh", 4, "shell-script", None, "a shell script starts llama-bench"),
            ("scripts/compare-commits.sh", 3, "shell-script", None,
             "a shell script starts compare-llama-bench.py (1 of 2 such lines of the file are listed)"),
            ("tests/CMakeLists.txt", 2, "cmake-test-command", None,
             "a command of the CMake build that is named for tests or for measuring names perf"),
            ("tools/CMakeLists.txt", 2, "cmake-subdirectory", None, "a directory of the CMake build names bench"),
            ("tools/llama-bench/CMakeLists.txt", 1, "cmake-target-name", "llama-bench", "a target's name in the CMake build names bench"),
            ("ui/package.json", 4, "package-script", "bench", "a script of the package names bench"),
        ])
        self.assertEqual(result["summary"], {"files": 21, "files_read": 19, "files_read_by_language": {"cpp": 6, "node": 1, "shell": 5},
                                             "statement": 1, "benchmark": 10, "automation": 7})

    def test_a_python_project_is_listed_as_it_was(self):
        # Nothing of a project that has none of the new files changes but the count of its Python files.
        self.write({"README.md": "It trains much faster.\n", "tools/benchmark.py": "import timeit\ndef main():\n    pass\n",
                    "tox.ini": "[testenv:bench]\ncommands = python tools/benchmark.py\n", "pkg/core.py": "x = 1\n"})
        self.commit()
        result = self.found()
        self.assertEqual(result["candidates"], [
            {"kind": "statement", "file": "README.md", "line": 1, "reason": "compares speeds: faster", "text": "It trains much faster."},
            {"kind": "benchmark", "file": "tools/benchmark.py", "line": 1, "reason": "its name says benchmark",
             "text": "tools/benchmark.py"},
            {"kind": "benchmark", "file": "tools/benchmark.py", "line": 1, "reason": "uses timeit", "text": "import timeit",
             "idiom": "timeit"},
            {"kind": "automation", "file": "tox.ini", "line": 1, "reason": "the project's automation names bench",
             "text": "[testenv:bench]"},
            {"kind": "automation", "file": "tox.ini", "line": 2, "reason": "the project's automation names bench",
             "text": "commands = python tools/benchmark.py"}])
        self.assertEqual(result["summary"], {"files": 4, "files_read": 4, "files_read_by_language": {"python": 2},
                                             "statement": 1, "benchmark": 2, "automation": 2})


class PatternTests(unittest.TestCase):
    """What a pattern of the table takes and what it leaves, line by line: the forms a sample has no room for."""

    def lines(self, idiom, path, lines):
        entry = dataclasses.replace(next(item for item in discovery._idioms(path) if item.name == idiom), most=0)
        text = "\n".join(lines) + "\n"
        with patch.dict(discovery.MAX_OF_FILE, {"benchmark": len(lines), "automation": len(lines)}):
            # Every line, whatever the idiom's bound and the file's.
            found, more, _, _ = discovery._idiomatic((entry,), text.encode(), text.split("\n"))
        self.assertEqual(set(more.values()), {0} if found else set())
        return [(line, discovery._clip(task)) for hits in found.values() for line, _, _, _, task in hits]  # as it is listed

    def check(self, idiom, path, cases):
        """``cases``: the lines of one file, each with the task it is listed with ("" where the line names none)
        or None where it is not listed."""
        found = dict(self.lines(idiom, path, [line for line, _ in cases]))
        self.assertEqual([(line, found.get(number)) for number, (line, _) in enumerate(cases, 1)], cases)

    def test_a_function_named_for_measuring_is_a_definition_and_no_call(self):
        self.check("function-name", "a.cpp", [
            ("static void bench(int n) {", "bench"),
            ("void benchmark_function(size_t size,", "benchmark_function"),
            ("static bench_row bench_three_way(backend_t b, int64_t M) {", "bench_three_way"),
            ("    void bench(const std::string &name, F f, int iterations = 100) {", "bench"),
            ("int * benchmark(void)", "benchmark"),
            ("void bench_x(int n);", None),
            ("    bench(3);", None),
            ("    return bench_all(x);", None),
            ("#define BENCH(a) bench((a), #a)", None),
            ("static void test_perf() {", None),
            ("void workbench(int n) {", None),
            ("std::vector<int> benchmark_sizes() {", "benchmark_sizes"),
            ("    t.bench(\"name\", [&]() {", None),
            ("    return bench_hash_internal(benchfn, payload,", None),
            ("bench_hash_internal(BMK_benchFn_t benchfn,", None),
            ("void Bench(benchmark::State& state) {", None),
            ("static int run_ecdh_bench(int iters) {", None),
            ("    else bench_all(x)", None),
        ])

    def test_a_mode_of_a_program_is_a_line_of_its_usage_or_one_that_reads_its_arguments(self):
        self.check("program-mode", "a.cpp", [
            ("    printf(\"  perf     performance evaluation\\n\");", "perf"),
            ("    printf(\"  %s perf -o 'MUL_MAT.*'\\n\", argv[0]);", None),
            ("        } else if (strcmp(argv[i], \"perf\") == 0) {", "perf"),
            ("        if (strcmp(argv[i], \"--bench\") == 0) {", "--bench"),
            ("    std::cerr << \"  --benchmark-only   run the timing loops\\n\";", "--benchmark-only"),
            ("    fprintf(stderr, \"usage: %s [--bench] [-v]\\n\", argv[0]);", "--bench"),
            ("    if (arg == \"-perf\") {", "-perf"),
            ("    if (\"bench\" == mode) {", "bench"),
            ("    {\"benchmark\", no_argument, NULL, 'b'},", "benchmark"),
            ("    std::string name = \"perf\";", None),
            ("    log(\"the performance was measured\");", None),
            ("    j[\"perf\"] = 1;", None),
            ("    printf(\"  performance   a word that only starts so\\n\");", None),
            ("    if (key == \"perform\") {", None),
            ("    if (strncmp(argv[i], \"--benchmark_cooldown=\", 21) == 0) {", "--benchmark_cooldown"),
            ("    if (leveldb::Slice(argv[i]).starts_with(\"--benchmarks=\")) {", "--benchmarks"),
            ("        | Opt( config.benchmarkSamples, \"samples\" )[\"--benchmark-samples\"]", "--benchmark-samples"),
            ("    CHECK(bench.title() == \"benchmark\");", None),
            ("        } else if (result.test_mode == \"perf\") {", "perf"),
            ("    if (get_mode() == \"bench\") {", None),
            ("    if (strcasecmp(arg, \"bench\") == 0) {", "bench"),
            ("    if (_stricmp(argv[1], \"--perf\") == 0) {", "--perf"),
            ("    if (strstr(line, \"perf\")) {", None),
            # A short option of a usage text whose words say benchmark: lz4, xxhsum, zstd.
            ("    DISPLAYOUT( \" -b#    : benchmark file(s), using # compression level (default : 1) \\n\");", "-b#"),
            ("    XSUM_log( \"  -b#                  Bench only algorithm variant # \\n\");", "-b#"),
            ("    XSUM_log( \"  -b                   Run benchmark \\n\");", "-b"),
            ("    DISPLAYOUT(\"  -b#                           Perform benchmarking with compression level #. "
             "[Default: %d]\\n\", ZSTDCLI_CLEVEL_DEFAULT);", "-b#"),
            ("    DISPLAY (\"-z          : benchmark compression (default) \\n\");", "-z"),
            ("    printf(\" -B\\tBENCHMARK the files\\n\");", "-B"),
            ("    XSUM_log( \"  -i#                  Number of times to run the benchmark (default: %i) \\n\", NBLOOPS_DEFAULT);", None),
            ("    DISPLAYOUT(\"  -S                            Output one benchmark result per input file. "
             "[Default: Consolidated result]\\n\");", None),
            ("    DISPLAY (\"-i#         : nb benchmark rounds (default: %u) \\n\", BENCH_TIME_DEFAULT_S);", None),
            ("    DISPLAYOUT( \" -v     : verbose mode\\n\");", None),
            ("    printf(\"-b benchmark.txt\");", None),
            ("    printf(\" -bench  : not a short option\\n\");", None),
            ("    case 'b': mode = om_bench; multiple_inputs=1;", None),
        ])

    def test_the_calls_of_the_javascript_runners(self):
        self.check("js-bench", "a.ts", [
            ("bench('plain', () => {});", "plain"),
            ("  await bench(\"awaited\", fn);", "awaited"),
            ("  bench.only(`template`, fn);", "template"),
            ("  bench.skipIf(isCI)('conditional', fn);", "conditional"),
            ("  suite.bench('a method', fn);", "a method"),
            ("const bench = createBench();", None),
            ("  bench.add('a case', fn);", None),
            ("  bench(name, fn);", None),
            ("// bench('commented', fn);", None),
            ("  bench.todo('later');", "later"),
            ("  bench(router.name, async () => {", ""),
            ("    bench(name, async () => {", ""),
            ("  bench(arr) {", None),
            ("  bench(run);", None),
        ])
        self.check("deno-bench", "a.ts", [
            ("Deno.bench('single', () => {});", "single"),
            ("Deno.bench(async function named() {});", "named"),
            ("Deno.bench({", ""),
            ("  Deno.bench(`in a group`, { group: 'g' }, () => {});", "in a group"),
            ("Deno.bench({", "linear"),
            ("  group: \"routes\",", None),
            ("  name: \"linear\",", None),
            ("  fn() {},", None),
            ("});", None),
            ("Deno.bench({ name: 'on the line', fn() {} });", "on the line"),
            ("Deno.bench({", ""),
            ("  fn() {},", None),
            ("});", None),
            ("const options = {", None),
            ("  name: \"not the bench's\",", None),
        ])
        self.check("js-bench-suite", "a.js", [
            ("const suite = new Benchmark.Suite;", ""),
            ("var suite = Benchmark.Suite('named');", ""),
            ("const b = new Benchmark('one alone', fn);", "one alone"),
            ("const bench = new Bench({ time: 100 });", ""),
            ("suite.add('String#indexOf', function() {", "String#indexOf"),
            ("  .add(`template`, () => {})", "template"),
            ("set.add('no function follows');", None),
            ("import { Suite } from 'benchmark'; new Suite()", ""),
            ("   * var bench = new Benchmark('foo', fn);", None),
            ("    bench.remove('foo').add('bar', () => {", "bar"),
            ("// const suite = new Benchmark.Suite;", None),
        ])

    def test_the_macros_of_google_benchmark_and_of_catch2(self):
        self.check("google-benchmark", "a.cc", [
            ("BENCHMARK(BM_memcpy)->Arg(8)->Arg(64);", "BM_memcpy"),
            ("  BENCHMARK_TEMPLATE2(BM_Seq, std::vector, int);", "BM_Seq"),
            ("BENCHMARK_DEFINE_F(Fix, Bar)(benchmark::State& state) {", "Fix, Bar"),
            ("BENCHMARK_TEMPLATE_F(Fix, Baz, int)(benchmark::State& st) {", "Fix, Baz"),
            ("BENCHMARK_REGISTER_F(Fix, Bar)->Threads(2);", "Fix, Bar"),
            ("BENCHMARK_MAIN();", None),
            ("BENCHMARK(\"quoted\") {", None),
            ("BENCHMARK_ADVANCED(\"q\")(m) {", None),
            ("BENCHMARK(ns::BM_qualified);", "ns::BM_qualified"),
            ("x = BENCHMARK(BM_inside);", None),
            ("static void BM_x(benchmark::State& state) {", None),
            ("BENCHMARK_REGISTER_F(MapFixture, Lookup)->Range(1 << 3, 1 << 12);", "MapFixture, Lookup"),
            ("BENCHMARK_RANGE(BM_CalculatePiRange, 1, 1024 * 1024);", "BM_CalculatePiRange"),
            ("BENCHMARK_TEMPLATE2_CAPTURE(BM_template2_capture, void, char*, foo, 42U);", "BM_template2_capture"),
            ("BENCHMARK_CAPTURE((BM_template2_capture<void, char*>), foo, 42U);", "BM_template2_capture"),
            ("BENCHMARK_NAMED(BM_function, a_name);", "BM_function"),
            ("BENCHMARK_TEMPLATE_METHOD_F(MyFixture, Bar)(benchmark::State& st) {", "MyFixture, Bar"),
            ("BENCHMARK_DEFINE_F(adler32, name)(benchmark::State& state) { \\", None),
            ("    BENCHMARK_REGISTER_F(adler32, name)->Arg(1)->Arg(8); \\", None),
            ("    benchmark::RegisterBenchmark(name.c_str(), [](benchmark::State& st) {});", ""),
            ("  auto* b = benchmark::RegisterBenchmark(", ""),
            ("Benchmark* RegisterBenchmark(const std::string& name, internal::Function* fn);", None),
            ("BENCHMARK_ADLER32(c, adler32_c, 1);", None),
        ])
        self.check("catch2-benchmark", "a.cpp", [
            ("BENCHMARK(\"with \\\"quotes\\\" inside\") {", "with \\\"quotes\\\" inside"),
            ("BENCHMARK(BM_x);", None),
            ("BENCHMARK_ADVANCED(\"adv\")(Catch::Benchmark::Chronometer m) {", "adv"),
        ])

    def test_the_names_of_rust_go_java_and_csharp_benchmarks(self):
        self.check("rust-bench", "a.rs", [
            ("    #[bench]", "in_a_module"),
            ("    fn in_a_module(b: &mut Bencher) {", None),
            ("#[bench] fn inline(b: &mut Bencher) {}", "inline"),
            ("// #[bench]", None),
            ("#[bench]", "ignored"),
            ("#[ignore]", None),
            ("pub fn ignored(b: &mut Bencher) {}", None),
            ("#[bench]", "try"),
            ("fn r#try(b: &mut Bencher) {}", None),
            ("#[bench]", ""),
            ("#[bench]", "the_second_has_the_name"),
            ("fn the_second_has_the_name(b: &mut Bencher) {}", None),
            ("#[bench]", ""),
            ("}", None),
            ("fn after_a_brace() {}", None),
        ])
        self.check("criterion", "a.rs", [
            ("    c.bench_function(\"fib 20\", |b| b.iter(|| fib(20)));", "fib 20"),
            ("    group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &s| {", ""),
            ("    group.bench_function(BenchmarkId::new(\"iter\", n), |b| {});", "iter"),
            ("    let mut group = c.benchmark_group(\"throughput\");", "throughput"),
            ("            $c.bench_function(stringify!($name), |b| {", ""),
            ("    let mut group = c.benchmark_group(group_name);", ""),
        ])
        self.check("go-benchmark", "a_test.go", [
            ("func BenchmarkUUID_New(b *testing.B) {", "BenchmarkUUID_New"),
            ("func BenchmarkOne(bb *testing.B) {", "BenchmarkOne"),
            ("func (s *Suite) BenchmarkMethod(b *testing.B) {", None),
            ("func Benchmark(b *testing.B, n int) {", None),
            ("\tfunc BenchmarkInner(b *testing.B) {", None),
        ])
        self.check("jmh", "A.java", [
            ("  @Benchmark", "manyTypes"),
            ("  @Fork(1)", None),
            ("  public List<String> manyTypes(Blackhole bh) throws Exception {", None),
            ("  @BenchmarkMode(Mode.Throughput)", None),
            ("// @Benchmark", None),
            ("  @Benchmark", "nearer"),
            ("  @OutputTimeUnit(NS)", None),
            ("  @Warmup(iterations = 1)", None),
            ("  double nearer() {", None),
            ("     * @Benchmark invocations counted as single op);", None),
            ("    @Benchmark", "a name with spaces"),
            ("    fun `a name with spaces`(): Int {", None),
            ("    @Benchmark", ""),
            ("    // the method is written by a generator", None),
            ("    return compute(x);", None),
            ("    @Benchmark", ""),
            ("    {", None),
            ("    void afterABrace() {", None),
        ])
        self.check("benchmarkdotnet", "A.cs", [
            ("[Benchmark]", "Fetch"),
            ("public async Task<int> Fetch() {", None),
            ("[Benchmark(Description = \"d\")]", "Described"),
            ("public int Described() => 1;", None),
            ("[Benchmark, Arguments(1)]", "Both"),
            ("public void Both(int n) {}", None),
            ("[BenchmarkCategory(\"x\")]", None),
            ("[Benchmarks]", None),
            ("[Benchmark, BenchmarkCategory(\"CatA\")] public void A2() { }", "A2"),
            ("[Benchmark][ArgumentsSource(nameof(Rows))] public int Run(Box a, Box b) => a.Value;", "Run"),
            ("[Benchmark]", "RefReadonlyReturnStructCase17"),
            ("public ref readonly (int, int) RefReadonlyReturnStructCase17() => ref _holder;", None),
            ("[Benchmark]", "FiveLinesBelow"),
            ("[Arguments(1)]", None),
            ("[Arguments(2)]", None),
            ("[Arguments(3)]", None),
            ("[Arguments(4)]", None),
            ("public void FiveLinesBelow(int n) {}", None),
            ("[Benchmark(Description = \"new byte[10kB]\")]", "Allocate"),
            ("public byte[] Allocate() => new byte[10000];", None),
            ("[BenchmarkCategory(\"Fast\"), Benchmark(Baseline = true)]", "Fast"),
            ("public void Fast() {}", None),
            ("[Arguments(1), Benchmark]", "WithArguments"),
            ("public void WithArguments(int n) {}", None),
            ("[Benchmark]", ""),
            ("{{emptyArgumentsAttributeUsage}}", None),
            ("public void {{benchmarkMethodName}}()", None),
            ("{", None),
            ("}", None),
            ("await RunAsync();", None),
            ("[Benchmark]", ""),
            ("// its method is written by a generator", None),
            ("await RunAsync();", None),
        ])
        self.check("benchmarkdotnet-run", "P.cs", [
            ("BenchmarkRunner.Run<My.Type>();", "My.Type"),
            ("BenchmarkRunner.Run(typeof(Program).Assembly);", ""),
            ("BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);", ""),
            ("/// Tests for BenchmarkRunner.Run(Type) method", None),
            ("var summary = await BenchmarkRunner.RunAsync<SimpleBenchmark>(config);", "SimpleBenchmark"),
            ("var switcher = new BenchmarkSwitcher(types);", ""),
        ])

    def test_what_the_build_files_name(self):
        self.check("cmake-target", "CMakeLists.txt", [
            ("add_executable(bench_json bench/json.cpp)", "bench_json"),
            ("  ADD_EXECUTABLE( perftest main.c )", "perftest"),
            ("add_custom_target(benchmark COMMAND bench_json)", "benchmark"),
            ("add_executable(app main.cpp)", None),
            ("add_library(bench_support support.cpp)", None),
            ("# add_executable(bench_old old.cpp)", None),
            ("add_executable(${NAME} src/perform.cpp)", None),
            ("add_executable(${NAME} bench.cpp # perf", ""),
            ("add_executable(app main.cpp) # the bench", None),
            ("add_executable(\"${bench_target_name}\" \"\")", ""),
            ("add_executable(\"bench_quoted\" main.c)", "bench_quoted"),
            ("add_executable(   bench_spaced main.c)", "bench_spaced"),
            ("add_custom_target(  check COMMAND run_bench)", ""),
        ])
        self.check("cmake-test", "CMakeLists.txt", [
            ("add_test(NAME perf-smoke COMMAND app)", "perf-smoke"),
            ("add_test(bench_all app --all)", "bench_all"),
            ("add_test(NAME unit COMMAND app --benchmark)", ""),
            ("add_test(NAME unit COMMAND app)", None),
            ("add_test_helper(bench)", None),
            ("add_test(NAME \"Benchmarking::SkipBenchmarkMacros\" COMMAND x)", "Benchmarking::SkipBenchmarkMacros"),
            ("  add_test(", None),
            ("add_test(  NAME unit COMMAND app --benchmark)", ""),
        ])
        self.check("cmake-target-name", "CMakeLists.txt", [
            ("set(TARGET llama-bench)", "llama-bench"),
            ("set(BENCH_TARGET \"gbench\")", "gbench"),
            ("set(TARGET app)", None),
            ("set(SOURCES bench.cpp)", None),
            ("set(TARGET_NAME perf_tool CACHE STRING \"\")", "perf_tool"),
            ("set(MY_TARGET_NAME \"perf-tool\")", "perf-tool"),
            ("set(OUTPUT bench)", None),
        ])
        self.check("cmake-test-command", "x.cmake", [
            ("llama_build_and_test(test-quantize-perf.cpp LABEL \"main\")", ""),
            ("add_benchmark(parse)", ""),
            ("gtest_discover_tests(perf_tests)", ""),
            ("enable_testing()", None),
            ("add_test(NAME bench COMMAND x)", None),
            ("function(add_benchmark name)", None),
            ("endfunction(add_benchmark)", None),
            ("macro(perf_test name)", None),
            ("target_link_libraries(bench PRIVATE benchmark::benchmark)", None),
            ("llama_test(unit) # no bench", None),
            ("set_tests_properties(bench_all PROPERTIES TIMEOUT 600)", None),
            ("leveldb_benchmark(\"benchmarks/db_bench.cc\")", ""),
        ])
        self.check("cmake-option", "CMakeLists.txt", [
            ("option(BUILD_BENCHMARKS \"build them\" ON)", ""),
            ("OPTION(ENABLE_PERF_TESTS \"\" OFF)", ""),
            ("option(USE_METRICS \"kernel perf metrics\" OFF)", None),
            ("option(PERFORM_CHECKS \"\" ON)", None),
            ("cmake_dependent_option(WITH_BENCHMARKS \"Build test/benchmarks\" OFF \"BUILD_TESTING\" OFF)", ""),
        ])
        self.check("package-script", "package.json", [
            ("  \"bench\": \"not yet among the scripts\",", None),
            ("  \"scripts\": {", None),
            ("    \"bench\": \"vitest bench\",", "bench"),
            ("    \"lint\": \"vp lint src runtime-tests build perf-measures benchmarks adapters\",", None),
            ("    \"lint:fix\": \"vp lint --fix src benchmarks\",", None),
            ("    \"format\": \"prettier --check benchmarks\",", None),
            ("    \"doc\": \"docdown benchmark.js doc/README.md\",", None),
            ("    \"test\": \"vitest run && vitest bench --run\",", "test"),
            ("    \"bench:lint\": \"eslint benchmarks\"", "bench:lint"),
            ("  },", None),
            ("  \"benchmark\": \"after the scripts\"", None),
        ])
        self.check("cargo-bench-target", "Cargo.toml", [
            ("[[bench]]", "one"),
            ("name = \"one\"", None),
            ("[[bench]]", "two"),
            ("path = \"benches/two.rs\"", None),
            ("harness = false", None),
            ("name = \"two\"", None),
            ("[[test]]", None),
            ("name = \"bench\"", None),
            ("[[bench]]", ""),
            ("path = \"benches/three.rs\"", None),
            ("[[test]]", None),
            ("name = \"not_the_bench\"", None),
        ])
        self.check("cargo-bench-dependency", "Cargo.toml", [
            ("criterion = { version = \"0.5\", features = [\"html_reports\"] }", ""),
            ("[dev-dependencies.divan]", ""),
            ("serde = \"1\"", None),
            ("criterion-plot = \"0.5\"", None),
            ("iai = \"0.1\"", ""),
            ("iai-callgrind = \"0.14\"", ""),
            ("bencher = \"0.1.5\"", ""),
            ("divan = \"0.1\"", ""),
            ("[dev-dependencies.iai-callgrind]", ""),
            ("[dependencies.bencher]", ""),
            ("iai_callgrind_runner = \"1\"", None),
        ])
        self.check("gradle-build", "build.gradle", [
            ("apply plugin: 'me.champeau.jmh'", ""),
            ("jmhImplementation 'x:y:1'", ""),
            ("// jmh is not used", None),
            ("task perfTest(type: Test) {", ""),
            ("    * a benchmark in a comment", None),
            ("sourceSets { jmh { } }", ""),
            ("val jmhVersion = \"1.37\"", ""),
            ("    advanced(\"jmhIgnoreLock\", true)", ""),
        ])

    def test_a_line_of_a_shell_script_that_starts_a_program_or_a_task_named_for_measuring(self):
        self.check("shell-script", "run.sh", [
            # The first word of a command, with the directories in front of it.
            ("./bin/llama-bench \\", ""),
            ("llama-bench -m model.gguf", ""),
            ("perf stat ./app", ""),
            ("\"$BUILD_DIR\"/bin/bench_x --all", ""),
            ("${dir}/bin/perf-test | tee log", ""),
            ("./scripts/compare-llama-bench.py --check", ""),
            ("./run_bench.sh", ""),
            ("\"./bench\" --all", ""),
            ("~/bin/bench --all", ""),
            ("./node_modules/@org/tool/bench.js", ""),
            # A program may be a script by its suffix; a file of source or of text is no program.
            ("./bench.bash", ""),
            ("./bench.py", ""),
            ("./bench.pl", ""),
            ("./bench.rb", ""),
            ("./bench.js", ""),
            ("./bench.mjs", ""),
            ("./bench.cjs", ""),
            ("./bench.ts", ""),
            ("./bench.cts", ""),
            ("./bench.exe", ""),
            ("./bench.md", None),
            ("./bench.c \\", None),
            # Behind what stands before a command: assignments, a variable that holds a wrapper, env, exec, time and the like.
            ("exec ./llama-bench \"$@\"", ""),
            ("env LC_ALL=C ./bench", ""),
            ("time ./bench", ""),
            ("sudo -E ./bench", ""),
            ("nice -n 10 ./perftest", ""),
            ("timeout 600 env GGML_HEXAGON_NDEV=$ndev ./bin/llama-bench \\", ""),
            ("taskset -c 0-3 ./bench", ""),
            ("/usr/bin/time -v ./build/bench", ""),
            ("HONO_JSON=1 HONO_LABEL=\"$1\" $RUNTIME ./bench.mts >>\"$RESULTS\" 2>/dev/null", ""),
            ("CFLAGS='-O2 -g' ./bench", ""),
            ("$EXEC ./bench_ecmult", ""),
            ("\"${WRAPPER}\" ./bench_internal", ""),
            ("npx vitest bench", ""),
            ("python -m pyperf timeit -s 'x=1' 'x+1'", ""),
            # Where one command ends and the next starts.
            ("make check && ./bench", ""),
            ("./configure || ./perf-fallback", ""),
            ("cd build; ./bench", ""),
            ("./slow & ./bench", ""),
            ("cat input | ./bench-filter", ""),
            ("out=$(./bench)", ""),
            ("out=`./bin/bench --json`", ""),
            ("if [ -x ./bench ]; then ./bench; fi", ""),
            ("for b in cpu gpu; do run_bench_case \"$b\"; done", ""),
            ("echo \"it's done\"; ./bench", ""),
            ("echo $# args; ./bench", ""),
            ("FOO=\"a;b\" ./bench", ""),
            # Where a command's word ends.
            ("./bench>out.txt", ""),
            ("./bench<input", ""),
            ("./bench|tee log", ""),
            ("./bench& wait", ""),
            ("x=`./bench`", ""),
            # An interpreter and the script it runs, by the script's path.
            ("python scripts/bench.py", ""),
            ("python3 -u tools/perf/run.py --quick", ""),
            ("bash run_bench.sh", ""),
            ("sh ./ci/perf.sh", ""),
            ("node bench/run.js", ""),
            ("deno run -A bench.ts", ""),
            ("java -jar target/benchmarks.jar", ""),
            ("sh -c \"./ci/bench.sh\"", ""),
            ("sh -c 'perf stat ./app'", ""),
            ("python $ROOT/tools/bench.py", ""),
            ("python ${ROOT}/tools/bench.py", ""),
            ("bash ~/bench/run.sh", ""),
            ("python -m benchmarks.run", ""),
            ("/usr/bin/env python3 scripts/bench.py", ""),
            # A tool's own command for benchmarks, or its target or script that is named for measuring.
            ("cargo bench", ""),
            ("cargo +nightly bench --features simd", ""),
            ("go test -run=XXX -bench=. ./...", ""),
            ("go test -bench . -benchmem", ""),
            ("go test --bench=. ./...", ""),
            ("npm run bench", ""),
            ("npm run-script bench", ""),
            ("npm run --silent test:perf", ""),
            ("pnpm bench:all", ""),
            ("yarn benchmark", ""),
            ("bun run bench", ""),
            ("bun bench.ts", ""),
            ("make tests/perf", ""),
            ("deno bench", ""),
            ("deno task bench", ""),
            ("vitest bench --run", ""),
            ("make bench", ""),
            ("make -j8 V=1 perf-test", ""),
            ("gmake bench", ""),
            ("ninja -C build bench_foo", ""),
            ("./gradlew jmh", ""),
            ("gradle :core:jmh", ""),
            ("cmake --build build -t llama-bench", ""),
            ("cmake --build ${dir} --target all bench -j 8", ""),
            ("cmake --build build --target a b c d bench", ""),
            ("pytest --benchmark-only", ""),
            ("python -m pytest -q --benchmark-json=out.json tests", ""),
            ("py.test --benchmark-autosave", ""),
            ("asv run --quick", ""),
            ("asv continuous main HEAD", ""),
            ("asv dev", ""),
            ("asv profile time_sort", ""),
            ("hyperfine --warmup 3 './a' './b'", ""),
            # A comment starts nothing, at the start of a line and behind a command.
            ("# bench it", None),
            ("  # ./bench", None),
            ("make all  # then: ./bench", None),
            ("x=1 # run it; ./bench", None),
            ("# first this; ./bench", None),
            # A word that is no command's first: what is printed, assigned, tested, copied or listed.
            ("echo \"./build/bin/llama-bench -m model\"", None),
            ("echo perform", None),
            ("./perform --all", None),
            ("RESULTS=\"bench-models-results.txt\"", None),
            ("tool=${3:-llama-bench}", None),
            ("cmake --build ${dir} -t $target -j $(nproc) > /dev/null", None),
            ("${dir}/bin/$target $run_args | sqlite3 \"$db_file\"", None),
            ("if [ -z ${GG_BUILD_LOW_PERF} ]; then", None),
            ("    tests/test-quantize-perf.cpp \\", None),
            ("cp -rpv ../ggml/tests/test-quantize-perf.cpp ./tests/test-quantize-perf.cpp", None),
            ("dirs=(./ ./cli ./tests ./tests/bench ./tests/collisions)", None),
            ("file bench* || true", None),
            ("if [ \"$BENCH\" = \"yes\" ]", None),
            ("} >> bench.log 2>&1", None),
            ("$CC bench.c -o bench", None),
            ("source ./bench_env.sh", None),
            ("mkdir -p build-bench", None),
            ("@./bench --all", None),
            ("curl -L https://example.org/bench.tar.gz | tar xz", None),
            # A label of a case, an option on a line of its own, a function that is defined.
            ("bench)", None),
            ("  -b|--bench)", None),
            ("  bench|perf)", None),
            ("    --bench \\", None),
            ("run_bench_case() {", None),
            ("function run_bench {", None),
            # A tool that is asked for something else, or to leave the benchmarks out.
            ("PERF=1 make", None),
            ("make check", None),
            ("make BENCH=1 test", None),
            ("make --enable-bench all", None),
            ("  -DLIBCXX_INCLUDE_BENCHMARKS=OFF \\", None),
            ("  -DSECP256K1_BUILD_BENCHMARK=ON \\", None),
            ("cmake -DBUILD_BENCH=0 ..", None),
            ("cmake --build build-bench", None),
            ("cmake --build build --target a b c d e bench", None),
            ("cd bench && make", None),
            ("npm install benchmark", None),
            ("yarn add --dev benchmark", None),
            ("python -m pip install pytest-benchmark", None),
            ("python setup.py build", None),
            ("python -c 'import bench'", None),
            ("pytest --benchmark-skip", None),
            ("pytest --benchmark-disable -q", None),
            ("pytest tests -q", None),
            ("go test ./...", None),
            ("go get golang.org/x/perf/cmd/benchstat", None),
            ("cargo build --benches", None),
            ("dotnet test BenchmarkDotNet.Tests/BenchmarkDotNet.Tests.csproj", None),
            ("asv machine --yes", None),
            ("vitest run", None),
        ])
        # What the reason says is started: the program by its name, the script with its interpreter, the tool with
        # what it is asked for.
        (idiom,) = [item for item in discovery._idioms("run.sh") if item.name == "shell-script"]
        for line, word in (("timeout 600 env N=1 ./bin/Llama-Bench \\", "llama-bench"),
                           ("python3 -u tools/perf/run.py --quick", "python3 -u tools/perf/run.py"),
                           ("make -j8 V=1 perf-test", "make -j8 v=1 perf-test"), ("out=$(./bench)", "bench")):
            with self.subTest(line=line):
                found, _, _, _ = discovery._idiomatic((idiom,), line.encode(), [line])
                self.assertEqual([reason for _, reason, *_ in found["automation"]], ["a shell script starts " + word])

    def test_what_the_other_idioms_take(self):
        self.check("nanobench", "a.cpp", [
            ("    bench.run(\"rng() \" + std::to_string(i), [&] {", "rng()"),
            ("    bench.run(label, [&] {", ""),
            ("    ankerl::nanobench::Bench().run(", "on the next line"),
            ("        \"on the next line\", [&] {", None),
            ("    bench.run(", ""),
            ("        label,", None),
            ("        \"not a name\", [&] {", None),
            ("    runner.run(config);", None),
            ("#include <nanobench.h>", None),
        ])
        self.check("nanobench-include", "a.cpp", [
            ("#include <nanobench.h>", ""),
            ("#  include \"thirdparty/nanobench.h\"", ""),
            ("// nanobench is fast", None),
        ])
        self.check("benchmark-macro", "a.cc", [
            ("BENCHMARK_ADLER32(c, adler32_c, 1);", ""),
            ("BENCHMARK_MAIN();", None),
            ("    BENCHMARK_INDENTED(a, b);", None),
            ("BENCHMARK_BODY(a, b) {", None),
            ("BENCHMARK_ONE(a);", ""),
            ("BENCHMARK_COMPARE256(avx2, compare256_avx2, test_cpu_features.x86.has_avx2);", ""),
        ])
        self.check("go-sub-benchmark", "a_test.go", [
            ("\t\tb.Run(tc.name, func(b *testing.B) {", ""),
            ("\tb.Run(kind+\"/\"+strconv.Itoa(n), func(b *testing.B) {", ""),
            ("\tb.Run(\"named\", func(b *testing.B) {", "named"),
            ("\tt.Run(tc.name, func(t *testing.T) {", None),
            ("\tb.Run(fmt.Sprintf(\"%s/bytes=%d/%s\", constructor.name, size, mode), func(b *testing.B) {", ""),
            ("\tb.Run(  name, func(b *testing.B) {", ""),
            ("\tb.Run(\"prefix/\"+name, func(b *testing.B) {", ""),
            ("\tb.Run(map[Mode]string{NoContext: \"nocontext\", Context: \"context\"}[mode]+\"/\"+name, func(b *testing.B) {", ""),
            # A name that is no literal is at most eight pieces between commas, each of at most 200 characters.
            ("\tb.Run(name(a, b, c, d, e, f, g, h), func(b *testing.B) {", ""),
            ("\tb.Run(name(a, b, c, d, e, f, g, h, i), func(b *testing.B) {", None),
            ("\tb.Run(" + "x" * 200 + ", func(b *testing.B) {", ""),
            ("\tb.Run(" + "x" * 201 + ", func(b *testing.B) {", None),
        ])
        self.check("divan", "a.rs", [
            ("#[divan::bench]", "try"),
            ("fn r#try() {}", None),
            ("#[divan::bench(", "clear"),
            ("    types = [Vec<i32>, VecDeque<i32>],", None),
            ("    args = [0, 8, 64],", None),
            (")]", None),
            ("fn clear<T: Default>(bencher: Bencher, len: usize) {", None),
            ("#[divan::bench_group]", None),
            ("mod not_a_bench {", None),
        ])
        self.check("divan-group", "a.rs", [
            ("#[divan::bench_group(sample_count = 10)]", "outer_group"),
            ("mod outer_group {", None),
            ("    #[divan::bench]", None),
            ("    fn inner() {}", None),
        ])
        self.check("iai-callgrind", "a.rs", [
            ("#[library_benchmark]", "bench_push"),
            ("#[bench::short(10)]", None),
            ("fn bench_push(n: usize) {", None),
            ("library_benchmark_group!(name = g; benchmarks = bench_push);", None),
        ])
        self.check("maven-build", "pom.xml", [
            ("    <artifactId>  jmh-generator-annprocess  </artifactId>", ""),
            ("  <id>benchmarks</id>", ""),
            ("  <id>xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx-benchmarks</id>", ""),
            # An artifact only where it names jmh: a dependency whose name holds perf is no benchmark.
            ("    <artifactId>jmh-core</artifactId>", ""),
            ("    <artifactId>perfmark-api</artifactId>", None),
            ("    <artifactId>my-benchmarks</artifactId>", None),
            ("    <module>perf-tests</module>", ""),
            ("        <goal>benchmark</goal>", ""),
            ("        <finalName>benchmarks</finalName>", ""),
            ("    <finalName>JMH</finalName>", ""),
            ("  <description>the benchmarks</description>", None),
            ("    <groupId>org.openjdk.jmh</groupId>", None),
        ])
        self.check("criterion-group", "a.rs", [
            ("criterion_group!(benches, fibonacci);", ""),
            ("criterion::criterion_group!(benches, fibonacci);", ""),
            ("    criterion::criterion_main!(benches);", ""),
            ("// criterion_main!(benches);", None),
            ("use criterion::{criterion_group, criterion_main};", None),
            ("my_criterion_group!(benches);", None),
        ])
        self.check("divan-main", "a.rs", [
            ("    divan::main();", ""),
            ("fn main() { divan::main(); }", ""),
            ("// call divan::main() from your main", None),
            ("    /// divan::main() runs them", None),
            ("    mydivan::main();", None),
        ])
        self.check("qt-benchmark", "a.cpp", [
            ("    QBENCHMARK {", ""),
            ("    QBENCHMARK_ONCE {", ""),
            ("    QBENCHMARK_ONCE_MORE {", None),
            ("// QBENCHMARK {", None),
        ])

    def test_the_words_for_measuring_that_a_pattern_of_the_table_stands_on(self):
        self.assertEqual(discovery._MEASURES, "(?:bench|perf(?!orm(?!an)|ect|orat|orce))")
        using = [entry["name"] for entry in TABLE["idioms"] if "{measures}" in entry["pattern"]]
        self.assertEqual(using, ["shell-script", "cmake-target", "cmake-test", "cmake-target-name", "cmake-subdirectory", "cmake-option",
                                 "cmake-test-command", "package-script", "gradle-build", "maven-build"])
        for name in using:  # each says in its reason which word it found
            self.assertIn("{word}", next(entry["reason"] for entry in TABLE["idioms"] if entry["name"] == name))
        self.assertIsNotNone(re.search(discovery._MEASURES, "performance"))


class HostileLineTests(Fixture):
    """The lines are written by the project that is read: none may make a pattern take long, and none may make
    a candidate large."""

    # Seconds for one search of a line of MAX_LINE characters. A pattern that reads a line once takes a fraction
    # of a millisecond; one that looks at the same characters again from every place takes tens of them, or minutes.
    BOUND = 0.005

    @staticmethod
    def lines():
        n = discovery.MAX_LINE
        half = n // 2 - 10
        return {
            # White space in front of a run that takes white space too: a target, a test, a run of Go.
            "a target behind white space": "add_executable(" + " " * half + "x" * half,
            "a target of words behind white space": "add_custom_target(" + " " * half + "x " * (half // 2),
            "a test behind white space": "add_test(" + " " * half + "x" * half,
            "a named test behind white space": "add_test(NAME" + " " * half + "x" * half,
            "a command for tests behind white space": "x_test(" + " " * half + "x" * half,
            "a target's variable behind white space": "set(" + " " * half + "TARGET" * (half // 6),
            "a directory behind white space": "add_subdirectory(" + " " * half + "x" * half,
            "an element of Maven behind white space": "<id>" + " " * half + "x" * half,
            "an element of Maven of words for measuring": "<id>" + ("bench" + " " * 200) * 19,
            "an artifact of Maven that names jmh again and again": "<artifactId>" + " " * 1000 + "jmh" * 990,
            "white space and one letter": " " * half + "x" * half,
            "white space and a quote": " " * half + "\"" + "x" * half,
            "a run of Go behind white space": ".Run(" + " " * half + "\"x\"," + " " * (half - 10),
            "a benchmark of criterion behind white space": ".bench_function(" + " " * half + "BenchmarkId::x(" + " " * (half - 20),
            "white space and await": " " * half + "await" + " " * (half - 10),
            "Deno's call behind white space": "Deno.bench(" + " " * half + "async" + " " * (half - 10),
            "what runs the benchmarks behind white space": "BenchmarkRunner.Run" + " " * half + "<" + " " * (half - 20),
            "white space and words": " " * half + "a " * (half // 2),
            "white space and types": " " * half + "a<b> " * (half // 5),
            "white space and a name": " " * half + "name" + " " * (half - 10),
            "a mode behind a tab": "\"perf\\t" + " " * (n - 9) + "!",
            # A short option of a usage text.
            "a short option and white space": "\" -b" + " " * (n - 8) + "x",
            "a short option, a colon and white space": "\"-b:" + " " * (n - 8) + "x",
            "a short option, a verb and white space": "\"-b  run" + " " * (n - 12) + "x",
            "short options, again and again": "\" -b  " * (n // 6),
            # The main of divan behind words.
            "words and the path of divan": "a " * 1000 + "divan::" * 280,
            # A line of a shell script: where commands end, what stands before one, a path, a tool's arguments.
            "ends of commands": ";" * n,
            "pipes and letters": "|a" * (n // 2),
            "pipes, letters and a program at the end": "|a" * (n // 2 - 4) + "bench!",
            "pipes and a tool": "|asv" * (n // 4),
            "command substitutions": "$(" * (n // 2),
            "assignments": "a=b " * (n // 4),
            "assignments of words for measuring": ";bench= " * (n // 8),
            "assignments in quotes": ";a=\"" * (n // 4),
            "an open quote and assignments": "a=\"" + ";a=" * (n // 3 - 2),
            "quotes between ends of commands": ";\"" * (n // 2),
            "quoted ends of commands": "\"a;" * (n // 3),
            "an open apostrophe": ";'" + ";a " * (n // 3 - 2),
            "variables": "$x " * (n // 3),
            "braces of variables": "${" * (n // 2),
            "words that stand before a command": "env " * (n // 4),
            "options of a word that stands before a command": "env" + " -a" * (n // 3 - 2),
            "then, again and again": "then " * (n // 5),
            "directories": "a/" * (n // 2),
            "directories named for measuring": "bench/" * (n // 6 - 1) + "bench!",
            "a path to a word that stands before a command": "/a" * (n // 2 - 4) + "/env",
            "quotes and slashes": "\"/" * (n // 2),
            "a program's long name and a suffix that is none": "bench" * (n // 5 - 1) + ".x",
            "number signs and an end of a command": "x#" * (n // 2 - 2) + ";",
            "arguments of make": "make" + " a" * (n // 2 - 4),
            "a long target of make that is an assignment": "make " + "bench" * (n // 5 - 2) + "=",
            "assignments behind make": "make" + " bench=" * (n // 7 - 2),
            "make, again and again": ";make " * (n // 6),
            "make with assignments, again and again": "|make bench=" * (n // 12),
            "options of an interpreter": "python" + " -a" * (n // 3 - 3),
            "options of a package's tool": "npm" + " -a" * (n // 3 - 2),
            "arguments of go test": "go test" + " a" * (n // 2 - 6),
            "arguments of a build of cmake": "cmake --build" + " a" * 950 + " -t" + " a" * 980,
            "targets of a build of cmake, again and again": "cmake --build" + " -t a" * (n // 5 - 4),
            "runs of Go with an empty name": ".Run(," * (n // 6),
            "a run of Go and white space to the end": ".Run(" + " " * (n - 210) + "x" * 200,
            "an element of a Maven file that does not end": "<id>" + " " * 1000 + "bench" * 599,
            "an element of words that does not end": "<id>" + "bench " * 660,
            "an element of white space and text": "<id>" + " " * 2000 + "x" * 1990,
            "a brace and white space": "}" + " " * (n - 2) + "x",
            "a mode and white space": "\"perf" + " " * (n - 7) + "!",
            "the start of a comparing function, again and again": "str" * (n // 3),
            "a comparison, again and again": "strcmp(" * (n // 7),
            "quotes": "\"" * n,
            "words": "a " * (n // 2),
            "words and a name for measuring": "a " * (n // 2 - 4) + "bench(",
            "a definition and semicolons": "int bench(" + (";" + " " * 60) * 65 + "x",
            "types in brackets": "a" + "<a" * ((n - 2) // 2),
            "a word for measuring, again and again": "bench" * (n // 5),
            "another, again and again": "perf" * (n // 4),
            "the start of perform, again and again": "perfor" * (n // 6),
            "a word for tests, again and again": "test" * 500 + "(" + "x" * 1990,
            "a target's variable, again and again": "set(" + "TARGET" * 660,
            "a target of many sources": "add_executable(" + "a " * 1990,
            "a test of one long name": "add_test(" + "bench" * 790,
            "white space": " " * n,
            "one letter": "x" * n,
            "a call of bench with a long name": "bench('" + "x" * (n - 8),
            "a call of bench with a long path": "bench(" + "a." * (n // 2 - 4),
            "Deno's call, again and again": "Deno.bench(" * (n // 11),
            "a case added, again and again": ".add('" * (n // 6),
            "braces and a case added": "}" * (n - 10) + ".add(",
            "an attribute and parentheses": "[Benchmark(" + "(" * (n - 12),
            "an attribute and white space": "[Benchmark" + " " * (n - 11) + "x",
            "an attribute of many names": "[" + "a, " * (n // 3 - 1),
            "attributes, again and again": "[x] " * (n // 4),
            "an annotation and words": "@Benchmark " + "a " * (n // 2 - 6),
            "a benchmark of criterion and backslashes": ".bench_function(\"" + "\\\\" * 1990,
            "a run of Go, again and again": ".Run(\"" * (n // 6),
            "a run of Go without a comma, again and again": ".Run(a" * (n // 6),
            "a run of Go and white space": ".Run(\"x\"," + " " * 1990 + "func(" + " " * 1900,
            "a run of nanobench, again and again": ".run(\"" * (n // 6),
            "a registration, again and again": "RegisterBenchmark(\"" * (n // 19),
            "a switch of a script, again and again": "bench=o " * (n // 8),
            "a long word for measuring and a switch": "bench" * (n // 5 - 1) + "=x",
            "a name of an option, again and again": "\"bench" + "-a" * (n // 2 - 4),
            "a key of a package file": "\"lint:" + "a" * (n - 20) + " bench",
        }

    def test_no_pattern_of_the_table_takes_long_on_a_line_that_is_written_against_it(self):
        patterns = {}
        for idioms in (*discovery._BY_SUFFIX.values(), *discovery._BY_NAME.values()):
            for idiom in idioms:
                for what, pattern in (("pattern", idiom.pattern), ("below", idiom.below), ("until", idiom.until),
                                      *((f"within {index}", item) for index, item in enumerate(idiom.within or ()))):
                    if pattern is not None:
                        patterns[idiom.name, what] = pattern
        self.assertGreater(len(patterns), len(TABLE["idioms"]))
        slow = []
        for label, line in self.lines().items():
            self.assertEqual(len(line[:discovery.MAX_LINE]) > discovery.MAX_LINE - 200, True, label)
            for place, pattern in patterns.items():
                least = float("inf")
                for _ in range(5):  # the least of some searches, so that a busy machine is no slow pattern
                    started = time.perf_counter()
                    pattern.search(line[:discovery.MAX_LINE])
                    least = min(least, time.perf_counter() - started)
                    if least <= self.BOUND or least > 1:
                        break
                if least > self.BOUND:
                    slow.append((*place, label, round(least, 3)))
        self.assertEqual(slow, [])

    def test_a_candidate_is_no_larger_than_the_text_of_a_line_whatever_the_project_writes(self):
        long = "x" * 3000
        self.write({"pom.xml": f"<project>\n  <module>{long}-benchmarks</module>\n</project>\n",
                    "benchmarks/bench_long.py": f"def bench_{long}():\n    pass\n\n"
                                                f"class {long}:\n    def bench_inside(self):\n        pass\n",
                    "src/long_test.go": f"func Benchmark{long}(b *testing.B) {{\n",
                    "Cargo.toml": f"[[bench]]\nname = \"{long}\"\n"})
        self.commit()
        result = self.found()
        sizes = {key: max(len(str(item.get(key, ""))) for item in result["candidates"]) for key in ("reason", "text", "idiom", "task")}
        self.assertEqual(sizes, {"reason": len("the Maven build names ") + discovery.MAX_WORD, "text": discovery.MAX_TEXT,
                                 "idiom": len("cargo-bench-target"), "task": discovery.MAX_TEXT})
        self.assertEqual((discovery.MAX_WORD, discovery.MAX_TEXT), (60, 200))
        self.assertEqual(sorted({item["idiom"] for item in result["candidates"] if len(item.get("task", "")) == discovery.MAX_TEXT}),
                         ["cargo-bench-target", "function-name", "go-benchmark"])
        self.assertLess(len(json.dumps(result)), 6000)


class ReferenceTests(unittest.TestCase):
    """What the run skill's page on performance claims says of the finder, held to the finder's own words."""

    def setUp(self):
        page = Path(__file__).resolve().parents[1] / "skills" / "nanolize-run" / "references" / "performance-claims.md"
        text = page.read_text(encoding="utf-8")
        self.finding = " ".join(text[text.index("**Find the places.**"):text.index("**What can be a claim.**")].split())
        self.claim = " ".join(text[text.index("**What can be a claim.**"):text.index("**One claim for each workload.**")].split())

    def test_the_page_names_the_ways_of_writing_that_the_table_holds_and_the_fields_a_candidate_has(self):
        for said in ("Google Benchmark's `BENCHMARK`, Catch2, nanobench, `QBENCHMARK`", "`#[bench]`, criterion, divan",
                     "`func BenchmarkXxx(b *testing.B)`", "JMH's `@Benchmark`", "BenchmarkDotNet",
                     "`bench(...)` of vitest, tinybench and mitata, benchmark.js, `Deno.bench`",
                     "a target, a test or an option of CMake (also where the project keeps its CMake files below `build/`), a "
                     "script of `package.json`, a benchmark target of `Cargo.toml`, a Gradle or Maven build, and one line of "
                     "each shell script that starts a program, a script or a tool's task named for measuring "
                     "(`./bin/llama-bench`, `python scripts/bench.py`, `make bench`, `cargo bench`)",
                     "which `files_read_by_language` counts by language",
                     "says which way of writing it is (`idiom`) and, where the line names it, the task (`task`",
                     "`function-name` (a function named `bench*`", "`program-mode` (a line of a program's usage text",
                     "or with a short option whose words say benchmark, as the `-b#` of lz4",
                     "search their usage texts for `perf` and `bench` yourself"):
            with self.subTest(said=said):
                self.assertIn(said, self.finding)
        names = {entry["name"]: entry for entry in TABLE["idioms"]}
        # The two idioms the page calls hints are those that no benchmark runner collects, and the scripts' bound is one line.
        self.assertEqual(sorted(name for name, entry in names.items() if entry.get("runner") is False), ["function-name", "program-mode"])
        self.assertEqual(names["shell-script"]["most"], 1)
        # What the page gives as a script's line is what the table takes for one.
        (script,) = [item for item in discovery._idioms("run.sh") if item.name == "shell-script"]
        for line in ("./bin/llama-bench", "python scripts/bench.py", "make bench", "cargo bench"):
            with self.subTest(line=line):
                self.assertIn(f"`{line}`", self.finding)
                self.assertIsNotNone(script.pattern.search(line))
        # Every language whose files the finder opens for idioms is named on the page, by the word a reader knows it by.
        for language, word in (("cpp", "C and C++"), ("rust", "Rust"), ("go", "Go"), ("java", "Java"), ("kotlin", "Kotlin"),
                               ("csharp", "C#"), ("node", "JavaScript and TypeScript"), ("shell", "shell script")):
            with self.subTest(language=language):
                self.assertIn(language, TABLE["languages"])
                self.assertIn(word, self.finding)
        self.assertEqual(set(TABLE["languages"]) - {"python"}, {"cpp", "rust", "go", "java", "kotlin", "csharp", "node", "shell"})

    def test_the_page_quotes_the_finders_own_words(self):
        for said in ("\"1 of 11 such lines of the file are listed\"",
                     "\"N source files of other languages were not read: larger than ... bytes\" names the files",
                     "\"a shell script starts llama-bench (named in .github/workflows/ci.yml)\"",
                     "A directory named for measuring that holds data and no code is listed once, as data (results or inputs)",
                     "\"At most 120 benchmark candidates are listed, and those that the table of idioms gave (other languages, "
                     "the build, shell scripts) take the places that the others leave: 151 of them, of 9 files, are not listed: "
                     "the list of them ends in ..., and holds nothing of the 8 files after it (...)\""):
            with self.subTest(said=said):
                self.assertIn(said, self.finding)
        source = Path(discovery.__file__).read_text(encoding="utf-8")
        for words in ("such lines of the file are listed)", "source files of other languages were", " (named in {ran[name]})",
                      "it holds data (results or inputs) and no code (",
                      "candidates are listed, and those that the table of idioms gave \"",
                      "\"(other languages, the build, shell scripts) take the places that the others leave: \"",
                      "are not listed\"", ": the list of them ends in {name}, with {shown} of its {held}\"",
                      ", and holds nothing of the {count(others)} after it ({names})\""):
            with self.subTest(words=words):
                self.assertIn(words, source)
        self.assertEqual(next(entry["reason"] for entry in TABLE["idioms"] if entry["name"] == "shell-script"),
                         "a shell script starts {word}")

    def test_the_page_says_what_benchmark_code_of_another_language_is(self):
        for said in ("In another language it is the same: what a benchmark framework registers",
                     "the candidate's `task` is the name",
                     "a program of the project that prints what it measured, by its own executable (`llama-bench`) or by a mode "
                     "of another (`test-backend-ops perf`)",
                     "The candidates of the build say how such a program is built and run",
                     "It is benchmark code wherever it lies, also below the tests."):
            with self.subTest(said=said):
                self.assertIn(said, self.claim)


if __name__ == "__main__":
    unittest.main()
