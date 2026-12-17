# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance for a leaf of a compiled language (C/C++, Rust, Go), as far as it can be held
without a compiler: the table of benchmark generators and that the native row changes nothing of a Python
file's run, what a benchmark file of a compiled language is refused for before anything is built, the check
and the command of one run and where its report goes, what the kernel makes of a build that gives no
program (at the first run on the original, on each arm of a measurement), of a run that was ended for a
limit of a step, and of an arm that is the original with the leaf slowed.

C and C++ are slowed by how the compiler is asked to build the leaf's own compile units (without
optimisation). Go and Rust are slowed by a statement in every function of the leaf's own files, which makes
the function take its time again by a factor. That statement costs at every call, so the two arms of the
original carry it too, at a factor of zero, while a file of the leaf is tried, and only then: the file's
contract (how often a workload is called in a run, what one call takes, whether a call is short enough) is
calibrated on the original as it is built, which is what every comparison runs; the trial's own calls and
limits by one run of the marked original; and the marks are taken off when the file is done. The statement
also counts: each measured workload is asked once more what was counted while it ran, and one that made no
call into the leaf's files is no criterion, whatever its times were. A batch that could not finish such a
file asks a node again with what a run of its marked original took.

The three arms of such a file are three builds, and two builds of one source differ of themselves. So the
judged arm is held against the better of the original's two builds, whichever was built first; the allowed
difference of such a file is never under a floor, whatever the owner's tolerance; and where the slowed arm is
a build of another kind (C/C++), a workload measures its leaf only from a margin on. What decides nothing of
an arm's code is undecided on every arm, the judged one too: a toolchain that is not there, a build or a run
that a limit of the step ended. A slowed arm that does not build shows that the leaf cannot be slowed, and
closes the leaf. A candidate whose build fails keeps what its author may be told: its own places, and no word
of a compiler. And a candidate's export brings no compiled file the original's commit does not hold with the
same bytes at the same path, and nothing at the verifier's own place. A built file is measured as a command
claim's step is: its workloads are called for a sample of half a second, and, where the processors of the
measuring process were allotted to it (a scheduler's allocation: fewer than the machine has), its measurement
holds a processor of its own to which every run of every arm is confined. On a machine that every process
shares no run is confined, and a file the one command starts is measured where the scheduler puts it, with
the sample it always had, and nothing is locked for it.

Further: how each arm's export is marked, what a trial asks the toolkit and sends to its batch, the
contract's and the record's ``language``, the sentences a designer reads, the time a node is asked for,
which file of a designed directory is a performance file, what each session's prompt holds, what a Submit
and the job's design step ask, and a design round with scripted designers.

Nothing is built here. The toolkits read a designed file from its text and a tree from its files, which
needs no compiler; the runs of the kernel are scripted as tests/test_performance_measure.py scripts them,
with results that carry ``build`` as the verifier writes it for a compiled check; the designers are
scripts, and the trial of their benchmark files is a stand-in. tests/test_performance_compiled_cpp.py
builds, times and compares a toy C library for real where a compiler is on PATH,
tests/test_performance_compiled_go.py a toy Go module where ``go`` is, and
tests/test_performance_compiled_rust.py a toy Rust crate where cargo and rustc are."""
import contextlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_compiled_design as designs
import test_design_calls_performance as calls
import test_leaf_test_validity as validity_fixture
import test_performance_measure as measure
from test_leaf_test_validity import POLICY
from test_performance_declared import claim, settings

from nanolize import benchmark_generators, check_executor, compiled, execution, languages, leaf_assignment, leaf_test_design
from nanolize import performance, prompts
from nanolize import leaf_test_validity as validity
from nanolize import verification as core
from nanolize.leaf_test_validity import validate_policy

# A toy C library of two leaves that each own a source file, and one that owns a header alone. The module that
# builds it (test_performance_compiled_cpp) takes it from here.
SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "flags": ["-O2"]}


def summing(name, multiplier):
    """A C source file of one function that a build without optimisation makes several times slower on every
    processor: in each turn of its loop it counts bits whose number is never read. An optimising build drops
    that call; one without optimisation makes it. (A loop that only keeps its values in memory is no such
    function: on some processors its unoptimised build runs as fast as the optimised one.)"""
    return ('#include "%(name)s.h"\n\nstatic unsigned long %(name)s_bits(unsigned long value) {\n'
            "    unsigned long bits = 0;\n    for (int shift = 0; shift < 4; shift++) {\n"
            "        bits += (value >> shift) & 1;\n    }\n    return bits;\n}\n\n"
            "unsigned long %(name)s_sum(unsigned long count) {\n    unsigned long value = 1, total = 0;\n"
            "    for (unsigned long index = 0; index < count; index++) {\n"
            "        unsigned long counted = %(name)s_bits(index);\n"
            "        value = value * %(multiplier)sUL + 1442695040888963407UL;\n"
            "        total ^= value >> 33;\n        (void)counted;\n    }\n    return total;\n}\n") % {
                "name": name, "multiplier": multiplier}


PROJECT = {"lib/core.h": "unsigned long core_sum(unsigned long count);\n", "lib/core.c": summing("core", "6364136223846793005"),
           "lib/other.h": "unsigned long other_sum(unsigned long count);\n", "lib/other.c": summing("other", "2862933555777941757"),
           "lib/table.h": "static inline unsigned long table_first(void) { return 1; }\n"}
PLAN = {"selection": {"kept": ["core", "other", "table"]},
        "capabilities": [{"id": "core", "files": ["lib/core.c", "lib/core.h"], "parent": None},
                         {"id": "other", "files": ["lib/other.c", "lib/other.h"], "parent": None},
                         {"id": "table", "files": ["lib/table.h"], "parent": None}]}
FOLDER = "tests/nanolize_contracts/core/"
PATH = FOLDER + "bench_core.cpp"
TABLE_PATH = "tests/nanolize_contracts/table/bench_table.cpp"
PYTHON_PATH = FOLDER + "bench_core.py"  # a benchmark file the one command starts, beside the compiled ones
# A Python leaf of the same tree with a benchmark file of its own, for what a batch of both kinds does.
PURE = "def total(count):\n    return sum(range(count))\n"
PURE_PATH = "tests/nanolize_contracts/pure/bench_pure.py"
PURE_CHECK = {"name": "performance-pure-1", "argv": [sys.executable, "-B", PURE_PATH], "timeout": 60, "compare": "exit"}
HEAD = '#include "nanolize.h"\nextern "C" {\n#include "core.h"\n#include "other.h"\n}\nstatic volatile unsigned long sink;\n\n'
INSIDE = "// Sums a million terms in the core library.\nNANOLIZE_BENCH(core_sum) { sink = core_sum(1000000); }\n"
OUTSIDE = ("// Sums a million terms in the other library, and nothing of this leaf.\n"
           "NANOLIZE_BENCH(other_sum) { sink = other_sum(1000000); }\n")
BENCH = HEAD + INSIDE + "\n" + OUTSIDE
SENTENCES = [{"name": "bench_core_sum", "measures": "Sums a million terms in the core library."},
             {"name": "bench_other_sum", "measures": "Sums a million terms in the other library, and nothing of this leaf."}]
# A workload with a setup of its own, whose comment names the claim it measures.
PREPARED = ("// Sums as many terms as the setup says.\n// claim: claim-2\n"
            "NANOLIZE_BENCH(prepared) { sink = core_sum(*(unsigned long *)data); }\n"
            "NANOLIZE_SETUP(prepared) { static unsigned long count = 1000; return &count; }\n")
RUST_BENCH = ("pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
              "        // Sums a million terms in the core module.\n"
              '        ("core_sum", Box::new(|| { std::hint::black_box(toy::core::sum(1000000)); })),\n    ]\n}\n')
GO_BENCH = ('//go:build nanolize\n\npackage bench\n\nimport (\n\t"example.test/calc/calc"\n\t"nanolize"\n)\n\nvar sink int\n\n'
            "func init() {\n\t// Adds two numbers a million times.\n\tnanolize.Bench(\"add\", func() {\n"
            "\t\tfor i := 0; i < 1000000; i++ {\n\t\t\tsink = calc.Add(i, 3)\n\t\t}\n\t})\n}\n")
# A toy Go module of two leaves, each a package of one file with a function; the first also owns a file that holds
# none. Nothing of it is built in this module: the Go toolkit reads a leaf's units from its files.
GO_PROJECT = {"go.mod": "module example.test/calc\n\ngo 1.21\n",
              "core/sum.go": "package core\n\n// Sum sums.\nfunc Sum(count uint64) uint64 {\n\treturn count * 2\n}\n",
              "core/doc.go": "// Package core sums.\npackage core\n",
              "other/sum.go": "package other\n\n// Sum sums.\nfunc Sum(count uint64) uint64 {\n\treturn count * 3\n}\n"}
GO_SHELL = {"module": "example.test/calc", "path": "."}
GO_PLAN = {"selection": {"kept": ["core", "other", "doc"]},
           "capabilities": [{"id": "core", "files": ["core/sum.go"], "parent": None},
                            {"id": "other", "files": ["other/sum.go"], "parent": None},
                            {"id": "doc", "files": ["core/doc.go"], "parent": None}]}
GO_PATH, GO_OTHER_PATH, GO_DOC_PATH = (
    "tests/nanolize_contracts/%s/bench_%s.go" % (leaf, leaf) for leaf in ("core", "other", "doc"))
GO_MORE_PATH = "tests/nanolize_contracts/core/bench_more.go"  # a second benchmark file of the first leaf
QUICK = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
# The values a sentence of a trial may name, each written as the place a table held for it: a row of the kernel's
# tables renders its entry of the prompt catalog from such values (performance.explained gives it a case's), so
# a row given these is the sentence with its places.
FIELDS = {name: "{" + name + "}" for name in ("slowed", "allowed", "needed", "noise", "limit", "times", "error", "places",
                                              "over")}


def check(template=None, name="performance-core-1", path=PATH, **more):
    """The check of a C++ benchmark file of the toy library, as a design makes it."""
    return performance.benchmark_check({"timeout": 60} if template is None else template, None, name, "core", path,
                                       compiled={"language": "cpp", "shell": SHELL}, **more)


CHECK = check()
# The checks of a Go and of a Rust benchmark file: languages whose slowdown is a statement in every function of the
# leaf's files, which counts what it decided (C and C++ are slowed by how the compiler is asked to build).
GO_CHECK = performance.benchmark_check({"timeout": 60}, None, "performance-core-1", "core", GO_PATH,
                                       compiled={"language": "go", "shell": GO_SHELL})
RUST_CHECK = performance.benchmark_check({"timeout": 60}, None, "performance-core-1", "core", FOLDER + "bench_core.rs",
                                         compiled={"language": "rust", "shell": {"crate": "toy", "path": "."}})


def counted(calls, factor=1000000):
    """What a slowed program counted, as the toolkits' reader gives it (compiled.common.slow_counts): ``calls``
    outermost calls into the leaf's slowed files, at ``factor`` millionths."""
    return dict(zip(compiled.common.SLOW_COUNTED, (calls, 0, 2000 * calls, 2000 * calls, 0, calls, 45, factor)))


NATIVE, COMPILED = benchmark_generators.ROWS["native"], benchmark_generators.ROWS["compiled"]  # the two rows of the table
WORDS = [compiled.MARKER, "run", "--language", "cpp", "--kind", "benchmark", "--shell",
         json.dumps(compiled.toolkit("cpp").check_shell(SHELL), sort_keys=True)]


class TableTests(unittest.TestCase):
    """benchmark_generators: which row a language, a check and a file have, and what each row says."""

    def test_a_language_has_the_row_of_its_benchmark_generator(self):
        of = benchmark_generators.of
        self.assertEqual(sorted(benchmark_generators.ROWS), ["compiled", "native", "node"])
        self.assertEqual((NATIVE.name, NATIVE.native, COMPILED.name, COMPILED.native), ("native", True, "compiled", False))
        for language in (None, "python"):
            self.assertIs(of(language), NATIVE)
        for language in ("cpp", "rust", "go"):
            self.assertIs(of(language), COMPILED)
            self.assertEqual(languages.generator(language, "benchmark"), "compiled")  # the one place that is asked
        # ES modules have a row of their own, written in its own module (es_benchmarks), which puts it here.
        self.assertIs(of("node"), benchmark_generators.ROWS["node"])
        self.assertEqual((of("node").name, of("node").native, languages.generator("node", "benchmark")), ("node", False, "node"))
        # A language the table of languages does not know: the native row, of which nothing is asked for such a
        # leaf (it is no benchmark target).
        self.assertIs(of("ruby"), NATIVE)

    def test_the_generators_a_leaf_can_be_a_benchmark_target_of_are_the_rows_of_the_table(self):
        # One list: a generator that gets a row is one a leaf's benchmark files can be designed for, and no other.
        self.assertEqual(leaf_test_design.BENCHMARK_GENERATORS, tuple(benchmark_generators.ROWS))
        self.assertEqual(leaf_test_design.BENCHMARK_GENERATORS, ("native", "compiled", "node"))

    def test_a_built_file_has_a_longer_sample_and_processors_of_its_own(self):
        # A file the one command starts: the sample it always had, and no processor is held for it.
        self.assertEqual((NATIVE.sample_seconds, NATIVE.cpus, performance.SAMPLE_SECONDS), (0.2, None, 0.2))
        # A built file, as a command claim's step: half a second of timed calls, on one processor of its own.
        self.assertEqual((COMPILED.sample_seconds, COMPILED.cpus, performance.BUILT_SAMPLE_SECONDS, performance.BUILT_CPUS), (0.5, 1, 0.5, 1))

    def test_a_check_and_a_file_are_found_their_row(self):
        for_check, for_file, python = benchmark_generators.for_check, benchmark_generators.for_file, measure.CHECK
        self.assertIs(for_check(CHECK), COMPILED)  # by its words
        self.assertIs(for_check(python), NATIVE)
        # A row says itself on a prepared check where it must: that word stands before the command's.
        self.assertIs(for_check({**python, "_generator": "compiled"}), COMPILED)
        self.assertIs(for_check({**CHECK, "_generator": "native"}), NATIVE)
        self.assertIs(for_check({**python, "_generator": "node"}), benchmark_generators.ROWS["node"])
        # A word that is no row's says nothing, and what is no check has the native row.
        self.assertIs(for_check({**python, "_generator": "ruby"}), NATIVE)
        self.assertIs(for_check({**CHECK, "_generator": "ruby"}), COMPILED)
        for nothing in (None, [], "check", {}):
            self.assertIs(for_check(nothing), NATIVE)
        # A measurement's file: by the language it names, else as its check says.
        self.assertIs(for_file({"path": "p", "check": python, "language": "go"}), COMPILED)
        self.assertIs(for_file({"path": "p", "check": CHECK, "language": "python"}), NATIVE)
        self.assertIs(for_file({"path": "p", "check": CHECK}), COMPILED)
        self.assertIs(for_file({"path": "p", "check": python}), NATIVE)
        self.assertIs(for_file({"path": "p", "check": CHECK, "language": None}), COMPILED)
        self.assertIs(for_file({"path": "p"}), NATIVE)

    def test_the_native_row_says_nothing_of_its_own_and_its_callers_run_the_code_they_always_ran(self):
        self.assertEqual((NATIVE.needs_command, NATIVE.count_files, NATIVE.no_unit), (True, True, "no_exclusive_python_source"))
        self.assertEqual((NATIVE.payload("python"), NATIVE.designer("python", 45, {"tolerance_percent": 20}), NATIVE.reviewer("python"),
                          NATIVE.units("/tree", PLAN, "core", []), NATIVE.changed({"language": "python", "slow": ["a.py"]}),
                          NATIVE.original("/tree", {}, {"slow": 1.0}), NATIVE.trial_arms({}, "core", None, {"slow": 1.0}),
                          NATIVE.arm("/tree", []), NATIVE.evidence(measure.CHECK, {}), NATIVE.sentences(), NATIVE.sentences(True),
                          NATIVE.sentence("slowdown_not_detected", True, "python"),
                          NATIVE.build_seconds([{"check": measure.CHECK, "capability": "core"}], True)),
                         ({}, None, None, None, (), None, None, None, True, {}, {}, None, 0))
        self.assertEqual(NATIVE.file_name("python"), "bench_<name>.py")
        # What a run of its slowed arm may take is the limit of its factor: three times that many runs of the
        # original and ten seconds, never less than an original's own, and the check's where no original ran yet.
        self.assertEqual([NATIVE.slowed_limit(measure.CHECK, 50, last, factor) for last, factor in ((4.0, 1.0), (20.0, 3.0), (None, 1.0))],
                         [50, 250.0, measure.CHECK["timeout"]])
        # What its callers do themselves is asked of it by nobody.
        for call in (lambda: NATIVE.is_file(PATH, "core", "python"), lambda: NATIVE.gate({}, "core", "/tree", set()),
                     lambda: NATIVE.benchmarks({}), lambda: NATIVE.check({}, "name", "core", PATH),
                     lambda: NATIVE.slow("/tree", {}, "core", {}, {"slow": 1.0})):
            with self.assertRaises(NotImplementedError):
                call()

    def test_the_compiled_row_says_what_differs_for_a_language_that_is_built(self):
        self.assertEqual((COMPILED.needs_command, COMPILED.count_files, COMPILED.no_unit), (False, False, "no_own_compile_unit"))
        self.assertEqual([COMPILED.file_name(language) for language in ("cpp", "rust", "go")],
                         ["bench_<name>.cpp", "bench_<name>.rs", "bench_<name>.go"])
        self.assertEqual(COMPILED.payload("go"), {"language": "go", "file": "bench_<name>.go",
                                                  "draft_command": ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"]})
        self.assertEqual([COMPILED.is_file(path, "core", language) for path, language in (
            (PATH, "cpp"), (PATH, "go"), (FOLDER + "test_core.cpp", "cpp"), (FOLDER + "deep/bench_core.cpp", "cpp"))],
            [True, False, False, False])
        # A compiled leaf's designed files have one place, whatever place a design found for another leaf's.
        self.assertEqual([COMPILED.is_file(path, "core", "cpp", None, "src/nanolize_contracts/") for path in (
            PATH, "src/nanolize_contracts/core/bench_core.cpp")], [True, False])
        # The check of a file: the kernel's for a compiled language, with the leaf's record.
        record = {"language": "cpp", "shell": SHELL}
        self.assertEqual(COMPILED.check({"timeout": 60}, "performance-core-1", "core", PATH, None, record), CHECK)
        self.assertEqual(COMPILED.check({"timeout": 60}, "performance-core-1", "core", PATH, "gpu", record)["gpus"], 1)
        # It parses no source of an export and gives an arm nothing beside its marks.
        self.assertEqual((COMPILED.changed({"language": "cpp", "slow": ["lib/core.c"]}), COMPILED.original("/tree", {}, {"slow": 1.0}),
                          COMPILED.arm("/tree", [])), ((), None, None))
        # Whether a slowed arm's run shows the leaf slowed at all: its build built a unit of the leaf so.
        slowed = lambda *units: {core.BUILD: {"status": "built", "slowed": list(units)}}  # noqa: E731
        check = {**CHECK, "_units": ["lib/core.c", "lib/more.c"]}
        self.assertEqual([COMPILED.evidence(check, result) for result in (
            slowed("lib/core.c"), slowed("lib/other.c", "lib/more.c"), slowed("lib/other.c"), slowed(), {}, {core.BUILD: None})],
            [True, True, False, False, False, False])
        self.assertFalse(COMPILED.evidence(CHECK, slowed("lib/core.c")))  # a check that names no unit
        # What such a run may take: no factor says it.
        self.assertEqual([COMPILED.slowed_limit(CHECK, 50, last, 1.0) for last in (4.0, 1.0, 1000.0, None)],
                         [90.0, 50, core.MAX_CANDIDATE_TIMEOUT, CHECK["timeout"]])
        # The gate of a file: its reasons, and whether nothing more of the file is read.
        with tempfile.TemporaryDirectory() as tree:
            test = {"path": PATH, "content": BENCH, "language": "cpp", "kind": "time"}
            self.assertEqual(COMPILED.gate(test, "core", tree, set()), ([], False))
            self.assertEqual(COMPILED.gate(test, "core", tree, {PATH}), (["invalid_or_taken_path"], False))
            reasons, done = COMPILED.gate({**test, "path": FOLDER + "bench_core.py", "content": BENCH + "int main() { return 0; }\n"},
                                          "core", tree, set())
            self.assertEqual((reasons[:2], len(reasons), done), (["invalid_or_taken_path", leaf_test_design.REFUSED_BEFORE_BUILD], 3, True))


class GateTests(unittest.TestCase):
    """What a benchmark file of a compiled leaf is held to before anything is built (_performance_reasons)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def reasons(self, content, language="cpp", kind="time", path=None, taken=(), leaf="core", said=None, **more):
        test = {"path": path or "tests/nanolize_contracts/" + leaf + "/" + languages.get(language).designed_name("benchmark", leaf),
                "content": content, "kind": kind, "language": language, **({} if said is None else {"claims": said})}
        return leaf_test_design._performance_reasons(test, leaf, self.tree, set(taken), **more)

    def test_a_benchmark_file_of_the_leafs_language_is_accepted_without_a_command_that_starts_an_interpreter(self):
        # No ``launch``: nothing starts an interpreter for such a file, and a job of compiled leaves alone has no
        # command that could (a Python benchmark file is refused there: benchmarks_not_offered).
        self.assertEqual(self.reasons(BENCH), [])
        self.assertEqual(self.reasons(HEAD + INSIDE + "\n" + PREPARED), [])
        self.assertEqual(self.reasons(GO_BENCH, "go", leaf="add"), [])
        self.assertEqual(self.reasons(RUST_BENCH, "rust"), [])
        python = {"path": FOLDER + "bench_core.py", "content": "def bench_one():\n    \"\"\"Counting.\"\"\"\n", "kind": "time"}
        self.assertEqual(leaf_test_design._performance_reasons(python, "core", self.tree, set()), ["benchmarks_not_offered"])
        # Neither the project's pytest patterns nor the rules of a Python file's imports are held against it.
        self.assertEqual(self.reasons(BENCH, collected=["*.cpp", "bench_*"], called=["bench_*", "NANOLIZE"]), [])
        self.assertEqual(self.reasons(BENCH.replace('#include "core.h"', '#include "core.h"\n#include <subprocess.h>')), [])

    def test_the_benchmarks_of_a_file_are_its_registrations_each_with_the_sentence_above_it(self):
        measures = leaf_test_design._measures
        self.assertEqual(measures({"kind": "time", "content": BENCH, "language": "cpp"}), SENTENCES)
        # The names a report gives them; a setup is no benchmark, and a claim's line is no part of the sentence.
        self.assertEqual(measures({"kind": "time", "content": HEAD + PREPARED, "language": "cpp"}),
                         [{"name": "bench_prepared", "measures": "Sums as many terms as the setup says."}])
        self.assertEqual(measures({"kind": "time", "content": GO_BENCH, "language": "go"}),
                         [{"name": "bench_add", "measures": "Adds two numbers a million times."}])
        self.assertEqual(measures({"kind": "time", "content": RUST_BENCH, "language": "rust"}),
                         [{"name": "bench_core_sum", "measures": "Sums a million terms in the core module."}])
        # A sentence of several comment lines is one line, as a docstring is.
        two = BENCH.replace("// Sums a million terms in the core library.", "// Sums a million terms\n//   in the core library.")
        self.assertEqual(measures({"kind": "time", "content": two, "language": "cpp"}), SENTENCES)
        # What the compiled row of the table reads in a file: the name a report gives a benchmark, its sentence,
        # nothing wrong with its form (the toolkit said that before), and the claim its comment names.
        read = lambda language, content: COMPILED.benchmarks({"content": content, "language": language})  # noqa: E731
        self.assertEqual(read("cpp", HEAD + INSIDE + PREPARED), [
            ("bench_core_sum", "Sums a million terms in the core library.", None, None),
            ("bench_prepared", "Sums as many terms as the setup says.", None, "claim-2")])
        # The claim a comment names is the one of its last such line; a line of more words is part of the sentence.
        several = HEAD + ("// Sums a few terms.\n// claim: claim-1\n//   claim : claim-3\n// claim: of two words\n"
                          "NANOLIZE_BENCH(few) { sink = core_sum(3); }\n")
        self.assertEqual(read("cpp", several), [("bench_few", "Sums a few terms.\nclaim: of two words", None, "claim-3")])
        self.assertEqual(leaf_test_design._benchmark_functions(several, "cpp"), read("cpp", several))
        # A language no toolkit of this installation reads has no benchmarks that could be named.
        self.assertIsNone(read("fortran", several))
        # A Python file is read as it was: no registration of another language is a function of it.
        self.assertEqual(measures({"kind": "time", "content": "def bench_one():\n    \"\"\"Counting.\"\"\"\n"}),
                         [{"name": "bench_one", "measures": "Counting."}])
        self.assertIsNone(leaf_test_design._benchmark_functions(BENCH))  # C++ is no Python: nothing parses

    def test_a_path_that_is_no_benchmark_file_of_the_leafs_language_or_is_taken_is_refused(self):
        for path in (FOLDER + "bench_core.py",         # a Python benchmark file's name
                     FOLDER + "bench_core.go",         # another compiled language's
                     FOLDER + "test_core.cpp",         # a test file's
                     FOLDER + "scenario_core.cpp",
                     FOLDER + "deep/bench_core.cpp",   # directly in the leaf's directory
                     "tests/nanolize_contracts/other/bench_core.cpp",
                     "lib/bench_core.cpp"):
            self.assertEqual(self.reasons(BENCH, path=path), ["invalid_or_taken_path"], path)
        self.assertEqual(self.reasons(BENCH, taken=[PATH]), ["invalid_or_taken_path"])
        (self.tree / FOLDER).mkdir(parents=True)
        (self.tree / PATH).write_text(BENCH)
        self.assertEqual(self.reasons(BENCH), ["invalid_or_taken_path"])  # the tree holds a file there

    def test_a_benchmark_file_whose_path_lies_behind_a_link_of_the_repository_is_refused(self):
        (self.tree / "tests").mkdir()
        (self.tree / "elsewhere").mkdir()
        # The repository links the directory of the designed files elsewhere: a file written there would be
        # written through the link.
        (self.tree / "tests" / "nanolize_contracts").symlink_to("../elsewhere")
        self.assertEqual(self.reasons(BENCH), ["symlinked_path"])
        for language, content in (("go", GO_BENCH), ("rust", RUST_BENCH)):
            self.assertEqual(self.reasons(content, language=language), ["symlinked_path"], language)
        # So where the leaf's own directory is the link, and beside what the toolkit refuses of the text.
        (self.tree / "tests" / "nanolize_contracts").unlink()
        (self.tree / "tests" / "nanolize_contracts").mkdir()
        (self.tree / "tests" / "nanolize_contracts" / "core").symlink_to("../../elsewhere")
        self.assertEqual(self.reasons(BENCH), ["symlinked_path"])
        refused = self.reasons(BENCH + "int main() { return 0; }\n")
        self.assertEqual((refused[:2], len(refused)), (["symlinked_path", leaf_test_design.REFUSED_BEFORE_BUILD], 3))
        # A leaf beside it, whose directory is no link, is taken; a file that stands at the path is the other reason.
        self.assertEqual(self.reasons(GO_BENCH, language="go", leaf="add"), [])
        (self.tree / "elsewhere" / "bench_core.cpp").write_text(BENCH)
        self.assertEqual(self.reasons(BENCH), ["invalid_or_taken_path"])

    def test_a_count_file_is_never_offered_to_a_compiled_leaf(self):
        said = self.reasons(BENCH, kind="count", path=FOLDER + "count_core.py")
        self.assertEqual(said[0], "count_files_not_offered")
        self.assertEqual(said[1], "a leaf of this language is measured by benchmark files alone: write no count file")
        # In a job that measures what the project declares, that job's sentence stands, as for any leaf.
        self.assertIn("this job measures what the project itself declares", self.reasons(BENCH, kind="count", claims=[], said=[])[1])

    def test_what_the_toolkit_reads_in_the_text_refuses_the_file_before_any_build(self):
        refused = leaf_test_design.REFUSED_BEFORE_BUILD
        code, said = self.reasons(BENCH + "int main() { return 0; }\n")
        self.assertEqual((code, said), (refused, "; ".join(compiled.toolkit("cpp").check_file(
            "benchmark", BENCH + "int main() { return 0; }\n"))))
        self.assertIn("main", said)
        # No registration, a registration of another kind, a name twice, a setup without its benchmark: the toolkit's.
        for content in (HEAD + "static unsigned long helper() { return core_sum(3); }\n",
                        BENCH + "NANOLIZE_TEST(sums) { NANOLIZE_CHECK(core_sum(0) == 0); }\n",
                        BENCH + "// Again.\nNANOLIZE_BENCH(core_sum) { sink = core_sum(2); }\n",
                        HEAD + INSIDE + "NANOLIZE_SETUP(nobody) { return nullptr; }\n"):
            found = self.reasons(content)
            self.assertEqual((found[0], len(found)), (refused, 2), (content, found))
        # A Go file without the build line, and one that registers a name twice.
        self.assertEqual(self.reasons(GO_BENCH.replace("//go:build nanolize\n\n", ""), "go", leaf="add")[0], refused)
        twice = GO_BENCH.replace("\t})\n}", "\t})\n\t// The same once more.\n\tnanolize.Bench(\"add\", func() {})\n}")
        self.assertEqual(self.reasons(twice, "go", leaf="add")[0], refused)
        # The refusal stands beside what is wrong with the path, and nothing else of the file is read after it.
        self.assertEqual(self.reasons(BENCH + "int main() { return 0; }\n", path=FOLDER + "bench_core.py")[:2],
                         ["invalid_or_taken_path", refused])
        # More reasons than a designer's line holds are counted.
        with patch.object(compiled.toolkit("cpp"), "check_file", lambda kind, text: ["it does thing %d" % number
                                                                                     for number in range(12)]):
            said = self.reasons(BENCH)[1]
        self.assertEqual(said, "; ".join("it does thing %d" % number for number in range(leaf_test_design.MAX_NAMED))
                         + " and %d more" % (12 - leaf_test_design.MAX_NAMED))

    def test_the_form_of_the_registrations_is_held_as_a_python_files_functions_are(self):
        # No comment above a registration, and one that is too long: said with the benchmark's name.
        for content in (BENCH.replace("// Sums a million terms in the core library.\n", ""),
                        BENCH.replace("Sums a million terms in the core library.", "x" * (leaf_test_design.MAX_MEASURED_DESCRIPTION + 1))):
            code, said = self.reasons(content)
            self.assertEqual(code, "measured_without_description")
            self.assertEqual(said, "benchmarks without a comment directly above them of one sentence (at most %d characters) "
                                   "that says what work is measured: bench_core_sum" % leaf_test_design.MAX_MEASURED_DESCRIPTION)
        # A Python file's reason speaks of docstrings, as it did.
        python = {"path": FOLDER + "bench_core.py", "content": "def bench_one():\n    pass\n", "kind": "time"}
        self.assertIn("functions without a docstring of one sentence",
                      leaf_test_design._performance_reasons(python, "core", self.tree, set(), launch=("python",))[1])
        # A sentence an author is told names no test and no code: a scope path of the language reads as a node id.
        for sentence in ("What tests/test_old.py::test_sum sums.", "Sorts a std::vector of a million numbers."):
            found = self.reasons(BENCH.replace("Sums a million terms in the core library.", sentence))
            self.assertEqual(found, ["invalid_measured_description", "bench_core_sum: the sentence names a test"], sentence)
        # Nor the file it stands in.
        named = self.reasons(BENCH.replace("Sums a million terms in the core library.", "What bench_core.cpp sums."))
        self.assertEqual(named[0], "invalid_measured_description")
        # At most MAX_CASES benchmarks in a file.
        many = HEAD + "".join("// Sums %d terms.\nNANOLIZE_BENCH(sum_%d) { sink = core_sum(%d); }\n" % (number, number, number)
                              for number in range(performance.MAX_CASES + 1))
        self.assertEqual(self.reasons(many), ["too_many_benchmark_functions", "%d bench_ functions; a file holds at most %d: put "
                                              "the others into another file" % (performance.MAX_CASES + 1, performance.MAX_CASES)])
        self.assertEqual(self.reasons(many.replace("// Sums %d terms.\nNANOLIZE_BENCH(sum_%d) { sink = core_sum(%d); }\n" % (
            (performance.MAX_CASES,) * 3), "")), [])
        # Where a toolkit reads two registrations of one name without refusing them, the gate still does.
        with patch.object(compiled.toolkit("cpp"), "check_file", lambda kind, text: []):
            self.assertEqual(self.reasons(BENCH + "// Again.\nNANOLIZE_BENCH(core_sum) { sink = core_sum(2); }\n"),
                             ["repeated_test_name", "bench_core_sum"])
            # And a file without any registration has no benchmark, in the word a Python file is told.
            self.assertEqual(self.reasons(HEAD), ["no_benchmark_function"])

    def test_a_benchmark_file_is_read_from_a_workspace_only_for_a_session_that_was_asked_for_one(self):
        workspace = self.tree / "workspace"
        (workspace / FOLDER).mkdir(parents=True)
        for name in ("bench_core.cpp", "test_core.cpp", "bench_core.py", "bench_core.go", "count_core.py", "notes.txt"):
            (workspace / FOLDER / name).write_text("text of " + name)
        # ``language``: the compiled language of the leaf's test and scenario files; ``timed``: the language of its
        # benchmark files, whose generator says how one is named.
        read, cpp = leaf_test_design._written, {"language": "cpp", "timed": "cpp"}
        self.assertEqual(read(workspace, PATH, "core", True, **cpp), "text of bench_core.cpp")
        self.assertIsNone(read(workspace, PATH, "core", **cpp))  # a session that is asked for tests alone
        self.assertIsNone(read(workspace, PATH, "core", True, language="cpp"))  # a leaf whose benchmark files are not of it
        for name in ("bench_core.py", "bench_core.go", "count_core.py", "notes.txt"):  # no benchmark file of the language
            self.assertIsNone(read(workspace, FOLDER + name, "core", True, **cpp), name)
        self.assertEqual(read(workspace, FOLDER + "test_core.cpp", "core", True, **cpp), "text of test_core.cpp")
        # A leaf of the one command reads the names it always read.
        self.assertEqual(read(workspace, FOLDER + "bench_core.py", "core", True), "text of bench_core.py")
        self.assertIsNone(read(workspace, PATH, "core", True))
        # The files a session that ended without its answer left behind, for the one that finishes.
        drafts = leaf_test_design._drafts
        self.assertEqual(sorted(drafts(workspace, "core", self.tree, True, **cpp)), [PATH, FOLDER + "test_core.cpp"])
        self.assertEqual(sorted(drafts(workspace, "core", self.tree, False, **cpp)), [FOLDER + "test_core.cpp"])
        # And what an answer lists without its content.
        answer = {"tests": [], "performance": [{"path": PATH, "kind": "time"}, {"path": FOLDER + "bench_core.py", "kind": "time"}]}
        self.assertEqual(leaf_test_design._listed_files(answer, workspace, "core", True, **cpp), {PATH: "text of bench_core.cpp"})
        self.assertEqual(leaf_test_design._listed_files(answer, workspace, "core", True),
                         {FOLDER + "bench_core.py": "text of bench_core.py"})

    def test_a_session_that_is_asked_again_starts_from_the_refused_benchmark_files_of_its_language(self):
        refused = {PATH: (1, "a"), FOLDER + "test_core.cpp": (1, "b"), FOLDER + "bench_core.py": (1, "c"),
                   FOLDER + "bench_core.go": (1, "d")}
        earlier, cpp = leaf_test_design._earlier_files, {"language": "cpp", "timed": "cpp"}
        self.assertEqual(sorted(earlier(self.tree, "core", refused, set(refused), ["bench"], **cpp)), [PATH])
        self.assertEqual(sorted(earlier(self.tree, "core", refused, set(refused), ["test", "scenario", "bench"], **cpp)),
                         [PATH, FOLDER + "test_core.cpp"])
        # A session that is asked for tests alone gets no benchmark file back, and a count file is none of the language.
        self.assertEqual(sorted(earlier(self.tree, "core", refused, set(refused), ["test", "scenario"], **cpp)),
                         [FOLDER + "test_core.cpp"])
        self.assertEqual(earlier(self.tree, "core", refused, set(refused), ["count"], **cpp), {})
        # Without the language of its benchmark files a compiled leaf's session gets none of them back.
        self.assertEqual(earlier(self.tree, "core", refused, set(refused), ["bench"], language="cpp"), {})
        # A leaf of the one command starts from its Python files, as it did.
        self.assertEqual(sorted(earlier(self.tree, "core", refused, set(refused), ["bench", "count"])), [FOLDER + "bench_core.py"])

    def test_no_rule_of_a_pytest_file_is_held_against_a_file_of_a_compiled_language(self):
        # A name pytest would collect, a word that is a private name in Python, a call a Python file may not make:
        # none of them is this language's.
        content = BENCH.replace("sink = core_sum(1000000);", "sink = core_sum(1000000); _exit; __import__; eval; exec;")
        self.assertEqual(self.reasons(content), [])
        with patch.object(leaf_test_design, "_static_reasons", side_effect=AssertionError("a Python file's rules")), \
                patch.object(leaf_test_design, "_collected", side_effect=AssertionError("a Python file's tests")):
            self.assertEqual(self.reasons(BENCH), [])

    def test_in_a_job_of_declared_claims_every_benchmark_names_a_claim_in_the_answer_or_in_its_comment(self):
        given = [{"id": "claim-1", "device": "cpu"}, {"id": "claim-2", "device": "cpu"}]
        both = HEAD + INSIDE + "\n" + PREPARED
        entry = [{"function": "bench_core_sum", "claim": "claim-1"}]
        # The answer's entry names one, the comment's line the other.
        self.assertEqual(self.reasons(both, claims=given, said=entry), [])
        test = {"kind": "time", "content": both, "language": "cpp", "claims": entry}
        self.assertEqual(leaf_test_design._claims_named(test), {"bench_core_sum": "claim-1", "bench_prepared": "claim-2"})
        self.assertEqual([item.get("claim") for item in leaf_test_design._measures(test)], ["claim-1", "claim-2"])
        # What the answer says of a benchmark stands before its comment.
        over = [*entry, {"function": "bench_prepared", "claim": "claim-1"}]
        self.assertEqual(leaf_test_design._claims_named({**test, "claims": over})["bench_prepared"], "claim-1")
        # A benchmark neither names is said by its name, and so is one that names a claim the session was not given.
        code, said = self.reasons(both, claims=given, said=[])
        self.assertEqual((code, said.rpartition(": ")[2]), ("benchmark_without_claim", "bench_core_sum"))
        code, said = self.reasons(both, claims=given[:1], said=entry)
        self.assertEqual((code, said.rpartition(": ")[2]), ("benchmark_without_claim", "bench_prepared"))
        # The functions of a file are of one device.
        mixed = [{"id": "claim-1", "device": "cpu"}, {"id": "claim-2", "device": "gpu"}]
        self.assertEqual(self.reasons(both, claims=mixed, said=entry)[0], "mixed_devices")
        # In a job that measures every leaf a comment's claim line names nothing: no function carries a claim.
        plain = {"kind": "time", "content": both, "language": "cpp"}
        self.assertEqual(leaf_test_design._claims_named(plain), {})
        self.assertEqual([item for item in leaf_test_design._measures(plain) if "claim" in item], [])
        # A Python file's claims are the answer's alone, whatever a comment in it says.
        python = {"kind": "time", "content": "# claim: claim-2\ndef bench_one():\n    \"\"\"Counting.\"\"\"\n", "claims": []}
        self.assertEqual(leaf_test_design._claims_named(python), {})


class CheckTests(unittest.TestCase):
    """The check of a compiled benchmark file and the command of one run of it, exactly."""

    def test_the_check_is_the_toolkits_command_for_the_file_with_the_environment_and_limit_of_its_languages_command(self):
        template = {"argv": compiled.command("cpp", "test", SHELL, ["{test_file}"], "{junit_path}"), "env": {"CC": "gcc"},
                    "timeout": 77, "inputs": ["data"], "gpus": 2, "runtime": {"modules": ["pkg"]}}
        made = check(template)
        self.assertEqual(made, {"name": "performance-core-1", "argv": [*WORDS, "--report", performance.REPORT, "--", PATH],
                                "env": {"CC": "gcc"}, "timeout": 77, "inputs": [PATH], "compare": "exit"})
        self.assertEqual(made["argv"], compiled.command("cpp", "benchmark", SHELL, [PATH], performance.REPORT))
        self.assertEqual(performance.REPORT, "{benchmark_report}")  # a word that is no path of any run
        # The verifier takes it as it is, and reads the language and the file from its words.
        taken = core._checks([made])[0]
        self.assertEqual((taken["argv"], taken["env"], taken["timeout"]), (made["argv"], {"CC": "gcc"}, 77))
        self.assertTrue(core.is_compiled(made))
        self.assertEqual((performance.language(made), performance.language({"argv": [sys.executable, "-B", "bench_core.py"]})),
                         ("cpp", None))
        # The template is not shared with the check, and a command without one gives a check without its keys.
        made["env"]["CC"] = "changed"
        self.assertEqual(template["env"], {"CC": "gcc"})
        bare = performance.benchmark_check(None, None, "performance-add-1", "add", "tests/nanolize_contracts/add/bench_add.go",
                                           compiled={"language": "go", "shell": {"module": "example.test/calc", "path": "."}})
        self.assertEqual(sorted(bare), ["argv", "compare", "inputs", "name"])
        self.assertEqual(performance.language(bare), "go")
        # A file of a claim's device: the processor's hides the devices, a GPU's asks for one.
        self.assertEqual(check(template, device="cpu")["env"], {"CC": "gcc", "CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual((check(template, device="gpu")["gpus"], check(template, device="gpu")["env"]), (1, {"CC": "gcc"}))
        self.assertNotIn("gpus", check(template, device="cpu"))
        # A shell the toolkit refuses makes no check.
        with self.assertRaises(ValueError):
            performance.benchmark_check(None, None, "n", "core", PATH, compiled={"language": "cpp", "shell": {"kind": "none"}})

    def test_the_check_of_a_python_file_is_what_it_was(self):
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}, "timeout": 120, "inputs": ["data"]}
        made = performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-1", "core", "tests/x/bench_a.py")
        self.assertEqual(made, {"name": "performance-core-1", "argv": [sys.executable, "-B", "tests/x/bench_a.py"],
                                "env": {"PYTHONPATH": "."}, "timeout": 120, "inputs": ["data", "tests/x/bench_a.py"],
                                "compare": "exit"})
        self.assertFalse(core.is_compiled(made))

    def test_the_command_of_a_run_is_the_checks_words_with_the_runs_options_and_the_report_is_named_apart(self):
        report = Path("/private/times.json")
        run = performance.command(CHECK, report, {"calls": {"bench_a": 5, "bench_b": 2}, "only": ["bench_a"]})
        # The report stays the word the check stores: the toolkit takes no path of a machine in a command.
        self.assertEqual(run, [*WORDS, "--report", performance.REPORT, "--calls", json.dumps({"bench_a": 5, "bench_b": 2}),
                               "--only", "bench_a", "--", PATH])
        with self.assertRaises(ValueError):
            compiled.parse_command([*WORDS, "--report", str(report), "--", PATH])
        # Where this run's report goes is said beside the words (the verifier puts it into the built program's command).
        self.assertEqual(COMPILED.run(CHECK, report, {"calls": {"bench_a": 5, "bench_b": 2}, "only": ["bench_a"]}),
                         {"argv": run, "_benchmark_report": "/private/times.json"})
        # The first run on the original: the runner fixes the calls itself, within the limits it is told.
        first = performance.command(CHECK, report, {"calls": None, "sample_seconds": COMPILED.sample_seconds,
                                                    "max_call_seconds": performance.MAX_CALL_SECONDS})
        self.assertEqual(first, [*WORDS, "--report", performance.REPORT, "--sample-seconds", "0.5", "--max-call-seconds", "5.0",
                                 "--", PATH])
        # A compiled workload on a GPU waits for its device itself: the runner's option of a Python file is not passed.
        self.assertEqual(performance.command(CHECK, "/r.json", {"calls": {"bench_a": 5}, "only": ["bench_a"], "device": "gpu"}),
                         [*WORDS, "--report", performance.REPORT, "--calls", json.dumps({"bench_a": 5}), "--only", "bench_a",
                          "--", PATH])
        # What the check's own words say of its build stays in every run's.
        limited = {**CHECK, "argv": compiled.command("cpp", "benchmark", SHELL, [PATH], performance.REPORT, timeout=120, jobs=2)}
        said = compiled.parse_command(performance.command(limited, "/r.json", {"calls": {"bench_a": 1}, "only": ["bench_a"]}))
        self.assertEqual((said["options"]["timeout"], said["options"]["jobs"], said["report"], said["files"], said["kind"]),
                         (120, 2, performance.REPORT, [PATH], "benchmark"))
        # The verifier builds for those words: it takes the command as a compiled check's.
        self.assertTrue(core.is_compiled(run))
        self.assertTrue(compiled.is_command(run))

    def run_of(self, check):
        """The check one run of a benchmark file is handed to the verifier with (performance._run), and the
        place its report is read from."""
        handed = []

        def once(tree, again, *more, **named):
            handed.append((tree, again))
            return {"name": again["name"], "status": "passed", "exit_code": 0, "duration_seconds": 0.5, "stdout": "", "stderr": ""}
        with patch.object(core, "_run_check_once", once):
            result, report = performance._run("/trees/original", check, {"calls": {"bench_a": 5}, "only": ["bench_a"]}, 30)
        (tree, handed), = handed
        self.assertEqual((tree, result["status"], report), (Path("/trees/original"), "passed",
                                                           {"loaded": False, "complete": False, "error": None, "cases": {}}))
        return handed

    def test_a_compiled_files_run_names_its_report_beside_its_words_and_a_python_files_run_is_what_it_was(self):
        handed = self.run_of({**CHECK, "_generator": "compiled", "_file": PATH, "_writable": ["/elsewhere"]})
        directory = Path(handed["_benchmark_report"]).parent
        self.assertEqual((handed["argv"], Path(handed["_benchmark_report"]).name, handed["timeout"], handed["_writable"]),
                         ([*WORDS, "--report", performance.REPORT, "--calls", json.dumps({"bench_a": 5}), "--only", "bench_a",
                           "--", PATH], "times.json", 30, ["/elsewhere", str(directory)]))
        self.assertEqual((handed["name"], handed["env"] if "env" in handed else None, handed["_generator"], handed["_file"]),
                         (CHECK["name"], None, "compiled", PATH))
        # A file the one command starts: the runner's source and the report's path in the command, as always, and
        # nothing a generator of another language says of a run.
        handed = self.run_of(measure.CHECK)
        self.assertEqual(handed["argv"], performance.command(measure.CHECK, handed["argv"][-2], {"calls": {"bench_a": 5},
                                                                                                "only": ["bench_a"]}))
        self.assertEqual(Path(handed["argv"][-2]).name, "times.json")
        self.assertEqual(sorted(handed), ["_writable", "argv", "name", "timeout"])
        self.assertEqual(NATIVE.run(measure.CHECK, "/r.json", {"calls": {"bench_a": 5}, "only": ["bench_a"]}),
                         {"argv": performance.command(measure.CHECK, "/r.json", {"calls": {"bench_a": 5}, "only": ["bench_a"]})})

    def test_only_a_language_that_is_slowed_by_a_factor_is_asked_what_its_slowdown_counted(self):
        options = {"calls": {"bench_add": 1}, "only": ["bench_add"]}
        self.assertEqual([COMPILED.counts(item) for item in (GO_CHECK, RUST_CHECK, CHECK, measure.CHECK)], [True, True, False, False])
        self.assertEqual([NATIVE.counts(item) for item in (GO_CHECK, measure.CHECK)], [False, False])
        # It is the toolkit's way of slowing that says it: one whose build takes no factor has no statement that counts.
        plain = lambda tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None: None  # noqa: E731
        with patch.object(compiled.toolkit("go"), "build", plain):
            self.assertEqual((COMPILED.counts(GO_CHECK), COMPILED.counts(RUST_CHECK)), (False, True))
        with tempfile.TemporaryDirectory() as directory:
            report, kept = Path(directory) / "times.json", str(Path(directory) / "slowdown-counts")
            # A run that is not asked for the counts is what it was: its words and where its report goes.
            usual = COMPILED.run(GO_CHECK, report, options)
            self.assertEqual(usual, {"argv": performance.command(GO_CHECK, report, options), "_benchmark_report": str(report)})
            # One that is asked: the program's environment names a file beside the run's report, in the directory
            # the run may write. The option is no word of the command.
            self.assertEqual(COMPILED.run(GO_CHECK, report, {**options, "counts": True}),
                             {**usual, "env": {"NANOLIZE_SLOW_COUNTS": kept}})
            self.assertEqual(compiled.common.SLOW_COUNTS, "NANOLIZE_SLOW_COUNTS")
            own = {**RUST_CHECK, "env": {"RUSTFLAGS": "-C debuginfo=0"}}  # beside the check's own environment, which is not changed
            self.assertEqual(COMPILED.run(own, report, {**options, "counts": True})["env"],
                             {"RUSTFLAGS": "-C debuginfo=0", "NANOLIZE_SLOW_COUNTS": kept})
            self.assertEqual(own["env"], {"RUSTFLAGS": "-C debuginfo=0"})
            # Never without the option, and never for a C/C++ file or a file the one command starts.
            for item, more in ((GO_CHECK, {"counts": False}), (GO_CHECK, {"counts": None}), (CHECK, {"counts": True})):
                self.assertNotIn("env", COMPILED.run(item, report, {**options, **more}), (item["argv"][3], more))
            self.assertEqual(NATIVE.run(measure.CHECK, report, options), {"argv": performance.command(measure.CHECK, report, options)})
            # What was counted is read there: nothing where the program kept nothing,
            self.assertIsNone(COMPILED.counted(GO_CHECK, report))
            Path(kept).write_bytes(struct.pack("=8q", 2, 1, 2000, 2000, 0, 2, 45, 1000000))
            # the eight numbers by name where it did,
            self.assertEqual(COMPILED.counted(GO_CHECK, report), {"calls": 2, "below": 1, "seen": 2000, "spend": 2000, "held": 0,
                                                                  "read": 2, "marking": 45, "factor": 1000000})
            self.assertEqual(COMPILED.counted(RUST_CHECK, report)["calls"], 2)
            # and nothing of a C/C++ file or a file the one command starts, whatever lies there.
            self.assertEqual((COMPILED.counted(CHECK, report), COMPILED.counted(measure.CHECK, report),
                              NATIVE.counted(GO_CHECK, report), NATIVE.counted(measure.CHECK, report)), (None, None, None, None))

    def counting(self, check, options, kept=None):
        """One run of ``check`` (performance._run) whose program leaves ``kept`` (eight numbers; None: nothing)
        where its environment names a file for the slowdown's counts: the run's result and the check the
        verifier was handed."""
        handed = []

        def once(tree, again, *more, **named):
            handed.append(again)
            named_file = (again.get("env") or {}).get(compiled.common.SLOW_COUNTS)
            if named_file is not None and kept is not None:
                Path(named_file).write_bytes(struct.pack("=8q", *kept))
            return {"name": again["name"], "status": "passed", "exit_code": 0, "duration_seconds": 0.5, "stdout": "", "stderr": ""}
        with patch.object(core, "_run_check_once", once):
            result, _ = performance._run("/trees/candidate", check, options, 30)
        return result, handed[0]

    def test_a_run_carries_what_the_slowdown_counted_only_where_it_was_asked(self):
        options, kept = {"calls": {"bench_add": 1}, "only": ["bench_add"]}, (0, 3, 5, 7, 11, 13, 45, 1000000)
        result, handed = self.counting(GO_CHECK, {**options, "counts": True}, kept)
        self.assertEqual((result["status"], result["counted"]), ("passed", dict(zip(compiled.common.SLOW_COUNTED, kept))))
        # The file is beside the run's report, in the directory the run may write; it is read before that
        # directory is removed, and the command is the one of any run.
        named = Path(handed["env"]["NANOLIZE_SLOW_COUNTS"])
        self.assertEqual((named.name, named.parent, str(named.parent) in handed["_writable"], named.parent.exists()),
                         ("slowdown-counts", Path(handed["_benchmark_report"]).parent, True, False))
        self.assertEqual(handed["argv"], performance.command(GO_CHECK, "/r.json", options))
        # A program that kept nothing (it has no slowed file): asked, and nothing was counted.
        result, _ = self.counting(GO_CHECK, {**options, "counts": True})
        self.assertEqual((result["status"], result["counted"]), ("passed", None))
        # A run that is not asked says nothing of counts, and its environment names no such file.
        for more in ({}, {"counts": False}):
            result, handed = self.counting(GO_CHECK, {**options, **more}, kept)
            self.assertEqual(("counted" in result, "env" in handed), (False, False), more)
        # The environment of the check's own stays beside it.
        result, handed = self.counting({**GO_CHECK, "env": {"GOFLAGS": "-mod=mod"}}, {**options, "counts": True}, kept)
        self.assertEqual((sorted(handed["env"]), handed["env"]["GOFLAGS"], result["counted"]["calls"]),
                         (["GOFLAGS", "NANOLIZE_SLOW_COUNTS"], "-mod=mod", 0))
        # Asked of a C/C++ file or of a file the one command starts: nothing is named and nothing was counted.
        result, handed = self.counting(CHECK, {"calls": {"bench_a": 1}, "only": ["bench_a"], "counts": True}, kept)
        self.assertEqual((result["counted"], "env" in handed), (None, False))
        result, handed = self.counting(measure.CHECK, {"calls": {"bench_a": 1}, "only": ["bench_a"], "counts": True}, kept)
        self.assertEqual((result["counted"], sorted(handed)), (None, ["_writable", "argv", "name", "timeout"]))


def unbuilt(status, result=None, **more):
    """What a run of a compiled check gives where its build gave no program: the verifier's result (status,
    exit code and ``build`` as its runner writes them; ``result``: what else the result says, as the places an
    author may be told, ``output_errors``) and what is read of the report nobody wrote."""
    shape = {"failed": {"status": "failed", "exit_code": 2}, "timed_out": {"status": "timed_out", "exit_code": None},
             "unavailable": {"status": "execution_failed", "exit_code": None}}[status]
    return ({**shape, "duration_seconds": 0.0, "staging_seconds": 1.5, "stdout": "", "stderr": "nanolize: no program",
             core.BUILD: {"status": status, "seconds": 1.5, **more}, **(result or {})},
            {"loaded": False, "complete": False, "error": None, "cases": {}})


PLACES = [{"file": PATH, "line": 9 + number, "word": "'core_total_%d' was not declared in this scope" % number, "column": 3}
          for number in range(7)]


class Built(measure.Script):
    """measure.Script for a compiled check: every result carries ``build`` (``build`` false: a Python file's
    runs, which carry none). ``unbuilt``: arm (or "calibration", the first run on the original) -> the build
    that gave no program there ({"status", ...}), from that arm's measuring run numbered ``unbuilt_from`` on.
    ``over``: arm (or "calibration") -> the limit a run there was ended for (None: the result does not say
    which). ``slowed``: what the judged arm's build says it built slowed. The checks the runs were given are
    kept (``checks``)."""

    def __init__(self, times, unbuilt=None, unbuilt_from=0, slowed=None, over=None, build=True, **more):
        super().__init__(times, **more)
        self.unbuilt, self.unbuilt_from, self.slowed, self.checks = unbuilt or {}, unbuilt_from, slowed, []
        self.over, self.build = over or {}, build

    def built(self, arm):
        return {core.BUILD: {"status": "built", "seconds": 1.5, **({"slowed": list(self.slowed)}
                                                                   if arm == "candidate" and self.slowed else {})}} if self.build else {}

    def __call__(self, tree, check, options, limit, side="original"):
        arm, calibrating = Path(tree).name, options.get("calls") is None
        self.checks.append(check)
        where = "calibration" if calibrating else arm
        if where in self.unbuilt or where in self.over:
            self.runs.append((arm, options, limit))
            if not calibrating:
                self.counts[arm] = self.counts.get(arm, -1) + 1
            if calibrating or self.counts[arm] >= self.unbuilt_from:
                if where in self.unbuilt:
                    return unbuilt(**self.unbuilt[where])
                # The verifier ended the step: its status, which limit, and no report of the runner's.
                return ({"status": core.OVER_LIMIT, "exit_code": None, "duration_seconds": 2.0, **self.built(arm),
                         **({"limit": self.over[where]} if self.over[where] else {})},
                        {"loaded": False, "complete": False, "error": None, "cases": {}})
            self.runs.pop()
            self.counts[arm] -= 1
        result, report = super().__call__(tree, check, options, limit, side)
        return {**result, **self.built(arm)}, report


class FileMeasurementTests(unittest.TestCase):
    """One compiled file's measurement, with the runs' results given (performance._time_file)."""

    def measure(self, script, functions=("bench_a",), calls=None, calibrate=False, decisive=("bench_a",), confirm=True,
                seconds=3600, limit=60, slowed=None, units=None, check=CHECK):
        calls = {name: 4 for name in functions} if calls is None else calls
        check = {**check, **({"_units": list(units)} if units is not None else {})}
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            return performance._time_file(measure.ARMS, check, list(functions), calls, measure.SETTINGS, seconds, limit,
                                          calibrate, set(decisive), confirm, slowed=slowed)

    def test_a_compiled_file_is_measured_as_any_file_once_every_arm_has_its_program(self):
        script = Built({"bench_a": measure.flat(candidate=1.15)})
        found = self.measure(script)["cases"]["bench_a"]
        self.assertEqual((found["status"], found["first"]["rounds"], found["first"]["slower_percent"]), ("measured", 5, 15.0))
        self.assertEqual(len(script.order()), 15)
        # A candidate's run may take what any candidate's may: three times the original's run and ten seconds.
        script = Built({"bench_a": measure.flat()}, duration=4.0)
        self.measure(script, limit=50)
        self.assertEqual({arm: limit for arm, _, limit in script.runs}, {"original": 50, "original_again": 50, "candidate": 22.0})

    def test_a_build_that_fails_on_the_original_is_the_files_reason_with_the_compilers_first_places(self):
        script = Built({}, unbuilt={"calibration": {"status": "failed", "places": PLACES}}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        # No run that failed and no workload that is too slow: the file did not build, and its designer is told where.
        self.assertEqual(found, {"reason": "build_failed_on_original", "run_seconds": 0.0, "cases": {}, "build": {
            "status": "failed", "places": [{key: place[key] for key in ("file", "line", "word")}
                                           for place in PLACES[:performance.MAX_PLACES]]}})
        self.assertEqual((performance.MAX_PLACES, len(script.runs)), (5, 1))  # nothing is run after it
        # A build the compiler named no place for says that alone.
        script = Built({}, unbuilt={"calibration": {"status": "failed", "places": []}}, calibration={})
        self.assertEqual(self.measure(script, calls={}, calibrate=True)["build"], {"status": "failed"})

    def test_a_build_that_runs_out_of_its_own_time_says_its_limit_and_one_the_batch_ends_says_nothing_of_the_file(self):
        script = Built({}, unbuilt={"calibration": {"status": "timed_out", "limit": 1800}}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        self.assertEqual((found["reason"], found["build"], found["cases"]),
                         ("build_failed_on_original", {"status": "timed_out", "limit": 1800}, {}))
        # The batch's time ended in the build: the file is tried again where there is time, as a run is.
        script = Built({}, unbuilt={"calibration": {"status": "timed_out", "limit": 3}}, calibration={}, time_ends_after=1)
        self.assertEqual(self.measure(script, calls={}, calibrate=True, seconds=5),
                         {"reason": "budget_exhausted", "run_seconds": 0.0, "cases": {}})
        for arm in ("original_again", "candidate"):
            script = Built({"bench_a": measure.flat()}, unbuilt={arm: {"status": "timed_out", "limit": 3}},
                           time_ends_after=2 if arm == "original_again" else 3)
            self.assertEqual(self.measure(script, seconds=5), {"reason": "budget_exhausted", "run_seconds": 2.0, "cases": {}}, arm)

    def test_a_toolchain_that_is_not_there_leaves_the_file_untried_and_is_no_fault_of_it(self):
        script = Built({}, unbuilt={"calibration": {"status": "unavailable", "missing": ["cc", "c++"]}}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        self.assertEqual(found, {"reason": "trial_unavailable", "run_seconds": 0.0, "cases": {}, "build": {"status": "unavailable"}})

    def test_an_original_arm_without_a_program_says_nothing_about_the_candidate(self):
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        for status in ("failed", "timed_out", "unavailable"):
            for arm, runs in (("original", 1), ("original_again", 2)):
                script = Built(both, unbuilt={arm: {"status": status}})
                found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"))["cases"]
                # Every function of the file: none of them ran there, whichever was next.
                self.assertEqual(found, {name: {"status": "original_failed", "calls": 4} for name in both}, (status, arm))
                self.assertEqual(len(script.order()), runs)  # the measurement ends with that arm
        # Also where the build stops giving a program in a later round (a file the first rounds' runs changed).
        script = Built(both, unbuilt={"original": {"status": "failed"}}, unbuilt_from=1)
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found, {name: {"status": "original_failed", "calls": 4} for name in both})

    def test_a_candidate_that_does_not_build_is_an_error_of_every_function_that_says_why(self):
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        case = {"function": "bench_a", "criterion": True, "calls": 4}
        for status, word in (("failed", "build_failed"), ("timed_out", "build_timed_out")):
            script = Built(both, unbuilt={"candidate": {"status": status, "places": PLACES, "limit": 30}})
            found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a",))["cases"]
            # A word of the form an author is told, never the compiler's sentence; also of a function that decides nothing.
            self.assertEqual(found, {name: {"status": "error", "calls": 4, "error_type": word} for name in both}, status)
            self.assertEqual(script.order(), ["original", "original_again", "candidate"])  # one round showed it
            # Such a criterion fails the comparison: it is no benchmark that could not be decided.
            self.assertEqual(performance._timed(case, {"reason": None, "cases": found}), {"status": "error", "error_type": word})
        # The two are a candidate's own: its source does not compile, or its build does not end.
        self.assertEqual(performance._BUILD_ERRORS, {"failed": "build_failed", "timed_out": "build_timed_out"})

    def test_a_toolchain_that_is_not_there_for_the_judged_arm_decides_nothing_of_it(self):
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        script = Built(both, unbuilt={"candidate": {"status": "unavailable", "missing": ["c++"]}})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a",))["cases"]
        # No program of that arm, and no doing of that arm's code (a program of the build that could not be
        # started under the node's load): no function is an error for it, as none is on an arm of the original.
        self.assertEqual(found, {name: {"status": "toolchain_unavailable", "calls": 4} for name in both})
        self.assertEqual((performance.NO_TOOLCHAIN, script.order()), ("toolchain_unavailable", ["original", "original_again", "candidate"]))
        # A comparison: the criterion is undecided, with the word; no repair is asked for it.
        case = {"function": "bench_a", "criterion": True, "calls": 4}
        self.assertEqual(performance._timed(case, {"reason": None, "cases": found}),
                         {"status": "inconclusive", "reason": "toolchain_unavailable"})
        self.assertEqual(performance._timed({**case, "criterion": False}, {"reason": None, "cases": found}), {"status": "not_measured"})
        # A trial, whose judged arm is the original with the leaf slowed: the trial could not be made, which is
        # said in the words it has on the original, and not as a function that fails when its leaf is slowed.
        script = Built(both, unbuilt={"candidate": {"status": "unavailable"}}, slowed=["lib/core.c"])
        found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c"], confirm=False)["cases"]
        self.assertEqual(performance._criterion(found["bench_a"], None), {"criterion": False, "reason": "trial_unavailable", "calls": 4})

    def test_a_slowed_arm_whose_build_compiled_none_of_the_leafs_units_without_optimisation_shows_nothing(self):
        both = {"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=3.0)}
        for slowed in (None, [], ["lib/other.c"]):  # the build says nothing of it, or names another leaf's file alone
            script = Built(both, slowed=slowed)
            found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c"], confirm=False)
            # A time measured there would be the original's a third time: no function is a criterion by it.
            self.assertEqual(found["cases"], {name: {"status": "no_own_compile_unit", "calls": 4} for name in both}, slowed)
            self.assertEqual(script.order(), ["original", "original_again", "candidate"])
        # As a trial reads it: the reason of each function, with the sentence of a compiled leaf.
        case = performance._criterion({"status": "no_own_compile_unit", "calls": 4}, None)
        self.assertEqual(case, {"criterion": False, "reason": "no_own_compile_unit", "calls": 4})
        # The check that names no unit at all (a caller that did not say them) is read the same way.
        script = Built(both, slowed=["lib/core.c"])
        found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, confirm=False)
        self.assertEqual({item["status"] for item in found["cases"].values()}, {"no_own_compile_unit"})

    def test_a_slowed_arm_that_compiled_a_unit_of_the_leaf_without_optimisation_is_measured(self):
        script = Built({"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=1.02)},
                       slowed=["lib/core.c", "lib/other.c"])
        found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c", "lib/more.c"],
                             confirm=False)["cases"]
        self.assertEqual({name: item["status"] for name, item in found.items()}, {"bench_a": "measured", "bench_b": "measured"})
        self.assertEqual((performance._criterion(found["bench_a"], None)["criterion"],
                          performance._criterion(found["bench_b"], None)["reason"]), (True, "slowdown_not_detected"))
        # The rule is the trial's: a candidate's arm is measured whatever its build says it slowed.
        script = Built({"bench_a": measure.flat()})
        self.assertEqual(self.measure(script, units=["lib/core.c"])["cases"]["bench_a"]["status"], "measured")
        # And a file the one command starts is slowed by a factor, as it always was: no build says anything of it.
        script = measure.Script({"bench_a": measure.flat(candidate=3.0)})
        found = self.measure(script, slowed=1.0, confirm=False, check=measure.CHECK)["cases"]["bench_a"]
        self.assertEqual(found["status"], "measured")

    def test_the_arm_built_without_optimisation_may_run_twenty_times_as_long_as_the_original(self):
        def limits(duration, limit=50, seconds=10 ** 6, **more):
            script = Built({"bench_a": measure.flat()}, duration=duration, slowed=["lib/core.c"])
            self.measure(script, limit=limit, slowed=1.0, units=["lib/core.c"], confirm=False, seconds=seconds, **more)
            return {arm: limit for arm, _, limit in script.runs}
        self.assertEqual(performance.UNOPTIMISED_TIMES, 20)
        # No factor says how much longer such a run takes: twenty times the original's run and ten seconds,
        self.assertEqual(limits(4.0), {"original": 50, "original_again": 50, "candidate": 90.0})
        # never less than an original's own limit, never more than any candidate's longest, and within the batch's time.
        self.assertEqual(limits(1.0)["candidate"], 50)
        self.assertEqual(limits(1000.0)["candidate"], core.MAX_CANDIDATE_TIMEOUT)
        self.assertEqual(limits(4.0, seconds=70)["candidate"], 70)
        # A Python file's slowed arm keeps the limit of its factor: three times twice the run, and ten seconds.
        script = measure.Script({"bench_a": measure.flat()}, duration=20.0)
        self.measure(script, limit=50, slowed=1.0, confirm=False, check=measure.CHECK)
        self.assertEqual({arm: limit for arm, _, limit in script.runs}["candidate"], 130.0)

    def test_a_run_that_was_ended_for_a_limit_on_the_original_is_the_files_reason_with_the_limit(self):
        limit = {"kind": "processes", "allowed": 4096, "seen": 5000}
        for check, build in ((CHECK, True), (measure.CHECK, False)):  # a compiled file's run, and a Python file's
            script = Built({}, over={"calibration": limit}, calibration={}, build=build)
            # No file that fails on the original and no workload that is too slow: the step passed a limit, and which.
            self.assertEqual(self.measure(script, calls={}, calibrate=True, check=check),
                             {"reason": "over_limit", "run_seconds": 2.0, "cases": {}, "limit": limit})
            self.assertEqual(len(script.runs), 1)  # nothing is run after it
            # A result that does not say which, or says it in another form than the verifier's record: the reason alone.
            for said in (None, "processes"):
                script = Built({}, over={"calibration": said}, calibration={}, build=build)
                self.assertEqual(self.measure(script, calls={}, calibrate=True, check=check),
                                 {"reason": "over_limit", "run_seconds": 2.0, "cases": {}})
        self.assertEqual((performance.OVER_LIMIT, core.OVER_LIMIT, performance.reason_class("over_limit")),
                         ("over_limit", "limit_exceeded", "not_measured"))
        self.assertIn("over_limit", performance.NOT_MEASURED)

    def test_a_run_that_was_ended_for_a_limit_in_a_measurement_ends_the_file_in_that_arm(self):
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        limit = {"kind": "memory", "allowed": 1024, "seen": 2048}
        for check, build in ((CHECK, True), (measure.CHECK, False)):
            for arm, runs in (("original", 1), ("original_again", 2)):
                script = Built(both, over={arm: limit}, build=build)
                found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a", "bench_b"), check=check)["cases"]
                # No function of the file ran to its end there: none of them says anything about the candidate.
                self.assertEqual(found, {name: {"status": "original_failed", "calls": 4} for name in both}, (arm, build))
                self.assertEqual(len(script.order()), runs)
            script = Built(both, over={"candidate": limit}, build=build)
            found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a",), check=check)["cases"]
            # On the judged arm too a limit of the step decides nothing of the code: no function is an error for
            # it, each says which limit ended the run, and no criterion fails or passes. For a file the one
            # command starts as for a compiled one.
            self.assertEqual(found, {name: {"status": "over_limit", "calls": 4, "limit": limit} for name in both}, build)
            self.assertEqual(script.order(), ["original", "original_again", "candidate"])  # one round showed it
            self.assertEqual(performance._timed({"function": "bench_a", "criterion": True, "calls": 4}, {"reason": None, "cases": found}),
                             {"status": "inconclusive", "reason": "over_limit", "limit": limit})
            # A result that does not say which limit: the status alone.
            script = Built(both, over={"candidate": None}, build=build)
            found = self.measure(script, functions=("bench_a", "bench_b"), check=check)["cases"]
            self.assertEqual(found, {name: {"status": "over_limit", "calls": 4} for name in both}, build)
            self.assertEqual(performance._timed({"function": "bench_a", "criterion": True, "calls": 4}, {"reason": None, "cases": found}),
                             {"status": "inconclusive", "reason": "over_limit"})
        # In whatever round, as a function that raises: a later run that passes the limit is no measurement either.
        script = Built(both, over={"candidate": limit}, unbuilt_from=1)
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual({item["status"] for item in found.values()}, {"over_limit"})
        # The slowed arm of a trial that passes it: the reason is the limit, with which, and no failure of the function.
        script = Built(both, over={"candidate": limit}, slowed=["lib/core.c"])
        found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c"], confirm=False)["cases"]
        self.assertEqual(performance._criterion(found["bench_a"], None),
                         {"criterion": False, "reason": "over_limit", "calls": 4, "limit": limit})

    def test_a_slowed_arm_that_does_not_build_shows_that_the_leaf_cannot_be_slowed(self):
        both = {"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=3.0)}
        places = [{"file": "lib/core.c", "line": 12, "word": "undefined reference to `core_step'"}]
        for build, kept in (({"status": "failed", "places": places}, {"status": "failed", "places": places}),
                            ({"status": "timed_out", "limit": 1800}, {"status": "timed_out", "limit": 1800})):
            script = Built(both, unbuilt={"candidate": build}, slowed=["lib/core.c"])
            found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c"], confirm=False)["cases"]
            # The original with the leaf slowed gives no program (a leaf that links only as the project builds
            # it): the slowdown cannot be applied. No function failed, and nothing is wrong with the file.
            self.assertEqual(found, {name: {"status": "slowed_build_failed", "calls": 4, "build": kept} for name in both}, build)
            self.assertEqual(script.order(), ["original", "original_again", "candidate"])
            case = performance._criterion(found["bench_a"], None)
            self.assertEqual(case, {"criterion": False, "reason": "slowed_build_failed", "calls": 4, "build": kept})
        # A reason of the kind that a job has no way to measure: nothing a designer can change, and no gap.
        self.assertEqual((performance.SLOWED_NOT_BUILT, performance.reason_class("slowed_build_failed")),
                         ("slowed_build_failed", "cannot_measure"))
        self.assertIn("slowed_build_failed", performance.CANNOT_MEASURE)
        self.assertIn("slowed_build_failed", performance.NOT_MEASURED)
        # A candidate's arm that does not build is the candidate's own, as it was: the rule is the trial's.
        script = Built(both, unbuilt={"candidate": {"status": "failed", "places": places}})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual({item["status"] for item in found.values()}, {"error"})

    def test_a_build_that_a_limit_of_the_step_ended_says_the_limit_on_every_arm(self):
        over, limit = {"kind": "processes", "allowed": 20, "seen": 62}, {"kind": "processes", "allowed": 20, "seen": 62, "step": "build"}
        ended = {"status": "unavailable", "error": "a program of the build was ended for its limit of processes", "over_limit": over}
        # At the first run on the original: no toolchain is missing and no compiler refused the file. The file's
        # reason is the limit, with which and that it was a program of the build.
        script = Built({}, unbuilt={"calibration": ended}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        self.assertEqual(found, {"reason": "over_limit", "run_seconds": 0.0, "cases": {}, "limit": limit})
        # A toolchain that is not there stays that.
        script = Built({}, unbuilt={"calibration": {"status": "unavailable", "missing": ["cmake"]}}, calibration={})
        self.assertEqual(self.measure(script, calls={}, calibrate=True)["reason"], "trial_unavailable")
        # What the verifier's record says in another form than its own is no limit: the build was not there.
        for said in ("processes", ["processes"], None):
            script = Built({}, unbuilt={"calibration": {"status": "unavailable", "over_limit": said}}, calibration={})
            self.assertEqual(self.measure(script, calls={}, calibrate=True)["reason"], "trial_unavailable", said)
        # In a measurement, on the judged arm: undecided, with the limit, in a comparison and in a trial.
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        script = Built(both, unbuilt={"candidate": ended})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found, {name: {"status": "over_limit", "calls": 4, "limit": limit} for name in both})
        self.assertEqual(performance._timed({"function": "bench_a", "criterion": True, "calls": 4}, {"reason": None, "cases": found}),
                         {"status": "inconclusive", "reason": "over_limit", "limit": limit})
        script = Built(both, unbuilt={"candidate": ended}, slowed=["lib/core.c"])
        found = self.measure(script, functions=("bench_a", "bench_b"), slowed=1.0, units=["lib/core.c"], confirm=False)["cases"]
        self.assertEqual(performance._criterion(found["bench_a"], None),
                         {"criterion": False, "reason": "over_limit", "calls": 4, "limit": limit})
        # On an arm of the original it is what any build without a program is there.
        script = Built(both, unbuilt={"original_again": ended})
        found = self.measure(script, functions=("bench_a", "bench_b"))["cases"]
        self.assertEqual(found, {name: {"status": "original_failed", "calls": 4} for name in both})
        # Its designer's line says that a program of the build was ended, not that the file's run was.
        case = {"function": "bench_a", "reason": "over_limit", "language": "cpp", "limit": limit}
        self.assertEqual(performance.explained(case, QUICK),
                         "bench_a: over_limit: a program of the file's build was ended for a limit of a step (it had 62 processes "
                         "and threads; 20 are allowed), so the file was not tried. No toolchain is missing and no compiler refused "
                         "the file: what is built with it starts more processes or holds more memory at once than a step may.")
        self.assertIn("the file's run on the original was ended for a limit of a benchmark's run",
                      performance.explained({**case, "limit": {key: value for key, value in limit.items() if key != "step"}}, QUICK))

    def test_a_candidate_whose_build_failed_keeps_what_its_author_may_be_told(self):
        both = {"bench_a": measure.flat(), "bench_b": measure.flat()}
        errors = [{"type": "CompileError", "origin": "candidate", "where": "lib/core.c:19"},
                  {"type": "CompileError", "origin": "verifier"}, {"type": "CompileError", "origin": "verifier"},
                  {"type": "LinkError", "origin": "other", "undefined_references": 3}]
        told = {"places": [{"where": "lib/core.c:19", "type": "error"}], "benchmark_places": 2, "undefined_references": 3}
        script = Built(both, unbuilt={"candidate": {"status": "failed", "places": PLACES, "result": {"output_errors": errors}}})
        found = self.measure(script, functions=("bench_a", "bench_b"), decisive=("bench_a",))["cases"]
        # The candidate's own places (file:line, no word of the compiler), how many places lie in the benchmark's
        # own files, how many lines of the linker said that a name is defined nowhere.
        self.assertEqual(found, {name: {"status": "error", "calls": 4, "error_type": "build_failed", "build_told": told} for name in both})
        case = {"function": "bench_a", "criterion": True, "calls": 4}
        self.assertEqual(performance._timed(case, {"reason": None, "cases": found}),
                         {"status": "error", "error_type": "build_failed", "build_told": told})
        # Read from the result alone: nothing where it says nothing, at most five places of the candidate's, and
        # the count of undefined names only where there is one.
        said = performance._author_told
        self.assertEqual((said({}), said({"output_errors": []}), said({"output_errors": ["no record", {"type": "CompileError", "origin": "other"}]})),
                         ({}, {}, {}))
        many = [{"type": "CompileError", "origin": "candidate", "where": "lib/core.c:%d" % line} for line in range(1, 9)]
        self.assertEqual(said({"output_errors": [*many, {"origin": "candidate", "where": 7}]}),
                         {"build_told": {"places": [{"where": "lib/core.c:%d" % line, "type": "error"} for line in range(1, 6)],
                                         "benchmark_places": 0}})
        self.assertEqual(said({"output_errors": [{"type": "LinkError", "origin": "other", "undefined_references": 2}]}),
                         {"build_told": {"places": [], "benchmark_places": 0, "undefined_references": 2}})
        self.assertEqual(said({"output_errors": [{"type": "CompileError", "origin": "verifier"}]}),
                         {"build_told": {"places": [], "benchmark_places": 1}})
        # A place in the benchmark's own file is counted and never shown, whatever the result says of where it is.
        self.assertEqual(said({"output_errors": [{"type": "CompileError", "origin": "verifier", "where": PATH + ":4"},
                                                 {"type": "CompileError", "origin": "other", "where": "/usr/include/stdio.h:9"}]}),
                         {"build_told": {"places": [], "benchmark_places": 1}})
        # A build that did not end in its time has no place, and neither arm of the original says anything of it.
        script = Built(both, unbuilt={"candidate": {"status": "timed_out", "limit": 30, "result": {"output_errors": errors}}})
        self.assertEqual(self.measure(script, functions=("bench_a",))["cases"]["bench_a"]["build_told"], told)
        script = Built(both, unbuilt={"original": {"status": "failed", "result": {"output_errors": errors}}})
        self.assertEqual(self.measure(script, functions=("bench_a",))["cases"], {"bench_a": {"status": "original_failed", "calls": 4}})

    def test_a_build_that_named_no_place_keeps_what_the_toolkit_said_of_the_tree(self):
        said = "the build shell names the target toy, which the project does not define"
        script = Built({}, unbuilt={"calibration": {"status": "failed", "places": [], "error": said}}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        self.assertEqual((found["reason"], found["build"]), ("build_failed_on_original", {"status": "failed", "error": said}))
        # A build with places keeps them and not the sentence; a long sentence is cut.
        script = Built({}, unbuilt={"calibration": {"status": "failed", "places": PLACES[:1], "error": said}}, calibration={})
        self.assertEqual(sorted(self.measure(script, calls={}, calibrate=True)["build"]), ["places", "status"])
        script = Built({}, unbuilt={"calibration": {"status": "failed", "error": "x" * 500}}, calibration={})
        self.assertEqual(self.measure(script, calls={}, calibrate=True)["build"]["error"], "x" * 400)
        self.assertEqual(performance.MAX_BUILD_SAID, 400)
        # The designer's line shows it where there is no place.
        case = {"function": "bench_a", "reason": "build_failed_on_original", "language": "cpp", "build": found["build"]}
        self.assertEqual(performance.explained(case, QUICK),
                         "bench_a: build_failed_on_original: the file did not build against the original: " + said + ". A benchmark "
                         "file may include or import only what the project's public interface and the language's standard library give.")

    def test_a_build_that_named_no_place_and_no_sentence_keeps_the_end_of_what_it_printed(self):
        # A toolchain that cannot choose a compiler in the home directory a confined check has says so in what
        # the build prints, and nowhere else: the verifier's record keeps the end of it.
        printed = "error: rustup could not choose a version of cargo to run, because one wasn't specified explicitly"
        script = Built({}, unbuilt={"calibration": {"status": "failed", "places": [], "said": printed}}, calibration={})
        found = self.measure(script, calls={}, calibrate=True)
        self.assertEqual((found["reason"], found["build"]), ("build_failed_on_original", {"status": "failed", "said": printed}))
        # The end of a long output; the toolkit's own sentence before it, and the places before both.
        script = Built({}, unbuilt={"calibration": {"status": "failed", "said": "a" * 300 + "b" * 400}}, calibration={})
        self.assertEqual(self.measure(script, calls={}, calibrate=True)["build"], {"status": "failed", "said": "b" * 400})
        script = Built({}, unbuilt={"calibration": {"status": "failed", "said": printed, "error": "the shell names no target"}}, calibration={})
        self.assertEqual(self.measure(script, calls={}, calibrate=True)["build"], {"status": "failed", "error": "the shell names no target"})
        script = Built({}, unbuilt={"calibration": {"status": "failed", "said": printed, "places": PLACES[:1]}}, calibration={})
        self.assertEqual(sorted(self.measure(script, calls={}, calibrate=True)["build"]), ["places", "status"])
        # The designer's line shows it, so that a record that said "failed" and nothing else says what failed.
        case = {"function": "bench_a", "reason": "build_failed_on_original", "language": "rust", "build": found["build"]}
        self.assertEqual(performance.explained(case, QUICK),
                         "bench_a: build_failed_on_original: the file did not build against the original: the build ended with: "
                         + printed + ". A benchmark file may include or import only what the project's public interface and the "
                         "language's standard library give.")

    def test_the_first_run_asks_the_runner_for_the_sample_of_the_files_generator(self):
        usual = {"bench_a": {"name": "bench_a", "calls": 3, "seconds": [0.01] * 3}}
        # A built file's workloads are called so often that their timed calls take about half a second; a file
        # the one command starts has the sample it always had.
        for check, build, sample in ((CHECK, True, 0.5), (GO_CHECK, True, 0.5), (RUST_CHECK, True, 0.5), (measure.CHECK, False, 0.2)):
            script = Built({"bench_a": measure.flat()}, calibration=usual, build=build)
            self.measure(script, calls={}, calibrate=True, check=check)
            arm, options, _ = script.runs[0]
            self.assertEqual((arm, options), ("original", {"calls": None, "sample_seconds": sample,
                                                           "max_call_seconds": performance.MAX_CALL_SECONDS}), sample)

    def test_the_batchs_end_ends_a_build_too(self):
        script = Built({"bench_a": measure.flat()}, calibration={"bench_a": {"name": "bench_a", "calls": 3, "seconds": [0.01] * 3}})
        self.measure(script, calls={}, calibrate=True, seconds=1234)
        # Every run's check carries the moment the batch ends at, which the verifier holds a build to.
        self.assertEqual({item.get("_until") for item in script.checks}, {1234})
        self.assertEqual(len(script.checks), 1 + 9)
        # A file the one command starts is run with the check it always had.
        seen = []

        def run(tree, check, options, limit):
            seen.append(check)
            return measure.Script({"bench_a": measure.flat()})(tree, check, options, limit)
        with patch.object(performance, "_run", run), patch.object(performance.time, "monotonic", lambda: 0.0):
            performance._time_file(measure.ARMS, measure.CHECK, ["bench_a"], {"bench_a": 4}, measure.SETTINGS, 1234, 60, False,
                                   set(), False)
        self.assertEqual([key for item in seen for key in item if key == "_until"], [])


class Counting(Built):
    """Built for a check whose slowdown keeps counts. A run that is asked for them (its option ``counts``) is no
    measuring run: it is kept apart (``counting``: the arm, the run's check, its options, its limit and how many
    measuring runs were made before it) and gives ``counted[function]`` as what the program counted (a function
    that is not named there: two calls into the leaf's files), with the function's time for its one call.
    ``changed``: function -> what that run's result and report are made into. The clock counts these runs too."""

    def __init__(self, times, counted=None, changed=None, **more):
        super().__init__(times, **more)
        self.counted, self.changed, self.counting = counted or {}, changed or {}, []

    def now(self):
        made = len(self.runs) + len(self.counting)
        return 0.0 if self.time_ends_after is None or made < self.time_ends_after else 1e9

    def __call__(self, tree, check, options, limit, side="original"):
        if not options.get("counts"):
            return super().__call__(tree, check, options, limit, side)
        arm, (name,) = Path(tree).name, options["only"]
        self.counting.append((arm, check, options, limit, len(self.runs)))
        result = {"status": "passed", "duration_seconds": self.duration, **self.built(arm),
                  "counted": self.counted.get(name, counted(2))}
        report = {"loaded": True, "complete": True, "error": None, "cases": {name: {
            "name": name, "calls": 1, "seconds": [1.0], "processor_seconds": [1.0]}}}
        return self.changed[name](result, report) if name in self.changed else (result, report)


class Marking(Counting):
    """Counting for a trial whose arms of the original carry marks while a file is tried (_time_file's ``marks``).
    The run that calibrates the marked original (no calls given, the functions to measure named) is no measuring
    run either: it is kept apart (``marked``: the arm, the run's check, its options, its limit) and reports of
    each function it is asked ``trial_calls[function]`` calls (not named there: 2), after ``marked_seconds``.
    ``remarked``: what that run's result and report are made into. The first run, of the original as it is,
    reports ``calibration``: unless given, 12 calls for every function of ``times``, the first of three hundredths
    of a second and the others of one.
    ``raises``: the number of the measuring run that raises an error of the verifier's."""

    def __init__(self, times, trial_calls=None, marked_seconds=7.0, remarked=None, calibration=None, raises=None, **more):
        usual = {name: {"name": name, "calls": 12, "seconds": [0.03] + [0.01] * 11, "processor_seconds": [0.03] + [0.01] * 11,
                        "first_seconds": 0.03} for name in times}
        super().__init__(times, calibration=usual if calibration is None else calibration, **more)
        self.trial_calls, self.marked_seconds, self.remarked, self.raises, self.marked = trial_calls or {}, marked_seconds, remarked, raises, []

    def made(self):
        return len(self.runs) + len(self.counting) + len(self.marked)

    def now(self):
        return 0.0 if self.time_ends_after is None or self.made() < self.time_ends_after else 1e9

    def __call__(self, tree, check, options, limit, side="original"):
        if options.get("calls") is not None or "only" not in options:
            if self.raises is not None and options.get("calls") is not None and len(self.order()) == self.raises:
                raise RuntimeError("the verifier could not start the run")
            return super().__call__(tree, check, options, limit, side)
        arm = Path(tree).name
        self.marked.append((arm, check, options, limit))
        result = {"status": "passed", "duration_seconds": self.marked_seconds, **self.built(arm)}
        report = {"loaded": True, "complete": True, "error": None, "cases": {name: {
            "name": name, "calls": self.trial_calls.get(name, 2), "seconds": [0.5] * self.trial_calls.get(name, 2),
            "processor_seconds": [0.5] * self.trial_calls.get(name, 2)} for name in options["only"]}}
        return self.remarked(result, report) if self.remarked else (result, report)


class Marks:
    """In the place of what marks a trial's two arms of the original (benchmark_generators.Marked): every call is
    kept with how many runs the script had made by then. ``refuses``: what ``on`` returns; ``fails``, ``off_fails``:
    what ``on`` and ``off`` raise."""
    run_times, max_call_seconds = 200, 60.0

    def __init__(self, script, refuses=None, fails=None, off_fails=None):
        self.script, self.refuses, self.fails, self.off_fails, self.calls = script, refuses, fails, off_fails, []

    def on(self):
        self.calls.append(("on", self.script.made()))
        if self.fails is not None:
            raise self.fails
        return self.refuses

    def off(self):
        self.calls.append(("off", self.script.made()))
        if self.off_fails is not None:
            raise self.off_fails


class MarkedTrialTests(unittest.TestCase):
    """A trial whose arms of the original carry a slowdown's marks, which cost at every call into the leaf's files
    (performance._time_file with ``marks`` and the runs' results given): the contract is calibrated on the
    original as it is, the trial's arms by one run of the marked original, and the marks are taken off again."""
    TIMES = {"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=3.0)}
    UNITS = ["core/sum.go"]
    PLAIN = {"calls": None, "sample_seconds": performance.BUILT_SAMPLE_SECONDS, "max_call_seconds": performance.MAX_CALL_SECONDS}

    def measure(self, script, marks="usual", functions=("bench_a", "bench_b"), calibrate=True, slowed=1.0, seconds=3600, limit=60,
                check=GO_CHECK, device=None):
        marks = Marks(script) if marks == "usual" else marks
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            answer = performance._time_file(measure.ARMS, {**check, "_units": list(self.UNITS)}, list(functions),
                                            {} if calibrate else {name: 4 for name in functions}, measure.SETTINGS, seconds, limit,
                                            calibrate, set(functions), False, slowed=slowed, device=device, marks=marks)
        return answer, marks

    def script(self, **more):
        return Marking(self.TIMES, slowed=self.UNITS, **more)

    def limits(self, script):
        """What each arm's measuring runs were allowed."""
        return {arm: limit for arm, options, limit in script.runs if options.get("calls") is not None}

    def test_the_contract_is_calibrated_on_the_original_as_it_is_and_the_trials_arms_by_one_run_of_the_marked_original(self):
        script = self.script(trial_calls={"bench_a": 3, "bench_b": 5}, duration=20.0, marked_seconds=30.0)
        answer, marks = self.measure(script, limit=50, device="gpu", seconds=10 ** 6)
        # The first run, on the original as the project builds it: the rule for a call that is too long, the calls
        # and the time of a run are the plain program's, which every comparison runs.
        first, on_device = script.runs[0], {"device": "gpu"}
        self.assertEqual(first, ("original", {**self.PLAIN, **on_device}, 50))
        # Then the marks are put on, and one run of the marked original fixes the trial's own calls: the functions
        # that are left to measure, a call may take what a marked call may, and the run that many times the plain one's.
        (arm, check, options, limit), = script.marked
        self.assertEqual((arm, options, limit, check["_units"], check["_until"]),
                         ("original", {"calls": None, "only": ["bench_a", "bench_b"], "sample_seconds": performance.BUILT_SAMPLE_SECONDS,
                                       "max_call_seconds": 60.0, **on_device}, 200 * 20.0 + 10, self.UNITS, 10 ** 6))
        self.assertEqual((performance.MARKED_RUN_TIMES, performance.MARKED_CALL_SECONDS), (200, 60.0))
        # The measurement runs every arm with the trial's calls, and the marks are taken off when the file is
        # done: after the measuring runs and the two that are asked for the counts.
        measuring = script.runs[1:]
        self.assertEqual({(arm, tuple(sorted(options["calls"].items()))) for arm, options, _ in measuring},
                         {(arm, (("bench_a", 3), ("bench_b", 5))) for arm in performance.ARMS})
        self.assertEqual((marks.calls, len(measuring), len(script.counting)), ([("on", 1), ("off", 1 + 1 + 15 + 2)], 15, 2))
        # What a run of a marked arm of the original may take is held against the marked run: three times that and
        # ten seconds; the slowed arm twenty times an original's run.
        self.assertEqual(self.limits(script), {"original": 100.0, "original_again": 100.0, "candidate": 410.0})
        # The record of a function: the plain calls and what one plain call took, beside the trial's own calls.
        for name, calls in (("bench_a", 3), ("bench_b", 5)):
            found = answer["cases"][name]
            self.assertEqual((found["status"], found["calls"], found["trial_calls"], found["original_seconds"]), ("measured", 12, calls, 0.01))
            self.assertEqual(found["first"]["seconds"]["original"], 1.0)  # (what a marked call took in the measurement)
            # The contract's numbers are the plain program's.
            case = performance._criterion(found, None)
            self.assertEqual((case["criterion"], case["calls"], case["original_seconds"], case["slowed_percent"]), (True, 12, 0.01, 200.0))
        # The file says what its plain run took, as every file, and what the marked run took.
        self.assertEqual((answer["reason"], answer["run_seconds"], answer["marked_seconds"]), (None, 20.0, 30.0))

    def test_what_the_marked_run_may_take_and_what_it_allows_the_arms(self):
        def allowed(seconds=10 ** 6, limit=50, **more):
            script = self.script(**more)
            self.measure(script, limit=limit, seconds=seconds)
            return script.marked[0][3], self.limits(script)["original"], self.limits(script)["candidate"]
        # The marked run: two hundred times the plain run and ten seconds, a plain run counted as a second at least,
        # never more than any candidate's longest, and within the batch's time.
        self.assertEqual([allowed(duration=duration)[0] for duration in (4.0, 0.2, 100.0)], [810.0, 210.0, core.MAX_CANDIDATE_TIMEOUT])
        self.assertEqual(allowed(duration=4.0, seconds=300)[0], 300)
        # An arm of the original in the measurement: three times the marked run and ten seconds, never less than
        # an original's own limit and never more than any candidate's longest.
        self.assertEqual([allowed(marked_seconds=took)[1] for took in (30.0, 1.0, 6000.0)], [100.0, 50, core.MAX_CANDIDATE_TIMEOUT])
        # The slowed arm: never less than what an arm of the marked original may take (its runs here take 2 seconds).
        self.assertEqual([allowed(marked_seconds=took)[2] for took in (30.0, 1.0)], [100.0, 50])
        # A marked run that does not say what it took: the arms keep an original's own limit, and the file says
        # nothing of it.
        script = self.script(remarked=lambda result, report: ({**result, "duration_seconds": None}, report))
        answer, _ = self.measure(script, limit=50)
        self.assertEqual((self.limits(script)["original"], "marked_seconds" in answer, answer["cases"]["bench_a"]["trial_calls"]),
                         (50, False, 2))

    def test_a_workload_that_is_too_slow_only_with_the_marks_says_so_and_one_that_fails_only_with_them_is_not_measured(self):
        def marked(remarked, **more):
            script = self.script(remarked=remarked, **more)
            answer, marks = self.measure(script)
            return answer, script, marks
        nothing = {"loaded": False, "complete": False, "error": None, "cases": {}}
        # The marked run did not end in its time: no trial of the file would, and every function says what
        # the marks cost. Nothing is measured, and the marks are taken off.
        answer, script, marks = marked(lambda result, report: ({**result, "status": "timed_out"}, nothing))
        self.assertEqual(answer, {"reason": None, "run_seconds": 2.0, "cases": {
            name: {"status": "too_slow", "calls": 12, "marked": True} for name in self.TIMES}})
        self.assertEqual((len(script.runs), script.counting, marks.calls), (1, [], [("on", 1), ("off", 2)]))
        # A marked run that gives no report: the original ran as it is and does not with the marks, so nothing
        # is wrong with the file, and nothing of it is measured.
        for why, change in (
                ("the marked build gave no program", lambda result, report: unbuilt("failed")),
                # (a build that ran out of its own time ran no workload: no call of it was too slow)
                ("the marked build ran out of its own time", lambda result, report: unbuilt("timed_out", limit=1800)),
                ("the toolchain was not there for the marked build", lambda result, report: unbuilt("unavailable")),
                ("its runtime was not the audited one", lambda result, report: ({**result, "status": "runtime_violation"}, report)),
                ("its runtime audit failed", lambda result, report: ({**result, "status": "runtime_audit_failed"}, report)),
                ("it was ended for a limit of a step", lambda result, report: ({**result, "status": core.OVER_LIMIT}, report)),
                ("the file did not load", lambda result, report: ({**result, "status": "failed"}, nothing))):
            answer, script, marks = marked(change)
            self.assertEqual(answer["cases"], {name: {"status": "original_failed", "calls": 12} for name in self.TIMES}, why)
            self.assertEqual((answer["reason"], "marked_seconds" in answer, len(script.runs), marks.calls),
                             (None, False, 1, [("on", 1), ("off", 2)]), why)
        # One function: its marked call takes longer than a marked call may, it fails with the marks, or the marked
        # run does not report it. The function beside it is measured.
        slow = {"name": "bench_a", "too_slow": 61.23456}
        for why, case, expected in (
                ("too slow", slow, {"status": "too_slow", "calls": 12, "call_seconds": 61.235, "marked": True}),
                ("an error", {"name": "bench_a", "error": {"type": "panic", "importing": False}}, {"status": "original_failed", "calls": 12}),
                ("not reported", None, {"status": "original_failed", "calls": 12})):
            answer, script, marks = marked(lambda result, report: (result, {**report, "cases": {
                **{name: item for name, item in report["cases"].items() if name != "bench_a"},
                **({"bench_a": case} if case else {})}}))
            self.assertEqual(answer["cases"]["bench_a"], expected, why)
            self.assertEqual((answer["cases"]["bench_b"]["status"], answer["cases"]["bench_b"]["trial_calls"], answer["marked_seconds"]),
                             ("measured", 2, 7.0), why)
            self.assertEqual(script.asked(), [["bench_b"]] * 15, why)  # the measurement is of the other alone
            self.assertEqual([options["only"] for _, _, options, _, _ in script.counting], [["bench_b"]], why)
        # A marked run that ended in failure after it reported every function's calls: they are what they are.
        answer, script, marks = marked(lambda result, report: ({**result, "status": "failed"}, report))
        self.assertEqual([item["status"] for item in answer["cases"].values()], ["measured"] * 2)
        # As a trial reads them: a reason of every workload, with ``marked`` for the sentence of the marks.
        case = performance._criterion({"status": "too_slow", "calls": 12, "call_seconds": 61.235, "marked": True}, None)
        self.assertEqual(case, {"criterion": False, "reason": "too_slow", "calls": 12, "call_seconds": 61.235, "marked": True})
        self.assertEqual(performance._criterion({"status": "too_slow", "calls": 12, "marked": True}, None),
                         {"criterion": False, "reason": "too_slow", "calls": 12, "marked": True})
        self.assertIn("Built so, one call of this workload takes longer than 60 seconds",
                      performance.explained({"function": "bench_a", "language": "go", **case}, QUICK))

    def test_a_workload_that_is_too_slow_as_the_project_is_built_says_so_without_the_marks(self):
        usual = self.script().calibration
        # In the first run, of the original as it is: too slow by the rule of every workload, not reported, an error.
        calibration = {"bench_a": {"name": "bench_a", "too_slow": 9.0}, "bench_b": usual["bench_b"]}
        script = self.script(calibration=calibration)
        answer, marks = self.measure(script)
        self.assertEqual(answer["cases"]["bench_a"], {"status": "too_slow", "call_seconds": 9.0})
        self.assertEqual(performance._criterion(answer["cases"]["bench_a"], None), {"criterion": False, "reason": "too_slow", "call_seconds": 9.0})
        # The marked run is asked for the function that is left alone.
        self.assertEqual((script.marked[0][2]["only"], answer["cases"]["bench_b"]["status"]), (["bench_b"], "measured"))
        # Where the first run leaves nothing to measure, no arm is marked and no marked run is made.
        for calibration in ({"bench_a": {"name": "bench_a", "too_slow": 9.0}}, {},
                            {name: {"name": name, "error": {"type": "panic", "importing": False}} for name in self.TIMES}):
            script = self.script(calibration=calibration)
            answer, marks = self.measure(script)
            self.assertEqual((marks.calls, script.marked, len(script.runs), {item["status"] for item in answer["cases"].values()}
                              <= {"too_slow", "not_reported", "fails_on_original"}), ([], [], 1, True), calibration)
        # So where the first run itself says why the file is not tried.
        script = Marking(self.TIMES, unbuilt={"calibration": {"status": "failed", "places": PLACES}})
        answer, marks = self.measure(script)
        self.assertEqual((answer["reason"], marks.calls, script.marked), ("build_failed_on_original", [], []))

    def test_the_marks_are_taken_off_however_the_file_ends_and_a_file_out_of_time_says_what_its_marked_run_took(self):
        out = {"reason": "budget_exhausted", "run_seconds": 2.0, "cases": {}}
        # The batch's time ended before the marked run, or in it: nothing is known of the marked arms.
        script = self.script(time_ends_after=1)
        answer, marks = self.measure(script)
        self.assertEqual((answer, script.marked, marks.calls), (out, [], [("on", 1), ("off", 1)]))
        script = self.script(time_ends_after=2, remarked=lambda result, report: ({**result, "status": "timed_out"}, report))
        answer, marks = self.measure(script)
        self.assertEqual((answer, len(script.marked), marks.calls), (out, 1, [("on", 1), ("off", 2)]))
        # It ended in the measurement: the file says what a run of its marked original took, for the next request
        # of it to a node, and the marks are off.
        script = self.script(time_ends_after=6, marked_seconds=45.0)
        answer, marks = self.measure(script)
        self.assertEqual((answer, marks.calls), ({**out, "marked_seconds": 45.0}, [("on", 1), ("off", 6)]))
        # The measurement raises: an error of the verifier is raised as it is, after the marks were taken off.
        script = self.script(raises=4)
        marks = Marks(script)
        with self.assertRaisesRegex(RuntimeError, "could not start the run"):
            self.measure(script, marks)
        self.assertEqual(marks.calls, [("on", 1), ("off", 6)])
        # Marks that cannot be taken off (the tree is gone, its marks cannot be written) change nothing of what
        # was found; any other error of it is none of the tree's and is raised.
        usual, _ = self.measure(self.script())
        for error in (OSError("the tree is gone"), ValueError("the marks of the tree cannot be read")):
            script = self.script()
            answer, marks = self.measure(script, Marks(script, off_fails=error))
            self.assertEqual((answer, [name for name, _ in marks.calls]), (usual, ["on", "off"]))
        script = self.script()
        with self.assertRaises(KeyError):
            self.measure(script, Marks(script, off_fails=KeyError("a fault of the verifier")))

    def test_an_arm_that_cannot_be_marked_leaves_the_file_unmeasured(self):
        # The three arms would differ by more than the slowdown: nothing is measured, and nothing was found wrong
        # with the file. What could be marked is unmarked again.
        for error in (OSError("no room on the device"), ValueError("the marks of the tree cannot be read")):
            script = self.script()
            answer, marks = self.measure(script, Marks(script, fails=error))
            self.assertEqual(answer, {"reason": "export_unavailable", "run_seconds": 2.0, "cases": {}}, error)
            self.assertEqual((performance.UNAVAILABLE, len(script.runs), script.marked, marks.calls),
                             ("export_unavailable", 1, [], [("on", 1), ("off", 1)]))
        # What marks the arms may say itself why the file is not measured.
        script = self.script()
        answer, marks = self.measure(script, Marks(script, refuses="checks_modified_inputs"))
        self.assertEqual((answer, len(script.runs), marks.calls),
                         ({"reason": "checks_modified_inputs", "run_seconds": 2.0, "cases": {}}, 1, [("on", 1), ("off", 1)]))
        # Any other error of marking is none of the tree's: it is raised, and the marks are taken off all the same.
        script = self.script()
        marks = Marks(script, fails=KeyError("a fault of the verifier"))
        with self.assertRaises(KeyError):
            self.measure(script, marks)
        self.assertEqual(marks.calls, [("on", 1), ("off", 1)])

    def test_no_arm_is_marked_where_the_calls_are_given_or_nothing_marks_the_arms(self):
        # A measurement whose calls are given (no calibration: every comparison): what marks the arms is not asked,
        # no marked run is made, and the functions are measured with the calls they were given.
        script = self.script()
        answer, marks = self.measure(script, calibrate=False)
        self.assertEqual((marks.calls, script.marked, {options["calls"]["bench_a"] for _, options, _ in script.runs}), ([], [], {4}))
        self.assertEqual(sorted(answer["cases"]["bench_a"]), ["calls", "first", "status"])
        # A trial that nothing marks (C and C++, a file the one command starts): calibrated by its one run, as
        # it always was, and its record has the calls of that run and no others.
        for check, build in ((CHECK, True), (measure.CHECK, False)):
            script = Marking(self.TIMES, slowed=self.UNITS, build=build)
            answer, _ = self.measure(script, None, check=check)
            found = answer["cases"]["bench_a"]
            self.assertEqual((script.marked, sorted(found), found["calls"], "marked_seconds" in answer),
                             ([], ["calls", "first", "status"], 12, False), build)
            self.assertEqual({options["calls"]["bench_a"] for _, options, _ in script.runs[1:]}, {12})
            self.assertEqual(performance._criterion(found, None)["original_seconds"], 1.0)  # of the measurement, as always
            self.assertEqual(self.limits(script)["original"], 60)


class CountsTests(unittest.TestCase):
    """Whether a measured workload of a trial ever enters its leaf, where the leaf's slowdown counts its calls
    (performance._time_file with the runs' results given): each measured function is run once more, alone, on
    the slowed arm, and one whose run counted no call into the leaf's files has ``entered`` False."""
    BOTH = {"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=3.0)}
    UNITS = ["core/sum.go"]

    def measure(self, script, functions=("bench_a", "bench_b"), check=GO_CHECK, slowed=1.0, units=UNITS, seconds=3600,
                limit=60, device=None):
        check = {**check, **({"_units": list(units)} if units is not None else {})}
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            return performance._time_file(measure.ARMS, check, list(functions), {name: 4 for name in functions},
                                          measure.SETTINGS, seconds, limit, False, set(functions), False, slowed=slowed,
                                          device=device)["cases"]

    def script(self, **more):
        return Counting(self.BOTH, slowed=self.UNITS, **more)

    def test_a_workload_whose_run_counted_no_call_into_the_leaf_never_entered_it(self):
        script = self.script(counted={"bench_b": counted(0)}, duration=4.0)
        found = self.measure(script, limit=50)
        # Decided, not measured: the function keeps its measurement, and the one that made calls says nothing new.
        self.assertIs(found["bench_b"]["entered"], False)
        self.assertNotIn("entered", found["bench_a"])
        self.assertEqual([(item["status"], item["calls"], item["first"]["slower_percent"]) for item in found.values()],
                         [("measured", 4, 200.0)] * 2)
        # After the measurement, each measured function once more: alone, called once, on the slowed arm, with the
        # counts asked for, and within what a run of that arm may take.
        self.assertEqual([(arm, check[check_executor.TREE], options, limit, before) for arm, check, options, limit, before in script.counting],
                         [("candidate", "candidate", {"calls": {"bench_a": 1}, "only": ["bench_a"], "counts": True}, 90.0, 15),
                          ("candidate", "candidate", {"calls": {"bench_b": 1}, "only": ["bench_b"], "counts": True}, 90.0, 15)])
        # The check is the one of every run of the file (the leaf's units, the moment the batch ends at).
        self.assertEqual([(check["_units"], check["_until"], check["argv"]) for _, check, _, _, _ in script.counting],
                         [(self.UNITS, 3600, GO_CHECK["argv"])] * 2)
        # No measuring run is asked for counts: the measurement is what it was.
        self.assertEqual((len(script.order()), {options.get("counts") for _, options, _ in script.runs}), (15, {None}))
        # Within the batch's time, and with the device of the file's workloads as every run has it.
        script = self.script(duration=4.0)
        self.measure(script, limit=50, seconds=70, device="gpu")
        self.assertEqual([(options, limit) for _, _, options, limit, _ in script.counting],
                         [({"calls": {name: 1}, "only": [name], "counts": True, "device": "gpu"}, 70) for name in self.BOTH])

    def test_a_run_that_says_nothing_leaves_the_function_as_its_times_have_it(self):
        usual = self.measure(self.script())
        self.assertEqual([("entered" in item, performance._criterion(item, None)["criterion"]) for item in usual.values()],
                         [(False, True)] * 2)
        none = counted(0)

        def ended(status):
            return lambda result, report: ({**result, "status": status, "counted": none}, report)
        case = {"name": "bench_b"}
        nothing = {
            "it made calls into the leaf's files": lambda result, report: ({**result, "counted": counted(3)}, report),
            "the program kept no counts": lambda result, report: ({**result, "counted": None}, report),
            "what was read is no record of counts": lambda result, report: ({**result, "counted": [0]}, report),
            "the record names no number of calls": lambda result, report: ({**result, "counted": {"below": 0}}, report),
            "the run failed": ended("failed"), "the run was stopped at its limit": ended("timed_out"),
            "the run was ended for a limit of a step": ended(core.OVER_LIMIT), "nothing was started": ended("execution_failed"),
            "the build gave no program": lambda result, report: ({**unbuilt("failed")[0], "counted": none}, report),
            # (each rule alone: a result that passed and slowed the leaf's unit, of a build that says it gave no program)
            "the build says it gave no program": lambda result, report: (
                {**result, core.BUILD: {"status": "failed", "slowed": self.UNITS}, "counted": none}, report),
            "the build slowed nothing of the leaf": lambda result, report: (
                {**result, core.BUILD: {"status": "built", "slowed": ["other/sum.go"]}, "counted": none}, report),
            "the report lacks the function": lambda result, report: ({**result, "counted": none}, {**report, "cases": {}}),
            "the function raised": lambda result, report: ({**result, "counted": none}, {**report, "cases": {
                "bench_b": {**case, "error": {"type": "panic", "importing": False}}}}),
            "the function reported no time": lambda result, report: ({**result, "counted": none}, {**report, "cases": {
                "bench_b": {**case, "too_slow": 9.0}}}),
        }
        for why, change in nothing.items():
            script = self.script(changed={"bench_b": change})
            # What the program built before the workload may have called into the leaf, a run that failed counted
            # what it reached: only a run that passed and reported the function's time shows that it never entered.
            self.assertEqual(self.measure(script), usual, why)
            self.assertEqual(len(script.counting), 2, why)  # the function behind it is asked all the same
        # The same run with nothing changed but the count: it never entered.
        script = self.script(changed={"bench_b": lambda result, report: ({**result, "counted": none}, report)})
        self.assertEqual(self.measure(script), {**usual, "bench_b": {**usual["bench_b"], "entered": False}})

    def test_no_such_run_is_made_where_nothing_can_be_counted_or_nothing_was_measured(self):
        usual, none = self.measure(self.script()), {name: counted(0) for name in self.BOTH}
        # The batch's time ended with the measurement: the functions are as their times have them.
        script = self.script(counted=none, time_ends_after=15)
        self.assertEqual((self.measure(script), script.counting), (usual, []))
        # It ended after the first of these runs: the second function is not asked.
        script = self.script(counted=none, time_ends_after=16)
        found = self.measure(script)
        self.assertEqual((found["bench_a"]["entered"], "entered" in found["bench_b"], len(script.counting)), (False, False, 1))
        # A function that was not measured (it failed with the leaf slowed) is not run again; the one behind it is.
        script = self.script(counted=none, errors={("candidate", "bench_a"): "panic"})
        found = self.measure(script)
        self.assertEqual((found["bench_a"], found["bench_b"]["entered"]), ({"status": "error", "calls": 4, "error_type": "panic"}, False))
        self.assertEqual([options["only"] for _, _, options, _, _ in script.counting], [["bench_b"]])
        # A comparison: its judged arm is a candidate, whose build marks and counts nothing.
        script = self.script(counted=none)
        found = self.measure(script, slowed=None)
        self.assertEqual((script.counting, ["entered" in item for item in found.values()]), ([], [False, False]))
        # A C/C++ file's trial (its slowdown is the compiler's: no statement runs) and a Python file's.
        script = Counting(self.BOTH, counted=none, slowed=["lib/core.c"])
        found = self.measure(script, check=CHECK, units=["lib/core.c"])
        self.assertEqual((script.counting, [item["status"] for item in found.values()]), ([], ["measured"] * 2))
        script = Counting(self.BOTH, counted=none, build=False)
        found = self.measure(script, check=measure.CHECK, units=None)
        self.assertEqual((script.counting, [item["status"] for item in found.values()]), ([], ["measured"] * 2))
        # And a Go file where the toolkit's build takes no factor: it is slowed as a C file is.
        plain = lambda tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None: None  # noqa: E731
        script = self.script(counted=none)
        with patch.object(compiled.toolkit("go"), "build", plain):
            self.measure(script)
        self.assertEqual(script.counting, [])

    def test_a_workload_that_never_entered_its_leaf_is_no_criterion_whatever_its_times_said(self):
        # Three times as long with the leaf slowed (a criterion by its times), as long as it was (the slowdown was
        # not noticed), and two runs of the original that differ by more than a measurement allows for.
        times = {"bench_a": measure.flat(candidate=3.0), "bench_b": measure.flat(candidate=1.02),
                 "bench_c": measure.flat(again=4.0, candidate=3.0)}
        for entered in (True, False):
            script = Counting(times, slowed=self.UNITS, counted={name: counted(2 if entered else 0) for name in times})
            found = self.measure(script, functions=tuple(times))
            cases = {name: performance._criterion(item, None) for name, item in found.items()}
            if entered:
                self.assertEqual([(case["criterion"], case.get("reason")) for case in cases.values()],
                                 [(True, None), (False, "slowdown_not_detected"), (False, "too_noisy")])
                continue
            self.assertEqual([(case["criterion"], case["reason"]) for case in cases.values()], [(False, "leaf_not_entered")] * 3)
            # With the numbers that were measured, as any workload that is no criterion has them.
            self.assertEqual(cases["bench_a"], {"criterion": False, "reason": "leaf_not_entered", "calls": 4, "original_seconds": 1.0,
                                                "noise_percent": 0.0, "allowed_percent": 20, "widened": False, "slowed_percent": 200.0,
                                                "clock": "wall", "held_against": "original"})
        # Only what was counted says it: a function that says nothing of it, or that it entered, is read by its times.
        measured = found["bench_a"]
        self.assertEqual([performance._criterion({**measured, **more}, None)["criterion"] for more in ({"entered": True}, {"entered": None})],
                         [True, True])
        self.assertTrue(performance._criterion({key: value for key, value in measured.items() if key != "entered"}, None)["criterion"])
        # A function that was not measured keeps its own reason, and a file's reason stands before any.
        self.assertEqual(performance._criterion({"status": "error", "calls": 4, "error_type": "panic", "entered": False}, None),
                         {"criterion": False, "reason": "fails_when_slowed", "calls": 4, "error_type": "panic"})
        self.assertEqual(performance._criterion(measured, "too_slow"), {"criterion": False, "reason": "too_slow"})
        # The reason is one of a benchmark that should have been measured and was not, as the pages list them.
        self.assertIn("leaf_not_entered", performance.NOT_MEASURED)
        self.assertEqual(performance.reason_class("leaf_not_entered"), "not_measured")


class BuildsTests(unittest.TestCase):
    """A file whose arms are builds (a compiled language's): the judged arm is held against the better of the
    original's two builds, whichever was built first; its allowed difference is never under a floor; and where
    the slowed arm is a build of another kind (C/C++), a workload measures its leaf only from a margin on
    (performance.statistic, decided, settled, and _time_file and _criterion with the runs' results given)."""
    KEYS = ["allowed_percent", "noise_percent", "ratio", "rounds", "slower_percent", "widened"]

    def measure(self, times, check=CHECK, tolerance=20, slowed=None, confirm=True):
        compiled_file = core.is_compiled(check)
        script = Built({"bench_a": times}, slowed=["lib/core.c", "core/sum.go"], build=compiled_file)
        check = {**check, **({"_units": ["lib/core.c", "core/sum.go"]} if compiled_file and slowed is not None else {})}
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            return performance._time_file(measure.ARMS, check, ["bench_a"], {"bench_a": 4},
                                          {**measure.SETTINGS, "tolerance_percent": tolerance}, 3600, 60, False, {"bench_a"},
                                          confirm, slowed=slowed)["cases"]["bench_a"]

    def test_the_judged_arm_is_held_against_the_better_build_of_the_original_whichever_was_built_first(self):
        statistic, within = performance.statistic, performance.within
        # Two builds of the original 40% apart, and a candidate 90% slower than the better one.
        slower_first, faster_first = [(1.4, 1.0, 1.9)] * 3, [(1.0, 1.4, 1.9)] * 3
        # By the rule of two runs of one code (the candidate against the first arm, the noise from the first to
        # the second) the order decided: with the slower build first the candidate passed.
        self.assertEqual([(found["slower_percent"], found["allowed_percent"], within(found))
                          for found in (statistic(slower_first, 20), statistic(faster_first, 20))],
                         [(35.7, 36, "passed"), (90.0, 50, "over")])
        # Read as builds, it is over in either order: held against the better build, and the noise is by how
        # much the other build is worse than that one.
        for rounds, held in ((slower_first, "original_again"), (faster_first, "original")):
            found = statistic(rounds, 20, True)
            self.assertEqual(found, {"ratio": 1.9, "slower_percent": 90.0, "noise_percent": 40.0, "allowed_percent": 50, "widened": True,
                                     "rounds": 3, "held_against": held, "builds_percent": 40.0, "tolerance_percent": 20})
            self.assertEqual(within(found), "over")
        # Builds 25% apart and a candidate 45% slower than the better one: the same.
        self.assertEqual(within(statistic([(1.25, 1.0, 1.45)] * 3, 20)), "passed")
        for rounds, held in (([(1.25, 1.0, 1.45)] * 3, "original_again"), ([(1.0, 1.25, 1.45)] * 3, "original")):
            found = statistic(rounds, 20, True)
            self.assertEqual((found["slower_percent"], found["allowed_percent"], found["held_against"], found["builds_percent"], within(found)),
                             (45.0, 32, held, 25.0, "over"))
        # The better build is the one whose median over the rounds is the smaller, not the one of some round.
        found = statistic([(1.0, 1.2, 1.1), (1.5, 1.2, 1.1), (1.5, 1.2, 1.1)], 20, True)
        self.assertEqual((found["held_against"], found["builds_percent"]), ("original_again", 25.0))
        # Two builds that agree: the first, and nothing between them.
        found = statistic([(1.0, 1.0, 1.1)] * 3, 20, True)
        self.assertEqual((found["held_against"], found["builds_percent"], found["tolerance_percent"], found["slower_percent"],
                          found["allowed_percent"]), ("original", 0.0, 20, 10.0, 20))
        # It is the one rule of a built command claim's numbers.
        from nanolize import performance_commands
        self.assertEqual((performance_commands.better_build(1.4, 1.0, "lower"), performance_commands.better_build(1.0, 1.4, "lower"),
                          performance_commands.better_build(2.0, 2.0, "lower")),
                         (("original_again", 1.0, 40.0), ("original", 1.0, 40.0), ("original", 2.0, 0.0)))

    def test_without_builds_the_statistic_is_what_it_always_was(self):
        statistic, decided, settled = performance.statistic, performance.decided, performance.settled
        for rounds in ([(1.4, 1.0, 1.9)] * 3, [(1.0, 1.25, 1.45)] * 3, [(1.0, 1.0, 1.1), (1.0, 1.1, 1.0)], [(1.0, 1.0, 1.5), (1.0, 1.0, 1.6)]):
            found = statistic(rounds, 20)
            # No key of a file whose arms are builds, and the same answer as with the word said.
            self.assertEqual(sorted(key for key in found if key != "every_round"), self.KEYS, rounds)
            self.assertEqual(found, statistic(rounds, 20, False))
            both = decided(rounds, rounds, 20)
            self.assertEqual(sorted(both), sorted([*self.KEYS, "clock", "clocks"]))
            self.assertEqual((both, settled(rounds, rounds, 20)), (decided(rounds, rounds, 20, False, False), settled(rounds, rounds, 20, False, False)))
        self.assertEqual(statistic([(1.4, 1.0, 1.9)] * 3, 20),
                         {"ratio": 1.3571, "slower_percent": 35.7, "noise_percent": 28.6, "allowed_percent": 36, "widened": True, "rounds": 3})
        self.assertEqual((NATIVE.builds, COMPILED.builds), (False, True))

    def test_each_clock_says_which_build_is_the_better_one_and_a_function_is_settled_against_that_build(self):
        decided, settled = performance.decided, performance.settled
        # The seconds that passed are unsteady here (one run of the second build was held up), so the processor
        # time decides, and on it the second build is the better one; on the other clock the first is.
        wall = [(1.0, 1.0, 1.1), (1.0, 3.0, 1.1), (1.0, 1.0, 1.1)]
        processor = [(1.3, 1.0, 1.05)] * 3
        found = decided(wall, processor, 20, False, True)
        self.assertEqual((found["clock"], found["held_against"], found["builds_percent"], found["slower_percent"], found["tolerance_percent"]),
                         ("processor", "original_again", 30.0, 5.0, 20))
        self.assertEqual(performance.statistic(wall, 20, True)["held_against"], "original")
        self.assertEqual(found["clocks"], {"wall": {"ratio": 1.1, "noise_percent": 200.0}, "processor": {"ratio": 1.05, "noise_percent": 30.0}})
        # A function needs no further round when every round's candidate is well within its limit against the
        # build it is held against: 5% slower than the first build is 31% slower than the better one.
        rounds = [(1.0, 0.8, 1.05)] * 3
        self.assertEqual((settled(rounds, rounds, 20), settled(rounds, rounds, 20, False, True)), (True, False))
        self.assertEqual((settled([(1.0, 0.8, 0.85)] * 3, [(1.0, 0.8, 0.85)] * 3, 20, False, True),
                          settled([(0.8, 1.0, 0.85)] * 3, [(0.8, 1.0, 0.85)] * 3, 20, False, True)), (True, True))

    def test_a_compiled_files_measurement_is_judged_so_and_a_python_files_as_it_always_was(self):
        times = {"original": 1.4, "original_again": 1.0, "candidate": 1.9}
        case = {"function": "bench_a", "criterion": True, "calls": 4}
        found = self.measure(times)
        # Slower by two measurements, each held against the second build, which is the better one.
        for key in ("first", "second"):
            self.assertEqual({name: found[key][name] for name in ("held_against", "builds_percent", "tolerance_percent", "slower_percent",
                                                                  "allowed_percent")},
                             {"held_against": "original_again", "builds_percent": 40.0, "tolerance_percent": 20, "slower_percent": 90.0,
                              "allowed_percent": 50})
        record = performance._timed(case, {"reason": None, "cases": {"bench_a": found}})
        self.assertEqual((record["status"], record["confirmed"], record["slower_percent"], record["allowed_percent"], record["held_against"],
                          record["builds_percent"], record["tolerance_percent"]), ("slower", True, 90.0, 50, "original_again", 40.0, 20))
        # A workload that is no criterion is reported with the same figures.
        measured = performance._timed({**case, "criterion": False}, {"reason": None, "cases": {"bench_a": found}})
        self.assertEqual((measured["status"], measured["held_against"], measured["builds_percent"]), ("measured", "original_again", 40.0))
        # The same times of a file the one command starts: two runs of one code, read as they always were, and
        # the record has no key more than it had.
        plain = self.measure(times, check=measure.CHECK)
        record = performance._timed(case, {"reason": None, "cases": {"bench_a": plain}})
        self.assertEqual((record["status"], record["slower_percent"], record["allowed_percent"]), ("passed", 35.7, 36))
        self.assertEqual(sorted(record), ["allowed_percent", "calls", "clock", "clocks", "noise_percent", "ratio", "rounds", "samples",
                                          "seconds", "slower_percent", "status", "widened"])
        self.assertEqual(sorted(plain["first"]), sorted([*self.KEYS, "clock", "clocks", "samples", "seconds"]))
        # The measurement of a compiled file ends early only when it is settled against the better build.
        self.assertEqual((self.measure({"original": 1.0, "original_again": 0.8, "candidate": 1.05}, confirm=False)["first"]["rounds"],
                          self.measure({"original": 1.0, "original_again": 0.8, "candidate": 1.05}, check=measure.CHECK,
                                       confirm=False)["first"]["rounds"]), (5, 3))

    def test_it_is_the_row_of_a_files_generator_that_says_whether_its_arms_are_builds(self):
        times = {"original": 1.4, "original_again": 1.0, "candidate": 1.9}
        seen = []

        class Row(type(COMPILED)):
            builds = False

        def run(script):
            def ran(tree, check, options, limit):
                seen.append(check)
                return script(tree, check, options, limit)
            return ran
        # A row whose files are no builds, though their check is the toolkit's command: read as two runs of one
        # code, held to the owner's tolerance, and no run is told where the batch ends for a build.
        with patch.dict(benchmark_generators.ROWS, {"compiled": Row()}):
            script = Built({"bench_a": times})
            with patch.object(performance, "_run", run(script)), patch.object(performance.time, "monotonic", script.now):
                found = performance._time_file(measure.ARMS, CHECK, ["bench_a"], {"bench_a": 4}, {**measure.SETTINGS, "tolerance_percent": 5},
                                               3600, 60, False, {"bench_a"}, False)["cases"]["bench_a"]
        self.assertEqual((found["first"]["slower_percent"], sorted(found["first"]), {"_until" in check for check in seen}),
                         (35.7, sorted([*self.KEYS, "clock", "clocks", "samples", "seconds"]), {False}))
        # The table's own row for the same check.
        del seen[:]
        script = Built({"bench_a": times})
        with patch.object(performance, "_run", run(script)), patch.object(performance.time, "monotonic", script.now):
            found = performance._time_file(measure.ARMS, CHECK, ["bench_a"], {"bench_a": 4}, measure.SETTINGS, 3600, 60, False,
                                           {"bench_a"}, False)["cases"]["bench_a"]
        self.assertEqual((found["first"]["held_against"], {check.get("_until") for check in seen}), ("original_again", {3600}))

    def test_the_allowed_difference_of_a_file_whose_arms_are_builds_is_never_under_its_floor(self):
        self.assertEqual(performance.BUILT_TOLERANCE_PERCENT, 20)
        for owners, held in ((1, 20), (5, 20), (20, 20), (35, 35), (150, 150)):
            settings = {"tolerance_percent": owners, "repetitions": 5, "max_repairs": 2}
            self.assertEqual((NATIVE.tolerance(settings), COMPILED.tolerance(settings)), (owners, held))
        equal = {"original": 1.0, "original_again": 1.0, "candidate": 1.15}
        # A candidate of equal code is another build: 15% apart under an owner's tolerance of 5% is within what
        # builds differ by. The statistic says the tolerance that held.
        found = self.measure(equal, tolerance=5)["first"]
        self.assertEqual((found["slower_percent"], found["allowed_percent"], found["tolerance_percent"], found["widened"],
                          performance.within(found)), (15.0, 20, 20, False, "passed"))
        self.assertEqual(performance.within(self.measure({**equal, "candidate": 1.25}, tolerance=5)["first"]), "over")
        # A function is settled early against the floor too: 5% slower needs no further round where 20% are allowed.
        self.assertEqual(self.measure({**equal, "candidate": 1.05}, tolerance=5, confirm=False)["first"]["rounds"], 3)
        # The owner's, where it is more; and a file the one command starts is held to the owner's alone.
        self.assertEqual(self.measure({**equal, "candidate": 1.3}, tolerance=35)["first"]["allowed_percent"], 35)
        found = self.measure(equal, check=measure.CHECK, tolerance=5)["first"]
        self.assertEqual((found["allowed_percent"], performance.within(found)), (5, "over"))

    def test_a_slowed_arm_that_is_a_build_of_another_kind_counts_only_from_a_margin_on(self):
        self.assertEqual(performance.SLOWED_BUILD_PERCENT, 50)
        needed = COMPILED.needed
        # C and C++: fifty percent at least, and twice the allowed difference with what the two builds of the
        # original differ by, where that is more. Nothing for a language that is slowed by a factor (its three
        # arms are one kind of build) nor for a file the one command starts: the allowed difference decides there.
        self.assertEqual([needed(CHECK, found) for found in ({"allowed_percent": 20, "builds_percent": 0.0}, {"allowed_percent": 20},
                                                              {"allowed_percent": 33, "builds_percent": 26.0},
                                                              {"allowed_percent": 35, "builds_percent": 0.0},
                                                              {"allowed_percent": 20, "builds_percent": -3.0})],
                         [50, 50, 92.0, 70.0, 50])
        self.assertEqual((needed(GO_CHECK, {"allowed_percent": 20}), needed(RUST_CHECK, {"allowed_percent": 20}),
                          needed(measure.CHECK, {"allowed_percent": 20}), NATIVE.needed(CHECK, {"allowed_percent": 20})),
                         (None, None, None, None))
        quiet = {"original": 1.0, "original_again": 1.0}
        # Quiet builds, tolerance 20: 45% slower with the leaf's file compiled without optimisation is more than
        # a candidate may be and less than a build of another kind differs by of itself; 60% counts.
        for slowed, criterion in ((1.45, False), (1.5, True), (1.6, True)):
            found = self.measure({**quiet, "candidate": slowed}, slowed=1.0, confirm=False)
            self.assertEqual((found["first"]["needed_percent"], performance.within(found["first"])), (50, "over"))
            case = performance._criterion(found, None)
            self.assertEqual(case, {"criterion": criterion, **({} if criterion else {"reason": "slowdown_not_detected"}), "calls": 4,
                                    "original_seconds": 1.0, "noise_percent": 0.0, "allowed_percent": 20, "widened": False,
                                    "slowed_percent": round(100 * (slowed - 1), 1), "clock": "wall", "held_against": "original",
                                    "needed_percent": 50}, slowed)
        # Two builds of the original 26% apart: a candidate may be 33% slower, and the workload counts from 92% on.
        apart = {"original": 1.26, "original_again": 1.0}
        for slowed, criterion in ((1.8, False), (2.0, True)):
            found = self.measure({**apart, "candidate": slowed}, slowed=1.0, confirm=False)
            case = performance._criterion(found, None)
            self.assertEqual((found["first"]["allowed_percent"], case["needed_percent"], case["held_against"], case["criterion"],
                              case.get("reason")), (33, 92.0, "original_again", criterion, None if criterion else "slowdown_not_detected"), slowed)
        # Within the allowed difference it is the slowdown that was not noticed, as before, with the margin said.
        case = performance._criterion(self.measure({**quiet, "candidate": 1.1}, slowed=1.0, confirm=False), None)
        self.assertEqual((case["criterion"], case["reason"], case["needed_percent"]), (False, "slowdown_not_detected", 50))
        # The margin is the trial's: a comparison's statistic has none, and a candidate is held to the allowed difference.
        self.assertNotIn("needed_percent", self.measure({**quiet, "candidate": 1.45}, confirm=False)["first"])
        # Go and Rust (the same build with the leaf's functions taking longer) and a Python file: slower than
        # allowed is a criterion, as it was, and nothing is said of a margin.
        for check in (GO_CHECK, RUST_CHECK, measure.CHECK):
            found = self.measure({**quiet, "candidate": 1.45}, check=check, slowed=1.0, confirm=False)
            case = performance._criterion(found, None)
            self.assertEqual((case["criterion"], "needed_percent" in found["first"], "needed_percent" in case), (True, False, False))
        # A statistic that names no margin (a trial made before there was one) is read by the allowed difference.
        found = self.measure({**quiet, "candidate": 1.45}, slowed=1.0, confirm=False)
        del found["first"]["needed_percent"]
        self.assertTrue(performance._criterion(found, None)["criterion"])


class Tree(unittest.TestCase):
    """The toy library as a repository with one commit, a benchmark file of each leaf in it."""
    FILES = {**PROJECT, "pkg/pure.py": PURE}
    BENCHES = {PATH: BENCH, TABLE_PATH: BENCH.replace("core_sum", "table_first"),
               PYTHON_PATH: "def bench_one():\n    \"\"\"Counting.\"\"\"\n",
               PURE_PATH: "from pkg import pure\n\n\ndef bench_total():\n    \"\"\"Adding a thousand numbers.\"\"\"\n"
                          "    pure.total(1000)\n"}
    LANGUAGE, SOURCE = "cpp", "lib/core.c"  # the compiled language of the tree, and a source file every arm holds

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.base = Path(cls.temporary.name).resolve()
        cls.root = cls.base / "tree"
        cls.root.mkdir()
        measure.git(cls.root, "init", "-q", ".")
        measure.write(cls.root, {**cls.FILES, **cls.BENCHES})
        measure.git(cls.root, "add", "-A")
        measure.git(cls.root, "commit", "-q", "-m", "original")
        cls.head = measure.git(cls.root, "rev-parse", "HEAD")

    @classmethod
    def commit(cls, branch, files, links=None, base=None, blobs=None):
        """A commit on ``branch`` that changes ``files`` of the original (of the commit ``base``, where given) and
        holds ``links`` (path -> what the link names) and ``blobs`` (path -> bytes); the checkout is left at
        the original."""
        measure.git(cls.root, "checkout", "-q", "-b", branch, base or cls.head)
        measure.write(cls.root, files)
        for name, data in (blobs or {}).items():
            (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / name).write_bytes(data)
        for name, target in (links or {}).items():
            (cls.root / name).symlink_to(target)
        measure.git(cls.root, "add", "-A", "-f")
        measure.git(cls.root, "commit", "-q", "-m", branch)
        commit = measure.git(cls.root, "rev-parse", "HEAD")
        measure.git(cls.root, "checkout", "-q", cls.head)
        return commit

    def asked(self, path=PATH, leaf="core", **more):
        return {"path": path, "kind": "time", "capability": leaf, "check": check(path=path), "functions": ["bench_core_sum"], **more}

    def here(self, third, files, sources, timed=None, run=None, original=None):
        """_measure_here with the measurement of a file replaced: the answer, the exports that were made (each
        with the files its export was asked to rewrite) and, for each measured file, what its arms held (and
        ``handed``: what the batch gave the file to mark its arms of the original with).

        ``run`` (a script of the runs, asked by the arm's name): the measurement of a file is the kernel's own
        and only its runs are replaced. The third answer is then every run: its arm, its options and what its
        tree was marked with when it started; ``self.left`` is what the arms were marked with when each file's
        measurement had ended. ``original``: the commit that is the original (the tree's first, unless given)."""
        exports, seen, real = [], [], validity.export

        def exported(root, commit, snapshot, tree, deadline, **more):
            exports.append((tree.name, tuple(more.get("files") or ())))
            return real(root, commit, snapshot, tree, deadline, **more)

        def measured(arms, check, functions, *more, **options):
            seen.append({"check": check, "slowed": options.get("slowed"),
                         "marks": {name: compiled.marked(tree, self.LANGUAGE) for name, tree in arms.items() if "/" not in name},
                         "source": {name: (tree / self.SOURCE).read_text() for name, tree in arms.items() if "/" not in name},
                         "runtime": {name: sorted(path.name for path in (tree / compiled.RUNTIME).iterdir())
                                     if (tree / compiled.RUNTIME).is_dir() else None
                                     for name, tree in arms.items() if "/" not in name},
                         "handed": options.get("marks")})
            return {"reason": None, "run_seconds": 1.0, "cases": {functions[0]: {"status": "measured"}}}

        self.left, kernel = [], performance._time_file

        self.confined = []  # of every run: its arm, the file of its check, the processors it was confined to

        def ran(tree, check, options, limit):
            arm = tree.name if tree.name in ("original", "original_again") else "candidate"
            self.confined.append((arm, check.get("_file") or check["argv"][-1], check.get("_cpus")))
            seen.append((arm, options, compiled.marked(tree, self.LANGUAGE)))
            return run(Path(arm), check, options, limit)

        def really(arms, check, *more, **options):
            answer = kernel(arms, check, *more, **options)
            self.left.append({name: compiled.marked(tree, self.LANGUAGE) for name, tree in arms.items() if "/" not in name})
            return answer
        replaced = [patch.object(performance, "_run", ran), patch.object(performance, "_time_file", really)] if run is not None \
            else [patch.object(performance, "_time_file", timed or measured)]
        with patch.object(validity, "export", exported):
            for item in replaced:
                item.start()
            try:
                found = performance._measure_here(self.root, {"root": str(self.root), "commit": original or self.head}, third, files,
                                                  sources, QUICK, time.monotonic() + 600, "slow" in third, None)
            finally:
                for item in replaced:
                    item.stop()
        return found, exports, seen

    def trial(self, files, plan=PLAN, found=None):
        """The trial of ``files`` with the batch replaced (``found``: what it measured, by path): the answer and
        what the batch was sent."""
        sent = {}

        def batches(root, original, third, asked, sources, settings, deadline, calibrate, snapshot, apart=False):
            sent.update(third=third, sources=sources, asked=asked, calibrate=calibrate, original=original)
            return found or {}, {"cpu": {"kind": "local", "node": {}}}, None, {}
        with patch.object(performance, "_batches", batches):
            return performance.trial(self.root, plan, files, QUICK, {"light_seconds": 60}, time.time() + 600), sent


class Watched:
    """A real trial as the modules that build watch it (test_performance_compiled_go, test_performance_compiled_rust):
    what each arm was marked with when a file's measurement began and when it had ended (``marks``, ``left``), what
    the measurement found (``found``: the file's answer before the trial read it), every run of the file
    (``runs``: the arm, the run's options, what its tree was marked with when it started) and, of those, the runs
    that were asked what the slowdown counted (``counting``: the arm, the run's options, how it ended, what it
    counted), and the processors each run's check confined it to (``confined``). Nothing is replaced: every
    call goes on to the kernel."""

    def __init__(self, language):
        self.language, self.marks, self.left, self.found, self.runs, self.counting = language, [], [], [], [], []
        self.confined = []

    def marked(self, arms):
        return {name: compiled.marked(tree, self.language) for name, tree in arms.items() if "/" not in name}

    def kinds(self):
        """The runs in order, each by what it is: the calibration of the original as it is ("plain"), the one of
        the original with the trial's marks ("marked"), a measuring run, a run that is asked for the counts."""
        return [(arm, "counts" if options.get("counts") else "measure" if options.get("calls") is not None
                 else "marked" if "only" in options else "plain", marks) for arm, options, marks in self.runs]

    def __enter__(self):
        from nanolize import check_executor
        timed, run = performance._time_file, performance._run

        def time_file(arms, check, *more, **options):
            self.marks.append(self.marked(arms))
            names = {str(tree): name for name, tree in arms.items() if "/" not in name}
            self.arms = names
            answer = timed(arms, check, *more, **options)
            self.left.append(self.marked(arms))
            self.found.append(answer)
            return answer

        def run_once(tree, check, options, limit):
            self.runs.append((self.arms.get(str(tree)), options, compiled.marked(tree, self.language)))
            self.confined.append(check.get("_cpus"))
            result, report = run(tree, check, options, limit)
            if options.get("counts"):
                self.counting.append((check.get(check_executor.TREE), options, result["status"], result.get("counted")))
            return result, report
        self.patches = [patch.object(performance, "_time_file", time_file), patch.object(performance, "_run", run_once)]
        for item in self.patches:
            item.start()
        return self

    def __exit__(self, *error):
        for item in reversed(self.patches):
            item.stop()


class ExportTests(Tree):
    """performance._measure_here for compiled files: which exports are made, and how each is left."""

    def test_the_slowed_export_of_a_compiled_leaf_is_marked_and_no_source_of_it_is_changed(self):
        third = {"slow": 1.0, "units": {"core": {"language": "cpp", "slow": ["lib/core.c"]}}}
        marked, real = [], compiled.mark

        def mark(tree, language, slow=(), knock=(), factor=None):
            marked.append((Path(tree).name, language, list(slow), list(knock), factor))
            return real(tree, language, slow=slow, knock=knock, factor=factor)
        with patch.object(compiled, "mark", mark):
            found, exports, (seen,) = self.here(third, [self.asked()], {"core": ["lib/core.c"]})
        self.assertEqual(found["files"], {PATH: {"reason": None, "run_seconds": 1.0, "cases": {"bench_core_sum": {"status": "measured"}}}})
        # Two exports of the original and one for the leaf, which is asked to rewrite no file: the toolkit is told
        # which units to build without optimisation, and the verifier's build reads that in the tree.
        self.assertEqual(exports, [("original", ()), ("original_again", ()), ("slowed-0", ())])
        # C and C++ are slowed by how the compiler is asked to build the units: no factor is marked, and the two
        # arms of the original are the original as exported.
        self.assertEqual(marked, [("slowed-0", "cpp", ["lib/core.c"], [], None)])
        nothing = {"slow": [], "knock": []}
        self.assertEqual(seen["marks"], {"original": nothing, "original_again": nothing,
                                         "candidate": {"slow": ["lib/core.c"], "knock": []}})
        self.assertEqual(set(seen["source"].values()), {PROJECT["lib/core.c"]})
        # The file's measurement is told the units, to hold the build's word against, and the factor of a trial.
        self.assertEqual((seen["check"]["_units"], seen["slowed"], seen["check"]["argv"]), (["lib/core.c"], 1.0, CHECK["argv"]))
        # Its prepared check names its generator and its path (a command's words need not end in the file), and
        # every run of it is a step under limits.
        self.assertEqual((seen["check"]["_generator"], seen["check"]["_file"], seen["check"]["_limits"]),
                         ("compiled", PATH, {"processes": core.LIMITS["processes"]}))
        # Nothing marks the arms of the original while a file of a C leaf is tried, nor of a leaf of the one
        # command: such a trial is calibrated by its one run of the original, as it always was.
        self.assertIsNone(seen["handed"])
        python = {"path": PURE_PATH, "kind": "time", "capability": "pure", "check": PURE_CHECK, "functions": ["bench_total"]}
        _, _, (seen,) = self.here({"slow": 1.0}, [python], {"pure": ["pkg/pure.py"]})
        self.assertIsNone(seen["handed"])
        # The slowed export is gone when its leaf's files are measured, and the checkout is as it was.
        self.assertEqual(measure.git(self.root, "status", "--porcelain"), "")

    def test_no_export_is_made_for_a_leaf_that_has_no_unit_of_its_own(self):
        third = {"slow": 1.0, "units": {"table": {"language": "cpp", "slow": []}, "core": {"language": "cpp", "slow": ["lib/core.c"]}}}
        files = [self.asked(TABLE_PATH, "table"), self.asked()]
        with patch.object(compiled, "mark", wraps=compiled.mark) as mark:
            found, exports, seen = self.here(third, files, {"table": [], "core": ["lib/core.c"]})
        self.assertEqual(found["files"][TABLE_PATH], {"reason": "no_own_compile_unit"})
        self.assertEqual(found["files"][PATH]["reason"], None)  # the leaf beside it is measured
        self.assertEqual(([name for name, _ in exports], len(seen), mark.call_count), (["original", "original_again", "slowed-1"], 1, 1))
        # The word is the generator's of the leaf's files: a compiled file's leaf the batch was told no unit of says
        # the same, and a leaf of the one command without a file of its own is told what it always was.
        found, exports, seen = self.here({"slow": 1.0}, [self.asked(TABLE_PATH, "table")], {"table": []})
        self.assertEqual((found["files"], [name for name, _ in exports], seen),
                         ({TABLE_PATH: {"reason": "no_own_compile_unit"}}, ["original", "original_again"], []))
        python = {"path": PURE_PATH, "kind": "time", "capability": "pure", "check": PURE_CHECK, "functions": ["bench_total"]}
        found, exports, seen = self.here({"slow": 1.0}, [python], {"pure": []})
        self.assertEqual((found["files"], [name for name, _ in exports], seen),
                         ({PURE_PATH: {"reason": "no_exclusive_python_source"}}, ["original", "original_again"], []))

    def test_a_python_leaf_in_the_same_batch_is_slowed_and_run_as_it_always_was(self):
        third = {"slow": 1.0, "units": {"core": {"language": "cpp", "slow": ["lib/core.c"]}}}
        python = {"path": PURE_PATH, "kind": "time", "capability": "pure", "check": PURE_CHECK, "functions": ["bench_total"]}
        slowed = []

        def measured(arms, check, functions, *more, **options):
            slowed.append((check, (arms["candidate"] / "pkg/pure.py").read_text(), (arms["candidate"] / "lib/core.c").read_text(),
                           compiled.marked(arms["candidate"], "cpp")))
            return {"reason": None, "run_seconds": 1.0, "cases": {functions[0]: {"status": "measured"}}}
        found, exports, _ = self.here(third, [python, self.asked()], {"pure": ["pkg/pure.py"], "core": ["lib/core.c"]}, measured)
        self.assertEqual({path: item["reason"] for path, item in found["files"].items()}, {PURE_PATH: None, PATH: None})
        # The Python leaf's export is the one whose source is rewritten (its functions take their time again),
        # the C leaf's the one that is marked; neither touches what is the other's.
        self.assertEqual(exports, [("original", ()), ("original_again", ()), ("slowed-0", ("pkg/pure.py",)), ("slowed-1", ())])
        (pure, rewritten, plain, unmarked), (c, untouched, _, marked) = slowed
        self.assertEqual((untouched, plain, unmarked, marked), (PURE, PROJECT["lib/core.c"], {"slow": [], "knock": []},
                                                              {"slow": ["lib/core.c"], "knock": []}))
        self.assertNotEqual(rewritten, PURE)
        self.assertIn("_nanolize_slow", rewritten)
        # The Python file's check carries nothing a generator of another language says: no generator, no path, no
        # units; the C file's carries all three.
        self.assertEqual([key for key in pure if key in ("_generator", "_file", "_units", "_benchmark_report")], [])
        self.assertEqual((pure["argv"], pure["_limits"]), (PURE_CHECK["argv"], {"processes": core.LIMITS["processes"]}))
        self.assertEqual((c["_generator"], c["_file"], c["_units"]), ("compiled", PATH, ["lib/core.c"]))
        # A batch of Python files alone asks no export for anything but the slowed source.
        found, exports, _ = self.here({"slow": 1.0}, [python], {"pure": ["pkg/pure.py"]}, measured)
        self.assertEqual(exports, [("original", ()), ("original_again", ()), ("slowed-0", ("pkg/pure.py",))])

    def test_what_a_candidates_commit_holds_where_the_verifier_builds_is_not_believed(self):
        # A candidate that commits marks of its own, or a program where the verifier's is looked for.
        commit = self.commit("built", {compiled.RUNTIME + "/" + compiled.UNITS: json.dumps(
            {"schema_version": 1, "languages": {"cpp": {"slow": [], "knock": ["lib/other.c"]}}}),
            compiled.RUNTIME + "/cpp/bin/benchmark-0": "#!/bin/sh\nexit 0\n"})
        self.assertIn(compiled.RUNTIME + "/" + compiled.UNITS, measure.git(self.root, "ls-tree", "-r", "--name-only", commit))
        found, exports, (seen,) = self.here({"commit": commit}, [self.asked(calls={"bench_core_sum": 3})], {})
        self.assertEqual(([name for name, _ in exports], found["files"][PATH]["reason"]),
                         (["original", "original_again", "candidate"], None))
        self.assertEqual(seen["runtime"], {"original": None, "original_again": None, "candidate": None})
        self.assertEqual(seen["marks"]["candidate"], {"slow": [], "knock": []})
        self.assertNotIn("_units", seen["check"])  # no unit is named for a candidate's arm
        self.assertEqual(compiled.RUNTIME, core.COMPILED_RUNTIME)
        # A batch of files the one command starts changes nothing of a candidate's tree, as before.
        python = {"path": PYTHON_PATH, "kind": "time", "capability": "core", "functions": ["bench_one"], "calls": {"bench_one": 3},
                  "check": {"name": "performance-core-9", "argv": [sys.executable, "-B", PYTHON_PATH], "timeout": 60}}
        found, exports, (seen,) = self.here({"commit": commit}, [python], {})
        self.assertEqual(seen["runtime"]["candidate"], ["cpp", compiled.UNITS])
        self.assertEqual([key for key in seen["check"] if key in ("_generator", "_file", "_units")], [])


# Files that are compiled products by their first bytes (performance_commands.compiled_kind): an ELF object and an
# ``ar`` archive, as a build leaves them. Their content is no code: only where they lie and what they begin with counts.
OBJECT = "\x7fELF\x02\x01\x01" + "\0" * 57 + "compiled from the original's lib/core.c"
ARCHIVE = "!<arch>\n" + "core.o/          0           0     0     644     40        `\n"


class CandidateExportTests(Tree):
    """performance._measure_here for a comparison with a file the verifier builds: what the candidate's export holds
    before its commit. The verifier's build makes every compiled file from the candidate's source, so the export
    brings none the original's commit does not hold with the same bytes at the same path; and whatever a candidate's
    commit holds at the verifier's own place (.nanolize-compiled) is gone."""
    PYTHON = {"path": PYTHON_PATH, "kind": "time", "capability": "core", "functions": ["bench_one"], "calls": {"bench_one": 3},
              "check": {"name": "performance-core-9", "argv": [sys.executable, "-B", PYTHON_PATH], "timeout": 60}}

    def held(self, third, files, paths, **more):
        """A comparison's batch with the measurement of a file replaced: the answer, and which of ``paths`` each
        arm held (as a file, a directory or a link) when a file was measured."""
        seen = []

        def measured(arms, check, functions, *others, **options):
            seen.append({name: sorted(item for item in paths if os.path.lexists(tree / item))
                         for name, tree in arms.items() if "/" not in name})
            return {"reason": None, "run_seconds": 1.0, "cases": {functions[0]: {"status": "measured"}}}
        found, _, _ = self.here(third, files, {}, measured, **more)
        return found, seen

    def test_a_candidate_brings_no_compiled_file_that_the_original_does_not_hold_with_the_same_bytes(self):
        # The original itself commits an object (a file the project ships built). The candidate holds it unchanged,
        # and beside it: an object compiled from the original's source, which its own build file could link in the
        # place of its slower source; an archive; the original's object again under another name; a file that only
        # has an object's name.
        original = self.commit("ships-an-object", {"data/shipped.o": OBJECT})
        paths = ["data/shipped.o", "lib/core.o", "lib/libcore.a", "data/copy.o", "lib/notes.o", "lib/core.c"]
        candidate = self.commit("brings-objects", {"lib/core.o": OBJECT + " again", "lib/libcore.a": ARCHIVE, "data/copy.o": OBJECT,
                                                   "lib/notes.o": "notes on the objects\n"}, base=original)
        files = [self.asked(calls={"bench_core_sum": 3}), self.asked(TABLE_PATH, "table", calls={"bench_core_sum": 3})]
        found, seen = self.held({"commit": candidate}, files, paths, original=original)
        kept = ["data/shipped.o", "lib/core.c", "lib/notes.o"]
        for arms in seen:
            self.assertEqual(arms, {"original": ["data/shipped.o", "lib/core.c"], "original_again": ["data/shipped.o", "lib/core.c"],
                                    "candidate": kept})
        # What went, by kind, is said on every file that was measured in that export.
        self.assertEqual({name: (item["reason"], item["products_removed"]) for name, item in found["files"].items()},
                         {PATH: (None, {"elf": 2, "archive": 1}), TABLE_PATH: (None, {"elf": 2, "archive": 1})})
        self.assertEqual(found["reason"], None)
        # The original's object with other bytes at its own path is the candidate's, and goes.
        changed = self.commit("changes-the-object", {"data/shipped.o": OBJECT + " and more"}, base=original)
        found, (arms,) = self.held({"commit": changed}, files[:1], paths, original=original)
        self.assertEqual((arms["candidate"], found["files"][PATH]["products_removed"]), (["lib/core.c"], {"elf": 1}))
        # A candidate that brings none: nothing went, and no file says anything of it.
        found, (arms,) = self.held({"commit": original}, files[:1], paths, original=original)
        self.assertEqual((arms["candidate"], "products_removed" in found["files"][PATH]), (["data/shipped.o", "lib/core.c"], False))

    def test_nothing_is_read_or_removed_where_no_file_of_the_batch_is_built_or_no_candidate_is_judged(self):
        from nanolize import performance_commands
        paths = ["lib/core.o", "lib/libcore.a"]
        candidate = self.commit("objects-beside-python", {"lib/core.o": OBJECT, "lib/libcore.a": ARCHIVE})
        never = AssertionError("no tree is read for its compiled files")
        with patch.object(performance_commands, "_held", side_effect=never), patch.object(performance_commands, "_swept", side_effect=never):
            # A batch of files the one command starts: the candidate's tree is what its commit holds, as it always was.
            found, (arms,) = self.held({"commit": candidate}, [self.PYTHON], paths)
            self.assertEqual((arms["candidate"], found["files"][PYTHON_PATH]), (paths, {"reason": None, "run_seconds": 1.0,
                                                                                       "cases": {"bench_one": {"status": "measured"}}}))
            # A trial: its judged arm is the original with a leaf slowed, which no candidate wrote.
            found, exports, _ = self.here({"slow": 1.0, "units": {"core": {"language": "cpp", "slow": ["lib/core.c"]}}}, [self.asked()],
                                          {"core": ["lib/core.c"]})
            self.assertEqual((found["files"][PATH]["reason"], "products_removed" in found["files"][PATH]), (None, False))
        # One built file in the batch is enough: the Python file beside it is measured in the same swept export.
        found, (first, second) = self.held({"commit": candidate}, [self.PYTHON, self.asked(calls={"bench_core_sum": 3})], paths)
        self.assertEqual((first["candidate"], second["candidate"]), ([], []))
        self.assertEqual({item["products_removed"]["elf"] for item in found["files"].values()}, {1})

    def test_a_walk_that_the_batchs_time_ends_leaves_the_batch_unmeasured(self):
        from nanolize import performance_commands
        candidate = self.commit("objects-out-of-time", {"lib/core.o": OBJECT})
        files = [self.asked(calls={"bench_core_sum": 3})]
        over = TimeoutError("the batch's time ended while a tree was read for its compiled files")
        for name in ("_held", "_swept"):
            # Reading the original's compiled files, or taking the candidate's out: nothing was found of any file,
            # and the batch is sent again where there is time.
            with patch.object(performance_commands, name, side_effect=over):
                found, seen = self.held({"commit": candidate}, files, ["lib/core.o"])
            self.assertEqual((found["reason"], found["files"], seen), ("budget_exhausted", {}, []), name)

    def test_whatever_a_candidates_commit_holds_at_the_verifiers_own_place_is_gone(self):
        marks = json.dumps({"schema_version": 1, "languages": {"cpp": {"slow": [], "knock": ["lib/other.c"]}}})
        paths = [compiled.RUNTIME, "stash", "stash/cpp/" + compiled.UNITS]
        files = [self.asked(calls={"bench_core_sum": 3})]
        # A link to a directory elsewhere in the candidate's tree, with marks and a seal of the candidate's own:
        # the verifier's build directory of that arm would be the candidate's.
        linked = self.commit("links-the-runtime", {"stash/cpp/" + compiled.UNITS: marks, "stash/cpp/seal.json": "{}"},
                             links={compiled.RUNTIME: "stash"})
        self.assertIn("120000", measure.git(self.root, "ls-tree", linked, compiled.RUNTIME))  # the commit holds a link
        found, (arms,) = self.held({"commit": linked}, files, paths)
        self.assertEqual((found["files"][PATH]["reason"], arms["candidate"]), (None, ["stash", "stash/cpp/" + compiled.UNITS]))
        # A regular file of that name, and a directory.
        for branch, change in (("a-file-at-the-runtime", {compiled.RUNTIME: "no directory\n"}),
                               ("a-directory-at-the-runtime", {compiled.RUNTIME + "/" + compiled.UNITS: marks})):
            found, (arms,) = self.held({"commit": self.commit(branch, change)}, files, paths)
            self.assertEqual((found["files"][PATH]["reason"], arms["candidate"]), (None, []), branch)
        # An export that still has the place afterwards does not stand: nothing is built in it.
        real = shutil.rmtree

        def spared(target, *more, **named):
            return None if Path(target).name == compiled.RUNTIME else real(target, *more, **named)
        with patch.object(shutil, "rmtree", spared):
            found, seen = self.held({"commit": self.commit("a-runtime-that-stays", {compiled.RUNTIME + "/" + compiled.UNITS: marks})},
                                    files, paths)
        self.assertEqual((found["reason"], found["files"], seen), ("export_unavailable", {}, []))
        # A batch of files the one command starts changes nothing of a candidate's tree, as before.
        found, (arms,) = self.held({"commit": linked}, [self.PYTHON], paths)
        self.assertEqual(arms["candidate"], paths)

    def test_it_is_the_row_that_says_whether_a_batch_holds_a_built_file(self):
        candidate = self.commit("objects-of-no-build", {"lib/core.o": OBJECT})

        class Row(type(COMPILED)):
            builds = False
        # A generator whose files are no builds, though their checks are the toolkit's commands: no tree is read
        # for its compiled files, and nothing is swept.
        from nanolize import performance_commands
        with patch.dict(benchmark_generators.ROWS, {"compiled": Row()}), \
                patch.object(performance_commands, "_held", side_effect=AssertionError("no tree is read for its compiled files")):
            found, (arms,) = self.held({"commit": candidate}, [self.asked(calls={"bench_core_sum": 3})], ["lib/core.o"])
        self.assertEqual((arms["candidate"], "products_removed" in found["files"][PATH]), (["lib/core.o"], False))


class ProcessorsTests(Tree):
    """performance._measure_here: the processors a batch with a built file holds where the measuring process's
    processors were allotted to it, and that every run of such a file is confined to them in every arm (the
    runs are scripted; the processors are a stand-in's, and so is what the system says of this process's)."""
    PYTHON = CandidateExportTests.PYTHON

    def holding(self, cpus=(5, 7), shared=False, nothing=False, allotted=True):
        """In the place of performance_commands.processors: what was asked (how many, and for how long it may
        wait), and the patch. ``nothing``: the system cannot say which processors this process may use.
        ``allotted``: whether this process's processors were allotted to it (performance._allotted)."""
        from nanolize import performance_commands
        asked = []

        @contextlib.contextmanager
        def processors(wanted, until=None):
            asked.append((wanted, until - time.monotonic()))
            yield None if nothing else {"cpus": list(cpus), "shared": shared}

        @contextlib.contextmanager
        def both():
            with patch.object(performance_commands, "processors", processors), patch.object(performance, "_allotted", lambda: allotted):
                yield
        return asked, both()

    def script(self, names=("bench_core_sum", "bench_one")):
        return Built({name: measure.flat() for name in names}, slowed=["lib/core.c"])

    def test_every_run_of_a_built_file_is_confined_to_the_processor_its_measurement_holds(self):
        files = [self.asked(calls={"bench_core_sum": 3}), self.PYTHON, self.asked(TABLE_PATH, "table", calls={"bench_core_sum": 3})]
        asked, holding = self.holding()
        with holding:
            found, _, runs = self.here({"commit": self.head}, files, {}, run=self.script())
        self.assertEqual({path: item["reason"] for path, item in found["files"].items()}, {PATH: None, PYTHON_PATH: None, TABLE_PATH: None})
        # One processor is asked for (the most a row of the batch's files asks), once for the whole batch, and
        # waited for no longer than a tenth of what the batch has left.
        (wanted, wait), = asked
        self.assertEqual((wanted, 50 < wait <= 60), (1, True), asked)
        # Every run of a built file, in each of its three arms, is confined to the same processor: the first of
        # those held. A run of the file the one command starts is confined to none, as it always was.
        by_file = {}
        for arm, file, cpus in self.confined:
            by_file.setdefault(file, set()).add((arm, tuple(cpus) if cpus is not None else None))
        self.assertEqual(by_file, {PATH: {(arm, (5,)) for arm in performance.ARMS}, TABLE_PATH: {(arm, (5,)) for arm in performance.ARMS},
                                   PYTHON_PATH: {(arm, None) for arm in performance.ARMS}})
        # The processor was the measurement's own: no file says otherwise.
        self.assertEqual([key for item in found["files"].values() for key in item if key == "cpus_shared"], [])
        # A trial: the first run, which fixes the calls, and the runs of the slowed arm are confined too.
        asked, holding = self.holding(cpus=(3,))
        with holding:
            found, _, runs = self.here({"slow": 1.0, "units": {"core": {"language": "cpp", "slow": ["lib/core.c"]}}}, [self.asked()],
                                       {"core": ["lib/core.c"]}, run=Built({"bench_core_sum": measure.flat(candidate=3.0)}, slowed=["lib/core.c"],
                                                                           calibration={"bench_core_sum": {"name": "bench_core_sum", "calls": 3,
                                                                                                           "seconds": [0.01] * 3}}))
        self.assertEqual((len(asked), {cpus for _, _, cpus in map(lambda item: (item[0], item[1], tuple(item[2])), self.confined)},
                          runs[0][1]["calls"], found["files"][PATH]["cases"]["bench_core_sum"]["status"]), (1, {(3,)}, None, "measured"))

    def test_a_file_whose_runs_had_no_processor_of_their_own_says_so(self):
        files = [self.asked(calls={"bench_core_sum": 3}), self.PYTHON]
        # None could be had in time, or no lock can be taken here: the runs are confined all the same, another
        # measurement of the account may have run beside them, and each built file's finding says so.
        asked, holding = self.holding(shared=True)
        with holding:
            found, _, _ = self.here({"commit": self.head}, files, {}, run=self.script())
        self.assertIs(found["files"][PATH]["cpus_shared"], True)
        self.assertNotIn("cpus_shared", found["files"][PYTHON_PATH])
        self.assertEqual({tuple(cpus) for _, file, cpus in self.confined if file == PATH}, {(5,)})
        # A system that cannot say which processors this process may use: no run is confined, and nothing is said.
        asked, holding = self.holding(nothing=True)
        with holding:
            found, _, _ = self.here({"commit": self.head}, files[:1], {}, run=self.script())
        self.assertEqual(({cpus for _, _, cpus in self.confined}, "cpus_shared" in found["files"][PATH]), ({None}, False))

    def test_no_run_is_confined_on_a_machine_whose_processors_every_process_shares(self):
        from nanolize import performance_commands
        files = [self.asked(calls={"bench_core_sum": 3}), self.PYTHON]
        # This process may use every processor the machine has: a run confined to one of them could not leave it
        # when another process is put there. So no processor is asked for or locked, though the row of a built
        # file asks for one, no run is confined, and no file says anything of processors.
        with patch.object(performance, "_allotted", lambda: False), \
                patch.object(performance_commands, "processors", side_effect=AssertionError("no processor is asked for")):
            found, _, _ = self.here({"commit": self.head}, files, {}, run=self.script())
            self.assertEqual(({cpus for _, _, cpus in self.confined}, [key for item in found["files"].values() for key in item
                                                                        if key == "cpus_shared"]), ({None}, []))
            with performance._processors([COMPILED, NATIVE], time.monotonic() + 600) as taken:
                self.assertIsNone(taken)
        # What says so: the processors this process may use are fewer than the machine has (a scheduler's
        # allocation, a cpuset). As many as it has, or a system that cannot say, is no allocation.
        for may_use, has, allotted in (({0, 1}, 8, True), ({3}, 76, True), (set(range(8)), 8, False), ({0, 1}, None, False),
                                       (set(range(8)), 4, False)):
            with patch.object(performance.os, "sched_getaffinity", lambda pid: may_use), patch.object(performance.os, "cpu_count", lambda: has):
                self.assertIs(performance._allotted(), allotted, (may_use, has))
        for error in (AttributeError("no such function on this system"), OSError("not permitted")):
            with patch.object(performance.os, "sched_getaffinity", side_effect=error), patch.object(performance.os, "cpu_count", lambda: 8):
                self.assertIs(performance._allotted(), False)

    def test_nothing_is_held_or_locked_for_a_batch_of_files_the_one_command_starts(self):
        from nanolize import performance_commands
        with patch.object(performance_commands, "processors", side_effect=AssertionError("no processor is asked for")), \
                patch.object(performance, "_allotted", lambda: True):
            found, _, _ = self.here({"commit": self.head}, [self.PYTHON], {}, run=self.script())
            self.assertEqual(({cpus for _, _, cpus in self.confined}, sorted(found["files"][PYTHON_PATH])), ({None}, ["cases", "reason", "run_seconds"]))
            # Asked of the kernel's own function: no row of the batch asks for a processor.
            with performance._processors([NATIVE, NATIVE], time.monotonic() + 600) as taken:
                self.assertIsNone(taken)
            with performance._processors([], time.monotonic() + 600) as taken:
                self.assertIsNone(taken)
        # With a row that asks: the most that one asks for, and the wait is a tenth of the batch's time, never
        # more than a measurement waits for processors, and nothing where the batch's time has ended.
        self.assertEqual(performance_commands.PROCESSOR_WAIT, 120.0)
        for left, wait in ((600, 60), (10 ** 6, 120), (-100, 0)):
            asked, holding = self.holding()
            with holding, performance._processors([NATIVE, COMPILED], time.monotonic() + left) as taken:
                self.assertEqual(taken, {"cpus": [5, 7], "shared": False})
            (wanted, waited), = asked
            self.assertEqual((wanted, wait - 1 < waited <= wait), (1, True), (left, waited))


class FactorTests(Tree):
    """A leaf whose toolkit slows by a factor (Go, Rust: every function of the leaf's own files takes its time
    again): the factor on the slowed arm, and the two arms of the original marked at a factor of zero while a
    file of the leaf is tried, and at no other time: the first run of a file, which calibrates its contract, is
    of the original as it is. A Go module whose files are only read here; the marks are the toolkit's own
    (compiled.mark), the runs are scripted."""
    FILES = GO_PROJECT
    BENCHES = {GO_PATH: GO_BENCH, GO_MORE_PATH: GO_BENCH, GO_OTHER_PATH: GO_BENCH.replace('"add"', '"other"'), GO_DOC_PATH: GO_BENCH}
    LANGUAGE, SOURCE = "go", "core/sum.go"

    def asked(self, path=GO_PATH, leaf="core", **more):
        made = performance.benchmark_check({"timeout": 60}, None, "performance-" + leaf + "-1", leaf, path,
                                           compiled={"language": "go", "shell": GO_SHELL})
        return {"path": path, "kind": "time", "capability": leaf, "check": made, "functions": ["bench_add"], **more}

    def runs(self):
        """A script of the runs of one file whose one workload takes three times as long with the leaf slowed."""
        return Marking({"bench_add": measure.flat(candidate=3.0)}, slowed=["core/sum.go", "other/sum.go"])

    def marking(self, fails=None):
        """compiled.mark with every call kept (the tree's name, the units, the factor); ``fails``: a function of
        those three that returns what a call raises, or None."""
        calls, real = [], compiled.mark

        def mark(tree, language, slow=(), knock=(), factor=None):
            calls.append((Path(tree).name, list(slow), factor))
            error = fails(Path(tree).name, list(slow), factor) if fails else None
            if error is not None:
                raise error
            return real(tree, language, slow=slow, knock=knock, factor=factor)
        return calls, patch.object(compiled, "mark", mark)

    def test_the_toolkits_of_go_and_rust_slow_by_a_factor_and_cs_by_how_its_files_are_compiled(self):
        by_factor = COMPILED.by_factor
        self.assertEqual({language: by_factor(language) for language in ("cpp", "go", "rust")}, {"cpp": False, "go": True, "rust": True})
        self.assertFalse(by_factor("fortran"))  # no toolkit of this installation
        # It is the toolkit's build that says it, and the marks that must be able to hold a factor.
        plain = lambda tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None: None  # noqa: E731
        with patch.object(compiled.toolkit("go"), "build", plain):
            self.assertEqual((by_factor("go"), by_factor("rust")), (False, True))
        with patch.object(compiled, "mark", lambda tree, language, slow=(), knock=(): None):
            self.assertEqual((by_factor("go"), by_factor("rust")), (False, False))

    def test_the_batch_marks_the_slowed_export_with_the_factor_and_hands_the_file_what_marks_the_original_at_zero(self):
        units = performance._units(self.root, GO_PLAN, [self.asked()])
        self.assertEqual(units, {"core": {"language": "go", "slow": ["core/sum.go"]}})  # the file that holds a function body
        calls, marking = self.marking()
        with marking:
            found, exports, (seen,) = self.here({"slow": 1.0, "units": units}, [self.asked()], {"core": ["core/sum.go"]})
        self.assertIsNone(found["files"][GO_PATH]["reason"])
        # The batch itself marks the slowed export alone: when a file's measurement begins, the two arms of the
        # original are the original as exported, on which the file's contract is calibrated.
        nothing, at = {"slow": [], "knock": []}, lambda factor: {"slow": ["core/sum.go"], "knock": [], "factor": factor}  # noqa: E731
        self.assertEqual(calls, [("slowed-0", ["core/sum.go"], 1.0)])
        self.assertEqual(seen["marks"], {"original": nothing, "original_again": nothing, "candidate": at(1.0)})
        # The file's measurement is handed what marks them for the leaf: the two arms, the leaf's units, how long
        # a marked run and a marked call may take.
        handed = seen["handed"]
        self.assertIsInstance(handed, benchmark_generators.Marked)
        self.assertEqual(([tree.name for tree in handed.trees], handed.language, handed.slow, handed.run_times, handed.max_call_seconds),
                         (["original", "original_again"], "go", ["core/sum.go"], performance.MARKED_RUN_TIMES, performance.MARKED_CALL_SECONDS))
        # The three arms hold the same source, and no export rewrote a file.
        self.assertEqual((set(seen["source"].values()), exports), ({GO_PROJECT["core/sum.go"]},
                                                                  [("original", ()), ("original_again", ()), ("slowed-0", ())]))
        self.assertEqual((seen["check"]["_units"], seen["check"]["_generator"], seen["check"]["_file"], seen["slowed"]),
                         (["core/sum.go"], "compiled", GO_PATH, 1.0))
        # The factor is the trial's: the owner's tolerance sets it.
        calls, marking = self.marking()
        with marking:
            found, exports, (seen,) = self.here({"slow": 3.0, "units": units}, [self.asked()], {"core": ["core/sum.go"]})
        self.assertEqual((calls, seen["marks"]["candidate"], seen["marks"]["original"]), ([("slowed-0", ["core/sum.go"], 3.0)], at(3.0), nothing))
        # A comparison marks nothing and is handed nothing: its judged arm is a candidate's commit.
        calls, marking = self.marking()
        with marking:
            found, exports, (seen,) = self.here({"commit": self.head}, [self.asked(calls={"bench_add": 3})], {})
        self.assertEqual((calls, seen["marks"], seen["handed"]), ([], {"original": nothing, "original_again": nothing, "candidate": nothing}, None))

    def test_what_marks_the_arms_puts_them_at_a_factor_of_zero_and_makes_them_the_original_again(self):
        nothing, at = {"slow": [], "knock": []}, {"slow": ["core/sum.go"], "knock": [], "factor": 0.0}
        with tempfile.TemporaryDirectory() as base:
            trees = {name: Path(base) / name for name in ("original", "original_again", "candidate")}
            for tree in trees.values():
                tree.mkdir()
            unit = {"language": "go", "slow": ["core/sum.go"]}
            marks = COMPILED.trial_arms(trees, "core", unit, {"slow": 1.0})
            self.assertEqual((marks.trees, marks.language, marks.slow), ([trees["original"], trees["original_again"]], "go", ["core/sum.go"]))
            read = lambda: {name: compiled.marked(tree, "go") for name, tree in trees.items()}  # noqa: E731
            self.assertEqual(read(), {"original": nothing, "original_again": nothing, "candidate": nothing})  # asking marks nothing
            calls, marking = self.marking()
            with marking:
                self.assertIsNone(marks.on())
                self.assertEqual(read(), {"original": at, "original_again": at, "candidate": nothing})
                marks.off()
                self.assertEqual(read(), {"original": nothing, "original_again": nothing, "candidate": nothing})
            self.assertEqual(calls, [("original", ["core/sum.go"], 0), ("original_again", ["core/sum.go"], 0),
                                     ("original", [], None), ("original_again", [], None)])
            # What it holds is its own: the unit's list may change behind it.
            unit["slow"].append("core/doc.go")
            self.assertEqual(marks.slow, ["core/sum.go"])
            # Nothing marks the arms of a leaf without a unit, of a language whose toolkit takes no factor, or of a
            # file the one command starts.
            for row, other in ((COMPILED, None), (COMPILED, {"language": "go", "slow": []}),
                               (COMPILED, {"language": "cpp", "slow": ["lib/core.c"]}), (NATIVE, unit)):
                self.assertIsNone(row.trial_arms(trees, "core", other, {"slow": 1.0}))
            plain = lambda tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None: None  # noqa: E731
            with patch.object(compiled.toolkit("go"), "build", plain):
                self.assertIsNone(COMPILED.trial_arms(trees, "core", unit, {"slow": 1.0}))

    def test_the_arms_of_the_original_are_marked_while_a_file_of_the_leaf_is_tried_and_at_no_other_time(self):
        files = [self.asked(), self.asked(GO_MORE_PATH), self.asked(GO_DOC_PATH, "doc"), self.asked(GO_OTHER_PATH, "other")]
        units = performance._units(self.root, GO_PLAN, files)
        self.assertEqual(units, {"core": {"language": "go", "slow": ["core/sum.go"]}, "doc": {"language": "go", "slow": []},
                                 "other": {"language": "go", "slow": ["other/sum.go"]}})
        calls, marking = self.marking()
        with marking:
            found, exports, runs = self.here({"slow": 1.0, "units": units}, files,
                                             {leaf: list(unit["slow"]) for leaf, unit in units.items()}, run=self.runs())
        self.assertEqual({path: item.get("reason") for path, item in found["files"].items()},
                         {GO_PATH: None, GO_MORE_PATH: None, GO_DOC_PATH: "no_own_compile_unit", GO_OTHER_PATH: None})
        # The marks, in order: a leaf's slowed export at the factor; then for each file of the leaf both arms of
        # the original at zero, and both plain again when the file is done. A tree's marks are one list with one
        # factor: they are that leaf's files and no other's. A leaf that has nothing to slow marks nothing.
        on = lambda source: [("original", [source], 0), ("original_again", [source], 0)]  # noqa: E731
        off = [("original", [], None), ("original_again", [], None)]
        self.assertEqual(calls, [("slowed-0", ["core/sum.go"], 1.0), *on("core/sum.go"), *off, *on("core/sum.go"), *off,
                                 ("slowed-2", ["other/sum.go"], 1.0), *on("other/sum.go"), *off])
        # Each file's runs: the first, which calibrates the contract, on the original as it is; the one that
        # calibrates the trial on the marked original; every measuring run of an original arm on a marked one,
        # the slowed arm's at the factor; and the run that is asked for the counts on the slowed arm.
        nothing = {"slow": [], "knock": []}
        kinds = [(arm, "counts" if options.get("counts") else "measure" if options.get("calls") is not None
                  else "marked" if "only" in options else "plain", marks) for arm, options, marks in runs]
        one = len(kinds) // 3
        self.assertEqual(len(kinds), 3 * one)
        for index, source in enumerate(("core/sum.go", "core/sum.go", "other/sum.go")):
            at = lambda factor: {"slow": [source], "knock": [], "factor": factor}  # noqa: E731
            mine = kinds[index * one:(index + 1) * one]
            self.assertEqual(mine[:2], [("original", "plain", nothing), ("original", "marked", at(0.0))], index)
            self.assertEqual({(arm, kind): marks for arm, kind, marks in mine[2:]},
                             {("original", "measure"): at(0.0), ("original_again", "measure"): at(0.0),
                              ("candidate", "measure"): at(1.0), ("candidate", "counts"): at(1.0)}, index)
        # When a file is done its arms of the original carry no mark: the next file is calibrated on the original
        # as it is, and nothing of a file's trial is left in an arm that other files are measured in.
        self.assertEqual([(item["original"], item["original_again"]) for item in self.left], [(nothing, nothing)] * 3)
        # The contract's numbers are the plain run's, the trial's calls the marked run's.
        tried = found["files"][GO_PATH]["cases"]["bench_add"]
        self.assertEqual((tried["calls"], tried["trial_calls"], tried["original_seconds"], found["files"][GO_PATH]["marked_seconds"]),
                         (12, 2, 0.01, 7.0))

    def test_nothing_marks_the_original_where_the_toolkit_takes_no_factor_and_no_run_is_of_a_marked_original(self):
        third = {"slow": 1.0, "units": {"core": {"language": "go", "slow": ["core/sum.go"]}}}
        nothing = {"slow": [], "knock": []}
        # A toolkit whose build takes none: its leaf is slowed by how the units are built, as a C leaf is, and
        # its trial is calibrated by its one run.
        plain = lambda tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None: None  # noqa: E731
        calls, marking = self.marking()
        with marking, patch.object(compiled.toolkit("go"), "build", plain):
            found, exports, (seen,) = self.here(third, [self.asked()], {"core": ["core/sum.go"]})
            self.assertEqual((calls, seen["handed"]), ([("slowed-0", ["core/sum.go"], None)], None))
            self.assertEqual(seen["marks"], {"original": nothing, "original_again": nothing,
                                             "candidate": {"slow": ["core/sum.go"], "knock": []}})
            script = self.runs()
            found, exports, runs = self.here(third, [self.asked()], {"core": ["core/sum.go"]}, run=script)
        self.assertEqual((script.marked, script.counting, {marks == nothing for arm, _, marks in runs if arm != "candidate"}), ([], [], {True}))
        self.assertEqual(sorted(found["files"][GO_PATH]["cases"]["bench_add"]), ["calls", "first", "status"])
        # Marks that can hold none: the same.
        calls, real = [], compiled.mark

        def mark(tree, language, slow=(), knock=()):
            calls.append((Path(tree).name, list(slow)))
            return real(tree, language, slow=slow, knock=knock)
        with patch.object(compiled, "mark", mark):
            found, exports, (seen,) = self.here(third, [self.asked()], {"core": ["core/sum.go"]})
        self.assertEqual((calls, seen["marks"]["original"], seen["marks"]["candidate"], seen["handed"]),
                         ([("slowed-0", ["core/sum.go"])], nothing, {"slow": ["core/sum.go"], "knock": []}, None))
        # A comparison of a Go file, whose toolkit does take a factor: nothing is marked, every run is of a tree
        # as it was exported, and none calibrates anything (the contract's calls are given).
        calls, marking = self.marking()
        script = self.runs()
        with marking:
            found, exports, runs = self.here({"commit": self.head}, [self.asked(calls={"bench_add": 3})], {}, run=script)
        self.assertEqual((calls, script.marked, script.counting, {marks == nothing for _, _, marks in runs},
                          {options["calls"]["bench_add"] for _, options, _ in runs}), ([], [], [], {True}, {3}))

    def test_a_mark_that_cannot_be_written_leaves_that_file_unmeasured_and_the_others_are_measured(self):
        files = [self.asked(), self.asked(GO_OTHER_PATH, "other")]
        third = {"slow": 1.0, "units": {"core": {"language": "go", "slow": ["core/sum.go"]},
                                        "other": {"language": "go", "slow": ["other/sum.go"]}}}
        sources = {"core": ["core/sum.go"], "other": ["other/sum.go"]}
        nothing = {"slow": [], "knock": []}
        for error in (OSError("no room on the device"), ValueError("the marks of the tree cannot be read")):
            # An arm of the original cannot be marked for the first leaf: its three arms would differ by more
            # than the factor, so its file is not measured. Nothing was found wrong with it.
            calls, marking = self.marking(lambda tree, slow, factor: error if (tree, slow, factor) == (
                "original_again", ["core/sum.go"], 0) else None)
            with marking:
                found, exports, runs = self.here(third, files, sources, run=self.runs())
            self.assertEqual(found["files"][GO_PATH], {"reason": performance.UNAVAILABLE, "run_seconds": 2.0, "cases": {}}, error)
            self.assertEqual((performance.UNAVAILABLE, found["reason"], found["files"][GO_OTHER_PATH]["reason"]),
                             ("export_unavailable", None, None))
            # The arm that was marked is the original again: the other leaf's file finds both as they were
            # exported, and is tried with its own marks.
            self.assertEqual(self.left[0], {"original": nothing, "original_again": nothing,
                                            "candidate": {"slow": ["core/sum.go"], "knock": [], "factor": 1.0}})
            first = next(index for index, (_, _, marks) in enumerate(runs) if marks.get("slow") == ["other/sum.go"])
            self.assertEqual([(arm, marks) for arm, _, marks in runs[:first]], [("original", nothing), ("original", nothing)])
            self.assertEqual(found["files"][GO_OTHER_PATH]["cases"]["bench_add"]["status"], "measured")
        # So with the slowed export itself: no file of that leaf is measured, and nothing is asked of its arms.
        calls, marking = self.marking(lambda tree, slow, factor: OSError("no room") if tree == "slowed-0" else None)
        with marking:
            found, exports, runs = self.here(third, files, sources, run=self.runs())
        self.assertEqual((found["files"][GO_PATH], found["files"][GO_OTHER_PATH]["reason"]), ({"reason": "export_unavailable"}, None))
        self.assertEqual([(name, slow) for name, slow, _ in calls][:2], [("slowed-0", ["core/sum.go"]), ("slowed-1", ["other/sum.go"])])
        self.assertEqual({tuple(marks.get("slow")) for _, _, marks in runs}, {(), ("other/sum.go",)})
        # Any other error of a mark is none of the tree's: it is raised.
        calls, marking = self.marking(lambda tree, slow, factor: KeyError("a fault of the verifier") if factor == 0 else None)
        with marking, self.assertRaises(KeyError):
            self.here(third, files, sources, run=self.runs())


class CountedTrialTests(Tree):
    """performance.trial for a file of a language whose slowdown counts its calls: what it makes of a workload
    that the file's measurement found never to enter its leaf. A Go module whose files are only read here."""
    FILES, BENCHES = GO_PROJECT, {GO_PATH: GO_BENCH}
    LANGUAGE, SOURCE, UNITS = "go", "core/sum.go", ["core/sum.go"]

    def test_the_trial_reads_a_workload_that_never_entered_its_leaf_as_no_criterion_and_the_contract_keeps_why(self):
        # What the file's measurement found (CountsTests): both workloads three times as long with the leaf
        # slowed, and the second made no call into the leaf's file.
        script = Counting(CountsTests.BOTH, slowed=CountsTests.UNITS, counted={"bench_b": counted(0)})
        cases = CountsTests.measure(self, script)
        asked = {"path": GO_PATH, "capability": "core", "check": GO_CHECK, "functions": [
            {"name": "bench_a", "measures": "Sums in the core package."}, {"name": "bench_b", "measures": "Sums in the other package."}]}
        answer, _ = self.trial([asked], GO_PLAN, {GO_PATH: {"reason": None, "run_seconds": 2.0, "cases": cases}})
        tried, = answer["files"]
        inside, outside = tried["cases"]
        self.assertEqual((inside["function"], inside["criterion"], inside["slowed_percent"], inside["language"]),
                         ("bench_a", True, 200.0, "go"))
        self.assertEqual(outside, {"function": "bench_b", "measures": "Sums in the other package.", "criterion": False,
                                   "reason": "leaf_not_entered", "calls": 4, "original_seconds": 1.0, "noise_percent": 0.0,
                                   "allowed_percent": 20, "widened": False, "slowed_percent": 200.0, "clock": "wall",
                                   "held_against": "original", "language": "go"})
        # Its designer's line says what was counted, not a number of the clock.
        self.assertEqual(performance.explained(outside, QUICK),
                         "bench_b: leaf_not_entered: the slowed build counted no call into this leaf's own source files while this "
                         "workload ran, so it does not run the leaf's code: what it calls is defined in other files. Time work "
                         "that calls a function those files define.")
        # The contract keeps the workload with its reason: it is measured in every comparison and decides nothing.
        contract = performance.build_contract(self.root, QUICK, self.head, {"kind": "local", "node": {}},
                                              [{**tried, "kind": "time"}], {}, 1.5)
        self.assertEqual([(case["id"], case["function"], case["criterion"], case.get("reason")) for case in contract["files"][0]["cases"]],
                         [("perf-1", "bench_a", True, None), ("perf-2", "bench_b", False, "leaf_not_entered")])
        self.assertEqual((contract["summary"]["criteria"], contract["summary"]["benchmarks"]), (1, 2))
        self.assertIs(performance._checked(contract), contract)


    def test_the_trial_keeps_the_plain_programs_numbers_for_the_contract_and_says_what_was_too_slow_with_the_marks(self):
        # What the file's measurement found (MarkedTrialTests): the first workload measured with the trial's own
        # calls, the second too slow in the marked run.
        script = Marking(MarkedTrialTests.TIMES, slowed=MarkedTrialTests.UNITS, trial_calls={"bench_a": 3},
                         remarked=lambda result, report: (result, {**report, "cases": {
                             **report["cases"], "bench_b": {"name": "bench_b", "too_slow": 61.23456}}}))
        found, _ = MarkedTrialTests.measure(self, script)
        asked = {"path": GO_PATH, "capability": "core", "check": GO_CHECK, "functions": [
            {"name": "bench_a", "measures": "Sums in the core package."}, {"name": "bench_b", "measures": "Steps in the core package."}]}
        answer, _ = self.trial([asked], GO_PLAN, {GO_PATH: found})
        tried, = answer["files"]
        measured, slow = tried["cases"]
        # The case of the contract: how often the workload is called in a run and what one call takes are the
        # original's as the project builds it, not the marked build's that the trial measured.
        self.assertEqual((measured["criterion"], measured["calls"], measured["original_seconds"], measured["slowed_percent"]),
                         (True, 12, 0.01, 200.0), measured)
        self.assertEqual([key for key in measured if key in ("trial_calls", "marked", "marked_seconds")], [])
        self.assertEqual(slow, {"function": "bench_b", "measures": "Steps in the core package.", "criterion": False, "reason": "too_slow",
                                "calls": 12, "call_seconds": 61.235, "marked": True, "language": "go"})
        said = performance.explained(slow, QUICK)
        self.assertTrue(said.startswith("bench_b: too_slow: to see whether this workload measures the leaf, the harness builds the "
                                        "project with a statement in every function of the leaf's own source files"), said)
        self.assertIn("one call of this workload takes longer than 60 seconds", said)
        contract = performance.build_contract(self.root, QUICK, self.head, {"kind": "local", "node": {}},
                                              [{**tried, "kind": "time"}], {}, 1.5)
        first, second = contract["files"][0]["cases"]
        self.assertEqual((first["calls"], first["original_seconds"], first["criterion"], second["criterion"], second["reason"]),
                         (12, 0.01, True, False, "too_slow"))
        self.assertIs(performance._checked(contract), contract)


class TrialTests(Tree):
    """performance.trial for compiled files: what it asks the toolkit and what it sends to its batch."""

    def file(self, path=PATH, leaf="core"):
        return {"path": path, "capability": leaf, "check": check(path=path), "functions": [
            {"name": item["name"], "measures": item["measures"]} for item in SENTENCES]}

    def test_the_units_of_a_compiled_leaf_are_asked_of_its_toolkit_and_sent_with_the_factor(self):
        answer, sent = self.trial([self.file(), self.file(TABLE_PATH, "table")])
        # Of the files the leaf alone owns, what the shell compiles: the source file, never the header.
        self.assertEqual(sent["third"], {"slow": 1.0, "units": {"core": {"language": "cpp", "slow": ["lib/core.c"]},
                                                                "table": {"language": "cpp", "slow": []}}})
        self.assertEqual((sent["sources"], sent["calibrate"], sent["original"]["commit"]),
                         ({"core": ["lib/core.c"], "table": []}, True, self.head))
        self.assertEqual([(item["path"], item["capability"], item["check"]["argv"][0], item["functions"]) for item in sent["asked"]],
                         [(PATH, "core", compiled.MARKER, ["bench_core_sum", "bench_other_sum"]),
                          (TABLE_PATH, "table", compiled.MARKER, ["bench_core_sum", "bench_other_sum"])])
        json.dumps(sent)  # a request to a node is JSON
        # Every case of such a file says its language, for the sentence its designer reads.
        self.assertEqual({case["language"] for item in answer["files"] for case in item["cases"]}, {"cpp"})

    def test_a_python_files_trial_names_no_unit(self):
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "timeout": 60}
        python = {"path": "tests/nanolize_contracts/core/bench_core.py", "capability": "core", "functions": [SENTENCES[0]],
                  "check": performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-2", "core",
                                                       "tests/nanolize_contracts/core/bench_core.py")}
        answer, sent = self.trial([python])
        self.assertEqual((sent["third"], sent["sources"]), ({"slow": 1.0}, {"core": []}))
        self.assertNotIn("language", answer["files"][0]["cases"][0])
        self.assertEqual(performance._units(self.root, PLAN, [python]), {})
        self.assertEqual(sent["asked"], [{"path": python["path"], "kind": "time", "capability": "core", "check": python["check"],
                                          "functions": ["bench_core_sum"], "limit": 60}])

    def test_a_leaf_that_owns_no_source_file_alone_has_no_unit(self):
        # The header's leaf and a leaf that shares its source file with another capability: none.
        shared = {**PLAN, "capabilities": [{**node, "files": [*node["files"], "lib/core.c"]} if node["id"] == "other" else node
                                           for node in PLAN["capabilities"]]}
        units = performance._units
        self.assertEqual(units(self.root, PLAN, [self.file(TABLE_PATH, "table")]), {"table": {"language": "cpp", "slow": []}})
        self.assertEqual(units(self.root, shared, [self.file()]), {"core": {"language": "cpp", "slow": []}})
        # A toolkit that could not be asked (it cannot read the tree with the shell, or is not there): none either,
        # and never an error of the trial; but that is said, since it is no leaf with nothing to slow.
        for error in (ValueError("the shell names no file of the tree"), OSError("unreadable"), RuntimeError("no cmake"),
                      NotImplementedError("not this shell"), subprocess.SubprocessError("cmake ended")):
            with patch.object(compiled.toolkit("cpp"), "units", side_effect=error):
                self.assertEqual(units(self.root, PLAN, [self.file()]), {"core": {"language": "cpp", "slow": [], "unasked": True}})
                # The real batch: no export is made, nothing is built, and every function says that the trial
                # could not be made, in the words of a toolchain that is not there.
                with patch.object(performance, "_time_file", side_effect=AssertionError("nothing is run")):
                    found = performance.trial(self.root, PLAN, [self.file()], QUICK, {"light_seconds": 60}, time.time() + 600)
            tried, = found["files"]
            self.assertEqual((tried["reason"], [(case["criterion"], case["reason"]) for case in tried["cases"]]),
                             ("trial_unavailable", [(False, "trial_unavailable")] * 2), error)
        self.assertIn("Nothing was found wrong with it", performance.explained(tried["cases"][0], QUICK))
        # Any other error of a toolkit is a fault of the verifier and is raised.
        with patch.object(compiled.toolkit("cpp"), "units", side_effect=KeyError("a fault")), self.assertRaises(KeyError):
            units(self.root, PLAN, [self.file()])
        # The real batch: no export is made for such a leaf, nothing is built, and every function says why.
        with patch.object(performance, "_time_file", side_effect=AssertionError("nothing is run")):
            found = performance.trial(self.root, PLAN, [self.file(TABLE_PATH, "table")], QUICK, {"light_seconds": 60},
                                      time.time() + 600)
        tried, = found["files"]
        self.assertEqual((tried["reason"], [(case["criterion"], case["reason"], case["language"]) for case in tried["cases"]]),
                         ("no_own_compile_unit", [(False, "no_own_compile_unit", "cpp")] * 2))
        self.assertIn("nothing of this leaf can be built without optimisation alone", performance.explained(tried["cases"][0], QUICK))

    def test_the_units_are_what_the_row_of_the_files_generator_says_of_the_leaf(self):
        # A file that names its language is asked of that language's row, whatever its check's words are: the
        # row is given the leaf and the leaf's files of the round, and its answer travels as it is.
        asked = []

        class Row(type(COMPILED)):
            def units(self, tree, plan, leaf, files):
                asked.append((Path(tree), plan is PLAN, leaf, [item["path"] for item in files]))
                return {"language": "go", "slow": ["core/sum.go"]}
        named = {**self.file(), "language": "go"}
        second = {**self.file(TABLE_PATH, "core"), "language": "go"}
        python = {"path": PURE_PATH, "capability": "pure", "check": PURE_CHECK, "functions": [SENTENCES[0]]}
        with patch.dict(benchmark_generators.ROWS, {"compiled": Row()}):
            answer, sent = self.trial([named, second, python])
        self.assertEqual(asked, [(self.root, True, "core", [PATH, TABLE_PATH])])  # once a leaf, and of no Python leaf
        self.assertEqual(sorted(sent["third"]["units"]), ["core"])
        self.assertEqual((sent["third"]["units"]["core"], sent["sources"]["core"]),
                         ({"language": "go", "slow": ["core/sum.go"]}, ["core/sum.go"]))
        # What the batch is asked names the language of a file that named it, for the row to be found again there.
        self.assertEqual([item.get("language") for item in sent["asked"]], ["go", "go", None])
        self.assertEqual({case["language"] for case in answer["files"][0]["cases"]}, {"go"})

    def test_the_limit_a_run_was_ended_for_is_kept_on_every_case_for_its_designers_line(self):
        limit = {"kind": "processes", "allowed": 4096, "seen": 5000}
        answer, _ = self.trial([self.file()], found={PATH: {"reason": "over_limit", "run_seconds": 2.0, "cases": {}, "limit": limit}})
        tried, = answer["files"]
        self.assertEqual((tried["reason"], [(case["criterion"], case["reason"], case["limit"]) for case in tried["cases"]]),
                         ("over_limit", [(False, "over_limit", limit)] * 2))
        self.assertEqual(performance.explained(tried["cases"][0], QUICK),
                         "bench_core_sum: over_limit: the file's run on the original was ended for a limit of a benchmark's run "
                         "(it had 5000 processes and threads; 4096 are allowed). Time a workload that starts fewer processes "
                         "and threads and holds less memory at once.")
        # A file whose run said nothing of a limit has no such key.
        answer, _ = self.trial([self.file()], found={PATH: {"reason": "too_slow", "run_seconds": 2.0, "cases": {}}})
        self.assertEqual([key for case in answer["files"][0]["cases"] for key in case if key == "limit"], [])

    def test_a_build_that_failed_is_kept_on_every_case_for_its_designers_line(self):
        build = {"status": "failed", "places": [{"file": PATH, "line": 9, "word": "'core_total' was not declared in this scope"}]}
        answer, _ = self.trial([self.file()], found={PATH: {"reason": "build_failed_on_original", "run_seconds": 0.0,
                                                            "cases": {}, "build": build}})
        tried, = answer["files"]
        self.assertEqual((tried["reason"], [case.get("build") for case in tried["cases"]]), ("build_failed_on_original", [build] * 2))
        self.assertEqual(performance.explained(tried["cases"][0], QUICK),
                         "bench_core_sum: build_failed_on_original: the file did not build against the original: " + PATH
                         + ":9: 'core_total' was not declared in this scope. A benchmark file may include or import only what "
                         "the project's public interface and the language's standard library give.")


class ContractTests(Tree):
    """The contract and a comparison's record say which language a compiled file is written and built in."""

    def tried(self, criterion=True):
        """The file as a trial hands it to the contract."""
        numbers = {"calls": 12, "original_seconds": 0.001, "noise_percent": 2.0, "allowed_percent": 20, "widened": False}
        cases = [{"function": "bench_core_sum", "measures": SENTENCES[0]["measures"], "criterion": criterion, "language": "cpp",
                  "build": {"status": "failed"}, **numbers, "slowed_percent": 300.0, **({} if criterion else {"reason": "too_noisy"})}]
        return {"path": PATH, "kind": "time", "capability": "core", "check": CHECK, "reason": None, "run_seconds": 1.2, "cases": cases}

    def contract(self, *files):
        return performance.build_contract(self.root, QUICK, self.head, {"kind": "local", "node": {}}, list(files),
                                          {"other": "designer_declined"}, 1.5)

    def test_a_compiled_files_record_names_its_language_and_its_check_holds_the_shell(self):
        contract = self.contract(self.tried())
        item, = contract["files"]
        self.assertEqual((item["language"], item["check"], item["kind"], item["run_seconds"]), ("cpp", CHECK, "time", 1.2))
        self.assertEqual(compiled.parse_command(item["check"]["argv"])["shell"], compiled.toolkit("cpp").check_shell(SHELL))
        # A case keeps what a contract's case keeps: nothing of what the trial said for the file's designer alone.
        self.assertEqual(sorted(item["cases"][0]), ["allowed_percent", "calls", "criterion", "function", "id", "measures",
                                                    "noise_percent", "original_seconds", "slowed_percent", "widened"])
        self.assertIs(performance._checked(contract), contract)
        with tempfile.TemporaryDirectory() as directory:
            performance.write_contract(directory, contract)
            self.assertEqual(performance.contract(directory)["files"][0]["language"], "cpp")

    def test_a_python_files_record_names_no_language(self):
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "timeout": 60}
        python = {**self.tried(), "check": performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-2",
                                                                       "core", PATH)}
        for item in (python, {**python, "language": "python"}):
            contract = self.contract(item)
            self.assertNotIn("language", contract["files"][0])
            self.assertNotIn("language", performance._benchmark(contract["files"][0], contract["files"][0]["cases"][0]))
        # A file that names its language keeps it, also where its check's words do not say it.
        self.assertEqual(performance._spoken({**python, "language": "node"}), "node")
        self.assertEqual((performance._spoken(self.tried()), performance._spoken(python)), ("cpp", None))

    def test_a_contract_whose_file_names_a_language_that_is_not_its_checks_is_not_read(self):
        def changed(change):
            value = json.loads(json.dumps(self.contract(self.tried())))
            change(value["files"][0])
            return value
        python = {"name": "performance-core-1", "argv": [sys.executable, "-B", PATH], "compare": "exit", "timeout": 60}
        for label, change in (("another compiled language", lambda item: item.update(language="go")),
                              ("Python, whose files name none", lambda item: item.update(language="python")),
                              ("Python on a file the one command starts", lambda item: item.update(check=python, language="python")),
                              ("a language whose generator has no row", lambda item: item.update(language="node")),
                              ("a language on a file the one command starts", lambda item: item.update(check=python)),
                              ("no language at all", lambda item: item.update(language=None))):
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "names a language that is not its check's"):
                    performance._checked(changed(change))
                with patch.object(performance, "_batch", side_effect=AssertionError("nothing is measured")):
                    record = performance.compare({"performance": dict(QUICK)}, {}, changed(change),
                                                 original={"root": self.root, "commit": self.head},
                                                 candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 60)
                self.assertEqual((record["status"], record["reason"]), ("not_evaluated", "contract_not_readable"))
        # A compiled file's record without the key (one nobody wrote so) is read: the check says the language.
        self.assertTrue(performance._checked(changed(lambda item: item.pop("language"))))

    def compared(self, contract, path, measured):
        """The record of a comparison whose batch found ``measured`` of the contract's file at ``path``."""
        found = ({path: measured}, {"cpu": {"kind": "local", "node": {}}}, None, {})
        with patch.object(performance, "_batches", return_value=found):
            return performance.compare({"performance": dict(QUICK)}, {}, contract, original={"root": self.root, "commit": self.head},
                                       candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 60)

    def test_the_contract_keeps_which_build_a_workload_was_held_against_and_from_how_much_it_counts(self):
        tried = self.tried()
        tried["cases"][0].update(held_against="original_again", needed_percent=92.0)
        contract = self.contract(tried)
        case, = contract["files"][0]["cases"]
        self.assertEqual((case["held_against"], case["needed_percent"], case["criterion"]), ("original_again", 92.0, True))
        self.assertIs(performance._checked(contract), contract)
        # A case that says neither (a file the one command starts, a language slowed by a factor) keeps neither.
        self.assertEqual([key for key in self.contract(self.tried())["files"][0]["cases"][0] if key in ("held_against", "needed_percent")], [])

    def test_a_comparisons_record_says_which_build_the_candidate_was_held_against_and_what_went_out_of_its_tree(self):
        times = {"original": 1.4, "original_again": 1.0, "candidate": 1.9}
        contract = self.contract(self.tried())
        measured = {"reason": None, "cases": {"bench_core_sum": BuildsTests.measure(self, times)}}
        record = self.compared(contract, PATH, {**measured, "products_removed": {"elf": 1, "archive": 2}})
        benchmark, = record["benchmarks"]
        # The owner's record of a compiled file's benchmark: the build of the original the candidate was held
        # against, by how much the other build differed from it, and the tolerance that held.
        self.assertEqual((record["status"], benchmark["status"], benchmark["confirmed"], benchmark["slower_percent"], benchmark["allowed_percent"],
                          benchmark["held_against"], benchmark["builds_percent"], benchmark["tolerance_percent"]),
                         ("failed", "slower", True, 90.0, 50, "original_again", 40.0, 20))
        # And the compiled files that went out of the candidate's export before anything was built: by kind, how many.
        self.assertEqual(record["products_removed"], {"elf": 1, "archive": 2})
        for nothing in ({}, {"products_removed": {}}, {"products_removed": ["elf"]}):
            self.assertNotIn("products_removed", self.compared(contract, PATH, {**measured, **nothing}), nothing)
        # And where the file's runs had no processor of their own (none could be had in time): the record says so.
        self.assertIs(self.compared(contract, PATH, {**measured, "cpus_shared": True})["cpus_shared"], True)
        for nothing in ({}, {"cpus_shared": False}, {"cpus_shared": "yes"}):
            self.assertNotIn("cpus_shared", self.compared(contract, PATH, {**measured, **nothing}), nothing)
        # A file the one command starts, with the same times: its record is what it always was.
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "timeout": 60}
        python = {**self.tried(), "check": performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-2", "core", PATH)}
        plain = {"reason": None, "cases": {"bench_core_sum": BuildsTests.measure(self, times, check=measure.CHECK)}}
        record = self.compared(self.contract(python), PATH, plain)
        benchmark, = record["benchmarks"]
        self.assertEqual((record["status"], benchmark["status"], benchmark["slower_percent"]), ("passed", "passed", 35.7))
        self.assertEqual(([key for key in benchmark if key in ("held_against", "builds_percent", "tolerance_percent", "language")],
                          "products_removed" in record, "cpus_shared" in record), ([], False, False))

    def test_an_author_whose_candidate_does_not_build_for_a_benchmark_file_is_told_its_own_places(self):
        from nanolize import performance_evidence
        told = {"places": [{"where": "lib/core.c:19", "type": "error"}], "benchmark_places": 2, "undefined_references": 3}
        contract = self.contract(self.tried())
        measured = {"reason": None, "cases": {"bench_core_sum": {"status": "error", "calls": 12, "error_type": "build_failed",
                                                                 "build_told": told}}}
        record = self.compared(contract, PATH, measured)
        benchmark, = record["benchmarks"]
        self.assertEqual((record["status"], benchmark["status"], benchmark["error_type"], benchmark["build_told"]),
                         ("failed", "error", "build_failed", told))
        # What the author's feedback says of it: the candidate's own file and line, how many places lie in the
        # benchmark's own files and how many names the linker found defined nowhere. No word of a compiler, and
        # nothing of the benchmark's text or path.
        finding, = performance_evidence._findings({"selection": {"kept": ["core"]}}, [benchmark])["findings"]
        self.assertEqual((finding["result"], finding["error_type"], finding["build"]),
                         ("error", "build_failed", {"places": [{"where": "lib/core.c:19", "type": "error"}], "benchmark_places": 2,
                                                    "undefined_references": 3}))
        self.assertNotIn("bench_core", json.dumps(finding))
        # And the feedback says what those fields are, in the one text a command's failed build is told with; it
        # has no word on a benchmark command, since no finding is one. (Before, a designed benchmark that did
        # not build reached its author in fields no sentence named.)
        plan = {"selection": {"kept": ["core"]}}
        feedback = performance_evidence.author_feedback(plan, record, 1)
        self.assertEqual((feedback["build"], list(feedback)), (
            performance_evidence.prompts.text("author.feedback.performance.build"),
            ["status", "findings", "omitted_findings", "repairs_left", "guidance", "build", "scope"]))
        self.assertIn("result error with error_type build_failed (a designed benchmark of a compiled language)", feedback["build"])
        # "for a designed benchmark like errors count once": the kernel's digest of a failed build keeps one row for
        # the errors of one type in the benchmark's own source, so the field says that there are some, not how many.
        self.assertIn("for a designed benchmark like errors count once", feedback["build"])
        from nanolize import verification
        rows = verification._build_errors(Path(self.root), [{"file": PATH, "line": line, "word": "error: no member named total"}
                                                            for line in (3, 5, 8, 13)], (PATH,))
        self.assertEqual(rows, [{"type": "CompileError", "origin": "verifier"}])  # four errors in the benchmark's own file
        self.assertEqual(performance._author_told({"output_errors": rows})["build_told"]["benchmark_places"], 1)
        # A place that is no file and line of a tree, and a count that is none, are not passed on.
        odd = {"places": [{"where": "/etc/passwd:1", "type": "error"}, {"where": "lib/core.c:x", "type": "error"},
                          {"where": "lib/core.c:7", "type": "'core_total' was not declared"}], "benchmark_places": "many",
               "undefined_references": -1}
        record = self.compared(contract, PATH, {"reason": None, "cases": {"bench_core_sum": {**measured["cases"]["bench_core_sum"],
                                                                                           "build_told": odd}}})
        finding, = performance_evidence._findings({"selection": {"kept": ["core"]}}, record["benchmarks"])["findings"]
        self.assertEqual(finding["build"], {"places": [], "benchmark_places": 0})
        # A candidate whose build did not end in its time, and any other error of a function, say no place.
        for case in ({"status": "error", "calls": 12, "error_type": "build_timed_out", "build_told": told},
                     {"status": "error", "calls": 12, "error_type": "signal_11", "build_told": told},
                     {"status": "error", "calls": 12, "error_type": "build_failed"}):
            record = self.compared(contract, PATH, {"reason": None, "cases": {"bench_core_sum": case}})
            finding, = performance_evidence._findings({"selection": {"kept": ["core"]}}, record["benchmarks"])["findings"]
            self.assertNotIn("build", finding, case)
            # The text of a build is read where the error's type is a build's (the entry says what build_timed_out
            # is, and that such a finding may have no build), and not for any other error of a function.
            self.assertEqual("build" in performance_evidence.author_feedback(plan, record, 1),
                             case["error_type"] in performance._BUILD_ERRORS.values(), case)

    def test_a_comparisons_record_carries_the_language_of_each_benchmark(self):
        contract = self.contract(self.tried())
        measured = {"reason": None, "cases": {"bench_core_sum": {"status": "error", "calls": 12, "error_type": "build_failed"}}}
        found = ({PATH: measured}, {"cpu": {"kind": "local", "node": {}}}, None, {})
        with patch.object(performance, "_batches", return_value=found) as sent:
            record = performance.compare({"performance": dict(QUICK)}, {}, contract, original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 60)
        benchmark, = record["benchmarks"]
        self.assertEqual((record["status"], benchmark["language"], benchmark["status"], benchmark["error_type"], benchmark["file"]),
                         ("failed", "cpp", "error", "build_failed", PATH))
        # What the batch is asked: the contract's check and calls, and no unit (the judged arm is the candidate's commit).
        asked, = sent.call_args.args[3]
        self.assertEqual((asked["check"], asked["calls"], asked["decisive"], sent.call_args.args[2], asked["language"]),
                         (CHECK, {"bench_core_sum": 12}, ["bench_core_sum"], {"commit": self.head}, "cpp"))


class ExplainedTests(unittest.TestCase):
    """One line for the designer of a compiled benchmark that is no criterion."""

    def said(self, reason, claimed=False, **more):
        case = {"function": "bench_x", "reason": reason, "language": "cpp", "slowed_percent": 6.5, "allowed_percent": 20,
                "needed_percent": 50, **more}
        return performance.explained(case, QUICK, claimed=claimed)

    def test_a_compiled_case_has_the_sentences_of_a_leaf_that_is_built(self):
        self.assertEqual(self.said("slowdown_not_detected"),
                         "bench_x: slowdown_not_detected: with this leaf's own source files built without optimisation this "
                         "workload ran 6.5% slower than the better of two builds of the original; a candidate may be 20% slower. "
                         "Two builds of one source differ of themselves, so a workload counts as one that measures this leaf "
                         "only from 50% on. Time a workload that spends its time in code those files compile: functions they "
                         "define, not what a header, a template or a generic function brings into the files that use it.")
        self.assertEqual(self.said("no_own_compile_unit"),
                         "bench_x: no_own_compile_unit: nothing of this leaf can be built without optimisation alone (it owns no "
                         "source file that is compiled by itself, or shares its crate or package with other capabilities), so no "
                         "workload can be shown to measure it.")
        self.assertEqual(self.said("trial_unavailable"),
                         "bench_x: trial_unavailable: the toolchain that builds this language's files is not there where the "
                         "job's checks run, so the file could not be tried. Nothing was found wrong with it.")
        self.assertEqual(self.said("fails_on_original", error_type="std.runtime_error"),
                         "bench_x: fails_on_original: the function failed std.runtime_error on the original.")
        self.assertEqual(self.said("fails_when_slowed", error_type="signal_11"),
                         "bench_x: fails_when_slowed: the function failed signal_11 with this leaf's own source files built "
                         "without optimisation, and did not on the original.")
        self.assertEqual(self.said("slowed_run_stopped"),
                         "bench_x: slowed_run_stopped: with this leaf's own source files built without optimisation the file's "
                         "run did not end in its time. Time a smaller input.")
        self.assertEqual(self.said("not_reported"),
                         "bench_x: not_reported: the verifier's runner did not call it: the file registers no such benchmark, "
                         "or the file's run ended before its turn.")
        # Every sentence of the table is the compiled case's and not the one a Python file's designer reads.
        for reason, sentence in performance._EXPLAINED_COMPILED.items():
            native = performance.explained({"function": "bench_x", "reason": reason, "slowed_percent": 6.5}, QUICK)
            self.assertNotEqual(self.said(reason), native, reason)
            self.assertIn(sentence(FIELDS).split("{")[0], self.said(reason), reason)
            for word in ("raised", "imported", "Python", "function of this leaf taking", "functions made slower"):
                self.assertNotIn(word, self.said(reason), reason)
        # What holds of any workload is said in the words it always was.
        for reason in ("too_noisy", "too_slow", "original_failed", "budget_exhausted"):
            self.assertEqual(self.said(reason, noise_percent=30.0),
                             performance.explained({"function": "bench_x", "reason": reason, "noise_percent": 30.0}, QUICK))

    def test_a_failed_build_is_told_with_its_places_and_one_that_ran_out_of_time_with_its_limit(self):
        end = (" A benchmark file may include or import only what the project's public interface and the language's standard "
               "library give.")
        start = "bench_x: build_failed_on_original: the file did not build against the original"
        places = [{"file": PATH, "line": 9, "word": "'core_total' was not declared in this scope"},
                  {"file": "bench_core.o", "line": None, "word": "undefined reference to `gone'"},  # a linker names no line
                  "no place at all"]
        self.assertEqual(self.said("build_failed_on_original", build={"status": "failed", "places": places}),
                         start + ": " + PATH + ":9: 'core_total' was not declared in this scope; bench_core.o: undefined reference "
                         "to `gone'." + end)
        self.assertEqual(self.said("build_failed_on_original", build={"status": "timed_out", "limit": 1800}),
                         start + " in 1800 seconds." + end)
        self.assertEqual(self.said("build_failed_on_original", build={"status": "failed"}), start + "." + end)
        self.assertEqual(self.said("build_failed_on_original"), start + "." + end)

    def test_a_benchmark_of_a_claim_reads_what_decides_for_a_claim(self):
        said = self.said("slowdown_not_detected", claimed=True)
        self.assertEqual(said, "bench_x: slowdown_not_detected: with this capability's own source files built without optimisation "
                               "this workload ran 6.5% slower than the better of two builds of the original; a candidate may be "
                               "20% slower, and two builds of one source differ of themselves, so a workload counts as one that "
                               "measures this capability only from 50% on. So it is measured and decides nothing. It decides when "
                               "the work the claim is about, which enters through this capability, is most of what it times and "
                               "runs in code those files compile: build inputs in the benchmark's setup and time the same path "
                               "the project's own measurement times.")
        # Where a claim's sentence does not differ, the compiled leaf's stands.
        self.assertEqual(self.said("no_own_compile_unit", claimed=True), self.said("no_own_compile_unit"))

    def test_a_language_that_is_slowed_by_a_factor_reads_of_functions_that_take_their_time_again(self):
        for language in ("go", "rust"):
            self.assertEqual(self.said("slowdown_not_detected", language=language),
                             "bench_x: slowdown_not_detected: with every function of this leaf's own source files taking twice "
                             "as long this workload ran 6.5% slower; a candidate may be 20% slower. Time a workload that spends "
                             "its time in the functions those files define.")
            self.assertEqual(self.said("slowdown_not_detected", claimed=True, language=language),
                             "bench_x: slowdown_not_detected: with every function of this capability's own source files taking "
                             "twice as long this workload ran 6.5% slower; a candidate may be 20% slower. So it is measured and "
                             "decides nothing. It decides when the work the claim is about, which enters through this "
                             "capability, is most of what it times: build inputs in the benchmark's setup and time the same "
                             "path the project's own measurement times.")
            self.assertEqual(self.said("fails_when_slowed", language=language, error_type="panic"),
                             "bench_x: fails_when_slowed: the function failed panic with the functions of this leaf's own source "
                             "files made slower, and did not on the original.")
            # A workload that is too slow as the project is built reads what any workload reads: the contract is
            # calibrated on the plain program.
            self.assertEqual(self.said("too_slow", language=language),
                             performance.explained({"function": "bench_x", "reason": "too_slow"}, QUICK))
            self.assertIn("one call takes longer than 5 seconds", self.said("too_slow", language=language))  # the plain call's limit
            # One that is short enough so and too slow with the slowdown's statement in every function of the
            # leaf's files (the trial's builds: ``marked``) is told what the marks cost, and their limit.
            self.assertEqual(self.said("too_slow", language=language, marked=True),
                             "bench_x: too_slow: to see whether this workload measures the leaf, the harness builds the project "
                             "with a statement in every function of the leaf's own source files, which costs some tens of "
                             "nanoseconds at each call into them. Built so, one call of this workload takes longer than 60 "
                             "seconds, or the file's run did not end in its time: the workload makes very many calls into those "
                             "files. Time fewer calls that each do more.")
            for reason, sentence in performance._EXPLAINED_FACTOR.items():
                said = self.said(reason[:-len("_marked")], language=language, marked=True) if reason.endswith("_marked") \
                    else self.said(reason, language=language)
                self.assertIn(sentence(FIELDS).split("{")[0], said, reason)
                self.assertNotIn("without optimisation", said, reason)
            # Where the slowdown is not what a sentence speaks of, the one of every compiled language stands.
            for reason in ("build_failed_on_original", "trial_unavailable", "fails_on_original", "not_reported"):
                self.assertEqual(self.said(reason, language=language), self.said(reason), reason)
        # The owner's tolerance sets the factor, as for a Python leaf: three times as wide, four times as long.
        wide = performance.explained({"function": "bench_x", "reason": "slowdown_not_detected", "language": "go",
                                      "slowed_percent": 12.0, "allowed_percent": 150}, performance.normalize({"tolerance_percent": 150}))
        self.assertIn("with every function of this leaf's own source files taking 4 times as long this workload ran 12% slower", wide)
        # The sentence is the row's of the case's language, by how that language's toolkit slows.
        sentence = COMPILED.sentence
        self.assertIs(sentence("slowdown_not_detected", False, "go"), performance._EXPLAINED_FACTOR["slowdown_not_detected"])
        self.assertIs(sentence("slowdown_not_detected", True, "rust"), performance._EXPLAINED_FACTOR_CLAIM["slowdown_not_detected"])
        self.assertIs(sentence("no_own_compile_unit", True, "go"), performance._EXPLAINED_FACTOR["no_own_compile_unit"])
        self.assertIs(sentence("slowdown_not_detected", False, "cpp"), performance._EXPLAINED_COMPILED["slowdown_not_detected"])
        self.assertIs(sentence("slowdown_not_detected", True, "cpp"), performance._EXPLAINED_COMPILED_CLAIM["slowdown_not_detected"])
        self.assertIs(sentence("slowdown_not_detected"), performance._EXPLAINED_COMPILED["slowdown_not_detected"])
        self.assertEqual((sentence("too_slow", False, "cpp"), sentence("too_noisy", False, "go"), NATIVE.sentence("too_slow", False, "go"),
                          sentence("too_slow", False, "go"), sentence("too_slow_marked", False, "cpp")), (None, None, None, None, None))
        self.assertIs(sentence("too_slow_marked", False, "rust"), performance._EXPLAINED_FACTOR["too_slow_marked"])
        self.assertEqual((performance.MAX_CALL_SECONDS, performance.MARKED_CALL_SECONDS), (5.0, 60.0))
        # A toolkit whose build takes no factor slows as C's does, and its leaves read those sentences.
        with patch.object(compiled.toolkit("go"), "build", lambda tree, spec, kind, files, out, slow=(), knock=(): None):
            self.assertEqual(self.said("slowdown_not_detected", language="go"), self.said("slowdown_not_detected"))

    def test_a_workload_that_never_entered_its_leaf_reads_what_was_counted(self):
        for language in ("go", "rust"):
            self.assertEqual(self.said("leaf_not_entered", language=language),
                             "bench_x: leaf_not_entered: the slowed build counted no call into this leaf's own source files "
                             "while this workload ran, so it does not run the leaf's code: what it calls is defined in other "
                             "files. Time work that calls a function those files define.")
            # A benchmark of a claim: it is measured all the same, and is told when it would decide.
            self.assertEqual(self.said("leaf_not_entered", claimed=True, language=language),
                             "bench_x: leaf_not_entered: the slowed build counted no call into this capability's own source "
                             "files while this workload ran, so it is measured and decides nothing. It decides when the work "
                             "the claim is about enters through this capability: call what those files define, as the "
                             "project's own measurement does.")
            # No number of the clock stands in either: the reason is no measurement.
            for claimed in (False, True):
                self.assertNotRegex(self.said("leaf_not_entered", claimed=claimed, language=language), r"[0-9]")
        sentence = COMPILED.sentence
        self.assertIs(sentence("leaf_not_entered", False, "go"), performance._EXPLAINED_FACTOR["leaf_not_entered"])
        self.assertIs(sentence("leaf_not_entered", True, "rust"), performance._EXPLAINED_FACTOR_CLAIM["leaf_not_entered"])
        # The sentences are of the languages whose slowdown counts: no other row or language has one.
        self.assertEqual((sentence("leaf_not_entered", False, "cpp"), sentence("leaf_not_entered", True, "cpp"),
                          NATIVE.sentence("leaf_not_entered", False, "go")), (None, None, None))
        for table in (performance._EXPLAINED, performance._EXPLAINED_COMPILED, performance._EXPLAINED_COMPILED_CLAIM):
            self.assertNotIn("leaf_not_entered", table)

    def test_the_pages_have_words_for_a_workload_that_never_entered_its_leaf(self):
        assets = Path(performance.__file__).parent / "assets"
        page, report = ((assets / name).read_text(encoding="utf-8") for name in ("run-dashboard.js", "report.js"))
        words = "its benchmark made no call into the source files of its capability"
        self.assertIn('leaf_not_entered: "%s"' % words, page)
        self.assertIn('leaf_not_entered:"%s"' % words, report)
        # The run page in Chinese shows the reason in Chinese, as it shows every reason a claim is not measured for.
        worded = re.search(r"const CLAIM_REASONS = \{(.*?)\};", page, re.S).group(1)
        reasons = re.findall(r'\b([a-z_]+): "((?:[^"\\]|\\.)*)"', worded)
        self.assertEqual(sorted(code for code, _ in reasons), sorted(performance.NOT_MEASURED))
        chinese = "[%s-%s]" % (chr(0x4e00), chr(0x9fff))
        for code, said in reasons:
            self.assertRegex(page, '"' + re.escape(said) + '": "[^"]*' + chinese, code)

    def test_a_leaf_that_does_not_build_slowed_reads_that_nothing_is_wrong_with_the_file(self):
        places = [{"file": "lib/core.c", "line": 12, "word": "undefined reference to `core_step'"}]
        end = ", so no workload can be shown to measure this leaf. Nothing was found wrong with the file, and nobody is asked for it again."
        for language, start in (("cpp", "the project does not build with this leaf's own source files compiled without optimisation"),
                                ("go", "the project does not build with the slowdown's statement in the functions of this leaf's own source files"),
                                ("rust", "the project does not build with the slowdown's statement in the functions of this leaf's own source files")):
            start = "bench_x: slowed_build_failed: " + start
            # With the places of the build, for whoever reads the owner's record; with its limit where it did not
            # end in its time; with what the toolkit said where no place was named.
            self.assertEqual(self.said("slowed_build_failed", language=language, build={"status": "failed", "places": places}),
                             start + ": lib/core.c:12: undefined reference to `core_step'" + end)
            self.assertEqual(self.said("slowed_build_failed", language=language, build={"status": "timed_out", "limit": 1800}),
                             start + " in 1800 seconds" + end)
            self.assertEqual(self.said("slowed_build_failed", language=language, build={"status": "failed", "error": "the linker said nothing"}),
                             start + ": the linker said nothing" + end)
            self.assertEqual(self.said("slowed_build_failed", language=language), start + end)
            # A benchmark of a claim reads the same: nothing of it differs for a claim.
            self.assertEqual(self.said("slowed_build_failed", claimed=True, language=language), start + end)
        sentence = COMPILED.sentence
        self.assertIs(sentence("slowed_build_failed", False, "cpp"), performance._EXPLAINED_COMPILED["slowed_build_failed"])
        self.assertIs(sentence("slowed_build_failed", False, "go"), performance._EXPLAINED_FACTOR["slowed_build_failed"])
        self.assertNotIn("slowed_build_failed", performance._EXPLAINED)  # no file of the one command is built

    def test_a_run_that_was_ended_for_a_limit_says_which(self):
        start = "bench_x: over_limit: the file's run on the original was ended for a limit of a benchmark's run"
        end = ". Time a workload that starts fewer processes and threads and holds less memory at once."
        for more in ({}, {"language": "cpp"}, {"language": "go"}):  # of any language: the sentence is the kernel's own
            case = {"function": "bench_x", "reason": "over_limit", **more}
            self.assertEqual(performance.explained({**case, "limit": {"kind": "processes", "allowed": 4096, "seen": 5000}}, QUICK),
                             start + " (it had 5000 processes and threads; 4096 are allowed)" + end)
            self.assertEqual(performance.explained({**case, "limit": {"kind": "memory", "allowed": 1024, "seen": 2048.5}}, QUICK),
                             start + " (its processes held 2048.5 megabytes of memory; 1024 are allowed)" + end)
            for nothing in (None, {}, {"kind": "time", "allowed": 3, "seen": 4}, "processes"):
                self.assertEqual(performance.explained({**case, "limit": nothing}, QUICK), start + end)
            self.assertEqual(performance.explained(case, QUICK), start + end)

    def test_a_python_case_reads_the_sentences_it_always_read(self):
        case = {"function": "bench_x", "reason": "slowdown_not_detected", "slowed_percent": 6.5, "allowed_percent": 20}
        self.assertEqual(performance.explained(case, QUICK),
                         "bench_x: slowdown_not_detected: with the functions of this leaf that are made slower taking twice "
                         "as long this workload ran 6.5% slower; a candidate may be 20% slower. Time a workload that spends "
                         "its time in this leaf, in what is made slower of it: each function written with def and not with "
                         "async def in the Python files that are this leaf's alone, a method and a generator too, and, in a "
                         "job with an external contract, each such function the contract gives this leaf in a file it "
                         "shares; the body of an async function is not made slower itself, nor is a lambda, nor what a "
                         "module runs while it is imported or a class body runs, and what they call of those functions is.")
        self.assertEqual(performance.explained({"function": "bench_x", "reason": "fails_on_original", "error_type": "ValueError"},
                                               QUICK), "bench_x: fails_on_original: the function raised ValueError on the original.")


class BatchTests(unittest.TestCase):
    """What a node is asked for a batch with compiled files: the builds of their arms beside the runs."""

    def file(self, leaf="core", language="cpp", **more):
        made = check() if language == "cpp" else performance.benchmark_check(
            None, None, "performance-add-1", leaf, "tests/nanolize_contracts/" + leaf + "/bench_" + leaf + ".go",
            compiled={"language": "go", "shell": {"module": "example.test/calc", "path": "."}})
        return {"path": "tests/nanolize_contracts/" + leaf + "/bench.x", "kind": "time", "capability": leaf, "check": made,
                "functions": ["bench_a"], **more}

    def test_an_arm_is_built_once_a_language_and_a_slowed_export_once_a_leaf(self):
        seconds, one = performance._build_seconds, performance.BUILD_SECONDS
        self.assertEqual(one, 600)
        python = {"path": "bench_x.py", "kind": "time", "capability": "extra", "check": measure.CHECK}
        # A comparison: two exports of the original and the candidate's, whatever the number of files and leaves.
        self.assertEqual(seconds([self.file()], False), 3 * one)
        self.assertEqual(seconds([self.file(), self.file("other"), self.file(), python], False), 3 * one)
        # A trial: the two and one slowed export for each leaf.
        self.assertEqual(seconds([self.file()], True), 3 * one)
        self.assertEqual(seconds([self.file(), self.file("other"), self.file()], True), 4 * one)
        # Each language has a build of its own. (Go's toolkit slows by a factor, which is the original once as it
        # is and three builds for each of its two leaves at a trial: the next test.)
        self.assertEqual(seconds([self.file(), self.file("add", "go"), self.file("mul", "go")], True), 3 * one + 7 * one)
        self.assertEqual(seconds([self.file(), self.file("add", "go")], False), 6 * one)
        # Nothing for files the one command starts, nor for a command claim, which says itself what it takes.
        self.assertEqual(seconds([python], True), 0)
        self.assertEqual(seconds([], False), 0)
        self.assertEqual(seconds([{"kind": "command", "path": "c", "check": check(), "capability": "core"}], False), 0)

    def test_a_trial_of_a_language_that_is_slowed_by_a_factor_builds_the_original_once_and_three_trees_for_each_leaf(self):
        seconds, one = performance._build_seconds, performance.BUILD_SECONDS
        # One batch: two leaves of C/C++ and three of Go, one of them with two files.
        files = [self.file(), self.file("other"), self.file("add", "go"), self.file("mul", "go"), self.file("neg", "go"),
                 self.file("add", "go")]
        for slowed, builds in ((("go",), (2 + 2) + (1 + 3 * 3)), (("cpp",), (1 + 3 * 2) + (2 + 3)), ((), (2 + 2) + (2 + 3)),
                               (("cpp", "go"), (1 + 3 * 2) + (1 + 3 * 3))):
            # The original's two arms are marked anew for each leaf of such a language, and a tree that is marked
            # otherwise is another build: the original twice at a factor of zero and the slowed export, for each
            # leaf; and the original once as it is, on which the contract is calibrated. A language that is slowed
            # by how it is compiled builds the original twice for all its leaves.
            by_factor = staticmethod(lambda language, slowed=slowed: language in slowed)
            with patch.object(benchmark_generators.Compiled, "by_factor", by_factor):
                self.assertEqual(seconds(files, True), builds * one, slowed)
                # A comparison marks nothing: three builds for a language, however it is slowed.
                self.assertEqual(seconds(files, False), 2 * 3 * one, slowed)
                self.assertEqual(seconds([self.file("add", "go")], False), 3 * one, slowed)

    def batch(self, files, calibrate):
        calls, node = [], {"machine": "x86_64", "system": "Linux", "python": "3.11.9", "cpu": "a cpu"}
        answer = {"node": node, "seconds": 1.0, "reason": None, "files": {item["path"]: {"reason": None, "cases": {}} for item in files}}

        class Remote:
            def batch_seconds(self, seconds):
                return 60 * 24000

            def call(self, function, seconds, **arguments):
                calls.append((function, seconds, arguments))
                if len(calls) > 1:  # (a batch that asks again for what it was given would never end)
                    raise AssertionError("the node is asked a second time for files it measured")
                return answer
        from nanolize import check_executor
        with patch.object(check_executor, "remote", return_value=Remote()):
            found, place, reason = performance._batch("/root", {"root": "/root", "commit": "0" * 40}, {"commit": "1" * 40}, files, {},
                                                      QUICK, time.time() + 100 * 3600, calibrate, None)
        self.assertEqual((found, place["kind"], reason), (answer["files"], "slurm", None))
        (function, seconds, arguments), = calls
        return seconds, arguments

    def test_a_batch_asks_its_node_for_the_builds_beside_the_runs(self):
        python = {"path": "bench_x.py", "kind": "time", "capability": "extra", "check": measure.CHECK, "run_seconds": 7}
        runs = 2 * 3 * 3 * 7 * 3  # two measurements of three rounds and three arms, each allowed three times the 7 s
        plain, _ = self.batch([python], False)
        self.assertEqual(plain, 300 + runs)  # a batch of Python files asks what it always asked
        seconds, arguments = self.batch([self.file(run_seconds=7)], False)
        self.assertEqual(seconds, 300 + runs + 3 * performance.BUILD_SECONDS)
        self.assertEqual(arguments["budget"], seconds)  # and is told that it has what it asked for
        seconds, _ = self.batch([self.file(run_seconds=7), self.file("other", run_seconds=7), python], False)
        self.assertEqual(seconds, 300 + 3 * runs + 3 * performance.BUILD_SECONDS)
        # A trial: one run more for the calibration, the expected time of a run, and a slowed export a leaf.
        seconds, arguments = self.batch([self.file(), self.file("other")], True)
        self.assertEqual(seconds, 300 + 2 * (1 + 6 * 3) * performance.RUN_SECONDS + 4 * performance.BUILD_SECONDS)
        self.assertTrue(arguments["calibrate"])
        # A trial of two leaves of Go, which is slowed by a factor: the original as it is, and three builds for each leaf.
        seconds, _ = self.batch([self.file("add", "go"), self.file("mul", "go")], True)
        self.assertEqual(seconds, 300 + 2 * (1 + 6 * 3) * performance.RUN_SECONDS + 7 * performance.BUILD_SECONDS)


    def requests(self, files, answers, calibrate=True):
        """_batch with a node that gives ``answers`` in turn (each: path -> what its batch found of the file; the
        last again for every later request): what was found, and of each request the seconds it asked the node
        for and the files it sent, each with the seconds a run of it is expected to take."""
        calls, node = [], {"machine": "x86_64", "system": "Linux", "python": "3.11.9", "cpu": "a cpu"}

        class Remote:
            def batch_seconds(self, seconds):
                return 60 * 24000

            def call(self, function, seconds, **arguments):
                calls.append((seconds, [(item["path"], item.get("run_seconds")) for item in arguments["files"]]))
                if len(calls) > 2 * len(answers) + 2:
                    raise AssertionError("the node is asked again and again")
                return {"node": node, "seconds": 1.0, "reason": None, "files": answers[min(len(calls), len(answers)) - 1]}
        from nanolize import check_executor
        with patch.object(check_executor, "remote", return_value=Remote()):
            found, place, reason = performance._batch("/root", {"root": "/root", "commit": "0" * 40}, {"slow": 1.0}, files, {},
                                                      QUICK, time.time() + 100 * 3600, calibrate, None)
        self.assertEqual((place["kind"], reason), ("slurm", None))
        return found, calls

    def test_a_file_whose_marked_run_took_longer_than_was_asked_for_it_is_sent_again_with_what_was_learned(self):
        one, runs, out = self.file("add", "go"), 1 + 6 * 3, {"reason": "budget_exhausted", "run_seconds": 2.0, "cases": {}}
        path, done = one["path"], {"reason": None, "run_seconds": 2.0, "cases": {}}
        builds = 4 * performance.BUILD_SECONDS  # the original as it is, and three trees for the leaf

        def asked(seconds):
            return 300 + runs * seconds + builds
        # The batch's time ended in the file's measurement, and the file says what a run of its marked original
        # took: more than a run was expected to take. The next request asks the node for its runs by that.
        found, calls = self.requests([one], [{path: {**out, "marked_seconds": 500.0}}, {path: done}])
        self.assertEqual((found, calls), ({path: done}, [(asked(performance.RUN_SECONDS), [(path, None)]), (asked(500.0), [(path, 500.0)])]))
        # What was learned is used once: a file that comes back out of time with no more than was asked for it
        # is not sent a third time (asking again would show the same).
        found, calls = self.requests([one], [{path: {**out, "marked_seconds": 500.0}}])
        self.assertEqual((found, [files for _, files in calls]), ({path: {"reason": "budget_exhausted"}}, [[(path, None)], [(path, 500.0)]]))
        # It learned more the second time: once more.
        found, calls = self.requests([one], [{path: {**out, "marked_seconds": 500.0}}, {path: {**out, "marked_seconds": 900.0}}, {path: done}])
        self.assertEqual((found, [files for _, files in calls]), ({path: done}, [[(path, None)], [(path, 500.0)], [(path, 900.0)]]))
        # Nothing is learned from a marked run that took no longer than a run was expected to take, from a file
        # that says nothing of one, or from what is no number of seconds: the batch ends as it always did.
        for said in ({"marked_seconds": performance.RUN_SECONDS}, {"marked_seconds": 12.0}, {}, {"marked_seconds": "500"},
                     {"marked_seconds": True}, {"marked_seconds": None}, {"marked_seconds": -500.0}, {"marked_seconds": float("inf")}):
            found, calls = self.requests([one], [{path: {**out, **said}}])
            self.assertEqual((found, len(calls)), ({path: {"reason": "budget_exhausted"}}, 1), said)
        # A file that says what a run of it took (a contract's, or one sent before) is held against that.
        known = {**one, "run_seconds": 600.0}
        found, calls = self.requests([known], [{path: {**out, "marked_seconds": 500.0}}])
        self.assertEqual([files for _, files in calls], [[(path, 600.0)]])
        # Beside files that were reached: those are not sent again, the one that taught something is sent with
        # it, and one the batch's time did not reach is sent again as it was.
        other, third = self.file("mul", "go"), self.file()
        found, calls = self.requests([one, other, third], [
            {path: {**out, "marked_seconds": 500.0}, other["path"]: done, third["path"]: {"reason": "budget_exhausted"}},
            {path: done, third["path"]: done}])
        self.assertEqual((found, [files for _, files in calls]),
                         ({path: done, other["path"]: done, third["path"]: done},
                          [[(path, None), (other["path"], None), (third["path"], None)], [(path, 500.0), (third["path"], None)]]))
        # A batch that reached a file and taught nothing of the other: the other is sent again, as it always was.
        found, calls = self.requests([one, other], [{path: done, other["path"]: out}, {other["path"]: done}])
        self.assertEqual((found, [files for _, files in calls]),
                         ({path: done, other["path"]: done}, [[(path, None), (other["path"], None)], [(other["path"], None)]]))
        # The file a later request is sent is the one that was asked, with nothing but those seconds changed.
        self.assertNotIn("run_seconds", one)


class FileNameTests(unittest.TestCase):
    """Which file of the designed directory is a performance file a design added (leaf_assignment)."""

    def test_a_benchmark_file_of_a_compiled_language_is_a_performance_file_by_the_table_of_languages(self):
        folder = "tests/nanolize_contracts/core/"
        named = leaf_assignment.performance_file
        for name in ("bench_core.cpp", "bench_core.rs", "bench_core.go", "bench_core_2.cpp",
                     "bench_core.py", "count_core.py"):  # and the two a design always wrote
            self.assertTrue(named(folder + name), name)
        for path in (folder + "test_core.cpp", folder + "core_test.go", folder + "scenario_core.rs",  # the other kinds
                     folder + "bench_core.cc", folder + "bench_core.h", folder + "bench_core.txt",   # no designed file's name
                     folder + "bench_Core.cpp", folder + "bench_.cpp",
                     folder + "deep/bench_core.cpp",                                                  # directly in a leaf's directory
                     "tests/nanolize_contracts/bench_core.cpp", "tests/nanolize_contracts/Core/bench_core.cpp",
                     "tests/nanolize_contracts/a-b/bench_core.cpp",                                   # no leaf's directory
                     "lib/bench_core.cpp", "tests/bench_core.cpp", "bench_core.cpp"):
            self.assertFalse(named(path), path)
        # The names the table of languages gives a benchmark file are the ones read here.
        for language in ("cpp", "rust", "go"):
            name = languages.get(language).designed_name("benchmark", "core")
            self.assertEqual((languages.designed(name), named(folder + name)), ((language, "benchmark"), True))



class OwnedFileTests(unittest.TestCase):
    """leaf_assignment.static_evidence: a compiled benchmark file belongs to no retained check that names its directory."""
    setUp = validity_fixture.LeafKnockoutTests.setUp
    commit = validity_fixture.LeafKnockoutTests.commit
    baseline = validity_fixture.LeafKnockoutTests.baseline

    def test_a_retained_check_that_names_the_directory_does_not_own_a_compiled_benchmark_file(self):
        self.manifest["checks"][0]["inputs"] = ["tests"]  # core-cases names the whole test directory
        self.manifest["checks"] = [item for item in self.manifest["checks"] if item["name"] != "extra-calls"]
        (self.root / "tests/check_extra.py").unlink()
        upstream = self.commit("upstream")
        # What a design of a job with performance acceptance on adds for a leaf of a compiled language. Before,
        # such a file was a new file of every check that names the directory: one accepted benchmark took the
        # proven role from the original checks, as a Python benchmark file once did.
        bench = "tests/nanolize_contracts/extra/bench_export.cpp"
        (self.root / bench).parent.mkdir(parents=True)
        (self.root / bench).write_text(BENCH)
        self.commit("a benchmark file of a compiled leaf")
        found = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]["core-cases"]
        self.assertEqual((found["provenance"], found.get("changed_files", [])), ("original_verified", []))
        # Any other new file there is still a change of the check: a C++ file that is no benchmark file by its name.
        (self.root / "tests/nanolize_contracts/extra/helper.cpp").write_text("int helper() { return 1; }\n")
        self.commit("a stray file")
        found = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]["core-cases"]
        self.assertEqual((found["provenance"], found["changed_files"]), ("unknown", ["tests/nanolize_contracts/extra/helper.cpp"]))


class PromptTests(unittest.TestCase):
    """What each session's prompt holds of benchmark files of a compiled language, and that no other session's does."""
    SETTINGS = performance.normalize({"scope": "leaves"})
    WRITTEN = {"cpp": "test_designer.performance.cpp", "rust": "test_designer.performance.rust", "go": "test_designer.performance.go"}
    NEW = ("test_designer.performance.compiled", "test_designer.performance.declared.compiled",
           "test_designer.performance.compiled.rules", *WRITTEN.values(), "test_reviewer.performance.compiled")
    # How each language's leaf is slowed, as its designer reads it.
    SLOWED = {"cpp": "The harness slows this capability by compiling its own source files without optimisation",
              "go": "The harness slows this capability by making every function of its own source files take at least twice its time",
              "rust": "The harness slows this capability by making every function of its own source files take at least twice its time"}

    def numbers(self, light=45, **more):
        return {"tolerance_percent": "20", "min_seconds": "0.001", "max_seconds": "5", "max_cases": "8", "max_files": "3",
                "light_seconds": "%g" % light, **more}

    def rules(self, light=45, **more):
        """What every benchmark file of a compiled language is held to, with a job's numbers."""
        return prompts.render("test_designer.performance.compiled.rules", **self.numbers(light, **more))

    def sentence(self):
        """What the designer and the reviewer of such a file both read of the comment above a workload, each
        after its own paragraphs on benchmark files (shared.test_performance.sentence, with the gate's bound)."""
        return prompts.render("shared.test_performance.sentence", max_description=str(leaf_test_design.MAX_MEASURED_DESCRIPTION))

    def limits(self):
        """What the designer and the reviewer of a benchmark file of any language both read of the limits that end
        a run (shared.test_performance.run_limits, with the number the launcher of a step is started with)."""
        return prompts.render("shared.test_performance.run_limits",
                              max_step_tasks=str(int(core.WATCH_SHARE * core.LIMITS["processes"])))

    def shared(self, language):
        """The paragraphs both sides of a benchmark file of the compiled ``language`` read after their own, in
        their order: the margin of a workload of C and C++ or what a slowdown leaves of a Rust crate, the limits
        of a run, the comment above a workload."""
        own = {"cpp": [prompts.render("shared.test_performance.cpp_margin",
                                      slowed_build_percent="%g" % performance.SLOWED_BUILD_PERCENT)],
               "rust": [prompts.text("shared.test_performance.rust_macros")]}.get(language, [])
        return [*own, self.limits(), self.sentence()]

    def paragraphs(self):
        """Every paragraph of the seven entries, as a session reads it (rendered with the usual numbers)."""
        rendered = {"test_designer.performance.compiled.rules": self.rules(),
                    "test_designer.performance.declared.compiled": prompts.render("test_designer.performance.declared.compiled",
                                                                                  max_benchmarks="20")}
        return {name: [part for part in (rendered[name] if name in rendered else prompts.text(name)).split("\n\n") if part.strip()]
                for name in self.NEW}

    def test_a_compiled_leafs_session_reads_what_its_benchmark_files_are_for_what_they_are_held_to_and_how_one_is_written(self):
        leaf = prompts.text("test_designer.performance.compiled")
        for language, entry in self.WRITTEN.items():
            plain = leaf_test_design._designer_prompt(45, kind=language, scenarios=True, earlier=True)
            told = leaf_test_design._designer_prompt(45, kind=language, scenarios=True, earlier=True, performance=self.SETTINGS)
            # After the scenario files and before what a session that is asked again reads; nothing else changes.
            head, _, tail = plain.rpartition("\n\n" + prompts.text("test_designer.earlier"))
            self.assertEqual(told, "\n\n".join([head, leaf, self.rules(), prompts.text(entry), *self.shared(language),
                                                  prompts.text("test_designer.earlier")]))
            self.assertEqual(tail, "")
            for other in set(self.WRITTEN.values()) - {entry}:
                self.assertNotIn(prompts.text(other), told)
            self.assertNotIn("performance.claims", told)  # nothing of a project's claims
            # In a job that measures what the project declares: the paragraphs for claims in the place of the leaf's.
            declared = leaf_test_design._designer_prompt(45, kind=language, performance={**self.SETTINGS, "max_benchmarks": 7},
                                                         declared=True)
            claims = prompts.render("test_designer.performance.declared.compiled", max_benchmarks="7")
            self.assertTrue(declared.endswith("\n\n".join(["", claims, self.rules(), prompts.text(entry),
                                                           *self.shared(language)])))
            self.assertNotIn(leaf, declared)
            # A session that is asked for no performance file reads none of it.
            for paragraphs in self.paragraphs().values():
                for part in paragraphs:
                    self.assertNotIn(part, plain)
            # It is the row of the leaf's language that says it.
            self.assertEqual(COMPILED.designer(language, 45, self.SETTINGS), "\n\n".join([leaf, self.rules(), prompts.text(entry)]))
            self.assertEqual(COMPILED.designer(language, 45, {**self.SETTINGS, "max_benchmarks": 7}, True),
                             "\n\n".join([claims, self.rules(), prompts.text(entry)]))
        # The numbers are the job's: its tolerance and the time one designed file may take.
        told = leaf_test_design._designer_prompt(90, kind="cpp", performance={**self.SETTINGS, "tolerance_percent": 35})
        self.assertIn(self.rules(90, tolerance_percent="35"), told)
        self.assertIn("at most 35% slower", told)
        self.assertIn("more than 90 seconds to run there", told)
        # The number is the one that holds for a file of the language: never under the floor of a file whose arms
        # are builds, whatever the owner's tolerance; a Python designer reads the owner's.
        for language in self.WRITTEN:
            told = leaf_test_design._designer_prompt(45, kind=language, performance={**self.SETTINGS, "tolerance_percent": 5})
            self.assertIn(self.rules(tolerance_percent="20"), told)
            self.assertIn("the rewritten project may be at most 20% slower", told)
            self.assertNotIn("5% slower", told.replace("at most 20% slower", ""))
        told = leaf_test_design._designer_prompt(45, performance={**self.SETTINGS, "tolerance_percent": 5})
        self.assertIn("the rewritten project may be at most 5% slower", told)
        self.assertNotIn("20% slower", told)
        with self.assertRaisesRegex(ValueError, "No instructions are written for a designer of node benchmark files"):
            leaf_test_design._compiled_performance("node", 45, self.SETTINGS)
        self.assertIsNone(NATIVE.designer("python", 45, self.SETTINGS))

    def test_the_instructions_say_what_a_designer_of_each_language_must_know(self):
        rules = self.rules()
        self.assertIn("sh " + leaf_test_design.COMPILED_SCRIPT + " benchmark <path of your file>", rules)  # how a draft is tried
        for word in (leaf_test_design.REFUSED_BEFORE_BUILD, "build_failed_on_original", "performance.file",
                     "performance.draft_command", "content null, kind time",
                     "with the capability's own source files slowed"):
            self.assertIn(word, rules, word)
        self.assertNotIn("${", rules)
        self.assertNotIn("without optimisation", rules)  # how a leaf is slowed is its language's to say
        # What the comment above a workload holds stands once, in the paragraph both sides read after these:
        # the rules and the paragraph for claims point to it, and a session of either kind reads it.
        for declared in (False, True):
            told = leaf_test_design._designer_prompt(45, kind="cpp", performance=self.SETTINGS, declared=declared)
            for word in ("no :: in it", "claim: <id>"):
                self.assertEqual(told.count(word), 1, (declared, word))
        for language, words in (("cpp", ("bench_<name>.cpp", "NANOLIZE_BENCH(name)", "NANOLIZE_SETUP(name)")),
                                ("go", ("bench_<name>.go", 'nanolize.Bench("name", func() { ... })')),
                                ("rust", ("bench_<name>.rs", "pub fn benches()"))):
            text = prompts.text(self.WRITTEN[language])
            # The name the instructions give is the one the table of languages gives and the payload names.
            for word in (*words, self.SLOWED[language], languages.get(language).designed_name("benchmark", "<name>")):
                self.assertIn(word, text, (language, word))
            # A session reads how its own language is slowed and not how another is: C and C++ by how their
            # files are compiled, Go and Rust by a factor, as the kernel's row says of each.
            told = leaf_test_design._designer_prompt(45, kind=language, scenarios=True, performance=self.SETTINGS)
            self.assertIn(self.SLOWED[language], told)
            for other in set(self.SLOWED.values()) - {self.SLOWED[language]}:
                self.assertNotIn(other, told)
            self.assertEqual(("without optimisation" in told, COMPILED.by_factor(language)), (language == "cpp", language != "cpp"))
        # What is said of every language is true of every language: a C/C++ workload runs in a process of its own,
        # and the factor of a Go or Rust leaf is the trial's (twice at least: more under a wide tolerance).
        self.assertIn("The workloads of one file run one after another, and a workload never ends the process it runs in: it fails "
                      "then, and where the language's runner runs a file's workloads in one process, those behind it fail with it.", rules)
        for language in ("go", "rust"):
            self.assertNotIn("take its time twice", prompts.text(self.WRITTEN[language]))
        # A Rust designer reads what its file is refused for before a build: a workload whose result nothing uses
        # may be left out by the compiler, so the file must hand a result to black_box.
        self.assertIn("black_box stands nowhere", prompts.text(self.WRITTEN["rust"]))
        for language in ("cpp", "go"):
            self.assertNotIn("black_box", prompts.text(self.WRITTEN[language]))

    def test_the_command_in_a_designers_workspace_says_that_it_takes_a_benchmark_file(self):
        record = {"language": "cpp", "shell": compiled.toolkit("cpp").check_shell(SHELL), "scenario": None,
                  "test": {"argv": compiled.command("cpp", "test", SHELL, ["{test_file}"], "{junit_path}"), "timeout": 30}}
        script = leaf_test_design._draft_script(record)
        # The command a designer is told to try a draft with names the three kinds of file it takes.
        self.assertIn('echo "usage: sh ' + leaf_test_design.COMPILED_SCRIPT + ' test|scenario|benchmark <file> [--only <case>,<case>]"', script)
        self.assertIn("benchmark for a benchmark file)", script)
        self.assertIn('--kind "$kind"', script)

    def test_the_reviewer_of_a_compiled_benchmark_file_is_told_how_such_a_file_is_read(self):
        entry = prompts.text("test_reviewer.performance.compiled")

        def grounds(words):
            """What every review reads after its instructions: the words a veto's ground is named with (those of
            a review of a compiled language's files with a performance file), then the grounds of a refusal
            themselves, with those of a file of a compiled language."""
            return (prompts.render("test_reviewer.ground", words=words) + "\n\n" + prompts.text("shared.test_grounds")
                    + "\n\n" + prompts.text("shared.test_grounds.compiled"))
        told = leaf_test_design._reviewer_prompt(performance=True, language="cpp", earlier=True)
        self.assertEqual(told, "\n\n".join([prompts.text("test_reviewer.prompt"),
                                            grounds("tautological, implementation_detail, not_public, identity_or_type, machine, "
                                                    "device, packaging, not_deterministic, performance, earlier_reason, other"),
                                            prompts.text("test_reviewer.performance"), entry, *self.shared("cpp"),
                                            prompts.text("test_reviewer.compiled"), prompts.text("shared.test_refusals.cpp"),
                                            prompts.text("test_reviewer.earlier"),
                                            prompts.text("test_reviewer.compiled.earlier")]))
        declared = leaf_test_design._reviewer_prompt(performance=True, declared=True, language="go")
        self.assertEqual(declared, "\n\n".join([prompts.text("test_reviewer.prompt"),
                                                grounds("tautological, implementation_detail, not_public, identity_or_type, "
                                                        "machine, device, packaging, not_deterministic, performance, other"),
                                                prompts.text("test_reviewer.performance.declared"),
                                                entry, *self.shared("go"), prompts.text("test_reviewer.compiled"),
                                                prompts.text("shared.test_refusals.go")]))
        # Not where no performance file is among the files, and not in a review of Python files.
        self.assertNotIn(entry, leaf_test_design._reviewer_prompt(True, language="cpp"))
        for more in ({}, {"declared": True}, {"scenarios": True, "migration": True, "graph": True, "earlier": True}):
            self.assertNotIn(entry, leaf_test_design._reviewer_prompt(performance=True, **more))
        # One review reads files of one compiled language, so the paragraph says both ways a leaf is slowed.
        for word in ("NANOLIZE_BENCH(name)", 'nanolize.Bench("name", func() { ... })', "pub fn benches()",
                     "compiled without optimisation", "made to take its time twice"):
            self.assertIn(word, entry)
        self.assertEqual((COMPILED.reviewer("rust"), NATIVE.reviewer("python")), (entry, None))

    def test_the_prompts_of_python_and_vitest_sessions_hold_nothing_of_the_new_entries(self):
        # Byte for byte what they were cannot be held against another commit here; what can: no paragraph of a new
        # entry is in any prompt of a session that is not asked for a compiled benchmark file.
        sessions = [leaf_test_design._designer_prompt(45, **more) for more in (
            {}, {"performance": self.SETTINGS}, {"performance": self.SETTINGS, "declared": True},
            {"performance": self.SETTINGS, "scenarios": True, "migration": True, "earlier": True, "revision": True},
            {"performance": self.SETTINGS, "graph": True}, {"kind": "node"}, {"kind": "node", "runner": "jest"},
            {"kind": "node", "performance": self.SETTINGS}, {"kind": "cpp"}, {"kind": "go", "scenarios": True},
            {"kind": "rust", "earlier": True, "revision": True})]
        sessions += [leaf_test_design._reviewer_prompt(**more) for more in (
            {}, {"performance": True}, {"performance": True, "declared": True}, {"scenarios": True, "migration": True},
            {"language": "cpp"}, {"language": "go", "scenarios": True, "earlier": True})]
        for name, paragraphs in self.paragraphs().items():
            self.assertTrue(paragraphs, name)
            for part in paragraphs:
                for told in sessions:
                    self.assertNotIn(part, told, name)
        for told in sessions:  # nor the paragraph on the comment above a workload of another language than Python
            self.assertNotIn(self.sentence(), told)
            for own in (self.shared("cpp")[0], self.shared("rust")[0]):  # nor what holds for one compiled language
                self.assertNotIn(own, told)
        # And the Python designer still reads its own paragraphs on performance files, whole, and after them the
        # limits of a run, which hold for a benchmark file of every language.
        # (With how many files one answer may hold, which the builder puts into these two entries.)
        most = str(leaf_test_design.MAX_TESTS)
        python = leaf_test_design._designer_prompt(45, performance=self.SETTINGS)
        self.assertTrue(python.endswith(prompts.render("test_designer.performance", **self.numbers(max_tests=most))
                                        + "\n\n" + self.limits()))
        declared = leaf_test_design._designer_prompt(45, performance=self.SETTINGS, declared=True)
        self.assertTrue(declared.endswith(prompts.render("test_designer.performance.declared",
                                                         **self.numbers(max_benchmarks="20", max_tests=most))
                                          + "\n\n" + self.limits()))


class SubmitTests(designs.Fixture):
    """What a Submit with performance acceptance on asks of a plan whose targets are leaves of a compiled language."""

    def config(self, *claims, **more):
        return {"runner_argv": ["codex", "exec"], "performance": settings(*claims) if claims else performance.normalize(
            {"scope": "leaves"}), **more}

    def only(self, *kept):
        """The fixture's plan with the capabilities ``kept`` alone (and the group above them)."""
        raw = {**self.raw, "capabilities": [node for node in self.raw["capabilities"] if node["id"] in ("app", *kept)],
               "checks": [item for item in self.raw["checks"] if set(item["capabilities"]) <= {"app", *kept}]}
        self.manifest = designs.build_agent_knowledge(self.root, raw)["manifest"]
        return self.plan()

    def test_a_plan_whose_targets_are_compiled_leaves_needs_no_command_for_a_python_file(self):
        policy = validate_policy(POLICY)
        compiled_alone = self.only("add", "mul", "sum")
        targets = leaf_test_design.performance_targets(compiled_alone, policy)
        self.assertEqual((targets[0], targets.languages), (["add", "mul", "sum"], {"add": "go", "mul": "go", "sum": "cpp"}))
        self.assertIsNone(execution._test_template(compiled_alone, policy))
        self.assertIsNone(execution._unconfigured_performance(self.config(), compiled_alone, policy))
        # What every such job needs it still needs: its designers' runner, the design, the knowledge library.
        self.assertIn("have no runner", execution._unconfigured_performance(self.config(runner_argv=["claude", "-p"]),
                                                                            compiled_alone, policy))
        self.assertIn("the leaf test design, whose designers write its benchmarks, is off",
                      execution._unconfigured_performance(self.config(), compiled_alone, validate_policy({**POLICY, "design": False})))
        bare = {**compiled_alone, "manifest": {key: value for key, value in compiled_alone["manifest"].items() if key != "knowledge"}}
        self.assertIn("the manifest has no knowledge library", execution._unconfigured_performance(self.config(), bare, policy))

    def test_a_python_target_beside_them_still_needs_the_command_that_starts_its_benchmark_files(self):
        policy, mixed = validate_policy(POLICY), self.only("add", "sum", "gen")
        self.assertEqual(leaf_test_design.performance_targets(mixed, policy).languages, {"add": "go", "sum": "cpp", "gen": "python"})
        self.assertIn("nothing says how to run one designed file", execution._unconfigured_performance(self.config(), mixed, policy))
        # A command that starts no interpreter serves the compiled leaves and not the Python one.
        starts_none = validate_policy({**POLICY, "test_template": self.template})
        self.assertIn("does not start a Python interpreter", execution._unconfigured_performance(self.config(), mixed, starts_none))
        self.assertIsNone(execution._unconfigured_performance(self.config(), self.only("add", "sum"), starts_none))
        started = validate_policy({**POLICY, "test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                                         "--junitxml={junit_path}"]}})
        self.assertIsNone(execution._unconfigured_performance(self.config(), mixed, started))

    def test_the_claims_of_a_job_decide_it_by_the_language_of_their_capabilities(self):
        policy, mixed = validate_policy(POLICY), self.only("add", "sum", "gen")
        self.assertIsNone(execution._unconfigured_performance(self.config(claim(1, "sum"), claim(2, "add")), mixed, policy))
        self.assertIn("nothing says how to run one designed file",
                      execution._unconfigured_performance(self.config(claim(1, "sum"), claim(2, "gen")), mixed, policy))

    def test_the_targets_answer_is_used_as_it_is(self):
        # Which leaves are targets and which language each is of is said in one place (performance_targets): the
        # Submit asks it and decides by its answer, whatever the plan would say to another reading.
        policy, plan = validate_policy(POLICY), self.only("gen")
        answers = []

        def targets(*languages_of):
            def answer(given, chosen):
                answers.append((given, chosen))
                return leaf_test_design.Targets((list(dict(languages_of)), {}), dict(languages_of))
            return patch.object(leaf_test_design, "performance_targets", answer)
        with targets(("gen", "go")):
            self.assertIsNone(execution._unconfigured_performance(self.config(), plan, policy))
        self.assertEqual([(given is plan, chosen is policy) for given, chosen in answers], [(True, True)])
        with targets(("gen", "go"), ("add", "python")):
            self.assertIn("nothing says how to run one designed file", execution._unconfigured_performance(self.config(), plan, policy))
        # An answer that says no language (a tuple as it was before a target had one) is Python's, as it was.
        with patch.object(leaf_test_design, "performance_targets", lambda given, chosen: (["gen"], {})):
            self.assertIn("nothing says how to run one designed file", execution._unconfigured_performance(self.config(), plan, policy))
        # A job without any target is held to the command as it always was.
        with patch.object(leaf_test_design, "performance_targets", lambda given, chosen: leaf_test_design.Targets(([], {}), {})):
            self.assertIn("nothing says how to run one designed file", execution._unconfigured_performance(self.config(), plan, policy))


class FreezeStepTests(unittest.TestCase):
    """execution._freeze_designed_tests where a target is a leaf of a compiled language, with stand-ins for the
    designers: which leaves the design is asked for benchmark files of, and what the contract and the record say."""
    contract = calls.DesignCallsWithPerformanceTests.contract
    record = calls.DesignCallsWithPerformanceTests.record

    def setUp(self):
        calls.DesignCallsWithPerformanceTests.setUp(self)
        # core is a C leaf with a build shell, extra a Python leaf; no retained pytest check and no command given.
        nodes = [{"id": "app", "parent": None, "files": []}, {"id": "core", "parent": "app", "files": ["lib/core.c", "lib/core.h"]},
                 {"id": "extra", "parent": "app", "files": ["extra.py"]}]
        self.plan = {**self.plan, "capabilities": nodes,
                     "manifest": {"knowledge": {}, "build_shells": {"cpp": SHELL},
                                  "checks": [{"name": "suite", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}]}}
        self.record_of = {"language": "cpp", "shell": compiled.toolkit("cpp").check_shell(SHELL), "scenario": None,
                          "test": {"argv": compiled.command("cpp", "test", SHELL, ["{test_file}"], "{junit_path}"), "timeout": 30}}
        self.pytest = self.config["check_validation"]
        self.config["check_validation"] = validate_policy({})

    def design(self, served=("core",), files=(), claims=None, valid=(), **more):
        """One design call. ``served``: the compiled leaves the tree gives a build shell for. ``valid``: the
        leaves that have their valid tests (the others lack one). ``claims``: the owner's, for a job that
        measures what the project declares. What the designers' stand-in was asked is kept (``asked``)."""
        if claims is not None:
            self.config["performance"] = settings(*claims)
        self.baseline = {"leaf_coverage": {"missing": [leaf for leaf in ("core", "extra") if leaf not in valid],
                                           "valid": list(valid), "exempted": [], "why_missing": {}}}
        self.asked, call = [], {}

        def design(tree, base, plan, targets, policy, template, directory, identity, designer, reviewer=None, **asked):
            self.asked.append({"targets": list(targets), "template": template,
                               **{key: asked.get(key) for key in ("covered", "performance", "measure", "compiled", "claims")}})
            if asked.get("measured") is not None:
                asked["measured"].update(files=list(files), declined={}, seconds=1.5, place={"kind": "local", "node": {}},
                                         leaves={leaf: "no_accepted_file" for leaf in asked["measure"]
                                                 if leaf not in {item["capability"] for item in files}},
                                         **({"claims": {}} if claims is not None else {}))
            return [], [], [], None
        languages_of = {"core": "cpp", "extra": "python"}
        records = {leaf: self.record_of for leaf in served}
        with patch.object(execution, "_event") as said, patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_validity._lend_built"), \
                patch("nanolize.leaf_test_design.performance_targets",
                      return_value=leaf_test_design.Targets((["core", "extra"], {}), languages_of)), \
                patch("nanolize.leaf_test_design.compiled_designs", return_value=records), \
                patch("nanolize.leaf_test_design.compiled_unreached", return_value={}), \
                patch("nanolize.leaf_test_design.design_tests", side_effect=design), \
                patch("nanolize.leaf_test_design.commit_tests"), \
                patch("nanolize.leaf_test_design._with_tests", side_effect=lambda manifest, tests, tree: manifest), \
                patch.object(execution, "_leaf_runner", return_value={"run_timeout": 600.0}), \
                patch.object(execution, "_replan",
                             side_effect=lambda config, tree, manifest, like=None: {**self.plan, "git_head": "1" * 40}):
            result = execution._freeze_designed_tests(self.config, self.plan, self.baseline, self.base, self.base, call=call, **more)
        self.events = [item.args[2] for item in said.call_args_list]
        return result, call

    def test_the_compiled_leaves_keep_their_benchmark_files_where_the_one_command_cannot_be_used(self):
        _, call = self.design()
        asked, = self.asked
        # The design goes on for the C leaf alone, without a command for a pytest file, and is asked for its benchmark
        # files; the Python leaf, whose benchmark file that command would start, gets no designer and no file.
        self.assertEqual((asked["targets"], asked["measure"], asked["template"], sorted(asked["compiled"])),
                         (["core"], ["core"], None, ["core"]))
        self.assertEqual(asked["performance"], self.config["performance"])
        contract = self.contract()
        self.assertEqual({leaf: item.get("reason") for leaf, item in contract["leaves"].items()},
                         {"core": "no_accepted_file", "extra": "design_not_run"})
        self.assertEqual(performance.reason_class("design_not_run"), "not_measured")
        self.assertIn(" Performance files are designed for 1 selected leaves.", " ".join(self.events))

    def test_the_same_holds_for_the_claims_of_a_job_that_measures_what_the_project_declares(self):
        self.design(claims=[claim(1, "core"), claim(2, "extra"), claim(3, "core")])
        asked, = self.asked
        self.assertEqual((asked["measure"], {leaf: [item["id"] for item in items] for leaf, items in asked["claims"].items()}),
                         (["core"], {"core": ["claim-1", "claim-3"]}))
        reasons = {row["id"]: row.get("reason") for row in self.contract()["claims"]}
        self.assertEqual(reasons["claim-2"], "design_not_run")
        self.assertNotIn("design_not_run", (reasons["claim-1"], reasons["claim-3"]))  # those were given to a session

    def test_with_the_one_command_every_target_is_asked_and_each_by_its_own_language(self):
        self.config["check_validation"] = self.pytest
        self.design()
        asked, = self.asked
        self.assertEqual((asked["targets"], asked["measure"], asked["template"] is not None, sorted(asked["compiled"])),
                         (["core", "extra"], ["core", "extra"], True, ["core"]))
        self.assertEqual({leaf: item.get("reason") for leaf, item in self.contract()["leaves"].items()},
                         {"core": "no_accepted_file", "extra": "no_accepted_file"})

    def test_a_compiled_target_the_tree_does_not_serve_is_asked_for_no_benchmark_file_and_says_why(self):
        self.config["check_validation"] = self.pytest
        self.design(served=())
        asked, = self.asked
        # The one command starts no file of it: the leaf is no target of the benchmark files, whatever the plan said.
        self.assertEqual((asked["measure"], asked["compiled"]), (["extra"], None))
        self.assertEqual({leaf: item.get("reason") for leaf, item in self.contract()["leaves"].items()},
                         {"core": "no_build_shell", "extra": "no_accepted_file"})
        self.assertEqual(performance.reason_class("no_build_shell"), "cannot_measure")
        # Under scope "declared": each claim of such a leaf.
        (self.base / performance.CONTRACT).unlink()
        self.design(served=(), claims=[claim(1, "core"), claim(2, "extra"), claim(3, "core")])
        asked, = self.asked
        self.assertEqual((asked["measure"], sorted(asked["claims"])), (["extra"], ["extra"]))
        reasons = {row["id"]: row.get("reason") for row in self.contract()["claims"]}
        self.assertEqual((reasons["claim-1"], reasons["claim-3"]), ("no_build_shell", "no_build_shell"))
        self.assertNotEqual(reasons["claim-2"], "no_build_shell")
        # Without the one command and without a shell nothing can be designed at all: the call ends as it always did.
        (self.base / performance.CONTRACT).unlink()
        self.config["check_validation"], self.config["performance"] = validate_policy({}), performance.normalize({"scope": "leaves"})
        _, call = self.design(served=())
        self.assertEqual((call["reason"], self.asked), ("no_test_template", []))

    def test_a_compiled_leaf_that_has_its_valid_tests_is_still_asked_for_its_benchmark_files_without_the_one_command(self):
        # Every leaf has its valid tests, so the design is asked for performance files alone; no command for a pytest
        # file is there. The C leaf needs none (the Submit did not ask for one): its benchmark files are designed.
        _, call = self.design(valid=("core", "extra"))
        self.assertEqual([(item["targets"], item["measure"], item["template"]) for item in self.asked], [(["core"], ["core"], None)])
        self.assertEqual({leaf: item.get("reason") for leaf, item in self.contract()["leaves"].items()},
                         {"core": "no_accepted_file", "extra": "design_not_run"})

    def test_the_record_of_the_design_says_the_language_of_a_compiled_benchmark_file(self):
        (self.base / PATH).parent.mkdir(parents=True)
        (self.base / PATH).write_text(BENCH)
        python = "tests/nanolize_contracts/extra/bench_export.py"
        (self.base / python).parent.mkdir(parents=True)
        (self.base / python).write_text("def bench_export():\n    pass\n")
        case = {"function": "bench_core_sum", "measures": SENTENCES[0]["measures"], "criterion": True, "calls": 5}
        files = [{"path": PATH, "kind": "time", "capability": "core", "content": BENCH, "check": CHECK, "cases": [case]},
                 {"path": python, "kind": "time", "capability": "extra", "content": "def bench_export():\n    pass\n",
                  "check": {"name": "performance-extra-1", "argv": [sys.executable, "-B", python], "compare": "exit"},
                  "cases": [{**case, "function": "bench_export"}]}]
        self.config["check_validation"] = self.pytest
        self.design(files=files)
        rows = self.record()["performance"]
        self.assertEqual(rows, [{"path": PATH, "capability": "core", "kind": "time", "check": "performance-core-1", "functions": 1,
                                 "criteria": 1, "language": "cpp"},
                                {"path": python, "capability": "extra", "kind": "time", "check": "performance-extra-1",
                                 "functions": 1, "criteria": 1}])
        self.assertEqual([item.get("language") for item in self.contract()["files"]], ["cpp", None])
        # And under scope "declared", where a row also names its device and its claims.
        (self.base / performance.CONTRACT).unlink()
        (self.base / "designed-tests.json").unlink()
        claimed = [{**files[0], "device": "cpu", "cases": [{**case, "claim": "claim-1"}]}]
        self.design(files=claimed, claims=[claim(1, "core")])
        self.assertEqual(self.record()["performance"], [{"path": PATH, "capability": "core", "kind": "time",
                                                         "check": "performance-core-1", "functions": 1, "criteria": 1,
                                                         "device": "cpu", "claims": ["claim-1"], "language": "cpp"}])


# A designer and its reviewer. The designer gives the answers its leaf has in the plan the test wrote (a JSON
# file: {leaf: [answer, ...]}, one for each session of the leaf in turn, the last again for every later one). An
# answer is {"write": {name: text}, "say": {name: text}, "claims": {name: [{"function", "claim"}]}, "none": why}:
# a file of "write" is left in the leaf's directory of the workspace and listed without content, one of "say" is
# listed with its content; a file named bench_ or count_ is listed as a performance file, any other as a test.
# With "try" the designer builds and runs each file it wrote as a designer is told to (the command in its
# workspace), and how that ended is logged. What each session was told and what its workspace held of the files
# it was told to start from is logged too.
RUNNER = """import json, os, subprocess, sys
files, result, log = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
entry = {"payload": payload, "prompt": "\\n".join(line for line in lines if not line.startswith("{"))}
if "leaf" in payload:
    leaf = payload["leaf"]["id"]
    # How many sessions the leaf had before this one: kept in a file of the leaf's own, since the sessions of
    # other leaves write the log at the same time.
    counted = log + "." + leaf
    earlier = int(open(counted).read()) if os.path.exists(counted) else 0
    open(counted, "w").write(str(earlier + 1))
    answers = json.load(open(files)).get(leaf) or [{}]
    given = answers[min(earlier, len(answers) - 1)]
    entry.update(leaf=leaf, started_from={path: open(path).read() for path in payload.get("earlier_files", [])}, drafts={})
    os.makedirs(payload["directory"], exist_ok=True)
    answer = {"tests": [], **({"performance": []} if "performance" in payload else {})}
    for name, text in {**given.get("write", {}), **given.get("say", {})}.items():
        path = payload["directory"] + name
        if name in given.get("write", {}):
            open(path, "w").write(text)
            if given.get("try"):
                kind = "benchmark" if name.startswith("bench_") else "test"
                ran = subprocess.run(["sh", %(script)r, kind, path], capture_output=True, text=True)
                entry["drafts"][name] = {"exit": ran.returncode, "stderr": ran.stderr[-2000:],
                                         "report": os.path.exists(".nanolize/report-" + kind)}
        said = {"path": path, **({"content": text} if name in given.get("say", {}) else {})}
        if name.startswith(("bench_", "count_")):
            answer["performance"].append({**said, "kind": "count" if name.startswith("count_") else "time",
                                          **({"claims": given["claims"][name]} if name in given.get("claims", {}) else {})})
        else:
            answer["tests"].append({**said, "features": [], "knowledge_ids": []})
    if given.get("none"):
        answer["performance_none"] = given["none"]
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]}
with open(log, "a") as stream:
    stream.write(json.dumps(entry) + "\\n")
with open(result, "w") as stream:
    json.dump(answer, stream)
""" % {"script": leaf_test_design.COMPILED_SCRIPT}
SUM_HEAD = '#include "nanolize.h"\nextern "C" {\n#include "sum.h"\n}\nstatic volatile int sink;\n\n'
SUM_BENCH = SUM_HEAD + ("// Adds two numbers a million times.\nNANOLIZE_BENCH(sum_many) {\n"
                        "    for (int i = 0; i < 1000000; i++) sink = sum(i, 3);\n}\n")
SUM_IDLE = SUM_BENCH.replace("sum_many", "idle").replace("Adds two numbers a million times.", "Adds two numbers once.")
SUM_FOLDER = "tests/nanolize_contracts/sum/"
ADD_FOLDER = "tests/nanolize_contracts/add/"


class DesignRoundTests(designs.Fixture):
    """leaf_test_design.design_tests for the benchmark files of compiled leaves, with scripted designers. The run
    before the sessions and both trials are stand-ins: every benchmark is a criterion but one named bench_idle (the
    slowdown was not noticed) and one named bench_stuck (the original with its leaf slowed does not build)."""
    SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
    UNBUILT = {"status": "failed", "places": [{"file": "lib/sum.c", "line": 3, "word": "undefined reference to `half'"}]}

    def setUp(self):
        super().setUp()
        (self.root.parent / "runner.py").write_text(RUNNER)
        self.tried = []

    def trial(self, tree, plan, files, chosen, policy, deadline, snapshot=None, prepared=None):
        """The kernel's trial, scripted, with what a compiled file's cases carry (their language)."""
        self.tried.append([{key: item.get(key) for key in ("path", "capability", "check", "functions", "device")} for item in files])

        def case(item, function):
            language = performance.language(item["check"])
            spoken = {"language": language} if language else {}
            if function["name"] == "bench_stuck":
                return {"function": function["name"], "measures": function["measures"], "criterion": False,
                        "reason": "slowed_build_failed", "calls": 12, "build": self.UNBUILT, **spoken}
            timed = {"function": function["name"], "measures": function["measures"], "calls": 12, "original_seconds": 0.01,
                     "noise_percent": 2.0, "allowed_percent": 20, "widened": False,
                     # (a file whose arms are builds: the build it was held against; C/C++: the margin of a slowed build)
                     **({"held_against": "original"} if language else {}), **({"needed_percent": 50} if language == "cpp" else {}),
                     **spoken}
            return ({**timed, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                    if function["name"] == "bench_idle" else {**timed, "criterion": True, "slowed_percent": 300.0})
        return {"files": [{**item, "reason": None, "run_seconds": 1.0, "cases": [case(item, function) for function in item["functions"]]}
                          for item in files], "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.5}

    def perform(self, answers, measure, targets=(), covered=None, template="pytest", rounds=1, reviewer=False, claims=None, **more):
        """A design in which ``measure`` are asked for performance files (``covered``: the leaves that have their
        valid tests; all of ``measure`` unless given). Returns design_tests' answer; ``self.measured`` is what it
        hands back for the contract."""
        self.wrote(answers)
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        plan = self.plan(tree)
        self.records = records = leaf_test_design.compiled_designs(plan, tree)
        self.measured = {}
        covered = list(measure) if covered is None else list(covered)
        chosen = settings(*[item for items in claims.values() for item in items]) if claims is not None else self.SETTINGS
        with patch.object(leaf_test_design, "_trial", designs.passing), \
                patch.object(leaf_test_design, "_compiled_probe", lambda tree, record, until=None, files=(), edition=None: (None, None)), \
                patch.object(performance, "trial", self.trial):
            return leaf_test_design.design_tests(
                tree, base, plan, [*targets, *covered], validate_policy(POLICY),
                leaf_test_design._template(self.template) if template == "pytest" else template, directory, identity,
                self.runner(), self.runner() if reviewer else None, rounds, time.time() + 3000, compiled=records,
                covered=covered, performance=chosen, measure=list(measure), measured=self.measured,
                **({"claims": claims} if claims is not None else {}), **more)

    def sessions(self):
        """leaf -> its designer's sessions in turn, each as it was logged."""
        found = {}
        for entry in self.told():
            if "leaf" in entry["payload"]:
                found.setdefault(entry["leaf"], []).append(entry)
        return found

    def test_a_compiled_leaf_is_asked_for_benchmark_files_of_its_language_and_one_is_handed_back_for_the_contract(self):
        accepted, rejected, failures, head = self.perform({"sum": [{"write": {"bench_sum.cpp": SUM_BENCH}}],
                                                           "add": [{"say": {"bench_add.go": GO_BENCH}}]}, ["sum", "add"],
                                                          template=None)
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        by_leaf = {item["capability"]: item for item in self.measured["files"]}
        cpp, go = by_leaf["sum"], by_leaf["add"]
        # The file the session left in its workspace, listed without its content, is read as it lies there.
        self.assertEqual((cpp["path"], cpp["kind"], cpp["content"], performance.language(cpp["check"])),
                         (SUM_FOLDER + "bench_sum.cpp", "time", SUM_BENCH, "cpp"))
        self.assertEqual((go["path"], go["content"], performance.language(go["check"])), (ADD_FOLDER + "bench_add.go", GO_BENCH, "go"))
        # Its check is the toolkit's command for a benchmark file, with the environment and the limit of its
        # language's own command: nothing starts an interpreter for it, and the design had no command that could.
        for leaf, item in by_leaf.items():
            record = self.records[leaf]
            self.assertEqual(item["check"], performance.benchmark_check(record["test"], None, item["check"]["name"], leaf, item["path"],
                                                                        compiled=record))
            self.assertTrue(item["check"]["name"].startswith("performance-" + leaf + "-"))
            self.assertEqual(item["check"]["argv"], compiled.command(record["language"], "benchmark", record["shell"],
                                                                     [item["path"]], performance.REPORT))
        self.assertEqual((go["check"]["env"], go["check"]["timeout"]), ({"GOFLAGS": "-mod=mod", "GOMODCACHE": "/cache/go mod"}, 77))
        self.assertEqual([(case["function"], case["criterion"], case["measures"]) for case in cpp["cases"]],
                         [("bench_sum_many", True, "Adds two numbers a million times.")])
        # What the trial was asked: the files with their compiled checks, and each function by the name a report gives it.
        tried, = self.tried
        self.assertEqual(sorted((item["path"], item["check"]["argv"][0], [function["name"] for function in item["functions"]])
                                for item in tried),
                         [(ADD_FOLDER + "bench_add.go", compiled.MARKER, ["bench_add"]),
                          (SUM_FOLDER + "bench_sum.cpp", compiled.MARKER, ["bench_sum_many"])])
        # The files are committed where the designed tests are.
        self.assertEqual((self.tree / SUM_FOLDER / "bench_sum.cpp").read_text(), SUM_BENCH)
        self.assertEqual(measure.git(self.tree, "rev-parse", "HEAD"), head)
        self.assertEqual(measure.git(self.tree, "status", "--porcelain"), "")

    def test_the_session_is_told_the_language_the_files_name_and_how_a_draft_is_tried(self):
        self.perform({"sum": [{"write": {"bench_sum.cpp": SUM_BENCH}}], "add": [{"say": {"bench_add.go": GO_BENCH}}],
                      "gen": [{}]}, ["sum", "add", "gen"], template={"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                                              "--junitxml={junit_path}"]})
        told = {leaf: entries[0] for leaf, entries in self.sessions().items()}
        general = {"tolerance_percent": 20, "min_seconds": 0.001, "max_seconds": 5.0}
        self.assertEqual(told["sum"]["payload"]["performance"], {
            **general, "language": "cpp", "file": "bench_<name>.cpp",
            "draft_command": ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"]})
        self.assertEqual(told["add"]["payload"]["performance"], {
            **general, "language": "go", "file": "bench_<name>.go",
            "draft_command": ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"]})
        self.assertEqual((told["sum"]["payload"]["wanted"], told["sum"]["payload"]["directory"]), ("performance", SUM_FOLDER))
        # Its instructions: what a benchmark file of a compiled language is, and how one of its own is written.
        general_text = prompts.text("test_designer.performance.compiled") + "\n\n" + prompts.render(
            "test_designer.performance.compiled.rules", tolerance_percent="20", min_seconds="0.001", max_seconds="5",
            max_cases="8", max_files="3", light_seconds="%g" % validate_policy(POLICY)["light_seconds"])
        for leaf, own, other in (("sum", "test_designer.performance.cpp", "test_designer.performance.go"),
                                 ("add", "test_designer.performance.go", "test_designer.performance.cpp")):
            self.assertIn(general_text, told[leaf]["prompt"])
            self.assertIn(prompts.text(own), told[leaf]["prompt"])
            self.assertNotIn(prompts.text(other), told[leaf]["prompt"])
            self.assertNotIn("bench_<name>.py", told[leaf]["prompt"])
        # The Python leaf beside them is told what it always was told, and nothing of a compiled file.
        self.assertEqual(told["gen"]["payload"]["performance"], general)
        self.assertNotIn(general_text, told["gen"]["prompt"])
        self.assertIn("bench_<name>.py", told["gen"]["prompt"])

    def test_a_compiled_leaf_is_offered_benchmark_files_where_the_one_command_starts_none_and_never_a_count_file(self):
        # The stand-in's command starts no Python interpreter: the Python leaf's benchmark file is refused for that,
        # the C leaf's is tried. A count file of a compiled leaf is refused whatever it holds.
        python = "import gen\n\n\ndef bench_make():\n    \"\"\"Making one.\"\"\"\n    gen.make()\n"
        accepted, rejected, failures, _ = self.perform(
            {"sum": [{"write": {"bench_sum.cpp": SUM_BENCH},
                      "say": {"count_sum.py": "def test_x():\n    \"\"\"Counting.\"\"\"\n    assert 1\n"}}],
             "gen": [{"say": {"bench_gen.py": python}}]}, ["sum", "gen"])
        self.assertEqual([item["path"] for item in self.measured["files"]], [SUM_FOLDER + "bench_sum.cpp"])
        refused = {item["path"].rpartition("/")[2]: item["reasons"][0] for item in rejected}
        self.assertEqual(refused, {"count_sum.py": "count_files_not_offered", "bench_gen.py": "benchmarks_not_offered"})
        self.assertEqual([[item["path"] for item in batch] for batch in self.tried], [[SUM_FOLDER + "bench_sum.cpp"]])

    def test_a_design_without_the_one_command_cannot_ask_a_python_leaf_for_performance_files(self):
        with self.assertRaisesRegex(ValueError, "needs the command for one designed test file for every leaf that has no "
                                                "command of its own, and for the performance files of every leaf that is not "
                                                "of a compiled language"):
            self.perform({}, ["sum", "gen"], covered=["sum"], template=None)
        # Without the setting the same leaves are no leaves of this design, and nothing is asked of the command.
        self.wrote({})
        self.assertEqual(self.design(["add"], template=None, covered=["add"], measure=["gen"])[0], [])

    def test_what_the_gate_refuses_of_a_benchmark_file_goes_back_with_its_reasons_before_anything_is_tried(self):
        accepted, rejected, failures, _ = self.perform({"sum": [{"write": {
            "bench_main.cpp": SUM_BENCH + "int main() { return 0; }\n", "bench_silent.cpp": SUM_BENCH.replace(
                "// Adds two numbers a million times.\n", ""), "bench_sum.py": "def bench_x():\n    \"\"\"Counting.\"\"\"\n"}}]}, ["sum"])
        self.assertEqual((self.measured["files"], self.tried), ([], []))
        codes = {item["path"].rpartition("/")[2]: (item["reasons"][0], item["performance"]) for item in rejected}
        self.assertEqual(codes, {"bench_main.cpp": (leaf_test_design.REFUSED_BEFORE_BUILD, "time"),
                                 "bench_silent.cpp": ("measured_without_description", "time"),
                                 # A Python benchmark file's name is no file of the leaf: nothing is read at that path.
                                 "bench_sum.py": ("no_content", "time")})
        self.assertEqual(self.measured["leaves"], {"sum": "no_accepted_file"})

    def test_a_refused_benchmark_file_is_in_the_workspace_of_the_session_that_is_asked_again(self):
        better = SUM_BENCH.replace("sum_many", "sum_more")
        accepted, rejected, failures, _ = self.perform(
            {"sum": [{"write": {"bench_sum.cpp": SUM_IDLE}}, {"write": {"bench_sum.cpp": better}}]}, ["sum"], rounds=2)
        first, second = self.sessions()["sum"]
        path = SUM_FOLDER + "bench_sum.cpp"
        # Round 1: the only benchmark does not get slower with the leaf's units built without optimisation.
        refusal, = rejected
        self.assertEqual((refusal["round"], refusal["path"], refusal["reasons"][0]), (1, path, "no_performance_criterion"))
        self.assertEqual(refusal["reasons"][1], performance.explained(
            {"function": "bench_idle", "reason": "slowdown_not_detected", "slowed_percent": 4.0, "allowed_percent": 20,
             "needed_percent": 50, "language": "cpp"}, self.SETTINGS))
        self.assertIn("with this leaf's own source files built without optimisation this workload ran 4% slower", refusal["reasons"][1])
        self.assertIn("counts as one that measures this leaf only from 50% on", refusal["reasons"][1])
        # Round 2: its designer reads why, and starts from the file as it was.
        self.assertNotIn("earlier_files", first["payload"])
        self.assertEqual((second["payload"]["earlier_files"], second["started_from"]), ([path], {path: SUM_IDLE}))
        self.assertEqual([item["reasons"] for item in second["payload"]["feedback"]], [refusal["reasons"]])
        self.assertIn(prompts.text("test_designer.earlier"), second["prompt"])
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["content"], [case["function"] for case in entry["cases"]]),
                         (path, better, ["bench_sum_more"]))

    def test_a_session_of_a_compiled_leaf_is_not_told_of_a_refusal_that_no_gate_makes_for_its_files(self):
        # Round 1 accepts the C leaf's benchmark file and the leaf has no test yet, so round 2 asks it for tests
        # alone, beside that file. A session of a pytest leaf reads there that a file which imports from a
        # benchmark file is refused before it runs. No gate holds a compiled leaf's test file to that (the code is
        # given by the gates of pytest files and of ES modules), so its session is told of no such refusal.
        self.perform({"sum": [{"write": {"bench_sum.cpp": SUM_BENCH}}, {}]}, ["sum"], targets=["sum"], covered=[], rounds=2)
        first, second = self.sessions()["sum"]
        self.assertEqual([item["path"] for item in self.measured["files"]], [SUM_FOLDER + "bench_sum.cpp"])
        self.assertEqual(("performance" in first["payload"], "performance" in second["payload"]), (True, False))
        self.assertNotIn(prompts.text("test_designer.benchmark_files"), second["prompt"])
        self.assertNotIn("imports_benchmark_file", first["prompt"] + second["prompt"])
        # The same round of a pytest leaf reads it: the paragraph is left out by the leaf's language alone.
        accepted = [{"path": SUM_FOLDER + "bench_sum.cpp", "capability": "sum", "performance": "time"}]
        self.assertEqual(leaf_test_design._benchmark_files_told(False, "sum", set(), accepted),
                         "\n\n" + prompts.text("test_designer.benchmark_files"))

    def test_a_leaf_that_does_not_build_slowed_is_asked_for_no_benchmark_again_and_the_design_says_why(self):
        stuck = SUM_BENCH.replace("sum_many", "stuck")
        idle = GO_BENCH.replace('"add"', '"idle"')
        accepted, rejected, failures, _ = self.perform(
            {"sum": [{"write": {"bench_sum.cpp": stuck}}, {"write": {"bench_sum.cpp": SUM_BENCH}}],
             "add": [{"say": {"bench_add.go": idle}}, {"say": {"bench_add.go": GO_BENCH}}]}, ["sum", "add"], template=None, rounds=2)
        self.assertEqual(failures, [])
        by_path = {item["path"]: item for item in rejected}
        # The C leaf: the original with its file compiled without optimisation gives no program. The file goes
        # back with that reason, which is no fault of it, and the line its designer would read says so.
        refusal = by_path[SUM_FOLDER + "bench_sum.cpp"]
        self.assertEqual((refusal["round"], refusal["reasons"][0]), (1, "slowed_build_failed"))
        self.assertEqual(refusal["reasons"][1], performance.explained(
            {"function": "bench_stuck", "reason": "slowed_build_failed", "language": "cpp", "build": self.UNBUILT}, self.SETTINGS))
        self.assertIn("lib/sum.c:3: undefined reference to `half'", refusal["reasons"][1])
        # No designer can change that: the leaf is not asked for a benchmark again, though a round follows, and
        # the leaf beside it, whose workload only failed to notice the slowdown, is.
        sessions = self.sessions()
        self.assertEqual((len(sessions["sum"]), len(sessions["add"])), (1, 2))
        self.assertEqual(by_path[ADD_FOLDER + "bench_add.go"]["reasons"][0], "no_performance_criterion")
        # What the design hands back for the contract: the Go leaf's file, and why the C leaf has none.
        self.assertEqual(([item["capability"] for item in self.measured["files"]], self.measured["leaves"]),
                         (["add"], {"sum": "slowed_build_failed"}))
        self.assertEqual(performance.reason_class(self.measured["leaves"]["sum"]), "cannot_measure")

    def test_the_claims_of_a_leaf_that_does_not_build_slowed_are_closed_with_that_reason(self):
        stuck = SUM_BENCH.replace("sum_many", "stuck")
        claims = {"sum": [claim(1, "sum"), claim(2, "sum")], "add": [claim(3, "add")]}
        accepted, rejected, failures, _ = self.perform(
            {"sum": [{"write": {"bench_sum.cpp": stuck}, "claims": {"bench_sum.cpp": [{"function": "bench_stuck", "claim": "claim-1"}]}},
                     {"write": {"bench_sum.cpp": SUM_BENCH}, "claims": {"bench_sum.cpp": [{"function": "bench_sum_many", "claim": "claim-1"}]}}],
             "add": [{"say": {"bench_add.go": GO_BENCH}, "claims": {"bench_add.go": [{"function": "bench_add", "claim": "claim-3"}]}}]},
            ["sum", "add"], template=None, rounds=2, claims=claims)
        self.assertEqual(failures, [])
        refusal, = rejected
        self.assertEqual((refusal["path"], refusal["reasons"][0]), (SUM_FOLDER + "bench_sum.cpp", "slowed_build_failed"))
        # Every claim of the leaf that had no benchmark yet, the one the file measured and the one it did not, is
        # closed with the reason, and the leaf is asked for none of them again.
        self.assertEqual(len(self.sessions()["sum"]), 1)
        self.assertEqual((self.measured["claims"], self.measured["leaves"]),
                         ({"claim-1": "slowed_build_failed", "claim-2": "slowed_build_failed"}, {"sum": "slowed_build_failed"}))
        entry, = self.measured["files"]
        self.assertEqual((entry["capability"], [case["claim"] for case in entry["cases"]]), ("add", ["claim-3"]))

    def unreached_after_the_first_build(self, leaf, language, files):
        """A stand-in for leaf_test_design.compiled_unreached that knows nothing before the tree's first build
        (its first call: the one that says which leaves the design has) and names ``leaf`` afterwards, as a
        CMake shell does once the configured build says which source files it compiles."""
        asked = []
        entry = leaf_test_design.unreached_entry(language, "knockout_units_missing", files=files)

        def unreached(plan, tree):
            asked.append(1)
            return {} if len(asked) == 1 else {leaf: entry}
        return unreached

    def test_a_leaf_that_the_first_build_shows_no_knockout_to_reach_is_no_benchmark_target_of_that_call(self):
        # The C leaf is a benchmark target when the design is called; the tree's first build then shows that
        # the build compiles none of its source by itself. It leaves the compiled leaves, nobody is asked for a
        # benchmark file of it (a slowdown would reach nothing of it either), and the design says why in the
        # word the job's step has for such a leaf where it knows it before a call.
        found = {}
        with patch.object(leaf_test_design, "compiled_unreached", self.unreached_after_the_first_build("sum", "cpp", ["lib/sum.c"])):
            self.perform({"add": [{"say": {"bench_add.go": GO_BENCH}}]}, ["sum", "add"], template=None, unreached=found)
        self.assertEqual((sorted(found), found["sum"]["reason"]), (["sum"], "knockout_units_missing"))
        self.assertEqual(sorted(self.sessions()), ["add"])
        self.assertTrue(all(item["capability"] == "add" for round_files in self.tried for item in round_files))
        self.assertEqual(([item["capability"] for item in self.measured["files"]], self.measured["leaves"]),
                         (["add"], {"sum": "no_own_compile_unit"}))
        self.assertEqual(performance.reason_class(self.measured["leaves"]["sum"]), "cannot_measure")

    def test_the_claims_of_a_leaf_that_the_first_build_shows_no_knockout_to_reach_are_closed_with_that_reason(self):
        claims = {"sum": [claim(1, "sum"), claim(2, "sum")], "add": [claim(3, "add")]}
        with patch.object(leaf_test_design, "compiled_unreached", self.unreached_after_the_first_build("sum", "cpp", ["lib/sum.c"])):
            self.perform({"add": [{"say": {"bench_add.go": GO_BENCH}, "claims": {"bench_add.go": [{"function": "bench_add", "claim": "claim-3"}]}}]},
                         ["sum", "add"], template=None, rounds=2, claims=claims)
        self.assertEqual(sorted(self.sessions()), ["add"])
        self.assertEqual((self.measured["claims"], self.measured["leaves"]),
                         ({"claim-1": "no_own_compile_unit", "claim-2": "no_own_compile_unit"}, {"sum": "no_own_compile_unit"}))
        entry, = self.measured["files"]
        self.assertEqual((entry["capability"], [case["claim"] for case in entry["cases"]]), ("add", ["claim-3"]))

    def test_a_session_is_told_the_allowed_difference_that_holds_for_files_of_its_language(self):
        # The owner allows 5%: a compiled file is held to the floor of a file whose arms are builds, and its
        # designer is told that number, in the payload and in the instructions; a Python leaf's the owner's.
        self.wrote({"sum": [{"write": {"bench_sum.cpp": SUM_BENCH}}], "add": [{"say": {"bench_add.go": GO_BENCH}}],
                    "gen": [{"say": {"bench_gen.py": "import gen\n\n\ndef bench_make():\n    \"\"\"Makes one.\"\"\"\n    gen.make()\n"}}]})
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        plan = self.plan(tree)
        low = {**self.SETTINGS, "tolerance_percent": 5}
        with patch.object(leaf_test_design, "_trial", designs.passing), \
                patch.object(leaf_test_design, "_compiled_probe", lambda tree, record, until=None, files=(), edition=None: (None, None)), \
                patch.object(performance, "trial", self.trial):
            leaf_test_design.design_tests(
                tree, base, plan, ["sum", "add", "gen"], validate_policy(POLICY), leaf_test_design._template(self.template), directory,
                identity, self.runner(), None, 1, time.time() + 3000, compiled=leaf_test_design.compiled_designs(plan, tree),
                covered=["sum", "add", "gen"], performance=low, measure=["sum", "add", "gen"], measured={})
        sessions = self.sessions()
        self.assertEqual({leaf: entries[0]["payload"]["performance"]["tolerance_percent"] for leaf, entries in sessions.items()},
                         {"sum": 20, "add": 20, "gen": 5})
        for leaf in ("sum", "add"):
            self.assertIn("the rewritten project may be at most 20% slower", sessions[leaf][0]["prompt"])
        self.assertIn("the rewritten project may be at most 5% slower", sessions["gen"][0]["prompt"])
        self.assertNotIn("20% slower", sessions["gen"][0]["prompt"])

    def test_the_reviewer_of_a_compiled_benchmark_file_reads_its_registrations_with_their_sentences(self):
        self.perform({"sum": [{"write": {"bench_sum.cpp": SUM_BENCH}}]}, ["sum"], reviewer=True)
        review, = [entry for entry in self.told() if "leaf" not in entry["payload"]]
        told, = review["payload"]["tests"]
        self.assertEqual((told["path"], told["language"], told["performance"], told["measures"], "knockout" in told),
                         (SUM_FOLDER + "bench_sum.cpp", "cpp", "time",
                          [{"name": "bench_sum_many", "measures": "Adds two numbers a million times.", "criterion": True}], False))
        self.assertIn(prompts.text("test_reviewer.performance.compiled"), review["prompt"])
        self.assertEqual(len(self.measured["files"]), 1)

    def test_in_a_job_of_declared_claims_a_benchmark_names_its_claim_in_the_answer_or_in_the_comment_above_it(self):
        both = SUM_BENCH + "\n// Adds two numbers ten times.\n// claim: claim-2\nNANOLIZE_BENCH(sum_few) { sink = sum(1, 2); }\n"
        claims = {"sum": [claim(1, "sum"), claim(2, "sum")]}
        accepted, rejected, failures, _ = self.perform(
            {"sum": [{"write": {"bench_sum.cpp": both},
                      "claims": {"bench_sum.cpp": [{"function": "bench_sum_many", "claim": "claim-1"}]}}]},
            ["sum"], claims=claims)
        self.assertEqual((rejected, failures), ([], []))
        entry, = self.measured["files"]
        self.assertEqual((performance.language(entry["check"]), entry["device"],
                          [(case["function"], case["claim"]) for case in entry["cases"]]),
                         ("cpp", "cpu", [("bench_sum_many", "claim-1"), ("bench_sum_few", "claim-2")]))
        self.assertEqual(entry["check"]["env"]["CUDA_VISIBLE_DEVICES"], "")  # a file of the processor's claims
        session, = self.sessions()["sum"]
        told = session["payload"]["performance"]
        self.assertEqual((told["language"], told["file"], [item["id"] for item in told["claims"]], told["room"]),
                         ("cpp", "bench_<name>.cpp", ["claim-1", "claim-2"], 20))
        self.assertIn(prompts.text("test_designer.performance.cpp"), session["prompt"])
        self.assertIn(prompts.render("test_designer.performance.declared.compiled", max_benchmarks="20"), session["prompt"])
        self.assertNotIn(prompts.text("test_designer.performance.compiled"), session["prompt"])

    def test_a_claim_that_only_the_comment_above_a_benchmark_names_is_not_declined_with_the_others(self):
        # The answer says why one claim cannot be measured (performance_none) beside a file whose benchmark names
        # the other claim in the line of its comment alone, as its designer is told it may. The file names that
        # claim: only the claim no file of the answer names is declined. (Read from the answer's entries alone,
        # the file's claim was declined too: the file went back, and nobody was asked for the claim again.)
        idle = SUM_IDLE.replace("// Adds two numbers once.\n", "// Adds two numbers once.\n// claim: claim-1\n")
        self.assertNotEqual(idle, SUM_IDLE)
        why = "The other statement needs data the tree does not hold."
        claims = {"sum": [claim(1, "sum"), claim(2, "sum")]}
        accepted, rejected, failures, _ = self.perform({"sum": [{"write": {"bench_sum.cpp": idle}, "none": why}]}, ["sum"],
                                                       rounds=2, claims=claims)
        self.assertEqual(failures, [])
        # The first round sends the file back (its benchmark did not notice the slowdown, and a round is left).
        self.assertEqual([(item["round"], item["path"], item["reasons"][0]) for item in rejected],
                         [(1, SUM_FOLDER + "bench_sum.cpp", "benchmark_not_a_criterion")])
        # The second session is asked for the file's claim alone, with why its benchmark went back.
        self.assertEqual([[(item["id"], item.get("earlier")) for item in session["payload"]["performance"]["claims"]]
                          for session in self.sessions()["sum"]],
                         [[("claim-1", None), ("claim-2", None)], [("claim-1", "slowdown_not_detected")]])
        # Its file is kept at the end for the claim it timed, and the other claim alone ends declined.
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], [(case["function"], case["claim"], case["criterion"]) for case in entry["cases"]]),
                         (SUM_FOLDER + "bench_sum.cpp", [("bench_idle", "claim-1", False)]))
        self.assertEqual((self.measured["claims"], self.measured["leaves"], self.measured["declined"]),
                         ({"claim-2": "designer_declined"}, {}, {"sum": why}))

    def test_a_claim_named_in_a_comment_of_a_file_whose_benchmarks_cannot_be_read_is_not_declined_either(self):
        # The file's registration names no identifier, so no benchmark is read in it and it is refused before a
        # build. Its comment names the claim all the same, as its designer was told to write it: the answer's
        # performance_none does not decline that claim, and the leaf is asked again for it, as it is where the
        # answer's entry names the claim. (Read with its benchmarks alone, the file named no claim: the claim was
        # declined with the other, and nobody was asked to correct the file.)
        unread = SUM_IDLE.replace("// Adds two numbers once.\n", "// Adds two numbers once.\n// claim: claim-1\n").replace(
            "NANOLIZE_BENCH(idle)", 'NANOLIZE_BENCH("idle")')
        self.assertEqual(benchmark_generators.of("cpp").benchmarks({"content": unread, "language": "cpp"}), [])
        path, why = SUM_FOLDER + "bench_sum.cpp", "The other statement needs data the tree does not hold."

        def ended(answer):
            for kept in (self.log, Path(str(self.log) + ".sum")):  # what the sessions of the design before this one left
                if kept.exists():
                    kept.unlink()
            _, rejected, failures, _ = self.perform({"sum": [{"write": {"bench_sum.cpp": unread}, "none": why, **answer}]}, ["sum"],
                                                    rounds=2, claims={"sum": [claim(1, "sum"), claim(2, "sum")]})
            return ([(item["round"], item["path"], item["reasons"][0]) for item in rejected], failures,
                    [[(item["id"], item.get("earlier")) for item in session["payload"]["performance"]["claims"]]
                     for session in self.sessions()["sum"]],
                    self.measured["files"], self.measured["claims"], self.measured["leaves"])
        # Both rounds refuse the file; the second session is asked for its claim alone; the other claim alone is declined.
        expected = ([(1, path, "refused_before_build"), (2, path, "refused_before_build")], [],
                    [[("claim-1", None), ("claim-2", None)], [("claim-1", None)]], [],
                    {"claim-1": "no_accepted_file", "claim-2": "designer_declined"}, {"sum": "no_accepted_file"})
        self.assertEqual(ended({"claims": {"bench_sum.cpp": [{"function": "bench_idle", "claim": "claim-1"}]}}), expected)
        self.assertEqual(ended({}), expected)  # the comment alone
        # A line above nothing names no claim in a file whose benchmarks are read, and a Python file has no such line.
        named = leaf_test_design._claim_lines
        self.assertEqual(named({"content": unread, "language": "cpp", "claims": []}), ["claim-1"])
        self.assertEqual(named({"content": "// claim: claim-2\n\n" + SUM_IDLE, "language": "cpp", "claims": []}), [])
        self.assertEqual(named({"content": "# claim: claim-1\ndef bench_one():\n    \"\"\"Counting.\"\"\"\n", "claims": []}), [])


if __name__ == "__main__":
    unittest.main()
