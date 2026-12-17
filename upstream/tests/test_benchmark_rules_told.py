# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a designer and a reviewer of benchmark files are told of a rule, held to the judge that applies it.

A sentence of the catalog that says what a judge of benchmark files does stands beside the code that does it,
and nothing ties the two: the code is changed, or never did what the sentence says, and a session acts on the
sentence. Each test here takes one such rule. It asks the judge itself, by the constant it applies or by a
call of it on one small sample for each clause of the sentence, and holds the words of the entry to what came
back, in the instructions as a session reads them. A rule that changes without its sentence fails here, and so
does a sentence that says more or less than the rule.
"""

import ast
import importlib.util
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_declared_rounds as rounds
import test_performance_measure as measured
from test_performance_declared import claim

from nanolize import (
    benchmark_generators, benchmark_runner, compiled, es_bench, es_benchmarks, languages, leaf_test_design,
    leaf_test_validity, pair, performance, prompts, step_launcher, verification,
)
from nanolize.compiled import go, rust


SETTINGS = performance.normalize(True)


def designers():
    """The instructions of every session that is asked for benchmark files, as it reads them: of a Python
    leaf, of a leaf of each compiled language and of a design of vitest and of Jest files, each in a job that
    measures every selected leaf and in one that measures what the project declares."""
    told = {}
    for scope, declared in (("leaves", False), ("declared", True)):
        told["python, " + scope] = leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=declared)
        for language in ("cpp", "go", "rust"):
            told[language + ", " + scope] = leaf_test_design._designer_prompt(60, kind=language, performance=SETTINGS,
                                                                           declared=declared)
        for runner in ("vitest", "jest"):
            told[runner + ", " + scope] = leaf_test_design._designer_prompt(
                60, kind="node", runner=None if runner == "vitest" else runner, benchmarks="node", performance=SETTINGS,
                declared=declared)
    return told


# What the launcher of a step found when it ended the step (the ``limit`` of such a run's result).
FOUND = {"kind": "processes", "allowed": 3072, "seen": 3100}


class EndedRuns(measured.Script):
    """The runs of a file's three arms (test_performance_measure.Script), of which an arm's run is ended for a
    limit of a step (``statuses``: arm -> verification.OVER_LIMIT) and says what its launcher found."""

    def __call__(self, tree, check, options, limit, side="original"):
        result, report = super().__call__(tree, check, options, limit, side)
        return ({**result, "limit": FOUND} if result["status"] == verification.OVER_LIMIT else result), report


def time_file(script, calibrate=False, slowed=None):
    """performance._time_file on a file of two functions with the runs ``script`` gives: with ``calibrate`` from
    the file's first run on, else the measuring rounds alone; ``slowed``: the third arm is the original slowed."""
    names = ["bench_a", "bench_b"]
    with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
        return performance._time_file(measured.ARMS, measured.CHECK, names, {} if calibrate else dict.fromkeys(names, 4),
                                      measured.SETTINGS, 3600, 60, calibrate, set(names), False, slowed=slowed)


class _Stopped(Exception):
    """Raised in the place of a measurement's next step, once what the test asks about was seen."""


class TheLimitsOfARun(unittest.TestCase):
    """Every run of a designed benchmark is a step under limits, and so is each program of a compiled file's
    build: one that passes a limit is ended, and no function of the file is then a criterion (over_limit).
    No designer of any language read a word of it before the refusal said so."""

    def test_every_designer_of_benchmark_files_reads_the_limits_a_run_is_ended_for(self):
        limits = verification.limited({"argv": ["true"]})["_limits"]
        self.assertEqual(limits, {"processes": verification.LIMITS["processes"]})
        most = int(verification.WATCH_SHARE * verification.LIMITS["processes"])
        # What the launcher of such a step is started with: the most processes and threads the step may have.
        self.assertIn("tasks=%d," % most, verification._launched(["true"], limits, 0, 3)[6])
        # Its look at the step: every thread counts, more than that number ends the step and the number itself
        # does not; where the system lists no processes, nothing is counted.
        for threads, found in (({11: most}, None), ({11: most - 1, 12: 2}, ("processes", most, most + 1)), (None, None)):
            with patch.object(step_launcher, "processes", lambda root, gone=None, threads=threads: threads):
                self.assertEqual(step_launcher.looked(1, most, 0), found)
        # The memory: more than the allowance ends the step, and the allowance is a share of what the process
        # that runs the step may use.
        with patch.object(step_launcher, "processes", lambda root, gone=None: {11: 1}), \
                patch.object(step_launcher, "_fields", lambda path, names: {}):
            for held, ended in ((900, False), (901, True)):
                with patch.object(step_launcher, "own", lambda pid, held=held: held):
                    self.assertEqual(step_launcher.looked(1, most, 900) is not None, ended)
        with patch.object(pair, "memory_gb", lambda: 8.0):
            self.assertEqual(verification._memory_allowed(limits), int(verification.MEMORY_SHARE * 8 * 2 ** 30))
        share = {0.9: "nine tenths"}[verification.MEMORY_SHARE]
        # What a file's function then is, and what the line of its refusal says of the limit.
        self.assertEqual(performance._criterion(None, performance.OVER_LIMIT), {"criterion": False, "reason": "over_limit"})
        line = performance.explained({"function": "bench_x", "reason": performance.OVER_LIMIT,
                                      "limit": {"kind": "processes", "allowed": most, "seen": most + 1}}, SETTINGS)
        self.assertIn("over_limit: ", line)
        self.assertIn("(it had %d processes and threads; %d are allowed)" % (most + 1, most), line)
        sessions = designers()
        self.assertEqual(len(sessions), 12)
        for session, told in sessions.items():
            with self.subTest(session=session):
                self.assertEqual(told.count("On Linux it counts the processes of such a step"), 1)
                for words in ("each thread as one", "more than %d" % most,
                              "more than %s of the memory the harness may use where" % share,
                              "the reason over_limit says which limit was passed, what was seen and what is allowed"):
                    self.assertEqual(told.count(words), 1, words)  # told, and told once

    def test_the_reason_names_the_limit_where_the_measurement_gives_it_and_the_designer_reads_where(self):
        # Every designer read "(the reason over_limit says which limit was passed, what was seen and what is
        # allowed)" of any run that was ended. A run on the original that is ended after the file's first gives
        # its functions original_failed, whose line names no limit.
        both, over = {name: measured.flat() for name in ("bench_a", "bench_b")}, verification.OVER_LIMIT
        # The file's first run, on the original: the file's reason, with what was found.
        first = time_file(EndedRuns(both, statuses={"original": over}), calibrate=True)
        self.assertEqual((first["reason"], first["limit"], first["cases"]), ("over_limit", FOUND, {}))
        # A later run on the original: every function of the file failed on the original, and no limit is kept.
        later = time_file(EndedRuns(both, statuses={"original_again": over}))
        self.assertEqual((later["reason"], later["cases"]),
                         (None, dict.fromkeys(both, {"status": "original_failed", "calls": 4})))
        # The run with the leaf slowed: every function has the reason and what was found, and its calls.
        slowed = time_file(EndedRuns(both, statuses={"candidate": over}), slowed=1.0)
        self.assertEqual((slowed["reason"], slowed["cases"]),
                         (None, dict.fromkeys(both, {"status": "over_limit", "calls": 4, "limit": FOUND})))
        cases = {"first": {**performance._criterion(None, first["reason"]), "limit": first["limit"]},
                 "later": performance._criterion(later["cases"]["bench_a"], None),
                 "slowed": performance._criterion(slowed["cases"]["bench_a"], None)}
        # No function is a criterion on any of the three; only on the slowed arm's was it timed on the original,
        # which is what a job that measures claims keeps as measured (deciding nothing).
        self.assertEqual({key: (case["criterion"], case["reason"], performance.timed_on_original(case))
                          for key, case in cases.items()},
                         {"first": (False, "over_limit", False), "later": (False, "original_failed", False),
                          "slowed": (False, "over_limit", True)})
        lines = {key: performance.explained({"function": "bench_a", **case}, SETTINGS) for key, case in cases.items()}
        found = "(it had %d processes and threads; %d are allowed)" % (FOUND["seen"], FOUND["allowed"])
        self.assertEqual({key: found in line for key, line in lines.items()}, {"first": True, "later": False, "slowed": True})
        self.assertEqual(lines["later"], "bench_a: original_failed: the function failed, or its run did not end, on the "
                                         "original in one of the runs.")
        # What each designer reads in the brackets: the reason with the limit for the first run and the slowed
        # one, and original_failed, without one, for a later run on the original.
        promise = "(the reason over_limit says which limit was passed, what was seen and what is allowed, "
        for session, told in designers().items():
            with self.subTest(session=session):
                self.assertEqual(told.count(promise), 1)
                bracket = told[told.index(promise):]
                bracket = bracket[:bracket.index(")") + 1]
                self.assertRegex(bracket, r"first (?:build and first )?run")
                self.assertRegex(bracket, r"slowed|made slower")
                self.assertRegex(bracket, r"a later (?:run|step) on the original")
                self.assertTrue(bracket.endswith("original_failed, which names no limit)"), bracket)
        # And a designed file's check is made a step under limits before anything of the file runs: without that
        # no run would be ended at all.
        made, real = [], verification.limited

        def limited(check):
            made.append(real(check))
            raise _Stopped()
        files = [{"path": "tests/bench_core.py", "capability": "core", "check": measured.CHECK, "functions": ["bench_a"]}]
        with patch.object(verification, "limited", limited), self.assertRaises(_Stopped):
            performance._measure_here("/nowhere", {"root": "/nowhere", "commit": "0" * 40}, {"slow": 1.0}, files,
                                      {"core": ["pkg/core.py"]}, SETTINGS, 0, True, None)
        self.assertEqual([check["_limits"] for check in made], [{"processes": verification.LIMITS["processes"]}])

    def test_the_reviewer_of_a_benchmark_file_reads_the_limits_its_designer_was_told(self):
        # The designer is asked for work that starts few threads and processes and holds little memory. The
        # reviewer, whose grounds refuse a workload that is not one a user would run, read no word of a limit.
        limits = verification.limited({"argv": ["true"]})["_limits"]
        most = int(verification.WATCH_SHARE * verification.LIMITS["processes"])
        self.assertIn("tasks=%d," % most, verification._launched(["true"], limits, 0, 3)[6])
        with patch.object(pair, "memory_gb", lambda: 8.0):
            self.assertEqual(verification._memory_allowed(limits), int(verification.MEMORY_SHARE * 8 * 2 ** 30))
        counted = "more than %d" % most
        memory = "more than %s of the memory the harness may use" % {0.9: "nine tenths"}[verification.MEMORY_SHARE]
        # What both sides read of it: one paragraph, with the launcher's number.
        paragraph = prompts.render("shared.test_performance.run_limits", max_step_tasks=str(most))
        self.assertEqual((paragraph.count(counted), paragraph.count(memory)), (1, 1))
        reviews = {}
        for scope, declared in (("leaves", False), ("declared", True)):
            reviews["python, " + scope] = leaf_test_design._reviewer_prompt(performance=True, declared=declared)
            for language in ("cpp", "go", "rust"):
                reviews[language + ", " + scope] = leaf_test_design._reviewer_prompt(performance=True, declared=declared,
                                                                                    language=language)
            for runner in ("vitest", "jest"):
                reviews[runner + ", " + scope] = leaf_test_design._reviewer_prompt(
                    performance=True, declared=declared, kind="node", runner=None if runner == "vitest" else runner,
                    benchmarks="node")
        sessions = designers()
        self.assertEqual(sorted(reviews), sorted(sessions))  # the review of the files of every session that writes them
        for session, review in reviews.items():
            with self.subTest(session=session):
                for told in (sessions[session], review):
                    # The same two numbers on both sides, each said once, and the same asked of a workload.
                    self.assertEqual((told.count(counted), told.count(memory), told.count("each thread as one")), (1, 1, 1))
                    self.assertEqual(told.count("none for each item of its input"), 1)
                    # A workload shaped as its designer was asked is no ground by itself: said to both sides.
                    self.assertEqual(told.count("by itself no sign that the workload is not the work a user of the "
                                                "capability would run"), 1)
                    # The paragraph is one of a file of any language: it names a build's programs where a file has one.
                    self.assertEqual(told.count("and every program of its build where the file is built first"), 1)
                # One paragraph, whole and once, in what each side reads: the two sides cannot differ in a word of it.
                self.assertEqual((sessions[session].count(paragraph), review.count(paragraph)), (1, 1))
        # A review reads one of the two entries on a performance file and never both, and neither holds a word of
        # the limits any more, nor does a designer's own entry beside the name of the paragraph.
        for declared in (False, True):
            review = leaf_test_design._reviewer_prompt(performance=True, declared=declared)
            self.assertEqual((prompts.text("test_reviewer.performance") in review,
                              prompts.text("test_reviewer.performance.declared") in review), (not declared, declared))
        for entry in ("test_reviewer.performance", "test_reviewer.performance.declared", "test_designer.performance",
                      "test_designer.performance.declared", "test_designer.performance.compiled.rules",
                      "test_designer.performance.node.rules"):
            for words in ("each thread as one", "of the memory the harness may use", "none for each item of its input"):
                self.assertNotIn(words, prompts.entries()[entry]["text"], entry)


SHELLS = {"cpp": {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "flags": ["-O2"]},
          "go": {"module": "example.test/calc", "path": "."}, "rust": {"crate": "toy", "path": "."}}


def compiled_check(language):
    """The check of a benchmark file of a compiled ``language``, as a design makes it."""
    return performance.benchmark_check(
        {"timeout": 60}, None, "performance-core-1", "core",
        "tests/nanolize_contracts/core/bench_core." + {"cpp": "cpp", "go": "go", "rust": "rs"}[language],
        compiled={"language": language, "shell": SHELLS[language]})


# The margin as the designer and the reviewer of a C or C++ benchmark file read it, in the one paragraph both
# read (shared.test_performance.cpp_margin). It stood in an entry of each side, the reviewer's in the past tense.
MARGIN = ("it runs at least %d%% slower with the capability's own source files compiled without optimisation than on the "
          "better of the two builds of the original, and at least twice the allowed difference, taken as it is widened where "
          "the workload's time varies by more, plus what those two builds differ by where that is more")
FIRST_OF_THE_MARGIN = "A build without optimisation is a build of another kind"


class TheMarginOfAWorkloadOfCAndCpp(unittest.TestCase):
    """A C or C++ leaf is slowed by building its own files without optimisation, which is a build of another
    kind: a workload counts as a criterion only from a margin on (benchmark_generators.Compiled.needed,
    performance._criterion). Its designer read "by more than the allowed difference", which is the rule of Go
    and Rust, and met the margin in the refusal; its reviewer read nothing of it."""

    def needed(self, language, **found):
        check = compiled_check(language)
        return benchmark_generators.for_check(check).needed(check, found)

    def test_the_designer_and_the_reviewer_of_a_c_or_cpp_file_read_the_margin_a_workload_decides_from(self):
        least = performance.SLOWED_BUILD_PERCENT
        # The judge: the least; twice the allowed difference where that is more; what the two builds of the
        # original differ by on top of that. No margin for a language that is slowed by a factor.
        self.assertEqual(self.needed("cpp", allowed_percent=20), least)
        self.assertEqual(self.needed("cpp", allowed_percent=least, builds_percent=0.0), 2 * least)
        self.assertEqual(self.needed("cpp", allowed_percent=least, builds_percent=7.0), 2 * least + 7)
        self.assertEqual((self.needed("go", allowed_percent=20), self.needed("rust", allowed_percent=20)), (None, None))
        # A workload that is slower than a candidate may be and under the margin is no criterion; at the margin it is.
        measured = {"seconds": {"original": 1.0}, "noise_percent": 0.0, "allowed_percent": 20, "widened": False,
                    "clock": "wall", "needed_percent": least}
        for slower, criterion in ((least - 1, False), (least, True)):
            case = performance._criterion({"status": "measured", "calls": 5, "first": {**measured, "slower_percent": slower}}, None)
            self.assertEqual((case["criterion"], case.get("reason")), (criterion, None if criterion else "slowdown_not_detected"))
        margin = ("at least %d%% slower with the capability's own source files compiled without optimisation than on the "
                  "better of" % least)
        twice = "and at least twice the allowed difference, taken as it "
        pointer = ("and by a larger margin where the paragraph below that begins A benchmark file of this capability names "
                   "one for its language")
        onward = "the paragraph below that begins " + FIRST_OF_THE_MARGIN + " names it"
        stated = prompts.render("shared.test_performance.cpp_margin", slowed_build_percent="%g" % least)
        self.assertTrue(stated.startswith(FIRST_OF_THE_MARGIN))
        self.assertEqual((stated.count(margin), stated.count(twice), stated.count("\n\n")), (1, 1, 0))
        sessions = designers()
        for scope in ("leaves", "declared"):
            for language in ("cpp", "go", "rust"):
                with self.subTest(language=language, scope=scope):
                    told = sessions[language + ", " + scope]
                    # Every compiled designer reads that its language's paragraph may name a margin, and that
                    # paragraph stands below the sentence; only the one of C and C++ names one, by the first words
                    # of the paragraph that states it, which stands below in turn and in no other language's session.
                    self.assertEqual(told.count(pointer), 1)
                    named = [paragraph for paragraph in told.split("\n\n")
                             if paragraph.startswith("A benchmark file of this capability")]
                    self.assertEqual(len(named), 1)
                    self.assertLess(told.index(pointer), told.index(named[0]))
                    self.assertEqual((named[0].count(onward), told.count(stated)), (1, 1) if language == "cpp" else (0, 0))
                    self.assertEqual((named[0].count(margin), named[0].count(twice)), (0, 0))
                    self.assertEqual(told.count(FIRST_OF_THE_MARGIN), 2 if language == "cpp" else 0)  # named, then stated
                    if language == "cpp":
                        self.assertLess(told.index(named[0]), told.index(stated))
                    self.assertEqual(told.count(margin), 1 if language == "cpp" else 0)
        # The reviewer of a C or C++ benchmark file reads the same paragraph, whole and once, after the one on a
        # compiled language's file; the reviewer of a Go or a Rust file reads nothing of a margin.
        entry = prompts.text("test_reviewer.performance.compiled")
        for declared in (False, True):
            for language in ("cpp", "go", "rust"):
                review = leaf_test_design._reviewer_prompt(performance=True, declared=declared, language=language)
                self.assertEqual((review.count(stated), review.count(margin), review.count(twice)),
                                 (1, 1, 1) if language == "cpp" else (0, 0, 0), language)
                if language == "cpp":
                    self.assertLess(review.index(entry), review.index(stated))
        for own in ("test_reviewer.performance.compiled", "test_designer.performance.cpp"):
            self.assertNotIn("than on the better of", prompts.text(own))

    def test_the_allowed_difference_the_margin_doubles_is_the_widened_one(self):
        # "at least twice the allowed difference" read as twice the owner's percentage, which the entries call the
        # allowed difference. The judge doubles the difference the workload is held to, and that is wider where
        # the workload's time varies by more than the owner allows.
        check = compiled_check("cpp")
        needed = benchmark_generators.for_check(check).needed
        steady = performance.statistic([(1.0, 1.0, 3.0)] * 3, 20, True)
        varying = performance.statistic([(1.0, 1.4, 3.0)] * 3, 20, True)
        self.assertEqual((steady["allowed_percent"], steady["widened"], steady["builds_percent"]), (20, False, 0.0))
        self.assertEqual((varying["widened"], varying["allowed_percent"]),
                         (True, math.ceil(performance.WIDEN * varying["noise_percent"])))
        self.assertEqual(needed(check, steady), max(performance.SLOWED_BUILD_PERCENT, 2 * 20))
        self.assertEqual(needed(check, varying), 2 * varying["allowed_percent"] + varying["builds_percent"])
        self.assertGreater(needed(check, varying), max(performance.SLOWED_BUILD_PERCENT, 2 * 20 + varying["builds_percent"]))
        # (One paragraph says so to both sides; the entries of each side hold the clause no longer.)
        stated = prompts.render("shared.test_performance.cpp_margin", slowed_build_percent="%g" % performance.SLOWED_BUILD_PERCENT)
        self.assertEqual(stated.count("at least twice the allowed difference, taken as it is widened where the workload's "
                                      "time varies by more, plus what"), 1)
        for entry in ("test_designer.performance.cpp", "test_reviewer.performance.compiled"):
            self.assertNotIn("twice the allowed difference", prompts.text(entry))

    def test_the_designer_and_the_reviewer_state_one_margin(self):
        # One rule, which stood in two entries and two tenses: here the sentence that states it is taken from what
        # each side's session reads, the two are held to one another, and both to the same calls of the judge.
        least, allowed, apart = performance.SLOWED_BUILD_PERCENT, 30, 7.0
        self.assertEqual(self.needed("cpp", allowed_percent=20, builds_percent=apart), least)  # the least
        self.assertEqual(self.needed("cpp", allowed_percent=allowed, builds_percent=apart), 2 * allowed + apart)  # where more
        sides = {"designer": designers()["cpp, leaves"],
                 "reviewer": leaf_test_design._reviewer_prompt(performance=True, language="cpp")}
        sentences = {}
        for side, told in sides.items():
            found = [sentence for sentence in re.split(r"(?<=[.])\s+", told) if "than on the better of" in sentence]
            self.assertEqual(len(found), 1, side)
            sentences[side] = found[0]
        # The same sentence on both sides, word for word: the same number and the same conditions.
        self.assertEqual(sentences["designer"], sentences["reviewer"])
        for side, sentence in sentences.items():
            self.assertEqual(sentence.count(MARGIN % least), 1, side)
            self.assertEqual(re.findall(r"\d+", sentence), [str(least)], side)  # the rule's one number, on either side


GO_BENCH = '''//go:build nanolize

package bench

import (
	"example.test/calc/core"
	"nanolize"
)

var sink int

func init() {
	// Summing the first thousand integers.
	nanolize.Bench("core_sum", func() { sink = core.Sum(1000) })
}
'''
# Each clause of the sentence on what is refused of a Go benchmark file before a build, with a file that differs
# from GO_BENCH in that one thing and the first words of the toolkit's refusal of it.
GO_REFUSED = (
    ("a first line that is not //go:build nanolize", lambda text: text.split("\n", 1)[1], "Its first line is not"),
    ("no package clause", lambda text: text.replace("package bench\n", ""), "It has no package clause"),
    ("or package main", lambda text: text.replace("package bench", "package main"), "It is a package main"),
    ("a function main", lambda text: text + "\nfunc main() {}\n", "It defines a function main"),
    ("no nanolize.Bench registration", lambda text: text.replace("nanolize.Bench(", "nanolize.Other("), "It registers no benchmark"),
    ("a workload's name that is no string literal", lambda text: text.replace('"core_sum"', "name"),
     "A case is registered under a name that is no plain string literal"),
    ("that is no such identifier", lambda text: text.replace('"core_sum"', '"core-sum"'), "The name 'core-sum' is no identifier"),
    ("or that another workload of the file has",
     lambda text: text.replace("}\n", '\tnanolize.Bench("core_sum", func() { sink = core.Sum(10) })\n}\n'),
     "The name 'core_sum' is registered twice"),
    ("what starts a process", lambda text: text.replace('"nanolize"', '"nanolize"\n\t"os/exec"'), "It starts a process"),
    ("opens a socket", lambda text: text.replace('"nanolize"', '"nanolize"\n\t"net"'), "It opens a socket"),
    ("names the knockout's own switch", lambda text: text.replace("core.Sum(1000)", "len(%r)" % go.ARMED).replace("'", '"'),
     "It names the knockout's switch"),
)


class WhatIsRefusedOfAGoBenchmarkFile(unittest.TestCase):
    """The toolkit of Go reads a benchmark file before any build (compiled.go.check_file): its sentences are the
    refusal. The designer read that a Test function or a scenario beside the workloads is refused, which
    nothing refuses, and nothing of the rule on a workload's name, which the refusal alone stated."""

    def refused(self, text):
        return compiled.toolkit("go").check_file("benchmark", text)

    def test_a_file_whose_name_is_a_test_files_to_go_is_refused_and_the_designer_reads_both_forms(self):
        # "<name> ends in _test" did not say it of bench_test.go, whose <name> is test: the language reads every
        # file that ends in _test.go as a test file, and the gate's path rule refuses the name.
        directory = leaf_test_design._directory("core")
        allowed = {name: leaf_test_design._compiled_path(directory + name, "core", "go", "benchmark")
                   for name in ("bench_test.go", "bench_sum_test.go", "bench_sum.go", "bench_tests.go", "bench_latest.go")}
        self.assertEqual(allowed, {"bench_test.go": False, "bench_sum_test.go": False, "bench_sum.go": True,
                                   "bench_tests.go": True, "bench_latest.go": True})
        self.assertEqual(prompts.text("test_designer.performance.go").count(
            "and a <name> that is not test and ends neither in _test nor in the name of an operating system or a "
            "processor."), 1)

    def test_the_list_of_what_is_refused_before_a_build_names_the_verifiers_directories_too(self):
        # "What the harness refuses before any build is, for a benchmark file: ..." listed what the toolkit refuses,
        # and read as all of it. The gate of a benchmark file refuses under the same code a text that names one of
        # the verifier's directories, which the toolkit of Go does not read.
        name = languages.get("go").files["benchmark"].replace("{stem}", "core_sum")
        test = {"path": leaf_test_design._directory("core") + name, "language": "go"}
        with tempfile.TemporaryDirectory() as tree:
            gate = lambda content: benchmark_generators.of("go").gate({**test, "content": content}, "core", tree, set())
            self.assertEqual(gate(GO_BENCH), ([], False))
            for directory in leaf_test_design.VERIFIER_NAMES:
                in_a_string = GO_BENCH.replace("core.Sum(1000)", 'core.Sum(len("%s"))' % directory)
                in_a_comment = GO_BENCH.replace("thousand integers.", "thousand integers, as %s has them." % directory)
                for text in (in_a_string, in_a_comment):
                    with self.subTest(directory=directory, text=text):
                        self.assertNotEqual(text, GO_BENCH)
                        self.assertEqual(self.refused(text), [])  # nothing of the toolkit's list
                        reasons, refused = gate(text)
                        self.assertEqual((reasons[0], refused), (leaf_test_design.REFUSED_BEFORE_BUILD, True))
                        self.assertIn(directory, reasons[1])
        self.assertEqual(prompts.text("test_designer.performance.go").count(
            "and, as of every designed file, a text that names one of the verifier's two directories (%s), a comment or a "
            "string included." % ", ".join(leaf_test_design.VERIFIER_NAMES)), 1)
        self.assertEqual(len(leaf_test_design.VERIFIER_NAMES), 2)

    def test_the_designer_of_a_go_benchmark_file_reads_what_the_toolkit_refuses_and_no_more(self):
        entry = prompts.text("test_designer.performance.go")
        self.assertEqual(self.refused(GO_BENCH), [])
        for words, changed, said in GO_REFUSED:
            with self.subTest(clause=words):
                reasons = self.refused(changed(GO_BENCH))
                self.assertEqual(len(reasons), 1, reasons)
                self.assertTrue(reasons[0].startswith(said), reasons)
                self.assertEqual(entry.count(words), 1)
        # What a name is: the sentence's words, each with a name that breaks it, and the longest name that passes.
        self.assertIn("an identifier of ASCII letters, digits and underscores that begins with no digit, %d characters at most"
                      % go.MAX_NAME, entry)
        named = lambda name: self.refused(GO_BENCH.replace('"core_sum"', '"%s"' % name))
        for name in ("summé", "core sum", "1sum", "a" * (go.MAX_NAME + 1)):
            self.assertEqual(named(name), ["The name %r is no identifier of at most %d characters" % (name, go.MAX_NAME)])
        self.assertEqual((named("a" * go.MAX_NAME), named("_Sum9")), ([], []))
        # A Test function and a scenario beside the workloads are not refused, and the entry no longer says they are.
        beside = (GO_BENCH + "\nfunc TestSum(t *testing.T) { t.Fail() }\n",
                  GO_BENCH.replace("\tnanolize.Bench(", '\tnanolize.Scenario("shown", func() string { return "x" })\n\tnanolize.Bench('))
        self.assertEqual([self.refused(text) for text in beside], [[], []])
        self.assertIn("A Test function or a scenario beside the workloads is not refused, and nothing runs it", entry)
        self.assertNotIn("or with a Test function or a scenario beside its workloads", entry)
        for scope in ("leaves", "declared"):
            told = designers()["go, " + scope]
            # What the sentence leaves to the paragraph on a test file stands in the session's instructions, above it.
            self.assertEqual(told.count(entry), 1)
            for word in ("os/exec", "syscall.Socket", go.ARMED):
                self.assertIn(word, told[:told.index(entry)])


SENTENCE = "// Summing a thousand numbers.\n"
# A bench_ export that is no function the file itself writes at its top level, by the kinds the sentence names:
# (the words of the entry, the file's name, its text).
NODE_NOT_WRITTEN = (
    ("a value a call returns", "bench_sum.timed.ts",
     "import { make } from '../src/core';\n" + SENTENCE + "export const bench_sum = make();\n"),
    ("a name an import brings", "bench_sum.timed.ts", "import { bench_sum } from './helper';\nexport { bench_sum };\n"),
    ("a function written inside module.exports = { ... }", "bench_sum.timed.js",
     "module.exports = {\n" + SENTENCE + "  bench_sum: function () { },\n};\n"),
)
# The forms the paragraphs on a vitest and on a Jest file give, which pass.
NODE_WRITTEN = (
    ("bench_sum.timed.ts", SENTENCE + "export function bench_sum() { }\n"),
    ("bench_sum.timed.ts", SENTENCE + "export const bench_sum = () => { };\n"),
    ("bench_sum.timed.ts", SENTENCE + "function bench_sum() { }\nexport { bench_sum };\n"),
    ("bench_sum.timed.js", SENTENCE + "exports.bench_sum = function () { };\n"),
    ("bench_sum.timed.js", SENTENCE + "function bench_sum() { }\nmodule.exports = { bench_sum };\n"),
)


class AnExportThatIsNoFunctionOfTheFile(unittest.TestCase):
    """The reader of a vitest or Jest benchmark file (es_bench.functions) takes a bench_ export, and a setup_
    export, only where it is a function or an arrow function that the file itself writes at its top level:
    any other is refused as invalid_benchmark_function, in words that only the refusal had."""

    def wrong(self, path, text):
        return [wrong for _, _, wrong in es_bench.functions(text, path)]

    def test_the_designer_reads_that_a_bench_or_setup_export_must_be_a_function_the_file_writes(self):
        rules = prompts.text("test_designer.performance.node.rules")
        self.assertEqual(rules.count("is exported and is no function or arrow function that the file itself writes at its "
                                     "top level"), 1)
        for words, path, text in NODE_NOT_WRITTEN:
            with self.subTest(kind=words):
                self.assertEqual(self.wrong(path, text), ["is no function the file itself defines"])
                self.assertEqual(rules.count(words), 1)
        for path, text in NODE_WRITTEN:
            with self.subTest(text=text):
                self.assertEqual(self.wrong(path, text), [None])
        # The same of a setup_ export, beside a bench_ function that takes data.
        taking = SENTENCE + "export function bench_sum(data) { }\n"
        for setup in ("import { make } from '../src/core';\nexport const setup_sum = make();\n",
                      "import { setup_sum } from './helper';\nexport { setup_sum };\n"):
            self.assertEqual(self.wrong("bench_sum.timed.ts", setup + taking),
                             ["has a setup_ export that is no function the file itself defines"])
        self.assertEqual(self.wrong("bench_sum.timed.ts", "export function setup_sum() { return 1; }\n" + taking), [None])
        self.assertEqual(rules.count("or has one that is exported and is no such function of the file"), 1)
        for session in ("vitest, leaves", "jest, leaves", "vitest, declared", "jest, declared"):
            self.assertIn("is exported and is no function or arrow function that the file itself writes at its top level",
                          designers()[session])


class WhatElseIsRefusedOfANodeBenchmarkFile(unittest.TestCase):
    """Three things the gate of a vitest or Jest benchmark file refuses that no sentence said before a file was
    written: a bench_ function whose name is longer than es_bench.MAX_NAME; a setup_ function that is a generator
    (one with a parameter was stated as a rule and not among what is refused); and an import of another test
    runner's package or a call on an object named vitest (es_benchmarks.taken_from_runner), where the sentence
    named the design's own runner and the objects vi and jest."""

    def wrong(self, text):
        return [wrong for _, _, wrong in es_bench.functions(text, "bench_sum.timed.ts")]

    def test_the_designer_reads_the_three_refusals_that_only_the_gate_knew(self):
        rules = prompts.entries()["test_designer.performance.node.rules"]["text"]
        # A name: the longest that passes, and one character more.
        longest = "bench_" + "a" * (es_bench.MAX_NAME - len("bench_"))
        self.assertEqual(self.wrong(SENTENCE + "export function %s() { }\n" % longest), [None])
        self.assertEqual(self.wrong(SENTENCE + "export function %sa() { }\n" % longest),
                         ["has a name of more than %d characters" % es_bench.MAX_NAME])
        self.assertEqual(rules.count("is declared and not exported, has a name of more than %d characters, " % es_bench.MAX_NAME), 1)
        # A setup_ function: a generator and one with a parameter are refused; an async one is not.
        taking = SENTENCE + "export function bench_sum(data) { }\n"
        self.assertEqual(self.wrong("export function* setup_sum() { yield 1; }\n" + taking),
                         ["has a setup_ function that is a generator"])
        self.assertEqual(self.wrong("export function setup_sum(size) { return size; }\n" + taking),
                         ["has a setup_ function that has parameters"])
        self.assertEqual(self.wrong("export async function setup_sum() { return 1; }\n" + taking), [None])
        self.assertEqual(rules.count("has a setup_<name> without taking data, has one that is a generator or has a "
                                     "parameter, or has one that is exported"), 1)
        # A test runner: the packages and the objects the gate reads, in a file of either runner's design.
        packages, objects = es_benchmarks.RUNNER_PACKAGES, es_benchmarks.RUNNER_OBJECTS
        self.assertEqual(set(objects), {"vi", "jest", "vitest"})
        for runner in ("vitest", "jest"):
            file = es_bench.file_name("table", es_benchmarks._form(runner))
            for package in packages:
                with self.subTest(runner=runner, package=package):
                    text = "import { helper } from '%s';\n" % package + SENTENCE + "export function bench_a() { helper(); }\n"
                    self.assertEqual(es_benchmarks.taken_from_runner(text, file)[0], [package])
            for name in objects:
                with self.subTest(runner=runner, object=name):
                    text = SENTENCE + "export function bench_a() { %s.useFakeTimers(); }\n" % name
                    self.assertEqual([word.partition(".")[0] for word in es_benchmarks.taken_from_runner(text, file)[0]], [name])
        # All of it stands in the one clause that is the gate's own, between its parentheses, and the entry names
        # no runner outside that clause: a session of either runner reads the entry.
        clause = re.search(r"one that defines a test or takes anything else from the test runner \(([^()]*)\)", rules)
        self.assertEqual(clause.group(1).count(
            "no import of it, no call on vi or jest, no import of another runner's package either, which the harness reads "
            "as %s and %s, and no call on an object named vitest: " % (", ".join(packages[:-1]), packages[-1])), 1)
        self.assertNotRegex(rules.replace(clause.group(0), ""), r"(?i)vitest|jest|\bvi\b")
        for session in ("vitest, leaves", "jest, leaves", "vitest, declared", "jest, declared"):
            self.assertEqual(designers()[session].count("no call on an object named vitest"), 1)


# One piece of each kind of code a Python file holds, by the name the test asks for it with.
PYTHON_SOURCE = '''
TABLE = [number * number for number in range(1000)]


def leaf_plain(value):
    return value + 1


def leaf_generator(count):
    for index in range(count):
        yield index


async def leaf_waiting(value):
    def leaf_inside(other):
        return other
    return leaf_inside(value)


async def leaf_async_generator(count):
    for index in range(count):
        yield index


twice = lambda value: 2 * value


class Holder:
    FIELD = sum(range(100))

    def leaf_method(self):
        return 1

    async def leaf_async_method(self):
        return 2
'''


# Three leaves: one with a file of its own and a file it shares, the one it shares it with, and one that owns
# no file alone. GIVEN: what a contract gives two of them in the file they share.
SHARING = {"selection": {"kept": ["core", "other", "bare"]},
           "capabilities": [{"id": "core", "files": ["pkg/core.py", "pkg/shared.py"], "parent": None},
                            {"id": "other", "files": ["pkg/other.py", "pkg/shared.py"], "parent": None},
                            {"id": "bare", "files": ["pkg/shared.py"], "parent": None}]}
GIVEN = {"core": {"pkg/shared.py": ["given"]}, "bare": {"pkg/shared.py": ["lone"]}}
# What is made slower of a Python leaf, in the words the designer of a leaf's files reads before it writes and
# after a refusal; and of a claim's capability, in the three parts both of its texts hold.
SLOWED_OF_A_LEAF = ("each function written with def and not with async def in the Python files that are this leaf's alone, "
                    "a method and a generator too, and, in a job with an external contract, each such function the "
                    "contract gives this leaf in a file it shares")
SLOWED_OF_A_CLAIM = ("the functions written with def, and not with async def, in the Python files that are this "
                     "capability's alone", "methods and generators too",
                     "where the job has an external contract, those the contract gives the capability in a file it shares")


def slowed_by_a_trial(given):
    """({leaf: the files a trial slows of it}, {leaf: {file: the functions it slows there alone}} or None), for
    benchmark files of the leaves core and bare of SHARING: what performance.trial hands the measurement.
    ``given``: what a graph contract gives the leaves in the file they share (leaf_test_validity.contract_functions;
    {} for a job without such a contract)."""
    handed = {}

    def batches(tree, original, third, asked, slowed, *more, **named):
        handed["slowed"], handed["only"] = slowed, third.get("only")
        return {}, {"cpu": {"kind": "local", "node": "here"}}, None, {}
    files = [{"path": "tests/bench_%s.py" % leaf, "capability": leaf, "functions": [{"name": "bench_a", "measures": "Work."}],
              "check": {"name": "performance-%s-1" % leaf, "argv": ["python", "bench.py"], "timeout": 60}}
             for leaf in ("core", "bare")]
    with patch.object(performance, "_batches", batches), patch.object(performance, "_head", lambda tree: "0" * 40), \
            patch.object(leaf_test_validity, "contract_functions", lambda plan, root: given):
        performance.trial("/nowhere", SHARING, files, SETTINGS, {"light_seconds": 60}, 0)
    return handed["slowed"], handed["only"]


class WhatASlowdownOfAPythonLeafSlows(unittest.TestCase):
    """The trial of a Python benchmark file slows its leaf by wrapping the body of each function written with
    def (leaf_test_validity._Slowdown); an async function's body, a lambda and what runs at a module's top
    level or in a class body are left as they are. Designer and reviewer read "every function"."""

    def slowed(self):
        """({function: whether its own body was wrapped}, how many were, the text that was written)."""
        slowdown = leaf_test_validity._Slowdown(1.0)
        module = slowdown.slow(ast.parse(PYTHON_SOURCE))
        wrapped = {}
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("leaf_"):
                own = [statement for statement in node.body if isinstance(statement, ast.Try)]
                wrapped[node.name] = any(isinstance(name, ast.Name) and name.id.startswith("_nanolize_slow")
                                         for statement in own for final in statement.finalbody for name in ast.walk(final))
        return wrapped, slowdown.bodies, leaf_test_validity.written(module)

    def test_designer_and_reviewer_read_which_functions_of_a_python_leaf_are_made_slower(self):
        wrapped, bodies, text = self.slowed()
        made = {name for name in ("leaf_plain", "leaf_generator", "leaf_inside", "leaf_method") if wrapped[name]}
        left = {name for name in ("leaf_waiting", "leaf_async_generator", "leaf_async_method") if not wrapped[name]}
        # Written with def: a function, a generator, a method, and one that an async function defines.
        self.assertEqual((made, bodies), ({"leaf_plain", "leaf_generator", "leaf_inside", "leaf_method"}, 4))
        # Left as they are: the body of an async function (of an async generator and an async method too), a lambda,
        # and what the module and a class body run.
        self.assertEqual(left, {"leaf_waiting", "leaf_async_generator", "leaf_async_method"})
        for line in ("TABLE = [number * number for number in range(1000)]", "twice = lambda value: 2 * value",
                     "    FIELD = sum(range(100))"):
            self.assertIn(line, text.split("\n"))
        told = {"designer, leaves": leaf_test_design._designer_prompt(60, performance=SETTINGS),
                "designer, declared": leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=True),
                "reviewer, leaves": leaf_test_design._reviewer_prompt(performance=True),
                "reviewer, declared": leaf_test_design._reviewer_prompt(performance=True, declared=True)}
        for session, prompt in told.items():
            with self.subTest(session=session):
                self.assertEqual(prompt.count("not with async def"), 1)  # said, and once in what a session reads
                paragraph = next(part for part in prompt.split("\n\n") if "not with async def" in part)
                for words in ("written with def", "generator", "async function", "a lambda", "is imported", "class body runs"):
                    self.assertIn(words, paragraph)

    def test_the_line_of_the_refusal_says_what_was_made_slower_in_the_words_of_the_instructions(self):
        # The instructions said "every function of this leaf is made to take at least twice as long" one sentence
        # before what is made slower, and the line a designer reads when a workload is no criterion said "with
        # every function of this leaf taking twice as long": the sentence that names the failure was the false one.
        wrapped, bodies, _ = self.slowed()
        self.assertEqual(sorted(name for name, own in wrapped.items() if own),
                         ["leaf_generator", "leaf_inside", "leaf_method", "leaf_plain"])  # def: a method and a generator too
        # Which files: those that are the leaf's alone; of a file it shares the functions a contract gives it.
        self.assertEqual(slowed_by_a_trial({}), ({"core": ["pkg/core.py"], "bare": []}, None))
        self.assertEqual(slowed_by_a_trial(GIVEN), ({"core": ["pkg/core.py", "pkg/shared.py"], "bare": []},
                                                    {"core": {"pkg/shared.py": ["given"]}}))
        leaves = leaf_test_design._designer_prompt(60, performance=SETTINGS)
        declared = leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=True)
        # Before a file is written: one statement of what is made to take twice as long.
        self.assertEqual(leaves.count(
            "one that does not get slower by more than the allowed difference when " + SLOWED_OF_A_LEAF + ", is made to "
            "take at least twice as long, by the processor time it uses: such a workload spends its time elsewhere"), 1)
        self.assertEqual(declared.count(
            "gets slower by more than the allowed difference with " + SLOWED_OF_A_CLAIM[0] + " (" + SLOWED_OF_A_CLAIM[1]
            + ") and, " + SLOWED_OF_A_CLAIM[2] + ", made to take at least twice as long, by the processor time they use;"), 1)
        for told in (leaves, declared):
            self.assertNotIn("every function of this", told)
            self.assertEqual(told.count("not with async def"), 1)
        # After the refusal: the same words, and what is left as it is, in the line of the function.
        case = {"function": "bench_x", "reason": "slowdown_not_detected", "slowed_percent": 3.0, "allowed_percent": 20}
        self.assertEqual(
            performance.explained(case, SETTINGS),
            "bench_x: slowdown_not_detected: with the functions of this leaf that are made slower taking twice as long this "
            "workload ran 3% slower; a candidate may be 20% slower. Time a workload that spends its time in this leaf, in "
            "what is made slower of it: " + SLOWED_OF_A_LEAF + "; the body of an async function is not made slower itself, "
            "nor is a lambda, nor what a module runs while it is imported or a class body runs, and what they call of those "
            "functions is.")
        self.assertEqual(
            performance.explained(case, SETTINGS, claimed=True),
            "bench_x: slowdown_not_detected: with the functions of this capability that are made slower taking twice as long "
            "this workload ran 3% slower; a candidate may be 20% slower. So it is measured and decides nothing. It decides "
            "when the work the claim is about, which enters through this capability, is most of what it times and runs in "
            "what is made slower of this capability (" + ", ".join(SLOWED_OF_A_CLAIM[:2]) + ", and, " + SLOWED_OF_A_CLAIM[2]
            + "; an async function's body is not made slower itself, nor is a lambda, nor what runs while a module is "
            "imported or a class body runs, and what they call of those functions is): build inputs in setup_<name> and "
            "time the same path the project's own measurement times.")
        # The first sentence of those lines fills the line of a JavaScript or TypeScript file too, whose slowdown
        # leaves an async function and a generator: no line says "every function" of a leaf of either language.
        for language in (None, "python", "node"):
            for claimed in (False, True):
                line = performance.explained({**case, **({"language": language} if language else {})}, SETTINGS, claimed=claimed)
                self.assertNotIn("with every function of this", line)
                self.assertEqual(line.count("that are made slower taking twice as long this workload ran 3% slower"), 1)
        # The row of the code a file is sent back with quotes the statement, not the sentence that was false.
        row, = [row for row in prompts.reason_codes() if row["code"] == "benchmark_not_a_criterion"
                and row["ecosystems"] == ["python"]]
        self.assertIn("when each function written with def and not with async def", row["words"]["test_designer.performance"])

    def test_the_reviewer_reads_the_extent_the_designer_reads(self):
        # The reviewer read which functions were made slower and not in which files, and its list of what was
        # left read as all that was left: a function of the leaf in a file it shares, which no contract gives
        # it, is not slowed either. The two sides are held to one another, and both to the same calls.
        wrapped, _, _ = self.slowed()
        self.assertEqual((wrapped["leaf_method"], wrapped["leaf_generator"], wrapped["leaf_waiting"]), (True, True, False))
        self.assertEqual(slowed_by_a_trial({}), ({"core": ["pkg/core.py"], "bare": []}, None))
        self.assertEqual(slowed_by_a_trial(GIVEN), ({"core": ["pkg/core.py", "pkg/shared.py"], "bare": []},
                                                    {"core": {"pkg/shared.py": ["given"]}}))
        # Of a file the leaf shares: the functions the contract gives it, and nothing else the file holds.
        slowdown, module = leaf_test_validity._Slowdown(1.0), ast.parse(PYTHON_SOURCE)
        slowdown.slow(module, leaf_test_validity._named_functions(module, ["leaf_plain"]))
        self.assertEqual(slowdown.bodies, 1)
        sides = {"leaves": (leaf_test_design._designer_prompt(60, performance=SETTINGS),
                            leaf_test_design._reviewer_prompt(performance=True)),
                 "declared": (leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=True),
                              leaf_test_design._reviewer_prompt(performance=True, declared=True))}
        # What both sides say in the same words ("this leaf" and "the leaf" read alike), then each side's own words
        # for a method and a generator, for an async function, and what the reviewer alone must be told.
        same = {"leaves": ("each function written with def and not with async def in the Python files that are the leaf's "
                           "alone", "in a job with an external contract, each such function the contract gives the leaf in "
                           "a file it shares", "body of an async function", "a lambda",
                           "what a module runs while it is imported or a class body runs"),
                "declared": ("written with def", "in the Python files that are the capability's alone",
                             "where the job has an external contract, those the contract gives the capability in a file it "
                             "shares", "a lambda", "runs while a module is imported or a class body runs")}
        own = {"leaves": (("a method and a generator too",),
                          ("methods and generators included", "and whatever else a file the leaf shares holds were not")),
               "declared": (("methods and generators too", "An async function's body"),
                            ("methods and generators among them", "the body of an async function",
                             "or whatever else a file the capability shares holds"))}
        for scope, texts in sides.items():
            for side, text, words in zip(("designer", "reviewer"), texts, own[scope]):
                with self.subTest(scope=scope, side=side):
                    self.assertEqual(text.count("not with async def"), 1)
                    paragraph = " ".join(next(part for part in text.split("\n\n") if "not with async def" in part).split())
                    paragraph = paragraph.replace("this leaf", "the leaf").replace("this capability", "the capability")
                    for phrase in (*same[scope], *words):
                        self.assertEqual(paragraph.count(phrase), 1, phrase)
        # The reviewer's sentence stays one of a Python leaf: a review of a compiled or a Node file reads it too.
        for review in (leaf_test_design._reviewer_prompt(performance=True, language="go"),
                       leaf_test_design._reviewer_prompt(performance=True, declared=True, kind="node", benchmarks="node")):
            self.assertEqual(review.count("In a Python leaf what was made slower is")
                             + review.count("Where the capability's source is Python, the functions that were made slower are"), 1)


# How each runner that is not Python's writes the numbers by which a function's calls are fixed, by its file:
# (a pattern for one number's line, the names it gives them).
CALLS = ("MIN_CALLS", "LONG", "LONG_CALLS", "TRIES", "MAX_CALLS")
OTHER_RUNNERS = {
    es_bench.RUNNER: (r"var %s = ([0-9.]+);", CALLS),
    Path(compiled.__file__).parent / "assets/cpp/nanolize_runner.cpp": (r"const (?:int|double) %s = ([0-9.]+);", CALLS),
    Path(compiled.__file__).parent / "assets/rust/runner.rs": (r"const %s: (?:u64|usize|f64) = ([0-9.]+);", CALLS),
    Path(compiled.__file__).parent / "assets/go/runner/nanolize.go":
        (r"(?m)^\t%s\s+= ([0-9.]+)\s", ("minCalls", "long", "longCalls", "tries", "maxCalls")),
}
IN_WORDS = {3: "three", 5: "five", 1000: "a thousand", 0.5: "half a second"}


class HowOftenAWorkloadIsCalled(unittest.TestCase):
    """A runner fixes in a file's first run how often each function is called (benchmark_runner.timed, and
    the same rule in the runner of ES modules and in the three of the compiled languages). The rules of a
    Node file said "five to nine times" and those of a compiled file "five times at least": a call of half a
    second or more is timed three times, and a short one up to a thousand."""

    def test_the_rules_of_a_node_and_of_a_compiled_file_name_the_calls_their_runners_make(self):
        numbers = [getattr(benchmark_runner, name) for name in CALLS]
        for path, (pattern, names) in OTHER_RUNNERS.items():
            with self.subTest(runner=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual([float(re.search(pattern % name, text).group(1)) for name in names], [float(number) for number in numbers])
        least, long, long_calls, tries, most = (IN_WORDS[number] for number in numbers)
        counted = "%s times at least, %s where one call takes %s or more, and %s at most" % (least, long_calls, long, most)
        tried = "then up to %s times to see how long a call takes" % tries
        compiled_rules = prompts.text("test_designer.performance.compiled.rules")
        self.assertEqual(compiled_rules.count(
            "(in the first run each is called once untimed, " + tried + ", and then so often that the timed calls take about "
            + IN_WORDS[performance.BUILT_SAMPLE_SECONDS] + " together: " + counted + "; the build does not count)"), 1)
        warm = float(re.search(r"var WARM_SECONDS = ([0-9.]+);", es_bench.RUNNER.read_text(encoding="utf-8")).group(1))
        node_rules = prompts.text("test_designer.performance.node.rules")
        self.assertEqual(node_rules.count(
            "(in the first run each is called untimed until %g seconds have passed since its first call began, " % warm + tried
            + ", and then timed so often that the timed calls take about %g seconds together: " % performance.SAMPLE_SECONDS
            + counted + "; so long workloads go into files of their own)"), 1)
        for rules in (compiled_rules, node_rules):
            self.assertNotIn("five to nine times", rules)
            self.assertNotIn(", five times at least;", rules)

    def test_the_instructions_of_a_python_designer_name_the_calls_its_own_runner_makes(self):
        # The same numbers are the Python runner's, and its designers still read "(each is called five to nine
        # times ...)": true of a call of some hundredths of a second, and of no shorter one.
        least, long, long_calls, tries, most = (getattr(benchmark_runner, name) for name in CALLS)
        options = {"sample_seconds": benchmark_generators.for_check(measured.CHECK).sample_seconds,
                   "max_call_seconds": performance.MAX_CALL_SECONDS}
        self.assertEqual(options["sample_seconds"], performance.SAMPLE_SECONDS)

        def calls(*seconds):
            """(how often the runner calls a function in a file's first run, how many of the calls are timed), where
            its calls take ``seconds``, the last of them from then on."""
            took = list(seconds)

            def once(function, setup, takes, wait=None):
                passed = took.pop(0) if len(took) > 1 else took[0]
                made.append(passed)
                return passed, passed, 0.0
            made = []
            with patch.object(benchmark_runner, "_once", once):
                record = benchmark_runner.timed(lambda: None, None, None, options)
            return len(made), record["calls"]
        self.assertEqual(calls(long + 0.1), (1 + 1 + long_calls, long_calls))  # a long call: once to see, then three
        self.assertEqual(calls(0.05), (1 + tries + least, least))  # the nine of the old sentence
        self.assertEqual(calls(0.00001), (1 + tries + most, most))  # a short one: a thousand, not nine
        # A first call that was longer than a call may be is made a second time, untimed as well.
        self.assertEqual(calls(performance.MAX_CALL_SECONDS + 1, 0.05), (2 + 1 + least, least))
        said = ("(in the first run each is called once untimed, a second time where that call was longer than a call may be, "
                "then up to %s times to see how long a call takes, and then timed so often that the timed calls take about "
                "%g seconds together: %s times at least, %s where one call takes %s or more, and %s at most; so put long "
                "workloads into files of their own)"
                % (IN_WORDS[tries], performance.SAMPLE_SECONDS, IN_WORDS[least], IN_WORDS[long_calls], IN_WORDS[long], IN_WORDS[most]))
        for declared in (False, True):
            told = leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=declared)
            self.assertEqual(told.count(said), 1)
            self.assertNotIn("five to nine times", told)


class AWorkloadWhoseTimeVaries(unittest.TestCase):
    """Two builds of the original that differ by a quarter widen the allowed difference (performance.statistic)
    and the workload still decides against it; a measurement decides nothing only where the widened
    difference passes MAX_ALLOWED_PERCENT (performance.within). The rules of a compiled file said that a
    workload that varies by a quarter decides nothing."""

    def test_the_rules_of_a_compiled_file_say_what_a_quarter_between_two_builds_does(self):
        quarter = performance.statistic([(1.0, 1.25, 1.6)] * 3, 20, True)
        self.assertEqual((quarter["noise_percent"], quarter["widened"], performance.within(quarter)), (25.0, True, "over"))
        self.assertEqual(quarter["allowed_percent"], 32)  # one and a quarter times 25, rounded up
        self.assertEqual(performance.within(performance.statistic([(1.0, 1.25, 1.3)] * 3, 20, True)), "passed")
        apart = performance.statistic([(1.0, 1.9, 3.0)] * 3, 20, True)
        self.assertGreater(apart["allowed_percent"], performance.MAX_ALLOWED_PERCENT)
        self.assertEqual(performance.within(apart), "too_noisy")
        self.assertEqual(performance._criterion({"status": "measured", "calls": 5, "first": {
            **apart, "seconds": {"original": 1.0}, "clock": "wall"}}, None)["reason"], "too_noisy")
        rules = prompts.text("test_designer.performance.compiled.rules")
        widened = {1.25: "one and a quarter times"}[performance.WIDEN]
        # One sentence states the rule, with its factor; the one after it says what two builds have differed by.
        self.assertEqual(rules.count(
            "How much a workload's time varies is measured by two builds of the original run against each other, and a "
            "workload that varies by more than the allowed difference is held to a difference widened to " + widened
            + " what it varies by, which only a much slower project exceeds; one whose difference would be widened beyond "
            "%d%% decides nothing (too_noisy). Two builds of equal code do not run alike to the last percent: on a call of a "
            "fraction of a millisecond the two have differed by a quarter of its time. So let one call take"
            % performance.MAX_ALLOWED_PERCENT), 1)
        # Before, the widening was said twice in two sentences that followed each other, once without its factor.
        self.assertEqual((rules.count("widened"), rules.count("varies by more than the allowed difference")), (2, 1))
        self.assertNotIn("that difference is widened above it", rules)
        # "by more than the allowed difference": a quarter is not widened where the owner allows a quarter or more.
        calm = performance.statistic([(1.0, 1.25, 1.3)] * 3, 25, True)
        self.assertEqual((calm["noise_percent"], calm["allowed_percent"], bool(calm.get("widened"))), (25.0, 25, False))
        self.assertNotIn("a workload that varies so decides nothing", rules)


class TheParagraphARuleNames(unittest.TestCase):
    """The rules of a compiled and of a Node benchmark file sent their reader to "the last paragraph of these
    instructions" for how a file of its language or runner is written. That paragraph is the last only where
    nothing follows it: a session that starts from refused files, or corrects vetoed ones, reads another
    paragraph after it (leaf_test_design._designer_prompt)."""

    def test_the_paragraph_is_named_by_its_first_words_and_stands_below_the_sentence_that_names_it(self):
        # (In both scopes: the paragraphs for a project's claims hold a pointer of their own.)
        sessions = {(language, declared): ("A benchmark file of this capability", leaf_test_design._designer_prompt(
            60, kind=language, performance=SETTINGS, declared=declared, earlier=True, revision=True))
            for language in ("cpp", "go", "rust") for declared in (False, True)}
        sessions.update({(runner, declared): ("A benchmark file of this design", leaf_test_design._designer_prompt(
            60, kind="node", runner=None if runner == "vitest" else runner, benchmarks="node", performance=SETTINGS,
            declared=declared, earlier=True, revision=True)) for runner in ("vitest", "jest") for declared in (False, True)})
        for session, (first_words, told) in sessions.items():
            with self.subTest(session=session):
                paragraphs = told.split("\n\n")
                named = [index for index, paragraph in enumerate(paragraphs) if paragraph.startswith(first_words)]
                self.assertEqual(len(named), 1)
                # It is not the last paragraph of such a session's instructions, and no sentence calls it that.
                self.assertLess(named[0], len(paragraphs) - 1)
                self.assertNotIn("the last paragraph of these instructions", told)
                pointing = [index for index, paragraph in enumerate(paragraphs)
                            if "the paragraph below that begins " + first_words in paragraph]
                self.assertTrue(pointing)
                self.assertLess(max(pointing), named[0])
                # So with the paragraph on the comment above a workload, which the rules name the same way, and
                # with the one on the limits of a run, which the sentence that keeps the two reasons' names points to.
                self.below(told, "Every workload of a benchmark file")
                self.below(told, "The harness holds every run of a benchmark file to limits")
                if session[0] == "cpp":  # and the one on the margin, which the paragraph of C and C++ names
                    self.below(told, "A build without optimisation is a build of another kind")
        # A designer of Python benchmark files is sent to the paragraph on the limits the same way, in both scopes.
        for declared in (False, True):
            self.below(leaf_test_design._designer_prompt(60, performance=SETTINGS, declared=declared, earlier=True,
                                                         revision=True), "The harness holds every run of a benchmark file to limits")
        # And in a review of such a file: its paragraph on the file sends the reviewer to that one, below it.
        for told in (*(leaf_test_design._reviewer_prompt(performance=True, declared=declared, language=language, earlier=True)
                       for language in ("cpp", "go", "rust") for declared in (False, True)),
                     *(leaf_test_design._reviewer_prompt(performance=True, declared=declared, benchmarks="node", kind="node",
                                                         runner=runner, earlier=True)
                       for runner in ("vitest", "jest") for declared in (False, True))):
            self.below(told, "Every workload of a benchmark file")

    def below(self, told, first_words):
        """The one paragraph of ``told`` that begins with ``first_words`` stands below every sentence that names
        it so, some sentence does, and something follows it."""
        paragraphs = told.split("\n\n")
        named = [index for index, paragraph in enumerate(paragraphs) if paragraph.startswith(first_words)]
        self.assertEqual(len(named), 1, first_words)
        self.assertLess(named[0], len(paragraphs) - 1)
        # (A sentence may begin with the words that name it: "The paragraph below that begins ...".)
        pointing = [index for index, paragraph in enumerate(paragraphs)
                    if "he paragraph below that begins " + first_words in paragraph]
        self.assertTrue(pointing, first_words)
        self.assertLess(max(pointing), named[0])

    def test_the_paragraph_on_how_a_criterion_is_found_is_named_by_its_first_words_too(self):
        # In a job that measures every leaf the first paragraph on benchmark files sent its reader to "the
        # paragraph after this one" for how the harness finds out whether a workload is a criterion. The
        # paragraph after it is the first of the rules, on what a benchmark file is; the criterion is the second.
        sessions = {language: ("A workload decides", leaf_test_design._designer_prompt(60, kind=language, performance=SETTINGS))
                    for language in ("cpp", "go", "rust")}
        sessions.update({runner: ("A function decides", leaf_test_design._designer_prompt(
            60, kind="node", runner=None if runner == "vitest" else runner, benchmarks="node", performance=SETTINGS))
            for runner in ("vitest", "jest")})
        for session, (first_words, told) in sessions.items():
            with self.subTest(session=session):
                paragraphs = told.split("\n\n")
                named = [index for index, paragraph in enumerate(paragraphs) if paragraph.startswith(first_words)]
                self.assertEqual(len(named), 1)
                self.assertTrue(paragraphs[named[0]].startswith(first_words + " (it is a criterion) when "))
                pointing = [index for index, paragraph in enumerate(paragraphs)
                            if "the paragraph below that begins " + first_words + " says how the harness finds" in paragraph]
                self.assertEqual(len(pointing), 1)
                # Not the paragraph after the one that names it: another stands between the two.
                self.assertEqual(named[0] - pointing[0], 2)
                self.assertNotIn("the paragraph after this one", told)


RUST_SOURCE = '''
pub fn plain(x: u32) -> u32 { x + 1 }
pub const fn fixed(x: u32) -> u32 { x + 2 }
macro_rules! getter {
    ($name:ident) => {
        pub fn $name(x: u32) -> u32 { x + 3 }
    };
}
getter!(made);
cfg_if! {
    if #[cfg(unix)] {
        pub fn inside(x: u32) -> u32 { x + 4 }
    }
}
'''


class ARustFunctionInsideAMacro(unittest.TestCase):
    """The toolkit of Rust puts the slowdown's statement into a function written inside a macro too
    (compiled.rust.knocked_text), and leaves such functions only when the crate does not build with it
    there (build then places the statements once more, with ``macros`` false). The reviewer of a compiled
    benchmark file read that a function inside a macro's definition is left out."""

    def test_the_reviewer_reads_when_a_function_inside_a_macro_is_left(self):
        _, counts, left = rust.knocked_text(RUST_SOURCE, "GUARD;")
        self.assertEqual((counts, left), ({"functions": 3, "macros": 2}, {rust.CONST: ["fixed"]}))
        _, counts, left = rust.knocked_text(RUST_SOURCE, "GUARD;", macros=False)
        self.assertEqual((counts, left), ({"functions": 1, "macros": 0}, {rust.CONST: ["fixed"], rust.IN_MACRO: ["$name", "inside"]}))
        # What a review of a Rust file reads of it: the paragraph its designer reads, after the one on a compiled
        # language's file, which says what is left out of a Go file and nothing of a macro or a const fn any more.
        entry, shared = prompts.text("test_reviewer.performance.compiled"), prompts.text("shared.test_performance.rust_macros")
        self.assertEqual(entry.count("a function in assembly and a file that uses cgo left out."), 1)
        for words in ("macro", "const fn"):
            self.assertNotIn(words, entry)
        self.assertEqual(shared.count(
            "and so is a function written inside a macro (in what a macro_rules! rule becomes, or inside an invocation), "
            "unless the crate does not build with the slowdown's statement there: then the functions inside macros are left "
            "as they are."), 1)
        self.assertNotIn("a function inside a macro's definition left out", shared)
        review = leaf_test_design._reviewer_prompt(performance=True, language="rust")
        self.assertEqual((review.count(entry), review.count(shared)), (1, 1))
        self.assertLess(review.index(entry), review.index(shared))

    def test_the_designer_of_a_rust_file_reads_the_same_of_a_function_inside_a_macro(self):
        # The designer read that such a function is never slowed while the reviewer read when it is left: two rules
        # for one file. Both now say what knocked_text does (the calls of the test above).
        shared = prompts.text("shared.test_performance.rust_macros")
        self.assertEqual(shared, (
            "For Rust, generic and #[inline] functions are slowed like any other, and so is a function written inside a macro "
            "(in what a macro_rules! rule becomes, or inside an invocation), unless the crate does not build with the "
            "slowdown's statement there: then the functions inside macros are left as they are. A const fn is never slowed."))
        self.assertNotIn("a function inside the definition of a macro are not", shared)
        # The paragraph on how a Rust file is written holds none of it any more; its session reads the shared one
        # below it, where that paragraph has said what the slowdown's statement is.
        entry = prompts.text("test_designer.performance.rust")
        for words in ("inside a macro", "const fn", "#[inline]"):
            self.assertNotIn(words, entry)
        self.assertIn("with a statement at the start of each function body of those files", entry)
        told = designers()["rust, leaves"]
        self.assertEqual((told.count(entry), told.count(shared)), (1, 1))
        self.assertLess(told.index(entry), told.index(shared))
        _, counts, left = rust.knocked_text(RUST_SOURCE, "GUARD;")
        self.assertEqual((counts["macros"], left), (2, {rust.CONST: ["fixed"]}))  # inside a macro: slowed; a const fn: never

    def test_the_designer_and_the_reviewer_state_one_condition_for_a_function_inside_a_macro(self):
        # One rule, which stood in two entries, each in words of its own: here what each side's session reads of it
        # is held to the other's and to the same two calls of the toolkit, as it places the statement first and as
        # its build places it once more after a build that failed with statements inside macros.
        _, first, left = rust.knocked_text(RUST_SOURCE, "GUARD;")
        _, again, left_again = rust.knocked_text(RUST_SOURCE, "GUARD;", macros=False)
        self.assertEqual((first["macros"], rust.IN_MACRO in left, again["macros"], left_again[rust.IN_MACRO]),
                         (2, False, 0, ["$name", "inside"]))
        self.assertEqual((left[rust.CONST], left_again[rust.CONST]), (["fixed"], ["fixed"]))  # a const fn: in neither
        shared = prompts.text("shared.test_performance.rust_macros")
        # (that such a function is slowed, when it is left, a const fn), in the paragraph's words
        for words in ("and so is a function written inside a macro", "unless the crate does not build with the slowdown's "
                      "statement there", "A const fn is never slowed."):
            self.assertEqual(shared.count(words), 1, words)
        # The condition is said once in it.
        self.assertEqual(len(re.findall(r"the crate (?:does|did) not build with the (?:slowdown's )?statement there", shared)), 1)
        sides = {"designer": designers()["rust, leaves"],
                 "reviewer": leaf_test_design._reviewer_prompt(performance=True, language="rust")}
        for side, text in sides.items():
            # The paragraph, whole and once, in what each side reads: the condition is one on both sides, and neither
            # reads anywhere that such a function is never slowed.
            self.assertEqual(text.count(shared), 1, side)
            self.assertEqual(text.count("then the functions inside macros are left as they are"), 1, side)
            self.assertNotRegex(text, r"inside (?:the definition of a macro are not|a macro's definition left out)")
        # A session of another compiled language reads none of it.
        for language in ("cpp", "go"):
            self.assertNotIn(shared, designers()[language + ", leaves"])
            self.assertNotIn(shared, leaf_test_design._reviewer_prompt(performance=True, language=language))


class WhatAClaimsEarlierSaysInEveryLanguage(unittest.TestCase):
    """The code of a claim's earlier is kept by the design step for a claim of any language's file: a trial's
    reason for a function that was not timed on the original or is no criterion in a refused file, and the
    room's code (leaf_test_design.design_tests; the designs of WhatAClaimsEarlierSays below show both). The
    designers of a compiled and of a Node claim still read "with the code of its last refusal in its earlier",
    whatever refused the file; and a compiled file is the one most often refused before it is tried."""

    def test_the_designer_of_a_claim_of_any_language_reads_whose_code_earlier_is(self):
        told = {session: " ".join(text.split()) for session, text in designers().items() if session.endswith(", declared")}
        self.assertEqual(sorted(told), ["cpp, declared", "go, declared", "jest, declared", "python, declared",
                                        "rust, declared", "vitest, declared"])
        code = "the one code with which a trial"
        tail = "last refused a benchmark of the claim; a file that was refused for anything else before "
        said = {
            "python": "In a later round a claim's earlier is " + code + ", or the job's room for timed functions, " + tail
                      + "it ran leaves no such code, and feedback holds the sentences about every refused file.",
            "compiled": "A claim that is neither measured nor declined comes again while a round is left: its earlier, where "
                        "it has one, is " + code + ", which begins with the file's build against the original, or the job's "
                        "room for timed workloads, " + tail + "its trial leaves no such code, and feedback holds the "
                        "sentences about every refused file.",
            "node": "A claim that is neither measured nor declined is asked for again while a round is left: its earlier, "
                    "where it has one, is " + code + ", or the job's room for timed functions, " + tail + "it ran leaves "
                    "no such code, and feedback has the sentences about every refused file."}
        kinds = {"python": "python", "cpp": "compiled", "go": "compiled", "rust": "compiled", "vitest": "node", "jest": "node"}
        for session, text in told.items():
            with self.subTest(session=session):
                self.assertEqual(text.count(said[kinds[session.split(",")[0]]]), 1)
                self.assertEqual(text.count(code), 1)  # one sentence on it in what a session reads
                self.assertNotIn("the code of its last refusal", text)
        # What a trial says of a compiled file that did not build against the original is such a code: the build
        # is the trial's first step, its reason is every function's, and none of them was timed.
        case = performance._criterion(None, "build_failed_on_original")
        self.assertEqual((case, performance.timed_on_original(case)),
                         ({"criterion": False, "reason": "build_failed_on_original"}, False))


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class WhatAClaimsEarlierSays(unittest.TestCase):
    """In a job that measures the project's claims a later session is given, with each open claim, the code of
    why its last benchmark was refused (the payload's performance.claims[].earlier). The design sets that
    code where a trial refuses a benchmark of the claim and where the job's room for timed functions does
    (leaf_test_design.design_tests), and nowhere else: a file that is refused before it runs leaves none.
    The designer read that earlier says why the claim's last benchmark was refused, whatever refused it."""
    runner, setUp = rounds.ClaimRoundsTests.runner, rounds.ClaimRoundsTests.setUp
    design, sessions = rounds.ClaimRoundsTests.design, rounds.ClaimRoundsTests.sessions

    def test_the_designer_reads_that_earlier_is_the_code_of_a_trial_or_of_the_room(self):
        # One claim, three answers: a file whose function names a claim the session was not given (refused before
        # it runs), a file whose function fails on the original (refused by its trial), and the first once more.
        self.design({"extra": {"1": [[1, "ok", "claim-9"]], "2": [[1, "fail", 0]], "3": [[1, "ok", "claim-9"]]}},
                    [claim(1, "extra")], rounds=4)
        asked = {item["round"]: item for item in self.sessions()}
        # After the refusal before a run: no code, and the refusal's sentences in feedback.
        self.assertEqual((asked[2]["earlier"], asked[2]["feedback"]), ({}, ["benchmark_without_claim"]))
        # After the trial's: its code. And it stays the claim's code after a later file was refused before it ran.
        self.assertEqual(asked[3]["earlier"], {"claim-1": "fails_on_original"})
        self.assertIn("no_performance_criterion", asked[3]["feedback"])
        self.assertEqual(asked[4]["earlier"], {"claim-1": "fails_on_original"})
        self.assertIn("benchmark_without_claim", asked[4]["feedback"])
        # The room: two claims and room for two functions, one kept for each; a file of two is refused for it.
        self.design({"extra": {"1": [[1, "ok", 0]]}, "core": {"1": [[2, "ok", 0]], "2": [[2, "ok", 0]]}},
                    [claim(1, "extra"), claim(2, "core")], rounds=2, max_benchmarks=2)
        again, = [item for item in self.sessions() if item["round"] == 2]
        self.assertEqual((again["earlier"], again["feedback"]), ({"claim-2": "beyond_max_benchmarks"}, ["beyond_max_benchmarks"]))
        told = " ".join(prompts.text("test_designer.performance.declared").split())
        self.assertEqual(told.count(
            "In a later round a claim's earlier is the one code with which a trial, or the job's room for timed functions, "
            "last refused a benchmark of the claim; a file that was refused for anything else before it ran leaves no such "
            "code, and feedback holds the sentences about every refused file."), 1)
        self.assertNotIn("a claim's earlier says in one code why its last benchmark was refused", told)
