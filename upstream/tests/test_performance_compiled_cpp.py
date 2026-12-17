# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance for a leaf of C source, built for real: a toy C library without CMake (the
``sources`` build shell) through the measurement kernel, a design round and a whole job; the same library as a
CMake project through a trial; and a job that measures what the project declares, up to its contract.

The kernel (performance.trial, build_contract, compare) with nothing replaced: a workload that runs the
leaf's own source file gets slower with that file built without optimisation and is a criterion, one that
runs another leaf's file is none, a benchmark file that does not compile is told with the compiler's place
in it, a leaf of a header alone has nothing to slow; an equal candidate passes, one that does the work three
times is slower by two measurements, one that does not build fails its criterion with the word for that.
The design: a scripted designer builds and runs its draft with the command in its workspace, and the file
it leaves there is tried by the real kernel and handed back for the contract. The job: a Submit without any
command for a pytest file, the design step that writes the benchmark file and the contract, and a
comparison of a candidate. Under scope "declared": a claim on the C leaf is measured by the workload that
names it and is a criterion, and a claim on a leaf whose language the manifest names no build shell for
says so. Under the CMake shell: the leaf's source file is slowed by the verifier's compiler launcher inside
the project's own build, and the workload that runs it is a criterion.

What the clock decides is held with wide margins (a tolerance of 50%; the slowed leaf and the slower
candidate are several times slower), never as a number. With real builds also: a candidate whose build fails
tells its author its own file and line, or that a name is defined nowhere; a leaf that links only as the project
builds it (a C99 inline function) cannot be slowed, and says so; a build file that starts more processes than a
step may is ended, and the file's reason is the limit; and a candidate that commits an object of the original's
source and links it in the place of its own slower source is not measured by it, while an object the original
itself ships stays. Every class skips itself where no C and C++
compiler is on PATH (the CMake one also without cmake and a build tool). tests/test_performance_compiled.py
holds everything that needs none; the fixtures of a project and of its job (Project, Job) also serve
tests/test_performance_compiled_go.py."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_compiled as toy
import test_performance_measure as measure
from test_leaf_test_validity import POLICY
from test_performance_declared import claim

from nanolize import compiled, effort_runner, execution, job_tools, leaf_test_design, performance, performance_commands
from nanolize import performance_evidence
from nanolize import verification as core
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze, invoke, ledger, read_state
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

COMPILERS = compiled.toolkit("cpp").available()["ok"]
# The toy library as a CMake project, optimised as a release is: what the build shell for it names.
LISTS = ("cmake_minimum_required(VERSION 3.14)\nproject(toy C)\nadd_library(toy lib/core.c lib/other.c)\n"
         "target_include_directories(toy PUBLIC lib)\n")
CMAKE_SHELL = {"kind": "cmake", "targets": ["toy"], "configure": ["-DCMAKE_BUILD_TYPE=Release"]}
# How a build file links an object that lies in the tree in the place of a source file.
EXTERNAL = ("${CMAKE_CURRENT_SOURCE_DIR}/%(object)s)\nset_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/%(object)s "
            "PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE")
# The project as it ships lib/other.c built: its build file links the object its commit holds.
SHIPPING = LISTS.replace("lib/other.c)", EXTERNAL % {"object": "lib/other.o"} + ")")
# A build file that starts sixty processes while the project is configured.
SPAWNING = LISTS.replace("add_library(", 'execute_process(COMMAND sh -c "for i in $(seq 60); do sleep 4 & done; sleep 3; echo started")\n'
                         "add_library(")
# The leaf's source as a C99 file whose inline function has no external definition: with optimisation the
# compiler puts it into its caller; without, the caller calls a function that no file defines.
INLINE = ('#include "core.h"\n\ninline unsigned long helper(unsigned long value) { return value * 6364136223846793005UL + 1; }\n\n'
          "unsigned long core_sum(unsigned long count) {\n    unsigned long value = 1, total = 0;\n"
          "    for (unsigned long index = 0; index < count; index++) {\n        value = helper(value);\n"
          "        total ^= value >> 33;\n    }\n    return total;\n}\n")
CMAKE = compiled.toolkit("cpp").available(CMAKE_SHELL)["ok"]
QUICK = {"tolerance_percent": 50, "repetitions": 3, "max_repairs": 2}
BROKEN_PATH = toy.FOLDER + "bench_broken.cpp"
# A benchmark file whose one workload sleeps ten milliseconds, and ends its process where its run may use another
# number of processors than a run of a built file may here: the one its measurement holds, where this process's
# processors were allotted to it (a job on a node); every processor this process may use, on a machine that
# every process shares, where no run is confined.
CONFINED_PATH = toy.FOLDER + "bench_confined.cpp"
ALLOTTED = performance._allotted()
MAY_USE = performance.BUILT_CPUS if ALLOTTED else len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
CONFINED = ("#include <sched.h>\n#include <unistd.h>\n#include <cstdlib>\n" + toy.HEAD
            + "// Sleeps ten milliseconds, on the processors a run of a benchmark file may use.\n"
            "NANOLIZE_BENCH(confined_nap) {\n    cpu_set_t held;\n    CPU_ZERO(&held);\n"
            "    if (sched_getaffinity(0, sizeof(held), &held) != 0 || CPU_COUNT(&held) != %d) std::abort();\n"
            "    usleep(10000);\n    sink = core_sum(1);\n}\n" % MAY_USE)
# A benchmark file that does not compile: its fourth line calls a function the project does not declare.
BROKEN = ('#include "nanolize.h"\nstatic volatile unsigned long sink;\n// Sums a million terms of nothing.\n'
          "NANOLIZE_BENCH(nothing) { sink = core_total_of_nothing(1000000); }\n")
CORE = toy.PROJECT["lib/core.c"]


def functions(*names):
    return [{"name": name, "measures": "Sums a million terms."} for name in names]


@unittest.skipUnless(COMPILERS, "no C and C++ compiler on PATH")
class TrialAndComparisonTests(toy.Tree):
    """The freeze side and the evidence side on a real repository, where the checks run here: one trial of
    four files, the contract of the one that was tried, and a comparison of each candidate."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        measure.write(cls.root, {BROKEN_PATH: BROKEN, CONFINED_PATH: CONFINED})
        measure.git(cls.root, "add", "-A")
        measure.git(cls.root, "commit", "-q", "-m", "a benchmark file that does not compile")
        cls.head = measure.git(cls.root, "rev-parse", "HEAD")
        cls.check = toy.check({"timeout": 120})
        cls.files = [{"path": toy.PATH, "capability": "core", "check": cls.check, "functions": [dict(item) for item in toy.SENTENCES]},
                     {"path": BROKEN_PATH, "capability": "core", "check": toy.check({"timeout": 120}, "performance-core-2", BROKEN_PATH),
                      "functions": functions("bench_nothing")},
                     {"path": toy.TABLE_PATH, "capability": "table",
                      "check": toy.check({"timeout": 120}, "performance-table-1", toy.TABLE_PATH),
                      "functions": functions("bench_core_sum")},
                     {"path": CONFINED_PATH, "capability": "core", "check": toy.check({"timeout": 120}, "performance-core-3", CONFINED_PATH),
                      "functions": functions("bench_confined_nap")}]
        for _ in range(2):
            with toy.Watched("cpp") as cls.watched:
                cls.trial = performance.trial(cls.root, toy.PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 900)
            cls.tried = {item["path"]: item for item in cls.trial["files"]}
            # A machine that holds processes up so much that two runs of the original differ beyond what a
            # measurement allows for decides nothing, and the kernel says so: the files are tried once more.
            if not any(case.get("reason") == "too_noisy" for case in cls.tried[toy.PATH]["cases"]):
                break
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"],
                                                  [{**cls.tried[toy.PATH], "kind": "time"}], {"other": "designer_declined"},
                                                  cls.trial["seconds"])
        cls.config = {"performance": dict(QUICK)}

    def compare(self, commit):
        """The comparison of ``commit`` with the original; once more where the machine was too noisy to decide."""
        for _ in range(2):
            record = performance.compare(self.config, toy.PLAN, self.contract, original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": commit}, deadline=time.time() + 900)
            if record["status"] != "inconclusive":
                break
        return record

    def test_a_workload_in_the_leaf_is_a_criterion_and_one_outside_it_is_not(self):
        measured = self.tried[toy.PATH]
        inside, outside = measured["cases"]
        self.assertEqual((measured["reason"], self.trial["place"]["kind"], measured["check"]), (None, "local", self.check))
        # With lib/core.c built without optimisation the workload that runs it takes several times as long, and
        # the one that runs lib/other.c takes what it took: only the first would notice a slower leaf.
        self.assertEqual((inside["function"], inside["criterion"], inside["language"]), ("bench_core_sum", True, "cpp"), inside)
        self.assertGreater(inside["slowed_percent"], 100, inside)
        self.assertEqual((outside["function"], outside["criterion"], outside["reason"], outside["language"]),
                         ("bench_other_sum", False, "slowdown_not_detected", "cpp"), outside)
        # (The allowed difference is the owner's 50%, or wider where two runs of the original differed by more.)
        self.assertLessEqual(outside["slowed_percent"], outside["allowed_percent"], outside)
        self.assertGreaterEqual(min(inside["allowed_percent"], outside["allowed_percent"]), 50)
        self.assertGreaterEqual(min(inside["calls"], outside["calls"]), 1)
        self.assertGreater(measured["run_seconds"], 0)
        # One line for the designer about the one that is no criterion, in the words of a leaf that is built.
        self.assertRegex(performance.explained(outside, QUICK),
                         r"^bench_other_sum: slowdown_not_detected: with this leaf's own source files built without "
                         r"optimisation this workload ran -?[0-9.]+% slower than the better of two builds of the original; a "
                         r"candidate may be [0-9.]+% slower\. Two builds of one source differ of themselves, so a workload counts "
                         r"as one that measures this leaf only from [0-9.]+% on\. ")
        # The margin of a slowed build: twice the allowed difference and what the two builds of the original differed by.
        self.assertGreaterEqual(outside["needed_percent"], 2 * outside["allowed_percent"])
        self.assertGreater(inside["slowed_percent"], inside["needed_percent"], inside)
        # The trees that were built and measured are gone, and the checkout holds nothing that was built.
        self.assertEqual(measure.git(self.root, "status", "--porcelain", "--ignored"), "")

    def test_a_run_is_confined_to_a_processor_of_its_own_where_processors_are_allotted_and_samples_half_a_second(self):
        measured = self.tried[CONFINED_PATH]
        case, = measured["cases"]
        # The workload ends its process where its run may use another number of processors than a run may here
        # (one where they are allotted to this process, all of this process's where they are not): it ran to its
        # end on the original at the first run and in every arm of the trial. (It sleeps, so the slowed leaf
        # does not slow it: measured, and no criterion.)
        self.assertEqual((measured["reason"], case["function"], case["criterion"]), (None, "bench_confined_nap", False), measured)
        self.assertIn(case["reason"], ("slowdown_not_detected", "too_noisy"), case)
        held = {tuple(cpus) if cpus is not None else None for cpus in self.watched.confined}
        if ALLOTTED:
            # Every run of every file of the batch was handed the same processor.
            self.assertEqual((len(held), {len(cpus) for cpus in held}), (1, {performance.BUILT_CPUS}), held)
        else:
            # A machine that every process shares: no run was confined.
            self.assertEqual(held, {None})
        # Ten milliseconds asleep: a sample of half a second is about fifty calls of it (no more: a call takes
        # no less), where the sample of a file the one command starts would be twenty.
        self.assertEqual((performance.BUILT_SAMPLE_SECONDS, performance.SAMPLE_SECONDS), (0.5, 0.2))
        self.assertGreater(case["calls"], 25, case)
        self.assertLessEqual(case["calls"], 50, case)
        first = self.watched.runs[0][1]
        self.assertEqual((first["calls"], first["sample_seconds"]), (None, 0.5))

    def test_a_file_that_does_not_build_against_the_original_is_told_with_the_compilers_place_in_it(self):
        measured = self.tried[BROKEN_PATH]
        case, = measured["cases"]
        self.assertEqual((measured["reason"], case["criterion"], case["reason"], case["language"], case["build"]["status"]),
                         ("build_failed_on_original", False, "build_failed_on_original", "cpp", "failed"))
        # The place is the designed file's, from the tree, with the line of the call and the compiler's word for it.
        place = next(place for place in case["build"]["places"] if place["file"] == BROKEN_PATH)
        self.assertEqual(place["line"], 4)
        self.assertIn("core_total_of_nothing", place["word"])
        self.assertLessEqual(len(case["build"]["places"]), performance.MAX_PLACES)
        said = performance.explained(case, QUICK)
        self.assertTrue(said.startswith("bench_nothing: build_failed_on_original: the file did not build against the original: "), said)
        self.assertIn(BROKEN_PATH + ":4: ", said)
        self.assertNotIn(str(self.base), said)  # no path of this machine
        # The file beside it, of the same leaf and in the same exports, was tried all the same.
        self.assertIsNone(self.tried[toy.PATH]["reason"])

    def test_a_leaf_that_owns_headers_alone_has_nothing_to_slow_and_its_file_is_not_built(self):
        measured = self.tried[toy.TABLE_PATH]
        self.assertEqual((measured["reason"], measured["run_seconds"],
                          [(case["criterion"], case["reason"], case["language"]) for case in measured["cases"]]),
                         ("no_own_compile_unit", None, [(False, "no_own_compile_unit", "cpp")]))
        self.assertEqual(compiled.toolkit("cpp").units(self.root, toy.SHELL, ["lib/table.h"])["slow"], [])

    def test_the_contract_says_the_language_and_numbers_the_cases(self):
        contract = self.contract
        item, = contract["files"]
        self.assertEqual((item["path"], item["language"], item["kind"], item["capability"], item["check"]),
                         (toy.PATH, "cpp", "time", "core", self.check))
        self.assertEqual([(case["id"], case["function"], case["criterion"], case.get("reason")) for case in item["cases"]],
                         [("perf-1", "bench_core_sum", True, None), ("perf-2", "bench_other_sum", False, "slowdown_not_detected")])
        self.assertEqual((contract["summary"]["criteria"], contract["summary"]["benchmarks"], contract["original_git_head"]),
                         (1, 2, self.head))
        self.assertEqual(contract["leaves"], {"core": {"criteria": 1}, "other": {"criteria": 0, "reason": "designer_declined"}})
        self.assertIs(performance._checked(contract), contract)

    def test_the_original_against_a_candidate_of_equal_code_passes(self):
        record = self.compare(self.commit("equal", {"lib/core.c": CORE + "/* the same code, written again */\n"}))
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], record["place"]["kind"]), ("passed", "local"), by_id)
        self.assertEqual((by_id["perf-1"]["status"], by_id["perf-1"]["language"], by_id["perf-1"]["file"]),
                         ("passed", "cpp", toy.PATH), by_id)
        self.assertLessEqual(by_id["perf-1"]["slower_percent"], by_id["perf-1"]["allowed_percent"])
        self.assertEqual(sorted(by_id["perf-1"]["samples"]), sorted(performance.ARMS))
        # The workload that is no criterion is measured and reported all the same.
        self.assertEqual((by_id["perf-2"]["status"], by_id["perf-2"]["reason"], by_id["perf-2"]["language"]),
                         ("measured", "slowdown_not_detected", "cpp"))
        self.assertEqual(record["summary"]["passed"], 1)
        self.assertEqual(measure.git(self.root, "status", "--porcelain", "--ignored"), "")

    def test_a_candidate_that_does_the_work_three_times_is_slower_by_two_measurements(self):
        commit = self.commit("slower", {
            "lib/core.c": CORE.replace("index < count;", "index < 3 * count;"),
            # A file a candidate cannot write in a job; here it would make the benchmark pass.
            toy.PATH: toy.HEAD + ("// Nothing.\nNANOLIZE_BENCH(core_sum) { sink = 1; }\n\n"
                                  "// Nothing.\nNANOLIZE_BENCH(other_sum) { sink = 1; }\n")})
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["confirmed"], by_id["perf-1"]["language"]),
                         ("failed", "slower", True, "cpp"), by_id)
        self.assertGreater(by_id["perf-1"]["slower_percent"], 100, by_id["perf-1"])
        self.assertEqual((by_id["perf-2"]["status"], record["summary"]["slower"], record["candidate_git_head"]), ("measured", 1, commit))

    def test_a_candidate_that_does_not_build_fails_its_criterion_with_the_word_for_it(self):
        commit = self.commit("unbuilt", {"lib/core.c": CORE.replace("return total;", "return total_of_nothing;")})
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        # No benchmark that could not be decided, and no compiler's sentence: an error of the candidate's.
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["error_type"], by_id["perf-1"]["language"]),
                         ("failed", "error", "build_failed", "cpp"), by_id)
        self.assertEqual((by_id["perf-2"]["status"], record["summary"]["error"]), ("not_measured", 1))
        self.assertNotIn("total_of_nothing", json.dumps(record))
        # What its author is told: the place in its own file, the line of the statement that does not compile.
        line = 1 + CORE[:CORE.index("return total;")].count("\n")
        self.assertEqual(by_id["perf-1"]["build_told"], {"places": [{"where": "lib/core.c:%d" % line, "type": "error"}], "benchmark_places": 0})
        finding, = performance_evidence._findings(toy.PLAN, [by_id["perf-1"]])["findings"]
        self.assertEqual((finding["result"], finding["error_type"], finding["build"]),
                         ("error", "build_failed", {"places": [{"where": "lib/core.c:%d" % line, "type": "error"}], "benchmark_places": 0}))

    def test_a_candidate_that_dropped_what_only_the_benchmark_calls_is_told_that_a_name_is_defined_nowhere(self):
        # The candidate's source defines the function under another name; the project's header still declares it.
        commit = self.commit("dropped", {"lib/core.c": CORE.replace("core_sum(unsigned long count)", "core_total(unsigned long count)")})
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], by_id["perf-1"]["status"], by_id["perf-1"]["error_type"]), ("failed", "error", "build_failed"), by_id)
        # The linker names no line of the candidate's: its author is told how many names are defined nowhere, and
        # no name, no word of the linker and nothing of the benchmark's file.
        told = by_id["perf-1"]["build_told"]
        self.assertEqual((told["places"], told["undefined_references"] >= 1), ([], True), told)
        finding, = performance_evidence._findings(toy.PLAN, [by_id["perf-1"]])["findings"]
        self.assertEqual((finding["build"]["places"], finding["build"]["undefined_references"]), ([], told["undefined_references"]))
        self.assertNotIn("core_sum", json.dumps(finding["build"]))
        self.assertNotIn("bench_core", json.dumps(finding))


@unittest.skipUnless(CMAKE, "no C and C++ compiler, cmake and build tool on PATH")
class CMakeTests(toy.Tree):
    """The toy library as a CMake project that ships one of its two source files built (its commit holds the
    object, and its own build file links it): one trial of a benchmark file of the leaf, its contract, and what
    a candidate's commit may bring of compiled files."""
    FILES = {**toy.PROJECT, "CMakeLists.txt": LISTS}
    BENCHES = {toy.PATH: toy.BENCH}

    @classmethod
    def built(cls, source):
        """The object a C compiler makes of the tree's ``source`` as the project is built: its bytes."""
        subprocess.run(["cc", "-O2", "-c", source, "-o", "made.o", "-Ilib"], cwd=cls.root, check=True, capture_output=True)
        try:
            return (cls.root / "made.o").read_bytes()
        finally:
            (cls.root / "made.o").unlink()

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.core_object = cls.built("lib/core.c")
        # The original: the second commit, which ships lib/other.c built.
        (cls.root / "lib" / "other.o").write_bytes(cls.built("lib/other.c"))
        measure.write(cls.root, {"CMakeLists.txt": SHIPPING})
        measure.git(cls.root, "add", "-A", "-f")
        measure.git(cls.root, "commit", "-q", "-m", "the project ships an object")
        cls.head = measure.git(cls.root, "rev-parse", "HEAD")
        cls.check = performance.benchmark_check({"timeout": 120}, None, "performance-core-1", "core", toy.PATH,
                                                compiled={"language": "cpp", "shell": CMAKE_SHELL})
        cls.files = [{"path": toy.PATH, "capability": "core", "check": cls.check, "functions": [dict(item) for item in toy.SENTENCES]}]
        for _ in range(2):
            with toy.Watched("cpp") as cls.watched:
                cls.trial = performance.trial(cls.root, toy.PLAN, cls.files, QUICK, {"light_seconds": 60}, time.time() + 1500)
            cls.tried, = cls.trial["files"]
            if not any(case.get("reason") == "too_noisy" for case in cls.tried["cases"]):  # (too noisy to decide: once more)
                break
        cls.contract = performance.build_contract(cls.root, QUICK, cls.head, cls.trial["place"], [{**cls.tried, "kind": "time"}],
                                                  {}, cls.trial["seconds"])

    def compare(self, commit):
        """The comparison of ``commit`` with the original; once more where the machine was too noisy to decide."""
        for _ in range(2):
            record = performance.compare({"performance": dict(QUICK)}, toy.PLAN, self.contract,
                                         original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": commit}, deadline=time.time() + 1500)
            if record["status"] != "inconclusive":
                break
        return record

    def test_a_workload_in_the_leaf_is_a_criterion_where_cmake_builds_the_project(self):
        self.assertEqual(compiled.parse_command(self.check["argv"])["shell"]["kind"], "cmake")
        # Under this shell every source file of the leaf is a unit, wherever the project's build files name it.
        self.assertEqual(performance._units(self.root, toy.PLAN, self.files)["core"], {"language": "cpp", "slow": ["lib/core.c"]})
        inside, outside = self.tried["cases"]
        self.assertEqual((self.tried["reason"], self.trial["place"]["kind"]), (None, "local"), self.tried)
        # The project's build compiles lib/core.c optimised; in the slowed arm the verifier's launcher, in front of
        # the compiler of every target, compiles that one file without optimisation, and the workload that runs it
        # takes several times as long: far more than a build of another kind differs by of itself.
        self.assertEqual((inside["function"], inside["criterion"], inside["language"]), ("bench_core_sum", True, "cpp"), inside)
        self.assertGreater(inside["slowed_percent"], 100, inside)
        self.assertGreaterEqual(inside["needed_percent"], performance.SLOWED_BUILD_PERCENT)
        self.assertIn(inside["held_against"], ("original", "original_again"))
        # The one that runs the object the project ships (no source of this leaf, and never compiled again)
        # takes what it took.
        self.assertEqual((outside["function"], outside["criterion"], outside["reason"]),
                         ("bench_other_sum", False, "slowdown_not_detected"), outside)
        self.assertLess(outside["slowed_percent"], outside["needed_percent"], outside)
        # C and C++ are slowed by how the compiler is asked to build: the original's arms are not marked, and no
        # run is asked what a slowdown counted.
        nothing = {"slow": [], "knock": []}
        self.assertEqual((self.watched.marks[-1], self.watched.counting),
                         ({"original": nothing, "original_again": nothing, "candidate": {"slow": ["lib/core.c"], "knock": []}}, []))
        self.assertEqual(measure.git(self.root, "status", "--porcelain", "--ignored"), "")

    def test_a_candidate_that_keeps_the_object_the_original_ships_is_built_with_it_and_passes(self):
        record = self.compare(self.commit("equal", {"lib/core.c": CORE + "/* the same code, written again */\n"}))
        by_id = {item["id"]: item for item in record["benchmarks"]}
        # The object is the project's own: the candidate's commit holds the same bytes at the same path, its
        # build links it as the original's does, and nothing went out of its export.
        self.assertEqual((record["status"], by_id["perf-1"]["status"], "products_removed" in record), ("passed", "passed", False), by_id)
        # The record of a file whose arms are builds: the build of the original the candidate was held against,
        # by how much the two differed, and the tolerance that held.
        self.assertIn(by_id["perf-1"]["held_against"], ("original", "original_again"))
        self.assertEqual((by_id["perf-1"]["tolerance_percent"], by_id["perf-1"]["builds_percent"] >= 0), (50, True))

    def test_a_candidate_that_commits_an_object_of_the_originals_source_is_not_measured_by_it(self):
        # The candidate's source of the leaf does the work three times. Its commit also holds an object compiled
        # from the ORIGINAL's source, and its own build file links that object in the place of the source.
        linking = SHIPPING.replace("add_library(toy lib/core.c ", "add_library(toy ${CMAKE_CURRENT_SOURCE_DIR}/lib/core_fast.o ").replace(
            "PROPERTIES EXTERNAL_OBJECT", "${CMAKE_CURRENT_SOURCE_DIR}/lib/core_fast.o PROPERTIES EXTERNAL_OBJECT")
        linking += "set_target_properties(toy PROPERTIES LINKER_LANGUAGE C)\n"  # (a library of objects alone names its linker)
        commit = self.commit("links-the-originals-object", {"lib/core.c": CORE.replace("index < count;", "index < 3 * count;"),
                                                           "CMakeLists.txt": linking}, blobs={"lib/core_fast.o": self.core_object})
        # Left in its tree, the object is what the benchmark runs: the candidate reads as fast as the original.
        with patch.object(performance_commands, "_swept", return_value={}):
            believed = self.compare(commit)
        self.assertEqual((believed["status"], believed["benchmarks"][0]["status"]), ("passed", "passed"), believed["benchmarks"][0])
        # The export of a candidate brings no compiled file the original's commit does not hold: the object went
        # before anything was built, the one the project ships stayed, and the candidate does not pass. (Its
        # build file names an object that is not there, so it does not build; with a build file that compiled
        # the source it would be slower.)
        record = self.compare(commit)
        by_id = {item["id"]: item for item in record["benchmarks"]}
        self.assertEqual((record["status"], record["products_removed"]), ("failed", {"elf": 1}), by_id)
        self.assertIn(by_id["perf-1"]["status"], ("error", "slower"))
        if by_id["perf-1"]["status"] == "error":
            self.assertEqual(by_id["perf-1"]["error_type"], "build_failed")


@unittest.skipUnless(CMAKE, "no C and C++ compiler, cmake and build tool on PATH")
class BuildLimitTests(toy.Tree):
    """A project whose build file starts more processes than a step may: the build of a benchmark file is a step
    under the limits its run is under."""
    FILES = {**toy.PROJECT, "CMakeLists.txt": SPAWNING}
    BENCHES = {toy.PATH: toy.HEAD + toy.INSIDE}

    def test_a_build_that_starts_more_processes_than_a_step_may_is_ended_and_the_file_says_the_limit(self):
        check = performance.benchmark_check({"timeout": 120}, None, "performance-core-1", "core", toy.PATH,
                                            compiled={"language": "cpp", "shell": CMAKE_SHELL})
        files = [{"path": toy.PATH, "capability": "core", "check": check, "functions": [dict(toy.SENTENCES[0])]}]
        # Sixty processes while the project is configured, where a step may start twenty.
        with patch.dict(core.LIMITS, {"processes": 20}):
            trial = performance.trial(self.root, toy.PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 900)
        tried, = trial["files"]
        case, = tried["cases"]
        # No toolchain is missing and no compiler refused the file: a program of the build was ended for the limit.
        self.assertEqual((tried["reason"], case["criterion"], case["reason"], case["limit"]["kind"], case["limit"]["step"]),
                         ("over_limit", False, "over_limit", "processes", "build"), tried)
        self.assertGreater(case["limit"]["seen"], case["limit"]["allowed"])
        self.assertTrue(performance.explained(case, QUICK).startswith(
            "bench_core_sum: over_limit: a program of the file's build was ended for a limit of a step (it had "))


@unittest.skipUnless(COMPILERS, "no C and C++ compiler on PATH")
class SlowedBuildTests(toy.Tree):
    """A leaf that builds as the project builds it and not with its file compiled without optimisation."""
    FILES = {**toy.PROJECT, "lib/core.c": INLINE}
    BENCHES = {toy.PATH: toy.HEAD + toy.INSIDE}

    def test_a_leaf_that_links_only_as_the_project_builds_it_cannot_be_slowed_and_says_so(self):
        check = performance.benchmark_check({"timeout": 120}, None, "performance-core-1", "core", toy.PATH,
                                            compiled={"language": "cpp", "shell": {**toy.SHELL, "std": "c99"}})
        files = [{"path": toy.PATH, "capability": "core", "check": check, "functions": [dict(toy.SENTENCES[0])]}]
        trial = performance.trial(self.root, toy.PLAN, files, QUICK, {"light_seconds": 60}, time.time() + 900)
        tried, = trial["files"]
        case, = tried["cases"]
        # The original builds and runs; the original with lib/core.c compiled without optimisation gives no program
        # (its caller now calls the inline function, which no file defines). The slowdown cannot be applied to
        # this leaf: that is no failure of the workload, and nothing its designer can change.
        self.assertEqual((tried["reason"], case["criterion"], case["reason"], case["build"]["status"], case["language"]),
                         (None, False, "slowed_build_failed", "failed", "cpp"), tried)
        self.assertTrue(any("helper" in str(place.get("word")) for place in case["build"]["places"]), case["build"])
        self.assertEqual(performance.reason_class(case["reason"]), "cannot_measure")
        said = performance.explained(case, QUICK)
        self.assertTrue(said.startswith("bench_core_sum: slowed_build_failed: the project does not build with this leaf's own source "
                                        "files compiled without optimisation: "), said)
        self.assertTrue(said.endswith("Nothing was found wrong with the file, and nobody is asked for it again."), said)
        self.assertNotIn(str(self.base), said)  # no path of this machine


# What the designer of the leaf core writes: a test that enters the leaf's code, and a benchmark file with one
# workload in the leaf.
CORE_TEST = ('#include "nanolize.h"\nextern "C" {\n#include "core.h"\n}\n\n// The sum of no term, and that two sums differ.\n'
             "NANOLIZE_TEST(sums) {\n    NANOLIZE_CHECK(core_sum(0) == 0);\n    NANOLIZE_CHECK(core_sum(3) != core_sum(4));\n}\n")
CORE_BENCH = ('#include "nanolize.h"\nextern "C" {\n#include "core.h"\n}\nstatic volatile unsigned long sink;\n\n' + toy.INSIDE)
FILES = {name: text for name, text in toy.PROJECT.items() if name.startswith("lib/core.")}


class Project(unittest.TestCase):
    """A repository of a project with one leaf that is measured (``core``: the one-leaf C library here) with
    its manifest (the build shells, a knowledge library, the project's own check of each leaf) and the
    designers' stand-in (toy.RUNNER). A class of another project names its own: ``FILES`` (the leaf's files),
    ``OTHERS`` (leaf -> the files of a leaf beside it), ``COMMON`` (files of the tree that are no leaf's),
    ``SHELLS`` (the manifest's build shells, or None where the tree itself says how it is built), ``ENV`` (the
    environment of the project's own checks, which a designed file of the leaf's language is built with too) and
    ``ANSWERS`` (what each leaf's designer writes)."""
    FILES, OTHERS, COMMON, SHELLS, ENV = FILES, {}, {}, {"cpp": toy.SHELL}, {}
    ANSWERS = {"core": [{"write": {"test_core.cpp": CORE_TEST, "bench_core.cpp": CORE_BENCH}}]}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = base = Path(temporary.name).resolve()
        self.root, self.state, self.log, self.answers = base / "repo", base / "state", base / "leaf.log", base / "answers.json"
        self.root.mkdir()
        leaves = {"core": self.FILES, **self.OTHERS}
        measure.write(self.root, {**self.COMMON, **{name: text for files in leaves.values() for name, text in files.items()}})
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        (base / "leaf.py").write_text(toy.RUNNER)
        raw = {"schema_version": 1, "name": "Fixture", "goal": "Measure a leaf of C source",
               "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                *({"id": leaf, "label": leaf.title(), "parent": "app", "required": True, "paths": sorted(files)}
                                  for leaf, files in leaves.items())],
               "checks": [{"name": leaf + "-own", "capabilities": [leaf], **({"env": dict(self.ENV)} if self.ENV else {}),
                           "argv": [sys.executable, "-B", "-c", "open(%r)" % sorted(files)[0]]} for leaf, files in leaves.items()],
               **({"build_shells": self.SHELLS} if self.SHELLS else {})}
        self.manifest = build_agent_knowledge(self.root, raw)["manifest"]
        self.answers.write_text(json.dumps(self.ANSWERS))

    def leaf_runner(self):
        return [sys.executable, "-B", str(self.base / "leaf.py"), str(self.answers), "{result_path}", str(self.log)]

    def sessions(self):
        entries = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [entry for entry in entries if "leaf" in entry["payload"]]


@unittest.skipUnless(COMPILERS, "no C and C++ compiler on PATH")
class DesignTests(Project):
    """design_tests for the benchmark file of a C leaf: the designer's own run of its draft and the kernel's
    trial are real; the run before the sessions is a stand-in (tests/test_compiled_design_job.py holds it)."""

    def test_a_designers_draft_builds_and_runs_and_the_file_it_left_is_tried_and_handed_back(self):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        records = leaf_test_design.compiled_designs(plan, tree)
        runner = effort_runner.normalize_runner_config({"runner_argv": self.leaf_runner()})
        self.answers.write_text(json.dumps({"core": [{"write": {"bench_core.cpp": CORE_BENCH}, "try": True}]}))
        measured = {}
        with patch.object(leaf_test_design, "_compiled_probe", lambda tree, record, until=None, files=(), edition=None: (None, None)):
            accepted, rejected, failures, head = leaf_test_design.design_tests(
                tree, base, plan, ["core"], validate_policy({**POLICY, "strict": False, "budget_seconds": 1200}), None, directory,
                identity, runner, None, 1, time.time() + 3000, compiled=records, gpu=False, covered=["core"],
                performance=QUICK, measure=["core"], measured=measured)
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        session, = self.sessions()
        # The session's own run of its draft: built against its copy of the project, every workload run, its report written.
        self.assertEqual(session["payload"]["performance"]["draft_command"],
                         ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"])
        self.assertEqual(session["drafts"], {"bench_core.cpp": {"exit": compiled.PASSED, "stderr": "", "report": True}}, session["drafts"])
        # What it built lies in its workspace, never in the tree the design tries the file in.
        entry, = measured["files"]
        path = toy.FOLDER + "bench_core.cpp"
        self.assertEqual((entry["path"], entry["kind"], entry["capability"], entry["content"], performance.language(entry["check"])),
                         (path, "time", "core", CORE_BENCH, "cpp"))
        case, = entry["cases"]
        self.assertEqual((case["function"], case["criterion"], case["measures"]),
                         ("bench_core_sum", True, "Sums a million terms in the core library."), case)
        self.assertGreater(case["slowed_percent"], 100, case)
        self.assertEqual((measured["place"]["kind"], measured["leaves"], (tree / path).read_text()), ("local", {}, CORE_BENCH))
        self.assertEqual(measure.git(tree, "rev-parse", "HEAD"), head)
        # As the job freezes it: a contract whose file says its language.
        contract = performance.build_contract(tree, QUICK, head, measured["place"],
                                              [{key: value for key, value in item.items() if key != "content"}
                                               for item in measured["files"]], measured["leaves"], measured["seconds"])
        self.assertEqual((contract["files"][0]["language"], contract["summary"]["criteria"]), ("cpp", 1))


class Job(Project):
    """A controller job on the project: its owner's controller, its steps, its files. ``AUTHORED``: the files the
    job's author writes (the project's again, the leaf's source with one more line)."""
    AUTHORED = {**FILES, "lib/core.c": CORE + "/* written again */\n"}

    def setUp(self):
        from nanolize.strategies import advice  # noqa: F401
        lifted = patch("nanolize.strategies.advice.compared", return_value=True)
        lifted.start()
        self.addCleanup(lifted.stop)
        super().setUp()
        job_tools._load()
        # The author: it writes the project's two files again, the source with one more line.
        self.author = self.base / "author.py"
        self.author.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\nroot = Path(sys.argv[1])\n"
                               "for name, text in %r.items():\n    (root / name).parent.mkdir(parents=True, exist_ok=True)\n"
                               "    (root / name).write_text(text)\n" % self.AUTHORED)

    def controller(self, **more):
        policy = {**POLICY, "strict": False, "budget_seconds": 1200, "runner_argv": self.leaf_runner()}
        return execution.ExecutionController(
            self.root, self.manifest, self.base / "private-state",
            runner_argv=[sys.executable, "-B", str(self.author), "{worktree}", "{job_dir}"], allow_execution=True,
            strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"], "owner_attends": True},
            check_validation=policy, max_attempts=4, **more)

    def step(self, name, params=None):
        result = invoke(self.config, name, params)
        self.assertNotIn(result["outcome"], ("blocked", "failed"), (name, result))
        return result

    def read(self, name):
        return json.loads((self.job_dir / name).read_text())

    def designed(self, **setting):
        """The job with the owner's performance ``setting``, from its Submit to the end of its design step: what
        that step answered. No pytest check and no command for a pytest file are there: the Submit is not
        refused, since what is measured is of a compiled language and its benchmark files need no such command."""
        owner = self.controller(performance={"tolerance_percent": 50, "repetitions": 3, **setting})
        plan = owner.plan
        self.assertIsNone(execution._test_template(plan, validate_policy(POLICY)))
        with patch.object(owner, "_launch"):
            job = owner.submit({"schema_version": 3, "manifest_sha256": plan["manifest_sha256"], "retain_percent": 100,
                                "locked": [], "excluded": []}, "compiled")
        self.job_dir = self.base / "private-state" / "jobs" / job["job_id"]
        self.config = self.read("config.json")
        self.assertEqual((self.config["performance"]["scope"], self.config["performance"]["tolerance_percent"]),
                         (setting["scope"], 50))
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", True), designed)
        return designed


@unittest.skipUnless(COMPILERS, "no C and C++ compiler on PATH")
class JobTests(Job):
    """A whole controller job on the C library with performance acceptance on (every selected leaf is measured):
    its Submit, its freeze with the design step, a candidate and the comparison of its performance."""

    def test_a_job_on_a_c_leaf_designs_its_benchmark_file_freezes_the_contract_and_compares_a_candidate(self):
        self.designed(scope="leaves")
        # The design step wrote the test file and the benchmark file, and says the language of each.
        record = self.read("designed-tests.json")
        self.assertEqual((record["rejected"], record["runner_failures"]), ([], []), record)
        self.assertEqual([(item["path"], item["capability"], item["language"]) for item in record["accepted"]],
                         [(toy.FOLDER + "test_core.cpp", "core", "cpp")])
        row, = record["performance"]
        self.assertEqual((row["path"], row["capability"], row["kind"], row["functions"], row["criteria"], row["language"]),
                         (toy.FOLDER + "bench_core.cpp", "core", "time", 1, 1, "cpp"), row)
        self.assertTrue(row["check"].startswith("performance-core-"))
        # The contract: the file with its language, its check the toolkit's command, its workload a criterion.
        contract = performance.contract(self.job_dir)
        item, = contract["files"]
        self.assertEqual((item["path"], item["language"], item["check"]["argv"][0], performance.language(item["check"])),
                         (toy.FOLDER + "bench_core.cpp", "cpp", compiled.MARKER, "cpp"))
        self.assertEqual([(case["id"], case["function"], case["criterion"]) for case in item["cases"]],
                         [("perf-1", "bench_core_sum", True)])
        self.assertEqual((contract["leaves"], contract["summary"]["criteria"]), ({"core": {"criteria": 1}}, 1))
        # One session wrote both: it was asked for the leaf's tests and, beside them, for its benchmark files.
        session, = self.sessions()
        self.assertEqual((session["payload"]["performance"]["language"], session["payload"]["performance"]["file"]),
                         ("cpp", "bench_<name>.cpp"))
        # The rest of the freeze: the capture with the designed files and the seal. The benchmark file is no check
        # of the manifest; the designed test is.
        self.assertEqual(freeze.order(self.config), ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"))
        for name in ("capture_baseline", "seal_contract"):
            self.step(name)
        retained = [item["name"] for item in self.read("plan.json")["checks"]["retained"]]
        self.assertEqual(sorted(name.split("-")[0] for name in retained), ["contract", "core"])
        sealed = read_state(self.config).checkpoint["frozen_hashes"]
        self.assertIn(performance.CONTRACT, [name.rsplit("/", 1)[-1] for name in sealed])
        tracked = subprocess.run(["git", "ls-files"], cwd=self.job_dir / freeze.ORIGINAL, capture_output=True, text=True, check=True).stdout
        self.assertNotIn(core.COMPILED_RUNTIME, tracked)
        # A candidate of equal code: its behavior is accepted, and its performance is compared on the contract's benchmark.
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
                          benchmark["file"]), (candidate, "passed", "perf-1", "passed", "cpp", toy.FOLDER + "bench_core.cpp"), compared)


# A benchmark file whose one workload says which claim it measures, in the comment above it.
CLAIMED_BENCH = CORE_BENCH.replace("// Sums a million terms in the core library.\n",
                                   "// Sums a million terms in the core library.\n// claim: claim-1\n")


@unittest.skipUnless(COMPILERS, "no C and C++ compiler on PATH")
class DeclaredJobTests(Job):
    """A job that measures what the project declares, from its Submit to the contract its design step writes:
    one claim on the C leaf, one on a leaf of Rust source in a tree that is no crate (the manifest names no
    build shell for that language, and the tree gives none)."""
    OTHERS = {"extra": {"tools/extra.rs": "pub fn twice(n: i64) -> i64 {\n    n * 2\n}\n"}}
    # The words the two claims quote, on the lines they name (test_performance_declared.claim).
    COMMON = {"README.md": "# Toy\n" + "\n" * 19 + "It trains much faster, claim 1.\nIt trains much faster, claim 2.\n"}
    ANSWERS = {"core": [{"write": {"test_core.cpp": CORE_TEST, "bench_core.cpp": CLAIMED_BENCH}}]}

    def test_a_claim_on_the_c_leaf_is_measured_by_the_workload_that_names_it_and_one_without_a_build_shell_says_so(self):
        self.assertIn("// claim: claim-1\nNANOLIZE_BENCH(core_sum)", CLAIMED_BENCH)
        self.designed(scope="declared", claims=[claim(1, "core"), claim(2, "extra")])
        record = self.read("designed-tests.json")
        row, = record["performance"]
        self.assertEqual((row["path"], row["capability"], row["kind"], row["criteria"], row["language"], row["claims"], row["device"]),
                         (toy.FOLDER + "bench_core.cpp", "core", "time", 1, "cpp", ["claim-1"], "cpu"), row)
        # The contract: the workload is the claim's, by the line above it, and a criterion with the leaf's file
        # built without optimisation; the claim says that it is measured.
        contract = performance.contract(self.job_dir)
        item, = contract["files"]
        self.assertEqual((item["path"], item["language"], item["device"], performance.language(item["check"])),
                         (toy.FOLDER + "bench_core.cpp", "cpp", "cpu", "cpp"))
        self.assertEqual([(case["id"], case["function"], case["criterion"], case["claim"]) for case in item["cases"]],
                         [("perf-1", "bench_core_sum", True, "claim-1")])
        claims = {entry["id"]: entry for entry in contract["claims"]}
        self.assertEqual(sorted(claims), ["claim-1", "claim-2"])
        self.assertEqual((claims["claim-1"]["status"], claims["claim-1"]["criteria"], claims["claim-1"]["capability"]),
                         ("measured", 1, "core"), claims["claim-1"])
        # The claim on the Rust leaf: nothing builds its language here, which the plan showed before the Submit.
        self.assertEqual((claims["claim-2"]["status"], claims["claim-2"]["reason"], performance.reason_class(claims["claim-2"]["reason"])),
                         ("not_measured", "no_build_shell", "cannot_measure"), claims["claim-2"])
        self.assertEqual(contract["summary"]["criteria"], 1)
        # The session of the C leaf was given its claim and asked for files of its language; the Rust leaf had none.
        session, = self.sessions()
        self.assertEqual((session["leaf"], session["payload"]["performance"]["language"],
                          [entry["id"] for entry in session["payload"]["performance"]["claims"]]), ("core", "cpp", ["claim-1"]))


if __name__ == "__main__":
    unittest.main()
