# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run before the sessions of a compiled language, in a tree that holds what a candidate holds.

A build shell is the same for the original and for every candidate, and the original holds files that no
candidate will have: a file that no selected capability owns and the manifest does not carry. Where the build
needs one of them the original passes every step before the rewrite and every candidate fails every designed
check. So the file with one case that a design builds before it asks any designer is built once more, in a tree
that the job's own step for a candidate (rewrite.integrate) has made of the original's files of the selection:
where it does not build there, no designer is asked, and the failure names the place and the file to carry.

A trial before a job is submitted asks the same and goes on where a job stops: it adds the files the build
named from the original and builds again, and its record lists every file the manifest has to carry.

What that tree holds is held without a compiler; the real projects (a C library that includes a table no
capability owns, one built by CMake files that lie apart and fill in a template, as lz4's do, a Rust crate and
a Go module) skip themselves where the compilers, cmake, cargo or go are not on PATH."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_compiled_design_job import CARGO, GO, GO_TEST, HEAD, RUST_TEST, GoProject, Project, RustProject

from test_leaf_test_validity import POLICY

from nanolize import baseline_guard, check_trial, effort_runner, leaf_test_design
from nanolize.leaf_test_validity import _lend_built, validate_policy
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge

COMPILER = shutil.which("gcc") and shutil.which("g++")
CMAKE = COMPILER and shutil.which("cmake") and (shutil.which("ninja") or shutil.which("make"))
SUM_TEST = HEAD + "NANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(sum(2, 3) == 5); NANOLIZE_CHECK(sum(-2, -3) == -5); }\n"
FILES = {
    "lib/sum.h": "int sum(int a, int b);\n",
    # The table is a file of the original that no capability owns: no source file by its name.
    "lib/sum.c": '#include "sum.h"\n\nstatic const int table[] = {\n#include "table.inc"\n};\n\n'
                 "int sum(int a, int b) {\n    return a + b + table[0];\n}\n",
    "lib/table.inc": "0, 1, 2\n",
    "lib/twice.h": "int twice(int value);\n",
    "lib/twice.c": '#include "twice.h"\n\nint twice(int value) {\n    return value * 2;\n}\n',
    "gen.py": "def make():\n    return 1\n",
    "notes/design.txt": "A note that nothing builds with.\n",
}
# The lz4 shape: the build files lie in a directory nanolize never reads (build/), which every candidate keeps
# as the original's, and fill in a template that lies beside the sources.
LISTS = """cmake_minimum_required(VERSION 3.14)
project(toy C)
set(TOP "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_library(toy "${TOP}/lib/sum.c" "${TOP}/lib/twice.c")
target_include_directories(toy PUBLIC "${TOP}/lib")
configure_file("${TOP}/lib/toy.pc.in" toy.pc @ONLY)
"""
CMAKE_FILES = {**FILES, "lib/sum.c": '#include "sum.h"\n\nint sum(int a, int b) {\n    return a + b;\n}\n',
               "build/cmake/CMakeLists.txt": LISTS, "lib/toy.pc.in": "Name: toy\nVersion: @PROJECT_VERSION@\n"}
CAPABILITIES = (("sum", ("lib/sum.c", "lib/sum.h")), ("twice", ("lib/twice.c", "lib/twice.h")), ("gen", ("gen.py",)))


class Edition(Project):
    FILES, CAPABILITIES = FILES, CAPABILITIES
    SHELLS = {"cpp": {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}}

    def carrying(self, *names):
        """The manifest again, with ``names`` carried."""
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "carry": list(names)})["manifest"]


class EditionTreeTests(Edition):
    """What the tree holds, without a compiler."""
    FILES = {**FILES, "go.mod": "module example.test/calc\n\ngo 1.21\n", "calc/add.go": "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
             "build/cmake/CMakeLists.txt": LISTS, "vendor/json/json.h": "#define JSON 1\n",
             "Cargo.toml": '[package]\nname = "calc"\nversion = "0.1.0"\n', "Makefile": "all:\n\ttrue\n", "pytest.ini": "[pytest]\n"}
    CAPABILITIES = (*CAPABILITIES, ("add", ("calc/add.go",)))

    def tree(self, excluded=()):
        plan = plan_capabilities(self.root, self.manifest, excluded=list(excluded))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        place = Path(directory.name) / "tree"
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        lacking = leaf_test_design._edition_tree(self.root, head, plan, place)
        return lacking, {path.relative_to(place).as_posix() for path in place.rglob("*") if path.is_file()}, Path(directory.name)

    def test_the_tree_holds_the_selections_files_and_what_every_candidate_keeps_and_no_file_that_nobody_owns(self):
        lacking, held, directory = self.tree()
        # The files of the selected capabilities; the build file of an ecosystem the original declares (a Go
        # module's go.mod is the verifier's in every candidate); the directories nanolize never reads; the
        # verifier's own test-runner file; and the project's dependency files, which an author writes with its
        # sources (a crate's manifest: no table makes it the verifier's, and a candidate starts empty).
        self.assertEqual(held, {"lib/sum.h", "lib/sum.c", "lib/twice.h", "lib/twice.c", "gen.py", "calc/add.go", "go.mod",
                                "build/cmake/CMakeLists.txt", "vendor/json/json.h", "Cargo.toml", "Makefile", "pytest.ini"})
        # What the original has and no candidate will have: the files that no capability owns and no author is asked for.
        self.assertEqual(lacking, {"lib/table.inc", "notes/design.txt"})
        self.assertEqual([path.name for path in directory.iterdir()], ["tree"])  # what was laid out for the step is gone

    def test_a_carried_file_is_in_the_tree_and_a_removed_capabilitys_files_are_not(self):
        self.carrying("lib/table.inc")
        lacking, held, _ = self.tree(excluded=["twice"])
        self.assertIn("lib/table.inc", held)
        self.assertEqual(lacking, {"notes/design.txt", "lib/twice.c", "lib/twice.h"})

    def test_no_tree_is_made_where_it_cannot_be_said_what_a_candidate_holds(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with tempfile.TemporaryDirectory() as directory:
            # A commit Git does not know, and a plan whose selection leaves an author no file.
            self.assertIsNone(leaf_test_design._edition_tree(self.root, "0" * 40, plan, Path(directory) / "a"))
            nothing = {**plan, "selection": {**plan["selection"], "retained_files": []}}
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
            self.assertIsNone(leaf_test_design._edition_tree(self.root, head, nothing, Path(directory) / "b"))
        # Where no such tree can be made, nothing is known of a build in one: not that it built, which a
        # reader would take for the file's own build there.
        self.assertEqual(leaf_test_design._edition_probe(self.root, "0" * 40, plan, {"language": "cpp"}), (None, None, None))
        self.assertEqual(leaf_test_design._edition_probe(self.root, head, nothing, {"language": "cpp"}), (None, None, None))

    def test_the_build_in_a_candidates_tree_has_cache_directories_of_its_own(self):
        # The tree is neither the original's nor a candidate's: where the manifest declares cache directories for
        # its checks, the run there is told a side of its own, so that it shares none with the original's run.
        from nanolize import check_sandbox, runtime_guard
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        declared = {**plan, "manifest": {**plan["manifest"], "cache_directories": [str(self.base / "cache")]}}
        told = []

        def run(tree, record, until, files):
            told.append(dict(runtime_guard.inherited()).get(check_sandbox.TOLD))
            return {"status": "passed", "exit_code": 0}, "tests/probe.cpp", False
        with patch.object(leaf_test_design, "_probe_run", run), \
                patch.object(leaf_test_design, "_edition_answer", lambda *arguments: (True, None, None)):
            self.assertEqual(leaf_test_design._edition_probe(self.root, head, declared, {"language": "cpp"}), (True, None, None))
        side, = told
        self.assertEqual(json.loads(side)["side"].partition("-")[0], "edition", side)
        self.assertIsNone(dict(runtime_guard.inherited()).get(check_sandbox.TOLD))  # and only for that run

    def test_only_a_build_that_gave_no_program_is_said_of_the_second_run_and_a_missing_file_only_where_the_build_named_one(self):
        path, lacking = "tests/nanolize_contracts/nanolize_probe/test_nanolize_probe.cpp", {"lib/table.inc", "notes/design.txt"}
        built, status, said = leaf_test_design._edition_answer({"status": "failed", "exit_code": 2, "build": {
            "status": "failed", "places": [], "error": "the include directory 'notes' is not there"}}, path, "cpp", lacking)
        self.assertEqual((built, status), (False, "shell_fails_in_edition"))
        self.assertIn("holds (the include directory 'notes' is not there). Why the build fails there is not known", said)
        with tempfile.TemporaryDirectory() as directory:  # with the tree to look in: nothing of notes/ is there
            built, status, said = leaf_test_design._edition_answer({"status": "failed", "exit_code": 2, "build": {
                "status": "failed", "places": [], "error": "the include directory 'notes' is not there"}}, path, "cpp", lacking, directory)
        self.assertIn("holds (the include directory 'notes' is not there). The edition lacks a file that the build needs: of "
                      "the original's files that are not in that tree the build named notes/. ", said)
        self.assertIn("put what the build reads there under the manifest's carry", said)
        # A build that failed there and named no file the tree lacks: said as that, with the end of what it said
        # and the files the tree lacks; no file is said to be missing.
        built, status, said = leaf_test_design._edition_answer({"status": "failed", "exit_code": 2, "build": {
            "status": "failed", "places": [], "said": "error: failed to select a version for the requirement `serde`"}}, path, "rust", lacking)
        self.assertEqual((built, status), (False, "shell_fails_in_edition"))
        self.assertIn("holds (the compiler named no place; it said last: error: failed to select a version for the requirement "
                      "`serde`). Why the build fails there is not known from what it said: it names none of the 2 files of the "
                      "original that are not in that tree (lib/table.inc, notes/design.txt). Where the build reads a file of "
                      "the original that no selected capability owns, the manifest has to carry it; a file that the "
                      "original's preparation makes is none to carry: a candidate's own preparation makes it. ", said)
        self.assertNotIn("The edition lacks a file", said)
        built, status, said = leaf_test_design._edition_answer({"status": "failed", "exit_code": 2, "build": {
            "status": "failed", "places": [{"file": "lib/sum.c", "line": 3, "word": "expected ';' before '}' token"}]}}, path, "cpp", lacking)
        self.assertIn("holds (lib/sum.c:3: expected ';' before '}' token). Why the build fails there is not known", said)
        # The end of what a build said names a file where no place does (cargo, of a crate without its manifest).
        built, status, said = leaf_test_design._edition_answer({"status": "failed", "exit_code": 2, "build": {
            "status": "failed", "places": [], "said": "error: could not find `Cargo.toml` in `<root>` or any parent directory"}},
            path, "rust", {"Cargo.toml", "notes/design.txt"})
        self.assertIn("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                      "build named Cargo.toml. ", said)
        # A build that gave a program is one; a toolchain that is not there and a build that ran out of its time
        # say nothing of the edition: the run on the original has said what there is to say of them.
        self.assertEqual(leaf_test_design._edition_answer(
            {"status": "failed", "exit_code": 1, "build": {"status": "built", "seconds": 1.0}}, path, "cpp", lacking), (True, None, None))
        for result in ({"status": "execution_failed", "build": {"status": "unavailable", "missing": ["cc"]}},
                       {"status": "timed_out", "build": {"status": "timed_out", "limit": 5}}):
            with self.subTest(result=result):
                self.assertEqual(leaf_test_design._edition_answer(result, path, "cpp", lacking), (None, None, None))

    def test_the_run_before_the_sessions_says_whether_its_file_built_in_the_candidates_tree(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        record = leaf_test_design.compiled_designs(plan, self.root)["sum"]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        runs = []

        def run(result):
            def ran(root, checks, env):
                runs.append(Path(root))
                return [result if len(runs) > 1 else {"status": "passed", "exit_code": 0, "build": {"status": "built"}}]
            del runs[:]
            edition = {"commit": head, "plan": plan}
            with patch.object(leaf_test_design.core, "_run_checks", ran), \
                    patch.object(leaf_test_design, "collected", lambda result: (True, "", None)):
                return leaf_test_design._compiled_probe(self.root, record, edition=edition), edition["built"]
        answer, built = run({"status": "failed", "exit_code": 2, "build": {"status": "failed", "places": [
            {"file": "lib/sum.c", "line": 4, "word": "table.inc: No such file or directory"}]}})
        self.assertEqual((answer[0], built), ("shell_fails_in_edition", False))
        # Two runs: in the tree of the original, and in one of its own that is gone again.
        self.assertEqual((runs[0], runs[1] != self.root, runs[1].exists()), (self.root, True, False))
        # That tree lay beside the original's, on the storage a job's checks read: a check executor builds in it on
        # another machine, which has no part in this machine's temporary directory.
        self.assertEqual(runs[1].parent.parent, self.root.resolve().parent)
        self.assertEqual(run({"status": "passed", "exit_code": 0, "build": {"status": "built"}}), ((None, None), True))
        self.assertEqual(run({"status": "timed_out", "build": {"status": "timed_out"}}), ((None, None), None))
        # Without the word of a job's design the run is the one against the original, as it was.
        with patch.object(leaf_test_design.core, "_run_checks", lambda root, checks, env: [
                {"status": "failed", "exit_code": 2, "build": {"status": "failed", "places": []}}]):
            self.assertEqual(leaf_test_design._compiled_probe(self.root, record)[0], leaf_test_design.BUILD_FAILED)
        self.assertFalse((self.root / "tests").exists())  # the file of each run is gone again

    def test_the_files_and_directories_a_build_named_are_found_among_those_the_tree_lacks(self):
        lacking = {"lib/toy.pc.in", "lib/table.inc", "cmake/a.cmake", "cmake/b.cmake", "notes/design.txt", "data/zero.txt",
                   "ggml/CMakeLists.txt", "ggml/src/CMakeLists.txt", "ggml/kernels/a.cl", "ggml/kernels/b.cl"}
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "ggml" / "src").mkdir(parents=True)  # the tree holds source of ggml/, and nothing of cmake/
            (tree / "ggml" / "src" / "ggml.c").write_text("int ggml;\n")

            def named(*places, there=tree):
                return leaf_test_design._lacking_named({"build": {"status": "failed", "places": [
                    {"file": file, "line": 1, "word": word} for file, word in places]}}, lacking, there)
            self.assertEqual(named(("build/cmake/CMakeLists.txt", "File lib/toy.pc.in does not exist. configure_file Problem configuring file")),
                             ["lib/toy.pc.in"])
            # A compiler names a header as it was included; rustc a path as it was written.
            self.assertEqual(named(("lib/sum.c", "table.inc: No such file or directory")), ["lib/table.inc"])
            self.assertEqual(named(("src/add.rs", "couldn't read `src/../data/zero.txt`: No such file or directory (os error 2)")),
                             ["data/zero.txt"])
            # CMake names a directory it was to add that is not there: everything of it that the tree lacks.
            gone = ("CMakeLists.txt", 'add_subdirectory given source "cmake" which is not an existing directory.')
            self.assertEqual(named(gone), ["cmake/"])
            self.assertEqual(named(gone, there=None), [])  # not said without the tree to look in
            # And of a directory that is there that it does not contain its build file: that file alone, and
            # nothing else of what the tree lacks in the directory (its shaders, which the build did not ask for).
            self.assertEqual(named(("the build shell", "The source directory <root>/ggml does not contain a CMakeLists.txt file.")),
                             ["ggml/CMakeLists.txt"])
            self.assertEqual(named(("the build shell", "The source directory <root>/ggml/src does not contain a CMakeLists.txt file.")),
                             ["ggml/src/CMakeLists.txt"])
            self.assertEqual(named(("the build shell", "the directory ggml was read")), [])
            self.assertEqual(named(("lib/sum.c", "expected ';' before '}' token")), [])


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class SourcesEditionTests(Edition):
    def test_a_file_the_build_needs_and_no_candidate_has_ends_the_design_with_its_name_before_any_designer(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum", "twice"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures],
                         [("sum", leaf_test_design.EDITION_BUILD_FAILED), ("twice", leaf_test_design.EDITION_BUILD_FAILED)])
        self.assertEqual(leaf_test_design.EDITION_BUILD_FAILED, "shell_fails_in_edition")
        said = failures[0]["detail"]
        self.assertRegex(said, r"^No test is designed for the capabilities of cpp source: a file with one passing case at "
                         r"tests/nanolize_contracts/nanolize_probe/\S+ builds against the original with the project's build "
                         r"shell, and not in a tree that holds what a candidate of this selection holds \(lib/sum\.c:4: ")
        self.assertIn("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                      "build named lib/table.inc. ", said)
        self.assertIn("put what the build reads there under the manifest's carry", said)
        self.assertEqual(self.told(), [])  # no session was started
        # Nothing of either run is left in the design's tree, and the tree of the second run is gone.
        self.assertFalse((self.tree / "tests" / "nanolize_contracts").exists())

    def test_with_the_file_carried_the_leaf_is_designed_for(self):
        self.carrying("lib/table.inc")
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["sum"], [], []))
        self.assertEqual(list(self.sessions()), ["sum"])


@unittest.skipUnless(CMAKE, "needs cmake, ninja or make, and a C and a C++ compiler")
class CmakeEditionTests(Edition):
    FILES = CMAKE_FILES
    SHELLS = {"cpp": {"kind": "cmake", "subdirectory": "build/cmake", "targets": ["toy"]}}

    def test_a_template_that_no_capability_owns_ends_the_design_with_its_name(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("sum", "shell_fails_in_edition")])
        self.assertIn("(build/cmake/CMakeLists.txt:6: File lib/toy.pc.in does not exist. configure_file Problem configuring "
                      "file). The edition lacks a file that the build needs: of the original's files that are not in that "
                      "tree the build named lib/toy.pc.in. ", failures[0]["detail"])
        self.assertEqual(self.told(), [])

    def test_a_build_file_that_no_candidate_has_is_named_where_no_compiler_named_a_place(self):
        # The build file at the tree's top is no source file and in no directory that is kept: no candidate has it.
        self.write({"CMakeLists.txt": LISTS.replace("/../..", ""), "lib/toy.pc.in": "Name: toy\n"}, "the build file at the top")
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "carry": ["lib/toy.pc.in"],
                                                          "build_shells": {"cpp": {"kind": "cmake", "targets": ["toy"]}}})["manifest"]
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("sum", "shell_fails_in_edition")])
        self.assertIn("holds (the build shell:4: The source directory . does not contain a CMakeLists.txt file.", failures[0]["detail"])
        self.assertIn("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                      "build named CMakeLists.txt. ", failures[0]["detail"])
        self.assertEqual(self.told(), [])

    def test_with_the_template_carried_the_leaf_is_designed_for(self):
        self.carrying("lib/toy.pc.in")
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["sum"], [], []))


class TrialAnswerTests(unittest.TestCase):
    """What a trial's record says of a compiled language once its file was built in a candidate's tree."""
    ENTRY = {"language": "cpp", "leaves": ["sum", "twice"], "designed": True}

    def test_many_files_of_one_directory_are_said_as_the_directory_and_their_number(self):
        names = ["CMakeLists.txt", "src/CMakeLists.txt", "lib/a.in", *("cmake/m%d.cmake" % number for number in range(6))]
        self.assertEqual(leaf_test_design.carry_groups(names), ["CMakeLists.txt", "cmake/ (6 files)", "lib/a.in", "src/CMakeLists.txt"])
        self.assertEqual(leaf_test_design.carry_groups(["z%d.in" % number for number in range(7)]), ["z%d.in" % number for number in range(7)])

    def test_a_file_that_builds_there_at_once_changes_nothing_and_added_files_are_what_the_manifest_has_to_carry(self):
        same = leaf_test_design.edition_answer(self.ENTRY, {"built": True, "added": [], "rounds": 1, "seconds": 2.0})
        self.assertEqual((same["designed"], "reason" in same, same["edition"]["carry"]), (True, False, []))
        found = leaf_test_design.edition_answer(self.ENTRY, {"built": True, "added": ["lib/toy.pc.in", "lib/table.inc"], "rounds": 3, "seconds": 9.0})
        self.assertEqual((found["designed"], found["reason"], found["edition"]["carry"], found["edition"]["carry_shown"], found["edition"]["rounds"]),
                         (False, "shell_fails_in_edition", ["lib/toy.pc.in", "lib/table.inc"], ["lib/table.inc", "lib/toy.pc.in"], 3))
        self.assertNotIn("unresolved", found["edition"])
        self.assertIn("Put 2 files of the original under the manifest's carry: lib/table.inc, lib/toy.pc.in. The trial added each of "
                      "them and built again until the file built: with that carried a job designs for these capabilities. ", found["remedy"])
        one = leaf_test_design.edition_answer(self.ENTRY, {"built": True, "added": ["lib/toy.pc.in"], "rounds": 2, "seconds": 4.0})
        self.assertIn("Put 1 file of the original under the manifest's carry: lib/toy.pc.in. ", one["remedy"])

    def test_what_was_not_resolved_is_said_and_a_trial_that_did_not_ask_says_why(self):
        failed = leaf_test_design.edition_answer(self.ENTRY, {"built": False, "added": ["lib/table.inc"], "rounds": 2, "seconds": 5.0,
                                                              "shown": "lib/sum.c:4: gone.inc: No such file or directory"})
        self.assertEqual((failed["designed"], failed["reason"], failed["edition"]["carry"]), (False, "shell_fails_in_edition", ["lib/table.inc"]))
        self.assertEqual(failed["edition"]["unresolved"], "With these files added the build still fails in a candidate's tree, and what it "
                         "said names no file of the original that such a tree lacks: lib/sum.c:4: gone.inc: No such file or directory")
        self.assertIn(failed["edition"]["unresolved"], failed["remedy"])
        stopped = leaf_test_design.edition_answer(self.ENTRY, {"built": None, "reason": "rounds", "added": ["a.in"], "rounds": 40, "seconds": 80.0})
        self.assertEqual((stopped["designed"], stopped["edition"]["unresolved"]),
                         (False, "Whether a designed file builds with these files added is not known: the trial stopped after 40 builds."))
        # Nothing was asked: the entry stays what the run on the original made it, and says why.
        unasked = leaf_test_design.edition_answer(self.ENTRY, {"tried": False, "reason": "no_candidate_tree"})
        self.assertEqual(unasked, {**self.ENTRY, "edition": {"tried": False, "reason": "no_candidate_tree"}})


    def test_what_the_first_build_settles_is_asked_only_where_a_file_was_built_and_a_language_without_a_leaf_has_no_entry(self):
        def design():
            return {"runner": None, "command": None, "leaves": {}, "probes": [{"language": "cpp"}],
                    "compiled": {"languages": {"cpp": ["sum", "twice"]}, "without_shell": {}}}
        late = {leaf: leaf_test_design.unreached_entry("cpp", "knockout_units_missing", files=["lib/" + leaf + ".c"])
                for leaf in ("sum", "twice")}
        passed = [{"status": "passed", "exit_code": 0, "cases": {"executed": 1}}]
        # No run, a run that did not pass, a plan without such leaves: nothing is asked, and nothing changes.
        with patch.object(leaf_test_design, "compiled_unreached", side_effect=AssertionError("asked without a build")):
            for results in (None, [], [None], [{"status": "failed", "exit_code": 2, "cases": {"executed": 0}}]):
                self.assertEqual(leaf_test_design.trial_settled(design(), {}, "/tree", results), design())
            self.assertEqual(leaf_test_design.trial_settled({"runner": "pytest", "probes": []}, {}, "/tree", passed),
                             {"runner": "pytest", "probes": []})
            self.assertIsNone(leaf_test_design.trial_settled(None, {}, "/tree", passed))
        # One leaf the build leaves out: it is among the unreached, and the language keeps the other.
        with patch.object(leaf_test_design, "compiled_unreached", return_value={"twice": late["twice"], "other": late["sum"]}):
            one = leaf_test_design.trial_settled(design(), {}, "/tree", passed)
        self.assertEqual((one["compiled"]["languages"], one["compiled"]["unreached"]), ({"cpp": ["sum"]}, {"twice": late["twice"]}))
        self.assertEqual([(entry["leaves"], entry["designed"], entry.get("reason")) for entry in leaf_test_design.trial_answer(one, passed)["compiled"]],
                         [(["twice"], False, "knockout_units_missing"), (["sum"], True, None)])
        # Both: the language has no leaf a job designs for, and no entry that says it does.
        with patch.object(leaf_test_design, "compiled_unreached", return_value=late):
            both = leaf_test_design.trial_settled(design(), {}, "/tree", passed)
        self.assertEqual(leaf_test_design.trial_answer(both, passed)["compiled"], [
            {"language": "cpp", "leaves": ["sum", "twice"], "designed": False, "reason": "knockout_units_missing",
             "remedy": late["sum"]["detail"]}])

    def test_the_tool_that_returns_a_trial_names_every_reason_of_a_language_a_job_does_not_design_for(self):
        # The description of the tool that returns a trial's record listed four reasons of an entry that is not
        # designed for. A trial gives seven: two more for leaves whose own source no knockout reaches, and one
        # for a file that builds against the original and not in a tree that holds what a candidate holds. And
        # an entry is null also where the run did not end. A host reads the entry's reason to know what to write.
        # With the longer list two words beside it were no longer exact: "what the build said last (shown)" is
        # there for three of the seven reasons, and a language has an entry for each outcome, not one.
        from nanolize import compiled as toolkits
        from nanolize import mcp_server
        late = {"sum": leaf_test_design.unreached_entry("cpp", "knockout_units_missing", files=["lib/sum.c"]),
                "odd": leaf_test_design.unreached_entry("rust", "knockout_units_unavailable", error="ValueError: none")}
        design = {"runner": None, "command": None, "leaves": {}, "probes": [{"language": "cpp"}],
                  "compiled": {"languages": {"cpp": ["twice"]}, "without_shell": {"go": ["add"]}, "unreached": late}}
        carried, unknown, of_one_language, shown = {}, [], set(), {}
        for result in ({"status": "execution_failed", "error": "cc is not there", "output_tail": ["never read"]},
                       {"status": "failed", "exit_code": toolkits.BUILD_FAILED, "cases": {"executed": 0},
                        "output_tail": ["table.c:3: error"]},
                       {"status": "failed", "exit_code": toolkits.FAILED, "cases": {"executed": 1}, "output_tail": ["1 failed"]},
                       {"status": "timed_out"}, None):
            answer = leaf_test_design.trial_answer(design, [result])["compiled"]
            of_one_language.add(sum(1 for entry in answer if entry["language"] == "cpp"))
            for entry in answer:
                if entry["designed"] is False:
                    carried[entry["reason"]] = sorted(key for key in ("edition", "remedy", "shown") if key in entry)
                    shown.update({entry["reason"]: entry["shown"]} if "shown" in entry else {})
                else:
                    unknown.append(entry.get("reason"))
        # What shown holds: what the build or the run said last, and for a run that could not be started its
        # error (nothing was built or run that could have said anything), or what it put out where it gave none.
        self.assertEqual(shown, {"toolchain_not_available": ["cc is not there"],
                                 "build_failed_on_original": ["table.c:3: error"], "not_collected": ["1 failed"]})
        unsaid = leaf_test_design.trial_answer(design, [{"status": "execution_failed", "output_tail": ["sh: cc"]}])["compiled"]
        self.assertEqual([entry["shown"] for entry in unsaid if entry.get("reason") == "toolchain_not_available"], [["sh: cc"]])
        self.assertEqual(unknown, ["timed_out", None])  # the run that did not end, and the one that was not made
        self.assertEqual(of_one_language, {2})  # the leaves no knockout reaches, and the leaves of the run
        there = leaf_test_design.edition_answer(self.ENTRY, {"built": False, "added": [], "shown": "it fails"})
        carried[there["reason"]] = sorted(key for key in ("edition", "remedy", "shown") if key in there)
        self.assertEqual(carried, {
            "no_build_shell": ["remedy"], "knockout_units_missing": ["remedy"],
            "knockout_units_unavailable": ["remedy"],
            "toolchain_not_available": ["remedy", "shown"], "build_failed_on_original": ["remedy", "shown"],
            "not_collected": ["remedy", "shown"], "shell_fails_in_edition": ["edition", "remedy"]})
        described = " ".join(mcp_server.capture_capability_baseline.__doc__.split())
        listed = described[described.index("false with reason ("):].partition("(")[2].partition(")")[0]
        self.assertEqual(sorted(listed.split(", ")), sorted(carried))
        self.assertIn("entries for C/C++, Rust and Go, one for each language and outcome, with its leaves", described)
        self.assertIn(") and remedy, or null where the run was not made or did not end. Of the reasons, "
                      "toolchain_not_available, build_failed_on_original and not_collected come with shown (what the "
                      "build or the run said last; for toolchain_not_available the error of the run that could not be "
                      "started, where it gave one), and shell_fails_in_edition with what was tried in a tree that "
                      "holds what a candidate holds (edition: the files to carry).", described)


NESTED = {**FILES, "lib/table.inc": '#include "more.inc"\n', "lib/more.inc": "0, 1, 2\n"}


class Trial(Edition):
    """A whole trial of the repository as it stands, its checks on this machine, and its record."""

    def trial(self, **settings):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with patch.dict(os.environ, {"NANOLIZE_CHECK_EXECUTOR": "local"}):
            record = check_trial.run(self.root, plan, allow_execution=True,
                                     settings={"state_root": str(self.base / "trial-state"), "run_seconds": 600, **settings})
        return record, plan

    def rounds(self, **more):
        """edition_rounds in a tree that holds what a candidate holds, with the probe of a trial."""
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        probe, = leaf_test_design.trial_probes(plan, self.root)["probes"]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        place = self.base / "edition" / "tree"
        place.parent.mkdir()
        lacking = leaf_test_design._edition_tree(self.root, head, plan, place)
        return leaf_test_design.edition_rounds(place, [probe["check"]], self.root, probe["path"], probe["text"],
                                               **{"lacking": sorted(lacking), "limit": 600, **more}), place


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class SourcesTrialTests(Trial):
    FILES = NESTED

    def test_a_trial_adds_what_the_build_named_round_by_round_and_lists_every_file_to_carry(self):
        record, plan = self.trial()
        entry, = record["designed_tests"]["compiled"]
        self.assertEqual((entry["designed"], entry["reason"], entry["leaves"]), (False, "shell_fails_in_edition", ["sum", "twice"]))
        # One file a round, as the builds named them: the table, then the file the table includes; the third build passed.
        self.assertEqual((entry["edition"]["built"], entry["edition"]["carry"], entry["edition"]["rounds"]),
                         (True, ["lib/table.inc", "lib/more.inc"], 3))
        self.assertIn("Put 2 files of the original under the manifest's carry: lib/more.inc, lib/table.inc. ", entry["remedy"])
        # The receipt's brief of that trial: the language, that a job designs nothing as the manifest stands, and the files.
        brief = check_trial.latest(self.base / "trial-state" / "jobs", self.root.resolve(), plan["git_head"], plan["manifest_sha256"])
        self.assertEqual(brief["designed_tests"], {"compiled": [{
            "language": "cpp", "designed": False, "reason": "shell_fails_in_edition", "leaves": 2, "carry": 2,
            "carry_shown": ["lib/more.inc", "lib/table.inc"]}]})
        # With them carried the same trial says that a job designs for the leaves, and adds nothing.
        self.carrying("lib/table.inc", "lib/more.inc")
        entry, = self.trial()[0]["designed_tests"]["compiled"]
        self.assertEqual((entry["designed"], entry["edition"]["carry"], entry["edition"]["rounds"]), (True, [], 1))

    def test_every_tree_a_trial_or_a_design_builds_in_lies_where_another_machines_checks_read_it(self):
        # A check executor runs a check on another machine: this machine's temporary directory is not there. The
        # stand-in takes the worker's temporary directory away for as long as a check runs, and gives the check one
        # of its own. A tree that was made in the worker's would not be found (a hosted run showed it of a design).
        worker, node = self.base / "worker-tmp", self.base / "node-tmp"
        worker.mkdir()
        node.mkdir()
        real, seen = leaf_test_design.core._run_checks, []

        def elsewhere(root, checks, *more, **named):
            away = worker.with_name("worker-tmp-of-another-machine")
            os.rename(worker, away)
            try:
                with patch.dict(os.environ, {"TMPDIR": str(node)}), patch.object(tempfile, "tempdir", str(node)):
                    seen.append(Path(root))
                    return real(root, checks, *more, **named)
            finally:
                os.rename(away, worker)

        with patch.dict(os.environ, {"TMPDIR": str(worker)}), patch.object(tempfile, "tempdir", str(worker)), \
                patch.object(leaf_test_design.core, "_run_checks", elsewhere):
            record, _ = self.trial()
            entry, = record["designed_tests"]["compiled"]
            self.assertEqual((entry["edition"]["built"], entry["edition"]["carry"]), (True, ["lib/table.inc", "lib/more.inc"]), entry)
            # The trial's trees lie in its own directory, in the state its checks' machines read.
            self.assertTrue(seen and all(str(root).startswith(str(self.base / "trial-state") + os.sep) for root in seen), seen)
            # And a job's design: its second tree lies beside the design's own.
            del seen[:]
            self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
            accepted, rejected, failures, _ = self.design(["sum"])
            self.assertEqual([(item["capability"], item["status"]) for item in failures], [("sum", "shell_fails_in_edition")])
            self.assertIn("the build named lib/table.inc", failures[0]["detail"])
            self.assertTrue(seen and not any(str(root).startswith(str(worker) + os.sep) for root in seen), seen)

    def test_the_rounds_end_at_their_number_and_at_their_time(self):
        found, place = self.rounds(rounds=1)
        self.assertEqual((found["built"], found["reason"], found["added"], found["rounds"]), (None, "rounds", ["lib/table.inc"], 1))
        self.assertTrue((place / "lib" / "table.inc").is_file())
        self.assertFalse((place / "tests").exists())  # the file of the rounds is gone again
        shutil.rmtree(place.parent)
        found, _ = self.rounds(limit=0)
        self.assertEqual((found["built"], found["reason"], found["added"], found["rounds"]), (None, "time_ended", [], 0))

    def test_a_file_the_build_names_that_the_original_does_not_hold_is_not_resolved(self):
        # The source includes a file that a preparation makes and no commit holds: the checkout has it, an export of
        # the commit and the list of the original's files do not.
        self.write({"lib/sum.c": FILES["lib/sum.c"].replace('"table.inc"', '"made.inc"'), ".gitignore": "lib/made.inc\n"}, "a made file")
        (self.root / "lib" / "made.inc").write_text("0, 1, 2\n")
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        found, _ = self.rounds()
        self.assertEqual((found["built"], found["added"], found["rounds"]), (False, [], 1))
        self.assertRegex(found["shown"], r"lib/sum\.c:4: [^;]*made\.inc")


# A library whose build needs a header that the project's preparation makes and no commit holds (the usual shape
# of a project that is configured before it is built).
CONFIGURED = {**FILES, "lib/sum.c": '#include "sum.h"\n#include "config.h"\n\nint sum(int a, int b) {\n    return a + b + ZERO;\n}\n',
              ".gitignore": "lib/config.h\n"}
CONFIGURED.pop("lib/table.inc")
MAKE_CONFIG = [sys.executable, "-B", "-c", "open('lib/config.h', 'w').write('#define ZERO 0\\n')"]


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class PreparedTests(Trial):
    """What the original's preparation left beside the source is no file of the commit and none a manifest carries:
    the tree of the second build is lent it, as the design's own tree is."""
    FILES = CONFIGURED

    def test_a_design_whose_build_needs_what_the_preparation_made_is_designed_for(self):
        subprocess.run(MAKE_CONFIG, cwd=self.root, check=True)
        record = baseline_guard._prepared(self.root, ["lib/config.h"])[0]
        self.assertEqual([(entry["path"], entry["kind"]) for entry in record], [("lib/config.h", "file")])
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        # As a job designs: its tree is lent what the baseline recorded of the preparation, and is told the record.
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        _lend_built(self.root, tree, record)
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        runner = effort_runner.normalize_runner_config({"runner_argv": self.leaf_runner()})

        def design(prepared):
            return leaf_test_design.design_tests(
                tree, base, plan, ["sum"], validate_policy({**POLICY, "strict": False, "budget_seconds": 1200}), None, directory,
                identity, runner, runner, 1, time.time() + 3000, compiled=leaf_test_design.compiled_designs(plan, tree), gpu=False,
                prepared=prepared)
        accepted, rejected, failures, _ = design(record)
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["sum"], [], []))

    def test_a_tree_that_is_lent_nothing_fails_and_the_sentence_names_no_file_to_carry(self):
        # What the build says where the header is not there: no file of the original, so nothing is said to be
        # missing from the manifest.
        subprocess.run(MAKE_CONFIG, cwd=self.root, check=True)
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        record = leaf_test_design.compiled_designs(plan, self.root)["sum"]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        built, status, said = leaf_test_design._edition_probe(self.root, head, plan, record, prepared=None)
        self.assertEqual((built, status), (False, "shell_fails_in_edition"))
        self.assertIn("config.h: No such file or directory", said)
        self.assertIn("Why the build fails there is not known from what it said", said)
        self.assertNotIn("The edition lacks a file", said)
        prepared = baseline_guard._prepared(self.root, ["lib/config.h"])[0]
        self.assertEqual(leaf_test_design._edition_probe(self.root, head, plan, record, prepared=prepared), (True, None, None))

    def test_a_trial_lends_its_candidates_tree_what_its_own_preparation_left(self):
        record, _ = self.trial(prepare_checks=[{"name": "configure", "argv": MAKE_CONFIG}])
        entry, = record["designed_tests"]["compiled"]
        self.assertEqual((entry["designed"], entry["edition"]["built"], entry["edition"]["carry"]), (True, True, []), entry)


@unittest.skipUnless(CMAKE, "needs cmake, ninja or make, and a C and a C++ compiler")
class CmakeTrialTests(Trial):
    FILES = {**CMAKE_FILES, "lib/sum.c": FILES["lib/sum.c"]}
    SHELLS = {"cpp": {"kind": "cmake", "subdirectory": "build/cmake", "targets": ["toy"]}}

    def test_a_file_the_configuration_reads_and_one_a_source_includes_are_found_in_two_rounds(self):
        record, _ = self.trial()
        entry, = record["designed_tests"]["compiled"]
        # The configuration stops at the template; with it there the build stops at the table; the third build passes.
        self.assertEqual((entry["designed"], entry["reason"], entry["edition"]["built"], entry["edition"]["carry"], entry["edition"]["rounds"]),
                         (False, "shell_fails_in_edition", True, ["lib/toy.pc.in", "lib/table.inc"], 3))


# The same project where the build files name one of the two source files: lib/twice.c is source of the leaf
# `twice` that the configured build never compiles (as the back end of a device is in a build without it).
PARTIAL = "".join(line + "\n" for line in LISTS.replace(' "${TOP}/lib/twice.c"', "").splitlines() if "configure_file" not in line)


@unittest.skipUnless(CMAKE, "no cmake, no build tool or no C and C++ compiler on PATH")
class CmakeSettledTests(Trial):
    """What the first build of a tree settles under a CMake shell: before it, nothing says which source files
    the configured build compiles, and every source file of a leaf counts; after it, a leaf of which the build
    compiles nothing is one no knockout reaches, for the design that built and for a trial before Submit."""
    FILES = {**CMAKE_FILES, "build/cmake/CMakeLists.txt": PARTIAL}
    SHELLS = {"cpp": {"kind": "cmake", "subdirectory": "build/cmake", "targets": ["toy"]}}

    def test_a_leaf_of_which_the_build_compiles_nothing_leaves_the_design_after_its_first_build(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}, "twice": {"test_twice.cpp": SUM_TEST}})
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        # Nothing was built: the shell cannot say it, and both leaves are leaves a design asks.
        self.assertEqual(leaf_test_design.compiled_unreached(plan, self.root), {})
        self.assertEqual(sorted(leaf_test_design.compiled_designs(plan, self.root)), ["sum", "twice"])
        settled = {}
        accepted, rejected, failures, _ = self.design(["sum", "twice"], unreached=settled)
        self.assertEqual(([test["capability"] for test in accepted], rejected), (["sum"], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("twice", "knockout_units_missing")])
        self.assertIn("it owns source of cpp (lib/twice.c), and the job's build shell builds none of those files by itself",
                      failures[0]["detail"])
        self.assertEqual(sorted(self.sessions()), ["sum"])  # no designer was started for the other
        self.assertEqual({leaf: (entry["language"], entry["reason"], entry["files"], entry["asked_with_the_one_command"])
                          for leaf, entry in settled.items()}, {"twice": ("cpp", "knockout_units_missing", ["lib/twice.c"], False)})
        self.assertEqual(settled["twice"]["detail"], failures[0]["detail"])
        # The design's tree was built, and there the shell says it now.
        self.assertEqual(sorted(leaf_test_design.compiled_unreached(self.planned, self.tree)), ["twice"])
        self.assertEqual(sorted(leaf_test_design.compiled_designs(self.planned, self.tree)), ["sum"])

    def test_a_trial_says_it_before_submit(self):
        record, _ = self.trial()
        found = {tuple(entry["leaves"]): entry for entry in record["designed_tests"]["compiled"]}
        self.assertEqual(sorted(found), [("sum",), ("twice",)])
        self.assertEqual((found["sum",]["designed"], found["sum",]["edition"]["built"], found["sum",]["edition"]["carry"]), (True, True, []))
        self.assertEqual((found["twice",]["designed"], found["twice",]["reason"]), (False, "knockout_units_missing"))
        self.assertIn("it owns source of cpp (lib/twice.c), and the job's build shell builds none of those files by itself",
                      found["twice",]["remedy"])


RUST_READS = ("/// Adds.\npub fn add(a: i64, b: i64) -> i64 {\n"
              '    a + b + include_str!("../data/zero.txt").trim().parse::<i64>().unwrap()\n}\n')
GO_EMBEDS = ('package calc\n\nimport _ "embed"\n\n//go:embed zero.txt\nvar zero string\n\n'
             "// Add adds.\nfunc Add(a, b int) int {\n\treturn a + b + len(zero) - 2\n}\n")


class Reading:
    """A crate or a module whose source reads a file that no capability owns: with it carried, and without."""

    def reads(self, files, *carry):
        if files:
            self.write(files, "a source file that reads a file nobody owns")
        self.manifest = build_agent_knowledge(self.root, {**self.raw, **({"carry": list(carry)} if carry else {})})["manifest"]


@unittest.skipUnless(CARGO, "no cargo, rustc and cc on PATH")
class RustEditionTests(Reading, RustProject):
    def test_a_crate_is_designed_for_though_nothing_carries_its_manifest(self):
        # No capability owns Cargo.toml and the manifest carries nothing: it is a file an author writes, and the
        # tree of the second run holds it as the original has it.
        self.wrote({"add": {"test_add.rs": RUST_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["add"], [], []))

    def test_a_file_a_crates_source_includes_and_nobody_owns_ends_the_design_with_its_name_and_carried_it_designs(self):
        self.reads({"src/add.rs": RUST_READS, "data/zero.txt": "0\n"})
        self.wrote({"add": {"test_add.rs": RUST_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("add", "shell_fails_in_edition")])
        self.assertIn("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                      "build named data/zero.txt. ", failures[0]["detail"])
        self.assertEqual(self.told(), [])
        self.reads({}, "data/zero.txt")
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["add"], [], []))


@unittest.skipUnless(GO, "no go on PATH")
class GoEditionTests(Reading, GoProject):
    def test_a_module_is_designed_for_with_nothing_carried(self):
        self.wrote({"add": {"add_test.go": GO_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["add"], [], []))

    def test_a_file_a_package_embeds_and_nobody_owns_ends_the_design_with_its_name_and_carried_it_designs(self):
        self.reads({"calc/add.go": GO_EMBEDS, "calc/zero.txt": "0\n"})
        self.wrote({"add": {"add_test.go": GO_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("add", "shell_fails_in_edition")])
        self.assertIn("The edition lacks a file that the build needs: of the original's files that are not in that tree the "
                      "build named calc/zero.txt. ", failures[0]["detail"])
        self.assertEqual(self.told(), [])
        self.reads({}, "calc/zero.txt")
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual(([test["capability"] for test in accepted], rejected, failures), (["add"], [], []))


if __name__ == "__main__":
    unittest.main()
