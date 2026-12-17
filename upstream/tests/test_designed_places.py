# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where designed tests stand in a project whose own configuration of its test runner collects no file under
tests/nanolize_contracts/: the places that are tried, the run that decides, what a leaf without a place is
told, what a trial says before a job is submitted, and that a project which collects the usual directory is
what it was. With the stand-in for node of test_vitest_design, which runs a file only under the prefix the
project's ``vitest.include`` names."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_design_calls_job as calls  # by the module, as the fixture below: their own tests are not run again here
from test_leaf_test_validity import POLICY
import test_vitest_design as fixture  # its class by the module, so that its own tests are not run again here
from test_vitest_design import FOLDER, GOOD, RUNNER

from nanolize import (check_trial, design_static, design_static_es, execution, job_tools, leaf_assignment, leaf_test_design,
                      own_release_watch, rewrite, verification)
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import invoke, read_state
from nanolize.strategies import advice
from nanolize.repository import classify, collect_snapshot
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

USUAL = "tests/nanolize_contracts/"
# A stand-in for node with vitest that takes the file it is given as vitest does: as a part of a path, over the
# test files the project's configuration collects (those below the prefix of vitest.include). It runs every
# file whose path holds the word, and reports one passing case for each.
FILTERING = """#!%s -B
import os, sys
arguments = sys.argv[1:]
given = next(word for word in arguments if word.endswith(".test.ts"))
report = next(word.split("=", 1)[1] for word in arguments if word.startswith("--outputFile="))
prefix = open("vitest.include").read().split()[0]
collected = sorted(path for path in (os.path.join(folder, name)[2:] for folder, _, names in os.walk(".") for name in names)
                   if path.endswith(".test.ts") and path.startswith(prefix))
chosen = [path for path in collected if given in path]
with open(report, "w") as stream:
    stream.write("<testsuites>" + "".join('<testsuite name="%%s"><testcase classname="%%s" name="t"></testcase></testsuite>'
                                          %% (path, path) for path in chosen) + "</testsuites>")
if not chosen:
    print("No test files found, exiting with code 1")
sys.exit(0 if chosen else 1)
""" % sys.executable
# The designer's file as it is written two directories below src: the same test, the project's module by its
# path from there.
BESIDE = GOOD.replace("../../../src/extra.js", "../../extra.js")
FILES = {"good": {"table.test.ts": GOOD}, "beside": {"table.test.ts": BESIDE},
         # Beside the source too, with a file that does not pass on the original.
         "corrected": {"table.test.ts": BESIDE, "fails.test.ts": BESIDE.replace("expect(200).toBe(200)", "expect(200).toBe(404)")}}
WEAK = [sys.executable, "-B", "-c"]


class PlaceRuleTests(unittest.TestCase):
    """places: which directories are tried for a leaf, and in which order. Nothing is run."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name).resolve()
        for name in ("src/domain/a.ts", "src/domain/a.test.ts", "src/domain/deep/b.ts", "src/other/c.ts", "spec/unit/a.spec.ts",
                     "spec/support/helper.ts", "tests/a.test.ts", "node_modules/pkg/x.test.ts", "lib/z.test.ts",
                     # A directory of the designed tests' name that the repository has of its own, with its own files.
                     "own/x.ts", "own/x.test.ts", "own/nanolize_contracts/leaf/old.test.ts", "own/nanolize_contracts/util.ts",
                     # Directories named like words of a command: the runner's own, an option's value, a script.
                     "run/r.test.ts", "notes/readme.md"):
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text("")
        (self.tree / "linked").symlink_to(self.tree / "lib")

    def places(self, checks, files=("src/domain/a.ts",), leaf="leaf", sealed=()):
        plan = {"checks": {"retained": checks}, "capabilities": [{"id": "leaf", "files": list(files)},
                                                                 {"id": "other", "files": ["src/other/c.ts"]}],
                "manifest": {"checks": [{"name": "designed-%d" % number, "role": "contract", "test_nodes": [path]}
                                        for number, path in enumerate(sealed)]}}
        return leaf_test_design.places(plan, leaf, self.tree, "node")

    def test_a_leaf_is_offered_its_checks_test_files_then_its_source_then_the_other_checks(self):
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run"]
        own = {"name": "own", "capabilities": ["leaf"], "argv": [*vitest, "spec/unit/a.spec.ts", "--reporter=junit"]}
        other = {"name": "other", "capabilities": ["other"], "argv": [*vitest, "lib/z.test.ts"]}
        # The leaf's own check first, though the plan lists the other one before it; then its source; then the other.
        self.assertEqual(self.places([other, own]), ["spec/unit/nanolize_contracts/", "src/domain/nanolize_contracts/",
                                                     "lib/nanolize_contracts/"])
        self.assertEqual(self.places([other, own], leaf="other"),
                         ["lib/nanolize_contracts/", "src/other/nanolize_contracts/", "spec/unit/nanolize_contracts/"])
        # A check's order: the words of its command, its inputs, its test nodes; a place is listed once.
        wide = {"name": "wide", "capabilities": ["leaf"], "argv": [*vitest, "lib/z.test.ts"],
                "inputs": ["spec/unit/a.spec.ts", "lib/z.test.ts"], "test_nodes": ["src/domain/a.test.ts::case"]}
        self.assertEqual(self.places([wide]), ["lib/nanolize_contracts/", "spec/unit/nanolize_contracts/",
                                               "src/domain/nanolize_contracts/"])
        # A test node names its file before the case, in pytest's form or in vitest's.
        for node in ("lib/z.test.ts::suite::case", "lib/z.test.ts > suite > case"):
            self.assertEqual(self.places([{"name": "nodes", "capabilities": ["leaf"], "argv": vitest, "test_nodes": [node]}],
                                         files=()), ["lib/nanolize_contracts/"])
        # No more than MAX_PLACES, the first ones.
        self.assertEqual(leaf_test_design.MAX_PLACES, 3)
        self.assertEqual(self.places([wide], files=("src/other/c.ts", "src/domain/deep/b.ts")),
                         ["lib/nanolize_contracts/", "spec/unit/nanolize_contracts/", "src/domain/nanolize_contracts/"])
        # A leaf without a check: beside its source files, in the plan's order of them, each directory once.
        self.assertEqual(self.places([], files=("src/domain/deep/b.ts", "src/domain/a.ts", "src/domain/deep/b.ts", "data.json")),
                         ["src/domain/deep/nanolize_contracts/", "src/domain/nanolize_contracts/"])

    def test_only_a_test_file_or_a_directory_of_the_command_gives_a_place(self):
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run"]

        def of(**check):
            return self.places([{"name": "own", "capabilities": ["leaf"], "argv": vitest, **check}], files=())
        # A directory of tests the command names behind the runner's file is one; a directory or a helper among
        # the inputs is none.
        self.assertEqual(of(argv=[*vitest, "spec/unit", "--dir", "src/domain/"]),
                         ["spec/unit/nanolize_contracts/", "src/domain/nanolize_contracts/"])
        self.assertEqual(of(inputs=["spec/unit", "spec/support/helper.ts", "notes/readme.md"]), [])
        # A word of the command that happens to name a directory is none: the runner's own word (run/ holds a
        # test file), a directory in which no test file lies, a word before the runner's file, and any word of
        # a command that starts no runner of designed files (npm's script, a program of the project's).
        self.assertEqual(of(argv=[*vitest, "lib/z.test.ts"]), ["lib/nanolize_contracts/"])
        self.assertEqual(of(argv=vitest), [])
        self.assertEqual(of(argv=[*vitest, "notes"]), [])
        self.assertEqual(of(argv=["node", "--require", "spec/unit", *vitest[1:]]), [])
        self.assertEqual(of(argv=["npm", "run", "spec"]), [])
        self.assertEqual(of(argv=["node", "tools/all.mjs", "spec/unit"]), [])
        self.assertEqual(of(argv=["npx", "vitest", "run", "spec/unit"]), ["spec/unit/nanolize_contracts/"])  # through a launcher
        # The usual directory is tried before any of these and is none of them; neither is a path outside the
        # tree, one that is not there, the tree itself, one under a dependency directory, one that passes a
        # link, or one inside a directory of designed tests.
        self.assertEqual(of(argv=[*vitest, "tests/a.test.ts"]), [])
        for word in ("../outside/a.test.ts", str(self.tree / "lib/z.test.ts"), "src/gone/a.test.ts", ".",
                     "node_modules/pkg/x.test.ts", "linked/z.test.ts", "own/nanolize_contracts/leaf/old.test.ts",
                     "--config=lib/z.test.ts",
                     # A word no path can be asked of (a program's text behind -e, longer than a name may be).
                     "import {x} from './src/" + "y" * 300 + ".test.ts'; console.log(x)", "src/" + "d" * 300):
            with self.subTest(word=word):
                self.assertEqual(of(argv=[*vitest, word]), [])
        # The interpreter's own file is no place: the words after it are.
        self.assertEqual(of(argv=["lib/z.test.ts", "lib/z.test.ts"]), ["lib/nanolize_contracts/"])

    def test_a_directory_of_the_name_that_the_repository_has_of_its_own_is_no_place(self):
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run"]
        own = [{"name": "own", "capabilities": ["leaf"], "argv": [*vitest, "own/x.test.ts"]}]
        # own/nanolize_contracts/ holds a test and a source file of the repository's: nothing is written into it,
        # so the leaf's next place is the first that is offered.
        self.assertEqual(self.places(own, files=("own/x.ts", "src/domain/a.ts")), ["src/domain/nanolize_contracts/"])
        # Not where one of its files is a designed file of the plan and another is not.
        self.assertEqual(self.places(own, files=("own/x.ts",), sealed=["own/nanolize_contracts/leaf/old.test.ts"]), [])
        # A directory that holds designed files of the plan alone is what an earlier design of the job left: a place.
        (self.tree / "own/nanolize_contracts/util.ts").unlink()
        self.assertEqual(self.places(own, files=("own/x.ts",), sealed=["own/nanolize_contracts/leaf/old.test.ts"]),
                         ["own/nanolize_contracts/"])
        self.assertEqual(self.places(own, files=("own/x.ts",)), [])
        # Neither a file nor a link of that name (though it leads to an empty directory), and an empty directory is free.
        (self.tree / "empty").mkdir()
        for made in (lambda path: path.write_text(""), lambda path: path.symlink_to(self.tree / "empty"), lambda path: path.mkdir()):
            at = self.tree / "lib/nanolize_contracts"
            made(at)
            with self.subTest(kind=at.is_symlink() or at.is_dir()):
                self.assertEqual(self.places([{"name": "own", "capabilities": ["leaf"], "argv": [*vitest, "lib/z.test.ts"]}], files=()),
                                 ["lib/nanolize_contracts/"] if at.is_dir() and not at.is_symlink() else [])
            at.rmdir() if at.is_dir() and not at.is_symlink() else at.unlink()

    def test_a_design_of_jest_files_looks_for_no_other_place(self):
        # Jest is told the directory and the pattern by the command: where its file is not collected the
        # failure is what it was, for every leaf, and no other place is asked for.
        jest = {"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots", "tests/nanolize_contracts",
                         "--testMatch", "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"]}
        path = USUAL + "nanolize_probe/collected.test.js"
        ran = []

        def not_collected(tree, template, lent=(), place=USUAL, jest=False, until=None):
            ran.append((place, "--testRegex" in template["argv"], jest))
            return False, "the run reported no test of it (exit status 1)", False, path, False
        with patch.object(leaf_test_design, "_ran", not_collected), \
                patch.object(leaf_test_design, "places", side_effect=AssertionError("another place was looked for")):
            reasons, template, placed = leaf_test_design._uncollected(self.tree, jest, (), {"checks": {"retained": []}}, ["one", "two"])
        self.assertEqual((template, placed, ran), (jest, {}, [(USUAL, False, True), (USUAL, True, True)]))
        self.assertEqual(reasons["one"], reasons["two"])
        self.assertEqual(reasons["one"], (
            "No test is designed: a file with one passing test at " + path + ", run with the command for one designed test "
            "file, did not pass; the run reported no test of it (exit status 1): the project's configuration of the runner "
            "collects test files by patterns that leave tests/nanolize_contracts/ out, or the runner did not start. Give "
            "check_validation test_template a command that runs a file of that directory (Jest takes the directory and the "
            "pattern of its test files from the command, after the file: --roots tests/nanolize_contracts with --testMatch "
            "or --testRegex for the files below it, and beside it a --roots for each root of the project's own "
            "configuration where its setup finds the project's modules by their names), or turn the design off with "
            "check_validation design false."))
        # And a design of pytest files makes no such run at all: pytest runs the file it is given.
        self.assertEqual(leaf_test_design.designed_for({"argv": [sys.executable, "-m", "pytest", "{test_file}"]}), "python")
        self.assertEqual(leaf_test_design.PLACED_BY_CONFIGURATION, ("vitest",))

    def test_no_run_is_made_once_the_rounds_may_not_start_and_none_runs_past_that_time(self):
        vitest = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                           "--outputFile={junit_path}"], "timeout": 600}
        plan = {"checks": {"retained": []}, "manifest": {"checks": []},
                "capabilities": [{"id": "one", "files": ["src/domain/a.ts"]}, {"id": "two", "files": ["src/other/c.ts"]}]}
        no = "the run reported no test of it (exit status 1)"

        def settled(until, outcomes):
            """What the step says of the two leaves, and the runs it made, where each place's run ends as ``outcomes`` say:
            (collected, cut short, how long it takes)."""
            ran, clock = [], [1000.0]

            def run(tree, template, lent=(), place=USUAL, jest=False, until=None):
                passed, cut, took = outcomes.get(place, (False, False, 0))
                ran.append(place)
                clock[0] += took
                return passed, None if passed else no, passed, place + "x.test.ts", cut
            with patch.object(leaf_test_design, "_ran", run), patch.object(leaf_test_design.time, "time", lambda: clock[0]):
                unplaced, _, placed = leaf_test_design._uncollected(self.tree, vitest, (), plan, ["one", "two"], until)
            return sorted(unplaced), placed, ran
        a, b = "src/domain/nanolize_contracts/", "src/other/nanolize_contracts/"
        # With time: every place is run, the first leaf has none and the second has its own.
        self.assertEqual(settled(2000.0, {b: (True, False, 0)}), (["one"], {"two": b}, [USUAL, a, b]))
        self.assertEqual(settled(None, {b: (True, False, 0)}), (["one"], {"two": b}, [USUAL, a, b]))
        # The time is over after the first leaf's run: the second leaf's place is not run, and nothing is said of
        # that leaf (the design records that no round started for it).
        self.assertEqual(settled(1050.0, {a: (False, False, 60), b: (True, False, 0)}), (["one"], {}, [USUAL, a]))
        # It is over before any further place: nothing is said of either leaf.
        self.assertEqual(settled(1050.0, {USUAL: (False, False, 60)}), ([], {}, [USUAL]))
        # A run the time cut short says nothing of its place: not that the usual one is not collected (no other
        # place is run then, whatever the clock says), and not that a leaf has none.
        self.assertEqual(settled(1050.0, {USUAL: (False, True, 50)}), ([], {}, [USUAL]))
        self.assertEqual(settled(2000.0, {USUAL: (False, True, 0), b: (True, False, 0)}), ([], {}, [USUAL]))
        self.assertEqual(settled(1050.0, {a: (False, True, 10), b: (True, False, 0)}), ([], {}, [USUAL, a]))
        # So for a design of Jest files: a first run that was cut short is no file that is not collected, and the
        # run with Jest's other word is not made after it.
        jest = {"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots", "tests/nanolize_contracts",
                         "--testMatch", "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"]}
        for cut, failed, runs in ((True, [], 1), (False, ["one", "two"], 2)):
            made = []

            def run(tree, template, lent=(), place=USUAL, jest=False, until=None, cut=cut):
                made.append(place)
                return False, no, False, USUAL + "nanolize_probe/collected.test.js", cut
            with patch.object(leaf_test_design, "_ran", run):
                unplaced, _, placed = leaf_test_design._uncollected(self.tree, jest, (), plan, ["one", "two"], 2000.0)
            self.assertEqual((sorted(unplaced), placed, len(made)), (failed, {}, runs))
        # The run itself: its time limit is what is left until then, where that is less than the command's own,
        # and it was cut short where it ended at such a limit.
        limits = []

        def checks(root, given, *rest):
            limits.append(given[0]["timeout"])
            return [{"name": given[0]["name"], "status": status, "exit_code": None}]
        with patch.object(verification, "_run_checks", checks):
            for until, status, limit, cut in ((None, "timed_out", 600, False), (float("inf"), "timed_out", 600, False),
                                              (leaf_test_design.time.time() + 40, "timed_out", 40, True),
                                              (leaf_test_design.time.time() + 40, "failed", 40, False),
                                              (leaf_test_design.time.time() + 4000, "timed_out", 600, False),
                                              (leaf_test_design.time.time() - 5, "timed_out", 1, True)):
                result = leaf_test_design._ran(self.tree, vitest, (), "lib/nanolize_contracts/", until=until)
                self.assertEqual((result[0], result[4]), (False, cut), (until, status))
                self.assertLessEqual(abs(limits[-1] - limit), 2, (until, status))
        self.assertFalse((self.tree / "lib/nanolize_contracts").exists())

    def test_a_designed_file_is_known_by_the_directory_it_stands_in(self):
        for path, place in (("tests/nanolize_contracts/leaf/a.test.ts", USUAL), ("src/domain/nanolize_contracts/leaf/a.test.ts",
                                                                                 "src/domain/nanolize_contracts/"),
                            ("nanolize_contracts/leaf/a.test.ts", "nanolize_contracts/"), ("src/nanolize_contracts", None),
                            ("src/domain/a.test.ts", None), ("src/nanolize_contracts_old/leaf/a.test.ts", None)):
            with self.subTest(path=path):
                self.assertEqual(leaf_assignment.designed_place(path), place)
        self.assertEqual(leaf_test_design._directory("leaf"), USUAL + "leaf/")
        self.assertEqual(leaf_test_design._directory("leaf", "src/nanolize_contracts/"), "src/nanolize_contracts/leaf/")
        # The contract checks' own files, wherever the design put them: no other check that names their directory
        # is given them (leaf_assignment.static_evidence).
        plan = {"manifest": {"checks": [
            {"name": "placed", "role": "contract", "test_nodes": ["src/domain/nanolize_contracts/leaf/a.test.ts"]},
            {"name": "usual", "role": "contract", "test_nodes": [USUAL + "leaf/b.test.ts"]},
            {"name": "own", "role": "contract", "test_nodes": ["src/domain/a.test.ts"]},
            {"name": "original", "role": "original", "test_nodes": ["src/domain/nanolize_contracts/leaf/c.test.ts"]}]}}
        self.assertEqual(leaf_assignment._designed(plan), {"src/domain/nanolize_contracts/leaf/a.test.ts": {"placed"},
                                                           USUAL + "leaf/b.test.ts": {"usual"}})

    def test_a_file_is_a_designed_test_by_its_check_and_no_reader_goes_by_the_directory_s_name(self):
        placed, helper = "src/domain/nanolize_contracts/leaf/a.test.ts", "src/domain/nanolize_contracts/leaf/helper.ts"
        plan = {"manifest": {"checks": [
            {"name": "placed", "role": "contract", "test_nodes": [placed + "::case"]},
            {"name": "usual", "role": "contract", "test_nodes": [USUAL + "leaf/b.test.ts"]},
            {"name": "recovered", "role": "contract", "test_nodes": ["tests/test_nanolize_recovered_x.py"]},
            {"name": "own", "role": "contract", "test_nodes": ["src/domain/a.test.ts"]},
            # A project's own check that names a test in a directory of the name the repository has of its own.
            {"name": "original", "role": "original", "test_nodes": ["own/nanolize_contracts/leaf/old.test.ts"]}]}}
        self.assertEqual(leaf_assignment.designed_files(plan), {placed, USUAL + "leaf/b.test.ts"})
        self.assertEqual(leaf_assignment.designed_places(plan), ["src/domain/nanolize_contracts/", USUAL])
        self.assertEqual(leaf_assignment.designed_places({"manifest": {"checks": plan["manifest"]["checks"][2:]}}), [])
        # The watch of what reads an installed copy of the project: it is told the usual directory alone, as it
        # was, whatever its check names, and where two runs are compared a file below another directory of the
        # name is a file of the tree like any other: the designed file (the same in both runs), an author's
        # file beside it, an author's or the repository's own file below any directory of the name.
        watch = own_release_watch.Watch(self.tree, [], 0, {})
        self.addCleanup(shutil.rmtree, watch.directory, True)
        self.assertEqual(json.loads(watch.environment[own_release_watch.VARIABLE])["apart"], [str(self.tree / "tests/nanolize_contracts")])
        with patch.object(own_release_watch, "Watch", lambda *given: given), \
                patch.object(own_release_watch.dependencies, "of_check", lambda check, lent: [("node_modules", "/lent")]), \
                patch.object(own_release_watch.dependencies, "releases", lambda entries: [{"path": "node_modules", "entry": "core"}]):
            begun = own_release_watch.begin(self.tree, {"name": "placed", "argv": ["node"], "inputs": [placed]}, {})
        self.assertEqual(len(begun), 5)  # the tree, the releases, how many more, the environment, where an install is lent
        for file in (placed, helper, "src/a/nanolize_contracts/evil.ts", "own/nanolize_contracts/util.ts", "src/domain/a.ts"):
            with self.subTest(file=file):
                self.assertEqual(own_release_watch._stood([file, ["own-pkg"], [":"]]), (file, ("own-pkg",), (":",)))
        self.assertIsNone(own_release_watch._stood([USUAL + "leaf/a.test.ts", [], []]))


class IntegrationTests(unittest.TestCase):
    """rewrite.integrate: a directory in which a designed test of the plan stands is the verifier's whole."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.designed = "src/other/nanolize_contracts/o/o.test.ts"
        self.original = {"src/other/o.ts": "export const o = () => 1;\n", self.designed: "// the job's own test\n",
                         "own/nanolize_contracts/util.ts": "export const u = 1;\n"}
        self.write(self.base / "candidate", self.original)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.base / "candidate", check=True, capture_output=True)

    @staticmethod
    def write(root, files):
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)

    def integrate(self, files, **named):
        workspace, candidate = self.base / "workspace", self.base / "candidate"
        shutil.rmtree(workspace, ignore_errors=True)
        self.write(workspace, {"src/other/o.ts": "export const o = () => 2;\n", **files})
        result = rewrite.integrate(workspace, candidate, [self.designed], **named)
        return sorted(path.relative_to(candidate).as_posix() for path in candidate.rglob("*")
                      if path.is_file() and ".git" not in path.parts), result

    def test_an_author_s_file_in_a_directory_of_the_plan_s_designed_tests_is_refused_in_words_of_its_own(self):
        place = ["src/other/nanolize_contracts/"]
        for file in ("src/other/nanolize_contracts/o/helper.ts", "src/other/nanolize_contracts/setup.ts",
                     "src/other/nanolize_contracts/deep/er/x.json"):
            with self.subTest(file=file), self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
                self.integrate({file: "export const h = 2;\n"}, designed=place)
            self.assertEqual(refused.exception.reasons, {"designed_tests_place": [file]})
            self.assertIn("files in or below a directory that holds tests the job itself designed for its checks (the "
                          "directory is the verifier's whole: every candidate holds what the job put there, unchanged, and "
                          "nothing an author writes lies in it or below it); move what you wrote to a path of the project's "
                          "own, outside that directory: " + file, str(refused.exception))
        # Nothing of a refused output was written, and the job's own file is as it was.
        self.assertEqual((self.base / "candidate" / self.designed).read_text(), self.original[self.designed])
        self.assertEqual((self.base / "candidate/src/other/o.ts").read_text(), self.original["src/other/o.ts"])
        # A test by its name there is refused as a test, as it was; the designed file's own path too.
        for file in ("src/other/nanolize_contracts/o/x.test.ts", self.designed):
            with self.subTest(file=file), self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
                self.integrate({file: "x\n"}, designed=place)
            self.assertEqual(refused.exception.reasons, {"verifier_owned": [file]})

    def test_a_directory_that_only_has_the_name_is_like_any_other(self):
        # An author's own directory of the name, and the repository's own one, where no designed file of the plan
        # stands: their files are the candidate's, with or without a place of designed tests elsewhere.
        files = {"src/a/nanolize_contracts/mine.ts": "export const m = 3;\n", "own/nanolize_contracts/util.ts": "export const u = 2;\n"}
        for named in ({}, {"designed": ["src/other/nanolize_contracts/"]}, {"designed": [USUAL]}):
            with self.subTest(named=named):
                held, _ = self.integrate(files, **named)
                self.assertEqual(held, ["own/nanolize_contracts/util.ts", "src/a/nanolize_contracts/mine.ts", self.designed,
                                        "src/other/o.ts"])
                self.assertEqual((self.base / "candidate/own/nanolize_contracts/util.ts").read_text(), "export const u = 2;\n")
                self.assertEqual((self.base / "candidate" / self.designed).read_text(), self.original[self.designed])
        # Under the usual directory a file is refused as a test, as it always was, whether or not it is named a place.
        for named in ({}, {"designed": [USUAL]}):
            with self.subTest(usual=named), self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
                self.integrate({USUAL + "o/helper.ts": "x\n"}, **named)
            self.assertEqual(refused.exception.reasons, {"verifier_owned": [USUAL + "o/helper.ts"]})


class PlacedDesignTests(unittest.TestCase):
    """design_tests in a project whose runner collects no file under the usual directory."""

    def setUp(self):
        fixture.VitestDesignTests.setUp(self)
        (self.root.parent / "runner.py").write_text(RUNNER % {"files": FILES, "script": design_static.SCRIPT,
                                                              "checker": design_static_es.SCRIPT,
                                                              "names": leaf_test_design.EXTERNAL_NAMES_FILE})
        # The runs a design makes before any designer is asked, in order: the file each one's command names.
        self.ran = []
        run = verification._run_checks

        def recorded(root, checks, *given, **named):
            self.ran.extend(word for check in checks for word in check["argv"] if word.endswith("nanolize_probe/collected.test.ts"))
            return run(root, checks, *given, **named)
        patched = patch.object(verification, "_run_checks", recorded)
        patched.start()
        self.addCleanup(patched.stop)

    design, commit, told = fixture.VitestDesignTests.design, fixture.VitestDesignTests.commit, fixture.VitestDesignTests.told

    def runs(self):
        return list(self.ran)

    def placed(self, mode, targets=("extra",), **fields):
        found = {}
        design = leaf_test_design.design_tests
        with patch.object(leaf_test_design, "design_tests", lambda *given, **named: design(*given, **named, placed=found)):
            return (*self.design(mode, targets, **fields), found)

    def test_the_files_of_a_leaf_stand_beside_its_source_where_the_usual_directory_is_not_collected(self):
        self.commit({"vitest.include": "src/\n"})
        accepted, rejected, failures, _, found = self.placed("beside")
        self.assertEqual((rejected, failures, found), ([], [], {"extra": "src/nanolize_contracts/"}))
        path = "src/nanolize_contracts/extra/table.test.ts"
        self.assertEqual([(test["path"], test["names"], test["capability"]) for test in accepted],
                         [(path, ["table > holds ok"], "extra")])
        check = accepted[0]["check"]
        self.assertEqual((check["argv"][3], check["test_nodes"], check["inputs"], check["role"], check["capabilities"]),
                         (path, [path], [path], "contract", ["extra"]))
        # Its designer was told that directory, and wrote there.
        self.assertEqual(self.told()[0]["payload"]["directory"], "src/nanolize_contracts/extra/")
        # The first run was made at the usual place, the second at the leaf's own, and no third.
        self.assertEqual(self.runs(), [USUAL + "nanolize_probe/collected.test.ts",
                                       "src/nanolize_contracts/nanolize_probe/collected.test.ts"])
        # Nothing of the first runs stays, and the tree holds the accepted file alone.
        self.assertFalse((self.tree / "tests").exists())
        self.assertEqual(sorted(item.name for item in (self.tree / "src/nanolize_contracts").iterdir()), ["extra"])
        # The file is a test file by the rules that hold for every test of the project, wherever it lies: a
        # test in the snapshot (what a seal freezes as the verifier's: rewrite.protected_files), named to no
        # author, no capability's source, and left out of the size that is measured.
        files = collect_snapshot(self.tree)["files"]
        self.assertEqual((files[path]["kind"], classify(path)), ("test", "test"))
        self.assertEqual(rewrite.verifier_paths([path, "package.json"], files), ["package.json"])
        plan = plan_capabilities(self.tree, leaf_test_design._with_tests(self.manifest, accepted, self.tree), excluded=[])
        self.assertIn(path, plan["size_measurement"]["excluded_files"])
        self.assertNotIn(path, plan["inventory"])
        self.assertFalse(any(path in (node.get("files") or ()) for node in plan["capabilities"]))
        self.assertEqual(leaf_assignment._designed(plan), {path: {check["name"]}})

    def test_a_file_at_the_usual_path_is_refused_for_a_leaf_that_stands_elsewhere(self):
        # The designer writes where it is told; the gate holds a file to the leaf's own directory, so the file
        # the same answer would have given in the usual directory is no file of this leaf.
        self.commit({"vitest.include": "src/\n"})
        (self.root.parent / "runner.py").write_text(
            RUNNER.replace('payload["directory"] + name', '"%sextra/" + name' % USUAL).replace(
                'os.makedirs(payload["directory"]', 'os.makedirs("%sextra/"' % USUAL)
            % {"files": FILES, "script": design_static.SCRIPT, "checker": design_static_es.SCRIPT,
               "names": leaf_test_design.EXTERNAL_NAMES_FILE})
        accepted, rejected, _, _, found = self.placed("good")
        self.assertEqual((accepted, found), ([], {"extra": "src/nanolize_contracts/"}))
        self.assertEqual([(item["path"], item["reasons"][0]) for item in rejected], [(FOLDER + "table.test.ts", "no_content")])

    def test_a_leaf_that_stands_elsewhere_has_its_program_and_its_refused_files_there(self):
        # What a design of vitest files does for every leaf holds in the leaf's own directory: the program its
        # designer runs on its drafts is told that directory (a file there passes its rule on a file's path),
        # and a leaf that has its valid test is asked to correct its refused file where a round is left, starting
        # from the file as it stood there.
        self.commit({"vitest.include": "src/\n"})
        accepted, _, _, _, found = self.placed("corrected", rounds=2)
        place = "src/nanolize_contracts/extra/"
        self.assertEqual((found, [test["path"] for test in accepted]), ({"extra": "src/nanolize_contracts/"}, [place + "table.test.ts"]))
        first, second = self.told()[:2]
        self.assertEqual(first["checked"][:-1], [place + "fails.test.ts: passes the rules before a run",
                                                 place + "table.test.ts: passes the rules before a run"])
        self.assertNotIn("earlier_files", first["payload"])
        self.assertEqual((second["payload"]["wanted"], second["payload"]["earlier_files"]), ("rework", [place + "fails.test.ts"]))

    def test_the_test_file_of_a_leaf_s_own_check_comes_before_its_source(self):
        # Both directories are collected ("s": spec/ and src/, not tests/): the one beside the test file that the
        # leaf's retained check names is taken, and the one beside its source is not tried.
        self.commit({"vitest.include": "s\n", "spec/extra.test.ts": GOOD})
        self.raw["checks"].append({"name": "extra-spec", "capabilities": ["extra"], "compare": "exit",
                                   "argv": [str(self.node), "vitest.mjs", "run", "spec/extra.test.ts", "--reporter=junit",
                                            "--outputFile={junit_path}"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        accepted, _, failures, _, found = self.placed("beside")
        self.assertEqual((found, failures), ({"extra": "spec/nanolize_contracts/"}, []))
        self.assertEqual([test["path"] for test in accepted], ["spec/nanolize_contracts/extra/table.test.ts"])
        self.assertEqual(self.runs(), [USUAL + "nanolize_probe/collected.test.ts",
                                       "spec/nanolize_contracts/nanolize_probe/collected.test.ts"])

    def test_each_leaf_has_its_own_place_and_a_place_is_run_once(self):
        # Three leaves: two beside src (one run for both), one whose only place is not collected.
        self.commit({"vitest.include": "src/\n", "lib/tool.ts": "export const tool = (): number => 1;\n"})
        self.raw["capabilities"].append({"id": "tool", "label": "Tool", "parent": "app", "paths": ["lib/tool.ts"]})
        self.raw["checks"].append({"name": "tool-weak", "capabilities": ["tool"], "argv": [*WEAK, "open('lib/tool.ts')"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        accepted, rejected, failures, _, found = self.placed("beside", targets=("core", "extra", "tool"))
        self.assertEqual(found, {"core": "src/nanolize_contracts/", "extra": "src/nanolize_contracts/"})
        # Both were asked and their files tried where they stand (the file for core calls nothing of core, and
        # is refused by its knockout as it would be anywhere).
        self.assertEqual([test["path"] for test in accepted], ["src/nanolize_contracts/extra/table.test.ts"])
        self.assertEqual([(item["path"], item["reasons"][0]) for item in rejected],
                         [("src/nanolize_contracts/core/table.test.ts", "no_behavioral_knockout_failure")])
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "tool", leaf_test_design.NOT_COLLECTED)])
        self.assertEqual(sorted(entry["payload"]["leaf"]["id"] for entry in self.told()), ["core", "extra"])
        self.assertEqual(self.runs(), [USUAL + "nanolize_probe/collected.test.ts",
                                       "src/nanolize_contracts/nanolize_probe/collected.test.ts",
                                       "lib/nanolize_contracts/nanolize_probe/collected.test.ts"])

    def test_a_leaf_without_a_place_is_told_every_place_that_was_tried_and_what_a_host_can_do(self):
        self.commit({"vitest.include": "elsewhere/\n"})
        accepted, rejected, failures, _, found = self.placed("good")
        self.assertEqual((accepted, rejected, found), ([], [], {}))
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "extra", leaf_test_design.NOT_COLLECTED)])
        detail = failures[0]["detail"]
        self.assertTrue(detail.startswith(
            "No test is designed: a file with one passing test, run with the command for one designed test file, passed "
            "at none of the places a designed file of this capability could stand in: "
            "tests/nanolize_contracts/nanolize_probe/collected.test.ts, the run reported no test of it (exit status 1); "
            "src/nanolize_contracts/nanolize_probe/collected.test.ts, the run reported no test of it (exit status 1). "), detail)
        for said in ("vitest takes its patterns from a configuration alone, so no command can name a place by itself",
                     "map to this capability a retained check that names a test file, or a directory of test files, which the "
                     "project's own configuration collects (the design then puts its files beside it)",
                     "where the repository itself holds a configuration of the runner whose include holds one of these "
                     "places, give check_validation test_template a command that names it with --config",
                     "Where neither can be done, no test can be designed for this capability in this project: it stays "
                     "without a valid test, the manifest's untested_capabilities decides what becomes of it",
                     "check_validation design false says beforehand that nothing is designed."):
            self.assertIn(said, detail)
        # The remedy of before, which no host can follow in a repository without such a configuration, is not
        # the only one any more: the sentence that named it alone is gone.
        self.assertNotIn("the command has to name one whose include holds the directory", detail)
        self.assertFalse(self.log.exists())  # no session was started
        self.assertFalse((self.tree / "tests").exists() or (self.tree / "src/nanolize_contracts").exists())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.tree, capture_output=True, text=True).stdout, "")

    def test_a_project_that_collects_the_usual_directory_is_designed_as_before(self):
        # No other place is looked for (places is not asked), one run is made before the designer, and what
        # the design gives is what it gave: the file, its check and what its designer was told.
        with patch.object(leaf_test_design, "places", side_effect=AssertionError("another place was looked for")):
            accepted, rejected, failures, _, found = self.placed("good")
        self.assertEqual((rejected, failures, found), ([], [], {}))
        check = accepted[0]["check"]
        self.assertEqual({key: value for key, value in accepted[0].items() if key != "check"},
                         {"path": FOLDER + "table.test.ts", "content": GOOD, "features": [], "knowledge_ids": [],
                          "capability": "extra", "names": ["table > holds ok"]})
        self.assertEqual({key: value for key, value in check.items() if key != "name"},
                         {"argv": [str(self.node), "vitest.mjs", "run", FOLDER + "table.test.ts", "--reporter=junit",
                                   "--outputFile={junit_path}"], "inputs": [FOLDER + "table.test.ts"],
                          "test_nodes": [FOLDER + "table.test.ts"], "role": "contract", "compare": "exit", "capabilities": ["extra"]})
        self.assertEqual(self.told()[0]["payload"]["directory"], FOLDER)
        self.assertEqual(self.runs(), [USUAL + "nanolize_probe/collected.test.ts"])

    def test_the_runs_before_the_designers_end_with_the_time_the_rounds_may_start_in(self):
        # The design gives its first runs the time its rounds may start in (here its deadline: no reviewer keeps
        # a part of it), so that they do not run into the time that is kept for trying what designers wrote.
        given, real = [], leaf_test_design._uncollected

        def recorded(tree, template, lent=(), plan=None, leaves=(), until=None):
            given.append(until)
            return real(tree, template, lent, plan, leaves, until)
        before = time.time()
        with patch.object(leaf_test_design, "_uncollected", recorded):
            accepted, _, failures, _, _ = self.placed("good")
        self.assertEqual((len(accepted), failures, len(given)), (1, [], 1))
        self.assertTrue(before + 2990 <= given[0] <= time.time() + 3000, given)

    def test_a_file_that_is_collected_and_does_not_pass_is_no_question_of_the_place(self):
        # The runner found the file at the usual place and its test failed: no other place is tried, and the
        # failure says what it said.
        self.node.write_text(self.node.read_text().replace("passed = all(", "passed = 'collected' not in path and all("))
        with patch.object(leaf_test_design, "places", side_effect=AssertionError("another place was looked for")):
            accepted, _, failures, _, found = self.placed("good")
        self.assertEqual((accepted, found), ([], {}))
        self.assertEqual(failures[0]["detail"], (
            "No test is designed: a file with one passing test at tests/nanolize_contracts/nanolize_probe/collected.test.ts, "
            "run with the command for one designed test file, did not pass; its test did not pass (exit status 1). Give "
            "check_validation test_template a command that runs a file of that directory (the runner takes its patterns "
            "from a configuration alone, so the command has to name one whose include holds the directory, with --config), "
            "or turn the design off with check_validation design false."))


class TrialTests(unittest.TestCase):
    """What a trial says of the designed tests before a job is submitted."""

    def setUp(self):
        fixture.VitestDesignTests.setUp(self)
        # A check that passes only while no directory of designed tests is in the tree it runs in: the trial's own
        # file is put there after the sampled checks ran. And a retained check that starts the runner: a job
        # takes its command for a designed file from it.
        self.raw["checks"][0] = {"name": "core-source", "capabilities": ["core"], "argv": [
            *WEAK, "import os, sys; sys.exit(os.path.exists('tests/nanolize_contracts') or os.path.exists('src/nanolize_contracts'))"]}
        self.raw["checks"].append({"name": "extra-vitest", "capabilities": ["extra"], "compare": "exit",
                                   "argv": [str(self.node), "vitest.mjs", "run", "src/extra.test.ts", "--reporter=junit",
                                            "--outputFile={junit_path}"]})

    commit = fixture.VitestDesignTests.commit

    def plan(self, files=None):
        self.commit({"src/extra.test.ts": BESIDE.replace("../../extra.js", "./extra.js"), **(files or {})})
        return plan_capabilities(self.root, build_agent_knowledge(self.root, self.raw)["manifest"], excluded=[])

    def trial(self, files=None):
        record = check_trial.run(self.root, self.plan(files), allow_execution=True, settings={"run_seconds": 300})
        return record, record.get("designed_tests")

    def test_the_trial_of_a_project_that_collects_the_usual_directory_says_so_and_tries_no_other_place(self):
        record, designed = self.trial()
        command = [str(self.node), "vitest.mjs", "run", "{test_file}", "--reporter=junit", "--outputFile={junit_path}"]
        self.assertEqual(designed, {"runner": "vitest", "command": command, "note": leaf_test_design.TRIAL_NOTE,
                                    "collected": True, "place": USUAL,
                                    "leaves": {"core": USUAL, "extra": USUAL},
                                    "tried": [{"place": USUAL, "outcome": "collected"},
                                              {"place": "src/nanolize_contracts/", "outcome": "not_tried", "reason": "not_needed"}]})
        self.assertFalse({"remedy", "next_step", "not_known"} & set(designed))
        # It is no item of the trial: the items and the summary are those of the sampled checks alone, and those
        # ran before the file was in the tree (core-source passes only without it).
        self.assertEqual(sorted((item["name"], item["outcome"]) for item in record["items"]),
                         [("core-source", "passed"), ("extra-weak", "passed")])
        self.assertEqual((record["status"], record["summary"]["items"], record["summary"]["failed"]), ("completed", 2, 0))

    def test_the_trial_says_where_a_designed_file_is_collected_and_where_it_is_not(self):
        record, designed = self.trial({"vitest.include": "src/\n"})
        self.assertEqual({key: designed[key] for key in ("collected", "place", "leaves", "tried")},
                         {"collected": True, "place": "src/nanolize_contracts/",
                          "leaves": {"core": "src/nanolize_contracts/", "extra": "src/nanolize_contracts/"},
                          "tried": [{"place": USUAL, "outcome": "not_collected", "shown": "the run reported no test of it (exit status 1)"},
                                    {"place": "src/nanolize_contracts/", "outcome": "collected"}]})
        self.assertNotIn("remedy", designed)
        self.assertEqual((record["status"], record["summary"]["failed"]), ("completed", 0))  # a place that is not collected fails nothing

    def test_the_trial_says_that_no_place_is_collected_and_what_to_do_before_submit(self):
        self.raw["checks"][-1]["argv"][3] = "elsewhere/extra.test.ts"
        self.commit({"elsewhere/extra.test.ts": GOOD})
        record, designed = self.trial({"vitest.include": "elsewhere/nothing\n"})
        self.assertEqual({key: designed[key] for key in ("collected", "place", "leaves")},
                         {"collected": False, "place": None, "leaves": {"core": None, "extra": None}})
        self.assertEqual([(entry["place"], entry["outcome"]) for entry in designed["tried"]],
                         [(USUAL, "not_collected"), ("src/nanolize_contracts/", "not_collected"),
                          ("elsewhere/nanolize_contracts/", "not_collected")])
        for said in ("A job would design no test for the leaves without a place (leaves: null).",
                     "Before Submit: map to such a leaf a retained check that names a test file, or a directory of test files, "
                     "which the project's own configuration collects",
                     "Where neither can be done, set check_validation design false"):
            self.assertIn(said, designed["remedy"])
        self.assertEqual((record["status"], record["summary"]["failed"]), ("completed", 0))

    def test_a_plan_without_such_a_command_says_nothing_of_designed_tests(self):
        # No retained check starts the runner (a job then designs with its owner's command, or not at all), and a
        # project of pytest files: the trial's record has no such field, as before.
        self.raw["checks"].pop()
        record, designed = self.trial()
        self.assertIsNone(designed)
        self.assertNotIn("designed_tests", record)
        pytest = {"checks": {"retained": [{"name": "suite"}]}, "selection": {"kept": ["core"]},
                  "capabilities": [{"id": "core", "files": ["core.py"], "parent": None}],
                  "manifest": {"checks": [{"name": "suite", "argv": [sys.executable, "-m", "pytest", "tests"], "capabilities": ["core"]}]}}
        self.assertIsNone(leaf_test_design.trial_probes(pytest, self.root))

    def test_what_a_trial_runs_for_it(self):
        plan = self.plan({"vitest.include": "src/\n"})
        design = leaf_test_design.trial_probes(plan, self.root)
        self.assertEqual((design["runner"], design["leaves"]), ("vitest", {"core": ["src/nanolize_contracts/"],
                                                                         "extra": ["src/nanolize_contracts/"]}))
        # Each run's file has a name of its own: no run's path is a part of another's.
        self.assertEqual([(probe["place"], probe["path"], probe["check"]["name"], probe["check"].get("_unless"),
                           probe["check"]["argv"][3]) for probe in design["probes"]],
                         [(USUAL, USUAL + "nanolize_probe/collected_1.test.ts", "designed-file-probe", None,
                           USUAL + "nanolize_probe/collected_1.test.ts"),
                          ("src/nanolize_contracts/", "src/nanolize_contracts/nanolize_probe/collected_2.test.ts",
                           "designed-file-probe-2", "designed-file-probe", "src/nanolize_contracts/nanolize_probe/collected_2.test.ts")])
        self.assertEqual(design["probes"][0]["text"], leaf_test_design.PROBE)
        # The leaves are those a job could give a designer. Not one the manifest carries for want of a test, and
        # not an internal capability of a manifest with a contract, which needs no test of its own.
        carried = {**plan, "manifest": {**plan["manifest"], "carried_capabilities": [{"capability": "core", "reason": "needs_gpu"}]}}
        self.assertEqual(list(leaf_test_design.trial_probes(carried, self.root)["leaves"]), ["extra"])
        internal = {**plan, "manifest": {**plan["manifest"], "capabilities": [
            {**node, **({"surface": "internal"} if node["id"] == "extra" else {})} for node in plan["manifest"]["capabilities"]]}}
        self.assertEqual(list(leaf_test_design.trial_probes(internal, self.root)["leaves"]), ["core"])
        # No leaf that could be given one: the trial runs nothing and says nothing.
        nobody = {**internal, "manifest": {**internal["manifest"], "carried_capabilities": carried["manifest"]["carried_capabilities"]}}
        self.assertIsNone(leaf_test_design.trial_probes(nobody, self.root))
        # Jest: the usual directory with the pattern in each of its two words, and no other place.
        jest = [str(self.node), "jest.js", "src", "--ci", "--json", "--outputFile={junit_path}"]
        other = {**plan, "manifest": {**plan["manifest"], "checks": [
            {**check, "argv": jest} if check["name"] == "extra-vitest" else check for check in plan["manifest"]["checks"]]}}
        probes = leaf_test_design.trial_probes(other, self.root)["probes"]
        self.assertEqual([(probe["place"], probe["path"], "--testRegex" in probe["check"]["argv"], probe["check"].get("_unless"))
                          for probe in probes],
                         [(USUAL, USUAL + "nanolize_probe/collected_1.test.js", False, None),
                          (USUAL, USUAL + "nanolize_probe/collected_2.test.js", True, "designed-file-probe")])

    def test_a_place_is_not_collected_by_the_file_of_another_place_whose_path_ends_with_it(self):
        # vitest takes the path it is given as a part of a path, over the files its configuration collects. A
        # trial has the files of all its runs in the tree at once: with one name for all, the run of lib/t1/, which
        # the project does not collect, ran the file of packages/x/lib/t1/, and the trial gave the leaf a place
        # that the job's own design, which has one file in the tree at a time, then did not.
        self.node.write_text(FILTERING)
        test = BESIDE.replace("../../extra.js", "./x.js")
        self.raw["capabilities"] = [{"id": "app", "label": "App", "parent": None, "required": True},
                                    {"id": "a", "label": "A", "parent": "app", "paths": ["lib/src/a.ts"]},
                                    {"id": "b", "label": "B", "parent": "app", "paths": ["packages/x/lib/b.ts"]}]
        self.raw["checks"] = [{"name": name, "capabilities": [leaf], "compare": "exit",
                               "argv": [str(self.node), "vitest.mjs", "run", file, "--reporter=junit", "--outputFile={junit_path}"]}
                              for name, leaf, file in (("a-own", "a", "lib/t1/a.test.ts"), ("a-own2", "a", "lib/t2/a2.test.ts"),
                                                       ("b-own", "b", "packages/x/lib/t1/b.test.ts"))]
        self.commit({"vitest.include": "packages/\n", "lib/src/a.ts": "export const a = (): number => 1;\n",
                     "packages/x/lib/b.ts": "export const b = (): number => 1;\n", "lib/t1/a.test.ts": test,
                     "lib/t2/a2.test.ts": test, "packages/x/lib/t1/b.test.ts": test})
        plan = plan_capabilities(self.root, build_agent_knowledge(self.root, self.raw)["manifest"], excluded=[])
        designed = check_trial.run(self.root, plan, allow_execution=True, settings={"run_seconds": 300})["designed_tests"]
        there = "packages/x/lib/t1/nanolize_contracts/"
        self.assertEqual({key: designed[key] for key in ("collected", "place", "leaves")},
                         {"collected": False, "place": None, "leaves": {"a": None, "b": there}})
        self.assertEqual([(entry["place"], entry["outcome"]) for entry in designed["tried"]],
                         [(USUAL, "not_collected"), ("lib/t1/nanolize_contracts/", "not_collected"),
                          ("lib/t2/nanolize_contracts/", "not_collected"), ("lib/src/nanolize_contracts/", "not_collected"),
                          (there, "collected")])
        self.assertIn("A job would design no test for the leaves without a place", designed["remedy"])
        # The job's own first runs say the same of both leaves.
        template = leaf_test_design._template(execution._test_template(plan, None))
        unplaced, _, placed = leaf_test_design._uncollected(self.root, template, (), plan, ["a", "b"])
        self.assertEqual((sorted(unplaced), placed), (["a"], {"b": there}))

    def test_an_item_that_is_needed_only_after_another_did_not_pass_is_not_run_where_it_passed(self):
        ran = []

        def measured(root, check):
            ran.append(check["name"])
            self.assertNotIn("_unless", check)
            return outcomes[check["name"]]
        first, second = ({"name": "first", "argv": ["true"], "timeout": 5},
                         {"name": "second", "argv": ["true"], "timeout": 5, "_unless": "first"})
        for outcome, expected in (({"status": "passed", "cases": {"executed": 1}}, ["first"]),
                                  ({"status": "passed", "cases": {"executed": 0}}, ["first", "second"]),  # passed with no case: not collected
                                  ({"status": "passed"}, ["first", "second"]),
                                  ({"status": "failed", "cases": {"executed": 1}}, ["first", "second"])):
            with self.subTest(outcome=outcome):
                outcomes = {"first": {"name": "first", **outcome}, "second": {"name": "second", "status": "passed"}}
                ran.clear()
                with patch.object(check_trial, "_measured", measured):
                    results = check_trial.trial_items(self.root, [first, second], 60)
                self.assertEqual(ran, expected)
                self.assertEqual(results[1], outcomes["second"] if len(expected) == 2 else
                                 {"name": "second", "status": "not_run", "exit_code": None, "reason": check_trial.NOT_NEEDED})

    def test_the_answer_says_what_is_known_and_no_more(self):
        probes = [{"place": USUAL}, {"place": "a/nanolize_contracts/"}, {"place": "b/nanolize_contracts/"}]
        design = {"runner": "vitest", "command": ["node"], "probes": probes,
                  "leaves": {"one": ["a/nanolize_contracts/"], "two": ["b/nanolize_contracts/", "a/nanolize_contracts/"]}}
        ok, no = {"status": "passed", "cases": {"executed": 1}}, {"status": "failed", "exit_code": 1, "cases": {"executed": 0}}
        skipped = {"status": "not_run", "reason": "trial_time_ended"}

        def answer(*results, **more):
            found = leaf_test_design.trial_answer(design, list(results) if results else None, **more)
            return found["collected"], found["place"], found["leaves"]
        a, b = "a/nanolize_contracts/", "b/nanolize_contracts/"
        self.assertEqual(answer(ok, skipped, skipped), (True, USUAL, {"one": USUAL, "two": USUAL}))
        self.assertEqual(answer(no, ok, ok), (True, None, {"one": a, "two": b}))  # each leaf by its own order
        self.assertEqual(answer(no, ok, no), (True, a, {"one": a, "two": a}))
        self.assertEqual(answer(no, no, ok), (False, None, {"one": None, "two": b}))  # one leaf has none
        self.assertEqual(answer(no, no, no), (False, None, {"one": None, "two": None}))
        # Not known: nothing ran, the first run did not, or a leaf's only place did not.
        self.assertEqual(answer(untried={"reason": "no_node", "message": "busy"}), (None, None, {"one": None, "two": None}))
        self.assertEqual(answer(skipped, no, no), (None, None, {"one": None, "two": None}))
        self.assertEqual(answer(no, skipped, ok), (None, None, {"one": None, "two": b}))
        # A leaf has a place, and which is not known: the job takes the first of its places that is collected,
        # and one before the collected one was not tried (or the usual one was not).
        self.assertEqual(answer(no, ok, skipped), (True, None, {"one": a, "two": None}))
        self.assertEqual(answer(skipped, ok, ok), (True, None, {"one": None, "two": None}))

        def more(*results, **named):
            found = leaf_test_design.trial_answer(design, list(results) if results else None, **named)
            return found.get("not_known"), "remedy" in found, found.get("next_step")
        unknown = leaf_test_design.TRIAL_UNKNOWN
        self.assertEqual(more(ok, skipped, skipped), (None, False, None))  # collected: nothing to say
        self.assertEqual(more(no, ok, skipped), (["two"], False, None))
        self.assertEqual(more(skipped, ok, ok), (["one", "two"], False, None))
        self.assertEqual(more(no, no, ok), (None, True, None))  # a leaf without a place: what to do before Submit
        self.assertEqual(more(no, skipped, ok), (["one"], False, unknown))  # not known: what a host does then
        self.assertEqual(more(untried={"reason": "no_node"}), (["one", "two"], False, unknown))
        for said in ("Nothing is to be done for it before Submit", "the job's design step makes the same runs before it asks "
                     "any designer", "designed_tests_placed", "a not_collected failure in designed-tests.json",
                     "settled by untested_capabilities"):
            self.assertIn(said, unknown)
        told = leaf_test_design.trial_answer(design, None, {"reason": "no_node", "message": "busy"})
        self.assertEqual(told["tried"][0], {"place": USUAL, "outcome": "not_tried", "reason": "no_node", "message": "busy"})
        # The runner is not installed where the file would run: said, with nothing tried.
        absent = {"runner": "vitest", "file": "node_modules/vitest/vitest.mjs", "looked": ["the tree"]}
        told = leaf_test_design.trial_answer({**design, "probes": [], "absent": absent})
        self.assertEqual((told["collected"], told["reason"], told["tried"]), (False, "test_runner_not_installed", []))
        self.assertEqual(told["remedy"], leaf_test_design.absent_said(absent))


class RecordTests(unittest.TestCase):
    def test_the_record_of_several_design_calls_keeps_where_each_leaf_s_files_stand(self):
        saved = {}
        with patch.object(execution, "_save", lambda path, value: saved.update(value)), \
                patch.object(execution, "_migration_counts", lambda *given: {}):
            execution._save_design("/unused", [{"leaves": ["a"], "places": {"a": "src/nanolize_contracts/"}}],
                                   {"leaves": ["b", "c"], "places": {"b": "lib/nanolize_contracts/"}}, {}, {})
            self.assertEqual(saved["places"], {"a": "src/nanolize_contracts/", "b": "lib/nanolize_contracts/"})
            saved.clear()
            execution._save_design("/unused", [{"leaves": ["a"]}], {"leaves": ["b"]}, {}, {})
            self.assertNotIn("places", saved)


# For a whole job: a stand-in for node with vitest that runs the file it is given where the project's configuration
# collects it (below the prefix that vitest.config.include names: a file of the test runner's configuration by its
# name, so every candidate holds the original's). One case for each test of the file. A case passes where each
# expect(<number>).toBe(<number>) names one number twice and every module of the project that the file imports is
# there and none of its functions is knocked out (a knocked-out function throws when a test calls it).
JOB_NODE = """#!%s -B
import os, re, sys
arguments = sys.argv[1:]
path = next(word for word in arguments if word.endswith(".test.ts"))
report = next(word.split("=", 1)[1] for word in arguments if word.startswith("--outputFile="))
if not path.startswith(open("vitest.config.include").read().split()[0]):
    print("No test files found, exiting with code 1")
    open(report, "w").write("<testsuites></testsuites>")
    sys.exit(1)
text = open(path).read()
passed = all(left == right for left, right in re.findall(r"expect\\((\\d+)\\)\\.toBe\\((\\d+)\\)", text))
for name in re.findall(r'from "(\\.[^"]+)"', text):
    target = os.path.normpath(os.path.join(os.path.dirname(path), name))
    target = target[:-3] + ".ts" if target.endswith(".js") else target
    passed = passed and os.path.exists(target) and "nanolize knockout" not in open(target).read()
names = re.findall(r'test\\("([^"]+)"', text)
with open(report, "w") as stream:
    stream.write("<testsuites><testsuite name=%%r>" %% path + "".join(
        '<testcase classname="%%s" name="%%s">%%s</testcase>' %% (path, name, "" if passed else '<failure message="Error: nanolize knockout"/>')
        for name in names) + "</testsuite></testsuites>")
sys.exit(0 if passed and names else 1)
""" % sys.executable
JOB_TEST = ('import { expect, test } from "vitest";\nimport { run } from "../../core.js";\n\n'
            'test("doubles", () => { expect(run(2)).toBe(4); expect(4).toBe(4); });\n')
# The job's leaf runner: a designer that writes JOB_TEST into the directory it is told, and a reviewer that accepts.
JOB_LEAF = """import json, os, sys
result, log = sys.argv[1:3]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
if "leaf" in payload:
    os.makedirs(payload["directory"], exist_ok=True)
    with open(payload["directory"] + "doubles.test.ts", "w") as stream:
        stream.write(%r)
    answer = {"tests": [{"path": payload["directory"] + "doubles.test.ts", "features": [], "knowledge_ids": []}]}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % JOB_TEST
# The job's author: its own src/core.ts, and beside it every file that the file ``more`` names, a line each.
JOB_AUTHOR = """from pathlib import Path
import sys
root, more = Path(sys.argv[1]), Path(sys.argv[2]); sys.stdin.read()
(root / "src").mkdir(exist_ok=True)
(root / "src/core.ts").write_text("export const run = (value: number): number => value + value;\\n")
for line in more.read_text().splitlines() if more.exists() else ():
    (root / line).parent.mkdir(parents=True, exist_ok=True)
    (root / line).write_text("export const mine = 1;\\n")
"""


class PlacedJobTests(unittest.TestCase):
    """A whole job on a project whose test runner collects src/ alone, with stand-ins for node, for the designer and
    its reviewer and for the author: the design places the leaf's file, the baseline is captured with it, the scope
    baseline runs it, the contract is sealed, an author's file beside it is refused, a candidate is saved, compared
    and delivered."""

    def setUp(self):
        lifted = patch("nanolize.strategies.advice.compared", return_value=True)  # as test_execution's fixture: the tools are called here
        lifted.start()
        self.addCleanup(lifted.stop)
        fixture.VitestDesignTests.setUp(self)
        self.base = self.root.parent
        job_tools._load()
        self.node.write_text(JOB_NODE)
        (self.base / "leaf.py").write_text(JOB_LEAF)
        (self.base / "author.py").write_text(JOB_AUTHOR)
        fixture.VitestDesignTests.commit(self, {"vitest.config.include": "src/\n"})
        raw = {"schema_version": 1, "name": "Fixture", "goal": "A job with a placed file",
               "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                {"id": "core", "label": "Core", "parent": "app", "paths": ["src/core.ts"]},
                                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/extra.ts"]}],
               "checks": [{"name": "core-weak", "capabilities": ["core"], "argv": [*WEAK, "open('src/core.ts')"]},
                          {"name": "extra-weak", "capabilities": ["extra"], "argv": [*WEAK, "open('src/extra.ts')"]}]}
        policy = {**POLICY, "strict": False, "budget_seconds": 1200, "test_template": self.template,
                  "runner_argv": [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}", str(self.log)]}
        self.owner = execution.ExecutionController(
            self.root, build_agent_knowledge(self.root, raw)["manifest"], self.base / "private-state",
            runner_argv=[sys.executable, "-B", str(self.base / "author.py"), "{worktree}", str(self.base / "more")],
            allow_execution=True, strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]},
            check_validation=policy, max_attempts=4)
        with patch.object(self.owner, "_launch"):
            self.job = self.owner.submit({"schema_version": 3, "manifest_sha256": self.owner.plan["manifest_sha256"],
                                          "retain_percent": 50, "locked": [], "excluded": ["extra"]}, "placed")
        self.directory = self.base / "private-state" / "jobs" / self.job["job_id"]
        self.config = json.loads((self.directory / "config.json").read_text())

    def step(self, name, params=None):
        result = invoke(self.config, name, params)
        self.assertNotIn(result["outcome"], ("blocked", "failed"), (name, result))
        return result

    def read(self, name):
        return json.loads((self.directory / name).read_text())

    def events(self):
        return [event["message"] for event in self.read("public.json")["events"]]

    def test_a_job_designs_seals_refuses_compares_and_delivers_with_a_placed_file(self):
        path, place = "src/nanolize_contracts/core/doubles.test.ts", "src/nanolize_contracts/"
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", True), designed)
        record = self.read("designed-tests.json")
        self.assertEqual(([(item["path"], item["capability"], item["names"]) for item in record["accepted"]], record["places"],
                          record["rejected"]), ([(path, "core", ["doubles"])], {"core": place}, []))
        self.assertEqual(len([event for event in self.events() if "core under src/nanolize_contracts/" in event]), 1)
        # The capture with the designed file: the leaf has its valid test (the file fails with the leaf knocked
        # out), and the scope baseline, the original without what the selection removes, runs the file too.
        self.step("capture_baseline")
        self.assertTrue(any("0 selected leaves are still without a valid test" in event for event in self.events()))
        scope = self.read("scope-baseline.json")
        self.assertEqual((scope["status"], list(scope["removed"]["source"])), ("passed", ["src/extra.ts"]))
        self.assertEqual([(run["batch"], run["checks"], run["passed"], run["failed"]) for run in scope["runs"]][-1], ("designed", 2, 2, 0))
        plan = self.read("plan.json")
        self.assertEqual([(check["name"].split("-")[0], check.get("role")) for check in plan["checks"]["retained"]],
                         [("core", "original"), ("contract", "contract")])
        self.assertEqual(leaf_assignment.designed_places(plan), [place])
        # The seal: the file is the verifier's, and the author's notice names its directory, apart from the
        # verifier's paths and with what it holds, before any author writes, and never the file. Before, the
        # notice named neither, and the refusal below was the first an author heard of the directory.
        self.assertEqual(self.step("seal_contract")["outcome"], "done")
        sealed = self.read("rewrite-state.json")
        self.assertIn(path, sealed["protected_files"])
        self.assertEqual(sealed["designed_test_directories"], [place])
        notice = json.loads((self.directory / "authoring/.nanolize-rewrite/verifier-files.json").read_text())
        self.assertEqual(notice["designed_tests"]["directories"], [place])
        self.assertIn("holds tests the job itself designed for its checks", notice["designed_tests"]["note"])
        self.assertNotIn(place, notice["paths"])
        self.assertNotIn("doubles", json.dumps(notice))
        # An author that writes a file of its own beside the designed test: the save is refused in the words of
        # the place, and no candidate is made.
        (self.base / "more").write_text(place + "core/helper.ts\n")
        self.assertEqual(self.step("run_agent")["outcome"], "completed")
        refused = self.step("save_candidate", {"reason": "With a file beside the designed test"})
        self.assertEqual((refused["outcome"], refused["codes"]), ("rejected", ["integration_rejected", "designed_tests_place"]), refused)
        self.assertFalse((self.directory / "worktree" / place / "core/helper.ts").exists())
        # Without it: the candidate holds the designed file as the job wrote it, and the comparison runs it. The
        # author's next call is told why its output was refused, and no test's name.
        (self.base / "more").unlink()
        (self.directory / "authoring" / place / "core/helper.ts").unlink()
        self.assertEqual(self.step("run_agent", {"role": "repair"})["outcome"], "completed")
        told = " ".join((self.directory / "authoring/.nanolize-rewrite/feedback.json").read_text().split())
        self.assertIn("a directory that holds tests the job itself designed for its checks", told)
        self.assertIn(place + "core/helper.ts", told)
        self.assertNotIn("doubles.test.ts", told)
        self.assertEqual(self.step("save_candidate", {"reason": "The implementation"})["outcome"], "done")
        self.assertEqual((self.directory / "worktree" / path).read_text(), JOB_TEST)
        compared = self.step("compare_behavior")
        self.assertEqual((compared["outcome"], compared["failures"], compared["unverified_checks"]), ("checks_passed", 0, 0), compared)
        # Delivered: the result branch holds the author's code and the designed file where it stands.
        chosen = advice.step(read_state(self.config))
        self.assertEqual(chosen.tool, "select_candidate")
        self.step(chosen.tool, chosen.params)
        delivered = self.step("deliver", {"reason": "no_executed_failures"})
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("completed_with_gaps", ["installation_not_passed"]), delivered)
        branch = self.owner.status(self.job["job_id"])["result"]["branch"]

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=self.root, capture_output=True, text=True, check=True).stdout
        self.assertEqual(git("ls-tree", "-r", "--name-only", branch).split(),
                         ["package.json", "src/core.ts", path, "vitest.config.include"])
        self.assertEqual(git("show", branch + ":" + path), JOB_TEST)


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class JobRecordTests(calls.DesigningJob):
    """What a job's design step says and keeps of the leaves whose files stand elsewhere: with the job of
    test_design_calls_job, whose design is asked to answer as a design of vitest files in such a project does."""

    def designed(self, places):
        config, directory = self.job(calls.RUNNER, self.base / "mode")
        real = leaf_test_design.design_tests

        def placing(*given, placed, **named):
            answer = real(*given, placed=placed, **named)
            self.assertEqual(placed, {})  # a design of pytest files has every leaf in the usual directory
            placed.update(places)
            return answer
        with patch.object(leaf_test_design, "design_tests", placing):
            result = invoke(config, "design_leaf_tests")
        self.assertEqual(result["outcome"], "done", result)
        said = [event for event in self.events() if "stand beside the project's own tests" in event]
        return json.loads((directory / "designed-tests.json").read_text()), said

    def test_a_job_says_once_which_leaves_stand_elsewhere_and_keeps_it_on_record(self):
        record, said = self.designed({"extra": "src/nanolize_contracts/", "core": "lib/nanolize_contracts/"})
        self.assertEqual(record["places"], {"core": "lib/nanolize_contracts/", "extra": "src/nanolize_contracts/"})
        self.assertEqual(len(said), 1)
        self.assertIn("collects no test file under tests/nanolize_contracts/, so the designed files of 2 leaves stand beside "
                      "the project's own tests, where a file with one passing test was collected and passed: core under "
                      "lib/nanolize_contracts/, extra under src/nanolize_contracts/.", said[0])

    def test_a_job_whose_files_stand_in_the_usual_directory_says_and_keeps_nothing_of_it(self):
        record, said = self.designed({})
        self.assertNotIn("places", record)
        self.assertEqual(said, [])


if __name__ == "__main__":
    unittest.main()
