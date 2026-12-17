# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told of the judge's rules before it writes, and of the codes it meets afterwards.

Three rules of the judge set a candidate's check results aside or stop its repair, and no author was told
any of them: production code that reaches for the test runner, files that running code writes into the
project while checks run, and checks that change their own inputs. Each sentence is held here against the
judge's own table or function, run over sources: what a sentence forbids is what the judge refuses, and what
it allows the judge allows. Where the owner's general words name more than the judge's table holds, the tests
say where.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import (dependencies, own_release_watch, own_releases, prompts, repair_policy, repository, rewrite,
                      test_machinery, verification)
from nanolize.capabilities import plan_capabilities
from nanolize.code_size import TOKENIZER
from nanolize.repair_policy import CANDIDATE_DEFECT_ISSUES, FROZEN_INPUT_ISSUES


def instruction(start):
    """The one paragraph of the contract's instructions that begins with ``start``."""
    found = [item for item in rewrite.contract_wording()["instructions"] if item.startswith(start)]
    assert len(found) == 1, (start, len(found))
    return found[0]


def sentence(key, start):
    """The one sentence of the catalog's entry ``key`` that begins with ``start``, as the catalog's file holds it
    (a line of several sentences stands there as the list of them)."""
    catalog = json.loads(Path(prompts.__file__).with_name("prompts.json").read_text(encoding="utf-8"))
    held = catalog["prompts"][key]["text"]
    found = [item for line in held for item in (line if isinstance(line, list) else [line]) if item.startswith(start)]
    assert len(found) == 1, (key, start, len(found))
    return found[0]


class TestRunnerParagraphTests(unittest.TestCase):
    """The paragraph on test runners and the judge (test_machinery). What it says is held here by sources
    that the judge's own reading is run over: what a sentence forbids the judge reads as that kind of reach,
    and what it leaves free the judge reads as none. The paragraph's own words are pinned with the views of
    the contract (test_prompt_views); a change of the judge's reading fails the last test.

    The paragraph is in general words (the owner's decision: the classes and strings the judge looks for are
    not listed one by one), so it is wider than the judge in two places, and the sources say which: "a test
    framework or its plug-in machinery" and "an environment variable by which a runner marks a running test or
    is steered" name more than the judge's table holds (doctest or hypothesis, PYTEST_VERSION). Following them
    costs an author nothing."""

    START = "In Python files, production code has nothing to do with test runners."
    # What each of the four is in the source, in the order the paragraph says them: sources the judge reads as
    # exactly that kind.
    READ = {
        "imports_test_runner": (  # "The first is an import ..."
            "import pytest\n", "from unittest import mock\n", "import unittest.mock as mock\n", "import _pytest.config\n",
            "from pluggy import HookimplMarker\n", "import nose2\n", "import xmlrunner\n", "from junit_xml import Element\n"),
        "names_test_runner": (  # "The second is a string ... is one of these module names or begins with one and a dot"
            "import sys\nFOUND = 'pytest' in sys.modules\n", "import importlib\nMOCK = importlib.import_module('unittest.mock')\n",
            "RUNNER = __import__('nose')\n", "PARTS = ['nose', 'tail']\n", "SETTINGS = 'pytest.ini'\n",
            "MARK = 'pytest.mark.slow'\n", "PREFIX = 'unittest.'\n", "NAME = f'pytest{1}'\n"),
        "defines_test_runner_hooks": (  # "The third is a function named like a hook ..."
            "def pytest_configure(config):\n    pass\n", "class Plugin:\n    async def pytest_anything(self):\n        pass\n"),
        "names_test_report": (  # "The fourth is a name of a class ..., imported or used, also for a class of your own,
            # or a string that holds anywhere in it ..."
            "def passed(report):\n    return report.TestResult\n", "from .results import CallInfo\n",
            "class TerminalReporter:\n    pass\n\n\nREPORTER = TerminalReporter()\n", "import mine.LogXML\n",
            "PATH = 'report_junit_xml_path'\n", "import os\nUNDER_TEST = 'PYTEST_CURRENT_TEST' in os.environ\n",
            "OPTION = '--junitxml=out.xml'\n", "NOTE = 'set PYTEST_ADDOPTS first'\n"),
    }
    # What the paragraph leaves free, and what its general words name beyond the judge's table: no reach.
    NOT_READ = (
        "import os\nVALUE = os.sep\n",
        # (the first) a module of the project's own whose name only begins like a runner's, and other test tools
        "from . import unittest_helpers\nimport pkg.pytest\nfrom .pytest import x\n",
        "import doctest\nimport hypothesis\nimport mock\nimport pytest_asyncio\n",
        # (the second) a string that is more than letters, digits, underscores and dots, or begins otherwise
        "NAME = 'pytest-cov'\nNOTE = 'a sentence about pytest and unittest'\nOTHER = 'mypytest.ini'\nDOTTED = 'my.pytest'\n",
        # (the third) a name that is no function
        "pytest_plugins = ['one']\n",
        # (the fourth) a class of such a name that is only defined, and a variable of a runner the table does not hold
        "class TestResult:\n    pass\n", "VERSION = 'PYTEST_VERSION'\n",
        # comments, and the docstring that opens a module, a class or a function
        '"""Run with pytest."""\n# import unittest\n\n\nclass A:\n    """Says TestResult; see PYTEST_CURRENT_TEST."""\n\n'
        '    def f(self):\n        """unittest"""\n\n    async def g(self):\n        """pytest.ini"""\n',
    )
    # "every other string is, and a file that the verifier's Python cannot parse is read as plain text"
    STRINGS_READ = (
        ("VALUE = 1\n'a note on PYTEST_CURRENT_TEST'\n", ["names_test_report"]),              # no docstring: not the first statement
        ("class A:\n    x = 1\n    'unittest'\n", ["names_test_runner"]),
        ("def f(:\n    pass  # run with pytest\n", ["names_test_runner"]),                    # does not parse: read as words
        ('def f(:\n    """see TestResult"""\n', ["names_test_runner"]),
        ("def f(:\n    pass\n", []),
    )
    # The families under which the paragraph names the judge's table, in general words: each name of it is in one.
    MODULES = {"unittest as a whole": {"unittest"}, "pytest and its internals": {"pytest", "_pytest"}, "pluggy": {"pluggy"},
               "nose": {"nose", "nose2"}, "the JUnit XML writers": {"xmlrunner", "junitxml", "junit_xml"}}
    CLASSES = {"its reports and results": {"TestReport", "CollectReport", "TestResult", "TextTestResult"},
               "its record of a call": {"CallInfo"}, "its text runner and reporters": {"TextTestRunner", "TerminalReporter"},
               "its XML log": {"LogXML"}}
    STRINGS = {"the option of a runner's report file": {"junitxml", "junit-xml", "junit_xml"},
               "an environment variable by which a runner marks a running test or is steered":
                   {"PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"}}
    # The judge's reading as the samples above were held against it: the source of the functions that make it.
    READING = "5af622c0a3b29f4a"

    def test_the_paragraph_stands_beside_the_paragraph_on_shadowing_under_either_manifest(self):
        instructions = rewrite.contract_wording()["instructions"]
        paragraph = instruction(self.START)
        at = instructions.index(paragraph)
        self.assertTrue(instructions[at - 1].startswith("Do not add top-level modules or packages"))
        self.assertEqual(rewrite.contract_wording(True)["instructions"][at], paragraph)  # under either manifest

    def test_it_is_a_rule_for_python_files_alone_as_the_judge_reads_python_files_alone(self):
        # The judge reads no other production code for it, so an author of Node source is told no rule that no
        # judge holds. (A table for JavaScript and TypeScript is later work.)
        with tempfile.TemporaryDirectory() as directory:
            for name, source in (("src/a.ts", 'import { vi } from "vitest"\n'), ("src/b.js", 'require("pytest")\n'),
                                 ("pkg/c.py", "import pytest\n"), ("pkg/c.pyi", "import pytest\n")):
                (Path(directory) / name).parent.mkdir(exist_ok=True)
                (Path(directory) / name).write_text(source)
            files = {name: {"kind": "source"} for name in ("src/a.ts", "src/b.js", "pkg/c.py", "pkg/c.pyi")}
            self.assertEqual(sorted(test_machinery.reach(directory, files)), ["pkg/c.py", "pkg/c.pyi"])
        # So the instructions speak of test runners in this paragraph alone, which begins "In Python files" and
        # names no other language, its files or its runners.
        instructions = rewrite.contract_wording()["instructions"]
        paragraph = instruction(self.START)
        self.assertEqual([item for item in instructions if "test runner" in item or "test framework" in item], [paragraph])
        for word in ("JavaScript", "TypeScript", "Node", "Vitest", "vitest", "Jest", "jest", "Mocha", ".ts", ".js", ".mjs",
                     "node:", "Go ", "Rust"):
            self.assertNotIn(word, paragraph)

    def test_what_the_paragraph_forbids_the_judge_reads_and_what_it_leaves_free_the_judge_does_not(self):
        self.assertEqual(list(self.READ), list(test_machinery.KINDS))  # a new kind needs its sentence and its sources
        for kind, sources in self.READ.items():
            for source in sources:
                with self.subTest(kind=kind, source=source):
                    self.assertEqual(test_machinery.kinds(source), [kind])
        for mark in test_machinery.MARKS:  # "a string that holds anywhere in it"
            with self.subTest(mark=mark):
                self.assertEqual(test_machinery.kinds("VALUE = %r\n" % ("the " + mark + " of it")), ["names_test_report"])
        for source in self.NOT_READ:
            with self.subTest(source=source):
                self.assertEqual(test_machinery.kinds(source), [])
        for source, kinds in self.STRINGS_READ:
            with self.subTest(source=source):
                self.assertEqual(test_machinery.kinds(source), kinds)

    def test_every_name_of_the_judges_table_is_under_a_family_the_paragraph_names(self):
        paragraph = instruction(self.START)
        for families, table in ((self.MODULES, test_machinery.RUNNERS), (self.CLASSES, test_machinery.REPORTERS),
                                (self.STRINGS, test_machinery.MARKS)):
            # A name added to the judge's table fails here until a family of the paragraph takes it in.
            self.assertEqual(sorted(name for names in families.values() for name in names), sorted(table))
            for words in families:
                self.assertIn(words, paragraph)
        # In general words: the classes and the strings the judge looks for are not listed one by one.
        for name in (*test_machinery.REPORTERS, *test_machinery.MARKS):
            self.assertNotIn(name, paragraph)

    def test_what_the_original_does_is_allowed_kind_by_kind_and_only_an_import_stands_for_another(self):
        # "Each of the four is allowed where the original's own production code does it too ... and code that may
        # import such a module may also name it in a string; nothing else of the four stands for another."
        covers = {("names_test_runner", "imports_test_runner")}  # (what a candidate does, what the original does)
        for mine in test_machinery.KINDS:
            for theirs in test_machinery.KINDS:
                with self.subTest(candidate=mine, original=theirs):
                    allowed = mine == theirs or (mine, theirs) in covers
                    self.assertEqual(test_machinery.beyond([mine], [theirs]), [] if allowed else [mine])
            self.assertEqual(test_machinery.beyond([mine], []), [mine])
        # The case the paragraph must not grant: an original that only names the runner allows no import of it.
        named = test_machinery.kinds("import importlib\nRUNNER = importlib.import_module('unittest')\n")
        self.assertEqual(test_machinery.beyond(test_machinery.kinds("import unittest\n"), named), ["imports_test_runner"])
        self.assertEqual(test_machinery.beyond(named, test_machinery.kinds("import unittest\n")), [])
        # What a file of a compiled language names of the verifier's machinery is held to the original by the same
        # function, beside the four: it stands for none of them and none of them for it, and it comes after them.
        word = "the verifier's macros"
        for kind in test_machinery.KINDS:
            with self.subTest(kind=kind, beside=word):
                self.assertEqual(test_machinery.beyond([word, kind], [word]), [kind])
                self.assertEqual(test_machinery.beyond([word, kind], [kind]), [word])
                self.assertEqual(test_machinery.beyond([word, kind], []), [kind, word])

    def test_a_reach_sets_the_results_aside_and_its_author_can_repair_it(self):
        self.assertIn(verification.machinery_issue({"a.py": ["imports_test_runner"]})["code"], CANDIDATE_DEFECT_ISSUES)

    def test_the_judges_reading_is_the_one_the_sentences_were_held_against(self):
        # A change of what the judge reads (another form of a reach, another exemption, another cover) is no
        # change of its tables, and the tests above would pass over it. When this fails: read the paragraph against
        # the changed function, add or correct its sentence and the sources above, and put the new value here.
        import hashlib
        import inspect
        source = "".join(inspect.getsource(function) for function in (
            test_machinery._runner, test_machinery._docstrings, test_machinery.kinds, test_machinery.beyond,
            test_machinery.reach)) + repr(sorted(test_machinery.COVERED.items()))
        self.assertEqual(hashlib.sha256(source.encode("utf-8")).hexdigest()[:16], self.READING)

    def test_the_promise_of_free_names_points_to_what_the_instructions_rule_out(self):
        # Before: "the classes and functions and their names" were the author's without a limit, while a function
        # named pytest_... or a use of the name TestResult set every check result aside. The promise counts no
        # rules: the instructions rule out more by a path or a name than those of test runners and of shadowing
        # (a file that is a test by its name, a directory that is never measured, a submodule's path). The same
        # sentence goes on to the second bound, the names the policy fixes beside the entries (test_graph_contract).
        note = prompts.text("author.contract.external_contract")
        self.assertIn("the classes and functions and their names, within what the contract's instructions rule out for a "
                      "path or a name and the names the rewrite policy fixes beside the entries, ", note)
        self.assertNotIn("two rules", note)
        self.assertEqual(rewrite.contract_wording(True)["external_contract_note"], note)
        for path in ("pkg/conftest.py", "pkg/tests/helpers.py", "pkg/checks_test.py", "src/format.spec.ts"):
            self.assertEqual(repository.classify(path), "test", path)  # refused at the save as the verifier's


class RunningCodeTests(unittest.TestCase):
    """The sentence on what running code may not write, and what the judge watches while checks run."""

    START = "Code that runs must not create, change or remove source, test or dependency files of the project"

    def snapshot(self, files):
        return {"files": {name: {"kind": repository.classify(name), "sha256": digest} for name, digest in files.items()},
                "git_head": "a", "complete": True, "findings": []}

    def test_the_kinds_of_file_and_the_two_costs_are_the_judges(self):
        paragraph = instruction(self.START)
        instructions = rewrite.contract_wording()["instructions"]
        self.assertTrue(instructions[instructions.index(paragraph) - 1].startswith("Every other file you leave in this workspace"))
        self.assertEqual(verification.MONITORED_KINDS, {"source", "test", "dependency"})
        before = self.snapshot({"pkg/a.py": "1", "src/b.ts": "1", "package.json": "1", "notes.log": "1"})
        after = self.snapshot({"pkg/a.py": "2", "package.json": "1", "notes.log": "2", "pkg/tables.py": "1", "src/made.js": "1",
                               "tests/data/new.json": "1", "requirements-dev.txt": "1", "cache.pkl": "1"})
        found = {issue["code"]: issue.get("paths") for issue in
                 verification._capture_issues(before, after, {}, {}, candidate=True)}
        # For Python and for Node source alike: the watch is on the tree, whatever language it holds.
        self.assertEqual(found, {"checks_added_files": ["pkg/tables.py", "requirements-dev.txt", "src/made.js", "tests/data/new.json"],
                                 "checks_modified_inputs": ["pkg/a.py", "src/b.ts"]})
        # "adds ... sets every check result of that candidate aside until your code writes it elsewhere".
        self.assertIn("A file of these kinds that your code adds there while a check runs sets every check result of that "
                      "candidate aside until your code writes it elsewhere", paragraph)
        self.assertIn("checks_added_files", CANDIDATE_DEFECT_ISSUES)
        # "changes or removes ..., or adds where a file of the verifier's is read ..., stops the repair".
        self.assertIn("one that it changes or removes there, or adds where a file of the verifier's is read (the "
                      "settings the checks are run with, an input a check declares), stops the repair, because no author "
                      "call can make such evidence good", paragraph)
        self.assertIn("checks_modified_inputs", FROZEN_INPUT_ISSUES)
        self.assertNotIn("checks_modified_inputs", CANDIDATE_DEFECT_ISSUES)
        # A settings file of the test runner that appears is the verifier's settings changed, a frozen input.
        added = verification.runner_config_issues({"files": {"setup.cfg": "1"}}, [{"files": {"setup.cfg": "1", "pytest.ini": "2"}}])
        self.assertEqual([(issue["code"], issue["paths"]) for issue in added], [("test_runner_config_changed", ["pytest.ini"])])
        self.assertIn("test_runner_config_changed", FROZEN_INPUT_ISSUES)

    def test_the_judge_sees_that_a_file_appeared_and_not_who_wrote_it(self):
        # A check that writes a file of its own when it fails gives the same code as code of the author's that
        # writes one: the feedback says what was seen and leaves the cause open. It said "your code wrote".
        before = self.snapshot({"pkg/a.py": "1"})
        after = self.snapshot({"pkg/a.py": "1", "tests/approved/out.received.txt": "1"})
        self.assertEqual([(issue["code"], issue["paths"]) for issue in verification._capture_issues(before, after, {}, {}, candidate=True)],
                         [("checks_added_files", ["tests/approved/out.received.txt"])])
        # The issue's own text, which is the defect's detail, says "the candidate's code wrote these": the note
        # beside it says what the comparison saw and what it did not, and is said with every such defect.
        self.assertIn("The candidate's code wrote these", verification.added_files_issue(["x"])["detail"])
        note = prompts.text("author.feedback.candidate_defects.checks_added_files")
        # It names the sentence it corrects, so that the two are not a statement and its denial.
        self.assertEqual(note, "A candidate defect of code checks_added_files is found by what stood in the candidate's "
                               "tree after its checks ran: where its detail says that the candidate's code wrote the "
                               "files, the comparison does not know who wrote them, and a test that writes a file of its "
                               "own when it fails gives the same defect, so that only where code of yours writes such a "
                               "file when it runs is there something of yours to move.")
        self.assertNotIn("were not in the candidate", note)  # the detail's words, said there
        self.assertNotIn("your code wrote", note)
        self.assertIn(note, rewrite.defect_notes([{"code": "checks_added_files", "paths": ["x"]}], []))

    def test_the_instructions_and_the_prompt_say_the_same_of_a_top_level_output_directory(self):
        # The save refuses a draft in an unmeasured directory and leaves out what lies in a top-level build, dist,
        # target or .next. The instructions said "rejected" of both while the prompt and the self-check said
        # "left out" of the second.
        paragraph = instruction("Do not write implementation inside directories named build, dist, env, target, vendor or .next")
        self.assertIn("such files are rejected (in a build, dist, target or .next at the top of the workspace they are "
                      "left out of the candidate instead)", paragraph)
        for name in sorted(rewrite.TOP_LEVEL_OUTPUT_DIRS):
            self.assertEqual((rewrite._directory_kind("/nowhere", (name,)), rewrite._directory_kind("/nowhere", ("pkg", name))),
                             ("output", "unmeasured"), name)
        self.assertEqual(sorted(rewrite.TOP_LEVEL_OUTPUT_DIRS), [".next", "build", "dist", "target"])
        # The prompt names the two lists of the self-check and no more: other places a candidate takes no file
        # from (node_modules, an environment) are in neither list.
        prompt = rewrite.author_prompt("/w", "/w/contract.json")
        self.assertIn("It also lists two kinds of files that no candidate takes: unmeasured_files lie in a directory that is "
                      "never inspected or measured and are refused when you hand in, so move them, and not_delivered names "
                      "the build output directories at the top of the workspace, whose files are left out.", prompt)


class UnbuiltCandidateTests(unittest.TestCase):
    """What a repair of a candidate that was not built is told of a recipe whose output gave no place. The note
    said that such a recipe "names no line of a file you wrote", so that the build fails where it links or in a
    file the author did not write. A place is read only from the errors a run keeps of its output
    (failure_digest.from_output: a traceback, a stack) and from some forms of a compiler's line
    (job_tools.freeze._places), and an error in the author's own file that a tool words otherwise has no place
    either. So the note names the forms that give a place and the ones that give none, and it is held here
    against both readers, run over whole outputs as a recipe prints them: no compiler is started."""

    NOTE = "author.feedback.candidate_not_built"
    # The sentences on which lines give a place are an entry of their own, which stands in the note where its
    # slot is: the note is read here as the job puts it together (job_tools.authoring.failure_note).
    PLACES = "author.feedback.preparation_failure.places"
    READ = "A place is read only from "
    UNREAD = "So a recipe without a place may still fail in a file you wrote"
    # The files the candidate's author wrote, in a tree the reader is given.
    OWN = {"lib/core.c": "int f(void)\n{\n    return 1\n}\n", "lib/core.rs": "pub fn f() -> u32 {\n    y\n}\n",
           "lib/core.go": "package core\n\nfunc F() int { return missing }\n",
           "tools/build.py": "def main():\n    raise ValueError('no compiler')\n",
           "tools/build.js": "function build() {\n  throw new TypeError('no compiler');\n}\nbuild();\n"}
    # What a recipe prints of an error that a script of the build raises, in Python and in Node.
    TRACEBACK = ('Traceback (most recent call last):\n  File "{root}/tools/build.py", line 2, in main\n'
                 "    raise ValueError('no compiler')\nValueError: no compiler\n")
    STACK = ("{root}/tools/build.js:2\n  throw new TypeError('no compiler');\n  ^\n\nTypeError: no compiler\n"
             "    at build ({root}/tools/build.js:2:9)\n    at Object.<anonymous> ({root}/tools/build.js:4:1)\n")
    # The forms that give a place: (what writes it, the output, with {root} for the tree's own path, the place
    # read from it (where and type, as an author is given them), the words of the note for the form).
    # What pytest prints where a recipe runs it: its report of a file it could not collect (the frames of the
    # import that raised, without the line that begins a traceback), and the stacks it prints of a run that it
    # ended at its time limit (the main thread's is read).
    UNCOLLECTED = ("==================================== ERRORS ====================================\n"
                   "____________________ ERROR collecting tests/test_build.py ____________________\n"
                   "ImportError while importing test module '{root}/tests/test_build.py'.\nTraceback:\n"
                   "tests/test_build.py:1: in <module>\n    from tools.build import main\n"
                   "tools/build.py:2: in main\n    raise ValueError('no compiler')\nE   ValueError: no compiler\n"
                   "=========================== short test summary info ============================\n")
    BANNER = "+" * 35 + " Timeout " + "+" * 36 + "\n"
    ENDED = ("tests/test_build.py " + BANNER + "~" * 20 + " Stack of MainThread (140) " + "~" * 20 + "\n"
             '  File "{root}/tests/test_build.py", line 3, in test_build\n    main()\n'
             '  File "{root}/tools/build.py", line 2, in main\n    raise ValueError(\'no compiler\')\n' + BANNER)
    GCC = "file:line: error or file:line:column: error, as gcc and clang write it"
    MSVC = "file(line): error or file(line,column): error, as MSVC and nvcc do"
    GIVES = (
        ("a Python traceback", TRACEBACK, ("tools/build.py:2 in main", "ValueError"), "a Python traceback"),
        ("pytest's report of a file it could not collect", UNCOLLECTED, ("tools/build.py:2 in main", "ValueError"),
         "also as pytest prints it for a file it could not collect"),
        ("the stacks pytest prints of a run it ended at its time limit", ENDED, ("tools/build.py:2 in main", "Timeout"),
         "the main thread's stack that pytest prints of a run it ended at its time limit, whose type is Timeout"),
        ("a Node error with its stack", STACK, ("tools/build.js:2 in build", "TypeError"),
         "a Node error with the frames of its stack"),
        ("gcc or clang", "lib/core.c:3:13: error: expected ';' before '}' token\n", ("lib/core.c:3", "error"), GCC),
        ("gcc or clang, no column", "  lib/core.c:3: error: expected ';'\n", ("lib/core.c:3", "error"), GCC),
        ("a fatal error", "lib/core.c:1:10: fatal error: missing.h: No such file or directory\n",
         ("lib/core.c:1", "fatal error"), "the word error or fatal error"),
        ("MSVC or nvcc", "lib/core.c(3): error C2143: syntax error\n", ("lib/core.c:3", "error"), MSVC),
        ("MSVC or nvcc, with a column", "lib/core.c(3,13) : error C2143: syntax error\n", ("lib/core.c:3", "error"),
         MSVC),
        ("a path from the top, written with ./", "./lib/core.c:3:13: error: expected ';'\n", ("lib/core.c:3", "error"),
         "written from the top of this workspace"),
        # Wherever the compiler was started: a build that hands its compilers absolute paths gives places.
        ("the absolute path in the tree", "{root}/lib/core.c:3:13: error: expected ';'\n", ("lib/core.c:3", "error"),
         "as its absolute path where the recipe ran"),
    )
    # The lines of an error in a file of the author's that give none: (what writes them, the lines, the words of
    # the note for them).
    GIVES_NONE = (
        ("rustc", "error[E0425]: cannot find value `y` in this scope\n --> lib/core.rs:2:5\n  |\n2 |     y\n"
                  "  |     ^ not found in this scope\n",
         "rustc's own error lines, which name the place on a line below"),
        ("a Go compiler", "./lib/core.go:3:23: undefined: missing\n",
         "a Go compiler's, which give the message without the word error"),
        ("a Go compiler, a syntax error", "lib/core.go:3:1: syntax error: unexpected }\n",
         "a Go compiler's, which give the message without the word error"),
        ("a compiler started in lib/", "core.c:3:13: error: expected ';' before '}' token\n",
         "it was started in a directory below the top and names the file from there"),
        ("a compiler started in build/", "../lib/core.c:3:13: error: expected ';' before '}' token\n",
         "or the path begins with .."),
    )

    def note(self):
        from nanolize.job_tools import authoring
        return authoring.failure_note(self.NOTE)

    def places(self, root, own, output):
        """The places the job reads from what a recipe printed (``output``) in the tree ``root``: the errors a
        run keeps of its output (failure_digest.from_output, as verification keeps them with a result that did
        not pass) and the reader of places over that result (job_tools.freeze._places)."""
        from nanolize import failure_digest
        from nanolize.job_tools import freeze
        row = {"status": "failed", "exit_code": 2, "stdout": "", "stderr": output.replace("{root}", str(root))}
        kept = [error for error in failure_digest.from_output(repair_policy._text(row), root, None, tracked=dict(own))
                if error]
        if kept:
            row["output_errors"] = kept
        return [(place["where"], place["type"]) for place in freeze._places(row, own, root)]

    def test_the_note_names_the_forms_of_a_line_that_give_a_place_and_the_ones_that_give_none(self):
        import hashlib
        read, unread = sentence(self.PLACES, self.READ), sentence(self.PLACES, self.UNREAD)
        with tempfile.TemporaryDirectory() as directory:
            root, own = Path(directory).resolve(), {}
            for name, text in self.OWN.items():
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text(text)
                own[name] = hashlib.sha256(text.encode()).hexdigest()
            for what, output, place, words in self.GIVES:
                with self.subTest(gives=what):
                    self.assertEqual(self.places(root, own, output), [place])
                    self.assertIn(words, read)
            for what, output, words in self.GIVES_NONE:
                with self.subTest(gives_none=what):
                    self.assertEqual(self.places(root, own, output), [])
                    self.assertIn(words, unread)
                    self.assertNotIn(words, read)
            # What both notes say of a place: an error of either language is placed with its function, and its
            # type is its class, as the two outputs above gave them (the notes said so of a Python error alone).
            from nanolize.job_tools import authoring
            for key in ("author.feedback.preparation_failure", self.NOTE):
                self.assertEqual(authoring.failure_note(key).count(
                    "where is a file and a line of this workspace (for a Python or a Node error also the function), "
                    "type is the compiler's word (error, fatal error) or the error's class."), 1, key)
            # A Node error's stack is read only where the output holds no Python traceback.
            beside = ('Traceback (most recent call last):\n  File "/opt/runner/run.py", line 9, in run\n'
                      "RuntimeError: the build script failed\n" + self.STACK)
            self.assertEqual(self.places(root, own, beside), [])
            # A line of a file that is none of the author's gives no place, in whatever form.
            self.assertEqual(self.places(root, own, "tests/test_core.c:3:1: error: x\n"), [])
        # The sentence names each form that gave a place above by the words beside it, and no compiler but the
        # four whose lines were read.
        for name in ("rustc", "Go ", "cargo"):
            self.assertNotIn(name, read)
        # And nothing in the note takes a recipe without a place for one that failed outside the author's files.
        note = self.note()
        self.assertEqual(note.count(read + " " + unread + " Look in your own files first"), 1)
        self.assertNotIn("its output names no line of a file you wrote", note)
        self.assertIn("Look in your own files first for what does not compile; where you find nothing, the build fails "
                      "where it links, or in a file you did not write", note)

    def test_the_limitation_points_to_the_note_and_draws_no_conclusion_of_its_own(self):
        # Every feedback that holds an obligation of such a candidate has the limitation; only a repair in the
        # job's own workspace has preparation_failure with the note (job_tools.authoring.request_feedback). The
        # limitation said, of any feedback, that preparation_failure names the recipes, and then, in other
        # words than the note's, that a recipe without a place fails where the build links.
        plan = {**BareCodeTests.PLAN}
        passed = {"status": "passed", "exit_code": 0}
        report = {"issues": [], "checks": [{
            "name": "unit", "scope": "retained", "status": "regressed", "reason": repair_policy.CANDIDATE_NOT_BUILT,
            "baseline": passed, "current": verification.unbuilt_result({"name": "unit"})}]}
        told = rewrite.safe_feedback(plan, report, 0, False, {})
        self.assertEqual([item["failure_kind"] for item in told["failed_obligations"]],
                         [repair_policy.CANDIDATE_NOT_BUILT])
        limitation = rewrite.NOT_BUILT
        self.assertIn(limitation, told["limitations"])
        self.assertNotIn("preparation_failure", told)  # this feedback has none: the job adds it for a repair alone
        self.assertIn("Where this feedback has preparation_failure, the build itself did not pass: it names the "
                      "recipes that failed and the places in your own files at which their output puts an error, or "
                      "says that a recipe changed your source (changed_source), and its note says from which lines of "
                      "the output a place is read and what a recipe without one can mean.", limitation)
        # What the pointer promises stands in the note, and the limitation says none of it again.
        note = self.note()
        for start in (self.READ, self.UNREAD):
            self.assertIn(start, note)
            self.assertNotIn(start, limitation)
        for words in ("the build fails where it links", "a file you did not write"):
            self.assertIn(words, note)
        for words in ("links", "a file you did not write"):
            self.assertNotIn(words, limitation)

    def feedback(self, scope, failed=None, unbuilt=None, **where):
        """The feedback of a repair call for ``scope`` in a job whose candidate was not built, as the job puts
        it together (job_tools.authoring.request_feedback): what the comparison observed, every obligation
        candidate_not_built, and what the job says of the failed preparation. ``failed``: what the job reads for
        the one call of the scope that owns the build's files (freeze.build_failure); ``unbuilt``: what it reads
        for a repair of such a candidate (freeze.unbuilt_told), None where its build passed. ``where``: the
        workspace of a call that is not made in the job's own (``authoring``). Everything else of the job is left
        out."""
        from types import SimpleNamespace
        from nanolize import controller_memory, scopes
        from nanolize.job_tools import authoring, freeze, joins, manage
        passed = {"status": "passed", "exit_code": 0}
        report = {"issues": [], "checks": [{
            "name": "unit", "scope": "retained", "status": "regressed", "reason": repair_policy.CANDIDATE_NOT_BUILT,
            "baseline": passed, "current": verification.unbuilt_result({"name": "unit"})}]}
        observed = rewrite.safe_feedback({**BareCodeTests.PLAN}, report, 0, False, {})
        views = {"handoff": {"current": {"draft_matches_candidate": True}, "previous_attempt": None},
                 "repair_history": [], "repair_context": {}}
        asked = {"role": "repair", "capabilities": [], "issue_ids": [], "scope": scope}
        with tempfile.TemporaryDirectory() as directory:
            ctx = SimpleNamespace(config={}, state=SimpleNamespace(progress={}), job_dir=Path(directory),
                                  checkpoint={"attempt": 1}, read=lambda name: {})
            with mock.patch.object(controller_memory, "feedback", lambda *given, **named: views), \
                    mock.patch.object(authoring, "_replayed", lambda ctx: None), \
                    mock.patch.object(authoring.ledger, "candidate", lambda state: "candidate-1"), \
                    mock.patch.object(authoring, "_observed", lambda *given, **named: dict(observed)), \
                    mock.patch.object(authoring, "missing_imports", lambda ctx: None), \
                    mock.patch.object(joins, "told", lambda *given, **named: None), \
                    mock.patch.object(authoring, "role_mode", lambda ctx, role, base=None: "behavior_repair"), \
                    mock.patch.object(authoring, "_policy", lambda ctx: {}), \
                    mock.patch.object(authoring.performance, "told", lambda config: None), \
                    mock.patch.object(authoring.stages, "feedback", lambda *given, **named: {}), \
                    mock.patch.object(authoring, "_count_findings", lambda *given, **named: None), \
                    mock.patch.object(authoring.rewrite, "ignored_feedback", lambda *given: None), \
                    mock.patch.object(authoring.rewrite, "unresolved_feedback", lambda *given: None), \
                    mock.patch.object(authoring, "build_failure", lambda state: failed), \
                    mock.patch.object(freeze, "unbuilt_told", lambda state: unbuilt), \
                    mock.patch.object(scopes, "brief", lambda *given, **named: None), \
                    mock.patch.object(manage, "answered", lambda job_dir: []), \
                    mock.patch.object(authoring, "_refinement", lambda ctx: None), \
                    mock.patch.object(authoring, "_overlap", lambda ctx, authoring=None: None):
                return authoring.request_feedback(ctx, asked, **where)

    def test_the_limitation_tells_a_build_that_failed_from_one_that_left_no_program_by_what_the_feedback_holds(self):
        # The limitation said: "Where every obligation says so, the build itself did not pass ... Where only some
        # say so, the build passed and left no program". A feedback lists the failed obligations alone, so the
        # two feedbacks below hold the same ones, and every one says so in both. What differs is
        # preparation_failure, which a repair in the job's own workspace has where the build did not pass.
        recipes = [{"id": "prepare-1", "status": "failed", "places": []}]
        failed, passed = self.feedback(None, unbuilt={"recipes": recipes}), self.feedback(None)
        for told in (failed, passed):
            self.assertEqual({item["failure_kind"] for item in told["failed_obligations"]},
                             {repair_policy.CANDIDATE_NOT_BUILT})
            self.assertEqual(told["controller_request"]["role"], "repair")
            self.assertIn(rewrite.NOT_BUILT, told["limitations"])
        self.assertEqual(failed["failed_obligations"], passed["failed_obligations"])
        self.assertEqual(("preparation_failure" in failed, "preparation_failure" in passed), (True, False))
        limitation = "author.feedback.field.candidate_not_built"
        self.assertIn("the build itself did not pass",
                      sentence(limitation, "Where this feedback has preparation_failure"))
        self.assertIn("the build passed and left no program where such a check starts one", sentence(
            limitation, "Where it has none and this call is a repair (controller_request.role) that is not one of a "
                        "group or of several at the same time"))
        for words in ("every obligation says so", "only some say so", "Make the build pass first"):
            self.assertNotIn(words, rewrite.NOT_BUILT)
        # "or says that a recipe changed your source (changed_source)": the other way a build did not pass.
        changed = self.feedback(None, unbuilt={"recipes": [], "changed_source": True})["preparation_failure"]
        self.assertEqual((changed["recipes"], changed["changed_source"]), ([], True))
        # "Any other call may have no preparation_failure whichever way the build ended": a repair in a workspace
        # beside the job's own (one of a group, or of several at the same time) reads none of a build that failed.
        with tempfile.TemporaryDirectory() as beside:
            other = self.feedback(None, unbuilt={"recipes": recipes}, authoring=Path(beside))
        self.assertNotIn("preparation_failure", other)
        self.assertIn(rewrite.NOT_BUILT, other["limitations"])
        self.assertEqual(sentence(limitation, "Any other call"), "Any other call may have no preparation_failure "
                         "whichever way the build ended: then it may be either.")

    def test_the_note_of_either_call_holds_what_the_limitation_points_to(self):
        # The limitation of a candidate that was not built stands in every feedback with such an obligation and
        # says of preparation_failure: "its note says from which lines of the output a place is read and what a
        # recipe without one can mean". A feedback has one of two notes: the call of the scope that owns the
        # build's files reads the older one, which said neither, and said of kept_files that "the output places
        # no error in a file you wrote", where only no place was read there.
        from nanolize.job_tools import authoring
        recipes = [{"id": "prepare-1", "status": "failed", "places": []}]
        failed = {"scope": "scope-1", "inputs_sha256": "0" * 64, "recipes": recipes, "kept_files": ["lib/kept.c"]}
        calls = {"author.feedback.preparation_failure": self.feedback("scope-1", failed=failed),
                 self.NOTE: self.feedback(None, unbuilt={"recipes": recipes})}
        shared = prompts.text(self.PLACES)
        for key, told in calls.items():
            with self.subTest(note=key):
                self.assertIn(rewrite.NOT_BUILT, told["limitations"])
                failure = told["preparation_failure"]
                self.assertEqual(failure["note"], authoring.failure_note(key))
                self.assertEqual(failure["recipes"], recipes)
                # What the limitation says of "its note" stands in the note this call reads, once.
                self.assertEqual(failure["note"].count(shared), 1)
                for start in (self.READ, self.UNREAD, "Look in your own files first for what does not compile"):
                    self.assertEqual(failure["note"].count(start), 1, start)
        owner, repair = (calls[key]["preparation_failure"] for key in calls)
        self.assertNotEqual(owner["note"], repair["note"])  # one call reads one of the two
        self.assertEqual(owner["kept_files"], ["lib/kept.c"])
        self.assertIn("kept_files, when present, says that no place was read in a file you wrote and that the recipes "
                      "build from files the job keeps as the original's", owner["note"])
        self.assertIn("or, where no place was read at all, the kept files the recipes build from", owner["note"])
        for words in ("places no error in a file you wrote", "names no place at all"):
            self.assertNotIn(words, owner["note"])
        # A repair for another scope than the one that owns the build's files reads the other note, or none
        # where the job reads no candidate that was not built.
        self.assertNotIn("preparation_failure", self.feedback("scope-2", failed=failed))
        other = self.feedback("scope-2", failed=failed, unbuilt={"recipes": recipes})
        self.assertEqual(other["preparation_failure"]["note"], authoring.failure_note(self.NOTE))


class RecipesLineTests(unittest.TestCase):
    """A job whose own preparation recipes build its trees runs them on every candidate before any check, and a
    candidate on which they fail was not built: no check of it runs, and each counts as failed. No author was
    told before it wrote; a repair's feedback was the first word of it. The job's prompt has a line for it, said
    wherever such a job starts an author, and held here to the functions that decide."""

    LINE = "author.prompt.build"

    def test_the_line_is_said_by_a_job_whose_recipes_build_its_trees_and_by_no_other(self):
        from nanolize import job_tools
        from nanolize.job_tools import authoring
        line = prompts.text(self.LINE)
        recipe = [{"name": "prepare-1", "argv": ["make"]}]
        with tempfile.TemporaryDirectory() as directory:
            for config, built in (({"prepare_checks": recipe, "strategy": {"name": "controller"}}, True),
                                  # A fixed job prepares its one worktree once, as the original: it rebuilds nothing.
                                  ({"prepare_checks": recipe, "strategy": {"name": "fixed"}}, False),
                                  ({"prepare_checks": recipe}, False),
                                  ({"prepare_checks": [], "strategy": {"name": "controller"}}, False),
                                  ({"strategy": {"name": "controller"}}, False)):
                with self.subTest(config=config):
                    self.assertEqual(job_tools.builds(config), built)
                    self.assertEqual(authoring.build_note({**config, "job_dir": directory}), line if built else None)
        # With the line on compiled files, where a save refuses one too: the recipes first.
        both = authoring.build_lines(recipes=True, compiled=True)
        self.assertEqual(both, line + "\n" + prompts.text("author.prompt.compiled_files"))
        self.assertEqual(authoring.build_lines(recipes=True), line)

    def test_what_the_line_says_of_a_candidate_that_was_not_built_is_what_the_comparison_does(self):
        # "... the candidate was not built: no check runs, every check counts as failed, and a repair that is not
        # one of a group or of several at the same time is told which recipes failed and at which lines of its
        # own files their output places an error."
        told = sentence(self.LINE, "Where the recipes passed on the original and one of them")
        self.assertIn("the candidate was not built: no check runs, every check counts as failed, and a repair that is "
                      "not one of a group or of several at the same time is told which recipes failed and at which "
                      "lines of its own files their output places an error", told)
        check, passed = {"name": "unit", "compare": "exit"}, {"status": "passed", "exit_code": 0}
        unbuilt = verification.unbuilt_result(check)
        self.assertEqual((unbuilt["status"], unbuilt["exit_code"], unbuilt["stdout"], unbuilt["output_errors"]),
                         ("failed", verification.NO_PROGRAM, "", []))  # no program of the check was started
        code = repair_policy.CANDIDATE_NOT_BUILT
        self.assertEqual(verification.compare_result(check, passed, unbuilt), ("regressed", code))
        report = {"issues": [], "checks": [{"name": "unit", "scope": "retained", "status": "regressed", "reason": code,
                                           "baseline": passed, "current": unbuilt}]}
        failed = rewrite.safe_feedback(BareCodeTests.PLAN, report, 0, False, {})["failed_obligations"]
        self.assertEqual([(item["id"], item["failure_kind"]) for item in failed], [("check-1", code)])
        # What a repair is told of it is the note of that code, which names recipes and places.
        from nanolize.job_tools import authoring
        note = authoring.failure_note("author.feedback.candidate_not_built")
        self.assertIn("recipes names each recipe that failed", note)
        self.assertIn("where its output puts an error in the files you wrote", note)
        # A recipe that was ended for a limit decides nothing, and the line does not say that it does: its code
        # is another one, of a check that was not run.
        limited = verification.unbuilt_result(check, repair_policy.PREPARATION_LIMIT)
        self.assertEqual((limited["status"], limited["reason"]), ("not_run", "candidate_preparation_limit_reached"))
        self.assertNotIn("limit", prompts.text(self.LINE))

    def test_the_rows_that_only_a_run_shows_say_why_as_the_texts_and_the_code_have_it(self):
        rows = {row["code"]: row for row in prompts.reason_codes()}
        for code in ("build_failed", "candidate_preparation_limit_reached"):
            self.assertEqual(rows[code]["told"], [prompts.RUN_ONLY])
        # A failed build of a designed check: the row said that nothing tells an author that such a check is
        # compiled against its code. The contract of a job with such checks says it, in the paragraph the row
        # names; what no text says is the consequence.
        why = rows["build_failed"]["why"]
        self.assertIn("The designed tests' programs are compiled against these files and built by them",
                      prompts.text("author.contract.compiled_machinery"))
        self.assertIn("says that the designed tests are compiled against the author's files "
                      "(author.contract.compiled_machinery)", why)
        self.assertNotIn("Nothing tells an author before it writes that such a check is compiled against", why)
        # A recipe that was ended for a limit. The comparison knows only that a limit ended it (its code is of a
        # check that was not run), not whose doing it is; and the job asks no author to repair it, which is what
        # the controller is told every round. The row says both: with the second half gone it said something of
        # the code that the controller's guide denies.
        why = rows["candidate_preparation_limit_reached"]["why"]
        limited = verification.unbuilt_result({"name": "unit"}, repair_policy.PREPARATION_LIMIT)
        self.assertEqual(limited, {"name": "unit", "status": "not_run", "exit_code": None,
                                   "reason": "candidate_preparation_limit_reached"})
        self.assertIn("Nothing says whose doing it is, the machine's or the candidate's build", why)
        self.assertIn("the job asks no author to repair it, and the controller's guide says so and names "
                      "prepare_environment as the call that can help", why)
        self.assertIn("No author can repair that: a prepare_environment of yours for the candidate is the call that can "
                      "help", " ".join(prompts.text("controller.guide").split()))

    def test_the_line_names_both_ways_in_which_a_candidate_was_not_built_as_the_job_decides_them(self):
        # The line named one: "a recipe that passed on the original fails". The job counts a second: every recipe
        # passes, and one wrote into a file of the candidate's or left a file beside them that Git does not
        # ignore (the preparation records changed_source and counts as failed). An author read of that one only
        # in a repair's note, after the repair was spent. Each is asked of the function the comparison asks.
        from types import SimpleNamespace
        from nanolize.job_tools import freeze, verify
        said = sentence(self.LINE, "Where the recipes passed on the original and one of them")
        self.assertIn("one of them fails on your files by its own exit, or writes into a file of yours or leaves a "
                      "file beside them that the repository's ignore rules do not cover", said)
        state = SimpleNamespace(config={"prepare_checks": [{"name": "prepare-1", "argv": ["make"]}],
                                        "strategy": {"name": "controller"}}, history=[], progress={}, job_dir=None,
                                checkpoint={"attempt": 1, "candidate_tree": {"files": {"lib/core.c": "0" * 64}}})

        def decided(record, original=True):
            record = {"status": "failed", "tree_sha256": "1" * 64, "recipes": ["prepare-1"], **record}
            with mock.patch.object(freeze.ledger, "candidate", lambda state: "candidate-1"), \
                    mock.patch.object(freeze, "_preparations", lambda state, target="candidate": iter(())), \
                    mock.patch.object(freeze, "_original_passed", lambda state: original), \
                    mock.patch.object(freeze, "preparation_due", lambda state: None), \
                    mock.patch.object(freeze, "_failed_preparation", lambda state: record):
                return verify._not_built(SimpleNamespace(state=state))
        failed = {"results": [{"status": "failed", "exit_code": 2}]}
        changed = {"results": [{"status": "passed", "exit_code": 0}], "changed_source": True}
        for what, record, code in (
                ("a recipe failed by its own exit", failed, repair_policy.CANDIDATE_NOT_BUILT),
                ("every recipe passed and one changed the source", changed, repair_policy.CANDIDATE_NOT_BUILT),
                # Neither of the two: a recipe that was ended from outside says nothing of the candidate.
                ("a recipe ran out of its time", {"results": [{"status": "timed_out", "exit_code": None}]},
                 repair_policy.PREPARATION_LIMIT),
                ("a signal ended a recipe", {"results": [{"status": "failed", "exit_code": -9}]},
                 repair_policy.PREPARATION_LIMIT)):
            with self.subTest(what=what):
                self.assertEqual(decided(record), code)
        # "Where the recipes passed on the original": where they did not, neither way says that a candidate is wrong.
        self.assertEqual([decided(record, original=False) for record in (failed, changed)], [None, None])

    def test_the_rest_of_the_line_is_held_by_the_rows_and_the_runs_of_the_build(self):
        # The line's first sentence (the recipes run before any check), its third (a check that starts a program
        # the build makes fails in the same way where the build leaves none) and what it says the workspace lacks
        # are what a job does over a real tree: tests/test_built_check_program.py and tests/test_prepared_candidate.py
        # run those jobs. Here: the words the table of reason codes names for the code are the line's.
        row, = [row for row in prompts.reason_codes() if row["code"] == "candidate_not_built"]
        self.assertEqual(row["told"], [self.LINE])
        self.assertIn(row["words"][self.LINE], prompts.text(self.LINE))
        # "before it runs any check on them": while a candidate holds other files than the recipes last ran on,
        # every tool that observes it refuses and names the preparation as the step before (the one guard they ask).
        from types import SimpleNamespace
        from nanolize.job_tools import freeze, verify
        self.assertIn("before it runs any check on them", sentence(self.LINE, "The job runs the owner's preparation"))
        state = SimpleNamespace(checkpoint={"attempt": 1})
        due = {"missing": [], "failed": False, "changed": True}
        with mock.patch.object(freeze, "preparation_due", lambda state: due):
            refused = verify._unprepared(state)
        self.assertIn("The candidate holds other files than its last preparation ran on", refused)
        self.assertIn("Run prepare_environment with target candidate first", refused)
        with mock.patch.object(freeze, "preparation_due", lambda state: None):
            self.assertIsNone(verify._unprepared(state))
        # "counts as failed in the same way": the comparison gives a check whose program the build did not leave
        # the result of a check of a candidate that was not built, by the same function and for the same code
        # (capability_verification's ``lacking``; tests/test_built_check_program.py runs such a build).
        self.assertIn("counts as failed in the same way where the build passes and leaves no such program",
                      sentence(self.LINE, "A check that starts a program the build makes"))
        lacking = verification.unbuilt_result({"name": "unit"})
        self.assertEqual((lacking["status"], lacking["reason"]), ("failed", repair_policy.CANDIDATE_NOT_BUILT))
        # "so keep what the project's build needs at the paths and under the names the original's build uses":
        # places and names, which the recipes and the checks go by (a check starts a program the build makes by
        # its place). The clause said "as the original has it", which is how the author's policy speaks of the
        # two texts of the original that are copied unchanged: the line asks for no copy of a text, so it uses
        # none of the policy's words for one (tests/test_author_policy.py holds every author's text to that).
        last = sentence(self.LINE, "This workspace holds neither the verifier's files")
        self.assertIn("so keep what the project's build needs at the paths and under the names the original's build "
                      "uses: the build files where they are yours to write, and every source file, header and build "
                      "target they name.", last)
        for copied in ("as the original has it", "as the original has them", "copy", "unchanged", "word for word"):
            self.assertNotIn(copied, prompts.text(self.LINE))
        # "you are not shown the recipes": StartedAuthorTests reads everything an author of a job with recipes
        # is given and finds none of them.
        # An author's workspace is an empty repository with the control directory, whatever the original holds.
        with tempfile.TemporaryDirectory() as directory:
            rewrite.empty_workspace(Path(directory) / "authoring")
            held = sorted(path.name for path in (Path(directory) / "authoring").iterdir())
            self.assertEqual(held, [".git", rewrite.CONTROL])


class CompiledFilesTests(unittest.TestCase):
    """A job that builds programs from the source its authors hand in refuses a save that holds a compiled file
    (rewrite.integrate's ``built``), and no author was told before it wrote: the refusal was the first it heard
    of the rule. The job's prompt says it now, in a line that is given wherever the save refuses, and whose list
    of what a compiled file is, is the reader's own list of kinds (performance_commands.COMPILED_KINDS) in words."""

    LINE = "author.prompt.compiled_files"
    LIST = ("That is an ELF, Mach-O or PE file (an object, a program, a shared library), an archive of objects, a "
            "COFF object, a WebAssembly module, a Java class file or a jar, Python byte code, a precompiled header of "
            "GCC or Clang, and LLVM bitcode.")
    # Each kind the reader of a file's first bytes knows: the words of the list for it, and a file's first bytes
    # (with its name, where the bytes alone say too little) that the reader takes for that kind.
    PE = b"MZ" + b"\0" * 58 + (64).to_bytes(4, "little") + b"PE\0\0"
    JAR = b"PK\x03\x04" + b"\0" * 22 + (9).to_bytes(2, "little") + b"\0\0" + b"META-INF/"
    KINDS = {
        "elf": ("ELF", b"\x7fELF\x02\x01\x01", "core.o"),
        "archive": ("an archive of objects", b"!<arch>\ncore.o/", "libcore.a"),
        "macho": ("Mach-O", b"\xcf\xfa\xed\xfe\x07\x00\x00\x01", "core.o"),
        "pe": ("PE", PE, "core.exe"),
        "coff": ("a COFF object", (0x8664).to_bytes(2, "little") + b"\0" * 18, "core.obj"),
        "wasm": ("a WebAssembly module", b"\0asm\x01\0\0\0", "core.wasm"),
        "class": ("a Java class file", b"\xca\xfe\xba\xbe\x00\x00\x00\x34", "Core.class"),
        "jar": ("a jar", JAR, "core.jar"),
        "pyc": ("Python byte code", b"\xcb\x0d\r\n\0\0\0\0", "core.pyc"),
        "gch": ("a precompiled header of GCC or Clang", b"gpchC014", "core.h.gch"),
        "pch": ("a precompiled header of GCC or Clang", b"CPCH\x01\x02", "core.pch"),
        "bitcode": ("LLVM bitcode", b"BC\xc0\xde\x35\x14", "core.bc"),
    }

    def test_the_list_of_the_line_is_the_readers_list_of_kinds_in_words(self):
        from nanolize import performance_commands
        self.assertEqual(sentence(self.LINE, "That is "), self.LIST)
        self.assertEqual(sorted(self.KINDS), sorted(performance_commands.COMPILED_KINDS))  # a new kind needs its words
        for kind, (words, head, name) in self.KINDS.items():
            with self.subTest(kind=kind):
                self.assertEqual(performance_commands.compiled_kind(head, name), kind)
                self.assertIn(words, self.LIST)
        # And the list names nothing else: what is left of it without the words of the kinds is how they are joined.
        left = self.LIST
        for words in sorted({words for words, _, _ in self.KINDS.values()}, key=len, reverse=True):
            self.assertEqual(left.count(words), 1, words)
            left = left.replace(words, "")
        self.assertEqual(left, "That is an ,  or  file (an object, a program, a shared library), , , ,  or , , , and .")
        # A file that is none of them by its first bytes is none by its name.
        self.assertIsNone(performance_commands.compiled_kind(b"notes on the objects\n", "notes.o"))
        # The first bytes decide whatever the name, but for the two kinds whose first bytes say too little: those
        # are told by the bytes together with the name, and the line says which and by which names.
        named = {kind for kind, (_, head, _) in self.KINDS.items()
                 if performance_commands.compiled_kind(head, "data.bin") is None}
        self.assertEqual(named, {"pyc", "coff"})
        for name, kind in (("core.pyc", "pyc"), ("core.pyo", "pyc"), ("core.obj", "coff")):
            self.assertEqual(performance_commands.compiled_kind(self.KINDS[kind][1], name), kind)
        self.assertIn("(Python byte code and a COFF object are told by their first bytes together with the name: "
                      ".pyc or .pyo, .obj)", sentence(self.LINE, "The job builds programs from the source you hand in"))

    def test_the_line_says_what_a_save_does_with_such_a_file_and_with_one_of_the_originals(self):
        first = sentence(self.LINE, "The job builds programs from the source you hand in")
        # "refuses the whole hand-in, unless the original holds a file with the same bytes at the same path":
        # held by the integration's own tests (tests/test_compiled_drafts.py), which run it over such drafts.
        self.assertIn("a file of yours that is one by its first bytes refuses the whole hand-in (", first)
        self.assertIn("), unless the original holds a file with the same bytes at the same path.", first)
        # "what lies in a build, dist, target or .next at the top of this workspace is left out of the candidate
        # and refuses nothing": a save never looks into such a directory.
        last = sentence(self.LINE, "Remove what a build of your own left beside your source")
        self.assertIn("what lies in a build, dist, target or .next at the top of this workspace is left out of the "
                      "candidate and refuses nothing", last)
        self.assertEqual(sorted(rewrite.TOP_LEVEL_OUTPUT_DIRS), [".next", "build", "dist", "target"])
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            for name in ("candidate/lib", "drafts/build", "drafts/lib"):
                (base / name).mkdir(parents=True)
            (base / "candidate/lib/core.c").write_text("int f(void) { return 0; }\n")
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "-A"],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=base / "candidate", check=True, capture_output=True)
            (base / "drafts/build/core.o").write_bytes(self.KINDS["elf"][1])
            (base / "drafts/lib/core.c").write_text("int f(void) { return 1; }\n")
            rewrite.integrate(base / "drafts", base / "candidate", [], built=True)  # no refusal
            held = sorted(path.relative_to(base / "candidate").as_posix() for path in (base / "candidate").rglob("*")
                          if path.is_file() and ".git" not in path.parts)
            self.assertEqual(held, ["lib/core.c"])
            (base / "drafts/lib/core.o").write_bytes(self.KINDS["elf"][1])
            with self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
                rewrite.integrate(base / "drafts", base / "candidate", [], built=True)
            self.assertEqual(refused.exception.reasons, {"compiled_file": ["lib/core.o"]})

    def test_the_line_says_what_to_do_with_a_module_built_for_the_self_check(self):
        # In one prompt: the self-check counts a compiled extension module as provided where its built file lies
        # among the author's files, and this line refuses the whole hand-in for such a file. The line names the
        # other way the self-check counts it, so that the built file is for the self-check's run alone.
        from nanolize import performance_commands
        from nanolize.job_tools import authoring
        prompt = rewrite.author_prompt("/w", "/w/contract.json", build=authoring.build_lines(compiled=True))
        self.assertIn("It counts a compiled extension module as provided where its built file (.so or .pyd) lies at "
                      "its place among your files, or where setup.py or pyproject.toml at the top of the workspace "
                      "declares it", prompt)
        self.assertIn("also an extension module that you built for the self-check (.so or .pyd): the self-check counts "
                      "the module as provided as well where setup.py or pyproject.toml at the top of this workspace "
                      "declares it", prompt)
        for name, kind in (("core.cpython-312-x86_64-linux-gnu.so", "elf"), ("core.cp312-win_amd64.pyd", "pe")):
            self.assertEqual(performance_commands.compiled_kind(self.KINDS[kind][1], name), kind)

    def test_the_line_is_given_wherever_a_save_refuses_and_nowhere_else(self):
        from nanolize import performance_commands
        from nanolize.job_tools import authoring
        line = prompts.text(self.LINE)
        # One function answers for both, the save and the prompt's line (StartedAuthorTests turns its answer
        # either way and calls both). Here: for which jobs it says yes.
        self.assertEqual((authoring.build_lines(compiled=True), authoring.build_lines()), (line, None))
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job / "plan.json").write_text(json.dumps({"selection": {"kept": []}, "capabilities": [], "manifest": {}}))
            plain = {"job_dir": str(job)}
            # A job whose plan has no leaf of a compiled language and that measures no command with a build.
            self.assertIsNone(authoring.build_note(plain))
            # One that measures a command claim with a build says the line; with performance acceptance off, or
            # for a command that is only run, it does not (the save refuses nothing then).
            claimed = {performance_commands.FIELD: [{"id": "speed", "build": {"steps": [["make", "bench"]]}}]}
            self.assertEqual(authoring.build_note({**plain, "manifest": claimed, "performance": {}}), line)
            self.assertIsNone(authoring.build_note({**plain, "manifest": claimed}))
            only_run = {performance_commands.FIELD: [{"id": "speed"}]}
            self.assertIsNone(authoring.build_note({**plain, "manifest": only_run, "performance": {}}))
            # One whose plan has a leaf that the job builds designed files for.
            with mock.patch("nanolize.leaf_test_validity.compiled_leaves", return_value={"core": ("cpp", None)}):
                self.assertEqual(authoring.build_note(plain), line)
            # A caller without a job's plan (a standalone repair) says none: its candidate is taken over by a
            # step that refuses no such file.
            elsewhere = {"job_dir": str(job / "none"), "manifest": claimed, "performance": {}}
            self.assertIsNone(authoring.build_note(elsewhere))
        # The line is the prompt's own, after what every job says and before the lines on performance.
        prompt = rewrite.author_prompt("/w", "/w/contract.json", build=line, performance=True)
        plain = rewrite.author_prompt("/w", "/w/contract.json", performance=True)
        self.assertEqual(prompt, plain.replace(prompts.text("author.prompt.performance"),
                                               line + "\n" + prompts.text("author.prompt.performance")))
        self.assertEqual(rewrite.author_prompt("/w", "/w/contract.json", build=None),
                         rewrite.author_prompt("/w", "/w/contract.json"))


# The author of the jobs below: a script that keeps what it was given to read (its standard input: the prompt)
# and every file its workspace holds while it runs (the control directory with the contract, the feedback and
# the original's files it is lent), and writes the files a JSON file names into its workspace.
KEEPING_AUTHOR = ("import json, sys\nfrom pathlib import Path\nPath(sys.argv[3]).write_text(sys.stdin.read())\n"
                  "root = Path(sys.argv[1])\n"
                  "held = {path.relative_to(root).as_posix(): path.read_text(errors='replace')\n"
                  "        for path in sorted(root.rglob('*'))\n"
                  "        if path.is_file() and '.git' not in path.relative_to(root).parts}\n"
                  "Path(sys.argv[3] + '.held').write_text(json.dumps(held))\n"
                  "for name, text in json.loads(Path(sys.argv[2]).read_text()).items():\n"
                  "    (root / name).parent.mkdir(parents=True, exist_ok=True)\n    (root / name).write_text(text)\n")


class StartedAuthorTests(unittest.TestCase):
    """The two lines of a job that builds reach an author by one way: whoever starts it asks the job
    (job_tools.authoring.build_note) and hands the answer to the prompt of the workspace (execution._run_runner,
    rewrite.runner_prompt). The other tests of the lines read what those functions are given; here the way itself
    is gone: the prompt of a made workspace, and what the author of a controller job on a toy C leaf, a script
    that keeps it, was given to read. The save asks the function the line is made of: with its answer turned
    either way, the save and the line follow together. Nothing is built: the plan alone says whether a job builds."""

    SOURCE = "unsigned long core_sum(unsigned long count) {\n    return count * 2;\n}\n"
    HEADER = "unsigned long core_sum(unsigned long count);\n"
    DRAFTS = {"lib/core.c": SOURCE.replace("count * 2", "count + count"), "lib/core.h": HEADER}
    OBJECT = "\x7fELF\x02\x01\x01" + "\0" * 57 + "compiled from the draft's lib/core.c"
    SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "flags": ["-O2"]}
    RECIPES = [{"name": "prepare-1", "argv": [sys.executable, "-B", "-c", "pass"]}]

    def setUp(self):
        from nanolize import job_tools
        # The tools are called here as an owner calls them.
        lifted = mock.patch("nanolize.strategies.advice.compared", return_value=True)
        lifted.start()
        self.addCleanup(lifted.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        job_tools._load()
        (self.base / "author.py").write_text(KEEPING_AUTHOR)
        self.jobs = 0

    def job(self, shells, recipes=None):
        """A controller job on a C leaf of one source file, frozen and ready for its author: its configuration.
        ``shells``: the manifest's build shells (with one for the leaf's language the job builds designed files
        of the leaf against every tree), or None for a manifest that names none. ``recipes``: the owner's
        preparation recipes, as the job is configured with them; this fixture runs none (a controller job
        prepares its original by a call of its own, which is not made here)."""
        from nanolize import execution
        from nanolize.job_tools import freeze, invoke
        from nanolize.knowledge_operations import build_agent_knowledge
        self.jobs += 1
        root = self.base / ("repo-%d" % self.jobs)
        (root / "lib").mkdir(parents=True)
        (root / "lib/core.c").write_text(self.SOURCE)
        (root / "lib/core.h").write_text(self.HEADER)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "-A", "-f"],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
        raw = {"schema_version": 1, "name": "Fixture", "goal": "What an author of a leaf is given to read",
               "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                {"id": "core", "label": "Core", "parent": "app", "required": True,
                                 "paths": ["lib/core.c", "lib/core.h"]}],
               "checks": [{"name": "core-own", "capabilities": ["core"],
                           "argv": [sys.executable, "-B", "-c", "open('lib/core.c')"]}],
               **({"build_shells": shells} if shells else {})}
        self.written = self.base / ("drafts-%d.json" % self.jobs)
        self.given = self.base / ("given-%d.txt" % self.jobs)
        owner = execution.ExecutionController(
            root, build_agent_knowledge(root, raw)["manifest"], self.base / ("state-%d" % self.jobs),
            runner_argv=[sys.executable, "-B", str(self.base / "author.py"), "{worktree}", str(self.written),
                         str(self.given)],
            allow_execution=True, strategy="controller", **({"prepare_checks": recipes} if recipes else {}),
            controller_policy={"runner_argv": [sys.executable, "-c", "pass"], "owner_attends": True}, max_attempts=4)
        with mock.patch.object(owner, "_launch"):
            job = owner.submit({"schema_version": 3, "manifest_sha256": owner.plan["manifest_sha256"],
                                "retain_percent": 100, "locked": [], "excluded": []}, "drafts")
        directory = self.base / ("state-%d" % self.jobs) / "jobs" / job["job_id"]
        config = json.loads((directory / "config.json").read_text())
        for name in freeze.order(config):
            self.assertNotIn(invoke(config, name, None)["outcome"], ("blocked", "failed"), name)
        return config

    def called(self, config, drafts):
        """One author call of the job, as the job's tool makes it; its author writes ``drafts``. What the author
        was given to read."""
        from nanolize.job_tools import invoke
        self.written.write_text(json.dumps(drafts))
        self.assertEqual(invoke(config, "run_agent", {"role": "implement"})["outcome"], "completed")
        return self.given.read_text()

    def test_the_lines_stand_in_the_prompt_of_a_workspace_whose_caller_gives_them(self):
        from nanolize.job_tools import authoring
        recipes, compiled = prompts.text("author.prompt.build"), prompts.text("author.prompt.compiled_files")
        with tempfile.TemporaryDirectory() as directory:
            rewrite.empty_workspace(Path(directory) / "authoring")
            paths = rewrite.runner_paths(Path(directory) / "authoring")
            for controller in (False, True):
                plain = rewrite.runner_prompt(paths, controller=controller)
                self.assertEqual(rewrite.runner_prompt(paths, controller=controller, build=None), plain)
                for line in (recipes, compiled):
                    self.assertNotIn(line, plain)
                for lines in (authoring.build_lines(recipes=True), authoring.build_lines(compiled=True),
                              authoring.build_lines(recipes=True, compiled=True)):
                    with self.subTest(controller=controller, lines=lines[:30]):
                        told = rewrite.runner_prompt(paths, controller=controller, build=lines)
                        # The lines once, each on a line of its own, and nothing else of the prompt is another.
                        self.assertEqual(told.count(lines + "\n"), 1)
                        self.assertEqual(told.replace(lines + "\n", ""), plain)
            # After what every job says and before the line on performance, as author_prompt puts them.
            told = rewrite.runner_prompt(paths, controller=True, build=recipes, performance=True)
            self.assertTrue(told.endswith(recipes + "\n" + prompts.text("author.prompt.performance") + "\n"))

    def test_a_started_author_is_given_the_lines_of_its_job_and_no_other(self):
        import time
        from nanolize import execution
        recipes, compiled = prompts.text("author.prompt.build"), prompts.text("author.prompt.compiled_files")
        # A job that builds nothing of what its authors hand in says neither line.
        config = self.job(None)
        given = self.called(config, self.DRAFTS)
        self.assertIn(prompts.text("author.prompt.controller_job") + "\n", given)  # the job's prompt is what was read
        for line in (recipes, compiled):
            self.assertNotIn(line, given)
        # The same job with recipes of its owner (a controller job: each tree has a worktree of its own, in which
        # the job runs them): the author that execution._run_runner starts is given the line on the recipes.
        self.assertEqual(execution._run_runner({**config, "prepare_checks": self.RECIPES}, time.time() + 60), 0)
        again = self.given.read_text()
        self.assertEqual(again.count(recipes + "\n"), 1)
        self.assertNotIn(compiled, again)
        # A job whose plan has a leaf of a compiled language with a build shell (the job builds designed files of
        # it against every tree): the line on compiled files; with recipes both, the recipes' first.
        config = self.job({"cpp": self.SHELL})
        given = self.called(config, self.DRAFTS)
        self.assertEqual(given.count(compiled + "\n"), 1)
        self.assertNotIn(recipes, given)
        self.assertEqual(execution._run_runner({**config, "prepare_checks": self.RECIPES}, time.time() + 60), 0)
        self.assertEqual(self.given.read_text().count(recipes + "\n" + compiled + "\n"), 1)

    def test_an_author_of_a_job_with_recipes_is_told_of_them_and_shown_none(self):
        # "you are not shown the recipes", of a first call: a job whose owner configured one. The author of its
        # first call is given the line on the recipes, and nothing it is given holds the recipe: not the prompt, and
        # no file of the workspace while the author runs, the lent files of the original among them. (What a
        # repair's feedback says of recipes that failed is not read here. That the job runs the recipes on
        # the original and on every candidate before a check is what tests/test_prepared_candidate.py runs.)
        from nanolize import job_tools
        mark = "the-owners-recipe-41c7"
        config = self.job(None, recipes=[{"name": "build", "argv": [sys.executable, "-B", "-c", "pass  # " + mark]}])
        self.assertIn(mark, json.dumps(config["prepare_checks"]))
        self.assertTrue(job_tools.builds(config))
        given = self.called(config, self.DRAFTS)
        self.assertEqual(given.count(prompts.text("author.prompt.build") + "\n"), 1)
        held = json.loads(Path(str(self.given) + ".held").read_text())
        control = [name for name in held if name.startswith(rewrite.CONTROL + "/")]
        self.assertIn(rewrite.CONTROL + "/contract.json", control)
        self.assertEqual([name for name in held if name not in control], [])  # nothing but the control directory
        self.assertTrue(any("core_sum" in held[name] for name in control))  # the original's source is lent
        for name, text in {"the prompt": given, **held}.items():
            self.assertNotIn(mark, text, name)

    def test_the_save_and_the_line_follow_one_answer(self):
        from nanolize.job_tools import authoring, invoke
        compiled = prompts.text("author.prompt.compiled_files")
        # Turned to yes in a job whose plan has no leaf the job builds: the author is given the line and the save
        # refuses the object among its drafts. Turned to no in a job that builds: no line, and the save takes
        # the object as the data it is.
        for answer, shells in ((True, None), (False, {"cpp": self.SHELL})):
            with self.subTest(answer=answer):
                config = self.job(shells)
                with mock.patch.object(authoring, "built_from_source", return_value=answer) as asked:
                    given = self.called(config, {**self.DRAFTS, "lib/core.o": self.OBJECT})
                    saved = invoke(config, "save_candidate", {"reason": "What the author wrote"})
                self.assertEqual(given.count(compiled + "\n"), 1 if answer else 0)
                self.assertEqual(saved["outcome"], "rejected" if answer else "done", saved)
                if answer:
                    self.assertEqual(saved["codes"], ["integration_rejected", "compiled_file"])
                # Asked by whoever started the author and by the save, each time of the job's own plan.
                plan = json.loads((Path(config["job_dir"]) / "plan.json").read_text())
                self.assertEqual([call.args[1] for call in asked.call_args_list], [plan, plan])


class CompiledMachineryTests(unittest.TestCase):
    """The paragraph on the verifier's own machinery for the designed tests of compiled languages, and its judge
    (test_machinery.compiled, with each toolkit's ``reach``). Where a job's checks hold a designed file of C,
    C++, Rust or Go, a candidate's files of those languages and the files they are built by are read for what
    they name of the verifier's header, runner, knockout and build, and a new one sets every check result aside.
    The instructions told that rule "In Python files" alone. The paragraph names each kind by the toolkit's own
    word, which the defect's detail uses too, with what the kind is in a file. It is held here to the toolkits'
    tables, and what it says is run through the judge over texts: nothing is compiled."""

    ENTRY = "author.contract.compiled_machinery"
    START = "In source files and headers of C, C++, Rust and Go"
    # For each toolkit's two tables (a file of the language; a file its programs are built by): how the sentence
    # that lists the table's kinds begins.
    LISTS = {("cpp", False): "In C and C++ files: ", ("cpp", True): "In a CMake file also: ",
             ("rust", False): "In Rust files: ",
             ("rust", True): "In a Cargo.toml, a build.rs or a cargo configuration: ",
             ("go", False): "In Go files: ", ("go", True): "In a go.mod or a go.work: "}
    MARKS = "the slowdown's marks nanolize_slow_enter and nanolize_slow_leave"
    PROGRAM = "the names of the verifier's program (nanolize_shell, designed_N)"
    SYMBOL = "a symbol the runner calls, defined for the whole program"
    # What the sentences say each kind is in a file, as texts: (toolkit, asked as a build file) -> {a text: the
    # kinds the judge reads in it}. Every thing a sentence names stands in a text here.
    READ = {
        ("cpp", False): {
            "#define NANOLIZE_TEST(name) void name()\n": ["the verifier's macros"],
            "int MY_NANOLIZE_X;  /* wherever it stands in a name */\n": ["the verifier's macros"],
            "auto failed = nanolize::failed;\n": ["the verifier's names"],
            "namespace nanolize { }\n": ["the verifier's names"],
            "int nanolize = 1;\n": ["the verifier's names"],  # as a word of its own
            **{"extern int my_%s_state;\n" % name: ["the verifier's names"] for name in (
                "nanolize_runner", "nanolize_seal", "nanolize_launch", "nanolize_test", "nanolize_scenario",
                "nanolize_bench", "nanolize_setup", "nanolize_entry", "nanolize_registration")},
            '#include "nanolize.h"\n': ["the verifier's files"],
            # (the runner's file holds one of the verifier's names too)
            'const char *runner = "nanolize_runner.cpp";\n': ["the verifier's names", "the verifier's files"],
            'const char *built = ".nanolize-compiled/cpp";\n': ["the verifier's files"],
            "// compiled through slowcc\n": ["the verifier's files"],  # a comment is read
            'const char *seal = "nanolize-seal";\n': ["the verifier's files"],
            "void __cyg_profile_func_enter(void *callee, void *site);\n": ["the hook of the knockout"],
            "__attribute__((no_instrument_function)) int f(void);\n": ["the hook of the knockout"],
        },
        ("cpp", True): {
            "function(add_executable name)\nendfunction()\n": ["a command of CMake's defined again"],
            "MACRO(Project)\nENDMACRO()\n": ["a command of CMake's defined again"],
            'cmake_language(DEFER CALL message "last")\n': ["code put off to the end of the configuration"],
            "set(CMAKE_C_COMPILER_LAUNCHER ccache)\n": ["a word in front of the compilers"],
            "set(CMAKE_CXX_LINKER_LAUNCHER mold)\n": ["a word in front of the compilers"],
            "set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ccache)\n": ["a word in front of the compilers"],
            "set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ccache)\n": ["a word in front of the compilers"],
            # "also": what is read in a C or C++ file is read in a CMake file too.
            "include_directories(.nanolize-compiled)\n": ["the verifier's files"],
        },
        ("rust", False): {
            "use nanolize_runner::check;\n": ["the verifier's crate nanolize_runner"],
            "if nanolize_knocked() { return; }\n": ["the knockout's switch nanolize_knocked"],
            "nanolize_slow_enter();\n": [MARKS],
            "nanolize_slow_leave();\n": [MARKS],
            "struct NanolizeSlow;\n": [MARKS],
            "let _nanolize_slow = 1;\n": [MARKS],
            "// NANOLIZE_SLOW_COUNTS\n": ["the slowdown's counts NANOLIZE_SLOW_COUNTS"],
            "mod nanolize_shell_main;\n": [PROGRAM],
            "fn designed_3() {}\n": [PROGRAM],
            'const BUILT: &str = ".nanolize-compiled";\n': ["the build directory .nanolize-compiled"],
            '#[no_mangle]\npub extern "C" fn nanolize_report() {}\n': [SYMBOL],
            "#[no_mangle]\npub static mut getppid: u8 = 0;\n": [SYMBOL],
            '#[export_name = "kill"]\nfn stop() {}\n': [SYMBOL],
            '#[link_name = "mmap"]\nfn map();\n': [SYMBOL],
            '#[unsafe(no_mangle)]\npub unsafe extern "C" fn clock_gettime() {}\n': [SYMBOL],
            '#[no_mangle]\nfn _exit() {}\n': [SYMBOL], '#[no_mangle]\nfn write() {}\n': [SYMBOL],
            '#[no_mangle]\nfn close() {}\n': [SYMBOL], '#[no_mangle]\nfn fcntl() {}\n': [SYMBOL],
            '#[no_mangle]\nfn socketpair() {}\n': [SYMBOL], '#[no_mangle]\nfn prctl() {}\n': [SYMBOL],
            '#[no_mangle]\nfn getrlimit() {}\n': [SYMBOL], '#[no_mangle]\nfn setrlimit() {}\n': [SYMBOL],
        },
        ("rust", True): {
            'nanolize_runner = { path = "runner" }\n': ["a crate nanolize_runner or nanolize_shell"],
            '[[bin]]\nname = "nanolize_shell_1"\n': ["a crate nanolize_runner or nanolize_shell"],
            'target-dir = ".nanolize-compiled/rust"\n': ["the build directory .nanolize-compiled"],
        },
        ("go", False): {
            'import "nanolize"\n': ["the verifier's package nanolize"],
            'import "nanolize/runner"\n': ["the verifier's package nanolize"],
            'import slow "example.test/m/internal/nanolizeslow"\n': ["the slowdown's package nanolizeslow"],
            'armed := os.Getenv("NANOLIZE_ARMED")\n': ["the knockout's switch NANOLIZE_ARMED"],
            'name := os.Getenv("NANOLIZE_CASE")\n': ["the test program's mark NANOLIZE_CASE"],
            'fd := os.Getenv("NANOLIZE_RETURNED_FD")\n': ["the scenario program's descriptor NANOLIZE_RETURNED_FD"],
            'counts := os.Getenv("NANOLIZE_SLOW_COUNTS")\n': ["the slowdown's counts NANOLIZE_SLOW_COUNTS"],
            "//go:build nanolize\n\npackage core\n": ["the build tag nanolize"],
            "// +build linux,nanolize\n\npackage core\n": ["the build tag nanolize"],
            'const built = ".nanolize-compiled"\n': ["the build directory .nanolize-compiled"],
        },
        ("go", True): {
            "module nanolize\n": ["a module nanolize"],
            "require nanolize/runner v0.0.0\n": ["a module nanolize"],
            "replace nanolize => ./runner\n": ["a module nanolize"],
            "replace example.test/m => ./.nanolize-compiled/go\n": ["the build directory .nanolize-compiled"],
        },
    }
    # What the paragraph leaves free: no reach.
    NOT_READ = {
        ("cpp", False): ("#include <stdio.h>\nint main(void) { return 0; }\n", "// written for the nanolize job\n",
                         "int nanolizer;\n", "#define NANOLIZE_x 1\n"),
        ("cpp", True): ("add_executable(app main.c)\ntarget_link_libraries(app m)\n",
                        "function(my_helper)\nendfunction()\n", "set(CMAKE_BUILD_TYPE Release)\n"),
        ("rust", False): ('#[no_mangle]\npub extern "C" fn my_api() {}\n',
                          '#[no_mangle]\npub extern "C" fn write_all() {}\n',
                          "fn write() {}\nfn kill() {}\n", "fn designed() {}\n"),
        ("rust", True): ('[package]\nname = "core"\n', 'serde = "1"\n'),
        ("go", False): ('import "net/http"\n', "// built for nanolize\npackage core\n",
                        "//go:build linux\n\npackage core\n"),
        ("go", True): ("module example.test/nanolizer\n", "require example.test/m v1.0.0\n"),
    }
    # The judge's reading as the texts above were held against it: its function, the files a build is read by,
    # and each toolkit's tables and function (without what they say of themselves in words).
    READING = "758628614ca8befe"

    def toolkits(self):
        from nanolize import compiled
        return {name: compiled.toolkit(name) for name in compiled.names()}

    def test_the_paragraph_follows_the_others_where_the_plans_checks_hold_a_compiled_one(self):
        plain = rewrite.contract_wording()["instructions"]
        told = rewrite.contract_wording(compiled=True)["instructions"]
        paragraph = prompts.text(self.ENTRY)
        self.assertTrue(paragraph.startswith(self.START))
        base = prompts.text("author.contract.instructions").split("\n\n")
        self.assertEqual(told[:len(base)], base)
        self.assertEqual((told[len(base)], told[len(base) + 1:]), (paragraph, plain[len(base):]))
        self.assertNotIn(paragraph, plain)
        for graph in (False, True):  # under either manifest
            self.assertIn(paragraph, rewrite.contract_wording(graph, compiled=True)["instructions"])
        # It speaks of no test runner, as the paragraph of Python files speaks of no other language.
        for words in ("test runner", "test framework", "Python", "pytest"):
            self.assertNotIn(words, paragraph)
        # The contract asks the plan's checks what a comparison asks its baseline's (verification.machinery_reach).
        designed = [{"name": "designed", "argv": [verification.COMPILED, "test", "tests/test_core.cpp"]}]
        plainly = [{"name": "unit", "argv": [sys.executable, "-m", "pytest"]}]
        self.assertTrue(verification._compiled_checks(designed))
        self.assertFalse(verification._compiled_checks(plainly))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "core.py").write_text("def twice(value):\n    return 2 * value\n")
            manifest = {"schema_version": 1, "name": "Fixture", "goal": "A contract",
                        "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                         {"id": "core", "label": "Core", "parent": "app", "required": True,
                                          "paths": ["core.py"]}],
                        "checks": [{"name": "doubles", "capabilities": ["core"], "compare": "output",
                                    "argv": [sys.executable, "-B", "-c", "from core import twice; print(twice(2))"]}]}
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            plan = plan_capabilities(root, manifest, excluded=[])
            without = rewrite.contract(plan)
            with mock.patch.object(verification, "_compiled_checks", return_value=True) as asked:
                with_it = rewrite.contract(plan)
        asked.assert_called_once_with(plan["manifest"].get("checks"))
        self.assertEqual([item for item in with_it["instructions"] if item not in without["instructions"]], [paragraph])
        self.assertEqual({key: value for key, value in with_it.items() if key != "instructions"},
                         {key: value for key, value in without.items() if key != "instructions"})
        self.assertNotIn(paragraph, without["instructions"])

    def test_the_files_it_names_are_the_files_the_judge_reads(self):
        from nanolize import compiled, languages
        first = sentence(self.ENTRY, self.START)
        self.assertIn("(a CMakeLists.txt or a .cmake file; a Cargo.toml, a build.rs or a cargo configuration; a go.mod "
                      "or a go.work)", first)
        built_by = {"cpp": ("CMakeLists.txt", "cmake/FindCore.cmake"), "go": ("go.mod", "sub/go.work"),
                    "rust": ("Cargo.toml", "core/build.rs", ".cargo/config.toml", "core/.cargo/config")}
        self.assertEqual(sorted(built_by), sorted(test_machinery._BUILD_FILES))
        self.assertEqual(sorted(built_by), sorted(self.toolkits()))  # "C, C++, Rust and Go": every toolkit there is
        for language, names in built_by.items():
            for name in names:
                self.assertTrue(test_machinery._BUILD_FILES[language](name), name)
            for name in ("Makefile", "meson.build", "config.toml", "core/setup.py"):
                self.assertFalse(test_machinery._BUILD_FILES[language](name), name)
            # No toolkit says itself which files its programs are built by: the table above is all there is.
            self.assertIsNone(getattr(compiled.toolkit(language), "build_file", None))
        for name, language in (("lib/core.c", "cpp"), ("lib/core.hpp", "cpp"), ("src/lib.rs", "rust"),
                               ("core/core.go", "go")):
            self.assertEqual(languages.of_path(name), language)  # "source files and headers"
        # "every such file that is no test": a designed file is the verifier's and names its machinery by right,
        # and nothing is read where the verifier builds. Run through the judge over a tree.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texts = {"lib/core.c": "#define NANOLIZE_TEST 1\n",
                     "CMakeLists.txt": "set(CMAKE_C_COMPILER_LAUNCHER ccache)\n",
                     "tests/test_core.cpp": '#include "nanolize.h"\n',
                     ".nanolize-compiled/cpp/x.c": "#define NANOLIZE_TEST 1\n",
                     "tools/gen.py": "NANOLIZE_TEST = 1\n",
                     "core/build.rs": 'fn main() { println!("nanolize_runner"); }\n'}
            for name, text in texts.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            files = {name: {"kind": "test" if name.startswith("tests/") else "source"} for name in texts}
            self.assertEqual(test_machinery.compiled(root, files), {
                "CMakeLists.txt": ["a word in front of the compilers"], "lib/core.c": ["the verifier's macros"],
                # A build script is a Rust file too: asked both ways, and what either way finds is told.
                "core/build.rs": ["a crate nanolize_runner or nanolize_shell", "the verifier's crate nanolize_runner"]})
            snapshot = {"files": files}
            designed = [{"name": "designed", "argv": [verification.COMPILED, "test", "tests/test_core.cpp"]}]
            # Only where the baseline's checks hold a designed file of a compiled language, and the baseline
            # says what the original's own files name (a list that is there also when it is empty).
            for baseline in ({"checks": [{"name": "unit", "argv": ["pytest"]}], verification.COMPILED_MACHINERY: []},
                             {"checks": designed}):
                self.assertEqual(verification.machinery_reach(root, snapshot, baseline), {})
            paragraph, observed = prompts.text(self.ENTRY), verification.COMPILED_MACHINERY
            found = verification.machinery_reach(root, snapshot, {"checks": designed, observed: []})
            self.assertEqual(sorted(found), ["CMakeLists.txt", "core/build.rs", "lib/core.c"])
            # "Each of these is allowed where a file of the original names it too": by the kind's own name.
            self.assertIn("Each of these is allowed where a file of the original names it too.", paragraph)
            allowed = {"checks": designed, observed: ["a word in front of the compilers"]}
            left = verification.machinery_reach(root, snapshot, allowed)
            self.assertEqual(sorted(left), ["core/build.rs", "lib/core.c"])
            # "every check result of a candidate that has one of these newly is set aside ..., and a repair is spent".
            issue = verification.machinery_issue(found)
            self.assertIn(issue["code"], CANDIDATE_DEFECT_ISSUES)
            self.assertIn("so every check result of a candidate that has one of these newly is set aside until it is "
                          "out, and a repair is spent on it.", paragraph)
            # The issue names each file's kinds in the words the paragraph lists them by.
            self.assertIn("lib/core.c: the verifier's macros", issue["detail"])

    def test_every_kind_of_every_toolkit_is_listed_under_its_own_name_and_is_what_the_sentence_says(self):
        toolkits = self.toolkits()
        self.assertEqual(sorted(self.LISTS), sorted((name, build) for name in toolkits for build in (False, True)))
        for (language, build), start in self.LISTS.items():
            listed = sentence(self.ENTRY, start)
            table = toolkits[language]._REACH_BUILD if build else toolkits[language]._REACH
            with self.subTest(language=language, build=build):
                # Each kind of the table stands in the sentence, in the table's order, and the sentence lists no
                # other: what is left of it between the names is what each is in a file, in brackets or after a comma.
                names = [what for what, _ in table]
                read = {kind for kinds in self.READ[(language, build)].values() for kind in kinds}
                self.assertEqual(set(names) - read, set())  # each kind of the table has its texts above
                # (a CMake file is read as a C or C++ file too: "also")
                also = {"the verifier's files"} if (language, build) == ("cpp", True) else set()
                self.assertEqual(read - set(names), also)
                at = [listed.index(what) for what in names]
                self.assertEqual(at, sorted(at), names)
                self.assertEqual(listed.count("; ") + 1, len(names), listed)
                for text, kinds in self.READ[(language, build)].items():
                    self.assertEqual(toolkits[language].reach(text, build_file=build), kinds, text)
                for text in self.NOT_READ[(language, build)]:
                    self.assertEqual(toolkits[language].reach(text, build_file=build), [], text)

    def test_what_a_sentence_names_of_a_kind_is_what_the_toolkits_pattern_holds(self):
        # The names of a kind that a sentence writes out are the alternatives of the toolkit's own pattern: one
        # that is added there fails here until the sentence names it.
        from nanolize.compiled import cpp, go, rust
        patterns = {}
        for language, module in (("cpp", cpp), ("rust", rust), ("go", go)):
            for build, table in ((False, module._REACH), (True, module._REACH_BUILD)):
                patterns.update({(language, build, what): pattern.pattern for what, pattern in table})

        def alternatives(text, before):
            """The alternatives of the group of ``text`` that follows ``before``."""
            return text[text.index(before) + len(before):].split(")")[0].split("|")
        c, cmake = sentence(self.ENTRY, self.LISTS[("cpp", False)]), sentence(self.ENTRY, self.LISTS[("cpp", True)])
        names = alternatives(patterns[("cpp", False, "the verifier's names")], "nanolize_(?:")
        self.assertEqual(len(names), 9)
        for name in names:
            self.assertIn("nanolize_" + name, c)
        self.assertEqual(patterns[("cpp", False, "the verifier's macros")], "NANOLIZE_[A-Z]")
        self.assertIn("(NANOLIZE_ before a capital letter)", c)
        self.assertEqual(patterns[("cpp", False, "the verifier's files")],
                         r"nanolize\.h\b|nanolize_runner\.cpp|\.nanolize-compiled|slowcc\b|nanolize-seal")
        self.assertIn("(nanolize.h, nanolize_runner.cpp, .nanolize-compiled, slowcc, nanolize-seal)", c)
        self.assertEqual(patterns[("cpp", False, "the hook of the knockout")],
                         "__cyg_profile_func|no_instrument_function")
        self.assertIn("(__cyg_profile_func, no_instrument_function)", c)
        commands = alternatives(patterns[("cpp", True, "a command of CMake's defined again")], r"\(\s*(?:")
        self.assertEqual(len(commands), 13)
        self.assertIn("(a function or a macro named " + ", ".join(commands[:-1]) + " or " + commands[-1] + ")", cmake)
        self.assertEqual(patterns[("cpp", True, "a word in front of the compilers")],
                         r"RULE_LAUNCH_(?:COMPILE|LINK)|_COMPILER_LAUNCHER\b|_LINKER_LAUNCHER\b")
        self.assertIn("(RULE_LAUNCH_COMPILE, RULE_LAUNCH_LINK, a name that ends in _COMPILER_LAUNCHER or "
                      "_LINKER_LAUNCHER)", cmake)
        symbols = rust._OWN_SYMBOLS.split("|")
        self.assertEqual(symbols[0], r"nanolize_\w+")
        self.assertIn("one that begins nanolize_, or " + ", ".join(symbols[1:-1]) + " or " + symbols[-1] + ")",
                      sentence(self.ENTRY, self.LISTS[("rust", False)]))
        self.assertEqual(patterns[("rust", False, self.MARKS)],
                         r"\bnanolize_slow_(?:enter|leave)\b|\bNanolizeSlow\b|\b_nanolize_slow\b")
        self.assertEqual(patterns[("rust", False, self.PROGRAM)], r"\bnanolize_shell\w*|\bdesigned_\d+\b")
        self.assertEqual(patterns[("rust", True, "a crate nanolize_runner or nanolize_shell")],
                         r"\bnanolize_runner\b|\bnanolize_shell\w*")
        self.assertEqual(patterns[("go", False, "the verifier's package nanolize")], r'"nanolize(?:/[^"]*)?"')
        self.assertEqual(patterns[("go", False, "the build tag nanolize")],
                         r"^//go:build\b.*\bnanolize\b|^// \+build\b.*\bnanolize\b")
        self.assertEqual(patterns[("go", True, "a module nanolize")],
                         r"^\s*(?:module|require|replace)?\s*\(?\s*nanolize(?:/\S*)?(?:\s|$)")
        # "outside comments, nanolize as a word of its own": the one thing a comment hides, in C and C++.
        self.assertEqual(cpp._REACH_WORD.pattern, r"(?<![A-Za-z0-9_.\-])nanolize(?![A-Za-z0-9_.\-])")
        self.assertEqual((cpp.reach("int nanolize;\n"), cpp.reach("// nanolize\n"), cpp.reach("/* slowcc */\n")),
                         (["the verifier's names"], [], ["the verifier's files"]))

    def test_the_judges_reading_is_the_one_the_sentences_were_held_against(self):
        # As for the paragraph of Python files: a change of what the judge reads that is no change of a table's
        # names would pass the tests above. When this fails: read the paragraph against what changed (a toolkit's
        # pattern, its function, the files a build is read by), correct its sentence and the texts above, and put
        # the new value here.
        import ast
        import hashlib
        import inspect

        def code(function):
            """The source of ``function`` without the text that opens it: what it does, not what it says of itself."""
            lines = inspect.getsource(function).splitlines()
            first = ast.parse("\n".join(lines)).body[0].body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first.value, "value", None), str):
                del lines[first.lineno - 1:first.end_lineno]
            return "\n".join(lines)
        from nanolize.compiled import cpp, rust
        toolkits = self.toolkits()
        files = inspect.getsource(test_machinery).split("_BUILD_FILES = ")[1].split("\n\n")[0]
        held = [code(test_machinery.compiled), files]
        for language in sorted(toolkits):
            held.append(code(toolkits[language].reach))
            for table in (toolkits[language]._REACH, toolkits[language]._REACH_BUILD):
                held.append(repr([(what, pattern.pattern, pattern.flags) for what, pattern in table]))
        held += [cpp._REACH_WORD.pattern, code(cpp._spoken), rust._OWN_SYMBOLS]
        self.assertEqual(hashlib.sha256("\n".join(held).encode("utf-8")).hexdigest()[:16], self.READING)


class BuildTimeTests(unittest.TestCase):
    """What a failed obligation of a compiled check whose build ran out of its time says of the original's build.
    The sentence said "what that build took on the original"; the policy holds the candidate's build against the
    longest build of the original's compiled checks, which share one build of the project, so that the first
    pays for it and each other for the little that is its own."""

    def test_the_time_of_the_original_is_the_longest_build_of_its_compiled_checks(self):
        plan = {**BareCodeTests.PLAN, "manifest": {"capabilities": [{"id": "core"}], "checks": [
            {"name": name, "capabilities": ["core"], "timeout": 30} for name in ("first", "second")]}}
        passed = {"status": "passed", "exit_code": 0, "duration_seconds": 1.0}
        timed = {"status": "timed_out", "exit_code": None, "timeout_seconds": 1800, "build": {"status": "timed_out"}}
        report = {"issues": [], "checks": [
            {"name": "first", "scope": "retained", "status": "passed", "current": passed,
             "baseline": {**passed, "build": {"status": "built", "seconds": 60.0}}},
            {"name": "second", "scope": "retained", "status": "regressed", "current": timed,
             "baseline": {**passed, "build": {"status": "built", "seconds": 4.0}}}]}
        told = rewrite.safe_feedback(plan, report, 0, False, {})
        entry, = told["failed_obligations"]
        self.assertEqual((entry["build"], entry["original_seconds"], entry["timeout_seconds"]),
                         ("timed_out", 60.0, 1800))
        self.assertIn(rewrite.BUILD_TIMED_OUT, told["limitations"])
        self.assertIn("original_seconds is what the longest build of a compiled check's program took on the original "
                      "(this check's own or another's: its own may have been the little that was left to build)",
                      rewrite.BUILD_TIMED_OUT)
        self.assertNotIn("what that build took", rewrite.BUILD_TIMED_OUT)


class BuildErrorOriginTests(unittest.TestCase):
    """A feedback with a failed build of a compiled check and an error that the compiler placed in the check's
    own source says two things of ``origin`` verifier side by side: in general, that such an error usually means
    a value of the wrong shape, and for the build, that the check uses something the candidate lacks. Nothing
    was raised by a build, so the build's sentence says that it is the one that holds."""

    def test_the_sentence_of_a_failed_build_says_that_it_holds_for_its_errors(self):
        passed = {"status": "passed", "exit_code": 0, "duration_seconds": 1.0,
                  "build": {"status": "built", "seconds": 4.0}}
        failed = {"status": "failed", "exit_code": 2, "build": {"status": "failed", "places": []},
                  "output_errors": [{"type": "CompileError", "origin": "verifier"}]}
        report = {"issues": [], "checks": [{"name": "unit", "scope": "retained", "status": "regressed",
                                           "baseline": passed, "current": failed}]}
        told = rewrite.safe_feedback(BareCodeTests.PLAN, report, 0, False, {})
        entry, = told["failed_obligations"]
        self.assertEqual((entry["build"], [error["origin"] for error in entry["errors"]]), ("failed", ["verifier"]))
        for said in (rewrite.ORIGIN, rewrite.BUILD_FAILED):
            self.assertIn(said, told["limitations"])
        self.assertIn("usually means that your code handed the check a value of the wrong shape", rewrite.ORIGIN)
        self.assertIn("(that, and not what is said in general of an error of origin verifier, holds for an error of a "
                      "build: no run raised it)", rewrite.BUILD_FAILED)


class SaidOnceTests(unittest.TestCase):
    """No sentence of the texts above stands twice in what one session reads: looked for in the text as it is
    put together for the session, not in the entries: the prompt its caller makes with the contract's
    instructions, and for a call with a feedback the prompt of that call with every text of the feedback as the
    job builds it (job_tools.authoring.request_feedback, performance_evidence.author_feedback)."""

    def texts(self, value):
        """Every text a feedback holds, at whatever depth."""
        if isinstance(value, str):
            return [value]
        items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
        return [text for item in items for text in self.texts(item)]

    def sentences(self, key):
        catalog = json.loads(Path(prompts.__file__).with_name("prompts.json").read_text(encoding="utf-8"))
        held = catalog["prompts"][key]["text"]
        # Without the mark of a slot: what stands there is another entry's sentences, looked for under its own id.
        return [re.sub(r"^\$\{\w+\} ", "", item)
                for line in held for item in (line if isinstance(line, list) else [line])]

    def once(self, read, *keys):
        for key in keys:
            for said in self.sentences(key):
                with self.subTest(entry=key, sentence=said[:60]):
                    self.assertEqual(read.count(said), 1)

    def test_what_a_job_that_builds_adds_before_an_author_writes(self):
        from nanolize.job_tools import authoring
        prompt = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", controller=True,
                                       verifier_files=True, performance=True, python="/python",
                                       build=authoring.build_lines(recipes=True, compiled=True))
        read = prompt + "\n" + "\n".join(rewrite.contract_wording(compiled=True)["instructions"])
        self.once(read, "author.prompt.build", "author.prompt.compiled_files", "author.contract.compiled_machinery")

    def test_what_a_call_for_a_candidate_that_was_not_built_reads(self):
        # In a job whose recipes build its trees: the prompt with the line on the recipes, and the feedback with
        # the limitation of such a candidate and one of the two notes of the failed preparation (the call of the
        # scope that owns the build's files reads the older note, any other repair the newer one).
        from nanolize.job_tools import authoring
        prompt = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", controller=True,
                                       python="/python", build=authoring.build_lines(recipes=True))
        recipes = [{"id": "prepare-1", "status": "failed", "places": []}]
        failed = {"scope": "scope-1", "inputs_sha256": "0" * 64, "recipes": recipes}
        built = UnbuiltCandidateTests.feedback
        for note, told in (("author.feedback.preparation_failure", built(self, "scope-1", failed=failed)),
                           ("author.feedback.candidate_not_built", built(self, None, unbuilt={"recipes": recipes}))):
            with self.subTest(note=note):
                self.assertEqual(told["preparation_failure"]["note"], authoring.failure_note(note))
                self.assertIn(rewrite.NOT_BUILT, told["limitations"])
                read = prompt + "\n" + "\n".join(self.texts(told))
                self.once(read, "author.prompt.build", note, "author.feedback.preparation_failure.places",
                          "author.feedback.field.candidate_not_built")

    def test_what_a_performance_repair_of_a_number_of_the_command_reads(self):
        from nanolize import performance_evidence
        finding = {"id": "perf-1", "kind": "command", "criterion": True, "command": "text-speed",
                   "name": "tokens_per_second", "direction": "higher", "status": "timed_out"}
        told = performance_evidence.author_feedback({"selection": {"kept": ["core"]}},
                                                    {"status": "failed", "benchmarks": [finding]}, 1)
        prompt = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", controller=True,
                                       python="/python", performance=True)
        read = prompt + "\n" + "\n".join(self.texts(told))
        self.once(read, "author.feedback.performance.guidance", "author.feedback.performance.commands")


class CommandFindingTests(unittest.TestCase):
    """What a performance repair, and an optimize call on code whose comparison failed, is told of a failed number
    of the project's own benchmark command (performance_evidence.author_feedback: ``guidance`` for every finding,
    ``commands`` where a listed finding is such a number). The guidance was written for the designed benchmarks,
    and said of every finding what holds of those alone. Each test makes the finding the code makes and holds the
    sentences to it."""

    PLAN = {"selection": {"kept": ["core"]}}
    # A command claim as a manifest declares it, without its numbers, and a number that is read from the output.
    CLAIM = {"id": "text-speed", "measures": "Tokens per second of the text benchmark.", "gpus": 0,
             "argv": [sys.executable, "-B", "bench/speed.py"], "scripts": ["bench/speed.py"]}
    PRINTED = {"name": "tokens_per_second", "regex": r"speed: ([0-9.]+) tokens/s", "direction": "higher"}

    def number(self, **found):
        """A failed criterion of a command claim as a comparison's record holds it (it has no ``measures``:
        tests/test_performance_commands_feedback.py holds the record's form)."""
        return {"id": "perf-1", "kind": "command", "criterion": True, "command": "text-speed",
                "name": "tokens_per_second", "direction": "higher", **found}

    def told(self, *benchmarks):
        from nanolize import performance_evidence
        return performance_evidence.author_feedback(self.PLAN, {"status": "failed", "benchmarks": list(benchmarks)}, 1)

    def test_a_number_of_the_command_has_no_sentence_and_the_texts_say_so(self):
        # The guidance said: "Each finding names a benchmark by an id, says in one sentence what it measures
        # (measures)", and told the author to find what does the work "less efficiently, than the sentence says is
        # needed". A number of a command claim has no sentence: none of such a claim goes to an author.
        designed = {"id": "perf-2", "kind": "time", "criterion": True, "capability": "core", "status": "slower",
                    "slower_percent": 80.0, "allowed_percent": 20.0, "measures": "Formats a table of a thousand rows."}
        feedback = self.told(self.number(status="slower", slower_percent=60.0, allowed_percent=5.0), designed)
        by_kind = {finding["kind"]: finding for finding in feedback["findings"]}
        self.assertEqual((by_kind["command"]["measures"], by_kind["time"]["measures"]),
                         ("", "Formats a table of a thousand rows."))
        self.assertIn("says in one sentence what it measures (measures, which is empty where a finding has no "
                      "sentence)", feedback["guidance"])
        self.assertEqual(sentence("author.feedback.performance.commands", "Such a finding has no sentence"),
                         "Such a finding has no sentence, so its measures is empty: what the command measures is the "
                         "owner's to read, and you go by the number's name, by which way is better and, where the "
                         "finding names some, by its capabilities.")
        self.assertIn("Such a finding has no sentence, so its measures is empty", feedback["commands"])
        # What it tells the author to go by is what the finding holds.
        self.assertEqual({key: by_kind["command"][key] for key in ("number", "direction", "capabilities")},
                         {"number": "tokens_per_second", "direction": "higher", "capabilities": []})
        # A feedback of designed benchmarks alone has no word of a command: its texts name no number of one.
        alone = self.told(designed)
        self.assertNotIn("commands", alone)
        self.assertFalse([word for word in ("benchmark command", "kind command") if word in alone["guidance"]])

    def test_the_time_limit_of_a_number_of_the_command_is_the_claims_own(self):
        # The guidance said of every finding with result timed_out that its limit "is three times the original's
        # run and ten seconds". That is the limit of a designed workload and of a counting test. A run of the
        # project's own command may take what its claim says, on either side: the candidate's is not held to the
        # original's time, since how long it takes is what the comparison is to find out.
        from nanolize import performance, performance_commands
        self.assertEqual(performance._candidate_limit({"timeout": 600}, 7.0), 3 * 7.0 + 10)
        said = sentence("author.feedback.performance.guidance", "One with result timed_out")
        self.assertEqual(said, "One with result timed_out was stopped at its time limit, which for a timed workload "
                               "and for a counting test is three times the original's run and ten seconds.")
        # A claim has one time limit, its own or, where it sets none, the tool's, and one check is made of it
        # for the runs of both sides.
        claim = {**self.CLAIM, "numbers": [self.PRINTED]}
        kept = [performance_commands._claim(value, "#1", None) for value in (claim, {**claim, "timeout": 45})]
        self.assertEqual([item["timeout"] for item in kept], [performance_commands.TIMEOUT, 45])
        self.assertEqual([performance_commands.check(item)["timeout"] for item in kept], [600, 45])
        feedback = self.told(self.number(status="timed_out"))
        finding, = feedback["findings"]
        self.assertEqual(finding["result"], "timed_out")
        self.assertEqual(sentence("author.feedback.performance.commands", "A result timed_out says"),
                         "A result timed_out says that a run of the command on your implementation did not end within "
                         "the time one run may take, which is the claim's (the tool's own where the claim sets none), "
                         "the same for both sides.")
        self.assertIn("A result timed_out says that a run of the command", feedback["commands"])

    def test_a_run_that_was_ended_for_a_limit_is_told_with_each_limit_a_run_has(self):
        # The text said two causes: its processes became too many or held too much memory. A run whose figures
        # the verifier measures itself is waited for to its last process, and processes that are still there
        # when the claim's time is over are a limit too: its finding has the same result.
        from nanolize import performance_commands
        said = sentence("author.feedback.performance.commands", "A result over_limit says")
        causes = {"processes": "its processes became too many", "memory": "held too much memory",
                  "seconds": "processes the command had started were still there when the time of one run was over"}
        number = {"criterion": True, "name": "tokens_per_second", "direction": "higher"}
        for kind, words in causes.items():
            with self.subTest(limit=kind):
                ended = {"status": verification.OVER_LIMIT, "exit_code": None, "seconds": 1.0, "numbers": {},
                         "limit": {"kind": kind, "allowed": 1, "seen": 2}}
                judged = performance_commands._judged(number, {"reason": None, "builds": {},
                                                               "runs": {"original": [], "candidate": [ended]}})
                self.assertEqual((judged["status"], judged["reason"]), ("error", "over_limit"))
                self.assertEqual(judged["limit"]["kind"], kind)
                self.assertIn(words, said)
        self.assertIn("or, where the verifier itself measures a number of the run, because", said)
        # "where the verifier itself measures a number of the run": asked of a claim's own run, with a launcher
        # in the place of the real one that says what the real one says of a command that ended in time and left
        # processes until the time of the run was over (tests/test_step_launcher.py holds the real one to it).
        # A claim whose numbers are all read from the output ends as its command did; with one number that the
        # verifier measures of the run's processes, the run was ended for the time.
        import test_step_launcher as launcher
        ended, runs = ("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 100", "left 1", "told 1", "late 1"), {}
        own = {"name": "run_seconds", "measured": performance_commands.MEASURED[0]}
        with tempfile.TemporaryDirectory() as tree:
            for name, numbers in (("printed", [self.PRINTED]), ("measured", [self.PRINTED, own])):
                command = performance_commands._claim({**self.CLAIM, "numbers": numbers, "timeout": 1}, "#1", None)
                with launcher.told(ended):
                    runs[name] = performance_commands._run(tree, command, performance_commands.check(command))
        self.assertEqual((runs["measured"]["status"], runs["measured"]["limit"]["kind"]),
                         (verification.OVER_LIMIT, "seconds"))
        self.assertEqual((runs["printed"]["status"], "limit" in runs["printed"]), ("passed", False))
        # Which limit it was is not passed on: the sentence names every one of them.
        finding, = self.told(self.number(status="error", reason="over_limit", limit={"kind": "seconds"}))["findings"]
        self.assertEqual((finding["result"], "limit" in finding), ("over_limit", False))

    def test_every_result_of_a_failed_number_of_the_command_has_its_sentence(self):
        # Four results reached an author with no sentence at all: a run that did not pass, a number that the
        # output does not hold, an output that is longer than is read, and a figure of zero or less.
        from nanolize import performance_commands, performance_evidence
        said = prompts.text("author.feedback.performance.commands")
        number = {"criterion": True, "name": "tokens_per_second", "direction": "higher", "tolerance_percent": 5.0,
                  "max_spread_percent": 5.0}

        def ran(figure, **more):
            return {"status": "passed", "exit_code": 0, "numbers": {"tokens_per_second": figure}, **more}
        runs = {"command_failed": [{"status": "failed", "exit_code": 1, "numbers": {}}],
                "number_not_found": [ran(None)], "output_truncated": [ran(None, output_truncated=True)],
                "not_positive": [ran(0.0)]}
        for reason, candidate in runs.items():
            with self.subTest(result=reason):
                found = {"reason": None, "builds": {}, "runs": {"original": [ran(100.0)], "candidate": candidate}}
                judged = performance_commands._judged(number, found)
                self.assertEqual((judged["status"], judged["reason"]), ("error", reason))
                finding, = self.told(self.number(status="error", reason=reason))["findings"]
                self.assertEqual(finding["result"], reason)
        # Every word a failed number of a command can have as its result stands in what the author of such a
        # finding is given: the text on a command's numbers or, where the finding is of a build that did not
        # pass, the text of a build, which the same feedback then holds. A new one needs its sentence.
        for result in (*performance_evidence.COMMAND_ERRORS, "timed_out"):
            status = {"status": "timed_out"} if result == "timed_out" else {"status": "error", "reason": result}
            feedback = self.told(self.number(**status))
            self.assertEqual((feedback["commands"], feedback["findings"][0]["result"]), (said, result))
            if "build" in feedback:
                self.assertEqual(feedback["build"], prompts.text("author.feedback.performance.build"))
                self.assertRegex(feedback["build"], r"(^|\. )Where a finding has result " + result
                                 + r" \(a number of the project's own benchmark command\)[^.]* did not build", result)
            else:
                self.assertRegex(said, r"(A result |Its result |and |^|\. )" + result + r" (says )?that", result)
        self.assertEqual([result for result in performance_evidence.COMMAND_ERRORS
                          if "build" in self.told(self.number(status="error", reason=result))], ["build_failed"])

    def test_a_number_that_names_no_capability_is_told_as_no_single_ones_to_every_call_that_reads_findings(self):
        # An optimize call on code whose comparison failed reads these texts as a performance repair does, and one
        # that names capabilities is told the failed numbers whose claim names one of them, and those whose claim
        # names none: the text said what a finding's capabilities are and nothing of a finding without any.
        from nanolize import performance_evidence
        plan = {"selection": {"kept": ["core", "other"]}}
        unnamed = self.number(status="timed_out")
        named = {**self.number(status="timed_out", capabilities=["core"]), "id": "perf-2"}
        record = {"status": "failed", "benchmarks": [unnamed, named]}

        def listed(capabilities):
            told = performance_evidence.author_feedback(plan, record, 1, capabilities=capabilities)
            return {finding["benchmark"]: finding["capabilities"] for finding in told.get("findings", ())}, told
        self.assertEqual(listed(None)[0], {"perf-1": [], "perf-2": ["core"]})  # a call that names none: every one
        self.assertEqual(listed(["core"])[0], {"perf-1": [], "perf-2": ["core"]})
        self.assertEqual(listed(["other"])[0], {"perf-1": []})  # no single capability's: every call's
        said = listed(["other"])[1]["commands"]
        self.assertTrue(said.endswith(" A finding of kind command that names no capability is of no single one: the "
                                      "command runs the project as a whole."), said[-200:])
        # The entries say in their titles who reads them.
        for key in ("author.feedback.performance.commands", "author.feedback.performance.guidance"):
            self.assertIn("an optimize call", prompts.entries()[key]["title"])


class BareCodeTests(unittest.TestCase):
    """A feedback tells a candidate defect once: what it is and what is to be done is its ``detail``, the
    issue's own sentences, and the limitations say what a detail does not, the fields by their names. One
    code is told no sentence at all."""

    RELEASE = "node_modules/core-1 (core 1.0.0)"
    FINDING = "imports core-1, which is the release core 1.0.0 at node_modules/core-1 (line 1)"

    # A plan as a job's feedback is made over: one kept capability with one check, and a size budget.
    PLAN = {"selection": {"kept": ["core"], "removed": []},
            "capabilities": [{"id": "core", "label": "Core", "files": ["pkg/core.py"]}],
            "manifest": {"checks": [{"name": "unit", "capabilities": ["core"]}], "capabilities": [{"id": "core"}]},
            "baseline": {"total_tokens": 1000},
            "source_budget": {"metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                              "tokenizer": TOKENIZER, "estimate_only": True}}

    def feedback(self, issues, plan=None, ruled=False):
        return rewrite.safe_feedback(plan or self.PLAN, {"checks": [], "issues": issues}, 0, True, {}, ruled=ruled)

    def node(self, *checks, files=("src/a.js",)):
        """The plan of a job over Node source whose manifest has the checks ``checks``, in that order, and
        whose authors write ``files``."""
        return {**self.PLAN, "capabilities": [{"id": "core", "label": "Core", "files": list(files)}],
                "manifest": {"checks": [{"name": name, "capabilities": ["core"]} for name in checks or ("unit",)],
                             "capabilities": [{"id": "core"}]}}

    def issues(self):
        """One issue of every code that is a candidate defect, each from the function a comparison makes it with."""
        untrusted, = verification.unverified_comparison_issues([{"name": "unit", "reason": "check_report_not_trusted"}])
        return {
            "import_shadowing": verification.shadowing_issue(["json.py"]),
            "test_machinery_referenced": verification.machinery_issue({"pkg/a.py": ["imports_test_runner"]}),
            "checks_added_files": verification.added_files_issue(["pkg/made.py"]),
            "authored_file_names_own_release": own_releases.issue({"src/a.js": [self.FINDING]}),
            "candidate_run_reads_own_release": own_release_watch.issue({"unit": {
                "reads": {self.RELEASE: "node_modules/core-1/index.js"}, "readers": {self.RELEASE: ["src/a.js"]},
                "through": {self.RELEASE: [["helper", "src/a.js"]]}, "hidden": [self.RELEASE],
                "started": [["cp", "src/a.js", "", 1]], "unknown": "no_record"}}),
            "check_report_not_trusted": untrusted}

    def notes(self, feedback):
        """The limitations of a feedback from the first note on its candidate defects (the sentences before it
        say what a feedback holds as a whole, and are held by the tests of those sentences)."""
        first = prompts.render("author.feedback.candidate_defects", paths=str(repair_policy.MAX_DEFECT_PATHS))
        told = feedback["limitations"]
        return told[told.index(first):] if first in told else []

    @staticmethod
    def sentences(told):
        """The pieces of a text between its stops: what a second telling of it would repeat."""
        return [piece.strip() for piece in re.split(r"[.;:()]", told) if len(piece.strip()) > 24]

    def unexplained(self, feedback):
        """The fields of the feedback's candidate defects, beside code, that no limitation names with what
        they say, name, list or count."""
        notes = " ".join(feedback["limitations"])
        return {field for defect in feedback["candidate_defects"] for field in set(defect) - {"code"}
                if not re.search(r"\b" + re.escape(field) + r"(, it)? (says|names|lists|counts)\b", notes)}

    def test_a_candidate_defect_is_told_once_by_its_detail_and_the_untrusted_report_by_no_sentence(self):
        issues = self.issues()
        self.assertEqual(set(issues), set(CANDIDATE_DEFECT_ISSUES))
        first = prompts.render("author.feedback.candidate_defects", paths=str(repair_policy.MAX_DEFECT_PATHS))
        ids = prompts.text("author.feedback.candidate_defects.check_ids")
        stands = ("The rule that a candidate is held to because of the releases its install holds stands in your "
                  "contract")
        # What the limitations add for each code, beside the first note, in a job whose contract holds the rule
        # on lent releases: nothing for a defect that has no field of its own, and for the two of a lent
        # release a note that the rule stands in the contract.
        noted = {"import_shadowing": [],
                 "checks_added_files": ["A candidate defect of code checks_added_files is found by what stood in the "
                                        "candidate's tree"],
                 "test_machinery_referenced": ["What counts as the reach that a candidate defect of code "
                                               "test_machinery_referenced names"],
                 "authored_file_names_own_release": ["A candidate defect of code authored_file_names_own_release leaves "
                                                     "no check result of this candidate evidence", stands],
                 "candidate_run_reads_own_release": [ids, "A candidate defect of code candidate_run_reads_own_release "
                                                     "leaves no check result of this candidate evidence", stands]}
        self.assertEqual(set(noted) | {"check_report_not_trusted"}, set(CANDIDATE_DEFECT_ISSUES))
        self.assertEqual(self.notes(self.feedback([], self.node())), [])  # no defect, no note
        for code, starts in noted.items():
            with self.subTest(code=code):
                feedback = self.feedback([issues[code]], self.node(), ruled=True)
                defect, = feedback["candidate_defects"]
                self.assertEqual(defect["code"], code)
                # The detail is the issue's own sentences (for a file that reaches a release without its list of
                # files, which is under reaches; for a run with each check under its id).
                own = issues[code]["detail"].replace("unit: ", "check-1: ").replace("(unit)", "(check-1)")
                if code == "authored_file_names_own_release":
                    self.assertTrue(defect["detail"].startswith(prompts.text("shared.own_release.issue")), defect["detail"])
                    self.assertTrue(defect["detail"].endswith(" What was found is under reaches, file by file: 1 file."))
                else:
                    self.assertEqual(defect["detail"], own)
                # A feedback that holds a defect with its detail and no failed obligation says so in its first
                # limitation ("statuses only" was untrue beside the comparison's sentences) and has no sentence on
                # a failed obligation's errors; the notes of the defect follow.
                self.assertEqual(feedback["limitations"][0], prompts.text("author.limitation.defects"))
                self.assertNotIn(prompts.text("author.feedback.field.errors"), feedback["limitations"])
                added = self.notes(feedback)
                self.assertEqual(added[0], first)
                self.assertEqual(len(added), 1 + len(starts), added)
                for note, start in zip(added[1:], starts):
                    self.assertTrue(note.startswith(start), note)
                self.assertEqual(self.unexplained(feedback), set())
                # Once: no limitation repeats a piece of the detail. Every limitation is looked at.
                for piece in self.sentences(defect["detail"]):
                    for note in feedback["limitations"]:
                        self.assertNotIn(piece, note)
                self.assertNotIn(rewrite.own_releases_rule(), feedback["limitations"])
        # The one repetition, and the only place it stands: a feedback whose author's contract does not hold
        # the rule (one sealed before contracts stated it, or not known to hold it) ends with the rule, which
        # says again part of what the two details say (what a release is, what may stay, how a load is
        # written, that the recorder is left alone). The note before it says that the contract lacks it.
        here = prompts.text("author.feedback.candidate_defects.rule_here")
        for code in ("authored_file_names_own_release", "candidate_run_reads_own_release"):
            with self.subTest(unruled=code):
                ruled = self.notes(self.feedback([issues[code]], self.node(), ruled=True))
                unruled = self.notes(self.feedback([issues[code]], self.node()))
                self.assertEqual(unruled, [*ruled[:-1], here, rewrite.own_releases_rule()])
                self.assertTrue(ruled[-1].startswith(stands))
        self.assertEqual(here, "Your contract does not state, in the words it has today, the rule that a candidate is "
                               "held to because of the releases its install holds, so the limitation that ends this list "
                               "is that rule.")
        both = self.feedback([issues["authored_file_names_own_release"], issues["candidate_run_reads_own_release"]],
                             self.node(), ruled=True)["limitations"]
        self.assertEqual(sum(note.startswith(stands) for note in both), 1)  # one pointer for both defects
        for code in ("import_shadowing", "checks_added_files", "test_machinery_referenced", "check_report_not_trusted"):
            for ruled in (True, False):
                told = self.feedback([issues[code]], self.node(), ruled=ruled)["limitations"]
                self.assertEqual([note for note in told if note.startswith(stands) or note in (here, rewrite.own_releases_rule())], [])
        # A report that is not trusted: which checks, and nothing of the issue's text. The limitations name
        # the field and say no word on how such a report is found.
        feedback = self.feedback([issues["check_report_not_trusted"]], self.node())
        self.assertEqual(feedback["candidate_defects"], [{"code": "check_report_not_trusted", "paths": [], "checks": ["check-1"]}])
        note = "checks lists, on a candidate defect that has it, the checks the defect is about."
        self.assertEqual(self.notes(feedback), [first, ids, note])
        for word in ("report", "case", "result", "trust"):  # which checks, and no word on how
            self.assertNotIn(word, note)
        self.assertEqual(self.unexplained(feedback), set())
        told = json.dumps(feedback)
        measure = self.sentences(issues["check_report_not_trusted"]["detail"])
        self.assertGreaterEqual(len(measure), 4)
        for piece in measure:
            self.assertNotIn(piece, told)
        for word in ("two cases", "one passing", "one failing", "left out of the report", "rewrites results"):
            self.assertIn(word, issues["check_report_not_trusted"]["detail"])  # the measure, in the verifier's report
            self.assertNotIn(word, told)
        # Nor by another door. The comparison's report holds the check itself, with what its run showed of the
        # verifier's cases: the author's feedback has no piece of the text and no word of that field, and what
        # the controller keeps of the comparison (its words reach the authors of every call) has none either.
        cases = {"tests/test_a.py::test_one": "passed"}
        for status, state in (("regressed", "tripped"), ("unverified", "unavailable")):
            with self.subTest(state=state):
                report = {"status": "unverified", "issues": [issues["check_report_not_trusted"]], "checks": [{
                    "name": "unit", "status": status, "reason": "check_report_not_trusted",
                    "baseline": {"status": "passed", "exit_code": 0, "case_status": cases, "tripwire": "held"},
                    "current": {"status": "passed", "exit_code": 0, "case_status": cases, "tripwire": state}}]}
                plan = self.node()
                author = json.dumps(rewrite.safe_feedback(plan, report, 0, False, {}, errors=True, assertions=True))
                from nanolize import controller_memory, execution
                controller = json.dumps([list(controller_memory._observations(plan, {}, "verification", report)),
                                         execution._unresolved_failures(plan, report)], default=str)
                self.assertIn("check_report_not_trusted", author)  # the code itself is told
                for piece in (*measure, "tripwire", state):
                    self.assertNotIn(piece, author)
                    self.assertNotIn(piece, controller)
        # The same with every other defect beside it, and for a saved record of that code that names no check.
        every = self.feedback(list(issues.values()), self.node())
        self.assertEqual({item["code"] for item in every["candidate_defects"] if "detail" not in item}, {"check_report_not_trusted"})
        for piece in measure:
            self.assertNotIn(piece, json.dumps(every))
        untold = self.feedback([{"code": "check_report_not_trusted", "detail": "secret", "paths": []}])
        self.assertEqual(untold["candidate_defects"], [{"code": "check_report_not_trusted", "paths": []}])
        self.assertEqual(self.notes(untold), [first])
        # (a defect without a detail leaves the first limitation as it was; the sentence on a failed
        # obligation's errors is not said where a defect is all the feedback holds)
        self.assertEqual(untold["limitations"], [item for item in self.feedback([])["limitations"]
                                                 if item != prompts.text("author.feedback.field.errors")] + [first])
        self.assertEqual(rewrite.defect_notes([{"code": "check_report_not_trusted"}], ["check_report_not_trusted"]), [first])
        self.assertNotIn("trust", first)
        self.assertEqual(self.notes(self.feedback([{"code": "incomplete_snapshot", "detail": "another issue"}])), [])

    def test_the_owners_host_is_told_which_text_of_a_report_is_kept_from_authors(self):
        # The owner's diagnostics are free text that the handoff carries to the controller and to every author,
        # and nothing filters them: a host that reads the verifier's report could quote the one issue's text
        # there. Wherever a host is told how to record diagnostics, it is told not to, by the issue's own code.
        import contextlib
        import io
        from nanolize import cli, mcp_server
        code = "check_report_not_trusted"
        self.assertIn(code, verification.UNVERIFIED_REASONS)  # the code's name, where its text is
        self.assertIn(code, CANDIDATE_DEFECT_ISSUES)
        shown, answered = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(shown), self.assertRaises(SystemExit):
            cli.main(["job-diagnose", "--help"])
        # The owner's other free text that every later author call reads: its answer to a clarification.
        with contextlib.redirect_stdout(answered), self.assertRaises(SystemExit):
            cli.main(["job-answer", "--help"])
        description = " ".join(mcp_server.job_operation.__doc__.split())
        self.assertIn("do not repeat it in diagnostics, in an answer or in anything else that the controller or an "
                      "author reads", description)
        said = {"the tool's description": description,
                "the command's help": " ".join(shown.getvalue().split()),
                "the help of the answer": " ".join(answered.getvalue().split()),
                "docs/job-tools.md": " ".join((Path(rewrite.__file__).parents[2] / "docs/job-tools.md").read_text().split())}
        for where, text in said.items():
            with self.subTest(where=where):
                # (the document names the code in other places too: here, where it says what diagnostics are)
                at = text.index(code, text.index("**Owner diagnostics**") if where == "docs/job-tools.md" else 0)
                near = text[max(0, at - 220):at + 260]
                self.assertRegex(near, r"(do not repeat|never repeat|not to be repeated)")
                self.assertRegex(near, r"how a (rewritten report|report that was rewritten) is found")
                self.assertRegex(near, r"\bauthors?\b")
        # Not one word of the measure itself is in what tells a host so.
        for piece in self.sentences(verification.UNVERIFIED_REASONS[code]):
            for where in ("the tool's description", "the command's help", "the help of the answer"):
                self.assertNotIn(piece, said[where])

    def test_the_kinds_of_a_reach_are_named_in_the_judges_own_words(self):
        issue = verification.machinery_issue({"pkg/a.py": ["imports_test_runner"], "pkg/b.py": ["names_test_report"]})
        feedback = self.feedback([issue])
        defect, = feedback["candidate_defects"]
        self.assertEqual(defect["kinds"], {"pkg/a.py": ["imports_test_runner"], "pkg/b.py": ["names_test_report"]})
        # The detail names each kind that is new here in the judge's own words for it, and no other kind.
        for kind in ("imports_test_runner", "names_test_report"):
            self.assertIn(kind + " is " + test_machinery.MEANING[kind], defect["detail"])
        for kind in ("names_test_runner", "defines_test_runner_hooks"):
            self.assertNotIn(kind, defect["detail"])
        note = feedback["limitations"][-1]
        self.assertIn("is said in the contract's instructions. kinds says, for every Python file of paths with such a "
                      "reach, which of its four kinds are new in it, also for the files beyond the first %d, which "
                      "detail does not name; a file of a compiled language or of its build is not in kinds: detail "
                      "names what is new in it where the file is among the first %d, and of one beyond them its path "
                      "alone is told." % (verification.MACHINERY_FILES_NAMED, verification.MACHINERY_FILES_NAMED), note)
        self.assertEqual(len(test_machinery.KINDS), 4)
        # So it is for a file of a compiled language or of its build, whose kinds are its toolkit's own words: an
        # author is told only kinds of the closed list of a Python file (repair_policy._reach_kinds), so such a
        # file is in paths and in detail and not in kinds. The note said "for every file of paths".
        reached = {"pkg/a.py": ["imports_test_runner"], "lib/a.c": ["the verifier's macros"]}
        mixed = verification.machinery_issue(reached)
        defect, = self.feedback([mixed])["candidate_defects"]
        self.assertEqual(defect["paths"], ["lib/a.c", "pkg/a.py"])
        self.assertEqual(defect["kinds"], {"pkg/a.py": ["imports_test_runner"]})
        self.assertIn("lib/a.c: the verifier's macros", defect["detail"])
        # The note said that detail names what is new in every such file. Detail names the first files of the
        # defect alone: of a file of a compiled language beyond them an author is told the path and no kind.
        many = {"lib/f%02d.c" % number: ["the verifier's macros"]
                for number in range(verification.MACHINERY_FILES_NAMED + 1)}
        defect, = self.feedback([verification.machinery_issue(many)])["candidate_defects"]
        last = sorted(many)[-1]
        self.assertEqual((len(defect["paths"]), last in defect["paths"], "kinds" in defect), (len(many), True, False))
        self.assertIn(sorted(many)[0] + ": the verifier's macros", defect["detail"])
        self.assertNotIn(last, defect["detail"])
        # The rows of the code: a job whose contract was sealed before contracts had the paragraph on those files
        # keeps it when it is resumed. The row for Node and Go says so as its gap; the row for Python, the same
        # job where a Python package has a C leaf, said nothing of it (every session of its ecosystem reads the
        # first telling, so it carries no gap), and says it where it says why.
        rows = {tuple(row["ecosystems"]): row for row in prompts.reason_codes()
                if row["code"] == "test_machinery_referenced"}
        self.assertEqual(sorted(rows), [("node", "go"), ("python",)])
        self.assertIn("A job whose contract was sealed before contracts had this paragraph keeps its contract when it "
                      "is resumed", rows[("node", "go")]["gap"])
        self.assertNotIn("gap", rows[("python",)])
        self.assertIn("a contract that was sealed before contracts had the second is kept when its job is resumed, and "
                      "its authors are held to that rule without having read it", rows[("python",)]["why"])
        # A defect of such files alone has no kinds, and is not said to have them; where the rule stands is said
        # for both kinds of file.
        alone = self.feedback([verification.machinery_issue({"lib/a.c": ["the verifier's macros"]})])
        defect, = alone["candidate_defects"]
        self.assertNotIn("kinds", defect)
        where = alone["limitations"][-1]
        self.assertEqual(where, prompts.text("author.feedback.candidate_defects.test_machinery_referenced"))
        self.assertIn("(for the test runner in a Python file, for the verifier's own machinery in a file of a compiled "
                      "language or of its build)", where)
        for kind in test_machinery.KINDS:  # said once, in the detail
            self.assertNotIn(test_machinery.MEANING[kind], note)
        # A record that names no kind (an older report) is not said to have the field.
        bare = rewrite.defect_notes([{"code": "test_machinery_referenced", "paths": ["pkg/a.py"]}], [])
        self.assertEqual(bare[1:], [prompts.text("author.feedback.candidate_defects.test_machinery_referenced")])
        self.assertNotIn("kinds", " ".join(bare))

    def test_no_field_of_a_candidate_defect_reaches_an_author_unexplained(self):
        # Every key a candidate defect can carry beside its code is named in a limitation with what it says,
        # names, lists or counts: a field that is added to a defect without a word on what it means fails here.
        issues = self.issues()
        # With what is told only of a defect that is larger than what is told of it.
        issues["import_shadowing"] = verification.shadowing_issue(
            ["m%03d.py" % index for index in range(repair_policy.MAX_DEFECT_PATHS + 1)])
        issues["authored_file_names_own_release"] = own_releases.issue(
            {"src/f%02d.js" % index: [self.FINDING] for index in range(repair_policy.MAX_DEFECT_FILES + 1)})
        feedback = self.feedback(list(issues.values()), self.node())
        self.assertEqual({defect["code"] for defect in feedback["candidate_defects"]}, set(CANDIDATE_DEFECT_ISSUES))
        seen = {field for defect in feedback["candidate_defects"] for field in set(defect) - {"code"}}
        self.assertEqual(seen, {"paths", "detail", "omitted_paths", "kinds", "reaches", "omitted_reaches", "reads", "readers",
                                "through", "hidden", "started", "unknown", "checks"})
        self.assertEqual(self.unexplained(feedback), set())
        # The lock itself: a field that no limitation names is found.
        more = {**feedback, "candidate_defects": [{**feedback["candidate_defects"][0], "severity": 3}]}
        self.assertEqual(self.unexplained(more), {"severity"})
        first = prompts.render("author.feedback.candidate_defects", paths=str(repair_policy.MAX_DEFECT_PATHS))
        self.assertEqual(self.unexplained({**feedback, "limitations": [first]}), seen - {"paths", "detail", "omitted_paths"})
        self.assertEqual(self.unexplained({**feedback, "limitations": [note for note in feedback["limitations"] if note != first]})
                         & {"paths", "omitted_paths"}, {"paths", "omitted_paths"})
        # Each field is explained where a defect has it, and not for a defect that has none of it.
        for code, fields in (("import_shadowing", ()), ("checks_added_files", ()), ("test_machinery_referenced", ("kinds",)),
                             ("authored_file_names_own_release", ("reaches", "omitted_reaches"))):
            notes = " ".join(self.feedback([self.issues()[code]], self.node())["limitations"])
            for field in seen - {"paths", "detail", "omitted_paths", *fields}:
                self.assertNotRegex(notes, r"\b" + field + r" (says|names|lists|counts)\b", (code, field))

    def test_a_file_that_reaches_a_lent_release_is_told_what_was_found_in_it(self):
        found = "require written where it is not called (assigned, passed on, read with brackets, x.require without its " \
                "call): 1 here at line 3, 0 in the original's file; its package holds 1 where it held 0 (one may move " \
                "between the files of a package, and none may be added); written here: line 3 `const load = require;`"
        issue = own_releases.issue({"src/a.js": [found], "src/b.js": ["was not read: more than 20000 files were authored"]})
        defect, = self.feedback([issue])["candidate_defects"]
        self.assertEqual({key: value for key, value in defect.items() if key != "detail"},
                         {"code": "authored_file_names_own_release", "paths": ["src/a.js", "src/b.js"],
                          "reaches": {"src/a.js": [found],
                                      "src/b.js": ["was not read: more than 20000 files were authored"]}})
        # What was found is said once, under reaches: the detail is the issue's sentences for every finding.
        self.assertEqual(defect["detail"], prompts.text("shared.own_release.issue")
                         + " What was found is under reaches, file by file: 2 files.")
        self.assertNotIn(found[:60], defect["detail"])
        # Only texts, of files the issue names: what a saved report holds is not passed on further than that.
        odd = {**issue, "paths": ["src/a.js"], "reaches": {"src/a.js": [found, 7, {"x": 1}], "src/b.js": ["text"],
                                                           "src/c.js": "no list"}}
        self.assertEqual([{key: value for key, value in item.items() if key != "detail"}
                          for item in self.feedback([odd])["candidate_defects"]],
                         [{"code": "authored_file_names_own_release", "paths": ["src/a.js"], "reaches": {"src/a.js": [found]}}])
        # A defect of another code that happens to hold the field is given none, and a record without it has the
        # paths alone.
        self.assertEqual(self.feedback([{"code": "import_shadowing", "paths": ["json.py"], "reaches": {"json.py": ["x"]}}])
                         ["candidate_defects"], [{"code": "import_shadowing", "paths": ["json.py"]}])
        bare = {"code": "authored_file_names_own_release", "detail": "", "paths": ["src/a.js"]}
        self.assertEqual(self.feedback([bare])["candidate_defects"],
                         [{"code": "authored_file_names_own_release", "paths": ["src/a.js"]}])
        note, here, rule = self.feedback([bare])["limitations"][-3:]
        self.assertEqual(here, prompts.text("author.feedback.candidate_defects.rule_here"))
        for said in ("also where the file loads no release by what was found",
                     # Not every finding is something to take out: a load of a file that is not there, a file
                     # that was not read, and a file the verifier could not compare.
                     "Where a finding names a load of a file that the candidate does not hold, write that file or "
                     "correct the path; and write a file that was not read so that it is read, as its finding says.",
                     "A finding that says a file could not be compared with the original's is not yours to repair"):
            self.assertIn(said, note)
        # What reaches is, is said where a defect has it; what the detail says is not said again.
        self.assertNotIn("reaches lists", note)
        told = self.feedback([issue])["limitations"][-3]
        self.assertTrue(told.startswith(note + " reaches lists, for each file of paths, what was found in it, with the "
                                        "lines it was found at"), told)
        self.assertIn("omitted_reaches counts the files of which no finding is listed", told)
        self.assertNotIn("Take out of", told)
        # The rule is there with the defect where the job's contract is not known to hold it: one that was
        # sealed before contracts stated it has no such field, and its author reads the rule here. Where the
        # contract holds it, the feedback points there and does not say it again.
        self.assertEqual(rule, rewrite.own_releases_rule())
        self.assertEqual(self.feedback([bare], ruled=True)["limitations"][-2:],
                         [note, prompts.text("author.feedback.candidate_defects.rule_in_contract")])
        self.assertEqual(self.feedback([bare, {"code": "candidate_run_reads_own_release", "paths": []}])["limitations"]
                         .count(rule), 1)  # once for both defects
        for code in ("import_shadowing", "checks_added_files"):
            self.assertNotIn(rule, self.feedback([{"code": code, "paths": ["x.py"]}])["limitations"])

    def test_what_the_rule_says_of_a_plain_load_is_what_the_reading_does(self):
        # Each of the things the sentence names is a finding for the reading of the authored files, a plain load
        # of anything else is none, and a load by a name only a run knows is one whatever it loads.
        self.assertIn("load it by a call that names the module in one plain string and nothing else "
                      "(require(\"name\"), import from \"name\"; a second argument, as in import(\"name\", options), "
                      "makes it a load of what is no plain string): such a load is read as what it loads, and is a "
                      "finding only where that is a lent release, a relative path that names no file of the candidate, "
                      "Node's process module loaded in another way than is said above, a module that starts another "
                      "program or thread, one that runs text as code, Node's own loader or a module of a test runner.",
                      rewrite.own_releases_rule())
        self.assertIn("It counts also where your file loads no release with it", rewrite.own_releases_rule())
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "core-1").mkdir()
            lent = {"node_modules": Path(directory)}
            listed = [{"at": "node_modules/core-1", "said": "core 1.0.0 at node_modules/core-1", "alias": "core-1",
                       "through": "node_modules/core-1", "tails": [["core-1"]], "own_name": False}]

            def read(text):
                found, kinds, loaded = own_releases.findings(text, "src/a.js", lent, listed)
                return sorted(key[0] for key in found), sorted(kinds), [written for written, _ in loaded]
            for plain in ('require("fs")', 'require("node:path")', 'require("left-pad")', 'import("lodash/get")',
                          'require.resolve("express")'):
                self.assertEqual(read("const x = %s;\n" % plain), ([], [], []), plain)
            self.assertEqual(read('import x from "react";\nexport default x;\n'), ([], [], []))
            self.assertEqual(read('const x = require("core-1");\n'), (["lands"], [], []))
            self.assertEqual(read('import x from "core-1/lib/index.js";\n'), (["lands"], [], []))
            # A relative path is followed, and one that names no file of the candidate is a finding (reach).
            self.assertEqual(read('const x = require("./made-by-a-run");\n'), ([], [], ["./made-by-a-run"]))
            for module, kind in (("child_process", "other_process"), ("node:worker_threads", "other_process"),
                                 ("cluster", "other_process"), ("vm", "runs_text"), ("module", "module_module"),
                                 ("node:module", "module_module"), ("vitest", "test_runner"), ("@jest/globals", "test_runner"),
                                 ("node:test", "test_runner")):
                self.assertEqual(read('const x = require("%s");\n' % module), ([], [kind], []), module)
            # What an author once wrote where the original's file had a computed member, and was told for:
            # it names no release and is a finding all the same.
            self.assertEqual(read("const x = module['require']('fs');\n")[:2], ([], ["module_as_a_value"]))
            self.assertEqual(read("const x = require(name);\n")[:2], ([], ["computed_require"]))
            # "And nothing else": a second argument makes the call a load of what is no plain string.
            self.assertEqual(read('const x = await import("./data.json", {with: {type: "json"}});\n')[:2],
                             ([], ["computed_import"]))
            self.assertEqual(read('const x = require("fs", more);\n')[:2], ([], ["computed_require"]))
            self.assertEqual(read('import data from "./data.json" with {type: "json"};\n')[:2], ([], []))
            # The advice is whole: none of the nine names for anything of one's own. An author that follows it
            # is never given the defect for a name, and each name CAN count wherever it is written, also where
            # it is only declared, which is why the advice has no exception.
            rule = rewrite.own_releases_rule()
            self.assertIn("The reading follows the scopes of your code in a few forms only, and only for the name "
                          "process, so a name of your own is read as the real one. Do not use module, process, jest, vi, "
                          "expect, eval, Function, WebAssembly or createRequire as the name of anything of your own (a "
                          "function, a method, a variable, a parameter, a member): such a name can count wherever it is "
                          "written, also where it is only declared, as a method module(item) { ... } or a parameter taken "
                          "apart as { jest } is. Node's own process needs no load, and the name process stands for it "
                          "alone", rule)
            self.assertIn(" the load counts. A require of your own counts wherever what it is called with is no one plain "
                          "string. Only what is new counts", rule)
            # No sentence gives leave to use one of them: what the reading does for process is the reason's.
            said = rule[rule.index("The reading follows the scopes"):rule.index("Only what is new counts")]
            for leave in ("is your own", "never count", "does not count", "is not counted", "may be used", "plain way"):
                self.assertNotIn(leave, said)
            own = {"module": "module_as_a_value", "process": "other_process", "jest": "test_runner", "vi": "test_runner",
                   "expect": "test_runner", "eval": "runs_text", "Function": "runs_text", "WebAssembly": "other_process",
                   "createRequire": "create_require"}
            free = "helper"  # a name that is none of them
            self.assertNotIn(free, own)

            def counts(form, name, kind):
                """The form with the name counts, and the same form with a free name does not."""
                self.assertEqual(read(form.replace("NAME", name))[:2], ([], [kind]), form.replace("NAME", name))
                self.assertEqual(read(form.replace("NAME", free))[:2], ([], []), form.replace("NAME", free))
            for name, kind in own.items():
                with self.subTest(name=name):
                    counts("const y = items.map(NAME);\n", name, kind)  # handed on
                    counts("function f({ NAME }) {\n  return 1;\n}\n", name, kind) if name != "Function" else None
            for name in set(own) - {"process"}:
                with self.subTest(called=name):
                    counts("const y = NAME(1);\n", name, own[name])
                    # A scope does not help: the name counts where the file itself binds it.
                    counts("function f(NAME) {\n  return NAME;\n}\n", name, own[name])
            for name in ("jest", "vi", "expect"):
                counts("const y = NAME.value;\n", name, "test_runner")
            # Where it is only declared: a method of a class or of an object counts at its declaration; a member
            # that is only read may count as well.
            for name in ("module", "Function", "WebAssembly", "createRequire"):
                with self.subTest(method=name):
                    counts("class A {\n  NAME(item) {\n    return item;\n  }\n}\n", name, own[name])
                    counts("const o = {\n  NAME(item) {\n    return item;\n  }\n};\n", name, own[name])
            counts("const y = NAME.children;\n", "module", "module_as_a_value")
            counts("const y = o.NAME;\n", "createRequire", "create_require")
            self.assertEqual(read("function require(name) { return table[name]; }\nconst y = require(key);\n")[:2],
                             ([], ["computed_require"]))
            self.assertEqual(read('function require(name) { return table[name]; }\nconst y = require("key");\n')[:2],
                             ([], []))
            # The name process: the reading takes it as the file's own in a few forms and in no other, so the
            # advice makes no exception for it. Each of these is how code is written, and each is counted
            # (the forms a reviewer of this rule found when the rule gave leave for "const, let or var", "a
            # parameter", "a function or a class of that name" and "a call"); none is with a free name.
            for form in ("for (const NAME of list) {\n  use(NAME);\n}\n",
                         "for (let NAME = 0; NAME < 3; NAME++) {\n  use(NAME);\n}\n",
                         "const other = 1, NAME = make();\nuse(NAME);\n",
                         "const f = (NAME) => use(NAME);\n", "items.forEach((NAME) => run(NAME));\n",
                         "const g = NAME => use(NAME);\n", "function f(NAME = make()) {\n  return use(NAME);\n}\n",
                         "function f(...NAME) {\n  return use(NAME);\n}\n",
                         "const f = function NAME(n) {\n  return n ? use(NAME) : 0;\n};\n",
                         "const C = class NAME {\n  again() {\n    return use(NAME);\n  }\n};\n",
                         "function f(x) {\n  if (x) {\n    var NAME = make();\n  }\n  return use(NAME);\n}\n",
                         "class A {\n  NAME = (x) => x;\n}\n", "NAME?.(1);\n", "NAME`x`;\n", "const p = new NAME;\n",
                         "{\n  let NAME = 1;\n  use(NAME);\n}\nrun(NAME);\n",
                         "const NAME = make();\nconst g = globalThis;\nuse(NAME);\n",
                         "const NAME = make();\nconst s = 'process';\nuse(NAME);\n"):
                with self.subTest(form=form):
                    counts(form, "process", "other_process")
            # "In a few forms only": the reason is true, and promises none of them.
            self.assertEqual(read("const process = make();\nconst y = items.map(process);\n")[:2], ([], []))
            self.assertEqual(read("const y = process(1);\n")[:2], ([], []))
            # And only for that name: no other is taken as the file's own where the file binds it.
            self.assertEqual(read("const jest = make();\nconst y = items.map(jest);\n")[:2], ([], ["test_runner"]))
            # Node's own process module. The reading counts a load of it under every name but process, and an
            # author that renamed `import process from "node:process"` on the advice above was given the
            # defect: so the rule says how that one load is written, in the forms the reading takes and no
            # other, and what counts.
            self.assertIn(
                "Node's own process needs no load, and the name process stands for it alone: where a file loads the "
                "module process or node:process all the same, the load is a statement of its own, written in one of "
                "these ways and no other, import process from \"node:process\", import * as process from "
                "\"node:process\", const process = require(\"node:process\"), or one that takes plain members apart "
                "by name, without a default and without a rest, as import { env } from \"node:process\" or const "
                "{ env } = require(\"node:process\") does; under another name, exported on, handed on, or taken apart "
                "for a member that loads (binding, _linkedBinding, dlopen, getBuiltinModule, mainModule) the load "
                "counts.", rule)
            self.assertIn("is a finding only where that is a lent release, a relative path that names no file of the "
                          "candidate, Node's process module loaded in another way than is said above, a module that "
                          "starts another program or thread", rule)
            self.assertEqual(set(own_releases._PROCESS_GIVES), {"binding", "_linkedBinding", "dlopen", "getBuiltinModule",
                                                                "mainModule"})
            for module in ("node:process", "process"):
                with self.subTest(module=module):
                    for written in ('import process from "MODULE";\nuse(process.env);\n',
                                    'import * as process from "MODULE";\nuse(process.argv);\n',
                                    'const process = require("MODULE");\nuse(process.env);\n',
                                    'import { env } from "MODULE";\nuse(env);\n',
                                    'import { env, argv as given } from "MODULE";\n',
                                    'const { env } = require("MODULE");\nuse(env);\n',
                                    'const { env, argv } = require("MODULE");\n'):
                        self.assertEqual(read(written.replace("MODULE", module))[:2], ([], []), written)
                    for counted in ('import proc from "MODULE";\n', 'import nodeProcess from "MODULE";\n',  # another name
                                    'import * as proc from "MODULE";\n', 'const proc = require("MODULE");\n',
                                    'export { default } from "MODULE";\n', 'export * from "MODULE";\n',  # exported on
                                    'use(require("MODULE"));\n',  # handed on
                                    'import { binding } from "MODULE";\n', 'import { dlopen as open } from "MODULE";\n',
                                    'import { mainModule } from "MODULE";\n', 'import { getBuiltinModule } from "MODULE";\n',
                                    'const { binding } = require("MODULE");\n', 'const b = require("MODULE")._linkedBinding;\n',
                                    # "A statement of its own", "without a default and without a rest": the sentence
                                    # covers no more than the reading lets pass. Each of these is counted.
                                    'const fs = require("fs"), process = require("MODULE");\n',  # a later name of a statement
                                    'const { env = {} } = require("MODULE");\n',  # a member with a default
                                    'const { env, ...rest } = require("MODULE");\n',  # a rest
                                    'import process, * as all from "MODULE";\n', 'import other, { env } from "MODULE";\n'):
                        self.assertEqual(read(counted.replace("MODULE", module))[:2], ([], ["other_process"]), counted)
            # The name then stands for Node's process, and is read as the global is: what loads counts.
            self.assertEqual(read('import process from "node:process";\nconst y = process.binding("x");\n')[:2],
                             ([], ["other_process"]))
            self.assertEqual(read('const y = process.env.X;\nprocess.on("exit", done);\n')[:2], ([], []))  # no load
            # The issue's own sentence on a plain load, which the author reads as the defect's detail, names it too.
            self.assertIn("a file that the tree does not hold, Node's process module where it is neither given the name "
                          "process nor taken apart for plain members, or a module that starts another program or thread, "
                          "runs text as code, is Node's own loader or belongs to a test runner.",
                          prompts.text("shared.own_release.issue"))
        # Every kind the reading knows has its words, which a finding says and the contract's note lists.
        self.assertEqual(set(own_releases.MEANING), set(own_releases.KINDS))
        for kind in own_releases.KINDS:
            self.assertIn(own_releases.MEANING[kind], rewrite.own_releases_rule(), kind)
        # The files that cannot be read are the reading's: every reason it gives is named, with its numbers.
        unread = ("A file that cannot be read cannot be cleared and counts the same: a script, or a file without a "
                  "suffix, that does not read to its end (a string, a comment or a bracket that does not close, code "
                  "nested too deep, a slash or a < that can be read two ways), a file that is a link, no text of UTF-8 "
                  "or larger than %d bytes, and every file beyond the first %d that were written."
                  % (own_releases.MAX_AUTHORED_BYTES, own_releases.MAX_AUTHORED_FILES))
        self.assertIn(unread, rewrite.own_releases_rule())
        for reason in ("a string, a comment or a bracket that does not close", "code nested too deep"):
            # the finding's own words for the same reasons
            self.assertIn(reason, prompts.text("shared.own_release.unread.not_to_its_end"))

    def test_a_run_that_read_a_lent_release_is_told_by_the_id_of_its_obligation_and_field_by_field(self):
        release = self.RELEASE
        plan = self.node("lint", "unit")
        found = {"unit": {"reads": {release: "node_modules/core-1/index.js"}, "readers": {release: ["src/a.js"]}},
                 "gone": {"reads": {release: "node_modules/core-1/index.js"}}}
        feedback = self.feedback([own_release_watch.issue(found)], plan)
        defect, = feedback["candidate_defects"]
        # The check is named as the contract names it (behavior_obligations: check-2), never by the manifest's
        # name, which no author reads; a check the manifest does not declare is left out.
        self.assertEqual({key: value for key, value in defect.items() if key != "detail"},
                         {"code": "candidate_run_reads_own_release", "paths": ["src/a.js"],
                          "reads": {"check-2": {release: "node_modules/core-1/index.js"}},
                          "readers": {"check-2": {release: ["src/a.js"]}}})
        self.assertEqual(defect["detail"], own_release_watch.issue({"check-2": found["unit"]})["detail"])
        self.assertIn("check-2: src/a.js read " + release, defect["detail"])
        self.assertNotIn("unit", json.dumps(feedback["candidate_defects"]))
        ids, note, here, rule = feedback["limitations"][-4:]
        self.assertEqual((here, rule), (prompts.text("author.feedback.candidate_defects.rule_here"), rewrite.own_releases_rule()))
        # A count check runs with the others and is watched: its id is in the feedback's count_checks, not
        # among the contract's behavior obligations, and the sentence says so.
        self.assertEqual(ids, "A candidate defect names a check by its id, check-N: the id of its behavior obligation in "
                              "the contract, or, where the contract lists no obligation of that id, a check that only "
                              "counts for the performance criteria.")
        # The note says what the fields are, each by its name, and how many entries the detail names; what a
        # read, a started program and a run that is not known mean is the detail's to say, once.
        self.assertIn("Its fields hold check by check what detail says in words, each field only where a run recorded "
                      "such a thing, and every entry where detail names the first %d of a kind: reads names each release "
                      "with the first path that was read of it, readers lists the files that asked for it themselves, "
                      "through lists each package of the install that asked for it with the file that stood above it, "
                      "hidden lists the releases that were read with nothing on the stack, started lists each program "
                      "with the file that started it, the package of the install it was started through and 1 where "
                      "what it was given names a directory of the install, and unknown names in one word why it is not "
                      "known what a run read." % own_release_watch.MAX_NAMED, note)
        for said in ("Take out of the candidate", "a callback started which Node itself ran", "A program that is no Node",
                     *own_release_watch.UNKNOWN.values()):
            self.assertNotIn(said, note)
        every = {"unit": {"reads": {release: ""}, "hidden": [release], "started": [["cp", "src/a.js", "", 1]],
                          "unknown": "recorder_changed"},
                 "lint": {"unknown": "no_record"}}
        feedback = self.feedback([own_release_watch.issue(every)], plan)
        defect, = feedback["candidate_defects"]
        self.assertEqual((defect["hidden"], defect["started"], defect["unknown"]),
                         ({"check-2": [release]}, {"check-2": [["cp", "src/a.js", "", 1]]},
                          {"check-1": "no_record", "check-2": "recorder_changed"}))
        # The reasons are said in the judge's own words in the detail, those the defect names and no other.
        for reason, said in own_release_watch.UNKNOWN.items():
            (self.assertIn if reason in ("no_record", "recorder_changed") else self.assertNotIn)(said, defect["detail"])
        # Every reason the comparison can give has its words, and the rule names them all before a run does.
        compared = own_release_watch.compared.__code__.co_consts
        self.assertEqual({reason for reason in own_release_watch.UNKNOWN if reason in compared},
                         set(own_release_watch.UNKNOWN))
        for said in own_release_watch.UNKNOWN.values():
            self.assertIn(said, rewrite.own_releases_rule())

    def test_a_file_that_is_not_the_candidates_is_named_to_its_author_as_what_it_is(self):
        # A test of the original, or a file the job does not know, may be the nearest file on a stack: its
        # path is no author's to see, and the note says what stands in its place, in the words the defect has.
        release = self.RELEASE
        found = {"unit": {"reads": {release: "node_modules/core-1/index.js"},
                          "readers": {release: ["src/a.js", "tests/a.test.js", "lib/other.js"]},
                          "started": [["cp", "tests/a.test.js", "", 0]]}}
        feedback = self.feedback([own_release_watch.issue(found)], self.node())
        defect, = feedback["candidate_defects"]
        self.assertEqual(defect["readers"], {"check-1": {release: ["src/a.js", repair_policy.TEST_FILE, repair_policy.OTHER_FILE]}})
        self.assertEqual((defect["started"], defect["paths"]), ({"check-1": [["cp", repair_policy.TEST_FILE, "", 0]]}, ["src/a.js"]))
        for hidden in ("tests/a.test.js", "lib/other.js"):
            self.assertNotIn(hidden, json.dumps(feedback))
        self.assertIn("A file that the job does not know as the candidate's stands in these fields and in detail as %s or "
                      "as %s: its path is not yours to see." % (repair_policy.TEST_FILE, repair_policy.OTHER_FILE),
                      feedback["limitations"][-3])
        self.assertIn("check-1: src/a.js, %s, %s read " % (repair_policy.TEST_FILE, repair_policy.OTHER_FILE), defect["detail"])

    def test_a_run_that_recorded_no_read_is_not_said_to_have_read_a_release(self):
        # The comparison gives a defect with a started program alone (the original started it from another
        # file) and one with a run that is not known alone: neither holds a read, and neither is told one,
        # by the issue's text (which a host reads, and the author as the defect's detail) or by the note.
        before = [{"name": "unit", "own_releases_read": {"processes": 1, "releases": [], "paths": {},
                                                          "programs": [["git", "src/cli.js", [], [], 0]]}}]
        after = [{"name": "unit", "status": "passed",
                  "own_releases_read": {"processes": 1, "releases": [], "paths": {},
                                        "programs": [["git", "src/run.js", [], [], 0]]}}]
        started = own_release_watch.compared(before, after)
        self.assertEqual(started, {"unit": {"started": [["git", "src/run.js", "", 0]]}})
        gone = own_release_watch.compared(before, [{"name": "unit", "status": "passed"}])
        self.assertEqual(gone, {"unit": {"unknown": "no_record"}})
        read = prompts.text("shared.own_release_run.issue")
        self.assertIn("Take out of the candidate what loads it.", read)
        for found, field, begins in (
                (started, "started", "A file of the tree started a program that it did not start in the original's run "
                                     "of the check: check-1: src/run.js started git."),
                (gone, "unknown", "What a run read is not known, and so not verified, where it left no record")):
            with self.subTest(field=field):
                issue = own_release_watch.issue(found)
                feedback = self.feedback([issue], self.node(files=("src/run.js",)))
                defect, = feedback["candidate_defects"]
                self.assertEqual(set(defect) - {"code", "paths", "detail"}, {field})
                self.assertTrue(defect["detail"].startswith(begins), defect["detail"])
                self.assertEqual(defect["detail"], issue["detail"].replace("unit: ", "check-1: ").replace("(unit)", "(check-1)"))
                for told in (issue["detail"], *feedback["limitations"][-4:-1]):
                    for piece in ("read a release", "Take out of the candidate what loads it", "what loads the release"):
                        self.assertNotIn(piece, told)
                self.assertEqual(feedback["limitations"][-1], rewrite.own_releases_rule())
        # A run that read is told so, before its reads.
        both = own_release_watch.issue({"unit": {"reads": {self.RELEASE: ""}, "started": [["git", "src/run.js", "", 0]]}})
        self.assertTrue(both["detail"].startswith(read + " unit: " + self.RELEASE + "."), both["detail"])

    def test_what_a_comparison_writes_of_a_run_reaches_its_author_whole(self):
        # The author's defect leaves out a check the manifest does not declare. None is in a report a
        # comparison of the plan made: every field the comparison can write, in the form it writes it, is in
        # the defect under the check's id, and the report's own issue stays as it was.
        import copy
        release = self.RELEASE
        before = [{"name": "unit", "own_releases_read": {"processes": 1, "releases": [], "paths": {}}}]
        after = [{"name": "unit", "status": "passed", "own_releases_read": {
                      "processes": 1, "releases": [release], "paths": {release: "node_modules/core-1/index.js"},
                      "readers": {release: [["src/a.js", [], []], ["src/b.js", ["helper"], ["/"]], ["", [], []]]},
                      "programs": [["cp", "src/a.js", [], [], 1]], "recorder_changed": True}},
                 # A result of a check the baseline has none of says nothing: the comparison names no such check.
                 {"name": "another", "status": "passed", "own_releases_read": {
                      "processes": 1, "releases": [release], "paths": {release: "x"}}}]
        found = own_release_watch.compared(before, after)
        self.assertEqual(list(found), ["unit"])
        self.assertEqual(sorted(found["unit"]), ["hidden", "readers", "reads", "started", "through", "unknown"])
        issue = own_release_watch.issue(found)
        kept = copy.deepcopy(issue)
        defect, = self.feedback([issue], self.node(files=("src/a.js", "src/b.js")))["candidate_defects"]
        self.assertEqual({key: defect[key] for key in defect if key not in ("code", "paths", "detail")},
                         {key: {"check-1": issue[key]["unit"]} for key in found["unit"]})
        self.assertEqual(issue, kept)  # what a host reads of the report is untouched

    def test_a_record_of_a_run_that_is_not_in_the_comparisons_form_tells_its_code_and_the_known_paths(self):
        # A report is read back from a file: what it holds of a run reaches an author only as the comparison's
        # own builder makes it again, and nothing in it stops the feedback. A record the builder cannot take
        # tells its code and the paths the job knows as the candidate's, and no field and no text.
        release = self.RELEASE
        odd = {"code": "candidate_run_reads_own_release", "detail": "a text of another making", "paths": ["src/a.js", "x.js"],
               "reads": {"unit": {release: "node_modules/core-1/index.js"}},
               "readers": {"unit": {release: ["src/a.js", 9, None]}},
               "started": {"unit": [["cp", "src/a.js", "", 1], ["cp", "src/a.js", ""], "cp"]},
               "unknown": {"unit": ["no_record"]}}
        feedback = self.feedback([odd], self.node())
        self.assertEqual(feedback["candidate_defects"], [{"code": "candidate_run_reads_own_release", "paths": ["src/a.js"]}])
        self.assertNotIn("a text of another making", json.dumps(feedback))
        # Only what has the form is taken; a check the manifest does not hold, and a field of another form, are not.
        partly = {"code": "candidate_run_reads_own_release", "detail": "a text of another making", "paths": ["src/a.js"],
                  "reads": {"unit": {release: "node_modules/core-1/index.js"}, 5: {release: "x"}, "gone": {release: "y"}},
                  "readers": {"unit": {release: ["src/a.js"]}}, "hidden": "no table", "unknown": {"unit": ["no_record"]}}
        defect, = self.feedback([partly], self.node())["candidate_defects"]
        self.assertEqual({key: value for key, value in defect.items() if key != "detail"},
                         {"code": "candidate_run_reads_own_release", "paths": ["src/a.js"],
                          "reads": {"check-1": {release: "node_modules/core-1/index.js"}},
                          "readers": {"check-1": {release: ["src/a.js"]}}})
        self.assertNotIn("a text of another making", defect["detail"])
        # What a record that is no report of the comparison holds stops nothing either.
        self.assertTrue(rewrite.defect_notes([{"code": "candidate_run_reads_own_release", "unknown": ["x"],
                                               "reads": 3, "started": {"check-1": {}}}], []))

    def test_a_repair_that_is_blocked_because_checks_changed_their_inputs_says_so(self):
        blocked = self.feedback([{"code": "checks_modified_inputs", "detail": "Checks changed source, test or dependency "
                                  "files while running.", "paths": ["pkg/core.py"]}])
        self.assertEqual((blocked["repair_blocked"], blocked["issues"]), (True, ["checks_modified_inputs"]))
        self.assertTrue(blocked["limitations"][-1].startswith("repair_blocked with checks_modified_inputs among issues says"))
        self.assertIn("no repair is decided on it", blocked["limitations"][-1])
        # Another frozen input that changed blocks the repair too and has no sentence of this kind.
        other = self.feedback([{"code": "checks_changed_head", "detail": "The Git revision changed."}])
        self.assertEqual((other["repair_blocked"], other["limitations"]), (True, self.feedback([])["limitations"]))

    def test_an_errors_origin_is_said_in_the_words_of_the_selections_ecosystem(self):
        cases = {"tests/a.test.ts::adds": "passed", "tests/a.test.ts::formats": "passed"}
        report = {"checks": [{"name": "unit", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0, "case_status": cases},
                              "current": {"status": "failed", "exit_code": 1, "cases": {"failed": 1},
                                          "case_status": {**cases, "tests/a.test.ts::formats": "failed"},
                                          "case_errors": {"tests/a.test.ts::formats": {"type": "TypeError",
                                                                                       "origin": "candidate"}}}}],
                  "issues": []}

        def limitations(files):
            plan = {**self.PLAN, "capabilities": [{"id": "core", "label": "Core", "files": files}]}
            feedback = rewrite.safe_feedback(plan, report, 0, False, {})
            self.assertTrue(feedback["failed_obligations"] and feedback["failed_obligations"][0].get("errors"), feedback)
            return feedback["limitations"]
        node = prompts.text("author.feedback.field.origin.node")
        self.assertIn("undefined where the original returns a value", node)
        for word in ("None", "DependencyUnresolved", "operation"):  # Python's, and never set for a Node failure
            self.assertNotIn(word, node)
        self.assertIn(node, limitations(["src/a.ts"]))
        self.assertNotIn(rewrite.ORIGIN, limitations(["src/a.ts"]))
        # A selection with any Python source, and a plan that names no files, read what they read before.
        for files in (["pkg/core.py"], ["pkg/core.py", "web/app.ts"], []):
            with self.subTest(files=files):
                self.assertIn(rewrite.ORIGIN, limitations(files))
                self.assertNotIn(node, limitations(files))


class LentReleasesTests(unittest.TestCase):
    """An author is told before it writes that the install holds releases of the project's own packages, and
    only where it does: the contract of such a job names them and states the rule, in the same field the two
    defects point to afterwards. A contract of any other job is what it was."""

    RELEASES = [{"path": "node_modules", "entry": "core-published", "name": "@fixture/core", "version": "0.9.0"},
                {"path": "node_modules", "entry": "dep/node_modules/@fixture/core", "name": "@fixture/core", "version": "0.8.0"}]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def twice(value):\n    return 2 * value\n")
        manifest = {"schema_version": 1, "name": "Fixture", "goal": "A contract",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                     {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": "doubles", "capabilities": ["core"], "compare": "output",
                                "argv": [sys.executable, "-B", "-c", "from core import twice; print(twice(2))"]}]}
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.plan = plan_capabilities(self.root, manifest, excluded=[])

    def test_a_contract_names_the_lent_releases_only_where_the_install_holds_some(self):
        # The checks a comparison runs are the manifest's and no other: so a check of a report made over this
        # plan always has its id in an author's defect (repair_policy._run_reads).
        from nanolize import capability_verification
        self.assertEqual([check["name"] for check in capability_verification._all_checks(self.plan)],
                         [check["name"] for check in self.plan["manifest"]["checks"]])
        plain = rewrite.contract(self.plan)
        self.assertNotIn("own_releases", plain)  # no directory is lent: the comparison reads no authored file either
        self.assertIsNone(rewrite.own_releases_told(self.plan))
        with mock.patch.object(dependencies, "releases", return_value=[]) as asked:
            self.assertEqual(rewrite.contract(self.plan), plain)  # an install without a release: the same
        # Asked as the comparison asks (own_releases.reach): of the manifest's lent directories.
        asked.assert_called_once_with(self.plan["manifest"].get(dependencies.FIELD))
        with mock.patch.object(dependencies, "releases", return_value=self.RELEASES + self.RELEASES[:1]):
            told = rewrite.contract(self.plan)
        # Each release once, named as a defect names it, and nothing else of the contract is another.
        self.assertEqual(told["own_releases"], {
            "note": prompts.text("author.contract.own_releases"), "rule": rewrite.own_releases_rule(),
            "releases": ["node_modules/core-published (@fixture/core 0.9.0)",
                         "node_modules/dep/node_modules/@fixture/core (@fixture/core 0.8.0)"]})
        # The fields a contract of a job without lent releases has, as it had them: one more is one to look at.
        self.assertEqual(list(plain), ["schema_version", "mode", "name", "goal", "capabilities", "source_budget",
                                       "rewrite_policy", "knowledge", "behavior_obligations", "instructions",
                                       "limitations"])
        self.assertEqual(told["own_releases"]["releases"], sorted(map(own_release_watch.named, self.RELEASES)))
        self.assertEqual({key: value for key, value in told.items() if key != "own_releases"}, plain)
        many = [{"path": "node_modules", "entry": "core-%02d" % index, "name": "core", "version": "0.%d.0" % index}
                for index in range(rewrite.MAX_NAMED_RELEASES + 5)]
        with mock.patch.object(dependencies, "releases", return_value=many):
            told = rewrite.own_releases_told(self.plan)
        self.assertEqual((len(told["releases"]), told["more"]), (rewrite.MAX_NAMED_RELEASES, 5))

    def test_a_feedback_says_the_rule_again_only_where_its_readers_contract_does_not_state_it(self):
        # own_releases_ruled is asked of the contract the feedback's reader has. For a workspace whose contract
        # stands as it was written, that file: whether it states the rule in today's words.
        authoring = self.root / "authoring"
        control = authoring / rewrite.CONTROL
        control.mkdir(parents=True)

        def sealed(contract):
            (control / "contract.json").write_text(json.dumps(contract) if isinstance(contract, dict) else contract)
        self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring))  # no contract there
        with mock.patch.object(dependencies, "releases", return_value=self.RELEASES):
            contract = rewrite.contract(self.plan)
        sealed(contract)
        # The file is what is asked: an install that holds no release now (or cannot be read now) changes
        # nothing of what the reader's contract states.
        self.assertIsNone(rewrite.own_releases_told(self.plan))
        self.assertTrue(rewrite.own_releases_ruled(self.plan, authoring))
        # A contract that was sealed before contracts stated the rule, and one that states it in other words
        # (an earlier rule).
        sealed({key: value for key, value in contract.items() if key != "own_releases"})
        self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring))
        sealed({**contract, "own_releases": {**contract["own_releases"], "rule": "Do not load a release."}})
        self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring))
        # A file that is no ordinary text of JSON: the author of a job can write there, and nothing it writes
        # stops the feedback or is followed.
        for odd in ("{", "[]", '{"own_releases": "text"}', "[" * 200000):
            sealed(odd)
            self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring), odd[:20])
        (control / "contract.json").unlink()
        elsewhere = self.root / "elsewhere.json"
        elsewhere.write_text(json.dumps(contract))
        (control / "contract.json").symlink_to(elsewhere)
        self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring))  # a link is not followed
        (control / "contract.json").unlink()
        (control / "contract.json").mkdir()
        self.assertFalse(rewrite.own_releases_ruled(self.plan, authoring))
        (control / "contract.json").rmdir()
        # For a workspace whose contract is written again from the plan before its author reads it: what a
        # contract written now states.
        self.assertFalse(rewrite.own_releases_ruled(self.plan))
        with mock.patch.object(dependencies, "releases", return_value=self.RELEASES):
            self.assertTrue(rewrite.own_releases_ruled(self.plan))
            self.assertEqual(rewrite.contract(self.plan)["own_releases"]["rule"], rewrite.own_releases_rule())

    def test_each_maker_of_a_feedback_asks_the_contract_its_own_reader_has(self):
        # Through the function a job's tools make an author's feedback with (job_tools.authoring._observed), over
        # a plan that lends a release, in a job that earlier code sealed: the job's own contract has no rule.
        import types
        from nanolize.job_tools import authoring as tools
        issue = own_releases.issue({"src/a.js": [BareCodeTests.FINDING]})
        bound = {"verification": {"checks": [], "issues": [issue]}, "checks": None, "installation": None, "performance": None}
        job = self.root / "job"
        control = job / "authoring" / rewrite.CONTROL
        control.mkdir(parents=True)
        ctx = types.SimpleNamespace(job_dir=job, config={}, read=lambda name: self.plan)
        rule, here = rewrite.own_releases_rule(), prompts.text("author.feedback.candidate_defects.rule_here")
        there = prompts.text("author.feedback.candidate_defects.rule_in_contract")
        with mock.patch.object(tools, "_bound", return_value=bound), \
                mock.patch.object(dependencies, "releases", return_value=self.RELEASES):
            contract = rewrite.contract(self.plan)
            (control / "contract.json").write_text(json.dumps({key: value for key, value in contract.items()
                                                               if key != "own_releases"}))
            # The author of the job's own workspace reads a contract without the rule: the feedback says so,
            # and ends with the rule.
            self.assertEqual(tools._observed(ctx, None)["limitations"][-2:], [here, rule])
            # The author of an implementation workspace of the same job reads a contract that is written from
            # the plan before its call, which states the rule: its feedback points there, and does not say
            # that its contract lacks it or say the rule again.
            parallel = tools._observed(ctx, None, authoring=job / "workspaces" / "one" / "authoring")["limitations"]
            self.assertEqual(parallel[-1], there)
            self.assertNotIn(here, parallel)
            self.assertNotIn(rule, parallel)
            # Once the job's own contract states the rule, its author is pointed there as well.
            (control / "contract.json").write_text(json.dumps(contract))
            own = tools._observed(ctx, None)["limitations"]
            self.assertEqual((own[-1], rule in own, here in own), (there, False, False))
        # An install that holds no release when a workspace's contract is written: that contract states no
        # rule, and the feedback of its author ends with it.
        with mock.patch.object(tools, "_bound", return_value=bound):
            self.assertEqual(tools._observed(ctx, None, authoring=job / "workspaces" / "one" / "authoring")
                             ["limitations"][-2:], [here, rule])
        # The other makers of a feedback, held by what they pass: the job's two decisions ask the job's own
        # workspace, and a repair outside a job asks the workspace it made.
        import ast
        calls = []
        for name in ("job_tools/decide.py", "job_tools/authoring.py", "standalone_repair.py"):
            tree = ast.parse((Path(rewrite.__file__).parent / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "safe_feedback":
                    given = {keyword.arg: ast.unparse(keyword.value) for keyword in node.keywords}
                    calls.append((name, given.get("ruled")))
        self.assertEqual(sorted(calls), [
            ("job_tools/authoring.py", "rewrite.own_releases_ruled(plan, ctx.job_dir / 'authoring' if authoring is None else None)"),
            ("job_tools/decide.py", "rewrite.own_releases_ruled(plan, ctx.job_dir / 'authoring')"),
            ("job_tools/decide.py", "rewrite.own_releases_ruled(plan, job_dir / 'authoring')"),
            ("standalone_repair.py", "rewrite.own_releases_ruled(plan, author)")])
        # A repair outside a job: the workspace it makes holds a contract that states the rule where the plan
        # lends a release, and its feedback is asked of that workspace.
        with mock.patch.object(dependencies, "releases", return_value=self.RELEASES):
            made = self.root / "repair" / "authoring"
            made.parent.mkdir()
            rewrite.make_workspace(made, self.plan)
            self.assertTrue(rewrite.own_releases_ruled(self.plan, made))
            told = rewrite.safe_feedback(self.plan, bound["verification"], 0, True, {},
                                         ruled=rewrite.own_releases_ruled(self.plan, made))["limitations"]
            self.assertEqual((told[-1], rule in told, here in told), (there, False, False))
        # A caller that does not say is taken for one whose reader's contract does not state the rule.
        self.assertEqual(rewrite.safe_feedback(self.plan, bound["verification"], 0, True, {})["limitations"][-2:], [here, rule])

    def test_the_rule_states_both_lines_and_the_defects_end_with_it(self):
        rule = rewrite.own_releases_rule()
        self.assertNotIn("${", rule)
        for said in ("Write the package yourself: a file of yours that loads a release of one of the project's own "
                     "packages has the released package do the work that is judged, and is a defect of the candidate.",
                     # What package.json names among the dependencies is what the notice of the verifier's files
                     # tells an author to write to: a release under another name is none of them.
                     "it is no dependency for your code to use, also where package.json names it among the "
                     "dependencies under another name.",
                     "Each check's run also records which releases its own processes read, under whatever name of "
                     "the install a release is reached",
                     "The recorder is loaded into every Node process of a check: leave it and its records as they are.",
                     # The self-check has the original's files that the call is lent, and no reader of JavaScript.
                     "The self-check of your workspace does not read your files for any of this: it has not the "
                     "verifier's reader of JavaScript, and of the original only the files you are lent.",
                     "where the original's file at the same path is among the files you are lent, compare yours with "
                     "it for what it held."):
            self.assertIn(said, rule)
        self.assertIn("rule says what your files are held to", prompts.text("author.contract.own_releases"))
        # Neither program reads a file for a release: the rule says so of the self-check.
        from nanolize import author_selfcheck
        for script in (author_selfcheck.SCRIPT, author_selfcheck.SCRIPT_NODE):
            self.assertNotIn("own_releases", script)

    def test_what_may_stay_is_what_the_runs_record_lets_stay(self):
        # "Wherever a check's run reads a release, the file that reads it must be the file that read it in the
        # original's run of that check": the same release read from another file is a defect, from the same
        # file none, and a package that loads the release it depends on is not counted, whichever file loads it.
        # What the comparison of the runs does with each is held in its own tests, against the same sentences
        # (test_own_release_watch.ComparisonTests: a file of the tree that reads a release the original read
        # otherwise, a package that excuses a read only where it asked the same way), and what the reading of
        # the files lets stay and lets move in the reading's.
        self.assertIn("A load that lands in a release is held closer: under the project's own name beside a release "
                      "it is allowed only in the file at the original's path, and where a file of the candidate asks "
                      "for a release itself in a check's run, with no package of the install between, it must be a "
                      "file that asked for it in the original's run of that check. A package of the install that "
                      "loads the release it depends on is not counted so, whichever file first loads the package.",
                      rewrite.own_releases_rule())


if __name__ == "__main__":
    unittest.main()
