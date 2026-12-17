# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario files a test designer writes beside its tests: the gates of their form, the trial with
the leaf's knockout, the cases the recording names, and the leaves asked for scenarios alone.
Scripted runners; no model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_validity import CASES, POLICY
from nanolize import check_executor, effort_runner, leaf_test_design, performance_evidence, scenarios, verification
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

EXPORT = '''import extra


def scenario_two():
    """Exporting the number 2."""
    return extra.export(2)


def scenario_printed():
    """Exporting the number -3 and printing the result."""
    print(extra.export(-3))
'''
# Shows the same with the leaf's functions knocked out: a value the module made when it was imported.
CONSTANT = '''import extra


def scenario_name():
    """The name of the module."""
    return extra.__name__
'''
# Shows something else in every run.
RANDOM = '''import random

import extra


def scenario_steady():
    """Exporting the number 1."""
    return extra.export(1)


def scenario_lucky():
    """Exporting the number 1 beside a random number."""
    return [extra.export(1), random.SystemRandom().random()]
'''
FILES = {"scenario_export.py": EXPORT, "scenario_constant.py": CONSTANT, "scenario_random.py": RANDOM}
# What its one function shows depends on the machine: a reviewer's reason to veto the file.
MORE = "import os\n\nimport extra\n\n\ndef scenario_five():\n    return [extra.export(5), os.sep]\n"
STEADY = "import extra\n\n\ndef scenario_five():\n    return extra.export(5)\n"
# A second case that no gate before the run sees: a function bound by an assignment, under a name of its own
# choosing; and one defined in a block.
STRAY = ("import extra\n\n\ndef scenario_two():\n    return extra.export(2)\n\n\ndef make():\n"
         "    def inner():\n        return extra.export(3)\n"
         "    inner.__name__ = 'scenario_expects_6_for_the_input_3' + '_y' * 60\n    return inner\n\n\n"
         "scenario_other = make()\n")
BLOCK = ("import extra\n\n\ndef scenario_two():\n    return extra.export(2)\n\n\nif extra:\n"
         "    def scenario_three():\n        return extra.export(3)\n")
# One of its two functions has a name no case may have (it is longer than a case's name may be).
LONG = "scenario_two_" + "x" * 80
ODD = EXPORT.replace("def scenario_two():", "def %s():" % LONG)
RUNNER = """import json, sys
mode, result, log = sys.argv[1:4]
text = sys.stdin.read()
payload = next(json.loads(line) for line in text.splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "offered": "scenario_<name>" in text,
                             "told_scenarios": "marks scenario" in text}) + "\\n")
directory = payload.get("directory", "")
FILES = %(files)r
def scenarios(*names):
    return [{"path": directory + name, "content": FILES[name], "features": [], "knowledge_ids": []} for name in names]
answer = {
    "good": lambda: {"tests": [], "scenarios": scenarios("scenario_export.py")},
    # Two valid files, one of which shows something of the machine; asked to correct it, the file as it
    # lies in the workspace without that, written there and listed without content.
    "vague": lambda: ((lambda path: (open(path, "w").write(%(steady)r),
                                     {"tests": [], "scenarios": [{"path": path, "features": [], "knowledge_ids": []}]})[-1])(
                          payload["revise"][0])
                      if payload.get("wanted") == "revision" and "os.sep" in open(payload["revise"][0]).read() else
                      {"tests": [], "scenarios": scenarios("scenario_export.py") + [
                          {"path": directory + "scenario_more.py", "content": %(more)r, "features": [], "knowledge_ids": []}]}),
    # A reviewer that reads the files and vetoes a scenario file that shows the machine's path separator.
    "exact": lambda: {"verdicts": [{"path": test["path"], "reason": "scenario_five shows something of the machine",
                                    "accept": "os.sep" not in open(test["path"]).read()}
                                   for test in payload["tests"]]},
    # The same file with a function whose name no case may have.
    "odd": lambda: {"tests": [], "scenarios": [{"path": directory + "scenario_export.py", "content": %(odd)r,
                                                "features": [], "knowledge_ids": []}]},
    "all": lambda: {"tests": [], "scenarios": scenarios(*sorted(FILES))},
    # The test files and scenario files a test wrote beside this runner (what they hold is made there).
    "given": lambda: {kind: [{"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
                             for name, content in sorted(files.items())]
                      for kind, files in json.load(open(sys.argv[0][:-len("runner.py")] + "given.json")).items()},
    # Two files, each with a case that is no function its text defines at its top.
    "stray": lambda: {"tests": [], "scenarios": [
        {"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
        for name, content in (("scenario_export.py", %(stray)r), ("scenario_block.py", %(block)r))]},
    # An answer from before scenarios: tests only, here none.
    "none": lambda: {"tests": []},
    # A file written in the workspace and listed without its content, as a designer does.
    "written": lambda: (__import__("os").makedirs(directory, exist_ok=True),
                        open(directory + "scenario_export.py", "w").write(FILES["scenario_export.py"]),
                        {"tests": [], "scenarios": [{"path": directory + "scenario_export.py", "features": [],
                                                     "knowledge_ids": []}]})[-1],
    # One test file and seven scenario files that are refused before they run, and a good scenario file after them.
    "many": lambda: {"tests": [{"path": directory + "test_x.py", "content": "import subprocess\\n\\n\\ndef test_x():\\n    assert True\\n",
                                "features": [], "knowledge_ids": []}],
                     "scenarios": [{"path": directory + "scenario_" + str(number) + ".py", "content": "def scenario_x(value):\\n    return 1\\n",
                                    "features": [], "knowledge_ids": []} for number in range(7)] + scenarios("scenario_export.py")},
    "accept": lambda: {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]},
    "veto": lambda: {"verdicts": [{"path": test["path"], "accept": False, "reason": "no function of it exercises the leaf"}
                                  for test in payload["tests"]]},
}[mode]()
open(result, "w").write(json.dumps(answer))
""" % {"files": FILES, "odd": ODD, "more": MORE, "steady": STEADY, "stray": STRAY, "block": BLOCK}
FOLDER = "tests/nanolize_contracts/extra/"


def varied(call):
    """Whether a call of verification._repeat_stability asked for other hash seeds (its ``vary``), whether
    the call names it by position, by keyword or not at all."""
    return call.args[4] if len(call.args) > 4 else call.kwargs.get("vary", False)


class ScenarioFormTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def reasons(self, content, path=FOLDER + "scenario_export.py", taken=()):
        test = {"path": path, "content": content, "features": [], "knowledge_ids": []}
        return leaf_test_design._scenario_reasons(test, "extra", self.tree, set(taken))

    def test_a_scenario_file_is_started_by_the_interpreter_of_the_test_command(self):
        launch = leaf_test_design.scenario_launch
        self.assertEqual(launch({"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}), ["python"])
        self.assertEqual(launch({"argv": [".venv/bin/python3.11", "-B", "-W", "error", "-m", "pytest", "{test_file}"]}),
                         [".venv/bin/python3.11", "-B", "-W", "error"])
        # No interpreter is named: pytest's own program, a tool that runs it, another runner.
        for argv in (["pytest", "{test_file}"], ["uv", "run", "pytest", "{test_file}"], ["uv", "run", "python", "-m", "pytest"],
                     ["python", "tests/run_one.py", "{test_file}", "{junit_path}"], ["python", "-m", "unittest", "{test_file}"]):
            self.assertIsNone(launch({"argv": argv}), argv)
        check = leaf_test_design._scenario_check(
            {"argv": ["python", "-B", "-m", "pytest", "{test_file}"], "env": {"A": "1"}, "timeout": 40, "inputs": ["data"]},
            ["python", "-B"], "extra", {"path": FOLDER + "scenario_export.py", "features": ["f"], "knowledge_ids": []}, "ab-1")
        self.assertEqual(check, {
            "name": "scenario-extra-ab-1", "argv": ["python", "-B", FOLDER + "scenario_export.py"], "compare": "output",
            "scenario": True, "role": "contract", "capabilities": ["extra"], "env": {"A": "1"}, "timeout": 40,
            "inputs": ["data", FOLDER + "scenario_export.py"], "test_nodes": [FOLDER + "scenario_export.py"], "features": ["f"]})

    def test_the_form_of_a_scenario_file_is_checked_before_it_runs(self):
        self.assertEqual(self.reasons(EXPORT), [])
        self.assertEqual(self.reasons("import extra\n\n\ndef scenario_tmp(tmp_path):\n    \"\"\"Exporting into a directory.\"\"\"\n"
                                      "    return extra.export(1)\n"), [])
        for content, code, said in (
                ("import extra\n\n\ndef helper():\n    return extra.export(1)\n", "no_scenario_function", None),
                (EXPORT + "\n\ndef test_two():\n    assert extra.export(2) == '4'\n", "test_in_scenario_file", None),
                (EXPORT.replace("def scenario_two():", "def scenario_two(value=2):"), "invalid_scenario_function",
                 "scenario_two has parameters other than tmp_path"),
                (EXPORT.replace("def scenario_two():", "async def scenario_two():"), "invalid_scenario_function", "scenario_two is async"),
                (EXPORT.replace("def scenario_two():", "@staticmethod\ndef scenario_two():"), "invalid_scenario_function",
                 "scenario_two has a decorator"),
                (EXPORT.replace("    return extra.export(2)", "    yield extra.export(2)"), "invalid_scenario_function",
                 "scenario_two yields"),
                (ODD, "invalid_scenario_function", LONG + " has a name that is not ASCII letters, digits and underscores, "
                                                          "or is longer than 80 characters"),
                (EXPORT.replace("def scenario_two():", "def scenario_zw\u00f6lf():"), "invalid_scenario_function",
                 "scenario_zw\u00f6lf has a name that is not ASCII letters"),
                (EXPORT.replace("extra.export(2)", "extra._hidden(2)"), "private_name", None),
                ("import subprocess\n" + EXPORT, "forbidden_import", "imports: subprocess"),
                ("import extra\n" + "".join("\n\ndef scenario_%d():\n    \"\"\"Exporting the number %d.\"\"\"\n    return extra.export(%d)\n"
                                             % (number, number, number) for number in range(101)),
                 "too_many_scenario_functions", "101 scenario functions; a file holds at most 100"),
                ("def scenario_two(:\n", "does_not_parse", None)):
            found = self.reasons(content)
            self.assertIn(code, found, (content, found))
            if said:
                self.assertTrue(any(said in item for item in found), (said, found))
            self.assertNotIn("no_assertion", found)
            self.assertNotIn("no_test_function", found)
        # A file as large as the largest a designer wrote in a real job (60 functions) is not refused for its size.
        self.assertEqual(self.reasons("import extra\n" + "".join(
            "\n\ndef scenario_%d():\n    \"\"\"Exporting the number %d.\"\"\"\n    return extra.export(%d)\n"
            % (number, number, number) for number in range(60))), [])
        # Its own directory, its own kind of name, and no path twice.
        for path in (FOLDER + "test_export.py", FOLDER + "scenario-export.py", "tests/scenario_export.py",
                     FOLDER + "deeper/scenario_export.py"):
            self.assertEqual(self.reasons(EXPORT, path), ["invalid_or_taken_path"], path)
        self.assertEqual(self.reasons(EXPORT, taken=[FOLDER + "scenario_export.py"]), ["invalid_or_taken_path"])

    def usable(self, content):
        test = {"path": FOLDER + "scenario_export.py", "content": content, "features": [], "knowledge_ids": []}
        return test, leaf_test_design._usable_scenarios(test)

    def test_a_case_is_known_by_its_functions_name_and_nothing_is_written_about_it(self):
        # Before: every function needed a docstring of one sentence that said its call and its values, named no
        # test and no file and had at most 600 characters; it became the first half of a fact, a reviewer judged
        # it, and a function without one was taken out (scenario_without_description, scenario_description_too_long,
        # invalid_scenario_description). In three jobs on tqdm 21 of 54 vetoes were of such a sentence. Nothing
        # is read of a docstring now: a file without any passes, and so does one that says anything at all.
        for docstring in ("", '    """What scenario_printed also exports, see tests/test_api.py::test_two."""\n',
                          '    """%s"""\n' % ("x" * 5000)):
            content = EXPORT.replace('    """Exporting the number 2."""\n', docstring)
            given, found = self.usable(content)
            self.assertIs(found, given)
            self.assertEqual(self.reasons(content), [])
        self.assertEqual(leaf_test_design._scenario_functions(EXPORT), [("scenario_two", None), ("scenario_printed", None)])
        for gone in ("MAX_DESCRIPTION", "TOO_LONG"):
            self.assertFalse(hasattr(leaf_test_design, gone), gone)
        self.assertFalse(hasattr(scenarios, "statement"))
        # The name is the case's name, for the owner's page and for an author whose candidate fails the case: so it
        # is one a case may have, and never comes with the file.
        name = scenarios.case_name
        self.assertEqual((name(FOLDER + "scenario_export.py::scenario_two"), name("scenario_two"), name("scenario_A_9")),
                         ("scenario_two", "scenario_two", "scenario_A_9"))
        self.assertEqual(len(name("scenario_" + "x" * 71)), scenarios.MAX_CASE_NAME)
        for other in ("scenario_" + "x" * 72, "scenario_", "scenario_zw\u00f6lf", "scenario_a b", "scenario_a-b", "test_two",
                      "scenario_a\nb", FOLDER + "scenario_export.py::", None, 5):
            self.assertIsNone(name(other), other)
        # The limit is in what the designer reads, and in the note about a function that was taken out.
        said = "at most %d characters" % scenarios.MAX_CASE_NAME
        self.assertIn(said, leaf_test_design._designer_prompt(60, scenarios=True))
        self.assertIn(said, leaf_test_design._cut_note([{"function": "scenario_two", "reason": "x"}])[1])
        self.assertIn("a docstring is not read", leaf_test_design.prompts.text("test_designer.scenarios"))
        # A reviewer and a revision are told nothing of a function's own docstring. The docstring they are told
        # of is one of the project's that a function reads, which no test may hold the rewritten project to.
        for name, said in (("test_reviewer.scenarios", ["returns or prints a docstring that the project's source writes"]),
                           ("test_designer.revision", ["an assertion or a scenario function that reads a docstring",
                                                       "other than one on a docstring that the reason names"])):
            text = leaf_test_design.prompts.text(name)
            for phrase in said:
                self.assertEqual(text.count(phrase), 1, name)
                text = text.replace(phrase, "")
            self.assertNotIn("docstring", text, name)
        # A measured function's sentence keeps its limit: an author whose code is slower is told it cut there.
        self.assertEqual(leaf_test_design.MAX_MEASURED_DESCRIPTION, performance_evidence.MAX_SENTENCE)
        measured = "at most %d characters" % leaf_test_design.MAX_MEASURED_DESCRIPTION
        self.assertIn(measured, leaf_test_design._designer_prompt(60, performance={"tolerance_percent": 10}))

    def test_a_scenario_function_that_cannot_be_used_is_taken_out_and_the_file_goes_on(self):
        # Before: one function the harness could not use refused the file with all its other functions (20 of
        # them in one job on tqdm), and a leaf that had another accepted file was never asked again.
        self.assertIn("invalid_scenario_function", self.reasons(ODD))
        for content, function in (
                (ODD, LONG),
                (EXPORT.replace("def scenario_two():", "def scenario_two(value=2):"), "scenario_two"),
                (EXPORT.replace("def scenario_two():", "async def scenario_two():"), "scenario_two"),
                (EXPORT.replace("def scenario_two():", "@staticmethod\ndef scenario_two():"), "scenario_two"),
                (EXPORT.replace("    return extra.export(2)", "    yield extra.export(2)"), "scenario_two")):
            given, found = self.usable(content)
            self.assertEqual(found.get("cut"), [{"function": function, "reason": "invalid_scenario_function"}], content)
            # The function is gone with its decorator, the others are as they were, and what is left passes the gates.
            self.assertEqual(found["content"], EXPORT[:EXPORT.index("def scenario_two")] + EXPORT[EXPORT.index("def scenario_printed"):])
            self.assertEqual(self.reasons(found["content"]), [])
            self.assertEqual(given["content"], content)  # the test that was given is not changed
        # A function in the middle and one at the end.
        three = EXPORT + "\n\ndef scenario_last(value):\n    return extra.export(value)\n"
        _, found = self.usable(three.replace("def scenario_printed():", "def scenario_printed(*values):"))
        self.assertEqual(found["cut"], [{"function": "scenario_printed", "reason": "invalid_scenario_function"},
                                        {"function": "scenario_last", "reason": "invalid_scenario_function"}])
        self.assertEqual([name for name, _ in leaf_test_design._scenario_functions(found["content"])], ["scenario_two"])
        # A file with nothing to take out comes back as it was given.
        given, found = self.usable(EXPORT)
        self.assertIs(found, given)
        # The lines are Python's lines. A form feed or a line separator in a text ends none for Python (it
        # does for str.splitlines): with one above the function, the lines of the next function went instead.
        for mark in ("\x0c", "\u2028", "\x85", "\x1c"):
            marked = 'SEPARATOR = "%s"\n' % mark + ODD
            _, found = self.usable(marked)
            self.assertEqual(found["content"], 'SEPARATOR = "%s"\n' % mark + EXPORT[:EXPORT.index("def scenario_two")]
                             + EXPORT[EXPORT.index("def scenario_printed"):], repr(mark))
        for ending in ("\r\n", "\r"):
            _, found = self.usable(ODD.replace("\n", ending))
            self.assertEqual(found["content"], (EXPORT[:EXPORT.index("def scenario_two")]
                                                + EXPORT[EXPORT.index("def scenario_printed"):]).replace("\n", ending), repr(ending))

    def test_a_scenario_file_stays_whole_where_a_function_cannot_be_taken_out_alone(self):
        wrong = EXPORT.replace("def scenario_two():", "def scenario_two(value=2):")  # scenario_two would go
        for content in (
                "import extra\n\n\ndef scenario_two(value):\n    return extra.export(2)\n",  # no function would be left
                # Another function calls the one that would go: without it that function would show a NameError.
                wrong + "\n\ndef scenario_both():\n    return scenario_two()\n",
                wrong + "\nKEPT = [scenario_two]\n",
                # The file reaches it another way: as a text, or as an attribute.
                wrong + '\n\ndef scenario_text():\n    return globals()["scenario_two"]()\n',
                "import sys\n" + wrong + "\n\ndef scenario_module():\n    return sys.modules[__name__].scenario_two()\n",
                # It sets a name of the module that another function reads: without it that function shows a NameError.
                EXPORT + "\n\ndef scenario_prepare(value):\n    global STATE\n    STATE = extra.export(7)\n"
                         "\n\ndef scenario_use():\n    return STATE\n",
                # Two functions of one name: the runner calls the last one only.
                wrong + "\n\ndef scenario_two():\n    return extra.export(4)\n",
                "def scenario_two(:\n"):
            given, found = self.usable(content)
            self.assertIs(found, given, content)
        # Such a file is refused as it always was, with the names.
        found = self.reasons(wrong + "\nKEPT = [scenario_two]\n")
        self.assertEqual(found[found.index("invalid_scenario_function") + 1], "scenario_two has parameters other than tmp_path")
        # What a later session of the leaf reads of the functions that went: a code and a sentence that names them.
        note = leaf_test_design._cut_note([{"function": "scenario_%d" % number, "reason": "invalid_scenario_function"}
                                           for number in range(25)])
        self.assertEqual(note[0], "scenario_functions_cut")
        self.assertIn("without 25 of its scenario functions", note[1])
        self.assertIn("scenario_19 (invalid_scenario_function), ...", note[1])
        self.assertNotIn("scenario_20", note[1])


class ScenarioDesignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root, self.state, self.log = base / "repo", base / "state", base / "runner.log"
        self.root.mkdir()
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check_core.py").write_text(CASES)
        (base / "runner.py").write_text(RUNNER)
        python = [sys.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Design scenarios",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
            ],
            "checks": [
                {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                 "test_nodes": ["tests/check_core.py"],
                 "argv": [sys.executable, "-B", "tests/check_core.py", "{junit_path}"]},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [*python, "from core import run; print(run(3))"]},
                {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "import extra"]},
            ],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(self.root, manifest)["manifest"]
        # The command of one test file starts an interpreter; no pytest runs here, since no test is designed.
        self.template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                         "env": {"PYTHONPATH": "."}}

    def runner(self, mode):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})

    def design(self, mode, reviewer=None, policy=POLICY, template=None, **more):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        with patch.dict(os.environ):
            # The checks' hash seed is nanolize's default: one the environment exports is inherited and kept,
            # also by a trial's repeated runs, and what a test of this class expects of them would not hold.
            os.environ.pop("PYTHONHASHSEED", None)
            return leaf_test_design.design_tests(
                self.tree, base, plan_capabilities(self.tree, self.manifest, excluded=[]), ["extra"], validate_policy(policy),
                leaf_test_design._template(template or self.template), directory, identity, self.runner(mode),
                reviewer and self.runner(reviewer), 1, time.time() + 3000, **more)

    def logged(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def given(self, tests, scenarios=None):
        """design() of the test files and scenario files given by name, run by pytest under nanolize's
        default seed: (the accepted names, {a refused file's name: its reasons})."""
        with patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            (self.root.parent / "given.json").write_text(json.dumps({"tests": tests, "scenarios": scenarios or {}}))
            template = {"argv": [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "{test_file}",
                                 "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}}
            accepted, rejected, failures, _ = self.design("given", template=template)
        self.assertEqual(failures, [])
        return (sorted(test["path"].rpartition("/")[2] for test in accepted),
                {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected})

    def ordered(self):
        """given() of a test and a scenario whose result follows the order of a set, and of a test that
        sorts the same values."""
        values = "{extra.export(number) for number in range(40)}"
        with patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            order = subprocess.run(  # what the original shows under the seed a first run has
                [sys.executable, "-c", "print(list({str(number * 2) for number in range(40)}))"], check=True,
                capture_output=True, text=True,
                env={**os.environ, "PYTHONHASHSEED": verification.HASH_SEED}).stdout.strip()
        test = "import extra\n\n\ndef test_%s():\n    assert %s(" + values + ") == %s(" + order + ")\n"
        return self.given({"test_ordered.py": test % ("as_iterated", "list", "list"),
                           "test_sorted.py": test % ("sorted", "sorted", "sorted")},
                          {"scenario_ordered.py": (
                              "import extra\n\n\ndef scenario_sorted():\n    return sorted(" + values + ")\n\n\n"
                              "def scenario_as_iterated():\n    return list(" + values + ")\n")})

    def test_a_file_whose_result_follows_the_order_of_a_set_is_refused_where_its_designer_can_change_it(self):
        # A trial repeated a file under the one seed of its first run, so a result that follows the order in
        # which a set of strings is iterated showed the same in every run and was accepted: a candidate was
        # then held to an order the project never defined. (An order that follows addresses, as one job's
        # scenario of two bars in a set did, no seed shows: VARIED_NOTE says so to the designer.)
        accepted, reasons = self.ordered()
        self.assertEqual(accepted, ["test_sorted.py"])
        self.assertEqual(sorted(reasons), ["scenario_ordered.py", "test_ordered.py"])
        # The test: refused as a file that does not repeat, with what the repeated runs changed.
        self.assertIn("not_repeated_identically", reasons["test_ordered.py"])
        self.assertIn(leaf_test_design.VARIED_NOTE, reasons["test_ordered.py"])
        # The scenario: also which of its functions showed something else.
        self.assertEqual(reasons["scenario_ordered.py"][0], "not_repeated_identically")
        self.assertIn("in a second run on the original: scenario_as_iterated.", reasons["scenario_ordered.py"][1])
        self.assertEqual(reasons["scenario_ordered.py"][2], leaf_test_design.VARIED_NOTE)
        for word in ("PYTHONHASHSEED", "a set", "identity", "memory addresses", "sorted", "whatever the seed"):
            self.assertIn(word, leaf_test_design.VARIED_NOTE)

    def test_under_the_first_runs_seed_alone_such_a_file_repeats_itself(self):
        # What a trial did before: the three files of the test above show the same in every run and are accepted.
        with patch.object(verification, "REPEAT_SEEDS", (verification.HASH_SEED,)):
            accepted, reasons = self.ordered()
        self.assertEqual((accepted, reasons), (["scenario_ordered.py", "test_ordered.py", "test_sorted.py"], {}))

    def test_only_a_trial_asks_for_other_seeds_and_it_asks_for_every_file_of_it(self):
        # A job's baseline of its sealed checks (and the assessment of a manifest's own checks) repeats under
        # the one seed its comparisons use; the trial of designed files repeats under other ones.
        with patch.object(verification, "_repeat_stability", wraps=verification._repeat_stability) as repeat:
            self.design("good")
            tried = [varied(call) for call in repeat.call_args_list]
            repeat.reset_mock()
            leaf_test_design._assess(self.tree, self.manifest, validate_policy(POLICY), self.state / "assessed.json")
            assessed = [varied(call) for call in repeat.call_args_list]
        self.assertTrue(assessed and not any(assessed), assessed)
        self.assertTrue(tried and all(tried), tried)

    def test_such_a_file_is_refused_whatever_the_number_of_check_workers(self):
        # With more than one check worker a baseline settles its test files in private copies, each repeated
        # there under the seed of its first run. A trial's test files went the same way: its request for other
        # seeds reached its scenario files alone (compared by output, they run in the tree), and a test file
        # whose result follows the order of a set was accepted as it was before a trial varied any seed.
        job = self.root.parent / "job"
        job.mkdir()
        config = {"job_dir": str(job), "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        with check_executor.active(config), \
                patch.object(verification, "_repeat_stability", wraps=verification._repeat_stability) as repeat:
            accepted, reasons = self.ordered()
            tried = [varied(call) for call in repeat.call_args_list]
            repeat.reset_mock()
            leaf_test_design._assess(self.tree, self.manifest, validate_policy(POLICY), self.state / "assessed.json")
            assessed = [varied(call) for call in repeat.call_args_list]
        self.assertEqual(accepted, ["test_sorted.py"])
        self.assertEqual(sorted(reasons), ["scenario_ordered.py", "test_ordered.py"])
        self.assertIn("not_repeated_identically", reasons["test_ordered.py"])
        self.assertIn(leaf_test_design.VARIED_NOTE, reasons["test_ordered.py"])
        self.assertEqual(reasons["scenario_ordered.py"][2], leaf_test_design.VARIED_NOTE)
        self.assertTrue(tried and all(tried), tried)  # every repeated run of the trial, of a test file too
        # A baseline of the manifest's own checks asks for none; with workers its repeats run in the copies.
        self.assertTrue(assessed and not any(assessed), assessed)

    def test_a_scenario_is_tried_like_a_test_and_its_cases_are_the_functions_the_original_ran(self):
        accepted, rejected, failures, head = self.design("all")
        self.assertEqual(failures, [])
        test, = accepted
        self.assertEqual((test["path"], test["scenario"], test["capability"]), (FOLDER + "scenario_export.py", True, "extra"))
        self.assertEqual(test["check"]["argv"], [sys.executable, "-B", FOLDER + "scenario_export.py"])
        self.assertEqual((test["check"]["compare"], test["check"]["scenario"], test["check"]["role"],
                          test["check"]["inputs"], test["check"]["env"]),
                         ("output", True, "contract", [FOLDER + "scenario_export.py"], {"PYTHONPATH": "."}))
        self.assertTrue(test["check"]["name"].startswith("scenario-extra-"))
        # One case for each function, known by the function's name. Nothing is made from what a case showed:
        # the recording stays in the baseline's result. (Before: a fact for each case, the designer's sentence
        # and what the original showed, which went into the author's knowledge.)
        self.assertEqual((test["cases"], test["names"]), (["scenario_two", "scenario_printed"],) * 2)
        self.assertFalse({"facts", "no_facts"} & set(test))
        # The other two files ran and are refused for what the trial showed, with what a designer needs.
        reasons = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(reasons["scenario_constant.py"], ["no_behavioral_knockout_failure"])
        self.assertEqual(reasons["scenario_random.py"][0], "not_repeated_identically")
        self.assertIn("in a second run on the original: scenario_lucky.", reasons["scenario_random.py"][1])
        self.assertNotIn("scenario_steady", reasons["scenario_random.py"][1])
        # The repeated runs took other hash seeds, and the designer is told so beside whatever differed.
        self.assertEqual(reasons["scenario_random.py"][2], leaf_test_design.VARIED_NOTE)
        # The file is committed where the designed tests are, and the designer was offered scenarios.
        self.assertEqual((self.tree / FOLDER / "scenario_export.py").read_text(), EXPORT)
        asked, = self.logged()
        self.assertEqual((asked["offered"], asked["payload"]["wanted"]), (True, "tests_and_scenarios"))
        # The check enters the plan as it is, with nothing written about its cases: the knowledge is what it was.
        updated = leaf_test_design._with_tests(self.manifest, accepted, self.tree)
        plan = plan_capabilities(self.tree, updated, excluded=[])
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == test["check"]["name"])
        self.assertEqual((check["scenario"], "knowledge_ids" in check), (True, False))
        self.assertEqual(updated["knowledge"]["contracts"], self.manifest["knowledge"]["contracts"])

    def test_the_cases_of_a_scenario_file_are_what_its_trial_recorded_in_the_order_of_the_file(self):
        content = "import extra\n\n\ndef scenario_b():\n    return extra.export(1)\n\n\ndef scenario_a():\n    return 2\n"
        test = {"path": FOLDER + "scenario_url.py", "content": content, "scenario": True}
        case = lambda name: {"sha256": "0" * 64, "observed": {"returned": "'file:///home/user/project'"}}  # noqa: E731
        result = {"scenario": {"cases": {"scenario_url.py::" + name: case(name) for name in ("scenario_a", "scenario_b", "scenario_z")}}}
        leaf_test_design._record_scenario(test, result)
        # A case the file's text does not define at its top (the run met it another way) is no case of the
        # file's: it is counted, the file is refused for it, and its name is kept nowhere.
        self.assertEqual(test, {"path": test["path"], "content": content, "scenario": True,
                                "cases": ["scenario_b", "scenario_a"], "strays": 1})
        leaf_test_design._record_scenario(test, None)  # a run that recorded nothing
        self.assertEqual((test["cases"], "strays" in test), ([], False))

    def test_a_case_is_a_function_the_gates_saw_and_no_other_function_the_file_binds(self):
        # The runner calls every function of the file that the module binds under a scenario_ name and names the
        # case by the function's own name. One bound by an assignment, or defined in a block, passed every gate
        # before the run unseen, and its name is any identifier its designer chose, of any length: here one that
        # says what the original shows. (A name that is no identifier makes the run's report no report,
        # scenarios._report.) A case is known by its name where an owner looks and an author is told of a failed
        # one, so such a file is refused, and the name goes nowhere.
        accepted, rejected, failures, _ = self.design("stray")
        self.assertEqual((accepted, failures, [(item["path"], item["reasons"][0]) for item in rejected]),
                         ([], [], [(FOLDER + "scenario_export.py", "scenario_case_without_function"),
                                   (FOLDER + "scenario_block.py", "scenario_case_without_function")]))
        self.assertIn("recorded 1 more than the scenario functions this file defines at its top level",
                      rejected[0]["reasons"][1])
        self.assertNotIn("expects", json.dumps(rejected))
        self.assertEqual(leaf_test_design._scenario_reasons(
            {"path": FOLDER + "scenario_export.py", "content": STRAY}, "extra", self.root, set()), [])  # no gate before the run sees it
        self.assertIn("binds a function under a scenario_ name in any other way than a def statement",
                      leaf_test_design.prompts.text("test_designer.scenarios"))

    def test_a_reviewer_sees_which_files_are_scenarios_and_may_veto_one(self):
        accepted, rejected, _, _ = self.design("good", reviewer="accept")
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "scenario_export.py"])
        review = self.logged()[-1]
        self.assertEqual(review["mode"], "accept")
        self.assertTrue(review["told_scenarios"])
        # And what the knockout of its leaf showed, as of every file a review reads.
        self.assertEqual(review["payload"]["tests"], [{"path": FOLDER + "scenario_export.py", "capability": "extra",
                                                       "label": "Extra", "scenario": True, "knockout": "failed"}])
        self.log.unlink()
        accepted, rejected, _, _ = self.design("good", reviewer="veto")
        # A veto goes back to the designer once, as for a test; its second answer is vetoed too.
        self.assertEqual(accepted, [])
        self.assertEqual({item.get("scenario") for item in rejected if item["round"] == "review"}, {True})
        self.assertEqual([item["reasons"] for item in rejected if item["round"] == "review"],
                         [["reviewer_veto", "no function of it exercises the leaf"]] * 2)
        first, second = [item["payload"]["feedback"] for item in self.logged() if item["mode"] == "good"]
        self.assertEqual((first, [item["reasons"][0] for item in second]), ([], ["reviewer_veto"]))

    def test_scenarios_are_offered_only_where_the_job_can_run_them_and_the_owner_did_not_turn_them_off(self):
        # A command that names no interpreter: no word of scenarios, and one that comes anyway is refused.
        other = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"], "env": {"PYTHONPATH": "."}}
        for more in ({"template": other}, {"policy": {**POLICY, "scenarios": False}}):
            self.log.unlink(missing_ok=True)
            accepted, rejected, _, _ = self.design("good", **more)
            self.assertEqual(accepted, [])
            self.assertEqual([item["reasons"] for item in rejected], [["scenarios_not_offered"]])
            asked, = self.logged()
            self.assertEqual((asked["offered"], "wanted" in asked["payload"]), (False, False))
        # A leaf that has its valid tests is asked for scenarios alone, and only when the owner asks for all
        # and they are offered: not at all otherwise.
        wide = {**POLICY, "scenarios": "all"}
        for more in ({"template": other, "policy": wide}, {}):
            self.log.unlink(missing_ok=True)
            self.assertEqual(self.design("good", covered=["extra"], **more)[0], [])
            self.assertFalse(self.log.exists())
        accepted, _, _, _ = self.design("good", covered=["extra"], policy=wide)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(self.logged()[-1]["payload"]["wanted"], "scenarios")
        self.assertEqual(self.design("none")[:2], ([], []))

    def test_a_scenario_file_whose_cases_are_named_after_tests_of_the_original_is_refused(self):
        # The original's tests a design knows of are the ones it already holds: those to migrate, those the
        # conversion of the original's checks decided on, and the test nodes of the plan's checks.
        plan = {"manifest": {"original_checks": [{"check": {}, "tests": [{"id": "tests/test_a.py::test_one"}]}],
                             "checks": [{"name": "c", "test_nodes": ["tests/test_b.py::TestB::test_two", "tests/test_b.py"]},
                                        {"name": "d"}]}}
        migrate = {"extra": [{"test": "tests/test_c.py::test_three[x]", "reason": "", "names": []}]}
        self.assertEqual(leaf_test_design._original_tests(plan, migrate),
                         ["tests/test_c.py::test_three[x]", "tests/test_a.py::test_one",
                          "tests/test_b.py::TestB::test_two", "tests/test_b.py"])
        self.assertEqual(leaf_test_design._original_tests({}, {}), [])
        # An author is told the name of a case that failed. The file's one function of a right name is named as
        # a test of the original is, so no function is left and the file is refused with what to do.
        with patch.object(leaf_test_design, "_original_tests", return_value=["tests/test_extra.py::TestExport::test_printed[1]"]):
            accepted, rejected, _, _ = self.design("odd")
        self.assertEqual(accepted, [])
        reasons = rejected[0]["reasons"]
        self.assertIn("invalid_scenario_function", reasons)
        self.assertEqual(reasons[reasons.index("scenario_named_after_test") + 1],
                         "scenario_printed: each carries the name of a test of the original: name a case for the "
                         "behavior it shows, not after a test")

    def test_a_scenario_file_goes_on_without_the_function_whose_name_no_case_may_have(self):
        accepted, rejected, failures, _ = self.design("odd")
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([FOLDER + "scenario_export.py"], [], []))
        kept = accepted[0]
        self.assertEqual(kept["cut"], [{"function": LONG, "reason": "invalid_scenario_function"}])
        # The file that is tried, recorded and committed is the one without the function.
        self.assertEqual((kept["cases"], kept["names"]), (["scenario_printed"], ["scenario_printed"]))
        self.assertNotIn("scenario_two", kept["content"])
        self.assertEqual((self.tree / kept["path"]).read_text(), kept["content"])
        # A later session of the leaf is told which functions went, as it is told of a refusal: here the
        # review vetoes the file, so the leaf has no test and is asked again.
        self.log.unlink()
        self.design("odd", "veto")
        asked = [entry["payload"]["feedback"] for entry in self.logged() if entry["mode"] == "odd"]
        self.assertEqual(asked[0], [])
        self.assertEqual([(item["path"], item["reasons"][0]) for item in asked[1]],
                         [(FOLDER + "scenario_export.py", "scenario_functions_cut"), (FOLDER + "scenario_export.py", "reviewer_veto")])
        self.assertIn(LONG + " (invalid_scenario_function)", asked[1][0]["reasons"][1])
        # The second review's veto reaches nobody: the file is listed with the functions its designer wrote,
        # the one that was taken out included. The first veto was given back, the note of the cut is no refusal.
        self.log.unlink()
        unrevised = []
        self.design("odd", "veto", unrevised=unrevised)
        self.assertEqual(unrevised, [{"round": "review", "capability": "extra", "path": FOLDER + "scenario_export.py",
                                      "scenario": True, "cases": 2}])

    def test_a_vetoed_scenario_file_of_a_leaf_that_keeps_another_is_corrected_and_recorded_again(self):
        # The reviewer vetoes the file that shows something of the machine; the leaf keeps its other file.
        accepted, rejected, failures, _ = self.design("vague", "exact")
        self.assertEqual(([test["path"] for test in accepted], failures, [(item["round"], item["path"]) for item in rejected]),
                         ([FOLDER + "scenario_export.py", FOLDER + "scenario_more.py"], [], [("review", FOLDER + "scenario_more.py")]))
        first, second = (entry["payload"] for entry in self.logged() if entry["mode"] == "vague")
        self.assertEqual((second["wanted"], second["revise"], [item["reasons"] for item in second["feedback"]]),
                         ("revision", [FOLDER + "scenario_more.py"], [["reviewer_veto", "scenario_five shows something of the machine"]]))
        # The corrected file was tried again, and its case recorded again.
        self.assertEqual((accepted[1]["content"], accepted[1]["cases"]), (STEADY, ["scenario_five"]))
        self.assertEqual([[test["path"] for test in entry["payload"]["tests"]] for entry in self.logged() if entry["mode"] == "exact"],
                         [[FOLDER + "scenario_export.py", FOLDER + "scenario_more.py"], [FOLDER + "scenario_more.py"]])

    def test_a_scenario_file_is_read_from_the_workspace_and_counts_among_the_files_of_an_answer(self):
        accepted, rejected, failures, _ = self.design("written")
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([FOLDER + "scenario_export.py"], [], []))
        self.assertEqual(accepted[0]["content"], EXPORT)
        # At most eight files in one answer, tests and scenario files together: the ninth is not read.
        self.log.unlink()
        accepted, rejected, _, _ = self.design("many")
        self.assertEqual(accepted, [])
        reasons = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(reasons["scenario_export.py"][0], "too_many_files")
        self.assertEqual({reasons["scenario_%d.py" % number][0] for number in range(7)}, {"invalid_scenario_function"})
        self.assertIn("forbidden_import", reasons["test_x.py"])
        self.assertEqual({item["path"].rpartition("/")[2]: item.get("scenario") for item in rejected},
                         {"test_x.py": None, "scenario_export.py": True, **{"scenario_%d.py" % number: True for number in range(7)}})

    def test_the_policy_names_how_far_scenarios_go(self):
        self.assertNotIn("scenarios", validate_policy({}))
        for value in ("designed", "all", False):
            self.assertEqual(validate_policy({"scenarios": value})["scenarios"], value)
        self.assertNotIn("scenarios", validate_policy({"scenarios": None}))
        for value in (True, "every", 1, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_policy({"scenarios": value})
        # The estimate of a job that asks for all counts a designer for every selected leaf, at least.
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        sized = {"checks": 3, "leaves": 2, "budget_seconds": 3600.0}
        for policy, least in (({}, 0), ({"scenarios": "designed"}, 0), ({"scenarios": "all"}, 2), ({"scenarios": "all", "design": False}, 0)):
            estimate = leaf_test_design.freeze_estimate(self.root, plan, validate_policy(policy), sized)
            self.assertEqual(estimate["model_calls"]["leaf_test_design"][0], least, policy)


# One runner for a job's designers and reviewers: the payload says which it is.
JOB_RUNNER = """import json, sys
result, log = sys.argv[1:3]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
if "leaf" in payload:
    answer = {"tests": [], "scenarios": [{"path": payload["directory"] + "scenario_read.py", "content": %(read)r,
                                          "features": [], "knowledge_ids": []}] if payload["leaf"]["id"] == "core" else []}
    if %(more)r and payload["leaf"]["id"] == "core":  # two files that are refused before they run
        answer["tests"] = [{"path": payload["directory"] + "test_x.py", "features": [], "knowledge_ids": [],
                            "content": "import subprocess\\n\\n\\ndef test_x():\\n    assert True\\n"}]
        answer["scenarios"].append({"path": payload["directory"] + "scenario_bare.py", "features": [], "knowledge_ids": [],
                                    "content": "def scenario_x(value):\\n    return 1\\n"})
    if payload.get("wanted") == "rework":  # asked to correct the refused files, it gives them up
        answer = {"tests": [], "scenarios": []}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""
READ = '''import core


def scenario_stored_zero():
    """Reading a key whose stored value is 0, with 9 as the default."""
    return core.read({"x": 0}, "x", 9)


def scenario_absent():
    """Reading a key that is not stored, with 9 as the default."""
    return core.read({}, "x", 9)
'''


class RepeatNoteTests(unittest.TestCase):
    """What a designer is told of a file that did not repeat (leaf_test_design._unstable_note)."""

    def test_a_file_that_did_not_repeat_under_other_seeds_is_told_what_they_change(self):
        note = leaf_test_design._unstable_note
        varied = {"stability": {"runs": 3, "hash_seeds": ["1", "2"], "unstable_cases": ["s.py::scenario_a"]}}
        self.assertEqual(note("not_repeated_identically", {"path": "t.py"}, varied), (leaf_test_design.VARIED_NOTE,))
        scenario = note("not_repeated_identically", {"path": "s.py", "scenario": True}, varied)
        self.assertEqual((len(scenario), scenario[1]), (2, leaf_test_design.VARIED_NOTE))
        self.assertIn("scenario_a", scenario[0])
        # A file that stands for original tests is not told to sort what an original test compares: the test
        # is listed as unverifiable instead (the designer's instructions forbid loosening an assertion).
        migrated = note("not_repeated_identically", {"path": "t.py", "migrates": ["tests/a.py::test_b"]}, varied)
        self.assertEqual(migrated, (leaf_test_design.VARIED_MIGRATION_NOTE,))
        self.assertIn("unverifiable", leaf_test_design.VARIED_MIGRATION_NOTE)
        self.assertNotIn("sorted", leaf_test_design.VARIED_MIGRATION_NOTE)
        # Where no other seed was taken (the check or its environment fixes one) nothing is said of seeds,
        # and the sentence follows its own code alone.
        self.assertEqual(note("not_repeated_identically", {"path": "t.py"}, {"stability": {"runs": 3}}), ())
        self.assertEqual(note("not_repeated_identically", {"path": "t.py"}, None), ())
        self.assertEqual(note("not_light", {"path": "t.py"}, varied), ())


class JobScenarioTests(unittest.TestCase):
    """A job whose owner asks for scenario files for the leaves that have their valid tests."""

    import test_execution as execution_fixture
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def submit(self, more=False, **policy):
        (self.base / "leaf.py").write_text(JOB_RUNNER % {"read": READ, "more": more})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        leaf = [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}", str(self.base / "leaf.log")]
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": leaf,
                                                       "test_template": template, **policy})
        return self.wait(controller, controller.submit(self.selection(controller), "scenarios"), timeout=240)

    def test_a_leaf_with_valid_tests_gets_scenarios_when_the_owner_asks_for_all(self):
        result = self.submit(scenarios="all")
        path = "tests/nanolize_contracts/core/scenario_read.py"
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        self.assertEqual([(item["path"], item["capability"], item["scenario"], item["cases"]) for item in record["accepted"]],
                         [(path, "core", True, 2)])
        self.assertEqual((record["rejected"], record["runner_failures"]), ([], []))
        asked = [json.loads(line) for line in (self.base / "leaf.log").read_text().splitlines()]
        self.assertEqual([item["wanted"] for item in asked if "leaf" in item], ["scenarios"])  # core has its valid test
        # The scenario is a check of the plan, and nothing is written about its cases for anybody: no record of
        # the knowledge speaks of what the original showed. (Before: one fact for each case.)
        plan = json.loads(self.private(result, "plan.json").read_text())
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == record["accepted"][0]["check"])
        self.assertEqual((check["scenario"], check["compare"], check["role"], check["capabilities"], check["argv"][-1]),
                         (True, "output", "contract", ["core"], path))
        self.assertNotIn("knowledge_ids", check)
        self.assertFalse([item for item in plan["manifest"]["knowledge"]["contracts"] if "On the original this" in item["statement"]])
        # The candidate was compared with the recording case by case, and showed the same.
        self.assertIn(result["status"], ("succeeded", "completed_with_gaps"), result)
        report = json.loads(self.private(result, "attempts/1/verification.json").read_text())
        compared = next(item for item in report["checks"] if item["name"] == check["name"])
        self.assertEqual((compared["status"], compared["current"]["cases"]["passed"], compared["current"]["case_status"]),
                         ("passed", 2, {path + "::scenario_stored_zero": "passed", path + "::scenario_absent": "passed"}))
        self.assertIn("observed", compared["baseline"]["scenario"]["cases"][path + "::scenario_absent"])
        self.assertNotIn("observed", compared["current"]["scenario"]["cases"][path + "::scenario_absent"])
        events = " ".join(event["message"] for event in result["events"])
        self.assertIn("Designing scenario files for 1 selected leaves that have their valid tests.", events)
        self.assertIn("Accepted 0 designed tests for 0 leaves; 0 proposals rejected. Accepted 1 scenario files with 2 cases "
                      "for 1 leaves; 0 scenario files rejected. What each case shows on the original is what a candidate must "
                      "show.", events)
        self.assertNotIn("scenario_read", json.dumps(result))  # no public record names a scenario's file
        self.assertEqual(self.git("show", result["branch"] + ":" + path), READ.strip())

    def test_the_event_counts_rejected_scenario_files_apart_from_rejected_tests(self):
        result = self.submit(more=True, scenarios="all")
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        folder = "tests/nanolize_contracts/core/"
        self.assertEqual([(item["path"], item.get("scenario"), item["reasons"][0]) for item in record["rejected"]],
                         [(folder + "test_x.py", None, "forbidden_import"),
                          (folder + "scenario_bare.py", True, "invalid_scenario_function")])
        self.assertEqual([item["path"] for item in record["accepted"]], [folder + "scenario_read.py"])
        # One sentence for the tests and one for the scenario files, each with its own rejections: a design
        # whose scenario files were refused does not read as one whose tests were.
        events = " ".join(event["message"] for event in result["events"])
        self.assertIn("Accepted 0 designed tests for 0 leaves; 1 proposals rejected. Accepted 1 scenario files with 2 cases "
                      "for 1 leaves; 1 scenario files rejected. What each case shows on the original is what a candidate must "
                      "show.", events)
        # The leaf has its scenario file, and the next round gives its designer the two refused files back to
        # correct and asks for nothing new: a designer read why they were refused (and gave them up here), so
        # the record lists no file that nobody was asked to correct. (Before: no round followed for a leaf
        # that had a file accepted, the two were listed as unrevised, and the event said that nothing checks
        # what they checked.)
        asked = [json.loads(line) for line in (self.base / "leaf.log").read_text().splitlines()]
        self.assertEqual([(item["wanted"], item.get("earlier_files"), [entry["path"] for entry in item["feedback"]])
                          for item in asked if "leaf" in item],
                         [("scenarios", None, []),
                          ("rework", [folder + "scenario_bare.py", folder + "test_x.py"],
                           [folder + "test_x.py", folder + "scenario_bare.py"])])
        self.assertNotIn("unrevised", record)
        self.assertNotIn("were not given back to a designer", events)

    def test_without_the_setting_a_leaf_that_has_its_tests_gets_no_designer(self):
        result = self.submit()
        self.assertFalse(self.private(result, "designed-tests.json").exists())
        self.assertFalse((self.base / "leaf.log").exists())
        self.assertIn(result["status"], ("succeeded", "completed_with_gaps"), result)


if __name__ == "__main__":
    unittest.main()
