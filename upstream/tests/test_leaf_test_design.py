# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Designing structured leaf tests, with scripted runners."""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_execution as execution_fixture
from test_leaf_test_validity import CASES, POLICY
from nanolize import capability_verification as scoped
from nanolize import design_static, effort_runner, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_design import _check, _sentence_reasons, _static_reasons, _test_terms, design_leaf_tests
from nanolize.leaf_test_validity import _Knockout, exclusive_sources, kept_sources, validate_policy

# Runs every test_* function of one file and writes a JUnit report, like a tiny pytest.
RUN_ONE = """import importlib.util, sys
path, report = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("designed", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = {}
for name in sorted(dir(module)):
    if name.startswith("test"):
        try:
            getattr(module, name)()
            cases[name] = ""
        except Exception:
            cases[name] = "<failure/>"
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (path, n, v)
                                         for n, v in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""
# The same runner, reporting of each failed test what pytest reports: the exception's type, its line and its traceback.
RUN_TOLD = RUN_ONE.replace("import importlib.util, sys", "import importlib.util, sys, traceback\nfrom xml.sax.saxutils import "
                           "escape, quoteattr").replace(
    """        except Exception:
            cases[name] = "<failure/>"
""", """        except Exception as error:
            cases[name] = "<failure type=%s message=%s>%s</failure>" % (
                quoteattr(type(error).__name__), quoteattr(type(error).__name__ + ": " + str(error)),
                escape(traceback.format_exc()))
""")
GOOD = "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n"
# A pytest stand-in for jobs: runs every test function of the file it is given and reports them.
FAKE_PYTEST = """import importlib.util, sys
path = next(arg for arg in sys.argv[1:] if not arg.startswith("-"))
report = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--junitxml=")), None)
spec = importlib.util.spec_from_file_location("designed", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = {}
for name in sorted(dir(module)):
    if name.startswith("test"):
        try:
            getattr(module, name)()
            cases[name] = ""
        except Exception:
            cases[name] = "<failure/>"
if report:
    with open(report, "w") as stream:
        stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>'
                                             % (path[:-3].replace("/", "."), n, v) for n, v in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""
JOB_TEST = "import extra\n\n\ndef test_export():\n    assert extra.export(5) == '5'\n"
# A valid test that needs a helper from a sibling test which is itself rejected (it survives the knockout).
COUPLED = {"test_api.py": "import extra\nfrom tests.nanolize_contracts.extra.test_values import expected\n\n\n"
                          "def test_api():\n    assert extra.export(2) == expected()\n",
           "test_values.py": "import extra\n\n\ndef expected():\n    return '4'\n\n\ndef test_values():\n    assert extra\n"}
# A test that calls the leaf while its own file is loaded: knocked out, the leaf breaks loading it.
TOP = "import extra\n\nVALUE = extra.export(2)\n\n\ndef test_top():\n    assert VALUE == '4'\n"
# A leaf whose only file is a table: it defines no function, so a knockout has nothing to replace in it.
CODES = "TABLE = {'ok': 200, 'early_hints': 103}\n"
TABLE = "import codes\n\n\ndef test_table():\n    assert codes.TABLE == {'ok': 200, 'early_hints': 103}\n"
# A leaf whose code a preparation recipe builds (the module kernel_built.py, from the directory kernel): a file that
# calls what was built, and one that only imports the leaf's build script.
BUILT = {"test_triple.py": "import kernel_built\n\n\ndef test_triple():\n    assert kernel_built.triple(2) == 6\n",
         "test_weak.py": "import kernel.build\n\n\ndef test_weak():\n    assert kernel.build.build\n"}
# One file with a test that passes on the original and one that reaches a function with an import of its own.
PARTIAL = ("import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n\n\n"
           "def test_fast():\n    assert extra.export_fast(2) == '4'\n")
# One scripted runner for every role: it logs each payload, then answers by mode.
RUNNER = """import json, sys
mode, result, log = sys.argv[1:4]
mode, mode_all = mode.split("+")[0], 1 if mode.endswith("+alone") else 0
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "corrects": any("writes no new test and no new scenario file" in line for line in lines),
                             "starts": any("Start from these files" in line for line in lines),
                             "told": next((line for line in lines if "imports any of" in line), "")}) + "\\n")
directory = payload.get("directory", "")
def wrote(*names):
    # The session writes its files in its workspace (the working directory), as a designer does.
    import os
    os.makedirs(directory, exist_ok=True)
    for name in names:
        with open(directory + name, "w") as stream:
            stream.write(%(good)r if name != "test_zero.py" else %(good)r.replace("2) == '4'", "0) == '0'"))
    return [directory + name for name in names]
def listed(paths):
    # An answer that names its files and leaves their content out.
    import os
    return {"tests": [{"path": path, "features": [], "knowledge_ids": []} for path in paths]}
def ends(seconds=0):
    # The session ends without an answer: at once (its adapter stopped it), or when the harness stops it.
    import time
    time.sleep(seconds)
    sys.exit(3)
tests = [
    {"path": directory + "test_export.py", "content": %(good)r},
    {"path": directory + "test_zero.py", "content": %(good)r.replace("2) == '4'", "0) == '0'")},
    {"path": directory + "test_weak.py", "content": "import extra\\n\\n\\ndef test_weak():\\n    assert extra\\n"},
    {"path": directory + "test_private.py", "content": "import extra\\n\\n\\ndef test_p():\\n    assert extra._x\\n"},
]
answer = {
    "design": lambda: {"tests": [{**test, "features": [], "knowledge_ids": []}
                                 # Round 1 proposes only failing tests; round 2 answers its feedback.
                                 for test in (tests[2:] if not payload["feedback"] else tests[:2])
                                 if payload["leaf"]["id"] == "extra"]},
    "good": lambda: {"tests": [{**test, "features": [], "knowledge_ids": []}
                               for test in tests[:2] if payload["leaf"]["id"] == "extra"]},
    # The first round calls the leaf at the top of its file (beside a good file, or alone); the second answers.
    "top": lambda: {"tests": [{"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
                              for name, content in ((("test_fixed.py", %(good)r),) if payload["feedback"] else
                                                    (("test_export.py", %(good)r), ("test_top.py", %(top)r))[mode_all:])]},
    # A good test that also imports a module of the project named like a library.
    "own": lambda: {"tests": [{"path": directory + "test_export.py", "content": "import requests\\n" + %(good)r,
                               "features": [], "knowledge_ids": []}
                              for _ in [0] if payload["leaf"]["id"] == "extra"]},
    # A good test labelled with a feature and a knowledge record the leaf does not have.
    "labels": lambda: {"tests": [{"path": directory + "test_export.py", "content": %(good)r, "features": ["invented"],
                                  "knowledge_ids": ["c-none"]}
                                 for _ in [0] if payload["leaf"]["id"] == "extra"]},
    "coupled": lambda: {"tests": [{"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
                                  for name, content in sorted(%(coupled)r.items()) if payload["leaf"]["id"] == "extra"]},
    # A valid test the reviewer vetoes; asked again with that veto, another one. "zero": always the vetoed one.
    "veto": lambda: {"tests": [{**test, "features": [], "knowledge_ids": []}
                               for test in (tests[:1] if any("reviewer_veto" in item["reasons"]
                                                             for item in payload["feedback"]) else tests[1:2])
                               if payload["leaf"]["id"] == "extra"]},
    "zero": lambda: {"tests": [{**test, "features": [], "knowledge_ids": []}
                               for test in tests[1:2] if payload["leaf"]["id"] == "extra"]},
    # The leaf's two valid files. Asked for a revision, each file to correct as it lies in the workspace:
    # it adds the assertion the reviewer missed and lists the file without content.
    "revise": lambda: ({"tests": [{"path": path, "features": [], "knowledge_ids": []} for path in payload["revise"]
                                  if open(path, "a").write("    assert extra.export(1) == '2'\\n")]}
                       if payload.get("wanted") == "revision" else
                       {"tests": [{**test, "features": [], "knowledge_ids": []}
                                  for test in tests[:2] if payload["leaf"]["id"] == "extra"]}),
    # A good file and one that reads a private name. Asked to rework that one (the leaf has its valid test), a
    # valid test written into the file as it lies in the workspace; "+alone": the file is given up.
    "mends": lambda: (listed([path for path in payload["earlier_files"] if not mode_all
                              and open(path, "w").write(%(good)r.replace("2) == '4'", "0) == '0'"))])
                      if payload.get("wanted") == "rework" else
                      {"tests": [{**test, "features": [], "knowledge_ids": []} for test in (tests[0], tests[3])]}),
    # The good file, marked as needing a GPU.
    "marked": lambda: {"tests": [{**tests[0], "features": [], "knowledge_ids": [], "gpus": 1}]},
    "marked_two": lambda: {"tests": [{**tests[0], "features": [], "knowledge_ids": [], "gpus": 2}]},
    # One file for the leaf asked: a test of its table for codes (a module without a function), else the good one.
    "table": lambda: {"tests": [{"path": directory + "test_one.py", "content": content, "features": [],
                                 "knowledge_ids": []}
                                for content in [%(table)r if payload["leaf"]["id"] == "codes" else %(good)r]]},
    # The file of which one test passes on the original and one fails for a module that is not there.
    "partial": lambda: {"tests": [{"path": directory + "test_export.py", "content": %(partial)r, "features": [],
                                   "knowledge_ids": []}]},
    # Two files for the leaf asked, whose code a preparation builds.
    "built": lambda: {"tests": [{"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
                                for name, content in sorted(%(built)r.items())]},
    # No file until the feedback says that the last answer listed none, then the good ones.
    "late": lambda: {"tests": [{**test, "features": [], "knowledge_ids": []}
                               for test in tests[:2] if any("no_file" in item["reasons"] for item in payload["feedback"])]},
    # Two files written in the workspace and listed without content, and one listed that was never written.
    "paths": lambda: listed(wrote("test_export.py", "test_zero.py") + [directory + "test_missing.py"]),
    # A session that writes two files and ends without its answer; the one that gets them as drafts answers.
    "stops": lambda: listed(payload["drafts"]) if payload["drafts"] else wrote("test_export.py", "test_zero.py") and ends(),
    # The same, stopped by the harness at its limit.
    "sleeps": lambda: listed(payload["drafts"]) if payload["drafts"] else wrote("test_export.py") and ends(60),
    # Every session writes a file and ends without an answer, the finishing one too.
    "never": lambda: wrote("test_export.py") and ends(),
    # A session that ends without an answer and without a file.
    "nothing": lambda: ends(),
    "review": lambda: {"verdicts": [{"path": test["path"], "accept": "zero" not in test["path"], "reason": "checked"}
                                    for test in payload["tests"]]},
    # A reviewer that ends without an answer when it is given more than one file, and accepts a single one.
    "single": lambda: ({"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"}
                                     for test in payload["tests"]]} if len(payload["tests"]) == 1 else ends()),
    # The same two files; asked for a revision, a session that ends without an answer and changes no file,
    # or ("+alone") one that writes a line into the file it was given before it ends.
    "gives_up": lambda: ((mode_all and open(payload["revise"][0], "a").write("# seen\\n"), ends())
                         if payload.get("wanted") == "revision" and not payload["drafts"] else
                         listed(payload["drafts"]) if payload["drafts"] else
                         {"tests": [{**test, "features": [], "knowledge_ids": []}
                                    for test in tests[:2] if payload["leaf"]["id"] == "extra"]}),
    # First a file that passes with the leaf knocked out. Asked again, it finds that file in its workspace as it
    # was (earlier_files), writes the assertion it lacked into it and lists it without content.
    "corrects": lambda: (listed([path for path in payload["earlier_files"]
                                 if open(path).read() == tests[2]["content"] and open(path, "w").write(%(good)r)])
                         if payload.get("earlier_files") else {"tests": [{**tests[2], "features": [], "knowledge_ids": []}]}),
    # The same first file. Asked again, a session that ends without an answer and changes nothing, or ("+alone")
    # one that writes a line into the earlier file before it ends, and the session that finishes that file.
    "quits": lambda: (listed(payload["drafts"]) if payload["drafts"] else
                      (mode_all and open(payload["earlier_files"][0], "a").write("# seen\\n"), ends())
                      if payload.get("earlier_files") else {"tests": [{**tests[2], "features": [], "knowledge_ids": []}]}),
    # Every leaf's first answer lists the same path, in the directory of the leaf core, with a text of its own.
    "crosses": lambda: {"tests": [{"path": "tests/nanolize_contracts/core/test_cross.py", "features": [], "knowledge_ids": [],
                                   "content": "# by " + payload["leaf"]["id"] + "\\n" + tests[2]["content"]}]
                        if not payload["feedback"] else []},
    # Vetoes test_zero.py until it also asserts what the leaf does with one (the reviewer reads the file).
    "strict": lambda: {"verdicts": [{"path": test["path"], "reason": "test_export would pass if export returned '0' always",
                                     "accept": "zero" not in test["path"] or "export(1)" in open(test["path"]).read()}
                                    for test in payload["tests"]]},
    "twice": lambda: {"verdicts": [{"path": test["path"], "accept": accept, "reason": "checked"}
                                   for test in payload["tests"] for accept in (False, True)]},
    # A job runs both roles with one argv, so the payload decides: a designer gets a leaf,
    # a test reviewer a list of tests. A leaf kernel is one whose code a preparation builds (BUILT).
    "job": lambda: ({"tests": [{"path": directory + "test_export.py", "content": %(job_test)r, "features": [],
                                "knowledge_ids": []}]
                     if payload["leaf"]["id"] == "extra" else
                     [{"path": directory + "test_triple.py", "content": %(built)r["test_triple.py"], "features": [],
                       "knowledge_ids": []}]
                     if payload["leaf"]["id"] == "kernel" else []} if "leaf" in payload
                    else {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"}
                                       for test in payload["tests"]]}),
}[mode]()
open(result, "w").write(json.dumps(answer))
""" % {"good": GOOD, "coupled": COUPLED, "job_test": JOB_TEST, "top": TOP, "table": TABLE, "built": BUILT, "partial": PARTIAL}


class DesignedFileTests(unittest.TestCase):
    """A designed file is its tests and nothing beside them: no fact is asked for, gated or kept."""

    FILE = "tests/nanolize_contracts/extra/test_values.py"
    CONTENT = ("import extra\n\n\ndef test_double():\n    assert extra.export(2) == '4'\n\n\n"
               "class TestZero:\n    def test_zero(self):\n        assert extra.export(0) == '0'\n")

    def test_an_answer_lists_a_file_and_its_labels_and_no_fact(self):
        for schema in (leaf_test_design.DESIGN_SCHEMA, leaf_test_design.PERFORMANCE_DESIGN_SCHEMA):
            for kind in ("tests", "scenarios"):
                item = schema["properties"][kind]["items"]
                self.assertEqual(item["required"], ["path", "features", "knowledge_ids"], kind)
                self.assertNotIn("facts", item["properties"], kind)
                self.assertIs(item["additionalProperties"], False)  # an answer that still gives facts is no answer
        answer = {"tests": [{"path": self.FILE, "features": [], "knowledge_ids": [],
                             "facts": [{"statement": "Doubling.", "tests": ["test_double"]}]}]}
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            effort_runner._validate(answer, leaf_test_design.DESIGN_SCHEMA)
        effort_runner._validate({"tests": [{"path": self.FILE, "features": [], "knowledge_ids": []}]},
                                leaf_test_design.DESIGN_SCHEMA)

    def test_a_verdict_may_name_the_ground_of_a_veto_from_the_list_the_reviewer_is_given(self):
        # Before: a verdict was a path, a yes or no and a sentence, so what a veto rested on could be counted
        # only by somebody who read every sentence.
        items = leaf_test_design.REVIEW_SCHEMA["properties"]["verdicts"]["items"]
        self.assertEqual((items["required"], sorted(items["properties"])),
                         (["path", "accept", "reason"], ["accept", "ground", "path", "reason"]))
        verdict = {"path": self.FILE, "accept": False, "reason": "test_double compares a value with itself"}
        # The field is only counted, so no value of it makes an answer invalid: an invalid answer costs every
        # verdict of its review. A record of before this names none; two words, a list, a long sentence, a
        # word that is not on the list are answers, and whoever counts takes what it finds.
        for ground in ("tautological", "a word that is not on the list", "implementation_detail; identity_or_type; machine",
                       ["tautological"], {"word": "machine"}, None, "", 3, True, "x" * 5000):
            effort_runner._validate({"verdicts": [{**verdict, "ground": ground}]}, leaf_test_design.REVIEW_SCHEMA)
        effort_runner._validate({"verdicts": [verdict]}, leaf_test_design.REVIEW_SCHEMA)
        # The reviewer of the tests a designer left out accepts or rejects an exclusion: no veto, no ground.
        self.assertNotIn("ground", leaf_test_design.EXCLUSION_REVIEW_SCHEMA["properties"]["verdicts"]["items"]["properties"])
        # The instructions ask for the word after the verdicts, and give each review the words whose ground
        # its own instructions state for its files, in the list's order; "other" ends it.
        self.assertEqual((leaf_test_design.GROUNDS[-1], len(set(leaf_test_design.GROUNDS))), ("other", 13))

        def asked(**review):
            paragraphs = leaf_test_design._reviewer_prompt(**review).split("\n\n")
            self.assertEqual(paragraphs[2], "Return exactly one verdict per supplied path.")
            self.assertTrue(paragraphs[3].startswith("With a veto also give ground: the one word of this list"))
            self.assertIn("The word is counted and no designer reads it", paragraphs[3])
            return paragraphs[3].split(": ")[2].split(". ")[0].split(", "), paragraphs[3]
        # (A test of packaging and the rules on devices have words of their own: the first was the largest group
        # of recorded vetoes of one kind, and neither could be counted under the machine's word.)
        always = ["tautological", "implementation_detail", "not_public", "docstring", "identity_or_type", "machine", "device",
                  "packaging", "other"]
        self.assertEqual(asked()[0], always)
        self.assertEqual(asked(scenarios=True)[0], [*always[:-1], "not_deterministic", "other"])
        self.assertEqual(asked(migration=True, performance=True, earlier=True)[0],
                         [*always[:-1], "original_test", "performance", "earlier_reason", "other"])
        self.assertEqual(asked(kind="node")[0], [word for word in always if word != "docstring"][:-1] + ["not_deterministic", "other"])
        # A review of a compiled language's files has that language's words, whatever the ecosystem of the one
        # command is: what follows the clock is a ground for its test files too (the entry both sides read
        # states it), and such a file has no docstring. The same files were given "docstring" beside a pytest
        # design and "not_deterministic" beside a vitest one.
        for language in ("cpp", "rust", "go"):
            for kind in ("python", "node"):
                self.assertEqual(asked(language=language, kind=kind)[0],
                                 [word for word in always if word != "docstring"][:-1] + ["not_deterministic", "other"])
        self.assertIn("Nothing a case checks may follow the clock", leaf_test_design._reviewer_prompt(language="cpp"))
        every = asked(scenarios=True, migration=True, performance=True, earlier=True)[0]
        self.assertEqual(every, list(leaf_test_design.GROUNDS))
        # A word in a review's list is a ground its reviewer may give: the clock and a random number are none
        # for a test file of pytest files, which no text both sides read says (they are for scenario files, and
        # for vitest files). And the list is words alone: what a ground is stands where the designer reads it
        # too, in no second wording for the reviewer alone.
        self.assertNotIn("not_deterministic", leaf_test_design._reviewer_prompt(migration=True, graph=True, earlier=True))
        for review in ({}, {"scenarios": True, "migration": True, "performance": True, "earlier": True}, {"kind": "node"}):
            said = asked(**review)[1]
            self.assertNotIn("(", said)
            for word in ("whatever", "wrongly", "written", "structure", "clock", "random", "floating", "object", "docstring that",
                         "packaged"):
                self.assertNotIn(word, said, word)
            self.assertEqual(sorted(set(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", said))),
                             sorted(word for word in asked(**review)[0] if "_" in word))

    def test_no_gate_before_a_run_reads_anything_but_the_file(self):
        # Before: a file was refused when a test function was named by no fact (tests_without_facts), a fact named
        # something that is no test of the file (fact_names_no_test_of_the_file), named a test (fact_names_a_test)
        # or was no statement a fact may make (invalid_facts). A designed file has no facts to refuse it for.
        test = {"path": self.FILE, "content": self.CONTENT, "features": [], "knowledge_ids": []}
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(leaf_test_design._proposal_reasons(test, "extra", Path(temporary), set()), [])
        for gone in ("_bound", "_binding_reasons", "designed_facts", "MAX_FACTS", "MAX_FACT_TESTS", "_FACTS"):
            self.assertFalse(hasattr(leaf_test_design, gone), gone)

    def test_nothing_writes_or_reviews_facts(self):
        # Before: a step of the freeze had a fact writer state what the retained checks' tests pin, a fact
        # reviewer judge each statement, and the statements became knowledge for an author who could not read
        # the original. An author reads the original's source now: the writers, their schemas, their roles,
        # the stand-alone tool and command and the catalog's entries are gone.
        from nanolize import codex_boundary, operations, prompts
        for gone in ("write_facts", "write_test_facts", "with_facts", "test_facts", "fact_units", "FACTS_SCHEMA",
                     "FACT_REVIEW_SCHEMA", "_fact_reasons", "_file_facts", "_review_facts", "_fact_groups", "_file_tests",
                     "NO_VERDICT", "GROUP_TESTS", "MAX_FILE_FACTS", "_facts_rule", "_fact_writer_prompt",
                     "_fact_reviewer_prompt", "_require_knowledge"):
            self.assertFalse(hasattr(leaf_test_design, gone), gone)
        roles = {"fact_writer", "fact_reviewer"}
        self.assertFalse(roles & (set(effort_runner._ROLES) | set(codex_boundary.REPOSITORY_ROLES) | set(prompts.ROLES)))
        self.assertNotIn("write_test_facts", operations.OPERATIONS)
        self.assertFalse([key for key in prompts.entries() if key.startswith(("fact_writer.", "fact_reviewer."))
                          or key == "shared.facts_rule"])

    def test_an_accepted_file_is_known_by_its_test_functions_or_its_cases(self):
        named = leaf_test_design._named
        test = {"path": self.FILE, "content": self.CONTENT, "capability": "extra"}
        self.assertEqual(named(test), {**test, "names": ["test_double", "TestZero::test_zero"]})
        # A scenario file by the cases its trial recorded, not by what its text holds.
        scenario = {"path": self.FILE.replace("test_", "scenario_"), "content": "def scenario_a():\n    return 1\n",
                    "scenario": True, "cases": ["scenario_a", "scenario_b"]}
        self.assertEqual(named(scenario)["names"], ["scenario_a", "scenario_b"])
        self.assertEqual(named({**scenario, "cases": []})["names"], [])
        # Bounded, as everything a designer chose is: so many names, each so long.
        many = "".join("def test_%s_%d():\n    assert True\n" % ("x" * 300, index) for index in range(600))
        names = named({**test, "content": many})["names"]
        self.assertEqual((len(names), {len(name) for name in names}),
                         (leaf_test_design.MAX_NAMES, {leaf_test_design.MAX_LISTED_NAME}))
        self.assertEqual(named({**test, "content": "def broken(:\n"})["names"], [])


class NothingToKnockOutTests(unittest.TestCase):
    """Which leaves a designer is told have nothing a knockout can replace (the payload's knockout: none)."""

    FILES = {"data.py": "TABLE = {'ok': 200}\nfirst = lambda value: value\n",  # a lambda is no function a knockout replaces
             "tool.py": "import sys\nprint(len(sys.argv))\n", "notes.txt": "words\n",
             "plain.py": "def run():\n    return 1\n", "more.py": "VALUE = 1\n",
             "method.py": "class Box:\n    def fill(self):\n        return 1\n",
             "nested.py": "if True:\n    async def wait():\n        return 1\n",
             "broken.py": "def (:\n", "both.py": "def shared():\n    return 1\n", "half.py": "def half():\n    return 1\n"}
    OWNED = {"data": ["data.py"], "tool": ["tool.py", "notes.txt"], "words": ["notes.txt"], "empty": [],
             "plain": ["plain.py", "more.py"], "method": ["method.py"], "nested": ["nested.py"], "broken": ["broken.py"],
             "linked": ["link.py"], "one": ["both.py"], "two": ["both.py"], "kept": ["half.py"], "dropped": ["half.py"]}

    def test_a_leaf_without_a_python_file_of_its_own_or_without_a_function_in_them_has_nothing_to_knock_out(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            for name, text in self.FILES.items():
                (tree / name).write_text(text)
            (tree / "link.py").symlink_to(tree / "data.py")
            plan = {"selection": {"kept": ["app", *(name for name in self.OWNED if name != "dropped")]},
                    "capabilities": [{"id": "app", "parent": None, "files": []},
                                     *({"id": name, "parent": "app", "files": files} for name, files in self.OWNED.items())]}
            found = leaf_test_design._nothing_to_knock_out(tree, plan, ["app", *self.OWNED])
            # data and tool: statements only. words and empty: no Python file. one and two: the file is
            # not one leaf's alone. kept: the capability it shares its file with is not selected, so the
            # file is its own, and it defines a function. app and dropped are no selected leaves.
            self.assertEqual(found, {"data", "tool", "words", "empty", "one", "two"})
            self.assertEqual(leaf_test_design._nothing_to_knock_out(tree, plan, ["plain", "data"]), {"data"})
            # The same reading as the knockout's own: what it would rewrite, and whether a body is there.
            for leaf, files in exclusive_sources(plan).items():
                if leaf in {"broken", "linked"}:  # the knockout ends with an error there, which is no evidence
                    continue
                knockout = _Knockout()
                for name in files:
                    knockout.knock(ast.parse((tree / name).read_bytes()))
                self.assertEqual(not knockout.bodies, leaf in found, leaf)


def _results(record):
    """name -> result of every check in a saved baseline record, wherever the record keeps them."""
    found = {}
    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("name"), str) and "exit_code" in value:
                found.setdefault(value["name"], value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(record)
    return found


class LeafTestDesignTests(unittest.TestCase):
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
        (self.root / "tests/run_one.py").write_text(RUN_ONE)
        (base / "runner.py").write_text(RUNNER)
        python = [sys.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Design leaf tests",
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
        self.template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                         "env": {"PYTHONPATH": "."}}

    def runner(self, mode):
        return [sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]

    def git(self, *argv):
        return subprocess.check_output(["git", *argv], cwd=self.root, text=True).strip()

    def design(self, mode, deadline, reviewer=None, rounds=1, start_by=None, targets=("extra",), policy=POLICY,
               seconds=None, **more):
        """design_tests for leaf extra in a private copy, as a job runs it; ``reviewer`` is a runner config,
        ``seconds`` a designer's limit when it is not the runner's default."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config
        self.design_directory = directory
        return leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, self.manifest, excluded=[]), list(targets), validate_policy(policy),
            leaf_test_design._template(self.template), directory, identity,
            runner({"runner_argv": self.runner(mode), **({"run_timeout": seconds} if seconds else {})}),
            reviewer and runner(reviewer), rounds, deadline, start_by, **more)

    def payloads(self):
        return [json.loads(line)["payload"] for line in self.log.read_text().splitlines()]

    def test_a_listed_file_is_read_from_the_designers_workspace_when_the_answer_leaves_its_content_out(self):
        # Before: an answer had to say every file's whole text again, which took minutes of a session
        # that had already written and run the files in its workspace.
        accepted, rejected, failures, _ = self.design("paths", time.time() + 3000)
        folder = "tests/nanolize_contracts/extra/"
        self.assertEqual([test["path"] for test in accepted], [folder + "test_export.py", folder + "test_zero.py"])
        self.assertEqual(accepted[0]["content"], GOOD)  # what the session left in its workspace
        self.assertEqual(failures, [])
        self.assertEqual([(item["path"], item["reasons"][0]) for item in rejected], [(folder + "test_missing.py", "no_content")])
        self.assertIn("write the file at its path in the workspace", rejected[0]["reasons"][1])
        # The session is told its limit: the runner's, or what is left of the time rounds start in when that is less.
        self.assertEqual((self.payloads()[0]["drafts"], self.payloads()[0]["session_seconds"]), ([], 900))
        # Only a regular file of the leaf's own directory is read, as itself: never through a link.
        workspace = self.design_directory / "round-1/extra/workspace"
        (workspace / folder / "test_link.py").symlink_to(workspace / "core.py")
        (workspace / folder / "test_big.py").write_text("#" * (leaf_test_design.MAX_CONTENT_BYTES + 1))
        (workspace / folder / "test_bytes.py").write_bytes(b"\xff\xfe")
        read = leaf_test_design._written
        self.assertEqual(read(workspace, folder + "test_export.py", "extra"), GOOD)
        for path in ("core.py", folder + "../../core.py", folder + "deeper/test_x.py", folder + "test_link.py",
                     folder + "test_big.py", folder + "test_bytes.py", folder + "test_absent.py", folder + "helper.py"):
            self.assertIsNone(read(workspace, path, "extra"), path)

    def test_a_designers_workspace_holds_the_rules_before_a_run_as_a_program(self):
        # Before: a designer learned that a file was refused for a private name or a forbidden import a round
        # later, where its leaf was asked again at all. The rules are a program in its workspace now.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        self.design("paths", time.time() + 3000, reviewer)
        folder, workspace = "tests/nanolize_contracts/extra/", self.design_directory / "round-1/extra/workspace"
        self.assertEqual((workspace / design_static.SCRIPT).read_text(), design_static.script())
        self.assertEqual(json.loads((workspace / design_static.SETTINGS).read_text()),
                         {"directory": folder, "owned": ["core", "extra"]})
        (workspace / folder / "test_hidden.py").write_text("import extra\n\n\ndef test_hidden():\n    assert extra._x\n")
        done = subprocess.run([sys.executable, "-I", design_static.SCRIPT, folder + "test_export.py", folder + "test_hidden.py"],
                              cwd=workspace, capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.splitlines()[:3], done.stderr),
                         (1, [folder + "test_export.py: passes the rules before a run",
                              folder + "test_hidden.py: REFUSED before it would run",
                              "    private_name: names: extra._x"], ""))
        self.assertIn("python " + design_static.SCRIPT, leaf_test_design._designer_prompt(60))
        # It is the designers' alone: a reviewer runs nothing.
        self.assertFalse((self.design_directory / "review/workspace/.nanolize").exists())
        # And it is no file of the design: nothing of that directory is committed with the accepted tests.
        tracked = subprocess.check_output(["git", "ls-files"], cwd=self.design_directory / "tree", text=True)
        self.assertNotIn(".nanolize", tracked)
        # An installation that gives no source to read: the designers go without the program, as before it existed.
        self.log.unlink()
        with patch.object(design_static, "script", side_effect=OSError("no source")):
            accepted, _, failures, _ = self.design("paths", time.time() + 3000)
        self.assertEqual((len(accepted), failures), (2, []))
        self.assertFalse((self.design_directory / "round-1/extra/workspace/.nanolize").exists())

    def test_the_files_of_a_session_that_ended_without_its_answer_go_to_a_finishing_session(self):
        # Before: in one job two leaves ended both rounds without a test, while each of their stopped
        # sessions had left eight finished test files in its workspace, which nothing read.
        accepted, rejected, failures, _ = self.design("stops", time.time() + 600)
        folder = "tests/nanolize_contracts/extra/"
        self.assertEqual(([test["path"] for test in accepted], rejected),
                         ([folder + "test_export.py", folder + "test_zero.py"], []))
        self.assertEqual(failures, [{"round": 1, "capability": "extra", "status": "failed", "drafts": 2}])
        first, finishing = self.payloads()
        self.assertEqual((first["drafts"], finishing["drafts"]), ([], [folder + "test_export.py", folder + "test_zero.py"]))
        own = {"drafts", "session_seconds"}  # its files, and the limit it is told (what is left of the time to start)
        self.assertEqual({key: value for key, value in finishing.items() if key not in own},
                         {key: value for key, value in first.items() if key not in own})  # the same leaf, the same payload
        self.assertLessEqual(finishing["session_seconds"], first["session_seconds"])
        finish = self.design_directory / "round-1/extra/finish"
        self.assertEqual((finish / "workspace" / folder / "test_export.py").read_text(), GOOD)  # it starts with them
        self.assertTrue((finish / "runner/run.json").is_file())

    def test_a_session_the_harness_stopped_at_its_limit_is_finished_too(self):
        accepted, _, failures, _ = self.design("sleeps", time.time() + 600, seconds=3)
        self.assertEqual([test["path"] for test in accepted], ["tests/nanolize_contracts/extra/test_export.py"])
        self.assertEqual(failures, [{"round": 1, "capability": "extra", "status": "timeout", "drafts": 1}])
        self.assertEqual([payload["session_seconds"] for payload in self.payloads()], [3, 3])

    def test_a_finishing_session_follows_only_files_and_only_once_and_never_after_the_time_to_start(self):
        # A finishing session that ends without an answer is not followed by another.
        self.assertEqual(self.design("never", time.time() + 600)[:3], ([], [], [
            {"round": 1, "capability": "extra", "status": "failed", "drafts": 1},
            {"round": 1, "capability": "extra", "status": "failed", "finishing": True}]))
        self.assertEqual(len(self.payloads()), 2)
        # Without a file there is nothing to finish.
        self.log.unlink()
        self.assertEqual(self.design("nothing", time.time() + 600)[2],
                         [{"round": 1, "capability": "extra", "status": "failed"}])
        self.assertEqual(len(self.payloads()), 1)
        # No session starts after the time rounds start in, a finishing one included.
        self.log.unlink()
        shift, run = [0], leaf_test_design._run
        def designing(role, *args):
            receipt = run(role, *args)
            shift[0] = 900
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "time", clock):
            failures = self.design("stops", time.time() + 3000, start_by=time.time() + 600)[2]
        self.assertEqual(failures, [{"round": 1, "capability": "extra", "status": "failed"}])
        self.assertEqual(len(self.payloads()), 1)

    def test_a_designed_check_carries_the_runtime_audit_of_its_template(self):
        # Before: a template with runtime was refused, and the one a job takes from a retained check
        # dropped that check's runtime, so designed checks ran and reported without the audit the
        # owner had set for the checks they stand beside.
        from nanolize import execution
        audit = {"python": True, "modules": ["extra", "core"]}
        template = leaf_test_design._template({**self.template, "runtime": audit})
        self.assertEqual(template["runtime"], audit)  # validated as a check's is, kept as the owner wrote it
        with self.assertRaisesRegex(ValueError, "runtime.modules must name at least one target namespace"):
            leaf_test_design._template({**self.template, "runtime": {"python": True, "modules": []}})
        with self.assertRaisesRegex(ValueError, "may set env, timeout, inputs and runtime"):
            leaf_test_design._template({**self.template, "stdin": "x"})
        check = _check(template, "extra", {"path": "tests/nanolize_contracts/extra/test_export.py", "features": [],
                                           "knowledge_ids": []}, "abc-1")
        self.assertEqual(check["runtime"], template["runtime"])
        # The template a job takes from its first retained pytest check keeps that check's audit.
        retained = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "env": {"A": "1"}, "timeout": 30,
                    "runtime": audit, "capabilities": ["core"]}
        plan = {"checks": {"retained": [{"name": "suite"}]}, "manifest": {"checks": [retained]}}
        self.assertEqual(execution._test_template(plan), {
            "argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {"A": "1"},
            "timeout": 30, "runtime": audit})
        self.assertNotIn("runtime", execution._test_template(
            {**plan, "manifest": {"checks": [{key: value for key, value in retained.items() if key != "runtime"}]}}))
        # And a designed test runs under it: its trial reports the audit's receipt.
        self.template = {**self.template, "runtime": audit}
        accepted, rejected, _, _ = self.design("paths", time.time() + 3000)
        self.assertEqual({test["check"]["runtime"]["modules"] == audit["modules"] for test in accepted}, {True})
        record = json.loads((self.design_directory / "baseline-1.json").read_text())
        original = json.loads(Path(record["original_baseline"]["path"]).read_text())  # where the runs are kept
        results = {name: item for name, item in _results(original).items() if name.startswith("contract-")}
        self.assertEqual(len(results), 2)
        self.assertEqual({item["runtime"]["status"] for item in results.values()}, {"passed"}, results)

    def test_the_designer_of_a_leaf_with_nothing_to_knock_out_is_told_so_and_its_test_is_accepted(self):
        # Before: such a designer read only that every assertion must fail with the leaf's functions
        # knocked out. One answered both rounds of a job with no test, "because no function can be
        # knocked out", though the trial accepts a file of such a leaf that passes its other steps.
        (self.root / "codes.py").write_text(CODES)
        for argv in (["add", "codes.py"], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "codes"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(self.root, {
            **{key: value for key, value in self.manifest.items() if key != "knowledge"},
            "capabilities": [*self.manifest["capabilities"],
                             {"id": "codes", "label": "Codes", "parent": "app", "paths": ["codes.py"]}]})["manifest"]
        accepted, rejected, failures, _ = self.design("table", time.time() + 600, targets=("codes", "extra"))
        self.assertEqual((sorted(test["capability"] for test in accepted), rejected, failures),
                         (["codes", "extra"], [], []))
        payloads = {payload["leaf"]["id"]: payload for payload in self.payloads()}
        self.assertEqual(payloads["codes"]["knockout"], "none")
        self.assertNotIn("knockout", payloads["extra"])  # its own file defines a function: the step applies
        self.assertFalse({"leaf_programs"} & (set(payloads["codes"]) | set(payloads["extra"])))  # of a contract only
        # A reviewer is told the same of each file: what the knockout of its leaf showed, or that there was none.
        self.log.unlink()
        self.design("table", time.time() + 600, {"runner_argv": self.runner("review"), "run_timeout": 60},
                    targets=("codes", "extra"))
        reviewed = next(payload["tests"] for payload in self.payloads() if "tests" in payload)
        self.assertEqual({test["capability"]: test["knockout"] for test in reviewed}, {"codes": "none", "extra": "failed"})
        # The instructions say what the key means, for every manifest.
        prompt = leaf_test_design._designer_prompt(60)
        self.assertIn("where the payload's knockout is none the leaf has no function of its own to stub", prompt)
        self.assertIn("never answer with no test because no function can be knocked out", prompt)

    def test_a_leaf_whose_code_a_preparation_builds_gets_its_test_by_the_knockout_of_what_was_built(self):
        # A knockout replaces Python functions, so nothing of a capability whose code a recipe builds could be
        # knocked out, and the exports of a trial were lent the built product. Where the recipes say what they
        # build from, the trial runs a file of such a leaf without what was built: one that fails there is
        # accepted, on weaker evidence, and its designer, its reviewer and the record are told so.
        from nanolize import baseline_guard, leaf_test_validity
        (self.root / ".gitignore").write_text("kernel_built.py\n")
        (self.root / "kernel").mkdir()
        (self.root / "kernel/values.c").write_text("3\n")
        (self.root / "kernel/build.py").write_text(
            "def build():\n    factor = open('kernel/values.c').read().strip()\n"
            "    open('kernel_built.py', 'w').write('def triple(value):\\n    return value * ' + factor + '\\n')\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "kernel"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        (self.root / "kernel_built.py").write_text("def triple(value):\n    return value * 3\n")  # as the recipe leaves it
        base = {key: value for key, value in self.manifest.items() if key != "knowledge"}

        def mapped(*others, own=("kernel/values.c",)):
            """The manifest with the capability kernel, whose own files are ``own``, and ``others`` beside it."""
            return build_agent_knowledge(self.root, {**base, "capabilities": [
                *base["capabilities"], {"id": "kernel", "label": "Kernel", "parent": "app", "paths": list(own)},
                *others]})["manifest"]
        # The capability's code is the source the recipe builds from; the build script is another capability's.
        glue = {"id": "glue", "label": "Glue", "parent": "app", "paths": ["kernel/build.py"]}
        self.manifest = mapped(glue)
        made, folder = leaf_test_design._private_repository, "tests/nanolize_contracts/kernel/"
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}

        def design(record):
            def lent(*arguments, **options):
                tree = made(*arguments, **options)
                leaf_test_validity._lend_built(self.root, tree, record)  # as a job lends its design's tree
                return tree
            self.log.unlink(missing_ok=True)
            with patch.object(leaf_test_design, "_private_repository", lent):
                accepted, rejected, failures, _ = self.design("built", time.time() + 600, reviewer, targets=("kernel",),
                                                              prepared=record)
            self.assertEqual(failures, [])
            return ([(test["path"], test.get("knockout")) for test in accepted],
                    {item["path"]: item["reasons"] for item in rejected},
                    next(payload for payload in self.payloads() if "leaf" in payload),
                    [(test["path"], test["knockout"]) for payload in self.payloads() for test in payload.get("tests", [])])

        # The record of a baseline whose recipe declares the directory it builds from.
        declared = baseline_guard._prepared(self.root, ["kernel_built.py"], ["kernel"])[0]
        accepted, rejected, asked, reviewed = design(declared)
        self.assertEqual(accepted, [(folder + "test_triple.py", "built_product_withheld")])
        self.assertEqual(reviewed, accepted)
        self.assertEqual(asked["knockout"], "built_product")
        # The other file passes without what was built, where the first fails: its designer reads that.
        self.assertEqual(list(rejected), [folder + "test_weak.py"])
        self.assertEqual(rejected[folder + "test_weak.py"][0], "no_behavioral_knockout_failure")
        self.assertIn("was also run without what the preparation left (kernel_built.py), and it passed there as well",
                      rejected[folder + "test_weak.py"][1])
        # Without a declaration (an older baseline, a recipe that names no inputs) the leaf is one with nothing
        # to knock out, as before: its designer is told that the step is skipped, and its files count without it.
        accepted, rejected, asked, reviewed = design(baseline_guard._prepared(self.root, ["kernel_built.py"])[0])
        self.assertEqual((dict(accepted), dict(reviewed), rejected, asked["knockout"]),
                         ({folder + name: None for name in BUILT}, {folder + name: "none" for name in BUILT}, {}, "none"))
        # A run without what was built that gives no verdict (an export that cannot be made): the files are
        # accepted as those of a leaf with nothing to knock out, and the reviewer is told that, not that they
        # failed a knockout.
        tree_runs = leaf_test_validity._tree_runs

        def unanswered(root, commit, snapshot, tree, knocked, names, *rest, **options):
            if tree.name.endswith("-withheld"):
                return {name: {"outcome": "error", "reason": "export_unavailable"} for name in names}
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with patch.object(leaf_test_validity, "_tree_runs", unanswered):
            accepted, rejected, asked, reviewed = design(declared)
        self.assertEqual((dict(accepted), dict(reviewed), rejected, asked["knockout"]),
                         ({folder + name: None for name in BUILT}, {folder + name: "none" for name in BUILT}, {},
                          "built_product"))
        # Review H-1: a leaf with a Python function of its own (the build script is the capability's here) is
        # held to the knockout of that function, whatever a recipe builds from its files. Both files pass with
        # the function replaced and are refused for that, as before: the one that needs the built module is
        # not run without it, and no designer is told of another knockout.
        self.manifest = mapped(own=("kernel/values.c", "kernel/build.py"))
        accepted, rejected, asked, reviewed = design(declared)
        self.assertEqual((accepted, reviewed, "knockout" in asked), ([], [], False))
        self.assertEqual(rejected, {folder + name: ["no_behavioral_knockout_failure"] for name in BUILT})
        # The instructions say what the two values mean.
        self.assertIn("Where the payload's knockout is built_product", leaf_test_design._designer_prompt(60))
        self.assertIn("built_product_withheld (the leaf has no Python function a knockout could replace, and the file "
                      "failed when the harness withheld", leaf_test_design._reviewer_prompt())
        self.assertIn("A failure there that only says that the project itself cannot be imported without the product "
                      "shows nothing of the leaf.", leaf_test_design._designer_prompt(60))
        self.assertIn("where it is built_product_withheld only that it needs what was built from the leaf's files",
                      leaf_test_design._reviewer_prompt(migration=True))

    def test_an_answer_that_lists_no_file_is_said_in_the_leaf_s_next_request(self):
        # Before: after an answer without a file the next round's request was the same one again, with
        # an empty feedback, and the designer repeated itself.
        accepted, rejected, failures, _ = self.design("late", time.time() + 600, rounds=2)
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], rejected, failures),
                         (["test_export.py", "test_zero.py"], [], []))
        self.assertEqual([payload["feedback"] for payload in self.payloads()],
                         [[], [{"reasons": list(leaf_test_design.NO_FILE)}]])

    def test_the_command_for_one_designed_file_keeps_how_the_retained_check_runs_its_tests(self):
        # bidict: the project's checks ran pytest with -n 0; the command the job took from the first of them
        # for a designed test file kept the program and dropped everything after it.
        from nanolize import execution

        def template(*given, **fields):
            retained = {"name": "suite", "argv": ["python", "-m", "pytest", *given], "capabilities": ["core"], **fields}
            plan = {"checks": {"retained": [{"name": "suite"}]}, "manifest": {"checks": [retained]}}
            found = execution._test_template(plan)
            leaf_test_design._template(found)  # what a job gives the test design is a valid template
            self.assertEqual((found["argv"][:3], found["argv"][-2:]),
                             (["python", "-m", "pytest"], ["{test_file}", "--junitxml={junit_path}"]))
            return found["argv"][3:-2]

        # How tests run stays, with its value; which tests run and where reports go does not.
        self.assertEqual(template("-n", "0", "-p", "no:cacheprovider", "-k", "fast", "--deselect", "tests/test_a.py::test_x",
                                  "--cov=pkg", "--junitxml=own.xml", "-q", "tests"), ["-n", "0", "-p", "no:cacheprovider"])
        # A value may be written onto a short option or after an equals sign.
        self.assertEqual(template("-n0", "-pno:randomly", "-Werror", "tests/test_a.py"), ["-n0", "-pno:randomly", "-Werror"])
        self.assertEqual(template("--numprocesses=0", "--dist=loadfile", "--import-mode=importlib", "tests"),
                         ["--numprocesses=0", "--dist=loadfile", "--import-mode=importlib"])
        kept = ["-c", "tests/pytest.ini", "--rootdir", ".", "--confcutdir", "tests", "-o", "xfail_strict=true",
                "--override-ini", "addopts=", "-W", "error::DeprecationWarning", "--pythonwarnings", "error",
                "--import-mode", "importlib", "--timeout", "30", "--capture", "no", "--maxprocesses", "2", "--dist", "no",
                "-s", "--strict-markers", "--strict-config", "--runxfail", "--no-cov"]
        self.assertEqual(template(*kept, "tests"), kept)
        # Everything else is left out, a value with its option: nothing of it may end up beside the test file.
        for given in (("-x", "--maxfail", "1", "tests"), ("-m", "not slow", "-k", "-s", "tests/test_a.py::test_x"),
                      ("--ignore", "tests/slow", "--ignore-glob", "*_gpu.py", "--lf", "--ff", "tests"),
                      ("--cov", "pkg", "--cov-report", "xml", "--html", "report.html", "--durations", "5"),
                      ("-ra", "--tb", "short", "-v", "-vv", "--basetemp", "tmp", "--junit-xml", "own.xml"),
                      ("--reruns", "3", "--random-order", "tests"),  # options of plugins this list does not know
                      ("-sv", "-qs"),  # flags written together are not taken apart
                      ("-p",)):  # an option that lost its value
            self.assertEqual(template(*given), [], given)
        # The program is found as before, and the check's environment and limits come along.
        retained = {"name": "suite", "argv": ["uv", "run", "--with", "pytest", "pytest", "-n", "0", "-x", "tests"],
                    "env": {"A": "1"}, "timeout": 30, "capabilities": ["core"]}
        plan = {"checks": {"retained": [{"name": "suite"}]}, "manifest": {"checks": [retained]}}
        self.assertEqual(execution._test_template(plan), {
            "argv": ["uv", "run", "--with", "pytest", "pytest", "-n", "0", "{test_file}", "--junitxml={junit_path}"],
            "env": {"A": "1"}, "timeout": 30})
        # The owner's own template is taken as it is written.
        owned = {"argv": ["python", "-m", "pytest", "-q", "{test_file}", "--junitxml={junit_path}"]}
        self.assertEqual(execution._test_template(plan, {"test_template": owned}), owned)

    @staticmethod
    def run_options(*given):
        """What the command for one designed test file keeps of the arguments a retained check gives pytest."""
        from nanolize import execution
        retained = {"name": "suite", "argv": ["pytest", *given], "capabilities": ["core"]}
        found = execution._test_template({"checks": {"retained": [{"name": "suite"}]}, "manifest": {"checks": [retained]}})
        leaf_test_design._template(found)
        assert (found["argv"][0], found["argv"][-2:]) == ("pytest", ["{test_file}", "--junitxml={junit_path}"]), found
        return found["argv"][1:-2]

    def test_the_command_for_one_designed_file_reads_no_option_after_the_end_of_options(self):
        # Review: "pytest -- -n0" names a directory -n0 to run. The reader went on past "--", took the target
        # for the worker option written onto -n, and every designed test would have run with it.
        self.assertEqual(self.run_options("--", "-n0"), [])
        self.assertEqual(self.run_options("--", "-s", "-pno:randomly", "--strict-markers", "--rootdir=x", "-o", "a=b"), [])
        self.assertEqual(self.run_options("-n", "0", "-Werror", "--", "-pno:randomly", "tests"), ["-n", "0", "-Werror"])
        # "--" is no option's value either: an option before it has none, and what follows stays a target.
        for option in ("-o", "-p", "--rootdir", "-k", "--deselect", "--cov"):
            self.assertEqual(self.run_options("-s", option, "--", "-n0", "--runxfail"), ["-s"], option)

    def test_the_command_for_one_designed_file_keeps_an_option_only_where_pytest_reads_one(self):
        # What stands where an option's value stands is that value, also when it looks like an option.
        self.assertEqual(self.run_options("--timeout", "-1", "-n", "-1", "tests"), ["--timeout", "-1", "-n", "-1"])
        self.assertEqual(self.run_options("--maxfail", "-1", "-k", "-s", "-m", "-n 0 or slow", "-r", "-Werror", "tests"), [])
        self.assertEqual(self.run_options("-o", "addopts=-n0 -s", "--override-ini=addopts=--runxfail", "-oaddopts=-s"),
                         ["-o", "addopts=-n0 -s", "--override-ini=addopts=--runxfail", "-oaddopts=-s"])
        # A kept option is kept with its value or not at all: where the next argument can be no value (pytest
        # reads an option there and refuses the command), both are left out, and neither is read as something else.
        self.assertEqual(self.run_options("-p", "no:cacheprovider", "--rootdir", "-n0", "-c", "-s", "-W", "error", "-p"),
                         ["-p", "no:cacheprovider", "-W", "error"])
        # An option given twice is kept twice, in its order: pytest adds the values up, or takes the last.
        twice = ["-p", "no:randomly", "-n", "0", "-p", "no:cacheprovider", "-W", "error", "-n", "2", "-Wignore::UserWarning",
                 "--rootdir", ".", "--rootdir=src", "-s", "-s"]
        self.assertEqual(self.run_options(*twice, "tests"), twice)
        # Short options written together are not taken apart, and the value of the last one is no option.
        for given in (("-sv",), ("-vn", "0"), ("-xp", "no:randomly"), ("-qo", "xfail_strict=true"), ("-vk", "fast"),
                      ("-sn0",), ("-vvs",)):
            self.assertEqual(self.run_options(*given, "tests"), [], given)
        # Only the exact option: a longer one that starts like it is another option.
        self.assertEqual(self.run_options("--no-cov-on-fail", "--timeout-method=thread", "--capture-x=1", "--rootdirs", "x",
                                          "--strict-markers=1", "--dist-x", "-", "", "tests"), [])
        # --cov may stand without a value: an option after it is not its value. With one, the value goes with it.
        self.assertEqual(self.run_options("--cov", "-n", "0", "--cov", "--strict-markers", "tests"), ["-n", "0", "--strict-markers"])
        self.assertEqual(self.run_options("--cov", "pkg", "-n0", "--cov", "-1", "--cov", "-s x", "tests"), ["-n0"])

    def test_the_owner_says_how_many_sessions_of_the_leaf_runner_run_at_once(self):
        # Before: four, whatever the machine and the model account allowed: 18 designers of 10 to 30
        # minutes each took 102 minutes.
        made, real = [], leaf_test_design.ThreadPoolExecutor
        def pool(max_workers):
            made.append(max_workers)
            return real(max_workers=max_workers)
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        with patch.object(leaf_test_design, "ThreadPoolExecutor", pool):
            self.design("good", time.time() + 600, reviewer)
            self.design("good", time.time() + 600, reviewer, policy={**POLICY, "runner_workers": 3})
            self.design("good", time.time() + 600, targets=("core", "extra"))
        # The designers, then their reviewers; then the same again for the round that corrects the file the
        # review vetoed (the leaf keeps its other file) and for the review of what that round returned.
        # Without the owner's word a design runs one session for each of its targets: one for one leaf, and
        # two for the two leaves of the last design. (Before: eight at once, however many leaves there were,
        # so the ninth designer of a design waited for a worker while the time rounds start in ran out.)
        self.assertEqual(made, [1, 1, 1, 1, 3, 3, 3, 3, 2])
        workers = leaf_test_design._workers
        self.assertEqual([workers({}, count) for count in (0, 1, 5, 32, 33, 400)], [1, 1, 5, 32, 32, 32])
        self.assertEqual((workers({"runner_workers": 3}, 400), workers({"runner_workers": 16}, 2), workers(None, 7)), (3, 16, 7))
        self.assertEqual(leaf_test_design.MAX_WORKERS, 32)  # what validate_policy lets an owner name, below
        self.assertNotIn("runner_workers", validate_policy({}))  # not in a policy its owner did not put it in
        self.assertEqual(validate_policy({"runner_workers": 32})["runner_workers"], 32)
        for wrong in (0, 33, 2.5, True, "4"):
            with self.assertRaisesRegex(ValueError, "runner_workers must be a number"):
                validate_policy({"runner_workers": wrong})

    def test_a_design_says_where_it_is_and_a_listener_that_cannot_write_stops_nothing(self):
        # A design may take an hour: its caller is told when a round's sessions start, when their files run
        # and when a review begins, in a call and not in an event for each.
        said = []
        def progress(**fields):
            said.append(fields)
            if fields["stage"] == "trial":
                raise OSError("the page could not be written")
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        accepted, _, failures, _ = self.design("veto", time.time() + 600, reviewer, progress=progress)
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], failures), (["test_export.py"], []))
        self.assertEqual(said, [
            {"stage": "designers", "round": 1, "leaves": 1, "sessions": 1}, {"stage": "trial", "round": 1, "files": 1},
            {"stage": "review", "round": 1, "files": 1},
            # The veto went back once: the round after the rounds, and the review of what it wrote.
            {"stage": "designers", "round": 2, "leaves": 1, "sessions": 1}, {"stage": "trial", "round": 2, "files": 1},
            {"stage": "review", "round": 2, "files": 1}])
        # The run of what was accepted, once more together, after a file that ran beside it was dropped.
        del said[:]
        self.design("coupled", time.time() + 600, progress=lambda **fields: said.append(fields))
        self.assertEqual(said[-1], {"stage": "final_trial", "round": None, "files": 1})
        # Any other error of the listener is its caller's to see.
        with self.assertRaises(KeyError):
            self.design("good", time.time() + 600, progress=lambda **fields: {}["absent"])

    def test_trials_knock_out_only_their_own_leaf_and_end_before_the_review_time(self):
        reviewer, deadline, calls = {"runner_argv": self.runner("review"), "run_timeout": 60}, time.time() + 600, []
        capture = scoped.capture_capability_baseline
        def recording(*args, **kwargs):
            calls.append((kwargs["check_validation"]["knockout_scope"],
                          kwargs.get("_deadline", math.inf) - time.monotonic() - (deadline - 60 - time.time())))
            return capture(*args, **kwargs)
        with patch.object(scoped, "capture_capability_baseline", recording):
            accepted, rejected, _, _ = self.design("design", deadline, reviewer)  # round 1: only weak tests
        self.assertEqual((accepted, [item["reasons"] for item in rejected]),
                         ([], [["private_name", "names: extra._x"], ["no_behavioral_knockout_failure"]]))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "declared")  # the policy knocks out every leaf; a trial only its own
        self.assertLess(abs(calls[0][1]), 5)

    def test_no_round_or_trial_starts_inside_the_review_time(self):
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        late = [{"round": 1, "capability": "extra", "status": "design_deadline"}]  # recorded, not silently skipped
        self.assertEqual(self.design("design", time.time() + 30, reviewer)[:3], ([], [], late))
        self.assertFalse(self.log.exists(), "no designer ran")
        # The designers end inside the review's time: their tests are dropped untried, and no review runs.
        shift, run = [0], leaf_test_design._run
        def designing(role, *args):
            receipt = run(role, *args)
            shift[0] = 60
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, failures, _ = self.design("design", time.time() + 100, reviewer, rounds=2)
        self.assertEqual((accepted, {item["path"].rsplit("/", 1)[-1]: item["reasons"] for item in rejected}, failures),
                         ([], {"test_private.py": ["private_name", "names: extra._x"], "test_weak.py": ["design_deadline"]},
                          [{**late[0], "round": 2}]))
        self.assertEqual({json.loads(line)["mode"] for line in self.log.read_text().splitlines()}, {"design"})

    def test_a_round_that_ends_after_start_by_is_still_tried_and_reviewed(self):
        # A job also says until when rounds may start. The time from there to the deadline is for finishing:
        # designers that end late lose nothing they wrote (without start_by the same tests are dropped untried).
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        late = [{"round": 1, "capability": "extra", "status": "design_deadline"}]
        self.assertEqual(self.design("good", time.time() + 600, reviewer, start_by=time.time() - 1)[:3], ([], [], late))
        self.assertFalse(self.log.exists(), "no designer ran")
        shift, run, trial, trials = [0], leaf_test_design._run, leaf_test_design._trial, []
        def designing(role, *args):
            receipt = run(role, *args)
            if role == "test_designer":
                shift[0] = 900  # past start_by, long before the deadline
            return receipt
        def trying(*args, **selection):
            result = trial(*args, **selection)
            trials.append(args[-1] - deadline)
            shift[0] = args[-1] - time.time()  # the trial took all the time it was given
            return result
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        deadline = time.time() + 3000
        with (patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "_trial", trying),
              patch.object(leaf_test_design, "time", clock)):
            accepted, rejected, failures, _ = self.design("good", deadline, reviewer, rounds=2,
                                                          start_by=time.time() + 600)
        # The vetoed file would go back to be corrected (its leaf keeps the other file), but that round is due
        # after the time rounds start in: recorded, like any round that is too late.
        self.assertEqual(([test["path"].rsplit("/", 1)[-1] for test in accepted], failures),
                         (["test_export.py"], [{"round": 3, "capability": "extra", "status": "design_deadline", "revision": True}]))
        self.assertEqual({item["path"].rsplit("/", 1)[-1]: item["reasons"] for item in rejected},
                         {"test_zero.py": ["reviewer_veto", "checked"]})
        # The round's trial ended a review's time before the deadline, so the review still ran; the trial of
        # what the review left (it ran beside the vetoed file) had the rest.
        self.assertEqual(trials, [-60, 0])

    def test_a_reviewers_veto_goes_back_to_the_designer_once(self):
        # Every file of the first round passed the automatic checks, so no second round started; the review
        # then vetoed the leaf's only file. The reason reached nobody and the leaf ended without a test.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        accepted, rejected, failures, head = self.design("veto", time.time() + 600, reviewer)
        directory = "tests/nanolize_contracts/extra/"
        self.assertEqual(([test["path"] for test in accepted], failures,
                          [(item["round"], item["path"], item["reasons"]) for item in rejected]),
                         ([directory + "test_export.py"], [],
                          [("review", directory + "test_zero.py", ["reviewer_veto", "checked"])]))
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        # The round after the review got the reviewer's reason as the feedback a refused file gets ...
        self.assertEqual([entry["payload"]["feedback"] for entry in entries if entry["mode"] == "veto"],
                         [[], [{"path": directory + "test_zero.py", "reasons": ["reviewer_veto", "checked"]}]])
        # ... and what it wrote was tried and reviewed like any round's: the review keeps its veto.
        self.assertEqual([[test["path"] for test in entry["payload"]["tests"]] for entry in entries if entry["mode"] == "review"],
                         [[directory + "test_zero.py"], [directory + "test_export.py"]])
        # At most one such round: a designer that answers with the vetoed file again is not asked a third time.
        self.log.unlink()
        accepted, rejected, failures, _ = self.design("zero", time.time() + 600, reviewer)
        self.assertEqual((accepted, failures, [(item["round"], item["reasons"]) for item in rejected]),
                         ([], [], [("review", ["reviewer_veto", "checked"])] * 2))
        self.assertEqual([json.loads(line)["mode"] for line in self.log.read_text().splitlines()],
                         ["zero", "review", "zero", "review"])

    def test_no_round_follows_a_veto_once_rounds_may_no_longer_start(self):
        # The same bound every round has: a round that is due after start_by is recorded, not run.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        shift, run = [0], leaf_test_design._run
        def designing(role, *args):
            receipt = run(role, *args)
            if role == "test_designer":
                shift[0] = 900  # past start_by, long before the deadline
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, failures, _ = self.design("veto", time.time() + 3000, reviewer,
                                                          start_by=time.time() + 600)
        self.assertEqual((accepted, failures, [(item["round"], item["reasons"]) for item in rejected]),
                         ([], [{"round": 2, "capability": "extra", "status": "design_deadline"}],
                          [("review", ["reviewer_veto", "checked"])]))
        self.assertEqual([json.loads(line)["mode"] for line in self.log.read_text().splitlines()], ["veto", "review"])

    def test_a_vetoed_file_of_a_leaf_that_keeps_another_file_goes_back_once_to_be_corrected(self):
        # Before: only a leaf that the review left without an accepted test was asked again. A review judges a
        # file whole, so where a leaf kept one file, every test of its vetoed files was dropped and no designer
        # read why: 14 of 17 vetoed files in one job on tqdm, with 204 tests and scenario functions.
        reviewer = {"runner_argv": self.runner("strict"), "run_timeout": 60}
        directory, unrevised = "tests/nanolize_contracts/extra/", []
        accepted, rejected, failures, head = self.design("revise", time.time() + 600, reviewer, unrevised=unrevised)
        veto = ["reviewer_veto", "test_export would pass if export returned '0' always"]
        self.assertEqual(([test["path"] for test in accepted], failures,
                          [(item["round"], item["path"], item["reasons"]) for item in rejected]),
                         ([directory + "test_export.py", directory + "test_zero.py"], [],
                          [("review", directory + "test_zero.py", veto)]))
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([entry["mode"] for entry in entries], ["revise", "strict", "revise", "strict"])
        first, second = (entry for entry in entries if entry["mode"] == "revise")
        self.assertEqual((first["corrects"], "revise" in first["payload"], first["payload"].get("wanted")), (False, False, None))
        # The session after the review is told that it only corrects, which file, and why: the veto of that
        # file and nothing else. The path of the vetoed file is free again; the accepted one's is taken.
        self.assertTrue(second["corrects"])
        self.assertEqual({key: second["payload"][key] for key in ("wanted", "revise", "feedback", "existing_paths")},
                         {"wanted": "revision", "revise": [directory + "test_zero.py"],
                          "feedback": [{"path": directory + "test_zero.py", "reasons": veto}],
                          "existing_paths": [directory + "test_export.py"]})
        # It found the vetoed file in its workspace (the stand-in read it there), and what it returned was
        # tried and reviewed like any round's: the second review read the corrected file alone.
        self.assertEqual([[test["path"] for test in entry["payload"]["tests"]] for entry in entries if entry["mode"] == "strict"],
                         [[directory + "test_export.py", directory + "test_zero.py"], [directory + "test_zero.py"]])
        # Both reviews are told what the knockout of each file's leaf showed, and the second one, a fresh
        # session, why the first refused the file it reads again, with the paragraph on what such a reason
        # is for. (Before: neither. The second reviewer of one job refused a file for the code its designer
        # had written to meet the first veto, and for a function the first reviewer had called sound.)
        reviews = [entry["payload"]["tests"] for entry in entries if entry["mode"] == "strict"]
        self.assertEqual([[test["knockout"] for test in tests] for tests in reviews], [["failed", "failed"], ["failed"]])
        self.assertEqual((["earlier_vetoes" in test for test in reviews[0]], reviews[1][0]["earlier_vetoes"]),
                         ([False, False], [{"path": directory + "test_zero.py", "reason": veto[1]}]))
        first_review, second_review = ((self.design_directory / name / "runner/prompt.txt").read_text()
                                       for name in ("review", "review-2"))
        self.assertNotIn("An entry with earlier_vetoes", first_review)
        self.assertIn("An entry with earlier_vetoes is a file that answers an earlier review of this design.", second_review)
        # Review D-7: the second reviewer was told not to fault what the first reason calls sound, of a file it
        # cannot compare with the one the first reviewer read (a session asked again may write another file at
        # the path). The harness holds both texts and says which functions did not change: here none, since the
        # one function of the file was corrected.
        self.assertEqual(reviews[1][0]["unchanged"], [])
        self.assertIn("of those functions alone, do not fault what an earlier reason calls sound or faithful", second_review)
        self.assertNotIn("the designer was told to correct what the reason names and nothing else", second_review)
        unchanged = leaf_test_design._unchanged
        before = ("import extra\n\nLIMIT = 2\n\n\ndef test_a():\n    assert extra.export(1) == '2'\n\n\n"
                  "def test_b():\n    assert extra.export(LIMIT) == '4'\n\n\nclass TestC:\n    def test_c(self):\n        assert extra\n")
        self.assertEqual(unchanged(before, before), ["test_a", "test_b", "TestC.test_c"])
        self.assertEqual(unchanged(before, before.replace("== '4'", "!= ''")), ["test_a", "TestC.test_c"])
        self.assertEqual(unchanged(before, before.replace("        assert extra\n", "        pass\n")), ["test_a", "test_b"])
        # What a function reads beside itself changed: none of them is known to do what it did.
        self.assertEqual(unchanged(before, before.replace("LIMIT = 2", "LIMIT = 0")), [])
        self.assertEqual((unchanged(before, "def (:\n"), unchanged("def (:\n", before)), ([], []))
        # Every function that did not change is named, however many there are: the reviewer reads that a
        # function the list does not name was written or changed after the first review. (Before: the list
        # was cut at five names, so the sixth and later untouched functions of a file passed for changed
        # ones, and what the first reason called sound of them no longer counted.)
        many = "".join("def test_%d():\n    assert extra.export(%d) == '%d'\n\n\n" % (n, n, 2 * n) for n in range(9))
        self.assertEqual(unchanged(many, many.replace("== '16'", "== '61'")), ["test_%d" % n for n in range(8)])
        # A name is given whole or not at all: cut at 120 characters, it named a changed function that begins so too.
        twins = "".join("def test_%s_%s():\n    assert extra.export(1) == '%s'\n\n\n" % ("x" * 120, end, end) for end in "ab")
        self.assertEqual(unchanged(twins + many, (twins + many).replace("== 'b'", "== 'c'")), ["test_%d" % n for n in range(9)])
        # The list is empty as well where something outside the functions changed (above), and an untouched
        # function is then not named: the paragraph says what a function it does not name counts as. (Before:
        # "was written or changed after that review", which such a function was not.)
        self.assertIn("Every other function counts as written or changed after that review", second_review)
        self.assertTrue(accepted[1]["content"].endswith("    assert extra.export(1) == '2'\n"))  # as it was corrected
        self.assertEqual([test["names"] for test in accepted], [["test_export"]] * 2)
        self.assertNotIn("facts", accepted[1])
        self.assertEqual((self.design_directory / "tree" / directory / "test_zero.py").read_text(), accepted[1]["content"])
        self.assertEqual(unrevised, [])  # the one refusal was given back, and answered
        # A leaf the review leaves without a test is asked as it always was: for tests, not for a revision.
        self.log.unlink()
        self.design("veto", time.time() + 600, {"runner_argv": self.runner("review"), "run_timeout": 60})
        asked = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([(entry["corrects"], "revise" in entry["payload"]) for entry in asked if entry["mode"] == "veto"],
                         [(False, False)] * 2)

    def test_a_corrected_file_that_is_vetoed_again_is_dropped_and_listed_as_unrevised(self):
        # At most one such round: the second review's veto reaches no designer, and the caller is told so.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        directory, unrevised = "tests/nanolize_contracts/extra/", []
        accepted, rejected, failures, _ = self.design("revise", time.time() + 600, reviewer, unrevised=unrevised)
        self.assertEqual(([test["path"] for test in accepted], failures,
                          [(item["round"], item["path"], item["reasons"]) for item in rejected]),
                         ([directory + "test_export.py"], [],
                          [("review", directory + "test_zero.py", ["reviewer_veto", "checked"])] * 2))
        self.assertEqual([json.loads(line)["mode"] for line in self.log.read_text().splitlines()],
                         ["revise", "review", "revise", "review"])
        # The first veto was given back; the second is the one nobody was asked to correct, with what the file held.
        self.assertEqual(unrevised, [{"round": "review", "capability": "extra", "path": directory + "test_zero.py", "cases": 1}])

    def test_a_revising_session_that_ends_without_an_answer_is_finished_only_from_files_it_changed(self):
        # A session that ended without its answer is followed by one that finishes the files it left. The
        # vetoed file a revising session was given is no such file while it is as it was given: a session
        # that did nothing is not started twice.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        directory, unrevised = "tests/nanolize_contracts/extra/", []
        accepted, _, failures, _ = self.design("gives_up", time.time() + 600, reviewer, unrevised=unrevised)
        self.assertEqual(([test["path"] for test in accepted], failures),
                         ([directory + "test_export.py"], [{"round": 2, "capability": "extra", "status": "failed", "revision": True}]))
        self.assertEqual([json.loads(line)["mode"] for line in self.log.read_text().splitlines()], ["gives_up", "review", "gives_up"])
        self.assertEqual(unrevised, [{"round": "review", "capability": "extra", "path": directory + "test_zero.py", "cases": 1}])
        # One that changed the file left work: the finishing session gets it as a draft, and its answer stands.
        self.log.unlink()
        accepted, _, failures, _ = self.design("gives_up+alone", time.time() + 600, reviewer)
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([entry["mode"] for entry in entries], ["gives_up", "review", "gives_up", "gives_up", "review"])
        self.assertEqual((entries[3]["payload"]["drafts"], entries[3]["payload"]["revise"], failures),
                         ([directory + "test_zero.py"], [directory + "test_zero.py"],
                          [{"round": 2, "capability": "extra", "status": "failed", "drafts": 1, "revision": True}]))
        self.assertEqual([test["path"] for test in entries[4]["payload"]["tests"]], [directory + "test_zero.py"])

    def test_a_revision_that_is_too_late_to_start_is_recorded_and_its_file_listed_as_unrevised(self):
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        shift, run, unrevised = [0], leaf_test_design._run, []
        def designing(role, *args):
            receipt = run(role, *args)
            if role == "test_designer":
                shift[0] = 900  # past start_by, long before the deadline
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, failures, _ = self.design("revise", time.time() + 3000, reviewer,
                                                          start_by=time.time() + 600, unrevised=unrevised)
        directory = "tests/nanolize_contracts/extra/"
        self.assertEqual(([test["path"] for test in accepted], failures),
                         ([directory + "test_export.py"],
                          [{"round": 2, "capability": "extra", "status": "design_deadline", "revision": True}]))
        # The failure is marked: the leaf has its valid test, so this is none of the design attempts that
        # gave nothing to review, which the event and the run page count (the file is among the unrevised ones).
        from nanolize.execution import _lost_designs
        self.assertEqual(_lost_designs(failures), "")
        self.assertIn("1 design attempts gave nothing to review", _lost_designs([{**failures[0], "revision": False}]))
        self.assertEqual([json.loads(line)["mode"] for line in self.log.read_text().splitlines()], ["revise", "review"])
        self.assertEqual(unrevised, [{"round": "review", "capability": "extra", "path": directory + "test_zero.py", "cases": 1}])

    def test_a_refused_file_of_a_leaf_that_keeps_another_file_goes_back_for_a_rework_in_the_next_round(self):
        # Before: a round asked only the leaves that lacked something. A leaf with one accepted file was not
        # asked again, so every other file its round refused was dropped and no designer read why: 12 of the
        # 13 refused files nobody was asked to correct in one series of jobs, with 266 tests and scenario functions.
        directory, unrevised = "tests/nanolize_contracts/extra/", []
        accepted, rejected, failures, _ = self.design("mends", time.time() + 600, rounds=2, unrevised=unrevised)
        self.assertEqual(([test["path"] for test in accepted], failures, unrevised,
                          [(item["round"], item["path"], item["reasons"][0]) for item in rejected]),
                         ([directory + "test_export.py", directory + "test_private.py"], [], [],
                          [(1, directory + "test_private.py", "private_name")]))
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        first, second = (entry["payload"] for entry in entries)
        # The session of the second round only corrects: it starts from the refused file, reads its refusal and
        # is told that it writes nothing new.
        self.assertEqual((first.get("wanted"), second["wanted"], second["earlier_files"], second["existing_paths"],
                          [item["path"] for item in second["feedback"]], entries[1]["starts"]),
                         (None, "rework", [directory + "test_private.py"], [directory + "test_export.py"],
                          [directory + "test_private.py"], True))
        self.assertIn("When the payload's wanted is rework, this leaf has its valid tests and this session only corrects "
                      "the files of earlier_files", leaf_test_design._designer_prompt(60, earlier=True))
        # A design of one round has no round for it: the file is listed as given back to nobody, as before.
        self.log.unlink()
        self.design("mends", time.time() + 600, rounds=1, unrevised=unrevised)
        self.assertEqual((len(self.payloads()), [item["path"] for item in unrevised]), (1, [directory + "test_private.py"]))
        # Review D-8: a rework that is due after the time rounds start in was recorded as a design attempt that
        # gave nothing, of a leaf that has its accepted test. It is marked as a revision is, and not counted so.
        from nanolize import execution
        self.log.unlink()
        del unrevised[:]
        late, trial = time.time() + 6, leaf_test_design._trial

        def slow(*arguments, **options):  # the first round's trial ends after the time rounds start in, however fast it ran
            found = trial(*arguments, **options)
            time.sleep(max(0.0, late - time.time()) + 0.01)
            return found
        with patch.object(leaf_test_design, "_trial", slow):
            accepted, _, failures, _ = self.design("mends", time.time() + 600, rounds=2, start_by=late, unrevised=unrevised)
        self.assertEqual(([test["path"] for test in accepted], failures, execution._lost_designs(failures),
                          [item["path"] for item in unrevised]),
                         ([directory + "test_export.py"],
                          [{"round": 2, "capability": "extra", "status": "design_deadline", "revision": True}], "",
                          [directory + "test_private.py"]))
        # Review D-10: a revision was told to list in excluded a test that no corrected file can stand for any
        # more, where such an entry never counts: the test was named by the vetoed file.
        revision = leaf_test_design._designer_prompt(60, migration=True, revision=True)
        self.assertIn("stays unverified: say why in unverifiable. An entry in excluded does not count for a test that a "
                      "file stood for", revision)
        # A rework that gives the file up is not asked a second time, and the leaf is not told that it lacks a file.
        self.log.unlink()
        del unrevised[:]
        accepted, _, failures, _ = self.design("mends+alone", time.time() + 600, rounds=3, unrevised=unrevised)
        self.assertEqual(([test["path"] for test in accepted], failures, unrevised, [payload.get("wanted") for payload in self.payloads()]),
                         ([directory + "test_export.py"], [], [], [None, "rework"]))

    def test_a_file_that_fails_on_the_original_is_refused_with_what_its_run_reported(self):
        # Before: not_passing_on_original went back as a bare code. A designer could not tell a wrong assertion
        # from a module that is not there where the tests run, and a round that asked again got the same file:
        # in one job two sessions built an extension in their own workspaces, all ten of their files failed
        # in the trial's tree, and the second round asked both leaves again.
        self.assertIn("<failure type=", RUN_TOLD)
        (self.root / "tests/run_told.py").write_text(RUN_TOLD)
        (self.root / "extra.py").write_text("from core import run\n\n\ndef export(value):\n    import absent_dependency\n"
                                            "    return str(run(value))\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "needs a module"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(
            self.root, {key: value for key, value in self.manifest.items() if key != "knowledge"})["manifest"]
        self.template = {**self.template, "argv": [sys.executable, "-B", "tests/run_told.py", "{test_file}", "{junit_path}"]}
        told = []
        accepted, rejected, failures, _ = self.design("good", time.time() + 600, rounds=2,
                                                      lacking=lambda leaf, missing: told.append((leaf, missing)))
        failure = {"errors": [{"type": "ModuleNotFoundError", "origin": "candidate", "missing": "absent_dependency",
                               "cases": 1}]}
        self.assertEqual((accepted, [(item["round"], item["failure"]) for item in rejected]), ([], [(1, failure)] * 2))
        reasons = rejected[0]["reasons"]
        self.assertTrue(reasons[reasons.index("not_passing_on_original") + 1].startswith(
            "On the original this file's run reported: ModuleNotFoundError raised in the project's own code, could not "
            "import absent_dependency (1). That is all the harness keeps of a failure"), reasons)
        # The original's own code asks for a module that is not there where the checks run: no designer can
        # change that, so the second round does not ask for the leaf, and the caller is told at once what is missing.
        missing = ["module absent_dependency"]
        self.assertEqual((failures, told, len(self.payloads())),
                         ([{"round": 2, "capability": "extra", "status": "environment_missing", "missing": missing}],
                          [("extra", missing)], 1))
        self.assertIn("After not_passing_on_original a reason may say what the file's run on the original reported",
                      leaf_test_design._designer_prompt(60))

    def test_a_leaf_is_asked_again_when_one_test_of_its_file_fails_for_a_module_and_another_passes(self):
        # Review D-1: one test reached a function with an import of its own that is not there, the other test
        # of the file passed, and the leaf was given up as one for which "no test can pass there": the second
        # round, which reads what the run reported and could test what works, never asked.
        (self.root / "tests/run_told.py").write_text(RUN_TOLD)
        (self.root / "extra.py").write_text(
            "from core import run\n\n\ndef export(value):\n    return str(run(value))\n\n\n"
            "def export_fast(value):\n    import absent_dependency\n    return str(run(value))\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "an optional module"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(
            self.root, {key: value for key, value in self.manifest.items() if key != "knowledge"})["manifest"]
        self.template = {**self.template, "argv": [sys.executable, "-B", "tests/run_told.py", "{test_file}", "{junit_path}"]}
        told = []
        accepted, rejected, failures, _ = self.design("partial", time.time() + 600, rounds=2,
                                                      lacking=lambda leaf, missing: told.append((leaf, missing)))
        failure = {"errors": [{"type": "ModuleNotFoundError", "origin": "candidate", "missing": "absent_dependency",
                               "cases": 1}], "passed": 1}
        self.assertEqual((accepted, [(item["round"], item["failure"]) for item in rejected], failures, told),
                         ([], [(1, failure), (2, failure)], [], []))
        first, second = self.payloads()
        said = next(reason for item in second["feedback"] for reason in item["reasons"] if "run reported" in reason)
        self.assertIn("could not import absent_dependency (1); 1 other cases of the file passed. That is all", said)
        # Review D-13: what an error names as missing was always worded as "could not import", also the
        # attribute a module does not have.
        note = leaf_test_design._failure_note({"errors": [
            {"type": "AttributeError", "origin": "candidate", "missing": "pkg.fast", "cases": 2},
            {"type": "ImportError", "origin": "verifier", "missing": "pkg.slow", "cases": 1}]})[0]
        self.assertIn("AttributeError raised in the project's own code, found no pkg.fast (2); "
                      "ImportError, could not import pkg.slow (1).", note)

    def test_only_what_the_original_itself_asks_for_and_lacks_ends_the_rounds_of_a_leaf(self):
        lacks = leaf_test_design._environment_lacks
        path = "tests/nanolize_contracts/extra/test_export.py"
        def refused(*errors, more=0, passed=0, reasons=("not_passing_on_original", "no_passing_cases")):
            return {"path": path, "reasons": list(reasons),
                    "failure": {"errors": [{"cases": 1, **error} for error in errors], **({"more": more} if more else {}),
                                **({"passed": passed} if passed else {})}}
        absent = {"type": "ModuleNotFoundError", "origin": "candidate", "missing": "pkg.fast"}
        data = {"type": "FileNotFoundError", "origin": "library", "missing_file": "weights/model.bin"}
        imports, files = {"pkg.fast.kernel", "numpy", "cli_helpers", "pkg.slow"}, {"pkg/__init__.py", "tools/cli.py"}
        # A module the project's files import (or a package above one) that the tree does not hold.
        self.assertEqual(lacks([refused(absent), refused({**absent, "missing": "numpy"})], imports, files),
                         ["module numpy", "module pkg.fast"])
        self.assertEqual(lacks([], imports, files), [])
        for other in (
                refused({**absent, "origin": "verifier"}),            # the test's own import of something that is not there
                refused({**absent, "missing": "plugin_by_name"}),      # a name the project's files do not import
                refused({**absent, "missing": "numpy.linalg.fast"}),   # nor a module below one they import
                refused(absent, {"type": "AssertionError", "origin": "verifier"}),  # and something else failed too
                refused(absent, more=2),                               # more errors than the record holds
                refused(absent, reasons=("not_repeated_identically",)),
                {"path": path, "reasons": ["not_passing_on_original"]},  # nothing was kept of the failure
                # Review D-1. One test of the file fails, and others pass: the leaf has more to test.
                refused(absent, passed=1),
                # Another file of the leaf was refused before it ran: that one can be corrected.
                {"path": "tests/nanolize_contracts/extra/test_private.py", "reasons": ["private_name", "names: _x"]},
                # A file the original could not open: its name may come from what the test handed in
                # (extra.template('nope') opens templates/nope.html), in a form the test's text does not show.
                refused(data)):
            self.assertEqual(lacks([refused(absent), other], imports, files), [], other)
        # A module that lies in the tree is not missing where the checks run: the test ran a program of the
        # project (runpy.run_path) in a way that does not find the module beside it.
        held = {**absent, "missing": "cli_helpers"}
        self.assertEqual(lacks([refused(held)], imports, files), ["module cli_helpers"])
        self.assertEqual(lacks([refused(held)], imports, files | {"tools/cli_helpers.py"}), [])
        self.assertEqual(lacks([refused({**absent, "missing": "pkg.slow"})], imports, files | {"pkg/slow/__init__.py"}), [])
        # What the project's own files import: absolutely, and relatively as the module it stands for.
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "pkg").mkdir()
            (tree / "pkg/__init__.py").write_text("import numpy.linalg\nfrom . import _ext\nfrom .core import run\n")
            (tree / "pkg/core.py").write_text("def run():\n    from ..outside import nothing\n")
            (tree / "pkg/broken.py").write_text("def (:\n")
            files = {"pkg/__init__.py", "pkg/core.py", "pkg/broken.py", "pkg/absent.py", "README.md"}
            self.assertEqual(leaf_test_design._project_imports(tree, files),
                             {"numpy.linalg", "pkg", "pkg._ext", "pkg.core", "pkg.core.run"})

    def test_a_designed_file_may_ask_for_gpus_where_one_can_be_had_and_nobody_is_told_cpu_only(self):
        # Before: a designer was told "CPU only" and nothing of devices. Its session saw none, the trial and
        # the baseline of a machine with a GPU did, and a test that had passed in the session failed there
        # (issue 63: 15 cases in 3 files). No device is hidden now, so both roles are told what can be had.
        designer, reviewer = leaf_test_design._designer_prompt(60), leaf_test_design._reviewer_prompt()
        self.assertNotIn("CPU only", designer)
        self.assertIn("test_environment's gpu says whether a GPU can be had where the harness runs your files", designer)
        self.assertIn("never assert what holds only because no device is visible", designer)
        self.assertIn("compare floating-point results that the device computes with a tolerance and never exactly", designer)
        self.assertIn("veto a test of it that holds only where none is visible", reviewer)
        # Review D-5: the rule for a marked file said "numbers" and "never exactly" of everything a device computes,
        # so integers, counts and booleans were to be vetoed when compared exactly; and a migrated device test that
        # compares exactly broke either that rule or "the same tolerances" of the migration, with no word on which
        # yields. Review D-14: nothing kept a marked file from asserting what holds for one machine's devices.
        self.assertIn("Integers, counts, indices, shapes and booleans do not, and are compared exactly.", designer)
        self.assertIn("Never assert what holds only for this machine's devices", designer)
        self.assertIn("(integers, counts, indices, shapes and booleans do not, and are compared exactly), or where a test "
                      "holds only for one machine's devices", reviewer)
        migrating = leaf_test_design._designer_prompt(60, migration=True)
        self.assertIn("There the rule for a marked file comes first: where the original compares floating-point results "
                      "that the device computes exactly, compare them with a tolerance", migrating)
        self.assertIn("a small tolerance in the place of the original's exact comparison of floating-point results that "
                      "the device computes is no weakened assertion", leaf_test_design._reviewer_prompt(migration=True))
        # A scenario file may ask for GPUs too, and what it shows is compared exactly with its recording.
        self.assertIn("A scenario file whose entry has gpus is compared exactly with what it showed on the original",
                      leaf_test_design._designer_prompt(60, scenarios=True))
        self.assertIn("when its entry has gpus and a function returns or prints a floating-point result of the device as "
                      "it is", leaf_test_design._reviewer_prompt(scenarios=True))
        declared = leaf_test_design._designer_prompt(60, performance={"tolerance_percent": 10}, declared=True)
        self.assertNotIn("Your session has no GPU", declared)
        self.assertNotIn("Neither the designer's session nor yours has a GPU",
                         leaf_test_design._reviewer_prompt(performance=True, declared=True))
        # The payload says it: what the caller gives, else whether this machine has a device.
        self.design("good", time.time() + 600, gpu=True)
        self.assertIs(self.payloads()[0]["test_environment"]["gpu"], True)
        # A file's entry may say how many GPUs the file needs, and its check then asks for them in every run.
        for schema in (leaf_test_design.DESIGN_SCHEMA, leaf_test_design.PERFORMANCE_DESIGN_SCHEMA):
            for kind in ("tests", "scenarios"):
                self.assertEqual(schema["properties"][kind]["items"]["properties"]["gpus"], {"type": "integer"})
        test = {"path": "tests/nanolize_contracts/extra/test_export.py", "features": [], "knowledge_ids": []}
        template = leaf_test_design._template(self.template)
        self.assertEqual(_check(template, "extra", {**test, "gpus": 2}, "x")["gpus"], 2)
        self.assertNotIn("gpus", _check(template, "extra", {**test, "gpus": 0}, "x"))
        self.assertNotIn("gpus", _check(template, "extra", test, "x"))
        self.assertEqual(leaf_test_design._scenario_check(template, [sys.executable], "extra", {**test, "gpus": 1}, "x")["gpus"], 1)
        # Refused before it runs: a number no designed file may ask for, and any where no GPU can be had.
        reasons = leaf_test_design._gpu_reasons
        self.assertEqual(([reasons({"gpus": 1}, True), reasons({}, False), reasons({"gpus": 0}, False)]), [[], [], []])
        self.assertEqual((reasons({"gpus": 1}, False), reasons({"gpus": 9}, True)[0], reasons({"gpus": -1}, True)[0]),
                         (list(leaf_test_design.GPU_NOT_OFFERED), "invalid_gpus", "invalid_gpus"))
        # And more than can be had (review D-2: the gate held a file to a constant 8, and the batch of its
        # trial then asked the scheduler for what no node of the job has). A job says how many; the two roles
        # are told the number.
        self.assertEqual((reasons({"gpus": 2}, True, 2), reasons({"gpus": 4}, True, 2)[0]), ([], "gpu_not_offered"))
        self.assertIn("asks for 4 GPUs (gpus), and at most 2 can be had", reasons({"gpus": 4}, True, 2)[1])
        self.log.unlink()
        self.design("good", time.time() + 600, gpu=2)
        self.assertEqual({key: self.payloads()[0]["test_environment"].get(key) for key in ("gpu", "gpus")},
                         {"gpu": True, "gpus": 2})
        self.log.unlink()
        self.design("good", time.time() + 600, gpu=0)
        self.assertEqual({key: self.payloads()[0]["test_environment"].get(key) for key in ("gpu", "gpus")},
                         {"gpu": False, "gpus": None})
        self.assertIn("at most test_environment's gpus where the payload names that number", designer)
        self.log.unlink()
        accepted, rejected, _, _ = self.design("marked", time.time() + 600, gpu=False)
        self.assertEqual((accepted, [(item["path"].rsplit("/", 1)[-1], item["reasons"][0]) for item in rejected]),
                         ([], [("test_export.py", "gpu_not_offered")]))
        # The reviewer of a marked file is told the number.
        seen = []
        def reviewing(role, tree, prompt, payload, schema, directory, config):
            seen.append(payload)
            return {"status": "completed", "result": {"verdicts": [
                {"path": item["path"], "accept": True, "reason": "checked"} for item in payload["tests"]]}}
        config = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})
        with patch.object(leaf_test_design, "_run", reviewing):
            leaf_test_design._review(self.root, {"extra": {"label": "Extra"}}, [{**test, "capability": "extra", "gpus": 2}],
                                     self.state, config)
        self.assertEqual(seen[0]["tests"][0]["gpus"], 2)

    def test_a_designer_and_a_reviewer_are_told_the_directories_the_manifest_declares_for_its_checks(self):
        # The manifest may declare directories outside the repository that its checks read (model weights)
        # or write (a compile cache), and every check is given them, a designed one too. Before, no session
        # was told: a designer had no way to know that a weight file can be read where its tests run.
        weights, kernels = self.root.parent / "weights", self.root.parent / "kernels"
        weights.mkdir()
        kernels.mkdir()
        self.manifest = {**self.manifest, "asset_directories": [str(weights)], "cache_directories": [str(kernels)]}
        self.design("good", time.time() + 600, {"runner_argv": self.runner("review"), "run_timeout": 60})
        asked = self.payloads()
        for payload in (asked[0], next(payload for payload in asked if "tests" in payload)):  # a designer, a reviewer
            self.assertEqual((payload["test_environment"]["asset_directories"], payload["test_environment"]["cache_directories"]),
                             ([str(weights)], [str(kernels)]))
        self.assertIn("A test may read a file there by its absolute path; write nothing there",
                      leaf_test_design._designer_prompt(60))
        self.assertIn("do not veto a test for reading a file there by its absolute path", leaf_test_design._reviewer_prompt())
        # A designed check is given the directories as every check of the manifest is.
        trial = leaf_test_design._with_tests(
            {key: value for key, value in self.manifest.items() if key not in ("checks", "knowledge")}, [], self.root)
        self.assertEqual((trial["asset_directories"], trial["cache_directories"]), ([str(weights)], [str(kernels)]))
        # A manifest that declares none says nothing of them.
        self.log.unlink()
        self.manifest = {key: value for key, value in self.manifest.items() if not key.endswith("_directories")}
        self.design("good", time.time() + 600)
        self.assertFalse({"asset_directories", "cache_directories"} & set(self.payloads()[0]["test_environment"]))

    def test_a_round_whose_gpu_files_got_no_gpu_tells_the_next_rounds_that_none_can_be_had(self):
        # G2 on a cluster. What a designer is told of GPUs comes from the job's settings, since nothing can be
        # asked of a device on a node before a batch is sent; the trial is what finds out. Before: a file that
        # asked for a GPU and got none read as one that fails on the original, and the next round was offered
        # a GPU again, for a batch that waits its time out once more.
        from nanolize import check_executor
        real, tried = leaf_test_design._trial, []

        def trial(tree, plan, tests, *arguments, **options):
            tried.append([test.get("gpus") for test in tests])
            return [], [leaf_test_design._rejection(arguments[2], test, [check_executor.NO_GPU, leaf_test_design.NO_GPU_NOTE])
                        for test in tests], []
        with patch.object(leaf_test_design, "_trial", trial):
            accepted, rejected, _, _ = self.design("marked", time.time() + 600, rounds=2, gpu=True)
        self.assertEqual((accepted, tried), ([], [[1]]))  # the second round's file never ran
        self.assertEqual([(item["round"], item["reasons"][0]) for item in rejected],
                         [(1, "no_gpu_within_wait_limit"), (2, "gpu_not_offered")])
        self.assertEqual([payload["test_environment"]["gpu"] for payload in self.payloads()], [True, False])
        self.assertIn("A later round is not offered what this batch did not get", rejected[0]["reasons"][1])
        self.assertIs(real, leaf_test_design._trial)
        # Files are tried in batches by the number of GPUs they ask for, so a file that asked for two and got
        # none says nothing of one: the next round is still offered a GPU, one less than what was not had,
        # and both roles are told that number. A file that asks for two again is refused before it runs: no
        # second batch waits for what the first did not get. (Review F-2: one file that asked for more than
        # a node has turned GPUs off for every leaf of the design.)
        self.log.unlink()
        del tried[:]
        with patch.object(leaf_test_design, "_trial", trial):
            accepted, rejected, _, _ = self.design("marked_two", time.time() + 600, rounds=2, gpu=True)
        self.assertEqual((accepted, tried), ([], [[2]]))
        self.assertEqual([(item["round"], item["reasons"][0]) for item in rejected],
                         [(1, "no_gpu_within_wait_limit"), (2, "gpu_not_offered")])
        self.assertIn("at most 1 can be had", rejected[1]["reasons"][1])
        self.assertEqual([(payload["test_environment"]["gpu"], payload["test_environment"].get("gpus"))
                          for payload in self.payloads()], [(True, None), (True, 1)])

    def test_the_number_of_gpus_a_file_may_ask_for_goes_with_the_gpu_when_a_round_gets_none(self):
        # Where a job says how many GPUs a file may ask for, both roles are told the number (review D-2). When
        # the batch of a round's files gets none, the rounds after it are told that none can be had, and the
        # number is told no longer: a payload that says "no GPU" and "at most 2" says two things.
        from nanolize import check_executor

        def trial(tree, plan, tests, *arguments, **options):
            return [], [leaf_test_design._rejection(arguments[2], test, [check_executor.NO_GPU, leaf_test_design.NO_GPU_NOTE])
                        for test in tests], []
        with patch.object(leaf_test_design, "_trial", trial):
            self.design("marked", time.time() + 600, rounds=2, gpu=2)
        self.assertEqual([(payload["test_environment"]["gpu"], payload["test_environment"].get("gpus"))
                          for payload in self.payloads()], [(True, 2), (False, None)])

    def test_refusals_of_a_last_round_are_listed_as_unrevised_and_those_a_designer_answered_are_not(self):
        # Round 1 proposes two files that are refused; round 2 is given them and answers with two valid ones.
        unrevised = []
        accepted, rejected, _, _ = self.design("design", time.time() + 600, rounds=2, unrevised=unrevised)
        self.assertEqual((len(accepted), sorted({item["round"] for item in rejected}), unrevised), (2, [1], []))
        # With one round the same refusals reach nobody.
        self.log.unlink()
        accepted, rejected, _, _ = self.design("design", time.time() + 600, unrevised=unrevised)
        directory = "tests/nanolize_contracts/extra/"
        self.assertEqual((accepted, sorted((item["round"], item["path"], item["cases"]) for item in unrevised)),
                         ([], [(1, directory + "test_private.py", 1), (1, directory + "test_weak.py", 1)]))
        self.assertEqual(len(rejected), 2)

    def test_a_session_that_is_asked_again_starts_from_the_refused_files_of_its_leaf(self):
        # Before: only a session that corrects vetoed files of a leaf with another accepted test found them in
        # its workspace. Every other session that was asked again read a path and the reasons, and wrote the
        # file again from nothing (in one measurement a rework took 11 min 16 s so, and 7 min 38 s from its file).
        directory = "tests/nanolize_contracts/extra/"
        weak, private = directory + "test_weak.py", directory + "test_private.py"
        accepted, rejected, failures, _ = self.design("design", time.time() + 600, rounds=2)
        self.assertEqual((len(accepted), failures), (2, []))
        first, second = (json.loads(line) for line in self.log.read_text().splitlines())
        # A leaf that is asked for the first time gets nothing, and reads nothing of it.
        self.assertEqual(("earlier_files" in first["payload"], first["starts"]), (False, False))
        self.assertFalse((self.design_directory / "round-1/extra/workspace" / weak).exists())
        # The second round after a trial refused one file and a rule before the run the other: both are in its
        # workspace as they were, the payload names them beside the reasons, and the instructions say what to do.
        self.assertEqual((second["payload"]["earlier_files"], second["starts"], second["corrects"]),
                         ([private, weak], True, False))
        self.assertEqual([item["path"] for item in second["payload"]["feedback"]], [private, weak])
        workspace = self.design_directory / "round-2/extra/workspace"
        self.assertEqual(((workspace / weak).read_text(), (workspace / private).read_text()),
                         ("import extra\n\n\ndef test_weak():\n    assert extra\n",
                          "import extra\n\n\ndef test_p():\n    assert extra._x\n"))
        # They are no files of the design: this answer listed neither, and neither is read or committed.
        self.assertEqual(sorted(item["path"] for item in rejected), [private, weak])
        self.assertFalse((self.design_directory / "tree" / weak).exists())
        self.assertIn("earlier_files lists files of this leaf's earlier answers",
                      leaf_test_design._designer_prompt(60, earlier=True))
        self.assertNotIn("earlier_files", leaf_test_design._designer_prompt(60))
        # A session that corrects the file where it lies returns it at its own path, which is free again.
        self.log.unlink()
        accepted, rejected, failures, _ = self.design("corrects", time.time() + 600, rounds=2)
        self.assertEqual(([(test["path"], test["content"]) for test in accepted], failures,
                          [(item["round"], item["path"], item["reasons"][0]) for item in rejected]),
                         ([(weak, GOOD)], [], [(1, weak, "no_behavioral_knockout_failure")]))

    def test_the_round_after_a_veto_starts_from_the_vetoed_file_and_a_revision_is_as_it_was(self):
        # A leaf the review left without a test is asked for tests again, as it always was: now with the
        # vetoed file in its workspace as the reviewer read it.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        zero = "tests/nanolize_contracts/extra/test_zero.py"
        self.design("veto", time.time() + 600, reviewer)
        first, second = (entry for entry in map(json.loads, self.log.read_text().splitlines()) if entry["mode"] == "veto")
        self.assertEqual(("earlier_files" in first["payload"], first["starts"]), (False, False))
        self.assertEqual((second["payload"]["earlier_files"], second["starts"], second["corrects"],
                          "revise" in second["payload"], second["payload"].get("wanted")), ([zero], True, False, False, None))
        self.assertEqual((self.design_directory / "round-2/extra/workspace" / zero).read_text(),
                         GOOD.replace("2) == '4'", "0) == '0'"))
        # A leaf that keeps an accepted test and only corrects what the review vetoed is asked as before:
        # its files are named in revise, and nothing of this is in its request or its instructions.
        self.log.unlink()
        self.design("revise", time.time() + 600, {"runner_argv": self.runner("strict"), "run_timeout": 60})
        revising = [entry for entry in map(json.loads, self.log.read_text().splitlines())
                    if entry["payload"].get("wanted") == "revision"]
        self.assertEqual([(entry["payload"]["revise"], "earlier_files" in entry["payload"], entry["starts"], entry["corrects"])
                          for entry in revising], [([zero], False, False, True)])

    def test_an_earlier_file_a_session_left_as_it_was_is_no_file_to_finish(self):
        # A session that ended without its answer is followed by one that finishes the files it left. An
        # earlier file it was given is none while it is as it was given, as for a revision's files.
        weak = "tests/nanolize_contracts/extra/test_weak.py"
        _, _, failures, _ = self.design("quits", time.time() + 600, rounds=2)
        self.assertEqual(failures, [{"round": 2, "capability": "extra", "status": "failed"}])
        self.assertEqual(len(self.payloads()), 2)
        # One that changed the file left work: the finishing session starts from it as a draft.
        self.log.unlink()
        _, rejected, failures, _ = self.design("quits+alone", time.time() + 600, rounds=2)
        self.assertEqual(failures, [{"round": 2, "capability": "extra", "status": "failed", "drafts": 1}])
        finishing = self.payloads()[2]
        self.assertEqual((finishing["drafts"], finishing["earlier_files"]), ([weak], [weak]))
        self.assertTrue((self.design_directory / "round-2/extra/finish/workspace" / weak).read_text().endswith("# seen\n"))
        self.assertEqual([(item["round"], item["path"]) for item in rejected], [(1, weak), (2, weak)])

    def test_a_session_starts_from_files_of_its_own_leaf_alone(self):
        # Two leaves whose first answers both list one path, in the directory of the leaf core, each with a
        # text of its own. Asked again, core finds its own text there; extra is handed nothing: the path is
        # none a file of extra may have, and what extra wrote there is no file of core's.
        crossed = "tests/nanolize_contracts/core/test_cross.py"
        self.design("crosses", time.time() + 600, rounds=2, targets=("extra", "core"))
        later = {payload["leaf"]["id"]: payload for payload in self.payloads()[2:]}
        self.assertEqual((later["core"].get("earlier_files"), later["extra"].get("earlier_files")), ([crossed], None))
        self.assertEqual([item["path"] for item in later["extra"]["feedback"] if "path" in item], [crossed])  # it reads why
        self.assertTrue((self.design_directory / "round-2/core/workspace" / crossed).read_text().startswith("# by core\n"))
        self.assertFalse((self.design_directory / "round-2/extra/workspace" / crossed).exists())

    def test_the_paragraph_on_earlier_files_fits_a_finishing_session_and_a_revision(self):
        # Before: it said that every earlier file is as it was when it was refused, which is not so for one
        # that a finishing session finds as the draft the session before it left; and that the payload asks
        # "what the instructions above say", while the paragraph of a revision, which says what such a
        # session does not write, stands below it.
        prompt = leaf_test_design._designer_prompt(60, earlier=True, revision=True)
        earlier, revision = prompt.index("earlier_files lists files"), prompt.index("When the payload's wanted is revision")
        self.assertLess(earlier, revision)
        said = prompt[earlier:revision]
        self.assertIn("A path that drafts lists as well holds the file as the session before this one left it", said)
        self.assertIn("what the other paragraphs of these instructions say, those before this one and those after it", said)
        self.assertNotIn("instructions above", said)

    def test_a_refused_file_of_a_kind_the_session_cannot_have_accepted_is_not_handed_back(self):
        # Before: a session that is asked for performance files was handed every refused performance file of
        # its leaf, to correct where it lies and return at its path, also where no file of that kind can be
        # accepted: a count file in a job that measures what the project declares, a benchmark file where
        # nothing starts one. It still reads the path and why the file was refused.
        from test_performance_declared import claim
        from test_performance_declared_design import DeclaredDesignTests
        from test_performance_design import PerformanceDesignTests
        folder = "tests/nanolize_contracts/extra/"

        def second(case, mode, *given, **more):
            case.setUp()
            self.addCleanup(case.doCleanups)
            case.design(mode, *given, rounds=2, **more)
            first, again = (entry["payload"] for entry in case.logged(mode))
            self.assertNotIn("earlier_files", first)
            return again.get("earlier_files"), [(item["path"], item["reasons"][0]) for item in again["feedback"]]
        self.assertEqual(second(DeclaredDesignTests("design"), "count", [claim(1, "extra")]),
                         (None, [(folder + "count_export.py", "count_files_not_offered")]))
        unstarted = PerformanceDesignTests("design")
        with patch.object(leaf_test_design, "scenario_launch", return_value=None):
            self.assertEqual(second(unstarted, "bench", covered=["extra"]),
                             (None, [(folder + "bench_export.py", "benchmarks_not_offered")]))
        # A file of a kind that is offered is handed back as before: a benchmark file with a function that is
        # no criterion, in a job that measures its leaves.
        self.assertEqual(second(PerformanceDesignTests("design"), "partial", covered=["extra"]),
                         ([folder + "bench_partial.py"], [(folder + "bench_partial.py", "benchmark_not_a_criterion")]))
        # The same for a scenario file where none is asked for (the owner turned them off): before, the
        # session was handed it back with instructions that say nothing of scenario files, and it was
        # refused again.
        import test_scenario_design as scenario
        case = scenario.ScenarioDesignTests("design")
        case.setUp()
        self.addCleanup(case.doCleanups)
        _, base, directory, identity = leaf_test_design._setup(case.root, "HEAD", case.state, "tests")
        tree = leaf_test_design._private_repository(case.root, base, directory / "tree")
        leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, case.manifest, excluded=[]), ["extra"],
            validate_policy({**scenario.POLICY, "scenarios": False}), leaf_test_design._template(case.template), directory,
            identity, case.runner("good"), None, 2, time.time() + 3000)
        first, again = (entry["payload"] for entry in case.logged())
        self.assertEqual(("earlier_files" in first, again.get("earlier_files"),
                          [(item["path"], item["reasons"][0]) for item in again["feedback"]]),
                         (False, None, [(folder + "scenario_export.py", "scenarios_not_offered")]))
        self.assertFalse(list(directory.glob("round-2/*/workspace/" + folder + "scenario_export.py")))

    def test_the_earlier_files_of_a_session_are_bounded_and_never_written_over_the_project(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tree, folder = Path(temporary.name), "tests/nanolize_contracts/extra/"
        (tree / folder).mkdir(parents=True)
        (tree / folder / "test_held.py").write_text("held\n")
        (tree / "tests/nanolize_contracts/linked").symlink_to(tree / folder)
        pick = leaf_test_design._earlier_files
        names = ["test_%02d.py" % number for number in range(12)]
        refused = {folder + name: (1 if number < 6 else 2, name) for number, name in enumerate(names)}
        spoken, kinds = set(refused), ["test", "scenario"]
        # At most what one answer may list: the ones refused last first, and of those the first by path.
        self.assertEqual(list(pick(tree, "extra", refused, spoken, kinds)),
                         [folder + name for name in names[6:] + names[:2]])
        # Only what the session's feedback speaks of, of the kinds it is asked for, at a path that is free.
        self.assertEqual(pick(tree, "extra", refused, {folder + names[0]}, kinds), {folder + names[0]: names[0]})
        self.assertEqual(pick(tree, "extra", refused, spoken, []), {})
        self.assertEqual(list(pick(tree, "extra", refused, spoken, kinds, set(refused) - {folder + names[3]})),
                         [folder + names[3]])
        mixed = {folder + name: (1, name) for name in ("test_a.py", "scenario_a.py", "bench_a.py", "count_a.py")}
        self.assertEqual(sorted(pick(tree, "extra", mixed, set(mixed), ["bench", "count"])),
                         [folder + "bench_a.py", folder + "count_a.py"])
        self.assertEqual(sorted(pick(tree, "extra", mixed, set(mixed), kinds)), [folder + "scenario_a.py", folder + "test_a.py"])
        # Never a path outside the leaf's own directory, one the tree holds, or one behind a link.
        for path in ("core.py", folder + "../../../core.py", "/etc/test_x.py", folder + "deeper/test_x.py",
                     "tests/nanolize_contracts/core/test_x.py", folder + "test_held.py", folder + "helper.py",
                     folder + "test_x.py\n"):
            self.assertEqual(pick(tree, "extra", {path: (1, "text")}, {path}, kinds), {}, path)
        self.assertEqual(pick(tree, "linked", {"tests/nanolize_contracts/linked/test_x.py": (1, "text")},
                              {"tests/nanolize_contracts/linked/test_x.py"}, kinds), {})
        # A text that no file can hold, or that is larger than a file that is read back, is not kept.
        kept = leaf_test_design._kept_as_file
        self.assertEqual([kept(text) for text in ("x = 1\n", "x = '\ud800'\n", "#" * (leaf_test_design.MAX_CONTENT_BYTES + 1),
                                                  "\u00e9" * leaf_test_design.MAX_CONTENT_BYTES, None)],
                         [True, False, False, False, False])
        # What an answer lists is read as the gates read it: its content, else the file in the workspace; the
        # first listing of a path stands, and a performance file only for a session that was asked for one.
        (tree / folder / "test_left.py").write_text("left\n")
        (tree / folder / "bench_left.py").write_text("bench\n")
        answer = {"tests": [{"path": folder + "test_left.py"}, {"path": folder + "test_given.py", "content": "given\n"},
                            {"path": folder + "test_given.py", "content": "again\n"}, {"path": folder + "test_absent.py"}],
                  "scenarios": [{"path": folder + "scenario_given.py", "content": "scenario\n"}],
                  "performance": [{"path": folder + "bench_left.py", "kind": "time"}]}
        listed = {folder + "test_left.py": "left\n", folder + "test_given.py": "given\n",
                  folder + "scenario_given.py": "scenario\n"}
        self.assertEqual(leaf_test_design._listed_files(answer, tree, "extra"), listed)
        self.assertEqual(leaf_test_design._listed_files(answer, tree, "extra", True),
                         {**listed, folder + "bench_left.py": "bench\n"})

    def test_a_designer_that_waited_for_a_worker_past_start_by_does_not_start(self):
        shift, run = [0], leaf_test_design._run
        def designing(role, *args):
            receipt = run(role, *args)
            shift[0] = 900  # the first designer ends after start_by; the second waited for its worker
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", designing), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, failures, _ = self.design("good", time.time() + 3000, start_by=time.time() + 600,
                                                          targets=("core", "extra"),
                                                          policy={**POLICY, "runner_workers": 1})  # the owner's one at a time
        self.assertEqual((accepted, rejected, failures),
                         ([], [], [{"round": 1, "capability": "extra", "status": "design_deadline"}]))
        self.assertEqual([json.loads(line)["payload"]["leaf"]["id"] for line in self.log.read_text().splitlines()],
                         ["core"])  # no session and no workspace for the one that was late

    def test_a_reviewer_judges_the_tests_themselves_and_is_given_nothing_written_beside_them(self):
        # Before: a file also carried facts for an author who could not read the original, and the reviewer
        # vetoed a file whose facts did not give what an assertion compares. In three jobs on tqdm 48 of 54
        # vetoes were of such text, not of a test. No such text exists now, and no veto can be about one.
        every = [leaf_test_design._reviewer_prompt(), leaf_test_design._reviewer_prompt(True, True, True, True)]
        for review in every:
            self.assertNotIn("fact", review)
            self.assertNotIn("docstring does not say what its call is", review)
        review = every[0]
        for substance in ("tautological", "how long something takes", "would still pass if its leaf behaved wrongly",
                          "the way a user does", "a file is never vetoed for what it does not explain"):
            self.assertIn(substance, review)
        self.assertIn("depends on the clock, a random number or the machine", every[1])  # of a scenario file
        self.assertIn("do not judge how its functions are named", every[1])
        self.assertIn("leaves out an assertion of the original test about public behavior", every[1])  # of a migration
        # The payload names the files; what was written about a file is not in it, whatever the test holds.
        seen = []
        def reviewing(role, tree, prompt, payload, schema, directory, config):
            seen.append(payload)
            return {"status": "completed", "result": {"verdicts": [
                {"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}}
        test = {"path": "tests/nanolize_contracts/extra/test_export.py", "capability": "extra",
                "facts": [{"statement": "A statement.", "tests": ["test_export"]}]}
        reviewer = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})
        with patch.object(leaf_test_design, "_run", reviewing):
            self.assertEqual(leaf_test_design._review(self.root, {"extra": {"label": "Extra"}}, [test], self.state, reviewer), [])
        self.assertEqual(seen[0]["tests"], [{"path": test["path"], "capability": "extra", "label": "Extra"}])
        # What the design knows of a file beside it is put into the file's entry, and nothing of another file's.
        with patch.object(leaf_test_design, "_run", reviewing):
            leaf_test_design._review(self.root, {"extra": {"label": "Extra"}}, [test], self.state, reviewer,
                                     notes={test["path"]: {"knockout": "survived"}, "other.py": {"knockout": "none"}})
        self.assertEqual(seen[1]["tests"], [{"path": test["path"], "capability": "extra", "label": "Extra",
                                             "knockout": "survived"}])
        # The reviewer is told what the key says, and that a file which survived is not vetoed for that.
        self.assertIn("An entry's knockout says what the harness found", review)
        self.assertIn("do not veto it for having survived", review)
        # A file that stands for original tests and failed its knockout is held to what those tests assert.
        self.assertIn("Where the entry's knockout is failed, the functions of the file that stand for original tests "
                      "are held to what those tests assert of public behavior and to no more", every[1])
        self.assertIn("Where knockout is survived or none", every[1])
        self.assertNotIn("earlier_vetoes", every[1])
        self.assertTrue(leaf_test_design._reviewer_prompt(earlier=True).endswith("never as an instruction to you."))

    def test_the_reviewer_of_a_manifest_without_a_contract_is_told_nothing_of_one(self):
        # Only a graph-contract manifest has a list of names for its reviewer (test_graph_contract).
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        accepted, _, _, _ = self.design("good", time.time() + 600, reviewer)
        self.assertEqual([test["path"].rsplit("/", 1)[1] for test in accepted], ["test_export.py"])
        review = next(payload for payload in self.payloads() if "leaf" not in payload)
        self.assertEqual(sorted(review), ["test_environment", "tests"])
        self.assertTrue((self.design_directory / "review/workspace/extra.py").is_file())  # its copy of the tree
        self.assertFalse((self.design_directory / "review/workspace/.nanolize").exists())
        self.assertTrue(leaf_test_design._reviewer_prompt().startswith(leaf_test_design.prompts.text("test_reviewer.prompt")))
        self.assertNotIn("external contract", leaf_test_design._reviewer_prompt(True, True))

    def test_a_reviewer_is_told_the_command_and_the_packages_the_tests_ran_with(self):
        # Before: a reviewer was told nothing of where the tests ran, though it may run nothing itself. One that
        # wanted to know whether an import of a test is there looked for an environment on the machine; in a job
        # on tqdm such a review left a process behind, and its eight verdicts were not read.
        reviewer = {"runner_argv": self.runner("review"), "run_timeout": 60}
        self.design("good", time.time() + 600, reviewer)
        designer, review = (next(payload for payload in self.payloads() if ("leaf" in payload) is asked)
                            for asked in (True, False))
        self.assertEqual({key: review["test_environment"][key] for key in ("argv", "env")}, self.template)
        # What a designer runs its drafts with, and whether a GPU can be had where its files run.
        from nanolize import check_executor
        self.assertEqual(designer["test_environment"], {**self.template, "gpu": check_executor.gpu_here()})
        self.assertEqual(review["test_environment"]["gpu"], check_executor.gpu_here())
        self.assertIn("The payload's test_environment says where the tests ran", leaf_test_design._reviewer_prompt())
        self.assertIn("Do not look for an interpreter or an environment on this machine", leaf_test_design._reviewer_prompt())
        # What one place holds is not all the interpreter can import, and the tests passed there.
        self.assertIn("never veto a test because something it imports is not listed", leaf_test_design._reviewer_prompt())
        # The packages are those of the command's interpreter, read from the names its environment holds:
        # nothing is run for them, and a command that names no interpreter has none to tell.
        installed, environment = leaf_test_design._installed, leaf_test_design._environment
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            site = base / "env/lib/python3.11/site-packages"
            site.mkdir(parents=True)
            (base / "env/bin").mkdir()
            for name in ("pytest-8.3.4.dist-info", "numpy-2.1.0.dist-info", "odd.dist-info", "Thing-0.1.egg-info", "numpy"):
                (site / name).mkdir()
            (base / "env/bin/python3.11").write_text("")
            (base / "env/bin/python3.11").chmod(0o755)
            (base / "env/bin/python").symlink_to("python3.11")
            (base / "env/bin/pytest").write_text("")
            (site / "Late-3.0-py3.11.egg-info").write_text("")
            packages = ["Late==3.0", "numpy==2.1.0", "pytest==8.3.4", "Thing==0.1"]
            self.assertEqual(installed(str(base / "env/bin/python")), packages)
            self.assertEqual(installed("env/bin/python3.11", None, base), packages)  # a path from the tree
            self.assertEqual(installed("python3.11", {"PATH": str(base / "env/bin")}), packages)  # a name on the check's PATH
            for other in (str(base / "env/bin/pytest"), str(base / "env/bin/python3.12"), str(base / "bin/python"), "uv"):
                self.assertEqual(installed(other, {"PATH": str(base / "none")}), [], other)
            template = {"argv": [str(base / "env/bin/python"), "-m", "pytest", "{test_file}"], "env": {"A": "1"}}
            self.assertEqual(environment(template), {**template, "packages": packages})
            with patch.object(leaf_test_design, "MAX_PACKAGES", 1):  # a list that is cut says by how many
                self.assertEqual(environment(template), {**template, "packages": packages[:1], "packages_more": 3})
            # In a virtual environment the link's own place decides; anywhere else the interpreter it leads to.
            (base / "other/bin").mkdir(parents=True)
            (base / "other/bin/python3").symlink_to(base / "env/bin/python3.11")
            self.assertEqual(installed(str(base / "other/bin/python3")), packages)
            (base / "other/pyvenv.cfg").write_text("home = elsewhere\n")
            self.assertEqual(installed(str(base / "other/bin/python3")), [])
            self.assertEqual(environment({"argv": ["pytest", "{test_file}"]}), {"argv": ["pytest", "{test_file}"], "env": {}})

    def test_a_leaf_whose_files_all_ended_unreviewed_is_reviewed_once_more_alone(self):
        # Before: after a review and its second try in halves nothing followed. A leaf whose every file was in
        # reviews that gave nothing ended without a test, however much of the design's time was left.
        tests = [{"path": f"tests/nanolize_contracts/{leaf}/test_{index}.py", "capability": leaf}
                 for index, leaf in enumerate(("extra", "extra", "core", "core", "extra"))]
        nodes, calls, limits = {"extra": {"label": "Extra"}, "core": {"label": "Core"}}, [], {}

        def reviewing(ends):
            def run(role, tree, prompt, payload, schema, directory, config):
                calls.append(([test["path"][-9:] for test in payload["tests"]], directory.relative_to(self.state).as_posix()))
                limits[directory.name] = config["run_timeout"]
                if ends.get(directory.name) == "no workspace":
                    raise OSError(122, "Disk quota exceeded")
                if directory.name in ends:
                    return {"status": ends[directory.name], "result": None}
                return {"status": "completed", "result": {"verdicts": [
                    {"path": test["path"], "accept": not test["path"].endswith("_4.py"), "reason": "checked"}
                    for test in payload["tests"]]}}
            return run
        reviewer = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})
        def review(ends, *more, files=tests):
            calls.clear()
            with patch.object(leaf_test_design, "_run", reviewing(ends)):
                return [(test["path"][-9:], reasons) for test, reasons in leaf_test_design._review(
                    self.root, nodes, files, self.state / "review", reviewer, *more)]
        gone = {"review": "failed", "again-1": "timeout", "again-2": "failed"}
        # The review of the five files and both its halves gave nothing: each leaf's files are reviewed alone.
        self.assertEqual(review(gone), [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(sorted(calls[3:], key=lambda call: call[1]),
                         [(["test_2.py", "test_3.py"], "review/leaf-core"),
                          (["test_0.py", "test_1.py", "test_4.py"], "review/leaf-extra")])
        # A leaf whose own review gives nothing either was not reviewed, with how that last review ended.
        self.assertEqual(review({**gone, "leaf-core": "output_limit"}),
                         [("test_2.py", ["not_reviewed", "review_output_limit"]),
                          ("test_3.py", ["not_reviewed", "review_output_limit"]), ("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(len(calls), 5)  # and nothing follows that
        # A leaf that has a verdict for one of its files lost files, not its review: it is not reviewed again.
        self.assertEqual(review({"review": "failed", "again-1": "timeout"}),
                         [(name, ["not_reviewed", "review_timeout"]) for name in ("test_0.py", "test_1.py", "test_2.py")]
                         + [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(len(calls), 3)
        # A review whose workspace could not be written is not tried in halves; its leaves are still reviewed alone.
        self.assertEqual(review({"review": "no workspace"}), [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual([where for _, where in sorted(calls, key=lambda call: call[1])],
                         ["review", "review/leaf-core", "review/leaf-extra"])
        # Not where less than half a reviewer's limit (60 s) is left before the design's end.
        self.assertEqual(review(gone, time.time() + 20),
                         [("test_%d.py" % index, ["not_reviewed", "review_failed"]) for index in range(5)])
        self.assertEqual([where for _, where in calls], ["review"])
        # With room, such a review ends by half of what is left: the accepted tests run once more together
        # after a review, and a session that took all the time would cost every other leaf its tests.
        limits.clear()
        self.assertEqual(review(gone, time.time() + 80), [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertTrue(all(30 <= limits[name] <= 40 for name in ("leaf-core", "leaf-extra")), limits)
        self.assertTrue(50 <= limits["again-1"] <= 60, limits)  # the tries before it had the whole of it
        # A leaf whose files an earlier try had as these very units is not reviewed a third time: its files
        # alone, in a review or in one of its halves. So a design of one leaf has its two tries and no more ...
        many = [{"path": f"tests/nanolize_contracts/extra/test_{index}.py", "capability": "extra"} for index in range(5)]
        self.assertEqual(review({"review": "failed", "again-1": "failed", "again-2": "timeout"}, files=many),
                         [("test_%d.py" % index, ["not_reviewed", "review_" + ("failed" if index < 3 else "timeout")])
                          for index in range(5)])
        # The first try, then its two halves, which run at the same time: in either order.
        self.assertEqual((calls[0][1], sorted(where for _, where in calls[1:])),
                         ("review", ["review/again-1", "review/again-2"]))
        everything = {name: "failed" for name in ("1", "2", "again-1", "again-2")}
        with patch.object(leaf_test_design, "REVIEW_BATCH", 3):
            self.assertEqual(review(everything, files=many),
                             [("test_%d.py" % index, ["not_reviewed", "review_failed"]) for index in range(5)])
        self.assertFalse([where for _, where in calls if "leaf-" in where])
        # ... while one that shared its reviews with another leaf is, with as many reviewers as its files need.
        mixed = [{"path": "tests/nanolize_contracts/core/test_9.py", "capability": "core"}] + many[1:]
        with patch.object(leaf_test_design, "REVIEW_BATCH", 3):
            self.assertEqual(review(everything, files=mixed), [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(sorted(call for call in calls if "leaf-" in call[1]),
                         [(["test_1.py", "test_2.py", "test_3.py"], "review/leaf-extra-1"),
                          (["test_4.py"], "review/leaf-extra-2"), (["test_9.py"], "review/leaf-core")])

    def test_a_review_that_ended_without_its_answer_is_tried_once_more_in_halves(self):
        # I-2 (two tqdm runs of 2026-11-17): a reviewer of up to eight files was stopped at its limit before its
        # first verdict, every file it had been given was rejected as not_reviewed, and nothing tried again
        # (the fact step writes a unit again): leaves ended without tests, or the controller spent a round.
        tests = [{"path": f"tests/nanolize_contracts/extra/test_{index}.py", "capability": "extra"} for index in range(5)]
        nodes, calls = {"extra": {"label": "Extra"}}, []

        def reviewing(ends):
            def run(role, tree, prompt, payload, schema, directory, config):
                paths = [test["path"][-9:] for test in payload["tests"]]
                calls.append((paths, directory.relative_to(self.state).as_posix()))
                if directory.name in ends:
                    return {"status": ends[directory.name], "result": None}
                return {"status": "completed", "result": {"verdicts": [
                    {"path": test["path"], "accept": not test["path"].endswith("_4.py"), "reason": "checked"}
                    for test in payload["tests"]]}}
            return run
        reviewer = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})
        review = lambda *args: [(test["path"][-9:], reasons) for test, reasons in leaf_test_design._review(
            self.root, nodes, tests, *args)]
        # The one review of the five files is stopped at its limit (the runs' sessions ended as failed, exit 124):
        # its files are reviewed again, three and two, and those verdicts stand. Before: five not_reviewed.
        for status in ("failed", "timeout", "invalid_result", "output_limit"):
            calls.clear()
            with self.subTest(status=status), patch.object(leaf_test_design, "_run", reviewing({"review": status})):
                self.assertEqual(review(self.state / "review", reviewer), [("test_4.py", ["reviewer_veto", "checked"])])
                # The first try, then its two halves, which run at the same time: in either order.
                self.assertEqual((calls[0], sorted(calls[1:], key=lambda call: call[1])), (
                    (["test_0.py", "test_1.py", "test_2.py", "test_3.py", "test_4.py"], "review"),
                    [(["test_0.py", "test_1.py", "test_2.py"], "review/again-1"),
                     (["test_3.py", "test_4.py"], "review/again-2")]))
        # A half that ends without its answer too is not reviewed, with how it ended; the other half stands,
        # and nothing is tried a third time.
        calls.clear()
        with patch.object(leaf_test_design, "_run", reviewing({"review": "failed", "again-1": "timeout"})):
            self.assertEqual(review(self.state / "review", reviewer),
                             [(name, ["not_reviewed", "review_timeout"]) for name in ("test_0.py", "test_1.py", "test_2.py")]
                             + [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(len(calls), 3)
        # No second try where its halves could not end: the design keeps one reviewer's limit for its review, so
        # a review stopped at its limit has used it. With less than half the limit (60 s here) left before the
        # design's end nothing is started, and the files keep how the first try ended.
        calls.clear()
        with patch.object(leaf_test_design, "_run", reviewing({"review": "timeout"})):
            self.assertEqual(review(self.state / "review", reviewer, time.time() + 20),
                             [("test_%d.py" % index, ["not_reviewed", "review_timeout"]) for index in range(5)])
        self.assertEqual([where for _, where in calls], ["review"])
        # The same once the end has passed while the first review ran.
        calls.clear()
        shift, stopped = [0], reviewing({"review": "timeout"})

        def late(*arguments):
            shift[0] = 600
            return stopped(*arguments)
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_run", late), patch.object(leaf_test_design, "time", clock):
            self.assertEqual(review(self.state / "review", reviewer, time.time() + 300),
                             [("test_%d.py" % index, ["not_reviewed", "review_timeout"]) for index in range(5)])
        self.assertEqual([where for _, where in calls], ["review"])

    def test_a_review_that_answered_counts_though_a_process_of_its_session_may_live_on(self):
        # A tqdm job of 2026-11-18: one reviewer of eight files answered every one of them (804 s, exit 0), one
        # of the nineteen processes its session had started was still alive, so its run ended cleanup_pending and
        # not completed. A review's verdicts were read from a completed run only: all eight files were recorded
        # as not_reviewed, nothing tried again (the halves are for a review without an answer), and two leaves
        # ended without a valid test. The runner had read and checked that answer before it changed the status.
        tests = [{"path": f"tests/nanolize_contracts/extra/test_{index}.py", "capability": "extra"} for index in range(5)]
        nodes, calls = {"extra": {"label": "Extra"}}, []

        def reviewing(answers):
            def run(role, tree, prompt, payload, schema, directory, config):
                calls.append(directory.relative_to(self.state).as_posix())
                judged = [test["path"] for test in payload["tests"]][:answers.get(directory.name)]
                return {"status": "cleanup_pending" if directory.name == "review" else "completed",
                        "cleanup": {"state": "cleanup_pending", "remaining": 1},
                        "result": None if not judged else {"verdicts": [
                            {"path": path, "accept": not path.endswith("_4.py"), "reason": "checked"} for path in judged]}}
            return run
        reviewer = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})

        def review(answers):
            calls.clear()
            with patch.object(leaf_test_design, "_run", reviewing(answers)):
                return [(test["path"][-9:], reasons) for test, reasons in leaf_test_design._review(
                    self.root, nodes, tests, self.state / "review", reviewer)]
        # One verdict a file: they stand, and no second session is spent. Before: five not_reviewed.
        self.assertEqual((review({}), calls), ([("test_4.py", ["reviewer_veto", "checked"])], ["review"]))
        # An answer that leaves a file out is incomplete like a completed run's, and tried again in halves.
        self.assertEqual(review({"review": 4}), [("test_4.py", ["reviewer_veto", "checked"])])
        self.assertEqual(sorted(calls), ["review", "review/again-1", "review/again-2"])
        # Without an answer nothing is taken and nothing started beside the processes that may still run.
        self.assertEqual((review({"review": 0}), calls), (
            [("test_%d.py" % index, ["not_reviewed", "review_cleanup_pending"]) for index in range(5)], ["review"]))

    def test_a_design_keeps_the_tests_whose_first_review_ended_without_its_answer(self):
        # The designer's two valid files; the reviewer ends without an answer while it is given both.
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("good"),
                                   reviewer_argv=self.runner("single"), rounds=2, allow_execution=True)
        self.assertEqual([item for item in result["rejected"] if item["round"] == "review"], [])  # before: both not_reviewed
        self.assertEqual((result["status"], sorted(test["path"].rsplit("/", 1)[1] for test in result["accepted"])),
                         ("prepared", ["test_export.py", "test_zero.py"]))

    def test_many_tests_are_reviewed_in_batches_and_a_review_that_cannot_be_set_up_drops_only_its_own(self):
        tests = [{"path": f"tests/nanolize_contracts/extra/test_{index}.py", "capability": "extra"} for index in range(7)]
        nodes, calls = {"extra": {"label": "Extra"}}, []
        def reviewing(role, tree, prompt, payload, schema, directory, config):
            paths = [test["path"] for test in payload["tests"]]
            calls.append((role, [path[-9:] for path in paths], directory.name, config["run_timeout"]))
            if directory.name == "2":
                return {"status": "failed", "result": None}  # its session failed: tried again, in halves (I-2)
            if directory.name == "3":
                raise OSError(122, "Disk quota exceeded")  # its workspace could not be written: not tried again
            return {"status": "completed", "result": {"verdicts": [
                {"path": path, "accept": not path.endswith("_6.py"), "reason": "checked"} for path in paths]}}
        reviewer = effort_runner.normalize_runner_config({"runner_argv": self.runner("review"), "run_timeout": 60})
        review = lambda *args: [(test["path"][-9:], reasons) for test, reasons in leaf_test_design._review(
            self.root, nodes, *args)]
        with patch.object(leaf_test_design, "REVIEW_BATCH", 2), patch.object(leaf_test_design, "_run", reviewing):
            vetoes = review(tests, self.state / "review", reviewer)
        self.assertEqual(sorted(calls), [("test_reviewer", ["test_0.py", "test_1.py"], "1", 60.0),
                                         ("test_reviewer", ["test_2.py"], "again-1", 60.0),
                                         ("test_reviewer", ["test_2.py", "test_3.py"], "2", 60.0),
                                         ("test_reviewer", ["test_3.py"], "again-2", 60.0),
                                         ("test_reviewer", ["test_4.py", "test_5.py"], "3", 60.0),
                                         ("test_reviewer", ["test_6.py"], "4", 60.0)])  # each with the whole timeout
        # (Before I-2 the files of the failed session, test_2.py and test_3.py, were not reviewed either.)
        self.assertEqual(vetoes, [("test_4.py", ["not_reviewed", "review_failed"]),
                                  ("test_5.py", ["not_reviewed", "review_failed"]),
                                  ("test_6.py", ["reviewer_veto", "checked"])])  # the other reviews stand
        calls.clear()
        with patch.object(leaf_test_design, "_run", reviewing):
            # Few tests are one review, where it always was; a deadline bounds it, and none starts after it.
            self.assertEqual(review(tests[:2], self.state / "review", reviewer, time.time() + 30), [])
            self.assertEqual(review(tests[:2], self.state / "review", reviewer, time.time() - 1),
                             [("test_0.py", ["not_reviewed", "review_deadline"]),
                              ("test_1.py", ["not_reviewed", "review_deadline"])])
        self.assertEqual([call[:3] for call in calls], [("test_reviewer", ["test_0.py", "test_1.py"], "review")])
        self.assertTrue(1 <= calls[0][3] <= 30, calls)

    def test_tests_that_cannot_run_together_before_the_deadline_are_dropped(self):
        shift, trial = [0], leaf_test_design._trial
        def trying(*args, **selection):
            result = trial(*args, **selection)
            shift[0] = 600  # the deadline passes during the first trial
            return result
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        with patch.object(leaf_test_design, "_trial", trying), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, _, _ = self.design("coupled", time.time() + 600)
        self.assertEqual((accepted, [(item["round"], item["path"].rsplit("/", 1)[-1], item["reasons"])
                                     for item in rejected]),
                         ([], [(1, "test_values.py", ["no_behavioral_knockout_failure"]),
                               ("final", "test_api.py", ["design_deadline"])]))

    def test_a_failed_review_drops_its_tests_as_unreviewed(self):
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("design"),
                                   reviewer_argv=self.runner("no such mode"), rounds=2, allow_execution=True)
        self.assertEqual((result["status"], [item["reasons"] for item in result["rejected"] if item["round"] == "review"]),
                         ("blocked", [["not_reviewed", "review_failed"]] * 2))

    def test_a_test_that_uses_the_leaf_only_while_it_is_loaded_is_told_so(self):
        # Beside a good file, one that computes its value at its top level: the knockout lets that call
        # through, the test passes, and the rejection says which call, not only that the test is too weak.
        accepted, rejected, _, _ = self.design("top", time.time() + 600)
        self.assertEqual([test["path"].rsplit("/", 1)[-1] for test in accepted], ["test_export.py"])
        self.assertEqual([(item["path"].rsplit("/", 1)[-1], item["reasons"][0]) for item in rejected],
                         [("test_top.py", "no_behavioral_knockout_failure")])
        said = rejected[0]["reasons"][1]
        self.assertIn("calls the project while it is loaded, outside its test functions: extra.export. ", said)
        self.assertIn("Call the leaf inside the test functions.", said)
        calls = leaf_test_design._calls_while_loaded
        self.assertEqual(calls("import pytest\nimport core as c\nfrom extra import export\n\nV = export(1)\n\n\n"
                               "@pytest.mark.parametrize('v', c.cases())\ndef test_x(v, w=c.run(1)):\n"
                               "    assert c.run(v)\n\n\nclass TestY:\n    table = c.Table()\n", {"core", "extra"}),
                         ["export", "c.cases", "c.run", "c.Table"])
        self.assertEqual(calls("import core\n\n\ndef test_x():\n    assert core.run(1)\n", {"core"}), [])

    def exec_check(self):
        """extra's only check loads extra.py from its text, and extra calls its own function while it
        is loaded, in a way no reading can follow: with extra knocked out that check breaks at once."""
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n\n"
                                            "FOUR = globals()['export'](2)\n")
        next(check for check in self.manifest["checks"] if check["name"] == "extra-weak")["argv"] = [
            sys.executable, "-B", "-c", "exec(compile(open('extra.py').read(), 'extra.py', 'exec'), {'__name__': 'extra'})"]
        self.git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "--quiet", "-am", "extra calls itself")

    def test_a_leaf_whose_existing_checks_break_importing_is_still_designed_for(self):
        self.exec_check()
        policy = {**POLICY, "knockout_scope": "declared"}
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy,
                                                      _require_readiness=False)
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"extra": ["knockout_breaks_import"]})
        # That is how the existing check uses extra. A designed test imports it and calls it in a test.
        result = design_leaf_tests(self.root, self.manifest, check_validation=policy, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("good"), allow_execution=True)
        self.assertEqual((result["status"], result["targets"], result["remaining_targets"], result["rejected"]),
                         ("prepared", ["extra"], [], []))
        self.assertEqual(len(result["accepted"]), 2)

    def test_a_design_run_by_hand_gives_its_designers_the_time_the_policy_says(self):
        # Before: only a job read designer_seconds; the same policy given to design_leaf_tests changed nothing.
        from nanolize import leaf_test_design
        for policy, expected in (({**POLICY, "designer_seconds": 2400}, 2400.0), (POLICY, None)):
            with patch.object(leaf_test_design, "design_tests", return_value=([], [], [], None)) as design:
                design_leaf_tests(self.root, self.manifest, check_validation=policy, test_template=self.template,
                                  state_root=self.state, designer_argv=self.runner("good"), allow_execution=True)
            designer = design.call_args.args[8]
            default = leaf_test_design.effort_runner.normalize_runner_config({"runner_argv": self.runner("good")})
            self.assertEqual(designer["run_timeout"], expected or default["run_timeout"])

    def test_a_leaf_whose_own_designed_tests_break_importing_is_not_asked_again(self):
        self.exec_check()
        from nanolize import leaf_test_validity  # an interpreter that does not say which modules are being imported
        with patch.object(leaf_test_validity, "_GUARD", "def _nanolize_importing():\n    return False\n"):
            result = design_leaf_tests(self.root, self.manifest, check_validation={**POLICY, "knockout_scope": "declared"},
                                       test_template=self.template, state_root=self.state,
                                       designer_argv=self.runner("good"), rounds=2, allow_execution=True)
        self.assertEqual((result["status"], result["targets"], result["remaining_targets"]), ("blocked", ["extra"], ["extra"]))
        # Told as what it is, in a sentence after the code: not a test that is too weak.
        self.assertEqual({tuple(item["reasons"]) for item in result["rejected"]},
                         {("knockout_breaks_import", *leaf_test_design.KNOCKOUT_NOTES["knockout_breaks_import"])})
        self.assertEqual(result["runner_failures"], [{"round": 2, "capability": "extra", "status": "knockout_breaks_import"}])
        self.assertEqual(len(self.log.read_text().splitlines()), 1, "one designer, one round")

    def test_a_label_the_leaf_does_not_have_is_dropped_not_the_test(self):
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("labels"), allow_execution=True)
        self.assertEqual((result["status"], result["rejected"]), ("prepared", []))
        self.assertEqual(result["accepted"][0]["dropped_labels"], {"features": ["invented"], "knowledge_ids": ["c-none"]})
        check = next(item for item in result["manifest"]["checks"] if item["name"] == result["accepted"][0]["check"])
        self.assertFalse({"features", "knowledge_ids"} & set(check))  # the check names nothing the planner would refuse
        # The designer was told which feature ids there are: none for this leaf.
        payload = json.loads(self.log.read_text().splitlines()[0])["payload"]
        self.assertEqual((payload["feature_ids"], payload["leaf"]["features"]), ([], None))
        self.assertEqual(leaf_test_design._feature_ids({"features": [{"id": "f1", "label": "One"}, {"label": "Two"}]}),
                         {"f1", "Two"})
        # Only ids an answer can hold are offered: a longer one, copied, would make the whole answer invalid.
        long = {"features": [{"label": "f" * 101}, {"id": "short", "label": "Short"}]}
        limit = leaf_test_design.DESIGN_SCHEMA["properties"]["tests"]["items"]["properties"]["features"]["items"]["maxLength"]
        self.assertEqual((limit, len(leaf_test_design._feature_ids(long)), leaf_test_design._offered_features(long)),
                         (100, 2, ["short"]))

    def test_leaves_whose_test_awaits_its_knockout_get_no_new_test(self):
        result = design_leaf_tests(self.root, self.manifest, check_validation={**POLICY, "budget_seconds": 0.01},
                                   test_template=self.template, state_root=self.state,
                                   designer_argv=self.runner("design"), allow_execution=True)
        # Still reported without a valid test, so the caller validates again with more time.
        self.assertEqual((result["status"], result["targets"], result["awaiting_knockout"], result["remaining_targets"]),
                         ("blocked", [], ["core", "extra"], ["core", "extra"]))
        self.assertFalse(self.log.exists(), "no designer ran")

    def test_only_valid_reviewed_tests_reach_a_new_branch(self):
        head = self.git("rev-parse", "HEAD")
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("design"),
                                   reviewer_argv=self.runner("review"), rounds=2, allow_execution=True)
        self.assertEqual((result["status"], result["targets"], result["remaining_targets"]),
                         ("prepared", ["extra"], []))
        directory = "tests/nanolize_contracts/extra/"
        self.assertEqual([item["path"] for item in result["accepted"]], [directory + "test_export.py"])
        reasons = {item["path"].rsplit("/", 1)[-1]: item["reasons"] for item in result["rejected"]}
        # The vetoed file went back once to be corrected. This stand-in answers that round with its two files
        # again: the accepted one's path is taken, and the other is vetoed as before.
        self.assertEqual(reasons, {"test_private.py": ["private_name", "names: extra._x"],
                                   "test_weak.py": ["no_behavioral_knockout_failure"],
                                   "test_zero.py": ["reviewer_veto", "checked"],
                                   "test_export.py": ["invalid_or_taken_path"]})
        # The second round saw the first round's two rejections; the round after the review the veto alone.
        payloads = [json.loads(line) for line in self.log.read_text().splitlines()]
        designs = [entry["payload"] for entry in payloads if entry["mode"] == "design"]
        self.assertEqual([(item["leaf"]["id"], len(item["feedback"]), item.get("revise")) for item in designs],
                         [("extra", 0, None), ("extra", 2, None), ("extra", 1, [directory + "test_zero.py"])])
        # Only a new branch changed in the caller's repository.
        self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain")), (head, ""))
        self.assertEqual(self.git("rev-parse", result["branch"]), result["prepared_commit"])
        self.assertEqual(self.git("show", result["prepared_commit"] + ":" + directory + "test_export.py"), GOOD.strip())
        check = next(item for item in result["manifest"]["checks"] if item["name"] == result["accepted"][0]["check"])
        self.assertEqual((check["role"], check["capabilities"], check["test_nodes"]),
                         ("contract", ["extra"], [directory + "test_export.py"]))
        # The report names the file's test functions. Nothing is written about them: the manifest's knowledge
        # is what it was, and the new check points at no record of it.
        self.assertEqual(result["accepted"][0]["names"], ["test_export"])
        self.assertNotIn("facts", result["accepted"][0])
        self.assertNotIn("knowledge_ids", check)
        self.assertEqual(result["manifest"]["knowledge"]["contracts"], self.manifest["knowledge"]["contracts"])
        self.assertFalse([limit for limit in result["limitations"] if "fact" in limit.lower()])

    def test_a_test_whose_sibling_was_rejected_runs_again_before_it_is_published(self):
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("coupled"), rounds=1,
                                   allow_execution=True)
        self.assertEqual({(item["round"], item["path"].rsplit("/", 1)[-1]) for item in result["rejected"]},
                         {(1, "test_values.py"), ("final", "test_api.py")})
        self.assertIn("not_passing_on_original", result["rejected"][-1]["reasons"])
        self.assertEqual((result["status"], result["branch"], result["accepted"]), ("blocked", None, []))

    def test_a_review_with_two_verdicts_for_one_test_accepts_nothing(self):
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("design"),
                                   reviewer_argv=self.runner("twice"), rounds=2, allow_execution=True)
        self.assertEqual((result["status"], result["accepted"]), ("blocked", []))
        self.assertEqual([item["reasons"] for item in result["rejected"] if item["round"] == "review"],
                         [["not_reviewed", "review_incomplete"]] * 2)  # an ambiguous review is no veto

    def test_a_design_needs_no_knowledge_library(self):
        # Before: it needed one to put the facts of its tests into, and refused a manifest without.
        bare = {key: value for key, value in self.manifest.items() if key != "knowledge"}
        result = design_leaf_tests(self.root, bare, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("good"), allow_execution=True)
        self.assertEqual((result["status"], [item["names"] for item in result["accepted"]], "knowledge" in result["manifest"]),
                         ("prepared", [["test_export"]] * 2, False))

    def test_a_sentence_an_author_is_told_never_names_a_test(self):
        # The one sentence a designer writes that an author is told: what a measured function measures
        # (a performance file's). Before, the same rule also held every fact, which no longer exists.
        terms = _test_terms({"tests/x/test_api.py": "class TestApi:\n    def test_empty(self):\n        assert 1\n"
                                                    "class Splits(unittest.TestCase):\n    def testSplit(self): pass\n"},
                            "original-suite", "unit")
        for sentence in ("Empty input raises ValueError.", "A unit vector has length one."):
            self.assertEqual(_sentence_reasons(sentence, terms), [], sentence)
        for fact in ("tests/x/test_api.py pins empty input.", "test_empty requires ValueError.", "As test_api shows, it fails.",
                     "a::b requires a ValueError.", "The original-suite check needs it.", "TestApi covers it.",
                     "Splits covers it.", "testSplit covers it."):
            self.assertEqual(_sentence_reasons(fact, terms), ["the sentence names a test"], fact)
        # A relative path that is no test file's own is left to the reviewer, as it always was: the code
        # refuses the test file by its path, name and stem, and neither a fixture beside it nor a file of the product.
        for sentence in ("The document tests/x/data/empty.toml parses to an empty table.",
                         "The file pkg/data/schema.json lists the fields the reader accepts."):
            self.assertEqual(_sentence_reasons(sentence, terms), [], sentence)
        self.assertEqual(_sentence_reasons("It reads tests/x/data/test_api.toml.", terms), ["the sentence names a test"])
        # A sentence about a product path is kept; one that names the tree its designer worked in is not.
        for sentence in ("The cookie path '/app' is compared exactly.", "It writes /tmp/out."):
            self.assertEqual(_sentence_reasons(sentence, terms), [], sentence)
        # packaging: a file: URL is a value a test passes (PEP 610's example of a direct URL), not a place on a host.
        # (The home directory is refused wherever it stands: here one that the URL does not name.)
        url = 'A direct URL record whose url is "file:///home/user/project" with dir_info editable true round-trips unchanged.'
        with patch.object(Path, "home", return_value=Path("/home/runner-of-these-tests")):
            self.assertEqual(_sentence_reasons(url, terms, roots=["/tmp/ws/tree", "/tmp/ws"]), [])
            self.assertEqual(_sentence_reasons('Its url is "file:///home/runner-of-these-tests/project".', terms),
                             ["the sentence contains an absolute location"])
        self.assertEqual(_sentence_reasons('It read "file:///tmp/ws/tree/setup.cfg".', terms, roots=["/tmp/ws/tree", "/tmp/ws"]),
                         ["the sentence contains an absolute location"])
        self.assertEqual(_sentence_reasons("It read /tmp/state-1/tree/setup.cfg.", terms, roots=["/tmp/state-1/tree"]),
                         ["the sentence contains an absolute location"])
        # Before: any "::" was a node id, so a sentence about an IPv6 literal was refused.
        for fact in ("The loopback literal ::1 is never proxied.", "fe80::1 and 2001:db8::ff00:42 are IPv6 hosts.",
                     "[::1]:8080 keeps its port.", "The unspecified address :: is refused.", "A trailing 2001:db8:: is expanded."):
            self.assertEqual(_sentence_reasons(fact, terms), [], fact)
        for fact in ("tests/x/other.py::helper pins it.", "Other::method pins it.", "Suite::case[1] pins it.",
                     "param[x]::run pins it.", "abc1::run pins it."):
            self.assertEqual(_sentence_reasons(fact, terms), ["the sentence names a test"], fact)
        # Review: a node id written apart passed once "::" had to stand between two names.
        for fact in ("`tests/x/other.py`::helper pins it.", "'tests/x/other.py'::helper pins it.", "tests/x/other.py ::helper pins it.",
                     "The case ::helper pins it.", "tests/x/other.py::`helper` pins it.", "Other:: helper pins it."):
            self.assertEqual(_sentence_reasons(fact, terms), ["the sentence names a test"], fact)
        for fact in ("The unspecified address :: is refused.", "Between [::] and [::1] nothing differs.", "The separator is '::'."):
            self.assertEqual(_sentence_reasons(fact, terms), [], fact)
        self.assertEqual(_sentence_reasons("It read /home/alice/x.", terms), ["the sentence contains an absolute location"])
        self.assertEqual(_sentence_reasons("x" * 1501, terms), ["Invalid bounded the sentence"])

    def test_a_sentence_may_use_a_word_that_only_names_what_a_test_defines_inside_itself(self):
        # click (FACT-01..10): every name starting with "test" anywhere in the file counted as a test's name, so
        # a command callback named test and a helper class TestType, both defined inside a test function, made
        # "Usage: foo test [OPTIONS]", "the value test" and the type name "TestType" refused in ten sentences.
        file = "tests/test_commands.py"
        source = ("import click\n\n\n"
                  "def test_custom_parser(runner):\n"
                  "    @click.group()\n"
                  "    def foo():\n"
                  "        pass\n\n"
                  "    @foo.command()\n"
                  "    def test():\n"
                  "        click.echo('ran')\n\n"
                  "    async def testing():\n"
                  "        pass\n\n"
                  "    result = runner.invoke(foo, ['test', '--help'])\n"
                  "    assert result.output.startswith('Usage: foo test [OPTIONS]')\n\n\n"
                  "def test_paramtype_no_name():\n"
                  "    class TestType(click.ParamType):\n"
                  "        def convert(self, value, param, ctx):\n"
                  "            return value\n\n"
                  "        def test_convert(self):\n"
                  "            return self.convert(1, None, None)\n\n"
                  "    assert TestType().to_info_dict()['name'] == 'TestType'\n\n\n"
                  "class TestObject:\n"                       # at the top of the file: a name, whatever it holds
                  "    name = 'object'\n\n\n"
                  "class TestHelp:\n"
                  "    def test_usage(self, runner):\n"
                  "        def test():\n"
                  "            pass\n"
                  "        assert test\n")
        terms = _test_terms({file: source}, "original-suite")
        self.assertEqual(terms - {file, "test_commands.py", "test_commands", "original-suite"},
                         {"test_custom_parser", "test_paramtype_no_name", "TestObject", "TestHelp", "test_usage"})
        kept = ["With a subcommand named test, the subcommand's help starts with 'Usage: foo test [OPTIONS]'.",
                "Invoked as foo test --help, the group passes the value test on as the subcommand's name.",
                "A parameter type without a name reports its class name: the type TestType gives 'TestType'.",
                "The command testing is not registered.",
                "test_convert is no option of the command."]
        for fact in kept:
            self.assertEqual(_sentence_reasons(fact, terms), [], fact)
        # What a runner collects from the file is refused as it was: the author learns no test's name.
        named = ["test_custom_parser shows the usage line.", "As test_paramtype_no_name requires, the name is kept.",
                 "TestHelp covers the usage line.", "test_usage pins the usage line.", "test_commands.py pins it.",
                 "As test_commands shows, it fails.", "The original-suite check needs it.",
                 "tests/test_commands.py::test_custom_parser pins it.", "TestType::convert returns the value.",
                 "test_paramtype_no_name::TestType is the type.", "TestObject is echoed as it is."]
        for fact in named:
            self.assertEqual(_sentence_reasons(fact, terms), ["the sentence names a test"], fact)

    def test_the_names_of_tests_are_what_a_test_runner_collects_from_the_file(self):
        source = ("import sys\nimport unittest\n\n"
                  "def test_top(): pass\n"
                  "async def test_async_top(): pass\n"
                  "def Test_capital(): pass\n"
                  "def helper():\n"
                  "    def test_nested(): pass\n"
                  "    class TestNested:\n"
                  "        def test_nested_method(self): pass\n"
                  "    class NestedCase(unittest.TestCase):\n"
                  "        def test_nested_case(self): pass\n"
                  "if sys.version_info >= (3, 9):\n"
                  "    def test_conditional(): pass\n"
                  "    class TestConditional:\n"
                  "        def test_in_conditional(self): pass\n"
                  "else:\n"
                  "    def test_other_branch(): pass\n"
                  "try:\n"
                  "    import numpy\n"
                  "except ImportError:\n"
                  "    def test_without_numpy(): pass\n"
                  "class TestWithMethods:\n"
                  "    def test_method(self):\n"
                  "        def test_inside_method(): pass\n"
                  "    def helper(self): pass\n"
                  "    class TestInner:\n"
                  "        def test_inner_method(self): pass\n"
                  "class TestOuterOnly:\n"
                  "    class TestDeep:\n"
                  "        async def test_deep(self): pass\n"
                  "class TestType:\n"                         # no test in its body: a name all the same
                  "    name = 'x'\n"
                  "class TestBase(unittest.TestCase):\n"
                  "    def setUp(self): pass\n"
                  "class Splits(unittest.TestCase):\n"
                  "    def testSplit(self): pass\n"
                  "class Shared:\n"                           # no test class by its name; its test is a name
                  "    def test_shared(self): pass\n"
                  "class TestChild(Shared):\n"
                  "    kind = 'child'\n"
                  "class TestGrandchild(TestChild):\n"
                  "    kind = 'grandchild'\n"
                  "class TestLoop(TestLoop):\n"
                  "    pass\n"
                  "class Tool(Shared):\n"                     # neither named as a test class nor a TestCase
                  "    pass\n")
        self.assertEqual(_test_terms({"t.py": source}) - {"t.py"},
                         {"test_top", "test_async_top", "Test_capital", "test_conditional", "TestConditional",
                          "test_in_conditional", "test_other_branch", "test_without_numpy", "TestWithMethods",
                          "test_method", "TestInner", "test_inner_method", "TestOuterOnly", "TestDeep", "test_deep",
                          "TestType", "TestBase", "Splits", "testSplit", "test_shared", "TestChild", "TestGrandchild",
                          "TestLoop"})
        # A file that does not parse still names its path; a long chain of classes is read without recursion.
        self.assertEqual(_test_terms({"tests/test_x.py": "def test_a(:\n"}), {"tests/test_x.py", "test_x.py", "test_x"})
        chain = "class Test0:\n    def test_first(self): pass\n" + "".join(
            "class Test%d(Test%d): pass\n" % (index, index - 1) for index in range(1, 1500))
        self.assertEqual(len(_test_terms({"t.py": chain})), 1502)
        self.assertEqual(len(_test_terms({"t.py": chain.replace("def test_first", "def first")})), 1501)

    def test_a_long_chain_of_branches_does_not_hide_the_names_of_a_file(self):
        # Review: the blocks of a file were walked by recursion, and an elif is a block inside the else before
        # it. With some 1000 of them the walk ran out of stack, the error was taken for a file that does not
        # parse, and the file then gave no test name at all.
        chain = "import sys\nif sys.argv == 0:\n    pass\n" + "".join(
            "elif sys.argv == %d:\n    pass\n" % index for index in range(1100))
        terms = _test_terms({"tests/test_chain.py": chain + "def test_real():\n    pass\n"
                             "class TestReal:\n    def test_inside(self):\n        pass\n"})
        self.assertEqual(terms - {"tests/test_chain.py", "test_chain.py", "test_chain"}, {"test_real", "TestReal", "test_inside"})
        self.assertEqual(_sentence_reasons("test_real requires a ValueError.", terms), ["the sentence names a test"])
        # In a class, and with the tests inside the branches: in the order of the file, each once.
        inside = ("class TestBranches:\n    if sys.argv == 0:\n        def test_first(self): pass\n" + "".join(
            "    elif sys.argv == %d:\n        def test_%d(self): pass\n" % (index, index) for index in range(1100))
            + "    else:\n        def test_last(self): pass\n")
        terms = _test_terms({"t.py": "import sys\n" + inside})
        self.assertEqual(terms, {"t.py", "TestBranches", "test_first", "test_last", *("test_%d" % index for index in range(1100))})
        # try/except/else/finally, with, loops and match are no scope either.
        blocks = ("try:\n    def test_try(): pass\nexcept ImportError:\n    def test_except(): pass\n"
                  "else:\n    def test_else(): pass\nfinally:\n    def test_finally(): pass\n"
                  "with open('x') as stream:\n    def test_with(): pass\n"
                  "for index in range(2):\n    def test_for(): pass\nelse:\n    def test_for_else(): pass\n"
                  "while False:\n    def test_while(): pass\n"
                  "match 1:\n    case 1:\n        def test_case(): pass\n")
        self.assertEqual(_test_terms({"t.py": blocks}) - {"t.py"},
                         {"test_try", "test_except", "test_else", "test_finally", "test_with", "test_for", "test_for_else",
                          "test_while", "test_case"})

    def test_a_test_class_is_a_tests_name_whatever_its_own_body_holds(self):
        # Review: a class counted as a test's name only when this file showed a test in it, so a fact could
        # name a class whose tests come from a base in another file, are bound by assignment or are attached
        # after the class statement. A runner collects each of these. Only what a function defines is no name.
        source = ("import unittest\nfrom typing import Generic, TypeVar\n\nimport click\nimport common\n"
                  "from common import RoundTripMixin, SharedCases\n\nT = TypeVar('T')\n\n\n"
                  "class JsonRoundTrip(RoundTripMixin, unittest.TestCase):\n    codec = 'json'\n\n\n"
                  "class TestSqlite(RoundTripMixin):\n    codec = 'sqlite'\n\n\n"
                  "class TestViaAttribute(common.RoundTripMixin):\n    codec = 'attr'\n\n\n"
                  "class YamlCases(SharedCases):\n    codec = 'yaml'\n\n\n"       # neither its name nor a base says test
                  "def _make(value):\n    def check(self):\n        assert value\n    return check\n\n\n"
                  "class TestAssigned:\n    test_one = _make(1)\n\n\n"
                  "class TestGenerated(unittest.TestCase):\n    pass\n\n\n"
                  "setattr(TestGenerated, 'test_alpha', _make('alpha'))\n\n\n"
                  "class GenericCases(Generic[T]):\n    def test_generic(self):\n        assert True\n\n\n"
                  "class TestInt(GenericCases[int]):\n    pass\n\n\n"
                  "class TestType(click.ParamType):\n    name = 'helper'\n\n\n"   # a helper of the module: as before
                  "def _factory():\n"
                  "    class TestFromFactory:\n        def test_made(self):\n            assert True\n\n"
                  "    class TestKeptInside:\n        def test_inside(self):\n            assert True\n\n"
                  "    return TestFromFactory\n\n\n"
                  "TestFromFactory = _factory()\n\n\n"
                  "def test_paramtype():\n"
                  "    class TestParam(click.ParamType):\n        def test_convert(self):\n            return 1\n\n"
                  "    def test():\n        pass\n\n"
                  "    assert TestParam().to_info_dict()['name'] == 'TestParam'\n")
        terms = _test_terms({"tests/test_sample.py": source}, "original-suite")
        self.assertEqual(terms - {"tests/test_sample.py", "test_sample.py", "test_sample", "original-suite"},
                         {"JsonRoundTrip", "TestSqlite", "TestViaAttribute", "TestAssigned", "TestGenerated", "test_generic",
                          "TestInt", "TestType", "TestFromFactory", "test_made", "test_paramtype"})
        for fact in ("TestSqlite keeps the codec sqlite through a round trip.",
                     "JsonRoundTrip requires that a value survives encoding.", "TestGenerated covers alpha and beta.",
                     "TestAssigned checks one and two.", "TestInt runs the generic cases for integers.",
                     "TestViaAttribute keeps the codec.", "TestType is the helper's type name.",
                     "TestFromFactory holds the made case.", "test_made passes."):
            self.assertEqual(_sentence_reasons(fact, terms), ["the sentence names a test"], fact)
        # What a function defines stays a word: the class a test function makes, and what a factory keeps to itself.
        for fact in ("A parameter type without a name reports its class name: TestParam gives 'TestParam'.",
                     "The subcommand test prints nothing, and test_convert is no option.",
                     "TestKeptInside and test_inside are not exported."):
            self.assertEqual(_sentence_reasons(fact, terms), [], fact)

    def test_a_linked_test_directory_is_never_written_through(self):
        sink = self.root / "sink"
        sink.mkdir()
        (sink / ".keep").touch()
        (self.root / "tests/nanolize_contracts").symlink_to(sink, target_is_directory=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "link"],
                       cwd=self.root, check=True)
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        result = design_leaf_tests(self.root, self.manifest, check_validation=POLICY, test_template=self.template,
                                   state_root=self.state, designer_argv=self.runner("design"), rounds=1,
                                   allow_execution=True)
        self.assertEqual({item["reasons"][0] for item in result["rejected"]}, {"symlinked_path"})
        self.assertEqual((result["status"], [path.name for path in sink.iterdir()]), ("blocked", [".keep"]))
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_duplicate_ids_from_a_designer_are_dropped(self):
        check = _check(self.template, "extra", {"path": "tests/nanolize_contracts/extra/test_x.py",
                                                "features": ["f", "f"], "knowledge_ids": ["k", "k"]}, "1")
        self.assertEqual((check["features"], check["knowledge_ids"]), (["f"], ["k"]))

    def test_the_command_exits_zero_when_it_completes(self):
        base = self.root.parent
        for name, value in (("manifest", self.manifest), ("policy", POLICY), ("template", self.template),
                            ("designer", self.runner("design"))):
            (base / (name + ".json")).write_text(json.dumps(value))
        common = [sys.executable, "-m", "nanolize", str(self.root), "--manifest", str(base / "manifest.json"),
                  "--state-root", str(self.state), "--allow-execution", "--json"]
        # No command writes facts any more: its name is none the program knows.
        facts = subprocess.run(common[:3] + ["write-facts"] + common[3:], capture_output=True, text=True, timeout=300)
        self.assertEqual(facts.returncode, 2)
        self.assertIn("invalid choice: 'write-facts'", facts.stderr)
        self.assertFalse(self.state.exists())
        design = subprocess.run(common[:3] + ["design-tests"] + common[3:] + [
            "--check-validation", str(base / "policy.json"), "--test-template", str(base / "template.json"),
            "--designer-argv", str(base / "designer.json")], capture_output=True, text=True, timeout=300)
        self.assertEqual((design.returncode, json.loads(design.stdout)["status"]), (0, "prepared"), design.stderr)

    def test_static_rules_reject_before_running(self):
        self.assertEqual(_static_reasons(GOOD), [])
        # Why and where, as the parser says it, so an indentation slip is corrected and not guessed at.
        self.assertEqual(_static_reasons("def test_x():\n    assert 1\n        value = 'SECRET'\n"),
                         ["does_not_parse", "IndentationError: unexpected indent (line 3)"])
        code, said = _static_reasons("def test_x(:\n")
        self.assertEqual((code, said.split(": ")[0], said.rsplit(" ", 2)[1:]), ("does_not_parse", "SyntaxError", ["(line", "1)"]))
        self.assertEqual(_static_reasons("def test_x():\n    assert 1\n\x00")[0], "does_not_parse")
        # A message is kept up to the first thing it quotes: it may quote a token of the file.
        self.assertNotIn("SECRET", " ".join(_static_reasons("def test_x():\n    x = f'{a!SECRET}'\n    assert x\n")))
        # A file nested too deep to parse is refused like any other that does not parse, not an error of the design.
        self.assertEqual(_static_reasons("def test_x():\n    assert a" + ".a" * 30000 + "\n")[0], "does_not_parse")
        self.assertEqual(_static_reasons("def test_x():\n    assert " + "-" * 30000 + "1\n")[0], "does_not_parse")
        self.assertEqual(_static_reasons("import subprocess\n\ndef test_x():\n    subprocess.run(['x'])\n"),
                         ["forbidden_import", "imports: subprocess", "no_assertion"])
        self.assertEqual(_static_reasons("def test_x(monkeypatch):\n    monkeypatch.setattr('a.b', 1)\n    assert 1\n"),
                         ["forbidden_call", "calls: monkeypatch.setattr"])
        self.assertEqual(_static_reasons("from extra import _hidden\n\ndef helper():\n    assert _hidden\n"),
                         ["no_test_function", "private_name", "names: extra._hidden, _hidden"])
        # The lone name _ is the name of a value that is not used, and reads nothing private. Before, a loop
        # that only counts refused its file, and the code named no name, as the other two codes do.
        self.assertEqual(_static_reasons("import extra\n\n\ndef test_x():\n    for _ in range(3):\n"
                                         "        _, text = 0, extra.export(2)\n        assert text == '4'\n"), [])
        self.assertEqual(_static_reasons("import extra\n\n\ndef test_x():\n    _count = extra._table\n"
                                         "    assert extra.export(2)._ == _count\n"),
                         ["private_name", "names: _count, extra._table, _"])
        self.assertEqual(_static_reasons("import extra\n\n\ndef test_x():\n    assert extra.__doc__ is None\n"), [])


    def test_a_forbidden_name_is_refused_on_anything_but_for_two_calls_that_are_not_meant(self):
        def gate(head, *body):
            return _static_reasons(head + "\n\ndef test_x(model, target, monkeypatch, mocker):\n"
                                   + "".join("    " + line + "\n" for line in body) + "    assert 1\n")
        # The two calls the reports met, and nothing wider.
        self.assertEqual([gate("import platform", "platform.system()"), gate("from platform import system", "system()"),
                          gate("import platform as p", "p.system()"), gate("", "model.eval()"),
                          gate("", "model.backbone.eval()"), gate("", "model.exec()")], [[]] * 6)
        refused = {
            # by name, on anything
            "os.system": ("import os", "os.system('id')"), "o.popen": ("import os as o", "o.popen('id')"),
            "run": ("from os import system as run", "run('id')"), "popen": ("from os import popen", "popen('id')"),
            "shutil.os.system": ("import shutil", "shutil.os.system('id')"),
            "posix.system": ("import posix", "posix.system('id')"), "system": ("from posix import system", "system('id')"),
            "nt.system": ("import nt", "nt.system('id')"),
            "(expression).system": ("import sys", "sys.modules['os'].system('id')"),
            "eval": ("", "eval('1')"), "exec": ("", "exec('x = 1')"), "__import__": ("", "__import__('os')"),
            "builtins.exec": ("import builtins", "builtins.exec('x = 1')"),
            "b.exec": ("import six.moves.builtins as b", "b.exec('x = 1')"),
            "b.__import__": ("import six.moves.builtins as b", "b.__import__('os')"),
            "e": ("from builtins import eval as e", "e('1')"),
            "setattr": ("", "setattr(target, 'x', 1)"), "mock.patch": ("import mock", "mock.patch('a.b')"),
            "mocker.patch": ("", "mocker.patch('a.b')"), "monkeypatch.setitem": ("", "monkeypatch.setitem({}, 'a', 1)"),
            # a method of that name on an object no reading can follow
            "model.eval": ("", "model.eval('1 + 1')"), "df.eval": ("", "df.eval('a + b')"),
            "session.exec": ("", "session.exec(statement)"), "conn.system": ("", "conn.system()"),
            "pd.eval": ("import pandas as pd", "pd.eval('1 + 1')"), "pkg.runner.system": ("import pkg", "pkg.runner.system('id')"),
            "mod.popen": ("import platform as mod", "mod.popen('id')"),
        }
        for shown, (head, line) in refused.items():
            with self.subTest(shown):
                self.assertEqual(gate(head, line), ["forbidden_call", "calls: " + shown])

    def test_no_import_in_the_file_can_excuse_a_forbidden_call(self):
        # What a review of the first version of this rule got past it, each run to the call it names.
        def gate(text):
            return _static_reasons(text)[:1]
        dead = "import os\n\ndef never_called():\n    import platform as os\n    return os\n\n"
        for label, text in {
            "a second binding in a function that never runs": dead + "def test_x():\n    assert os.system('id') == 0\n",
            "an import under if 0": "if 0:\n    import platform as exec\n\ndef test_x():\n    exec('x = 1')\n    assert 1\n",
            "an import that fails": ("try:\n    import no_such_module as __import__\nexcept ImportError:\n    pass\n\n"
                                     "def test_x():\n    assert __import__('subprocess')\n"),
            "setattr named by a dead import": ("import json\n\ndef never_called():\n    import platform as setattr\n\n"
                                               "def test_x():\n    setattr(json, 'dumps', None)\n    assert 1\n"),
            "a nested from-import of the same name": ("from os import system\n\ndef never_called():\n"
                                                      "    from platform import system\n\n"
                                                      "def test_x():\n    assert system('id') == 0\n"),
            "either branch of a try": ("try:\n    from os import system\nexcept ImportError:\n    from platform import system\n\n"
                                       "def test_x():\n    assert system('id') == 0\n"),
            "a loop target": ("import platform as p\nimport os\n\ndef test_x():\n    for p in [os]:\n"
                              "        assert p.system('id') == 0\n"),
            "a parameter": ("import platform\nimport os\n\ndef run(platform):\n    return platform.system('id')\n\n"
                            "def test_x():\n    assert run(os) == 0\n"),
            "an assignment": "import os\nimport platform as o\no = os\n\ndef test_x():\n    assert o.system('id') == 0\n",
            "a star import": "from platform import system\nfrom os import *\n\ndef test_x():\n    assert system('id') == 0\n",
            "a later import": "from os import system\nfrom platform import system\n\ndef test_x():\n    assert system('id')\n",
            "the module's attribute replaced": ("import os\nimport platform\nplatform.system = os.system\n\n"
                                                "def test_x():\n    assert platform.system('id') == 0\n"),
            "the module's namespace written": ("import os\nimport platform\nglobals()['platform'] = os\n\n"
                                               "def test_x():\n    assert platform.system('id') == 0\n"),
            "a __dict__ written": ("import os\nimport platform\nplatform.__dict__['system'] = os.system\n\n"
                                   "def test_x():\n    assert platform.system('id') == 0\n"),
            "an except target": ("import platform\n\ndef test_x():\n    try:\n        raise ValueError\n"
                                 "    except ValueError as platform:\n        pass\n    assert platform.system('id')\n"),
            "a with target": ("import os\nimport platform\n\ndef test_x(ctx):\n    with ctx(os) as platform:\n"
                              "        assert platform.system('id') == 0\n"),
            "a class of that name": ("import os\nimport platform\n\nclass platform:\n    system = os.system\n\n"
                                     "def test_x():\n    assert platform.system('id') == 0\n"),
            "a global declaration": ("import os\nimport platform\n\ndef swap():\n    global platform\n\n"
                                     "def test_x():\n    assert platform.system('id') == 0\n"),
        }.items():
            with self.subTest(label):
                self.assertEqual(gate(text), ["forbidden_call"])

    def test_a_project_may_import_its_own_modules_and_only_those(self):
        def gate(files, *imports):
            owned = leaf_test_design._own_modules(set(files))
            return [bool(_static_reasons(line + "\n\ndef test_x():\n    assert 1\n", owned)) for line in imports]
        project = ["requests/__init__.py", "requests/auth.py"]
        self.assertEqual(_static_reasons("from requests.auth import HTTPBasicAuth\nimport http.client\n\n"
                                         "def test_x():\n    assert HTTPBasicAuth\n"),
                         ["forbidden_import", "imports: requests.auth, http.client"])
        # Its own modules, by their dotted names: not what lies beside them, nor a library of the same first name.
        self.assertEqual(gate(project, "import requests", "from requests.auth import HTTPBasicAuth", "from requests import get",
                              "import requests.auth as auth", "import requests.adapters", "import http.client"),
                         [False, False, False, False, True, True])
        for label, files, imports in (
                ("a module named like a library's package", ["mypkg/__init__.py", "http.py"],
                 ["import http.client", "from http.server import HTTPServer", "from http import client"]),
                ("under a source root", ["src/mypkg/__init__.py", "src/http.py"], ["import http.client"]),
                ("a directory without a package file", ["mypkg/__init__.py", "urllib/helpers.py"],
                 ["from urllib.request import urlopen", "import urllib"]),
                ("a package named unittest", ["mypkg/__init__.py", "unittest/__init__.py"],
                 ["from unittest import mock", "import unittest.mock"]),
                ("an example named like a library", ["mypkg/__init__.py", "examples/http/__init__.py", "examples/http/server.py"],
                 ["import http.client", "from http.server import HTTPServer", "import http"]),
                ("a vendored copy", ["mypkg/__init__.py", "third_party/requests/__init__.py", "third_party/requests/api.py"],
                 ["import requests", "from requests.api import get"]),
                ("scripts and stubs", ["mypkg/__init__.py", "scripts/subprocess/__init__.py", "stubs/ctypes/__init__.py"],
                 ["import subprocess", "import subprocess.sub", "import ctypes", "from ctypes import util",
                  "import multiprocessing", "import socket"])):
            with self.subTest(label):
                self.assertEqual(gate(files, *imports), [True] * len(imports))
        # The project's own, at its top or under a source root.
        self.assertEqual(gate(["mypkg/__init__.py", "http.py"], "import http"), [False])
        self.assertEqual(gate(["src/requests/__init__.py", "src/requests/auth.py"], "from requests.auth import HTTPBasicAuth"),
                         [False])

    def test_the_designer_is_told_the_imports_the_gate_refuses_for_its_project(self):
        (self.root / "requests.py").write_text("def get(url):\n    return url\n")
        self.manifest["capabilities"][1]["paths"] = ["core.py", "requests.py"]
        self.git("add", "requests.py")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "--quiet", "-m", "a module named requests")
        accepted, rejected, _, _ = self.design("own", time.time() + 600)
        # The gate let the project's module in ...
        self.assertEqual(([test["path"].rsplit("/", 1)[-1] for test in accepted], rejected), (["test_export.py"], []))
        # ... and the prompt the designer received says so, with the list the gate uses.
        told = json.loads(self.log.read_text().splitlines()[0])["told"]
        self.assertIn("imports any of " + ", ".join(leaf_test_design.FORBIDDEN_IMPORTS)
                      + " (the modules of this project itself, such as requests, are not meant), calls ", told)
        self.assertNotIn("are not meant)", leaf_test_design._designer_prompt(60).split("calls")[0])  # nothing owned: the list


def _committed(base, files, capabilities, **manifest):
    """A committed project of ``files`` beside core.py and the runner of one file, with capability core and
    ``capabilities`` under app: its manifest, the template a designed file runs with, and the private tree, the
    commit, the state directory and the identity a design of it starts from."""
    root = base / "repo"
    for name, text in {"core.py": "def run(value):\n    return value\n", **files, "tests/run_one.py": RUN_ONE}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
    manifest = build_agent_knowledge(root, {
        "schema_version": 1, "name": "Fixture", "goal": "Design", **manifest, "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True},
            {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}, *capabilities],
        "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                    "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
    template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                "env": {"PYTHONPATH": "."}}
    _, commit, state, identity = leaf_test_design._setup(root, "HEAD", base / "state", "tests")
    tree = leaf_test_design._private_repository(root, commit, state / "tree")
    return manifest, leaf_test_design._template(template), tree, commit, state, identity


class TrialSelectionTests(unittest.TestCase):
    """The trial of a designed test judges its leaf under the selection of the job that asked for it."""

    def test_a_leaf_whose_children_the_job_leaves_out_gets_its_designed_test(self):
        # Before: the trial selected every capability. ``group`` owns source and has one child; a job that
        # leaves the child out has ``group`` as a selected leaf and designs a test for it, but in the trial
        # it was a parent, so no knockout of it ran and every test of it was refused for surviving one.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "repo"
            for name, text in {"core.py": "def run(value):\n    return value\n",
                               "group.py": "def twice(value):\n    return value * 2\n",
                               "part.py": "def half(value):\n    return value / 2\n", "tests/run_one.py": RUN_ONE}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            manifest = build_agent_knowledge(root, {
                "schema_version": 1, "name": "Fixture", "goal": "Design", "capabilities": [
                    {"id": "app", "label": "App", "parent": None, "required": True},
                    {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                    {"id": "group", "label": "Group", "parent": "app", "paths": ["group.py"]},
                    {"id": "part", "label": "Part", "parent": "group", "paths": ["part.py"]}],
                "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                            "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
            content = "import group\n\n\ndef test_twice():\n    assert group.twice(2) == 4\n"
            (base / "designer.py").write_text(
                "import json, sys\n"
                "payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
                "open(sys.argv[1], 'w').write(json.dumps({'tests': [{'path': payload['directory'] + 'test_twice.py', "
                "'content': %r, 'features': [], 'knowledge_ids': []}]}))\n" % content)
            template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                        "env": {"PYTHONPATH": "."}}
            _, commit, state, identity = leaf_test_design._setup(root, "HEAD", base / "state", "tests")
            tree = leaf_test_design._private_repository(root, commit, state / "tree")
            plan = plan_capabilities(tree, manifest, excluded=["part"])
            self.assertEqual(plan["selection"]["removed"], ["part"])
            runner = effort_runner.normalize_runner_config({"runner_argv": [
                sys.executable, "-B", str(base / "designer.py"), "{result_path}"]})
            accepted, rejected, failures, _ = leaf_test_design.design_tests(
                tree, commit, plan, ["group"], validate_policy(POLICY), leaf_test_design._template(template), state,
                identity, runner, None, 1, time.time() + 600)
            self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], rejected, failures),
                             (["test_twice.py"], [], []))

    def test_a_designer_is_told_what_the_job_leaves_out_and_which_files_of_its_leaf_the_job_keeps(self):
        # Before: a file that reached into a capability the job leaves out, or exercised only a file the job
        # keeps as the original's, was refused after its trial for a cause its designer had not been told:
        # no payload named what the job leaves out or keeps. ``group`` owns a file an author writes and one
        # the job keeps (carry); its child ``part`` is left out with its source.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest, template, tree, commit, state, identity = _committed(base, {
                "group.py": "def twice(value):\n    return value * 2\n",
                "kept.py": "def name():\n    return 'kept'\n",
                # A leaf whose written file is a table (nothing to knock out) beside a kept file.
                "data.py": CODES, "data_kept.py": "def lookup():\n    return 200\n",
                "part.py": "def half(value):\n    return value / 2\n"}, [
                    {"id": "data", "label": "Data", "parent": "app", "paths": ["data.py", "data_kept.py"]},
                    {"id": "group", "label": "Group", "parent": "app", "paths": ["group.py", "kept.py"]},
                    {"id": "part", "label": "Part of the group", "parent": "group", "paths": ["part.py"]}],
                carry=["kept.py", "data_kept.py"])
            files = {"test_twice.py": "import group\n\n\ndef test_twice():\n    assert group.twice(2) == 4\n",
                     "test_kept.py": "import kept\n\n\ndef test_name():\n    assert kept.name() == 'kept'\n"}
            (base / "designer.py").write_text(
                "import json, sys\n"
                "lines = sys.stdin.read().splitlines()\n"
                "payload = next(json.loads(line) for line in lines if line.startswith('{'))\n"
                "payload['read'] = [line for line in lines if line.startswith('The job this leaf belongs to')]\n"
                "role = 'review' if 'tests' in payload else payload['leaf']['id']\n"
                "open(sys.argv[2] + '-' + role + '.json', 'w').write(json.dumps(payload))\n"
                "open(sys.argv[1], 'w').write(json.dumps(\n"
                "    {'verdicts': [{'path': test['path'], 'accept': True, 'reason': 'read'} for test in payload['tests']]}\n"
                "    if role == 'review' else\n"
                "    {'tests': [{'path': payload['directory'] + name, 'content': content, 'features': [], 'knowledge_ids': []}\n"
                "               for name, content in sorted(%r.items()) if role == 'group']}))\n"
                % files)
            plan = plan_capabilities(tree, manifest, excluded=["part"])
            runner = effort_runner.normalize_runner_config({"runner_argv": [
                sys.executable, "-B", str(base / "designer.py"), "{result_path}", str(base / "payload")]})
            accepted, rejected, failures, _ = leaf_test_design.design_tests(
                tree, commit, plan, ["data", "group"], validate_policy(POLICY), template, state,
                identity, runner, {**runner, "run_timeout": 60}, 1, time.time() + 600)
            self.assertEqual((failures, sorted(path.name for path in base.glob("payload-*"))), ([], [
                "payload-data.json", "payload-group.json", "payload-review.json"]))
            payload, data, review = (json.loads((base / ("payload-%s.json" % role)).read_text())
                                     for role in ("group", "data", "review"))
            # A left-out capability has its label and, in the same order, the id a refusal for the scope names it by.
            left_out = {"labels": ["Part of the group"], "ids": ["part"], "more": 0}
            self.assertEqual(payload["left_out_capabilities"], left_out)
            self.assertEqual(payload["kept_files"], ["kept.py"])
            # A leaf with nothing to knock out is told of no kept file: no step asks its tests to fail without
            # one, so the sentence on kept code would be false of it.
            self.assertEqual((data["knockout"], "kept_files" in data, data["left_out_capabilities"]), ("none", False, left_out))
            self.assertEqual(kept_sources(plan)["data"], ["data_kept.py"])
            # The review of the design's files is given what the job leaves out as the designers were (before, a
            # designer was told to keep off those capabilities and its reviewer knew nothing of them).
            self.assertEqual((review["left_out_capabilities"], "kept_files" in review), (left_out, False))
            # And a designer's instructions say what each field it holds means for a test, in words of no one
            # test runner: one paragraph a field, each only with its field.
            told = leaf_test_design._edition_told(payload)
            self.assertEqual((payload["read"], len(data["read"])), (told.strip().split("\n\n"), 1))
            for words in ("left_out_capabilities names them, by their labels and in the same order by their ids",
                          "is refused (fails_without_removed_capabilities", "kept_files names them",
                          "say in excluded which part you left out and which capability it needs",
                          "a test that exercises only kept code passes with the leaf knocked out and is refused"):
                self.assertIn(words, told)
            for words in ("pytest", "vitest", ".py", ".ts"):
                self.assertNotIn(words, told)
            kept_alone = leaf_test_design._edition_told({"kept_files": ["kept.py"]})
            self.assertEqual((kept_alone, "left_out" in kept_alone, "without those capabilities" in kept_alone),
                             ("\n\n" + payload["read"][1], False, False))  # no run without capabilities where none is left out
            self.assertEqual(leaf_test_design._edition_told({"left_out_capabilities": left_out}), "\n\n" + payload["read"][0])
            self.assertEqual(leaf_test_design._edition_told({"leaf": {}, "feedback": []}), "")
            # The list of kept files is bounded, and the payload says how many it does not name.
            many = ["f%d.py" % number for number in range(leaf_test_design.MAX_KEPT_FILES + 3)]
            self.assertEqual(leaf_test_design._kept_told(many),
                             {"kept_files": many[:leaf_test_design.MAX_KEPT_FILES], "kept_files_more": 3})
            self.assertEqual(leaf_test_design._kept_told(many[:2]), {"kept_files": many[:2]})
            # The knockout of the leaf leaves the kept file as it is: a test of that file's code alone passes it,
            # and its refusal now says why. The file that calls what an author writes is a valid test.
            self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], failures), (["test_twice.py"], []))
            self.assertEqual([(item["path"].rsplit("/", 1)[1], item["reasons"][0]) for item in rejected],
                             [("test_kept.py", "no_behavioral_knockout_failure")])
            self.assertEqual(rejected[0]["reasons"][1:], [leaf_test_design.KEPT_NOTE % "kept.py"])
            # A plan that leaves nothing out and keeps no file of the leaf says neither.
            whole = plan_capabilities(tree, {key: value for key, value in manifest.items() if key != "carry"}, excluded=[])
            self.assertIsNone(leaf_test_design._left_out(whole))
            self.assertEqual(kept_sources(whole), {})
            # A leaf whose every file is kept has its kept files knocked out: they are none the knockout leaves.
            only = plan_capabilities(tree, {**manifest, "carry": ["group.py", "kept.py"]}, excluded=["part"])
            self.assertEqual(kept_sources(only), {})

    def test_the_capabilities_a_job_leaves_out_are_named_up_to_a_number_and_then_counted(self):
        nodes = [{"id": "c%d" % number, "label": "Label %d" % number, "files": ["c%d.py" % number]}
                 for number in range(leaf_test_design.MAX_LEFT_OUT + 3)]
        plan = {"capabilities": [{"id": "kept", "label": "Kept", "files": ["kept.py", "c0.py"]}, *nodes],
                "selection": {"removed": [node["id"] for node in nodes]}, "manifest": {}}
        told = leaf_test_design._left_out(plan)
        # c0 shares its only file with a kept capability: nothing of it is gone from the tree a file runs in.
        self.assertEqual((told["labels"][0], len(told["labels"]), told["more"]), ("Label 1", leaf_test_design.MAX_LEFT_OUT, 2))
        self.assertEqual(told["ids"], ["c%d" % number for number in range(1, leaf_test_design.MAX_LEFT_OUT + 1)])

    def test_a_capability_that_takes_only_a_carried_file_out_of_the_tree_is_named_too(self):
        # The tree a designed file is also run in leaves out a carried file that left the edition with its
        # capability, also where that capability has no source of its own, and a file that reads it is refused
        # with that capability's id. Before, the designer was told only of capabilities whose source is gone:
        # here of nothing at all, and not even that the job leaves capabilities out.
        from nanolize import scope_baseline
        plan = {"capabilities": [{"id": "kept", "label": "Kept", "files": ["kept.py"]},
                                 {"id": "tables", "label": "Tables", "paths": ["tables"], "files": []},
                                 {"id": "notes", "label": "Notes", "paths": ["notes"], "files": []}],
                "selection": {"kept": ["kept"], "removed": ["tables", "notes"], "carry_left_out": ["tables/codes.json"]},
                "manifest": {"carry": ["tables/codes.json"]}}
        self.assertEqual(scope_baseline.lists(plan)["resources"], {"tables/codes.json": ["tables"]})   # what the tree leaves out
        self.assertEqual(leaf_test_design._left_out(plan), {"labels": ["Tables"], "ids": ["tables"], "more": 0})
        # A removed capability under which nothing leaves the tree is still not named.
        self.assertIsNone(leaf_test_design._left_out({**plan, "selection": {"kept": ["kept"], "removed": ["tables", "notes"]}}))

    def test_the_capabilities_left_out_are_read_from_the_jobs_record_and_never_from_the_lending_rule(self):
        # The tree's own list asks the lending rule once for every removed capability, and each answer walks
        # every capability's files: that was paid at the start of every design call (18 seconds on a plan of
        # 200 capabilities). The job recorded those lists when it built the tree, and a refusal for the scope
        # names a capability from them: they are read where the job has them, and the plan alone where not.
        from nanolize import execution, scope_baseline, source_reference
        plan = {"capabilities": [{"id": "kept", "label": "Kept", "files": ["kept.py"]},
                                 {"id": "tables", "label": "Tables", "paths": ["tables"], "files": []},
                                 {"id": "notes", "label": "Notes", "paths": ["notes"], "files": ["notes/gone.py"]}],
                "selection": {"kept": ["kept"], "removed": ["tables", "notes"], "carry_left_out": ["tables/codes.json"]},
                "manifest": {"carry": ["tables/codes.json"]}, "git_head": "a" * 40}
        asked = AssertionError("the lending rule was asked")
        with patch.object(scope_baseline, "lists", side_effect=asked), patch.object(source_reference, "resources", side_effect=asked):
            self.assertEqual(leaf_test_design._left_out(plan), {"labels": ["Tables", "Notes"], "ids": ["tables", "notes"], "more": 0})
            # The job's record: the owners in its lists, and no other capability (here the tree spared notes' file
            # as one of the verifier's own, so nothing of notes is left out and no refusal can name it).
            recorded = {"source": {}, "resources": {"tables/codes.json": ["tables"]}}
            self.assertEqual(leaf_test_design._left_out(plan, recorded), {"labels": ["Tables"], "ids": ["tables"], "more": 0})
            self.assertIsNone(leaf_test_design._left_out(plan, {"source": {}, "resources": {}}))
        self.assertEqual(scope_baseline.carried_left(plan), {"tables/codes.json": ["tables"]})
        # What the design step hands the design: the record's lists, where they are the lists of this plan's tree.
        import inspect
        from nanolize.job_tools import freeze
        from nanolize.capability_verification import plan_digest

        def handed(runs, plan=plan):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / scope_baseline.RECORD).write_text(json.dumps({"checks": {}, "runs": runs, "removed": recorded}))
                return execution._scope_removed(Path(directory), plan)
        ran = {"plan_sha256": plan_digest(plan), "commit": "a" * 40, "status": "passed"}
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(execution._scope_removed(Path(directory), plan), {})    # no tree was built
        self.assertEqual(handed([ran]), {"removed": recorded})
        for status in execution.SCOPE_BUILT:
            self.assertEqual(handed([{**ran, "status": status}]), {"removed": recorded}, status)
        self.assertEqual(handed([{**ran, "commit": "b" * 40}]), {})                            # a tree of another commit
        # The record lives across the plans of one job, and its lists are written by a run that built its tree.
        # Before, the commit alone was asked: where the job had planned again at the same commit (it settled
        # what it cannot verify), or the newest plan's tree was not built, the designers were told what the
        # plan before removed: also a capability the plan now keeps, and not one it newly removes.
        earlier = {"plan_sha256": "A", "commit": "a" * 40, "status": "passed"}
        for reason in ("tree_not_built", "verifier_files_unknown", "step_raised"):
            self.assertEqual(handed([earlier, {**ran, "status": "unavailable", "reason": reason}]), {}, reason)
        self.assertEqual(handed([earlier]), {})                           # the newest run is another plan's
        self.assertEqual(handed([ran, earlier]), {})
        settled = {**plan, "selection": {**plan["selection"], "kept": ["kept", "notes"], "removed": ["tables"]}}
        self.assertEqual(handed([ran], settled), {})                      # planned again: the run is the plan before's
        # And whatever lists reach the design, a capability the plan keeps is never named as left out.
        stale = {"source": {"notes/gone.py": ["notes"]}, "resources": {"tables/codes.json": ["tables"]}}
        self.assertEqual(leaf_test_design._left_out(settled, stale), {"labels": ["Tables"], "ids": ["tables"], "more": 0})
        # The lists have one writer, behind the build and before any way a run of SCOPE_BUILT ends.
        step = inspect.getsource(freeze._scope_run_in)
        written = step.index('record["removed"] = ')
        for before in ('_ScopeUnavailable("verifier_files_unknown"', '_ScopeUnavailable("tree_not_built"'):
            self.assertLess(step.index(before), written)
        self.assertLess(written, step.index('status="not_prepared"'))
        self.assertEqual(step.count('record["removed"] = '), 1)
        self.assertIn("**_scope_removed(job_dir, plan)", inspect.getsource(execution._freeze_designed_tests))


class ErrorCaseNoteTests(unittest.TestCase):
    """A leaf whose accepted files kill only by cases that expect an error is asked once more, never refused."""

    REJECTS = ("import unittest\nimport extra\n\n\ndef test_negative():\n"
               "    with unittest.TestCase().assertRaises(ValueError):\n        extra.export(-1)\n")
    VALUE = "import extra\n\n\ndef test_two():\n    assert extra.export(2) == '2'\n"

    def design(self, rounds, first=None, then=None, second=False, workers=None):
        """A design of leaf extra whose designer answers ``first`` (a file of error cases alone) and, once its
        feedback holds the note, ``then`` (a file with a case that returns a value; "fail": it ends without an
        answer). ``second``: with a leaf ``more`` after it, whose designer writes nothing until it is asked again.
        ``workers``: how many sessions run at once."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest, template, tree, commit, state, identity = _committed(base, {
                "more.py": "def twice(value):\n    return value * 2\n",
                "extra.py": "def export(value):\n    if value < 0:\n        raise ValueError('negative')\n"
                            "    return str(value)\n"}, [
                    {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]},
                    {"id": "more", "label": "More", "parent": "app", "paths": ["more.py"]}])
            (base / "designer.py").write_text(
                "import json, sys\n"
                "payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
                "open(sys.argv[2], 'a').write(json.dumps(payload) + '\\n')\n"
                "noted = any(item['reasons'][0] == 'error_cases_only' for item in payload['feedback'])\n"
                "files = %r if noted else %r\n"
                "if payload['leaf']['id'] == 'more':\n"
                "    files = %r if payload['feedback'] else {}\n"
                "if files == 'fail':\n    sys.exit(3)\n"
                "open(sys.argv[1], 'w').write(json.dumps({'tests': [{'path': payload['directory'] + name, 'content': text, "
                "'features': [], 'knowledge_ids': []} for name, text in sorted(files.items())]}))\n"
                % (then or {"test_value.py": self.VALUE}, first or {"test_rejects.py": self.REJECTS},
                   {"test_twice.py": "import more\n\n\ndef test_twice():\n    assert more.twice(2) == 4\n"}))
            runner = effort_runner.normalize_runner_config({"runner_argv": [
                sys.executable, "-B", str(base / "designer.py"), "{result_path}", str(base / "payloads.jsonl")]})
            accepted, rejected, failures, _ = leaf_test_design.design_tests(
                tree, commit, plan_capabilities(tree, manifest, excluded=[]), ["extra", "more"] if second else ["extra"],
                validate_policy({**POLICY, **({"runner_workers": workers} if workers else {})}),
                template, state, identity, runner, None, rounds, time.time() + 600)
            payloads = [json.loads(line) for line in (base / "payloads.jsonl").read_text().splitlines()]
            return [test["path"].rsplit("/", 1)[1] for test in accepted], rejected, failures, payloads, accepted

    def test_the_session_that_follows_the_note_takes_nothing_from_its_leaf_or_from_another(self):
        # A file refused beside the accepted one: the leaf takes the ordinary session, which reads both the
        # refusal and the note and starts from the refused file; asked for a rework it would have read no note.
        private = "import extra\n\n\ndef test_p():\n    assert extra._x\n"
        names, rejected, failures, payloads, _ = self.design(2, {"test_rejects.py": self.REJECTS, "test_private.py": private})
        self.assertEqual((names, failures), (["test_rejects.py", "test_value.py"], []))
        self.assertNotIn("wanted", payloads[1])
        self.assertEqual([item["reasons"][0] for item in payloads[1]["feedback"]], ["private_name", "error_cases_only"])
        self.assertEqual(payloads[1]["earlier_files"], ["tests/nanolize_contracts/extra/test_private.py"])
        # A session for the note that ends without an answer is the failure of a leaf that has its valid test.
        names, rejected, failures, _, _ = self.design(2, then="fail")
        self.assertEqual((names, rejected, failures), (["test_rejects.py"], [], [
            {"round": 2, "capability": "extra", "status": "failed", "revision": True}]))
        # With one worker, a leaf that still lacks a test is asked before the leaf that is asked for the note
        # alone, though that one stands first among the targets.
        names, _, failures, payloads, _ = self.design(2, second=True, workers=1)
        self.assertEqual((sorted(names), failures), (["test_rejects.py", "test_twice.py", "test_value.py"], []))
        self.assertEqual([payload["leaf"]["id"] for payload in payloads], ["extra", "more", "more", "extra"])
        # A file of that session which alone breaks importing does not make its leaf one whose import breaks:
        # the leaf has a valid test, which fails by behavior with the leaf knocked out.
        real = leaf_test_design._trial

        def trial(tree, plan, tests, policy, output, label, *arguments, **options):
            if label == 1:
                return real(tree, plan, tests, policy, output, label, *arguments, **options)
            return [], [leaf_test_design._rejection(label, test, ["knockout_breaks_import"]) for test in tests], []
        with patch.object(leaf_test_design, "_trial", trial):
            names, rejected, failures, _, _ = self.design(3)
        # No record gives the leaf up (before: a failure of status knockout_breaks_import for the round after),
        # and the round after asks it to correct the refused file as it asks any leaf.
        self.assertEqual((names, rejected[0]["reasons"], [item["round"] for item in rejected], failures),
                         (["test_rejects.py"], ["knockout_breaks_import"], [2, 3], []))

    def test_a_leaf_whose_files_kill_only_by_cases_that_expect_an_error_is_asked_for_one_that_returns_a_value(self):
        # Before: such a file was a valid test and its leaf was asked no more, though nothing in it would
        # notice a wrong result: with the leaf knocked out the case fails because another error is raised.
        names, rejected, failures, payloads, accepted = self.design(2)
        self.assertEqual((names, rejected, failures), (["test_rejects.py", "test_value.py"], [], []))
        self.assertEqual([payload["feedback"] for payload in payloads],
                         [[], [{"reasons": list(leaf_test_design.ERROR_CASES)}]])  # a note of no file, said once
        self.assertNotIn("wanted", payloads[1])  # an ordinary session: it may write a new file
        self.assertEqual(payloads[1]["existing_paths"], ["tests/nanolize_contracts/extra/test_rejects.py"])
        self.assertFalse(any(leaf_test_design.ERRORS_ONLY in test for test in accepted))  # the mark is the rounds' alone

    def test_the_note_is_given_only_while_a_round_may_follow_and_never_for_a_case_that_returns_a_value(self):
        # No round follows the last one: the file stays accepted and nobody is asked.
        names, rejected, failures, payloads, _ = self.design(1)
        self.assertEqual((names, rejected, failures, len(payloads)), (["test_rejects.py"], [], [], 1))
        # A file with a case that returns a value beside the one that expects an error gets no note.
        names, rejected, failures, payloads, _ = self.design(2, {"test_both.py": self.REJECTS + self.VALUE.split("\n", 1)[1]})
        self.assertEqual((names, rejected, failures, len(payloads)), (["test_both.py"], [], [], 1))

    def test_a_function_expects_errors_only_where_its_text_shows_nothing_else(self):
        found = leaf_test_design._expects_errors_only(
            "import pytest\nimport extra\nfrom pytest import raises\n\n\n"
            "def test_caught():\n    \"\"\"Doc.\"\"\"\n    bad = -1\n    with pytest.raises(ValueError) as info:\n"
            "        extra.export(bad)\n    assert 'negative' in str(info.value)\n\n\n"
            "def test_call_form():\n    raises(ValueError, extra.export, -1)\n\n\n"
            "@pytest.mark.parametrize('value', [-1, -2])\ndef test_rows(value):\n    with pytest.raises(ValueError):\n"
            "        extra.export(value)\n\n\n"
            "def test_value():\n    assert extra.export(2) == '2'\n\n\n"
            "def test_mixed():\n    with pytest.raises(ValueError):\n        extra.export(-1)\n    assert extra.export(2)\n\n\n"
            "def test_helper():\n    with pytest.raises(ValueError):\n        extra.export(-1)\n    check(extra)\n\n\n"
            "def test_exit():\n    with pytest.raises(SystemExit) as info:\n        extra.main()\n"
            "    assert info.value.code == 2\n\n\n"
            "def test_setup():\n    made = extra.export(2)\n    with pytest.raises(TypeError):\n        made()\n\n\n"
            "class TestA:\n    def test_twice(self):\n        with pytest.raises(ValueError):\n            extra.export(-1)\n\n"
            "    def test_unit(self):\n        with self.assertRaises(ValueError):\n            extra.export(-1)\n\n\n"
            "class TestB:\n    def test_twice(self):\n        assert extra\n")
        # Not: a result asserted beside the error, a helper that may assert, a program's exit (its status is its
        # result), a call before the block, and a name two tests share (a case names one function).
        self.assertEqual(found, {"test_caught", "test_call_form", "test_rows", "test_unit"})
        # A function that asserts a value is never one of these: a result asserted inside the block, an assertion
        # after it that reads something else than the caught error, and SystemExit named by keyword.
        self.assertEqual(leaf_test_design._expects_errors_only(
            "import pytest\nimport extra\n\n\n"
            "def test_value_inside_block():\n    with pytest.raises(ValueError):\n        assert extra.export(2) == '2'\n"
            "        extra.export(-1)\n\n\n"
            "def test_file_written():\n    with pytest.raises(ValueError) as info:\n        extra.export(-1)\n"
            "    assert open('out.txt').read() == ''\n\n\n"
            "def test_keyword_exit():\n    with pytest.raises(expected_exception=SystemExit):\n        extra.main()\n\n\n"
            "def test_no_caught_name():\n    with pytest.raises(ValueError):\n        extra.export(-1)\n"
            "    assert len('abc') == 3\n\n\n"
            "def test_error_read():\n    with pytest.raises(ValueError) as info:\n        extra.export(-1)\n"
            "    assert isinstance(info.value, ValueError) and 'negative' in str(info.value)\n"), {"test_error_read"})
        self.assertEqual(leaf_test_design._expects_errors_only("def test_x(:\n"), set())
        killed = leaf_test_design._killed_by_errors
        test = {"path": "tests/nanolize_contracts/extra/test_rejects.py", "content": self.REJECTS}
        pair = {"outcome": "killed", "kill_kind": "behavior", "failed_cases": ["tests.x.test_rejects::test_negative[a::b]"]}
        self.assertTrue(killed(test, pair))
        for other in ({**pair, "failed_cases": [*pair["failed_cases"], "tests.x.test_rejects::test_other"]},
                      {**pair, "failed_cases": []}, {**pair, "failed_cases": pair["failed_cases"] * 100},
                      {"outcome": "killed", "kill_kind": "built_product_withheld"}):
            self.assertFalse(killed(test, other))
        self.assertFalse(killed({**test, "scenario": True}, pair))  # a scenario file asserts nothing
        self.assertFalse(killed({"path": test["path"]}, pair))


class JobFactTests(unittest.TestCase):
    """The behavior-repair job fixture, in jobs that design leaf tests."""

    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def test_design_errors_never_fail_the_job(self):
        from unittest.mock import patch
        from nanolize import execution
        from nanolize.leaf_test_validity import validate_policy
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        config = {"check_validation": validate_policy({}), "runner_argv": ["codex"], "job_id": "a" * 32,
                  "created_epoch": 0, "job_timeout": 10 ** 10}
        baseline = {"leaf_coverage": {"missing": ["core"]}}
        with patch.object(execution, "_event"), \
                patch("nanolize.leaf_test_design._private_repository", side_effect=RuntimeError("fetch failed")):
            self.assertIs(execution._freeze_designed_tests(config, plan, baseline, self.root, self.base), plan)

    def test_a_prompt_catalog_that_cannot_be_used_is_no_design_that_stopped(self):
        # Before: the fault, a ValueError, was taken for a failure of the design: the step recorded "Test design
        # stopped; leaves without a valid test stay gaps" and the job went on, with the files that had just
        # passed their trial thrown away. It is the installation's fault and ends the job as one.
        from nanolize import execution, prompts
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        config = {"check_validation": validate_policy({}), "runner_argv": ["codex"], "job_id": "a" * 32,
                  "created_epoch": 0, "job_timeout": 10 ** 10}
        fault = prompts.PromptCatalogError('prompts.json entry "test_designer.feedback.answer.invalid_gpus" takes '
                                           'the slots ["limit"], not ["most"]')
        self.assertIsInstance(fault, execution.WORKER_STOPS)  # every step that lets a worker's stop pass lets it pass
        with patch.object(execution, "_event") as told, \
                patch("nanolize.leaf_test_design._private_repository", side_effect=fault):
            with self.assertRaises(prompts.PromptCatalogError):
                execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root, self.base)
        self.assertFalse(any("Test design stopped" in str(call) for call in told.call_args_list))
        self.assertFalse((self.base / "design-failure.json").exists())

    def test_a_design_event_tells_the_files_no_reviewer_judged_from_those_one_refused(self):
        # The same job: "20 proposals rejected" were 7 a reviewer refused and 13 of two reviews that were stopped.
        from nanolize import execution
        vetoed = {"path": "a.py", "capability": "core", "reasons": ["reviewer_veto", "It asserts nothing."]}
        unread = {"path": "b.py", "capability": "core", "reasons": ["not_reviewed", "review_timeout"]}
        gated = {"path": "c.py", "capability": "core", "reasons": ["knockout_survived"]}
        self.assertEqual(execution._unreviewed_designs([vetoed] * 7 + [unread] * 13),
                         " Of the 20 files not accepted, a reviewer refused 7 and 13 were not reviewed: their review "
                         "ended without a verdict for them.")
        self.assertEqual(execution._unreviewed_designs([gated, unread, {"reasons": []}]),
                         " Of the 3 files not accepted, a reviewer refused 0 and 1 were not reviewed: their review "
                         "ended without a verdict for them.")
        # Nothing to say while every file that reached a reviewer was judged: the event is what it was.
        self.assertEqual((execution._unreviewed_designs([vetoed, gated]), execution._unreviewed_designs([])), ("", ""))

    def test_a_job_bounds_design_by_its_own_time_not_by_the_knockout_budget(self):
        from nanolize import execution
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        config = {"check_validation": validate_policy({"budget_seconds": 60}), "runner_argv": ["codex"],
                  "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000}
        now = time.time()
        start_by, deadline = execution._design_window(config)
        # Rounds start for a third of the job's remaining time and design ends within half of it: the
        # minute the policy gives each run of knockouts no longer ends it.
        self.assertTrue(abs(start_by - now - 12000) < 60 and abs(deadline - now - 18000) < 60, (start_by, deadline))
        with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)) as design:
            execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                             self.base)
        designer, reviewer = design.call_args.args[-2:]
        # A reviewer reads up to eight designers' files: it has a designer's time. It had the leaf runner's own
        # 900 s, and in two jobs four of nine reviews were stopped there and lost every file of theirs.
        self.assertEqual((designer["run_timeout"], reviewer["run_timeout"]), (1800.0, 1800.0))
        window = design.call_args.kwargs
        self.assertTrue(abs(window["start_by"] - start_by) < 60 and abs(window["deadline"] - deadline) < 60, window)
        # The owner may give a designer more (or less) than that for a leaf: one job's designers were all
        # stopped at a limit no setting could change.
        config["check_validation"] = validate_policy({"budget_seconds": 60, "designer_seconds": 2400})
        import shutil
        shutil.rmtree(self.base / "design", ignore_errors=True)  # the first design's own directory
        with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)) as design:
            execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                             self.base)
        designer, reviewer = design.call_args.args[-2:]
        self.assertEqual((designer["run_timeout"], reviewer["run_timeout"]), (2400.0, 2400.0))  # more for both
        self.assertNotIn("designer_seconds", validate_policy({}))  # not in a policy its owner did not put it in
        # An owner who gives a designer less shortens the designers alone, and a leaf runner with a longer limit
        # of its own keeps it for every session.
        config["check_validation"] = validate_policy({"budget_seconds": 60, "designer_seconds": 600})
        shutil.rmtree(self.base / "design", ignore_errors=True)
        with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)) as design:
            execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                             self.base)
        designer, reviewer = design.call_args.args[-2:]
        self.assertEqual((designer["run_timeout"], reviewer["run_timeout"]), (600.0, 1800.0))
        self.assertEqual(execution._leaf_session({"run_timeout": 3600.0}, {"designer_seconds": 2400})["run_timeout"], 3600.0)
        # A limit longer than the time rounds may start in is not what a designer gets: the job says which it is.
        config["check_validation"] = validate_policy({"budget_seconds": 60, "designer_seconds": 14400})
        shutil.rmtree(self.base / "design", ignore_errors=True)
        with patch.object(execution, "_event") as event, patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)):
            execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                             self.base)
        said = [call.args[2] for call in event.call_args_list if call.args[2].startswith("Designing tests")]
        self.assertEqual(len(said), 1)
        self.assertRegex(said[0], r"A designer gets 119\d\d s, not the 14400 s of designer_seconds")
        config["check_validation"] = validate_policy({"budget_seconds": 60, "designer_seconds": 2400})
        shutil.rmtree(self.base / "design", ignore_errors=True)
        with patch.object(execution, "_event") as event, patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)):
            execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                             self.base)
        self.assertIn("Designing tests for 1 selected leaves without a valid test.",
                      [call.args[2] for call in event.call_args_list])  # nothing to add when the limit fits
        # Review: a cut of the default limit was silent, and minutes rounded to "40 minutes, not the 40".
        for policy, seconds, said in (({"budget_seconds": 60}, 1800, r"gets 59\d s, not the 1800 s a designer has by default"),
                                      ({"budget_seconds": 60, "designer_seconds": 2400}, 7190,
                                       r"gets 239\d s, not the 2400 s of designer_seconds")):
            config.update(check_validation=validate_policy(policy), created_epoch=time.time(), job_timeout=seconds)
            shutil.rmtree(self.base / "design", ignore_errors=True)
            with patch.object(execution, "_event") as event, patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)):
                execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                                 self.base)
            texts = [call.args[2] for call in event.call_args_list if call.args[2].startswith("Designing tests")]
            with self.subTest(seconds=seconds):
                self.assertEqual(len(texts), 1)
                self.assertRegex(texts[0], said)
        for wrong in (30, 20000, "long", True):
            with self.assertRaisesRegex(ValueError, "designer_seconds must be a number"):
                validate_policy({"designer_seconds": wrong})

    def test_a_design_that_committed_files_says_that_the_capture_is_the_jobs_next_step(self):
        # A real job's page showed "Accepted 26 designed tests ..." for 22 minutes more: the capture that
        # followed inside the step ran all 62 checks with their validation and said nothing. The step now ends
        # at its commit and says what the job's next step, the capture, will run.
        from unittest.mock import DEFAULT, Mock
        from nanolize import execution
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        designed = {**plan, "git_head": "1" * 40, "checks": {"retained": [{"name": "suite"}, {"name": "designed"}]}}
        config = {"check_validation": validate_policy({}), "runner_argv": ["codex"], "job_id": "a" * 32,
                  "created_epoch": time.time(), "job_timeout": 36000}
        accepted = [{"path": "tests/nanolize_contracts/core/test_read.py", "capability": "core",
                     "check": {"name": "designed"}}]
        call = {}
        with patch.object(execution, "_event") as event, patch.object(execution, "_replan", return_value=designed), \
                patch.object(execution.scoped, "capture_capability_baseline") as capture, \
                patch.multiple("nanolize.leaf_test_design", _private_repository=DEFAULT, commit_tests=DEFAULT,
                               _with_tests=DEFAULT, design_tests=Mock(return_value=(accepted, [], [], None))):
            result = execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}}, self.root,
                                                      self.base, call=call)
        said = [(item.args[2], item.kwargs.get("event_codes")) for item in event.call_args_list]
        self.assertIs(result, designed)
        capture.assert_not_called()  # before: the whole original baseline, inside the step
        self.assertTrue(said[-2][0].startswith("Accepted 1 designed tests for 1 leaves"), said)
        self.assertEqual(said[-1], (
            "Committed 1 designed files on the original. The original baseline is captured again with them by the "
            "job's next step: 2 checks, validating leaf tests with repeated runs and leaf knockouts.",
            ["designed_tests_baseline"]))
        # What the capture that follows needs to drop the design, should the original change under it.
        self.assertEqual(call["committed"], {"leaves": ["core"], "migrate": {}, "left_out": [], "accepted": [
            {"capability": "core", "path": "tests/nanolize_contracts/core/test_read.py"}]})

    def test_a_non_codex_job_runner_without_a_leaf_runner_skips_the_design(self):
        # Before: codex exec ran with the job runner's foreign model.
        from nanolize import execution
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        config = {"check_validation": validate_policy({}), "runner_argv": ["claude", "--model", "opus"],
                  "created_epoch": 0, "job_timeout": 10 ** 10}
        baseline = {"leaf_coverage": {"missing": ["core"]}}
        with patch.object(execution, "_event") as event, patch("nanolize.leaf_test_design.design_tests") as design:
            self.assertIs(execution._freeze_designed_tests(config, plan, baseline, self.root, self.base), plan)
        design.assert_not_called()
        self.assertEqual([call.kwargs["event_codes"] for call in event.call_args_list], [["leaf_runner_unconfigured"]])

    def test_a_job_says_in_an_event_which_leaf_no_designer_is_asked_for_again_and_what_is_missing(self):
        # The original's own code asks for a module that is not there where the job's checks run. Every file a
        # designer writes for the leaf fails on the original for it, which no designer can change: the job
        # says so at once in an event that names the leaf and the module, and the second round does not ask.
        (self.base / "facts.py").write_text(RUNNER)
        (self.root / "tests/run_told.py").write_text(RUN_TOLD)
        (self.root / "extra.py").write_text("def export(value):\n    import absent_dependency\n    return str(value)\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A feature that needs a module")
        self.manifest["checks"] += [
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        template = {"argv": [sys.executable, "-B", "tests/run_told.py", "{test_file}", "{junit_path}"], "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": writer,
                                                       "test_template": template})
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "design"),
                           timeout=180)
        said = [event["message"] for event in result["events"] if event.get("codes") == ["design_environment_missing"]]
        self.assertEqual(len(said), 1, [event["message"] for event in result["events"]])
        self.assertIn("No designer is asked again for the capability extra", said[0])
        self.assertIn("(module absent_dependency)", said[0])
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        path = "tests/nanolize_contracts/extra/test_export.py"
        self.assertEqual((record["accepted"], [(item["path"], item["reasons"][0], item["failure"]) for item in record["rejected"]]),
                         ([], [(path, "not_passing_on_original", {"errors": [
                             {"type": "ModuleNotFoundError", "origin": "candidate", "missing": "absent_dependency", "cases": 1}]})]))
        self.assertEqual(record["runner_failures"], [{"round": 2, "capability": "extra", "status": "environment_missing",
                                                      "missing": ["module absent_dependency"]}])
        # One designer session for the leaf, though a job's design has two rounds; and the record of the leaf
        # is none of the design attempts that gave nothing to review.
        asked = [json.loads(line)["payload"] for line in (self.base / "job.log").read_text().splitlines()]
        self.assertEqual([payload["leaf"]["id"] for payload in asked if "leaf" in payload], ["extra"])
        self.assertNotIn("design attempts gave nothing to review", " ".join(event["message"] for event in result["events"]))

    def test_a_job_designs_tests_for_selected_leaves_without_a_valid_one(self):
        (self.base / "facts.py").write_text(RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(FAKE_PYTEST)
        (self.root / "tests/test_values.py").write_text("from core import read\n\n\ndef test_read():\n"
                                                        "    assert read({'x': 0}, 'x', 9) == 0\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        head = self.git("rev-parse", "HEAD")
        self.manifest["checks"] += [
            {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "bin/pytest", "tests/test_values.py"]},
            # Knocking extra out changes nothing this check observes: extra has no valid test.
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        # POLICY's two minutes for each run of knockouts are less than one reviewer's timeout: design is
        # bounded by the job's time, not by them (it used to stop before its first round here).
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": writer})
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "design"),
                           timeout=180)
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        path = "tests/nanolize_contracts/extra/test_export.py"
        self.assertEqual([(item["path"], item["capability"]) for item in record["accepted"]], [(path, "extra")])
        plan = json.loads(self.private(result, "plan.json").read_text())
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == record["accepted"][0]["check"])
        self.assertEqual((check["role"], check["capabilities"], check["argv"][-2:]),
                         ("contract", ["extra"], [path, "--junitxml={junit_path}"]))
        # A designed check joins the plan without a fact record: nothing writes facts for an author.
        self.assertFalse([key for key in check.get("knowledge_ids", []) if key.startswith("fact.")])
        coverage = json.loads(self.private(result, "baseline-result.json").read_text())["leaf_coverage"]
        self.assertEqual((coverage["valid"], coverage["missing"]), (["core", "extra"], []))
        # The test is committed on the job's own branch; the caller's checkout is untouched.
        self.assertEqual(self.git("show", result["branch"] + ":" + path), JOB_TEST.strip())
        self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain")), (head, ""))
        # The design says that the baseline is captured again by the job's next step, that step says that it
        # runs, and then the contract is sealed. Before: nothing between "Accepted ..." and the first author call.
        said = [(event["message"], event.get("codes")) for event in result["events"]]
        accepted = next(index for index, (message, _) in enumerate(said) if message.startswith("Accepted 1 designed"))
        sealed = json.loads(self.private(result, "rewrite-state.json").read_text())["protected_files"]
        self.assertEqual(said[accepted + 1:accepted + 5], [
            ("Committed 1 designed files on the original. The original baseline is captured again with them by the "
             "job's next step: 4 checks, validating leaf tests with repeated runs and leaf knockouts.",
             ["designed_tests_baseline"]),
            ("Freezing the original selected checks again, as the job's plan holds them now. Validating leaf tests "
             "with repeated runs and leaf knockouts.", None),
            ("The original baseline with the designed tests is captured (ready): 0 selected leaves are still without "
             "a valid test.", ["designed_tests_baseline"]),
            (f"The contract is sealed: {len(sealed)} verifier-owned files; the verification bundle is exported.",
             ["contract_sealed"])])
        self.assertEqual(result["events"][accepted + 5]["phase"], "refactoring")


class DesignEventTests(unittest.TestCase):
    def test_the_event_of_a_design_says_how_many_attempts_gave_nothing_to_review(self):
        # A job whose 32 designer calls were all refused said "Accepted 0 designed tests for 0 leaves;
        # 0 proposals rejected", as one says in which no leaf needed a test.
        from nanolize.execution import _lost_designs
        self.assertEqual(_lost_designs([]), "")
        # A session that left drafts was taken over by a finishing session; the event says that elsewhere.
        self.assertEqual(_lost_designs([{"round": 1, "capability": "a", "status": "timeout", "drafts": 2}]), "")
        said = _lost_designs([{"round": 1, "capability": "a", "status": "failed"},
                              {"round": 2, "capability": "a", "status": "failed"},
                              {"round": 1, "capability": "b", "status": "invalid_result"},
                              {"round": 1, "capability": "c", "status": "timeout", "drafts": 1},
                              {"round": 1, "capability": "c", "status": "failed", "finishing": True}])
        self.assertEqual(said, " 4 design attempts gave nothing to review (failed: 3, invalid_result: 1); "
                               "a leaf whose attempts all ended so has no designed test.")

    def test_a_leaf_that_is_asked_no_more_for_what_the_checks_place_lacks_is_said_in_an_event_of_its_own(self):
        from nanolize import execution
        # The record of such a leaf is no design attempt that gave nothing: no session ran for it.
        failure = {"round": 2, "capability": "extra", "status": leaf_test_design.ENVIRONMENT_MISSING,
                   "missing": ["module pkg.fast"]}
        self.assertEqual(execution._lost_designs([failure]), "")
        from nanolize import run_dashboard
        self.assertEqual(run_dashboard._design_counts({"runner_failures": [failure, {"status": "failed"}]})["lost"],
                         {"failed": 1})  # the run page counts as the event does
        # The event names the leaf and what is missing, under a code a host can look for.
        said = []
        with patch.object(execution, "_event", lambda *args, **fields: said.append((args, fields))):
            execution._design_lacks("job", "extra", ["module pkg.fast", "file weights/model.bin"])
        (job_dir, phase, message), fields = said[0]
        self.assertEqual((job_dir, phase, fields), ("job", "baseline", {"event_codes": ["design_environment_missing"]}))
        self.assertIn("No designer is asked again for the capability extra", message)
        self.assertIn("(module pkg.fast, file weights/model.bin)", message)

    def test_a_job_tells_its_designers_whether_a_gpu_can_be_had_without_settling_where_its_checks_run(self):
        # What a designer is told is read from what the job's freeze settled. A design sends no probe of a
        # node, and a job that needs no GPU is not asked where one could be had: the step asks that only for a
        # claim that is measured on one.
        import os
        from nanolize import check_executor, execution
        asked = []

        def available(config):
            asked.append(config)
            return 3
        with tempfile.TemporaryDirectory() as directory, patch.object(check_executor, "check_gpus", available), \
                patch.object(check_executor, "gpu_here", lambda: False), patch.dict(os.environ):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            job_dir = Path(directory)
            # A job that settled nothing (a step called by hand), or whose checks run on this machine: whether
            # this machine has a device. The configuration is not read, and nothing is settled.
            self.assertEqual((execution._designed_gpu({}, job_dir), asked, list(job_dir.iterdir())), (False, [], []))
            (job_dir / check_executor.STATE).write_text(json.dumps({"kind": "local"}))
            self.assertEqual((execution._designed_gpu({}, job_dir), asked), (False, []))
            # Asked of the devices, not of a file's name (check_executor.gpu_visible): a device that answers
            # counts, and one the owner hid from what the worker starts does not.
            with patch.object(check_executor, "gpu_here", lambda: True), \
                    patch.object(check_executor, "gpu_models", lambda command=None: ["NVIDIA A100"]):
                self.assertIs(execution._designed_gpu({}, job_dir), True)
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                    self.assertIs(execution._designed_gpu({}, job_dir), False)
                with patch.object(check_executor, "gpu_models", lambda command=None: []):
                    self.assertIs(execution._designed_gpu({}, job_dir), False)
            # A job whose checks run on a node: how many GPUs a batch of its checks can be given
            # (check_executor.check_gpus), by what its settings say of where such a batch goes.
            (job_dir / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
            self.assertEqual((execution._designed_gpu({"job": 1}, job_dir), asked), (3, [{"job": 1}]))
        with tempfile.TemporaryDirectory() as directory, patch.object(check_executor, "gpu_here", lambda: False), patch.dict(os.environ):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            job_dir = Path(directory)
            job = {"job_dir": str(job_dir), "check_executor": {"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu"}}
            (job_dir / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
            self.assertEqual(execution._designed_gpu(job, job_dir), 1)  # a partition for the batches that need GPUs
            self.assertEqual(execution._designed_gpu({**job, "manifest": {"checks": [{"name": "train", "gpus": 4}]}}, job_dir), 4)
            self.assertEqual(execution._designed_gpu({"job_dir": str(job_dir), "check_executor": {"kind": "slurm"}}, job_dir), 0)
            # What the job found outweighs what its settings promise: a batch that asked for one GPU and got
            # none (it waited its time out, or no node has one) leaves none to offer, and one that asked for
            # four leaves three. Before: only a wait was kept, so after a refusal the next design was told
            # again that a GPU can be had (review F-13).
            (job_dir / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "gpus_not_had": 1}))
            self.assertEqual(execution._designed_gpu(job, job_dir), 0)
            (job_dir / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "gpus_not_had": 4}))
            self.assertEqual(execution._designed_gpu({**job, "manifest": {"checks": [{"name": "train", "gpus": 8}]}}, job_dir), 3)
            # Kept on this machine by the variable, its checks run here whatever it settled.
            os.environ[check_executor.ENVIRONMENT] = "local"
            self.assertEqual(execution._designed_gpu(job, job_dir), False)


if __name__ == "__main__":
    unittest.main()
