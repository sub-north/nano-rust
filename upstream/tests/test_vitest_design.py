# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test design for an ES-module project: vitest files instead of pytest files, with a stand-in for node."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_validity import POLICY

from nanolize import (
    dependencies,
    design_static,
    design_static_es,
    ecosystems,
    effort_runner,
    execution,
    execution_readiness,
    graph_contract,
    leaf_test_design,
)
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/extra/"
GOOD = ('import { describe, expect, test } from "vitest";\nimport { TABLE } from "../../../src/extra.js";\n\n'
        'describe("table", () => {\n  test("holds ok", () => { expect(TABLE.ok).toBe(200); expect(200).toBe(200); });\n});\n')
# A file with a second case that passes whatever the leaf holds, and the file with that case corrected.
PAIR = GOOD.replace("\n});\n", '\n  test("holds missing", () => { expect(TABLE).toBe(TABLE); expect(404).toBe(404); });\n});\n')
CORRECTED = PAIR.replace("expect(TABLE).toBe(TABLE)", "expect(TABLE.missing).toBe(404)")
# A stand-in for node with vitest: it reports one case for each test of the file it is given, by the file's
# text alone. A case passes when each ``expect(<number>).toBe(<number>)`` of the file names one number twice.
NODE = """#!%s -B
import os, re, sys
arguments = sys.argv[1:]
path = next(word for word in arguments if word.endswith(".test.ts"))
report = next(word.split("=", 1)[1] for word in arguments if word.startswith("--outputFile="))
included = open("vitest.include").read().split() if os.path.exists("vitest.include") else None
if included and not path.startswith(included[0]):
    # A project whose configuration collects test files by its own patterns: a file elsewhere is not run,
    # and the run fails, or passes where the configuration says so (passWithNoTests).
    print("No test files found, exiting with code 1")
    open(report, "w").write("<testsuites></testsuites>")
    sys.exit(0 if "passWithNoTests" in included else 1)
text = open(path).read()
passed = all(left == right for left, right in re.findall(r"expect\\((\\d+)\\)\\.toBe\\((\\d+)\\)", text))
names = re.findall(r'test\\("([^"]+)"', text)
with open(report, "w") as stream:
    stream.write("<testsuites><testsuite name=%%r>" %% path + "".join(
        '<testcase classname="%%s" name="table &gt; %%s">%%s</testcase>' %% (path, name, "" if passed else "<failure/>")
        for name in names) + "</testsuite></testsuites>")
sys.exit(0 if passed and names else 1)
""" % sys.executable
# A designer: it writes the files of its mode into its workspace and lists them; what it was told is logged.
RUNNER = """import json, os, subprocess, sys
mode, result, log = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
files = %(files)r[mode]
os.makedirs(payload["directory"], exist_ok=True)
for name, text in files.items():
    with open(payload["directory"] + name, "w") as stream:
        stream.write(text)
# What the program for vitest files says of the files, run as a designer runs it: by an interpreter that sees no nanolize.
checked = subprocess.run([sys.executable, "-I", %(checker)r, *[payload["directory"] + name for name in sorted(files)]],
                         capture_output=True, text=True).stdout.splitlines() if os.path.exists(%(checker)r) else None
with open(log, "a") as stream:
    stream.write(json.dumps({"payload": payload, "prompt": [line for line in lines if not line.startswith("{")],
                             "program": os.path.exists(%(script)r), "checked": checked,
                             "listed": open(%(names)r).read() if os.path.exists(%(names)r) else None}) + "\\n")
open(result, "w").write(json.dumps({"tests": [{"path": payload["directory"] + name, "features": [], "knowledge_ids": []}
                                               for name in files]}))
"""
FILES = {
    "good": {"table.test.ts": GOOD},
    # On a manifest with an external contract: an export it fixes, one it does not, a whole module, a file
    # taken by the project's own name, a type.
    "contract": {"table.test.ts": GOOD,
                 "other.test.ts": GOOD.replace('import { TABLE }', 'import { TABLE, HIDDEN }'),
                 "whole.test.ts": GOOD + 'import * as core from "../../../src/core.js";\n',
                 "named.test.ts": GOOD + 'import { run } from "fixture/src/core.js";\n',
                 "typed.test.ts": GOOD + 'import type { Kind } from "../../../src/core.js";\n'},
    # On a manifest whose contract fixes an export that starts with an underscore: that export by its name and
    # by a string, one the contract does not fix, and a member so named.
    "listed": {"legacy.test.ts": GOOD.replace("import { TABLE }", "import { TABLE, _legacy }").replace(
                   "expect(TABLE.ok)", "expect(_legacy.ok)"),
               "string.test.ts": GOOD.replace("import { TABLE }", 'import { TABLE, "_legacy" as legacy }'),
               "hidden.test.ts": GOOD.replace("import { TABLE }", 'import { TABLE, "_hidden" as hidden }'),
               "member.test.ts": GOOD.replace("expect(TABLE.ok)", "expect(TABLE._ok)")},
    # Two files of one leaf, the second with two cases (PAIR): a review vetoes it, and it is corrected.
    "pair": {"table.test.ts": GOOD, "pair.test.ts": PAIR},
    # A file that calls the project in the callback of its describe, outside its test, one that calls it in a
    # hook that runs once, and one that calls it at its top.
    "late": {"table.test.ts": GOOD.replace('describe("table", () => {\n', 'describe("table", () => {\n  const rows = TABLE.rows();\n')},
    "hook": {"table.test.ts": GOOD.replace("import { describe, expect, test }", "import { beforeAll, describe, expect, test }").replace(
        'describe("table", () => {\n', 'describe("table", () => {\n  beforeAll(() => { TABLE.rows(); });\n')},
    "top": {"table.test.ts": GOOD.replace('\n\ndescribe(', '\nconst rows = TABLE.rows();\n\ndescribe(')},
    "mixed": {"table.test.ts": GOOD,
              "fails.test.ts": GOOD.replace("expect(200).toBe(200)", "expect(200).toBe(404)"),
              "mocked.test.ts": GOOD + 'vi.mock("../../../src/extra.js");\n',
              "test_table.py": "import extra\n\n\ndef test_table():\n    assert extra\n",
              "Table.test.ts": GOOD},
}


class VitestRuleTests(unittest.TestCase):
    NODE_CHECK = {"name": "vitest", "argv": ["/env/bin/node", "node_modules/vitest/vitest.mjs", "run", "--reporter=default",
                                             "--reporter=junit", "--outputFile.junit={junit_path}"],
                  "compare": "exit", "timeout": 600, "env": {"PATH": "/env/bin"}, "capabilities": ["core"]}
    TEMPLATE = {"argv": ["/env/bin/node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                         "--outputFile={junit_path}"], "env": {"PATH": "/env/bin"}, "timeout": 600}

    def test_the_command_for_one_file_says_which_files_a_design_writes(self):
        for argv, kind in ((["python", "-m", "pytest", "{test_file}"], "python"), (["/venv/bin/python3.11", "-m", "pytest"], "python"),
                           (["/env/bin/node", "node_modules/vitest/vitest.mjs"], "node"), (["npx", "vitest"], "node"),
                           (["pnpm", "exec", "vitest", "run"], "node"), (["npx", "--no-install", "vitest"], "node"),
                           (["yarn", "vitest", "run", "{test_file}"], "node"),
                           # The ecosystem's program without its runner: another runner's files are not designed.
                           (["npx", "mocha", "{test_file}"], "python"), (["node", "run.mjs", "{test_file}"], "python"),
                           (["node", "--test", "{test_file}"], "python"), (["npm", "run", "vitest"], "python"),
                           (["npx", "vitest@3", "run"], "python"),
                           (["tox", "-e", "py"], "python"), (["make", "test"], "python")):
            with self.subTest(argv=argv):
                self.assertEqual(leaf_test_design.designed_for({"argv": argv}), kind)
        # A leaf is asked for tests of its own ecosystem alone; what holds no source a job designs tests for
        # is asked by a design of pytest files, as it always was.
        for files, python, node in ((["a.py"], True, False), (["a.ts"], False, True), (["a.py", "a.ts"], True, False),
                                    (["data.json"], True, False), (["main.go"], True, False), (["types.d.ts"], True, False)):
            with self.subTest(files=files):
                self.assertEqual((leaf_test_design.asked(files, "python"), leaf_test_design.asked(files, "node")), (python, node))
        self.assertEqual(leaf_test_design._test_file("python"), r"test_[a-z0-9_]+\.py")
        self.assertEqual(leaf_test_design._test_file("node"), ecosystems.get("node").designed_test["pattern"])

    def test_a_job_takes_the_command_from_a_retained_check_that_starts_vitest(self):
        plan = {"checks": {"retained": [{"name": "vitest"}, {"name": "script"}]},
                "manifest": {"checks": [{"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["core"]},
                                        self.NODE_CHECK]}}
        self.assertEqual(execution._test_template(plan), self.TEMPLATE)
        leaf_test_design._template(self.TEMPLATE)  # a command test design takes
        # The runner where a package manager links it, by its package's directory.
        linked = "node_modules/.pnpm/vitest@3.2.4/node_modules/vitest/dist/cli.js"
        self.assertEqual(leaf_test_design.designed_template({"argv": ["node", "--no-warnings", linked, "run", "src"]})["argv"],
                         ["node", "--no-warnings", linked, *self.TEMPLATE["argv"][2:]])
        # A pytest check of the selection comes first, as before; so does the owner's own command.
        pytest = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["core"]}
        both = {"checks": {"retained": [{"name": "vitest"}, {"name": "suite"}]}, "manifest": {"checks": [self.NODE_CHECK, pytest]}}
        self.assertEqual(execution._test_template(both)["argv"], ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"])
        owned = {"argv": ["node", "run.mjs", "{test_file}", "{junit_path}"]}
        self.assertEqual(execution._test_template(plan, {"test_template": owned}), owned)
        # A selection with Python source is asked for pytest files and for nothing else: for it the vitest of
        # a retained check is no command, and the answer is what it always was (none).
        kept = {"selection": {"kept": ["core"]}, "capabilities": [{"id": "core", "files": ["src/core.ts"]},
                                                                 {"id": "tool", "files": ["tool/gen.py"]}]}
        self.assertEqual(execution._test_template({**plan, **kept}), self.TEMPLATE)
        self.assertIsNone(execution._test_template({**plan, **kept, "selection": {"kept": ["core", "tool"]}}))

    def test_a_check_that_starts_vitest_through_a_launcher_is_resolved_to_the_installed_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            installed = base / "project" / "node_modules"
            (installed / "vitest").mkdir(parents=True)
            (installed / "vitest" / "vitest.mjs").write_text("")
            (base / "bin").mkdir()
            for name in ("npx", "node"):
                (base / "bin" / name).write_text("")
            lent = [{"path": "node_modules", "directory": str(installed)}]
            elsewhere = [{"path": "packages/a/node_modules", "directory": str(installed)}]
            tail = self.TEMPLATE["argv"][2:]
            for argv, start in ((["npx", "vitest", "run"], ["node", "node_modules/vitest/vitest.mjs"]),
                                (["pnpm", "exec", "vitest", "run", "--coverage"], ["node", "node_modules/vitest/vitest.mjs"]),
                                # The interpreter beside the launcher, where the launcher is named with its directory.
                                ([str(base / "bin" / "npx"), "vitest"], [str(base / "bin" / "node"), "node_modules/vitest/vitest.mjs"]),
                                ([str(base / "bin" / "pnpm"), "vitest"], [str(base / "bin" / "node"), "node_modules/vitest/vitest.mjs"]),
                                ([str(base / "project" / "pnpm"), "vitest"], ["node", "node_modules/vitest/vitest.mjs"])):
                with self.subTest(argv=argv):
                    check = {"name": "suite", "argv": argv, "env": {"PATH": "/env/bin"}, "timeout": 300}
                    self.assertEqual(leaf_test_design.designed_template(check, lent),
                                     {"argv": [*start, *tail], "env": {"PATH": "/env/bin"}, "timeout": 300})
                    self.assertFalse(leaf_test_design.unresolved(check, lent))
                    # No lent directory holds the runner at the place the command names: no command, and said.
                    for other in ((), elsewhere, [{"path": "node_modules", "directory": str(base / "bin")}]):
                        self.assertIsNone(leaf_test_design.designed_template(check, other))
                        self.assertTrue(leaf_test_design.unresolved(check, other))
            # A check that names the runner's file needs no lent directory, and one of another runner is not
            # one that could not be resolved.
            self.assertFalse(leaf_test_design.unresolved(self.NODE_CHECK))
            for argv in (["npx", "mocha"], ["npm", "run", "test"], ["python", "-m", "pytest"]):
                self.assertFalse(leaf_test_design.unresolved({"argv": argv}, lent))
            # The job's command: the launcher's check with the manifest's dependency directories.
            plan = {"checks": {"retained": [{"name": "suite"}]}, "selection": {"kept": ["core"]},
                    "capabilities": [{"id": "core", "files": ["src/core.ts"]}],
                    "manifest": {"checks": [{"name": "suite", "argv": ["npx", "vitest", "run"]}], "dependency_directories": lent}}
            self.assertEqual(execution._test_template(plan)["argv"], ["node", "node_modules/vitest/vitest.mjs", *tail])
            self.assertTrue(execution._designs_for(plan))
            plan["manifest"]["dependency_directories"] = []
            self.assertIsNone(execution._test_template(plan))
            self.assertRegex(execution._no_test_template(plan), "The retained check suite starts vitest through a launcher")
            plan["manifest"]["checks"][0]["argv"] = ["npx", "mocha"]
            self.assertRegex(execution._no_test_template(plan), "No retained check starts vitest")
            # A selection with Python source is told what it always was.
            plan["capabilities"][0]["files"] = ["src/core.ts", "tool/gen.py"]
            self.assertEqual(execution._no_test_template(plan), "No retained pytest check shows how to run one test file")
        # No command where no retained check starts the runner: a check that is not retained, a script run by
        # npm, node's own test runner, another interpreter.
        for checks, retained in (([self.NODE_CHECK], []), ([{"name": "a", "argv": ["npm", "run", "test"]}], ["a"]),
                                 ([{"name": "a", "argv": ["node", "--test", "{junit_path}"]}], ["a"]),
                                 ([{"name": "a", "argv": ["go", "test", "./..."]}], ["a"])):
            with self.subTest(checks=checks):
                self.assertIsNone(execution._test_template({"checks": {"retained": [{"name": name} for name in retained]},
                                                            "manifest": {"checks": checks}}))

    def test_a_job_of_es_modules_is_asked_for_what_its_design_needs_and_not_for_a_pytest_command(self):
        def refusal(check, files=("src/core.ts",), **policy):
            plan = {"selection": {"kept": ["app", "core"]}, "checks": {"retained": [{"name": check["name"]}]},
                    "capabilities": [{"id": "app", "files": []}, {"id": "core", "files": list(files)}],
                    "manifest": {"checks": [check]}}
            return execution._unconfigured_leaf_steps({"runner_argv": [sys.executable, "runner.py"]}, plan,
                                                      validate_policy({**POLICY, **policy}))
        session = [sys.executable, "designer.py", "{result_path}"]
        self.assertTrue(ecosystems.get("node").designs)
        # A retained check starts vitest: the command for a designed file is there, and what is missing is
        # asked for as it is of a Python project.
        self.assertIn("the test designers have no runner", refusal(self.NODE_CHECK))
        self.assertIsNone(refusal(self.NODE_CHECK, runner_argv=session))
        self.assertIsNone(refusal(self.NODE_CHECK, design=False))
        # No check starts vitest (the tests are another runner's, or a script runs them): no designed file
        # could run, so nothing is designed and the job is not refused for a command of pytest's form.
        for check in ({"name": "mocha", "argv": ["node", "node_modules/mocha/bin/mocha.js"], "capabilities": ["core"]},
                      {"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["core"]}):
            with self.subTest(check=check["name"]):
                self.assertIsNone(refusal(check))
                self.assertIsNone(refusal(check, runner_argv=session))
        # With the owner's own command for vitest the design is on again, and its runner is asked for. A
        # command of the owner's that starts another runner designs nothing here, so nothing is asked for.
        script = {"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["core"]}
        owned = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--outputFile={junit_path}"]}
        self.assertIn("the test designers have no runner", refusal(script, test_template=owned))
        for argv in (["node", "run-one.mjs", "{test_file}", "{junit_path}"], ["npx", "mocha", "{test_file}", "{junit_path}"]):
            self.assertIsNone(refusal(script, test_template={"argv": argv}))
        # A selection that holds Python source is asked for pytest files, whatever else it holds: with a vitest
        # check alone it is refused for the want of a pytest command, as it was before a job designed vitest files.
        for files in (["pkg/core.py"], ["pkg/core.py", "src/core.ts"]):
            with self.subTest(files=files):
                self.assertIn("nothing says how to run one designed test file: the selection retains no pytest check",
                              refusal(self.NODE_CHECK, files, runner_argv=session))

    def test_a_selection_without_a_check_is_verified_by_a_design_that_asks_it(self):
        # No check is retained: only a design could verify a rewrite, and only one that asks this selection.
        plan = {"selection": {"kept": ["app", "core"]}, "checks": {"retained": []}, "inventory": ["src/core.ts"],
                "capabilities": [{"id": "app", "files": []}, {"id": "core", "parent": "app", "files": ["src/core.ts"]}],
                "manifest": {"checks": [], "capabilities": [], "knowledge": {}}}
        def refused(argv):
            return execution._unverifiable(plan, validate_policy({**POLICY, "test_template": {"argv": argv}}))
        self.assertIsNone(refused(self.TEMPLATE["argv"]))
        self.assertRegex(refused(["npx", "mocha", "{test_file}", "{junit_path}"]), "^Nothing would verify a rewrite of this selection")

    def test_a_selection_no_command_serves_is_told_so_where_its_review_starts(self):
        def note(check, files=("src/core.ts",), lent=(), policy=None):
            plan = {"selection": {"kept": ["app", "core"]}, "checks": {"retained": [{"name": check["name"]}]},
                    "capabilities": [{"id": "app", "files": []}, {"id": "core", "parent": "app", "files": list(files)}],
                    "manifest": {"checks": [check], "dependency_directories": list(lent)}}
            found = execution_readiness._undesigned(plan, policy)
            self.assertEqual([(item["code"], item["capabilities"]) for item in found], [("design_not_available", ["core"])][:len(found)])
            return found[0]["detail"] if found else None
        jest = {"name": "mocha", "argv": ["node", "node_modules/mocha/bin/mocha.js"], "capabilities": ["core"]}
        launched = {"name": "suite", "argv": ["npx", "vitest", "run"], "capabilities": ["core"]}
        vitest = {"argv": ["npx", "vitest", "run", "{test_file}", "--outputFile={junit_path}"]}
        self.assertIsNone(note(self.NODE_CHECK))  # a test can be designed: the refusals stand
        # Not refused at the Submit (above), and nothing is designed: said, with which it is.
        self.assertRegex(note(jest), "^No test is designed for this selection as it stands: no retained check starts vitest.*"
                                     "Its 1 capabilities with source \\(core\\) get no designer.*test_template.*untested=rewrite")
        self.assertRegex(note(launched), "the retained check suite starts vitest through a launcher, and no dependency directory")
        self.assertRegex(note(jest, policy={"test_template": {"argv": ["npx", "mocha", "{test_file}", "{junit_path}"]}}),
                         "^No test is designed for this selection as it stands: none of its 1 capabilities with source "
                         "\\(core\\) is asked. The command for one designed test file is taken for a pytest command "
                         "\\(it does not start vitest or jest\\), and their source is of another ecosystem")
        self.assertIsNone(note(jest, policy={"test_template": vitest}))
        # A selection with Python source is refused for what it lacks, as it was: no note.
        self.assertIsNone(note(jest, ["pkg/core.py", "src/core.ts"]))
        # Source of no ecosystem a job designs tests for: the note there was.
        self.assertRegex(note(jest, ["tool/main.go"]), "whatever the leaf test policy says: none of its 1 capabilities with source")

    def test_the_note_of_a_selection_without_source_a_job_designs_for_says_what_a_pytest_command_asks(self):
        # A selection none of whose capabilities holds Python, TypeScript or JavaScript source (Ruby here) was
        # told "No test is designed for this selection, whatever the leaf test policy says". That was so of a
        # job without a pytest command. With one, the policy's test_template or a retained pytest check's, a
        # design asks such a capability for pytest files (leaf_test_design.asked), and the note said the
        # opposite to the owner who had given the command. It now says what no policy gives (a test in the
        # language of the source) and what the command for one designed test file decides.
        ruby = {"name": "suite", "argv": ["ruby", "test/all.rb"], "capabilities": ["core"]}
        pytest = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["core"]}
        own = {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        neither = {"argv": ["go", "test", "{test_file}", "{junit_path}"]}  # starts no runner a job designs files for

        def plan(check):
            return {"selection": {"kept": ["app", "core"]}, "checks": {"retained": [{"name": check["name"]}]},
                    "capabilities": [{"id": "app", "files": []}, {"id": "core", "parent": "app", "files": ["lib/tool.rb"]}],
                    "manifest": {"checks": [check], "dependency_directories": []}}
        # What the functions say: such a capability is asked by a design of pytest files and by no other,
        self.assertIsNone(leaf_test_design.kind_of(["lib/tool.rb"]))
        self.assertTrue(leaf_test_design.asked(["lib/tool.rb"], ecosystems.PYTHON))
        self.assertFalse(leaf_test_design.asked(["lib/tool.rb"], ecosystems.NODE))
        # and a command is taken for a pytest command unless it starts vitest or Jest.
        self.assertEqual([leaf_test_design.designed_for(template) for template in (own, neither, self.TEMPLATE)],
                         [ecosystems.PYTHON, ecosystems.PYTHON, ecosystems.NODE])
        # The job's command: the owner's, else a retained pytest check's, else none for this selection.
        self.assertIsNone(execution._test_template(plan(ruby)))
        self.assertEqual(leaf_test_design.designed_for(execution._test_template(plan(pytest))), ecosystems.PYTHON)
        details = set()
        for name, check, template, asked in (
                ("no command", ruby, None, []),
                ("the owner's pytest command", ruby, own, ["core"]),
                ("a retained pytest check", pytest, None, ["core"]),
                ("the owner's command that starts neither runner", ruby, neither, ["core"]),
                ("the owner's vitest command", ruby, self.TEMPLATE, []),
                ("the owner's vitest command beside a retained pytest check", pytest, self.TEMPLATE, [])):
            with self.subTest(name):
                policy = None if template is None else {"test_template": template}
                self.assertEqual(sorted(execution._asked_by_design(plan(check), policy)), asked)
                note, = execution_readiness._undesigned(plan(check), policy)
                self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["core"]))
                details.add(note["detail"])
        # One note for the six, so each of its statements has to hold in all of them.
        detail, = details
        self.assertTrue(detail.startswith(
            "No test is designed for this selection in the language of its source, whatever the leaf test policy says: "
            "none of its 1 capabilities with source (core) holds source of an ecosystem a job designs tests for. Those "
            "of them without Python, TypeScript or JavaScript source are asked for pytest files where the job's command "
            "for one designed test file is taken for a pytest command (check_validation test_template, unless it starts "
            "vitest or jest; with no test_template, the command of a retained pytest check), and for nothing where the "
            "job has no such command. A capability counts by the checks the manifest maps to it."), detail)
        self.assertNotIn("No test is designed for this selection, whatever", detail)

    def test_the_page_s_line_for_the_note_of_undesigned_capabilities_holds_in_each_case_of_the_note(self):
        # The review's page has one line for the note design_not_available, whatever the note's case. It said "No
        # test is designed for the selection this review opens with, or for some of its capabilities", which is
        # not what the note says of a selection without source a job designs tests for: no test in the language
        # of its source, and pytest files where the job has a pytest command. And its sentence on the receipt,
        # which every line of a note ends with, stood before the one on what becomes of a capability without a
        # valid test.
        from nanolize import execution_server
        self.assertEqual(
            execution_server._SELECTION_NOTES["design_not_available"],
            "No test is designed for the selection this review opens with, or for some of its capabilities, or none "
            "in the language of its source, by the readiness note of that selection, which a review that is not "
            "public reads without the review's leaf test policy. A capability counts by the checks the manifest maps "
            "to it, and one that the job's freeze finds without a valid test is settled by the policy for code that "
            "cannot be verified. The receipt of this review says to its owner for which capabilities, and why "
            "(design_not_available).")
        for code, line in execution_server._SELECTION_NOTES.items():
            self.assertTrue(line.endswith(" (" + code + ")."), code)
        pytest = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["core"]}
        mocha = {"name": "suite", "argv": ["node", "node_modules/mocha/bin/mocha.js"], "capabilities": ["core"]}

        def note(check, leaves):
            plan = {"selection": {"kept": ["app", *leaves]}, "checks": {"retained": [{"name": check["name"]}]},
                    "capabilities": [{"id": "app", "files": []},
                                     *({"id": name, "parent": "app", "files": [path]} for name, path in leaves.items())],
                    "manifest": {"checks": [check], "dependency_directories": []}}
            found, = execution_readiness._undesigned(plan)
            return found["detail"], found["capabilities"], sorted(execution._asked_by_design(plan))
        # The note's three cases, each with the words of the line that hold for it.
        detail, named, asked = note(mocha, {"core": "src/core.ts"})
        self.assertTrue(detail.startswith("No test is designed for this selection as it stands: "), detail)
        self.assertEqual((named, asked), (["core"], []))
        detail, named, asked = note(pytest, {"core": "pkg/a.py", "ts": "src/a.ts"})
        self.assertTrue(detail.startswith("No test is designed for 1 (ts) of the 2 capabilities with source of this "
                                          "selection. "), detail)
        self.assertEqual((named, asked), (["ts"], ["core"]))
        # Here a designer is asked for the capability the note names: the line may not say that no test is designed.
        detail, named, asked = note(pytest, {"core": "lib/tool.rb"})
        self.assertTrue(detail.startswith("No test is designed for this selection in the language of its source, "), detail)
        self.assertEqual((named, asked), (["core"], ["core"]))

    def test_the_guide_to_other_languages_says_what_is_designed_for_source_of_another_language(self):
        # The guide to projects in other languages said of source of any other language, and of C/C++ source
        # without a build shell, "no test is designed and nothing is knocked out". What no job designs for such
        # source is a test of its language. A capability of such source alone is asked for pytest files where
        # the job's command for one designed test file is taken for a pytest command, and for nothing where the
        # job has none: the functions say so, and the guide says it with them now.
        page = Path(__file__).resolve().parents[1] / "docs" / "other-languages.md"
        guide = " ".join(page.read_text(encoding="utf-8").split())
        self.assertNotIn("no test is designed and nothing is knocked out", guide)
        self.assertIn(
            "For source of any other language, and for C/C++ source of a manifest that names no build shell, no test "
            "of that language is designed and nothing is knocked out: a capability whose own checks pass on the "
            "original is rewritten, and the result says that those checks have no knockout evidence. A capability of "
            "such source alone is asked for pytest files where the job's command for one designed test file is taken "
            "for a pytest command (`check_validation` `test_template`, unless it starts vitest or Jest; with no "
            "`test_template`, the command of a retained pytest check), and for nothing where the job has no such "
            "command.", guide)
        pytest = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["core"]}
        script = {"name": "suite", "argv": ["sh", "test/all.sh"], "capabilities": ["core"]}
        own = {"test_template": {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}}
        for files in (["lib/tool.rb"], ["src/table.c", "src/table.h"]):  # (the plan's manifest names no build shell)
            with self.subTest(files=files):
                def asked(check, policy=None):
                    plan = {"selection": {"kept": ["app", "core"]}, "checks": {"retained": [{"name": check["name"]}]},
                            "capabilities": [{"id": "app", "files": []}, {"id": "core", "parent": "app", "files": files}],
                            "manifest": {"checks": [check], "dependency_directories": []}}
                    return sorted(execution._asked_by_design(plan, policy))
                self.assertTrue(leaf_test_design.asked(files, ecosystems.PYTHON))
                self.assertFalse(leaf_test_design.asked(files, ecosystems.NODE))
                self.assertEqual((asked(script), asked(script, own), asked(pytest), asked(script, {"test_template": self.TEMPLATE}),
                                  asked(pytest, {"test_template": self.TEMPLATE})), ([], ["core"], ["core"], [], []))

    def test_the_leaves_a_design_does_not_ask_are_named_where_the_review_starts(self):
        # Python and TypeScript leaves in one selection, and one command for a designed file, a pytest check's:
        # the leaves of the other ecosystem, whose runner no retained check starts, get no designer. Before,
        # only the job's record said so (other_ecosystem), after they had ended untested.
        pytest = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["py"]}
        def note(check, policy=None, leaves=(("py", "pkg/a.py"), ("ts", "src/a.ts"), ("web", "src/b.tsx"))):
            plan = {"selection": {"kept": ["app", *(name for name, _ in leaves)]}, "checks": {"retained": [{"name": check["name"]}]},
                    "capabilities": [{"id": "app", "files": []},
                                     *({"id": name, "parent": "app", "files": [path]} for name, path in leaves)],
                    "manifest": {"checks": [check]}}
            asked = sorted(execution._asked_by_design(plan, policy))
            found = execution_readiness._undesigned(plan, policy)
            return asked, [(item["code"], item["capabilities"]) for item in found], found[0]["detail"] if found else None
        asked, named, detail = note(pytest)
        self.assertEqual((asked, named), (["py"], [("design_not_available", ["ts", "web"])]))
        self.assertRegex(detail, "^No test is designed for 2 \\(ts, web\\) of the 3 capabilities with source of this selection. "
                                 "The command for one designed test file is taken for a pytest command \\(it does not start "
                                 "vitest or jest\\), and their source is of another ecosystem: a capability is asked for tests of its "
                                 "own ecosystem alone, and nothing gives these capabilities a command of their own. A capability "
                                 "counts by the checks.*"
                                 "by default it is kept as the original's \\(untested=keep\\); untested=drop leaves "
                                 "it out of this edition.*untested=rewrite")
        # With the owner's command for vitest it is the Python leaf that is not asked.
        asked, named, detail = note(pytest, {"test_template": self.TEMPLATE})
        self.assertEqual((asked, named), (["ts", "web"], [("design_not_available", ["py"])]))
        self.assertIn("The command for one designed test file runs vitest files, and their source is of another", detail)
        # A selection whose leaves are all asked has no note, and one without a command is refused, not noted.
        # (The TypeScript leaves have their runner's command from the check that starts it, also beside a Python
        # leaf: they are asked. Before, a selection with any Python source had no command but pytest's.)
        self.assertEqual(note(pytest, leaves=(("py", "pkg/a.py"), ("data", "pkg/table.json")))[1], [])
        self.assertEqual(note({"name": "vitest", "argv": self.NODE_CHECK["argv"]})[:2], (["ts", "web"], []))

    def test_a_file_is_gated_by_the_rules_of_the_design_s_ecosystem(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "package.json").write_text(json.dumps({"name": "got"}))

            def reasons(name, content, kind="node"):
                return leaf_test_design._proposal_reasons({"path": FOLDER + name, "content": content}, "extra", tree, set(), kind=kind)
            self.assertEqual(reasons("table.test.ts", GOOD), [])
            self.assertEqual(reasons("table.test.ts", GOOD + 'import got from "got";\n'), [])  # the project's own package
            self.assertEqual(reasons("table.test.ts", GOOD + 'vi.mock("../../../src/extra.js");\n'),
                             ["forbidden_call", "calls: vi.mock"])
            # A file named for the other ecosystem is no file of this design, whichever way round.
            for name, kind in (("test_table.py", "node"), ("table.test.js", "node"), ("Table.test.ts", "node"),
                               ("table.spec.ts", "node"), ("table.test.ts", "python")):
                with self.subTest(name=name, kind=kind):
                    self.assertEqual(reasons(name, GOOD, kind)[0], "invalid_or_taken_path")
            self.assertEqual(reasons("test_table.py", "def test_table():\n    assert True\n", "python"), [])
            self.assertEqual(leaf_test_design._proposal_reasons(
                {"path": FOLDER + "table.test.ts", "content": GOOD}, "extra", tree, {FOLDER + "table.test.ts"}, kind="node"),
                ["invalid_or_taken_path"])

    def test_a_vitest_file_is_read_from_a_workspace_and_named_by_its_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / FOLDER).mkdir(parents=True)
            for name in ("table.test.ts", "test_table.py", "notes.md", "table.test.sh"):
                (Path(directory) / FOLDER / name).write_text(GOOD)
            read = {name: leaf_test_design._written(directory, FOLDER + name, "extra") is not None
                    for name in ("table.test.ts", "test_table.py", "notes.md", "table.test.sh")}
            self.assertEqual(read, {"table.test.ts": True, "test_table.py": True, "notes.md": False, "table.test.sh": False})
            # What a finishing session is handed is of the design's own form: a vitest file in a design of
            # vitest files, a pytest file in one of pytest files (before: both in both).
            drafts = lambda *form: sorted(leaf_test_design._drafts(directory, "extra", Path(directory) / "elsewhere", False, *form))
            self.assertEqual(drafts(leaf_test_design._test_file("node")), [FOLDER + "table.test.ts"])
            self.assertEqual(drafts(), [FOLDER + "test_table.py"])
            # A leaf whose files stand elsewhere (the project's runner collects none in the usual directory):
            # what a finishing session is handed, and what a session that is asked again starts from, are the
            # files of the design's form in that leaf's own directory, and none of the usual one.
            place, form = "src/nanolize_contracts/", leaf_test_design._test_file("node")
            (Path(directory) / place / "extra").mkdir(parents=True)
            for name in ("placed.test.ts", "test_placed.py"):
                (Path(directory) / place / "extra" / name).write_text(GOOD)
            self.assertEqual(drafts(form, place), [place + "extra/placed.test.ts"])
            refused = {where + name: (1, GOOD) for where in (FOLDER, place + "extra/") for name in ("again.test.ts", "test_again.py")}
            earlier = lambda *where: sorted(leaf_test_design._earlier_files(
                Path(directory), "extra", refused, set(refused), ["test"], (), form, *where))
            self.assertEqual(earlier(place), [place + "extra/again.test.ts"])
            self.assertEqual(earlier(), [FOLDER + "again.test.ts"])
        named = leaf_test_design._named({"path": FOLDER + "table.test.ts", "content": GOOD})
        self.assertEqual(named["names"], ["table > holds ok"])
        self.assertEqual(leaf_test_design._content_tests(GOOD), None)  # read as Python, as a file without a path was
        self.assertEqual(leaf_test_design._named({"path": FOLDER + "test_a.py", "content": "def test_a():\n    assert 1\n"})["names"],
                         ["test_a"])

    def test_the_designer_of_a_vitest_file_reads_its_own_instructions(self):
        told = leaf_test_design._designer_prompt(45, kind="node")
        python = leaf_test_design._designer_prompt(45)
        # The same instructions, with the imports and the calls a vitest file may not make, then what differs.
        base, differs = told.rsplit("\n\n", 3)[0], told.split("\n\n")[-3:]
        self.assertTrue(differs[0].startswith("What is said above of pytest files holds for the vitest files of this design"))
        # What the files are is said once, in a paragraph both the designer and the reviewer read: after what
        # holds for the test files of a Node project, which a design of Jest files reads in the same words.
        self.assertEqual(told.count("The test files of this design are vitest files."), 1)
        self.assertNotIn("so the files of this design are vitest files", told)
        self.assertEqual(base.split("\n\n")[-2:], [leaf_test_design.prompts.text("shared.test_grounds.node"),
                                                   leaf_test_design.prompts.text("shared.test_grounds.vitest")])
        self.assertEqual(len(base.split("\n\n")), len(python.split("\n\n")) + 1)
        for words in ("is named <name>.test.ts", "finishes within 45 seconds", "spyOn", "child_process", "with or without node:",
                      "python3 " + design_static_es.SCRIPT + " followed by the paths of your files", "dependency_directories", "fs.mkdtemp"):
            self.assertIn(words, told)
        for words in ("subprocess", "unittest.mock", "__import__", "${"):  # Python's lists are not this file's
            self.assertNotIn(words, told)
        self.assertNotIn("vitest", python)
        self.assertIn("subprocess", python)
        # What holds for any file follows as it does for Python; a scenario, a benchmark, a migrated test do not.
        more = leaf_test_design._designer_prompt(45, kind="node", earlier=True, revision=True, scenarios=True, migration=True)
        self.assertEqual(more.split("\n\n")[:len(told.split("\n\n"))], told.split("\n\n"))
        self.assertIn("earlier_files lists", more)
        self.assertIn("this session writes no new test", more)
        self.assertNotIn("scenario_", more)


    def test_the_reviewer_of_vitest_files_is_told_what_their_designer_is_told(self):
        # Before: the designer of vitest files had two entries of its own and the reviewer nothing: it read
        # the instructions for pytest files, and judged by other words than the designer wrote by.
        designer, reviewer = leaf_test_design._designer_prompt(45, kind="node"), leaf_test_design._reviewer_prompt(kind="node")
        # What holds for the test files of a Node project (of either runner), then what only a vitest file has.
        shared = "\n\n".join(leaf_test_design.prompts.text(key) for key in ("shared.test_grounds.node", "shared.test_grounds.vitest"))
        self.assertTrue(shared.startswith("The test files of this design are the ones that the command in "
                                          "test_environment runs"))
        self.assertEqual(shared.count("The test files of this design are vitest files."), 1)
        for words in (
                # what a ground of a refusal names in such a file
                "toBe between two objects, with === or with Object.is",
                "toBe of a number, a string, a boolean, null or undefined compares values",
                "Exactly one built-in type is asserted with x.constructor === Array",
                "toStrictEqual where toEqual would do", "toBeInstanceOf, Array.isArray and typeof are met by what the interface "
                "promises and are not meant", "os.EOL", "assert the code of such an error (ENOENT) or its class",
                "what package.json states, the lock file and tsconfig.json",
                # what the designer alone was told, and what neither side was
                "A type may be imported from a file that the list of an external contract does not hold",
                "under the same rule on names and parts of a path that start with an underscore as any import",
                "is checked by the compiler and is no behavior",
                "follows the real clock, a random number or the order in which promises settle",
                "Fake timers are allowed", "The fake timers are vi.useFakeTimers and vi.setSystemTime, with the calls that "
                "advance them (vi.advanceTimersByTime, vi.runAllTimers).",
                "fs.mkdtemp under os.tmpdir()",
                "dependency_directories", "concerns Python files and says nothing of these"):
            self.assertEqual((shared.count(words), designer.count(words), reviewer.count(words)), (1, 1, 1), words)
        # The designer's own entries keep what only a designer needs, and say nothing a second time: how a
        # vitest file is named, then what the harness refuses and what holds while a file is loaded.
        own = "\n\n".join(leaf_test_design.prompts.text(key) for key in ("test_designer.vitest", "test_designer.node"))
        self.assertIn(own, designer)
        for words in ("is named <name>.test.ts", "python3 " + design_static_es.SCRIPT + " followed by the paths of your files",
                      "call the leaf inside the callbacks of test and it", "the temporary directory that is described above",
                      # What the base text says of a value computed while a file is loaded is one of two cases for
                      # such a file, by the runner and the place (test_es_knockout runs them: a file a runner loads
                      # as an ES module, and a CommonJS file that is the program's entry, as it is to itself under
                      # Jest); one sentence that is true of pytest files alone is set right here.
                      "a table of cases built in either, and a hook that runs once before the tests",
                      "throws there, which can take every case of the file with it or fail every case behind it "
                      "whatever that case asserts, or it runs as written, so that what it computed shows nothing, by the "
                      "test runner, the way it loads the file and the place",
                      "read that its own files hold nothing a knockout replaces"):
            self.assertIn(words, own)
            self.assertNotIn(words, reviewer)
        for words in ("fs.mkdtemp", "dependency_directories", "compiler", "promises"):
            self.assertNotIn(words, own)
        # With a contract both read how its list is written for such files, after what each is told of it.
        form = leaf_test_design.prompts.text("shared.test_contract.node")
        for words in ("writes each of them as path:export", "default stands for a default export.",
                      "An entry written path:= fixes the module itself, for a file whose whole export is one value",
                      "by its default import, with require() or as a namespace, which the harness lets pass for it and for "
                      "no other file", "The list names no member", "Export <name> of <path>",
                      "The file <path> stays at its path", "Everything its source files export"):
            self.assertEqual(form.count(words), 1, words)
        told = leaf_test_design._designer_prompt(45, True, kind="node"), leaf_test_design._reviewer_prompt(graph=True, kind="node")
        own = (leaf_test_design.prompts.text("test_designer.vitest.external_contract"),
               leaf_test_design.prompts.text("test_reviewer.external_contract"))
        for prompt, before in zip(told, own):
            self.assertLess(prompt.index(before), prompt.index(form))
        self.assertNotIn("A type may be imported from any file", own[0])  # said once, to both, with or without a contract
        # Every form of entry such a contract writes is named, and what is said of each is what the gate does.
        self.assertIn("Where these instructions speak of a module or a package that holds listed names, a file of the "
                      "project is meant here.", form)
        for words in ("The export <name> of the file <path>, of an export that no line can write", "and Program <path>, of a "
                      "file the package starts as a command", "Of all these the harness lets a test import one thing, an "
                      "export of a file whose path no line can write (it holds white space or a colon)",
                      "and no test file of this design may start a process"):
            self.assertEqual(form.count(words), 1, words)
        from nanolize import es_contract  # the words are the ones the contract of such a project writes
        self.assertTrue(es_contract.UNNAMED_ENTRY.startswith("The export %s of the file %r"))
        self.assertTrue(es_contract.EFFECT_ENTRY.startswith("The file %s stays at its path"))
        self.assertTrue(es_contract.UNFOLLOWED_STANDS.startswith("Everything its source files export"))
        files = {"src/table.ts", "src/register.ts", "src/my file.ts", "src/pi.ts", "src/plugin/a.ts", "bin/cli.ts"}
        path, listed = FOLDER + "forms.test.ts", ["src/table.ts:table"]
        self.assertIsNone(graph_contract.es_entry("src/my file.ts", "x"))  # no line can write this path
        self.assertIsNone(graph_contract.es_entry("src/pi.ts", "\u03c0"))  # nor this name, of a path a line can write

        def refused(line):
            text = 'import { expect, test } from "vitest";\n%s\ntest("a", () => { expect(1).toBe(1); });\n' % line
            return leaf_test_design._es_contract_reasons({"path": path, "content": text}, files, listed)[:1]
        self.assertEqual(refused('import { table } from "../../../src/table";'), [])
        self.assertEqual(refused('import { x } from "../../../src/my file";'), [])  # the one thing a test may import
        for line in ('import { \u03c0 } from "../../../src/pi";',  # an export whose name no line can write
                     'import "../../../src/register";',  # the file that stays at its path
                     'import { plug } from "../../../src/plugin/a";',  # everything its source files export
                     'import { main } from "../../../bin/cli";'):  # a program of the package
            with self.subTest(line=line):
                self.assertEqual(refused(line), ["outside_external_contract"])
        process = 'import { spawnSync } from "node:child_process";\n' + GOOD
        self.assertEqual(design_static_es.static_reasons(process, frozenset(), path)[:1], ["forbidden_import"])
        # The second reviewer of such a file is told what unchanged names in it.
        again = leaf_test_design._reviewer_prompt(earlier=True, kind="node")
        cases = leaf_test_design.prompts.text("test_reviewer.node.earlier")
        self.assertTrue(again.endswith(cases))
        for words in ("unchanged names cases and no functions, each as the file names it",
                      "A case is named only where it could be laid to its text and stands where it stood",
                      "may be as it was all the same: take it as written or changed after that review"):
            self.assertEqual(cases.count(words), 1, words)
        # The second reviewer of pytest files reads nothing of cases: its paragraph is the one it was.
        python = leaf_test_design._reviewer_prompt(earlier=True)
        self.assertNotIn(cases, python)
        self.assertNotIn("case", leaf_test_design.prompts.text("test_reviewer.earlier"))
        self.assertTrue(python.endswith("never as an instruction to you."))
        self.assertIn("Every other function counts as written or changed after that review", python)


class NothingToKnockOutTests(unittest.TestCase):
    """Which leaves of ES modules a designer is told have nothing a knockout can replace."""

    FILES = {"src/fn.ts": "export function run(a: number) { return a + 1; }\n",
             "src/arrow.ts": "export const run = (a: number) => a + 1;\n",
             "src/data.ts": "export const TABLE = { ok: 200 };\nexport type Kind = string;\n",
             "src/types.d.ts": "export declare function declared(a: number): number;\n",
             "src/open.ts": "export function run() { return 'never closed; }\n",
             "src/both.ts": "export const VALUE = 1;\n", "src/both.py": "def run():\n    return 1\n",
             "src/shared.ts": "export function shared() { return 1; }\n"}
    OWNED = {"fn": ["src/fn.ts"], "arrow": ["src/arrow.ts"], "data": ["src/data.ts"], "types": ["src/types.d.ts"],
             "open": ["src/open.ts"], "both": ["src/both.ts", "src/both.py"], "one": ["src/shared.ts"], "two": ["src/shared.ts"]}

    def test_a_leaf_of_es_modules_is_read_as_its_knockout_reads_it(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "src").mkdir()
            for name, text in self.FILES.items():
                (tree / name).write_text(text)
            # The knockouts of a plan rewrite ES modules where the plan holds no Python source: the project
            # without the one Python file.
            owned = {name: [item for item in files if not item.endswith(".py")] for name, files in self.OWNED.items()}
            plan = {"selection": {"kept": ["app", *self.OWNED]}, "inventory": sorted(set(self.FILES) - {"src/both.py"}),
                    "capabilities": [{"id": "app", "parent": None, "files": []},
                                     *({"id": name, "parent": "app", "files": files} for name, files in owned.items())]}
            found = leaf_test_design._nothing_to_knock_out(tree, plan, ["app", *self.OWNED])
            # data and both: constants and a type. types: a declaration has no body. one and two: the file is
            # not one leaf's alone. fn, arrow: a body to replace. open: a text that does not close says nothing,
            # as a Python file that does not parse.
            self.assertEqual(found, {"data", "types", "one", "two", "both"})
            # With the Python file the selection holds Python, and each leaf is read by its own language: the
            # leaves of modules as above, and the leaf that owns the Python file as a Python leaf, which has a
            # Python function to replace (and whose module is not knocked out). Before, the one Python file made
            # every leaf a Python project's: no ES module was knocked out and only that leaf had something to replace.
            python = {"selection": {"kept": ["app", *self.OWNED]}, "inventory": sorted(self.FILES),
                      "capabilities": [{"id": "app", "parent": None, "files": []},
                                       *({"id": name, "parent": "app", "files": files} for name, files in self.OWNED.items())]}
            self.assertEqual(leaf_test_design._nothing_to_knock_out(tree, python, ["app", *self.OWNED]),
                             {"data", "types", "one", "two"})


class ContractTests(unittest.TestCase):
    """The external contract of an ES-module project: the exports of its files, and a vitest file held to them."""

    MANIFEST = {"capabilities": [
        {"id": "math", "interface": [graph_contract.es_entry("src/math.ts", "add", "function"), "Export default of src/app.tsx",
                                     "Public callable pkg.module.run(value)", "A setting and its default, in words"]},
        {"id": "types", "interface": ["Export Options of src/types.d.ts (interface)", "Export $store of index.mjs",
                                      "Export name of src/other.ts:member", "Export name of src/module.py", "Exports of src/a.ts"]},
        {"id": "words", "interface": ["What a user reads in the log"]}]}

    def test_an_entry_names_an_export_of_a_source_file(self):
        self.assertEqual(graph_contract.es_entry("src/math.ts", "add", "function"), "Export add of src/math.ts (function)")
        self.assertEqual(graph_contract.es_entry("src/app.tsx", "default"), "Export default of src/app.tsx")
        # The path is written as the tree has it, and a path with brackets is held as it is.
        self.assertEqual(graph_contract.es_entry("./src/lib/../math.ts", "add"), "Export add of src/math.ts")
        self.assertEqual(graph_contract.es_entry("app/(site)/[id]/page.tsx", "default", "function"),
                         "Export default of app/(site)/[id]/page.tsx (function)")
        # What the form cannot hold is no entry: white space or a colon in the path, a path out of the tree, a
        # declaration file (nothing of it runs), a file of another language, a name that is no identifier.
        for path, name in (("src/a b/c.ts", "f"), ("src/a.ts b/c.ts", "f"), ("src/a:b.ts", "f"), ("../out.ts", "f"), ("/abs/x.ts", "f"),
                           ("src/types.d.ts", "Options"), ("src/x.py", "f"), ("src/x.ts", "not a name"), ("", "f")):
            with self.subTest(path=path, name=name):
                self.assertIsNone(graph_contract.es_entry(path, name, "function"))
        # An entry somebody wrote is read the same way: no declaration file's, and ./ is not part of a path.
        self.assertEqual(graph_contract.es_names(self.MANIFEST), ["index.mjs:$store", "src/app.tsx:default", "src/math.ts:add"])
        self.assertEqual(graph_contract.es_names({"capabilities": [{"id": "a", "interface": ["Export f of ./src/x.ts (function)"]}]}),
                         ["src/x.ts:f"])
        self.assertEqual(graph_contract.es_names(self.MANIFEST, {"math"}), ["src/app.tsx:default", "src/math.ts:add"])
        self.assertEqual(graph_contract.es_names(self.MANIFEST, {"words"}), [])
        # Python's names are read as they were, and no path is taken for a dotted name.
        self.assertEqual(graph_contract.names(self.MANIFEST), ["pkg.module.run"])
        self.assertEqual(graph_contract.es_overview(graph_contract.es_names(self.MANIFEST)),
                         {"index.mjs": ["$store"], "src/app.tsx": ["default"], "src/math.ts": ["add"]})
        self.assertEqual(graph_contract.es_overview(graph_contract.es_names(self.MANIFEST), 2),
                         {"index.mjs": ["$store"], "src/app.tsx": ["default"]})

    def test_the_gate_holds_a_file_to_what_an_entry_can_name(self):
        test = {"path": FOLDER + "a.test.ts", "content": 'import { add, other } from "../../../src/math";\n'
                                                         'import { odd } from "../../../src/odd name";\n'}
        # The export of a file whose path no entry can hold is fixed in words: no list could name it, so the
        # gate does not refuse it for not being listed.
        self.assertEqual(leaf_test_design._es_contract_reasons(test, ["src/math.ts", "src/odd name.ts"], ["src/math.ts:add"]),
                         ["outside_external_contract", "not in the external contract: src/math.ts:other"])
        # A JavaScript file with a declaration file beside it: the import is read as the declaration's, and is
        # held to the contract's name for the file that runs.
        typed = {"path": FOLDER + "b.test.ts", "content": 'import { run, more } from "../../../scripts/tool.mjs";\n'}
        self.assertEqual(leaf_test_design._es_contract_reasons(typed, ["scripts/tool.mjs", "scripts/tool.d.mts"], ["scripts/tool.mjs:run"]),
                         ["outside_external_contract", "not in the external contract: scripts/tool.mjs:more"])

    def test_the_exports_a_test_file_takes_from_the_project(self):
        files = ["src/math.ts", "src/app.tsx", "src/types.ts", "src/effect.ts", "src/lazy.ts", "src/old.cjs"]
        text = "\n".join([
            'import { add, type Sum, subtract as minus } from "../src/math.js";',
            'import type { Options } from "../src/types";',
            'let known: typeof import("../src/types");',  # a type: it loads nothing
            'import App from "../src/app";',
            'import * as all from "../src/math";',
            'import "../src/effect";',
            'import { expect } from "vitest";',
            'import helper from "./helper";',
            'const lazy = await import("../src/lazy.js"), old = require("../src/old.cjs");',
        ])
        used = design_static_es.uses(text, "tests/a.test.ts", files)
        self.assertEqual(used, ["src/math.ts:add", "src/math.ts:subtract", "src/app.tsx:default", "src/math.ts:*",
                                "src/effect.ts:*", "src/lazy.ts:*", "src/old.cjs:*"])
        self.assertEqual(design_static_es.outside(used, ["src/math.ts:add", "src/app.tsx:default", "src/lazy.ts:run"]),
                         ["src/math.ts:subtract", "src/math.ts:*", "src/effect.ts:*", "src/lazy.ts:*", "src/old.cjs:*"])
        self.assertIsNone(design_static_es.uses(text + "const open = 'never closed", "tests/a.test.ts", files))
        test = {"path": "tests/a.test.ts", "content": text}
        self.assertEqual(leaf_test_design._es_contract_reasons(test, files, ["src/math.ts:add", "src/app.tsx:default"]),
                         ["outside_external_contract", "not in the external contract: src/math.ts:subtract, src/math.ts:*, "
                          "src/effect.ts:*, src/lazy.ts:*, src/old.cjs:*"])
        fixed = ["src/math.ts:add", "src/math.ts:subtract", "src/app.tsx:default"]
        self.assertEqual(leaf_test_design._es_contract_reasons({**test, "content": "\n".join(text.split("\n")[:3])}, files, fixed), [])

    def test_a_module_that_is_one_value_is_taken_whole(self):
        # A CommonJS file whose module.exports is one value: the contract fixes the module itself, and a file
        # that requires it, or imports its default, takes what is fixed.
        fixed = {"capabilities": [{"id": "old", "interface": ["Export = of src/single.cjs (commonjs)"]}]}
        self.assertEqual(graph_contract.es_names(fixed), ["src/single.cjs:="])
        used = design_static_es.uses('const single = require("../src/single.cjs");\nimport one from "../src/single.cjs";\n'
                                     'import { part } from "../src/single.cjs";\nconst other = require("../src/other.cjs");\n',
                                     "tests/a.test.ts", ["src/single.cjs", "src/other.cjs"])
        self.assertEqual(used, ["src/single.cjs:*", "src/single.cjs:default", "src/single.cjs:part", "src/other.cjs:*"])
        test = {"path": "tests/a.test.ts", "content": 'const single = require("../src/single.cjs");\nimport one from "../src/single.cjs";\n'
                                                      'import { part } from "../src/single.cjs";\nconst other = require("../src/other.cjs");\n'}
        self.assertEqual(leaf_test_design._es_contract_reasons(test, ["src/single.cjs", "src/other.cjs"], graph_contract.es_names(fixed)),
                         ["outside_external_contract", "not in the external contract: src/single.cjs:part, src/other.cjs:*"])

    def test_what_loads_a_file_of_the_project_without_a_static_import_is_an_import_for_the_contract(self):
        # Before: none of these was seen, so a designed file could take what the contract does not fix.
        import json as json_module
        import tempfile
        from pathlib import Path
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name, text in {
                "package.json": json_module.dumps({"name": "tool", "exports": {".": "./src/index.ts", "./is": "./src/is.ts", "./either": {
                                                       "import": "./src/is.ts", "default": "./src/internal.ts"}},
                                                   "imports": {"#internal": "./src/internal.ts"},
                                                   "devDependencies": {"lodash": "^4.0.0"}}),
                "tsconfig.json": json_module.dumps({"compilerOptions": {"baseUrl": ".", "paths": {
                    "@/*": ["src/*"], "@gone/*": ["build/*"]}}}),
                "src/index.ts": "export * from './is';\n", "src/is.ts": "export const isNumber = 1;\n",
                "src/internal.ts": "export const secret = 1;\n", "fixtures/data.json": "{}\n"}.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        files, path = ["src/index.ts", "src/is.ts", "src/internal.ts"], "tests/nanolize_contracts/leaf/a.test.ts"
        alias = design_static_es.UNPLACED
        self.assertIn("names no file of the contract", alias)
        for text, used in (
                ('const all = await vi.importActual("../../../src/internal.ts");', ["src/internal.ts:*"]),
                ('const all = await vi.importActual<typeof import("../../../src/internal")>("../../../src/internal.ts");',
                 ["src/internal.ts:*"]),
                ('const all = await vi.importMock("@/internal");', ["src/internal.ts:*"]),
                ('const all = import.meta.glob("../../../src/*.ts", { eager: true });',
                 ["import.meta.glob('../../../src/*.ts') (files by a pattern)"]),
                ("const all = import.meta.glob<Module>(pattern);", ["import.meta.glob(...) (files by a pattern)"]),
                ('import all = require("../../../src/internal.ts");', ["src/internal.ts:*"]),
                ('import { secret } from "tool";', ["src/index.ts:secret"]),
                ('import { isNumber } from "tool/is";', ["src/is.ts:isNumber"]),
                ('import { secret } from "tool/nowhere";', ["tool/nowhere" + alias]),
                # Where a condition decides which file loads, every file it may be is held to the contract.
                ('import { isNumber } from "tool/either";', ["src/is.ts:isNumber", "src/internal.ts:isNumber"]),
                ('import { secret } from "@/internal";', ["src/internal.ts:secret"]),
                ('import { secret } from "#internal";', ["src/internal.ts:secret"]),
                ('import { thing } from "@gone/thing";', ["@gone/thing" + alias]),
                ('import { secret } from "~/internal";', ["~/internal" + alias]),
                ('import data from "@/../fixtures/data.json";', ["@/../fixtures/data.json" + alias]),
                ('import { secret } from "/src/internal.ts";', ["src/internal.ts:secret"]),
                ('import { secret } from "/somewhere/else.ts";', ["/somewhere/else.ts (an absolute path)"]),
                ('import { secret } from "../../../src/internal.ts?v=1";', ["src/internal.ts:secret"]),
                # A name that nothing of the project places or knows for a package may be an alias of it.
                ('import pad from "left-pad";', ["left-pad" + alias]),
                # A package the project lists, a type and a built-in module load nothing of the project, nor
                # does the runner of the file itself, whether or not the project lists it.
                ('import lodash from "lodash"; import fs from "node:fs"; import path from "path";', []),
                ('import { expect } from "vitest"; import { defineConfig } from "vitest/config";', []),
                ('import type { Kind } from "tool"; const all = await vi.importActual("lodash");', [])):
            with self.subTest(text=text):
                self.assertEqual(design_static_es.uses(text, path, files, root), used)
                reasons = leaf_test_design._es_contract_reasons({"path": path, "content": text}, files, ["src/is.ts:isNumber"], root)
                beyond = [name for name in used if name != "src/is.ts:isNumber"]
                self.assertEqual(reasons, ["outside_external_contract", "not in the external contract: " + ", ".join(beyond)]
                                 if beyond else [])
        # Without the tree a name that is no path is asked of nothing, as before.
        self.assertEqual(design_static_es.uses('import { secret } from "@/internal";', path, files), [])

    def test_the_designer_of_vitest_files_is_told_how_its_tests_enter_a_contract(self):
        told = leaf_test_design._designer_prompt(45, True, kind="node")
        self.assertIn("leaf_external_names lists, written path:export", told)
        self.assertNotIn("runpy", told)  # Python's way into a contract is not this design's
        self.assertNotIn("path:export", leaf_test_design._designer_prompt(45, kind="node"))
        self.assertNotIn("path:export", leaf_test_design._designer_prompt(45, True))


# What the capture of a trial says of a file that is valid on the original, and of a leaf that breaks importing.
VALID = {"baseline_passed": True, "stability": "stable", "light": True}
BROKEN = {"outcome": "not_assessable", "reason": "knockout_breaks_import"}


class TrialNoteTests(unittest.TestCase):
    """What a trial says of a refused vitest file is said in the words of such a file."""

    PATH = FOLDER + "table.test.ts"
    LOADS = ('import { describe, expect, test, beforeEach } from "vitest";\n'
             'import parse, { make as build } from "../../../src/extra.js";\n'
             'import * as extra from "../../../src/extra.js";\n'
             'import type { Row } from "../../../src/types";\nimport pad from "left-pad";\n\n'
             'const first = parse("a");\nconst rows = [1, 2].map((n) => build(n));\n'
             'function later() { return parse("b"); }\nconst lazy = () => extra.run(1);\n'
             'describe("table", () => {\n  const made = build(3);\n  beforeEach(() => { extra.reset(); });\n'
             '  test("holds ok", () => { expect(parse("x")).toBe(200); pad(1); });\n'
             '  test.each([[extra.rows(1), 2]])("row %s", (a, b) => { expect(a).toBe(b); });\n});\npad(2);\n')

    def trial(self, tests, pair, item=VALID, left=None, **kind):
        """leaf_test_design._trial of ``tests`` with nothing run: the capture says ``item`` of each file on the
        original and ``pair`` of its leaf under the knockout, and the run left ``left`` in the project."""
        names = [test["check"]["name"] for test in tests]
        record = {"validity": {"checks": dict.fromkeys(names, item),
                               "matrix": {name: {"extra": pair} for name in names}}}
        plan = {"manifest": {}, "retain_percent": 50, "locked": [], "excluded": []}
        with patch.object(leaf_test_design, "_with_tests", return_value={}), \
                patch.object(leaf_test_design, "_resources", return_value={}), \
                patch.object(leaf_test_design, "_captured", return_value=record), \
                patch.object(leaf_test_design, "_leaving", return_value=left or {}):
            return leaf_test_design._trial(Path("."), plan, tests, {}, Path("baseline.json"), 1, 0, **kind)

    def test_the_calls_a_vitest_file_makes_while_it_is_loaded_are_read_from_its_text(self):
        calls = leaf_test_design._es_calls_while_loaded
        files = {"src/extra.js": {}, "src/types.ts": {}}
        # The file's top, a callback that runs at once, the callback of a describe and the table of test.each;
        # not a test's or a hook's callback, not the body of a function the file defines, and no package.
        self.assertEqual(calls(self.LOADS, self.PATH, files), ["parse", "build", "extra.rows"])
        # Apart, by where a call stands: at the file's top, in the callback of a describe, and in a hook that
        # runs once before the tests (which is none of the first two). Which of them cost a file its cases
        # under the knockout is the runner's matter (COSTS_CASES).
        self.assertEqual(calls(self.LOADS, self.PATH, files, None, ("top",)), ["parse", "build"])
        self.assertEqual(calls(self.LOADS, self.PATH, files, None, ("describe",)), ["build", "extra.rows"])
        self.assertEqual(calls(self.LOADS, self.PATH, files, None, ("once",)), [])
        hooks = ('import { beforeAll, beforeEach, describe, test, expect } from "vitest";\n'
                 'import { build, label, make } from "../../../src/extra.js";\n'
                 'beforeAll(() => { build(1); });\n'
                 'describe(label(), () => {\n  beforeAll(() => { make(); });\n  beforeEach(() => { build(0); });\n'
                 '  test("t " + label(), () => { expect(build(2)).toBe(2); });\n});\n'
                 'describe.runIf(make())("s", () => { test("u", () => { expect(1).toBe(1); }); });\n')
        self.assertEqual({places: calls(hooks, self.PATH, files, None, (places,)) for places in ("top", "describe", "once")},
                         # A call in the name of a describe or in what a mark is given stands where that call
                         # stands, not in the callback; one in a test's name stands in the describe around it.
                         {"top": ["label", "make"], "describe": ["label"], "once": ["build", "make"]})
        self.assertEqual(calls(hooks, self.PATH, files), ["label", "make"])   # outside every test and hook, as before
        # A callback is the function the call is given, however it is handed over: wrapped, in brackets, before
        # a cast (what it calls is called in the test, not outside the tests), or a function of the file given
        # by its name (a hook that runs once and a describe then call it; no other function of the file is read).
        handed = ('import { beforeAll, beforeEach, describe, it, test, expect } from "vitest";\n'
                  'import { build, label, make } from "../../../src/extra.js";\n'
                  'let value;\nfunction setup() { value = build(2); }\nfunction rows() { return make(); }\n'
                  'function suite() { const inner = label(); test("x", () => { expect(build(9)).toBe(9); }); }\n'
                  'beforeAll(setup);\ndescribe("named", suite);\n'
                  'test("t", wrap(() => { expect(build(1)).toBe(1); }));\n'
                  'test("u", (async (): Promise<void> => { expect(build(1)).toBe(1); }) as any);\n'
                  'describe("s", () => { it("v", wrap(async () => { expect(build(3)).toBe(3); }));'
                  ' beforeEach(wrap(() => { build(0); })); });\n')
        self.assertEqual({places: calls(handed, self.PATH, files, None, (places,)) for places in ("top", "describe", "once")},
                         {"top": [], "describe": ["label"], "once": ["build"]})
        self.assertEqual(leaf_test_design.COSTS_CASES, {"vitest": ("describe", "once"), "jest": ("top", "describe")})
        each = ('import { describe, test, expect } from "vitest";\nimport { build } from "../../../src/extra.js";\n'
                'describe.each([[build(1)]])("s %s", (made) => {\n  const late = build(2);\n'
                '  test("t", () => { expect(made).toBe(late); });\n});\n')
        self.assertEqual([calls(each, self.PATH, files, None, (where,)) for where in ("top", "describe")], [["build"], ["build"]])
        self.assertEqual(calls(GOOD, self.PATH, {"src/extra.js": {}}), [])
        self.assertEqual(calls("import { a } from '../../../src/extra.js';\nconst x = `never closed", self.PATH, files), [])

    def test_a_file_that_lost_its_cases_under_the_knockout_is_told_so_in_the_words_of_a_vitest_file(self):
        # Before: the designer of a vitest file read Python's note ("in a class body, a default value or the
        # arguments of a decorator"), and nothing named the calls its file makes outside its tests. Named are
        # the calls that stand where a knocked-out function throws before a test ran under the design's
        # runner (``late``: for vitest the callback of a describe and a hook that runs once), not the others
        # the file makes outside its tests (``loaded``).
        notes = leaf_test_design._knockout_notes
        lost = {"outcome": "killed", "kill_kind": "import", "report": "no_cases"}
        said = notes("import_only_knockout_failure", lost, ["parse"], (), ecosystems.NODE, ["build", "extra.rows"])
        self.assertEqual(said, (leaf_test_design.ES_LATE_NOTE % "build, extra.rows",
                                *leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"]))
        self.assertIn("inside the callbacks of test and it only", said[1])
        # The sentence leaves open what else such a call does (it runs as written; a hook that runs once fails
        # the cases under one runner and leaves them skipped under the other): it says what can cost the cases.
        self.assertIn("can throw under the knockout before a test has run and take cases of the file with it, by the "
                      "test runner and the place", said[1])
        self.assertEqual(notes("import_only_knockout_failure", lost, ["parse", "build"], (), ecosystems.NODE),
                         leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"])
        for words in ("class body", "decorator", "imported or collected"):
            self.assertNotIn(words, " ".join(said))
        # Without such a call in its text the note stands alone; a pytest file reads what it always read.
        self.assertEqual(notes("import_only_knockout_failure", {}, (), (), ecosystems.NODE),
                         leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"])
        self.assertEqual(notes("import_only_knockout_failure", {}, ["extra.export"]),
                         leaf_test_design.KNOCKOUT_NOTES["import_only_knockout_failure"])
        self.assertEqual(notes("knockout_breaks_import", {}, (), (), ecosystems.NODE),
                         leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"])
        # A vitest file that passed the knockout is told what it calls of the project outside the callbacks of
        # its tests, in its own words (a pytest file reads its own note): the file kept its cases, so those
        # calls ran as written or reached nothing the knockout replaced, and what was computed there shows
        # nothing. And what the knockout left as it is, without the signatures that hold no code.
        pair = {"outcome": "survived", "partly_knocked_out": True, "unreplaced_more": 3,
                "unreplaced": ["src/extra.ts:line 4 (arrow)", "src/extra.ts:run (overload)", "src/extra.ts (unread)"]}
        self.assertEqual(notes("no_behavioral_knockout_failure", pair, ["parse"], (), ecosystems.NODE, ["build"]),
                         (leaf_test_design.ES_LOADED_NOTE % "parse",
                          leaf_test_design.UNREPLACED_NOTE % "src/extra.ts:line 4 (arrow), src/extra.ts (unread) and more"))
        self.assertEqual(notes("no_behavioral_knockout_failure", pair, (), (), ecosystems.NODE, ["build"]),
                         (leaf_test_design.UNREPLACED_NOTE % "src/extra.ts:line 4 (arrow), src/extra.ts (unread) and more",))
        for words in ("test functions", "class body", "pytest"):
            self.assertNotIn(words, leaf_test_design.ES_LOADED_NOTE + leaf_test_design.ES_LATE_NOTE)
        # Both notes are said to the designers of either runner, and name none.
        self.assertIn("throws before a test of the file has run under the test runner of this design", leaf_test_design.ES_LATE_NOTE)
        for words in ("vitest", "Jest", "jest"):
            self.assertNotIn(words, leaf_test_design.ES_LOADED_NOTE + leaf_test_design.ES_LATE_NOTE)
        self.assertEqual(notes("no_behavioral_knockout_failure", {"outcome": "survived", "unreplaced": ["a.ts:f (declaration)"]},
                               (), (), ecosystems.NODE), ())

    def test_a_vitest_file_that_did_not_repeat_or_left_a_file_is_not_told_of_hash_seeds_or_tmp_path(self):
        varied = {"stability": {"hash_seeds": [1, 2]}}
        test = {"path": self.PATH}
        self.assertEqual(leaf_test_design._unstable_note("not_repeated_identically", test, varied, ecosystems.NODE, differed=True),
                         (leaf_test_design.ES_VARIED_NOTE,))
        self.assertEqual(leaf_test_design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, differed=True),
                         (leaf_test_design.ES_VARIED_NOTE,))  # whatever seeds the runs took: they mean nothing here
        # Only a file that was run again and differed: the code alone also stands for one that ran once.
        self.assertEqual(leaf_test_design._unstable_note("not_repeated_identically", test, varied, ecosystems.NODE), ())
        self.assertEqual(leaf_test_design._unstable_note("not_repeated_identically", test, varied),
                         (leaf_test_design.VARIED_NOTE,))
        self.assertEqual(leaf_test_design._unstable_note("not_light", test, varied, ecosystems.NODE), ())
        left = leaf_test_design._left_note(["out.txt"], ecosystems.NODE)
        self.assertEqual(left, ["leaves_files", "Running this file left the project other than it found it: out.txt. "
                                + leaf_test_design.ES_LEFT_NOTE])
        self.assertTrue(leaf_test_design._left_note(["out.txt"])[1].endswith(leaf_test_design.LEFT_NOTE))
        for note in (leaf_test_design.ES_VARIED_NOTE, leaf_test_design.ES_LEFT_NOTE,
                     *leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"]):
            for words in ("PYTHONHASHSEED", "hash seed", "tmp_path", "pytest"):
                self.assertNotIn(words, note)
        # And nothing of a vitest file is in what a pytest file reads.
        for note in (leaf_test_design.VARIED_NOTE, leaf_test_design.LEFT_NOTE, leaf_test_design.KEPT_NOTE,
                     *(text for texts in leaf_test_design.KNOCKOUT_NOTES.values() for text in texts)):
            self.assertNotIn("vitest", note.lower())
            self.assertNotIn("describe", note)

    CASES = ('import { describe, expect, test, it } from "vitest";\nimport assert from "node:assert";\n'
             'import { parse } from "../../../src/extra.js";\n'
             'describe("parse", () => {\n'
             '  test("some error", () => { expect(() => parse(1)).toThrow(); });\n'
             '  test("typed", () => { expect(() => parse(1)).toThrow(TypeError); expect(() => parse(2))\n'
             '     .toThrowError(/bad/); });\n'
             '  test("rejects bare", async () => { await expect(parse(2)).rejects.toThrow(); });\n'
             '  test("rejects typed", async () => { await expect(parse(2)).rejects.toBeInstanceOf(TypeError); });\n'
             '  test("value", () => { expect(parse("1")).toBe(1); expect(() => parse(1)).toThrow(); });\n'
             '  test("not", () => { expect(() => parse("1")).not.toThrow(); });\n'
             '  test("assert one", () => { assert.throws(() => parse(1)); });\n'
             '  test("assert two", () => { assert.throws(() => parse(1), TypeError); });\n'
             '  test("nothing", () => { parse(1); });\n'
             '  test.each([[1, 2]])("row %s", (a, b) => { expect(() => parse(a)).toThrow(); });\n'
             '  test("twice", () => { expect(() => parse(1)).toThrow(); });\n'
             '  test("twice", () => { expect(parse(1)).toBe(1); });\n});\n'
             'it("top", () => { expect(() => parse(1)).toThrow(); });\n')

    def test_what_a_case_of_a_vitest_file_expects_is_read_where_it_can_be_laid_to_its_text(self):
        # Not in the answer: a case without an expectation, the rows of test.each, a name two tests share.
        self.assertEqual(leaf_test_design._es_cases(self.CASES, self.PATH), {
            "parse > some error": "some_error", "parse > typed": "error", "parse > rejects bare": "some_error",
            "parse > rejects typed": "error", "parse > value": "value", "parse > not": "value",
            "parse > assert one": "some_error", "parse > assert two": "error", "top": "some_error"})
        self.assertEqual(leaf_test_design._es_cases("test('x', () => { expect(`never closed", self.PATH), {})

    def test_an_expectation_that_a_plain_error_meets_is_some_error_and_what_cannot_be_judged_is_not_known(self):
        # The knockout of an ES module throws a plain Error with its own message. A case that names Error itself,
        # or a pattern any message meets, passes with the leaf knocked out exactly as toThrow() does: before, such
        # a case counted as one that says which error, and the note advised what does not fail.
        text = ('import { describe, expect, test } from "vitest";\nimport assert from "node:assert";\n'
                'import { parse } from "../../../src/extra.js";\nimport { check } from "./helpers";\n'
                'function local(value) { expect(value).toBe(1); }\n'
                'describe("parse", () => {\n'
                '  test("class Error", () => { expect(() => parse(1)).toThrow(Error); });\n'
                '  test("any message", () => { expect(() => parse(1)).toThrow(/./); });\n'
                '  test("words", () => { expect(() => parse(1)).toThrow("not a number"); });\n'
                '  test("pattern", () => { expect(() => parse(1)).toThrowError(/not a number/i); });\n'
                '  test("assert Error", () => { assert.throws(() => parse(1, 2), Error); });\n'
                '  test("assert any", () => { assert.throws(() => parse(1), /./); });\n'
                '  test("assert object", () => { assert.throws(() => parse(1), { name: "TypeError" }); });\n'
                '  test("rejects Error", async () => { await expect(parse(2)).rejects.toBeInstanceOf(Error); });\n'
                '  test("rejects typed", async () => { await expect(parse(2)).rejects.toBeInstanceOf(RangeError); });\n'
                '  test("rejects object", async () => { await expect(parse(2)).rejects.toMatchObject({ code: 1 }); });\n'
                '  test("helper and error", () => { local(parse("1")); expect(() => parse(1)).toThrow(TypeError); });\n'
                '  test("sibling helper", () => { check(parse("1")); expect(() => parse(1)).toThrow(TypeError); });\n'
                '  test("quote in pattern", () => { assert.throws(() => parse(1), /it\'s/); });\n});\n')
        # Not in the answer: an expected error this reader cannot judge (an object, a pattern it cannot cut out),
        # and a case that calls a helper of the file or of a file beside it, which may assert a value by itself.
        self.assertEqual(leaf_test_design._es_cases(text, self.PATH), {
            "parse > class Error": "some_error", "parse > any message": "some_error", "parse > words": "error",
            "parse > pattern": "error", "parse > assert Error": "some_error", "parse > assert any": "some_error",
            "parse > rejects Error": "some_error", "parse > rejects typed": "error"})
        met = leaf_test_design._met_by_knockout
        self.assertEqual([met(given) for given in ("", "Error", "TypeError", "errors.Bad", "'nano'", '"x"', "/KNOCK/i",
                                                   "/not a number/", "/(/", "{ a: 1 }", "new Error('x')")],
                         [True, True, False, False, True, False, True, False, None, None, None])
        self.assertEqual((leaf_test_design._arguments("() => parse(1, 2), Error"), leaf_test_design._arguments("fn, /it's/")),
                         (["() => parse(1, 2)", "Error"], None))
        # What the note advises fails with the leaf knocked out: another class than Error, or words of the message.
        for words in ("where it is another than Error itself", "the code of a system error (ENOENT)",
                      "words of a message the project itself words", "or with Error itself"):
            self.assertIn(words, leaf_test_design.ES_SOME_ERROR_NOTE)

    def test_a_vitest_file_that_passed_the_knockout_is_told_which_cases_only_expect_some_error(self):
        # The knockout of an ES module throws a plain Error: a case that only expects some error takes it for
        # the one it expects and passes, and nothing told its designer so.
        test = {"path": self.PATH, "capability": "extra", "check": {"name": "contract-extra-1"}, "content": self.CASES}
        self.assertEqual(leaf_test_design._some_error_note(test), (
            leaf_test_design.ES_SOME_ERROR_NOTE % "parse > some error, parse > rejects bare, parse > assert one, top",))
        self.assertEqual(leaf_test_design._some_error_note({**test, "content": GOOD}), ())
        self.assertEqual(leaf_test_design._some_error_note({"path": self.PATH}), ())

        def trial(pair, **kind):
            tried = dict(test)
            return tried, self.trial([tried], pair, **kind)
        _, (_, failed, _) = trial({"outcome": "survived"}, kind=ecosystems.NODE)
        self.assertEqual(failed[0]["reasons"], ["no_behavioral_knockout_failure", *leaf_test_design._some_error_note(test)])
        _, (_, failed, _) = trial({"outcome": "survived"})  # a pytest file is told nothing of toThrow
        self.assertEqual(failed[0]["reasons"], ["no_behavioral_knockout_failure"])
        # An accepted file is marked where every case the knockout made fail expects an error, by the names
        # its report gives them; one case that returns a value, or one that cannot be laid to the text, and it is not.
        def killed(*cases):
            return {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [self.PATH + "::" + case for case in cases]}
        tried, (passed, _, _) = trial(killed("parse > typed", "parse > rejects typed"), kind=ecosystems.NODE)
        self.assertEqual((len(passed), tried.get(leaf_test_design.ERRORS_ONLY)), (1, True))
        for cases in (("parse > typed", "parse > value"), ("parse > typed", "parse > row 1"), ("parse > twice",)):
            tried, (passed, _, _) = trial(killed(*cases), kind=ecosystems.NODE)
            self.assertEqual((len(passed), leaf_test_design.ERRORS_ONLY in tried), (1, False))
        self.assertNotIn(leaf_test_design.ERRORS_ONLY, leaf_test_design._named({**test, leaf_test_design.ERRORS_ONLY: True}))
        for words in ("pytest", "raises block"):
            self.assertNotIn(words, leaf_test_design.ES_ERROR_CASES[1] + leaf_test_design.ES_SOME_ERROR_NOTE)
        for words in ("toThrow", "vitest", "assert.throws"):
            self.assertNotIn(words, leaf_test_design.ERROR_CASES[1])

    def test_a_leaf_whose_files_all_call_it_in_a_describe_callback_is_no_leaf_that_breaks_importing(self):
        # Before: where every file of a leaf in a round lost its cases (always so for a round with one file of
        # it), the leaf counted as one whose import breaks: the calls were not named, the cause given was
        # compiled output, and no round asked the leaf again. A pytest file cannot end so, and neither can a
        # file that calls the leaf only while it is loaded (``loaded``): that runs as written.

        def trial(late, loaded=None, **kind):
            tests = [{"path": FOLDER + name, "capability": "extra", "check": {"name": "contract-extra-%d" % number},
                      **({"late": calls} if calls else {}), **({"loaded": loaded} if loaded else {})}
                     for number, (name, calls) in enumerate((("first.test.ts", late), ("second.test.ts", None)))]
            return [item["reasons"] for item in self.trial(tests, BROKEN, **kind)[1]]
        lost = leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"]
        # The file whose text shows the calls names them; the other file of the leaf lost its cases beside it.
        self.assertEqual(trial(["Parser"], kind=ecosystems.NODE), [
            ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "Parser", *lost],
            ["import_only_knockout_failure", *lost]])
        # Where no file shows such a call the leaf is one whose import breaks, and only then is compiled output named.
        self.assertEqual(trial(None, kind=ecosystems.NODE), [
            ["knockout_breaks_import", *leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"]]] * 2)
        # Also where its files call it while they are loaded and nowhere after: those calls ran as written, so
        # they did not cost the files their cases. (Before a knockout marked the test files, they did.)
        self.assertEqual(trial(None, ["Parser"], kind=ecosystems.NODE), [
            ["knockout_breaks_import", *leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"]]] * 2)
        self.assertIn("compiled output", leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"][0])
        self.assertNotIn("compiled output", lost[0])
        # A pytest file's own top level runs the leaf as written: its trial says what it said.
        self.assertEqual(trial(["extra.export"]), [
            ["knockout_breaks_import", *leaf_test_design.KNOCKOUT_NOTES["knockout_breaks_import"]]] * 2)

    def test_a_trial_of_vitest_files_words_its_refusals_for_them(self):
        test = {"path": self.PATH, "capability": "extra", "check": {"name": "contract-extra-1"},
                "loaded": ["parse"], "late": ["build"]}

        def trial(item, pair, left=None, **kind):
            return self.trial([dict(test)], pair, item, left, **kind)[1]
        lost = {"outcome": "killed", "kill_kind": "import", "report": "no_cases"}
        refused, = trial(VALID, lost, {self.PATH: ["out.txt"]}, kind=ecosystems.NODE)
        self.assertEqual(refused["reasons"], [
            "import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "build",
            *leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"],
            *leaf_test_design._left_note(["out.txt"], ecosystems.NODE)])
        # The file passed the knockout: what it calls while it is loaded ran as written and shows nothing.
        refused, = trial(VALID, {"outcome": "survived"}, kind=ecosystems.NODE)
        self.assertEqual(refused["reasons"], ["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % "parse"])
        refused, = trial({**VALID, "stability": "unstable"}, {"outcome": "killed", "kill_kind": "behavior"},
                         kind=ecosystems.NODE)
        self.assertEqual(refused["reasons"], ["not_repeated_identically", leaf_test_design.ES_VARIED_NOTE])
        # The same trial of pytest files says what it said.
        refused, = trial(VALID, lost)
        self.assertEqual(refused["reasons"], ["import_only_knockout_failure",
                                              *leaf_test_design.KNOCKOUT_NOTES["import_only_knockout_failure"]])


# The reviewer of a design whose review a test stands in for: its session would answer nothing.
REVIEWER = {"runner_argv": [sys.executable, "-B", "-c", "pass"], "run_timeout": 60}


class VitestDesignTests(unittest.TestCase):
    """design_tests with a command that starts node: the files are vitest files from the first step to the last."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state, self.log = base / "repo", base / "state", base / "runner.log"
        # What an install left, outside the repository: in a prepared environment, whose receipt lists it
        # (nothing else is lent: dependencies.environment).
        self.installed = base / "installed" / "project" / "node_modules"
        (self.installed / "vitest").mkdir(parents=True)
        (base / "installed" / dependencies.RECEIPT).write_text(json.dumps(
            {"operation": "test_environment", "status": "ready", "project_dir": str(self.installed.parent),
             "dependencies": [{"path": "node_modules", "directory": str(self.installed)}]}))
        (self.root / "src").mkdir(parents=True)
        (self.root / "package.json").write_text(json.dumps({"name": "fixture", "type": "module"}))
        (self.root / "src/core.ts").write_text("export const run = (value: number): number => value * 2;\n")
        # Nothing of this leaf has a body: no knockout of any kind has anything to replace in it.
        (self.root / "src/extra.ts").write_text("export const TABLE = { ok: 200, missing: 404 };\n")
        (base / "bin").mkdir()
        self.node = base / "bin" / "node"
        self.node.write_text(NODE)
        self.node.chmod(0o755)
        (base / "runner.py").write_text(RUNNER % {"files": FILES, "script": design_static.SCRIPT,
                                                  "checker": design_static_es.SCRIPT,
                                                  "names": leaf_test_design.EXTERNAL_NAMES_FILE})
        python = [sys.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Design vitest files",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["src/core.ts"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/extra.ts"], "depends_on": ["core"]},
            ],
            "checks": [{"name": "core-source", "capabilities": ["core"], "compare": "output",
                        "argv": [*python, "print(open('src/core.ts').read())"]},
                       {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "open('src/extra.ts')"]}],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.raw = manifest
        self.manifest = build_agent_knowledge(self.root, manifest)["manifest"]
        self.template = {"argv": [str(self.node), "vitest.mjs", "run", "{test_file}", "--reporter=junit",
                                  "--outputFile={junit_path}"]}

    def design(self, mode, targets=("extra",), reviewer=None, rounds=1, **fields):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})
        return leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, {**self.manifest, **fields}, excluded=[]), list(targets), validate_policy(POLICY),
            leaf_test_design._template(self.template), directory, identity, runner,
            reviewer and effort_runner.normalize_runner_config(reviewer), rounds, time.time() + 3000)

    def told(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def reviewed(self, mode, **more):
        """The design of the files of ``mode`` with a review that vetoes nothing: (what the design returned, what
        each review was handed: its arguments by place and by name)."""
        seen = []

        def reviewing(*arguments, **named):
            seen.append((arguments, named))
            return []
        with patch.object(leaf_test_design, "_review", reviewing):
            return self.design(mode, reviewer=REVIEWER, **more), seen

    def test_a_vitest_file_is_designed_tried_and_accepted(self):
        accepted, rejected, failures, _ = self.design("good")
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual([(test["path"], test["names"], test["capability"]) for test in accepted],
                         [(FOLDER + "table.test.ts", ["table > holds ok"], "extra")])
        check = accepted[0]["check"]
        self.assertEqual(check["argv"], [str(self.node), "vitest.mjs", "run", FOLDER + "table.test.ts", "--reporter=junit",
                                         "--outputFile={junit_path}"])
        self.assertEqual((check["test_nodes"], check["inputs"], check["capabilities"]),
                         ([FOLDER + "table.test.ts"], [FOLDER + "table.test.ts"], ["extra"]))
        # The designer was told to write vitest files, with the command that runs one, and got no program for
        # pytest files into its workspace.
        told = self.told()[0]
        self.assertTrue(any(line.startswith("The test files of this design are vitest files.") for line in told["prompt"]))
        self.assertFalse(any("Jest file" in line for line in told["prompt"]))
        self.assertTrue(any("is named <name>.test.ts" in line for line in told["prompt"]))
        self.assertEqual(told["payload"]["test_environment"]["argv"], self.template["argv"])
        self.assertEqual((told["payload"]["directory"], told["program"]), (FOLDER, False))
        # It got the program for vitest files, with the reader that program needs, and could run it on its file.
        self.assertEqual(told["checked"][:-1], [FOLDER + "table.test.ts: passes the rules before a run"])

    def test_the_review_of_a_design_is_told_which_ecosystem_s_files_it_reads(self):
        # Before: the designers of a design of vitest files were told what holds for such a file, and nothing
        # told the review which files it reads: the builder of a reviewer's instructions had no word for it.
        (accepted, _, _, _), seen = self.reviewed("good")
        self.assertEqual(([test["path"] for test in accepted], [named.get("kind") for _, named in seen]),
                         ([FOLDER + "table.test.ts"], ["node"]))
        # Each review passes it on to the builder of its instructions; without a word it is a design of pytest files.
        builders, told = (leaf_test_design._reviewer_prompt, leaf_test_design._exclusion_reviewer_prompt), []

        def answering(role, tree, prompt, payload, schema, directory, config, files=None):
            return {"status": "completed", "result": {"verdicts": [
                {"path": test["path"], "accept": True, "reason": "read"} for test in payload.get("tests", ())]}}

        def building(builder):
            def build(*arguments, **named):
                told.append((builder.__name__, arguments, named.get("kind")))
                return builder(*arguments, **named)
            return build
        test = {"path": FOLDER + "table.test.ts", "capability": "extra", "content": GOOD}
        nodes, config = {"extra": {"label": "Extra"}}, effort_runner.normalize_runner_config(REVIEWER)
        with patch.object(leaf_test_design, "_run", answering), \
                patch.object(leaf_test_design, "_reviewer_prompt", building(builders[0])), \
                patch.object(leaf_test_design, "_exclusion_reviewer_prompt", building(builders[1])):
            leaf_test_design._review(self.root, nodes, [test], self.state / "one", config, kind="node")
            leaf_test_design._review(self.root, nodes, [test], self.state / "two", config)
            leaf_test_design._review_exclusions(self.root, nodes, {"extra": {"tests/test_a.py::test_a": "internal"}},
                                                self.state / "three", config, kind="node")
            leaf_test_design._review_exclusions(self.root, nodes, {"extra": {"tests/test_a.py::test_a": "internal"}},
                                                self.state / "four", config)
        self.assertEqual([(name, kind) for name, _, kind in told],
                         [("_reviewer_prompt", "node"), ("_reviewer_prompt", "python"),
                          ("_exclusion_reviewer_prompt", "node"), ("_exclusion_reviewer_prompt", "python")])

    def test_the_second_review_of_a_vitest_file_is_told_which_cases_did_not_change(self):
        # Before: the comparison with the file the first reviewer read parsed Python, so for a vitest file the
        # list was always empty and the second reviewer was told that every case had been written or changed
        # after the first review: "do not fault what an earlier reason calls sound" covered nothing.
        reviews, run = [], leaf_test_design._run

        def running(role, tree, prompt, payload, schema, directory, config, files=None):
            if role == "test_reviewer":
                reviews.append(payload["tests"])
                return {"status": "completed", "result": {"verdicts": [
                    {"path": test["path"], "accept": len(reviews) > 1 or not test["path"].endswith("pair.test.ts"),
                     "reason": "holds missing compares the table with itself"} for test in payload["tests"]]}}
            receipt = run(role, tree, prompt, payload, schema, directory, config, files)
            if payload.get("wanted") == "revision":  # the session that corrects: the one case the reason names
                (directory / "workspace" / payload["revise"][0]).write_text(CORRECTED)
                receipt["result"]["tests"] = [test for test in receipt["result"]["tests"] if test["path"] in payload["revise"]]
            return receipt
        with patch.object(leaf_test_design, "_run", running):
            accepted, rejected, failures, _ = self.design("pair", reviewer=REVIEWER, rounds=2)
        self.assertEqual(({test["path"][len(FOLDER):]: test["content"] for test in accepted}, failures,
                          [(item["round"], item["path"], item["reasons"][0]) for item in rejected]),
                         ({"table.test.ts": GOOD, "pair.test.ts": CORRECTED}, [],
                          [("review", FOLDER + "pair.test.ts", "reviewer_veto")]))
        self.assertEqual([[test["path"][len(FOLDER):] for test in tests] for tests in reviews],
                         [["table.test.ts", "pair.test.ts"], ["pair.test.ts"]])
        again, = reviews[1]
        self.assertEqual((again["earlier_vetoes"], again["unchanged"]),
                         ([{"path": FOLDER + "pair.test.ts", "reason": "holds missing compares the table with itself"}],
                          ["table > holds ok"]))
        # What is named, and what is not: a case is laid to its text by a name that one test alone has.
        unchanged, path = leaf_test_design._unchanged, FOLDER + "pair.test.ts"
        before = ('import { beforeEach, describe, expect, it, test } from "vitest";\n'
                  'import { TABLE } from "../../../src/extra.js";\nconst code = (name: string) => `${TABLE[name]} ok`;\n'
                  'describe("table", () => {\n  beforeEach(() => { /* nothing */ });\n'
                  '  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n'
                  '  test.each([200, 404])("holds %i", (value) => { expect(value).toBe(value); });\n'
                  '  test(`says ok`, () => { expect(code("ok")).toBe("200 ok"); });\n'
                  '  test("twice", () => {});\n  test("twice", () => {});\n  test.skip("later", () => {});\n'
                  '  it.concurrent("at once", async () => { expect(await TABLE.ok).toBe(200); })\n});\n'
                  'describe.each([1, 2])("row %i", (row) => { test("in a table", () => { expect(row).toBe(row); }); });\n'
                  'test("a" + "b", () => {});\ntest("alone", () => { expect(1).toBe(1) })\n')
        every = ["table > holds ok", "table > says ok", "table > at once", "alone"]
        self.assertEqual(unchanged(before, before, path), every)  # no row of a table, no name two tests have or none
        self.assertEqual(leaf_test_design._unchanged(before, before), [])  # read as Python without a vitest file's path
        for change, named in (
                # A comment, white space within a line, a semicolon after a case: no text of a case, and nothing
                # a case reads. A line break between two tokens may end a statement, and counts as a change.
                (lambda text: text.replace("/* nothing */", "/*  other  */").replace("toBe(1) })", "toBe(1)   });"), every),
                (lambda text: text.replace("/* nothing */", "// other\n"), []),
                # One case corrected, taken out, or a new one beside them: the others are what they were.
                (lambda text: text.replace("toBe(200); });\n  test.each", "toBe(201); });\n  test.each"), every[1:]),
                (lambda text: text.replace('  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n', ""), every[1:]),
                (lambda text: text.replace('  test("twice"', '  test("new", () => { expect(2).toBe(2); });\n  test("twice"', 1),
                 every),
                # A changed string, a line break inside a statement, another way to run the case: a changed case.
                (lambda text: text.replace('"200 ok"', '"200  ok"'), [every[0], *every[2:]]),
                (lambda text: text.replace("expect(TABLE.ok).toBe(200); });", "expect(TABLE.ok)\n.toBe(200); });"), every[1:]),
                (lambda text: text.replace('test("alone"', 'test.only("alone"'), every[:3]),
                # What a case reads beside itself changed (a helper, a hook, an import), or a test that cannot
                # be named did (a row of a table, one of two tests of a name, one that was skipped): none is named.
                (lambda text: text.replace("} ok`", "} OK`"), []),
                (lambda text: text.replace("{ /* nothing */ }", "{ TABLE.ok = 0; }"), []),
                (lambda text: text.replace('from "../../../src/extra.js"', 'from "../../../src/core.js"'), []),
                (lambda text: text.replace("expect(value).toBe(value)", "expect(value).toBe(200)"), []),
                (lambda text: text.replace('test("twice", () => {});\n  test.skip', 'test("twice", () => { TABLE.ok; });\n  test.skip'), []),
                (lambda text: text.replace("test.skip", "test"), []),
                (lambda text: text.replace('describe("table"', 'describe("other"'), []),
                # A case that was moved has its name and its text, and other hooks and constants around it, or
                # does not run: into the other suite of that name, into a suite whose name is computed, under
                # a condition. It is named no more; the cases that stayed where they were are.
                # (Here the suite it moves into is new as well, so what every case reads beside itself changed.)
                (lambda text: text.replace('  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n', "").replace(
                    'describe.each', 'describe("table", () => {\n  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n});\n'
                    'describe.each'), []),
                # A text that does not close what it opens is not read at all.
                (lambda text: text + 'test("open", () => {', [])):
            with self.subTest(named=named, changed=change(before)[-80:]):
                self.assertNotEqual(change(before), before)
                self.assertEqual(unchanged(before, change(before), path), named)
        self.assertEqual(unchanged(before + 'test("open", () => {', before, path), [])
        # The same with nothing new outside the cases: the block the case moves into stands in both files.
        blocks = ('describe("table", () => {\n  const code = 404;\n  beforeEach(() => {});\n});\n'
                  'describe(String(TABLE.ok), () => {\n  beforeEach(() => { TABLE.ok; });\n});\n'
                  'if (TABLE.missing) {\n  beforeEach(() => { TABLE.missing; });\n}\n')
        moved = before + blocks
        case = '  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n'
        self.assertEqual(unchanged(moved, moved, path), every)
        for block in ('describe("table", () => {\n  const code = 404;\n  beforeEach(() => {});\n',
                      "describe(String(TABLE.ok), () => {\n  beforeEach(() => { TABLE.ok; });\n",
                      "if (TABLE.missing) {\n  beforeEach(() => { TABLE.missing; });\n"):
            with self.subTest(block=block):
                after = moved.replace(case, "").replace(block, block + case)
                self.assertNotEqual(after, moved)
                self.assertEqual(unchanged(moved, after, path), every[1:])
        # Two cases that change places with nothing between them stand where they stood among what is outside them.
        pair = 'import { expect, test } from "vitest";\n%s%s' % (case, 'test("alone", () => { expect(1).toBe(1) });\n')
        swapped = 'import { expect, test } from "vitest";\n%s%s' % ('test("alone", () => { expect(1).toBe(1) });\n', case)
        self.assertEqual(unchanged(pair, swapped, path), ["alone", "holds ok"])
        # Every case that did not change is named, however many there are, as every function of a pytest file
        # is: the reviewer takes a case the list does not name as written or changed after the first review.
        # (Before: the first five, so the sixth and later untouched cases of a corrected file counted as changed.)
        many = 'import { expect, test } from "vitest";\n' + "".join(
            'test("holds %d", () => { expect(%d).toBe(%d); });\n' % (n, n, n) for n in range(9))
        self.assertEqual(unchanged(many, many.replace("toBe(8)", "toBe(9)"), path), ["holds %d" % n for n in range(8)])
        # A name is given whole or not at all. (Before: cut at 120 characters, where it was the name of every case
        # under one long suite title, the changed one among them, so the reviewer could not tell which was meant.)
        long = ('import { describe, expect, test } from "vitest";\ndescribe("%s", () => {\n'
                '  test("a", () => { expect(1).toBe(1); });\n  test("b", () => { expect(2).toBe(2); });\n});\n'
                'test("short", () => { expect(3).toBe(3); });\n' % ("t" * 125))
        self.assertEqual(unchanged(long, long.replace("toBe(2)", "toBe(4)"), path), ["short"])

    def commit(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "more"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def uncollected(self, configuration, status):
        self.commit({"vitest.include": configuration})
        accepted, rejected, failures, _ = self.design("good")
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "extra", leaf_test_design.NOT_COLLECTED)])
        self.assertRegex(failures[0]["detail"], "^No test is designed: a file with one passing test, .* passed at none of "
                         "the places .*: tests/nanolize_contracts/nanolize_probe/collected.test.ts, the run reported no test "
                         "of it \\(exit status %d\\); src/nanolize_contracts/nanolize_probe/collected.test.ts, the run "
                         "reported no test of it \\(exit status %d\\)\\. " % (status, status))
        self.assertFalse(self.log.exists())  # no session was started
        # The file is gone again, with its directories: the tree is as the design found it.
        self.assertFalse((self.tree / "tests").exists())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.tree, capture_output=True, text=True).stdout, "")

    def test_no_designer_is_asked_where_the_runner_would_not_run_a_designed_file(self):
        # The project's configuration collects the test files of one directory alone, which is none a designed
        # file of this leaf could stand in (the usual one, or one beside the leaf's source: test_designed_places
        # has the project that collects the second). Before, the designer was asked and its file refused for a
        # run that reported no test; nothing said that no file could have passed.
        self.uncollected("elsewhere/\n", 1)

    def test_a_run_that_passes_without_a_test_is_no_run_of_a_designed_file(self):
        self.uncollected("elsewhere/ passWithNoTests\n", 0)

    def test_the_audit_says_where_a_selection_has_no_command_for_a_designed_file(self):
        # The fixture's checks start no vitest: with the design on, nothing would be designed for its leaves.
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        def notes(**policy):
            found = execution_readiness.audit_execution_readiness(self.root, plan, True, policy=validate_policy({**POLICY, **policy}))
            return [(note["code"], note["capabilities"]) for note in found["notes"]]
        self.assertEqual(notes(), [("design_not_available", ["core", "extra"])])
        # The audit knows the owner's command, which the notes at a review's start do not.
        self.assertEqual(notes(test_template=self.template), [])
        self.assertEqual([note["code"] for note in execution_readiness.check_notes(self.root, plan)], ["design_not_available"])

    def test_the_review_tool_says_what_the_receipt_s_note_of_such_a_selection_is_read_from(self):
        # The receipt of a review that is not public takes its notes without the review's leaf test policy
        # (check_notes is given none), and that of a public review takes them from the audit made with it. So the
        # note of capabilities no test is designed for differs between the two, in both directions: it stands
        # where the review's test_template has the capabilities designed for (here), and it is missing where
        # that template leaves a capability without a designer (below). The description of the tool that
        # returns the receipt said of that note "whatever the leaf test policy says", then "as the review is
        # configured", then that it "stands also where" the template designs, read "from the plan and its
        # retained checks alone": the first two are untrue of such a receipt, the third says one direction of
        # two and leaves out the repository, which the notes are read from as well (which leaves have a build
        # shell, which a knockout reaches). And the page's line for the note said of every case that none of
        # the capabilities holds source of an ecosystem a job designs tests for, which these two, of TypeScript
        # source, do.
        from nanolize import execution_server, mcp_server, scope_check
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        policy = validate_policy({**POLICY, "test_template": self.template})
        note, = execution_readiness.check_notes(self.root, plan)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["core", "extra"]))
        audit = execution_readiness.audit_execution_readiness(self.root, plan, True, policy=policy)
        self.assertEqual(audit["notes"], [])
        self.assertLessEqual({"core", "extra"}, set(execution._asked_by_design(plan, policy)))
        self.assertTrue(ecosystems.designable(["src/core.ts"]))
        # The same receipt's scope check has the main job's audit as a Submit makes it, with the policy, and
        # says how many notes that audit has: none here, where check_notes holds one.
        self.assertEqual([scope_check.readiness(self.root, plan, given, draft=False)["main"]["notes"]
                          for given in (policy, None)], [0, 1])
        # The other direction: a JavaScript capability whose retained check starts Jest, a Python script beside
        # it, and Jest's command as the review's test_template. No Submit is refused, the script's capability
        # gets no designer, and only the reading with the policy says so.
        jest = {"name": "suite", "argv": ["node", "node_modules/jest/bin/jest.js"], "capabilities": ["core"]}
        mixed = {"selection": {"kept": ["app", "core", "tool"]}, "checks": {"retained": [{"name": "suite"}]},
                 "capabilities": [{"id": "app", "files": []}, {"id": "core", "parent": "app", "files": ["src/core.js"]},
                                  {"id": "tool", "parent": "app", "files": ["scripts/build.py"]}],
                 "manifest": {"checks": [jest], "dependency_directories": []}}
        other = validate_policy({**POLICY, "test_template": leaf_test_design.designed_template(jest, ())})
        self.assertIsNone(execution._unconfigured_leaf_steps({"check_validation": other, "runner_argv": ["codex", "exec"]},
                                                             mixed, other))
        self.assertEqual(sorted(execution._asked_by_design(mixed, other)), ["core"])
        self.assertEqual(execution_readiness._undesigned(mixed, None), [])
        self.assertEqual([(item["code"], item["capabilities"]) for item in execution_readiness._undesigned(mixed, other)],
                         [("design_not_available", ["tool"])])
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        self.assertIn("design_not_available (capabilities of the selection for which no test is designed, or none in "
                      "the language of their source, and why; a review that is not public reads this note from the "
                      "plan and the repository, without check_validation, so it can stand where the review's "
                      "test_template has them designed for, and be missing where that template leaves capabilities "
                      "without a designer; scope_check.readiness.main of the same receipt is the audit made with "
                      "check_validation, and its notes is the number of that audit's notes)", described)
        line = execution_server._SELECTION_NOTES["design_not_available"]
        for gone in ("whatever the leaf test policy says", "no test is designed as the review is configured",
                     "none of its capabilities with source holds source of an ecosystem",
                     "from the plan and its retained checks alone", "so it stands also where"):
            self.assertNotIn(gone, described + " " + line)
        self.assertIn("by the readiness note of that selection, which a review that is not public reads without the "
                      "review's leaf test policy", line)

    def test_the_audit_waits_for_the_design_of_vitest_files_as_for_one_of_pytest_files(self):
        # A manifest with a contract whose external leaf has no check: the design writes its tests, so the
        # audit does not ask for a check of it, where the design has a command and that leaf to ask.
        contract = [{**node, **({"interface": [graph_contract.es_entry("src/extra.ts", "TABLE", "constant")]}
                                if node["id"] == "extra" else {"surface": "internal"})} for node in self.raw["capabilities"]]
        vitest = {"name": "vitest", "capabilities": ["core"], "compare": "exit",
                  "argv": [str(self.node), "vitest.mjs", "run", "--reporter=junit", "--outputFile={junit_path}"]}
        def missing(checks, **policy):
            manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract, "checks": checks})["manifest"]
            found = execution_readiness.audit_execution_readiness(
                self.root, plan_capabilities(self.root, manifest, excluded=[]), True, policy=validate_policy({**POLICY, **policy}))
            return [issue["capabilities"] for issue in found["issues"] if issue["code"] == "selected_leaf_checks_missing"]
        core = self.raw["checks"][:1]
        self.assertEqual(missing(core), [["extra"]])  # no command for a designed file: a check is asked for
        self.assertEqual(missing([*core, vitest]), [])  # a retained check starts vitest: before, only pytest counted
        self.assertEqual(missing(core, test_template=self.template), [])
        self.assertEqual(missing([*core, vitest], design=False), [["extra"]])
        # An owner's command of another runner designs nothing for this leaf: before, any command counted.
        self.assertEqual(missing(core, test_template={"argv": ["npx", "mocha", "{test_file}", "{junit_path}"]}), [["extra"]])

    def test_the_audit_waits_only_for_the_leaves_the_design_asks(self):
        # A Python leaf beside the ES leaves, both external and without a check. The design asks the leaves of
        # its command's ecosystem; the audit asked a check of neither, as if the design wrote tests for both.
        self.commit({"tool/gen.py": "def gen():\n    return 1\n"})
        nodes = [{**node, **({"interface": [graph_contract.es_entry("src/extra.ts", "TABLE", "constant")]}
                             if node["id"] == "extra" else {"surface": "internal"})} for node in self.raw["capabilities"]]
        nodes.append({"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool/gen.py"],
                      "interface": ["Public callable tool.gen.gen()"]})
        manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": nodes, "checks": self.raw["checks"][:1]})["manifest"]
        plan = plan_capabilities(self.root, manifest, excluded=[])
        def missing(**policy):
            found = execution_readiness.audit_execution_readiness(self.root, plan, True, policy=validate_policy({**POLICY, **policy}))
            return [(issue["capabilities"], "writes tests for the other leaves" in issue["detail"])
                    for issue in found["issues"] if issue["code"] == "selected_leaf_checks_missing"]
        pytest = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        self.assertEqual(missing(test_template=self.template), [(["tool"], True)])
        self.assertEqual(missing(test_template=pytest), [(["extra"], True)])
        self.assertEqual(missing(), [(["extra", "tool"], False)])  # no command: as without a design
        self.assertEqual(missing(test_template=pytest, design=False), [(["extra", "tool"], False)])

    def test_a_leaf_of_another_ecosystem_than_the_command_s_gets_no_designer(self):
        # A project with a Python tool beside its ES modules, and a design whose command runs vitest: the
        # Python leaf is not asked for vitest files, which could import nothing of it, and the record says why.
        self.commit({"tool/gen.py": "def gen():\n    return 1\n"})
        self.raw["capabilities"].append({"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool/gen.py"]})
        self.raw["checks"].append({"name": "tool-weak", "capabilities": ["tool"],
                                   "argv": [sys.executable, "-B", "-c", "open('tool/gen.py')"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        accepted, rejected, failures, _ = self.design("good", targets=("extra", "tool"))
        self.assertEqual(([test["capability"] for test in accepted], rejected), (["extra"], []))
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "tool", leaf_test_design.OTHER_ECOSYSTEM)])
        self.assertIn("runs vitest files, and this capability's source is of another ecosystem", failures[0]["detail"])
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in self.told()], ["extra"])

    def test_a_leaf_stated_in_words_no_import_takes_up_gets_no_designer_where_it_can_be_knocked_out(self):
        # Before: such a leaf got a designer in both rounds. The contract gate refuses the import its words
        # speak of, no vitest file may start a process, and a file that enters another way is held to the
        # knockout of functions it cannot call by any listed name: nothing it wrote could be a valid test.
        from nanolize import es_contract
        effect = es_contract.EFFECT_ENTRY % "src/extra.ts"

        def designed(interface):
            contract = [{**node, **({"interface": interface} if node["id"] == "extra" else {"surface": "internal"})}
                        for node in self.raw["capabilities"]]
            self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract})["manifest"]
            if self.log.exists():
                self.log.unlink()
            failures = self.design("good")[2]
            return failures, [entry["payload"]["leaf"]["id"] for entry in self.told()] if self.log.exists() else []
        # The fixture's leaf is a table without a function: nothing to knock out, so a file of it is accepted
        # without that step, and its designer is asked whatever its contract states.
        self.assertEqual(designed([effect]), ([], ["extra"]))
        self.commit({"src/extra.ts": "export const TABLE = { ok: 200, missing: 404 };\n"
                                     "export function register(): number { return TABLE.ok; }\n"})
        failures, asked = designed([effect])
        self.assertEqual((failures, asked), ([{"round": 1, "capability": "extra", "status": "no_export_in_contract",
                                               "detail": leaf_test_design.NO_EXPORT_DETAIL}], []))
        for words in ("Program src/extra.ts: the command fixture of the package",
                      es_contract.UNFOLLOWED_STANDS % "@/extra"):
            with self.subTest(words=words):
                self.assertEqual([item["status"] for item in designed([words])[0]], [leaf_test_design.NO_EXPORT])
        # A listed export beside such words is a way in, and so is an export the words themselves name (the
        # gate lets that import pass); words of no such form say nothing of how the leaf is reached. Each
        # keeps its designer.
        for interface in ([effect, graph_contract.es_entry("src/extra.ts", "TABLE", "constant")],
                          [es_contract.UNNAMED_ENTRY % ("register", "src/extra.ts")],
                          ["The table of status codes a user reads"]):
            with self.subTest(interface=interface):
                self.assertEqual(designed(interface)[1], ["extra"])
        self.assertTrue(leaf_test_design._beyond_imports([effect]))
        self.assertFalse(leaf_test_design._beyond_imports(None))
        # Only the form a conversion writes is a command of the package: a sentence that begins with the word is none.
        self.assertFalse(leaf_test_design._beyond_imports(["Program output is written as JSON: the table of codes"]))
        self.assertEqual(designed(["Program output is written as JSON"])[1], ["extra"])

    def test_a_leaf_that_a_listed_export_reaches_keeps_its_designer_whatever_words_state_it(self):
        # One import that nobody followed gives every capability the words "Everything its source files export".
        # A leaf whose functions a listed export of another leaf calls is tested through that export (a file
        # that takes it fails by behavior with the leaf knocked out), so it is asked; one that no listed export
        # loads is not.
        from nanolize import es_contract
        everything = es_contract.UNFOLLOWED_STANDS % "@/setup"
        self.commit({"src/extra.ts": "export function scale(value: number): number { return value * 2; }\n",
                     "src/core.ts": 'import { scale } from "./extra";\n'
                                    "export const run = (value: number): number => scale(value) + 1;\n"})

        def designed(core_imports):
            if not core_imports:
                self.commit({"src/core.ts": "export const run = (value: number): number => value + 1;\n"})
            contract = [{**node, "interface": [everything] if node["id"] == "extra" else
                         [graph_contract.es_entry("src/core.ts", "run", "function"), everything]}
                        if node["id"] in ("core", "extra") else {**node, "surface": "internal"}
                        for node in self.raw["capabilities"]]
            self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract})["manifest"]
            if self.log.exists():
                self.log.unlink()
            failures = self.design("good")[2]
            return ([item["status"] for item in failures if item["capability"] == "extra"],
                    [entry["payload"]["leaf"]["id"] for entry in self.told()] if self.log.exists() else [])
        self.assertEqual(designed(True), ([], ["extra"]))
        reached = lambda: leaf_test_design._loaded_by_exports(
            self.tree, plan_capabilities(self.tree, self.manifest, excluded=[]), ["src/core.ts:run"])
        self.assertEqual(reached(), {"src/core.ts", "src/extra.ts"})  # read to the end, not kept for want of an answer
        self.assertEqual(designed(False), ([leaf_test_design.NO_EXPORT], []))
        self.assertEqual(reached(), {"src/core.ts"})
        self.assertIn("no file that holds an export the contract lists loads a file of it", leaf_test_design.NO_EXPORT_DETAIL)

    def test_the_designer_is_told_of_the_dependency_directories_its_files_run_with(self):
        lent = [{"path": "node_modules", "directory": str(self.installed)}]
        accepted, rejected, failures, _ = self.design("good", dependency_directories=lent)
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([FOLDER + "table.test.ts"], [], []))
        self.assertEqual(self.told()[0]["payload"]["test_environment"]["dependency_directories"], lent)
        self.log.unlink()
        self.design("good")  # a manifest without them: nothing is said, as for a Python project
        self.assertNotIn("dependency_directories", self.told()[0]["payload"]["test_environment"])

    def test_on_a_manifest_with_a_contract_a_file_takes_only_the_exports_it_fixes(self):
        contract = [{**node, **({"interface": [graph_contract.es_entry("src/extra.ts", "TABLE", "constant")]}
                                if node["id"] == "extra" else {"surface": "internal"})} for node in self.raw["capabilities"]]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract})["manifest"]
        accepted, rejected, failures, _ = self.design("contract")
        self.assertEqual((sorted(test["path"] for test in accepted), failures),
                         ([FOLDER + "table.test.ts", FOLDER + "typed.test.ts"], []))
        self.assertEqual({item["path"][len(FOLDER):]: item["reasons"] for item in rejected}, {
            "other.test.ts": ["outside_external_contract", "not in the external contract: src/extra.ts:HIDDEN"],
            "whole.test.ts": ["outside_external_contract", "not in the external contract: src/core.ts:*"],
            # (the design's own tree says what the project's name leads to)
            "named.test.ts": ["outside_external_contract", "not in the external contract: src/core.ts:run"]})
        told = self.told()[0]
        self.assertEqual((told["payload"]["leaf_external_names"], told["payload"]["external_names"], told["listed"]),
                         (["src/extra.ts:TABLE"], {"src/extra.ts": ["TABLE"]}, "src/extra.ts:TABLE\n"))
        self.assertTrue(any("leaf_external_names lists, written path:export" in line for line in told["prompt"]))

    def test_an_export_the_contract_fixes_is_taken_by_its_name_though_it_starts_with_an_underscore(self):
        # Before, the gate before a run refused such an import whatever the contract fixed, and let any private
        # export pass that was taken by a string.
        self.commit({"src/extra.ts": "export const TABLE = { ok: 200, missing: 404 };\nexport const _legacy = TABLE;\n"
                                     "export const _hidden = TABLE;\n"})
        contract = [{**node, **({"interface": [graph_contract.es_entry("src/extra.ts", name, "constant")
                                               for name in ("TABLE", "_legacy")]}
                                if node["id"] == "extra" else {"surface": "internal"})} for node in self.raw["capabilities"]]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract})["manifest"]
        accepted, rejected, failures, _ = self.design("listed")
        self.assertEqual((sorted(test["path"] for test in accepted), failures),
                         ([FOLDER + "legacy.test.ts", FOLDER + "string.test.ts"], []))
        refused = {item["path"][len(FOLDER):]: item["reasons"] for item in rejected}
        self.assertEqual(refused, {
            "hidden.test.ts": ["private_name", "names: _hidden", "outside_external_contract",
                               "not in the external contract: src/extra.ts:_hidden"],
            "member.test.ts": ["private_name", "names: _ok"]})
        # The program in the designer's workspace said the same of the four files, from the list and the files
        # its settings name.
        self.assertEqual(self.told()[0]["checked"][:-1], [
            FOLDER + "hidden.test.ts: REFUSED before it would run", "    private_name: names: _hidden",
            FOLDER + "legacy.test.ts: passes the rules before a run",
            FOLDER + "member.test.ts: REFUSED before it would run", "    private_name: names: _ok",
            FOLDER + "string.test.ts: passes the rules before a run"])

    def test_a_leaf_whose_contract_lists_exports_is_not_stated_in_words_only(self):
        def words_only(entry):
            capabilities = [{**node, **({"interface": [entry]} if node["id"] == "extra" else {"surface": "internal"})}
                            for node in self.raw["capabilities"]]
            raw = {**self.raw, "capabilities": capabilities, "checks": self.raw["checks"][:1]}  # no check of the leaf
            return graph_contract.words_only(plan_capabilities(self.root, build_agent_knowledge(self.root, raw)["manifest"],
                                                               excluded=[]))
        self.assertEqual(words_only("The table of status codes a user reads"), ["extra"])
        self.assertEqual(words_only(graph_contract.es_entry("src/extra.ts", "TABLE", "constant")), [])

    def calling(self, mode, pair):
        """The design of the files of ``mode``, with ``pair`` as what the leaf's knockout showed of every file:
        (rejections, failures, what each trial was handed: the ecosystem and the runner of the design's form, and
        the calls of each file: while it loads, after it)."""
        handed, real = [], leaf_test_design._trial

        def captured(tree, manifest, *arguments, **named):
            names = [check["name"] for check in manifest["checks"]]
            return {"validity": {"checks": dict.fromkeys(names, VALID), "matrix": {name: {"extra": pair} for name in names}}}

        def trying(*arguments, **named):
            handed.append((named.get("kind"), named.get("runner"),
                           [(test.get("loaded"), test.get("late")) for test in arguments[2]]))
            return real(*arguments, **named)
        with patch.object(leaf_test_design, "_captured", captured), patch.object(leaf_test_design, "_leaving", return_value={}), \
                patch.object(leaf_test_design, "_trial", trying):
            _, rejected, failures, _ = self.design(mode, rounds=2)
        return rejected, failures, handed

    def test_a_vitest_file_that_calls_the_leaf_in_a_describe_callback_and_lost_its_cases_is_asked_again(self):
        # vitest calls the callback of a describe once the file is loaded, where a knocked-out function throws:
        # the file loses its cases, which for a leaf with one file reads as a leaf that breaks importing. The
        # design reads the call where it gates the file, the refusal names it, and the leaf is asked again.
        rejected, failures, handed = self.calling("late", BROKEN)
        self.assertEqual(handed[0][2], [(["TABLE.rows"], ["TABLE.rows"])])
        self.assertEqual(rejected[0]["reasons"][:2], ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "TABLE.rows"])
        told = self.told()
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in told], ["extra", "extra"])
        again = [item["reasons"][:2] for item in told[1]["payload"]["feedback"] if "path" in item]
        self.assertEqual(again, [["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "TABLE.rows"]])
        self.assertEqual([item for item in failures if item["status"] == "knockout_breaks_import"], [])

    def test_a_vitest_file_that_calls_the_leaf_in_a_hook_that_runs_once_and_lost_its_cases_is_asked_again(self):
        # vitest skips the cases of a file whose beforeAll threw, which reads as cases that are gone: a leaf whose
        # files all end so was given up as one that breaks importing, with no round asked, while the sentence
        # after the code named that hook as a cause.
        rejected, failures, handed = self.calling("hook", BROKEN)
        # No call outside the tests and the hooks; one in the hook.
        self.assertEqual(handed[0][2], [(None, ["TABLE.rows"])])
        self.assertEqual(rejected[0]["reasons"][:2], ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "TABLE.rows"])
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in self.told()], ["extra", "extra"])
        self.assertEqual([item for item in failures if item["status"] == "knockout_breaks_import"], [])

    def test_a_vitest_file_that_calls_the_leaf_at_its_top_is_told_so_where_it_passed_the_knockout(self):
        # What a test file runs of the leaf while it is loaded runs as written under the knockout (the trial's
        # plan names the file on trial, and a knockout marks the test files of its plan), so a file whose test
        # only compares what its top computed passes with the leaf knocked out: it is told the call.
        rejected, _, handed = self.calling("top", {"outcome": "survived"})
        self.assertEqual(handed[0][2], [(["TABLE.rows"], None)])
        self.assertEqual(rejected[0]["reasons"][:2], ["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % "TABLE.rows"])

    def test_a_leaf_whose_vitest_files_call_it_at_their_top_alone_and_lost_their_cases_is_not_asked_again(self):
        # The call at the top ran as written, so it is not why the files lost their cases.
        rejected, failures, _ = self.calling("top", BROKEN)
        self.assertEqual(rejected[0]["reasons"], ["knockout_breaks_import", *leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"]])
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in self.told()], ["extra"])
        self.assertEqual([item["status"] for item in failures], ["knockout_breaks_import"])

    def test_the_trial_of_a_design_names_the_files_on_trial_to_the_knockout_as_test_files_of_its_plan(self):
        # Why a call at the top of a designed file runs as written: the trial plans the tree with the files on
        # trial committed, so they are test files that a retained check of that plan names, which a knockout
        # marks and does not knock out (leaf_test_validity.named_tests, knockout_sources' ``beside``).
        from nanolize import leaf_test_validity
        seen, real = [], leaf_test_validity.named_tests

        def named(plan):
            seen.append(real(plan))
            return seen[-1]
        self.commit({"src/extra.ts": "export const TABLE = { ok: 200, missing: 404 };\n"
                                     "export function rows(): number[] { return [TABLE.ok]; }\n"})
        with patch.object(leaf_test_validity, "named_tests", named):
            self.design("good")
        self.assertIn([FOLDER + "table.test.ts"], seen)

    def test_a_leaf_with_its_valid_test_is_asked_to_correct_its_refused_vitest_files_where_a_round_is_left(self):
        # Which refused files a later session starts from follows the design's form. For a design of vitest
        # files that is one session more for a leaf that lacks nothing, in each round that is left, as a leaf of
        # pytest files always got; before, no such leaf was asked again, and no refused vitest file was ever
        # one to start from.
        accepted, _, _, _ = self.design("mixed", rounds=2)
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "table.test.ts"])
        first, second = self.told()[:2]
        self.assertNotIn("earlier_files", first["payload"])
        corrected = [FOLDER + "fails.test.ts", FOLDER + "mocked.test.ts"]       # not the .py file, not the misnamed one
        self.assertEqual((second["payload"]["wanted"], second["payload"]["earlier_files"]), ("rework", corrected))

    def test_the_files_of_one_answer_are_each_refused_for_their_own_reason(self):
        accepted, rejected, _, _ = self.design("mixed")
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "table.test.ts"])
        refused = {item["path"][len(FOLDER):]: item["reasons"][:2] for item in rejected}
        self.assertEqual(refused["mocked.test.ts"], ["forbidden_call", "calls: vi.mock"])
        self.assertEqual(refused["test_table.py"][0], "invalid_or_taken_path")  # a pytest file in a design of vitest files
        self.assertEqual(refused["Table.test.ts"][0], "no_content")  # no name of a designed file: not read from the workspace
        self.assertEqual(refused["fails.test.ts"][0], "not_passing_on_original")


if __name__ == "__main__":
    unittest.main()
