# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A design of test files for a Node project whose runner is not vitest: no round is spent where the
runner the command names is not installed."""

from __future__ import annotations

import ast
import inspect
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import test_design_calls_job as calls
import test_vitest_design as vitest
from nanolize import leaf_test_design
from nanolize.job_tools import invoke

VITEST = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                   "--outputFile={junit_path}"]}
RUNNER = "import sys\nopen(sys.argv[2], 'a').write('{\"leaf\": \"asked\"}\\n')\nsys.exit(1)\n"


class RunnerAbsentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.tree, self.installed = self.base / "tree", self.base / "installed" / "node_modules"
        self.tree.mkdir()
        self.installed.mkdir(parents=True)

    def absent(self, template=VITEST, lent=()):
        return leaf_test_design.runner_absent(template, self.tree, lent)

    def test_the_runner_a_command_names_is_looked_for_in_the_tree_and_in_what_is_lent(self):
        lent = [{"path": "node_modules", "directory": str(self.installed)}]
        # A project of Jest that was given vitest's command: nothing holds the file.
        self.assertEqual(self.absent(), {"runner": "vitest", "file": "node_modules/vitest/vitest.mjs", "looked": ["the tree"]})
        self.assertEqual(self.absent(lent=lent), {"runner": "vitest", "file": "node_modules/vitest/vitest.mjs",
                                                  "looked": ["the tree", "the lent node_modules"]})
        said = leaf_test_design.absent_said(self.absent(lent=lent))
        for word in ("starts vitest at node_modules/vitest/vitest.mjs", "looked in: the tree, the lent node_modules",
                     "test_template", "dependency_directories"):
            self.assertIn(word, said)
        # The lent install holds it, or the tree itself does.
        (self.installed / "vitest").mkdir()
        (self.installed / "vitest" / "vitest.mjs").write_text("// vitest\n")
        self.assertIsNone(self.absent(lent=lent))
        self.assertIsNotNone(self.absent())                    # not lent: still absent
        (self.tree / "node_modules" / "vitest").mkdir(parents=True)
        (self.tree / "node_modules" / "vitest" / "vitest.mjs").write_text("// vitest\n")
        self.assertIsNone(self.absent())

    def test_an_install_below_a_package_of_the_tree_is_found_by_where_it_is_lent(self):
        template = {"argv": ["node", "packages/a/node_modules/vitest/vitest.mjs", "run", "{test_file}",
                             "--reporter=junit", "--outputFile={junit_path}"]}
        root = [{"path": "node_modules", "directory": str(self.installed)}]
        package = [{"path": "packages/a/node_modules", "directory": str(self.installed)}]
        (self.installed / "vitest").mkdir()
        (self.installed / "vitest" / "vitest.mjs").write_text("// vitest\n")
        self.assertEqual(self.absent(template, root)["looked"], ["the tree"])   # lent at another place
        self.assertIsNone(self.absent(template, package))

    def test_only_a_command_whose_answer_is_certain_is_judged(self):
        there = self.base / "vitest.mjs"
        there.write_text("// vitest\n")
        rest = ["run", "{test_file}", "--reporter=junit", "--outputFile={junit_path}"]
        for argv in (["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],     # pytest files
                     ["npx", "vitest", *rest],                                                # through a launcher
                     ["node", "vitest.mjs", *rest], ["node", "tools/vitest/vitest.mjs", *rest],  # by another path
                     ["node", "../node_modules/vitest/vitest.mjs", *rest],
                     ["node", str(there), *rest]):                                            # a whole path that is a file
            with self.subTest(argv=argv):
                self.assertIsNone(self.absent({"argv": argv}))
        # A whole path that is no file.
        gone = str(self.base / "gone" / "node_modules" / "vitest" / "vitest.mjs")
        self.assertEqual(self.absent({"argv": ["node", gone, *rest]}), {"runner": "vitest", "file": gone, "looked": [gone]})


JEST = {"argv": ["node", "node_modules/jest/bin/jest.js", "--ci", "{test_file}", "--json", "--outputFile={junit_path}"]}


class OtherFormTests(unittest.TestCase):
    def test_the_table_holds_a_form_for_jest_beside_the_one_a_node_design_writes(self):
        from nanolize import ecosystems
        vitest, jest = ecosystems.forms("node")
        self.assertIs(vitest, ecosystems.get("node").designed_test)        # the default is what it was
        self.assertEqual((vitest["runner"], vitest["name"]), ("vitest", "{stem}.test.ts"))
        self.assertEqual((jest["runner"], jest["name"], jest["report"]), ("jest", "{stem}.test.js", "jest"))
        # Jest finds a designed file only where it is told the directory and a pattern for it: its own
        # configuration's roots and patterns leave the directory of designed tests out.
        self.assertEqual(list(jest["argv"]), ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots",
                                              "tests/nanolize_contracts", "--testMatch",
                                              "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"])
        self.assertEqual([form["runner"] for form in ecosystems.forms("python")], ["pytest"])
        self.assertEqual(ecosystems.forms("go"), ())

    def test_a_command_that_starts_jest_is_known_by_its_runner_or_by_how_it_asks_for_the_report(self):
        report = ["{test_file}", "--json", "--outputFile={junit_path}"]
        for argv in (JEST["argv"], ["/env/bin/node", "/env/project/node_modules/jest/bin/jest.js", *report],
                     ["npx", "jest", *report], ["yarn", "jest", "--ci", *report],
                     # A script of the project's own that starts Jest: known by Jest's words for its report.
                     ["node", "./scripts/jest/jest-cli.js", "--release-channel=experimental", *report],
                     ["node", "tools/run-tests.js", *report]):
            with self.subTest(argv=argv):
                self.assertEqual(leaf_test_design.other_form({"argv": argv})["runner"], "jest")
        for argv in (VITEST["argv"], ["npx", "vitest", "run", "{test_file}", "--reporter=junit", "--outputFile={junit_path}"],
                     ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                     ["node", "tools/run-tests.js", "{test_file}", "--outputFile={junit_path}"],      # no --json
                     ["node", "tools/run-tests.js", "{test_file}", "--json", "--junit={junit_path}"],  # another option
                     ["node", "--test", "{test_file}", "--test-reporter-destination={junit_path}"],
                     ["go", "test", "-json", "{test_file}", "--outputFile={junit_path}"]):
            with self.subTest(argv=argv):
                self.assertIsNone(leaf_test_design.other_form({"argv": argv}))
        # A command that starts vitest is vitest's, whatever else it says, and a design for it is what it was.
        both = {"argv": [*VITEST["argv"], "--json"]}
        self.assertIsNone(leaf_test_design.other_form(both))
        self.assertEqual(leaf_test_design.designed_for(both), "node")


class NoRoundTests(calls.DesigningJob):
    untested = None  # the manifest's policy for what cannot be verified here, where a test states one

    def repository(self, *given):
        super().repository(*given)
        if self.untested:
            self.manifest = {**self.manifest, "untested_capabilities": self.untested}

    def test_a_job_whose_design_starts_jest_where_jest_is_not_installed_spends_no_session(self):
        config, _ = self.job(RUNNER, template=JEST)
        result = invoke(config, "design_leaf_tests")
        self.assertEqual((result["outcome"], result["reason"], result["runner"]),
                         ("not_run", leaf_test_design.RUNNER_ABSENT,
                          {"runner": "jest", "file": "node_modules/jest/bin/jest.js", "looked": ["the tree"]}), result)
        self.assertEqual(self.logged(), [])

    def test_a_form_of_the_table_whose_files_cannot_be_designed_ends_the_step_with_a_reason_of_its_own(self):
        # A runner the table names and for which there are no instructions for a designer and no gate (here
        # Jest's, as it stood before its files were designed): nobody is asked.
        config, _ = self.job(RUNNER, template=JEST)
        with unittest.mock.patch.object(leaf_test_design, "DESIGNED_RUNNERS", ("pytest", "vitest")):
            result = invoke(config, "design_leaf_tests")
        self.assertEqual((result["outcome"], result["reason"], result["runner"]),
                         ("not_run", leaf_test_design.FORM_NOT_DESIGNED, {"runner": "jest"}), result)
        self.assertEqual(self.logged(), [])
        self.assertFalse((self.directory / "design").exists())
        said = [event for event in self.events() if "starts jest, and no test file is designed for jest yet" in event]
        self.assertEqual(len(said), 1)

    def settled(self, reason, runners):
        """The job after a design step that ended with ``reason``: what its leaf without a valid test comes to
        where the manifest's policy is drop (stated: with none stated the job keeps the leaf as the original's)."""
        from nanolize import untested
        self.untested = "drop"
        config, directory = self.job(RUNNER, template=JEST)
        with unittest.mock.patch.object(leaf_test_design, "DESIGNED_RUNNERS", runners):
            result = invoke(config, "design_leaf_tests")
        self.assertEqual((result["outcome"], result["reason"]), ("not_run", reason))
        self.assertFalse((directory / "designed-tests.json").exists())
        # The step's event ends as its other events do (no command for a designed file, a design that stopped):
        # one sentence for what follows, in every event of the step.
        said, = [event for event in self.events() if event.startswith("No tests are designed: ")]
        self.assertTrue(said.endswith(" Leaves without a valid test stay gaps."), said)
        plan, baseline = (json.loads((directory / name).read_text()) for name in ("plan.json", "baseline-result.json"))
        missing = baseline["leaf_coverage"]["missing"]
        self.assertEqual(missing, ["extra"])
        self.assertEqual(untested.causes(plan, baseline, missing), {"extra": "no_valid_test"})
        answer = invoke(config, "settle_untested")
        record = json.loads((directory / untested.RECORD).read_text())
        entries = [*record["carried"], *record["dropped"]]
        self.assertEqual([(entry["capability"], entry.get("cause", entry["reason"])) for entry in entries
                          if entry["capability"] == "extra"], [("extra", "no_valid_test")])
        self.assertEqual(answer["outcome"], "done")

    # Neither reason is a leaf's: the step ends before a record of a design is written, so no leaf has a failure
    # of its own (as one has that is not asked for its contract, no_export_in_contract, or because no designed
    # file would run, not_collected). What follows is the same for all of them: the leaf stays without a valid
    # test, its cause is no_valid_test, and the owner's untested policy decides.
    def test_the_leaves_of_a_design_whose_runner_is_not_installed_end_as_any_leaf_without_a_valid_test(self):
        self.settled(leaf_test_design.RUNNER_ABSENT, leaf_test_design.DESIGNED_RUNNERS)

    def test_the_leaves_of_a_design_of_a_form_nobody_designs_end_as_any_leaf_without_a_valid_test(self):
        self.settled(leaf_test_design.FORM_NOT_DESIGNED, ("pytest", "vitest"))

FOLDER = "tests/nanolize_contracts/extra/"
GOOD = ('const { TABLE } = require("../../../src/extra.js");\n\n'
        'describe("table", () => {\n  test("holds ok", () => { expect(TABLE.ok).toBe(200); expect(200).toBe(200); });\n});\n')
# A stand-in for node with Jest: it writes Jest's own report for the file it is given, by the file's text
# alone. Like Jest, it runs a file only where the command names the directory of designed tests as a root
# and a pattern for its files, and it refuses testMatch where the project's configuration (the file
# jest.regex in the tree) names its tests with testRegex.
NODE = """#!%s -B
import json, os, re, sys
arguments = sys.argv[2:]
# Jest's options for roots and patterns take every word up to the next option; any other word names files to run.
lists, named, current = {"--roots": [], "--testMatch": [], "--testRegex": []}, [], None
for word in arguments:
    if current == "--" or word == "--":
        named += [] if word == "--" else [word]
        current = "--"
    elif word.startswith("-"):
        current = word if word in lists else None
    elif current in lists:
        lists[current].append(word)
    else:
        named.append(word)
report = next(word.split("=", 1)[1] for word in arguments if word.startswith("--outputFile="))
if lists["--testMatch"] and os.path.exists("jest.regex"):
    print("Validation Error:\\n\\n  Configuration options testMatch and testRegex cannot be used together.")
    sys.exit(1)
found = sorted(os.path.join(folder, name) for root in lists["--roots"] for folder, _, names in os.walk(root)
               for name in names if name.endswith(".test.js"))
patterns = lists["--testMatch"] or lists["--testRegex"]
found = [path for path in found if any("*" in pattern or pattern == path if lists["--testMatch"] else re.search(pattern, path)
                                       for pattern in patterns)]
found = [path for path in found if not named or any(word in path for word in named)]
if os.path.exists("jest.setup") and len(lists["--roots"]) < 2 and found:
    # A project whose setup finds its own modules by name from its roots: with the directory of designed tests
    # as the only root a file is found and does not load, which Jest reports as a failed file without a test.
    json.dump({"testResults": [{"name": os.path.abspath(path), "status": "failed", "assertionResults": [],
                                "message": "Test suite failed to run"} for path in found]}, open(report, "w"))
    sys.exit(1)
if not found:
    print("No tests found, exiting with code 1")
    json.dump({"testResults": []}, open(report, "w"))
    sys.exit(1)
results, good = [], True
for path in found:
    text = open(path).read()
    passed = all(left == right for left, right in re.findall(r"expect\\((\\d+)\\)\\.toBe\\((\\d+)\\)", text))
    names = re.findall(r'test\\("([^"]+)"', text)
    good = good and passed and bool(names)
    results.append({"name": os.path.abspath(path), "status": "passed" if passed and names else "failed",
                    "assertionResults": [{"ancestorTitles": ["table"], "title": name, "failureMessages": [],
                                          "status": "passed" if passed else "failed"} for name in names]})
json.dump({"testResults": results}, open(report, "w"))
sys.exit(0 if good else 1)
""" % sys.executable
# A file that calls the project while it is loaded, in a form that binds no name: the module called where it is required.
LOADS = ('const made = require("../../../src/extra.js")();\n\n'
         'describe("table", () => {\n  test("holds ok", () => { expect(made.ok).toBe(200); expect(200).toBe(200); });\n});\n')
FILES = {
    "good": {"table.test.js": GOOD},
    "loads": {"table.test.js": LOADS},
    "mixed": {"table.test.js": GOOD,
              "fails.test.js": GOOD.replace("expect(200).toBe(200)", "expect(200).toBe(404)"),
              "mocked.test.js": GOOD + 'jest.mock("../../../src/extra.js");\n',
              "spied.test.js": GOOD + 'jest.spyOn(TABLE, "ok");\n',
              "typed.test.ts": GOOD,                                 # a vitest file's name in a design of Jest files
              "test_table.py": "import extra\n\n\ndef test_table():\n    assert extra\n"},
}


class JestFormTests(unittest.TestCase):
    CHECK = {"name": "jest", "argv": ["/env/bin/node", "node_modules/jest/bin/jest.js", "--ci", "--coverage=false"],
             "capabilities": ["core"], "env": {"PATH": "/env/bin"}, "timeout": 300}
    TAIL = ["{test_file}", "--ci", "--roots", "tests/nanolize_contracts", "--testMatch",
            "**/tests/nanolize_contracts/**/*.test.js", "--json", "--outputFile={junit_path}"]

    def test_a_design_whose_command_starts_jest_writes_jest_files_for_the_node_leaves(self):
        from nanolize import ecosystems
        vitest, jest = ecosystems.forms("node")
        self.assertEqual(leaf_test_design.designed_for(JEST), "node")       # before: read as a command of pytest files
        self.assertIs(leaf_test_design.form_of(JEST), jest)
        self.assertIs(leaf_test_design.form_of(VITEST), vitest)
        self.assertIsNone(leaf_test_design.form_of({"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}))
        self.assertEqual(leaf_test_design.designed_runners("node"), ["vitest", "jest"])
        # A file's name is the form's: a Jest file in a design of Jest files, a vitest file in one of vitest files.
        self.assertEqual(leaf_test_design._test_file("node"), r"[a-z0-9_]+\.test\.ts")       # as it was
        self.assertEqual(leaf_test_design._test_file("node", jest), r"[a-z0-9_]+\.test\.js")
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            for form, name, refused in ((jest, "adds.test.js", []), (jest, "adds.test.ts", ["invalid_or_taken_path"]),
                                        (None, "adds.test.ts", []), (None, "adds.test.js", ["invalid_or_taken_path"])):
                with self.subTest(form=form and form["runner"], name=name):
                    reasons = leaf_test_design._proposal_reasons({"path": FOLDER + name, "content": GOOD}, "extra", tree, set(),
                                                                 kind="node", form=form)
                    self.assertEqual(reasons, refused)

    def test_the_gate_refuses_in_a_jest_file_what_it_refuses_in_a_vitest_file(self):
        from nanolize import design_static_es
        def reasons(text):
            return design_static_es.static_reasons(text, frozenset(), "adds.test.js")[:2]
        self.assertEqual(reasons(GOOD), [])                                # Jest's globals: nothing is imported for them
        for more, said in (('jest.mock("../../../src/extra.js");\n', ["forbidden_call", "calls: jest.mock"]),
                           ('jest.doMock("../../../src/extra.js");\n', ["forbidden_call", "calls: jest.doMock"]),
                           ('jest.spyOn(TABLE, "ok");\n', ["forbidden_call", "calls: jest.spyOn"]),
                           ('const real = jest.requireActual("child_process");\n', ["forbidden_import", "imports: child_process"]),
                           ('const net = require("net");\n', ["forbidden_import", "imports: net"]),
                           ('const mock = jest["mock"];\n', ["forbidden_call", 'calls: jest[...], ["mock"]'])):
            with self.subTest(more=more):
                self.assertEqual(reasons(GOOD + more), said)
        self.assertIn("no_test_function", design_static_es.static_reasons(
            'const { TABLE } = require("../../../src/extra.js");\nexpect(TABLE.ok).toBe(200);\n', frozenset(), "adds.test.js"))

    def test_the_gate_refuses_jests_other_mocks_a_test_that_may_fail_and_a_snapshot_in_a_file(self):
        from nanolize import design_static_es
        def reasons(text, path="adds.test.js"):
            return design_static_es.static_reasons(text, frozenset(), path)[:2]
        for more, said in (('jest.setMock("../../../src/extra.js", { TABLE: {} });\n', "calls: jest.setMock"),
                           ('jest.unstable_mockModule("../../../src/extra.js", () => ({}));\n', "calls: jest.unstable_mockModule"),
                           ('jest.enableAutomock();\n', "calls: jest.enableAutomock"),
                           ('jest.dontMock("../../../src/extra.js");\n', "calls: jest.dontMock"),
                           ('jest.deepUnmock("../../../src/extra.js");\n', "calls: jest.deepUnmock"),
                           ('jest.replaceProperty(TABLE, "ok", 500);\n', "calls: jest.replaceProperty"),
                           ('const fake = jest.createMockFromModule("../../../src/extra.js");\n', "calls: jest.createMockFromModule"),
                           ('jest.retryTimes(5);\n', "calls: jest.retryTimes"),
                           # Under another name, as a destructuring of Jest's own module gives it.
                           ('const { jest: j } = require("@jest/globals");\nj.setMock("../../../src/extra.js", {});\n', "calls: j.setMock"),
                           ('const set = jest["setMock"];\n', 'calls: jest[...], ["setMock"]')):
            with self.subTest(more=more):
                self.assertEqual(reasons(GOOD + more), ["forbidden_call", said])
        # A snapshot that a run writes to a file passes for any value from the second run on: refused, in a
        # Jest file and in a vitest file (which main's gate let through). One whose value stands in the file is
        # a comparison.
        for path in ("adds.test.js", "adds.test.ts"):
            for call in ("toMatchSnapshot()", "toMatchFileSnapshot(\"out.txt\")", "toThrowErrorMatchingSnapshot()"):
                with self.subTest(path=path, call=call):
                    text = GOOD.replace("expect(200).toBe(200)", "expect(TABLE)." + call)
                    self.assertEqual(reasons(text, path), ["forbidden_call", "calls: ." + call.split("(")[0]])
            self.assertEqual(reasons(GOOD.replace("expect(200).toBe(200)", "expect(TABLE).toMatchInlineSnapshot(`ok`)"), path), [])
            # An inline snapshot without its value is written by the first run (with the real Jest, without --ci:
            # the file then read toMatchInlineSnapshot(`4`) and the run passed): refused. Matchers for properties
            # alone are no value either.
            for call in ("toMatchInlineSnapshot()", "toMatchInlineSnapshot( )", "toMatchInlineSnapshot({ ok: expect.any(Number) })",
                         "toThrowErrorMatchingInlineSnapshot()"):
                with self.subTest(path=path, call=call):
                    self.assertEqual(reasons(GOOD.replace("expect(200).toBe(200)", "expect(TABLE)." + call), path),
                                     ["forbidden_call", "calls: ." + call.split("(")[0] + " (without its value)"])
            for call in ('toMatchInlineSnapshot("ok")', "toMatchInlineSnapshot({ ok: expect.any(Number) }, `ok`)",
                         "toThrowErrorMatchingInlineSnapshot(`\"bang\"`)"):
                with self.subTest(path=path, call=call):
                    self.assertEqual(reasons(GOOD.replace("expect(200).toBe(200)", "expect(TABLE)." + call), path), [])
        # A test that passes when its body fails is none a designed file can stand on, and one in a suite Jest
        # skips is none that runs; Jest's names for a focused test and suite are a test and a suite.
        alone = 'const { TABLE } = require("../../../src/extra.js");\n'
        for text in (alone + 'test.failing("fails", () => { expect(TABLE.ok).toBe(404); });\n',
                     alone + 'it.failing.each([1])("fails %s", () => { expect(TABLE.ok).toBe(404); });\n',
                     alone + 'xdescribe("table", () => {\n  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n});\n',
                     alone + 'xit("holds ok", () => { expect(TABLE.ok).toBe(200); });\n'):
            with self.subTest(text=text):
                self.assertIn("no_test_function", design_static_es.static_reasons(text, frozenset(), "adds.test.js"))
        focused = alone + 'fdescribe("table", () => {\n  fit("holds ok", () => { expect(TABLE.ok).toBe(200); });\n});\n'
        self.assertEqual(reasons(focused), [])
        self.assertEqual(design_static_es.test_names(focused, "adds.test.js"), ["table > holds ok"])

    def test_the_cases_of_a_jest_file_that_are_as_they_were_are_named_to_its_second_reviewer(self):
        # The reviewer of a file that answers a veto is told which cases are as the first reviewer read them
        # (unchanged), and its instructions say what such a case is in the files of either runner. A CommonJS
        # file is read by the same reader: its cases are laid to their text as a vitest file's are, Jest's own
        # names for a test and a suite among them.
        head = 'const { TABLE } = require("../../../src/extra.js");\n'
        before = head + (
            'describe("table", () => {\n'
            '  test("holds ok", () => { expect(TABLE.ok).toBe(200); });\n'
            '  it("holds missing", () => { expect(TABLE.missing).toBe(404); });\n'
            '});\n'
            'fdescribe("focused", () => {\n'
            '  fit("is a test", () => { expect(TABLE.ok).toBe(200); });\n'
            '});\n'
            'xdescribe("skipped", () => {\n'
            '  test("never runs", () => { expect(TABLE.ok).toBe(1); });\n'
            '});\n'
            'test.each([200])("row %s", (value) => { expect(TABLE.ok).toBe(value); });\n')
        every = ["table > holds ok", "table > holds missing", "focused > is a test"]
        for path in (FOLDER + "table.test.js", FOLDER + "table.test.ts"):  # the same for either runner's file
            with self.subTest(path=path):
                self.assertEqual(leaf_test_design._unchanged(before, before, path), every)  # no row of a table
                changed = before.replace("expect(TABLE.missing).toBe(404)", "expect(TABLE.missing).toStrictEqual(404)")
                self.assertEqual(leaf_test_design._unchanged(before, changed, path), ["table > holds ok", "focused > is a test"])
                # What is outside the cases is read by every case: the line that loads the project, and a test
                # that does not run (in a suite Jest skips), which is no case.
                self.assertEqual(leaf_test_design._unchanged(before, before.replace("extra.js", "extra"), path), [])
                self.assertEqual(leaf_test_design._unchanged(before, before.replace("toBe(1)", "toBe(2)"), path), [])
        # And the paragraph that says so is read by the second reviewer of Jest files, in words that fit them.
        again = leaf_test_design._reviewer_prompt(earlier=True, kind="node", runner="jest")
        cases = leaf_test_design.prompts.text("test_reviewer.node.earlier")
        self.assertTrue(again.endswith(cases))
        self.assertTrue(cases.startswith("In the files of this review unchanged names cases and no functions, each as the "
                                         "file names it (its suites, then the test, with > between them)"))
        self.assertTrue(again.endswith("\n\n" + leaf_test_design.prompts.text("test_reviewer.earlier") + "\n\n" + cases))
        self.assertNotIn(cases, leaf_test_design._reviewer_prompt(kind="node", runner="jest"))  # a word on a veto, after one

    def test_a_jest_designer_is_told_to_load_the_project_in_the_form_that_runs_under_every_setup(self):
        # Main's sentence sent a designer to import "where its Jest setup compiles import". That is a fact of
        # the project's source, not of the designed file: a <name>.test.js that no transform covers (a
        # TypeScript preset that compiles .ts alone, a transform scoped to the project's own test directory)
        # is a CommonJS script, in which an import statement is a syntax error, and the gate lets such a file
        # pass, so its designer learned it from a failed trial. A require runs under every such setup; only a
        # package that says type module makes the file an ES module.
        from nanolize import design_static_es
        own = leaf_test_design.prompts.text("test_designer.jest")
        self.assertIn("Load the project's modules by their path from that directory with require, also where the project's "
                      "own files are TypeScript or use import and the project's Jest setup compiles them: a file at this place "
                      "is a CommonJS script unless that setup compiles .js files there", own)
        # Jest loads a .js file as an ES module only in its ES-module mode AND in a package that says type module:
        # the designer is sent to import by both, read from the command it is given, and to require in every other
        # case, also in such a package. ("type module" alone sent it to import where the file is a CommonJS script.)
        self.assertIn("Only where a file at this place is loaded as an ES module, load them with import, and take the jest "
                      "object, where a test needs it, from @jest/globals (import { jest } from '@jest/globals')", own)
        self.assertIn("that is where the project's package.json says type module and the command in test_environment starts "
                      "Jest's ES-module mode (--experimental-vm-modules stands before Jest's file in argv, or in "
                      "NODE_OPTIONS of env).", own)
        self.assertIn("In every other case require is what runs, also in a package that says type module", own)
        self.assertNotIn("Only where the project's package.json says type module, load them with import", own)
        # The command and its environment are what the designer's payload holds, with the option kept where a
        # retained check of the project starts Jest so.
        with_option = {"name": "jest", "argv": ["node", "--experimental-vm-modules", "node_modules/jest/bin/jest.js"],
                       "env": {"NODE_OPTIONS": "--experimental-vm-modules"}}
        made = leaf_test_design.designed_template(with_option)
        self.assertEqual(made["argv"][:3], ["node", "--experimental-vm-modules", "node_modules/jest/bin/jest.js"])
        self.assertEqual(made["env"], {"NODE_OPTIONS": "--experimental-vm-modules"})
        self.assertEqual({key: leaf_test_design._environment(made)[key] for key in ("argv", "env")},
                         {"argv": made["argv"], "env": made["env"]})
        for words in ("its Jest setup compiles import", "the way the project's own files load one another",
                      "runs under every such setup", "also where the project's own files use import or are TypeScript:"):
            self.assertNotIn(words, own)
        self.assertEqual(leaf_test_design._designer_prompt(30, kind="node", runner="jest").count(own), 1)
        self.assertNotIn(own, leaf_test_design._designer_prompt(30, kind="node", runner="vitest"))
        # Both forms the designer is told pass the rules before a run, without and with a contract: the require
        # by name, and in a package of type module the import with the jest object taken from Jest's own package.
        path, files, listed = FOLDER + "adds.test.js", ["src/calc.js"], ["src/calc.js:add"]
        case = 'test("adds", () => { expect(add(1, 2)).toBe(3); });\n'
        for text in ('const { add } = require("../../../src/calc");\n' + case,
                     'import { jest } from "@jest/globals";\nimport { add } from "../../../src/calc.js";\n'
                     'beforeEach(() => { jest.useFakeTimers(); });\n' + case):
            with self.subTest(text=text[:40]):
                self.assertEqual(design_static_es.static_reasons(text, frozenset(), path), [])
                self.assertEqual(design_static_es.static_reasons(text, frozenset(), path, listed, files), [])
                self.assertEqual(leaf_test_design._es_contract_reasons({"path": path, "content": text}, files, listed), [])
        # A source that is loaded as an ES module without being compiled is the one thing require cannot load.
        # The await import(path) the designer is told of passes the rules before a run where the design has no
        # external contract; under one the harness refuses it, as every import() of a project file, whatever
        # is taken of its result, and the designer is told that too. (Before: "take that with await
        # import(path) inside a test", in the prompt whose paragraph on the contract refuses it; and Jest
        # runs an import() only in its ES-module mode.)
        self.assertIn("(an .mjs file), which await import(path) inside a test loads only where the command starts "
                      "Jest's ES-module mode; under an external contract the harness refuses that import() too", own)
        dynamic = ('test("adds", async () => {\n  const { add } = await import("../../../src/calc.mjs");\n'
                   '  expect(add(1, 2)).toBe(3);\n});\n')
        self.assertEqual(design_static_es.static_reasons(dynamic, frozenset(), path), [])
        self.assertEqual(leaf_test_design._es_contract_reasons(
            {"path": path, "content": dynamic}, ["src/calc.mjs"], ["src/calc.mjs:add"])[:1], ["outside_external_contract"])
        # Jest's globals are said once, in the entry both sides read; the designer's own adds what not to import.
        self.assertEqual(leaf_test_design._designer_prompt(30, kind="node", runner="jest").count("test, it, describe and expect"), 1)
        self.assertIn("Import nothing from vitest.", own)

    def test_what_a_jest_design_is_told_of_its_files_is_what_the_gates_do(self):
        from nanolize import design_static_es
        path = FOLDER + "table.test.js"
        def reasons(more):
            return design_static_es.static_reasons(GOOD + more, frozenset(), path)
        # Both sides are told that Jest's fake timers and the calls that advance them are allowed.
        told = leaf_test_design.prompts.text("shared.test_grounds.jest")
        self.assertIn("The fake timers are jest.useFakeTimers and jest.setSystemTime, with the calls that advance them "
                      "(jest.advanceTimersByTime, jest.runAllTimers).", told)
        for call in ("jest.useFakeTimers();", "jest.setSystemTime(new Date(0));", "jest.advanceTimersByTime(10);",
                     "jest.runAllTimers();", "beforeEach(() => { jest.useFakeTimers(); });"):
            with self.subTest(call=call):
                self.assertEqual(reasons(call + "\n"), [])
        # And that a snapshot is a comparison only with its value written in the file: every other is refused.
        snapshot = leaf_test_design.prompts.text("shared.test_grounds.node")
        self.assertIn("every other snapshot of the runner's own is refused before a review", snapshot)
        self.assertIn("one string or one template without a substitution", snapshot)
        for call, passes in (("toMatchInlineSnapshot(`ok`)", True), ("toThrowErrorMatchingInlineSnapshot(`\"bang\"`)", True),
                             ("toMatchInlineSnapshot(`${TABLE.ok}`)", False),  # a template that computes what it holds
                             ("toMatchInlineSnapshot()", False), ("toMatchInlineSnapshot(value)", False),
                             ("toMatchSnapshot()", False), ("toThrowErrorMatchingSnapshot()", False)):
            for name in (path, FOLDER + "table.test.ts"):
                with self.subTest(call=call, name=name):
                    text = GOOD.replace("expect(200).toBe(200)", "expect(TABLE)." + call)
                    self.assertEqual(design_static_es.static_reasons(text, frozenset(), name)[:1],
                                     [] if passes else ["forbidden_call"])
        # With a contract, both sides read how a file that loads with require takes a listed export, after
        # how the list reads for the files of either runner; the gate holds a file to exactly that.
        form = leaf_test_design.prompts.text("shared.test_contract.jest")
        for build in (lambda runner: leaf_test_design._designer_prompt(30, True, kind="node", runner=runner),
                      lambda runner: leaf_test_design._reviewer_prompt(graph=True, kind="node", runner=runner),
                      lambda runner: leaf_test_design._exclusion_reviewer_prompt(True, kind="node", runner=runner)):
            self.assertEqual(build("jest").count(form), 1)
            self.assertNotIn(form, build("vitest"))
            self.assertLess(build("jest").index(leaf_test_design.prompts.text("shared.test_contract.node")), build("jest").index(form))
        self.assertNotIn(form, leaf_test_design._reviewer_prompt(kind="node", runner="jest"))  # a word on a contract, with one
        files = ["src/calc.js", "src/one.js", "src/my file.js"]
        def contract(line, listed):
            test = {"path": FOLDER + "adds.test.js", "content": line + 'test("t", () => { expect(1).toBe(1); });\n'}
            return leaf_test_design._es_contract_reasons(test, files, listed)[:1]
        for line, listed, passes in (
                ('const { add } = require("../../../src/calc");\n', ["src/calc.js:add"], True),
                ('const { add: plus } = require("../../../src/calc");\n', ["src/calc.js:add"], True),
                ('const add = require("../../../src/calc").add;\n', ["src/calc.js:add"], True),
                ('const { sub } = require("../../../src/calc");\n', ["src/calc.js:add"], False),      # held to the list
                ('const calc = require("../../../src/calc");\n', ["src/calc.js:add"], False),          # kept whole
                ('const { add, ...rest } = require("../../../src/calc");\n', ["src/calc.js:add"], False),
                ('const calc = jest.requireActual("../../../src/calc");\n', ["src/calc.js:add"], False),
                ('const one = require("../../../src/one");\n', ["src/one.js:="], True),                 # the module itself
                ('const one = require("../../../src/one").default;\n', ["src/one.js:default"], True),
                # A file whose path no line of the list can write is fixed in words alone: the gate has nothing to
                # hold a load of it to, whole or by name, and the sentence says so. (Before: "only for a file the
                # list writes path:=".)
                ('const whole = require("../../../src/my file");\n', ["src/calc.js:add"], True),
                ('const whole = jest.requireActual("../../../src/my file");\n', ["src/calc.js:add"], True)):
            with self.subTest(line=line):
                self.assertEqual(contract(line, listed), [] if passes else ["outside_external_contract"])
        self.assertIn("the harness lets that pass only for a file the list writes path:= (and for one whose path no line "
                      "can write)", form)

    def test_a_commonjs_file_takes_the_projects_exports_by_name_for_a_contract(self):
        from nanolize import design_static_es
        files = ["src/calc.js", "src/dep.js"]
        def uses(text):
            return design_static_es.uses(text + 'test("t", () => { expect(1).toBe(1); });\n', "tests/nanolize_contracts/core/adds.test.js", files)
        # Before, every require was the file's whole namespace, which no contract lists: a CommonJS design had no
        # way to pass the gate of a manifest with an external contract.
        self.assertEqual(uses('const { add, sub: minus, "default": calc } = require("../../../src/calc");\n'),
                         ["src/calc.js:add", "src/calc.js:sub", "src/calc.js:default"])
        self.assertEqual(uses('const twice = require("../../../src/calc").twice;\nlet { helper, } = require("../../../src/dep");\n'),
                         ["src/calc.js:twice", "src/dep.js:helper"])
        # Kept whole, passed on, or taken apart by more than names: the whole module, as before.
        for text in ('const calc = require("../../../src/calc");\n', 'use(require("../../../src/calc"));\n',
                     'const { add, ...rest } = require("../../../src/calc");\n', 'const { add = 1 } = require("../../../src/calc");\n',
                     'const { nested: { deep } } = require("../../../src/calc");\n', 'const [first] = require("../../../src/calc");\n',
                     'module.exports = { add } = require("../../../src/calc");\n'):
            with self.subTest(text=text):
                self.assertEqual(uses(text), ["src/calc.js:*"])
        self.assertEqual(design_static_es.outside(uses('const { add } = require("../../../src/calc");\n'), ["src/calc.js:add"]), [])

    def test_the_runner_is_what_the_command_starts_and_not_what_an_argument_names(self):
        rest = ["{test_file}", "--json", "--outputFile={junit_path}"]
        # Another runner whose argument names a directory called like one: before, the word made the command
        # Jest's (and, on main, vitest's).
        for argv in (["node", "node_modules/mocha/bin/mocha.js", "--require", "test/jest/setup.js", "{test_file}"],
                     ["node", "node_modules/mocha/bin/mocha.js", "--require", "test/vitest/setup.js", "{test_file}"],
                     ["node", "tools/run.js", "node_modules/jest/bin/jest.js", "{test_file}"],
                     ["node", "tools/run.js", "node_modules/vitest/vitest.mjs", "run", "{test_file}"]):
            with self.subTest(argv=argv):
                self.assertEqual(leaf_test_design.designed_for({"argv": argv}), "python")
                self.assertIsNone(leaf_test_design.other_form({"argv": argv}))
        # The file node starts, after its own options and their values.
        for argv, runner in ((["node", "--require", "./setup.js", "node_modules/jest/bin/jest.js", *rest], "jest"),
                             (["node", "--no-warnings", "-r", "./jest/setup.js", "node_modules/jest/bin/jest.js", *rest], "jest"),
                             (["node", "--no-warnings", "--import", "./x.mjs", "node_modules/vitest/vitest.mjs", "run", "{test_file}"], "vitest")):
            with self.subTest(argv=argv):
                self.assertEqual(leaf_test_design.form_of({"argv": argv})["runner"], runner)
        self.assertEqual([leaf_test_design._started(argv) for argv in (["node"], ["node", "--test"], ["node", "-r", "x"], ["node", "a.js", "b.js"])],
                         [None, None, None, 1])

    def test_a_job_takes_the_command_from_a_retained_check_that_starts_jest(self):
        from nanolize import execution
        plan = {"checks": {"retained": [{"name": "jest"}]}, "manifest": {"checks": [self.CHECK]}}
        template = execution._test_template(plan)
        self.assertEqual(template, {"argv": ["/env/bin/node", "node_modules/jest/bin/jest.js", *self.TAIL],
                                    "env": {"PATH": "/env/bin"}, "timeout": 300})
        leaf_test_design._template(template)        # a command test design takes
        # A project with both gets vitest's, the default: its own path is what it was.
        vitest = {"name": "vitest", "argv": ["/env/bin/node", "node_modules/vitest/vitest.mjs", "run"], "capabilities": ["core"]}
        both = {"checks": {"retained": [{"name": "jest"}, {"name": "vitest"}]}, "manifest": {"checks": [self.CHECK, vitest]}}
        self.assertEqual(execution._test_template(both)["argv"][:3], ["/env/bin/node", "node_modules/jest/bin/jest.js", "{test_file}"])
        self.assertEqual(execution._test_template({**both, "manifest": {"checks": [vitest, self.CHECK]}})["argv"][1],
                         "node_modules/vitest/vitest.mjs")
        # Through a launcher: resolved to the Jest a lent directory holds, else said to be unresolved, by its name.
        with tempfile.TemporaryDirectory() as directory:
            installed = Path(directory).resolve() / "node_modules"
            (installed / "jest" / "bin").mkdir(parents=True)
            (installed / "jest" / "bin" / "jest.js").write_text("")
            lent = [{"path": "node_modules", "directory": str(installed)}]
            launched = {"name": "suite", "argv": ["npx", "jest", "--ci"]}
            self.assertEqual(leaf_test_design.designed_template(launched, lent)["argv"], ["node", "node_modules/jest/bin/jest.js", *self.TAIL])
            self.assertIs(leaf_test_design.unresolved(launched, lent), False)
            self.assertEqual(leaf_test_design.unresolved(launched), "jest")
            self.assertEqual(leaf_test_design.unresolved({"name": "suite", "argv": ["npx", "vitest", "run"]}), "vitest")
            said = execution._no_test_template({"selection": {"kept": ["core"]}, "checks": {"retained": [{"name": "suite"}]},
                                                "capabilities": [{"id": "core", "files": ["src/core.ts"]}],
                                                "manifest": {"checks": [launched]}})
            self.assertRegex(said, "^The retained check suite starts jest through a launcher")
            # And where the command names Jest's file, it is looked for as vitest's is.
            tree = Path(directory) / "tree"       # a tree that holds no install of its own
            self.assertIsNone(leaf_test_design.runner_absent(JEST, tree, lent))
            self.assertEqual(leaf_test_design.runner_absent(JEST, tree)["runner"], "jest")
        # A script of the project's own that starts Jest: what it starts is not known, so it is not judged.
        wrapped = {"argv": ["node", "tools/run-tests.js", "{test_file}", "--json", "--outputFile={junit_path}"]}
        self.assertEqual(leaf_test_design.designed_for(wrapped), "node")
        self.assertIsNone(leaf_test_design.runner_absent(wrapped, "/nowhere"))


class JestDesignTests(unittest.TestCase):
    """design_tests with a command that starts Jest: Jest files from the first step to the last."""

    def setUp(self):
        import subprocess
        import sys as system
        from nanolize import dependencies, design_static, design_static_es
        from nanolize.knowledge_operations import build_agent_knowledge
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state, self.log = base / "repo", base / "state", base / "runner.log"
        self.installed = base / "installed" / "project" / "node_modules"
        (self.installed / "jest").mkdir(parents=True)
        (base / "installed" / dependencies.RECEIPT).write_text(json.dumps(
            {"operation": "test_environment", "status": "ready", "project_dir": str(self.installed.parent),
             "dependencies": [{"path": "node_modules", "directory": str(self.installed)}]}))
        (self.root / "src").mkdir(parents=True)
        (self.root / "package.json").write_text(json.dumps({"name": "fixture"}))
        (self.root / "src/core.ts").write_text("export const run = (value: number): number => value * 2;\n")
        (self.root / "src/extra.ts").write_text("export const TABLE = { ok: 200, missing: 404 };\n")
        (base / "bin").mkdir()
        self.node = base / "bin" / "node"
        self.node.write_text(NODE)
        self.node.chmod(0o755)
        (base / "runner.py").write_text(vitest.RUNNER % {"files": FILES, "script": design_static.SCRIPT,
                                                         "checker": design_static_es.SCRIPT,
                                                         "names": leaf_test_design.EXTERNAL_NAMES_FILE})
        python = [system.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Design Jest files",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["src/core.ts"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/extra.ts"], "depends_on": ["core"]},
            ],
            "checks": [{"name": "core-source", "capabilities": ["core"], "compare": "output",
                        "argv": [*python, "print(open('src/core.ts').read())"]},
                       {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "open('src/extra.ts')"]}],
        }
        self.commit = lambda message: [subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True) for argv in (
            ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", message])]
        subprocess.run(["git", "init", "-q", "--initial-branch=main"], cwd=self.root, check=True, capture_output=True)
        self.commit("original")
        self.raw = manifest
        self.manifest = build_agent_knowledge(self.root, manifest)["manifest"]
        self.template = {"argv": [str(self.node), "jest.js", *JestFormTests.TAIL]}

    def design(self, mode, template=None, reviewer=None, manifest=None, rounds=1, excluded=(), **more):
        import sys as system
        import time
        from nanolize import effort_runner
        from nanolize.capabilities import plan_capabilities
        from nanolize.leaf_test_validity import validate_policy
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            system.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})
        self.plan = plan_capabilities(tree, manifest or self.manifest, excluded=list(excluded))
        return leaf_test_design.design_tests(
            tree, base, self.plan, ["extra"], validate_policy(vitest.POLICY),
            leaf_test_design._template(template or self.template), directory, identity, runner,
            reviewer and effort_runner.normalize_runner_config(reviewer), rounds, time.time() + 3000, **more)

    def told(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_a_jest_file_is_designed_tried_and_accepted(self):
        accepted, rejected, failures, _ = self.design("good")
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual([(test["path"], test["names"], test["capability"]) for test in accepted],
                         [(FOLDER + "table.test.js", ["table > holds ok"], "extra")])
        check = accepted[0]["check"]
        self.assertEqual(check["argv"], [str(self.node), "jest.js", FOLDER + "table.test.js", "--ci", "--roots",
                                         "tests/nanolize_contracts", "--testMatch", "**/tests/nanolize_contracts/**/*.test.js",
                                         "--json", "--outputFile={junit_path}"])
        self.assertEqual((check["test_nodes"], check["inputs"], check["capabilities"]),
                         ([FOLDER + "table.test.js"], [FOLDER + "table.test.js"], ["extra"]))
        # The designer was told to write Jest files, with the command that runs one, and nothing of vitest's.
        told = self.told()[0]
        self.assertTrue(any(line.startswith("The test files of this design are Jest files: plain JavaScript")
                            for line in told["prompt"]))
        self.assertTrue(any(line.startswith("What is said above of pytest files holds for the Jest files of this design "
                                            "with these differences. A file is named <name>.test.js") for line in told["prompt"]))
        self.assertFalse(any("vitest files" in line or "takes test, describe and expect from vitest" in line
                             or "a vitest file" in line or ".test.ts;" in line for line in told["prompt"]))
        # What the harness refuses before a run and what holds while a file is loaded is the one text both
        # runners' designers read, in words that name neither runner's files.
        self.assertTrue(any(line.startswith("A knocked-out function throws when a test calls it. What such a file runs "
                                            "outside the callbacks of its tests is its top, a describe callback, a table")
                            for line in told["prompt"]))
        # What the gate refuses of snapshots is said to the designer, of Jest files and of vitest files alike
        # (a designer that learns a rule from a refusal has spent a round), and to no designer of pytest files.
        snapshots = "a snapshot that a run writes to a file (toMatchSnapshot, toMatchFileSnapshot, toThrowErrorMatchingSnapshot)"
        self.assertEqual(sum(snapshots in line for line in told["prompt"]), 1)
        self.assertIn(snapshots, leaf_test_design._designer_prompt(30, kind="node"))
        self.assertIn("toMatchInlineSnapshot or toThrowErrorMatchingInlineSnapshot, called plainly by its name with its value "
                      "written as the last argument of the call, one string or one template without a substitution: in any "
                      "other form it is refused as well",
                      leaf_test_design._designer_prompt(30, kind="node"))
        self.assertNotIn("Snapshot", leaf_test_design._designer_prompt(30))
        self.assertEqual(told["payload"]["test_environment"]["argv"], self.template["argv"])
        self.assertEqual(told["payload"]["directory"], FOLDER)
        # The program for the rules before a run is in the workspace, and takes a Jest file for what it is (told
        # a vitest file's name, it refused every file of this design as invalid_path).
        self.assertEqual(told["checked"][:-1], [FOLDER + "table.test.js: passes the rules before a run"])

    def test_the_first_run_settles_which_word_names_the_pattern_for_every_file(self):
        # The project's configuration names its tests with testRegex: Jest refuses the form's testMatch, so the
        # run before any designer is asked is made once more with the pattern in the other word, and that
        # command is the step's: the designer is told it and the accepted file's check holds it.
        (self.root / "jest.regex").write_text("testRegex\n")
        self.commit("the project's configuration")
        accepted, rejected, failures, _ = self.design("good")
        self.assertEqual((rejected, failures), ([], []))
        argv = accepted[0]["check"]["argv"]
        self.assertEqual(argv[2:8], [FOLDER + "table.test.js", "--ci", "--roots", "tests/nanolize_contracts", "--testRegex",
                                     r"tests/nanolize_contracts/.*\.test\.js$"])
        self.assertNotIn("--testMatch", argv)
        self.assertEqual(self.told()[0]["payload"]["test_environment"]["argv"][6], "--testRegex")
        self.assertEqual(len(self.told()), 1)       # one session: the choice was made before it, not file by file

    def test_no_designer_is_asked_where_jest_would_not_run_a_designed_file(self):
        import subprocess
        # A command of the owner's that does not tell Jest the directory of designed tests: Jest finds no test.
        bare = {"argv": [str(self.node), "jest.js", "{test_file}", "--json", "--outputFile={junit_path}"]}
        accepted, rejected, failures, _ = self.design("good", bare)
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "extra", leaf_test_design.NOT_COLLECTED)])
        self.assertRegex(failures[0]["detail"], "^No test is designed: a file with one passing test at "
                         "tests/nanolize_contracts/nanolize_probe/collected.test.js.*the run reported no test of it.*"
                         "--roots tests/nanolize_contracts with --testMatch or --testRegex")
        self.assertFalse(self.log.exists())
        self.assertFalse((self.tree / "tests").exists())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.tree, capture_output=True, text=True).stdout, "")

    def test_a_project_whose_setup_needs_its_own_roots_is_told_so_and_is_designed_for_with_them(self):
        # What the trial on react showed: its setup file finds react's packages by name, from the roots of its
        # configuration. The form's command makes the directory of designed tests the only root, so the file
        # is found (with testRegex, the word react's configuration uses) and does not load.
        for name in ("jest.regex", "jest.setup"):
            (self.root / name).write_text("the project's configuration\n")
        self.commit("the project's configuration")
        accepted, rejected, failures, _ = self.design("good")
        self.assertEqual((accepted, rejected, [item["status"] for item in failures]), ([], [], [leaf_test_design.NOT_COLLECTED]))
        # The reason is the second run's, which got further than the first (Jest refused that one's word).
        self.assertRegex(failures[0]["detail"], "the runner found the file and its test did not pass \\(exit status 1\\): what the "
                         "project's configuration loads before a test did not load with the command's roots.*"
                         "beside it a --roots for each root of the project's own configuration")
        self.assertFalse(self.log.exists())
        # The owner's command with the project's own roots beside the directory: designed for, and the word
        # is settled as before.
        owned = {"argv": [str(self.node), "jest.js", "{test_file}", "--roots", "src", *JestFormTests.TAIL[2:]]}
        accepted, rejected, failures, _ = self.design("good", owned)
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual(accepted[0]["check"]["argv"][3:9], ["--roots", "src", "--roots", "tests/nanolize_contracts", "--testRegex",
                                                             r"tests/nanolize_contracts/.*\.test\.js$"])

    def test_a_command_that_names_the_file_where_jest_may_read_it_as_a_value_is_refused_before_anything_runs(self):
        # Many of Jest's options take every word behind them, and one written --name=value does too: a file
        # there is a value, and each run runs every designed file (with the real Jest: both of two). The rule
        # is where the file may stand, not which options those are. Before, the form itself named the file
        # behind --testMatch, and then the refusal knew three options by name and none written with =.
        glob, report = "**/tests/nanolize_contracts/**/*.test.js", ["--json", "--outputFile={junit_path}"]
        start = [str(self.node), "jest.js"]
        for argv, behind in (
                ([*start, "--roots", "tests/nanolize_contracts", "--testMatch", glob, "{test_file}", *report], "--testMatch"),
                ([*start, "--testMatch", glob, "--roots", "tests/nanolize_contracts", "{test_file}", *report], "--roots"),
                ([*start, "--roots=tests/nanolize_contracts", "--testMatch=" + glob, "{test_file}", *report], "--testMatch=" + glob),
                ([*start, "--roots", "tests/nanolize_contracts", "--testMatch", glob, "--modulePaths", "src", "{test_file}", *report], "--modulePaths"),
                ([*start, "--roots", "tests/nanolize_contracts", "--testMatch", glob, "--coverageReporters", "text", "{test_file}", *report],
                 "--coverageReporters"),
                ([*start, "--ci", "{test_file}", "--roots", "tests/nanolize_contracts", "--testMatch", glob, *report], "--ci")):
            with self.subTest(behind=behind):
                accepted, rejected, failures, _ = self.design("good", {"argv": argv})
                self.assertEqual((accepted, rejected, [item["status"] for item in failures]), ([], [], [leaf_test_design.NOT_COLLECTED]))
                self.assertIn("names the file behind " + behind + ", where Jest may read it as one more value of that option",
                              failures[0]["detail"])
                self.assertIn("{test_file} stands before every option (right behind Jest's own file), or directly behind "
                              "--runTestsByPath, or behind a bare --", failures[0]["detail"])
                self.assertFalse(self.log.exists())
        # The three places that are the file's own.
        for argv in (["node", "jest.js", "{test_file}", "--testRegex", "x"], ["node", "jest.js", "--testRegex", "x", "--", "{test_file}"],
                     ["node", "jest.js", "--runInBand", "--runTestsByPath", "{test_file}", "--roots", "a", "b"],
                     ["node", "--require", "./setup.js", "jest.js", "{test_file}", "--ci"],          # node's own options stand before
                     ["npx", "--no-install", "jest", "{test_file}", "--ci"],                           # and a launcher's
                     ["node", "./scripts/jest/jest-cli.js", "{test_file}", "--roots", "packages", "--", "--ci"]):
            with self.subTest(argv=argv):
                self.assertIsNone(leaf_test_design._file_misplaced(argv))
        self.assertEqual(leaf_test_design._file_misplaced(["npx", "jest", "--ci", "{test_file}"]), "--ci")
        self.assertEqual(leaf_test_design._file_misplaced(["node", "jest.js", "--runTestsByPath", "a.test.js", "--json", "{test_file}"]), "--json")

    def test_the_command_the_host_of_the_real_run_wrote_is_taken_and_runs_one_file(self):
        # react's host: the file directly behind --runTestsByPath, the project's roots and the directory as
        # one list, a pattern of its own. The answer holds a failing file beside the good one.
        owned = {"argv": [str(self.node), "jest.js", "--runInBand", "--runTestsByPath", "{test_file}", "--roots", "src",
                          "tests/nanolize_contracts", "--testRegex", r"\.test\.js$", "--json", "--outputFile={junit_path}"]}
        accepted, rejected, _, _ = self.design("mixed", owned)
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "table.test.js"])
        self.assertEqual(accepted[0]["check"]["argv"][2:5], ["--runInBand", "--runTestsByPath", FOLDER + "table.test.js"])
        self.assertEqual({item["path"][len(FOLDER):]: item["reasons"][0] for item in rejected}["fails.test.js"], "not_passing_on_original")

    def test_the_files_of_one_answer_are_each_refused_for_their_own_reason(self):
        # Each file is run alone: the one that fails does not fail its neighbour, as it did while every run
        # ran every designed file (the stand-in reads a command's lists as Jest does).
        accepted, rejected, _, _ = self.design("mixed")
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "table.test.js"])
        refused = {item["path"][len(FOLDER):]: item["reasons"][:2] for item in rejected}
        self.assertEqual(refused["mocked.test.js"], ["forbidden_call", "calls: jest.mock"])
        self.assertEqual(refused["spied.test.js"], ["forbidden_call", "calls: jest.spyOn"])
        self.assertEqual(refused["typed.test.ts"][0], "invalid_or_taken_path")   # a vitest file's name
        self.assertEqual(refused["test_table.py"][0], "invalid_or_taken_path")
        self.assertEqual(refused["fails.test.js"][0], "not_passing_on_original")
        # The program in the designer's workspace said of each file what the harness then refused it for
        # before a run, and nothing of the one that only a run refuses.
        named = "    invalid_path: a designed file is named <name>.test.js, with lowercase letters, digits and underscores before .test.js"
        self.assertEqual(self.told()[0]["checked"][:-1], [
            FOLDER + "fails.test.js: passes the rules before a run",
            FOLDER + "mocked.test.js: REFUSED before it would run", "    forbidden_call: calls: jest.mock",
            FOLDER + "spied.test.js: REFUSED before it would run", "    forbidden_call: calls: jest.spyOn",
            FOLDER + "table.test.js: passes the rules before a run",
            FOLDER + "test_table.py: REFUSED before it would run", named,
            FOLDER + "typed.test.ts: REFUSED before it would run", named])


class JestTrialTests(unittest.TestCase):
    """What the rule alignment gave a design of vitest files in its trial, for a design of Jest files: a CommonJS
    file takes the project with require, Jest's own report names its cases, and its fake timers are Jest's."""

    PATH = FOLDER + "calc.test.js"
    SOURCE = ["src/calc.js", "src/extra.js"]
    LOADED = ('const { add, sub: minus } = require("../../../src/calc.js");\n'
              'const calc = require("../../../src/calc.js");\n'
              'const scale = require("../../../src/extra.js").scale;\n'
              'const helper = require("./helper");\n'
              'const path = require("path");\n'
              'const top = add(1, 2);\n'
              'helper.prepare();\n'
              'path.join("a", "b");\n'
              'describe("calc", () => {\n'
              '  const made = calc.make(scale(2));\n'
              '  beforeEach(() => { calc.reset(); });\n'
              '  test("adds", () => { expect(minus(3, add(1, 1))).toBe(1); });\n'
              '});\n')
    CASES = ('const { parse } = require("../../../src/calc.js");\n'
             'const { check } = require("./helper");\n'
             'const helper = require("./helper");\n'
             'describe("parse", () => {\n'
             '  test("some error", () => { expect(() => parse(1)).toThrow(); });\n'
             '  test("typed", () => { expect(() => parse(1)).toThrow(TypeError); });\n'
             '  test("rejects words", async () => { await expect(parse(2)).rejects.toThrow("not a number"); });\n'
             '  test("words of a snapshot", () => { expect(() => parse(1)).toThrowErrorMatchingInlineSnapshot(`"not a number"`); });\n'
             '  test("value", () => { expect(parse("1")).toBe(1); });\n'
             '  test("helper", () => { check(parse("1")); expect(() => parse(1)).toThrow(TypeError); });\n'
             '  test("helper whole", () => { helper.check(parse("1")); expect(() => parse(1)).toThrow(TypeError); });\n'
             '  test("loaded there", () => { const late = require("../../../src/extra.js"); expect(() => late.scale()).toThrow(); });\n'
             '  test("helper loaded there", () => { require("./helper").check(parse("1")); expect(() => parse(1)).toThrow(); });\n'
             '  it.failing("fails", () => { expect(() => parse(1)).toThrow(TypeError); });\n'
             '  fit("only", () => { expect(() => parse(1)).toThrow(RangeError); });\n'
             '  test.each([[1]])("row %s", (value) => { expect(() => parse(value)).toThrow(); });\n'
             '});\n'
             'xdescribe("off", () => { test("never", () => { expect(() => parse(1)).toThrow(); }); });\n'
             'fdescribe("focused", () => { test("inner", () => { expect(() => parse(1)).toThrow(/number/); }); });\n')

    trial = vitest.TrialNoteTests.trial

    def test_a_commonjs_file_names_the_calls_it_makes_of_the_project_while_it_is_loaded(self):
        # Before: only the names of an import statement were followed, so a Jest file that takes the project with
        # require was read as one that calls nothing of it while it loads.
        loaded = leaf_test_design._es_calls_while_loaded(self.LOADED, self.PATH, self.SOURCE)
        # Not: the helper beside the file and a package (none is the project's source), a call in a hook or a test.
        self.assertEqual(loaded, ["add", "calc.make", "scale"])
        bound = lambda text: [leaf_test_design._require_bound(leaf_test_design.es_modules._Module(text, self.PATH).tokens, item)
                              for item in leaf_test_design.es_modules.read(text, self.PATH)["imports"]]
        self.assertEqual(bound(self.LOADED), [["add", "minus"], ["calc"], ["scale"], ["helper"], ["path"]])
        # What a require binds is not followed where the text does not say it: an argument, a member's value,
        # a pattern that is more than names.
        self.assertEqual(bound('wrap(require("./a"));\nmodule.exports = require("./a");\n'
                               'const { a = 1 } = require("./a");\nconst { ...rest } = require("./a");\n'
                               'const { "quoted": named } = require("./a");\n'), [[], [], [], [], ["named"]])

    def test_a_leaf_whose_jest_files_all_call_it_while_they_load_is_asked_again(self):
        # With the leaf's functions knocked out such a file does not load, and Jest's report then holds one case
        # for the file and none of its tests: every file of the leaf lost its cases, which reads as a leaf that
        # breaks importing. Before, a Jest file's calls were not read, so the leaf was told of compiled output
        # and no round asked it again. (A knockout marks the test files of its plan, but Jest runs a CommonJS
        # test file as the program's entry, which the mark does not open: test_a_commonjs_test_file_... below.)
        from nanolize import ecosystems
        broken, survived = vitest.BROKEN, {"outcome": "survived"}
        tests = [{"path": self.PATH, "capability": "extra", "check": {"name": "contract-extra-1"}, "content": self.LOADED}]
        calls = leaf_test_design._es_calls_while_loaded(self.LOADED, self.PATH, self.SOURCE)
        read = lambda places: leaf_test_design._es_calls_while_loaded(self.LOADED, self.PATH, self.SOURCE, None, places)
        self.assertEqual([read(("top",)), read(("describe",)), read(("once",))], [["add"], ["calc.make", "scale"], []])
        # Under Jest every one of them costs the file its cases: the top, the callback of a describe, a table.
        self.assertEqual(read(leaf_test_design.COSTS_CASES["jest"]), calls)
        tests[0].update(loaded=calls, late=calls)
        refused, = self.trial(tests, broken, kind=ecosystems.NODE, runner="jest")[1]
        self.assertEqual(refused["reasons"], [
            "import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "add, calc.make, scale",
            *leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"]])
        # A file that kept its cases under the knockout is told the same calls for what they are then (ES_LOADED_NOTE).
        refused, = self.trial(tests, survived, kind=ecosystems.NODE, runner="jest")[1]
        self.assertEqual(refused["reasons"], ["no_behavioral_knockout_failure",
                                              leaf_test_design.ES_LOADED_NOTE % "add, calc.make, scale"])
        # The forms a Jest designer is taught that bind no name: the module that is one function, called where
        # it is required, and a member called there, also in the table of test.each. Before, none was seen.
        for text, calls in (
                ('const made = require("../../../src/extra.js")();\ntest("t", () => { expect(made.x).toBe(1); });\n',
                 ['require("../../../src/extra.js")()']),
                ('const table = require("../../../src/calc.js").build();\ntest("t", () => { expect(table.length).toBe(1); });\n',
                 ['require("../../../src/calc.js").build()']),
                ('test.each(require("../../../src/calc.js").rows())("r %s", (r) => { expect(r).toBe(1); });\n',
                 ['require("../../../src/calc.js").rows()']),
                ('const deep = require("../../../src/calc.js").a.b(1);\ntest("t", () => { expect(deep).toBe(1); });\n',
                 ['require("../../../src/calc.js").a.b()']),
                ('const spaced = require("../../../src/extra.js") ();\ntest("t", () => { expect(spaced.x).toBe(1); });\n',
                 ['require("../../../src/extra.js")()'])):
            with self.subTest(text=text):
                self.assertEqual(leaf_test_design._es_calls_while_loaded(text, self.PATH, self.SOURCE), calls)
                tried = [{**tests[0], "content": text, "loaded": calls, "late": calls}]
                refused, = self.trial(tried, broken, kind=ecosystems.NODE, runner="jest")[1]
                self.assertEqual(refused["reasons"][:2], ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % calls[0]])
        # Forms the reader lists no call for stay unread, and the reader's description names them.
        for text in ('const made = new (require("../../../src/extra.js"))();\n', 'const made = (require("../../../src/extra.js"))();\n',
                     'const made = new (require("../../../src/calc.js").Table)();\n', 'const made = require("../../../src/calc.js").build?.();\n'):
            self.assertEqual(leaf_test_design._es_calls_while_loaded(text + 'test("t", () => { expect(made).toBe(1); });\n',
                                                                     self.PATH, self.SOURCE), [])
        for form in ("new (require(p))()", "(require(p))()", "require(p).build?.()", "(require(p) as any).build()"):
            self.assertIn(form, leaf_test_design._es_calls_while_loaded.__doc__)
        # Not such a call: one inside a test, one of a file that is not the project's, a member that is only read.
        for text in ('test("t", () => { const made = require("../../../src/extra.js")(); expect(made.x).toBe(1); });\n',
                     'const made = require("./helper")();\nconst joined = require("path").join("a");\n'
                     'const value = require("../../../src/calc.js").VALUE;\ntest("t", () => { expect(value).toBe(1); });\n'):
            self.assertEqual(leaf_test_design._es_calls_while_loaded(text, self.PATH, self.SOURCE), [])
        # A file whose text shows no such call: the leaf is one whose import breaks, as for a vitest file.
        quiet = [{key: value for key, value in tests[0].items() if key not in ("loaded", "late")}]
        refused, = self.trial(quiet, broken, kind=ecosystems.NODE, runner="jest")[1]
        self.assertEqual(refused["reasons"][0], "knockout_breaks_import")

    def test_the_cases_of_a_jest_file_are_those_its_report_names(self):
        # Jest's own report, as Jest writes it for this file: a test beside one marked only is pending, and so
        # is one in a suite that is skipped; a test marked failing passes because its body failed; a row of
        # test.each has the name the run gave it.
        import os
        from nanolize import case_reports, design_static_es
        ran = [(["parse"], "only", "passed"), (["focused"], "inner", "passed")]
        pending = [(["parse"], title, "pending") for title in (
            "some error", "typed", "rejects words", "words of a snapshot", "value", "helper", "helper whole", "loaded there",
            "helper loaded there", "fails", "row 1")] + [(["off"], "never", "pending")]
        with tempfile.TemporaryDirectory() as directory:
            root = os.path.realpath(directory)
            report = Path(root) / "report.json"
            report.write_text(json.dumps({"numTotalTests": len(ran) + len(pending), "testResults": [{
                "name": os.path.join(root, self.PATH), "status": "passed", "message": "",
                "assertionResults": [{"ancestorTitles": groups, "title": title, "status": status, "failureMessages": []}
                                     for groups, title, status in ran + pending]}]}))
            read = case_reports.read_file(report, root=root)
        cases = {name.partition("::")[2]: status for name, status in read["case_status"].items()}
        self.assertEqual({name.partition("::")[0] for name in read["case_status"]}, {self.PATH})
        named = design_static_es.test_names(self.CASES, self.PATH)
        # Every case that ran is one the file's text names, by the same name: what a trial lays to the text
        # (_es_cases, the cases a knockout made fail) and what a second review reads as unchanged.
        self.assertEqual([name for name, status in cases.items() if status == "passed"], ["parse > only", "focused > inner"])
        self.assertLessEqual({"parse > only", "focused > inner"}, set(named))
        # The text names more than ran: the tests beside one marked only (pending in the report), and a row by
        # its template. A test of a skipped suite is no case of the text.
        self.assertEqual(sorted(set(named) - set(cases)), ["parse > row %s"])
        self.assertEqual(sorted(set(cases) - set(named)), ["off > never", "parse > row 1"])
        self.assertEqual(cases["off > never"], "skipped")

    def test_what_a_case_of_a_jest_file_expects_is_read_in_a_commonjs_file(self):
        # A helper taken with require from a file beside the test may assert by itself, as an imported one may;
        # before, only an import statement made a name a helper's. A module of the project that a callback loads
        # by itself is no helper; a file beside the test that it loads there is one. A test marked failing
        # reports the opposite of what its body expects. The words of an error written into the file are no
        # error the knockout throws.
        from nanolize import ecosystems
        self.assertEqual(leaf_test_design._es_cases(self.CASES, self.PATH), {
            "parse > some error": "some_error", "parse > typed": "error", "parse > rejects words": "error",
            "parse > words of a snapshot": "error", "parse > value": "value", "parse > loaded there": "some_error",
            "parse > only": "error", "focused > inner": "error"})
        # The same case under both runners: what the callback loads is read alike, a require or an import().
        loads = ('test("project", %(how)s () => { const m = %(load)s("../../../src/calc.js"); expect(() => m.add()).toThrow(); });\n'
                 'test("beside", %(how)s () => { const h = %(load)s("./helper"); h.check(1); expect(() => h.run()).toThrow(); });\n'
                 'test("unknown", %(how)s () => { const m = %(load)s(name); expect(() => m.add()).toThrow(); });\n')
        for path, form in ((self.PATH, {"how": "", "load": "require"}), (FOLDER + "calc.test.ts", {"how": "async", "load": "await import"})):
            with self.subTest(path=path):
                self.assertEqual(leaf_test_design._es_cases(loads % form, path), {"project": "some_error"})
        test = {"path": self.PATH, "capability": "extra", "check": {"name": "contract-extra-1"}, "content": self.CASES}
        self.assertEqual(leaf_test_design._some_error_note(test),
                         (leaf_test_design.ES_SOME_ERROR_NOTE % "parse > some error, parse > loaded there",))

        def killed(*cases):
            return {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [self.PATH + "::" + case for case in cases]}
        # By the names Jest's report gives the cases the knockout made fail (case_reports.read_file: file::suite > test).
        for cases, only_errors in ((("parse > typed", "parse > words of a snapshot", "focused > inner"), True),
                                   (("parse > typed", "parse > value"), False),
                                   (("parse > helper",), False), (("parse > fails",), False), (("parse > row 1",), False),
                                   (("test file",), False)):   # Jest's case for a file that did not load
            with self.subTest(cases=cases):
                tried = dict(test)
                passed, _, _ = self.trial([tried], killed(*cases), kind=ecosystems.NODE, runner="jest")
                self.assertEqual((len(passed), tried.get(leaf_test_design.ERRORS_ONLY, False)), (1, only_errors))

    def test_no_note_after_a_trial_or_a_knockout_tells_a_jest_designer_of_vitest(self):
        from nanolize import ecosystems
        design = leaf_test_design
        test = {"path": self.PATH, "capability": "extra", "check": {"name": "contract-extra-1"}}
        # A file that did not repeat: the fake timers a Jest file has are Jest's. Before, vitest's were named.
        self.assertEqual(design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, "jest", True), (design.JEST_VARIED_NOTE,))
        self.assertEqual(design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, "vitest", True), (design.ES_VARIED_NOTE,))
        self.assertEqual(design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, differed=True), (design.ES_VARIED_NOTE,))
        self.assertEqual(design.JEST_VARIED_NOTE, design.ES_VARIED_NOTE.replace("vitest's fake timers", "Jest's fake timers"))
        self.assertIn("(Jest's fake timers set the clock)", design.JEST_VARIED_NOTE)
        unstable = {"baseline_passed": True, "stability": "unstable", "light": True}
        refused, = self.trial([dict(test)], {"outcome": "killed", "kill_kind": "behavior"}, unstable,
                              kind=ecosystems.NODE, runner="jest")[1]
        self.assertEqual(refused["reasons"], ["not_repeated_identically", design.JEST_VARIED_NOTE])
        refused, = self.trial([dict(test)], {"outcome": "killed", "kill_kind": "behavior"}, unstable, kind=ecosystems.NODE)[1]
        self.assertEqual(refused["reasons"], ["not_repeated_identically", design.ES_VARIED_NOTE])
        # A file that ran once (it failed on the original, or is not light) has the same code and was never run
        # again. Before, the designer of a vitest or a Jest file was told of a repeated run all the same, of the
        # clock and of fake timers: the commonest refusal of a trial, with a cause that was not there. A pytest
        # file never was.
        failed = {"baseline_passed": False, "stability": "not_assessed", "light": True}
        heavy = {"baseline_passed": True, "stability": "not_assessed", "light": False}
        for item in (failed, heavy):
            for kind in ({"kind": ecosystems.NODE, "runner": "jest"}, {"kind": ecosystems.NODE, "runner": "vitest"},
                         {"kind": ecosystems.NODE}, {}):
                with self.subTest(item=item, kind=kind):
                    refused, = self.trial([dict(test)], {"outcome": "not_assessed", "reason": "check_not_light"}, item, **kind)[1]
                    self.assertIn("not_repeated_identically", refused["reasons"])
                    for sentence in refused["reasons"]:
                        for words in ("repeated run of this file", "fake timers", "the clock", "PYTHONHASHSEED"):
                            self.assertNotIn(words, sentence)
        self.assertEqual(design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, "jest"), ())
        self.assertEqual(design._unstable_note("not_repeated_identically", test, {}, ecosystems.NODE, "vitest"), ())
        # Every other sentence a Jest designer is given after a trial or a knockout is the one a vitest designer
        # is given: none names vitest, a .test.ts file or an import statement.
        notes = [design.JEST_VARIED_NOTE, design.ES_LEFT_NOTE, design.ES_LOADED_NOTE, design.ES_SOME_ERROR_NOTE,
                 design.ES_ERROR_CASES[1], design.UNREPLACED_NOTE, design.KEPT_NOTE, design.SHARED_NOTE, design.NOT_RUN_NOTE,
                 *(note for notes in design.ES_KNOCKOUT_NOTES.values() for note in notes), design.NO_EXPORT_DETAIL,
                 design._edition_told({"left_out_capabilities": {}, "kept_files": []})]
        for note in notes:
            for words in ("vitest", "Vitest", ".test.ts", "import {", "import statement", "pytest", "tmp_path"):
                self.assertNotIn(words, note)

    def test_a_reader_of_a_test_file_knows_the_matchers_jest_and_vitest_share(self):
        # The same forms in a CommonJS file as in a file of import statements: toThrow, rejects.toThrow, the
        # function handed to expect.
        text = self.CASES.replace('const { parse } = require("../../../src/calc.js");',
                                  'import { parse } from "../../../src/calc.js";')
        self.assertEqual(leaf_test_design._es_cases(text, self.PATH), leaf_test_design._es_cases(self.CASES, self.PATH))


class JestLeafTests(unittest.TestCase):
    """design_tests with a command that starts Jest: who is asked, what a designer and a review are told."""

    setUp, design, told = JestDesignTests.setUp, JestDesignTests.design, JestDesignTests.told
    reviewed, calling = vitest.VitestDesignTests.reviewed, vitest.VitestDesignTests.calling

    def contract(self, extra, core=()):
        """The fixture as a CommonJS project with an external contract: what it states of extra and of core."""
        import sys as system
        from nanolize.knowledge_operations import build_agent_knowledge
        python = [system.executable, "-B", "-c"]
        return build_agent_knowledge(self.root, {
            "schema_version": 1, "name": "Fixture", "goal": "Design Jest files",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True, "surface": "internal"},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["src/core.js"],
                 **({"interface": list(core)} if core else {"surface": "internal"})},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/extra.js"], "depends_on": ["core"],
                 "interface": list(extra)}],
            "checks": [{"name": "core-source", "capabilities": ["core"], "compare": "output",
                        "argv": [*python, "print(open('src/core.js').read())"]},
                       {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "open('src/extra.js')"]}]})["manifest"]

    def asked(self, manifest):
        if self.log.exists():
            self.log.unlink()
        failures = self.design("good", manifest=manifest)[2]
        return ([(item["status"], item["detail"]) for item in failures if item["capability"] == "extra"],
                [entry["payload"]["leaf"]["id"] for entry in self.told()] if self.log.exists() else [])

    def test_a_commonjs_leaf_nobody_can_test_gets_no_designer_and_one_a_require_reaches_keeps_its_own(self):
        # The owner's decision for a leaf of a design of vitest files (no designer where the contract fixes no
        # export for it, states it in words no import takes up, and its files can be knocked out) reads no runner:
        # it holds for a design of Jest files, whose files take the project with require.
        from nanolize import graph_contract
        command = "Program src/extra.js: the command fixture of the package"
        for name in ("src/core.ts", "src/extra.ts"):   # a require without a suffix would name the TypeScript file
            (self.root / name).unlink()
        (self.root / "src/extra.js").write_text("function scale(value) { return value * 2; }\nmodule.exports = scale;\n")
        (self.root / "src/core.js").write_text("exports.run = (value) => value + 1;\n")
        self.commit("a CommonJS project")
        run = graph_contract.es_entry("src/core.js", "run", "function")
        # No listed export of the leaf, and no file of a listed export loads its file: nobody is asked, and the
        # record says why in words that are true of a Jest file too.
        self.assertEqual(self.asked(self.contract([command], [run])), ([(leaf_test_design.NO_EXPORT, leaf_test_design.NO_EXPORT_DETAIL)], []))
        self.assertIn("a designed file has no way to call them", leaf_test_design.NO_EXPORT_DETAIL)
        self.assertNotIn("vitest", leaf_test_design.NO_EXPORT_DETAIL)
        # A module that is one value is a listed export (``=``): a file takes it with a whole require, and the
        # leaf keeps its designer whatever else the contract states of it.
        whole = graph_contract.es_entry("src/extra.js", "=", "function")
        self.assertEqual(graph_contract.es_names(self.contract([command, whole], [run]), {"extra"}), ["src/extra.js:="])
        self.assertEqual(self.asked(self.contract([command, whole], [run])), ([], ["extra"]))
        # A leaf that a listed export of another leaf reaches through a require keeps its designer: a file that
        # takes that export calls the leaf's function.
        (self.root / "src/core.js").write_text('const scale = require("./extra");\nexports.run = (value) => scale(value) + 1;\n')
        self.commit("core calls extra")
        self.assertEqual(self.asked(self.contract([command], [run])), ([], ["extra"]))
        self.assertEqual(leaf_test_design._loaded_by_exports(self.tree, self.plan, ["src/core.js:run"]), {"src/core.js", "src/extra.js"})

    def test_a_jest_designer_is_told_what_the_job_leaves_out_and_keeps_as_any_designer_is(self):
        # The two fields and the two paragraphs name no runner: a designer of Jest files gets them with the
        # same words, and the review of its files the capabilities that are left out.
        from unittest.mock import patch
        left = {"labels": ["Side"], "ids": ["side"], "more": 0}
        with patch.object(leaf_test_design, "_left_out", return_value=left), \
                patch.object(leaf_test_design, "kept_sources", return_value={"extra": ["src/extra.ts"]}), \
                patch.object(leaf_test_design, "_nothing_to_knock_out", return_value=frozenset()):
            _, seen = self.reviewed("good")
        told = self.told()[0]
        self.assertEqual((told["payload"]["left_out_capabilities"], told["payload"]["kept_files"]), (left, ["src/extra.ts"]))
        for entry in ("test_designer.edition", "test_designer.edition.kept"):
            first = leaf_test_design.prompts.text(entry).split(". ")[0]
            self.assertEqual(sum(line.startswith(first) for line in told["prompt"]), 1, entry)
        self.assertTrue(any(line.startswith("The command in test_environment runs Jest") or "Jest files" in line
                            for line in told["prompt"]))
        self.assertEqual([named.get("left_out") for _, named in seen[:1]], [left])

    def test_a_leaf_whose_jest_file_calls_it_while_loading_is_asked_again_by_the_design(self):
        # Through the design itself, not the trial alone (JestTrialTests, with what there was before): the file's
        # calls are read where it is gated, the trial is handed the runner of the design's form, and a leaf whose
        # only file lost its cases under the knockout is asked in the next round with the calls named.
        rejected, failures, handed = self.calling("loads", vitest.BROKEN)
        call = 'require("../../../src/extra.js")()'
        # For a design of Jest files every call outside a test's callback and a hook is one that costs the file
        # its cases (COSTS_CASES): the same calls are handed for either end of the knockout.
        self.assertEqual(handed[:1], [("node", "jest", [([call], [call])])])
        self.assertEqual(rejected[0]["reasons"][:2], ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % call])
        told = self.told()
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in told], ["extra", "extra"])      # asked again
        again = [item["reasons"][:2] for item in told[1]["payload"]["feedback"] if "path" in item]
        self.assertEqual(again, [["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % call]])
        self.assertEqual([item for item in failures if item["status"] == "knockout_breaks_import"], [])

    def test_a_jest_file_that_calls_the_project_while_loading_and_kept_its_cases_is_told_the_calls_by_the_design(self):
        # The other end: the file passed the knockout although it calls the project outside its tests (the call
        # reached nothing the knockout replaced, or ran as written under a Jest that does not make the file the
        # program's entry). What it computed there shows nothing, and the next round's feedback says so.
        rejected, _, _ = self.calling("loads", {"outcome": "survived"})
        call = 'require("../../../src/extra.js")()'
        self.assertEqual(rejected[0]["reasons"][:2], ["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % call])
        again = [item["reasons"][:2] for item in self.told()[1]["payload"]["feedback"] if "path" in item]
        self.assertEqual(again, [["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % call]])

    @unittest.skipUnless(__import__("shutil").which("node"), "node is not on PATH")
    def test_a_commonjs_test_file_that_is_the_programs_entry_is_not_opened_by_its_mark(self):
        # Why a design of Jest files reads every call outside a test as one that costs the file its cases
        # (COSTS_CASES): Jest runs a CommonJS test file with ``require.main`` being the file itself, and the mark
        # a knockout gives the test files of its plan does not count the program's entry. Run so (node starts
        # the file; a module loaded before it gives describe, test and expect), a call of the leaf at the file's
        # top throws though the file is marked; loaded by another module, the same marked file runs it as written.
        import subprocess
        from nanolize import es_knockout
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in {
                    "src/calc.js": "function double(n) { return n * 2; }\nmodule.exports = { double };\n",
                    "harness.js": "const cases = [];\nglobal.describe = (name, body) => body();\n"
                                  "global.test = (name, body) => cases.push([name, body]);\n"
                                  "global.expect = (value) => ({ toBe(other) { if (value !== other) throw new Error('differs'); } });\n"
                                  "process.on('exit', (code) => { if (code === 0) console.log(JSON.stringify(cases.map(([name, body]) => {\n"
                                  "  try { body(); return [name, null]; } catch (error) { return [name, error.message]; } }))); });\n",
                    "launcher.js": 'require("./tests/nanolize_contracts/calc/table.test.js");\n',
                    "tests/nanolize_contracts/calc/table.test.js":
                        'const { double } = require("../../../src/calc.js");\nconst top = double(2);\n'
                        'describe("calc", () => {\n  test("compares", () => { expect(top).toBe(4); });\n'
                        '  test("calls", () => { expect(double(3)).toBe(6); });\n});\n'}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            run = lambda entry: subprocess.run(["node", "-r", "./harness.js", entry], cwd=root, capture_output=True,
                                               text=True, timeout=60)
            file = "tests/nanolize_contracts/calc/table.test.js"
            self.assertEqual(json.loads(run(file).stdout), [["compares", None], ["calls", None]])
            es_knockout.knock_out(root, ["src/calc.js"], [file])    # the leaf knocked out, the test file marked
            entry = run(file)
            self.assertNotEqual(entry.returncode, 0)
            self.assertIn("nanolize knockout", entry.stderr)       # at its top: no case is left
            self.assertEqual(json.loads(run("launcher.js").stdout), [["compares", None], ["calls", "nanolize knockout"]])
        self.assertIn("top", leaf_test_design.COSTS_CASES["jest"])
        self.assertNotIn("top", leaf_test_design.COSTS_CASES["vitest"])

    def test_the_design_tells_its_sessions_the_lists_it_is_handed_and_not_the_plans_own(self):
        # The job's record of what its reduced tree leaves out is handed to the design (execution._scope_removed):
        # what a designer and the review are told is read from it. Here the tree spared the file of one removed
        # capability as the verifier's own, so nothing of that capability is left out: the plan alone names both.
        from nanolize.knowledge_operations import build_agent_knowledge
        for name in ("side", "other"):
            (self.root / "src" / (name + ".ts")).write_text("export const %s = (value: number): number => value + 1;\n" % name)
        self.commit("two capabilities the selection removes")
        manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": [
            *self.raw["capabilities"],
            {"id": "side", "label": "Side", "parent": "app", "paths": ["src/side.ts"]},
            {"id": "other", "label": "Other", "parent": "app", "paths": ["src/other.ts"]}]})["manifest"]
        recorded = {"source": {"src/side.ts": ["side"]}, "resources": {}}
        _, seen = self.reviewed("good", manifest=manifest, excluded=["side", "other"], removed=recorded)
        handed = {"labels": ["Side"], "ids": ["side"], "more": 0}
        self.assertEqual(leaf_test_design._left_out(self.plan)["ids"], ["side", "other"])       # what the plan alone says
        self.assertEqual(self.told()[0]["payload"]["left_out_capabilities"], handed)
        self.assertEqual([named.get("left_out") for _, named in seen[:1]], [handed])

    def test_a_session_that_finishes_anothers_files_gets_those_of_the_designs_own_form(self):
        # A session that ended without its answer leaves files in its workspace, and one more session is asked
        # to finish them. Before, every form's names were taken in every design.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / FOLDER
            folder.mkdir(parents=True)
            for name in ("a.test.js", "b.test.ts", "test_c.py", "scenario_d.py", "notes.md"):
                (folder / name).write_text(GOOD)
            elsewhere = Path(directory) / "elsewhere"
            drafts = lambda named: sorted(path[len(FOLDER):] for path in leaf_test_design._drafts(directory, "extra", elsewhere, False, named))
            self.assertEqual(drafts(r"[a-z0-9_]+\.test\.js"), ["a.test.js"])                # a design of Jest files
            self.assertEqual(drafts(r"[a-z0-9_]+\.test\.ts"), ["b.test.ts"])                # of vitest files
            self.assertEqual(drafts(None), ["scenario_d.py", "test_c.py"])                    # of pytest files
        # The form is the one the session's leaf is asked in (file_form: of its own command where it has one, else
        # of the design's), handed by position before the leaf's place; the language of the leaf's own files and
        # the language of its benchmark files follow by name. The one call of the design, whole.
        design = ast.parse(inspect.getsource(leaf_test_design.design_tests))
        self.assertEqual([ast.unparse(node) for node in ast.walk(design)
                          if isinstance(node, ast.Call) and ast.unparse(node.func) == "_drafts"],
                         ["_drafts(first['workspace'], leaf, tree, timed, file_form(leaf), located.get(leaf), "
                          "language=spoken(leaf), timed=timed_in(leaf))"])

    def test_a_later_session_starts_from_the_refused_files_of_the_designs_own_form(self):
        # Which refused files a session that is asked again starts from was read by pytest's names in every
        # design: a refused Jest file was never one (its designer wrote it again from nothing, and a leaf that
        # had its valid tests was never asked to correct it), while a .py file that an answer of a Jest design
        # had listed was one, though its path is refused whatever it holds.
        accepted, rejected, _, _ = self.design("mixed", rounds=2)
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "table.test.js"])
        first, second = self.told()[:2]
        self.assertNotIn("earlier_files", first["payload"])
        corrected = [FOLDER + name for name in ("fails.test.js", "mocked.test.js", "spied.test.js")]
        self.assertEqual((second["payload"]["wanted"], second["payload"]["earlier_files"]), ("rework", corrected))
        self.assertEqual(sorted(item["path"] for item in second["payload"]["feedback"] if "path" in item), corrected)
        earlier = leaf_test_design._earlier_files
        refused = {FOLDER + name: (1, "text") for name in ("a.test.js", "b.test.ts", "test_c.py", "scenario_d.py")}
        with tempfile.TemporaryDirectory() as directory:
            for named, kinds, found in ((r"[a-z0-9_]+\.test\.js", ["test"], ["a.test.js"]),
                                        (r"[a-z0-9_]+\.test\.ts", ["test"], ["b.test.ts"]),
                                        (r"[a-z0-9_]+\.test\.js", ["scenario"], []),      # no such kind in such a design
                                        (None, ["test", "scenario"], ["scenario_d.py", "test_c.py"])):
                with self.subTest(named=named, kinds=kinds):
                    self.assertEqual(sorted(earlier(Path(directory), "extra", refused, set(refused), kinds, (), named)),
                                     [FOLDER + name for name in found])

    def test_the_review_of_jest_files_is_told_the_command_the_step_settled(self):
        # The project names its tests with testRegex, so the step goes on with the pattern in that word. Before,
        # the review was told the command as it came, which Jest refuses in this project, as where the tests ran.
        (self.root / "jest.regex").write_text("testRegex\n")
        self.commit("the project's configuration")
        # The review itself is made; what stands in is its session, which accepts every file. What that session
        # is handed is kept as it is when the session is started: read after the design ended, the mapping would
        # also hold what was written into it after the review had been asked.
        handed, session = [], leaf_test_design._run

        def run(role, tree, prompt, payload, *more, **named):
            if role != "test_reviewer":
                return session(role, tree, prompt, payload, *more, **named)
            handed.append(json.loads(json.dumps(payload)))
            return {"status": "completed", "result": {"verdicts": [
                {"path": test["path"], "accept": True, "reason": "read"} for test in payload["tests"]]}}
        with unittest.mock.patch.object(leaf_test_design, "_run", run):
            accepted, _, _, _ = self.design("good", reviewer=vitest.REVIEWER)
        command = [word.replace(FOLDER + "table.test.js", "{test_file}") for word in accepted[0]["check"]["argv"]]
        self.assertEqual(command[6], "--testRegex")
        self.assertEqual([payload["test_environment"]["argv"] for payload in handed], [command])
        self.assertEqual(self.told()[0]["payload"]["test_environment"]["argv"], command)   # as its designer was


if __name__ == "__main__":
    unittest.main()
