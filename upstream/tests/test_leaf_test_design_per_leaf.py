# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each leaf is asked for test files of its own language: a leaf of TypeScript or JavaScript source in a selection
that also holds Python gets its runner's command and its designer, beside the Python leaves and in the same
design. Before, a job had one command for a designed test file, and a selection with any Python source was asked
for pytest files and for nothing else.

With test_vitest_design's project and its stand-in for node with vitest, and a stand-in for pytest."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_vitest_design as fixture
from test_leaf_test_design import RUN_ONE
from test_leaf_test_validity import POLICY

from nanolize import design_static, effort_runner, execution, execution_readiness, leaf_test_design, prompts
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/"
PY_TEST = "import gen\n\n\ndef test_gen():\n    assert gen.gen() == 1\n"
# A designer: it writes the files its leaf has in the plan the test gave ({leaf: {name: text}}) and lists them.
# What it was told and what its workspace held is logged. A reviewer accepts every file, and is logged too.
RUNNER = """import json, os, sys
files, result, log = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"payload": payload, "prompt": [line for line in lines if not line.startswith("{")],
                             "program": os.path.exists(%(script)r),
                             "listed": open(%(names)r).read() if os.path.exists(%(names)r) else None}) + "\\n")
if "leaf" in payload:
    mine = json.load(open(files)).get(payload["leaf"]["id"], {})
    os.makedirs(payload["directory"], exist_ok=True)
    for name, text in mine.items():
        open(payload["directory"] + name, "w").write(text)
    answer = {"tests": [{"path": payload["directory"] + name, "features": [], "knowledge_ids": []} for name in mine]}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % {"script": ".nanolize/check_design.py", "names": leaf_test_design.EXTERNAL_NAMES_FILE}


class PerLeafDesignTests(unittest.TestCase):
    """design_tests with a command for pytest files and, for the TypeScript leaf, the command of its own runner."""

    def setUp(self):
        fixture.VitestDesignTests.setUp(self)
        self.base = self.root.parent
        (self.base / "runner.py").write_text(RUNNER)
        self.files = self.base / "files.json"
        fixture.VitestDesignTests.commit(self, {"tool/gen.py": "def gen():\n    return 1\n", "tests/run_one.py": RUN_ONE})
        self.raw["capabilities"].append({"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool/gen.py"]})
        self.raw["checks"].append({"name": "tool-weak", "capabilities": ["tool"],
                                   "argv": [sys.executable, "-B", "-c", "open('tool/gen.py')"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        self.pytest = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                       "env": {"PYTHONPATH": "tool"}}
        self.wrote({"extra": {"table.test.ts": fixture.GOOD}, "tool": {"test_gen.py": PY_TEST}})

    def wrote(self, files):
        self.files.write_text(json.dumps(files))

    def design(self, targets=("extra", "tool"), own=True, reviewer=False, one=None, placed=None, **fields):
        """design_tests in a private copy. ``one``: the one command (None: the stand-in for pytest). ``placed``: a
        dict that is told where the files of a leaf stand, where that is not the usual directory."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.directory = directory
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "runner.py"), str(self.files), "{result_path}", str(self.log)]})
        return leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, {**self.manifest, **fields}, excluded=[]), list(targets), validate_policy(POLICY),
            leaf_test_design._template(one or self.pytest), directory, identity, runner, runner if reviewer else None, 1,
            time.time() + 3000, gpu=False, **({"own": {"extra": leaf_test_design._template(self.template)}} if own else {}),
            **({} if placed is None else {"placed": placed}))

    def told(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def sessions(self):
        return {entry["payload"]["leaf"]["id"]: entry for entry in self.told() if "leaf" in entry["payload"]}

    def test_a_typescript_leaf_beside_a_python_leaf_gets_its_own_runners_designer_in_the_one_design(self):
        accepted, rejected, failures, _ = self.design()
        self.assertEqual((rejected, failures), ([], []))
        by_leaf = {test["capability"]: test for test in accepted}
        self.assertEqual({leaf: (test["path"], test["names"]) for leaf, test in by_leaf.items()},
                         {"extra": (FOLDER + "extra/table.test.ts", ["table > holds ok"]),
                          "tool": (FOLDER + "tool/test_gen.py", ["test_gen"])})
        # Each file's check is its own leaf's command with the file.
        self.assertEqual(by_leaf["extra"]["check"]["argv"], [str(self.node), "vitest.mjs", "run", FOLDER + "extra/table.test.ts",
                                                             "--reporter=junit", "--outputFile={junit_path}"])
        self.assertEqual(by_leaf["tool"]["check"]["argv"], [sys.executable, "-B", "tests/run_one.py", FOLDER + "tool/test_gen.py",
                                                            "{junit_path}"])
        # One session a leaf, in the one design: the TypeScript leaf was told to write vitest files, with its
        # command, and got no program of a pytest file's rules; the Python leaf's session is what it was.
        self.assertEqual(sorted(path.name for path in (self.directory / "round-1").iterdir()), ["extra", "tool"])
        told = self.sessions()
        self.assertEqual((told["extra"]["payload"]["test_environment"]["argv"], told["extra"]["program"]),
                         (self.template["argv"], False))
        vitest = prompts.text("test_designer.vitest")  # what a vitest file is, as the designer of one reads it
        self.assertIn(vitest, "\n".join(told["extra"]["prompt"]))
        self.assertEqual((told["tool"]["payload"]["test_environment"]["argv"], told["tool"]["program"]), (self.pytest["argv"], True))
        self.assertNotIn(vitest, "\n".join(told["tool"]["prompt"]))
        # No scenario file is offered to a leaf whose command starts no Python interpreter.
        self.assertNotIn("wanted", told["extra"]["payload"])
        # The TypeScript leaf has nothing a knockout could replace (its payload says so), and its file is listed
        # as it always was: only a file of a compiled language is marked as accepted without a knockout.
        self.assertEqual((told["extra"]["payload"].get("knockout"), "knockout_skipped" in by_leaf["extra"]), ("none", False))

    def test_a_vitest_file_that_never_enters_its_typescript_leaf_is_refused_beside_a_python_leaf_too(self):
        # The leaf gets its runner's designer beside Python leaves AND is knocked out in its modules: a file whose
        # test never enters the leaf survives that knockout and is no valid test of it, as in a selection of
        # TypeScript leaves alone. (With the designer and without the knockout it was accepted, and the session was
        # told that there is none.)
        vacuous = 'import { expect, test } from "vitest";\n\ntest("holds", () => { expect(4).toBe(4); });\n'
        self.wrote({"core": {"vacuous.test.ts": vacuous}, "tool": {"test_gen.py": PY_TEST}})
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "runner.py"), str(self.files), "{result_path}", str(self.log)]})
        accepted, rejected, failures, _ = leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, self.manifest, excluded=[]), ["core", "tool"], validate_policy(POLICY),
            leaf_test_design._template(self.pytest), directory, identity, runner, None, 1, time.time() + 3000, gpu=False,
            own={"core": leaf_test_design._template(self.template)})
        self.assertEqual(([(test["capability"], test["path"].rpartition("/")[2]) for test in accepted],
                          [(item["capability"], item["reasons"][0]) for item in rejected]),
                         ([("tool", "test_gen.py")], [("core", "no_behavioral_knockout_failure")]))
        self.assertNotIn("knockout", self.sessions()["core"]["payload"])

    def test_without_a_command_of_its_own_the_typescript_leaf_is_asked_by_nobody(self):
        # The one command runs pytest files: as it always was, the leaf of the other ecosystem gets no designer.
        accepted, rejected, failures, _ = self.design(own=False)
        self.assertEqual(([test["capability"] for test in accepted], rejected), (["tool"], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("extra", leaf_test_design.OTHER_ECOSYSTEM)])
        self.assertEqual(sorted(self.sessions()), ["tool"])

    def test_the_run_before_the_sessions_is_made_with_the_leaf_s_own_command(self):
        # The project's configuration of the runner collects no file where a designed one stands, and no other
        # place of this leaf is collected either: the TypeScript leaf is asked nothing, the Python leaf is.
        fixture.VitestDesignTests.commit(self, {"vitest.include": "lib/\n"})
        accepted, rejected, failures, _ = self.design()
        self.assertEqual(([test["capability"] for test in accepted], rejected), (["tool"], []))
        self.assertEqual([(item["round"], item["capability"], item["status"]) for item in failures],
                         [(1, "extra", leaf_test_design.NOT_COLLECTED)])
        self.assertEqual(sorted(self.sessions()), ["tool"])

    def test_a_trial_before_submit_asks_with_the_command_of_the_leaves_that_have_one_of_their_own(self):
        # The one command is missing here (no retained pytest check), and where it is pytest's the question never
        # arose for it: a trial said nothing of the TypeScript leaves that a job asks with their runner's command.
        # It now makes, with that command, the runs the job's design step makes before it starts their designers.
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual((execution._test_template(plan), execution._own_templates(plan)), (None, {}))
        self.assertIsNone(leaf_test_design.trial_probes(plan, self.root))  # no check starts their runner: as before
        self.raw["checks"].append({"name": "extra-vitest", "capabilities": ["extra"], "argv": [
            str(self.node), "vitest.mjs", "run", "--reporter=junit", "--outputFile={junit_path}"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        own = execution._own_templates(plan)
        self.assertEqual((execution._test_template(plan), sorted(own)), (None, ["core", "extra"]))
        design = leaf_test_design.trial_probes(plan, self.root)
        # The leaves with that command, and not the Python leaf; the first run is of the usual place.
        self.assertEqual((design["runner"], design["own"], sorted(design["leaves"]), design["command"]),
                         ("vitest", True, ["core", "extra"], own["extra"]["argv"]))
        first = design["probes"][0]
        self.assertEqual((first["place"], first["check"]["name"], first["check"]["argv"][:3], first["text"]),
                         (FOLDER, leaf_test_design.TRIAL_PROBE, own["extra"]["argv"][:3], leaf_test_design.PROBE))
        passed = {"status": "passed", "exit_code": 0, "cases": {"executed": 1, "failed": 0, "errors": 0}}
        answer = leaf_test_design.trial_answer(design, [passed] * len(design["probes"]))
        self.assertEqual((answer["collected"], answer["leaves"], answer["note"]),
                         (True, {"core": FOLDER, "extra": FOLDER}, leaf_test_design.TRIAL_NOTE_OWN))
        # With a pytest check beside it the one command is pytest's, and the answer is the same.
        self.raw["checks"].append({"name": "tool-pytest", "capabilities": ["tool"], "argv": [
            sys.executable, "-m", "pytest", "tests", "--junitxml={junit_path}"]})
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        beside = plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual(leaf_test_design.designed_for(leaf_test_design._template(execution._test_template(beside))), "python")
        again = leaf_test_design.trial_probes(beside, self.root)
        self.assertEqual((again["own"], sorted(again["leaves"]), again["command"]), (True, ["core", "extra"], design["command"]))

    def test_a_leaf_with_a_command_of_its_own_stands_where_its_runner_collects_a_file(self):
        # The project's configuration of vitest collects src/ alone (the placed case of a job of vitest files): the
        # TypeScript leaf beside the Python leaf is told the directory beside its own source, where the run before
        # the sessions found a file collected, and its file is accepted there. Told the usual directory, its file
        # was not collected and the leaf got no designed test.
        fixture.VitestDesignTests.commit(self, {"vitest.include": "src/\n"})
        self.wrote({"extra": {"table.test.ts": fixture.GOOD.replace("../../../src/extra.js", "../../extra.js")},
                    "tool": {"test_gen.py": PY_TEST}})
        placed = {}
        accepted, rejected, failures, _ = self.design(placed=placed)
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual({test["capability"]: test["path"] for test in accepted},
                         {"extra": "src/nanolize_contracts/extra/table.test.ts", "tool": FOLDER + "tool/test_gen.py"})
        told = self.sessions()
        self.assertEqual((told["extra"]["payload"]["directory"], told["tool"]["payload"]["directory"]),
                         ("src/nanolize_contracts/extra/", FOLDER + "tool/"))
        # And the caller is told where, for the job's record and its event.
        self.assertEqual(placed, {"extra": "src/nanolize_contracts/"})

    def test_what_the_run_before_the_sessions_settles_of_a_leaf_s_own_command_is_the_leaf_s_command(self):
        # That run may find that the command has to be another (for Jest, the other word for its pattern): what it
        # settles is the command the leaf's session is told, and the command of the leaf's checks.
        def uncollected(tree, template, lent=(), plan=None, leaves=(), until=None):
            return {}, {**template, "env": {"SETTLED": "by the run before the sessions"}}, {}
        with patch.object(leaf_test_design, "_uncollected", uncollected):
            accepted, rejected, failures, _ = self.design()
        self.assertEqual((rejected, failures), ([], []))
        by_leaf = {test["capability"]: test for test in accepted}
        settled = {"SETTLED": "by the run before the sessions"}
        told = self.sessions()
        self.assertEqual((told["extra"]["payload"]["test_environment"]["env"], by_leaf["extra"]["check"]["env"]), (settled, settled))
        # The Python leaf's command is the one command, which that run does not touch.
        self.assertEqual((told["tool"]["payload"]["test_environment"]["env"], by_leaf["tool"]["check"]["env"]),
                         (self.pytest["env"], self.pytest["env"]))

    def test_a_leaf_with_a_command_of_its_own_is_offered_no_scenario_file_of_the_one_command(self):
        # The one command starts a Python interpreter, which runs a scenario file of a Python leaf. The TypeScript
        # leaf's own command starts none: it is asked for test files alone, as in a job of its own language.
        launching = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {"PYTHONPATH": "tool"}}
        self.design(one=launching)
        told = self.sessions()
        self.assertEqual((told["tool"]["payload"].get("wanted"), told["extra"]["payload"].get("wanted")),
                         ("tests_and_scenarios", None))
        # What a scenario file is, with the two numbers the builder of the instructions puts into it.
        scenarios = prompts.render("test_designer.scenarios", max_tests=str(leaf_test_design.MAX_TESTS),
                                   max_scenario_functions=str(design_static.MAX_SCENARIO_FUNCTIONS))
        self.assertIn(scenarios, "\n".join(told["tool"]["prompt"]))
        self.assertNotIn(scenarios, "\n".join(told["extra"]["prompt"]))

    def test_a_leaf_with_a_command_of_its_own_is_asked_once_before_the_sessions(self):
        # Where the one command is the runner's as well (a leaf of TypeScript source that also holds a Python file
        # has a command of its own beside it): the one command's run asks the leaves the one command designs
        # for, and the leaf's own run asks the leaf. No leaf is run for twice.
        asked = []

        def uncollected(tree, template, lent=(), plan=None, leaves=(), until=None):
            asked.append(sorted(leaves))
            return {}, template, {}
        with patch.object(leaf_test_design, "_uncollected", uncollected):
            self.design(targets=("core", "extra"), one=self.template)
        self.assertEqual(sorted(asked), [["core"], ["extra"]])
        # Where every leaf has a command of its own, the one command is not run before the sessions at all.
        del asked[:]
        with patch.object(leaf_test_design, "_uncollected", uncollected):
            self.design(targets=("extra",), one=self.template)
        self.assertEqual(asked, [["extra"]])

    def test_a_pytest_file_of_the_typescript_leaf_is_refused_by_its_own_runner_s_rules(self):
        self.wrote({"extra": {"test_table.py": PY_TEST, "table.test.ts": fixture.GOOD + 'vi.mock("../../../src/extra.js");\n'},
                    "tool": {"gen.test.ts": fixture.GOOD}})
        accepted, rejected, failures, _ = self.design()
        self.assertEqual((accepted, failures), ([], []))
        self.assertEqual(sorted((item["capability"], item["path"].rpartition("/")[2], item["reasons"][0]) for item in rejected),
                         [("extra", "table.test.ts", "forbidden_call"), ("extra", "test_table.py", "invalid_or_taken_path"),
                          ("tool", "gen.test.ts", "invalid_or_taken_path")])

    def test_the_files_of_each_command_are_reviewed_apart_with_where_they_ran(self):
        accepted, rejected, failures, _ = self.design(reviewer=True)
        self.assertEqual((len(accepted), rejected, failures), (2, [], []))
        reviews = [entry["payload"] for entry in self.told() if "leaf" not in entry["payload"]]
        self.assertEqual(sorted(([test["path"].rpartition("/")[2] for test in payload["tests"]], payload["test_environment"]["argv"])
                                for payload in reviews),
                         sorted([(["table.test.ts"], self.template["argv"]), (["test_gen.py"], self.pytest["argv"])]))

    def test_on_a_manifest_with_an_external_contract_each_leaf_is_held_to_the_contract_of_its_own_files(self):
        capabilities = [{**node, **({"interface": ["Export TABLE of src/extra.ts (constant)"]} if node["id"] == "extra" else
                                    {"interface": ["Public callable gen.gen"]} if node["id"] == "tool" else {"surface": "internal"})}
                        for node in self.raw["capabilities"]]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": capabilities})["manifest"]
        self.wrote({"extra": {"table.test.ts": fixture.GOOD,
                              "other.test.ts": fixture.GOOD.replace("import { TABLE }", "import { TABLE, HIDDEN }")},
                    "tool": {"test_gen.py": PY_TEST}})
        accepted, rejected, failures, _ = self.design(reviewer=True)
        self.assertEqual((sorted(test["path"].rpartition("/")[2] for test in accepted), failures), (["table.test.ts", "test_gen.py"], []))
        self.assertEqual([(item["path"].rpartition("/")[2], item["reasons"][0]) for item in rejected],
                         [("other.test.ts", "outside_external_contract")])
        told = self.sessions()
        # The TypeScript leaf is told the exports the contract fixes, and its workspace lists them; the Python
        # leaf the names, as before.
        self.assertEqual(told["extra"]["payload"]["leaf_external_names"], ["src/extra.ts:TABLE"])
        self.assertEqual(told["extra"]["listed"], "src/extra.ts:TABLE\n")
        self.assertEqual(told["tool"]["payload"]["leaf_external_names"], ["gen.gen"])
        self.assertIn("gen.gen\n", told["tool"]["listed"])
        self.assertNotIn("src/extra.ts:TABLE", told["tool"]["listed"])
        self.assertIn(prompts.text("test_designer.vitest.external_contract"), "\n".join(told["extra"]["prompt"]))
        # And so are the reviewers of each kind of file.
        reviews = {entry["payload"]["tests"][0]["path"].rpartition("/")[2]: entry for entry in self.told()
                   if "leaf" not in entry["payload"]}
        self.assertEqual((reviews["table.test.ts"]["listed"], "gen.gen\n" in reviews["test_gen.py"]["listed"]),
                         ("src/extra.ts:TABLE\n", True))

    def test_a_refused_vitest_file_of_a_leaf_with_a_command_of_its_own_is_told_in_the_words_of_a_vitest_file(self):
        # The one command runs pytest files, and a trial worded every refusal by it. A vitest file of the leaf with
        # a command of its own that passed with the leaf knocked out read Python's sentence ("while it is loaded,
        # outside its test functions") around the calls the reader of ES modules had found in it, and one that left
        # a file was told of pytest's tmp_path. Each file is told in the words of its own command's files, and the
        # pytest file that was tried beside it reads what it always read.
        outside = ('import { describe, expect, test } from "vitest";\nimport { run } from "../../../src/core.js";\n\n'
                   'const doubled = run(2);\n\ndescribe("core", () => {\n  test("holds", () => { expect(4).toBe(4); });\n});\n')
        self.wrote({"core": {"outside.test.ts": outside}, "tool": {"test_gen.py": PY_TEST}})
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "runner.py"), str(self.files), "{result_path}", str(self.log)]})
        # (What the runs left in the tree is said for them: both files left one.)
        left = {FOLDER + "core/outside.test.ts": ["out.txt"], FOLDER + "tool/test_gen.py": ["out.txt"]}
        with patch.object(leaf_test_design, "_leaving", return_value=left):
            accepted, rejected, failures, _ = leaf_test_design.design_tests(
                tree, base, plan_capabilities(tree, self.manifest, excluded=[]), ["core", "tool"], validate_policy(POLICY),
                leaf_test_design._template(self.pytest), directory, identity, runner, None, 1, time.time() + 3000, gpu=False,
                own={"core": leaf_test_design._template(self.template)})
        self.assertEqual((accepted, failures, sorted(item["capability"] for item in rejected)), ([], [], ["core", "tool"]))
        reasons = {item["capability"]: item["reasons"] for item in rejected}
        self.assertEqual(reasons["core"][:2], ["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % "run"])
        self.assertEqual(reasons["core"][-2:], leaf_test_design._left_note(["out.txt"], "node"))
        for words in ("test functions", "while it is loaded", "tmp_path", "pytest"):
            self.assertNotIn(words, " ".join(reasons["core"]))
        self.assertEqual(reasons["tool"], leaf_test_design._left_note(["out.txt"]))
        self.assertIn("pytest's tmp_path", reasons["tool"][1])


class OwnCommandWordsTests(unittest.TestCase):
    """What a trial says of the files of a leaf with a command of its own (a file's ``apart``), and what their
    review is instructed with: each file in the words of its own command's ecosystem and runner, whatever the one
    command runs. The trial and the review are called with nothing run. Three tests run a whole design: of a test
    file and a benchmark file, with the stand-ins of the tests of such benchmark files, and two in two rounds for
    what the wording by the file decides (which leaf is asked again), with a stand-in for the capture."""
    VITEST = fixture.VitestRuleTests.TEMPLATE
    JEST = {"argv": ["node", "node_modules/jest/bin/jest.js", "--ci", "{test_file}", "--json", "--outputFile={junit_path}"]}
    PYTEST = {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
    KILLED = {"outcome": "killed", "kill_kind": "behavior"}

    def file(self, name, command=VITEST, **more):
        """A candidate of the leaf ``extra``, asked with ``command`` as a command of its own, as design_tests
        makes it: ``apart`` is the ecosystem of that command's files, and its check is the command with the file."""
        test = {"path": FOLDER + "extra/" + name, "capability": "extra", "features": [], "knowledge_ids": [], **more}
        return {**test, "apart": leaf_test_design.designed_for(command),
                "check": leaf_test_design._check(command, "extra", test, "0-" + name.partition(".")[0])}

    def trial(self, tests, pair, item=fixture.VALID, left=None, **kind):
        """The rejections of leaf_test_design._trial of ``tests`` (test_vitest_design's trial: the capture says
        ``item`` of each file and ``pair`` of its leaf's knockout); without ``kind``, the trial of a design whose
        one command runs pytest files, or that has none."""
        return [found["reasons"] for found in fixture.TrialNoteTests.trial(self, tests, pair, item, left, **kind)[1]]

    def test_a_trial_words_each_refusal_of_such_a_file_by_the_file_s_own_command(self):
        # Before: by the one command's ecosystem and runner. The reader of ES modules had filled ``loaded`` and
        # ``late`` of such a file, and the trial then said Python's sentences of it or left them unread.
        self.assertEqual((self.file("a.test.ts")["apart"], self.file("a.test.js", self.JEST)["apart"],
                          self.file("test_a.py", self.PYTEST)["apart"]), ("node", "node", "python"))
        # A leaf whose files all lost their cases, one of them with a call where a knocked-out function throws
        # before a test ran: files that lost their cases, with the call named, and no leaf that breaks importing.
        lost = leaf_test_design.ES_KNOCKOUT_NOTES["import_only_knockout_failure"]
        self.assertEqual(self.trial([self.file("first.test.ts", late=["Parser"]), self.file("second.test.ts")], fixture.BROKEN),
                         [["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "Parser", *lost],
                          ["import_only_knockout_failure", *lost]])
        # A file that passed the knockout: its calls outside the callbacks of its tests, and its cases that only
        # expect some error, which the plain Error of a knocked-out function meets.
        cases = fixture.TrialNoteTests.CASES
        survived = self.file("table.test.ts", content=cases, loaded=["parse"])
        self.assertEqual(self.trial([survived], {"outcome": "survived"}),
                         [["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % "parse",
                           *leaf_test_design._some_error_note(survived)]])
        self.assertEqual(len(leaf_test_design._some_error_note(survived)), 1)
        # An accepted file whose every case the knockout made fail expects an error is marked, read as a vitest
        # file: only then is its leaf asked once more for a case that returns a value (ES_ERROR_CASES).
        tried = self.file("table.test.ts", content=cases)
        self.assertEqual(self.trial([tried], {**self.KILLED, "failed_cases": [tried["path"] + "::parse > typed"]}), [])
        self.assertIs(tried.get(leaf_test_design.ERRORS_ONLY), True)
        # A file that did not repeat is told what makes a vitest file differ between two runs, and a Jest file
        # the same with Jest's fake timers: the runner is the one the words of the file's check name.
        unstable = {**fixture.VALID, "stability": "unstable"}
        self.assertEqual([self.trial([self.file("a.test.ts", command)], self.KILLED, unstable)
                          for command in (self.VITEST, self.JEST)],
                         [[["not_repeated_identically", leaf_test_design.ES_VARIED_NOTE]],
                          [["not_repeated_identically", leaf_test_design.JEST_VARIED_NOTE]]])
        # A file that left something is told how a vitest or Jest file makes a temporary directory.
        path = FOLDER + "extra/a.test.ts"
        self.assertEqual(self.trial([self.file("a.test.ts")], self.KILLED, left={path: ["out.txt"]}),
                         [leaf_test_design._left_note(["out.txt"], "node")])
        # By the file, in a design of vitest files too: a pytest file of a leaf with a command of its own reads
        # pytest's words there, and the vitest file of the one command beside it reads its own.
        beside = {key: value for key, value in self.file("b.test.ts").items() if key != "apart"}
        self.assertEqual(self.trial([self.file("test_a.py", self.PYTEST), beside], self.KILLED, kind="node", runner="vitest",
                                    left={FOLDER + "extra/test_a.py": ["out.txt"], FOLDER + "extra/b.test.ts": ["out.txt"]}),
                         [leaf_test_design._left_note(["out.txt"]), leaf_test_design._left_note(["out.txt"], "node")])
        # A file of a compiled language is no such file: it is told in the words of its language, as it was.
        compiled = {**beside, "path": FOLDER + "extra/table_test.cpp", "language": "cpp"}
        self.assertEqual(self.trial([compiled], self.KILLED, left={compiled["path"]: ["out.txt"]}),
                         [leaf_test_design._left_note(["out.txt"], language="cpp")])

    def test_the_files_of_two_commands_of_their_own_are_reviewed_apart_each_as_its_runner_s_files(self):
        # Before: the files of every leaf with a command of its own for one ecosystem were one batch, instructed for
        # the runner of its first file: a Jest file that stood behind a vitest file was reviewed by what a vitest
        # file is. (A job gives every such leaf the same command; a design that is handed two is held to this.)
        told = []

        def answering(role, tree, prompt, payload, schema, directory, config, files=None):
            told.append(([test["path"] for test in payload["tests"]], prompt))
            return {"status": "completed", "result": {"verdicts": [
                {"path": test["path"], "accept": True, "reason": "read"} for test in payload["tests"]]}}
        files = [self.file("a.test.ts", content=fixture.GOOD), self.file("b.test.js", self.JEST, content=fixture.GOOD),
                 self.file("c.test.ts", content=fixture.GOOD)]
        with patch.object(leaf_test_design, "_run", answering):
            vetoes = leaf_test_design._review(Path("tree"), {"extra": {"label": "Extra"}}, files, Path("reviews"),
                                              effort_runner.normalize_runner_config(fixture.REVIEWER))
        self.assertEqual(vetoes, [])
        folder = FOLDER + "extra/"
        self.assertEqual(sorted(told), [
            ([folder + "a.test.ts", folder + "c.test.ts"], leaf_test_design._reviewer_prompt(kind="node", runner="vitest")),
            ([folder + "b.test.js"], leaf_test_design._reviewer_prompt(kind="node", runner="jest"))])

    def test_the_review_of_a_benchmark_file_of_such_a_leaf_is_instructed_as_the_review_of_its_test_files_is(self):
        # Before: the design made the entry of such a leaf's benchmark file without ``apart``, so its review set
        # the file among the one command's files. Beside a pytest command the reviewer of a benchmark file of ES
        # modules read what the grounds name in a pytest file, and where pytest files ran, while the designer of
        # that file had read what they name in a vitest file. The file runs under the leaf's own command, as the
        # leaf's test files do: one review reads both, by that command's words.
        import test_performance_node_design as benches  # here and not at the top: that module imports this one
        design = benches.OwnCommandTests("test_the_benchmark_file_of_such_a_leaf_is_named_and_run_by_its_own_command")
        design.setUp()
        self.addCleanup(design.doCleanups)
        accepted, rejected, failures, _ = design.design(
            "both", reviewer="accept", covered=(), one=design.PYTEST, own={"extra": leaf_test_design._template(design.template)})
        self.assertEqual(([Path(test["path"]).name for test in accepted], rejected, failures), (["table.test.ts"], [], []))
        reviews = design.logged("accept")
        self.assertEqual([sorted(Path(test["path"]).name for test in review["payload"]["tests"]) for review in reviews],
                         [["bench_table.timed.ts", "table.test.ts"]])
        (review,), (designer,) = reviews, design.logged("both")
        grounds = {key: prompts.text(key) for key in prompts.entries() if key.startswith("shared.test_grounds")}
        self.assertEqual([sorted(key for key, text in grounds.items() if text in told["prompt"]) for told in (designer, review)],
                         [["shared.test_grounds", "shared.test_grounds.node", "shared.test_grounds.vitest"]] * 2)
        # And it is told where the two files ran: under the leaf's own command.
        self.assertEqual(review["payload"]["test_environment"]["argv"], design.template["argv"])
        # And what a benchmark file of ES modules is for a reviewer, as the catalog has it.
        self.assertIn(prompts.text("test_reviewer.performance.node"), review["prompt"])

    def test_the_review_of_such_a_leaf_s_files_is_told_the_command_the_run_before_the_sessions_settled(self):
        # The project names its tests with testRegex, so the run before the sessions goes on with the leaf's own
        # Jest command with the pattern in that word: the leaf's designer is told that command, and the checks of
        # its files are made of it. Before, the review of those files was told, as where they ran, the command as
        # it came, which Jest refuses in this project. The review of the one command's files is told the settled
        # one (test_jest_design); this is the same for a command of a leaf's own, beside a pytest command.
        import test_jest_design as jest
        design = jest.JestLeafTests("test_the_review_of_jest_files_is_told_the_command_the_step_settled")
        design.setUp()
        self.addCleanup(design.doCleanups)
        (design.root / "jest.regex").write_text("testRegex\n")
        design.commit("the project's configuration")
        one = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"]}
        # The review itself is made (leaf_test_design._review); what stands in is its session, which accepts every
        # file. What that session is handed is kept as it is when the session is started: read after the design
        # ended, the entry would also hold what was written into it after the review had been asked.
        handed, session = [], leaf_test_design._run

        def run(role, tree, prompt, payload, *more, **named):
            if role != "test_reviewer":
                return session(role, tree, prompt, payload, *more, **named)
            handed.append(json.loads(json.dumps(payload)))
            return {"status": "completed", "result": {"verdicts": [
                {"path": test["path"], "accept": True, "reason": "read"} for test in payload["tests"]]}}
        with patch.object(leaf_test_design, "_run", run):
            accepted, rejected, failures, _ = design.design(
                "good", template=one, reviewer=fixture.REVIEWER, own={"extra": leaf_test_design._template(design.template)})
        self.assertEqual(([Path(test["path"]).name for test in accepted], rejected, failures), (["table.test.js"], [], []))
        command = [word.replace(accepted[0]["path"], "{test_file}") for word in accepted[0]["check"]["argv"]]
        self.assertEqual((command[6], "--testMatch" in command), ("--testRegex", False))
        # One review session, of the leaf's file, and it is handed that command as where the file ran.
        self.assertEqual([([test["path"] for test in payload["tests"]], payload["test_environment"]["argv"]) for payload in handed],
                         [([accepted[0]["path"]], command)])
        self.assertEqual(design.told()[0]["payload"]["test_environment"]["argv"], command)   # as its designer was

    def designed(self, files, pair, rounds=2):
        """design_tests in ``rounds`` rounds for the leaf ``extra`` alone, asked with the vitest stand-in as a command
        of its own beside a one command that runs pytest files (PerLeafDesignTests' repository; its designer writes
        ``files`` in every session), with ``pair`` as what the knockout of the leaf showed of each file
        (test_vitest_design's stand-in for the capture): (what the design returned, what each session was told)."""
        design = PerLeafDesignTests("test_without_a_command_of_its_own_the_typescript_leaf_is_asked_by_nobody")
        design.setUp()
        self.addCleanup(design.doCleanups)
        design.wrote({"extra": files})
        _, base, directory, identity = leaf_test_design._setup(design.root, "HEAD", design.state, "tests")
        tree = leaf_test_design._private_repository(design.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(design.base / "runner.py"), str(design.files), "{result_path}", str(design.log)]})

        def captured(tree, manifest, *arguments, **named):
            names = [check["name"] for check in manifest["checks"]]
            return {"validity": {"checks": dict.fromkeys(names, fixture.VALID), "matrix": {name: {"extra": pair} for name in names}}}
        with patch.object(leaf_test_design, "_captured", captured), patch.object(leaf_test_design, "_leaving", return_value={}):
            found = leaf_test_design.design_tests(
                tree, base, plan_capabilities(tree, design.manifest, excluded=[]), ["extra"], validate_policy(POLICY),
                leaf_test_design._template(design.pytest), directory, identity, runner, None, rounds, time.time() + 3000,
                gpu=False, own={"extra": leaf_test_design._template(design.template)})
        return found, design.told()

    def test_such_a_leaf_whose_file_lost_its_cases_for_a_call_of_its_own_is_asked_again_and_not_given_up(self):
        # What the wording by the file decides in a whole design. A vitest file that calls the leaf in the callback
        # of a describe loses its cases under the knockout, which for a leaf with one file reads as a leaf that
        # breaks importing. Read by the one command (pytest's), the calls of the file were never looked at: the
        # leaf was given up (knockout_breaks_import) and no round asked it again. It is told the call and asked
        # again, as the leaf of a design of vitest files with the same file is (test_vitest_design).
        (accepted, rejected, failures, _), told = self.designed({"table.test.ts": fixture.FILES["late"]["table.test.ts"]},
                                                                fixture.BROKEN)
        refused = ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % "TABLE.rows"]
        self.assertEqual((accepted, rejected[0]["reasons"][:2]), ([], refused))
        self.assertEqual([item for item in failures if item["status"] == "knockout_breaks_import"], [])
        self.assertEqual([entry["payload"]["leaf"]["id"] for entry in told], ["extra", "extra"])
        self.assertEqual([item["reasons"][:2] for item in told[1]["payload"]["feedback"] if "path" in item], [refused])

    def test_such_a_leaf_whose_files_kill_only_by_cases_that_expect_an_error_is_asked_once_more_with_the_note(self):
        # The other decision. An accepted file whose every case that the knockout made fail expects an error would
        # not notice a wrong result, so its leaf is asked once more for a case that returns a value. Read with
        # Python's reader, no test function was found in a vitest file: the file of such a leaf was never marked,
        # and its leaf was asked no more.
        only = ('import { describe, expect, test } from "vitest";\nimport { TABLE } from "../../../src/extra.js";\n\n'
                'describe("table", () => {\n  test("refuses", () => { expect(() => TABLE.rows(1)).toThrow(TypeError); });\n});\n')
        killed = {**self.KILLED, "failed_cases": [FOLDER + "extra/refuses.test.ts::table > refuses"]}
        (accepted, _, failures, _), told = self.designed({"refuses.test.ts": only}, killed)
        self.assertEqual(({Path(test["path"]).name for test in accepted}, failures), ({"refuses.test.ts"}, []))
        self.assertEqual([entry["payload"]["feedback"] for entry in told],
                         [[], [{"reasons": list(leaf_test_design.ES_ERROR_CASES)}]])  # one more session, with the note
        self.assertFalse(any(leaf_test_design.ERRORS_ONLY in test for test in accepted))  # the mark is the rounds' alone


class CommandTests(unittest.TestCase):
    """What a job asks of its plan: which leaves have a command of their own, and what follows for its rules."""
    NODE_CHECK, TEMPLATE = fixture.VitestRuleTests.NODE_CHECK, fixture.VitestRuleTests.TEMPLATE
    PYTEST = {"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["py"]}
    LEAVES = (("py", ["pkg/a.py"]), ("ts", ["src/a.ts"]), ("web", ["src/b.tsx"]))
    # A leaf of TypeScript source with one generator script of Python: less than a tenth of its files.
    SCRIPTED = (("ts", ["src/m%d.ts" % number for number in range(11)] + ["src/gen.py"]),)

    def plan(self, checks, leaves=LEAVES):
        return {"selection": {"kept": ["app", *(name for name, _ in leaves)]},
                "checks": {"retained": [{"name": check["name"]} for check in checks]},
                "capabilities": [{"id": "app", "files": []}, *({"id": name, "parent": "app", "files": list(files)}
                                                              for name, files in leaves)],
                "manifest": {"checks": list(checks)}}

    def test_a_typescript_leaf_has_its_runner_s_command_where_the_one_command_is_pytest_s_or_missing(self):
        both = self.plan([self.PYTEST, self.NODE_CHECK])
        self.assertEqual(execution._test_template(both)["argv"][:3], ["python", "-m", "pytest"])  # the one command, as before
        self.assertEqual(execution._own_templates(both), {"ts": self.TEMPLATE, "web": self.TEMPLATE})
        # No pytest check: the one command is missing, as it always was for a selection with Python, and the
        # TypeScript leaves have theirs.
        alone = self.plan([self.NODE_CHECK])
        self.assertIsNone(execution._test_template(alone))
        self.assertEqual(sorted(execution._own_templates(alone)), ["ts", "web"])
        # Nothing where no retained check starts the runner (a check of the manifest that this selection does not
        # retain is none), and where the one command is that runner's already.
        self.assertEqual(execution._own_templates(self.plan([self.PYTEST])), {})
        left_out = self.plan([self.PYTEST, self.NODE_CHECK])
        left_out["checks"]["retained"] = [{"name": self.PYTEST["name"]}]
        self.assertEqual(execution._own_templates(left_out), {})
        self.assertEqual(execution._own_templates(self.plan([self.NODE_CHECK], self.LEAVES[1:])), {})
        self.assertEqual(execution._own_templates(both, {"test_template": self.TEMPLATE}), {})
        # A selection without Python source has one command, also where its owner gave one of another runner: the
        # leaves that command does not ask are asked by nobody, as before.
        node = self.plan([self.NODE_CHECK], self.LEAVES[1:])
        for owned in ({"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]},
                      {"argv": ["npx", "mocha", "{test_file}", "{junit_path}"]}):
            self.assertEqual(execution._own_templates(node, {"test_template": owned}), {})
            self.assertEqual(execution._asked_by_design(node, {"test_template": owned}), frozenset())
        # A plan that is not whole is read as before.
        self.assertEqual(execution._own_templates({"checks": {"retained": []}, "manifest": {"checks": []}}), {})

    def test_a_typescript_leaf_with_a_python_script_is_asked_as_a_typescript_leaf(self):
        # One Python file made the selection a Python one: no vitest command, and a Submit that asked for pytest's.
        plan = self.plan([self.NODE_CHECK], self.SCRIPTED)
        self.assertIsNone(execution._test_template(plan))
        self.assertEqual(execution._own_templates(plan), {"ts": self.TEMPLATE})
        self.assertEqual(execution._asked_by_design(plan), frozenset({"ts"}))
        config = {"runner_argv": [sys.executable, "runner.py"]}
        session = validate_policy({**POLICY, "runner_argv": [sys.executable, "designer.py", "{result_path}"]})
        self.assertIsNone(execution._unconfigured_leaf_steps(config, plan, session))
        self.assertIn("the test designers have no runner", execution._unconfigured_leaf_steps(config, plan, validate_policy(POLICY)))
        self.assertEqual(execution_readiness._undesigned(plan, None), [])
        # With the owner's command for vitest the one command would not ask it (it holds a Python file): its own does.
        owned = {"test_template": self.TEMPLATE}
        self.assertEqual(execution._own_templates(plan, owned), {"ts": self.TEMPLATE})
        self.assertEqual(execution._asked_by_design(plan, owned), frozenset({"ts"}))
        # A leaf that is as much Python as TypeScript stays a Python leaf, as it always was.
        half = self.plan([self.NODE_CHECK], (("core", ["pkg/core.py", "src/core.ts"]),))
        self.assertEqual(execution._own_templates(half), {})
        self.assertIn("nothing says how to run one designed test file", execution._unconfigured_leaf_steps(config, half, session))

    def test_the_design_asks_the_leaves_of_both_languages_and_the_note_names_none(self):
        both = self.plan([self.PYTEST, self.NODE_CHECK])
        self.assertEqual(execution._asked_by_design(both), frozenset({"py", "ts", "web"}))
        self.assertEqual(execution_readiness._undesigned(both, None), [])
        # With a pytest check alone the TypeScript leaves are asked by nobody, and the note says so, as before.
        note, = execution_readiness._undesigned(self.plan([self.PYTEST]), None)
        self.assertEqual((sorted(execution._asked_by_design(self.plan([self.PYTEST]))), note["capabilities"]), (["py"], ["ts", "web"]))
        # With the runner's check alone the Python leaf waits for its command: the Submit is refused for it, and
        # the sentence of a design step says which capabilities it is about.
        alone = self.plan([self.NODE_CHECK])
        session = validate_policy({**POLICY, "runner_argv": [sys.executable, "designer.py", "{result_path}"]})
        self.assertEqual(execution._asked_by_design(alone), frozenset({"ts", "web"}))
        self.assertIn("nothing says how to run one designed test file",
                      execution._unconfigured_leaf_steps({"runner_argv": [sys.executable, "runner.py"]}, alone, session))
        self.assertEqual(execution._no_test_template(alone),
                         execution._NO_TEMPLATE_BESIDE % "No retained pytest check shows how to run one test file")

    def test_scenario_files_are_left_to_design_for_the_python_leaves_alone(self):
        launched = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        plan = {**self.plan([self.PYTEST, self.NODE_CHECK]), "git_head": "0" * 40}
        plan["manifest"]["knowledge"] = {}
        config = {"check_validation": validate_policy({**POLICY, "scenarios": "all", "test_template": launched})}
        baseline = {"leaf_coverage": {"missing": [], "valid": ["py", "ts", "web"]}}
        with tempfile.TemporaryDirectory() as job:
            self.assertEqual(freeze.undesigned(config, Path(job), plan, baseline), ([], {}, ["py"]))


class DesignStepTests(unittest.TestCase):
    """The job's design step: what it hands the design, with a stand-in for the design itself."""
    NODE_CHECK, TEMPLATE, PYTEST = CommandTests.NODE_CHECK, CommandTests.TEMPLATE, CommandTests.PYTEST

    def step(self, checks, missing=("py", "ts"), leaves=CommandTests.LEAVES[:2], installed=True):
        """(What the design was handed, or None where it was not called; the call's record; the events' texts
        and codes.)"""
        plan = {**CommandTests.plan(self, checks, leaves), "git_head": "0" * 40}
        plan["manifest"]["knowledge"] = {}
        baseline = {"leaf_coverage": {"missing": list(missing), "why_missing": {leaf: ["no_check"] for leaf in missing}}}
        seen, call = {}, {}

        def designed(*arguments, **options):
            seen.update(targets=list(arguments[3]), template=arguments[5], own=options.get("own"),
                        compiled=options.get("compiled"))
            return [], [], [], None
        with tempfile.TemporaryDirectory() as base:
            if installed:  # the runner the project's check names, where the command for a designed file looks for it
                (Path(base) / "node_modules/vitest").mkdir(parents=True)
                (Path(base) / "node_modules/vitest/vitest.mjs").write_text("")
            config = {"check_validation": validate_policy({"budget_seconds": 60}), "runner_argv": ["codex"],
                      "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000}
            with patch.object(execution, "_event") as said, patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_validity._lend_built"), \
                    patch("nanolize.leaf_test_design.design_tests", side_effect=designed):
                try:
                    execution._freeze_designed_tests(config, plan, baseline, Path(base), Path(base), call=call)
                except Exception:  # what follows the design with a stand-in tree is not what is shown here
                    pass
        events = [(item.args[2], tuple(item.kwargs.get("event_codes") or ())) for item in said.call_args_list]
        return (seen or None), call, events

    def test_the_design_is_handed_the_one_command_and_each_typescript_leaf_s_own(self):
        seen, call, events = self.step([self.PYTEST, self.NODE_CHECK])
        self.assertEqual((seen["targets"], seen["own"], seen["compiled"]), (["py", "ts"], {"ts": self.TEMPLATE}, None))
        self.assertEqual(seen["template"]["argv"], ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"])
        # A job of one language hands it nothing of the kind.
        seen, call, events = self.step([self.PYTEST], missing=("py",), leaves=CommandTests.LEAVES[:1])
        self.assertEqual((seen["targets"], seen["own"]), (["py"], None))

    def test_without_the_one_command_the_step_goes_on_for_the_leaves_with_their_own(self):
        seen, call, events = self.step([self.NODE_CHECK])
        self.assertEqual((seen["targets"], seen["template"], seen["own"]), (["ts"], None, {"ts": self.TEMPLATE}))
        self.assertNotIn("reason", call)
        said = [text for text, codes in events if codes == ("leaves_designed_with_their_own_command",)]
        self.assertEqual(len(said), 1, events)
        self.assertIn("The 1 target leaves that have a command of their own language are asked", said[0])
        self.assertIn("the 1 other targets get no designer in this call", said[0])
        self.assertTrue(any(text.startswith(execution._NO_TEMPLATE_BESIDE % "No retained pytest check shows how to run one "
                                            "test file") for text, _ in events), events)
        # A step whose targets all have their own command says nothing of a missing command.
        seen, call, events = self.step([self.NODE_CHECK], missing=("ts",))
        self.assertEqual((seen["targets"], seen["template"], [text for text, _ in events if "test_template" in text]),
                         (["ts"], None, []))
        # And one none of whose targets has ends as it always did.
        seen, call, events = self.step([self.NODE_CHECK], missing=("py",))
        self.assertEqual((seen, call["reason"]), (None, "no_test_template"))
        self.assertTrue(any("gave no check_validation test_template; leaves without a valid test stay gaps" in text
                            for text, _ in events))

    def test_a_runner_that_is_not_installed_gives_no_leaf_a_command_of_its_own(self):
        seen, call, events = self.step([self.PYTEST, self.NODE_CHECK], installed=False)
        self.assertEqual((seen["targets"], seen["own"]), (["py", "ts"], None))  # the leaf is then what it was: asked by nobody
        absent = [text for text, codes in events if codes == (leaf_test_design.RUNNER_ABSENT,)]
        self.assertEqual(len(absent), 1, events)
        self.assertIn("starts vitest at node_modules/vitest/vitest.mjs, and no such file is there", absent[0])


if __name__ == "__main__":
    unittest.main()
