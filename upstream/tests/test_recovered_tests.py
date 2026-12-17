# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""recovered_tests: a conversion takes a left-out check apart by test function. The tests that use
the external contract alone come back into the acceptance in a test file of their own; the others
are listed with where they went and why."""
import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import (capabilities, cli, cli_workflow, execution, execution_readiness, failure_digest, graph_contract,
                      leaf_assignment, original_checks, recovered_tests)
from nanolize import repository as repository_module
from nanolize.job_tools import contract as job_contract

# A small project laid out like tqdm: one package, its tests in tests/tests_*.py beside a conftest.py.
STD = '''class Meter:
    _instances = []

    def __init__(self, total=None):
        self.total, self.n = total, 0
        Meter._instances.append(self)

    def update(self, n=1):
        self.n += n
        return self.n

    def close(self):
        if self in Meter._instances:
            Meter._instances.remove(self)


def format_interval(seconds):
    sign = "-" if seconds < 0 else ""
    minutes, seconds = divmod(abs(int(seconds)), 60)
    return f"{sign}{minutes:02d}:{seconds:02d}"
'''
PROJECT = {
    "meter/__init__.py": ('from .std import Meter, format_interval\nfrom .cli import main\n\n'
                          '__all__ = ["Meter", "format_interval", "main"]\n'),
    "meter/std.py": STD,
    "meter/cli.py": 'def main(argv):\n    return " ".join(argv).upper()\n',
    "meter/_util.py": "def _pad(text, width):\n    return text.ljust(width)\n",
    "tests/conftest.py": ("import pytest\n\n\n@pytest.fixture\ndef total():\n    return 3\n"),
    "tests/tests_cli.py": "from meter import main\n\n\ndef test_main():\n    assert main(['a']) == 'A'\n",
}
TESTS = '''import os
import pytest
from meter import Meter, format_interval
from meter import main
from meter._util import _pad

LIMIT = 3
UNUSED = os.sep


def make(total=LIMIT):
    return Meter(total)


@pytest.fixture
def meter(total):
    made = make(total)
    yield made
    made.close()


@pytest.fixture
def instances():
    return Meter._instances


# The interval is written as minutes and seconds.
def test_format_interval():
    assert format_interval(61) == "01:01"
    assert format_interval(-1) == "-00:01"


@pytest.mark.parametrize("step, expected", [(1, 1), (2, 2)])
def test_update(meter, step, expected):
    assert meter.update(step) == expected


def test_instances(instances):
    assert instances == []


def test_close_forgets(meter):
    meter.close()
    assert meter not in Meter._instances


def test_pad():
    assert _pad("a", 2) == "a "


def test_nothing():
    """Reserved."""


def test_main_shouts():
    assert main(["a"]) == "A"


class TestTotals:
    """Totals of a meter."""

    def setup_method(self):
        self.meter = make(5)

    def teardown_method(self):
        self.meter.close()

    def total(self):
        return self.meter.total

    def count(self):
        return len(Meter._instances)

    def test_total(self):
        assert self.total() == 5

    def test_count(self):
        assert self.count() == 1
'''
MANIFEST = {"schema_version": 1, "name": "Meter", "goal": "Count progress.", "capabilities": [
    {"id": "app", "label": "Application", "required": True},
    {"id": "core", "label": "Counting", "parent": "app", "required": True, "description": "Counts steps.",
     "paths": ["meter/std.py", "meter/__init__.py"]},
    {"id": "cli", "label": "Command", "parent": "app", "description": "Shouts its arguments.", "paths": ["meter/cli.py"],
     "depends_on": ["core"]},
    {"id": "util", "label": "Padding", "parent": "app", "description": "Pads text.", "paths": ["meter/_util.py"]}],
    "checks": [
        {"name": "meter tests", "argv": [sys.executable, "-m", "pytest", "-q", "tests/tests_meter.py"],
         "capabilities": ["core"], "timeout": 120, "inputs": ["tests", "tests/conftest.py", "meter"]},
        {"name": "cli tests", "argv": [sys.executable, "-m", "pytest", "tests/tests_cli.py"], "capabilities": ["cli"]}]}
CORE, COMMAND = "tests/test_nanolize_recovered_tests_meter_2.py", "tests/test_nanolize_recovered_tests_meter_1.py"


INPUT = "nanolize/input-0a1b2c3d"  # an input branch, as input_branch.open_input names one


def repository(base, files, identity=True, branch=INPUT):
    """A committed repository of ``files``; with ``identity``, one whose owner Git knows (the
    repository's own user.name and user.email), whatever the account that runs the tests has.
    It is checked out on ``branch``: an input branch unless a test says otherwise, since a
    conversion writes and commits recovered test files there and nowhere else (the worktree a
    host converts in is on one)."""
    root = Path(base) / "repo"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for argv in (["init", "-q", "--initial-branch=" + branch], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"],
                 *([["config", "user.name", "Owner"], ["config", "user.email", "owner@example.test"]] if identity else [])):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
    return root


def pytest_run(root, path):
    """Whether pytest passes the file ``path`` in ``root``, and what it printed."""
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", path], cwd=root,
                            capture_output=True, text=True, timeout=300,
                            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    return result.returncode == 0, result.stdout + result.stderr


class Scene(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def converted(self, files=None, manifest=MANIFEST, **options):
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS, **(files or {})})
        return graph_contract.convert(self.root, manifest, **options)


class ModuleTests(unittest.TestCase):
    def test_the_tests_of_a_file_are_those_the_snapshot_counts(self):
        text = ("import unittest, pytest\n\n\ndef test_a():\n    pass\n\n\n@pytest.fixture\ndef test_data():\n    return 1\n\n\n"
                "async def test_b():\n    pass\n\n\nclass TestC:\n    def test_d(self):\n        pass\n\n    def helper(self):\n"
                "        pass\n\n\nclass Cases(unittest.TestCase):\n    def test_e(self):\n        pass\n\n\n"
                "class Mixin:\n    def test_f(self):\n        pass\n")
        from nanolize.repository import pytest_naming, pytest_tests
        with tempfile.TemporaryDirectory() as base:
            listed = [name for name, _, _ in pytest_tests(ast.parse(text), pytest_naming(base))]
        found = [name for name, _, _ in recovered_tests.Module(text).tests]
        self.assertEqual(found, ["test_a", "test_b", "TestC::test_d", "Cases::test_e"])
        # The snapshot's count names the same tests, but for a fixture named like one, which is no test.
        self.assertEqual([name for name in listed if name != "test_data"], found)

    def test_a_test_is_written_with_what_it_needs_of_its_file_and_nothing_else(self):
        module = recovered_tests.Module(TESTS)
        tests = {name: (name, part, member) for name, part, member in module.tests}
        text, _ = module.render(module.closure([tests["test_update"]]))
        self.assertEqual(text, '''import pytest
from meter import Meter

LIMIT = 3


def make(total=LIMIT):
    return Meter(total)


@pytest.fixture
def meter(total):
    made = make(total)
    yield made
    made.close()


@pytest.mark.parametrize("step, expected", [(1, 1), (2, 2)])
def test_update(meter, step, expected):
    assert meter.update(step) == expected
''')
        # The comment above a function goes with it, and an import keeps the names that are used.
        text, _ = module.render(module.closure([tests["test_format_interval"]]))
        self.assertEqual(text, '''from meter import format_interval


# The interval is written as minutes and seconds.
def test_format_interval():
    assert format_interval(61) == "01:01"
    assert format_interval(-1) == "-00:01"
''')

    def test_a_method_of_a_test_class_comes_with_its_setup_and_the_helpers_it_names(self):
        module = recovered_tests.Module(TESTS)
        tests = {name: (name, part, member) for name, part, member in module.tests}
        text, _ = module.render(module.closure([tests["TestTotals::test_total"]]))
        self.assertIn("    def setup_method(self):", text)
        self.assertIn("    def teardown_method(self):", text)
        self.assertIn('    """Totals of a meter."""', text)
        self.assertIn("    def total(self):", text)
        self.assertNotIn("def count", text)
        self.assertNotIn("test_count", text)
        self.assertNotIn("_instances", text)
        ast.parse(text)

    def test_fixtures_are_taken_by_parameter_by_name_in_a_string_and_when_they_are_autouse(self):
        text = ("import pytest\n\n\n@pytest.fixture(autouse=True)\ndef always():\n    yield\n\n\n"
                "@pytest.fixture(name='db')\ndef _database():\n    return {}\n\n\n@pytest.fixture\ndef unused():\n    return 1\n\n\n"
                "@pytest.fixture\ndef other(db):\n    return db\n\n\n@pytest.mark.usefixtures('other')\ndef test_a():\n    pass\n\n\n"
                "class TestB:\n    @pytest.fixture\n    def local(self):\n        return 1\n\n    @pytest.fixture\n"
                "    def spare(self):\n        return 2\n\n    def test_c(self, local):\n        assert local\n")
        module = recovered_tests.Module(text)
        first, _ = module.render(module.closure([module.tests[0]]))
        for name in ("def always", "def _database", "def other", "def test_a"):
            self.assertIn(name, first)
        for name in ("def unused", "class TestB"):
            self.assertNotIn(name, first)
        second, _ = module.render(module.closure([module.tests[1]]))
        for name in ("def always", "def local", "def test_c"):
            self.assertIn(name, second)
        for name in ("def spare", "def test_a", "def other", "def _database"):
            self.assertNotIn(name, second)

    def test_a_class_that_is_no_test_class_stands_whole(self):
        text = ("from meter import Meter\n\n\nclass Loud(Meter):\n    seen = []\n\n    def update(self, n=1):\n"
                "        Loud.seen.append(n)\n        return super().update(n)\n\n\ndef test_a():\n    Loud().update()\n"
                "    assert Loud.seen == [1]\n")
        module = recovered_tests.Module(text)
        self.assertEqual(module.render(module.closure(module.tests))[0], text)

    def test_the_file_without_its_other_tests_keeps_everything_else(self):
        module = recovered_tests.Module(TESTS)
        kept = [test for test in module.tests if test[0] in {"test_format_interval", "TestTotals::test_total"}]
        text, origin = module.render(module.closure(kept, whole=True))
        for name in ("UNUSED = os.sep", "def instances", "def count", "from meter._util import _pad", "def test_total"):
            self.assertIn(name, text)
        for name in ("def test_update", "def test_count", "def test_pad"):
            self.assertNotIn(name, text)
        self.assertEqual(len(origin), len(text.splitlines()))
        ast.parse(text)

    def test_what_a_file_reads_of_the_project_is_read_as_python_scopes_names(self):
        # A local variable called like a name the file imports was read as that import (the names were
        # looked up without regard to scope), and a test that only made a path of its own was a test
        # of the capability that owns the import.
        tree = ast.parse("from meter import main, Meter\ntry:\n    from meter import format_interval\n"
                         "except ImportError:\n    format_interval = None\n\n\n"
                         "def test_a(tmp_path):\n    main = tmp_path / 'x'\n    assert main.name and format_interval(1)\n\n\n"
                         "def test_b(Meter):\n    assert Meter.total and [main for main in ()] == []\n\n\n"
                         "def test_c():\n    assert main(['a'])\n")
        # test_c reads the import; a name bound again at the file's top may still be it (an import with a fallback).
        self.assertEqual(recovered_tests.references(tree, {"meter"}), {"meter.main", "meter.format_interval"})
        self.assertEqual(recovered_tests.references(ast.parse("from meter import main\n\n\ndef test_a(tmp_path):\n"
                                                              "    main = tmp_path / 'x'\n    assert main.name\n"), {"meter"}), set())

    def test_a_class_whose_tests_are_all_left_out_still_parses(self):
        text = "class TestA:\n    def test_a(self):\n        pass\n\n\ndef test_b():\n    pass\n"
        module = recovered_tests.Module(text)
        written, _ = module.render(module.closure([module.tests[1]], whole=True))
        self.assertEqual(written, "class TestA:\n    pass\n\n\ndef test_b():\n    pass\n")


class ConversionTests(Scene):
    def test_the_public_tests_of_a_left_out_check_come_back_as_contract_checks_of_their_own(self):
        manifest, report = self.converted()
        self.assertEqual(list(report["checks_left_out"]), ["meter tests"])
        self.assertEqual(report["checks_split"], {"meter tests": {
            "kept": 0, "recovered": 4, "migrate": 2, "internal": 2, "not_behavior": 1,
            "checks": ["recovered-tests_meter-1", "recovered-tests_meter-2"]}})
        checks = {check["name"]: check for check in manifest["checks"]}
        self.assertEqual(sorted(checks), ["cli tests", "recovered-tests_meter-1", "recovered-tests_meter-2"])
        core = checks["recovered-tests_meter-2"]
        # Bound to the written file and to the one file the left-out check declared, not to the directories it named.
        self.assertEqual(core, {"timeout": 120, "name": "recovered-tests_meter-2", "compare": "exit", "role": "contract",
                                "argv": [sys.executable, "-m", "pytest", "-q", CORE], "capabilities": ["core"],
                                "test_nodes": [CORE], "inputs": ["tests/conftest.py", CORE]})
        self.assertEqual(report["checks_recovered"]["recovered-tests_meter-2"],
                         {"file": CORE, "from": "tests/tests_meter.py", "capabilities": ["core"], "tests": 3})
        self.assertEqual(report["recovered_files"]["written"], [COMMAND, CORE])
        self.assertEqual(report["recovered_files"]["commit"], [COMMAND, CORE])
        self.assertEqual(report["recovered_files"]["command"],
                         f"git add -- {COMMAND} {CORE} && git commit -m 'Add the test files nanolize recovered' -- "
                         f"{COMMAND} {CORE}")
        self.assertEqual(report["recovered_files"]["commit_identity"], "owner")
        text = (self.root / CORE).read_text()
        self.assertEqual(recovered_tests.written_from(text), "tests/tests_meter.py")
        self.assertTrue(text.startswith("# Generated by nanolize contract-propose from tests/tests_meter.py. Do not edit.\n"))
        for name in ("def test_format_interval", "def test_update", "def test_total", "def setup_method"):
            self.assertIn(name, text)
        for name in ("_instances", "_pad", "test_main_shouts", "test_nothing", "def count"):
            self.assertNotIn(name, text)
        # The written file is clean by the definition the freeze audit judges it by.
        tops, external = {"meter"}, graph_contract.names(manifest)
        self.assertEqual(graph_contract.private_structure(ast.parse(text), tops, external), {})
        self.assertEqual(graph_contract.outside(graph_contract.uses(text, tops), external), [])
        # No private name entered the contract for a recovered test.
        self.assertFalse([entry for node in manifest["capabilities"] for entry in node.get("interface", [])
                          if "_instances" in entry or "_pad" in entry])
        self.assertTrue(any("taken apart by test function" in item for item in report["limitations"]))

    def test_every_test_of_a_split_check_has_a_disposition_and_the_others_a_reason(self):
        manifest, report = self.converted()
        record = next(item for item in manifest["original_checks"] if item["name"] == "meter tests")
        # The record of what left says the check was taken apart, and holds its tests in the file's order.
        self.assertEqual((record["left_out"], record["files"], [test["id"].split("::", 1)[1] for test in record["tests"]]),
                         ("split", ["tests/tests_meter.py"], [
                             "test_format_interval", "test_update", "test_instances", "test_close_forgets", "test_pad",
                             "test_nothing", "test_main_shouts", "TestTotals::test_total", "TestTotals::test_count"]))
        tests = recorded(manifest)
        self.assertEqual(sorted(name for name, test in tests.items() if test["disposition"] == "migrate"),
                         ["TestTotals::test_count", "test_close_forgets"])
        self.assertEqual(tests["test_close_forgets"], {
            "id": "tests/tests_meter.py::test_close_forgets", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, reads the private attribute meter.Meter._instances "
                      "off a name it imported.",
            "names": ["meter.Meter._instances"], "capabilities": ["core"]})
        self.assertEqual(tests["test_update"], {"id": "tests/tests_meter.py::test_update", "coupled": False,
                                                "disposition": "recovered", "check": "recovered-tests_meter-2",
                                                "capabilities": ["core"]})
        self.assertEqual(tests["test_main_shouts"]["check"], "recovered-tests_meter-1")
        # What the record counts as public is what runs again: the four recovered tests.
        self.assertEqual(report["original_checks"], {"checks": 1, "tests": 9, "public_tests": 4})
        # The manifest plans with its record, and a job starts with those tests kept by their checks.
        plan = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        started = original_checks.outcome(plan["manifest"]["original_checks"], plan["selection"]["kept"])
        self.assertEqual({key: started["summary"][key] for key in ("tests", "kept", "excluded", "unverified")},
                         {"tests": 9, "kept": 4, "excluded": 3, "unverified": 2})

    def test_a_test_goes_to_the_capabilities_whose_public_names_it_calls(self):
        manifest, report = self.converted()
        checks = {check["name"]: check for check in manifest["checks"]}
        # The command's test: of the command alone. Its capability depends on the core, which
        # every selection that holds the command holds, so the check does not declare both.
        self.assertEqual(checks["recovered-tests_meter-1"]["capabilities"], ["cli"])
        self.assertIn("def test_main_shouts", (self.root / COMMAND).read_text())
        self.assertNotIn("format_interval", (self.root / COMMAND).read_text())
        # A selection without the command retires its recovered check and keeps the other: nothing
        # of the command's behavior is pulled in, and no check is left needing an adaptation.
        plan = capabilities.plan_capabilities(self.root, manifest, excluded=["cli"])
        groups = {group: sorted(check["name"] for check in plan["checks"][group])
                  for group in ("retained", "retired", "needs_adaptation")}
        self.assertEqual(groups, {"retained": ["recovered-tests_meter-2"], "needs_adaptation": [],
                                  "retired": ["cli tests", "recovered-tests_meter-1"]})

    def test_a_recovered_check_of_two_capabilities_leaves_with_either_and_stops_no_job(self):
        # A test that uses two optional capabilities of which neither needs the other declares both. A
        # selection that keeps one of them retires that check: nobody wrote it, so nobody could adapt
        # it, and as a mixed check it would be refused at submission, or left as a gap by a job that
        # audits, for a check its owner never asked for. The owner's own check of both still asks.
        files = {"meter/extra.py": "def shout(text):\n    return text + '!'\n",
                 "meter/__init__.py": PROJECT["meter/__init__.py"].replace(
                     '"main"]', '"main", "shout"]') + "from .extra import shout\n",
                 "tests/tests_meter.py": TESTS.replace("from meter import main\n", "from meter import main, shout\n")
                 + "\n\ndef test_main_and_shout():\n    assert shout(main(['a'])) == 'A!'\n"}
        manifest = {**MANIFEST, "capabilities": [*MANIFEST["capabilities"], {
            "id": "extra", "label": "Shouting", "parent": "app", "description": "Adds an exclamation mark.",
            "paths": ["meter/extra.py"]}], "checks": [*MANIFEST["checks"], {
                "name": "both", "argv": [sys.executable, "-m", "pytest", "tests/tests_cli.py"], "capabilities": ["cli", "extra"]}]}
        result, report = self.converted(files, manifest=manifest)
        made = {name: item["capabilities"] for name, item in report["checks_recovered"].items()}
        self.assertEqual(made, {"recovered-tests_meter-1": ["cli"], "recovered-tests_meter-2": ["cli", "extra"],
                                "recovered-tests_meter-3": ["core"]})
        self.assertEqual(recorded(result)["test_main_and_shout"]["check"], "recovered-tests_meter-2")
        plan = capabilities.plan_capabilities(self.root, result, excluded=["extra"])
        groups = {group: sorted(check["name"] for check in plan["checks"][group])
                  for group in ("retained", "retired", "needs_adaptation")}
        self.assertEqual(groups, {"retained": ["cli tests", "recovered-tests_meter-1", "recovered-tests_meter-3"],
                                  "retired": ["recovered-tests_meter-2"], "needs_adaptation": ["both"]})
        audit = execution_readiness.audit_execution_readiness(self.root, plan)
        self.assertEqual([(issue["code"], issue.get("check")) for issue in audit["issues"]
                          if issue["code"] == "mixed_check_needs_adaptation"], [("mixed_check_needs_adaptation", "both")])
        self.assertIn("recovered-tests_meter-2", audit["coverage"]["retired_checks"])
        # With every capability selected the check runs like the others.
        whole = capabilities.plan_capabilities(self.root, result, excluded=[])
        self.assertIn("recovered-tests_meter-2", [check["name"] for check in whole["checks"]["retained"]])

    def test_what_a_test_reads_beyond_the_contract_alone_is_internal_and_an_empty_test_is_no_behavior_test(self):
        split = recorded(self.converted()[0])
        self.assertEqual((split["test_pad"]["disposition"], split["test_pad"]["names"]), ("internal", ["meter._util._pad"]))
        self.assertEqual(split["test_instances"]["disposition"], "internal")
        self.assertEqual(split["test_nothing"], {"id": "tests/tests_meter.py::test_nothing", "coupled": False,
                                                 "disposition": "not_behavior", "reason": "The test holds no statement."})

    def test_converting_again_writes_the_same_bytes_and_a_changed_original_is_written_again(self):
        self.converted()
        first = (self.root / CORE).read_bytes()
        _, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovered_files"]["unchanged"], [COMMAND, CORE])
        self.assertEqual(report["recovered_files"]["written"] + report["recovered_files"]["changed"], [])
        self.assertEqual((self.root / CORE).read_bytes(), first)
        subprocess.run(report["recovered_files"]["command"], shell=True, cwd=self.root, check=True, capture_output=True,
                       env={"PATH": "/usr/bin:/bin", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test", "HOME": str(self.base)})
        _, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovered_files"]["commit"], [])  # committed as they stand: nothing to do
        self.assertNotIn("command", report["recovered_files"])
        # The original test changes (and is committed: a conversion takes apart what the commit holds): the
        # file written from it is written again, and has to be committed again.
        (self.root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n'))
        subprocess.run(["git", "commit", "-qm", "changed", "--", "tests/tests_meter.py"], cwd=self.root, check=True,
                       capture_output=True)
        _, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovered_files"]["changed"], [CORE])
        self.assertEqual(report["recovered_files"]["commit"], [CORE])
        self.assertEqual(report["recovered_files"]["branch"], INPUT)  # the branch that receives the commit
        self.assertIn('assert format_interval(0) == "00:00"', (self.root / CORE).read_text())

    def test_the_reported_command_commits_where_git_has_no_identity(self):
        # An account without a global user.name and user.email, in a fresh clone: "git commit" stopped with
        # "Author identity unknown" after "git add" had staged the file, and an agent that launches a run
        # unattended stood with a staged file and no instruction. Where Git has no identity for the
        # repository the reported command names one itself; the owner's is used wherever there is one.
        home = self.base / "home"
        home.mkdir()
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1"}
        root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS}, identity=False)

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=root, env=environment, capture_output=True, text=True)
        # No identity made up from the account's name and host either, whichever machine this runs on.
        self.assertEqual(git("config", "user.useConfigOnly", "true").returncode, 0)
        self.assertNotEqual(git("commit", "-q", "--allow-empty", "-m", "nobody").returncode, 0)
        with mock.patch.dict(os.environ, environment, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual(files["commit_identity"], "nanolize")
        self.assertEqual(files["command"],
                         f"git add -- {COMMAND} {CORE} && git -c user.name=nanolize -c user.email=nanolize@localhost "
                         f"commit -m 'Add the test files nanolize recovered' -- {COMMAND} {CORE}")
        done = subprocess.run(files["command"], shell=True, cwd=root, env=environment, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(git("log", "-1", "--format=%an <%ae>|%cn <%ce>|%s").stdout.strip(),
                         "nanolize <nanolize@localhost>|nanolize <nanolize@localhost>|Add the test files nanolize recovered")
        self.assertEqual(git("status", "--porcelain").stdout, "")
        with mock.patch.dict(os.environ, environment, clear=True):
            again = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((again["commit"], "command" in again, "commit_identity" in again), ([], False, False))
        # With an identity of the owner's, the commit is the owner's and the command names nobody.
        git("config", "user.name", "Owner")
        git("config", "user.email", "owner@example.test")
        (root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n'))
        self.assertEqual(git("commit", "-qm", "changed", "--", "tests/tests_meter.py").returncode, 0)
        with mock.patch.dict(os.environ, environment, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit_identity"], files["command"]), (
            "owner", f"git add -- {CORE} && git commit -m 'Add the test files nanolize recovered' -- {CORE}"))
        done = subprocess.run(files["command"], shell=True, cwd=root, env=environment, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(git("log", "-1", "--format=%an <%ae>").stdout.strip(), "Owner <owner@example.test>")

    def test_an_identity_git_would_compose_from_the_account_is_not_the_owners(self):
        # An account that sets no identity, on a machine where Git can make one up: from the account's name
        # and, here, the address the environment gives (on a host with a domain: <account>@<host>). Git
        # answered, so the report said the commit is the owner's, and the commit carried the names of the
        # account and the machine. Only an identity that is set is the owner's: asked with
        # user.useConfigOnly, Git has none here, and the command names nanolize's.
        home = self.base / "home"
        home.mkdir()
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1",
                       "EMAIL": "account@machine.example.test"}
        root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS}, identity=False)

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=root, env=environment, capture_output=True, text=True)
        composed = git("var", "GIT_AUTHOR_IDENT")
        if composed.returncode:  # an account without a name of its own: Git composes nothing, whatever is asked
            self.skipTest("Git composes no identity for this account: " + composed.stderr.strip()[:200])
        self.assertIn("<account@machine.example.test>", composed.stdout)
        self.assertNotEqual(git("-c", "user.useConfigOnly=true", "var", "GIT_AUTHOR_IDENT").returncode, 0)
        with mock.patch.dict(os.environ, environment, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit_identity"], files["commit_author"], files["commit_committer"]),
                         ("nanolize", "nanolize", "nanolize"))
        self.assertIn(" -c user.name=nanolize -c user.email=nanolize@localhost commit ", files["command"])
        done = subprocess.run(files["command"], shell=True, cwd=root, env=environment, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(git("log", "-1", "--format=%an <%ae>|%cn <%ce>").stdout.strip(),
                         "nanolize <nanolize@localhost>|nanolize <nanolize@localhost>")
        # An identity given in the environment is one its owner set: the commit is theirs, as before.
        (root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n'))
        named = {**environment, "GIT_AUTHOR_NAME": "Owner", "GIT_AUTHOR_EMAIL": "owner@example.test",
                 "GIT_COMMITTER_NAME": "Owner", "GIT_COMMITTER_EMAIL": "owner@example.test"}
        subprocess.run(["git", "commit", "-qm", "changed", "--", "tests/tests_meter.py"], cwd=root, env=named, check=True,
                       capture_output=True)
        with mock.patch.dict(os.environ, named, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit_identity"], " -c user.name" in files["command"]), ("owner", False))

    def test_git_is_asked_for_an_identity_that_is_set_and_one_it_composes_counts_as_none(self):
        # The same rule without a real account: Git as it answers on a machine where it can compose an identity
        # (the test above is skipped where it cannot). Asked plainly it answers with the composed one; told to
        # use only what is set (user.useConfigOnly) it has none, and with nanolize's given it answers that.
        asked = []

        def answering(root, *arguments, **options):
            asked.append(arguments)
            strict, given = "user.useConfigOnly=true" in arguments, "user.name=nanolize" in arguments
            if given:
                return subprocess.CompletedProcess(arguments, 0, b"nanolize <nanolize@localhost> 1700000000 +0000\n", b"")
            if strict:
                return subprocess.CompletedProcess(arguments, 128, b"", b"fatal: no email was given and auto-detection is disabled\n")
            return subprocess.CompletedProcess(arguments, 0, b"Account <account@machine.example.test> 1700000000 +0000\n", b"")
        with mock.patch("nanolize.repository.run_git", side_effect=answering):
            self.assertEqual(graph_contract._commit_identity(self.base), ("nanolize", "nanolize", True))
            said = graph_contract._commit_of(self.base, ["tests/test_x.py"], [])
        self.assertTrue(all("user.useConfigOnly=true" in arguments or "user.name=nanolize" in arguments for arguments in asked))
        self.assertEqual((said["commit_identity"], said["command"]), (
            "nanolize", "git add -- tests/test_x.py && git -c user.name=nanolize -c user.email=nanolize@localhost "
                        "commit -m 'Add the test files nanolize recovered' -- tests/test_x.py"))

    def test_a_written_file_that_a_hook_of_the_repository_formatted_stays_as_the_hook_left_it(self):
        # A hook that formats a file, sorts its imports or puts a notice above it when it is committed changes
        # the bytes the conversion wrote. Written again at every conversion, the file would be listed as changed
        # for ever (the hook changes it again); with the notice above the header it was refused as not its own.
        self.converted()
        written = (self.root / CORE).read_text()
        head, body = written.split("\n", 3)[:3], written.split("\n", 3)[3]
        self.assertTrue(body.startswith("import pytest\nfrom meter import Meter, format_interval\n"))
        formatted = ("# Copyright of the owner; a hook puts this line first.\n" + "\n".join(head) + "\n"
                     + body.replace("import pytest\nfrom meter import Meter, format_interval\n",
                                    "from meter import (\n    format_interval,\n    Meter,\n)\n\nimport pytest\n")
                     .replace('"01:01"', "'01:01'").replace("LIMIT = 3", "LIMIT    =  3  # aligned"))
        self.assertNotEqual(formatted, written)
        (self.root / CORE).write_text(formatted)
        subprocess.run(["git", "add", "--", CORE, COMMAND], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-qm", "as the hook left them"], cwd=self.root, check=True, capture_output=True)
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["unchanged"], files["changed"], files["commit"]), ([COMMAND, CORE], [], []))
        self.assertEqual((self.root / CORE).read_text(), formatted)
        passed, output = pytest_run(self.root, CORE)
        self.assertTrue(passed, output)
        # What is more than layout is written again: the original gained an assertion (and was committed).
        (self.root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n'))
        subprocess.run(["git", "commit", "-qm", "changed", "--", "tests/tests_meter.py"], cwd=self.root, check=True,
                       capture_output=True)
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["changed"], files["commit"]), ([CORE], [CORE]))
        self.assertTrue((self.root / CORE).read_text().startswith("# Generated by nanolize contract-propose from "))
        # A change of the original that is layout or comment alone leaves the written file as it is.
        (self.root / "tests/tests_meter.py").write_text((TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n')).replace('== "01:01"', '== "01:01"  # a minute'))
        subprocess.run(["git", "commit", "-qm", "a comment", "--", "tests/tests_meter.py"], cwd=self.root, check=True,
                       capture_output=True)
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["unchanged"], files["changed"]), ([COMMAND, CORE], []))

    def test_files_that_an_ignore_rule_matches_are_committed_all_the_same(self):
        # git status does not list an ignored file: the report had nothing to commit, the review was accepted,
        # and the job ran from a commit without the test files its recovered checks name.
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS,
                                           ".gitignore": "test_nanolize_recovered_*_2.py\n"})
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit"], files["ignored"]), ([COMMAND, CORE], [CORE]))
        self.assertEqual(files["command"],
                         f"git add --force -- {COMMAND} {CORE} && git commit -m 'Add the test files nanolize recovered' -- "
                         f"{COMMAND} {CORE}")
        done = subprocess.run(files["command"], shell=True, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        tracked = subprocess.run(["git", "ls-files"], cwd=self.root, capture_output=True, text=True).stdout.split()
        self.assertIn(CORE, tracked)
        again = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((again["commit"], "ignored" in again, "command" in again), ([], False, False))

    def test_a_review_is_refused_while_a_recovered_file_is_in_no_commit(self):
        # The report listed the ignored file and its command added it with --force, but nothing held anyone to
        # the command: committed without it, the checkout was clean as far as Git lists it, the review was
        # accepted, and the job would have run from a commit without the file its recovered check names.
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS,
                                           ".gitignore": "test_nanolize_recovered_*_2.py\n"})
        manifest, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovered_files"]["ignored"], [CORE])

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=self.root, capture_output=True, text=True)

        def review():
            return execution.ExecutionController(self.root, manifest, self.base / "state", strategy="fixed")
        # Nothing committed yet: the file Git lists as untracked is named with the other, and the command adds both.
        with self.assertRaises(ValueError) as refused:
            review()
        self.assertIn(f"git add --force -- {COMMAND} {CORE} && git commit -m 'Add the test files nanolize recovered' -- "
                      f"{COMMAND} {CORE}", str(refused.exception))
        # Committed as one would without the report: the ignored file stays behind and Git lists nothing.
        self.assertEqual(git("add", ".").returncode, 0)
        self.assertEqual(git("commit", "-qm", "the recovered tests").returncode, 0)
        self.assertEqual(git("status", "--porcelain").stdout, "")
        with self.assertRaises(ValueError) as refused:
            review()
        message = str(refused.exception)
        self.assertIn(CORE, message)
        self.assertNotIn(COMMAND, message)
        self.assertIn("recovered-tests_meter-2", message)
        self.assertIn("ignore rule", message)
        command = f"git add --force -- {CORE} && git commit -m 'Add the test files nanolize recovered' -- {CORE}"
        self.assertIn(command, message)
        done = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(review().root, self.root.resolve())
        # A file that is not there at all cannot be committed: the conversion is what writes it.
        self.assertEqual(git("rm", "-q", "--", COMMAND).returncode, 0)
        self.assertEqual(git("commit", "-qm", "removed").returncode, 0)
        with self.assertRaisesRegex(ValueError, COMMAND + ".*convert again"):
            review()
        # A manifest converted without recovery names no such check and is reviewed as before.
        plain, _ = graph_contract.convert(self.root, MANIFEST, recover=False)
        self.assertEqual(execution.ExecutionController(self.root, plain, self.base / "state", strategy="fixed").root,
                         self.root.resolve())

    def test_nothing_is_recovered_where_no_branch_is_checked_out(self):
        # The commit of the written files would belong to no branch: the owner would lose it with the next
        # checkout. The checks leave whole, as before there was a way to take them apart, and the report says why.
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        subprocess.run(["git", "checkout", "-q", "--detach"], cwd=self.root, check=True, capture_output=True)
        manifest, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovery_skipped"], graph_contract.NO_BRANCH)
        self.assertIn("detached HEAD", report["recovery_skipped"])
        self.assertEqual((report["checks_split"], report["checks_recovered"], [check["name"] for check in manifest["checks"]]),
                         ({}, {}, ["cli tests"]))
        self.assertEqual(report["recovered_files"], {"written": [], "changed": [], "unchanged": [], "commit": [], "stale": []})
        self.assertEqual(manifest["original_checks"][0]["left_out"], "private_structure")
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.root, capture_output=True,
                                        text=True).stdout, "")
        # With a branch checked out again, the same conversion recovers them; one that leaves nothing out skips nothing.
        subprocess.run(["git", "checkout", "-q", INPUT], cwd=self.root, check=True, capture_output=True)
        manifest, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual((report["checks_split"]["meter tests"]["recovered"], "recovery_skipped" in report), (4, False))

    def test_nothing_is_written_or_committed_on_a_branch_of_the_users(self):
        # Before: the conversion wrote the recovered files into whatever checkout it was given and reported a
        # command that committed them on the branch checked out there, the user's own. Nothing nanolize adds
        # before a job is committed on a branch of the user's: there the conversion writes nothing, leaves the
        # checks out whole and says where to convert (the run's input branch, in a worktree of its own).
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS}, branch="main")

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=self.root, capture_output=True, text=True)
        before = git("rev-parse", "HEAD").stdout
        manifest, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovery_skipped"], graph_contract.OWNER_BRANCH % "main")
        self.assertRegex(report["recovery_skipped"], r"checked out \(main\) is no input branch .*commits nothing on a "
                                                     r"branch of the owner's.*nanolize input-branch, MCP open_input_branch")
        self.assertEqual((report["checks_split"], report["checks_recovered"], [check["name"] for check in manifest["checks"]]),
                         ({}, {}, ["cli tests"]))
        self.assertEqual(report["recovered_files"], {"written": [], "changed": [], "unchanged": [], "commit": [], "stale": []})
        self.assertEqual((git("status", "--porcelain").stdout, git("rev-parse", "HEAD").stdout), ("", before))
        # In the input worktree the same conversion recovers them, and its command commits on the input branch.
        from nanolize import input_branch
        opened = input_branch.open_input(self.root, self.base / "state")
        tree = Path(opened["path"])
        manifest, report = graph_contract.convert(tree, MANIFEST)
        files = report["recovered_files"]
        self.assertEqual((report["checks_split"]["meter tests"]["recovered"], "recovery_skipped" in report, files["branch"],
                          files["commit"]), (4, False, opened["branch"], [COMMAND, CORE]))
        # The tool commits what the command would: exactly the listed files, on that branch.
        done = input_branch.commit_files(tree, files["commit"])
        self.assertEqual((done["committed"], done["commit_identity"]), ([COMMAND, CORE], "owner"))
        self.assertEqual(graph_contract.convert(tree, MANIFEST)[1]["recovered_files"]["commit"], [])
        self.assertEqual((git("status", "--porcelain").stdout, git("rev-parse", "main").stdout), ("", before))
        # A review of that manifest belongs in the worktree: on the user's branch it is refused with where to go,
        # and no command is named that would commit there.
        tracked = set(git("ls-files", "-z").stdout.split("\0"))
        with self.assertRaises(ValueError) as refused:
            graph_contract.require_recovered_files(self.root, manifest, tracked)
        self.assertRegex(str(refused.exception), "The checkout is on main, and the files a conversion recovers are "
                                                 "committed on the run's input branch alone: start the review with "
                                                 "the path of the input worktree")
        self.assertNotIn("git add", str(refused.exception))
        graph_contract.require_recovered_files(tree, manifest, {*tracked, COMMAND, CORE})
        # Once the user has merged the input branch, their branch holds the files as they would be written:
        # nothing is to be committed, so the tests are recovered there as anywhere.
        self.assertEqual(git("merge", "-q", "--ff-only", opened["branch"]).returncode, 0)
        merged = graph_contract.convert(self.root, MANIFEST)[1]
        self.assertEqual((merged["checks_split"]["meter tests"]["recovered"], "recovery_skipped" in merged,
                          merged["recovered_files"]["commit"]), (4, False, []))

    def test_a_commit_that_holds_the_recovered_files_needs_no_branch(self):
        # A tag, a CI checkout, `git worktree add --detach`: the commit holds the files of an earlier conversion.
        # The branch was asked for before it was known whether anything had to be written, so the same commit
        # gave three checks on its branch and one detached, with every test of the left-out check unverified
        # and both files called stale.
        _, report = self.converted()

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(subprocess.run(report["recovered_files"]["command"], shell=True, cwd=self.root,
                                        capture_output=True).returncode, 0)
        on_branch, _ = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(git("checkout", "-q", "--detach").returncode, 0)
        detached, report = graph_contract.convert(self.root, MANIFEST)
        self.assertNotIn("recovery_skipped", report)
        self.assertEqual(report["recovered_files"],
                         {"written": [], "changed": [], "unchanged": [COMMAND, CORE], "commit": [], "stale": []})
        self.assertEqual(report["checks_split"]["meter tests"]["recovered"], 4)
        self.assertEqual(detached, on_branch)
        self.assertEqual(git("status", "--porcelain").stdout, "")
        # One file would have to be written again: without a branch nothing is, the checks leave whole, and
        # the files that are there are not called stale (with a branch they are the ones in use).
        before = (self.root / CORE).read_bytes()
        (self.root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n'))
        self.assertEqual(git("commit", "-qm", "changed", "--", "tests/tests_meter.py").returncode, 0)
        manifest, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovery_skipped"], graph_contract.NO_BRANCH)
        self.assertEqual(report["recovered_files"], {"written": [], "changed": [], "unchanged": [], "commit": [], "stale": []})
        self.assertEqual(([check["name"] for check in manifest["checks"]], report["checks_split"]), (["cli tests"], {}))
        self.assertEqual((self.root / CORE).read_bytes(), before)
        self.assertEqual(git("status", "--porcelain").stdout, "")

    def test_a_directory_that_is_no_repository_is_not_called_a_detached_head(self):
        root = self.base / "plain"
        for name, text in {**PROJECT, "tests/tests_meter.py": TESTS}.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        real = repository_module.run_git

        def contained(path, *arguments, **options):  # wherever the temporary directory lies: no repository above it
            return real(path, *arguments, **{**options, "contained": True})
        with mock.patch.object(repository_module, "run_git", contained):
            manifest, report = graph_contract.convert(root, MANIFEST)
        self.assertEqual(report["recovery_skipped"], graph_contract.NO_REPOSITORY)
        self.assertNotIn("detached", report["recovery_skipped"])
        self.assertIn("no Git repository", report["recovery_skipped"])
        self.assertEqual([check["name"] for check in manifest["checks"]], ["cli tests"])
        self.assertEqual(sorted(path.name for path in (root / "tests").iterdir()),
                         ["conftest.py", "tests_cli.py", "tests_meter.py"])

    def test_the_report_says_whose_commit_it_is_where_git_has_half_an_identity(self):
        # With an author in the environment and no committer, the command names nanolize's identity and Git
        # takes it for the committer alone: the report said "nanolize" of a commit whose author was the owner.
        home = self.base / "home"
        home.mkdir()
        bare = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1"}
        root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS}, identity=False)
        subprocess.run(["git", "config", "user.useConfigOnly", "true"], cwd=root, check=True, capture_output=True)
        changes = iter(['    assert format_interval(0) == "00:00"\n', '    assert format_interval(1) == "00:01"\n'])
        for role, other, expected in (("AUTHOR", "COMMITTER", ("mixed", "owner", "nanolize")),
                                      ("COMMITTER", "AUTHOR", ("mixed", "nanolize", "owner"))):
            environment = {**bare, f"GIT_{role}_NAME": "Env Owner", f"GIT_{role}_EMAIL": "env@example.test"}
            with self.subTest(role=role), mock.patch.dict(os.environ, environment, clear=True):
                files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
                self.assertEqual((files["commit_identity"], files["commit_author"], files["commit_committer"]), expected)
                self.assertIn(" -c user.name=nanolize -c user.email=nanolize@localhost commit ", files["command"])
                done = subprocess.run(files["command"], shell=True, cwd=root, env=environment, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                logged = subprocess.run(["git", "log", "-1", "--format=%an <%ae>|%cn <%ce>"], cwd=root, env=environment,
                                        capture_output=True, text=True).stdout.strip().split("|")
                who = {"owner": "Env Owner <env@example.test>", "nanolize": "nanolize <nanolize@localhost>"}
                self.assertEqual(logged, [who[expected[1]], who[expected[2]]])
            text = (root / "tests/tests_meter.py").read_text()  # something to commit for the next round
            (root / "tests/tests_meter.py").write_text(text.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                    '    assert format_interval(-1) == "-00:01"\n' + next(changes)))
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "changed", "--",
                            "tests/tests_meter.py"], cwd=root, check=True, capture_output=True)
        # Neither, and both: one word says it, and the two fields agree.
        with mock.patch.dict(os.environ, bare, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit_identity"], files["commit_author"], files["commit_committer"]),
                         ("nanolize", "nanolize", "nanolize"))
        subprocess.run(["git", "config", "user.name", "Owner"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "owner@example.test"], cwd=root, check=True, capture_output=True)
        with mock.patch.dict(os.environ, bare, clear=True):
            files = graph_contract.convert(root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit_identity"], files["commit_author"], files["commit_committer"]), ("owner", "owner", "owner"))
        self.assertNotIn("user.name", files["command"])

    def test_the_discard_command_takes_back_every_file_that_is_not_committed(self):
        # A declined commit: the skill had the files under "written" deleted and those under "changed" brought
        # back with `git checkout --`. Converted twice before the commit, the second report lists the files
        # under "unchanged" and nothing under "written"; they stayed, untracked, and the review refused the checkout.
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS,
                                           ".gitignore": "test_nanolize_recovered_*_2.py\n"})

        def git(*argv):
            return subprocess.run(["git", *argv], cwd=self.root, capture_output=True, text=True)

        def run(command):
            done = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        graph_contract.convert(self.root, MANIFEST)
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["written"], files["unchanged"], files["commit"]), ([], [COMMAND, CORE], [COMMAND, CORE]))
        self.assertEqual(files["discard"], f"git reset -q -- {COMMAND} {CORE} && rm -f -- {COMMAND} {CORE}")
        run(files["discard"])
        self.assertEqual(git("status", "--porcelain", "--ignored").stdout, "")  # the ignored one is gone too
        # Committed, then the original changes (committed: a conversion takes apart what the commit holds): one
        # file is written again, another is new, and one of them is staged already. Each goes back to what the
        # commit holds, and the owner's own change stays.
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        run(files["command"])
        committed = (self.root / CORE).read_bytes()
        changed = TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                '    assert format_interval(-1) == "-00:01"\n    assert format_interval(0) == "00:00"\n')
        (self.root / "tests/tests_meter.py").write_text(changed)
        (self.root / "tests/tests_more.py").write_text("from meter import main\nfrom meter._util import _pad\n\n\n"
                                                       "def test_shout():\n    assert main(['b']) == 'B'\n\n\n"
                                                       "def test_pad():\n    assert _pad('a', 2) == 'a '\n")
        run("git add tests/tests_more.py tests/tests_meter.py && git commit -qm 'more tests'")
        (self.root / "tests/conftest.py").write_text(PROJECT["tests/conftest.py"] + "# the owner's own change\n")
        more = {**MANIFEST, "checks": [*MANIFEST["checks"], {
            "name": "more tests", "argv": [sys.executable, "-m", "pytest", "tests/tests_more.py"], "capabilities": ["cli"]}]}
        files = graph_contract.convert(self.root, more)[1]["recovered_files"]
        new = "tests/test_nanolize_recovered_tests_more.py"
        self.assertEqual((files["written"], files["changed"], files["commit"]), ([new], [CORE], [CORE, new]))
        self.assertEqual(files["discard"], f"git reset -q -- {CORE} {new} && git checkout -- {CORE} && rm -f -- {new}")
        run(f"git add --force -- {new} {CORE}")
        run(files["discard"])
        self.assertEqual(git("status", "--porcelain", "--ignored").stdout, " M tests/conftest.py\n")
        self.assertEqual((self.root / CORE).read_bytes(), committed)
        # Nothing to commit: nothing to discard.
        (self.root / "tests/tests_meter.py").write_text(TESTS)
        run("git commit -qm 'as before' -- tests/tests_meter.py")
        files = graph_contract.convert(self.root, MANIFEST)[1]["recovered_files"]
        self.assertEqual((files["commit"], "discard" in files), ([], False))

    def test_an_output_path_that_is_taken_is_refused_before_anything_is_written(self):
        # The conversion wrote its test files and then found its output taken: the files stayed, and the report
        # that names them was lost.
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        source, taken = Path(self.manifest_file(self.base)), self.base / "taken.json"
        taken.write_text("{}")

        def clean():
            return subprocess.run(["git", "status", "--porcelain"], cwd=self.root, capture_output=True, text=True).stdout
        with self.assertRaisesRegex(FileExistsError, "nothing was converted or written"):
            cli_workflow.propose_contract_manifest(self.root, source, taken)
        with self.assertRaisesRegex(FileNotFoundError, "nothing was converted or written"):
            cli_workflow.propose_contract_manifest(self.root, source, self.base / "missing" / "graph.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(["contract-propose", str(self.root), "--manifest", str(source), "--output", str(taken), "--json"])
        self.assertEqual((status, taken.read_text(), clean()), (2, "{}", ""))
        # Taken between the look and the writing: what the conversion wrote is put back.
        real = graph_contract.convert

        def racing(*arguments, **options):
            result = real(*arguments, **options)
            (self.base / "late.json").write_text("{}")
            return result
        with mock.patch.object(graph_contract, "convert", racing), self.assertRaises(FileExistsError):
            cli_workflow.propose_contract_manifest(self.root, source, self.base / "late.json")
        self.assertEqual(clean(), "")

    def test_a_conversion_that_is_refused_after_it_wrote_its_files_puts_the_repository_back(self):
        self.converted()
        subprocess.run(["git", "add", "--", CORE, COMMAND], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-qm", "recovered"], cwd=self.root, check=True, capture_output=True)
        committed = (self.root / CORE).read_bytes()
        # The original changes so that one file would be written again and a third one be new; then the
        # manifest is refused (here: its record of the original checks, as when it is too large).
        (self.root / "tests/tests_meter.py").write_text(TESTS.replace('    assert format_interval(-1) == "-00:01"\n',
                                                                     '    assert format_interval(-1) == "-00:01"\n'
                                                                     '    assert format_interval(0) == "00:00"\n') + "\n\ndef test_shout():\n    assert main(['b']) == 'B'\n")
        with mock.patch.object(original_checks, "normalized", side_effect=ValueError("original_checks is too large")), \
                self.assertRaisesRegex(ValueError, "too large"):
            graph_contract.convert(self.root, MANIFEST)
        self.assertEqual((self.root / CORE).read_bytes(), committed)
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.root, capture_output=True,
                                        text=True).stdout, " M tests/tests_meter.py\n")

    def test_a_file_the_conversion_did_not_write_is_never_written_over(self):
        for foreign in ("def test_mine():\n    pass\n",
                        recovered_tests.header("tests/other.py") + "def test_mine():\n    pass\n"):
            with self.subTest(foreign=foreign[:20]), tempfile.TemporaryDirectory() as base:
                root = repository(base, {**PROJECT, "tests/tests_meter.py": TESTS, CORE: foreign})
                with self.assertRaisesRegex(ValueError, "did not write.*" + CORE + ".*--no-recover"):
                    graph_contract.convert(root, MANIFEST)
                self.assertEqual((root / CORE).read_text(), foreign)
                self.assertFalse((root / COMMAND).exists())  # nothing is written when one file is refused
                output = Path(base) / "graph.json"
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    status = cli.main(["contract-propose", str(root), "--manifest", self.manifest_file(base),
                                       "--output", str(output), "--json"])
                self.assertEqual(status, 2)
                self.assertFalse(output.exists())

    def manifest_file(self, base):
        path = Path(base) / "manifest.json"
        path.write_text(json.dumps(MANIFEST))
        return str(path)

    def test_without_recovery_a_check_is_left_out_whole_and_nothing_is_written(self):
        manifest, report = self.converted(recover=False)
        self.assertEqual([check["name"] for check in manifest["checks"]], ["cli tests"])
        self.assertEqual(report["checks_split"], {})
        self.assertEqual(report["checks_recovered"], {})
        self.assertEqual(report["recovered_files"], {"written": [], "changed": [], "unchanged": [], "commit": [], "stale": []})
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.root, capture_output=True,
                                        text=True).stdout, "")
        output, printed = self.base / "graph.json", io.StringIO()
        with contextlib.redirect_stdout(printed):
            status = cli.main(["contract-propose", str(self.root), "--manifest", self.manifest_file(self.base),
                               "--output", str(output), "--no-recover", "--json"])
        self.assertEqual((status, json.loads(printed.getvalue())["recovered_files"]["written"]), (0, []))
        self.assertEqual([check["name"] for check in json.loads(output.read_text())["checks"]], ["cli tests"])
        # The check that left whole is recorded as it was before there was a way to take it apart.
        (entry,) = json.loads(output.read_text())["original_checks"]
        self.assertEqual((entry["left_out"], {"disposition" in test for test in entry["tests"]}), ("private_structure", {False}))

    def test_the_fixtures_of_a_conftest_count_for_the_tests_that_take_them_and_autouse_ones_for_all(self):
        conftest = ("import pytest\nfrom meter import Meter\n\n\n@pytest.fixture\ndef total():\n"
                    "    return len(Meter._instances) + 3\n\n\n@pytest.fixture\ndef plain():\n    return 1\n")
        alone = {**MANIFEST, "checks": MANIFEST["checks"][:1]}  # no kept check lies under the conftest.py
        split = recorded(self.converted({"tests/conftest.py": conftest}, manifest=alone)[0])
        # test_update takes meter, which takes the conftest's total, which reads a private attribute.
        self.assertEqual(split["test_update"]["disposition"], "migrate")
        self.assertEqual(split["test_update"]["reason"], "The conftest.py above it, in what runs for every test or in a "
                         "fixture the test takes, reads the private attribute meter.Meter._instances off a name it imported.")
        self.assertEqual(split["test_format_interval"]["disposition"], "recovered")
        with tempfile.TemporaryDirectory() as base:
            autouse = conftest.replace("@pytest.fixture\ndef total", "@pytest.fixture(autouse=True)\ndef total")
            root = repository(base, {**PROJECT, "tests/tests_meter.py": TESTS, "tests/conftest.py": autouse})
            manifest, report = graph_contract.convert(root, alone)
            self.assertEqual(report["checks_split"]["meter tests"]["recovered"], 0)
            self.assertEqual(report["recovered_files"]["written"], [])
            # The name is not stated in the contract for them either.
            self.assertFalse([entry for node in manifest["capabilities"] for entry in node.get("interface", [])
                              if "_instances" in entry])

    def test_a_name_the_contract_states_for_a_kept_check_is_in_the_contract_for_a_recovered_test_too(self):
        # The check of the command is kept whole and lies under a conftest.py that reads a private attribute:
        # as before, the name is stated for it. From then on the name is part of the contract, so a test of
        # the left-out check that reads it uses nothing beyond the contract.
        conftest = ("import pytest\nfrom meter import Meter\n\n\n@pytest.fixture\ndef total():\n"
                    "    return len(Meter._instances) + 3\n")
        manifest, report = self.converted({"tests/conftest.py": conftest})
        self.assertEqual(report["checks_kept_with_names_stated"], {"cli tests": ["meter.Meter._instances"]})
        split = recorded(manifest)
        self.assertEqual({split[name]["disposition"] for name in ("test_update", "test_close_forgets", "test_instances")},
                         {"recovered"})
        self.assertEqual(split["test_pad"]["disposition"], "internal")

    def test_a_test_that_needs_a_coupled_test_module_is_not_recovered(self):
        helpers = "from meter import Meter\n\n\ndef live():\n    return len(Meter._instances)\n"
        tests = TESTS.replace("from meter._util import _pad\n", "from meter._util import _pad\nfrom .support import live\n") \
            .replace('def test_main_shouts():\n', 'def test_main_shouts():\n    live()\n')
        split = recorded(self.converted({"tests/tests_meter.py": tests, "tests/support.py": helpers,
                                         "tests/__init__.py": ""})[0])
        self.assertEqual(split["test_main_shouts"]["disposition"], "migrate")
        self.assertEqual(split["test_main_shouts"]["reason"], "A test module it imports (tests/support.py) reads the "
                         "private attribute meter.Meter._instances off a name it imported.")
        self.assertEqual(split["test_format_interval"]["disposition"], "recovered")
        self.assertNotIn("support", (self.root / "tests/test_nanolize_recovered_tests_meter.py").read_text())

    def test_a_test_that_puts_the_name_of_a_private_module_together_in_a_string_is_not_recovered(self):
        # tomli: importlib.import_module(f"{tomllib.__name__}._types") was read as nothing, the test was
        # recovered, and the check written for it needed the private module in every candidate.
        tests = TESTS.replace("import os\n", "import importlib\nimport os\nimport meter\n") + (
            '\n\ndef test_private_module():\n'
            '    assert importlib.import_module(f"{meter.__name__}._util")._pad("a", 2) == "a "\n'
            '\n\ndef test_public_module():\n'
            '    assert importlib.import_module(f"{meter.__name__}.cli").main(["a"]) == "A"\n'
            '\n\ndef test_some_module(name="cli"):\n    assert importlib.import_module(f"meter.{name}")\n')
        listed = PROJECT["meter/cli.py"] + '\n\n__all__ = ["main"]\n'  # the contract lists a name of that module
        manifest, report = self.converted({"tests/tests_meter.py": tests, "meter/cli.py": listed})
        split = recorded(manifest)
        self.assertEqual(split["test_private_module"], {
            "id": "tests/tests_meter.py::test_private_module", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, spells meter._util in a string.",
            "names": ["meter._util"], "capabilities": ["core"]})
        # A module of the contract that is named the same way is no problem: the test comes back, in the
        # check of the capability whose module it imports by that name.
        self.assertEqual((split["test_public_module"]["disposition"], split["test_public_module"]["capabilities"]),
                         ("recovered", ["cli", "core"]))
        # A module in which no name of the contract lies is outside it, imported by a string as by a statement.
        with tempfile.TemporaryDirectory() as base:
            unlisted = recorded(graph_contract.convert(repository(base, {**PROJECT, "tests/tests_meter.py": tests}), MANIFEST)[0])
        self.assertEqual((unlisted["test_public_module"]["disposition"], unlisted["test_public_module"]["reason"]),
                         ("migrate", "The test, or what it uses of its file, uses meter.cli, which the external contract does not cover."))
        # A name that is only known when the test runs may be a private one: the test is not called public.
        self.assertEqual(split["test_some_module"], {
            "id": "tests/tests_meter.py::test_some_module", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, names meter.(computed name) in a string it puts together "
                      "when it runs, which no reading can follow.",
            "names": ["meter.(computed name)"], "capabilities": ["core"]})
        written = "".join((self.root / name).read_text() for name in report["recovered_files"]["written"])
        self.assertIn("def test_public_module", written)
        for name in ("test_private_module", "test_some_module", "_util"):
            self.assertNotIn(name, written)
        # The record of a check that leaves whole reads each test the same way.
        whole = recorded(graph_contract.convert(self.root, MANIFEST, recover=False)[0])
        self.assertEqual([whole[name]["coupled"] for name in ("test_private_module", "test_public_module", "test_some_module")],
                         [True, False, True])
        # A whole check that is kept is held to no name that nobody can state: only the name that is
        # spelled in full is stated in the contract for it.
        kept = {**MANIFEST, "checks": [{"name": "strings", "argv": [sys.executable, "-m", "pytest", "tests/tests_strings.py"],
                                        "capabilities": ["core"]}]}
        strings = ('import importlib\nimport meter\n\n\ndef test_private_module():\n'
                   '    assert importlib.import_module(f"{meter.__name__}._util")\n\n\n'
                   'def test_some_module(name="cli"):\n    assert importlib.import_module(f"meter.{name}")\n')
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**PROJECT, "tests/tests_strings.py": strings})
            result, report = graph_contract.convert(root, kept)
        self.assertEqual(report["checks_kept_with_names_stated"], {"strings": ["meter._util"]})
        self.assertFalse([entry for node in result["capabilities"] for entry in node.get("interface", []) if "computed" in entry])

    def test_a_test_that_reads_a_private_attribute_through_a_class_its_file_derives_is_not_recovered(self):
        # bidict: ``class Computed(bidict)`` in the test file, and a test that calls Computed._set_reversed().
        tests = TESTS + ("\n\nclass Loud(Meter):\n    pass\n\n\ndef test_loud_instances():\n    assert Loud._instances == []\n\n\n"
                         "def test_loud_made():\n    made = Loud(2)\n    assert made in made._instances\n\n\n"
                         "def test_loud_counts():\n    assert Loud(2).update() == 1\n")
        manifest, report = self.converted({"tests/tests_meter.py": tests})
        split = recorded(manifest)
        self.assertEqual(split["test_loud_instances"], {
            "id": "tests/tests_meter.py::test_loud_instances", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, reads the private attribute meter.Meter._instances "
                      "through a class its file derives from a class of the project.",
            "names": ["meter.Meter._instances"], "capabilities": ["core"]})
        self.assertEqual((split["test_loud_made"]["disposition"], split["test_loud_made"]["names"]),
                         ("migrate", ["meter.Meter._instances"]))
        self.assertEqual(split["test_loud_counts"]["disposition"], "recovered")
        text = (self.root / CORE).read_text()
        self.assertIn("class Loud(Meter):", text)
        self.assertNotIn("_instances", text)
        # A whole check that is kept has the name stated, under the class of the project the test names.
        kept = {**MANIFEST, "checks": [{"name": "loud", "argv": [sys.executable, "-m", "pytest", "tests/tests_loud.py"],
                                        "capabilities": ["core"]}]}
        loud = "from meter import Meter\n\n\nclass Loud(Meter):\n    pass\n\n\ndef test_loud():\n    assert Loud._instances == []\n"
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**PROJECT, "tests/tests_loud.py": loud})
            result, report = graph_contract.convert(root, kept)
        self.assertEqual(report["checks_kept_with_names_stated"], {"loud": ["meter.Meter._instances"]})
        self.assertIn("Public name meter.Meter._instances (a kept check of the original reads or replaces it under this name)",
                      next(node for node in result["capabilities"] if node["id"] == "core")["interface"])
        # Review: an attribute that the project's class does not bind is no name of the project. The test's
        # own marker on an instance of its own class was stated in the contract as Meter._calls, and so was
        # an attribute of unittest's that the test read through a class of the project.
        own = ("import unittest\nfrom meter import Meter\n\n\nclass Recording(Meter):\n    def update(self, n=1):\n"
               "        self._calls.append(n)\n        return super().update(n)\n\n\n"
               "def test_records():\n    made = Recording(2)\n    made._calls = []\n"
               "    assert made.update() == 1 and made._calls == [1]\n\n\n"
               "class TestNames(unittest.TestCase, Meter):\n    def test_name(self):\n"
               "        assert self._testMethodName == 'test_name'\n")
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**PROJECT, "tests/tests_loud.py": own})
            result, report = graph_contract.convert(root, kept)
            self.assertEqual((report["checks_kept_with_names_stated"], report["checks_left_out"]), ({}, {}))
            self.assertFalse([entry for node in result["capabilities"] for entry in node.get("interface", []) if "kept check" in entry])
        # In a check that is taken apart such a test comes back, as it did before the form was read.
        split = recorded(self.converted({"tests/tests_meter.py": TESTS + "\n\n" + own.split("\n", 2)[2]})[0])
        self.assertEqual(split["test_records"]["disposition"], "recovered")

    def test_every_test_that_the_reading_of_a_whole_check_calls_public_is_in_the_acceptance_again(self):
        # Two readings of one file: the record of a check that left whole says of each test whether it is
        # coupled (original_checks.reduced), and the conversion that takes the check apart decides where it
        # goes. What the first calls public, the second keeps or recovers. The second reads a class more
        # closely (a helper method that the test does not name is not held against it), so it may recover
        # a test that the first calls coupled, never the other way round.
        whole = recorded(self.converted(recover=False)[0])
        apart = recorded(graph_contract.convert(self.root, MANIFEST)[0])
        self.assertEqual(list(whole), list(apart))
        back = {name for name, test in apart.items() if test["disposition"] in {"kept", "recovered"}}
        public = {name for name, test in whole.items() if not test["coupled"]}
        self.assertEqual((public - back, back - public), ({"test_nothing"}, {"TestTotals::test_total"}))
        for name, test in apart.items():
            self.assertEqual((name, test["coupled"]), (name, test["disposition"] in {"migrate", "internal"}))

    def test_a_clean_file_of_a_left_out_check_runs_as_it_stands(self):
        manifest = {**MANIFEST, "checks": [{"name": "all tests", "argv": [sys.executable, "-m", "pytest", "tests"],
                                            "capabilities": ["core", "cli"]}]}
        result, report = self.converted(manifest=manifest)
        self.assertEqual(report["checks_split"]["all tests"]["kept"], 1)
        kept = {check["name"]: check for check in result["checks"]}["kept-tests_cli"]
        self.assertEqual(kept, {"name": "kept-tests_cli", "argv": [sys.executable, "-m", "pytest", "tests/tests_cli.py"],
                                "compare": "exit", "capabilities": ["cli"], "test_nodes": ["tests/tests_cli.py"],
                                "inputs": ["tests/tests_cli.py"]})
        self.assertEqual(report["checks_recovered"]["kept-tests_cli"],
                         {"file": "tests/tests_cli.py", "from": "tests/tests_cli.py", "capabilities": ["cli"], "tests": 1})
        self.assertFalse((self.root / "tests/test_nanolize_recovered_tests_cli.py").exists())
        # Converting again, the check that names the directory does not read the written files as its own.
        again, report = graph_contract.convert(self.root, manifest)
        self.assertEqual(again, result)
        self.assertEqual(report["recovered_files"]["stale"], [])

    def test_a_file_written_beside_the_source_is_a_test_file_whatever_it_imports(self):
        # tests beside the source, plain asserts, no pytest import: by its name and imports alone such a nested
        # test_*.py is production source (capabilities._test_file), and so was the file written from it.
        beside = ('from meter import format_interval\nfrom meter._util import _pad\n\n\n'
                  'def test_format_interval():\n    assert format_interval(61) == "01:01"\n\n\n'
                  'def test_pad():\n    assert _pad("a", 2) == "a "\n')
        manifest = {**MANIFEST, "checks": [
            {"name": "meter tests", "argv": [sys.executable, "-m", "pytest", "-q", "meter/test_meter.py"], "capabilities": ["core"]},
            MANIFEST["checks"][1]]}
        self.root = repository(self.base, {**PROJECT, "meter/test_meter.py": beside})
        _, report = graph_contract.convert(self.root, manifest)
        written = "meter/test_nanolize_recovered_test_meter.py"
        self.assertEqual(report["recovered_files"]["written"], [written])
        self.assertNotIn("import pytest", (self.root / written).read_text())
        found = capabilities.discover_capabilities(self.root)
        self.assertIn(written, found["test_files"])
        self.assertNotIn(written, found["inventory"])
        self.assertTrue(failure_digest._is_test(self.root, written))
        self.assertTrue(recovered_tests.is_recovered(written))
        # Only a file named as a conversion names its own: another nested test_*.py without such an import stays source.
        self.assertIn("meter/test_meter.py", found["inventory"])
        passed, output = pytest_run(self.root, written)
        self.assertTrue(passed, output)

    def test_a_written_file_that_nothing_runs_any_more_is_named(self):
        self.converted()
        (self.root / "tests/tests_meter.py").write_text(TESTS.replace("def test_main_shouts():\n    assert main([\"a\"]) == \"A\"\n", ""))
        subprocess.run(["git", "commit", "-qm", "fewer", "--", "tests/tests_meter.py"], cwd=self.root, check=True,
                       capture_output=True)
        _, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["recovered_files"]["stale"], [COMMAND, CORE])
        self.assertTrue((self.root / CORE).exists())  # named, and left where it is
        self.assertEqual(report["recovered_files"]["written"], ["tests/test_nanolize_recovered_tests_meter.py"])

    def test_a_test_that_names_its_own_file_is_not_written_into_another(self):
        # click: tests expected "<test_options.Class1 object at 0x...>", how an object of a class their
        # own file defines is printed. In a file of another name the six of them failed on the original.
        tests = TESTS + ('\n\nclass Marker:\n    pass\n\n\ndef test_marker_is_printed_with_its_module():\n'
                         '    """In tests_meter, a marker is printed with the file\'s name."""\n'
                         '    assert repr(Marker()).startswith("<tests_meter.Marker object") or make()\n\n\n'
                         'def test_the_file_is_mentioned_in_a_docstring_only():\n'
                         '    """tests_meter holds this test."""\n    assert format_interval(0) == "00:00"\n\n\n'
                         'def test_the_file_is_named_by_its_path():\n'
                         '    assert open("tests/tests_meter.py").read() and "tests_meter" and format_interval(1)\n')
        manifest, report = self.converted({"tests/tests_meter.py": tests})
        split = recorded(manifest)
        self.assertEqual(split["test_marker_is_printed_with_its_module"], {
            "id": "tests/tests_meter.py::test_marker_is_printed_with_its_module", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, names something by its own test file's module name "
                      "(tests_meter) in a string, which holds in that file alone.", "names": [], "capabilities": ["core"]})
        self.assertEqual(split["test_the_file_is_mentioned_in_a_docstring_only"]["disposition"], "recovered")
        # The file's path, and its name as a mere word, hold in a written file beside it as well.
        self.assertEqual(split["test_the_file_is_named_by_its_path"]["disposition"], "recovered")
        self.assertNotIn("test_marker_is_printed", (self.root / CORE).read_text())
        for path in (CORE, COMMAND):
            passed, output = pytest_run(self.root, path)
            self.assertTrue(passed, output)

    def test_a_test_file_whose_name_holds_a_line_break_is_not_written_from(self):
        # The name of the original stands in the comment a written file begins with.
        odd = "tests/tests_odd\nimport os.py"
        manifest = {**MANIFEST, "checks": [{"name": "odd", "argv": [sys.executable, "-m", "pytest", odd],
                                            "capabilities": ["core"]}, MANIFEST["checks"][1]]}
        result, report = self.converted({odd: TESTS}, manifest=manifest)
        self.assertEqual((report["checks_split"], report["recovered_files"]["written"]), ({}, []))
        self.assertEqual(list(report["checks_left_out"]), ["odd"])

    def test_a_check_that_another_program_runs_gives_no_command_for_a_written_file(self):
        manifest = {**MANIFEST, "checks": [{"name": "meter tests", "argv": ["tox", "-e", "py", "--", "tests/tests_meter.py"],
                                            "capabilities": ["core"]}, MANIFEST["checks"][1]]}
        result, report = self.converted(manifest=manifest)
        self.assertEqual(report["checks_split"]["meter tests"], {"kept": 0, "recovered": 0, "migrate": 6, "internal": 2,
                                                                 "not_behavior": 1, "checks": []})
        self.assertEqual(report["recovered_files"]["written"], [])
        self.assertEqual(recorded(result)["test_update"]["reason"], recovered_tests.NO_COMMAND)

    def test_only_the_tests_a_check_selects_by_node_id_are_judged(self):
        manifest = {**MANIFEST, "checks": [
            {"name": "meter tests", "capabilities": ["core"],
             "argv": [sys.executable, "-m", "pytest", "tests/tests_meter.py::TestTotals", "tests/tests_meter.py::test_pad"]},
            MANIFEST["checks"][1]]}
        self.assertEqual(sorted(recorded(self.converted(manifest=manifest)[0])),
                         ["TestTotals::test_count", "TestTotals::test_total", "test_pad"])
        text = (self.root / "tests/test_nanolize_recovered_tests_meter.py").read_text()
        self.assertIn("def test_total", text)
        self.assertNotIn("def test_format_interval", text)


def recorded(manifest, check="meter tests"):
    """The tests of a check that left, by test name, as the manifest's record of the original checks holds them."""
    entry = next(item for item in manifest["original_checks"] if item["name"] == check)
    return {test["id"].split("::", 1)[1]: test for test in entry["tests"]}


class AcceptanceTests(Scene):
    """The three things a recovered check has to do: pass on the original, catch a defect of public
    behavior, and stay untouched by a change of internals alone."""

    def test_recovered_checks_pass_on_the_original(self):
        self.converted()
        for path in (CORE, COMMAND):
            passed, output = pytest_run(self.root, path)
            self.assertTrue(passed, output)
        self.assertTrue(pytest_run(self.root, "tests/tests_meter.py")[0])

    def test_a_defect_of_public_behavior_is_caught(self):
        self.converted()
        # The original prints a negative interval with its sign; this candidate lost it.
        (self.root / "meter/std.py").write_text(STD.replace('sign = "-" if seconds < 0 else ""', 'sign = ""'))
        passed, output = pytest_run(self.root, CORE)
        self.assertFalse(passed)
        self.assertIn("test_format_interval", output)

    def test_a_candidate_that_changes_internals_alone_is_not_hit(self):
        self.converted()
        (self.root / "meter/std.py").write_text(STD.replace("_instances", "_live"))
        (self.root / "meter/_util.py").unlink()
        for path in (CORE, COMMAND):
            passed, output = pytest_run(self.root, path)
            self.assertTrue(passed, output)
        # The original file cannot even be collected there: it imports a private name that is gone.
        self.assertFalse(pytest_run(self.root, "tests/tests_meter.py")[0])


# A project of two optional capabilities of which neither needs the other, and a test of a private name
# that makes a conversion take the check of tests/test_wf.py apart.
TWO = {"pkg/__init__.py": "", "pkg/training.py": "def train(n):\n    return n + 1\n\n\ndef _secret():\n    return 0\n",
       "pkg/speech.py": "def transcribe(text):\n    return text.upper()\n"}
TWO_MANIFEST = {"schema_version": 1, "name": "pkg", "goal": "Train and listen.", "capabilities": [
    {"id": "app", "label": "App", "required": True, "paths": ["pkg/__init__.py"]},
    {"id": "training", "label": "Training", "parent": "app", "description": "Trains.", "paths": ["pkg/training.py"]},
    {"id": "speech", "label": "Speech", "parent": "app", "description": "Listens.", "paths": ["pkg/speech.py"]}],
    "checks": [{"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q", "tests"], "capabilities": ["training"]}]}
SECRET = "def test_secret():\n    import pkg.training\n    assert pkg.training._secret() == 0\n"
USES_SPEECH = "def test_uses_speech():\n    from pkg.speech import transcribe\n    assert transcribe('a') == 'A'\n\n\n"


class NeedTests(unittest.TestCase):
    """cactus-core: a recovered check declared ``training`` while the file written for it imported ``speech``.
    A check was declared with the capabilities whose names its tests read; what its file needs to be
    collected and run was not counted, so a selection without speech kept a check that no candidate
    could pass, and only the scope audit, which reads import statements, saw it."""

    def converted(self, files):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = repository(temporary.name, {**TWO, **files})
        self.manifest, self.report = graph_contract.convert(self.root, TWO_MANIFEST)
        return {test["id"].split("tests/", 1)[1]: test for record in self.manifest["original_checks"] for test in record["tests"]}

    def test_a_written_file_is_the_file_without_its_other_tests_and_declares_what_that_needs(self):
        self.converted({"tests/test_wf.py": (
            'from pkg.speech import transcribe\nfrom pkg.training import train\n\nSAMPLE = transcribe("a")\n\n\n'
            'def test_both():\n    assert transcribe("a") == "A" and train(1) == 2\n\n\n'
            'def test_train():\n    assert train(1) == 2\n\n\n' + SECRET)})
        made = {name: item["capabilities"] for name, item in self.report["checks_recovered"].items()}
        # The file of the tests of training is the original without its other tests, as it always was: it
        # imports speech and calls it at its top, so its check declares speech beside what its tests test.
        self.assertEqual(made, {"recovered-test_wf-1": ["speech", "training"], "recovered-test_wf-2": ["speech", "training"]})
        alone = (self.root / self.report["checks_recovered"]["recovered-test_wf-2"]["file"]).read_text()
        self.assertEqual(alone.split("\n", 3)[3], (
            'from pkg.speech import transcribe\nfrom pkg.training import train\n\nSAMPLE = transcribe("a")\n\n\n'
            'def test_train():\n    assert train(1) == 2\n'))
        for name in self.report["recovered_files"]["written"]:
            passed, output = pytest_run(self.root, name)
            self.assertTrue(passed, output)
        # A selection without speech retires both checks, and the scope audit finds no check that imports
        # a retired capability without declaring it: before, the second one declared training alone.
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["speech"])
        self.assertEqual({group: sorted(check["name"] for check in plan["checks"][group]) for group in ("retained", "retired")},
                         {"retained": [], "retired": ["recovered-test_wf-1", "recovered-test_wf-2"]})
        from nanolize import check_scope
        whole = capabilities.plan_capabilities(self.root, self.manifest, excluded=[])
        for audited in (plan, whole):
            self.assertEqual([issue for issue in check_scope.inspect_check_scope(self.root, audited)["issues"]
                              if issue["code"] == "check_scope_mapping_incomplete"], [])
        # A test that needs another capability in its own body does not hold the tests beside it to it:
        # their file is written without that test. Its own file holds the import of the file's top.
        split = self.converted({"tests/test_wf.py": (
            "from pkg.training import train\n\n\n" + USES_SPEECH + "def test_train():\n    assert train(1) == 2\n\n\n" + SECRET)})
        self.assertEqual({name: item["capabilities"] for name, item in self.report["checks_recovered"].items()},
                         {"recovered-test_wf-1": ["speech", "training"], "recovered-test_wf-2": ["training"]})
        self.assertEqual(split["test_wf.py::test_train"]["check"], "recovered-test_wf-2")

    def test_a_written_file_keeps_what_its_tests_need_without_naming_it(self):
        # Review of the first version: where the file without its other tests needed another capability, only
        # what the tests name was written. A function that a decorator registers, a fixture of the file that
        # stands in for one of a conftest.py, an assignment whose call sets something up are named by no test:
        # they were gone, and the written check failed on the original where it had passed before.
        app = {"pkg/app.py": ("__all__ = ['App']\n\n\nclass App:\n    def __init__(self):\n        self.commands = {}\n\n"
                              "    def route(self, path):\n        def register(function):\n            self.commands[path] = function\n"
                              "            return function\n        return register\n\n"
                              "    def run(self, name):\n        return self.commands[name]()\n")}
        cases = {
            "a function that a decorator registers": ({**app, "tests/test_wf.py": (
                "from pkg.app import App\nfrom pkg.speech import transcribe\nfrom pkg.training import train\n\napp = App()\n\n\n"
                "@app.route('/items')\ndef list_items():\n    return ['a']\n\n\n"
                "def test_train():\n    assert app.run('/items') == ['a'] and train(1) == 2\n\n\n"
                "def test_speech():\n    assert transcribe('a') == 'A'\n\n\n" + SECRET)}, "def list_items"),
            "a fixture of the file that stands in for one of the conftest.py": ({
                "tests/conftest.py": ("import pytest\n\n\n@pytest.fixture\ndef rate():\n    return 1\n\n\n@pytest.fixture\n"
                                      "def trained(rate):\n    from pkg.training import train\n    return train(rate)\n"),
                "tests/test_wf.py": ("import pytest\nfrom pkg.speech import transcribe\nfrom pkg.training import train\n\n\n"
                                     "@pytest.fixture\ndef rate():\n    return 10\n\n\n"
                                     "def test_speech():\n    assert transcribe('a') == 'A'\n\n\n"
                                     "def test_train(trained):\n    assert trained == 11 and train(1) == 2\n\n\n" + SECRET)},
                "def rate"),
            "an assignment whose call sets something up": ({"tests/test_wf.py": (
                "import os\nfrom pkg.speech import transcribe\nfrom pkg.training import train\n\n"
                "_previous = os.environ.setdefault('PKG_MODE', 'fast')\n\n\n"
                "def test_speech():\n    assert transcribe('a') == 'A'\n\n\n"
                "def test_train():\n    assert os.environ['PKG_MODE'] == 'fast' and train(1) == 2\n\n\n" + SECRET)},
                "_previous = "),
        }
        manifest = {**TWO_MANIFEST, "capabilities": [*TWO_MANIFEST["capabilities"], {
            "id": "routes", "label": "Routes", "parent": "app", "description": "Runs commands.", "paths": ["pkg/app.py"]}]}
        for label, (files, kept) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as base:
                root = repository(base, {**TWO, **files})
                result, report = graph_contract.convert(root, manifest if "pkg/app.py" in files else TWO_MANIFEST)
                runs = {test["id"].split("::")[1]: test["check"] for record in result["original_checks"]
                        for test in record["tests"] if test["disposition"] == "recovered"}
                made = report["checks_recovered"][runs["test_train"]]
                self.assertIn(kept, (root / made["file"]).read_text())
                # The file imports speech at its top, so its check declares speech beside training.
                self.assertEqual([name for name in made["capabilities"] if name != "routes"], ["speech", "training"])
                for name in report["recovered_files"]["written"]:
                    passed, output = pytest_run(root, name)
                    self.assertTrue(passed, name + "\n" + output)

    def test_a_package_above_the_module_a_test_imports_from_is_not_declared(self):
        # The second review, on tqdm: tests_contrib_logging.py says ``from tqdm.contrib.logging import ...``, and
        # the owner of every package above a name was declared, so the check also declared the capability that
        # owns tqdm/contrib/__init__.py and left with it (and with what that depends on), though main kept it,
        # main's audit said nothing and the file passes without that source. What a text needs is the
        # capability of each name and of the module it is imported from, which is what the scope audit reads.
        files = {
            "pkg/__init__.py": "",
            "pkg/contrib/__init__.py": "__all__ = ['tmap']\n\n\ndef tmap(value):\n    return value\n",
            "pkg/contrib/logging.py": "__all__ = ['redirect']\n\n\ndef redirect(value):\n    return value\n\n\ndef _hidden():\n    return 1\n",
            "pkg/contrib/concurrent.py": "__all__ = ['run']\n\n\ndef run(value):\n    return value\n\n\ndef _hidden():\n    return 1\n",
            "tests/test_logging.py": ('from pkg.contrib.logging import redirect\n\n\ndef test_redirect():\n    assert redirect(1) == 1\n\n\n'
                                      'def test_hidden():\n    import pkg.contrib.logging\n    assert pkg.contrib.logging._hidden() == 1\n'),
            "tests/test_concurrent.py": ('from pkg.contrib import concurrent\n\n\ndef test_run():\n    assert concurrent.run(1) == 1\n\n\n'
                                         'def test_hidden():\n    assert concurrent._hidden() == 1\n')}
        manifest = {"schema_version": 1, "name": "pkg", "goal": "Show progress.", "capabilities": [
            {"id": "root", "label": "Root", "required": True, "paths": ["pkg/__init__.py"]},
            {"id": "builtins", "label": "Builtins", "parent": "root", "description": "Maps.", "paths": ["pkg/contrib/__init__.py"]},
            {"id": "logging", "label": "Logging", "parent": "root", "description": "Redirects.", "paths": ["pkg/contrib/logging.py"]},
            {"id": "concurrent", "label": "Concurrent", "parent": "root", "description": "Runs.", "paths": ["pkg/contrib/concurrent.py"]}],
            "checks": [{"name": "t-logging", "argv": [sys.executable, "-m", "pytest", "tests/test_logging.py"], "capabilities": ["logging"]},
                       {"name": "t-concurrent", "argv": [sys.executable, "-m", "pytest", "tests/test_concurrent.py"],
                        "capabilities": ["concurrent"]}]}
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, files)
            result, report = graph_contract.convert(root, manifest)
            plan = capabilities.plan_capabilities(root, result, excluded=["builtins"])
            for name in report["recovered_files"]["written"]:
                passed, output = pytest_run(root, name)
                self.assertTrue(passed, output)
        # The logging tests import from their own module: its check is the check of logging alone and stays
        # where the builtins are left out. The other file imports from the package the builtins own.
        self.assertEqual({name: item["capabilities"] for name, item in report["checks_recovered"].items()},
                         {"recovered-test_logging": ["logging"], "recovered-test_concurrent": ["builtins", "concurrent"]})
        self.assertEqual(sorted(check["name"] for check in plan["checks"]["retained"]), ["recovered-test_logging"])

    def test_a_check_is_declared_for_what_it_tests_not_for_the_owner_of_the_packages_init_file(self):
        # tqdm: the capability that owns tqdm/__init__.py is required and depends on the parts it re-exports.
        # Every test says ``from tqdm import ...``, so it needs that capability too, and of what a test needs
        # only the one that the others follow from was declared: 67 tests of the bar and 6 of the command
        # line were recovered as checks of ``package``, and the monitor's only check was gone.
        files = {
            "pkg/__init__.py": ("from pkg.engine import fetch\nfrom pkg.cli import main\n__all__ = ['fetch', 'main', 'about']\n\n\n"
                                "def about():\n    return 'pkg'\n"),
            "pkg/engine.py": "__all__ = ['fetch']\n\n\ndef fetch(name):\n    return name\n\n\ndef _hidden():\n    return 1\n",
            "pkg/cli.py": "__all__ = ['main']\n\n\ndef main(argv=None):\n    return 0\n",
            "tests/test_engine.py": ('from pkg import fetch\n\n\ndef test_fetch():\n    assert fetch("a") == "a"\n\n\n'
                                     'def test_hidden():\n    import pkg.engine\n    assert pkg.engine._hidden() == 1\n'),
            "tests/test_cli.py": ('import pkg.engine\nfrom pkg import main\n\n\ndef test_main():\n    assert main([]) == 0\n\n\n'
                                  'def test_hidden():\n    assert pkg.engine._hidden() == 1\n')}

        def manifest(required):
            return {"schema_version": 1, "name": "pkg", "goal": "Fetch.", "capabilities": [
                {"id": "root", "label": "Root", "required": True, "paths": []},
                {"id": "package", "label": "Package namespace", "parent": "root", "required": required,
                 "description": "Re-exports.", "depends_on": ["engine", "cli"], "paths": ["pkg/__init__.py"]},
                {"id": "cli", "label": "CLI", "parent": "root", "description": "Runs.", "depends_on": ["engine"],
                 "paths": ["pkg/cli.py"]},
                {"id": "engine", "label": "Engine", "parent": "root", "description": "Fetches.", "paths": ["pkg/engine.py"]}],
                "checks": [{"name": "t-engine", "argv": [sys.executable, "-m", "pytest", "tests/test_engine.py"], "capabilities": ["engine"]},
                           {"name": "t-cli", "argv": [sys.executable, "-m", "pytest", "tests/test_cli.py"], "capabilities": ["cli"]}]}
        found = {}
        for required in (True, False):
            with tempfile.TemporaryDirectory() as base:
                root = repository(base, files)
                result, report = graph_contract.convert(root, manifest(required))
                # The owner of the package's file depends on the command, so only a selection without both leaves it out.
                plan = None if required else capabilities.plan_capabilities(root, result, excluded=["package", "cli"])
                found[required] = ({name: item["capabilities"] for name, item in report["checks_recovered"].items()},
                                   report["external_capabilities_without_check"],
                                   plan and sorted(check["name"] for check in plan["checks"]["retained"]))
        # A capability that every selection holds decides nothing: each check is the check of what it tests.
        self.assertEqual(found[True], ({"recovered-test_engine": ["engine"], "recovered-test_cli": ["cli"]}, ["package"], None))
        # Where a selection may leave the package's own file out, a test that imports through it cannot run
        # without it: the check declares it beside what it tests, is still the check of that, and leaves
        # with a selection that holds the engine alone (it was kept there, for a file that could not be imported).
        self.assertEqual(found[False], ({"recovered-test_engine": ["engine", "package"], "recovered-test_cli": ["cli", "package"]},
                                        [], []))

    def test_a_test_needs_what_the_conftest_above_it_imports_and_what_a_fixture_it_takes_uses(self):
        split = self.converted({
            "tests/conftest.py": "import pytest\n\n\n@pytest.fixture\ndef heard():\n    from pkg.speech import transcribe\n"
                                 "    return transcribe('a')\n",
            "tests/test_wf.py": ("from pkg.training import train\n\n\n" + USES_SPEECH
                                 + "def test_train(heard):\n    assert train(1) == 2 and heard == 'A'\n\n\n"
                                 + "def test_alone():\n    assert train(2) == 3\n\n\n" + SECRET)})
        # The file of the test of speech holds the import of training that stands at the file's top.
        self.assertEqual({name.split("::")[1]: (test["disposition"], test["capabilities"]) for name, test in split.items()}, {
            "test_uses_speech": ("recovered", ["speech", "training"]), "test_train": ("recovered", ["speech", "training"]),
            "test_alone": ("recovered", ["training"]), "test_secret": ("internal", ["training"])})
        # pytest imports a conftest.py before any test below it: what its top level imports, every one of them needs.
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**TWO, "tests/conftest.py": "import pytest\nfrom pkg.speech import transcribe\n",
                                     "tests/test_wf.py": ("from pkg.training import train\n\n\n"
                                                          "def test_alone():\n    assert train(2) == 3\n\n\n" + SECRET)})
            report = graph_contract.convert(root, TWO_MANIFEST)[1]
        self.assertEqual({name: item["capabilities"] for name, item in report["checks_recovered"].items()},
                         {"recovered-test_wf": ["speech", "training"]})

    def test_a_test_needs_what_a_test_module_it_imports_uses(self):
        split = self.converted({
            "tests/__init__.py": "", "tests/helpers.py": "from pkg.speech import transcribe\n\n\ndef heard():\n    return transcribe('a')\n",
            "tests/test_wf.py": ("from pkg.training import train\nfrom .helpers import heard\n\n\n"
                                 "def test_train():\n    assert train(1) == 2 and heard() == 'A'\n\n\n"
                                 "def test_alone():\n    assert train(2) == 3\n\n\n" + SECRET)})
        # The file of the other test is the file without its other tests: it imports the test module too.
        self.assertEqual((split["test_wf.py::test_train"]["capabilities"], split["test_wf.py::test_alone"]["capabilities"]),
                         (["speech", "training"], ["speech", "training"]))
        self.assertEqual({name: item["capabilities"] for name, item in self.report["checks_recovered"].items()},
                         {"recovered-test_wf-1": ["speech", "training"], "recovered-test_wf-2": ["speech", "training"]})
        for name in self.report["recovered_files"]["written"]:
            passed, output = pytest_run(self.root, name)
            self.assertTrue(passed, output)

    def test_a_test_needs_the_module_it_imports_by_a_name_in_a_string(self):
        split = self.converted({"tests/test_wf.py": (
            "import importlib\nfrom pkg.training import train\n\n\n" + USES_SPEECH +
            "def test_train():\n    speech = importlib.import_module('pkg.speech')\n"
            "    assert train(1) == 2 and speech.transcribe('a') == 'A'\n\n\n" + SECRET)})
        self.assertEqual((split["test_wf.py::test_train"]["disposition"], split["test_wf.py::test_train"]["capabilities"]),
                         ("recovered", ["speech", "training"]))

    def test_a_file_runs_as_it_stands_only_where_it_needs_no_more_than_its_tests(self):
        # Every test of the file is public. test_fine.py needs what its test tests and runs as it stands, in a
        # check of the original. test_other.py imports speech at its top, which no test of it uses.
        # The second review: it also ran as it stands, in a check of the original that declared speech beside
        # training; a selection without speech held that as a mixed check that needs adaptation and readiness
        # stopped the job (main stopped it for the undeclared import, the first fix did not stop it). A check
        # that the conversion makes and that declares more than its tests test is a recovered one: its file is
        # written (the file itself, nothing is cut), and it leaves with the capability.
        split = self.converted({
            "tests/test_wf.py": "from pkg.training import train\n\n\n" + SECRET,
            "tests/test_fine.py": "from pkg.training import train\n\n\ndef test_fine():\n    assert train(1) == 2\n",
            "tests/test_other.py": ("from pkg.speech import transcribe\nfrom pkg.training import train\n\n\n"
                                    "def test_other():\n    assert train(1) == 2\n")})
        self.assertEqual((split["test_fine.py::test_fine"]["disposition"], split["test_other.py::test_other"]["disposition"],
                          split["test_other.py::test_other"]["capabilities"]), ("kept", "recovered", ["speech", "training"]))
        written = "tests/test_nanolize_recovered_test_other.py"
        self.assertEqual(self.report["checks_recovered"], {
            "kept-test_fine": {"file": "tests/test_fine.py", "from": "tests/test_fine.py", "capabilities": ["training"], "tests": 1},
            "recovered-test_other": {"file": written, "from": "tests/test_other.py", "capabilities": ["speech", "training"], "tests": 1}})
        self.assertEqual(self.report["recovered_files"]["written"], [written])
        self.assertEqual((self.root / written).read_text().split("\n", 3)[3], (self.root / "tests/test_other.py").read_text())
        self.assertTrue(*pytest_run(self.root, written))
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["speech"])
        self.assertEqual({group: sorted(check["name"] for check in plan["checks"][group])
                          for group in ("retained", "retired", "needs_adaptation")},
                         {"retained": ["kept-test_fine"], "retired": ["recovered-test_other"], "needs_adaptation": []})

WORKFLOW = "name: publish\njobs:\n  build:\n    steps:\n      - run: python -m build\n"
# Tests that read no name of the project: the text of a workflow file, of a license, and a local
# variable that is called like a name the file imports.
LOOSE = '''

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_publish_workflow_builds():
    text = (ROOT / ".github/workflows/publish.yaml").read_text()
    assert "python -m build" in text


def test_license_is_there():
    assert (ROOT / "LICENSE").read_text().startswith("MIT")


def test_shadowed(tmp_path):
    main = tmp_path / "x"
    assert main.name == "x"
'''


class EvidenceTests(Scene):
    """cactus-core: a test that only checked the text of a publish workflow was recovered under the two
    capabilities its check declared, into the file of the tests that do test them, and was the one check
    that failed at delivery. A test took its check's capabilities when it read no name of the contract,
    and nothing after the conversion judges one test of a check."""

    def test_a_test_that_reads_no_name_of_the_contract_is_no_criterion_of_its_checks_capabilities(self):
        manifest, report = self.converted({"tests/tests_meter.py": TESTS + LOOSE, "LICENSE": "MIT\n",
                                           ".github/workflows/publish.yaml": WORKFLOW})
        split = recorded(manifest)
        for name in ("test_license_is_there", "test_shadowed"):
            # The local variable ``main`` is no read of the command the file imports under that name.
            self.assertEqual(split[name], {"id": "tests/tests_meter.py::" + name, "coupled": True, "disposition": "migrate",
                                           "reason": recovered_tests.NO_EVIDENCE, "names": [], "capabilities": ["core"]})
        # A workflow under .github is left out of what an author writes: no candidate could pass the test.
        self.assertEqual(split["test_publish_workflow_builds"], {
            "id": "tests/tests_meter.py::test_publish_workflow_builds", "coupled": True, "disposition": "migrate",
            "reason": "The test, or what it uses of its file, reads .github/workflows/publish.yaml, a file that other "
                      "tools run or obey: no candidate holds it.", "names": [], "capabilities": ["core"]})
        self.assertEqual(report["checks_split"]["meter tests"], {
            "kept": 0, "recovered": 4, "migrate": 5, "internal": 2, "not_behavior": 1,
            "checks": ["recovered-tests_meter-1", "recovered-tests_meter-2"]})
        written = "".join((self.root / name).read_text() for name in report["recovered_files"]["written"])
        for name in ("test_publish_workflow_builds", "test_license_is_there", "test_shadowed", "ROOT"):
            self.assertNotIn(name, written)
        # The job gives them to the designers of the capabilities their check declared.
        plan = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        from nanolize.leaf_test_design import migration_targets
        given, _ = migration_targets(plan)
        self.assertLessEqual({"tests/tests_meter.py::" + name for name in (
            "test_publish_workflow_builds", "test_license_is_there", "test_shadowed")}, {item["test"] for item in given["core"]})

    def test_a_file_that_tools_obey_is_there_where_the_check_froze_it_or_the_manifest_carries_it(self):
        workflow = ".github/workflows/publish.yaml"
        tests = TESTS + ('\n\nfrom pathlib import Path\n\n\ndef test_the_workflow_shouts():\n'
                         '    text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish.yaml").read_text()\n'
                         '    assert main(["build"]) in text.upper()\n')
        files = {**PROJECT, "tests/tests_meter.py": tests, workflow: WORKFLOW}
        frozen = {**MANIFEST, "checks": [{**MANIFEST["checks"][0], "inputs": [*MANIFEST["checks"][0]["inputs"], workflow]},
                                         MANIFEST["checks"][1]]}
        found = {}
        for label, manifest in (("neither", MANIFEST), ("an input of the check", frozen),
                                ("carried", {**MANIFEST, "carry": [workflow]})):
            with tempfile.TemporaryDirectory() as base:
                result, _ = graph_contract.convert(repository(base, files), manifest)
                found[label] = (recorded(result)["test_the_workflow_shouts"]["disposition"],
                                {check["name"]: check for check in result["checks"]}["recovered-tests_meter-1"]["inputs"])
        self.assertEqual(found, {"neither": ("migrate", ["tests/conftest.py", COMMAND]),
                                 "an input of the check": ("recovered", [workflow, "tests/conftest.py", COMMAND]),
                                 "carried": ("recovered", ["tests/conftest.py", COMMAND])})

    def test_a_fixture_a_test_module_and_a_command_show_what_a_test_tests(self):
        conftest = ("import pytest\nfrom meter import Meter\n\n\n@pytest.fixture\ndef total():\n    return 3\n\n\n"
                    "@pytest.fixture\ndef made():\n    return Meter(2)\n")
        support = "from meter import main\n\n\ndef shout(word):\n    return main([word])\n"
        tests = TESTS.replace("from meter._util import _pad\n", "from meter._util import _pad\nfrom .support import shout\n") + (
            "\n\ndef test_through_a_fixture(made):\n    assert made.update() == 1\n"
            "\n\ndef test_a_fixture_that_shows_nothing(total):\n    assert total == 3\n"
            "\n\ndef test_through_a_test_module():\n    assert shout('a') == 'A'\n"
            "\n\ndef test_through_a_command():\n    import subprocess, sys\n"
            "    done = subprocess.run([sys.executable, '-c', 'from meter import main; print(main([\"a\"]))'],\n"
            "                          capture_output=True, text=True)\n    assert done.stdout == 'A\\n'\n")
        manifest, report = self.converted({"tests/tests_meter.py": tests, "tests/conftest.py": conftest,
                                           "tests/support.py": support, "tests/__init__.py": ""})
        split = recorded(manifest)
        self.assertEqual({name: (split[name]["disposition"], split[name]["capabilities"]) for name in (
            "test_through_a_fixture", "test_a_fixture_that_shows_nothing", "test_through_a_test_module",
            "test_through_a_command")}, {
                "test_through_a_fixture": ("recovered", ["core"]),
                # The conftest.py imports the project, and the fixture the test takes reads nothing of it.
                "test_a_fixture_that_shows_nothing": ("migrate", ["core"]),
                # What their check tests, and beside it what they cannot run without.
                "test_through_a_test_module": ("recovered", ["cli", "core"]),
                "test_through_a_command": ("recovered", ["cli", "core"])})
        self.assertEqual(split["test_a_fixture_that_shows_nothing"]["reason"], recovered_tests.NO_EVIDENCE)
        for name in report["recovered_files"]["written"]:
            passed, output = pytest_run(self.root, name)
            self.assertTrue(passed, output)

    def test_a_module_a_test_runs_by_name_is_in_the_contract_where_it_is_a_program_of_it(self):
        tests = TESTS + ("\n\ndef test_the_program_runs():\n    import subprocess, sys\n"
                         "    done = subprocess.run([sys.executable, '-m', 'meter.cli', 'a'], capture_output=True, text=True)\n"
                         "    assert done.stdout == 'A\\n'\n")
        split = recorded(self.converted({"tests/tests_meter.py": tests})[0])
        # No name of the contract lies in that module, and the contract lists no program there.
        self.assertEqual((split["test_the_program_runs"]["disposition"], split["test_the_program_runs"]["names"]),
                         ("migrate", ["meter.cli"]))
        program = PROJECT["meter/cli.py"] + '\n\nif __name__ == "__main__":\n    import sys\n    print(main(sys.argv[1:]))\n'
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**PROJECT, "meter/cli.py": program, "tests/tests_meter.py": tests})
            result, _ = graph_contract.convert(root, MANIFEST)
        self.assertIn("Program meter/cli.py", next(node for node in result["capabilities"] if node["id"] == "cli")["interface"])
        split = recorded(result)
        self.assertEqual((split["test_the_program_runs"]["disposition"], split["test_the_program_runs"]["capabilities"]),
                         ("recovered", ["cli", "core"]))

    def test_a_file_with_a_test_that_shows_nothing_does_not_run_as_it_stands(self):
        manifest = {**MANIFEST, "checks": [{"name": "all tests", "argv": [sys.executable, "-m", "pytest", "tests"],
                                            "capabilities": ["core", "cli"]}]}
        result, report = self.converted({"README.md": "Meter\n", "tests/tests_cli.py": (
            PROJECT["tests/tests_cli.py"] + "\n\ndef test_readme():\n    assert open('README.md').read()\n")}, manifest=manifest)
        split = recorded(result, "all tests")
        self.assertEqual((split["test_main"]["disposition"], split["test_main"]["check"], split["test_readme"]["disposition"],
                          split["test_readme"]["capabilities"]), ("recovered", "recovered-tests_cli", "migrate", ["cli"]))
        self.assertEqual(report["checks_split"]["all tests"]["kept"], 0)
        self.assertNotIn("README", (self.root / "tests/test_nanolize_recovered_tests_cli.py").read_text())


# The project of two optional capabilities again, with modules that say what they export and a command.
SHAPES = {
    "pkg/__init__.py": "__all__ = ['about']\n\n\ndef about():\n    return 'pkg'\n",
    "pkg/training.py": ("__all__ = ['train', 'Trainer', 'reset']\n\n\ndef train(n):\n    return n + 1\n\n\ndef reset():\n    return None\n\n\n"
                        "class Trainer:\n    def __init__(self):\n        self.steps = 0\n\n    def step(self):\n        self.steps += 1\n"
                        "        return self.steps\n\n\ndef _secret():\n    return 0\n"),
    "pkg/cli.py": "__all__ = ['main']\n\n\ndef main(argv=None):\n    print('ok')\n    return 0\n",
    "pkg/__main__.py": "from pkg.cli import main\nraise SystemExit(main())\n",
    "LICENSE": "MIT\n", ".pre-commit-config.yaml": "repos: []\n", ".github/workflows/publish.yaml": WORKFLOW,
}
SHAPES_MANIFEST = {"schema_version": 1, "name": "pkg", "goal": "Train.", "capabilities": [
    {"id": "app", "label": "App", "required": True, "description": "Says what it is.", "paths": ["pkg/__init__.py"]},
    {"id": "training", "label": "Training", "parent": "app", "description": "Trains.", "paths": ["pkg/training.py"]},
    {"id": "cli", "label": "Command", "parent": "app", "description": "Runs.", "paths": ["pkg/cli.py", "pkg/__main__.py"]}],
    "checks": [{"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_wf.py"], "capabilities": ["training"]}]}
LICENSE_TEST = "def test_license():\n    text = (ROOT / 'LICENSE').read_text()\n    assert text.startswith('MIT')\n\n\n"
HEAD = ("from pathlib import Path\n\nimport pytest\nfrom pkg.training import reset, train\n\n"
        "ROOT = Path(__file__).resolve().parents[1]\n\n\n")


class ReviewedEvidenceTests(unittest.TestCase):
    """What a review of the first version of the rule found, each case converted with the real conversion:
    tests that do drive the project were sent to migration as reading no name of it, a test that reads
    nothing of it was still recovered beside something that is written with every test of its file, and
    a package run by its name was a check of the wrong capability."""

    def converted(self, files, check=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = repository(temporary.name, {**SHAPES, **files})
        manifest = {**SHAPES_MANIFEST, "checks": [check]} if check else SHAPES_MANIFEST
        self.manifest, self.report = graph_contract.convert(self.root, manifest)
        return {test["id"].split("::", 1)[1]: (test["disposition"], test["capabilities"], test.get("reason"))
                for record in self.manifest["original_checks"] for test in record["tests"]}

    def passes(self):
        for name in self.report["recovered_files"]["written"]:
            passed, output = pytest_run(self.root, name)
            self.assertTrue(passed, name + "\n" + output)

    def test_a_test_that_may_reach_the_project_in_a_way_no_reading_follows_stays_with_its_check(self):
        kept = ("recovered", ["training"], None)
        fixtures = ("import pytest\nfrom pkg.training import Trainer\n\n\n@pytest.fixture\ndef trainer():\n"
                    "    return Trainer()\n")
        step = "def test_step(trainer):\n    assert trainer.step() == 1\n\n\n" + SECRET
        cases = {
            "a star import of the project": ({"tests/test_wf.py": (
                "from pkg.training import *\n\n\ndef test_star():\n    assert train(1) == 2\n\n\n" + SECRET)}, "test_star"),
            "a fixture that the conftest.py imports": ({
                "tests/__init__.py": "", "tests/fixtures.py": fixtures, "tests/conftest.py": "from .fixtures import trainer  # noqa\n",
                "tests/test_wf.py": step}, "test_step"),
            "a fixture of a module that the conftest.py names in pytest_plugins": ({
                "tests/__init__.py": "", "tests/fixtures.py": fixtures, "tests/conftest.py": "pytest_plugins = ['tests.fixtures']\n",
                "tests/test_wf.py": step}, "test_step"),
            "a base class of a test module that sets the object up": ({
                "tests/__init__.py": "",
                "tests/base.py": ("import unittest\nfrom pkg.training import Trainer\n\n\nclass Case(unittest.TestCase):\n"
                                  "    def setUp(self):\n        self.trainer = Trainer()\n"),
                "tests/test_wf.py": ("from .base import Case\n\n\nclass TestTrain(Case):\n    def test_step(self):\n"
                                     "        self.assertEqual(self.trainer.step(), 1)\n\n\n" + SECRET)}, "TestTrain::test_step"),
            "a program that the test starts": ({"tests/test_wf.py": (
                "import os\nimport subprocess\nimport sys\n\n\ndef test_starts():\n"
                "    done = subprocess.run(sys.executable + ' -m pkg', shell=True, capture_output=True, text=True,\n"
                "                          env={**os.environ, 'PYTHONPATH': os.getcwd()})\n"
                "    assert done.stdout == 'ok\\n'\n\n\n" + SECRET)}, "test_starts"),
        }
        for label, (files, name) in cases.items():
            with self.subTest(label):
                self.assertEqual(self.converted(files)[name], kept)
                self.passes()
        # Tests that lie inside the package and import relatively: no reading follows such an import.
        check = {"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q", "pkg/tests/test_rel.py"], "capabilities": ["training"]}
        split = self.converted({"pkg/tests/__init__.py": "", "pkg/tests/test_rel.py": (
            "from ..training import train\n\n\ndef test_rel():\n    assert train(1) == 2\n\n\n" + SECRET)}, check)
        self.assertEqual(split["test_rel"], kept)

    def test_what_is_written_for_every_test_of_a_file_shows_nothing_of_one_test(self):
        # The cactus case in three more shapes: the test of the license was recovered under training beside
        # an autouse fixture or a statement of the file's top that calls the project, and where a local
        # variable of it was called like a fixture of the conftest.py that does.
        gone = ("migrate", ["training"], recovered_tests.NO_EVIDENCE)
        train = "def test_train():\n    assert train(1) == 2\n\n\n"
        cases = {
            "an autouse fixture of the file": {"tests/test_wf.py": (
                HEAD + "@pytest.fixture(autouse=True)\ndef clean():\n    reset()\n\n\n" + train + LICENSE_TEST + SECRET)},
            "a statement of the file's top level": {"tests/test_wf.py": HEAD + "reset()\n\n\n" + train + LICENSE_TEST + SECRET},
            "a local variable called like a fixture of the conftest.py": {
                "tests/conftest.py": ("import pytest\nfrom pkg.training import train\n\n\n@pytest.fixture\ndef text():\n"
                                      "    return str(train(1))\n"),
                "tests/test_wf.py": HEAD + train + LICENSE_TEST + SECRET},
            "a local variable called like a helper of the file": {"tests/test_wf.py": (
                HEAD + "def text():\n    return str(train(1))\n\n\n" + train + LICENSE_TEST + SECRET)},
        }
        for label, files in cases.items():
            with self.subTest(label):
                split = self.converted(files)
                self.assertEqual((split["test_license"], split["test_train"]), (gone, ("recovered", ["training"], None)))
                written = "".join((self.root / name).read_text() for name in self.report["recovered_files"]["written"])
                self.assertNotIn("test_license", written)
                self.passes()
        # A fixture that the test does ask for shows what it tests, by a parameter or by usefixtures.
        split = self.converted({
            "tests/conftest.py": ("import pytest\nfrom pkg.training import Trainer\n\n\n@pytest.fixture\ndef trainer():\n"
                                  "    return Trainer()\n"),
            "tests/test_wf.py": ("import pytest\n\n\ndef test_takes(trainer):\n    assert trainer.step() == 1\n\n\n"
                                 "@pytest.mark.usefixtures('trainer')\ndef test_uses():\n    assert True\n\n\n" + SECRET)})
        self.assertEqual((split["test_takes"][0], split["test_uses"][0]), ("recovered", "recovered"))

    def test_a_package_that_a_test_runs_by_its_name_is_a_check_of_what_owns_its_main_module(self):
        # ``python -m pkg`` runs pkg/__main__.py, which belongs to the command; the name recorded for it was
        # ``pkg``, whose __init__.py belongs to a capability every selection holds. The check was declared for
        # that one, and a selection without the command kept a check that no candidate could pass.
        check = {"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_wf.py"], "capabilities": ["cli"]}
        runs = ("import os\nimport subprocess\nimport sys\n\n\ndef test_runs():\n"
                "    done = subprocess.run([sys.executable, '-m', 'pkg'], capture_output=True, text=True,\n"
                "                          env={**os.environ, 'PYTHONPATH': os.getcwd()})\n"
                "    assert done.stdout == 'ok\\n'\n\n\n"
                "def test_runs_the_module():\n"
                "    assert subprocess.run([sys.executable, '-m', 'pkg.cli'], env={**os.environ, 'PYTHONPATH': os.getcwd()}).returncode == 0\n\n\n"
                + SECRET)
        split = self.converted({"tests/test_wf.py": runs}, check)
        self.assertEqual((split["test_runs"], split["test_runs_the_module"]),
                         (("recovered", ["cli"], None), ("recovered", ["cli"], None)))
        self.passes()
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["cli"])
        self.assertEqual({group: sorted(item["name"] for item in plan["checks"][group]) for group in ("retained", "retired")},
                         {"retained": [], "retired": ["recovered-test_wf"]})
        # Whatever its check declared, the test cannot run without the command: a check of training
        # that runs the package by its name leaves with the command too.
        split = self.converted({"tests/test_wf.py": runs})
        self.assertEqual((split["test_runs"], split["test_runs_the_module"]),
                         (("recovered", ["cli", "training"], None), ("recovered", ["cli", "training"], None)))
        # The same where the package's own file belongs to a capability without a contract of its own:
        # nothing of ``pkg`` itself is in a contract, and the test was said to read no name of the project.
        split = self.converted({"pkg/__init__.py": "", "tests/test_wf.py": runs.split("def test_runs_the_module")[0] + SECRET}, check)
        self.assertEqual(split["test_runs"], ("recovered", ["cli"], None))
        self.assertNotIn("cli", self.report["external_capabilities_without_check"])

    def test_a_file_that_a_test_makes_for_itself_is_no_file_of_the_repository(self):
        # The repository has a .pre-commit-config.yaml at its top. A test that writes one of that name into a
        # temporary directory was said to read the repository's, and left the acceptance for it.
        split = self.converted({"tests/test_wf.py": (
            "import os\nfrom pathlib import Path\nfrom pkg.training import train\n\nROOT = Path(__file__).resolve().parents[1]\n"
            "HERE = os.path.dirname(__file__)\n\n\n"
            "def test_writes_config(tmp_path):\n    (tmp_path / '.pre-commit-config.yaml').write_text('repos: []')\n"
            "    assert train(1) == 2\n\n\n"
            "def test_names_config():\n    assert train(1) == 2 and '.pre-commit-config.yaml'.endswith('.yaml')\n\n\n"
            "def test_reads_config():\n    assert train(1) == 2 and (ROOT / '.pre-commit-config.yaml').read_text()\n\n\n"
            "def test_reads_workflow():\n"
            "    assert train(1) == 2 and open(os.path.join(HERE, '..', '.github', 'workflows', 'publish.yaml')).read()\n\n\n"
            + SECRET)})
        tool = "The test, or what it uses of its file, reads %s, a file that other tools run or obey: no candidate holds it."
        self.assertEqual({name: split[name] for name in split if name != "test_secret"}, {
            "test_writes_config": ("recovered", ["training"], None), "test_names_config": ("recovered", ["training"], None),
            "test_reads_config": ("migrate", ["training"], tool % ".pre-commit-config.yaml"),
            "test_reads_workflow": ("migrate", ["training"], tool % ".github/workflows/publish.yaml")})
        self.passes()

    def test_a_file_that_tools_obey_is_seen_however_the_test_gets_to_the_repository(self):
        # The second review: after the fix above a tool file was seen only where its name was joined to the
        # place of the test file, and in nine other spellings the test was recovered again into a check no
        # candidate can pass. Every way to name the repository's file counts; what the test makes in a
        # temporary directory, or only compares, does not.
        reads = {
            "cwd_string": "open('.github/workflows/publish.yaml').read()",
            "cwd_path": "Path('.github/workflows/publish.yaml').read_text()",
            "cwd_os_join": "open(os.path.join('.github', 'workflows', 'publish.yaml')).read()",
            "joinpath": "ROOT.joinpath('.github', 'workflows', 'publish.yaml').read_text()",
            "joinpath_one": "ROOT.joinpath('.github/workflows/publish.yaml').read_text()",
            "constant": "(ROOT / WORKFLOW_FILE).read_text()",
            "format": "open(f'{ROOT}/.github/workflows/publish.yaml').read()",
            "rootpath": "(request.config.rootpath / '.github' / 'workflows' / 'publish.yaml').read_text()",
            "fixture": "(repo_root / '.github' / 'workflows' / 'publish.yaml').read_text()",
            # A verifier: the first part is a call with the path's beginning, Path('.github') / ...
            "constructor": "(Path('.github') / 'workflows' / 'publish.yaml').read_text()",
            "constructor_two": "(Path(ROOT, '.github', 'workflows') / 'publish.yaml').read_text()"}
        makes = {
            "made_join": "(tmp_path / '.github' / 'workflows' / 'publish.yaml').parent.mkdir(parents=True) is None",
            "made_variable": "(target / '.pre-commit-config.yaml').write_text('repos: []')",
            "made_call": "tmp_path.joinpath('.pre-commit-config.yaml').write_text('repos: []')",
            "made_os_join": "open(os.path.join(str(tmp_path), '.pre-commit-config.yaml'), 'w').write('repos: []')",
            "made_format": "open(f'{tmp_path}/.pre-commit-config.yaml', 'w').write('repos: []')",
            "made_tmpdir": "tmpdir.join('.pre-commit-config.yaml').write('repos: []') is None",
            "made_constructor": "(Path(tmp_path, '.github') / 'workflows' / 'publish.yaml').parent.mkdir(parents=True) is None",
            "compared": "'.pre-commit-config.yaml' != 'x' and '.pre-commit-config.yaml'.startswith('.')"}
        takes = {"rootpath": "request", "fixture": "repo_root", "made_tmpdir": "tmpdir", "made_variable": "tmp_path",
                 **dict.fromkeys(("made_join", "made_call", "made_os_join", "made_format", "made_constructor"), "tmp_path")}
        tests = "".join("def test_%s(%s):\n%s    assert train(1) == 2 and %s\n\n\n" % (
            name, takes.get(name, ""), "    target = tmp_path / 'repo'\n    target.mkdir()\n" if name == "made_variable" else "", body)
            for name, body in {**reads, **makes}.items())
        split = self.converted({
            "tests/conftest.py": ("from pathlib import Path\n\nimport pytest\n\n\n@pytest.fixture\ndef repo_root():\n"
                                  "    return Path(__file__).resolve().parents[1]\n"),
            "tests/test_wf.py": ("import os\nfrom pathlib import Path\nfrom pkg.training import train\n\n"
                                 "ROOT = Path(__file__).resolve().parents[1]\nWORKFLOW_FILE = '.github/workflows/publish.yaml'\n\n\n"
                                 + tests + SECRET)})
        tool = "The test, or what it uses of its file, reads .github/workflows/publish.yaml, a file that other tools run or obey: no candidate holds it."
        self.assertEqual({name: split["test_" + name] for name in reads}, dict.fromkeys(reads, ("migrate", ["training"], tool)))
        self.assertEqual({name: split["test_" + name] for name in makes}, dict.fromkeys(makes, ("recovered", ["training"], None)))
        self.passes()


class JobSideTests(unittest.TestCase):
    def test_a_written_file_is_its_contract_checks_own_and_a_controller_is_told_it_runs_upstream_tests(self):
        recovered = {"name": "recovered-tests_meter", "role": "contract", "argv": ["pytest", CORE], "test_nodes": [CORE]}
        designed = {"name": "contract-core-1", "role": "contract", "argv": ["pytest", "tests/nanolize_contracts/core/test_a.py"],
                    "test_nodes": ["tests/nanolize_contracts/core/test_a.py"]}
        other = {"name": "mine", "role": "contract", "argv": ["pytest", "tests/test_mine.py"], "test_nodes": ["tests/test_mine.py"]}
        plan = {"manifest": {"checks": [recovered, designed, other]}}
        self.assertEqual(leaf_assignment._designed(plan), {CORE: {"recovered-tests_meter"},
                                                           "tests/nanolize_contracts/core/test_a.py": {"contract-core-1"}})
        self.assertEqual([job_contract.kind(check) for check in (recovered, designed, other)],
                         ["upstream_test", "leaf_test", "leaf_test"])


if __name__ == "__main__":
    unittest.main()
