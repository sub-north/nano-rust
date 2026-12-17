# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of contract conversion and of how tests are recognised, second round: a conversion
takes apart only what the last commit holds (B94); the project's own pytest naming decides which
functions and classes are tests (B97b); a replay keeps every argument of its command where it
stands (N2); every reader lists the tests a class inherits (N3); and a test that its check's -k,
-m or --deselect deselects is recorded as never run by it (N7)."""
import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_original_replay as replay_fixture
from nanolize import (capabilities, failure_digest, graph_contract, original_checks, original_replay, recovered_tests,
                      rewrite)
from nanolize import repository as repository_module
from test_recovered_tests import MANIFEST, PROJECT, TESTS, pytest_run, recorded, repository
from test_regressions_prejob import PRIVATE, PRIVATE_TEST, Case, InheritedTestTests, check

ENV = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
EXTRA = "\n\ndef test_only_in_the_working_tree():\n    assert format_interval(120) == '02:00'\n"


def git(root, *argv):
    return subprocess.run(["git", *argv], cwd=root, capture_output=True, text=True)


def collected(root, *argv, env=None):
    """The node ids pytest collects in ``root`` with ``argv`` (``env``: more of its environment)."""
    run = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *argv],
                         cwd=root, capture_output=True, text=True, timeout=300, env={**ENV, **(env or {})})
    return [line for line in run.stdout.splitlines() if "::" in line]


class UncommittedOriginalTests(Case):
    """B94: a test file is taken apart only as the last commit holds it."""

    def test_an_uncommitted_change_of_an_original_test_file_is_not_recovered(self):
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        (self.root / "tests/tests_meter.py").write_text(TESTS + EXTRA)
        result, report = graph_contract.convert(self.root, MANIFEST)
        # Before: the test that only the working tree holds was written into a recovered file, which the report's
        # command committed alone; once the owner discarded the edit, it was an acceptance criterion all the same.
        self.assertEqual(report["recovery_skipped_files"], {"tests/tests_meter.py": "uncommitted_changes"})
        self.assertEqual((report["recovered_files"]["written"], report["recovered_files"]["commit"]), ([], []))
        self.assertEqual((report["checks_split"], report["checks_recovered"]), ({}, {}))
        self.assertIn("Commit or discard its changes, then convert again", " ".join(report["limitations"]))
        # The check left whole: its tests are recorded as a reading finds them, and none is a criterion.
        self.assertEqual(next(entry for entry in result["original_checks"] if entry["name"] == "meter tests")["left_out"],
                         "private_structure")
        self.assertEqual(recorded(result)["test_only_in_the_working_tree"],
                         {"id": "tests/tests_meter.py::test_only_in_the_working_tree", "coupled": False})
        self.assertEqual(git(self.root, "status", "--porcelain").stdout, " M tests/tests_meter.py\n")
        # Committed, the file is taken apart, the new test with the others.
        self.assertEqual(git(self.root, "commit", "-qam", "a new test").returncode, 0)
        result, report = graph_contract.convert(self.root, MANIFEST)
        self.assertNotIn("recovery_skipped_files", report)
        self.assertEqual(recorded(result)["test_only_in_the_working_tree"]["disposition"], "recovered")

    def test_an_untracked_test_file_is_held_and_the_committed_file_of_its_check_is_taken_apart(self):
        extra = "from meter import format_interval\n" + PRIVATE + "\n\ndef test_two_minutes():\n" \
                "    assert format_interval(120) == '02:00'\n" + PRIVATE_TEST
        both = {**MANIFEST, "checks": [check("both", "tests/tests_meter.py", "tests/tests_extra.py"), MANIFEST["checks"][1]]}
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        (self.root / "tests/tests_extra.py").write_text(extra)
        result, report = graph_contract.convert(self.root, both)
        self.assertEqual(report["recovery_skipped_files"], {"tests/tests_extra.py": "uncommitted_changes"})
        split = recorded(result, "both")
        self.assertEqual(next(entry for entry in result["original_checks"] if entry["name"] == "both")["left_out"], "split")
        self.assertEqual(split["test_format_interval"]["disposition"], "recovered")
        # The held file's tests left with their check, judged by a reading alone.
        self.assertEqual((split["test_two_minutes"], split["test_pad"]["coupled"]),
                         ({"id": "tests/tests_extra.py::test_two_minutes", "coupled": False}, True))
        self.assertFalse([name for name in report["recovered_files"]["written"] if "extra" in name])

    def test_files_written_from_a_test_file_that_waits_for_its_commit_are_not_stale(self):
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        _, report = graph_contract.convert(self.root, MANIFEST)
        written = report["recovered_files"]["written"]
        subprocess.run(report["recovered_files"]["command"], shell=True, cwd=self.root, check=True, capture_output=True)
        (self.root / "tests/tests_meter.py").write_text(TESTS + EXTRA)
        _, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual((report["recovered_files"]["stale"], report["recovery_skipped_files"]),
                         ([], {"tests/tests_meter.py": "uncommitted_changes"}))
        self.assertTrue(all((self.root / name).is_file() for name in written))


class PytestNamingTests(unittest.TestCase):
    """B97b: python_classes and python_functions decide which functions of a test file are tests."""

    CONFIG = "[tool:pytest]\npython_files = check_*.py\npython_functions = check_*\npython_classes = Spec\n"
    TEXT = ("import unittest\n\n\nclass SpecA:\n    def check_a(self):\n        assert True\n\n"
            "    def test_b(self):\n        assert True\n\n\nclass SpecB(SpecA):\n    def check_own(self):\n        assert True\n\n\n"
            "class TestNot:\n    def check_c(self):\n        assert True\n\n\n"
            "class Cases(unittest.TestCase):\n    def test_c(self):\n        pass\n\n    def check_d(self):\n        pass\n\n\n"
            "def check_e():\n    assert True\n\n\ndef test_f():\n    assert True\n")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def test_the_configuration_names_tests_and_pytests_own_names_stand_without_it(self):
        self.assertEqual(repository_module.pytest_naming(self.root), (("Test",), ("test",)))
        self.write({"setup.cfg": self.CONFIG, "pkg/__init__.py": "", "pkg/check_values.py": "def check_one():\n    assert 1\n"})
        naming = repository_module.pytest_naming(self.root)
        self.assertEqual(naming, (("Spec",), ("check_*",)))
        data = (self.root / "pkg/check_values.py").read_bytes()
        self.assertEqual((repository_module.holds_tests(data), repository_module.holds_tests(data, naming)), (False, True))
        for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@e.test", "commit", "-qm", "x"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        # Before: pytest collected check_one, and the snapshot called its file production source.
        self.assertEqual(repository_module.collect_snapshot(self.root)["files"]["pkg/check_values.py"]["kind"], "test")
        self.assertEqual(collected(self.root, "pkg"), ["pkg/check_values.py::check_one"])
        self.assertTrue(failure_digest._is_test(str(self.root), "pkg/check_values.py"))

    def test_every_reader_lists_the_tests_pytest_collects_under_the_configured_names(self):
        self.write({"setup.cfg": self.CONFIG, "check_things.py": self.TEXT})
        naming = repository_module.pytest_naming(self.root)
        pytest_ids = [line.split("::", 1)[1] for line in collected(self.root, "check_things.py")]
        self.assertEqual(pytest_ids, ["SpecA::check_a", "SpecB::check_a", "SpecB::check_own", "Cases::test_c", "check_e"])
        tree = ast.parse(self.TEXT)
        self.assertEqual([name for name, _, _ in original_checks.functions(tree, naming)], pytest_ids)
        self.assertEqual([name for name, _, _ in recovered_tests.Module(self.TEXT, naming).tests], pytest_ids)
        self.assertEqual([name for name, _, _ in repository_module.pytest_tests(tree, naming)], pytest_ids)
        # Without a configuration, pytest's own names.
        (self.root / "setup.cfg").unlink()
        self.assertEqual([name for name, _, _ in repository_module.pytest_tests(tree, repository_module.pytest_naming(self.root))],
                         ["Cases::test_c", "test_f"])

    def test_a_test_module_a_check_runs_by_name_is_found_by_the_configured_names(self):
        self.write({"pytest.ini": "[pytest]\npython_functions = bench_*\n", "pkg/__init__.py": "",
                    "pkg/microbench.py": "def bench_fast():\n    assert sum(range(3)) == 3\n"})
        checks = [{"name": "bench", "argv": [sys.executable, "-m", "pytest", "pkg/microbench.py"]}]
        inventory = {"pkg/__init__.py": {}, "pkg/microbench.py": {}}
        self.assertEqual(rewrite.run_test_modules(self.root, checks, inventory, set(inventory)), [["pkg/microbench.py"]])
        (self.root / "pytest.ini").write_text("[pytest]\n")
        self.assertEqual(rewrite.run_test_modules(self.root, checks, inventory, set(inventory)), [[]])

    def test_a_conversion_takes_a_left_out_check_apart_by_the_configured_names(self):
        tests = ("from meter import format_interval\n" + PRIVATE + "\n\ndef check_interval():\n"
                 "    assert format_interval(61) == '01:01'\n\n\ndef check_pad():\n    assert _pad('a', 2) == 'a '\n\n\n"
                 "def test_not_collected():\n    assert format_interval(0) == '00:00'\n")
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {**PROJECT, "pytest.ini": "[pytest]\npython_functions = check_\n",
                                     "tests/checks_meter.py": tests})
            manifest = {**MANIFEST, "checks": [check("checks", "tests/checks_meter.py")]}
            result, _ = graph_contract.convert(root, manifest)
            split = recorded(result, "checks")
            self.assertEqual({name: test["disposition"] for name, test in split.items()},
                             {"check_interval": "recovered", "check_pad": "internal"})
            written = "tests/test_nanolize_recovered_checks_meter.py"
            self.assertEqual(collected(root, written), [written + "::check_interval"])
            passed, output = pytest_run(root, written)
            self.assertTrue(passed, output)


class ReplayCommandTests(unittest.TestCase):
    """N2: a replay keeps every argument of its command where it stands, the value of any option too."""

    def entry(self, argv, files):
        return {"name": "tests", "files": files, "check": {"name": "tests", "argv": argv, "capabilities": ["core"]}}

    def test_every_argument_stays_where_it_stands_and_only_the_targets_change(self):
        python = ["python", "-m", "pytest"]
        known = recovered_tests.places({"tests/a.py", "tests/b.py", "setup.cfg"})
        EVERY = original_replay.EVERY_TEST  # the last option: the run goes on past a failure
        for given, expected in (
                (["--show-capture", "no", "tests"], {"tests/a.py": ["--show-capture", "no", "tests/a.py", EVERY],
                                                     "tests/b.py": ["--show-capture", "no", "tests/b.py", EVERY]}),
                (["--durations-min", "1.0", "tests", "--reruns", "3"],
                 {"tests/a.py": ["--durations-min", "1.0", "tests/a.py", "--reruns", "3", EVERY],
                  "tests/b.py": ["--durations-min", "1.0", "tests/b.py", "--reruns", "3", EVERY]}),
                (["tests/a.py::test_x", "tests/b.py", "--show-capture", "no"],
                 {"tests/a.py": ["tests/a.py::test_x", "--show-capture", "no", EVERY],
                  "tests/b.py": ["tests/b.py", "--show-capture", "no", EVERY]}),
                (["-c", "setup.cfg", "-q"], {"tests/a.py": ["-c", "setup.cfg", "-q", "tests/a.py", EVERY],
                                             "tests/b.py": ["-c", "setup.cfg", "-q", "tests/b.py", EVERY]})):
            with self.subTest(given=given):
                runs = original_replay.commands(self.entry(python + given, ["tests/a.py", "tests/b.py"]), 60, known)
                self.assertEqual({file: run["argv"] for file, run in runs},
                                 {file: python + argv for file, argv in expected.items()})


class ReplayShowCaptureTests(replay_fixture.Scene, unittest.TestCase):
    """N2: a replay of a check whose command gives --show-capture a value runs its file."""
    RECOVER = False

    def arrange(self):
        for item in self.manifest["checks"]:
            item["argv"] = [*item["argv"][:-1], "--show-capture", "no", item["argv"][-1]]

    def test_the_replay_runs_the_file_with_the_options_value(self):
        # Before: "no" was left out, and pytest refused "--show-capture tests/test_util.py": nothing ran.
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        (check_record,) = record["checks"]
        (ran,) = check_record["files"]
        self.assertEqual((ran["original"]["status"], ran["original"]["cases"]["executed"]), ("passed", 7))
        self.assertEqual(record["summary"]["public"]["original_passed"], 3)


class InheritedTestReaderTests(Case):
    """N3: the record of a check left whole and the facts step list the tests a class inherits."""

    def test_every_reader_lists_inherited_tests_as_pytest_collects_them(self):
        text = InheritedTestTests.TEXT
        expected = ["TestBase::test_total", "TestFive::test_total", "TestFive::test_pad", "TestMixed::test_mixed"]
        self.assertEqual([name for name, _, _ in original_checks.functions(ast.parse(text))], expected)
        manifest = {**MANIFEST, "checks": [check("inherit", "tests/test_inherit.py")]}
        result, _ = self.converted({**PROJECT, "tests/test_inherit.py": text}, manifest, recover=False)
        # Before: TestFive::test_total and TestMixed::test_mixed had no entry, though pytest runs them.
        self.assertEqual({name: test["coupled"] for name, test in recorded(result, "inherit").items()},
                         {"TestBase::test_total": False, "TestFive::test_total": False, "TestFive::test_pad": True,
                          "TestMixed::test_mixed": False})
        self.assertEqual([name.split("::", 1)[1] for name in collected(self.root, "tests/test_inherit.py")], expected)
        listed = repository_module.pytest_tests(ast.parse((self.root / "tests/test_inherit.py").read_text()),
                                                repository_module.pytest_naming(self.root))
        self.assertEqual([name for name, _, _ in listed], expected)

    def test_an_inherited_test_is_judged_by_its_own_code_and_not_its_neighbours(self):
        tree = ast.parse("from meter import Meter\n" + PRIVATE + "\n\nclass Base:\n    def test_public(self):\n"
                         "        assert Meter(1).total == 1\n\n    def test_private(self):\n        assert _pad('a', 2)\n\n\n"
                         "class TestChild(Base):\n    pass\n")
        found = {name: (function, owner) for name, function, owner in original_checks.functions(tree)}
        self.assertEqual(list(found), ["TestChild::test_public", "TestChild::test_private"])
        part = ast.unparse(original_checks.reduced(tree, *found["TestChild::test_public"]))
        self.assertIn("class TestChild(Base):", part)
        self.assertIn("def test_public", part)
        self.assertNotIn("_pad", part)


SLOW = ("import pytest\nfrom meter import format_interval, Meter\n" + PRIVATE + "\n\n@pytest.mark.slow\n"
        "def test_slow_interval():\n    assert format_interval(3600) == '60:00'\n\n\n"
        "def test_interval():\n    assert format_interval(61) == '01:01'\n\n\n"
        "class TestMeter:\n    pytestmark = pytest.mark.slow\n\n    def test_total(self):\n        assert Meter(2).total == 2\n\n\n"
        "@pytest.mark.parametrize('seconds, text', [(0, '00:00'), pytest.param(7200, '120:00', marks=pytest.mark.slow)])\n"
        "def test_cases(seconds, text):\n    assert format_interval(seconds) == text\n" + PRIVATE_TEST)


# A test file with a parametrized test of three cases beside a test of private structure, and one of
# public tests alone (a conversion keeps it as it stands).
CASES = ("import pytest\nfrom meter import format_interval, Meter\n" + PRIVATE + "\n\n"
         "def test_a():\n    assert format_interval(61) == '01:01'\n\n\n"
         "class TestA:\n    def test_x(self):\n        assert Meter(2).total == 2\n\n\n"
         "@pytest.mark.parametrize('seconds, text', [(0, '00:00'), (60, '01:00'), (7200, '120:00')])\n"
         "def test_p(seconds, text):\n    assert format_interval(seconds) == text\n" + PRIVATE_TEST)
PUBLIC = ("import pytest\nfrom meter import format_interval\n\n\ndef test_one():\n"
          "    assert format_interval(61) == '01:01'\n\n\n"
          "@pytest.mark.parametrize('seconds, text', [(0, '00:00'), (60, '01:00')])\n"
          "def test_two(seconds, text):\n    assert format_interval(seconds) == text\n")


class ExpressionGrammarTests(unittest.TestCase):
    """N7: the -k and -m expressions of a command, read as pytest reads them."""

    def test_an_expression_is_parsed_by_pytests_grammar(self):
        parse = recovered_tests.parse_expression
        self.assertEqual(parse("not slow and (fast or x[1-2])"),
                         ("and", [("not", ("name", "slow", None)), ("or", [("name", "fast", None), ("name", "x[1-2]", None)])]))
        self.assertEqual(parse("phase(number=1, kind='a b')"), ("name", "phase", {"number": 1, "kind": "a b"}))
        self.assertEqual(parse("  "), ("empty",))
        for refused in ("slow and", "(slow", "slow)", "a @ b", "phase(number=x)", "phase(if=1)", "'open", "a\nb"):
            with self.subTest(refused=refused), self.assertRaises(ValueError):
                parse(refused)

    def test_the_last_expression_of_each_option_counts_with_the_configurations_before_the_commands(self):
        expressions = recovered_tests.expressions
        python = [sys.executable, "-m", "pytest"]
        self.assertEqual(expressions(python + ["-k", "a", "-kb", "-m=fast", "tests"]), {"-k": "b", "-m": "fast"})
        self.assertEqual(expressions(python + ["-xvk", "slow", "-rk", "-p", "-k", "-q"]), {"-k": "slow"})
        self.assertEqual(expressions(python + ["-k", "  ", "-m", ""]), {})
        self.assertEqual(expressions(python + ["-q"], ["-m", "not slow"]), {"-m": "not slow"})
        self.assertEqual(expressions(python + ["-m", "fast"], ["-m", "not slow"]), {"-m": "fast"})
        self.assertIsNone(expressions(python + ["-Zk", "slow"]))  # a plugin's option: -Z may take "k" as its value
        self.assertIsNone(expressions(python + ["tests", "-k"]))
        self.assertEqual(expressions(["tox", "-e", "py", "-k", "x"]), {})
        self.assertEqual(recovered_tests.addopts({"addopts": "-q -m 'not slow'"}, {"env": {"PYTEST_ADDOPTS": "-k fast"}}),
                         ["-q", "-m", "not slow", "-k", "fast"])
        self.assertIsNone(recovered_tests.addopts({"addopts": "-m 'not"}, {}))


class SelectionTests(Case):
    """N7: a test its check's -k, -m or --deselect deselects never ran in that check, and is recorded so."""

    def read(self, files, path, *options, env=None, above=None):
        """{test: True, False or None}: what a conversion reads of the file ``path`` for the check
        ``pytest <options> <path>`` in a repository of ``files``, after every certain verdict was
        compared with what pytest collects there for that command. ``above``: files of the directory
        the repository lies in."""
        base = Path(tempfile.mkdtemp(dir=self.base))
        for name, text in (above or {}).items():
            (base / name).write_text(text)
        root = self.root = repository(base, files)
        check = {"argv": [sys.executable, "-m", "pytest", *options, path], "env": env or {}}
        settings = repository_module.pytest_settings(root)
        given = recovered_tests.addopts(settings, check)
        trees = {option: recovered_tests.parse_expression(text)
                 for option, text in recovered_tests.expressions(check["argv"], given).items()}
        context = recovered_tests._Context({name: text for name, text in files.items() if name.endswith(".py")},
                                           list(files), settings, None)
        deselected = recovered_tests.deselections(check["argv"], given)
        found = recovered_tests._selected(trees, path, recovered_tests.Module(files[path]), context, [*given, *check["argv"]],
                                          deselected, set(deselected) - set(recovered_tests.deselections(check["argv"])))
        ran = {line.split("::", 1)[1].split("[")[0] for line in collected(root, *options, path, env=env)}
        for name, value in found.items():
            if value is not None:
                self.assertEqual(value, name in ran, "%s under %s: read %s, and pytest %s" % (
                    name, " ".join(options), value, "collects it" if name in ran else "does not collect it"))
        return found

    def compared(self, files, checks):
        """A conversion of the manifest's ``checks`` in a repository of ``files``, compared with pytest:
        ``(result, report, lost, strays)``. ``lost`` are the cases an original check ran of a test it
        records as kept or recovered that the check made for that test does not run: (the original
        check, the test, the cases). ``strays`` are the cases a made check runs that no original
        check ran: (the made check, the test, the cases)."""
        self.root = repository(Path(tempfile.mkdtemp(dir=self.base)), files)
        result, report = graph_contract.convert(self.root, {**MANIFEST, "checks": checks})

        def cases(item):
            found = {}
            for line in collected(self.root, *item["argv"][3:], env=item.get("env")):
                name, bracket, case = line.split("::", 1)[1].partition("[")
                found.setdefault(name, set()).add(bracket + case)
            return found
        made = {item["name"]: cases(item) for item in result["checks"]
                if recovered_tests.is_recovered_check(item) or item["name"].startswith("kept-")}
        lost, ran = [], {}
        for original in checks:
            before = cases(original)
            for name, found in before.items():
                ran.setdefault(name, set()).update(found)
            record = next((item for item in result.get("original_checks", []) if item["name"] == original["name"]), {})
            for test in record.get("tests", []):
                name = test["id"].split("::", 1)[1]
                if test.get("disposition") in {"kept", "recovered"}:
                    gone = before.get(name, set()) - made.get(test.get("check"), {}).get(name, set())
                    lost += [(original["name"], name, sorted(gone))] if gone else []
        strays = [(check, name, sorted(found - ran.get(name, set()))) for check, tests in made.items()
                  for name, found in tests.items() if found - ran.get(name, set())]
        return result, report, lost, strays

    def run_argv(self, argv):
        """Whether the command passes in the repository, and the node ids it collects."""
        run = subprocess.run([*argv, "-p", "no:cacheprovider"], cwd=self.root, capture_output=True, text=True,
                             timeout=300, env=ENV)
        return run.returncode == 0, run.stdout + run.stderr

    def test_a_test_a_mark_expression_deselects_is_recorded_as_deselected_and_not_written(self):
        manifest = {**MANIFEST, "checks": [check("fast", "tests/test_slow.py", "-m", "not slow")]}
        result, report = self.converted({**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n",
                                         "tests/test_slow.py": SLOW}, manifest)
        split = recorded(result, "fast")
        # Before: every public test was recorded as recovered, though the check never ran the slow ones.
        self.assertEqual({name: test["disposition"] for name, test in split.items()},
                         {"test_slow_interval": "deselected", "test_interval": "recovered",
                          "TestMeter::test_total": "deselected", "test_cases": "recovered", "test_pad": "internal"})
        self.assertEqual(split["test_slow_interval"], {"id": "tests/test_slow.py::test_slow_interval", "coupled": False,
                                                       "disposition": "deselected", "reason": recovered_tests.DESELECTED})
        self.assertEqual(report["checks_split"]["fast"]["deselected"], 2)
        written = "tests/test_nanolize_recovered_test_slow.py"
        text = (self.root / written).read_text()
        self.assertNotIn("test_slow_interval", text)
        self.assertNotIn("class TestMeter", text)
        (made,) = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
        self.assertEqual(made["argv"][-3:], ["-m", "not slow", written])  # the slow case of test_cases stays out
        passed, output = self.run_argv(made["argv"])
        self.assertTrue(passed, output)
        self.assertIn("1 deselected", output)
        # The job: no gap and no criterion, and on neither side of public.
        outcome = original_checks.outcome(result["original_checks"])
        deselected = outcome["checks"][0]["tests"]["tests/test_slow.py::test_slow_interval"]
        self.assertEqual(deselected, {"state": "excluded", "public": None, "reason": recovered_tests.DESELECTED})
        self.assertEqual((outcome["summary"]["unverified"], outcome["summary"]["public_unverified"]), (0, 0))
        self.assertEqual(original_checks.kind(split["test_slow_interval"]), "set_aside")
        plan = capabilities.plan_capabilities(self.root, result, excluded=[])
        self.assertEqual(plan["manifest"]["original_checks"][0]["tests"], result["original_checks"][0]["tests"])

    def test_a_keyword_expression_and_the_configurations_addopts_deselect_alike(self):
        for label, config, options in (("keyword", "[pytest]\n", ("-k", "not slow_interval and not TestMeter")),
                                       ("addopts", "[pytest]\nmarkers =\n    slow\naddopts = -m 'not slow'\n", ())):
            with self.subTest(label):
                manifest = {**MANIFEST, "checks": [check("fast", "tests/test_slow.py", *options)]}
                result, _ = self.converted({**PROJECT, "pytest.ini": config, "tests/test_slow.py": SLOW}, manifest)
                split = recorded(result, "fast")
                self.assertEqual((split["test_slow_interval"]["disposition"], split["TestMeter::test_total"]["disposition"],
                                  split["test_interval"]["disposition"]), ("deselected", "deselected", "recovered"))
                (self.base / "repo").rename(self.base / ("repo-" + label))

    def test_a_selection_that_cannot_be_read_leaves_the_check_whole(self):
        unread = SLOW.replace("class TestMeter:\n    pytestmark = pytest.mark.slow\n",
                              "class TestMeter:\n    pytestmark = [getattr(pytest.mark, 'slow')]\n")
        manifest = {**MANIFEST, "checks": [check("fast", "tests/test_slow.py", "-m", "not slow")]}
        result, report = self.converted({**PROJECT, "tests/test_slow.py": unread}, manifest)
        self.assertEqual(list(report["recovery_skipped_checks"]), ["fast"])
        self.assertIn("tests/test_slow.py::TestMeter::test_total", report["recovery_skipped_checks"]["fast"])
        self.assertEqual((report["checks_split"], report["recovered_files"]["written"]), ({}, []))
        self.assertEqual(next(entry for entry in result["original_checks"] if entry["name"] == "fast")["left_out"],
                         "private_structure")
        self.assertNotIn("disposition", recorded(result, "fast")["test_interval"])

    def test_what_cannot_be_read_statically_is_not_guessed(self):
        context = recovered_tests._Context({}, ["pytest.ini", "tests/test_x.py"], {}, None)
        trees = {"-m": recovered_tests.parse_expression("not slow")}
        for label, text in (
                ("a decorator of the file", "def slow(f):\n    return f\n\n\n@slow\ndef test_x():\n    pass\n"),
                ("a hook of the file", "def pytest_collection_modifyitems(items):\n    pass\n\n\ndef test_x():\n    pass\n"),
                ("a parametrization of no literals", "import pytest\n\n\n@pytest.mark.parametrize('v', VALUES)\n"
                                                     "def test_x(v):\n    pass\n"),
                ("a parametrized fixture", "import pytest\n\n\n@pytest.fixture(params=[1, 2])\ndef value(request):\n"
                                           "    return request.param\n\n\ndef test_x(value):\n    pass\n"),
                ("a base of the repository", "from tests.base import Base\n\n\nclass TestA(Base):\n    def test_x(self):\n"
                                             "        pass\n")):
            with self.subTest(label):
                module = recovered_tests.Module(text)
                self.assertEqual(set(recovered_tests._selected(trees, "tests/test_x.py", module, context, []).values()), {None})
        # A decorator of another library sets no mark, and a base of the standard library carries none.
        module = recovered_tests.Module("import unittest\nfrom unittest import mock\n\n\nclass TestA(unittest.TestCase):\n"
                                        "    @mock.patch('os.sep', '/')\n    def test_x(self):\n        pass\n")
        self.assertEqual(recovered_tests._selected(trees, "tests/test_x.py", module, context, []), {"TestA::test_x": True})

    def test_pytests_mark_under_another_name_is_read_as_the_mark_it_is(self):
        context = recovered_tests._Context({}, ["pytest.ini", "tests/test_x.py", "tests/helpers.py"], {}, None)

        def selected(expression, text, option="-m"):
            return recovered_tests._selected({option: recovered_tests.parse_expression(expression)}, "tests/test_x.py",
                                             recovered_tests.Module(text), context, [])
        plain = ("from pytest import mark as tag\nfrom . import helpers\nfrom .. import shared\n\n\n"
                 "@tag.slow\ndef test_x():\n    pass\n\n\ndef test_y():\n    pass\n")
        # Before: ``tag.slow`` was a decorator of another library that sets no mark, so -m slow recorded test_x
        # as deselected though pytest runs it, and -m "not slow" wrote it into a file whose command never runs it.
        self.assertEqual(selected("slow", plain), {"test_x": True, "test_y": False})
        self.assertEqual(selected("not slow", plain), {"test_x": False, "test_y": True})
        # And where the alias stood in a pytestmark, a pytest.param or on a class, or made a name of the file,
        # nothing was read (the check stayed whole).
        alias = ("import pytest\nfrom pytest import mark as tag\n\n"
                 "quick = tag.quick\npytestmark = tag.suite\n\n\n@tag.slow\ndef test_x():\n    pass\n\n\n"
                 "@quick\ndef test_y():\n    pass\n\n\n"
                 "@tag.parametrize('v', [1, pytest.param(2, marks=tag.slow)])\ndef test_z(v):\n    pass\n\n\n"
                 "@tag.slow\nclass TestA:\n    def test_a(self):\n        pass\n")
        self.assertEqual(selected("slow", alias), {"test_x": True, "test_y": False, "test_z": True, "TestA::test_a": True})
        self.assertEqual(selected("not slow", alias),
                         {"test_x": False, "test_y": True, "test_z": True, "TestA::test_a": False})
        self.assertEqual(selected("quick", alias), {"test_x": False, "test_y": True, "test_z": False, "TestA::test_a": False})
        self.assertEqual(selected("suite and not quick", alias),
                         {"test_x": True, "test_y": False, "test_z": True, "TestA::test_a": True})
        self.assertEqual(selected("slow", alias, "-k"), {"test_x": True, "test_y": False, "test_z": True, "TestA::test_a": True})
        for name, top in (("mark", "from pytest import mark\n"), ("tag", "import pytest\n\ntag = pytest.mark\n"),
                          ("mark", "import pytest as pt\n\nmark = pt.mark\n")):
            with self.subTest(top=top):
                text = top + "\n\n@" + name + ".slow\ndef test_x():\n    pass\n\n\ndef test_y():\n    pass\n"
                self.assertEqual(selected("slow", text), {"test_x": True, "test_y": False})
                self.assertEqual(selected("not slow", text), {"test_x": False, "test_y": True})
        # What makes a mark and is not pytest's ``mark`` bound once is not read: another name of pytest's, the
        # alias once it is bound again, and a ``mark`` that the file or the repository made (before: read as
        # pytest's, by its name alone).
        for label, text in (
                ("MARK_GEN", "from _pytest.mark import MARK_GEN as gen\n\n\n@gen.slow\ndef test_x():\n    pass\n"),
                ("a module of pytest's", "import _pytest.mark as m\n\n\n@m.MARK_GEN.slow\ndef test_x():\n    pass\n"),
                ("another name of pytest's", "from pytest import MarkDecorator, Mark\n\n\n"
                                             "@MarkDecorator(Mark('slow', (), {}))\ndef test_x():\n    pass\n"),
                ("bound twice", "from pytest import mark as tag\n\ntag = tag\n\n\n@tag.slow\ndef test_x():\n    pass\n"),
                ("its own name bound twice", "from pytest import mark\n\nmark = None\n\n\n@mark.slow\ndef test_x():\n    pass\n"),
                ("bound where it may not be", "try:\n    from pytest import mark as tag\nexcept ImportError:\n    tag = None\n\n\n"
                                              "@tag.slow\ndef test_x():\n    pass\n"),
                ("a mark of the repository", "from .helpers import mark\n\n\n@mark.slow\ndef test_x():\n    pass\n"),
                ("a mark of the file", "class mark:\n    slow = staticmethod(lambda f: f)\n\n\n@mark.slow\ndef test_x():\n"
                                       "    pass\n"),
                ("the alias in a pytestmark", "from pytest import mark as tag\n\ntag = tag\npytestmark = tag.slow\n\n\n"
                                              "def test_x():\n    pass\n"),
                ("the alias in a case", "import pytest\nfrom pytest import mark as tag\n\ntag = tag\n\n\n"
                                        "@pytest.mark.parametrize('v', [pytest.param(1, marks=tag.slow)])\n"
                                        "def test_x(v):\n    pass\n")):
            with self.subTest(label):
                self.assertEqual(selected("slow", text), {"test_x": None})
                self.assertEqual(selected("not slow", text), {"test_x": None})

    def test_the_mark_of_anything_but_pytest_is_not_read_as_pytests(self):
        files = {"pytest.ini": "[pytest]\nmarkers =\n    billing\n", "tests/__init__.py": "",
                 "tests/helpers.py": "class mark:\n    @staticmethod\n    def billing(function):\n        return function\n"}
        tests = "\ndef test_marked():\n    pass\n\n\ndef test_plain():\n    pass\n"

        def read(top, decorator, expression):
            return self.read({**files, "tests/test_x.py": "import pytest\n" + top + "\n\n" + decorator + tests},
                             "tests/test_x.py", "-m", expression)
        # A module of the repository has a ``mark`` of its own, which marks nothing. Before: a name bound to it
        # was read as pytest's mark, so -m "not billing" recorded test_marked as deselected though pytest runs
        # it, and so was ``helpers.mark.billing`` written out.
        for top, decorator in (("from . import helpers\n\ntag = helpers.mark\n", "@tag.billing"),
                               ("from . import helpers\n", "@helpers.mark.billing"),
                               ("from . import helpers\n\nbilling = helpers.mark.billing\n", "@billing"),
                               ("from . import helpers\n\npytestmark = [helpers.mark.billing]\n", "@helpers.mark.billing")):
            with self.subTest(top=top):
                self.assertIsNone(read(top, decorator, "billing")["test_marked"])
                self.assertIsNone(read(top, decorator, "not billing")["test_marked"])
        # pytest's own, under the name the file's top binds the package to, is read, and as pytest takes it.
        for top, decorator in (("", "@pytest.mark.billing"), ("import pytest as pt\n", "@pt.mark.billing"),
                               ("import pytest as pt\n\ntag = pt.mark\n", "@tag.billing"),
                               ("tag = pytest.mark\n\nbilling = tag.billing\n", "@billing")):
            with self.subTest(top=top):
                self.assertEqual(read(top, decorator, "billing"), {"test_marked": True, "test_plain": False})
                self.assertEqual(read(top, decorator, "not billing"), {"test_marked": False, "test_plain": True})
        # The package under a name that is bound again is not known to be the package.
        top = "try:\n    import pytest as pt\nexcept ImportError:\n    pt = None\n"
        self.assertEqual(read(top, "@pt.mark.billing", "billing"), {"test_marked": None, "test_plain": False})

    def test_a_name_of_a_class_body_is_read_there_and_never_taken_for_another_librarys(self):
        files = {"pytest.ini": "[pytest]\nmarkers =\n    billing\n    slow\n"}
        methods = ("\n    def test_marked(self):\n        pass\n\n    def test_plain(self):\n        pass\n")

        def read(text, expression):
            return self.read({**files, "tests/test_x.py": text}, "tests/test_x.py", "-m", expression)
        # Before: ``@billing`` of a name the class body binds was a decorator of another library, which sets no
        # mark, so -m billing recorded the test as deselected though pytest runs it.
        for label, body in (
                ("a mark", "    billing = pytest.mark.billing\n\n    @billing"),
                ("pytest's mark", "    tag = pytest.mark\n\n    @tag.billing"),
                ("a mark of the body's own name of pytest's mark", "    tag = pytest.mark\n    billing = tag.billing\n\n    @billing"),
                ("a called mark", "    tag = pytest.mark\n\n    @tag.billing(1)"),
                ("in a parametrization", "    tag = pytest.mark\n\n"
                                         "    @pytest.mark.parametrize('v', [pytest.param(1, marks=tag.billing)])")):
            with self.subTest(label):
                text = "import pytest\n\n\nclass TestA:\n" + body + (
                    methods.replace("(self)", "(self, v)", 1) if "parametrize" in body else methods)
                self.assertEqual(read(text, "billing"), {"TestA::test_marked": True, "TestA::test_plain": False})
                self.assertEqual(read(text, "not billing"), {"TestA::test_marked": False, "TestA::test_plain": True})
        # The body's pytestmark, and a test that another class of the file inherits, are read in that body too.
        text = ("import pytest\n\n\nclass TestA:\n    tag = pytest.mark\n    pytestmark = tag.slow\n"
                "    billing = tag.billing\n\n    @billing" + methods + "\n\nclass TestB(TestA):\n    pass\n")
        self.assertEqual(read(text, "billing"), {"TestA::test_marked": True, "TestA::test_plain": False,
                                                 "TestB::test_marked": True, "TestB::test_plain": False})
        self.assertEqual(set(read(text, "slow and not billing").values()), {True, False})
        # A name of the body hides the file's. Before: the file's mark of that name was read.
        text = ("import pytest\n\nbilling = pytest.mark.billing\n\n\nclass TestA:\n"
                "    billing = staticmethod(lambda function: function)\n\n    @billing" + methods)
        self.assertEqual(read(text, "billing"), {"TestA::test_marked": None, "TestA::test_plain": False})
        # What the body binds another way, more than once or only below the decorator is not read.
        for label, body in (("bound twice", "    billing = pytest.mark.billing\n    billing = pytest.mark.slow\n\n    @billing"),
                            ("made by a call", "    billing = getattr(pytest.mark, 'billing')\n\n    @billing"),
                            ("a function of the body", "    def billing(function):\n        return function\n\n    @billing")):
            with self.subTest(label):
                text = "import pytest\n\n\nclass TestA:\n" + body + methods
                self.assertEqual(read(text, "billing"), {"TestA::test_marked": None, "TestA::test_plain": False})
                self.assertEqual(read(text, "not billing"), {"TestA::test_marked": None, "TestA::test_plain": True})
        # A name that neither a builtin nor an import at the file's top binds is not known to set no mark
        # (before: a decorator of another library); one the top imports from another library still is.
        star = "from unittest.mock import *\n\n\n@patch('os.sep', '/')\ndef test_x():\n    pass\n"
        self.assertEqual(read(star, "not billing"), {"test_x": None})
        named = "from unittest.mock import patch\n\n\n@patch('os.sep', '/')\n@staticmethod\ndef test_x():\n    pass\n"
        self.assertEqual(read(named.replace("@staticmethod\n", ""), "not billing"), {"test_x": True})

    def test_the_call_of_a_mark_under_a_name_is_read_where_the_name_was_bound(self):
        files = {"pytest.ini": "[pytest]\nmarkers =\n    billing\n    slow\n", "conftest.py": "", "tests/__init__.py": "",
                 "tests/helpers.py": "import pytest\n\n\nclass mark:\n    billing = pytest.mark.slow\n"}
        plain = "\n    def test_marked(self):\n        pass\n\n    def test_plain(self):\n        pass\n"
        valued = plain.replace("test_marked(self)", "test_marked(self, v)")
        top = ("import pytest\n\nbilling = pytest.mark.billing\n"
               "cases = pytest.mark.parametrize('v', [pytest.param(1, marks=billing)])\n\n\n")

        def read(text, test="TestA::test_marked"):
            """How the test is read under four expressions, each certain verdict compared with pytest."""
            return [self.read({**files, "tests/test_x.py": text}, "tests/test_x.py", *expression)[test]
                    for expression in (("-m", "billing"), ("-m", "not billing"), ("-m", "slow"), ("-k", "not billing"))]
        # A parametrization the file's top binds to a name holds the file's ``billing`` in its marks=, whatever
        # the class body that uses the name binds ``billing`` to: the call was evaluated at the file's top.
        # Before: it was read in the class body, so -m billing recorded the test as deselected though pytest
        # runs it, and -m slow as run though pytest does not.
        for label, text in (
                ("the body binds the name to another mark", top + "class TestA:\n    billing = pytest.mark.slow\n\n    @cases" + valued),
                ("the body binds the name to no mark", top + "class TestA:\n    billing = 3\n\n    @cases" + valued),
                ("as the class's pytestmark", top + "class TestA:\n    billing = pytest.mark.slow\n    pytestmark = cases\n"
                                                    + valued.replace("test_plain(self)", "test_plain(self, v)")),
                ("on a function of the file's top", top + "class TestA:\n    billing = pytest.mark.slow\n" + plain
                                                          + "\n\n@cases\ndef test_top(v):\n    pass\n")):
            with self.subTest(label):
                self.assertEqual(read(text, "test_top" if "test_top" in text else "TestA::test_marked"), [True, False, False, False])
        # One the class body binds is read in the body as it stood at that line: with the body's own names above it.
        text = ("import pytest\n\n\nclass TestA:\n    billing = pytest.mark.billing\n"
                "    cases = pytest.mark.parametrize('v', [pytest.param(1, marks=billing)])\n    billing2 = pytest.mark.slow\n\n"
                "    @cases" + valued)
        self.assertEqual(read(text), [True, False, False, False])
        # And not with a name the body binds only below it: there Python still met the file's ``tag``, whose
        # ``billing`` is the mark slow. Before: read as the body's ``tag``, pytest's own: True under -m billing.
        text = ("import pytest\nfrom . import helpers\n\ntag = helpers.mark\n\n\nclass TestA:\n"
                "    cases = pytest.mark.parametrize('v', [pytest.param(1, marks=tag.billing)])\n    tag = pytest.mark\n\n"
                "    @cases" + valued)
        self.assertEqual(read(text), [None, None, None, None])
        # A name must mean one thing to be read. Before, a name the body binds by an assignment expression was
        # read as the file's (the body's is met), and one it binds and deletes as the body's (the file's is met).
        for label, body in (("an assignment expression", "    (billing := pytest.mark.slow)\n\n    @billing"),
                            ("bound and deleted", "    billing = pytest.mark.slow\n    del billing\n\n    @billing")):
            with self.subTest(label):
                self.assertEqual(read("import pytest\n\nbilling = pytest.mark.billing\n\n\nclass TestA:\n" + body + plain),
                                 [None, None, None, None])
        # The same for the name pytest reads a class's marks from. Before: a pytestmark the body deletes again
        # was read as the class's marks, and one an assignment expression binds was not read at all.
        for label, body in (("bound and deleted", "    pytestmark = pytest.mark.billing\n    del pytestmark\n"),
                            ("an assignment expression", "    (pytestmark := pytest.mark.billing)\n")):
            with self.subTest(label):
                self.assertEqual(read("import pytest\n\n\nclass TestA:\n" + body + plain), [None, None, None, None])
        # And for a name of the file's top that a class body or a function declares global: it may be bound
        # again from there. Before: read as the mark the top binds it to (pytest meets the mark slow).
        text = ("import pytest\n\nbilling = pytest.mark.billing\n\n\nclass TestA:\n    global billing\n"
                "    billing = pytest.mark.slow\n" + plain + "\n\n@billing\ndef test_top():\n    pass\n")
        self.assertEqual(read(text, "test_top"), [None, None, None, None])

    def test_a_check_that_selects_by_a_mark_under_another_name_keeps_its_public_test(self):
        tagged = SLOW.replace("import pytest\n", "import pytest\nfrom pytest import mark as tag\n").replace(
            "@pytest.mark.slow\ndef test_slow_interval", "@tag.slow\ndef test_slow_interval")
        files = {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n", "tests/test_slow.py": tagged}
        manifest = {**MANIFEST, "checks": [check("slow", "tests/test_slow.py", "-m", "slow")]}
        result, report = self.converted(files, manifest)
        split = recorded(result, "slow")
        # Before: the one public test the check ran under the alias was recorded as deselected and not written,
        # so a candidate that broke it passed acceptance with no gap.
        self.assertEqual({name: test["disposition"] for name, test in split.items()},
                         {"test_slow_interval": "recovered", "test_interval": "deselected",
                          "TestMeter::test_total": "recovered", "test_cases": "recovered", "test_pad": "deselected"})
        (made,) = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
        passed, output = self.run_argv(made["argv"])
        self.assertTrue(passed, output)
        self.assertIn("test_slow_interval", (self.root / made["test_nodes"][0]).read_text())
        self.assertIn("3 passed", output)  # test_slow_interval, TestMeter::test_total and the slow case of test_cases
        (self.base / "repo").rename(self.base / "repo-slow")
        result, report = self.converted(files, {**MANIFEST, "checks": [check("fast", "tests/test_slow.py", "-m", "not slow")]})
        self.assertEqual(recorded(result, "fast")["test_slow_interval"]["disposition"], "deselected")

    def test_a_mark_that_a_plugin_may_put_on_a_test_is_not_read_as_absent(self):
        context = recovered_tests._Context({}, ["pytest.ini", "tests/test_x.py"], {}, None)

        def selected(expression, text, option="-m"):
            return recovered_tests._selected({option: recovered_tests.parse_expression(expression)}, "tests/test_x.py",
                                             recovered_tests.Module(text), context, [])
        text = ("import pytest\nfrom unittest import mock\nfrom hypothesis import given, strategies as st\n\n\n"
                "@given(st.integers())\ndef test_given(v):\n    pass\n\n\ndef test_plain():\n    pass\n\n\n"
                "@pytest.mark.hypothesis\ndef test_written():\n    pass\n\n\nasync def test_coroutine():\n    pass\n\n\n"
                "@given(st.integers())\nasync def test_both(v):\n    pass\n\n\n"
                "@mock.patch('os.sep', '/')\ndef test_patched():\n    pass\n\n\n"
                "@pytest.mark.slow\nasync def test_marked_coroutine():\n    pass\n")
        # Before: -m hypothesis read test_given as deselected, though pytest with the Hypothesis plugin runs it
        # (the plugin marks every test that @given wraps as it collects), and -m asyncio read test_coroutine so.
        self.assertEqual(selected("hypothesis", text),
                         {"test_given": None, "test_plain": False, "test_written": True, "test_coroutine": False,
                          "test_both": None, "test_patched": None, "test_marked_coroutine": False})
        self.assertEqual(selected("not hypothesis", text),
                         {"test_given": None, "test_plain": True, "test_written": False, "test_coroutine": True,
                          "test_both": None, "test_patched": None, "test_marked_coroutine": True})
        self.assertEqual(selected("asyncio", text),
                         {"test_given": False, "test_plain": False, "test_written": False, "test_coroutine": None,
                          "test_both": None, "test_patched": False, "test_marked_coroutine": None})
        self.assertEqual(selected("slow or asyncio", text)["test_marked_coroutine"], True)
        self.assertEqual(selected("slow and not asyncio", text)["test_marked_coroutine"], None)
        # -k matches the names of a test's marks as well.
        self.assertEqual(selected("asyncio", text, "-k"),
                         {"test_given": None, "test_plain": False, "test_written": False, "test_coroutine": None,
                          "test_both": None, "test_patched": None, "test_marked_coroutine": None})
        # An expression that names no such mark is read as before: a decorator of another library sets no mark.
        self.assertEqual(selected("not slow", text),
                         {"test_given": True, "test_plain": True, "test_written": True, "test_coroutine": True,
                          "test_both": True, "test_patched": True, "test_marked_coroutine": False})

    def test_a_check_that_selects_by_a_plugins_mark_stays_whole(self):
        wrapped = ("from hypothesis import given, strategies as st\nfrom meter import format_interval\n" + PRIVATE
                   + "\n\n@given(st.integers(0, 59))\ndef test_seconds(seconds):\n"
                   "    assert format_interval(seconds).startswith('00:')\n\n\n"
                   "def test_interval():\n    assert format_interval(61) == '01:01'\n" + PRIVATE_TEST)
        manifest = {**MANIFEST, "checks": [check("properties", "tests/test_properties.py", "-m", "hypothesis")]}
        result, report = self.converted({**PROJECT, "tests/test_properties.py": wrapped}, manifest)
        # Before: the check was taken apart with all three tests recorded as deselected, the one it ran among them.
        skipped = report.get("recovery_skipped_checks", {})
        self.assertEqual(list(skipped), ["properties"])
        self.assertIn("tests/test_properties.py::test_seconds", skipped["properties"])
        self.assertEqual((report["checks_split"], report["recovered_files"]["written"]), ({}, []))
        self.assertNotIn("disposition", recorded(result, "properties")["test_seconds"])

    def test_a_test_a_node_id_of_the_command_deselects_is_recorded_as_deselected_and_not_written(self):
        files = {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n", "tests/test_slow.py": SLOW}
        manifest = {**MANIFEST, "checks": [check(
            "offline", "tests/test_slow.py", "--deselect", "tests/test_slow.py::test_slow_interval",
            "--deselect=tests/test_slow.py::TestMeter", "--deselect", "tests/test_slow.py::test_cases[7200")]}
        result, report = self.converted(files, manifest)
        split = recorded(result, "offline")
        # Before: both were recorded as recovered and written, and the written file's command deselected them.
        self.assertEqual({name: test["disposition"] for name, test in split.items()},
                         {"test_slow_interval": "deselected", "test_interval": "recovered",
                          "TestMeter::test_total": "deselected", "test_cases": "recovered", "test_pad": "internal"})
        self.assertEqual(split["test_slow_interval"]["reason"], recovered_tests.DESELECTED)
        self.assertIn("--deselect", recovered_tests.DESELECTED)
        self.assertEqual(report["checks_split"]["offline"]["deselected"], 2)
        (made,) = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
        text = (self.root / made["test_nodes"][0]).read_text()
        self.assertNotIn("test_slow_interval", text)
        self.assertNotIn("class TestMeter", text)
        # A case its command deselects stays out of the written file's run as it stayed out of the original's.
        self.assertIn(made["test_nodes"][0] + "::test_cases[7200", made["argv"])
        passed, output = self.run_argv(made["argv"])
        self.assertTrue(passed, output)
        self.assertIn("2 passed, 1 deselected", output)
        outcome = original_checks.outcome(result["original_checks"])
        self.assertEqual(outcome["checks"][0]["tests"]["tests/test_slow.py::test_slow_interval"],
                         {"state": "excluded", "public": None, "reason": recovered_tests.DESELECTED})
        self.assertEqual((outcome["summary"]["unverified"], outcome["summary"]["public_unverified"]), (0, 0))

    def test_no_check_is_made_for_a_file_whose_every_public_test_the_command_deselects(self):
        online = ("from meter import format_interval\n" + PRIVATE + "\n\ndef test_download():\n"
                  "    assert format_interval(61) == '01:01'\n" + PRIVATE_TEST)
        for label, deselected in (("the test", "tests/test_online.py::test_download"), ("the file", "tests/test_online.py"),
                                  ("the directory", "tests/")):
            with self.subTest(label):
                manifest = {**MANIFEST, "checks": [check("online", "tests/test_online.py", "--deselect", deselected)]}
                result, report = self.converted({**PROJECT, "pytest.ini": "[pytest]\n", "tests/test_online.py": online},
                                                manifest)
                # Before: a recovered check ran a written file whose one test its own command deselected: it
                # passed on the original with no case, and the job ended with the gap no_case_on_original.
                self.assertEqual([item["name"] for item in result["checks"] if recovered_tests.is_recovered_check(item)], [])
                self.assertEqual(report["recovered_files"]["written"], [])
                self.assertEqual(recorded(result, "online")["test_download"]["disposition"], "deselected")
                (self.base / "repo").rename(self.base / ("repo-" + label.split()[-1]))

    def test_the_node_ids_a_command_deselects_are_read_as_pytest_matches_them(self):
        self.assertEqual(recovered_tests.deselections(
            [sys.executable, "-m", "pytest", "-k", "--deselect", "--deselect", "a.py::x", "tests", "--deselect=b.py::Y", "--",
             "--deselect", "c.py"], ["-q", "--deselect", "from/addopts.py"]), ["from/addopts.py", "a.py::x", "b.py::Y"])
        self.assertEqual(recovered_tests.deselections(["tox", "--deselect", "a.py"]), [])
        text = SLOW + ("\n\ndef test_interval_again():\n    pass\n\n\n@pytest.mark.parametrize('v', VALUES)\n"
                       "def test_computed(v):\n    pass\n")
        self.root = repository(self.base, {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n",
                                           "tests/test_slow.py": text.replace("VALUES", "[1, 2]")})
        context = recovered_tests._Context({"tests/test_slow.py": text}, ["pytest.ini", "tests/test_slow.py"], {}, None)
        module, path = recovered_tests.Module(text), "tests/test_slow.py"

        def selected(*deselected, arguments=()):
            return recovered_tests._selected({}, path, module, context, list(arguments), deselected)
        for deselected in ((path + "::test_interval",), (path + "::TestMeter",), (path + "::TestMeter::test_total",),
                           (path + "::test_cases[0", path + "::test_pad"), (path + "::test_cases[0", path + "::test_cases[7"),
                           (path + "::test_cases[",), (path,), ("tests/",), ("tests/test_s",), ("",), ("./" + path,),
                           ("test_slow.py::test_interval",), (path + "::test_interval ",), (path + "::test_computed",)):
            with self.subTest(deselected=deselected):
                found = selected(*deselected)
                ran = {line.split("::", 1)[1].split("[")[0] for line in collected(
                    self.root, *(item for prefix in deselected for item in ("--deselect", prefix)), path)}
                self.assertEqual({name for name, value in found.items() if value is True}, ran)
                self.assertNotIn(None, found.values())
        # A node id that names a case of a test whose cases are not literal: which of them it leaves is not read.
        self.assertEqual({name for name, value in selected(path + "::test_computed[1").items() if value is not True},
                         {"test_computed"})
        self.assertIsNone(selected(path + "::test_computed[1")["test_computed"])
        # A node id starts at pytest's rootdir: where that may not be the repository's root, none is read.
        self.assertEqual(set(selected(path + "::test_interval", arguments=["--rootdir", "tests"]).values()), {None})
        self.assertEqual(set(selected(arguments=["--rootdir", "tests"]).values()), {True})
        # A file written from this one lies beside it under another name: a node id that may name that file
        # and does not name this one would deselect there what the original ran.
        self.assertEqual(set(selected("tests/test_nano").values()), {None})
        manifest = {**MANIFEST, "checks": [check("computed", path, "--deselect", path + "::test_computed[1")]}
        (self.base / "repo").rename(self.base / "repo-read")
        result, report = self.converted({**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n", path: text}, manifest)
        self.assertEqual(list(report.get("recovery_skipped_checks", {})), ["computed"])
        self.assertIn("--deselect", report["recovery_skipped_checks"]["computed"])
        self.assertEqual(report["checks_split"], {})
        # A repository without a file pytest takes for its rootdir: the rootdir is whatever lies above it.
        (self.base / "repo").rename(self.base / "repo-computed")
        manifest = {**MANIFEST, "checks": [check("unrooted", path, "--deselect", path + "::test_interval")]}
        result, report = self.converted({**PROJECT, path: SLOW}, manifest)
        self.assertEqual(list(report.get("recovery_skipped_checks", {})), ["unrooted"])

    def test_checks_that_deselect_different_tests_of_one_file(self):
        files = {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n", "tests/test_slow.py": SLOW,
                 "tests/test_meter.py": TESTS}
        one, other = "tests/test_slow.py::test_slow_interval", "tests/test_slow.py::test_interval"
        # A node id that reaches no test of a file selects nothing of it: the file is taken apart as before,
        # whatever another check that names it selects.
        manifest = {**MANIFEST, "checks": [check("first", "tests", "--deselect", one),
                                           check("second", "tests/test_meter.py", "--deselect", other)]}
        result, report = self.converted(files, manifest)
        self.assertNotIn("recovery_skipped_files", report)
        self.assertEqual(recorded(result, "first")["test_slow_interval"]["disposition"], "deselected")
        self.assertNotIn("deselected", {test.get("disposition") for test in recorded(result, "second").values()})
        # Two checks that deselect different tests of one file: no one command runs what each ran.
        (self.base / "repo").rename(self.base / "repo-one")
        manifest["checks"][1] = check("second", "tests/test_slow.py", "--deselect", other)
        result, report = self.converted(files, manifest)
        self.assertEqual(report["recovery_skipped_files"], {"tests/test_slow.py": "selected_differently"})
        self.assertNotIn("disposition", recorded(result, "first")["test_slow_interval"])
        # One that deselects nothing of the file runs what every other one ran of it.
        (self.base / "repo").rename(self.base / "repo-two")
        manifest["checks"][1] = check("second", "tests/test_slow.py")
        result, report = self.converted(files, manifest)
        self.assertEqual((recorded(result, "first")["test_slow_interval"]["disposition"],
                          recorded(result, "second")["test_slow_interval"]["disposition"]), ("deselected", "recovered"))

    def test_a_check_that_deselects_a_case_runs_less_of_the_file_than_one_that_names_it_alone(self):
        path, files = "tests/test_t.py", {**PROJECT, "pytest.ini": "[pytest]\n", "tests/test_t.py": CASES,
                                          "tests/test_pub.py": PUBLIC}
        one, other = path + "::test_p[60-01:00]", path + "::test_p[0-00:00]"

        def made(result):
            return {item["name"]: item["argv"][3:] for item in result["checks"]
                    if recovered_tests.is_recovered_check(item) or item["name"].startswith("kept-")}
        # A deselects one case and B runs the file whole, in either order: B's command runs the written file.
        # Before, with A first: the written file was run by A's command, and the case B ran was run by no check
        # though B's test was recorded as recovered.
        for label, checks in (("the one that deselects first", [check("A", path, "--deselect", one), check("B", path)]),
                              ("the one that runs it whole first", [check("B", path), check("A", path, "--deselect", one)])):
            with self.subTest(label):
                result, report, lost, strays = self.compared(files, checks)
                self.assertEqual((lost, strays), ([], []))
                self.assertEqual(made(result), {"recovered-test_t": ["tests/test_nanolize_recovered_test_t.py"]})
                self.assertEqual({recorded(result, name)["test_p"]["disposition"] for name in "AB"}, {"recovered"})
        # The same for a file that is kept as it stands.
        both = ("tests/test_pub.py", path)
        result, report, lost, strays = self.compared(files, [
            {**check("A", path, "--deselect", "tests/test_pub.py::test_two[60-01:00]"),
             "argv": [sys.executable, "-m", "pytest", "--deselect", "tests/test_pub.py::test_two[60-01:00]", *both]},
            {**check("B", path), "argv": [sys.executable, "-m", "pytest", *both]}])
        self.assertEqual((lost, strays), ([], []))
        self.assertEqual(made(result)["kept-test_pub"], ["tests/test_pub.py"])
        # Two checks that deselect different cases of one test, or one a test and the other a case: no one
        # command runs what each ran, and the file is held. Before: it was written and run by the command of
        # one of them, and the other's case was lost.
        for label, checks in (
                ("two cases", [check("A", path, "--deselect", one), check("B", path, "--deselect", other)]),
                ("a test and a case", [check("A", path, "--deselect", path + "::test_a"), check("B", path, "--deselect", other)])):
            with self.subTest(label):
                result, report, lost, strays = self.compared(files, checks)
                self.assertEqual((lost, strays), ([], []))
                self.assertEqual(report.get("recovery_skipped_files"), {path: "selected_differently"})
                self.assertEqual(made(result), {})
        # Checks that deselect the same case select the file alike: one command runs what each ran.
        result, report, lost, strays = self.compared(files, [check("A", path, "--deselect", one),
                                                             check("B", path, "--deselect=" + one)])
        self.assertEqual((lost, strays, list(report.get("recovery_skipped_files", {}))), ([], [], []))
        self.assertEqual(made(result), {"recovered-test_t": [
            "--deselect", "tests/test_nanolize_recovered_test_t.py::test_p[60-01:00]", "tests/test_nanolize_recovered_test_t.py"]})

    def test_a_case_that_the_configuration_deselects_is_not_run_by_a_written_file(self):
        path, case = "tests/test_t.py", "tests/test_t.py::test_p[60-01:00]"
        files = {**PROJECT, "pytest.ini": "[pytest]\n", path: CASES, "tests/test_pub.py": PUBLIC}
        # A node id of the command is renamed with the written file; one that pytest takes from the
        # configuration's addopts or from PYTEST_ADDOPTS still names the original file there. Before: the test
        # was written, and the written file's check ran the case that the original check had left out.
        for label, more, env in (("addopts", {"pytest.ini": "[pytest]\naddopts = --deselect " + case + "\n"}, {}),
                                 ("PYTEST_ADDOPTS", {}, {"PYTEST_ADDOPTS": "--deselect " + case})):
            with self.subTest(label):
                found = self.read({**files, **more}, path, env=env)  # nothing of the file is read: it would be written
                self.assertEqual(found, {"test_a": None, "TestA::test_x": None, "test_p": None, "test_pad": None})
                result, report, lost, strays = self.compared({**files, **more}, [check("c", path, env=env)])
                self.assertEqual((lost, strays), ([], []))
                self.assertEqual(list(report.get("recovery_skipped_checks", {})), ["c"])
                self.assertIn("addopts", report["recovery_skipped_checks"]["c"])
                self.assertEqual(report["checks_split"], {})
        # The same node id in the command as well is renamed, and the check is taken apart.
        result, report, lost, strays = self.compared({**files, "pytest.ini": "[pytest]\naddopts = --deselect " + case + "\n"},
                                                     [check("c", path, "--deselect", case)])
        self.assertEqual((lost, strays, list(report.get("recovery_skipped_checks", {}))), ([], [], []))
        self.assertEqual(recorded(result, "c")["test_p"]["disposition"], "recovered")

    def test_what_the_configuration_deselects_of_a_file_is_not_run_by_a_file_written_from_it(self):
        path, files = "tests/test_t.py", {**PROJECT, "pytest.ini": "[pytest]\n"}
        top = "import pytest\nfrom meter import format_interval, Meter\n" + PRIVATE + "\n\n"
        inherits = (top + "class TestBase:\n    def test_inherited(self):\n        assert format_interval(61) == '01:01'\n\n\n"
                    "class TestChild(TestBase):\n    def test_own(self):\n        assert Meter(2).total == 2\n" + PRIVATE_TEST)
        calls = (top + "def test_a():\n    assert format_interval(61) == '01:01'\n\n\n"
                 "def test_b():\n    test_a()\n    assert format_interval(62) == '01:02'\n" + PRIVATE_TEST)
        # A whole test that the configuration's addopts or PYTEST_ADDOPTS deselect is not written as a test, but
        # the written file holds it all the same where a test that is written needs its definition: the class
        # a written class inherits it from, the test a written test calls. The configuration's node id names
        # the original file. Before: the check was taken apart, and the written file's check ran the test the
        # original had left out.
        for label, text, node, by in (
                ("a base class", inherits, path + "::TestBase", "addopts"),
                ("an inherited test under its base", inherits, path + "::TestBase::test_inherited", "PYTEST_ADDOPTS"),
                ("an inherited test under the class that inherits it", inherits, path + "::TestChild::test_inherited", "addopts"),
                ("a test another test calls", calls, path + "::test_a", "addopts")):
            with self.subTest(label):
                more = {"pytest.ini": "[pytest]\naddopts = --deselect " + node + "\n"} if by == "addopts" else {}
                env = {"PYTEST_ADDOPTS": "--deselect " + node} if by == "PYTEST_ADDOPTS" else {}
                result, report, lost, strays = self.compared({**files, **more, path: text}, [check("c", path, env=env)])
                self.assertEqual((lost, strays), ([], []))
                self.assertEqual(list(report.get("recovery_skipped_checks", {})), ["c"])
                # No test that the selection leaves is read, and the one it removes is read as pytest takes it.
                found = self.read({**files, **more, path: text}, path, env=env)
                self.assertEqual(set(found.values()), {False, None})
                self.assertIn(node, report["recovery_skipped_checks"]["c"])
                self.assertIn("addopts", report["recovery_skipped_checks"]["c"])
                self.assertEqual(report["checks_split"], {})
                # The same node id in the command is renamed with the written file, whose check leaves out what
                # the original left out; so is one that the command's own node id removes as well.
                for own in (node, path + "::" + node.split("::")[1]):
                    result, report, lost, strays = self.compared({**files, **more, path: text},
                                                                 [check("c", path, "--deselect", own, env=env)])
                    self.assertEqual((lost, strays, list(report.get("recovery_skipped_checks", {}))), ([], [], []))
                    self.assertTrue(any(recovered_tests.is_recovered_check(item) for item in result["checks"]))
        # Where the configuration's node ids leave no test of a file, nothing of it is written and its tests
        # are recorded as deselected: each test by its own node id (that of test_p takes test_pad with it:
        # pytest leaves out what starts with it), or the file by its path, beside a file that is taken apart.
        every = " ".join("--deselect tests/test_t.py::" + name for name in ("test_a", "TestA", "test_p"))
        for label, addopts in (("each test", every), ("the file", "--deselect tests/test_t.py")):
            with self.subTest(label):
                whole = {**files, "pytest.ini": "[pytest]\naddopts = " + addopts + "\n", path: CASES, "tests/test_pub.py": PUBLIC}
                self.assertEqual(set(self.read(whole, path).values()), {False})
                both = {**check("c", path), "argv": [sys.executable, "-m", "pytest", path, "tests/test_pub.py"]}
                result, report, lost, strays = self.compared(whole, [both])
                self.assertEqual((lost, strays, list(report.get("recovery_skipped_checks", {}))), ([], [], []))
                self.assertEqual({test["disposition"] for name, test in recorded(result, "c").items() if name in (
                    "test_a", "TestA::test_x", "test_p", "test_pad")}, {"deselected"})
                self.assertEqual([item["argv"][3:] for item in result["checks"] if item["name"].startswith("kept-")],
                                 [["tests/test_pub.py"]])

    def test_a_node_id_is_read_only_where_a_pytest_configuration_pins_the_rootdir_to_the_root(self):
        path, text = "tests/test_x.py", "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n"
        deselect = ("--deselect", path + "::test_a")
        # Without a pytest configuration at the repository's root, pytest looks for one in the directories
        # above it before it takes a setup.py or a pyproject.toml without a pytest table for its rootdir,
        # and no conversion sees what lies above the tree a check runs in. Before: read as if the rootdir
        # were the root, so test_a was recorded as deselected though pytest, rooted above, runs it.
        for label, files, above in (
                ("setup.py, a pytest.ini above", {"setup.py": ""}, {"pytest.ini": "[pytest]\n"}),
                ("pyproject.toml without a table, a tox.ini above", {"pyproject.toml": "[project]\nname = 'x'\n"},
                 {"tox.ini": "[pytest]\n"}),
                ("setup.py, nothing above", {"setup.py": ""}, {}),
                ("pyproject.toml without a table, nothing above", {"pyproject.toml": "[project]\nname = 'x'\n"}, {})):
            with self.subTest(label):
                self.assertEqual(self.read({**files, path: text}, path, *deselect, above=above), {"test_a": None, "test_b": None})
                if above:  # the node id names nothing under that rootdir
                    self.assertEqual(len(collected(self.root, *deselect, path)), 2)
                # Which directories are names of a test (-k) is read as before.
                self.assertEqual(self.read({**files, path: text}, path, "-k", "test_a", above=above),
                                 {"test_a": True, "test_b": False})
        # A pytest configuration at the root pins the rootdir there, whatever lies above.
        for label, files in (("pytest.ini", {"pytest.ini": "[pytest]\n"}), ("tox.ini", {"tox.ini": "[pytest]\n"}),
                             ("setup.cfg", {"setup.cfg": "[tool:pytest]\n", "setup.py": ""}),
                             ("pyproject.toml", {"pyproject.toml": "[tool.pytest.ini_options]\naddopts = ''\n"})):
            with self.subTest(label):
                self.assertEqual(self.read({**files, path: text}, path, *deselect, above={"pytest.ini": "[pytest]\n"}),
                                 {"test_a": False, "test_b": True})

    def test_checks_that_select_one_file_differently(self):
        files = {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n", "tests/test_slow.py": SLOW}
        # One of them selects by no expression: its command runs the written file, and the other's deselected
        # tests are deselected for it alone.
        manifest = {**MANIFEST, "checks": [check("fast", "tests/test_slow.py", "-m", "not slow"),
                                           check("all", "tests/test_slow.py")]}
        result, report = self.converted(files, manifest)
        self.assertEqual((recorded(result, "fast")["test_slow_interval"]["disposition"],
                          recorded(result, "all")["test_slow_interval"]["disposition"]), ("deselected", "recovered"))
        (made,) = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
        self.assertNotIn("not slow", made["argv"])
        self.assertIn("test_slow_interval", (self.root / made["test_nodes"][0]).read_text())
        # Both select by an expression of their own: no one command runs what each ran, and the file is held.
        (self.base / "repo").rename(self.base / "repo-one")
        manifest["checks"][1] = check("only slow", "tests/test_slow.py", "-m", "slow")
        result, report = self.converted(files, manifest)
        self.assertEqual(report["recovery_skipped_files"], {"tests/test_slow.py": "selected_differently"})
        self.assertEqual(report["checks_split"], {})
        self.assertNotIn("disposition", recorded(result, "fast")["test_slow_interval"])

    def test_the_evaluation_agrees_with_pytest(self):
        self.root = repository(self.base, {**PROJECT, "pytest.ini": "[pytest]\nmarkers =\n    slow\n",
                                           "tests/test_slow.py": SLOW})
        context = recovered_tests._Context({"tests/test_slow.py": SLOW}, ["pytest.ini", "tests/test_slow.py"], {}, None)
        module = recovered_tests.Module(SLOW)

        def selected(option, expression):
            return recovered_tests._selected({option: recovered_tests.parse_expression(expression)},
                                             "tests/test_slow.py", module, context, [option, expression])
        for option, expression in (("-m", "slow"), ("-m", "not slow"), ("-k", "TestMeter or 7200"), ("-k", "not 0-00"),
                                   ("-k", "tests and not interval"), ("-k", "SLOW_INTERVAL")):
            with self.subTest(option=option, expression=expression):
                found = selected(option, expression)
                ran = {line.split("::", 1)[1].split("[")[0] for line in collected(self.root, option, expression,
                                                                                    "tests/test_slow.py")}
                self.assertEqual({name for name, value in found.items() if value is True}, ran)
                self.assertNotIn(None, found.values())
        # A word that only ``pytestmark`` holds, the attribute a function's own marks are kept in: pytest before
        # 9.2 matched -k against it and 9.2 does not, and which pytest runs a project's checks is not known
        # here. So it is not read for the functions that have marks of their own (their check then leaves
        # whole), and selects none of the others under either. (Before: read as selected, which the pytest
        # of this test contradicts since 9.2.)
        self.assertEqual({name: value for name, value in selected("-k", "pytestmark").items() if value is not False},
                         {"test_slow_interval": None, "test_cases": None})
        self.assertEqual({name for name, value in selected("-k", "slow_interval or pytestmark").items() if value},
                         {"test_slow_interval"})  # a name of its own selects it under both
        # A word that the original file's name holds and a written file's may not: what pytest would select of
        # the written file is not known.
        self.assertEqual(set(selected("-k", "slow.py").values()), {None})


if __name__ == "__main__":
    unittest.main()
