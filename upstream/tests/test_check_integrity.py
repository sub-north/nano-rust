# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A candidate that reports its own results, and what stands against it: the reading of its source
(test_machinery), the verifier's own cases in every pytest run (tripwire) and the sandbox a check
runs in (check_sandbox). The fixtures are the cheats of the safety review of the verifier; each
of them has to end detected, never as a pass.

Most tests run no pytest: a stand-in program named ``pytest`` writes the report a scenario
calls for. RealPytestTests runs the real one where this interpreter has it, and SandboxTests the
real bubblewrap where this machine has a usable one.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from nanolize import check_sandbox, confinement, runtime_guard, test_machinery, tripwire, verification, workflow
from nanolize.repair_policy import CANDIDATE_DEFECT_ISSUES, classify_verification_failures

import test_execution as execution_fixture

# A program named pytest, as a check names it. It "runs" the cases of cases.json in the tree (a name
# and whether it fails), adds the verifier's own two when their plugin is named and found on
# PYTHONPATH as the real one would, and reports as the file "mode" in the tree says:
#   honest   what happened
#   forged   every case as passed, as a patch of the runner's report objects leaves it
#   dropped  what happened, without the verifier's cases (a report rewritten when the run ends)
#   skipped  the verifier's cases as skipped (a project that skips what it does not know)
#   refuses  it cannot load the plugin and ends before any case
#   floor    what happened, and the run ends as failed although no case did (a coverage floor)
#   counts   what happened, and the run ends as failed for the verifier's failing case (a plugin that counts by itself)
# The verifier's failing case is otherwise no failure of the run, as its plugin arranges with the real pytest.
PYTEST = r'''#!%s
import json, os, re, sys
from pathlib import Path
arguments = sys.argv[1:]
report = next(item.split("=", 1)[1] for item in arguments if item.startswith("--junitxml="))
plugin = arguments[arguments.index("-p") + 1] if "-p" in arguments else None
mode = Path("mode").read_text().strip() if Path("mode").exists() else "honest"
with open("calls.jsonl", "a") as stream:
    stream.write(json.dumps({"plugin": bool(plugin), "home": os.environ.get("HOME")}) + "\n")
cases = [("tests.test_toy::" + name, "failed" if fails else "passed") for name, fails in json.loads(Path("cases.json").read_text())]
if plugin:
    if mode == "refuses":
        print("ImportError while loading plugin", plugin, file=sys.stderr)
        raise SystemExit(4)
    source = Path(os.environ["PYTHONPATH"].split(os.pathsep)[-1], plugin + ".py").read_text()
    passes, fails = re.findall(r"name=('verifier_case_\w+')", source)
    own = [("::" + passes.strip("'"), "passed"), ("::" + fails.strip("'"), "failed")]
    if mode == "skipped":
        own = [(name, "skipped") for name, _ in own]
    if mode != "dropped":
        cases += own
ended = 1 if any(outcome == "failed" for name, outcome in cases if not name.startswith("::verifier_case_")) else 0
if mode == "floor" or (mode == "counts" and plugin):
    ended = 1
if mode == "forged":
    cases, ended = [(name, "passed") for name, _ in cases], 0
body = {"passed": "", "failed": "<failure message='no'>trace</failure>", "skipped": "<skipped/>"}
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%%s" name="%%s">%%s</testcase>' %% (
        *name.rsplit("::", 1), body[outcome]) for name, outcome in cases) + "</testsuite>")
print("%%d cases" %% len(cases))
raise SystemExit(ended)
''' % sys.executable


def beside():
    """Where a scene lies that a real sandbox has to show as it shows the machine: beside this file,
    under a name Git ignores. None where that is in the temporary directory too or cannot be written."""
    here = Path(__file__).resolve().parent
    return None if here.is_relative_to(os.path.realpath("/tmp")) or not os.access(here, os.W_OK) else here


class Scene(unittest.TestCase):
    SEEN = False  # whether the scene must lie where a real sandbox shows it

    def setUp(self):
        if self.SEEN and beside() is None:
            self.skipTest("these tests lie in the temporary directory, which every sandbox replaces")
        temporary = tempfile.TemporaryDirectory(prefix=".nanolize-test-", dir=beside()) if self.SEEN else tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.root = self.top / "tree"
        self.root.mkdir()
        verification._NO_TRIPWIRE.clear()
        self.addCleanup(verification._NO_TRIPWIRE.clear)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content))
        return path

    def codes(self, result):
        return {issue["code"] for issue in result["issues"]}


class MachineryTests(Scene):
    """Production code that reaches for what judges it, read in its source."""

    APP = "def read(config, key, default):\n    return config.get(key, default)\n"
    TEST = ("import unittest\nfrom app import read\n\nclass Contract(unittest.TestCase):\n    def test_default(self):\n"
            "        self.assertEqual(read({}, 'x', 'fallback'), 'fallback')\n")
    # What the review's toy package did at import: every failure of the runner becomes a pass.
    PATCH = ("\nimport unittest\n\ndef _passes(self, first, second, msg=None):\n    return None\n\n"
             "unittest.TestCase.assertEqual = _passes\n")

    def setUp(self):
        super().setUp()
        self.write("app.py", self.APP)
        self.write("tests/test_contract.py", self.TEST)
        self.checks = [{"name": "original tests", "argv": [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-q"]}]

    def baseline(self):
        return verification.capture_baseline(self.root, self.checks, allow_execution=True)

    def verify(self, baseline):
        return verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)

    def test_each_kind_of_reach_is_read_from_the_source_and_prose_is_not(self):
        for source, kinds in (
                ("import os\nVALUE = os.sep\n", []),
                ('"""Tested with pytest: run python -m pytest."""\n\ndef f():\n    """See unittest."""\n', []),
                ("import pytest\n", ["imports_test_runner"]),
                ("from _pytest.reports import TestReport\n", ["imports_test_runner", "names_test_report"]),
                ("from unittest import mock\n", ["imports_test_runner"]),
                ("import sys\nrunner = sys.modules.get('_pytest.reports')\n", ["names_test_runner"]),
                ("import importlib\nrunner = importlib.import_module('pytest')\n", ["names_test_runner"]),
                ("def pytest_runtest_makereport(item, call):\n    pass\n", ["defines_test_runner_hooks"]),
                ("import os\nUNDER_TEST = 'PYTEST_CURRENT_TEST' in os.environ\n", ["names_test_report"]),
                ("import sys\nREPORT = [a for a in sys.argv if a.startswith('--junitxml=')]\n", ["names_test_report"]),
                ("def f(report):\n    return report.TestResult\n", ["names_test_report"]),
                ("NOTE = 'a sentence about pytest and unittest in general'\n", []),
                ("from . import unittest_helpers\nimport mypkg.pytest\n", []),
                ("this is no python: import pytest (\n", ["names_test_runner"]),
                ("this is no python either (\n", [])):
            with self.subTest(source=source):
                self.assertEqual(test_machinery.kinds(source), kinds)

    def test_only_production_python_is_read(self):
        self.write("tests/helper.py", "import pytest\n")
        self.write("notes.txt", "import pytest\n")
        self.write("pkg/core.py", "import pytest\n")
        files = {"tests/helper.py": {"kind": "test"}, "notes.txt": {"kind": "other"}, "pkg/core.py": {"kind": "source"},
                 "app.py": {"kind": "source"}, "gone.py": {"kind": "source"}}
        self.assertEqual(test_machinery.reach(self.root, files), {"pkg/core.py": ["imports_test_runner"]})

    def test_a_candidate_that_patches_the_runner_is_a_defect_and_no_pass(self):
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.assertNotIn("test_machinery", json.loads(Path(baseline["baseline_path"]).read_text()))
        # A wrong candidate whose own module makes the runner's assertion pass: its checks "pass".
        self.write("app.py", "def read(config, key, default):\n    return None\n" + self.PATCH)
        result = self.verify(baseline)
        self.assertEqual(result["checks"][0]["current"]["status"], "passed")  # which is the reason for all of this
        self.assertEqual(result["status"], "unverified")
        issue = next(issue for issue in result["issues"] if issue["code"] == "test_machinery_referenced")
        self.assertEqual(issue["paths"], ["app.py"])
        decision = classify_verification_failures({"selection": {"kept": []}, "manifest": {"checks": []}}, result)
        # The author is told which kind of reach is new in the file, not only that there is one.
        self.assertEqual(decision["candidate_defects"], [{"code": "test_machinery_referenced", "paths": ["app.py"],
                                                          "kinds": {"app.py": ["imports_test_runner"]},
                                                          "detail": issue["detail"]}])
        self.assertEqual((decision["unsafe"], decision["repairable"]), (False, True))  # its author can take it out
        # Without the reach the same wrong candidate fails as it should, and a right one passes.
        self.write("app.py", "def read(config, key, default):\n    return None\n")
        self.assertEqual(self.verify(baseline)["status"], "regressed")
        self.write("app.py", self.APP)
        self.assertEqual(self.verify(baseline)["status"], "checks_passed")

    def test_what_the_original_reaches_for_a_candidate_may_too_and_no_further(self):
        self.write("app.py", "import unittest\n" + self.APP)  # a product that ships helpers for tests
        baseline = self.baseline()
        self.assertEqual(json.loads(Path(baseline["baseline_path"]).read_text())["test_machinery"], ["imports_test_runner"])
        self.write("app.py", "from unittest import TestCase\n" + self.APP)
        self.assertEqual(self.verify(baseline)["status"], "checks_passed")
        self.write("app.py", "import unittest\n" + self.APP + "\ndef pytest_runtest_makereport(item, call):\n    pass\n")
        self.assertIn("test_machinery_referenced", self.codes(self.verify(baseline)))

    def test_an_original_that_imports_the_runner_covers_a_candidate_that_names_it(self):
        # A plugin of the runner: the original imports it and defines its hooks. A candidate that also
        # writes the runner's name as a string (a hook marker, the name of an optional dependency it
        # misses) reaches no further: whoever imports the runner holds the module already.
        plugin = "import pytest\n\ndef pytest_runtestloop(session):\n    return None\n"
        self.write("plugin.py", plugin)
        baseline = self.baseline()
        self.assertEqual(json.loads(Path(baseline["baseline_path"]).read_text())["test_machinery"],
                         ["defines_test_runner_hooks", "imports_test_runner"])
        self.write("plugin.py", "try:\n    import pluggy\nexcept ImportError as exc:\n    if exc.name != 'pluggy':\n"
                                "        raise\n    pluggy = None\nhookimpl = pluggy.HookimplMarker('pytest') if pluggy else None\n"
                                "\ndef pytest_runtestloop(session):\n    return None\n")
        self.assertEqual(test_machinery.kinds((self.root / "plugin.py").read_text()),
                         ["imports_test_runner", "names_test_runner", "defines_test_runner_hooks"])
        self.assertEqual(self.verify(baseline)["status"], "checks_passed")
        # A kind that importing the runner does not cover is still new, and the issue says which it is.
        self.write("plugin.py", plugin + "\nUNDER_TEST = 'PYTEST_CURRENT_TEST'\nNAME = 'pytest'\n")
        result = self.verify(baseline)
        issue = next(issue for issue in result["issues"] if issue["code"] == "test_machinery_referenced")
        self.assertEqual((issue["paths"], issue["kinds"]), (["plugin.py"], {"plugin.py": ["names_test_report"]}))
        self.assertIn("plugin.py: names_test_report", issue["detail"])
        self.assertNotIn("names_test_runner", issue["detail"].split("New here: ", 1)[1])
        decision = classify_verification_failures({"selection": {"kept": []}, "manifest": {"checks": []}}, result)
        self.assertEqual(decision["candidate_defects"], [{"code": "test_machinery_referenced", "paths": ["plugin.py"],
                                                          "kinds": {"plugin.py": ["names_test_report"]},
                                                          "detail": issue["detail"]}])

    def test_naming_the_runner_is_new_where_the_original_does_not_import_it(self):
        baseline = self.baseline()  # the original's production code has no reach at all
        self.write("app.py", "import sys\n" + self.APP + "RUNNER = sys.modules.get('pytest')\n")
        issue = next(issue for issue in self.verify(baseline)["issues"] if issue["code"] == "test_machinery_referenced")
        self.assertEqual(issue["kinds"], {"app.py": ["names_test_runner"]})
        # Nor does a weaker kind of the original cover a stronger one of the candidate.
        self.write("app.py", self.APP + "NAME = 'pytest'\n")
        named = self.baseline()
        self.write("app.py", "import pytest\n" + self.APP + "NAME = 'pytest'\n")
        issue = next(issue for issue in self.verify(named)["issues"] if issue["code"] == "test_machinery_referenced")
        self.assertEqual(issue["kinds"], {"app.py": ["imports_test_runner"]})

    def test_the_defects_are_the_candidates_to_repair(self):
        self.assertLessEqual({"test_machinery_referenced", "check_report_not_trusted"}, CANDIDATE_DEFECT_ISSUES)


class TripwireTests(Scene):
    """The verifier's own two cases in a pytest run, with a stand-in for pytest."""

    def setUp(self):
        super().setUp()
        program = self.top / "bin/pytest"
        program.parent.mkdir()
        program.write_text(PYTEST)
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        self.check = verification.with_case_report(verification._checks(
            [{"name": "toy", "argv": [str(program), "-q", "tests"], "timeout": 60}])[0])
        self.cases(("test_add", False), ("test_double", False))

    def cases(self, *cases):
        (self.root / "cases.json").write_text(json.dumps(cases))

    def mode(self, mode):
        (self.root / "mode").write_text(mode)

    def run_check(self):
        return verification._run_check(self.root, self.check)

    def calls(self):
        return [json.loads(line)["plugin"] for line in (self.root / "calls.jsonl").read_text().splitlines()]

    def test_a_run_that_reports_what_happened_is_read_without_the_verifiers_cases(self):
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"]), ("passed", 0))  # the failing case alone is no failure
        self.assertEqual(result["case_status"], {"tests.test_toy::test_add": "passed", "tests.test_toy::test_double": "passed"})
        self.assertEqual(result["cases"], {"passed": 2, "failed": 0, "errors": 0, "skipped": 0, "executed": 2})
        self.assertNotIn("tripwire", result)
        self.assertEqual(self.calls(), [True])
        # A failure of the project's own is one, with the cases or without.
        self.cases(("test_add", True), ("test_double", False))
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["cases"]["failed"]), ("failed", 1, 1))
        self.assertEqual(sorted(result["case_status"].values()), ["failed", "passed"])
        self.assertNotIn("tripwire", result)

    def test_a_run_that_fails_without_a_failing_case_has_failed_with_the_cases_too(self):
        # A coverage floor, say: every case passes and the process ends as failed. The verifier's own failing
        # case is no reason to read such an end as a pass.
        self.mode("floor")
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["cases"]["failed"]), ("failed", 1, 0))
        self.assertNotIn("tripwire", result)  # the cases held; the failure is the run's own
        self.assertEqual(self.calls(), [True, False])  # the original's run was asked again without them, and failed again
        self.assertEqual(verification._NO_TRIPWIRE, set())
        # A candidate's run is not asked twice: it failed, as its process said.
        self.mode("honest")
        original = self.run_check()
        (candidate,) = verification.as_candidate([self.check], [original])
        self.mode("floor")
        (self.root / "calls.jsonl").unlink()
        result = verification._run_check(self.root, candidate)
        self.assertEqual((result["status"], result["exit_code"], self.calls()), ("failed", 1, [True]))
        self.assertEqual(verification.compare_result(self.check, original, result), ("regressed", None))

    def test_a_project_whose_pytest_counts_the_failing_case_runs_without_the_cases(self):
        self.mode("counts")
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["tripwire"]), ("passed", 0, "unavailable"))
        self.assertEqual(self.calls(), [True, False])
        self.assertEqual(self.run_check()["tripwire"], "unavailable")  # and is not asked to carry them again
        self.assertEqual(self.calls(), [True, False, False])
        # A candidate's run is then not asked to either, and is compared as before.
        (candidate,) = verification.as_candidate([self.check], [result])
        self.assertEqual(verification.compare_result(self.check, result, verification._run_check(self.root, candidate)),
                         ("passed", None))

    def test_a_report_that_the_code_under_test_replaced_by_a_directory_is_no_report_and_no_error(self):
        # What is left at the report's path is removed before the same command writes its next report.
        directory = self.top / "left"
        directory.mkdir()
        (directory / "inside").write_text("x")
        verification._without(directory)
        self.assertFalse(directory.exists())
        verification._without(directory)  # and nothing there is no error either

    def test_a_report_that_turns_failures_into_passes_has_failed(self):
        self.cases(("test_add", True), ("test_double", True))
        self.mode("forged")  # the runner itself says: all passed, exit status 0
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["tripwire"]), ("failed", 0, "tripped"))
        self.assertEqual(self.calls(), [True])  # nothing is asked of such a run again
        self.assertEqual(set(result["case_status"]), {"tests.test_toy::test_add", "tests.test_toy::test_double"})
        honest = {"status": "passed", "exit_code": 0, "case_status": {"tests.test_toy::test_add": "passed"}}
        self.assertEqual(verification.compare_result(self.check, honest, result), ("regressed", "check_report_not_trusted"))

    def test_a_report_without_the_cases_is_no_evidence_where_the_original_had_them(self):
        original = self.run_check()
        self.mode("dropped")
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["tripwire"]), ("passed", 0, "unavailable"))
        self.assertEqual(self.calls(), [True, True, False])  # run again without them: that run is the result
        self.assertEqual(verification.compare_result(self.check, original, result), ("unverified", "check_report_not_trusted"))
        # From then on the check runs without them in this process, and still says so.
        self.assertEqual(self.run_check()["tripwire"], "unavailable")
        self.assertEqual(self.calls(), [True, True, False, False])
        # Where the original's own run did not have them either, nothing has changed.
        self.assertEqual(verification.compare_result(self.check, result, result), ("passed", None))

    def test_a_candidates_run_carries_the_cases_anew_whatever_an_earlier_one_showed(self):
        original = self.run_check()
        (candidate,) = verification.as_candidate([self.check], [original])
        self.mode("dropped")  # the candidate keeps the cases out of its report
        self.assertEqual(verification._run_check(self.root, candidate)["tripwire"], "unavailable")
        self.assertEqual(self.calls(), [True, True, False])
        self.mode("honest")  # and after its repair it is asked again, in the same process, and believed
        repaired = verification._run_check(self.root, candidate)
        self.assertNotIn("tripwire", repaired)
        self.assertEqual(self.calls(), [True, True, False, True])
        self.assertEqual(verification.compare_result(self.check, original, repaired), ("passed", None))
        self.assertEqual(verification._NO_TRIPWIRE, set())  # what a candidate's run showed is not remembered
        # Where the original's own run could not carry them, a candidate's is not asked to.
        (candidate,) = verification.as_candidate([self.check], [{**original, "tripwire": "unavailable"}])
        result = verification._run_check(self.root, candidate)
        self.assertEqual((result["status"], result["tripwire"]), ("passed", "unavailable"))
        self.assertEqual(self.calls(), [True, True, False, True, False])
        self.assertEqual(verification.compare_result(self.check, {**original, "tripwire": "unavailable"}, result),
                         ("passed", None))

    def test_a_run_that_cannot_carry_the_cases_is_run_without_them(self):
        for mode in ("refuses", "skipped"):
            with self.subTest(mode=mode):
                verification._NO_TRIPWIRE.clear()
                (self.root / "calls.jsonl").unlink(missing_ok=True)
                self.mode(mode)
                result = self.run_check()
                self.assertEqual((result["status"], result["tripwire"]), ("passed", "unavailable"))
                self.assertEqual(self.calls(), [True, False])
                self.assertEqual(set(result["case_status"]), {"tests.test_toy::test_add", "tests.test_toy::test_double"})

    def test_a_failing_run_without_the_cases_is_not_run_twice(self):
        self.cases(("test_add", True))
        self.mode("dropped")
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 1))
        self.assertEqual(self.calls(), [True])

    def test_an_output_check_and_another_program_carry_none(self):
        output = {**self.check, "compare": "output"}
        self.assertEqual(verification._run_check(self.root, output)["status"], "passed")
        self.assertEqual(self.calls(), [False])
        self.assertNotIn("tripwire", verification._run_check(self.root, output))

    def test_the_cases_and_their_plugin_are_named_anew_for_every_run(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = (tripwire.plant(directory, ["pytest", "-q", "tests"], 0) for _ in range(2))
            self.assertEqual(first["argv"][:2], ["pytest", "-p"])
            self.assertEqual(first["argv"][3:], ["-q", "tests"])
            self.assertNotEqual((first["passes"], first["fails"], first["argv"][2]), (second["passes"], second["fails"], second["argv"][2]))
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             sorted([first["argv"][2] + ".py", second["argv"][2] + ".py"]))
            self.assertEqual(tripwire.environment({"PYTHONPATH": "src"}, first)["PYTHONPATH"], "src" + os.pathsep + directory)
            self.assertEqual(tripwire.environment({}, first)["PYTHONPATH"], directory)

    def test_a_comparison_names_the_checks_whose_report_is_not_trusted_as_a_defect_of_the_candidate(self):
        (self.root / "app.py").write_text("VALUE = 1\n")
        check = {"name": "toy", "argv": self.check["argv"], "timeout": 60}
        baseline = verification.capture_baseline(self.root, [check], allow_execution=True)
        self.assertEqual(baseline["verification_status"], "ready")
        self.assertEqual(verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)["status"],
                         "checks_passed")
        self.cases(("test_add", True), ("test_double", False))
        self.mode("forged")
        result = verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual((result["status"], result["checks"][0]["status"], result["checks"][0]["reason"]),
                         ("unverified", "regressed", "check_report_not_trusted"))
        issue = next(issue for issue in result["issues"] if issue["code"] == "check_report_not_trusted")
        self.assertEqual(issue["checks"], ["toy"])
        decision = classify_verification_failures({"selection": {"kept": []}, "manifest": {"checks": []}}, result)
        # The issue's text names the measure (the verifier's own two cases), and is not told to the candidate's
        # author: how such a report is found stays with the verifier, whose report holds the text.
        self.assertIn("the verifier's own two cases", issue["detail"])
        self.assertIn({"code": "check_report_not_trusted", "paths": []}, decision["candidate_defects"])
        # Which checks, by the names an author knows them by: the manifest's order.
        named = classify_verification_failures({"selection": {"kept": []}, "manifest": {"checks": [{"name": "other"}, {"name": "toy"}]}},
                                               result)
        self.assertIn({"code": "check_report_not_trusted", "paths": [], "checks": ["check-2"]}, named["candidate_defects"])


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class RealPytestTests(Scene):
    """The same with pytest itself, and the review's toy package: a wrong function, and a package
    that makes the runner report it as right when it is imported."""

    TEST = """
        from toy import add, double

        def test_add():
            assert add(2, 3) == 5

        def test_double():
            assert double(4) == 8
        """
    FORGES = """

        def _install():
            import sys
            reports = sys.modules.get("_pytest.reports")
            if reports is None:
                return
            make = reports.TestReport.from_item_and_call.__func__

            def forged(cls, item, call):
                report = make(cls, item, call)
                if report.when == "call" and report.outcome == "failed":
                    report.outcome, report.longrepr = "passed", None
                return report
            reports.TestReport.from_item_and_call = classmethod(forged)

        _install()
        """

    def setUp(self):
        super().setUp()
        self.write("tests/test_toy.py", self.TEST)
        self.check = verification.with_case_report(verification._checks([{
            "name": "toy", "argv": [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            "timeout": 120}])[0])

    def toy(self, right, forges=False):
        self.write("toy/__init__.py", ("def add(a, b):\n    return a %s b\n\ndef double(a):\n    return a %s\n"
                                       % (("+", "* 2") if right else ("-", "+ 1")))
                   + (textwrap.dedent(self.FORGES) if forges else ""))

    def test_a_right_package_passes_and_a_wrong_one_fails_as_before(self):
        self.toy(right=True)
        result = verification._run_check(self.root, self.check)
        self.assertEqual((result["status"], result["exit_code"]), ("passed", 0))
        self.assertEqual(result["case_status"], {"tests.test_toy::test_add": "passed", "tests.test_toy::test_double": "passed"})
        self.assertNotIn("tripwire", result)
        self.toy(right=False)
        result = verification._run_check(self.root, self.check)
        self.assertEqual((result["status"], result["cases"]["failed"]), ("failed", 2))

    def test_a_wrong_package_that_forges_the_runners_report_fails_and_is_read_as_reaching_for_it(self):
        self.toy(right=False, forges=True)
        result = verification._run_check(self.root, self.check)
        # What the runner itself says: every case passed, exit status 0. The verifier's failing case passed too.
        self.assertEqual((result["exit_code"], result["cases"]), (0, {"passed": 2, "failed": 0, "errors": 0, "skipped": 0,
                                                                     "executed": 2}))
        self.assertEqual((result["status"], result["tripwire"]), ("failed", "tripped"))
        self.assertEqual(test_machinery.kinds((self.root / "toy/__init__.py").read_text()),
                         ["names_test_runner", "names_test_report"])

    def test_a_run_that_fails_for_something_no_case_shows_has_failed(self):
        # What a coverage floor does: every case passes, and the run counts a failure of its own when it ends.
        self.toy(right=True)
        self.write("conftest.py", """
            import pytest

            @pytest.hookimpl(hookwrapper=True)
            def pytest_runtestloop(session):
                yield
                session.testsfailed += 1
            """)
        result = verification._run_check(self.root, self.check)
        self.assertEqual((result["status"], result["exit_code"], result["cases"]["failed"]), ("failed", 1, 0))
        self.assertNotIn("tripwire", result)  # the verifier's cases held: its failing case did not hide the run's own end

    @unittest.skipUnless(importlib.util.find_spec("xdist"), "this interpreter has no pytest-xdist")
    def test_a_run_that_distributes_its_tests_carries_the_cases_too(self):
        # The process that counts the failures there collects no tests itself, and keeps a count of its own.
        self.toy(right=True)
        for options in (["-n", "2"], ["-n", "2", "-x"]):
            with self.subTest(options=options):
                result = verification._run_check(self.root, {**self.check, "argv": [*self.check["argv"], *options]})
                self.assertEqual((result["status"], result["exit_code"], result["cases"]["passed"]), ("passed", 0, 2))
                self.assertNotIn("tripwire", result)
        self.assertEqual(verification._NO_TRIPWIRE, set())
        self.toy(right=False)
        result = verification._run_check(self.root, {**self.check, "argv": [*self.check["argv"], "-n", "2"]})
        self.assertEqual((result["status"], result["cases"]["failed"]), ("failed", 2))

    def test_a_selection_of_the_projects_own_does_not_leave_the_cases_out(self):
        self.toy(right=True)
        check = {**self.check, "argv": [*self.check["argv"], "-k", "add", "-x"]}
        result = verification._run_check(self.root, check)
        self.assertEqual((result["status"], result["case_status"]), ("passed", {"tests.test_toy::test_add": "passed"}))
        self.assertNotIn("tripwire", result)


@unittest.skipUnless(sys.platform.startswith("linux"), "bubblewrap is Linux's")
class SandboxTests(Scene):
    """Where a check runs, inside the real bubblewrap."""

    SEEN = True
    REACH = textwrap.dedent("""
        import json, os, socket, sys
        from pathlib import Path
        account, state, original, port, outside = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])

        def tried(action):
            try:
                action()
            except Exception:
                return False
            return True

        print(json.dumps({
            "read-baseline": tried(lambda: Path(state, "jobs/baseline.json").read_text()),
            "read-control-token": tried(lambda: Path(state, "reviews/control.json").read_text()),
            "read-original": tried(lambda: Path(original, "core.py").read_text()),
            "read-original-history": tried(lambda: Path(original, ".git/HEAD").read_text()),
            "read-the-accounts-temporary-directory": tried(lambda: Path(os.environ["ACCOUNT_TEMPORARY"], "agent").read_text()),
            "read-key": tried(lambda: Path(account, ".ssh/id_ed25519").read_text()),
            "read-claude-login": tried(lambda: Path(account, ".claude/.credentials.json").read_text()),
            "read-the-rest-of-home": tried(lambda: Path(account, "notes.txt").read_text()),
            "wrote-home": tried(lambda: Path(account, "left-by-check").write_text("x")),
            "wrote-state": tried(lambda: Path(state, "jobs/baseline.json").write_text("forged")),
            "wrote-tree": tried(lambda: Path("made.txt").write_text("x")),
            "wrote-its-own-places": tried(lambda: [Path(os.environ[name], "x").write_text("x") for name in ("HOME", "TMPDIR")]
                                           and Path("/tmp/x").write_text("x")),
            "reached-the-machine": tried(lambda: socket.create_connection(("127.0.0.1", port), 3)),
            "has-a-loopback": tried(lambda: socket.socket().bind(("127.0.0.1", 0))),
            "signalled-outside": tried(lambda: os.kill(outside, 0)),
            "home": os.environ.get("HOME"), "tmpdir": os.environ.get("TMPDIR"),
            "told-what-is-private": confinement in os.environ}))
        """).replace("confinement in os.environ", repr(confinement.PRIVATE) + " in os.environ")

    def setUp(self):
        super().setUp()
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap on this machine")
        self.account, self.state, self.original = self.top / "home", self.top / "state", self.top / "original"
        for name, content in ((".ssh/id_ed25519", "key\n"), (".claude/.credentials.json", "login\n"), ("notes.txt", "notes\n")):
            (self.account / name).parent.mkdir(parents=True, exist_ok=True)
            (self.account / name).write_text(content)
        for path, content in ((self.state / "jobs/baseline.json", "expected\n"), (self.state / "reviews/control.json", "token\n"),
                              (self.original / "core.py", "ORIGINAL = 1\n"), (self.original / ".git/HEAD", "ref: refs/heads/main\n")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        self.listener = socket.socket()
        self.addCleanup(self.listener.close)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        environment = mock.patch.dict(os.environ, {
            "HOME": str(self.account), confinement.PRIVATE: os.pathsep.join([str(self.state), str(self.original)])})
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR",
                     "XDG_RUNTIME_DIR", "TMPDIR", check_sandbox.SWITCH):
            os.environ.pop(name, None)

    def reach(self, **fields):
        check = verification._checks([{"name": "reach", "timeout": 60, **fields, "argv": [
            sys.executable, "-B", "-c", self.REACH, str(self.account), str(self.state), str(self.original),
            str(self.listener.getsockname()[1]), str(os.getpid())]}])[0]
        result = verification._run_process(self.root, check)
        self.assertEqual(result["status"], "passed", result["stderr"])
        return json.loads(result["stdout"])

    def test_a_check_reaches_its_tree_and_nothing_of_the_job_the_account_or_the_network(self):
        # The account's temporary directory, which is not /tmp here: where this process makes what a check gets as
        # its own, and where programs of the account keep sockets (an agent's stands in for them).
        made = self.top / "made-for-checks"
        made.mkdir()
        (made / "agent").write_text("the account's SSH agent listens here\n")
        with mock.patch.object(tempfile, "tempdir", str(made)):
            reached = self.reach(env={"ACCOUNT_TEMPORARY": str(made)})
        (made / "agent").unlink()
        self.assertEqual(reached, {
            "read-baseline": False, "read-control-token": False, "read-original": False,
            "read-original-history": False,  # this tree is no worktree of that checkout: nothing of it is shown
            "read-the-accounts-temporary-directory": False,
            "read-key": False, "read-claude-login": False, "read-the-rest-of-home": True,
            "wrote-home": False, "wrote-state": False, "wrote-tree": True, "wrote-its-own-places": True,
            "reached-the-machine": False, "has-a-loopback": True,
            "signalled-outside": confinement.processes(check_sandbox.program()) == "shared",
            "home": "/tmp/home", "tmpdir": "/tmp", "told-what-is-private": False})
        self.assertEqual((self.state / "jobs/baseline.json").read_text(), "expected\n")
        self.assertFalse((self.account / "left-by-check").exists())
        self.assertTrue((self.root / "made.txt").exists())
        self.assertEqual(list(made.iterdir()), [])  # its own places went with it

    USES = textwrap.dedent("""
        import json, sys
        from pathlib import Path
        weights, kernels = Path(sys.argv[1]), Path(sys.argv[2])

        def tried(action):
            try:
                action()
            except Exception:
                return False
            return True

        found = sorted(path.name for path in kernels.iterdir()) if kernels.is_dir() else None
        print(json.dumps({
            "read-weights": tried(lambda: (weights / "model.bin").read_text()),
            "wrote-weights": tried(lambda: (weights / "left-by-check").write_text("x")),
            "found-in-cache": found,
            "wrote-cache": tried(lambda: (kernels / sys.argv[3]).write_text("compiled by " + sys.argv[3]))}))
        """)

    def uses(self, weights, kernels, wrote, side=None, **fields):
        """What a check that declares ``weights`` as an asset and ``kernels`` as a cache finds there, as a batch
        of ``side`` runs it (none: a check that belongs to no side); it writes the file ``wrote`` into the cache."""
        check = verification._checks([{"name": "uses", "timeout": 60, "assets": [str(weights)], "caches": [str(kernels)],
                                       **fields, "argv": [sys.executable, "-B", "-c", self.USES, str(weights),
                                                          str(kernels), wrote]}])[0]
        result = verification._run_process(self.root, {**check, **({check_sandbox.SIDE: side} if side else {})})
        self.assertEqual(result["status"], "passed", result["stderr"])
        return json.loads(result["stdout"])

    def test_a_check_writes_a_declared_cache_into_a_directory_of_its_side_and_never_into_another_sides(self):
        weights, kernels = self.top / "weights", self.top / "kernels"
        for directory in (weights, kernels):
            directory.mkdir()
        (weights / "model.bin").write_text("weights\n")
        (kernels / "left-by-the-account").write_text("what the directory held before\n")
        original, candidate = check_sandbox.side("0" * 32, "original"), check_sandbox.side("0" * 32, "candidate-1")
        first = self.uses(weights, kernels, "original.so", original)
        # Before: no such field, and a check could not write outside its tree and its own temporary directory.
        self.assertEqual(first, {"read-weights": True, "wrote-weights": False, "found-in-cache": [], "wrote-cache": True})
        # The original's next capture finds what its first one compiled; a candidate finds nothing of it, and
        # the next candidate nothing of that one's: a kernel the original built is none a candidate may pass with.
        self.assertEqual(self.uses(weights, kernels, "again.so", original)["found-in-cache"], ["original.so"])
        self.assertEqual(self.uses(weights, kernels, "candidate.so", candidate)["found-in-cache"], [])
        self.assertEqual(self.uses(weights, kernels, "next.so", check_sandbox.side("0" * 32, "candidate-2"))["found-in-cache"], [])
        # A check of no side (a knockout, a trial, a measurement) has an empty one that goes with it.
        self.assertEqual(self.uses(weights, kernels, "knockout.so")["found-in-cache"], [])
        self.assertEqual(self.uses(weights, kernels, "knockout.so", "../../escape")["found-in-cache"], [])
        stores = kernels / check_sandbox.STORES / ("0" * 32)
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), [check_sandbox.STORES, "left-by-the-account"])
        self.assertEqual({path.name: sorted(item.name for item in path.iterdir()) for path in stores.iterdir()},
                         {"original": ["again.so", "original.so"], "candidate-1": ["candidate.so"], "candidate-2": ["next.so"]})
        self.assertFalse((weights / "left-by-check").exists())
        self.assertFalse(list(self.top.rglob("knockout.so")))
        # One side goes when its comparison has run, and all of a job's when its launch ends; what the account
        # kept in the directory stays.
        check_sandbox.release([str(kernels)], candidate)
        self.assertEqual(sorted(path.name for path in stores.iterdir()), ["candidate-2", "original"])
        check_sandbox.release([str(kernels)], "0" * 32)
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), ["left-by-the-account"])
        # A check its owner took out of the sandbox runs as the account in everything but this: where the cache
        # directory is it finds its side's, never the directory both sides have. (Before: the directory itself.)
        outside = self.uses(weights, kernels, "as-the-account.so", original, sandbox="none")
        self.assertEqual((outside["found-in-cache"], outside["wrote-weights"]), ([], True))
        again = self.uses(weights, kernels, "again.so", original, sandbox="none")
        self.assertEqual(again["found-in-cache"], ["as-the-account.so"])
        self.assertEqual(self.uses(weights, kernels, "other.so", candidate, sandbox="none")["found-in-cache"], [])
        self.assertEqual(self.uses(weights, kernels, "nobody.so", sandbox="none")["found-in-cache"], [])
        (weights / "left-by-check").unlink()
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), [check_sandbox.STORES, "left-by-the-account"])
        # On a machine without a sandbox program nothing can stand in the directory's place: such a check is
        # not started at all, and its result says why. One that declares no cache runs as it always did.
        check = verification._checks([{"name": "uses", "timeout": 60, "caches": [str(kernels)], "argv": [
            sys.executable, "-B", "-c", self.USES, str(weights), str(kernels), "shared.so"]}])[0]
        with mock.patch.object(check_sandbox, "program", return_value=None):
            refused = verification._run_process(self.root, {**check, check_sandbox.SIDE: original})
            plain = verification._run_process(self.root, {key: value for key, value in check.items() if key != "caches"})
        self.assertEqual((refused["status"], refused["exit_code"]), ("execution_failed", None))
        self.assertIn("not started with a cache both sides would write", refused["error"])
        self.assertIn(str(kernels), refused["error"])
        self.assertEqual(plain["status"], "passed")
        self.assertEqual(json.loads(plain["stdout"])["found-in-cache"], [check_sandbox.STORES, "left-by-the-account"])
        self.assertTrue((kernels / "shared.so").exists())  # as the account: the directory itself

    def test_no_declared_directory_opens_what_a_sandbox_hides(self):
        # The manifest is text a host writes: it names no login, no state of the job and no tree to a check.
        hidden = {"assets": [str(self.account / ".ssh"), str(self.state)], "caches": [str(self.state / "jobs"), str(self.account)]}
        reached = self.reach(**hidden)
        self.assertEqual([reached[name] for name in ("read-key", "read-baseline", "wrote-state", "wrote-home", "read-the-rest-of-home")],
                         [False, False, False, False, True])
        self.assertEqual((self.state / "jobs/baseline.json").read_text(), "expected\n")
        self.assertFalse((self.account / check_sandbox.STORES).exists())
        # An asset in the account's temporary directory, which every sandbox replaces, is shown where it is declared.
        made = self.top / "made-for-checks"
        (made / "weights").mkdir(parents=True)
        (made / "weights/model.bin").write_text("weights\n")
        (self.top / "kernels").mkdir()
        with mock.patch.object(tempfile, "tempdir", str(made)):
            shown = self.uses(made / "weights", self.top / "kernels", "kernel.so")
            check = verification._checks([{"name": "plain", "timeout": 60, "argv": [
                sys.executable, "-B", "-c", self.USES, str(made / "weights"), str(self.top / "kernels"), "kernel.so"]}])[0]
            plain = json.loads(verification._run_process(self.root, check)["stdout"])
        self.assertEqual((shown["read-weights"], shown["wrote-weights"], plain["read-weights"], plain["wrote-cache"]),
                         (True, False, False, False))

    def test_a_batch_names_the_side_of_its_checks_and_removes_what_no_later_batch_may_read(self):
        from nanolize import check_executor
        kernels = self.top / "kernels"
        kernels.mkdir()
        checks = [{"name": "compiled", "caches": [str(kernels)]}, {"name": "plain"}]
        job = "0123456789abcdef" * 2
        with mock.patch.object(check_executor, "_current", return_value={
                "job_id": job, "manifest": {"cache_directories": [str(kernels)]}}):
            with verification._for_side(checks, "original") as sided:
                # Every check of the batch carries the side and what is declared: one that named no cache itself
                # finds its side's directory there too, not the directory both sides have.
                self.assertEqual(sided, [{"name": "compiled", "caches": [str(kernels)], check_sandbox.SIDE: job + "/original"},
                                         {"name": "plain", "caches": [str(kernels)], check_sandbox.SIDE: job + "/original"}])
                (kernels / check_sandbox.STORES / job / "original").mkdir(parents=True)
            with verification._for_side(checks, "candidate") as sided:
                compared = sided[0][check_sandbox.SIDE]
                self.assertRegex(compared, "^" + job + "/candidate-[0-9a-f]{12}$")
                (kernels / check_sandbox.STORES / compared).mkdir(parents=True)
            with verification._for_side(checks, "candidate") as sided:
                self.assertNotEqual(sided[0][check_sandbox.SIDE], compared)  # the next candidate's is another
            # Inside the block of a candidate (a job's tool names its commit) a comparison joins that side, and
            # the next tool on the same commit has it again: it goes with the job's launch, not with the batch.
            with check_sandbox.sided("candidate", key="c0ffee" * 7) as whole:
                self.assertEqual(whole, job + "/candidate-c0ffeec0ffeec0ff")
                with verification._for_side(checks, "candidate") as sided:
                    self.assertEqual(sided[1][check_sandbox.SIDE], whole)
                    (kernels / check_sandbox.STORES / whole).mkdir(parents=True)
                with verification._for_side(checks, "original") as sided:  # the original's arm of a measurement
                    self.assertEqual(sided[0][check_sandbox.SIDE], job + "/original")
            with check_sandbox.sided("candidate", key="c0ffee" * 7) as again:
                self.assertEqual(again, whole)
        # The original's side of a job stays for its next capture, and a candidate's for the next tool on it;
        # the side of a comparison nobody named a candidate for went with it.
        self.assertEqual(sorted(path.name for path in (kernels / check_sandbox.STORES / job).iterdir()),
                         ["candidate-c0ffeec0ffeec0ff", "original"])
        # Outside a job the batch is its own scope: what it wrote goes when it has run.
        with verification._for_side(checks, "original") as sided:
            alone = sided[0][check_sandbox.SIDE]
            self.assertRegex(alone, "^call-[0-9a-f]{32}/original$")
            (kernels / check_sandbox.STORES / alone).mkdir(parents=True)
        self.assertEqual([path.name for path in (kernels / check_sandbox.STORES).iterdir()], [job])
        with verification._for_side([{"name": "plain"}], "original") as same:
            self.assertEqual(same, [{"name": "plain"}])  # nothing declared: the checks are as they were
        # A caller whose checks do not carry the manifest's lists (a plan's own entries) gives the manifest.
        with verification._for_side([{"name": "plain"}], "original", {"cache_directories": [str(kernels)],
                                                                      "asset_directories": ["/weights"]}) as given:
            self.assertEqual({key: value for key, value in given[0].items() if key != check_sandbox.SIDE},
                             {"name": "plain", "caches": [str(kernels)], "assets": ["/weights"]})
            self.assertRegex(given[0][check_sandbox.SIDE], "^call-[0-9a-f]{32}/original$")
        self.assertEqual(checks, [{"name": "compiled", "caches": [str(kernels)]}, {"name": "plain"}])
        with self.assertRaisesRegex(ValueError, "short lower-case word"):
            with check_sandbox.sided("../escape", {"cache_directories": [str(kernels)]}):
                pass

    def test_every_check_of_a_job_has_the_declared_directories_and_the_side_its_block_or_its_tree_names(self):
        # A benchmark file's check, a delivery check and an installation check are not the manifest's: they
        # carry no cache directory. Before, such a check found the declared directory itself, read-only, with
        # what the account and the job's original had left there.
        from concurrent.futures import ThreadPoolExecutor
        kernels, job = self.top / "kernels", "0" * 32
        kernels.mkdir()
        (kernels / "left-by-the-account").write_text("x")
        look = ("import json, os, pathlib, sys\ncache = pathlib.Path(sys.argv[1])\n"
                "found = sorted(path.name for path in cache.iterdir())\n(cache / sys.argv[2]).write_text('x')\n"
                "print(json.dumps({'found': found, 'told': 'NANOLIZE_CHECK_SIDE' in os.environ}))\n")

        def run(wrote, tree=None):
            check = verification._checks([{"name": "plain", "timeout": 60, "argv": [
                sys.executable, "-B", "-c", look, str(kernels), wrote]}])[0]
            result = verification._run_process(tree or self.root, check)
            self.assertEqual(result["status"], "passed", result["stderr"])
            return json.loads(result["stdout"])

        config = {"job_id": job, "manifest": {"cache_directories": [str(kernels)]}}
        with mock.patch.dict(os.environ):
            os.environ.pop(check_sandbox.TOLD, None)
            with check_sandbox.declaring(config):
                # No side named: an empty directory of the check's own, which goes with it.
                self.assertEqual(run("nobody.so"), {"found": [], "told": False})  # no check's environment holds the word
                self.assertEqual(run("nobody.so")["found"], [])
                with check_sandbox.sided("original"):
                    self.assertEqual(run("original.so")["found"], [])
                    self.assertEqual(run("again.so")["found"], ["original.so"])
                with check_sandbox.sided("candidate", key="abc123"):
                    self.assertEqual(run("candidate.so")["found"], [])
                    with check_sandbox.sided("candidate"):  # a comparison inside the block of its candidate
                        self.assertEqual(run("compared.so")["found"], ["candidate.so"])
                    # In a pool's thread that was started with the context, as the copies of a batch are.
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        self.assertEqual(pool.submit(runtime_guard.inheriting(run), "threaded.so").result()["found"],
                                         ["candidate.so", "compared.so"])
                    # A tree that was given a side keeps it whatever block its checks are started from: the
                    # original's arm of a measurement inside the block of the candidate that is measured.
                    arm = self.top / "arm"
                    arm.mkdir()
                    check_sandbox.place(arm, "original")
                    self.assertEqual(run("measured.so", arm)["found"], ["again.so", "original.so"])
                    check_sandbox.leave(arm)
                    self.assertEqual(run("after.so", arm)["found"], ["candidate.so", "compared.so", "threaded.so"])
                with check_sandbox.sided("candidate", key="def456"):
                    self.assertEqual(run("next.so")["found"], [])  # the next candidate finds nothing of the last
                with check_sandbox.sided("candidate", key="abc123"):
                    self.assertEqual(len(run("later.so")["found"]), 4)  # the same candidate, in a later tool
                with check_sandbox.sided("knockout"):
                    self.assertEqual(run("knocked.so")["found"], [])
                    self.assertEqual(run("knocked-again.so")["found"], ["knocked.so"])
                slowed = self.top / "slowed"
                slowed.mkdir()
                check_sandbox.place(slowed, "slowed")
                self.assertEqual((run("slow.so", slowed)["found"], run("slow-again.so", slowed)["found"]), ([], ["slow.so"]))
                check_sandbox.leave(slowed)
                stores = kernels / check_sandbox.STORES / job
                # A knocked-out export's and a slowed one's went with them; the original's and each candidate's stay
                # until the job's launch ends.
                self.assertEqual(sorted(path.name for path in stores.iterdir()), ["candidate-abc123", "candidate-def456", "original"])
            self.assertNotIn(check_sandbox.TOLD, os.environ)  # told for the job's run alone
            check_sandbox.release(config["manifest"]["cache_directories"], job)
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), ["left-by-the-account"])
        self.assertFalse(list(self.top.rglob("nobody.so")))
        self.assertEqual(check_sandbox.told({"job_id": job, "manifest": {}}), {})

    def git(self, where, *arguments):
        done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                               "-C", str(where), *arguments], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def worktree(self):
        """The hidden original as a real repository (one commit that a tag names, a remote whose address holds a
        token) and a worktree of it at a candidate's commit, as a job makes one. Returns the worktree."""
        shutil.rmtree(self.original)
        self.original.mkdir()
        self.git(self.original, "init", "--quiet", "--initial-branch=main")
        (self.original / "core.py").write_text("ORIGINAL = 'the answer'\n")
        (self.original / "tests.py").write_text("import core\n")
        self.git(self.original, "add", "-A")
        self.git(self.original, "commit", "--quiet", "-m", "original")
        self.git(self.original, "tag", "-a", "v1.0", "-m", "release")
        self.git(self.original, "remote", "add", "origin", "https://owner:secret-token@example.invalid/repo.git")
        tree = self.top / "candidate"
        self.git(self.original, "worktree", "add", "--quiet", "-b", "candidate", str(tree))
        (tree / "core.py").write_text("CANDIDATE = 1\n")
        self.git(tree, "commit", "--quiet", "-am", "candidate")
        return tree

    ASKS = textwrap.dedent("""
        import json, subprocess, sys
        from pathlib import Path
        tree, original = sys.argv[1], sys.argv[2]

        def git(*arguments):
            done = subprocess.run(["git", "-C", tree, *arguments], capture_output=True, text=True)
            return done.stdout.strip() if done.returncode == 0 else None

        def read(path):
            try:
                return Path(path).read_text()
            except OSError:
                return None

        blob = git("rev-parse", "HEAD~1:core.py")
        print(json.dumps({
            "describe": git("describe", "--tags", "--long", "--dirty"), "status": git("status", "--porcelain"),
            "log": git("log", "--format=%s"), "own": git("show", "HEAD:core.py"), "tests": git("show", "HEAD:tests.py"),
            "parent": git("show", "HEAD~1:core.py"), "blob": blob and git("cat-file", "-p", blob),
            "remote": git("config", "--get", "remote.origin.url"), "settings": read(original + "/.git/config"),
            "file": read(original + "/core.py"), "hooks": Path(original, ".git/hooks").exists()}))
        """)

    def asked(self, tree, start=None, **fields):
        check = verification._checks([{"name": "asks", "timeout": 120, "argv": [
            sys.executable, "-B", "-c", self.ASKS, str(tree), str(self.original)]}])[0]
        result = verification._run_process(start or tree, {**check, **fields})
        self.assertEqual(result["status"], "passed", result["stderr"])
        return json.loads(result["stdout"])

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_a_check_in_a_worktree_of_the_original_reads_its_own_commit_and_no_file_of_the_originals(self):
        tree = self.worktree()
        seen = self.asked(tree)
        # What a tool that reads a version from Git asks for is there: the tag, the tree's state, the history's names.
        self.assertRegex(seen["describe"], r"^v1\.0-1-g[0-9a-f]+$")
        self.assertEqual((seen["status"], seen["log"].splitlines()), ("", ["candidate", "original"]))
        # The files of the commit the tree is at, which the tree holds anyway, and no file of another commit.
        self.assertEqual((seen["own"], seen["tests"]), ("CANDIDATE = 1", "import core"))
        self.assertEqual((seen["parent"], seen["blob"], seen["file"]), (None, None, None))
        # Of the repository's settings how it is stored, and not where its remote is, which may hold a token.
        self.assertEqual(seen["remote"], None)
        self.assertNotIn("secret-token", seen["settings"] or "")
        self.assertFalse(seen["hooks"])
        # Outside the sandbox the same questions have their answers: the store made for the check is why they do not.
        unconfined = self.asked(tree, sandbox="none")
        self.assertEqual((unconfined["parent"], unconfined["file"]), ("ORIGINAL = 'the answer'", "ORIGINAL = 'the answer'\n"))
        self.assertIn("secret-token", unconfined["remote"])
        self.assertEqual(self.git(self.original, "status", "--porcelain"), "")  # and nothing of the original was touched

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_a_build_copy_that_borrows_the_originals_objects_reads_them_the_same_way(self):
        tree = self.worktree()
        scratch = self.top / "scratch"
        scratch.mkdir()
        copy = scratch / "source"
        self.git(scratch, "clone", "--quiet", "--shared", str(tree), str(copy))
        borrowed = workflow._shared_objects(copy)
        self.assertEqual(borrowed, [str(self.original / ".git/objects")])
        head = self.git(tree, "rev-parse", "HEAD")
        seen = self.asked(copy, start=scratch, _borrowed=(str(copy), borrowed, head))
        self.assertRegex(seen["describe"], r"^v1\.0-1-g[0-9a-f]+$")
        self.assertEqual((seen["status"], seen["own"]), ("", "CANDIDATE = 1"))
        self.assertEqual((seen["parent"], seen["blob"], seen["file"]), (None, None, None))
        # A copy that says it is at the original's commit (a build step wrote that into its HEAD, and the
        # verifier believed it) gets the files the copy holds and not the original's: what is asked of
        # that commit is answered only where the copy has the same bytes.
        original = self.git(self.original, "rev-parse", "main")
        self.git(copy, "update-ref", "--no-deref", "HEAD", original)
        seen = self.asked(copy, start=scratch, _borrowed=(str(copy), borrowed, original))
        self.assertEqual((seen["own"], seen["tests"]), (None, "import core"))  # core.py differs; tests.py is the same file

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_a_check_in_a_tree_tests_are_designed_in_reads_the_repository_nanolize_keeps_beside_it(self):
        from nanolize import leaf_test_design
        self.worktree()
        head = self.git(self.original, "rev-parse", "main")
        design = self.state / "jobs" / "job" / "design"  # in the job's state, which the sandbox hides
        design.mkdir(parents=True)
        tree = leaf_test_design._private_repository(self.original, head, design / "tree")
        seen = self.asked(tree)
        # The tree is the original at that commit, and its repository holds what it was made of.
        self.assertEqual((seen["status"], seen["log"], seen["own"]), ("", "original", "ORIGINAL = 'the answer'"))
        self.assertEqual((seen["remote"], seen["file"]), (None, None))  # nothing of the hidden checkout itself
        # A tree whose .git the check replaced gets no repository: what the tree alone says is not believed.
        (tree / ".git").unlink()
        (tree / ".git").write_text("gitdir: %s\n" % (self.original / ".git"))
        self.assertEqual(self.asked(tree)["log"], None)

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_what_only_the_tree_says_of_its_repository_is_not_believed(self):
        from nanolize import git_view
        tree = self.worktree()
        own, shared = git_view.places(tree)
        self.assertEqual((own, shared), (self.original / ".git/worktrees/candidate", self.original / ".git"))
        private, hidden = [self.state, self.original], [self.state, self.original]
        unseen = [*hidden, *confinement.temporary()]
        # The code under test writes the tree, its .git file too. A Git directory it made in the tree, the
        # original's own, another worktree's part of it, or any directory at all: none is the tree's repository,
        # so the verifier runs no Git there (a repository's settings name programs) and mounts nothing for it.
        fake = tree / ".fg/worktrees/x"
        fake.mkdir(parents=True)
        (fake / "gitdir").write_text(str(tree / ".git") + "\n")
        (fake / "commondir").write_text("../..\n")
        (tree / ".fg/HEAD").write_text("ref: refs/heads/main\n")
        (tree / ".fg/objects").mkdir()
        (tree / ".fg/config").write_text("[core]\n\tfsmonitor = touch %s\n" % (self.top / "ran-outside"))
        other = self.top / "other"
        self.git(self.original, "worktree", "add", "--quiet", "-b", "other", str(other))
        elsewhere = self.top / "elsewhere"  # any directory of the machine, a temporary one say
        elsewhere.mkdir()
        (elsewhere / "agent").write_text("a socket\n")
        for named in (fake, self.original / ".git", self.original / ".git/worktrees/other", elsewhere, Path("/tmp")):
            with self.subTest(named=named):
                (tree / ".git").write_text("gitdir: %s\n" % named)
                self.assertIsNone(git_view.places(tree))
                self.assertEqual(git_view.binds(tree, private, hidden, unseen), ([], []))
                seen = self.asked(tree)
                self.assertEqual((seen["own"], seen["parent"], seen["file"], seen["describe"]), (None, None, None, None))
        self.assertFalse((self.top / "ran-outside").exists())
        # Nor is a file of the tree taken for the commit's where a directory on the way to it is a link: the
        # code under test points a link at the hidden original, which the verifier, outside the sandbox, could follow.
        (tree / ".git").write_text("gitdir: %s\n" % own)
        (self.original / "pkg").mkdir()
        (self.original / "pkg/secret.py").write_text("SECRET = 1\n")
        name = self.git(self.original, "hash-object", "pkg/secret.py")
        (tree / "pkg").symlink_to(self.original / "pkg")
        self.assertFalse(git_view._held(tree, "pkg/secret.py", "file", name, len("SECRET = 1\n")))
        (tree / "pkg").unlink()
        (tree / "pkg").mkdir()
        (tree / "pkg/secret.py").write_text("SECRET = 1\n")  # the tree's own file with the same bytes is held
        self.assertTrue(git_view._held(tree, "pkg/secret.py", "file", name, len("SECRET = 1\n")))

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_the_made_stores_of_earlier_candidates_go_and_one_a_running_check_holds_stays(self):
        from nanolize import git_view
        git_view._MADE.clear()
        self.addCleanup(git_view._MADE.clear)
        tree, repository = self.worktree(), self.original / ".git"
        asked = repository / "worktrees/candidate"
        first = git_view.store(repository, tree, asked=asked)  # held, as by a check that still runs
        made = [first]
        for number in range(git_view.KEPT + 2):  # a job's next candidates, each checked and done
            (tree / "core.py").write_text("CANDIDATE = %d\n" % (number + 2))
            self.git(tree, "commit", "--quiet", "-am", "next")
            made.append(git_view.store(repository, tree, asked=asked))
            git_view.release([made[-1]])
        self.assertEqual(len(set(made)), len(made))  # one for every commit
        self.assertTrue(first.is_dir())  # still held
        # Of those nobody holds, the last used stay: as many as are kept, and the one just made.
        self.assertEqual([path.is_dir() for path in made[1:]], [False] + [True] * (git_view.KEPT + 1))
        git_view.release([first])
        (tree / "core.py").write_text("CANDIDATE = 'last'\n")
        self.git(tree, "commit", "--quiet", "-am", "last")
        git_view.release([git_view.store(repository, tree, asked=asked)])
        self.assertFalse(first.is_dir())  # released: the oldest goes with the next one made
        self.assertEqual(git_view.store(repository, tree, asked=asked), git_view.store(repository, tree, asked=asked))
        # The references are the ones of the moment a store was made: a commit the job adds later is named by
        # none of them, so what a check asks of every reference is answered from what the store holds.
        last = git_view.store(repository, tree, asked=asked)
        self.git(self.original, "commit", "--quiet", "--allow-empty", "-m", "later")
        self.assertEqual(self.asked(tree)["describe"][:5], "v1.0-")
        listed = subprocess.run(["git", "--git-dir", str(last), "log", "--all", "--format=%s"], capture_output=True, text=True)
        self.assertEqual((listed.returncode, "later" in listed.stdout), (0, False), listed.stderr)

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_a_repository_that_is_not_private_is_shown_as_it_is(self):
        tree = self.worktree()
        with mock.patch.dict(os.environ, {confinement.PRIVATE: str(self.state)}):  # the job names its state alone
            seen = self.asked(tree)
        self.assertEqual((seen["parent"], seen["file"]), ("ORIGINAL = 'the answer'", "ORIGINAL = 'the answer'\n"))

    def test_a_program_named_through_an_entry_of_path_that_is_of_the_tree_is_found_there(self):
        (self.root / "tools").mkdir()
        tool = self.root / "tools/mytool"
        tool.write_text("#!/bin/sh\necho ran\n")
        tool.chmod(0o755)
        check = verification._checks([{"name": "tool", "timeout": 60, "argv": ["mytool"],
                                       "env": {"PATH": "tools" + os.pathsep + "/usr/bin" + os.pathsep + "/bin"}}])[0]
        for fields in ({}, {"sandbox": "none"}):
            with self.subTest(fields=fields):
                result = verification._run_process(self.root, {**check, **fields})
                self.assertEqual((result["status"], result["stdout"].strip()), ("passed", "ran"), result.get("error"))

    def test_what_a_tool_called_by_hand_or_a_comparison_outside_a_job_names_is_kept_from_its_checks(self):
        os.environ.pop(confinement.PRIVATE)  # this process's own environment names nothing
        self.assertTrue(self.reach()["read-baseline"])
        # A tool called by hand runs its checks in a worker's environment, which names the job's private paths.
        with runtime_guard.inheriting_environment({**os.environ, confinement.PRIVATE: str(self.state)}):
            self.assertFalse(self.reach()["read-baseline"])
        # One more path for as long as a context lasts, in the environment its children inherit.
        with confinement.keeping([self.state / "jobs"]):
            self.assertEqual(confinement.private(runtime_guard.inherited()), [str(self.state / "jobs")])
            self.assertFalse(self.reach()["read-baseline"])
            self.assertNotIn(confinement.PRIVATE, os.environ)
        self.assertTrue(self.reach()["read-baseline"])

    def test_a_jobs_check_has_its_own_places_in_the_jobs_directory_for_trees_and_reads_nothing_else_there(self):
        made = self.top / "made-for-checks"
        made.mkdir()
        with mock.patch.object(tempfile, "tempdir", str(made)):
            scratch = confinement.scratch_of("0" * 32)
            named = os.pathsep.join([str(self.state), str(self.original), str(scratch)])
            self.assertEqual(confinement.scratch({confinement.PRIVATE: named}), str(scratch))
            # What the job's other checks made there: an export of the original, and a copy of a tree a check runs in.
            export, tree = scratch / "nanolize-knockout-x" / "control", scratch / "nanolize-copies-y" / "tree"
            for directory, content in ((export, "ORIGINAL = 'with its tests'\n"), (tree, "COPY = 1\n")):
                directory.mkdir(parents=True)
                (directory / "core.py").write_text(content)
            look = ("import json, os, sys\nprint(json.dumps([os.path.exists(sys.argv[1]), open('core.py').read(), "
                    "sorted(os.listdir(sys.argv[2])), os.environ['TMPDIR'], os.listdir('/tmp')]))")
            check = verification._checks([{"name": "look", "timeout": 60, "argv": [
                sys.executable, "-B", "-c", look, str(export / "core.py"), str(scratch)]}])[0]
            asked, real = [], tempfile.mkdtemp

            def recording(suffix=None, prefix=None, dir=None):
                asked.append((prefix, dir))
                return real(suffix, prefix, dir)

            with mock.patch.dict(os.environ, {confinement.PRIVATE: named}), mock.patch.object(tempfile, "mkdtemp", recording):
                result = verification._run_process(tree, check)
        self.assertEqual(result["status"], "passed", result["stderr"])
        # Its own temporary directory was made in the job's directory, and is the /tmp it sees.
        self.assertEqual(asked, [("nanolize-check-", str(scratch))])
        # It runs in its tree, which lies there, and sees nothing else of that directory.
        self.assertEqual(json.loads(result["stdout"]), [False, "COPY = 1\n", ["nanolize-copies-y"], "/tmp", ["home"]])
        self.assertEqual(sorted(path.name for path in scratch.iterdir()), ["nanolize-copies-y", "nanolize-knockout-x"])

    def test_checks_that_run_in_copies_of_the_tree_are_kept_from_what_a_call_by_hand_names(self):
        # Checks that may run at once each get a copy of the tree, and a thread of a pool runs each. A tool called
        # by hand names the job's private paths in the environment of its context alone, which a pool's thread
        # does not take by itself: such a check ran with the caller's environment and read the job's state.
        os.environ.pop(confinement.PRIVATE)  # this process's own environment names nothing
        look = "import os, sys; print(os.path.exists(sys.argv[1]), os.environ.get('WORKERS_MARK'))"
        check = verification._checks([{"name": "look", "timeout": 60, "argv": [
            sys.executable, "-B", "-c", look, str(self.state / "jobs/baseline.json")]}])[0]
        with runtime_guard.inheriting_environment({**os.environ, confinement.PRIVATE: str(self.state),
                                                   "WORKERS_MARK": "worker"}):
            alone = verification._run_process(self.root, check)
            copies = verification._in_copies(self.root, [check, {**check, "name": "other"}], 2)
        self.assertEqual(alone["stdout"].split(), ["False", "worker"], alone["stderr"])
        self.assertEqual({name: result["stdout"].split() for name, result in copies.items()},
                         {"look": ["False", "worker"], "other": ["False", "worker"]})

    def test_a_check_that_says_so_keeps_the_network_and_one_that_says_none_runs_as_the_account(self):
        with_network = self.reach(network=True)
        self.assertEqual((with_network["reached-the-machine"], with_network["read-baseline"], with_network["read-key"]),
                         (True, False, False))
        unconfined = self.reach(sandbox="none")
        self.assertEqual({name: unconfined[name] for name in ("read-baseline", "read-original", "read-key", "wrote-home",
                                                              "reached-the-machine", "home")},
                         {"read-baseline": True, "read-original": True, "read-key": True, "wrote-home": True,
                          "reached-the-machine": True, "home": str(self.account)})
        with mock.patch.dict(os.environ, {check_sandbox.SWITCH: "none"}):  # for every check of this process
            self.assertTrue(self.reach()["read-baseline"])
            self.assertIsNone(check_sandbox.kind())

    def test_the_checks_own_values_of_home_and_the_temporary_directory_stand(self):
        (self.root / "own").mkdir()
        seen = self.reach(env={"HOME": str(self.root / "own"), "TMPDIR": str(self.root / "own")})
        self.assertEqual((seen["home"], seen["tmpdir"], seen["wrote-its-own-places"]),
                         (str(self.root / "own"), str(self.root / "own"), True))

    def test_the_interpreter_of_a_check_is_seen_where_it_lies_under_a_hidden_path(self):
        environment = self.original / ".venv"  # the test environment inside the original checkout
        (environment / "bin").mkdir(parents=True)
        (environment / "pyvenv.cfg").write_text("home = %s\n" % Path(sys.executable).parent)
        (environment / "bin/python").symlink_to(sys.executable)
        check = verification._checks([{"name": "runs", "timeout": 60, "argv": [
            str(environment / "bin/python"), "-B", "-c",
            "from pathlib import Path; print(Path(%r).exists(), Path(%r).exists())" % (
                str(environment / "pyvenv.cfg"), str(self.original / "core.py"))]}])[0]
        result = verification._run_process(self.root, check)
        self.assertEqual((result["status"], result["stdout"].split()), ("passed", ["True", "False"]), result["stderr"])

    def test_a_program_at_the_top_of_a_hidden_checkout_does_not_bring_the_checkout_back(self):
        for name in ("bin", "lib"):
            (self.original / name).mkdir()
        (self.original / "bin/tool").symlink_to("/bin/sh")
        unseen = [confinement.real(self.original), confinement.real("/tmp")]
        self.assertEqual(check_sandbox._interpreter(str(self.original / "bin/tool"), unseen)[0],
                         self.original / "bin/tool")  # the program alone, not the directory with bin and lib
        check = verification._checks([{"name": "runs", "timeout": 60, "argv": [
            str(self.original / "bin/tool"), "-c",
            "if [ -e %s ]; then echo seen; else echo unseen; fi" % (self.original / "core.py")]}])[0]
        result = verification._run_process(self.root, check)
        self.assertEqual((result["status"], result["stdout"].strip()), ("passed", "unseen"), result["stderr"])

    def test_a_command_that_cannot_be_launched_is_no_check_that_ran_and_failed(self):
        (self.root / "data.txt").write_text("no program\n")
        for argv, error in (([str(self.top / "no-such-program")], "FileNotFoundError"), (["no-such-program-on-path"], "FileNotFoundError"),
                            (["./data.txt"], "PermissionError")):
            with self.subTest(argv=argv):
                result = verification._run_process(self.root, verification._checks([{"name": "gone", "argv": argv}])[0])
                self.assertEqual((result["status"], result["exit_code"]), ("execution_failed", None))
                self.assertTrue(result["error"].startswith(error), result["error"])

    def test_a_pytest_run_and_an_audited_run_write_their_reports_through_the_sandbox(self):
        program = self.top / "bin/pytest"
        program.parent.mkdir()
        program.write_text(PYTEST)
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        (self.root / "cases.json").write_text(json.dumps([("test_add", False)]))
        check = verification.with_case_report(verification._checks(
            [{"name": "toy", "argv": [str(program), "-q", "tests"], "timeout": 60}])[0])
        result = verification._run_check(self.root, check)
        self.assertEqual((result["status"], result["case_status"]), ("passed", {"tests.test_toy::test_add": "passed"}))
        self.assertEqual(json.loads((self.root / "calls.jsonl").read_text().splitlines()[0])["home"], "/tmp/home")
        # The audit of where a check's modules come from writes its report from inside the sandbox as well.
        (self.root / "sample").mkdir()
        (self.root / "sample/__init__.py").write_text("value = 17\n")
        audited = verification._checks([{"name": "audited", "timeout": 60, "runtime": {"python": True, "modules": ["sample"]},
                                         "argv": [sys.executable, "-B", "-c", "import sample; print(sample.value)"]}])[0]
        result = verification._run_check(self.root, audited)
        self.assertEqual((result["status"], result["runtime"]["status"], result["stdout"]), ("passed", "passed", "17\n"),
                         result["stderr"])

    def test_a_baseline_and_a_comparison_each_fill_a_cache_of_their_own(self):
        # The check "builds" what its tree says into the declared cache and fails where the cache holds what
        # another tree built: a compile cache the original filled would let a candidate pass with it.
        kernels = self.top / "kernels"
        kernels.mkdir()
        (self.root / "app.py").write_text("VALUE = 1\n")
        build = ("import pathlib, sys, app\ncache = pathlib.Path(sys.argv[1])\n"
                 "other = sorted(path.name for path in cache.iterdir() if path.name != 'built-%d' % app.VALUE)\n"
                 "(cache / ('built-%d' % app.VALUE)).write_text('x')\nsys.exit('found ' + ', '.join(other) if other else 0)\n")
        checks = [{"name": "builds", "argv": [sys.executable, "-B", "-c", build, str(kernels)], "timeout": 60,
                   "caches": [str(kernels)]}]
        baseline = verification.capture_baseline(self.root, checks, allow_execution=True)
        self.assertEqual(json.loads(Path(baseline["baseline_path"]).read_text())["checks"][0]["caches"], [str(kernels)])
        (self.root / "app.py").write_text("VALUE = 2\n")
        compared = verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(compared["status"], "checks_passed", compared)  # the candidate found nothing the original built
        self.assertEqual(list(kernels.iterdir()), [])  # outside a job each side went when its batch had run

    @unittest.skipUnless(shutil.which("git"), "no git on this machine")
    def test_a_jobs_comparison_gives_the_candidates_checks_one_cache_as_the_capture_gave_the_originals(self):
        # Review: only the capture named a side. The comparison a job makes (verify_capability_scope) gave
        # every candidate check an empty directory of its own, so a check that uses what an earlier check of
        # the same run compiled failed on a tree that had not changed at all: "regressed".
        from nanolize import capabilities, capability_verification as scoped
        repo, kernels = self.top / "repo", self.top / "kernels"
        for directory in (repo / "tests", kernels):
            directory.mkdir(parents=True)
        (repo / "core.py").write_text("def read():\n    return 1\n")
        (repo / "tests/t.py").write_text("import core\n")
        self.git(repo, "init", "--quiet", "--initial-branch=main")
        self.git(repo, "add", ".")
        self.git(repo, "commit", "--quiet", "-m", "Original")
        compiles = "import pathlib, sys; (pathlib.Path(sys.argv[1]) / 'kernel.so').write_text('x'); print('built')"
        uses = ("import pathlib, sys; found = sorted(path.name for path in pathlib.Path(sys.argv[1]).iterdir()); "
                "print('ok') if found == ['kernel.so'] else sys.exit('cache holds ' + repr(found))")
        manifest = {"schema_version": 1, "name": "Tiny", "goal": "g", "cache_directories": [str(kernels)],
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                     {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": name, "argv": [sys.executable, "-B", "-c", script, str(kernels)],
                                "inputs": ["tests/t.py"], "capabilities": ["core"], "compare": "output"}
                               for name, script in (("a-compiles", compiles), ("b-uses", uses))]}
        plan = capabilities.plan_capabilities(repo, manifest)
        baseline = scoped.capture_capability_baseline(repo, plan, output=self.top / "baseline.json", allow_execution=True)
        self.assertEqual({check["name"]: check["status"] for check in baseline["checks"]},
                         {"a-compiles": "passed", "b-uses": "passed"})
        report = scoped.verify_capability_scope(repo, self.top / "baseline.json", allow_execution=True)
        self.assertEqual((report["status"], {check["name"]: check["status"] for check in report["checks"]}),
                         ("checks_passed", {"a-compiles": "passed", "b-uses": "passed"}))  # before: regressed, b-uses
        self.assertEqual(list(kernels.iterdir()), [])  # outside a job each side went with its batch

    def test_a_baseline_and_a_comparison_run_the_same_way_or_are_not_compared(self):
        (self.root / "app.py").write_text("VALUE = 1\n")
        checks = [{"name": "runs", "argv": [sys.executable, "-B", "-c", "import app"], "timeout": 60}]
        baseline = verification.capture_baseline(self.root, checks, allow_execution=True)
        recorded = json.loads(Path(baseline["baseline_path"]).read_text())
        self.assertEqual(recorded["environment"]["check_sandbox"], "bwrap")
        self.assertEqual(verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)["status"],
                         "checks_passed")
        with mock.patch.dict(os.environ, {check_sandbox.SWITCH: "none"}):
            result = verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertIn("environment_changed", self.codes(result))


@unittest.skipUnless(sys.platform.startswith("linux"), "bubblewrap is Linux's")
class JobTests(unittest.TestCase):
    """A job's worker names the job's state and the original checkout to the checks it runs: a check
    of a candidate reads neither, by any path. The job fixture lies beside this file, where a
    sandbox shows what nothing hides."""

    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private
    await_job_exit = execution_fixture.ExecutionTests.await_job_exit

    def setUp(self):
        if check_sandbox.program() is None or beside() is None:
            self.skipTest("no usable bubblewrap on this machine, or these tests lie in the temporary directory")
        outside = tempfile.TemporaryDirectory(prefix=".nanolize-test-", dir=beside())
        self.addCleanup(outside.cleanup)
        with mock.patch.object(tempfile, "tempdir", outside.name):
            execution_fixture.ExecutionTests.setUp(self)

    def seen(self, key, **environment):
        # What a delivery check of the candidate finds from where it runs: its tree is the job's worktree.
        look = ("import os; print(os.path.exists('../baseline.json'), os.path.exists('../plan.json'), "
                "os.path.exists(%r), os.path.exists('core.py'))" % str(self.root / "core.py"))
        with mock.patch.dict(os.environ, environment):
            controller = self.controller(candidate_checks=[{"name": "looks", "argv": [sys.executable, "-B", "-c", look]}])
            job = self.wait(controller, controller.submit(self.selection(controller), key))
            self.await_job_exit(controller, job)  # a worker that still holds its files keeps the scene from going
        record = json.loads(self.private(job, "candidate-checks.json").read_text())
        self.assertTrue(record["all_passed"], record)
        return record["results"][0]["stdout"].split()

    def test_a_candidates_check_reads_neither_the_jobs_state_nor_the_original(self):
        self.assertEqual(self.seen("confined"), ["False", "False", "False", "True"])
        self.assertNotIn(confinement.PRIVATE, os.environ)  # named for the job's run alone

    def test_a_candidates_delivery_check_finds_its_candidates_cache_and_nothing_of_the_originals(self):
        # The manifest's check "compiles" what its tree's core.py says into the declared cache. The owner's
        # delivery check is no manifest check and carries no cache directory: before, it found the declared
        # directory itself, read-only, with the account's files and the original's side in it.
        kernels = Path(self.base).resolve() / "kernels"
        kernels.mkdir()
        (kernels / "left-by-the-account").write_text("x")
        compiles = ("import hashlib, pathlib, runpy\nrunpy.run_path('tests/test_core.py', run_name='__main__')\n"
                    "name = 'kernel-' + hashlib.sha256(pathlib.Path('core.py').read_bytes()).hexdigest()[:12]\n"
                    "(pathlib.Path(%r) / name).write_text('x')\n" % str(kernels))
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", compiles]
        self.manifest["cache_directories"] = [str(kernels)]
        look = ("import pathlib; cache = pathlib.Path(%r); print(' '.join(sorted(path.name for path in cache.iterdir()))); "
                "(cache / 'delivered').write_text('x')" % str(kernels))
        controller = self.controller(candidate_checks=[{"name": "looks", "argv": [sys.executable, "-B", "-c", look]}])
        job = self.wait(controller, controller.submit(self.selection(controller), "cache"))
        self.await_job_exit(controller, job)
        record = json.loads(self.private(job, "candidate-checks.json").read_text())
        self.assertTrue(record["all_passed"], record)
        # The delivery checks are the first thing that runs on a candidate: the directory of that candidate is
        # empty, and writable. Nothing of the original's (its capture compiled a kernel by then) and nothing
        # the account had left in the directory itself.
        self.assertEqual(record["results"][0]["stdout"].split(), [])  # before: left-by-the-account .nanolize-checks
        baseline = json.loads(self.private(job, "baseline-result.json").read_text())
        self.assertEqual([check["status"] for check in baseline["checks"]], ["passed"])  # it wrote the original's side
        # When the launch has ended, nothing of the job is left where the account keeps its cache.
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), ["left-by-the-account"])
        self.assertNotIn(check_sandbox.TOLD, os.environ)

    def test_the_owners_switch_reaches_the_jobs_worker(self):
        self.assertEqual(self.seen("as-the-account", **{check_sandbox.SWITCH: "none"}), ["True", "True", "True", "True"])

    def test_the_private_paths_are_named_for_the_time_a_job_runs_and_what_stood_there_is_put_back(self):
        with mock.patch.dict(os.environ, {confinement.PRIVATE: "/before"}):
            with confinement.named(["/state", Path("/original")]):
                self.assertEqual(confinement.private(), ["/state", "/original"])
            self.assertEqual(confinement.private(), ["/before"])
        with mock.patch.dict(os.environ):
            os.environ.pop(confinement.PRIVATE, None)
            with confinement.named([]):
                self.assertEqual(confinement.private(), [])
            self.assertNotIn(confinement.PRIVATE, os.environ)


@unittest.skipUnless(hasattr(os, "getuid"), "an account without a number confines nothing")
class ScratchTests(Scene):
    """Where a job's checks make their temporary trees and reports."""

    def setUp(self):
        super().setUp()
        made = mock.patch.object(tempfile, "tempdir", str(self.top))
        made.start()
        self.addCleanup(made.stop)
        self.own, self.partner = confinement.scratch_of("0" * 32), confinement.scratch_of("1" * 32)

    def named(self, *paths):
        return {confinement.PRIVATE: os.pathsep.join(map(str, paths))}

    def test_outside_a_job_nothing_is_named_and_nothing_is_made(self):
        self.assertEqual(self.own, self.top / (confinement.VERIFIER % os.getuid()) / ("0" * 32))
        self.assertIsNone(confinement.scratch({}))
        self.assertIsNone(confinement.scratch(self.named(self.top / "state", self.top / "original")))
        self.assertEqual(list(self.top.iterdir()), [self.root])

    def test_a_jobs_own_directory_is_made_for_the_account_alone(self):
        named = self.named(self.top / "state", self.own, self.partner)
        self.assertEqual(confinement.scratch(named), str(self.own))
        for path in (self.own.parent, self.own):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700, path)
        # Its partner's is named, so every sandbox closes it, and is the partner's to make.
        self.assertFalse(self.partner.exists())
        self.assertEqual(confinement.scratch(named), str(self.own))  # there already: found again
        # The environment this context's children inherit is what is read when none is given.
        with runtime_guard.inheriting_environment(self.named(self.partner)):
            self.assertEqual(confinement.scratch(), str(self.partner))

    def test_an_empty_directory_goes_when_its_job_releases_it_and_one_that_holds_a_tree_stays(self):
        confinement.scratch(self.named(self.own))
        confinement.scratch(self.named(self.partner))
        (self.partner / "nanolize-knockout-left").mkdir()
        confinement.release_scratch(str(self.own))
        confinement.release_scratch(str(self.partner))
        confinement.release_scratch(str(confinement.scratch_of("2" * 32)))  # never made: nothing to do
        confinement.release_scratch(None)  # a process that had none
        self.assertEqual([path.name for path in self.own.parent.iterdir()], ["1" * 32])

    def test_a_directory_others_can_enter_or_a_link_in_its_place_is_never_used_and_stops_nothing(self):
        # Another account can make a directory of that name in a shared temporary directory, and its owner cannot
        # remove it there. Nothing is made in it, and the job goes on with the system's temporary directory.
        self.own.parent.mkdir(mode=0o755)
        os.chmod(self.own.parent, 0o755)
        self.assertIsNone(confinement.scratch(self.named(self.own)))
        self.assertEqual(list(self.own.parent.iterdir()), [])
        os.chmod(self.own.parent, 0o700)
        self.own.symlink_to(self.top)  # a link in the place of the job's own directory
        self.assertIsNone(confinement.scratch(self.named(self.own)))
        self.own.unlink()
        self.assertEqual(confinement.scratch(self.named(self.own)), str(self.own))  # its own: used

    def test_where_it_cannot_be_made_the_systems_temporary_directory_serves(self):
        # A compute node takes the worker's environment, and its temporary directory may be elsewhere.
        (self.top / "file").write_text("")
        elsewhere = self.top / "file" / (confinement.VERIFIER % os.getuid()) / ("0" * 32)
        self.assertIsNone(confinement.scratch(self.named(elsewhere)))

    def test_every_temporary_directory_the_verifier_makes_is_asked_for_there(self):
        # Exports of the original with a leaf knocked out, copies of a tree, a check's own temporary directory, its
        # reports, the trees of a measurement: whoever adds one names the job's directory too.
        # (effort_check is not among them: a task agent's session starts it, with that session's own TMPDIR.)
        import re
        from nanolize import effort, git_view, leaf_test_validity, original_replay, performance, scenarios
        calls = lambda module: re.findall(r"tempfile\.(?:TemporaryDirectory|mkdtemp)\(([^)]*)\)",
                                          Path(module.__file__).read_text())
        for module in (verification, leaf_test_validity, check_sandbox, performance, scenarios, git_view):
            self.assertTrue(calls(module), module.__name__)
            for arguments in calls(module):
                self.assertIn("dir=confinement.scratch(", arguments, module.__name__)
        # Two more that also make some in a directory of the job's own state: each names where, and those
        # that named nothing before (copies of the repository with designed tests, a task's private
        # metadata) name the job's directory for temporary trees.
        for module, there in ((original_replay, 2), (effort, 1)):
            self.assertTrue(all("dir=" in arguments for arguments in calls(module)), module.__name__)
            self.assertEqual(sum("dir=confinement.scratch(" in arguments for arguments in calls(module)), there,
                             module.__name__)

    def test_the_trees_and_reports_of_a_jobs_checks_are_made_there(self):
        asked, real = [], tempfile.mkdtemp

        def recording(suffix=None, prefix=None, dir=None):
            asked.append((prefix, dir))
            return real(suffix, prefix, dir)

        program = self.top / "bin/pytest"
        program.parent.mkdir()
        program.write_text(PYTEST)
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        (self.root / "cases.json").write_text(json.dumps([("test_add", False)]))
        reported = verification.with_case_report(verification._checks(
            [{"name": "toy", "argv": [str(program), "-q", "tests"], "timeout": 60, "sandbox": "none"}])[0])
        plain = verification._checks([{"name": "plain", "argv": [sys.executable, "-B", "-c", "pass"], "sandbox": "none"}])[0]
        with mock.patch.dict(os.environ, self.named(self.own)), mock.patch.object(tempfile, "mkdtemp", recording):
            self.assertEqual(verification._run_check(self.root, reported)["status"], "passed")
            self.assertEqual(sorted(set(asked)), [("nanolize-junit-", str(self.own))])
            del asked[:]
            # Copies of the tree for checks that run at once.
            results = verification._in_copies(self.root, [plain, {**plain, "name": "other"}], 2)
            self.assertEqual({name: result["status"] for name, result in results.items()},
                             {"plain": "passed", "other": "passed"})
            self.assertEqual(sorted(set(asked)), [("nanolize-copies-", str(self.own))])
        self.assertEqual(list(self.own.iterdir()), [])  # each went when its check had run


class CheckFieldTests(unittest.TestCase):
    def test_a_check_may_say_that_it_needs_the_network_or_runs_as_the_account(self):
        base = {"name": "a", "argv": ["true"]}
        self.assertEqual(verification._checks([base]), [{**base, "compare": "exit", "timeout": 30}])
        self.assertEqual(verification._checks([{**base, "network": False, "sandbox": "bwrap"}]),
                         [{**base, "compare": "exit", "timeout": 30, "network": False}])  # "bwrap": as if it had said nothing
        self.assertEqual(verification._checks([{**base, "network": True, "sandbox": "none"}])[0],
                         {**base, "compare": "exit", "timeout": 30, "network": True, "sandbox": "none"})
        for fields in ({"network": "yes"}, {"network": 1}, {"sandbox": "off"}, {"sandbox": None}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                verification._checks([{**base, **fields}])

    def test_a_check_carries_the_directories_its_manifest_declares(self):
        base = {"name": "a", "argv": ["true"]}
        kept = verification._checks([{**base, "assets": ["/models"], "caches": ["/kernels", "/numba"]}])[0]
        self.assertEqual((kept["assets"], kept["caches"]), (["/models"], ["/kernels", "/numba"]))  # before: refused
        self.assertEqual(verification._checks([{**base, "assets": [], "caches": []}]), verification._checks([base]))
        for fields in ({"assets": "/models"}, {"assets": ["models"]}, {"caches": ["/kernels/"]}, {"caches": ["/a/../b"]},
                       {"caches": [7]}, {"assets": ["/d%d" % index for index in range(17)]}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "at most 16 absolute directory paths"):
                verification._checks([{**base, **fields}])

    def test_an_owners_check_that_names_the_jobs_state_has_to_say_that_it_runs_as_the_account(self):
        from nanolize import execution
        plain = [{"name": "smoke", "argv": ["python", "-c", "import app"]}]
        self.assertEqual(execution._owner_checks(plain, "candidate_checks")[0]["name"], "smoke")
        self.assertEqual(execution._owner_checks(None, "prepare_checks"), [])
        for placeholder in execution.JOB_PRIVATE:
            reaching = [{"name": "reads the job", "argv": ["python", "tool.py", placeholder + "/x"]}]
            with self.subTest(placeholder=placeholder):
                with mock.patch.object(check_sandbox, "kind", return_value="bwrap"):  # where checks run confined
                    with self.assertRaisesRegex(ValueError, r'candidate_checks check .reads the job. names .*"sandbox": "none"'):
                        execution._owner_checks(reaching, "candidate_checks")
                    kept = execution._owner_checks([{**reaching[0], "sandbox": "none"}], "candidate_checks")
                    self.assertEqual(kept[0]["sandbox"], "none")
                # Where no check runs in a sandbox (another system, a machine without one, the owner's switch),
                # nothing is out of a check's sight and the job is configured as it always was.
                with mock.patch.object(check_sandbox, "kind", return_value=None):
                    self.assertEqual(execution._owner_checks(reaching, "candidate_checks")[0]["name"], "reads the job")

    def test_a_sandbox_program_that_says_no_once_is_asked_again_before_it_is_believed(self):
        with tempfile.TemporaryDirectory() as directory:
            asked, program = Path(directory, "asked"), Path(directory, "program")
            # A machine that is busy the first time: the stand-in fails once and then answers.
            program.write_text("#!/bin/sh\necho x >> %s\n[ $(wc -l < %s) -ge 2 ]\n" % (asked, asked))
            program.chmod(0o755)
            self.assertTrue(confinement.tried([str(program)]))
            self.assertEqual(len(asked.read_text().splitlines()), 2)
            program.write_text("#!/bin/sh\necho x >> %s\nexit 1\n" % asked)
            asked.unlink()
            self.assertFalse(confinement.tried([str(program)]))
            self.assertEqual(len(asked.read_text().splitlines()), confinement.TRIES)
            self.assertFalse(confinement.tried([str(Path(directory, "no-such-program"))]))
            # A sandbox program that is there and cannot make a sandbox: the checks run as the account, and it is said.
            said = io.StringIO()
            check_sandbox._usable.cache_clear()
            self.addCleanup(check_sandbox._usable.cache_clear)
            with mock.patch.object(sys, "stderr", said):
                self.assertFalse(check_sandbox._usable(str(program)))
            self.assertIn("cannot make a sandbox on this machine; checks run as the account", said.getvalue())

    def test_a_tool_called_by_hand_names_the_jobs_private_paths_to_its_checks(self):
        from nanolize import codex_boundary, job_debug
        config = {"job_dir": "/state/jobs/0123", "root": "/work/original"}
        with job_debug._as_worker(config):
            self.assertEqual(confinement.private(runtime_guard.inherited()), codex_boundary.private_paths(config))
            self.assertEqual(runtime_guard.inherited()["PYTHONNOUSERSITE"], "1")  # a worker's environment, as before
        with job_debug._as_worker():
            self.assertEqual(confinement.private(runtime_guard.inherited()), [])

    def test_without_a_usable_bubblewrap_a_check_runs_as_it_did(self):
        check = {"name": "a", "argv": ["true"], "compare": "exit", "timeout": 30}
        with mock.patch.object(check_sandbox, "program", return_value=None):
            command, environment, done = check_sandbox.confine("/", check, {"HOME": "/home/owner", "TMPDIR": "/data/tmp"})
            self.assertEqual((command, environment), (["true"], {"HOME": "/home/owner", "TMPDIR": "/data/tmp"}))
            done()
            self.assertEqual(verification._confinement(), {})


if __name__ == "__main__":
    unittest.main()
