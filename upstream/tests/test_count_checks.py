# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Count checks: the count files of a job with performance acceptance as marked checks of the manifest.

A count file needs no timing, so its check is a check of the manifest (``count``): it runs with the
behavior checks, on the original when the baseline is captured and on a candidate in every behavior
comparison. It is no behavior check anywhere: it covers no capability, fails no comparison and is
no obligation an author is told. What its tests show are the performance criteria they always were,
read from the comparison that ran them.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import capability_verification as scoped
from nanolize import check_executor, performance, repair_policy, source_reference, static_imports
from nanolize import performance_evidence as evidence
from nanolize import public_view
from nanolize import rewrite_stages as stages
from nanolize.capabilities import classify_checks, count_checks, plan_capabilities
from nanolize.execution_readiness import audit_execution_readiness
from nanolize.leaf_test_validity import leaf_tests
from nanolize.repair_policy import classify_verification_failures, criteria

ON = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": True, "knockout_scope": "declared"}
COUNT = "tests/nanolize_contracts/core/count_visits.py"
NAME = "performance-core-1"
# A pytest stand-in: runs the test functions of one file and reports each failure as pytest does
# (``Type: message`` as the failure's message, and the frames of its traceback as its text).
RUNNER = """import importlib.util, os, sys, traceback
from xml.sax.saxutils import escape, quoteattr
path, report = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("under_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def short(error):
    return "".join("%s:%d: in %s\\n" % (os.path.relpath(frame.filename), frame.lineno, frame.name)
                   for frame in traceback.extract_tb(error.__traceback__)[1:]) + "E   %s: %s\\n" % (type(error).__name__, error)
cases = {}
for test in sorted(item for item in dir(module) if item.startswith("test")):
    try:
        getattr(module, test)()
        cases[test] = ""
    except Exception as error:
        cases[test] = "<failure message=%s>" % quoteattr("%s: %s" % (type(error).__name__, error)) + escape(short(error)) + "</failure>"
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (path, test, mark)
                                         for test, mark in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""
ORIGINAL = """def total(values, visit):
    for value in values:
        visit(value)
    return sum(values)


def notes():
    return "one line"
"""
TWICE = ORIGINAL.replace("        visit(value)\n", "        visit(value)\n        visit(value)\n")
NO_NOTES = ORIGINAL.replace('    return "one line"', '    return open("notes-that-are-not-there.txt").read()')
COUNT_FILE = '''import core


def test_one_visit_for_each_value():
    """Summing four values visits each value once."""
    seen = []
    core.total([1, 2, 3, 4], seen.append)
    assert len(seen) <= 4


def test_the_notes_are_read_once():
    """Reading the notes returns one line."""
    assert core.notes().count("\\n") <= 1
'''


def command(path):
    return [sys.executable, "-B", "tests/runner.py", path, "{junit_path}"]


class Repository(unittest.TestCase):
    """A project with one leaf, a behavior test, an output check and a count file with its check."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text(ORIGINAL)
        (self.root / COUNT).parent.mkdir(parents=True)
        (self.root / "tests/runner.py").write_text(RUNNER)
        (self.root / "tests/test_core.py").write_text(
            "import core\n\n\ndef test_total():\n    assert core.total([1, 2], lambda value: None) == 3\n")
        (self.root / COUNT).write_text(COUNT_FILE)
        shared = {"capabilities": ["core"], "env": {"PYTHONPATH": "."}, "inputs": ["tests/runner.py"]}
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Count checks",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}],
            "checks": [
                {"name": "core-tests", **shared, "role": "contract", "test_nodes": ["tests/test_core.py"],
                 "argv": command("tests/test_core.py")},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [sys.executable, "-B", "-c", "from core import total; print(total([1, 2, 3], abs))"]},
                {"name": NAME, **shared, "role": "contract", "test_nodes": [COUNT], "count": True, "argv": command(COUNT)},
            ]}
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def plan(self):
        return plan_capabilities(self.root, self.manifest, excluded=[])

    def baseline(self):
        return scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True, check_validation=POLICY)

    def compared(self, source, baseline=None, **more):
        """The comparison of a candidate whose ``core.py`` is ``source`` with the original."""
        baseline = baseline or self.baseline()
        (self.root / "core.py").write_text(source)
        return scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True, **more)

    def contract(self):
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        return performance.build_contract(
            self.root, performance.settings(ON), head, {"kind": "local"},
            [{"path": COUNT, "kind": "count", "capability": "core", "check": self.manifest["checks"][2],
              "cases": [{"function": "test_one_visit_for_each_value", "measures": "Summing four values visits each value once."},
                        {"function": "test_the_notes_are_read_once", "measures": "Reading the notes returns one line."}]}],
            {}, 1.0)


class ManifestTests(Repository):
    def test_the_manifest_keeps_the_mark_and_the_plan_gives_the_check_a_scope_of_its_own(self):
        plan = self.plan()
        self.assertEqual([check.get("count") for check in plan["manifest"]["checks"]], [None, None, True])
        self.assertEqual(count_checks(plan["manifest"]["checks"]), {NAME})
        self.assertEqual({scope: [check["name"] for check in checks] for scope, checks in plan["checks"].items()},
                         {"retained": ["core-tests", "core-output"], "retired": [], "needs_adaptation": [], "count": [NAME]})
        # What runs is the check without what only a manifest says of it.
        self.assertNotIn("count", scoped._all_checks(plan)[2])
        self.assertEqual(performance._plain(plan["manifest"]["checks"][2]).keys() & {"count", "role", "capabilities"}, set())

    def test_a_plan_without_a_count_check_is_what_it_was(self):
        self.manifest["checks"] = self.manifest["checks"][:2]
        plan = self.plan()
        self.assertEqual(sorted(plan["checks"]), ["needs_adaptation", "retained", "retired"])
        self.assertNotIn("count", json.dumps(plan["manifest"]["checks"]))
        self.assertEqual(classify_checks(plan["manifest"]["checks"], ["app", "core"]).keys(),
                         {"retained", "retired", "needs_adaptation"})

    def test_the_mark_is_refused_anywhere_but_on_a_contract_check_with_its_file_and_its_leaf(self):
        marked = self.manifest["checks"][2]
        for changed in ({"role": "original"}, {"count": False}, {"count": "yes"}, {"pinned": True}, {"capabilities": []},
                        {"capabilities": ["app", "core"]}):
            self.manifest["checks"][2] = {**marked, **changed}
            with self.assertRaisesRegex(ValueError, "count is true on a contract check"):
                self.plan()
        self.manifest["checks"][2] = {key: value for key, value in marked.items() if key != "test_nodes"}
        with self.assertRaisesRegex(ValueError, "count is true on a contract check"):
            self.plan()

    def test_the_knockout_budget_and_the_doctor_count_the_behavior_checks_alone(self):
        from nanolize import doctor
        from nanolize.leaf_test_validity import sized_budget
        self.assertEqual(sized_budget(self.plan(), 7200)["checks"], 2)
        (self.root / "extra.py").write_text("def more():\n    return 1\n")
        self.manifest["capabilities"].append({"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]})
        self.manifest["checks"][2]["capabilities"] = ["extra"]
        declared = next(item for item in doctor.task_doctor(self.root, self.manifest)["items"] if item["id"] == "declared_checks")
        self.assertEqual((declared["detail"]["checks"], declared["detail"]["capabilities_without_direct_check"]),
                         (2, ["app", "extra"]))

    def test_an_author_contract_lists_no_count_check_and_moves_no_other_id(self):
        from nanolize import rewrite
        first, output, counted = self.manifest["checks"]
        self.manifest["checks"] = [first, counted, output]
        self.assertEqual(rewrite.contract(self.plan())["behavior_obligations"], [
            {"id": "check-1", "capabilities": ["core"], "comparison": "exit"},
            {"id": "check-3", "capabilities": ["core"], "comparison": "output"}])

    def test_a_count_check_of_a_leaf_outside_the_selection_is_retired_with_it(self):
        (self.root / "extra.py").write_text("def more():\n    return 1\n")
        self.manifest["capabilities"].append({"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]})
        self.manifest["checks"][2]["capabilities"] = ["extra"]
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.assertEqual([check["name"] for check in plan["checks"]["retired"]], [NAME])
        self.assertNotIn("count", plan["checks"])

    def test_a_leaf_whose_only_check_is_a_count_check_has_no_check(self):
        (self.root / "extra.py").write_text("def more():\n    return 1\n")
        self.manifest["capabilities"].append({"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]})
        self.manifest["checks"][2]["capabilities"] = ["extra"]
        plan = self.plan()
        self.assertEqual(plan["unverified_capabilities"], ["extra"])
        audit = audit_execution_readiness(self.root, plan, True)
        self.assertEqual(audit["coverage"]["uncovered_source_leaves"], ["extra"])
        self.assertEqual(audit["coverage"]["usable_checks"], ["core-output", "core-tests"])
        self.assertEqual(audit["coverage"]["leaf_checks"], {"core": ["core-output", "core-tests"], "extra": []})


class BaselineTests(Repository):
    def test_the_baseline_runs_the_count_check_and_no_knockout_takes_it_for_a_test_of_its_leaf(self):
        baseline = self.baseline()
        result = {check["name"]: check for check in baseline["checks"]}[NAME]
        self.assertEqual((result["status"], result["case_status"]), ("passed", {
            COUNT + "::test_one_visit_for_each_value": "passed", COUNT + "::test_the_notes_are_read_once": "passed"}))
        self.assertEqual(result["stability"]["exit_stable"], True)  # repeated, like any light check
        validity = baseline["validity"]
        self.assertEqual((sorted(validity["checks"]), sorted(validity["matrix"])),
                         (["core-output", "core-tests"], ["core-output", "core-tests"]))
        self.assertEqual(leaf_tests(self.plan(), validity), {"core": {"core-tests": [], "core-output": []}})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"core": ["core-output", "core-tests"]})
        self.assertEqual((baseline["verification_status"], baseline["issues"]), ("ready", []))

    def test_a_count_check_the_original_fails_is_no_issue_of_the_baseline_and_decides_nothing(self):
        (self.root / COUNT).write_text(COUNT_FILE.replace("len(seen) <= 4", "len(seen) <= 3"))
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "a wrong bound"],
                       cwd=self.root, check=True, capture_output=True)
        baseline = self.baseline()
        self.assertEqual({check["name"]: check["status"] for check in baseline["checks"]}[NAME], "failed")
        self.assertEqual((baseline["verification_status"], baseline["issues"]), ("ready", []))
        report = self.compared(ORIGINAL, baseline)
        self.assertEqual(report["status"], "checks_passed")
        found = performance.count_benchmarks(self.contract(), report["plan"], report)
        self.assertEqual([(item["id"], item["status"], item.get("reason")) for item in found],
                         [("perf-1", "inconclusive", "original_failed"), ("perf-2", "passed", None)])

    def test_with_more_than_one_check_worker_a_count_check_is_what_it_is_with_one(self):
        # With more than one check worker a baseline runs its exit-compared checks in private copies, beside
        # each other, and settles there what passed the same every time: a count check is such a check. It is
        # settled like a behavior test, no knockout takes it for a test of its leaf, and one that the original
        # fails (it then runs in the tree, as every check that did not settle) is still no issue of the baseline.
        job = tempfile.TemporaryDirectory()
        self.addCleanup(job.cleanup)
        config = {"job_dir": job.name, "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        with check_executor.active(config):
            baseline = self.baseline()
        results = {check["name"]: check for check in baseline["checks"]}
        self.assertEqual([(name, results[name]["status"], results[name].get("ran_in"), results[name].get("parallel_safe"))
                          for name in ("core-tests", NAME)],
                         [("core-tests", "passed", "copy", True), (NAME, "passed", "copy", True)])
        self.assertEqual(results[NAME]["case_status"], {
            COUNT + "::test_one_visit_for_each_value": "passed", COUNT + "::test_the_notes_are_read_once": "passed"})
        validity = baseline["validity"]
        self.assertEqual((sorted(validity["checks"]), sorted(validity["matrix"])),
                         (["core-output", "core-tests"], ["core-output", "core-tests"]))
        self.assertEqual(leaf_tests(self.plan(), validity), {"core": {"core-tests": [], "core-output": []}})
        self.assertEqual((baseline["verification_status"], baseline["issues"]), ("ready", []))
        (self.root / COUNT).write_text(COUNT_FILE.replace("len(seen) <= 4", "len(seen) <= 3"))
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "a wrong bound"],
                       cwd=self.root, check=True, capture_output=True)
        with check_executor.active(config):
            baseline = self.baseline()
        failed = {check["name"]: check for check in baseline["checks"]}[NAME]
        self.assertEqual((failed["status"], failed.get("ran_in"), failed.get("parallel_safe")), ("failed", None, None))
        self.assertEqual((baseline["verification_status"], baseline["issues"]), ("ready", []))

    def test_what_a_baseline_says_of_the_other_checks_stays(self):
        issues = [{"code": "flaky_baseline_check", "checks": [NAME, "core-tests"]},
                  {"code": "preexisting_failure", "checks": [NAME]},
                  {"code": "environment_changed"}, {"code": "checks_modified_verification_inputs", "checks": [NAME]}]
        self.assertEqual(scoped._without_counts(issues, {NAME}), [
            {"code": "flaky_baseline_check", "checks": ["core-tests"]}, {"code": "environment_changed"},
            {"code": "checks_modified_verification_inputs", "checks": [NAME]}])


class ComparisonTests(Repository):
    def test_a_candidate_that_fails_only_a_count_check_passes_the_comparison(self):
        report = self.compared(TWICE)
        self.assertEqual((report["status"], report["verification_scope"]), ("checks_passed", "full"))
        self.assertEqual([check["name"] for check in report["checks"]], ["core-tests", "core-output"])
        (row,) = report["count_checks"]
        self.assertEqual((row["name"], row["status"], row["scope"], row["current"]["status"]),
                         (NAME, "regressed", "count", "failed"))
        # Nothing that counts or judges behavior checks knows it.
        self.assertEqual({key: report["tests"][key] for key in ("retained", "contract", "passed", "failed", "not_run")},
                         {"retained": 2, "contract": 1, "passed": 2, "failed": 0, "not_run": 0})
        core = {item["id"]: item for item in report["capability_results"]}["core"]
        self.assertEqual((core["status"], core["checks"]), ("passed", ["core-tests", "core-output"]))
        self.assertEqual(report["evidence_summary"]["regressed"], [])
        self.assertTrue(report["obligation_ledger"]["summary"]["complete"])
        self.assertNotIn(NAME, json.dumps(report["obligation_ledger"]))
        self.assertEqual(report["issues"], [])
        plan = report["plan"]
        found = classify_verification_failures(plan, report, errors=True, assertions=True)
        self.assertEqual((found["failed_checks"], found["unverified_checks"], found["not_criteria"], found["repairable"]),
                         ([], [], [], False))
        self.assertEqual(found["count_checks"], [{"id": "check-3", "capabilities": ["core"], "status": "failed"}])
        self.assertEqual([check["name"] for check, passed in criteria(plan, report, found)], ["core-tests", "core-output"])
        self.assertTrue(stages.checks_accepted(plan, report, True, {"status": "not_configured"}))
        # What the count tests showed is read from the comparison: one bound exceeded, one held.
        found = performance.count_benchmarks(self.contract(), plan, report)
        self.assertEqual([(item["id"], item["kind"], item["status"], item.get("reason")) for item in found],
                         [("perf-1", "count", "slower", "bound_exceeded"), ("perf-2", "count", "passed", None)])

    def test_a_count_test_that_raises_could_not_run_and_exceeded_no_bound(self):
        report = self.compared(NO_NOTES)
        self.assertEqual(report["status"], "checks_passed")
        found = performance.count_benchmarks(self.contract(), report["plan"], report)
        self.assertEqual([(item["id"], item["status"], item.get("error_type"), item.get("reason")) for item in found],
                         [("perf-1", "passed", None, None), ("perf-2", "error", "FileNotFoundError", None)])

    def test_a_candidate_that_breaks_behavior_fails_the_comparison_as_before_and_the_counts_are_kept(self):
        report = self.compared(TWICE.replace("return sum(values)", "return sum(values) + 1"))
        self.assertEqual(report["status"], "regressed")
        found = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
        self.assertEqual(([item["id"] for item in found["failed_checks"]], found["count_checks"][0]["status"]),
                         (["check-1", "check-2"], "failed"))
        self.assertEqual(report["count_checks"][0]["status"], "regressed")
        # What a repair's feedback is made of holds nothing of the count check: not its file, not what it compared.
        self.assertEqual(report["count_checks"][0]["current"]["case_errors"],  # the owner's record of it
                         {COUNT + "::test_one_visit_for_each_value": {"type": "AssertionError", "origin": "verifier"}})
        told = json.dumps(found)
        self.assertFalse([word for word in ("count_visits", "len(seen)", "<= 4", NAME) if word in told])

    def test_a_targeted_comparison_runs_the_count_check_it_names_and_defers_it_otherwise(self):
        baseline = self.baseline()
        report = self.compared(TWICE, baseline, _check_names=["core-tests"])
        self.assertEqual((report["verification_scope"], report["count_checks"][0]["current"]["reason"]),
                         ("targeted", "deferred_repair_check"))
        found = performance.count_benchmarks(self.contract(), report["plan"], report)
        self.assertEqual({(item["status"], item["reason"]) for item in found}, {("inconclusive", "not_compared")})
        self.assertEqual(classify_verification_failures(report["plan"], report)["count_checks"][0]["status"],
                         "not_established")
        report = self.compared(TWICE, baseline, _check_names=[NAME])
        self.assertEqual((report["verification_scope"], report["count_checks"][0]["status"]), ("targeted", "regressed"))
        self.assertEqual({check["current"]["reason"] for check in report["checks"]}, {"deferred_repair_check"})
        # One that names every behavior check and leaves the count check out is targeted too, and no
        # passed comparison: a controller that names all its obligations gets no acceptance from it.
        report = self.compared(ORIGINAL, baseline, _check_names=["core-tests", "core-output"])
        self.assertEqual((report["verification_scope"], report["status"], [check["status"] for check in report["checks"]]),
                         ("targeted", "unverified", ["passed", "passed"]))
        self.assertFalse(report["obligation_ledger"]["summary"]["complete"])
        self.assertFalse(stages.checks_accepted(report["plan"], report, True, {"status": "not_configured"}))

    def test_a_count_check_that_cannot_run_for_the_originals_path_holds_no_capability_back(self):
        # A check whose command names the original's own path does not run on a candidate elsewhere. For a
        # behavior check that is an issue of the comparison; a count check is not compared, and that is all.
        baseline = self.baseline()

        def bound(names):
            return mock.patch.object(scoped.legacy, "_bound_to_original_root",
                                     side_effect=lambda root, original, check: check["name"] in names)
        with bound({NAME}):
            report = self.compared(ORIGINAL, baseline)
        self.assertEqual((report["status"], [issue["code"] for issue in report["issues"]]), ("checks_passed", []))
        self.assertNotEqual(report["count_checks"][0]["current"]["status"], "passed")
        found = performance.count_benchmarks(self.contract(), report["plan"], report)
        self.assertEqual({(item["status"], item["reason"]) for item in found}, {("inconclusive", "not_compared")})
        with bound({NAME, "core-tests"}):
            report = self.compared(ORIGINAL, baseline)
        (issue,) = [issue for issue in report["issues"] if issue["code"] == "checks_not_run"]
        self.assertEqual((issue["paths"], report["status"]), (["core-tests"], "unverified"))

    def test_the_repair_screen_runs_the_count_checks_of_the_capabilities_it_screens(self):
        report = self.compared(ORIGINAL.replace("return sum(values)", "return sum(values) + 1"))
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(repair_policy.repair_check_names(report["plan"], decision), ["core-tests", "core-output", NAME])


def run(statuses, errors=None, **more):
    """One side of a count file's check, as a comparison or a run of the file keeps it."""
    failed = any(status != "passed" for status in statuses.values())
    return {"status": "failed" if failed else "passed", "exit_code": int(failed), "case_status": statuses,
            **({"case_errors": errors} if errors else {}), **more}


CASE = {"id": "perf-1", "function": "test_bound", "measures": "One write for each record.", "criterion": True}
PASSED = run({"t.py::test_bound": "passed"})


class CriterionTests(unittest.TestCase):
    """C-1: a count test that raised could not run; only a failed assertion exceeds a bound."""

    def judged(self, statuses, errors=None, told=None, **more):
        return performance._counted(CASE, {"reason": None, "original": PASSED, "candidate": run(statuses, errors, **more)}, told)

    def test_a_failed_assertion_exceeds_the_bound_and_anything_else_is_an_error_with_its_type(self):
        case = "t.py::test_bound"
        self.assertEqual(self.judged({case: "failed"}, {case: {"type": "AssertionError", "origin": "verifier"}}),
                         {"status": "slower", "reason": "bound_exceeded"})
        self.assertEqual(self.judged({case: "failed"}, {case: {"type": "Failed"}}),  # pytest.fail: the test's own verdict
                         {"status": "slower", "reason": "bound_exceeded"})
        self.assertEqual(self.judged({case: "failed"}), {"status": "slower", "reason": "bound_exceeded"})  # no type kept
        self.assertEqual(self.judged({case: "failed"}, {case: {"type": "FileNotFoundError", "origin": "other"}}),
                         {"status": "error", "error_type": "FileNotFoundError"})
        # An error of the setup: the test never came to count, whatever was raised there.
        self.assertEqual(self.judged({case: "errors"}, {case: {"type": "AssertionError", "phase": "setup"}}),
                         {"status": "error", "error_type": "AssertionError"})
        self.assertEqual(self.judged({case: "errors"}, {case: {"type": "KeyError", "phase": "teardown"}}),
                         {"status": "error", "error_type": "KeyError"})
        self.assertEqual(self.judged({case: "errors"}), {"status": "error"})
        # An assertion that failed once the test was over (a fixture that asserts its count after the
        # test), and a test that failed its assertion before its teardown raised (the report keeps the
        # test's own failure): the bound was exceeded, the test did run.
        self.assertEqual(self.judged({case: "errors"}, {case: {"type": "AssertionError", "phase": "teardown"}}),
                         {"status": "slower", "reason": "bound_exceeded"})
        self.assertEqual(self.judged({case: "errors"}, {case: {"type": "AssertionError"}}),
                         {"status": "slower", "reason": "bound_exceeded"})
        self.assertEqual(self.judged({case: "passed"}), {"status": "passed"})

    def test_one_case_that_raised_makes_the_criterion_an_error_whatever_its_other_cases_failed_with(self):
        statuses = {"t.py::test_bound[1]": "failed", "t.py::test_bound[2]": "failed", "t.py::test_other": "failed"}
        errors = {"t.py::test_bound[1]": {"type": "AssertionError"}, "t.py::test_bound[2]": {"type": "KeyError"},
                  "t.py::test_other": {"type": "OSError"}}
        self.assertEqual(self.judged(statuses, errors), {"status": "error", "error_type": "KeyError"})
        errors["t.py::test_bound[2]"] = {"type": "AssertionError"}
        self.assertEqual(self.judged(statuses, errors), {"status": "slower", "reason": "bound_exceeded"})

    def test_a_report_that_cannot_be_trusted_names_no_error(self):
        case = "t.py::test_bound"
        self.assertEqual(self.judged({case: "errors"}, {case: {"type": "KeyError"}}, tripwire="tripped"),
                         {"status": "slower", "reason": "bound_exceeded"})

    def test_what_is_kept_of_a_case_error_is_what_an_author_may_be_told(self):
        case, raw = "t.py::test_bound", {"type": "FileNotFoundError", "origin": "other", "where": "tool.py:3",
                                         "missing_file": "data/template.rst", "missing_tail": "template.rst",
                                         "operation": "open", "value": "None"}
        report = {"changes": {"files": ["data/template.rst", "core.py"]}}
        told = lambda error: repair_policy.count_error(report, error)  # noqa: E731
        self.assertEqual(self.judged({case: "failed"}, {case: raw}, told),
                         {"status": "error", "error_type": "FileNotFoundError", "missing_file": "data/template.rst"})
        # A path that is no file the candidate lacks or changed is not told, nor a file other tools obey.
        self.assertEqual(repair_policy.count_error({"changes": {"files": ["core.py"]}}, raw), {"type": "FileNotFoundError"})
        self.assertEqual(repair_policy.count_error({}, raw), {"type": "FileNotFoundError"})
        self.assertEqual(repair_policy.count_error({"changes": {"files": [".github/workflows/ci.yml"]}},
                                                   {"type": "FileNotFoundError", "missing_file": ".github/workflows/ci.yml"}),
                         {"type": "FileNotFoundError"})
        # Without the comparison nothing but the type is kept (a contract whose count files the comparison runs itself).
        self.assertEqual(self.judged({case: "failed"}, {case: raw}), {"status": "error", "error_type": "FileNotFoundError"})

    def test_a_count_test_that_could_not_open_a_hidden_file_the_candidate_lacks_is_told_which(self):
        # One project's count test ran its README generator in a copy of the project it made under pytest's
        # temporary directory; three candidates lacked the generator's template, .meta/.readme.rst, and their
        # authors were told that the implementation "does more of the counted work".
        from pathlib import Path
        from nanolize import failure_digest
        case = "t.py::test_bound"
        message = ("FileNotFoundError: [Errno 2] No such file or directory: "
                   "'/tmp/pytest-of-someone/pytest-0/test_bound0/project/.meta/.readme.rst'")
        tail = failure_digest.missing_tail(message, Path("/somewhere/the/candidate/tree"))
        self.assertNotIn("someone", tail)  # what a saved result keeps of the path: digests of its ends, no name of it
        raw = {"type": "FileNotFoundError", "origin": "other", "missing_tail": tail}
        report = {"changes": {"files": ["core.py", ".meta/.readme.rst", ".meta/.tqdm.1.md"],
                              "absent": [".meta/.readme.rst", ".meta/.tqdm.1.md"]}}
        told = lambda error: repair_policy.count_error(report, error)  # noqa: E731
        self.assertEqual(self.judged({case: "failed"}, {case: raw}, told),
                         {"status": "error", "error_type": "FileNotFoundError", "missing_file": ".meta/.readme.rst"})
        # Only the comparison's own record names a file: one the candidate holds, or the original never had, is not told,
        # and no part of the message is.
        for changes in ({"files": [".meta/.readme.rst"]}, {"files": ["core.py"], "absent": ["docs/readme.rst"]}, {}):
            self.assertEqual(repair_policy.count_error({"changes": changes}, raw), {"type": "FileNotFoundError"})
        # The end of the path fits two files the candidate lacks: nothing says which was meant.
        twice = {"changes": {"absent": [".meta/.readme.rst", "project/.meta/.readme.rst"]}}
        self.assertEqual(repair_policy.count_error(twice, raw), {"type": "FileNotFoundError"})


def contract(*files):
    listed, number = [], 0
    for path, name, functions in files:
        cases = []
        for function in functions:
            number += 1
            cases.append({"id": "perf-%d" % number, "function": function, "measures": "What " + function + " counts.",
                          "criterion": True})
        listed.append({"path": path, "sha256": "0" * 64, "kind": "count", "capability": "core",
                       "check": {"name": name, "argv": ["python", path]}, "cases": cases})
    return {"schema_version": 1, "settings": {}, "original_git_head": "a" * 40, "files": listed}


def manifest(*names, marked=True):
    return {"manifest": {"checks": [{"name": "behavior", "capabilities": ["core"], "role": "contract"}, *(
        {"name": name, "capabilities": ["core"], "role": "contract", "test_nodes": ["t.py"],
         **({"count": True} if marked else {})} for name in names)]}, "selection": {"kept": ["core"]}}


def row(name, candidate, original=None):
    """A count check's row in a comparison; without ``original``, every case of the candidate's run passed there."""
    original = original or run(dict.fromkeys(candidate.get("case_status") or {}, "passed"))
    return {"name": name, "status": "passed" if candidate.get("status") == "passed" else "regressed", "scope": "count",
            "baseline": original, "current": candidate}


class RecordTests(unittest.TestCase):
    CONTRACT = contract(("t/count_a.py", "performance-core-1", ["test_bound", "test_growth"]),
                        ("t/count_b.py", "performance-core-2", ["test_writes"]))
    PLAN = manifest("performance-core-1", "performance-core-2")
    REPORT = {"changes": {"files": ["data/template.rst"]}, "count_checks": [
        row("performance-core-1", run({"t/count_a.py::test_bound": "failed", "t/count_a.py::test_growth": "passed"},
                                      {"t/count_a.py::test_bound": {"type": "AssertionError"}},
                                      case_assertions={"t/count_a.py::test_bound": ["assert 8 <= 4"]})),
        row("performance-core-2", run({"t/count_b.py::test_writes": "failed"},
                                      {"t/count_b.py::test_writes": {"type": "FileNotFoundError",
                                                                     "missing_file": "data/template.rst"}}))]}

    def compare(self, behavior, plan=None, found=None):
        """performance.compare with the batch replaced: (the record, the paths it asked the batch for)."""
        asked = []

        def batch(root, original, third, files, *rest):
            asked.extend(item["path"] for item in files)
            return found or {}, {"kind": "local", "node": {}}, None
        with mock.patch.object(performance, "_batch", batch):
            record = performance.compare(ON, plan or self.PLAN, self.CONTRACT, original={"root": "/o", "commit": "a" * 40},
                                         candidate={"root": "/c", "commit": "b" * 40}, deadline=0, behavior=behavior)
        return record, asked

    def test_a_comparison_runs_no_count_file_and_records_what_the_behavior_comparison_showed(self):
        record, asked = self.compare(self.REPORT)
        self.assertEqual(asked, [])
        told = lambda error: repair_policy.count_error(self.REPORT, error)  # noqa: E731
        self.assertEqual(record["benchmarks"], performance.count_benchmarks(self.CONTRACT, self.PLAN, self.REPORT, told))
        self.assertEqual([(item["id"], item["status"], item.get("reason"), item.get("error_type"), item.get("missing_file"))
                          for item in record["benchmarks"]],
                         [("perf-1", "slower", "bound_exceeded", None, None), ("perf-2", "passed", None, None, None),
                          ("perf-3", "error", None, "FileNotFoundError", "data/template.rst")])
        self.assertEqual((record["status"], record["summary"]["criteria"], record["summary"]["slower"],
                          record["summary"]["error"], record["summary"]["passed"]), ("failed", 3, 1, 1, 1))
        # Nothing was measured in a batch, so the record names no place, and a page reads that back.
        self.assertEqual((record["place"], performance.counts_alone(self.CONTRACT, self.PLAN)), (None, True))
        public = evidence.public(ON, self.PLAN, record, None)
        self.assertEqual((public["place"], evidence.public_view(public)), (None, public))
        # An older contract's count files are run by the comparison, and a contract without a file reads nothing.
        self.assertFalse(performance.counts_alone(self.CONTRACT, manifest(marked=False)))
        self.assertFalse(performance.counts_alone({"files": []}, self.PLAN))
        # The record names file, function and sentence, as it always did: it is the owner's.
        self.assertEqual({key: record["benchmarks"][0][key] for key in ("kind", "capability", "file", "function", "measures")},
                         {"kind": "count", "capability": "core", "file": "t/count_a.py", "function": "test_bound",
                          "measures": "What test_bound counts."})

    def test_a_criterion_no_comparison_of_the_code_ran_is_undecided_and_never_passed(self):
        for behavior in (None, {}, {"count_checks": []},
                         {"count_checks": [row("performance-core-1", {"status": "not_run", "reason": "deferred_repair_check"})]}):
            record, asked = self.compare(behavior)
            self.assertEqual(asked, [])
            self.assertEqual({(item["status"], item["reason"]) for item in record["benchmarks"]},
                             {("inconclusive", "not_compared")}, behavior)
            self.assertEqual(record["status"], "inconclusive")

    def test_a_check_the_original_did_not_pass_the_same_way_twice_decides_nothing(self):
        unstable = {**PASSED, "case_status": {"t/count_b.py::test_writes": "passed"}, "stability": {"exit_stable": False}}
        report = {"count_checks": [row("performance-core-2", run({"t/count_b.py::test_writes": "failed"}), unstable)]}
        found = performance.count_benchmarks(self.CONTRACT, self.PLAN, report)
        self.assertEqual((found[2]["status"], found[2]["reason"]), ("inconclusive", "original_failed"))

    def test_a_run_whose_cases_cannot_be_read_or_trusted_shows_no_test_passing(self):
        passed = run({"t/count_b.py::test_writes": "passed"})
        # The candidate's run could not carry the verifier's own cases where the original's did: its
        # report may have turned a failure into a pass.
        report = {"count_checks": [row("performance-core-2", {**passed, "tripwire": "unavailable"})]}
        found = performance.count_benchmarks(self.CONTRACT, self.PLAN, report)
        self.assertEqual((found[2]["status"], found[2]["reason"]), ("inconclusive", "check_report_not_trusted"))
        both = {"count_checks": [row("performance-core-2", {**passed, "tripwire": "unavailable"},
                                     {**passed, "tripwire": "unavailable"})]}
        self.assertEqual(performance.count_benchmarks(self.CONTRACT, self.PLAN, both)[2]["status"], "passed")
        # A run that failed has failed, whatever its report could carry: the rule is a comparison's own.
        broken = {"count_checks": [row("performance-core-2", run({"t/count_b.py::test_writes": "failed"}, tripwire="unavailable"),
                                       passed)]}
        found = performance.count_benchmarks(self.CONTRACT, self.PLAN, broken)
        self.assertEqual((found[2]["status"], found[2]["reason"]), ("slower", "bound_exceeded"))
        # The original passed and its cases were not kept (a record too large to hold them).
        kept = {"count_checks": [row("performance-core-2", passed, {"status": "passed", "exit_code": 0})]}
        found = performance.count_benchmarks(self.CONTRACT, self.PLAN, kept)
        self.assertEqual((found[2]["status"], found[2]["reason"]), ("inconclusive", "case_report_missing"))

    def test_a_contract_whose_count_files_are_in_no_manifest_is_measured_as_before(self):
        # A job frozen before count files were checks of a manifest: the comparison runs them itself.
        ran = {"reason": None, "original": run({"t/count_a.py::test_bound": "passed", "t/count_a.py::test_growth": "passed"}),
               "candidate": run({"t/count_a.py::test_bound": "failed", "t/count_a.py::test_growth": "passed"})}
        record, asked = self.compare(self.REPORT, manifest("performance-core-1", "performance-core-2", marked=False),
                                     {"t/count_a.py": ran})
        self.assertEqual(asked, ["t/count_a.py", "t/count_b.py"])
        self.assertEqual([(item["id"], item["status"], item.get("reason")) for item in record["benchmarks"]],
                         [("perf-1", "slower", "bound_exceeded"), ("perf-2", "passed", None),
                          ("perf-3", "inconclusive", "not_measured")])
        self.assertEqual(performance.counted(self.CONTRACT, manifest(marked=False), self.REPORT), {})
        self.assertEqual(performance.count_benchmarks(None, self.PLAN, self.REPORT), [])


class FeedbackTests(unittest.TestCase):
    PLAN, CONTRACT, REPORT = RecordTests.PLAN, RecordTests.CONTRACT, RecordTests.REPORT

    def test_a_behavior_repair_is_told_the_sentence_and_the_result_of_each_failed_count_criterion(self):
        told = evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, self.REPORT)
        self.assertEqual(told["findings"], [
            {"benchmark": "perf-1", "kind": "count", "capabilities": ["core"], "measures": "What test_bound counts.",
             "result": "bound_exceeded"},
            {"benchmark": "perf-3", "kind": "count", "capabilities": ["core"], "measures": "What test_writes counts.",
             "result": "error", "error_type": "FileNotFoundError", "missing_file": "data/template.rst"}])
        self.assertEqual((told["status"], told["omitted_findings"], sorted(told)),
                         ("not_measured", 0, ["counted", "findings", "omitted_findings", "scope", "status"]))
        text = json.dumps(told)
        # Never the number a count asserts, its file or its function.
        self.assertFalse([word for word in ("assert 8", "<= 4", "count_a.py", "test_bound\"", "t/count") if word in text])
        # How to read them is said for this call: a count test also fails where the behavior it exercises
        # is broken, nothing was timed, and no performance repair is spent (so no word of repairs_left
        # or of how much slower anything ran, which a performance repair's guidance has).
        for said in ("missing_file", "fails no behavior check", "the behavior the test exercises is itself broken",
                     "no performance repair is spent"):
            self.assertIn(said, told["counted"])
        self.assertFalse([word for word in ("repairs_left", "slower_percent") if word in text])

    def test_a_request_for_some_capabilities_is_told_their_findings_alone(self):
        # Two leaves under one parent, a count file each: a split of the repair gives each scope a request.
        contracted = contract(("t/count_a.py", "performance-reader-1", ["test_bound"]),
                              ("t/count_b.py", "performance-writer-1", ["test_writes"]))
        contracted["files"][0]["capability"], contracted["files"][1]["capability"] = "reader", "writer"
        plan = {"selection": {"kept": ["io", "reader", "writer"]},
                "capabilities": [{"id": "io", "parent": None}, {"id": "reader", "parent": "io"}, {"id": "writer", "parent": "io"}],
                "manifest": {"checks": [{"name": name, "capabilities": [leaf], "role": "contract", "test_nodes": ["t.py"],
                                         "count": True} for name, leaf in (("performance-reader-1", "reader"),
                                                                            ("performance-writer-1", "writer"))]}}
        report = {"count_checks": [row("performance-reader-1", run({"t/count_a.py::test_bound": "failed"})),
                                   row("performance-writer-1", run({"t/count_b.py::test_writes": "failed"}))]}

        def told(capabilities):
            found = evidence.counted_feedback(ON, plan, contracted, report, capabilities)
            return found and [(item["benchmark"], item["capabilities"]) for item in found["findings"]]
        self.assertEqual(told(None), [("perf-1", ["reader"]), ("perf-2", ["writer"])])
        self.assertEqual(told([]), told(None))  # a request that names none is for the whole selection
        self.assertEqual(told(["reader"]), [("perf-1", ["reader"])])
        self.assertEqual(told(["writer"]), [("perf-2", ["writer"])])
        # A scope that holds the capability above them writes neither leaf: their findings are told to the
        # scopes that do, once, and a request is told those of exactly the capabilities it names.
        self.assertIsNone(told(["io"]))
        self.assertEqual(told(["io", "reader"]), [("perf-1", ["reader"])])
        self.assertIsNone(told(["other"]))  # nothing of its own failed: it is told nothing

    def test_a_comparison_that_left_count_checks_out_says_how_many_criteria_it_did_not_run(self):
        # A screen after a repair ran the count check of the capability it screens and left the other
        # out: the finding it has is told, and that one criterion was not compared.
        screen = {"count_checks": [self.REPORT["count_checks"][0],
                                   row("performance-core-2", {"status": "not_run", "reason": "deferred_repair_check"})]}
        told = evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, screen)
        self.assertEqual(([item["benchmark"] for item in told["findings"]], told["not_compared"]), (["perf-1"], 1))
        self.assertIn("not_compared", told["counted"])
        self.assertNotIn("not_compared", evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, self.REPORT))
        # Nothing of what it ran failed: the repair is still told that a criterion was not run, so that
        # a finding an earlier comparison showed is not read as gone.
        held = {"count_checks": [row("performance-core-1", run({"t/count_a.py::test_bound": "passed",
                                                                 "t/count_a.py::test_growth": "passed"}))]}
        told = evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, held)
        self.assertEqual((told["status"], told["findings"], told["omitted_findings"], told["not_compared"]),
                         ("not_measured", [], 0, 1))
        self.assertIn("it may then be empty", told["counted"])

    def test_nothing_is_told_where_no_count_criterion_failed_or_the_job_does_not_judge_performance(self):
        held = {"count_checks": [row("performance-core-1", run({"t/count_a.py::test_bound": "passed",
                                                                 "t/count_a.py::test_growth": "passed"})),
                                 row("performance-core-2", run({"t/count_b.py::test_writes": "passed"}))]}
        self.assertIsNone(evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, held))
        # A criterion the original itself did not pass is undecided for every candidate: no finding, and nothing said.
        failed_before = {"count_checks": [held["count_checks"][0], row(
            "performance-core-2", run({"t/count_b.py::test_writes": "passed"}), run({"t/count_b.py::test_writes": "failed"}))]}
        self.assertIsNone(evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, failed_before))
        self.assertIsNone(evidence.counted_feedback(ON, self.PLAN, None, self.REPORT))
        self.assertIsNone(evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, None))
        self.assertIsNone(evidence.counted_feedback({}, self.PLAN, self.CONTRACT, self.REPORT))

    def test_a_performance_repair_reads_the_missing_file_and_a_controller_never_does(self):
        with mock.patch.object(performance, "_batch", lambda *args: ({}, {"kind": "local", "node": {}}, None)):
            record = performance.compare(ON, self.PLAN, self.CONTRACT, original={"root": "/o", "commit": "a" * 40},
                                         candidate={"root": "/c", "commit": "b" * 40}, deadline=0, behavior=self.REPORT)
        told = evidence.author_feedback(self.PLAN, record, 1)
        self.assertEqual([item.get("missing_file") for item in told["findings"]], [None, "data/template.rst"])
        self.assertNotIn("counted", told)
        result = evidence.result(record, "performance-1")
        self.assertEqual(result["failed"], [{"id": "perf-1", "capability": "core", "kind": "count", "result": "bound_exceeded"},
                                            {"id": "perf-3", "capability": "core", "kind": "count", "result": "error",
                                             "error_type": "FileNotFoundError"}])
        self.assertNotIn("template", json.dumps(result) + json.dumps(evidence.public(ON, self.PLAN, record, None)))
        # A path that is none (absolute, leaving the project, several lines) is not told.
        for path in ("/etc/passwd", "../outside", "a\nb", "a/./b", ""):
            item = {**record["benchmarks"][2], "missing_file": path}
            self.assertEqual(evidence._missing_file(item), {}, path)

    def test_the_files_an_author_is_lent_start_with_the_capabilities_of_count_findings_too(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory) / ".nanolize-rewrite"
            control.mkdir()
            feedback = {"failed_obligations": [{"id": "check-1", "capabilities": ["reader"]}],
                        "performance": evidence.counted_feedback(ON, self.PLAN, self.CONTRACT, self.REPORT)}
            (control / "feedback.json").write_text(json.dumps(feedback))
            asked = source_reference.asked(directory)
            self.assertEqual((asked["first"], asked["performance"]), (["core", "reader"], False))
            # A performance repair's findings make the call one for performance, as before.
            feedback["performance"] = {key: value for key, value in feedback["performance"].items() if key != "counted"}
            (control / "feedback.json").write_text(json.dumps(feedback))
            self.assertTrue(source_reference.asked(directory)["performance"])


class ReaderTests(unittest.TestCase):
    """What reads the manifest's checks one by one leaves a count check out, and moves no other id."""

    PLAN = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
        {"name": "first", "capabilities": ["core"], "role": "contract"},
        {"name": "performance-core-1", "capabilities": ["core"], "role": "contract", "test_nodes": ["t.py"], "count": True},
        {"name": "last", "capabilities": ["core"], "role": "contract"}]}}

    def test_the_classification_lists_it_apart_and_keeps_every_other_alias(self):
        passed = {"status": "passed", "exit_code": 0}
        report = {"checks": [{"name": name, "scope": "retained", "status": "passed", "baseline": passed, "current": passed}
                             for name in ("first", "last")], "issues": []}
        found = classify_verification_failures(self.PLAN, report)
        self.assertEqual((found["failed_checks"], found["unverified_checks"]), ([], []))
        self.assertEqual(found["count_checks"], [{"id": "check-2", "capabilities": ["core"], "status": "not_established"}])
        failed = {"status": "failed", "exit_code": 1}
        report["checks"][1].update(status="regressed", current=failed)
        report["count_checks"] = [{"name": "performance-core-1", "status": "passed", "baseline": passed, "current": passed}]
        found = classify_verification_failures(self.PLAN, report)
        self.assertEqual(([item["id"] for item in found["failed_checks"]], found["count_checks"][0]["status"]),
                         (["check-3"], "passed"))
        # A job whose manifest has no such check has no such key: its records are what they were.
        plain = {**self.PLAN, "manifest": {"checks": [self.PLAN["manifest"]["checks"][0], self.PLAN["manifest"]["checks"][2]]}}
        self.assertNotIn("count_checks", classify_verification_failures(plain, {"checks": report["checks"], "issues": []}))

    def test_a_slow_count_check_stays_out_of_a_repairs_screen_like_any_slow_check(self):
        passed, failed = {"status": "passed", "exit_code": 0}, {"status": "failed", "exit_code": 1}
        plan = {**self.PLAN, "manifest": {**self.PLAN["manifest"], "capabilities": [{"id": "core"}]}}
        report = {"checks": [{"name": "first", "scope": "retained", "status": "regressed", "baseline": passed, "current": failed},
                             {"name": "last", "scope": "retained", "status": "passed", "baseline": passed, "current": passed}],
                  "count_checks": [{"name": "performance-core-1", "status": "passed", "current": passed,
                                    "baseline": {**passed, "duration_seconds": 75.0}}], "issues": []}
        found = classify_verification_failures(plan, report)
        self.assertEqual(found["slow_checks"], ["check-2"])
        self.assertEqual(repair_policy.repair_check_names(plan, found), ["first", "last"])
        report["count_checks"][0]["baseline"]["duration_seconds"] = 5.0
        found = classify_verification_failures(plan, report)
        self.assertEqual(repair_policy.repair_check_names(plan, found), ["first", "performance-core-1", "last"])

    def test_an_author_is_told_no_obligation_and_no_missing_import_of_a_count_check(self):
        found = [{"module": "core", "names": ["gone"], "checks": ["performance-core-1"]},
                 {"module": "core", "names": ["other"], "checks": ["performance-core-1", "last"]}]
        self.assertEqual(static_imports.for_author(self.PLAN, found),
                         [{"module": "core", "names": ["other"], "obligations": ["check-3"], "capabilities": ["core"]}])

    def test_a_public_plan_lists_the_behavior_checks_alone(self):
        self.assertEqual([check["name"] for check in public_view._public_checks(self.PLAN["manifest"]["checks"], {"core"})],
                         ["first", "last"])

    def test_a_controllers_comparison_counts_the_count_checks_apart(self):
        from nanolize.job_tools import verify
        # What failed on the compared code is named; what the comparison left out, what decided nothing
        # and what the original itself did not pass are counted apart.
        # The capabilities of the failed ones are named too: a repair is told a count finding when its
        # request names the finding's capability, so this is what a controller names to have one repaired.
        self.assertEqual(verify.count_checks({"count_checks": [
            {"id": "check-2", "capabilities": ["reader"], "status": "failed"},
            {"id": "check-5", "capabilities": ["core"], "status": "passed"},
            {"id": "check-6", "capabilities": ["writer"], "status": "not_established"},
            {"id": "check-7", "capabilities": ["core"], "status": "failed"},
            {"id": "check-8", "capabilities": ["reader"], "status": "failed"}]}),
            {"count_checks": {"total": 5, "failed": ["check-2", "check-7", "check-8"], "failed_total": 3,
                              "failed_capabilities": ["core", "reader"], "not_established": 1}})
        self.assertEqual(verify.count_checks({"count_checks": [{"id": "check-2", "capabilities": ["core"], "status": "passed"}]}),
                         {"count_checks": {"total": 1, "failed": [], "failed_total": 0, "failed_capabilities": [],
                                           "not_established": 0}})
        self.assertEqual(verify.count_checks({"failed_checks": []}), {})
        plan = {**copy.deepcopy(self.PLAN), "checks": {"retained": [{"name": "first"}, {"name": "last"}],
                                                       "count": [{"name": "performance-core-1"}]}}
        self.assertEqual(verify._retained(plan, ["check-2", "check-1"]), ["first", "performance-core-1"])


if __name__ == "__main__":
    unittest.main()
