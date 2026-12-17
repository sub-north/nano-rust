# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An output check whose output on the original differs with the tree it runs in, after its comparison.

The baseline says so (the issue tree_dependent_output, and the mark on the check's result), and a
comparison leaves an output of such a check that is not the original's unverified with that reason
(verification.compare_result). What follows here is everything that reads that reason: it gets what
a check of unstable output gets. No author is asked to repair it, it is listed as no criterion
under its own code, it counts by its exit status and its cases, and a delivery names it as a gap of
the original baseline. Before, it was a failed check with an output mismatch on every candidate,
whatever the candidate did."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_capability_verification as capability_fixture
from nanolize import capability_verification as scoped
from nanolize import controller_memory, execution, run_dashboard
from nanolize.job_tools import acceptance, deliver
from nanolize.repair_policy import (
    BY_EXIT_STATUS, NOT_CRITERIA, ORIGINAL_ISSUES, TREE_DEPENDENT, classify_verification_failures, criteria, not_criterion,
)
from nanolize.rewrite_stages import checks_accepted

MARK = {"streams": ["stdout"]}  # what a baseline writes on the result of such a check (verification._mark_tree_dependent)
INSTALLED = {"status": "not_configured"}


def passed(output="a", errors="e", **more):
    return {"status": "passed", "exit_code": 0, "stdout_sha256": output * 64, "stderr_sha256": errors * 64, **more}


class ClassificationTests(unittest.TestCase):
    """repair_policy: the reason is a code of NOT_CRITERIA, and the classification sets such a check aside."""

    def setUp(self):
        self.plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "printed", "capabilities": ["core"], "compare": "output"},
            {"name": "value", "capabilities": ["core"], "compare": "exit"}]}}

    def printed(self, current=None, baseline=None, status="unverified", reason=TREE_DEPENDENT):
        """The comparison of the output check: by default as compare_result leaves one whose output on the
        candidate is not the original's (unverified, tree_dependent_output), its baseline marked."""
        return {"name": "printed", "scope": "retained", "status": status, **({"reason": reason} if reason else {}),
                "baseline": passed(tree_dependent=MARK) if baseline is None else baseline,
                "current": passed("b") if current is None else current}

    def report(self, *checks, **more):
        value = {"name": "value", "scope": "retained", "status": "passed", "baseline": passed(), "current": passed()}
        return {"checks": [*checks, value], "status": "checks_passed", **more}

    def decided(self, report):
        found = classify_verification_failures(self.plan, report)
        return ([(item["id"], item["failure_kind"]) for item in found["failed_checks"]],
                [(item["id"], item["reason"]) for item in found["unverified_checks"]],
                [(item["id"], item["reason"]) for item in found["not_criteria"]])

    def test_the_comparisons_reason_is_a_code_of_the_checks_that_are_no_criterion(self):
        self.assertEqual(TREE_DEPENDENT, "tree_dependent_output")
        self.assertIn(TREE_DEPENDENT, NOT_CRITERIA)
        self.assertIn(TREE_DEPENDENT, BY_EXIT_STATUS)
        self.assertEqual(ORIGINAL_ISSUES[TREE_DEPENDENT], TREE_DEPENDENT)
        self.assertEqual(not_criterion({"status": "unverified", "reason": TREE_DEPENDENT, "baseline": passed()}), TREE_DEPENDENT)
        # Only what the comparison left unverified for that reason: a check that regressed, or passed, is a criterion.
        for status in ("regressed", "passed", "preexisting_failure"):
            self.assertIsNone(not_criterion({"status": status, "reason": TREE_DEPENDENT, "baseline": passed()}), status)

    def test_an_output_that_is_not_the_originals_is_set_aside_and_the_check_counts_by_its_exit_status(self):
        # The fact reaches the classification by the baseline's mark, by the baseline's issue or by the
        # comparison's own list: a record that dropped one keeps it in another (a portable bundle keeps the issue).
        unmarked = self.printed(baseline=passed())
        records = {"the mark on the baseline's result": self.report(self.printed()),
                   "the baseline's issue": self.report(unmarked, issues=[{"code": TREE_DEPENDENT, "checks": ["printed"]}]),
                   "the comparison's list": self.report(unmarked, not_criteria=[{"name": "printed", "reason": TREE_DEPENDENT}])}
        for case, report in records.items():
            with self.subTest(said_by=case):
                # Before: a failed check (output_mismatch), an author's to repair on every candidate.
                self.assertEqual(self.decided(report), ([], [], [("check-1", TREE_DEPENDENT)]))
                self.assertFalse(classify_verification_failures(self.plan, report)["repairable"])
                self.assertEqual([(check["name"], ok) for check, ok in criteria(self.plan, report)],
                                 [("printed", True), ("value", True)])
                self.assertTrue(checks_accepted(self.plan, report, True, INSTALLED))
                self.assertEqual(execution._unresolved_failures(self.plan, report), [])
        # A baseline that says none of this (one captured before the mark existed) compares as it did.
        old = self.report(self.printed(baseline=passed(), status="regressed", reason=None), status="regressed")
        self.assertEqual(self.decided(old), ([("check-1", "output_mismatch")], [], []))
        self.assertFalse(checks_accepted(self.plan, old, True, INSTALLED))

    def test_an_output_that_is_the_originals_byte_for_byte_is_a_criterion_that_passed(self):
        report = self.report(self.printed(current=passed(), status="passed", reason=None))
        self.assertEqual(self.decided(report), ([], [], []))  # nothing is set aside: it is no gap of the delivery either
        self.assertEqual([(check["name"], ok) for check, ok in criteria(self.plan, report)], [("printed", True), ("value", True)])
        self.assertTrue(checks_accepted(self.plan, report, True, INSTALLED))

    def test_an_exit_status_or_a_case_that_regressed_is_still_a_failure_to_repair(self):
        failed = self.report(self.printed(current={"status": "failed", "exit_code": 1}, status="regressed", reason=None),
                             status="regressed")
        self.assertEqual(self.decided(failed), ([("check-1", "check_failed")], [], []))
        lost = self.report(self.printed(status="regressed", reason="baseline_cases_failed"), status="regressed")
        self.assertEqual(self.decided(lost), ([("check-1", "baseline_cases_failed")], [], []))
        for report in (failed, lost):
            self.assertTrue(classify_verification_failures(self.plan, report)["repairable"])
            self.assertEqual([(check["name"], ok) for check, ok in criteria(self.plan, report)],
                             [("printed", False), ("value", True)])
            self.assertFalse(checks_accepted(self.plan, report, True, INSTALLED))

    def test_a_stream_the_original_printed_the_same_in_both_trees_is_still_an_oracle(self):
        # The mark names the streams that differed in the copy: here a warning on standard error that names
        # the tree. A candidate whose standard output changed is not excused by it, as its comparison said.
        warns = passed(tree_dependent={"streams": ["stderr"]})
        self.assertEqual(self.decided(self.report(self.printed(baseline=warns, current=passed(errors="f")))),
                         ([], [], [("check-1", TREE_DEPENDENT)]))
        for current in (passed("b"), passed("b", "f")):
            changed = self.report(self.printed(baseline=warns, current=current, status="regressed", reason=None),
                                  status="regressed")
            self.assertEqual(self.decided(changed), ([("check-1", "output_mismatch")], [], []))
            self.assertFalse(checks_accepted(self.plan, changed, True, INSTALLED))

    def test_a_run_whose_digests_were_not_kept_is_set_aside_too_and_no_gap(self):
        # Nothing shows that output to be the original's, and it is no oracle whatever it is. Of any other
        # output check such a record is a gap (comparison_evidence_incomplete), as it was.
        current = {"status": "passed", "exit_code": 0}
        self.assertEqual(self.decided(self.report(self.printed(current=current))), ([], [], [("check-1", TREE_DEPENDENT)]))
        plain = self.printed(current=current, baseline=passed(), status="passed", reason=None)
        self.assertEqual(self.decided(self.report(plain)), ([], [("check-1", "comparison_evidence_incomplete")], []))

    def test_an_output_that_is_unstable_too_is_listed_as_unstable_and_a_scenario_is_never_set_aside_for_its_tree(self):
        unstable = self.printed(baseline=passed(tree_dependent=MARK, stability={"exit_stable": True, "output_stable": False}),
                                reason="unstable_baseline_output")
        self.assertEqual(self.decided(self.report(unstable)), ([], [], [("check-1", "unstable_output_on_original")]))
        # A baseline marks no scenario (its runner replaces the tree's path in what it records): a record
        # that names one all the same sets nothing aside, as its comparison sets nothing aside.
        self.plan["manifest"]["checks"][0]["scenario"] = True
        named = self.report(self.printed(baseline=passed(), status="regressed", reason=None), status="regressed",
                            issues=[{"code": TREE_DEPENDENT, "checks": ["printed"]}])
        self.assertEqual(self.decided(named), ([("check-1", "output_mismatch")], [], []))

    def test_the_check_is_observed_as_passed_and_shown_as_not_verified_and_a_delivery_lists_it(self):
        report = self.report(self.printed())
        # The controller's memory: observed by its exit status, like a check of unstable output. Before: left out
        # with the checks that are no criterion at all (and, as a failed check, an issue to repair).
        observed = [(declaration["name"], status) for declaration, status, _ in
                    controller_memory._observations(self.plan, {}, "verification", report)]
        self.assertEqual(observed, [("printed", "passed"), ("value", "passed")])
        # The run page: its output was not verified, and it did not fail.
        self.assertEqual([state for _, state in run_dashboard._check_states(self.plan, report)], ["untested", "passed"])
        # The delivery's result names it by alias under its own code.
        result = {}
        deliver._not_criteria(self.plan, report, result)
        self.assertEqual(result, {"not_criteria": {"checks": 1, "by_reason": {TREE_DEPENDENT: ["check-1"]}}})


class ComparisonTests(capability_fixture.ScopedFixture):
    """From a real baseline to the comparison's record and what a job decides on it."""

    def setUp(self):
        super().setUp()
        # It prints the tree it runs in, and what the capability computes beyond what its test asserts.
        self.manifest["checks"].append({
            "name": "where", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import os, core; print(os.getcwd(), core.run(5))"]})
        # A repository, so that a candidate can live in a second worktree of it, as a job's does.
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def where(self, report):
        return next(check for check in report["checks"] if check["name"] == "where")

    def test_a_candidate_elsewhere_that_prints_another_path_is_not_sent_to_repair_and_is_accepted_on_exit_status_and_cases(self):
        # Captured as a job's freeze captures it, for candidates in another tree; the candidate is a second
        # worktree. (A capture by hand asks nothing, and in the baseline's own tree no mark counts:
        # test_tree_dependent_output.)
        beside = Path(tempfile.mkdtemp())  # for the baseline's record and the candidate's worktree
        self.addCleanup(shutil.rmtree, beside, True)
        baseline = self.baseline(_elsewhere=str(beside / "candidate"), output=beside / "baseline.json")
        self.assertEqual([issue["checks"] for issue in baseline["issues"] if issue["code"] == TREE_DEPENDENT], [["where"]])
        other = beside / "candidate"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(other)], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "rm", "-q", "extra.py"], cwd=other, check=True, capture_output=True)  # the retired capability

        def verify():
            return scoped.verify_capability_scope(other, baseline["baseline_path"], allow_execution=True)

        # The same program at another path: what would have been a regression by the output alone.
        report = verify()
        moved = self.where(report)
        self.assertEqual((moved["status"], moved["reason"], moved["criterion"]), ("unverified", TREE_DEPENDENT, "exit_status"))
        self.assertEqual(report["not_criteria"], [{"name": "where", "reason": TREE_DEPENDENT}])
        self.assertEqual(report["status"], "checks_passed")
        self.assertIn(TREE_DEPENDENT, self.codes(report))  # still said of the original
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual((decision["repairable"], decision["failed_checks"], decision["unverified_checks"],
                          [item["reason"] for item in decision["not_criteria"]]), (False, [], [], [TREE_DEPENDENT]))
        self.assertTrue(all(ok for _, ok in criteria(report["plan"], report)))
        self.assertTrue(checks_accepted(report["plan"], report, True, INSTALLED))
        # Another value beside the path, with the same exit status: the candidate's, a regression to repair.
        (other / "core.py").write_text("def run(value):\n    return value * 2 if value < 4 else 0\n")
        report = verify()
        self.assertEqual((self.where(report)["status"], self.where(report).get("reason"), report["status"], report["not_criteria"]),
                         ("regressed", None, "regressed", []))
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(([item["failure_kind"] for item in decision["failed_checks"]], decision["not_criteria"]),
                         (["output_mismatch"], []))
        self.assertFalse(checks_accepted(report["plan"], report, True, INSTALLED))
        # Its exit status is compared as any check's: a candidate on which it fails has regressed.
        (other / "core.py").write_text("def run(value):\n    return value * 2 if value < 4 else 1 // 0\n")
        report = verify()
        self.assertEqual((self.where(report)["status"], report["status"], report["not_criteria"]), ("regressed", "regressed", []))
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(([item["failure_kind"] for item in decision["failed_checks"]], decision["not_criteria"]),
                         (["check_failed"], []))
        self.assertFalse(checks_accepted(report["plan"], report, True, INSTALLED))


class DeliveryGapTests(unittest.TestCase):
    """job_tools.acceptance: the delivery names the check as a gap of the original baseline, under its code."""
    PLAN = {"manifest": {"checks": [{"name": name, "capabilities": ["core"]} for name in ("placed", "unstable", "fine")]},
            "selection": {"kept": ["core"]}}
    BASELINE = {"verification_status": "unverified",
                "checks": [{"name": "placed", **passed(tree_dependent=MARK)}, {"name": "unstable", **passed()},
                           {"name": "fine", **passed()}],
                "issues": [{"code": "unstable_baseline_output", "checks": ["unstable"]},
                           {"code": TREE_DEPENDENT, "checks": ["placed"]}]}

    def test_the_gap_names_the_check_under_its_own_code_and_no_tool_closes_it_after_the_seal(self):
        named, others = acceptance._baseline_reasons(self.PLAN, self.BASELINE)
        self.assertEqual((named, others), ({TREE_DEPENDENT: ["check-1"], "unstable_output_on_original": ["check-2"]}, []))
        detail = acceptance._coverage_detail(self.PLAN, {"outcome": "ready"}, self.BASELINE, [], None)
        self.assertEqual((detail["baseline"], detail["baseline_checks"]), ("unverified", named))
        # Captured again, the original prints the same in its tree and in a copy: nothing closes the gap.
        self.assertIn(TREE_DEPENDENT, acceptance.CAPPED)
        alone = {"coverage": "ready", "baseline": "unverified", "baseline_checks": {TREE_DEPENDENT: ["check-1"]}}
        self.assertFalse(acceptance.closable({}, "original_coverage_incomplete", alone))
        self.assertFalse(acceptance.closable({}, "original_coverage_incomplete", detail))
        self.assertTrue(acceptance.closable({}, "original_coverage_incomplete", alone, sealed=False))


class StableOutputTests(unittest.TestCase):
    """execution._require_behavior_baseline: an output that differs with the tree is no output oracle either."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)

    def require(self, baseline, outputs=("printed",), status="ready", **options):
        """Ask for a usable baseline of a job whose readiness names ``outputs`` as its output contracts and
        one more check, compared by its exit status; the refusal, or None."""
        (self.job / "execution-readiness.json").write_text(json.dumps({"status": status, "coverage": {
            "usable_checks": [*outputs, "exits"], "output_contract_checks": list(outputs)}}))
        try:
            execution._require_behavior_baseline({"job_dir": str(self.job)}, baseline, **options)
        except execution.BaselineUnusable as error:
            return error
        return None

    @staticmethod
    def baseline(*results, issues=()):
        return {"checks": [*results, {"name": "exits", **passed()}], "issues": list(issues)}

    def test_a_job_whose_only_output_check_differs_with_the_tree_stops_before_authoring(self):
        marked = self.baseline({"name": "printed", **passed(tree_dependent=MARK)})
        named = self.baseline({"name": "printed", **passed()}, issues=[{"code": TREE_DEPENDENT, "checks": ["printed"]}])
        for case, baseline in (("the mark", marked), ("the issue", named)):
            with self.subTest(said_by=case):
                error = self.require(baseline, stable_output=True)
                self.assertEqual(str(error), "No stable output comparison remains: the original output checks differed "
                                             "between repeated baseline runs or with the tree they ran in (printed)")
                # Only the freeze asks for a stable output: a resumed job is not stopped for it.
                self.assertIsNone(self.require(baseline))
        self.assertIn("(check-1)", str(self.require(marked, stable_output=True, named={"printed": "check-1", "exits": "check-2"})))
        # With another output check whose output is an oracle, the job goes on: this one is listed as no criterion.
        both = self.baseline({"name": "printed", **passed(tree_dependent=MARK)}, {"name": "steady", **passed()})
        self.assertIsNone(self.require(both, outputs=("printed", "steady"), stable_output=True))
        # Of outputs that differed from run to run alone the sentence is what it was.
        unstable = self.baseline({"name": "printed", **passed(stability={"exit_stable": True, "output_stable": False})})
        self.assertEqual(str(self.require(unstable, stable_output=True)), "No stable output comparison remains: the original "
                         "output checks differed between repeated baseline runs (printed)")

    def test_each_refusal_says_which_rule_refused_and_how_many_checks_it_is_about(self):
        self.assertEqual((execution.BaselineUnusable.kind, execution.BaselineUnusable.concerns), (None, None))
        steady = self.baseline({"name": "printed", **passed()})
        self.assertIsNone(self.require(steady, stable_output=True))
        refusals = {
            "no_behavior_contract": (self.require(steady, status="blocked"), None,
                                     "Strict execution has no frozen usable behavior contract"),
            # Neither check gave a verdict on the original.
            "retained_checks_not_passed": (self.require({"checks": [{"name": "printed", "status": "timed_out", "exit_code": None},
                                                                    {"name": "exits", "status": "timed_out", "exit_code": None}],
                                                         "issues": []}), 2,
                                           "Behavior baseline did not pass its retained checks: exits, printed"),
            "no_stable_output_comparison": (
                self.require(self.baseline({"name": "printed", **passed(tree_dependent=MARK)},
                                           {"name": "steady", **passed(stability={"exit_stable": True, "output_stable": False})}),
                             outputs=("printed", "steady"), stable_output=True), 2,
                "No stable output comparison remains: the original output checks differed between repeated baseline runs "
                "or with the tree they ran in (printed, steady)"),
        }
        for kind, (error, concerns, message) in refusals.items():
            with self.subTest(kind=kind):
                self.assertIsInstance(error, execution.BaselineUnusable)
                self.assertEqual((error.kind, error.concerns, str(error)), (kind, concerns, message))


if __name__ == "__main__":
    unittest.main()
