# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance as observations: the coverage audit, the code measurement, the gap report and the delivery
status it decides, on real evidence (ledgers of scripted jobs, real check runs, recorded artifacts)."""
import copy
import json
import sys
import unittest
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
import test_job_tools as tools
from nanolize import execution, job_tools, original_checks
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import _append, acceptance, ledger, read_journal
from check_scenes import beside_the_tree

COMPARISON = "current_full_behavior_comparison_missing_or_failed"
RETAINED = "original_retained_checks_not_passed"
TOOLS = {"checks": "run_checks", "verification": "compare_behavior", "installation": "check_installation"}


def newest(job_dir, history, binding, kind):
    """The newest ``kind`` artifact observed under ``binding``: the bound evidence acceptance is given."""
    found = [item for item in ledger.index(history) if item["kind"] == kind and item["binding"] == binding]
    return ledger.get(job_dir, history, found[-1]["id"]) if found else None


def record(job_dir, kind, value, binding):
    """Journal ``value`` as an evidence tool does: an artifact named by an operation with its binding."""
    _append(job_dir, {**tools.op(TOOLS[kind]), "started_at": "t", "candidate": binding["candidate"],
                      "artifacts": [ledger.put(job_dir, kind, value)], "binding": binding})


class CoverageAuditTests(unittest.TestCase):
    """audit_coverage: plugin's readiness audit as an observation the controller may read."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner

    def audit(self, config=None):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        return acceptance.audit_coverage(config or {}, plan, self.root)

    def test_the_audit_reports_ready_coverage_with_checks_by_alias(self):
        self.manifest["checks"].append({"name": "export-contract", "capabilities": ["extra"], "compare": "output",
                                        "argv": [sys.executable, "-c", "from extra import export; print(export(7))"]})
        audit = self.audit()
        self.assertEqual((audit["outcome"], audit["issues"]), ("ready", []))
        self.assertEqual(audit["coverage"]["leaf_checks"], {"core": ["check-1"], "extra": ["check-2"]})
        self.assertEqual(audit["coverage"]["usable_checks"], ["check-1", "check-2"])
        self.assertEqual(audit["coverage"]["covered_source_leaves"], ["core", "extra"])
        # The controller's instructions reach the author: it never sees a check's real name.
        self.assertFalse(any(name in json.dumps(audit) for name in ("core-contract", "export-contract")))
        self.assertTrue(any("No target module" in text for text in audit["limitations"]))

    def test_missing_coverage_is_an_observation_with_its_issues_never_a_refusal(self):
        self.manifest["checks"][0]["inputs"] = ["tests/private_oracle.py"]  # an input that does not exist
        audit = self.audit()
        # "blocked" is what the registry journals as a refused call; a coverage gap is a result.
        self.assertEqual(audit["outcome"], "incomplete")
        codes = {issue["code"]: issue for issue in audit["issues"]}
        self.assertEqual(set(codes), {"check_inputs_unavailable", "selected_leaf_checks_missing",
                                      "behavior_output_contract_missing"})
        self.assertEqual(codes["check_inputs_unavailable"], {"code": "check_inputs_unavailable", "capabilities": [],
                                                              "check": "check-1"})
        self.assertEqual(codes["selected_leaf_checks_missing"]["capabilities"], ["core", "extra"])
        self.assertEqual(audit["coverage"]["uncovered_source_leaves"], ["core", "extra"])
        text = json.dumps(audit)
        self.assertFalse(any(private in text for private in ("private_oracle", "core-contract", str(self.root))))
        # A leaf the owner exempted from needing a valid test is listed, not missing (as at freeze).
        exempted = self.audit({"check_validation": {"coverage_exemptions": [{"capability": "extra"}]}})
        self.assertEqual((exempted["coverage"]["exempted_source_leaves"], exempted["coverage"]["uncovered_source_leaves"]),
                         (["extra"], ["core"]))

    def test_no_checks_at_all_is_still_an_observation(self):
        self.manifest["checks"] = []
        audit = self.audit()
        self.assertEqual((audit["outcome"], audit["coverage"]["usable_checks"]), ("incomplete", []))
        self.assertIn("behavior_output_contract_missing", [issue["code"] for issue in audit["issues"]])


class UnstableObservationTests(unittest.TestCase):
    """Plan §5 item 7 on a recorded ledger: a check that both failed and passed on one commit and
    environment is unstable. The issue's status still follows its latest observation."""
    CHECKS = tools.MemoryTests.CHECKS
    setUp = tools.MemoryTests.setUp
    observe = tools.MemoryTests.observe
    compare = tools.MemoryTests.compare
    views = tools.MemoryTests.views

    @staticmethod
    def binding(candidate, **changes):
        return {**tools.binding(candidate), **changes}

    def history(self):
        return tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")

    def unstable(self, binding):
        plan = json.loads((self.job / "plan.json").read_text())
        return acceptance.unstable_observations(self.config, plan, self.history(), binding)

    def issue(self, current, alias):
        return next(item for item in self.views(current)["handoff"]["issues"] if item["current_obligation_id"] == alias)

    def test_a_check_that_failed_and_passed_on_one_commit_is_unstable_and_its_status_follows_the_latest(self):
        self.observe(1, a=False, b=False)
        self.observe(1, a=True, b=False)  # the same candidate, run again: a now passes
        a, b = self.issue(1, "candidate-check-1"), self.issue(1, "candidate-check-2")
        # As in the controller branches the handoff reads the latest observation; the flag is added.
        self.assertEqual((a["status"], a["unstable"]), ("verified_resolved", True))
        self.assertEqual((b["status"], b["unstable"]), ("unresolved", False))  # failing twice is consistent
        self.assertEqual(self.unstable(self.binding(1)), [
            {"id": "candidate-check-1", "issue_id": a["id"], "failed": ["checks-1"], "passed": ["checks-2"]}])

    def test_a_check_its_owner_declared_unstable_is_listed_and_makes_no_gap(self):
        # Before: one changing verdict on unchanged code was a gap nothing could close, so no job with a flaky test was ever accepted.
        self.observe(1, a=False, b=False)
        self.observe(1, a=True, b=True)
        plan = json.loads((self.job / "plan.json").read_text())
        binding = self.binding(1)

        def evaluated(config):
            unstable = acceptance.unstable_observations(config, plan, self.history(), binding)
            return unstable, acceptance.evaluate_acceptance(
                config, plan, "behavior", binding=binding, verification=None, checks=None, installation=None,
                coverage=None, baseline=None, selected=None, unstable=unstable)

        unstable, report = evaluated(self.config)
        self.assertEqual([item["id"] for item in report["details"]["unstable_observations"]["checks"]],
                         ["candidate-check-1", "candidate-check-2"])
        self.assertNotIn("known_unstable", report)
        # Declared at the start for one check, and while the job runs for the other.
        declared = {**self.config, "known_unstable_checks": ["a"]}
        unstable, report = evaluated(declared)
        self.assertEqual([(item["id"], item.get("known_unstable")) for item in unstable],
                         [("candidate-check-1", True), ("candidate-check-2", None)])
        self.assertEqual([item["id"] for item in report["details"]["unstable_observations"]["checks"]], ["candidate-check-2"])
        self.assertEqual([item["id"] for item in report["known_unstable"]], ["candidate-check-1"])
        (self.job / acceptance.KNOWN_UNSTABLE).write_text(json.dumps({"schema_version": 1, "checks": ["b"]}))
        self.assertEqual(acceptance.known_unstable(declared), {"a", "b"})
        unstable, report = evaluated(declared)
        self.assertNotIn("unstable_observations", report["gaps"])
        self.assertEqual([item["id"] for item in report["known_unstable"]], ["candidate-check-1", "candidate-check-2"])
        # A check that fails consistently is not unstable: declaring it changes nothing about its failure.
        self.observe(2, a=False)
        self.assertEqual(acceptance.unstable_observations(declared, plan, self.history(), self.binding(2)), [])

    def test_a_pass_before_the_first_failure_makes_the_failure_unstable_too(self):
        self.observe(1, a=True)
        self.observe(1, a=False)
        issue = self.issue(1, "candidate-check-1")
        self.assertEqual((issue["status"], issue["unstable"], issue["failure_count"]), ("unresolved", True, 1))
        self.assertEqual([(item["failed"], item["passed"]) for item in self.unstable(self.binding(1))],
                         [(["checks-2"], ["checks-1"])])

    def test_verdicts_on_another_commit_or_environment_are_never_unstable(self):
        failed = {"all_passed": False, "results": [{"name": "a", "status": "failed", "exit_code": 1}]}
        passed = {"all_passed": True, "results": [{"name": "a", "status": "passed", "exit_code": 0}]}
        record(self.job, "checks", failed, self.binding(1, contract="initial", environment_revision=0))
        for other in (self.binding(2, contract="initial", environment_revision=0),   # other code
                      # another check environment (a contract that runs other checks has one)
                      self.binding(1, contract="contract-2", environment_revision=0, environment="%064d" % 2),
                      self.binding(1, contract="initial", environment_revision=1),     # another environment
                      {"candidate": "candidate-1", "commit": "%040d" % 1}):            # no content: comparable with nothing
            record(self.job, "checks", passed, other)
            self.assertEqual(self.unstable(other), [], other)
            self.assertFalse(self.views(1)["issues"][0]["unstable"], other)
        self.assertEqual(self.unstable(self.binding(1, contract="initial", environment_revision=0)), [])
        # A run without a verdict (a timeout) contradicts nothing.
        self.observe(3, a=False)
        self.observe(3, a=None)
        self.assertEqual(self.unstable(self.binding(3)), [])
        # Two observations that name no content (no sealed tree) are not known to be of the same code.
        for value in (failed, passed):
            record(self.job, "checks", value, {"candidate": "candidate-5", "commit": "%040d" % 5})
        self.assertEqual(self.unstable({"candidate": "candidate-5", "commit": "%040d" % 5}), [])
        self.assertFalse(self.views(5)["issues"][0]["unstable"])
        # The candidate id is not the code: the same content under another id (a restore) is still the same code.
        record(self.job, "checks", passed, {**self.binding(1, contract="initial", environment_revision=0),
                                            "candidate": "candidate-9"})
        self.assertEqual(len(self.unstable(self.binding(1, contract="initial", environment_revision=0))), 1)

    def test_the_flag_describes_the_code_the_latest_observation_was_made_on(self):
        self.observe(1, a=False)
        self.observe(1, a=True)
        self.observe(2, a=True)  # a new candidate, observed once
        issue = self.issue(2, "candidate-check-1")
        self.assertEqual((issue["status"], issue["unstable"]), ("verified_resolved", False))
        self.assertEqual(self.unstable(self.binding(2)), [])
        self.assertEqual(len(self.unstable(self.binding(1))), 1)  # the earlier candidate's evidence stays unstable

    def evaluate(self, candidate, profile="delivery", **evidence):
        plan, binding, history = json.loads((self.job / "plan.json").read_text()), self.binding(candidate), self.history()
        given = dict(binding=binding, coverage={"outcome": "ready", "issues": []},
                     baseline={"verification_status": "ready"}, selected=binding["candidate"],
                     unstable=acceptance.unstable_observations(self.config, plan, history, binding),
                     **{kind: newest(self.job, history, binding, kind) for kind in TOOLS})
        return acceptance.evaluate_acceptance(self.config, plan, profile, **{**given, **evidence})

    def test_a_comparison_and_an_installation_that_passed_on_a_rerun_are_unstable_gaps_of_both_profiles(self):
        self.config["installation_checks"] = [{"name": "private-install"}]
        self.config["candidate_checks"] = []
        self.compare(1, {"status": "failed", "exit_code": 1})
        self.compare(1, {"status": "passed", "exit_code": 0}, "passed")
        for status, code in (("failed", 7), ("passed", 0)):
            record(self.job, "installation", {"status": status, "results": [
                {"name": "private-install", "status": status, "exit_code": code}]}, self.binding(1))
        # The handoff says resolved, as it does in the controller branches; acceptance does not pass.
        self.assertEqual([(item["status"], item["unstable"]) for item in self.views(1)["handoff"]["issues"]],
                         [("verified_resolved", True)] * 2)
        for profile in acceptance.PROFILES:
            report = self.evaluate(1, profile)
            self.assertIn("unstable_observations", report["gaps"])
            self.assertNotIn("installation_not_passed", report["gaps"])  # its latest run passed
            detail = report["details"]["unstable_observations"]
            self.assertEqual([(item["id"], item["failed"], item["passed"]) for item in detail["checks"]],
                             [("check-1", ["verification-1"], ["verification-2"]),
                              ("installation-1", ["installation-3"], ["installation-4"])])
            self.assertFalse(detail["failed"])  # unstable evidence is a gap, not an observed failure
            self.assertNotIn("private-install", json.dumps(report))
        # Without the reruns' contradiction nothing is unstable.
        self.assertNotIn("unstable_observations", self.evaluate(1, unstable=[])["gaps"])

    def test_installation_and_owner_checks_are_gaps_until_observed_and_failures_once_they_fail(self):
        self.config["installation_checks"] = [{"name": "build"}, {"name": "smoke"}]
        missing = self.evaluate(1)
        self.assertEqual(missing["details"]["installation_not_passed"],
                         {"failed": False, "status": "not_observed", "failed_checks": [], "closable": True})
        self.assertEqual(missing["details"]["owner_delivery_checks_not_passed"], {
            "failed": False, "failed_checks": [], "not_run": ["candidate-check-1", "candidate-check-2", "candidate-check-3"],
            "closable": True})
        self.observe(1, a=True, b=False)  # delivery checks stop at the first failure: c did not run
        record(self.job, "installation", {"status": "failed", "results": [
            {"name": "build", "status": "passed", "exit_code": 0}, {"name": "smoke", "status": "failed", "exit_code": 3}]},
            self.binding(1))
        for profile in acceptance.PROFILES:  # both are part of plugin's behavior acceptance
            failed = self.evaluate(1, profile)
            self.assertEqual(failed["details"]["installation_not_passed"],
                             {"failed": True, "status": "failed", "failed_checks": ["installation-2"], "closable": True})
            self.assertEqual(failed["details"]["owner_delivery_checks_not_passed"], {
                "failed": True, "failed_checks": ["candidate-check-2"], "not_run": ["candidate-check-3"], "closable": True})
            self.assertTrue(failed["failed"])
        # An owner check that ran without passing fails delivery whatever stopped it (plugin's candidate_passed);
        # a timeout is still no verdict for the unstable rule.
        self.observe(2, a=True, b=None)
        self.assertEqual(self.evaluate(2)["details"]["owner_delivery_checks_not_passed"], {
            "failed": True, "failed_checks": ["candidate-check-2"], "not_run": ["candidate-check-3"], "closable": True})
        self.observe(2, a=True, b=True, c=True)
        self.assertFalse({"owner_delivery_checks_not_passed", "unstable_observations"} & set(self.evaluate(2)["gaps"]))
        self.observe(1, a=True, b=True, c=True)
        self.assertNotIn("owner_delivery_checks_not_passed", self.evaluate(1)["gaps"])
        # Installation that is not configured is no behavior gap, and a gap of delivery (plugin's rule).
        self.config["installation_checks"] = []
        self.assertNotIn("installation_not_passed", self.evaluate(3, "behavior")["gaps"])
        self.assertEqual(self.evaluate(3, "delivery")["details"]["installation_not_passed"]["status"], "not_configured")


class AcceptanceTests(unittest.TestCase):
    """evaluate_acceptance and the delivery decision on the ledgers of real scripted controller jobs."""
    for _name in ("setUp", "git", "write_runner", "controller", "selection", "wait", "private", "direct_job",
                  "assert_original_unchanged", "parts_contract", "body_runner", "scripted_runner", "drive"):
        locals()[_name] = getattr(tools.JobToolTests, _name)
    follow = staticmethod(tools.JobToolTests.follow)

    def evidence(self, job):
        """(config, plan, the evidence bound to the job's current candidate), as a tool will gather it."""
        job_dir = self.private(job, "")
        config = json.loads((job_dir / "config.json").read_text())
        state, plan = job_tools.read_state(config), execution._read(job_dir / "plan.json")
        binding = ledger.binding(state)
        return config, plan, dict(
            binding=binding, coverage=acceptance.audit_coverage(config, plan, self.root),
            baseline=execution._read(job_dir / "baseline-result.json"), selected=binding["candidate"],
            unstable=acceptance.unstable_observations(config, plan, state.history, binding),
            **{kind: newest(job_dir, state.history, binding, kind) for kind in TOOLS})

    def evaluate(self, job, profile="delivery", config=None, **changes):
        own, plan, evidence = self.evidence(job)
        return acceptance.evaluate_acceptance(config or own, plan, profile, **{**evidence, **changes})

    def test_an_accepted_candidate_passes_behavior_and_delivery_lists_what_is_still_missing(self):
        job, result, _ = self.drive(self.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)  # what plugin's deliver made of it
        config, _, evidence = self.evidence(job)
        self.assertEqual(evidence["binding"]["candidate"], "candidate-1")
        behavior = self.evaluate(job, "behavior", selected=None)  # selecting is delivery's concern
        self.assertEqual((behavior["outcome"], behavior["gaps"], behavior["failed"], behavior["details"]),
                         ("passed", [], False, {}))
        self.assertEqual(behavior["binding"], evidence["binding"])
        # The agent has not selected the candidate, and the owner configured no installation checks.
        unselected = self.evaluate(job, selected=None)
        self.assertEqual((unselected["outcome"], unselected["gaps"]),
                         ("incomplete", ["installation_not_passed", "candidate_not_selected"]))
        self.assertEqual(unselected["details"]["candidate_not_selected"],
                         {"failed": False, "candidate": "candidate-1", "selected": None, "closable": True})
        self.assertIn("candidate_not_selected", self.evaluate(job, selected="candidate-7")["gaps"])  # another one
        report = self.evaluate(job)
        self.assertEqual((report["gaps"], report["failed"]), (["installation_not_passed"], False))
        decision = acceptance.delivery(config, report)
        self.assertEqual((decision["outcome"], decision["publication"], decision["acceptance"]),
                         (result["status"], "not_requested", report))
        # The owner's remote gets nothing but a succeeded delivery.
        self.assertEqual(acceptance.delivery({**config, "publish_remote": "origin"}, report)["publication"],
                         "blocked_missing_installation")
        self.assertIn("not proof of semantic equivalence", report["limitations"][0])
        # The audit the job sealed when it froze its contract reads as the same observation as a fresh one.
        sealed = execution._read(self.private(job, "execution-readiness.json"))
        self.assertEqual(acceptance.coverage_observation(self.evidence(job)[1], sealed), evidence["coverage"])

    def test_a_candidate_that_fails_its_checks_is_delivered_with_failures_never_failed(self):
        job, result, _ = self.drive(self.follow, [repair.B4, repair.B3], max_attempts=2)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        config, _, _ = self.evidence(job)
        behavior = self.evaluate(job, "behavior")
        self.assertEqual((behavior["outcome"], behavior["gaps"], behavior["failed"]),
                         ("incomplete", [COMPARISON, RETAINED], True))
        self.assertEqual(behavior["details"][COMPARISON], {
            "failed": True, "reason": "regressed", "failed_checks": ["check-1", "check-2"],
            "failed_capabilities": ["core"], "issues": [], "closable": True})
        self.assertEqual(behavior["details"][RETAINED], {"failed": False, "not_passed": ["check-1", "check-2"],
                                                         "unverified": {}, "closable": True})
        report = self.evaluate(job)
        self.assertEqual(report["gaps"], [COMPARISON, RETAINED, "installation_not_passed", "behavior_obligations_incomplete"])
        self.assertEqual(report["details"]["behavior_obligations_incomplete"]["capabilities"]["verified"], 0)
        decision = acceptance.delivery(config, report)
        self.assertEqual((decision["outcome"], decision["publication"]), (result["status"], "not_requested"))
        self.assertEqual(acceptance.delivery({**config, "publish_remote": "origin"}, report)["publication"],
                         "blocked_unresolved_failures")
        self.assertFalse(any(name in json.dumps(report) for name in ("core-contract", "parts-contract", "test_parts")))

    def test_only_a_succeeded_delivery_is_pushed_and_only_with_the_owners_remote(self):
        job, _, _ = self.drive(self.follow)
        config, _, _ = self.evidence(job)
        installed = {"status": "passed", "results": []}
        passed = self.evaluate(job, installation=installed)
        self.assertEqual((passed["outcome"], passed["gaps"], passed["failed"]), ("passed", [], False))
        self.assertEqual(acceptance.delivery(config, passed)["outcome"], "succeeded")
        self.assertEqual(acceptance.delivery(config, passed)["publication"], "not_requested")  # no remote authorized
        authorized = {**config, "publish_remote": "origin"}
        self.assertEqual(acceptance.delivery(authorized, passed)["publication"], "push")
        # A fork is a private debugging copy: it never publishes.
        self.assertEqual(acceptance.delivery({**authorized, "fork_of": {"job_dir": "x"}}, passed)["publication"],
                         "not_requested")
        for gap in ({"selected": None}, {"baseline": {"verification_status": "unverified"}},
                    {"coverage": {"outcome": "incomplete", "issues": [{"code": "selected_leaf_checks_missing"}]}}):
            report = self.evaluate(job, installation=installed, **gap)
            decision = acceptance.delivery(authorized, report)
            self.assertEqual((decision["outcome"], decision["publication"]),
                             ("completed_with_gaps", "blocked_verification_gaps"), gap)
        # Coverage and the original baseline are delivery's concern: plugin's behavior acceptance reads the checks.
        coverage = {"outcome": "incomplete", "issues": [{"code": "selected_leaf_checks_missing"}]}
        report = self.evaluate(job, installation=installed, coverage=coverage, baseline=None)
        self.assertEqual(report["details"]["original_coverage_incomplete"], {
            "failed": False, "coverage": "incomplete", "baseline": "not_captured", "issues": ["selected_leaf_checks_missing"],
            "closable": True})
        self.assertEqual(self.evaluate(job, "behavior", coverage=coverage, baseline=None)["outcome"], "passed")
        with self.assertRaisesRegex(ValueError, "delivery profile"):
            acceptance.delivery(config, self.evaluate(job, "behavior"))
        with self.assertRaisesRegex(ValueError, "behavior or delivery"):
            self.evaluate(job, "strict")

    def test_original_checks_that_left_acceptance_with_nothing_in_their_place_are_a_gap_and_no_failure(self):
        # Two tqdm jobs ended succeeded while public tests that the conversion had left out failed on
        # what they delivered: nothing in the job knew those tests had been there.
        job, _, _ = self.drive(self.follow)
        config, _, _ = self.evidence(job)
        installed = {"status": "passed", "results": []}
        self.assertEqual(acceptance.delivery(config, self.evaluate(job, installation=installed))["outcome"], "succeeded")
        left = original_checks.outcome([{
            "name": "tests-main", "check": {"name": "tests-main", "capabilities": ["core"]}, "files": ["tests/main.py"],
            "left_out": "private_structure", "names": ["core._cache"], "tests": [
                {"id": "tests/main.py::test_reads", "coupled": False}, {"id": "tests/main.py::test_writes", "coupled": False},
                {"id": "tests/main.py::test_cache", "coupled": True}]}])
        report = self.evaluate(job, installation=installed, original=left)
        self.assertEqual((report["outcome"], report["gaps"], report["failed"]),
                         ("incomplete", [original_checks.GAP], False))
        self.assertEqual(report["details"][original_checks.GAP], {
            "failed": False, "checks": 1, "tests": 3, "public": 2, "unverified": 3, "public_unverified": 2,
            "closable": False})  # nothing verifies them after the seal
        decision = acceptance.delivery({**config, "publish_remote": "origin"}, report)
        self.assertEqual((decision["outcome"], decision["publication"]),
                         ("completed_with_gaps", "blocked_verification_gaps"))
        # It is delivery's concern: the behavior verdict reads the checks that are there.
        self.assertEqual(self.evaluate(job, "behavior", original=left)["outcome"], "passed")
        self.assertFalse(any(word in json.dumps(report) for word in ("tests-main", "test_reads", "core._cache")))
        # When something stands for every test (kept, migrated) or it was set aside with a reason, the job succeeds again.
        tests = left["checks"][0]["tests"]
        tests["tests/main.py::test_reads"] = {"state": "kept", "public": True, "by": "recovered-main"}
        tests["tests/main.py::test_writes"] = {"state": "migrated", "public": True, "by": "contract-core-2"}
        partly = {**left, "summary": original_checks.summary(left)}
        self.assertEqual(self.evaluate(job, installation=installed, original=partly)["details"][original_checks.GAP],
                         {"failed": False, "checks": 1, "tests": 3, "public": 2, "unverified": 1, "public_unverified": 0,
                          "closable": False})
        tests["tests/main.py::test_cache"] = {"state": "excluded", "public": False, "reason": "a cache of its own"}
        settled = {**left, "summary": original_checks.summary(left)}
        self.assertEqual(acceptance.delivery(config, self.evaluate(job, installation=installed, original=settled))["outcome"],
                         "succeeded")

    def test_evidence_of_another_candidate_is_no_acceptance_and_nothing_is_delivered_without_a_comparison(self):
        job, _, _ = self.drive(self.follow)
        job_dir = self.private(job, "")
        config, plan, evidence = self.evidence(job)
        history = job_tools.read_state(config).history
        # The candidate changed (a restore or a new save makes a new id and commit): nothing is bound to it yet.
        restored = {**evidence["binding"], "candidate": "candidate-2", "commit": "f" * 40}
        fresh = {kind: newest(job_dir, history, restored, kind) for kind in TOOLS}
        self.assertEqual(fresh, {"checks": None, "verification": None, "installation": None})
        report = self.evaluate(job, binding=restored, selected="candidate-2", **fresh)
        self.assertEqual(report["gaps"], [COMPARISON, RETAINED, "installation_not_passed", "behavior_obligations_incomplete"])
        self.assertEqual(report["details"][COMPARISON]["reason"], "not_compared")
        self.assertEqual(report["details"][RETAINED]["unverified"], {"missing_result": ["check-1"]})
        self.assertFalse(report["failed"])  # nothing was observed failing
        decision = acceptance.delivery(config, report)
        self.assertEqual((decision["outcome"], decision["acceptance"]), ("blocked", report))
        self.assertIn("compare_behavior", decision["reason"])
        self.assertNotIn("publication", decision)
        # A comparison of the untouched worktree, before any candidate, delivers nothing either.
        nothing = acceptance.delivery(config, self.evaluate(job, binding={**evidence["binding"], "candidate": None},
                                                            selected=None))
        self.assertEqual(nothing["outcome"], "blocked")
        self.assertIn("No candidate", nothing["reason"])
        # With nothing configured beyond the behavior checks, behavior acceptance misses exactly the comparison.
        self.assertEqual(self.evaluate(job, "behavior", binding=restored, **fresh)["gaps"], [COMPARISON, RETAINED])

    def test_a_comparison_of_fewer_checks_than_the_requirements_is_no_acceptance(self):
        job, _, _ = self.drive(self.follow)
        config, plan, evidence = self.evidence(job)
        # The plan that carries the original requirements has two more retained checks than the comparison ran.
        required = copy.deepcopy(plan)
        for name in ("second-contract", "third-contract"):
            required["manifest"]["checks"].append({**plan["manifest"]["checks"][0], "name": name})
        for profile in acceptance.PROFILES:
            report = acceptance.evaluate_acceptance(config, required, profile, **{
                **evidence, "installation": {"status": "passed", "results": []}})
            self.assertEqual((report["outcome"], report["gaps"], report["failed"]), ("incomplete", [RETAINED], False))
            self.assertEqual(report["details"][RETAINED], {"failed": False, "not_passed": [], "closable": True,
                                                           "unverified": {"missing_result": ["check-2", "check-3"]}})
        # A comparison that holds no retained check at all accepts nothing either.
        empty = copy.deepcopy(plan)
        empty["manifest"]["checks"] = []
        report = acceptance.evaluate_acceptance(config, empty, "behavior", **{
            **evidence, "verification": self.changed(job, lambda report: report.update(checks=[]))})
        self.assertEqual((report["gaps"], report["details"][RETAINED]),
                         ([RETAINED], {"failed": False, "not_passed": [], "unverified": {}, "closable": True}))
        with patch.object(acceptance, "LISTED", 1):  # a long list is cut, with what it leaves out
            report = acceptance.evaluate_acceptance(config, required, "behavior", **evidence)
        self.assertEqual(report["details"][RETAINED]["unverified"], {"missing_result": ["check-2", "and 1 more"]})

    def flaky_check(self):
        """An owner delivery check that fails while a flag file exists (outside the repository)."""
        flag = self.base / "flaky"
        code = "import pathlib, sys; sys.exit(1 if pathlib.Path(%r).exists() else 0)" % str(flag)
        return flag, [{"name": "private-flaky-delivery", "argv": [sys.executable, "-c", code]}]

    def rerun_checks(self, job):
        """Run the owner's delivery checks on the job's candidate again and journal the run as run_checks does."""
        job_dir = self.private(job, "")
        config = json.loads((job_dir / "config.json").read_text())
        state = job_tools.read_state(config)
        ctx = job_tools.Context(config, state, "owner")
        passed = execution._checks_phase(ctx.worktree, config["candidate_checks"], ctx.paths(), job_dir / "rerun.json")
        record(job_dir, "checks", execution._read(job_dir / "rerun.json"), ledger.binding(state))
        return passed

    def test_rerunning_a_check_until_it_passes_is_a_gap_and_the_handoff_still_follows_the_latest_run(self):
        beside_the_tree(self)
        from nanolize import controller_memory
        flag, checks = self.flaky_check()
        job, result, _ = self.drive(self.follow, candidate_checks=checks)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        config, _, _ = self.evidence(job)
        installed = {"status": "passed", "results": []}
        self.assertEqual(self.evaluate(job, installation=installed)["outcome"], "passed")
        flag.write_text("fail")
        self.assertFalse(self.rerun_checks(job))  # the same commit, contract and environment: now it fails
        failing = self.evaluate(job, installation=installed)
        self.assertEqual(failing["gaps"], ["owner_delivery_checks_not_passed", "unstable_observations"])
        self.assertEqual(failing["details"]["owner_delivery_checks_not_passed"],
                         {"failed": True, "failed_checks": ["candidate-check-1"], "not_run": [], "closable": True})
        self.assertEqual(acceptance.delivery(config, failing)["outcome"], "delivered_with_failures")
        flag.unlink()
        self.assertTrue(self.rerun_checks(job))  # ... and passes again
        report = self.evaluate(job, installation=installed)
        # The latest run passed, which is all the controller branches read. Here the contradiction stays a gap.
        self.assertEqual((report["outcome"], report["gaps"], report["failed"]),
                         ("incomplete", ["unstable_observations"], False))
        unstable, = report["details"]["unstable_observations"]["checks"]
        self.assertEqual((unstable["id"], len(unstable["failed"]), len(unstable["passed"])), ("candidate-check-1", 1, 2))
        self.assertEqual(self.evaluate(job, "behavior")["gaps"], ["unstable_observations"])
        decision = acceptance.delivery({**config, "publish_remote": "origin"}, report)
        self.assertEqual((decision["outcome"], decision["publication"]), ("completed_with_gaps", "blocked_verification_gaps"))
        issue, = controller_memory.handoff(config, job_tools.read_state(config))["issues"]
        self.assertEqual((issue["status"], issue["unstable"], issue["current_obligation_id"]),
                         ("verified_resolved", True, "candidate-check-1"))
        self.assertNotIn("private-flaky-delivery", json.dumps(report))

    def test_a_screen_is_no_full_comparison_however_well_it_went(self):
        job, _, _ = self.drive(self.follow, [fixture.GOOD])
        job_dir = self.private(job, "")
        config, plan, evidence = self.evidence(job)
        self.assertEqual(self.evaluate(job, "behavior")["outcome"], "passed")
        baseline = json.loads((job_dir / "baseline-result.json").read_text())["baseline_path"]  # the sealed one
        screen = execution.scoped.verify_capability_scope(job_dir / "worktree", baseline,
                                                          allow_execution=True, _check_names=["parts-contract"])
        self.assertEqual(screen["verification_scope"], "targeted")
        record(job_dir, "verification", screen, evidence["binding"])  # the newest bound comparison is the screen
        report = self.evaluate(job, "behavior")
        self.assertEqual((report["outcome"], report["gaps"], report["failed"]), ("incomplete", [COMPARISON, RETAINED], False))
        self.assertEqual(report["details"][COMPARISON]["reason"], "targeted")
        self.assertEqual(report["details"][RETAINED]["unverified"], {"deferred_repair_check": ["check-1"]})
        # Nothing is delivered on a screen: the report and the result page would hold checks that did not run.
        decision = acceptance.delivery(config, self.evaluate(job))
        self.assertEqual(decision["outcome"], "blocked")
        self.assertIn("a screen: run compare_behavior without check_names", decision["reason"])
        # The scope decides, whatever status a screen carries.
        report = self.evaluate(job, "behavior", verification={**screen, "status": "checks_passed"})
        self.assertEqual((report["gaps"], report["details"][COMPARISON]["reason"]), ([COMPARISON, RETAINED], "targeted"))

    def changed(self, job, change):
        """The job's bound comparison report with ``change`` applied to a copy."""
        report = copy.deepcopy(self.evidence(job)[2]["verification"])
        change(report)
        return report

    def test_failures_are_what_plugins_delivery_counts_as_failures(self):
        job, _, _ = self.drive(self.follow)
        config, _, _ = self.evidence(job)
        installed = {"status": "passed", "results": []}

        def outcome(report):
            return acceptance.delivery(config, report)["outcome"]
        # Frozen inputs changed under the comparison: nothing it observed is evidence, so nothing is delivered on it.
        unsafe = self.evaluate(job, installation=installed, verification=self.changed(
            job, lambda report: report["issues"].append({"code": "original_tests_changed", "paths": []})))
        self.assertEqual((unsafe["details"][COMPARISON]["reason"], unsafe["details"][COMPARISON]["failed"],
                          unsafe["details"][COMPARISON]["issues"]), ("frozen_evidence_changed", True, ["original_tests_changed"]))
        refused = acceptance.delivery({**config, "publish_remote": "origin"}, unsafe)
        self.assertEqual((refused["outcome"], "publication" in refused), ("blocked", False))
        self.assertIn("frozen_evidence_changed", refused["reason"])

        def modified_inputs(report):  # the same finding carried by one check instead of the report
            report["checks"][0].update(status="unverified", current={"status": "not_run", "exit_code": None,
                                                                     "reason": "checks_modified_inputs"})
            report["status"] = "unverified"
        changed = self.evaluate(job, installation=installed, verification=self.changed(job, modified_inputs))
        self.assertEqual((changed["details"][COMPARISON]["reason"], changed["details"][COMPARISON]["failed"]),
                         ("frozen_evidence_changed", True))
        self.assertEqual(outcome(changed), "blocked")

        for code in ("import_shadowing", "public_contracts_changed"):  # a defect of the candidate, a retained API change
            def flagged(report, code=code):
                report["issues"].append({"code": code, "paths": ["json.py"]})
                report["status"] = "unverified"
            defect = self.evaluate(job, installation=installed, verification=self.changed(job, flagged))
            self.assertEqual(defect["details"][COMPARISON], {"failed": True, "reason": "unverified", "failed_checks": [],
                                                             "failed_capabilities": [], "issues": [code], "closable": True})
            self.assertEqual(outcome(defect), "delivered_with_failures")
            self.assertNotIn("json.py", json.dumps(defect))

        def timed_out(report):  # the original took most of the limit, so the timeout is inconclusive, not a regression
            report["checks"][0]["baseline"]["duration_seconds"] = 25
            report["checks"][0].update(status="unverified", current={"status": "timed_out", "exit_code": None})
            report["status"] = "unverified"
        slow = self.evaluate(job, installation=installed, verification=self.changed(job, timed_out))
        self.assertEqual(slow["details"][COMPARISON]["failed"], False)
        self.assertEqual(slow["details"][RETAINED], {"failed": True, "not_passed": ["check-1"], "closable": True,
                                                     "unverified": {"verification_timed_out": ["check-1"]}})
        self.assertEqual(outcome(slow), "delivered_with_failures")

        def not_run(report):  # evidence that is only missing
            report["checks"][0].update(status="unverified", current={"status": "not_run", "exit_code": None})
            report["status"] = "unverified"
        missing = self.evaluate(job, installation=installed, verification=self.changed(job, not_run))
        self.assertEqual((missing["failed"], missing["details"][RETAINED]["unverified"]), (False, {"not_run": ["check-1"]}))
        self.assertEqual(outcome(missing), "completed_with_gaps")

        def original_failed(report):  # a check that failed on the original is no oracle: never a candidate failure
            report["checks"][0]["baseline"].update(status="failed", exit_code=2)
            report["checks"][0]["status"] = "unverified"
            report["status"] = "unverified"
        unusable = self.evaluate(job, installation=installed, verification=self.changed(job, original_failed))
        # It is listed as no criterion. This job's only check: nothing is left to accept on, a gap.
        self.assertEqual((unusable["failed"], unusable["details"][RETAINED]["unverified"], unusable["not_criteria"]),
                         (False, {}, [{"check": "check-1", "reason": "failed_on_original"}]))
        self.assertEqual(outcome(unusable), "completed_with_gaps")
        # A size the comparison could not measure fails plugin's delivery, though not behavior acceptance.
        unmeasured = self.changed(job, lambda report: report.update(budget_status="unverified"))
        size = self.evaluate(job, installation=installed, verification=unmeasured)
        self.assertEqual((size["gaps"], size["details"]["code_size_not_measured"]),
                         (["code_size_not_measured"], {"failed": True, "budget_status": "unverified", "closable": True}))
        self.assertEqual(outcome(size), "delivered_with_failures")
        self.assertEqual(self.evaluate(job, "behavior", verification=unmeasured)["outcome"], "passed")
        # An unmet size target is advisory: no gap.
        self.assertEqual(self.evaluate(job, installation=installed, verification=self.changed(
            job, lambda report: report.update(budget_status="unmet")))["outcome"], "passed")

    def test_a_delivery_is_judged_on_no_task_benchmark(self):
        job, _, _ = self.drive(self.follow)
        config, _, _ = self.evidence(job)
        authorized, installed = {**config, "publish_remote": "origin"}, {"status": "passed", "results": []}
        # The checks and the installation that passed are a succeeded delivery, which is pushed: acceptance asks
        # for no task measurement, names no gap of one and takes none as evidence.
        report = self.evaluate(job, config=authorized, installation=installed)
        decision = acceptance.delivery(authorized, report)
        self.assertEqual((report["outcome"], report["gaps"], decision["outcome"], decision["publication"]),
                         ("passed", [], "succeeded", "push"))
        self.assertNotIn("task_effort", json.dumps(report))
        self.assertNotIn("task_effort_not_passed", acceptance.GAPS)
        self.assertEqual(acceptance.EVIDENCE, ("verification", "checks", "installation", "performance"))
        self.assertNotIn("task_benchmark", acceptance.summary(authorized, report))
        for unknown in ({"task_effort": {"status": "regressed"}}, {"task_baseline": "ready"}):
            with self.assertRaises(TypeError):
                self.evaluate(job, installation=installed, **unknown)
        with self.assertRaises(TypeError):
            acceptance.closable(config, "installation_not_passed", {}, task_baseline="ready")

    def test_the_behavior_verdict_is_plugins_own_predicate(self):
        from nanolize import rewrite_stages
        job, _, _ = self.drive(self.follow)
        _, plan, evidence = self.evidence(job)
        self.assertTrue(rewrite_stages.checks_accepted(plan, evidence["verification"], True, {"status": "not_configured"}))
        # Whatever plugin's predicate refuses is not accepted here either, also for a reason this report cannot name.
        with patch.object(rewrite_stages, "checks_accepted", return_value=False) as predicate:
            report = self.evaluate(job, "behavior")
        self.assertEqual((report["outcome"], report["gaps"], report["details"][COMPARISON]["reason"]),
                         ("incomplete", [COMPARISON], "not_accepted"))
        self.assertEqual(predicate.call_args.args[2:], (True, {"status": "not_configured"}))

    def test_code_is_measured_as_a_comparison_measures_it_and_the_summary_names_no_file(self):
        job, _, _ = self.drive(self.follow)
        job_dir = self.private(job, "")
        _, plan, evidence = self.evidence(job)
        before = execution._candidate_tree(job_dir / "worktree")
        measurement, observation = acceptance.measure_code(plan, job_dir / "worktree")
        self.assertEqual(execution._candidate_tree(job_dir / "worktree"), before)  # read-only
        size = evidence["verification"]["actual_size"]
        self.assertEqual(observation["tokens"], {
            "source": size["source_tokens"], "configuration": size["configuration_tokens"], "total": size["total_tokens"],
            "baseline": size["baseline_tokens"], "target": size["target_tokens"],
            "retained_percent": round(size["retained_percent"], 2), "target_met": size["target_met"]})
        self.assertEqual((observation["outcome"], observation["files"]), ("measured", {"counted": 1, "unmeasured": 0}))
        self.assertEqual((observation["structure"]["source_files"], observation["structure"]["function_count"]), (1, 1))
        # The complete record (the measurement artifact) lists the files; the observation does not.
        self.assertEqual(sorted(measurement["code"]["inventory"]), ["core.py"])
        self.assertEqual(measurement["structure"]["operation"], "inspect")
        self.assertNotIn("core.py", json.dumps(observation))
        self.assertNotIn(str(job_dir), json.dumps(observation))
        # The unchanged original is its own baseline.
        original = acceptance.measure_code(plan, self.root)[1]
        self.assertEqual((original["tokens"]["total"], original["tokens"]["retained_percent"], original["tokens"]["target_met"]),
                         (original["tokens"]["baseline"], 100.0, False))
        # Only the original's own documents and tests are free: text added under such a name still counts.
        (self.root / "NOTES.md").write_text("a table of behavior moved into a document\n" * 20)
        grown = acceptance.measure_code(plan, self.root)[1]
        self.assertGreater(grown["tokens"]["total"], original["tokens"]["total"])
        self.assertEqual(grown["files"]["counted"], original["files"]["counted"] + 1)


if __name__ == "__main__":
    unittest.main()
