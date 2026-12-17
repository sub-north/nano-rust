# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of verification, acceptance and the repair decision (second round): each test class
names the defect it pins.

B15: an original check that failed or ran unstably on the original left its baseline unverified, so
delivery could never succeed, while acceptance called such a check no gap and no detail said why.
B72: a scenario check whose output varied on the original compared none of its cases, also those
the original showed the same way every time, and counted as passed by an exit status its runner
gives whatever the calls do. B74: files a candidate's code wrote into the project while its checks
ran were frozen inputs changed, which no author could repair, and evidence that saw frozen inputs
change ended a job that had an accepted candidate saved. N5: installation and preparation checks
excluded as unrunnable here counted as failed and were not asked about, and the pause said every
excluded check is listed as no criterion."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_capability_verification as capability_fixture
import test_execution as fixture
import test_execution_control as control
import test_next_acceptance as accepted
import test_next_contract as contracted

from nanolize import check_executor, execution, prompts, workflow
from nanolize.job_tools import acceptance, contract, invoke
from nanolize.repair_policy import (
    CANDIDATE_DEFECT_ISSUES,
    FROZEN_INPUT_ISSUES,
    NOT_CRITERIA,
    STOP_REASONS,
    classify_verification_failures,
    criteria,
)
from nanolize.rewrite_stages import checks_accepted

SCENARIO = "tests/scenario_core.py"
RANDOM = "import random\n    return random.SystemRandom().random()"


def case(name):
    return SCENARIO + "::scenario_" + name


def unconfined(test):
    """Run ``test``'s checks as the account (scenario reports, files the checks write)."""
    switch = patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"})
    switch.start()
    test.addCleanup(switch.stop)


class UnstableScenarioTests(capability_fixture.ScopedFixture):
    """B72: a scenario check is judged by the cases its original showed the same way twice."""

    def setUp(self):
        super().setUp()
        unconfined(self)

    def scenario(self, *functions):
        """The core check as a scenario whose functions are ``functions`` ((name, body) pairs)."""
        (self.root / SCENARIO).write_text("import core\n" + "".join(
            "\n\ndef scenario_%s():\n    %s\n" % function for function in functions))
        self.manifest["checks"][0] = {"name": "core", "compare": "output", "scenario": True, "capabilities": ["core"],
                                      "argv": [sys.executable, "-B", SCENARIO], "inputs": [SCENARIO]}

    def core(self, report):
        return next(check for check in report["checks"] if check["name"] == "core")

    def test_the_cases_the_original_showed_the_same_way_are_compared_and_the_others_are_unverified(self):
        self.scenario(("double", "return core.run(3)"), ("random", RANDOM))
        baseline = self.baseline()
        recorded = next(result for result in baseline["checks"] if result["name"] == "core")
        self.assertEqual(recorded["stability"]["unstable_cases"], [case("random")])
        self.retire()
        self.break_core()
        report = self.verify(baseline)
        core = self.core(report)
        # Before: unverified (unstable_baseline_output) whatever its cases showed, set aside as no criterion and
        # counted as passed by its exit status, which the scenario runner gives 0 whatever the calls do.
        self.assertEqual((core["status"], core.get("reason")), ("regressed", "baseline_cases_failed"))
        self.assertEqual(core["unverified_cases"], [case("random")])
        # What the record says it compared with holds the stable case alone: nobody counts the other as lost.
        self.assertEqual(core["baseline"]["case_status"], {case("double"): "passed"})
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(([item["id"] for item in decision["failed_checks"]], decision["not_criteria"]), (["check-1"], []))
        self.assertEqual([(check["name"], ok) for check, ok in criteria(report["plan"], report)], [("core", False)])
        failures = execution._unresolved_failures(report["plan"], report)
        self.assertEqual([test["id"] for failure in failures for test in failure["tests"]], [case("double")])
        # A candidate that shows what the original showed for the stable case passes, whatever the other shows,
        # and that case stays unverified: never passed.
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        report = self.verify(baseline)
        core = self.core(report)
        self.assertEqual((core["status"], core.get("reason"), core["unverified_cases"]), ("passed", None, [case("random")]))
        self.assertNotIn("criterion", core)
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual((decision["failed_checks"], decision["unverified_checks"], decision["not_criteria"]), ([], [], []))
        self.assertEqual([(check["name"], ok) for check, ok in criteria(report["plan"], report)], [("core", True)])
        self.assertEqual(report["status"], "checks_passed")
        self.assertTrue(checks_accepted(report["plan"], report, True, {"status": "not_configured"}))

    def test_a_scenario_none_of_whose_cases_was_the_same_twice_is_no_criterion_and_never_a_pass(self):
        self.scenario(("random", RANDOM))
        baseline = self.baseline()
        self.retire()
        report = self.verify(baseline)
        core = self.core(report)
        self.assertEqual((core["status"], core["reason"], core["criterion"]),
                         ("unverified", "unstable_baseline_cases", False))
        self.assertNotIn("unverified_cases", core)
        self.assertIn("unstable_cases_on_original", NOT_CRITERIA)
        self.assertEqual(report["not_criteria"], [{"name": "core", "reason": "unstable_cases_on_original"}])
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual([(item["id"], item["reason"]) for item in decision["not_criteria"]],
                         [("check-1", "unstable_cases_on_original")])
        # Before: a criterion that passed by its exit status. Nothing of it compares, so it is none: the
        # capability it was the only check of is unverified, and the candidate is not accepted on it.
        self.assertEqual(criteria(report["plan"], report), [])
        self.assertEqual(report["status"], "unverified")
        self.assertFalse(checks_accepted(report["plan"], report, True, {"status": "not_configured"}))
        # Its file still loads on the original every time: a candidate that breaks that regressed all the same.
        (self.root / "core.py").write_text("import a_module_that_is_not_there\n\n\ndef run(value):\n    return value * 2\n")
        core = self.core(self.verify(baseline))
        self.assertEqual((core["status"], core["current"]["exit_code"]), ("regressed", 1))


class WrittenFilesTests(capability_fixture.ScopedFixture):
    """B74 (1): a file a candidate's code writes into the project while its checks run is its defect."""

    def setUp(self):
        super().setUp()
        unconfined(self)

    def candidate(self, effect):
        """A candidate whose run() first does ``effect`` (a statement on ``root``, the tree's Path)."""
        (self.root / "core.py").write_text("def run(value):\n    from pathlib import Path\n    root = Path.cwd()\n"
                                           "    " + effect + "\n    return value * 2\n")

    def test_a_file_the_candidates_checks_added_is_a_repairable_defect_with_its_path(self):
        baseline = self.baseline()
        self.retire()
        self.candidate("(root / 'tests/test_written_by_run.py').write_text('')")
        report = self.verify(baseline)
        codes = self.codes(report)
        # Before: checks_modified_inputs and test_inventory_changed, frozen inputs changed: unsafe, and no repair.
        self.assertEqual(self.issue(report, "checks_added_files")["paths"], ["tests/test_written_by_run.py"])
        self.assertFalse({"checks_modified_inputs", "test_inventory_changed"} & codes)
        self.assertNotEqual(report["status"], "checks_passed")  # no result of that run is evidence
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual((decision["unsafe"], decision["repairable"]), (False, True))
        self.assertEqual(decision["candidate_defects"],
                         [{"code": "checks_added_files", "paths": ["tests/test_written_by_run.py"],
                           "detail": self.issue(report, "checks_added_files")["detail"]}])
        self.assertIn("checks_added_files", CANDIDATE_DEFECT_ISSUES)
        self.assertNotIn("checks_added_files", FROZEN_INPUT_ISSUES)
        self.assertFalse(checks_accepted(report["plan"], report, True, {"status": "not_configured"}))

    def test_a_frozen_input_the_checks_changed_or_removed_stays_unsafe(self):
        (self.root / "tests/test_spare.py").write_text("SPARE = 1\n")  # a test of the original no check runs
        baseline = self.baseline()
        self.retire()
        for effect, codes in (("(root / 'tests/test_spare.py').write_text('SPARE = 2')", {"checks_modified_inputs"}),
                              ("(root / 'tests/test_spare.py').unlink()",
                               {"checks_modified_inputs", "test_inventory_changed"})):
            with self.subTest(effect=effect):
                (self.root / "tests/test_spare.py").write_text("SPARE = 1\n")
                self.candidate(effect)
                report = self.verify(baseline)
                self.assertLessEqual(codes, self.codes(report))
                self.assertNotIn("checks_added_files", self.codes(report))
                decision = classify_verification_failures(report["plan"], report)
                self.assertEqual((decision["unsafe"], decision["repairable"]), (True, False))

    def test_the_original_baseline_still_refuses_any_file_its_checks_wrote(self):
        self.candidate("(root / 'tests/test_written_by_run.py').write_text('')")
        baseline = self.baseline()
        self.assertIn("checks_modified_inputs", self.codes(baseline))
        self.assertNotIn("checks_added_files", self.codes(baseline))


class UnsafeEvidenceDecisionTests(unittest.TestCase):
    """B74 (2): evidence that saw frozen inputs change gives way to the saved accepted candidate."""
    PLAN = {"manifest": {"checks": [{"name": "v", "capabilities": ["core"]}]}, "selection": {"kept": ["core"]},
            "capabilities": [{"id": "core", "files": ["core.py"]}], "inventory": {"core.py": {}}}
    CONFIG = {"max_attempts": 5, "max_optimization_attempts": 3, "repair_policy": "bounded"}

    def report(self, code="checks_modified_inputs"):
        check = {"name": "v", "compare": "exit", "scope": "retained", "status": "passed",
                 "baseline": {"status": "passed", "exit_code": 0}, "current": {"status": "passed", "exit_code": 0}}
        return {"status": "unverified", "verification_scope": "full", "checks": [check],
                "issues": [{"code": code, "detail": "x", "paths": ["tests/test_core.py"]}],
                "budget_status": "met", "actual_size": {"complete": True, "target_met": True}}

    def decide(self, phase, accepted, report=None, **progress):
        progress = {"phase": phase, "author_attempts": 2, "optimization_attempts": 1, "accepted": accepted,
                    "verified_attempt": 2, "repair_attempts": 1, **progress}
        return execution._repair_decision(self.CONFIG, self.PLAN, report or self.report(), True, {"status": "passed"},
                                          2, progress=progress, time_left=True, tokens_left=True)

    def test_an_accepted_candidate_saved_is_restored_and_verified_again_before_delivery(self):
        for phase in ("task_optimization", "behavior_repair"):
            with self.subTest(phase=phase):
                decision = self.decide(phase, {"attempt": 1})
                # Before: no retry (next_action restore, retry false), so a fixed job delivered this one as failed.
                self.assertEqual((decision["retry"], decision["next_action"], decision["stop_reason"]),
                                 (True, "restore", "frozen_inputs_changed"))
                self.assertTrue(decision["unsafe"])
                self.assertIn(decision["stop_reason"], STOP_REASONS)
                self.assertIn(decision["stop_reason"], execution._STOP_TEXT)  # announced as any stop
        # A stop recorded before is the one that holds.
        decision = self.decide("behavior_repair", {"attempt": 1}, stop_reason="attempt_limit_reached")
        self.assertEqual((decision["next_action"], decision["stop_reason"]), ("restore", "attempt_limit_reached"))
        # Once restored, the restored candidate's verdict holds: delivered when its evidence is safe.
        safe = {**self.report(), "issues": [], "status": "checks_passed"}
        decision = self.decide("restore", {"attempt": 1}, safe, stop_reason="frozen_inputs_changed")
        self.assertEqual((decision["retry"], decision["next_action"], decision["reason"]),
                         (False, None, "frozen_inputs_changed"))

    def test_without_an_accepted_candidate_or_on_the_restored_one_nothing_is_delivered_on_it(self):
        for phase, saved in (("behavior_repair", None), ("restore", {"attempt": 1})):
            with self.subTest(phase=phase):
                decision = self.decide(phase, saved, stop_reason="frozen_inputs_changed" if saved else None)
                self.assertEqual((decision["retry"], decision["reason"], decision["stop_reason"]),
                                 (False, "frozen_evidence_changed", None))
                self.assertTrue(execution._delivery_failed(self.report(), True, {"status": "passed"}, decision))

    def test_a_file_the_checks_added_is_repaired_whatever_was_accepted(self):
        decision = self.decide("task_optimization", None, self.report("checks_added_files"))
        self.assertEqual((decision["unsafe"], decision["retry"], decision["next_action"], decision["reason"]),
                         (False, True, "behavior_repair", "retrying_failed_checks"))
        self.assertEqual(decision["candidate_defects"],
                         [{"code": "checks_added_files", "paths": ["tests/test_core.py"], "detail": "x"}])


class BaselineReasonsTests(unittest.TestCase):
    """B15: what keeps the original baseline from being ready is said in the delivery gap."""
    PLAN = {"manifest": {"checks": [{"name": name, "capabilities": ["core"]} for name in
                                    ("failing", "flaky", "unstable", "excluded", "slow", "fine")]},
            "selection": {"kept": ["core"]}}

    def test_the_gap_names_the_checks_that_left_the_baseline_unverified_by_alias_and_why(self):
        results = [{"name": "failing", "status": "failed", "exit_code": 1},
                   {"name": "flaky", "status": "passed", "exit_code": 0, "stability": {"exit_stable": False}},
                   {"name": "unstable", "status": "passed", "exit_code": 0},
                   {"name": "excluded", "status": "not_run", "exit_code": None, "reason": check_executor.EXCLUDED},
                   {"name": "slow", "status": "timed_out", "exit_code": None},
                   {"name": "fine", "status": "passed", "exit_code": 0}]
        issues = [{"code": "preexisting_failure", "checks": [name]} for name in ("failing", "excluded", "slow")] + [
            {"code": "flaky_baseline_check", "checks": ["flaky"]}, {"code": "unstable_baseline_output", "checks": ["unstable"]},
            {"code": "environment_changed_during_checks", "detail": "x"}]
        baseline = {"verification_status": "unverified", "checks": results, "issues": issues}
        named, others = acceptance._baseline_reasons(self.PLAN, baseline)
        self.assertEqual(named, {"excluded_cannot_run_here": ["check-4"], "failed_on_original": ["check-1"],
                                 "flaky_on_original": ["check-2"], "original_baseline_not_passed": ["check-5"],
                                 "unstable_output_on_original": ["check-3"]})
        self.assertEqual(others, ["environment_changed_during_checks"])
        self.assertEqual(acceptance._baseline_reasons(self.PLAN, {"verification_status": "ready", "issues": []}), ({}, []))


class OriginalFailureDeliveryTests(contracted.NextJob):
    """B15: a check the original fails is no criterion, and caps delivery at completed_with_gaps, saying so."""
    save = accepted.NextJob.save
    journal_op = accepted.NextJob.journal_op
    select = accepted.NextJob.select
    compare = contracted.RefreezeTests.compare
    gaps = contracted.RefreezeTests.gaps

    def test_the_delivery_gap_says_which_original_check_failed_and_delivery_is_at_most_with_gaps(self):
        config = self.frozen()
        candidate = self.save(config, fixture.GOOD)
        failing = {"reason": "The owner's stricter observation", "checks": [{
            "name": "strict-contract", "capabilities": ["core"], "compare": "exit",
            "argv": [sys.executable, "-c", "raise SystemExit(1)"]}]}
        contract.grant(config, failing, expected_revision="initial")  # job-authorize's records, in this process
        from nanolize import job_runner
        config = job_runner.configured(config)
        self.assertEqual(invoke(config, "capture_baseline")["executed_checks"], 3)
        self.compare(config)
        self.journal_op(config, "check_installation", "installation", accepted.INSTALLED)
        self.select(config, candidate)
        self.assertEqual(self.gaps(config, "behavior"), ("passed", {}))
        outcome, gaps = self.gaps(config, "delivery")
        # Before: baseline "unverified" and nothing else; the acceptance docstring said such a check was no gap.
        self.assertEqual(gaps["original_coverage_incomplete"]["baseline"], "unverified")
        self.assertEqual(gaps["original_coverage_incomplete"]["baseline_checks"], {"failed_on_original": ["check-3"]})
        self.assertFalse(gaps["original_coverage_incomplete"]["failed"])
        delivered = invoke(config, "deliver", {"reason": "Every check that is a criterion passed"})
        self.assertEqual(delivered["outcome"], "completed_with_gaps")
        self.assertIn("original_coverage_incomplete", delivered["gaps"])
        # The controller is told so before it delivers.
        self.assertIn("delivers at most completed_with_gaps", prompts.text("controller.guide"))


class ExcludedInstallationTests(unittest.TestCase):
    """N5: installation checks and preparation recipes excluded as unrunnable here did not run."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    GPU_STEP = {"name": "gpu-smoke", "argv": ["{python}", "-I", "-c", "pass"], "gpus": 1}
    STEP = {"name": "plain-smoke", "argv": ["{python}", "-I", "-c", "pass"]}
    GPU_RECIPE = {"name": "gpu-recipe", "argv": [sys.executable, "-c", "pass"], "gpus": 1}

    def absent(self):
        """This machine has no GPU."""
        absent = patch.object(check_executor, "gpu_here", return_value=False)
        absent.start()
        self.addCleanup(absent.stop)

    def test_the_gate_names_installation_checks_and_preparation_recipes_that_cannot_run_here(self):
        self.absent()
        config = {"job_dir": str(self.base / "job"), "manifest": {"checks": [{"name": "plain", "argv": ["x"]}]},
                  "installation_checks": [self.STEP, self.GPU_STEP], "prepare_checks": [self.GPU_RECIPE],
                  "check_executor": {"kind": "local"}}
        (self.base / "job").mkdir()
        # Before: only the manifest's and the owner's delivery checks were asked about.
        self.assertEqual(check_executor.unrunnable(config), ["gpu-smoke", "gpu-recipe"])
        self.assertEqual(check_executor.unrunnable_kinds(config), {"installation": ["gpu-smoke"],
                                                                   "preparation": ["gpu-recipe"]})
        # They run on this machine whatever kind of compute node runs the other checks: nothing is resolved for them.
        with patch.object(check_executor, "resolved", side_effect=AssertionError("resolved")):
            self.assertEqual(check_executor.unrunnable({**config, "check_executor": {"kind": "slurm"}}),
                             ["gpu-smoke", "gpu-recipe"])
        (self.base / "job" / "public.json").write_text(json.dumps({"status": "queued", "events": []}))
        with self.assertRaises(execution.ChecksUnrunnable) as stopped:
            execution._unrunnable_gate(config)
        self.assertEqual(stopped.exception.kinds, ["installation", "preparation"])
        found = json.loads((self.base / "job" / execution.UNRUNNABLE).read_text())
        self.assertEqual((found["checks"], found["kinds"]), (["gpu-smoke", "gpu-recipe"],
                                                             {"installation": 1, "preparation": 1}))

    def test_an_excluded_installation_step_is_not_run_a_gap_and_no_failure_or_repair(self):
        self.absent()
        self.write_runner()
        controller = self.controller(installation_checks=[self.GPU_STEP, self.STEP])
        job, config = self.direct_job(controller)
        with self.assertRaises(execution.ChecksUnrunnable):
            execution._pipeline(config)
        config = {**config, "exclude_unrunnable_checks": True}  # what a resume with exclude_unrunnable saves
        execution._save(self.private(job, "config.json"), config)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        # Before: the gate did not ask about it; once excluded, its row said not_run, the step after it did not
        # run, the installation failed (0 of 2) and so did the job, a failure delivery repair would be asked for.
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 1)
        installation = json.loads(self.private(job, "attempts/1/installation.json").read_text())
        self.assertEqual([(row["name"], row["status"], row.get("reason")) for row in installation["results"]],
                         [("gpu-smoke", "not_run", check_executor.EXCLUDED), ("plain-smoke", "passed", None)])
        self.assertEqual(installation["status"], "not_run")
        self.assertEqual(result["result"]["installation"]["status"], "not_run")
        self.assertIn("installation checks not run: 1 the owner excluded", result["result"]["summary"])
        repair = json.loads(self.private(job, "attempts/1/repair.json").read_text())
        self.assertEqual((repair["retry"], repair["next_action"], repair["behavior_accepted"]), (False, None, True))

    def test_acceptance_lists_the_steps_not_run_with_the_reason(self):
        installation = {"status": "not_run", "results": [
            {"name": "gpu-smoke", "status": "not_run", "exit_code": None, "reason": check_executor.EXCLUDED},
            {"name": "plain-smoke", "status": "passed", "exit_code": 0}]}
        plan = {"manifest": {"checks": [{"name": "core", "capabilities": ["core"], "compare": "exit"}]},
                "selection": {"kept": ["core"]}}
        check = {"name": "core", "compare": "exit", "scope": "retained", "status": "passed",
                 "baseline": {"status": "passed", "exit_code": 0}, "current": {"status": "passed", "exit_code": 0}}
        report = {"status": "checks_passed", "verification_scope": "full", "checks": [check], "issues": [],
                  "budget_status": "met", "actual_size": {"complete": True, "target_met": True}}
        config = {"job_dir": str(self.base), "installation_checks": [self.GPU_STEP, self.STEP]}
        evidence = dict(binding={"candidate": "candidate-1"}, verification=report, checks=None,
                        installation=installation, coverage={"outcome": "ready"},
                        baseline={"verification_status": "ready"}, selected="candidate-1", unstable=[])
        delivery = acceptance.evaluate_acceptance(config, plan, "delivery", **evidence)
        # Not closable since the owner's decision 24 (implementation plan): no run here runs the excluded step.
        self.assertEqual(delivery["details"]["installation_not_passed"],
                         {"failed": False, "status": "not_run", "failed_checks": [], "not_run": ["installation-1"],
                          "reason": check_executor.EXCLUDED, "closable": False})
        self.assertNotIn("installation_not_passed", acceptance.evaluate_acceptance(config, plan, "behavior",
                                                                                    **evidence)["gaps"])
        self.assertTrue(checks_accepted(plan, report, True, installation))
        self.assertFalse(delivery["failed"])
        self.assertEqual(acceptance.delivery(config, delivery)["outcome"], "completed_with_gaps")

    def test_an_installation_runs_on_past_an_excluded_step_and_only_a_real_failure_fails_it(self):
        root = self.base / "tree"
        root.mkdir()
        (root / "core.py").write_text("VALUE = 1\n")
        failing = {"name": "broken", "argv": ["{python}", "-I", "-c", "raise SystemExit(3)"]}
        with patch.object(check_executor, "excluded", side_effect=lambda check: bool(check.get("gpus"))):
            ran = workflow.check_installation(root, [self.GPU_STEP, self.STEP], allow_execution=True)
            broken = workflow.check_installation(root, [self.GPU_STEP, failing, self.STEP], allow_execution=True)
        self.assertEqual((ran["status"], [row["status"] for row in ran["results"]]), ("not_run", ["not_run", "passed"]))
        self.assertEqual((broken["status"], [row["status"] for row in broken["results"]]),
                         ("failed", ["not_run", "failed", "not_run"]))
        self.assertEqual(broken["results"][2]["reason"], "previous_installation_step_failed")

    def test_an_excluded_preparation_recipe_is_no_failed_preparation(self):
        root = self.base / "tree"
        root.mkdir()
        recipe = {"name": "plain-recipe", "argv": [sys.executable, "-c", "pass"]}
        with patch.object(check_executor, "excluded", side_effect=lambda check: bool(check.get("gpus"))):
            # Before: False, and a fixed job failed its preparation ("An owner preparation check did not pass").
            self.assertTrue(execution._checks_phase(root, [self.GPU_RECIPE, recipe], {}, self.base / "preparation.json"))
        saved = json.loads((self.base / "preparation.json").read_text())
        self.assertEqual(([row["status"] for row in saved["results"]], saved["all_passed"]), (["not_run", "passed"], True))


class ExcludedPauseTests(unittest.TestCase):
    """N5: the pause says how each kind of check the owner would exclude is reported."""
    synthetic_worker = control.ExecutionControlTests.synthetic_worker

    def test_the_pause_says_how_each_kind_the_job_has_is_reported(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        directory = self.synthetic_worker()
        stopped = execution.ChecksUnrunnable("2 of this job's checks need a GPU and none can be used: its checks run "
                                             "on this machine (configured), which has no GPU")
        stopped.kinds = ["delivery", "installation"]
        with patch.object(execution, "_pipeline", side_effect=stopped), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        message = json.loads((directory / "public.json").read_text())["events"][-1]["message"]
        # Before: "the job then runs without them and lists them as no criteria", also of delivery checks.
        for expected in (execution.EXCLUDED_REPORTED["delivery"], execution.EXCLUDED_REPORTED["installation"],
                         "none of them is a failure or repaired"):
            self.assertIn(expected, message)
        self.assertNotIn(execution.EXCLUDED_REPORTED["behavior"], message)


class ExcludedInstallationFeedbackTests(unittest.TestCase):
    """N5 follow-ups: an installation that did not run (its steps excluded where they cannot run) is a
    gap, nothing an author repairs."""

    def test_a_repair_is_no_delivery_repair_for_an_installation_that_did_not_run(self):
        from types import SimpleNamespace
        from nanolize.job_tools import authoring
        ctx = SimpleNamespace(bound={"verification": {"checks": []}, "checks": None,
                                     "installation": {"status": "not_run"}, "performance": None},
                              read=lambda name: {}, config={})  # a job that does not judge performance
        with patch.object(authoring, "classify_verification_failures", return_value={"repairable": []}):
            self.assertEqual(authoring.role_mode(ctx, "repair"), "behavior_repair")  # before: delivery_repair
            ctx.bound["installation"] = {"status": "failed"}
            self.assertEqual(authoring.role_mode(ctx, "repair"), "delivery_repair")

    def test_an_excluded_installation_step_is_no_obligation_of_the_authors(self):
        import test_assertion_feedback as feedback
        from nanolize import code_size, rewrite
        case = feedback.FeedbackTests("feedback")
        case.setUp()
        plan = {**case.plan, "baseline": {"total_tokens": 1000}, "source_budget": {
            "metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
            "tokenizer": code_size.TOKENIZER, "estimate_only": True}}
        installation = {"status": "failed", "checks": [{"name": "gpu-smoke"}, {"name": "plain-smoke"}],
                        "results": [{"name": "gpu-smoke", "status": "not_run", "reason": "excluded_cannot_run_here"},
                                    {"name": "plain-smoke", "status": "failed", "exit_code": 1}]}
        told = rewrite.safe_feedback(plan, case.report, 0, False, installation, errors=False)
        # Before: the excluded step was listed too, as installation-1.
        self.assertEqual([item["id"] for item in told["installation_obligations"]], ["installation-2"])


if __name__ == "__main__":
    unittest.main()
