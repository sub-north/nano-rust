# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller job's delivery may claim, and what may change a delivered job (final review, fix
track I), on real jobs through job_tools.invoke:

- the unstable-observation gap survives calls that change nothing a verdict depends on (the same
  checks saved again as another contract, a preparation that runs no recipe);
- an original baseline the job's own seal calls unusable (strict leaf validation) is a delivery
  gap, so such a job never delivers "succeeded" or pushes;
- a delivered job runs only queries and cancel_operation, also a call queued behind a background
  delivery;
- an authorization that reopens a delivered job moves that delivery's private copy record and
  failure record into its delivery_record, and the next delivery makes its own;
- save_contract names its contract in the journal before it seals the head that names it, so a
  worker killed in between leaves a resumable job.
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from test_next_acceptance import INSTALLED, NextJob, read

from nanolize import execution, job_debug, job_tools
from nanolize.job_tools import DELIVERED, Context, acceptance, catalog, contract, freeze, invoke, ledger, read_state
from nanolize.strategies import advice
from check_scenes import beside_the_tree

UNSTABLE = "unstable_observations"
PASS = [sys.executable, "-c", "pass"]
NEW_CHECK = {"reason": "One more observation", "checks": [{
    "name": "core-extra-exit", "capabilities": ["core"], "compare": "exit", "argv": PASS}]}


class DeliveryIntegrityTests(NextJob, unittest.TestCase):

    def flaky(self):
        """An owner delivery check that fails on its first run and passes on every later one."""
        counter = self.base / "flaky-count"
        code = ("import pathlib, sys; p = pathlib.Path(%r); n = int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(n + 1)); sys.exit(1 if n == 0 else 0)") % str(counter)
        return [{"name": "smoke", "argv": [sys.executable, "-c", code]}]

    def behavior(self, config):
        """The behavior acceptance of the current candidate after a full comparison bound to it."""
        self.compare(config)
        return invoke(config, "evaluate_acceptance", {"profile": "behavior"})

    def revisions(self, config):
        return ledger.revisions(read_state(config).checkpoint["progress"])

    # The unstable rule

    def test_a_check_that_failed_stays_unstable_when_the_same_checks_are_saved_again_as_another_contract(self):
        beside_the_tree(self)
        _, config = self.job(candidate_checks=self.flaky())
        self.save(config, fixture.GOOD)
        self.assertEqual(invoke(config, "run_checks")["outcome"], "failed")
        # The ordinary flow: a diagnostic selection, then every check again, under new contract ids.
        self.assertEqual(invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})["checks"],
                         ["check-1"])
        whole = invoke(config, "save_contract", {"reason": "Every check again"})
        self.assertEqual((whole["outcome"], whole["checks"]), ("saved", None))
        self.assertEqual(ledger.binding(read_state(config))["contract"], whole["contract"])
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        self.assertEqual(invoke(config, "run_checks")["outcome"], "passed")
        report = self.behavior(config)
        self.assertEqual((report["outcome"], report["gaps"]), ("incomplete", [UNSTABLE]))
        unstable = report["details"][UNSTABLE]["checks"]
        self.assertEqual([(item["id"], len(item["failed"]), len(item["passed"])) for item in unstable],
                         [("candidate-check-1", 1, 1)])

    def test_a_preparation_that_runs_no_recipe_is_blocked_and_leaves_the_unstable_gap(self):
        beside_the_tree(self)
        _, config = self.job(candidate_checks=self.flaky())  # the owner configured no preparation recipe
        self.save(config, fixture.GOOD)
        self.assertEqual(invoke(config, "run_checks")["outcome"], "failed")
        for target in ("candidate", "original"):
            refused = invoke(config, "prepare_environment", {"target": target})
            self.assertEqual(refused["outcome"], "blocked")
            self.assertIn("No preparation recipe to run", refused["reason"])
        self.assertEqual(self.revisions(config), {"environment_revision": 0, "original_environment_revision": 0})
        self.assertEqual(ledger.index(read_state(config).history)[-1]["kind"], "checks")  # no preparation record
        self.assertEqual(invoke(config, "run_checks")["outcome"], "passed")
        self.assertEqual(self.behavior(config)["gaps"], [UNSTABLE])

    def test_naming_no_recipe_runs_nothing_while_a_real_preparation_still_makes_a_new_environment(self):
        beside_the_tree(self)
        marker = self.base / "recipe-ran"
        recipe = {"name": "build-local", "argv": [sys.executable, "-c", "import pathlib, sys; "
                                                  "pathlib.Path(sys.argv[1]).write_text('ran')", str(marker)]}
        _, config = self.job(candidate_checks=self.flaky(), prepare_checks=[recipe])
        self.save(config, fixture.GOOD)
        self.assertEqual(invoke(config, "run_checks")["outcome"], "failed")
        # The freeze has run the recipe once already, in the tree of its scope baseline (the selection removes a
        # capability that owns source); what is asked here is whether this call runs it.
        marker.unlink(missing_ok=True)
        refused = invoke(config, "prepare_environment", {"target": "candidate", "check_names": []})
        self.assertEqual(refused["outcome"], "blocked")
        self.assertFalse(marker.exists())
        self.assertEqual(self.revisions(config)["environment_revision"], 0)
        # A preparation that ran a recipe may have changed what the checks see: its verdicts are new.
        prepared = invoke(config, "prepare_environment", {"target": "candidate"})
        self.assertEqual((prepared["outcome"], prepared["environment_revision"], marker.exists()), ("passed", 1, True))
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        self.assertEqual(invoke(config, "run_checks")["outcome"], "passed")
        self.assertEqual(self.behavior(config)["gaps"], [])

    # An unusable original baseline

    def test_a_strict_leaf_coverage_block_on_the_original_baseline_is_a_delivery_gap_and_nothing_is_pushed(self):
        remote = self.remote()
        # The only check of the selected leaf prints ok whatever core does: no knockout of core kills it.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core; print('ok')"]
        self.manifest["checks"][0]["inputs"] = []
        policy = {"strict": True, "design": False, "repetitions": 2, "budget_seconds": 300}
        controller, config = self.job(check_validation=policy, publish_remote="nanolize")
        job_dir = Path(config["job_dir"])
        sealed = next(op for op in read_state(config).history if op["tool"] == "seal_contract")["result"]
        self.assertEqual((sealed["baseline"], sealed["problems"]),
                         ("unusable", ["Selected leaves have no valid test: core"]))
        self.assertEqual(read(job_dir / "baseline-result.json")["verification_status"], "ready")  # captured fine
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        self.select(config, candidate)
        report = invoke(config, "evaluate_acceptance")
        # Two gaps, of one cause: the baseline is no oracle for the leaf, and the ledger does not call the
        # leaf verified by a check that passed with the leaf knocked out (its coverage obligation stays
        # open beside the check that passed: partial).
        self.assertEqual((report["outcome"], report["gaps"], report["failed"]),
                         ("incomplete", ["original_coverage_incomplete", "behavior_obligations_incomplete"], False))
        counts = report["details"]["behavior_obligations_incomplete"]["capabilities"]
        self.assertEqual((counts["failed"], counts["unknown"]), (0, 0))  # nothing failed: evidence is missing
        self.assertGreaterEqual(counts["partial"], 1)  # the leaf, and what holds it
        # Not closable since the owner's decision 24 (implementation plan): no test is designed after the seal,
        # and a capture of the same original finds the same leaf without a valid test.
        self.assertEqual(report["details"]["original_coverage_incomplete"],
                         {"failed": False, "coverage": "ready", "baseline": "unusable", "issues": [],
                          "baseline_problems": ["Selected leaves have no valid test: core"], "closable": False})
        self.assertEqual(invoke(config, "evaluate_acceptance", {"profile": "behavior"})["gaps"], [])
        delivered = invoke(config, "deliver", {"reason": "Every gap is closed"})
        self.assertEqual((delivered["outcome"], delivered["gaps"], delivered["publication_status"]),
                         ("completed_with_gaps", ["original_coverage_incomplete", "behavior_obligations_incomplete"],
                          "blocked_verification_gaps"))
        self.assertEqual(self.refs(remote), [])
        self.assertEqual(controller.status(config["job_id"])["status"], "completed_with_gaps")

    # A delivered job

    def test_a_call_queued_behind_a_background_delivery_is_blocked_and_the_delivered_head_stays_sealed(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.select(config, candidate)
        started = invoke(config, "deliver", {"reason": "Deliver"}, background=True)
        self.assertEqual(started["outcome"], "running")
        # Chosen while the delivery ran (one batch): it waits for the operation, then finds the job delivered.
        refused = invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})
        self.assertEqual(refused, {"outcome": "blocked", "reason": DELIVERED})
        seal = read(job_dir / "checkpoint-seal.json")
        for name, params in (("select_candidate", {"candidate_id": candidate, "reason": "Again"}),
                             ("run_checks", {}), ("measure_code", {}), ("deliver", {"reason": "Again"})):
            self.assertEqual(invoke(config, name, params), {"outcome": "blocked", "reason": DELIVERED}, name)
        state = read_state(config)
        self.assertEqual({key: ledger.head(state.checkpoint["progress"])[key] for key in ("delivered", "contract")},
                         {"delivered": True, "contract": "initial"})
        self.assertEqual(read(job_dir / "checkpoint-seal.json"), seal)
        self.assertEqual([(op["tool"], op["status"]) for op in state.history if op["tool"] in ("deliver", "save_contract")],
                         [("deliver", "ok"), ("save_contract", "blocked"), ("deliver", "blocked")])
        # Queries still answer, and the catalog says why the rest is blocked.
        self.assertEqual(invoke(config, "get_run_state")["outcome"], "ok")
        self.assertEqual(invoke(config, "evaluate_acceptance")["outcome"], "incomplete")  # no installation
        blocked = {item["name"]: item["blocked"] for item in catalog(state)}
        self.assertEqual((blocked["save_contract"], blocked["get_run_state"], blocked["cancel_operation"]),
                         (DELIVERED, None, None))

    def test_a_reopened_job_delivers_its_own_copy_and_its_earlier_records_stay_only_in_its_delivery_record(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        first = self.save(config, fixture.BAD)
        self.assertEqual(self.compare(config)["status"], "regressed")
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        self.select(config, first)
        self.assertEqual(invoke(config, "deliver", {"reason": "The fewest failures"})["outcome"],
                         "delivered_with_failures")
        earlier = {key: read(job_dir / name) for key, name in contract.DELIVERY.items()}
        self.assertEqual(earlier["export"]["status"], "saved")
        reopened = job_debug.authorize(job_dir, NEW_CHECK, expected_revision="initial", allow_execution=True)
        record = ledger.get(job_dir, read_state(config).history, reopened["reopened"])
        self.assertEqual({key: record[key] for key in contract.DELIVERY}, earlier)
        self.assertEqual(record["status"], "delivered_with_failures")
        self.assertFalse(any((job_dir / name).exists() for name in contract.DELIVERY.values()))
        # As a resume's worker does: the job runs again, observes the new requirements and delivers again.
        execution._update_public(job_dir, lambda current: execution._with_event(
            current, "running", "Resumed.", "running", resume_available=False))
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        second = self.save(config, fixture.GOOD + "# the second candidate\n")
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        self.select(config, second)
        self.assertEqual(invoke(config, "deliver", {"reason": "Every gap is closed"})["outcome"], "succeeded")
        export = read(job_dir / "export.json")
        self.assertEqual(export["status"], "saved")
        self.assertNotEqual(export["path"], earlier["export"]["path"])
        self.assertIn("# the second candidate", (Path(export["path"]) / "core.py").read_text())
        self.assertFalse((job_dir / "unresolved-failures.json").exists())  # a succeeded delivery has none

    def test_an_authorization_killed_before_its_seal_leaves_the_delivery_and_its_records_as_they_were(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.BAD)
        self.compare(config)
        self.select(config, candidate)
        invoke(config, "deliver", {"reason": "The fewest failures"})
        kept = {name: (job_dir / name).read_bytes() for name in contract.DELIVERY.values()}

        def killed(*args, **kwargs):
            raise fixture.Crash("killed before the authorization's seal")
        with patch.object(contract, "_seal", killed), self.assertRaises(fixture.Crash):
            job_debug.authorize(job_dir, NEW_CHECK, expected_revision="initial", allow_execution=True)
        self.assertFalse(any((job_dir / name).exists() for name in contract.DELIVERY.values()))  # moved, unsealed
        contract.reconcile(job_dir)  # what recovery does first
        self.assertEqual({name: (job_dir / name).read_bytes() for name in contract.DELIVERY.values()}, kept)
        self.assertTrue(ledger.head(read_state(config).checkpoint["progress"])["delivered"])

    def test_a_delivery_that_is_not_delivered_with_failures_leaves_no_failure_record(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.select(config, candidate)
        # What an earlier delivery that was interrupted before its terminal record left behind.
        execution._save(job_dir / "unresolved-failures.json", {"total": 1, "failures": []})
        self.assertEqual(invoke(config, "deliver", {"reason": "Deliver"})["outcome"], "completed_with_gaps")
        self.assertFalse((job_dir / "unresolved-failures.json").exists())

    # The contract a state head names

    def test_a_worker_killed_after_save_contract_sealed_its_head_leaves_the_contract_named_and_the_job_resumable(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        real = job_tools._append

        def killed(directory, entry):
            if entry.get("kind") == "op" and entry.get("tool") == "save_contract":
                raise fixture.Crash("killed before the op line")
            return real(directory, entry)
        with patch.object(job_tools, "_append", killed), self.assertRaises(fixture.Crash):
            invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})
        execution._recover_checkpoint(config)  # what a resume does first
        job_tools.begin_session(job_dir, "resume")
        state = read_state(config)
        head = ledger.head(state.checkpoint["progress"])["contract"]
        named = [item for item in ledger.index(state.history) if item["id"] == head]
        self.assertEqual([(item["kind"], item["tool"]) for item in named], [("contract", "save_contract")])
        self.assertEqual(next(op["status"] for op in state.history if op["tool"] == "save_contract"), "interrupted")
        self.assertEqual(freeze._contract(state)[0]["checks"], ["check-1"])
        self.assertEqual([step["step"] for step in contract.pending(state)], ["capture_baseline"])
        # Without an agent the advice first goes back to the whole contract, whose re-freeze follows.
        self.assertEqual(advice.step(state).tool, "save_contract")
        self.assertTrue(acceptance.bound_evidence(Context(config, state, "owner"))[1]["diagnostic"])
        self.assertEqual(invoke(config, "save_contract", {"reason": "Every check again"})["outcome"], "saved")


if __name__ == "__main__":
    unittest.main()
