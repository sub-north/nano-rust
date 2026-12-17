# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of verification, acceptance and delivery: each test class names the defect it pins.

B06: which files a unittest run builds its tests from (the docstrings a runner without case reports
counts among its tests). B22: verdicts that changed
with the original's observation made the candidate unstable. B38, B65: audit_coverage and
evaluate_acceptance under a diagnostic contract, and what a query writes. B51: an owner delivery
check excluded as unrunnable here counted as failed. B44: a delivery offered the bundle of a
baseline it did not compare with. B50: the replay's copies lay where a compute node cannot see
them. B73: a delivery pushed before its long replay. B75: the replay judged a test by another
command's run of its file."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_tools as tools
import test_next_acceptance as accepted
import test_next_contract as contracted
import test_original_replay as replays
from nanolize import docstring_examples, verification
from nanolize.job_tools import acceptance, contract, invoke


class LoadedFilesTests(unittest.TestCase):
    """B06: which files a unittest run builds its tests from, read from its command and the tree."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        files = {"pkg/__init__.py": "", "pkg/core.py": "import os\n", "pkg/extra.py": "",
                 "tests/__init__.py": "", "tests/test_doc.py": "from .support import load_tests\n",
                 "tests/support.py": "import doctest\nimport pkg.core\n\ndef load_tests(loader, tests, ignore):\n"
                                     "    tests.addTests(doctest.DocTestSuite(pkg.core))\n    return tests\n",
                 "tests/test_table.py": "from pkg.core import os\n", "tests/check_other.py": "import pkg.extra\n",
                 "run_tests.py": "import unittest\n"}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def loaded(self, *arguments):
        return docstring_examples.loaded(self.root, [sys.executable, "-B", *arguments])

    def test_the_files_a_run_names_or_discovers_with_what_they_import(self):
        self.assertEqual(self.loaded("-m", "unittest", "tests.test_table"),
                         {"tests/test_table.py", "pkg/__init__.py", "pkg/core.py"})
        self.assertEqual(self.loaded("-m", "unittest", "-v", "./tests/test_table.py", "tests.check_other.Case.test_x"),
                         {"tests/test_table.py", "tests/check_other.py", "pkg/__init__.py", "pkg/core.py", "pkg/extra.py"})
        # A suite built by a module the test file imports is the run's too (and the package it imports it from).
        doc = {"tests/test_doc.py", "tests/__init__.py", "tests/support.py", "pkg/__init__.py", "pkg/core.py"}
        self.assertEqual(self.loaded("-m", "unittest", "tests.test_doc"), doc)
        self.assertEqual(docstring_examples.suites(self.root, self.loaded("-m", "unittest", "tests.test_doc")), ({"pkg.core"}, False))
        self.assertEqual(docstring_examples.suites(self.root, self.loaded("-m", "unittest", "tests.test_table")), (set(), False))
        # Discovery: the start directory's files that match the pattern, and its packages' __init__.
        everything = doc | {"tests/__init__.py", "tests/test_table.py"}
        self.assertEqual(self.loaded("-m", "unittest", "discover", "-s", "tests"), everything)
        self.assertEqual(self.loaded("-m", "unittest"), everything | {"pkg/__init__.py"})
        self.assertEqual(self.loaded("-m", "unittest", "discover", "-s", "tests", "-p", "check_*.py"),
                         {"tests/__init__.py", "tests/check_other.py", "pkg/__init__.py", "pkg/extra.py"})
        self.assertEqual(self.loaded("-munittest", "discover", "tests", "test_t*.py"),
                         {"tests/__init__.py", "tests/test_table.py", "pkg/__init__.py", "pkg/core.py"})
        # Any other runner loads what it loads: not read here, so every suite of the tree may be its.
        self.assertIsNone(self.loaded("run_tests.py"))
        self.assertIsNone(self.loaded("-m", "nose2", "tests.test_table"))
        self.assertIsNone(self.loaded("-m", "unittest", "discover", "-s", "/elsewhere"))


class OriginalObservationTests(unittest.TestCase):
    """B22: a comparison's verdict reads the candidate's run and what the original showed. One that changed
    because the original's observation changed (its environment prepared, a baseline captured again) is
    no unstable observation of the candidate; one that changed against the same observation still is."""
    A, B = "a" * 64, "b" * 64
    CHECKS = []  # no delivery checks of the owner

    def setUp(self):
        tools.MemoryTests.setUp(self)
        self.views = tools.MemoryTests.views.__get__(self)
        self.plan = {"manifest": {"checks": [{"name": "v", "capabilities": ["core"], "compare": "output"}]},
                     "selection": {"kept": ["core"]}}
        (self.job / "plan.json").write_text(json.dumps(self.plan))

    def binding(self, original_revision=0):
        return {**tools.binding(1), "environment_revision": 0, "environment": "e" * 64,
                "original_environment_revision": original_revision}

    def compare(self, original, current, original_revision=0, baseline="1" * 32):
        """A comparison of candidate 1 (always the same content) with an original that showed ``original``."""
        from nanolize.capability_verification import _compare
        from nanolize.job_tools import _append, ledger
        check = {**_compare({"name": "v", "compare": "output"}, original, current), "scope": "retained",
                 "capabilities": ["core"]}
        report = {"status": "checks_passed" if check["status"] == "passed" else "regressed", "verification_scope": "full",
                  "baseline_id": baseline, "checks": [check], "issues": []}
        _append(self.job, {**tools.op("compare_behavior"), "started_at": "t", "candidate": "candidate-1",
                           "artifacts": [ledger.put(self.job, "verification", report)],
                           "binding": self.binding(original_revision)})
        return report

    def unstable(self, original_revision):
        from nanolize.job_tools import read_journal
        history = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")
        return acceptance.unstable_observations(self.config, self.plan, history, self.binding(original_revision))

    def output(self, digest, status="passed", code=0):
        return {"status": status, "exit_code": code, "duration_seconds": 1, "stdout_sha256": digest, "stderr_sha256": self.A}

    def test_a_verdict_that_changed_with_the_originals_output_is_not_unstable(self):
        # Before: the candidate printed B. The unprepared original printed A (regressed); prepared and captured
        # again it printed B (passed). The same candidate was "unstable", a gap no author call can close.
        self.compare(self.output(self.A), self.output(self.B), 0, baseline="1" * 32)
        report = self.compare(self.output(self.B), self.output(self.B), 1, baseline="2" * 32)
        self.assertEqual(self.unstable(1), [])
        accepted = acceptance.evaluate_acceptance(
            self.config, self.plan, "behavior", binding=self.binding(1), verification=report, checks=None,
            installation=None, coverage=None, baseline=None, selected=None, unstable=self.unstable(1))
        self.assertEqual((accepted["outcome"], accepted["gaps"]), ("passed", []))
        self.assertFalse(self.views(1)["issues"][0]["unstable"])

    def test_a_check_the_original_failed_is_no_verdict_of_the_candidate(self):
        # Before: a check the original failed (no criterion) counted as passed, so the candidate that failed it
        # consistently was unstable once the prepared original passed it, and its issue "resolved".
        self.compare(self.output(self.A, "failed", 1), self.output(self.A, "failed", 1), 0)
        self.compare(self.output(self.A), self.output(self.A, "failed", 1), 1, baseline="2" * 32)
        self.assertEqual(self.unstable(1), [])
        issue, = self.views(1)["issues"]
        self.assertEqual((issue["unstable"], [item["status"] for item in issue["observations"]]), (False, ["failed"]))

    def test_a_verdict_that_changed_against_the_same_observation_is_unstable_whatever_was_captured_again(self):
        # Rerunning until it passes is never a pass: not after the same checks were captured again, under
        # another contract or after a preparation, while the original showed the same.
        self.compare(self.output(self.A), self.output(self.B), 0, baseline="1" * 32)
        self.compare(self.output(self.A), self.output(self.A), 1, baseline="2" * 32)
        unstable, = self.unstable(1)
        self.assertEqual((unstable["id"], unstable["failed"], unstable["passed"]), ("check-1", ["verification-1"], ["verification-2"]))
        self.assertTrue(self.views(1)["issues"][0]["unstable"])


class DiagnosticContractTests(contracted.NextJob):
    """B38, B65: the acceptance queries of a frozen controller job, before and under a diagnostic contract."""

    def test_the_coverage_audit_names_the_requirements_checks_under_a_diagnostic_contract(self):
        # Before: audit_coverage paired the plan in force (the selection: check-2 alone) with the readiness audit
        # of the requirements, so check-1 had no alias there: a KeyError that stopped the job.
        config = self.frozen()
        whole = invoke(config, "audit_coverage")
        self.assertEqual(whole["coverage"]["usable_checks"], ["check-1", "check-2"])
        self.assertEqual(invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})["outcome"],
                         "saved")
        self.assertEqual(invoke(config, "audit_coverage"), whole)

    def test_evaluating_acceptance_is_a_query_that_writes_no_plan(self):
        # Before: the first evaluate_acceptance of a job stored the reviewed contract's plan, a write by a call
        # that is registered as a query: it runs beside an operation, without its lock and without a start line.
        # (A controller job's seal stores and seals that plan itself now: the query must leave it as it is.)
        config = self.frozen()
        stored = contract.plan_path(self.job_dir, contract.INITIAL)

        def plans():
            return {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                    for path in sorted(stored.parent.glob("*"))} if stored.parent.is_dir() else {}
        before = plans()
        for profile in ("behavior", "delivery"):
            self.assertEqual(invoke(config, "evaluate_acceptance", {"profile": profile})["outcome"], "incomplete")
            self.assertEqual(plans(), before, profile)
        # Once a contract changed, the plan is stored and read as before.
        invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        self.assertTrue(stored.is_file())
        report = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
        self.assertEqual(report["details"]["original_retained_checks_not_passed"]["unverified"],
                         {"missing_result": ["check-1", "check-2"]})


class ExcludedOwnerCheckTests(contracted.NextJob):
    """B51: an owner delivery check that cannot be executed here, which its owner excluded, did not run."""
    GPU = {"name": "gpu-smoke", "argv": [sys.executable, "-c", "pass"], "gpus": 1, "compare": "exit", "timeout": 30}
    PASSING = {"name": "smoke", "argv": [sys.executable, "-c", "pass"], "compare": "exit", "timeout": 30}

    def setUp(self):
        super().setUp()
        from nanolize import check_executor
        absent = patch.object(check_executor, "gpu_here", return_value=False)
        absent.start()
        self.addCleanup(absent.stop)

    def test_the_gate_names_an_owner_delivery_check_that_cannot_run_here(self):
        # Before: only the manifest's checks were asked about, so the owner never learnt of this one.
        from nanolize import check_executor
        config = {"job_dir": str(self.base / "job"), "manifest": {"checks": [{"name": "plain", "argv": ["x"]}]},
                  "candidate_checks": [self.PASSING, self.GPU], "check_executor": {"kind": "local"}}
        (self.base / "job").mkdir()
        self.assertEqual(check_executor.unrunnable(config), ["gpu-smoke"])

    def test_an_excluded_delivery_check_is_not_run_a_gap_and_no_failure(self):
        # Before: its row said not_run (excluded_cannot_run_here), it ended the run of the checks after it, and
        # acceptance counted it among the failed delivery checks: the job delivered with failures, and a fixed
        # job repaired a check that never runs.
        config = self.frozen(candidate_checks=[self.GPU, self.PASSING])
        config = {**config, "exclude_unrunnable_checks": True}  # what the owner's resume saves
        ran = invoke(config, "run_checks")  # the owner's delivery checks alone (implementation plan S7)
        self.assertEqual((ran["outcome"], ran["checks"], ran.get("stopped_at")), ("inconclusive", 2, None))
        from nanolize.job_tools import ledger, read_state
        record = ledger.latest(read_state(config), "checks")[1]
        self.assertEqual([(row["name"], row["status"]) for row in record["results"]],
                         [("gpu-smoke", "not_run"), ("smoke", "passed")])
        self.assertIs(record["all_passed"], True)  # of the checks that ran: no delivery repair is due
        gap = invoke(config, "evaluate_acceptance")["details"]["owner_delivery_checks_not_passed"]
        # Since the owner's decision 24 (implementation plan): it says which check its owner excluded, and that no
        # tool closes it (no run here runs that check).
        self.assertEqual(gap, {"failed": False, "failed_checks": [], "not_run": ["candidate-check-1"],
                               "excluded": ["candidate-check-1"], "closable": False})
        stopped = invoke(config, "run_checks", {"stop_at_first_failure": True})  # the fixed pipeline's way
        self.assertEqual((stopped["checks"], stopped.get("stopped_at")), (2, None))  # delivery checks alone (S7)
        # A fixed job's delivery of such a candidate: no success while one of its delivery checks did not run.
        from nanolize.job_tools import deliver
        self.assertEqual(deliver._excluded_checks(record), ["gpu-smoke"])
        self.assertEqual(deliver._excluded_checks({"results": [{"name": "smoke", "status": "passed"}]}), [])


class NoGpuOwnerCheckTests(contracted.NextJob):
    """G4: an owner delivery check whose batch got no GPU on a compute node did not run. It is what a check
    its owner excluded is: no pass, no failure, nothing an author repairs, a gap of the delivery."""
    GPU, PASSING = ExcludedOwnerCheckTests.GPU, ExcludedOwnerCheckTests.PASSING

    def starved(self):
        """The job's checks run on a compute node whose scheduler gives no GPU: of a run of the owner's
        checks, those that declare GPUs did not run (check_executor.SlurmExecutor.call) and the others ran."""
        from nanolize import check_executor, verification

        class Remote:
            settings = {}

            def call(self, function, seconds, **arguments):
                assert function == "run_each", function
                return [check_executor.no_gpu(check) if check.get("gpus")
                        else verification._run_check(Path(arguments["root"]), check) for check in arguments["checks"]]
        return patch.object(check_executor, "remote", return_value=Remote())

    def test_a_delivery_check_whose_batch_got_no_gpu_is_not_run_a_gap_and_no_failure(self):
        # Before: the batch that held it was a compute node that cannot be used, and the job paused. Had its
        # row only said not_run, acceptance would have counted it among the failed delivery checks, a gap a
        # repair is asked for, and a fixed job would have repaired a check that never ran.
        from nanolize.job_tools import deliver, ledger, read_state
        config = self.frozen(candidate_checks=[self.GPU, self.PASSING])
        with self.starved():
            ran = invoke(config, "run_checks")  # the owner's delivery checks alone
        self.assertEqual((ran["outcome"], ran["checks"], ran.get("stopped_at")), ("inconclusive", 2, None))
        record = ledger.latest(read_state(config), "checks")[1]
        self.assertEqual([(row["name"], row["status"], row.get("reason")) for row in record["results"]],
                         [("gpu-smoke", "not_run", "no_gpu_within_wait_limit"), ("smoke", "passed", None)])
        self.assertIs(record["all_passed"], True)  # of the checks that ran: no delivery repair is due
        report = invoke(config, "evaluate_acceptance")
        # It names the check and why it did not run, is no failure, and no tool closes it: the job delivers
        # with the gap, and does not send the batch again and again.
        self.assertEqual(report["details"]["owner_delivery_checks_not_passed"],
                         {"failed": False, "failed_checks": [], "not_run": ["candidate-check-1"],
                          "no_gpu": ["candidate-check-1"], "closable": False})
        self.assertIn({"gap": "owner_delivery_checks_not_passed", "failed": False, "closable": False,
                       "no_gpu": ["candidate-check-1"]}, deliver.held_gaps(report))
        with self.starved():
            stopped = invoke(config, "run_checks", {"stop_at_first_failure": True})  # the fixed pipeline's way
        self.assertEqual((stopped["checks"], stopped.get("stopped_at")), (2, None))
        # A fixed job's delivery of such a candidate: no success while one of its delivery checks did not run.
        self.assertEqual((deliver._no_gpu_checks(record), deliver._excluded_checks(record)), (["gpu-smoke"], []))
        self.assertEqual(deliver._no_gpu_checks({"results": [{"name": "smoke", "status": "passed"}]}), [])

    def test_a_delivery_check_that_fails_beside_one_that_got_no_gpu_is_still_a_failure_a_repair_may_close(self):
        from nanolize.job_tools import acceptance
        failing = {"name": "broken", "argv": [sys.executable, "-c", "raise SystemExit(3)"], "compare": "exit", "timeout": 30}
        config = self.frozen(candidate_checks=[self.GPU, failing])
        with self.starved():
            invoke(config, "run_checks")
        gap = invoke(config, "evaluate_acceptance")["details"]["owner_delivery_checks_not_passed"]
        self.assertEqual(gap, {"failed": True, "failed_checks": ["candidate-check-2"], "not_run": ["candidate-check-1"],
                               "no_gpu": ["candidate-check-1"], "closable": True})
        # The rule itself: only when nothing failed and every check that did not run is one no tool can run.
        closable = lambda **detail: acceptance.closable({}, "owner_delivery_checks_not_passed", detail)
        self.assertFalse(closable(failed_checks=[], not_run=["candidate-check-1", "candidate-check-2"],
                                  excluded=["candidate-check-1"], no_gpu=["candidate-check-2"]))
        self.assertTrue(closable(failed_checks=[], not_run=["candidate-check-1", "candidate-check-3"],
                                 no_gpu=["candidate-check-1"]))  # one of them did not run for another reason


class StarvedBaselineTests(contracted.NextJob):
    """Review F-1: checks that got no GPU are "not run" and the job goes on, where it can go on. A baseline
    in which they leave no check that passed, or no output check that passed, is one the gate refuses for
    good: the job failed in its freeze ("Not resumable") where, before checks went by need, the batch's
    error ended the capture and a pair's main job waited for its owner and captured again on a resume."""

    def started(self, *gpu_checks):
        """The fixture's job with its workspace made, as frozen() begins: an output check of the core and an
        exit check of the export, of which ``gpu_checks`` declare GPUs."""
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": contracted.PASS})
        for check in self.manifest["checks"]:
            if check["name"] in gpu_checks:
                check["gpus"] = 2
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": contracted.PASS,
                                                                               "owner_attends": True})
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        self.assertNotEqual(invoke(config, "create_workspace")["outcome"], "blocked")
        return config

    def starving(self):
        """The job's checks run on a compute node whose scheduler gives no GPU: the checks of a baseline
        that declare GPUs did not run (check_executor.SlurmExecutor.call), and the others ran there."""
        from nanolize import check_executor

        class Remote:
            settings = {}

            def batch_seconds(self, seconds, measured=None):
                return 3600

            def call(self, function, seconds, **arguments):
                if function != "_run_checks":
                    return None  # the matrix runs where the worker runs
                checks, plain = arguments["checks"], [check for check in arguments["checks"] if not check.get("gpus")]
                ran = iter(verification._run_checks_here(
                    Path(arguments["root"]), plain, arguments["inputs"], set(arguments.get("blocked") or ()),
                    repeat_output=arguments.get("repeat_output", False),
                    repeat_light=tuple(arguments["repeat_light"]) if arguments.get("repeat_light") else None,
                    timeouts=arguments.get("timeouts"), parallel=set(arguments.get("parallel") or ()),
                    probe_copies=arguments.get("probe_copies", False), expected=arguments.get("expected"))) if plain else iter(())
                return [check_executor.no_gpu(check) if check.get("gpus") else next(ran) for check in checks]
        return patch.object(check_executor, "remote", return_value=Remote())

    def test_a_capture_that_the_checks_without_gpus_leave_nothing_of_is_not_kept_and_raises_its_batchs_error(self):
        from nanolize import check_executor
        from nanolize.job_tools import ledger, read_state
        for gpu_checks, why in ((("core-contract", "export-check"), "no check passed"),
                                (("core-contract",), "the one output check is among them, and none passed")):
            with self.subTest(why):
                self.setUp()
                config = self.started(*gpu_checks)
                with self.starving(), self.assertRaises(check_executor.CheckExecutorUnavailable) as stopped:
                    invoke(config, "capture_baseline")
                # What ended the capture before checks went by need: a compute node that cannot be used, with
                # the cause a batch that did not get its GPUs has, and why the capture is not kept.
                self.assertEqual(stopped.exception.cause, check_executor.QUEUE_LIMIT)
                self.assertIn("did not run for want of GPUs (no_gpu_within_wait_limit)", str(stopped.exception))
                self.assertIn("so it is not kept", str(stopped.exception))
                # Nothing of it is kept: a resume captures again, and no gate ever reads such a baseline.
                self.assertEqual(ledger.latest(read_state(config), "baseline"), (None, None))
                self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")  # where its GPUs come

    def test_a_capture_that_still_has_what_a_candidate_is_judged_by_is_kept_with_those_checks_not_run(self):
        from nanolize.job_tools import ledger, read_state
        config = self.started("export-check")
        with self.starving():
            self.assertEqual(invoke(config, "capture_baseline")["outcome"], "unverified")  # kept, and it says what it lacks
        baseline = ledger.latest(read_state(config), "baseline")[1]
        self.assertEqual({row["name"]: (row["status"], row.get("reason")) for row in baseline["checks"]},
                         {"core-contract": ("passed", None), "export-check": ("not_run", "no_gpu_within_wait_limit")})

    def test_the_error_is_the_one_of_the_batch_that_got_no_gpus_with_what_it_asked_for(self):
        import test_check_executor as nodes
        from nanolize import check_executor
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", nodes.unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            (Path(directory) / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm",
                                                                            "confirmed": True, "node": nodes.HERE}))
            config = {"job_dir": directory, "check_executor": {"kind": "slurm", "keep_alive": 0}}
            clock = nodes.Clock()
            rows = check_executor.SlurmExecutor(config, command=nodes.NoGpus(), sleep=clock.sleep, clock=clock).call(
                "_run_checks", 60, root=directory, checks=[nodes.passing("train", gpus=12)], inputs={}, blocked=[], parallel=[])
            self.assertEqual([row["reason"] for row in rows], ["no_gpu_within_wait_limit"])
            error = check_executor.starved(config, 1)
        self.assertEqual((error.cause, error.asked), (check_executor.QUEUE_LIMIT, {"gpus": 12, "check": "train", "declared": 12}))
        self.assertIn("the batch did not start within 1200 s in the queue; without the 1 check that did not run", str(error))


class DeliveredBundleTests(contracted.NextJob):
    """B44: the verification bundle a delivery offers is of the baseline its comparison used."""
    save = accepted.NextJob.save
    journal_op = accepted.NextJob.journal_op
    select = accepted.NextJob.select
    compare = contracted.RefreezeTests.compare

    def test_a_delivery_after_a_new_baseline_does_not_offer_the_seals_bundle(self):
        # Before: the bundle exported when the contract was sealed was offered with every delivery. After an owner
        # authorization appended a check and the refreeze captured a new baseline, a CI run of that bundle would
        # verify the first contract, without the authorized check.
        from nanolize import job_runner
        config = self.frozen()
        sealed = json.loads((self.job_dir / "bundle-receipt.json").read_text())
        self.assertEqual(sealed["status"], "exported")
        candidate = self.save(config, fixture.GOOD)
        appended = {"reason": "Observe the export too", "checks": [{
            "name": "extra-contract", "capabilities": ["extra"], "compare": "exit", "argv": contracted.PASS}]}
        contract.grant(config, appended, expected_revision="initial")  # job-authorize's records, in this process
        config = job_runner.configured(config)
        self.assertEqual(invoke(config, "capture_baseline")["executed_checks"], 3)
        compared = self.compare(config)
        self.select(config, candidate)
        self.assertEqual(invoke(config, "deliver", {"reason": "Compared with the authorized checks"})["outcome"],
                         "completed_with_gaps")
        result = self.owner.status(config["job_id"])["result"]
        self.assertEqual(result["verification_bundle"], {"status": "stale"})
        self.assertNotIn(sealed["bundle_sha256"], json.dumps(result))
        # The bundle of the baseline a comparison used is offered as it was.
        from nanolize.job_tools import deliver, ledger, read_state
        report = ledger.get(self.job_dir, read_state(config).history, compared["artifact"])
        self.assertEqual(deliver._bundle(self.job_dir, {**report, "baseline_id": sealed["baseline_id"]}),
                         {"status": "exported", "bundle_sha256": sealed["bundle_sha256"]})


class ReplayPlaceTests(replays.Scene, unittest.TestCase):
    """B50: the replay's trees are where the job's checks can run them.

    This test came with flexible-tools-parallel, whose fix made the copies in the job's directory always
    (test_the_replay_runs_its_copies_in_the_jobs_directory). main had fixed the same failure another way
    (original_replay._scratch): the copies are in the job's directory only where the test files go to a
    compute node, and stay in this machine's temporary directory where they run here. The two rules
    cannot both hold and the merged code has main's, so the test now pins main's rule for the case it
    sets up, a job whose checks run on this machine. A node's case is main's own
    (test_original_replay.NodeReplayTests)."""
    RECOVER = False

    def test_the_replay_runs_its_copies_where_its_checks_run(self):
        # Before B50: a job whose checks run on a compute node sent every run to a folder of this machine's
        # temporary directory, where a node does not see it: each run failed, and the replay still said
        # completed, with nothing passed and nothing regressed. Here the checks run on this machine.
        import shutil
        job_dir = self.base / "job"
        shutil.copytree(self.root, job_dir / "original-worktree")
        roots, real = [], verification.run_each

        def run_each(root, checks, stop=None):
            roots.append(Path(root))
            return real(root, checks, stop)
        with patch.object(verification, "run_each", run_each):
            record = __import__("nanolize.original_replay", fromlist=["replay"]).replay(
                {"job_dir": str(job_dir)}, self.plan, job_dir, self.candidate, None)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["summary"]["public"]["regressed"], 1)
        self.assertEqual([root.name for root in roots], ["original", "candidate"])
        # Both in one folder of the replay's own, outside the job's directory (the branch's rule: inside it).
        self.assertEqual(len({root.parent for root in roots}), 1)
        self.assertTrue(roots[0].parent.name.startswith("nanolize-replay-"), roots)
        self.assertFalse(any(root.is_relative_to(job_dir) for root in roots), roots)
        self.assertFalse(any(root.exists() for root in roots))  # and they are gone once it ends
        self.assertEqual(sorted(path.name for path in job_dir.iterdir()), ["original-worktree"])


class InterruptedDeliveryTests(accepted.NextJob, unittest.TestCase):
    """B73: a delivery that is stopped while it replays the left-out tests has published nothing."""

    def test_a_delivery_stopped_during_the_replay_has_pushed_nothing(self):
        # Before: the result branch was pushed first, then the long replay ran, then the terminal record was
        # written: a cancel or a kill during the replay left a published branch and a job that is not delivered.
        from nanolize import execution
        from nanolize.job_tools import deliver, ledger, read_state
        remote = self.remote()
        controller, config = self.job(publish_remote="nanolize")
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.journal_op(config, "check_installation", "installation", accepted.INSTALLED)
        self.select(config, candidate)
        replayed = []

        def stopped(ctx, plan, result):
            replayed.append(self.refs(remote))
            raise execution.JobStopped("cancelled while replaying")
        with patch.object(deliver, "_replayed", stopped), self.assertRaises(execution.JobStopped):
            invoke(config, "deliver", {"reason": "Every gap is closed"})
        self.assertEqual((replayed, self.refs(remote)), ([[]], []))
        self.assertFalse(ledger.head(read_state(config).progress)["delivered"])
        # Delivered again, it publishes once it has replayed.
        published = invoke(config, "deliver", {"reason": "Every gap is closed"})
        self.assertEqual((published["outcome"], published["publication_status"]), ("succeeded", "published"))
        head = execution._text_git(Path(config["job_dir"]) / "worktree", "rev-parse", "HEAD")
        self.assertEqual(self.refs(remote), ["refs/heads/" + config["branch"] + " " + head])


class ReplayCommandsTests(replays.Scene, unittest.TestCase):
    """B75: two left-out checks run one test file with different commands (the whole file, and one test of it)."""
    RECOVER = False

    def arrange(self):
        self.manifest["checks"].append({"name": "limit test", "argv": [*replays.PYTEST, "tests/test_util.py::test_limit"],
                                        "env": {"PYTHONPATH": "."}, "capabilities": ["util"]})

    def test_a_test_whose_own_run_had_no_result_is_not_run_whatever_another_command_answered(self):
        # Before: whether a run on the delivered code answered was kept per file. The run of the whole file timed
        # out there and the run of test_limit alone answered, so every test only the whole file runs was
        # reported regressed: tests nothing ran on the delivered code.
        from nanolize import original_replay
        real = original_replay._side

        def whole_file_times_out(tree, runs, until=None):
            if Path(tree).name == "candidate" and runs and "tests/test_util.py" in runs[0][1]["argv"]:
                return [{"file": file, "status": "timed_out", "cases": None, "duration_seconds": 1} for file, _ in runs], {}
            return real(tree, runs, until)
        with patch.object(original_replay, "_side", whole_file_times_out):
            record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        whole, limit = record["checks"]
        self.assertEqual([(run["original"]["status"], run["candidate"]["status"]) for run in whole["files"] + limit["files"]],
                         [("passed", "timed_out"), ("passed", "failed")])
        for check in (whole, limit):
            verdicts = {key.split("::", 1)[1]: test["verdict"] for key, test in check["tests"].items()}
            # The one test the answering run ran: limit(99) is 9 on the delivered code. The others ran nowhere there.
            self.assertEqual(verdicts, {**dict.fromkeys(verdicts, "not_run"), "test_limit": "regressed"}, check["name"])
        self.assertEqual(record["summary"]["public"], {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 0, "regressed": 1})
