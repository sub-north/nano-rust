# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job whose original changed under its first baseline capture stops with a resume, not for good.

Field report (detectron2, checks on Slurm): 43 minutes into a job, ``OriginalChanged: The
original's inputs or environment changed during its baseline capture (environment)`` (the probe and
the baseline batch had landed on nodes of two CPU models). The job ended ``failed`` and a resume
was refused, ``ResumeUnavailable: This job's outcome is final``, although the error itself says
that the saved state is intact and the owner may resume. It was raised in the job's first freeze,
before the contract is sealed: without a checkpoint nothing offered a resume, and a new launch
would have begun the freeze again at create_workspace, which refuses an existing workspace.
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import test_next_contract as contracts
from nanolize import baseline_guard, execution, job_debug
from nanolize.job_tools import begin_session, freeze, invoke, read_state
from nanolize.strategies import advice

CHANGED = "The original's inputs or environment changed during its baseline capture (environment)"


class SettlementTests(unittest.TestCase):
    """How the worker records the stop, on a synthetic job (as test_job_paused's)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "job"
        self.directory.mkdir()

    def settle(self, error, *, checkpoint=False, worktree=True, strategy="controller"):
        config = {"job_dir": str(self.directory), "execution_authorized": True, "launch_generation": "d" * 32,
                  "launch_owner": "e" * 32 + "-" + "d" * 32, "created_epoch": time.time(), "job_timeout": 60,
                  "owner_profile": "fixture-owner", "active_lock": str(self.directory.parent / "synthetic.lock"),
                  "strategy": {"name": strategy}}
        execution._save(self.directory / "config.json", config)
        if checkpoint:
            execution._save(self.directory / "checkpoint.json", {})
        if worktree:  # its freeze created the workspace
            (self.directory / "worktree").mkdir(exist_ok=True)
        execution._save(self.directory / "public.json", {"job_id": "e" * 32, "status": "running", "events": []})
        with patch.object(execution, "_pipeline", side_effect=error), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(self.directory / "config.json"), 1)
        return json.loads((self.directory / "public.json").read_text())

    def test_a_freeze_that_did_not_stop_at_a_capture_it_can_run_again_ends_the_job_and_says_so(self):
        # Nothing here says that the stop was capture_baseline's or that the original is the sealed tree (a
        # synthetic job has neither a journal nor an original): what does is in ContinuedFreezeTests.
        record = self.settle(baseline_guard.OriginalChanged(CHANGED))
        self.assertEqual((record["status"], record["resume_available"]), ("failed", False))
        self.assertIn("nothing continues a job from there", record["error"])
        self.assertIn("Start a new run", record["error"])
        self.assertNotIn("Resume the job", record["error"])  # before: an offer in words that the record did not make

    def test_after_the_first_checkpoint_it_stays_a_failure_with_its_resume_and_says_what_happened(self):
        record = self.settle(baseline_guard.OriginalChanged(
            "The original's inputs or environment changed during the comparison (environment)"), checkpoint=True)
        self.assertEqual((record["status"], record["resume_available"]), ("failed", True))
        # Before: "The execution pipeline could not complete."
        self.assertIn("changed while this job observed it", record["error"])
        self.assertIn("Resume the job", record["error"])

    def test_what_else_stops_a_freeze_is_as_final_as_before(self):
        for error in (RuntimeError("a bug"), ValueError("An incomplete preparation has no resumable checkpoint")):
            with self.subTest(error=type(error).__name__):
                record = self.settle(error)
                self.assertEqual((record["status"], record["resume_available"]), ("failed", False))
        # A fixed job freezes in one shared worktree whose baseline no guard captures again.
        record = self.settle(baseline_guard.OriginalChanged(CHANGED), strategy="fixed")
        self.assertEqual((record["status"], record["resume_available"]), ("failed", False))

    def test_a_cancelled_job_is_cancelled_whatever_stopped_its_capture(self):
        execution._save(self.directory / "cancel.json", {"requested_at": "now"})
        self.assertEqual(self.settle(baseline_guard.OriginalChanged(CHANGED))["status"], "cancelled")


class ContinuedFreezeTests(contracts.NextJob):
    """A real controller job, its freeze run step by step in this process (no worker)."""

    def started(self):
        self.manifest = {**self.manifest, "untested_capabilities": "drop"}  # (SETTLED, below)
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": contracts.PASS})
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        return config

    def step(self, config):
        """The step a launch of the job takes next."""
        return advice.step(read_state(config)).tool

    def take(self, config, tool):
        """Take the step a launch of the job takes next, which is ``tool``, as the launch would (with the
        step's own parameters: the capture that follows what the job settled is a forced one)."""
        step = advice.step(read_state(config))
        self.assertEqual(step.tool, tool)
        self.assertNotEqual(invoke(config, tool, step.params)["outcome"], "blocked", tool)

    # What a freeze takes between its baseline and its seal in this project, whose capability extra has no
    # check: the job leaves it out (the owner's policy for what cannot be verified here, which the manifest
    # states: drop; settle_untested) and captures the baseline of the plan without it. (A manifest that states
    # no policy has the job keep it as the original's instead.)
    SETTLED = ("settle_untested", "capture_baseline")

    def test_a_resumed_job_continues_its_freeze_at_the_baseline_capture(self):
        config = self.started()
        self.assertEqual(self.step(config), "create_workspace")
        self.assertNotEqual(invoke(config, "create_workspace")["outcome"], "blocked")
        # The job has no leaf test policy: its freeze does not take the test design (plan S6).
        self.assertEqual(self.step(config), "capture_baseline")
        with patch.object(baseline_guard, "unchanged", side_effect=baseline_guard.OriginalChanged(CHANGED)), \
                self.assertRaises(baseline_guard.OriginalChanged):
            invoke(config, "capture_baseline")
        self.assertFalse(execution._has_checkpoint(self.job_dir))
        begin_session(self.job_dir, "start")  # the resumed job's worker (job_runner.run)
        # Before: create_workspace again, which refuses "An incomplete preparation has no resumable checkpoint".
        self.assertEqual(self.step(config), "capture_baseline")
        for tool in ("capture_baseline", *self.SETTLED, "seal_contract"):
            self.take(config, tool)
        self.assertTrue(execution._has_checkpoint(self.job_dir))
        execution._validate_checkpoint(config)
        self.assertEqual(invoke(config, "create_workspace")["outcome"], "blocked")  # a freeze step still runs once

    def test_a_job_that_has_not_stopped_takes_its_freeze_steps_once_and_in_order_as_before(self):
        config = self.started()
        self.assertEqual(invoke(config, "capture_baseline")["reason"], "Run create_workspace first")
        *before, seal = freeze.order(config)
        for tool in (*before, *self.SETTLED, seal):
            self.take(config, tool)
        self.assertEqual(invoke(config, "design_leaf_tests")["reason"], "The job's contract is already frozen")

    def launch(self, config, pipeline):
        """One launch of the job: its worker, with ``pipeline`` in the place of the job's steps (it calls the
        real tools). Returns the record the worker left."""
        with patch.object(execution, "_pipeline", side_effect=pipeline), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            saved = {**config, "launch_generation": "d" * 32, "launch_owner": config["job_id"] + "-" + "d" * 32}
            execution._save(self.job_dir / "config.json", saved)
            self.assertEqual(execution._worker(self.job_dir / "config.json"), 1)
        execution._save(self.job_dir / "config.json", config)  # no backend launched this fixture's worker
        return self.owner.status(self.job["job_id"])

    def until_the_capture(self, config, changed=CHANGED):
        """The freeze up to a baseline capture under which the original's environment changed."""
        invoke(config, "create_workspace")
        with patch.object(baseline_guard, "unchanged", side_effect=baseline_guard.OriginalChanged(changed)):
            invoke(config, "capture_baseline")

    def resume(self):
        with patch.object(self.owner, "_start", return_value=None) as started:
            self.owner.resume(self.job["job_id"])
        started.assert_called_once()

    def test_the_resume_of_such_a_job_is_not_refused_as_final(self):
        config = self.started()
        record = self.launch(config, self.until_the_capture)
        # Before: ("failed", False), and a resume answered "This job's outcome is final".
        self.assertEqual((record["status"], record["resume_available"], record["pause"]["reason"]),
                         ("paused", True, "original_changed"))
        said = record["events"][-1]["message"]
        for words in ("Nothing of that capture was kept", "Resume the job", "captured again"):
            self.assertIn(words, said)
        # Before: ResumeUnavailable "This job's outcome is final and it cannot be resumed; start a new run".
        self.resume()

    def test_a_tool_called_by_hand_on_the_paused_job_leaves_it_resumable(self):
        # Review: the owner retried the capture by hand (a paused job takes tool calls). The call left the job
        # held without what it waited for, the resume then validated a checkpoint the job does not have yet
        # ("Checkpoint integrity changed"), and the job ended failed for good.
        config = self.started()
        self.launch(config, self.until_the_capture)
        captured = job_debug.call(self.job_dir, "capture_baseline", allow_execution=True)
        self.assertEqual(captured["outcome"], "ready")
        record = self.owner.status(self.job["job_id"])
        self.assertEqual((record["status"], record["resume_available"], execution._has_checkpoint(self.job_dir)),
                         ("paused", True, False))
        self.resume()
        self.assertNotEqual(self.owner.status(self.job["job_id"])["status"], "failed")
        begin_session(self.job_dir, "start")  # the resumed job's worker: on after what the owner captured
        # No leaf test policy: no test design (plan S6). What follows a baseline here comes before the seal.
        self.assertEqual(self.step(config), self.SETTLED[0])

    def test_a_capture_that_changed_the_originals_own_tree_ends_the_job(self):
        # Review: the wait was offered for any OriginalChanged before the first checkpoint, and a resumed
        # freeze only holds while the original's worktree is the tree the job sealed. A check that leaves a
        # file there changed it: the resumed capture refused it ("The original worktree changed after it
        # was sealed"), and the check would write the file again.
        self.manifest["checks"].append({"name": "leaves-a-file", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-c", "open('left-behind.txt', 'w').write('x')"]})
        config = self.started()

        def freeze_and_capture(config):
            for tool in ("create_workspace", "capture_baseline"):
                invoke(config, tool)
        record = self.launch(config, freeze_and_capture)
        self.assertEqual(execution._read(self.job_dir / "failure.json")["type"], "OriginalChanged")
        self.assertIn("(tree)", execution._read(self.job_dir / "failure.json")["message"])
        self.assertEqual((record["status"], record["resume_available"]), ("failed", False))  # before: paused
        self.assertIn("nothing continues a job from there", record["error"])
        self.assertNotIn("Resume the job", record["error"])

    def test_an_original_change_that_another_step_than_the_capture_raises_ends_the_job(self):
        # Review: only a stop at capture_baseline is one a resumed launch goes on from. design_leaf_tests
        # commits the tests it designed on the original; a stop inside it can leave the original at a commit
        # the job did not seal, and the resumed launch's next step would be design_leaf_tests again, not the
        # capture the wait promises. (The capture after a design is capture_baseline itself: it drops the design
        # when the original changed under it and raises nothing, tests/test_design_then_capture.py.)
        for moved in (False, True):
            with self.subTest(original_moved=moved):
                config = self.started()

                def designed(*arguments, **options):
                    if moved:
                        original = self.job_dir / "original-worktree"
                        (original / "tests/test_designed.py").write_text("assert True\n")
                        execution._git(original, "add", "-A")
                        execution._git(original, "-c", "user.name=t", "-c", "user.email=t@example.test", "commit",
                                       "--quiet", "-m", "designed tests")
                    raise baseline_guard.OriginalChanged(CHANGED)

                def freeze_until_the_design(config):
                    for tool in ("create_workspace", "capture_baseline"):
                        invoke(config, tool)
                    with patch.object(execution, "_freeze_designed_tests", side_effect=designed):
                        invoke(config, "design_leaf_tests")
                record = self.launch(config, freeze_until_the_design)
                self.assertEqual((record["status"], record["resume_available"]), ("failed", False))  # before: paused
                self.assertIn("nothing continues a job from there", record["error"])


if __name__ == "__main__":
    unittest.main()
