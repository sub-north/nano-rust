# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The options of the final tools that only the fixed strategy takes (plan.md 4.13, phase 5): its
author call is counted after it ends (run_agent(charge="after")), it adopts the repair policy's
decision (evaluate_acceptance(adopt=true)) and delivers on it (deliver(adopt=true)). A controller
job decides itself and counts an author call before it starts, so it is refused all three, and
nothing changes. What a fixed job does with them is tests/test_fixed_parity.py's yardstick. A fixed
job's workspace layout is shared, a controller job's separate (job_tools.layout)."""
import sys
import unittest
from pathlib import Path

import test_execution as fixture
import test_next_candidates as candidates
from nanolize import execution, job_tools
from check_scenes import beside_the_tree

NextJob, read = candidates.NextJob, candidates.read


class ControllerJobTests(NextJob, unittest.TestCase):
    def test_a_controller_job_is_refused_the_fixed_strategys_options_and_nothing_changes(self):
        self.start(max_attempts=4)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["scope"], "full")

        def kept():
            return (self.sealed(), self.progress(), self.drafts(), self.head(),
                    sorted(path.name for path in self.job_dir.iterdir()),
                    sorted(path.name for path in (self.job_dir / "attempts" / "1").iterdir()))
        before = kept()
        for name, params, reason in (
                ("evaluate_acceptance", {"adopt": True}, "Only a fixed job adopts the advice"),
                ("run_agent", {"role": "repair", "charge": "after"}, "Only the fixed pipeline's author call"),
                ("deliver", {"reason": "As adopted", "adopt": True}, "Only a fixed job delivers on an adopted decision")):
            with self.subTest(tool=name):
                result = self.call(name, **params)
                self.assertEqual(result["outcome"], "blocked", result)
                self.assertIn(reason, result["reason"])
                self.assertEqual(kept(), before)
        self.assertNotIn("result", read(self.job_dir / "public.json"))  # nothing was delivered


if __name__ == "__main__":
    unittest.main()


class SharedLayoutTests(unittest.TestCase):
    """A fixed job's workspace layout is plugin's: one worktree, which holds the original until the
    first candidate, prepared once; its original baseline is captured once, before the seal."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def test_a_fixed_job_shares_one_worktree_and_freezes_its_original_baseline_once(self):
        beside_the_tree(self)
        notes = self.base / "preparation-runs"
        job, config = self.direct_job(self.controller(prepare_checks=[{"name": "prepare", "argv": [
            sys.executable, "-c", "import sys; open(sys.argv[1], 'a').write('ran\\n')", str(notes)]}]))
        self.assertEqual((job_tools.layout(config), "strategy" in config), ("shared", False))  # no key is written
        execution._pipeline(config)
        job_dir = Path(config["job_dir"])
        self.assertEqual(read(job_dir / "public.json")["status"], "completed_with_gaps")
        self.assertFalse((job_dir / "original-worktree").exists())
        self.assertEqual(notes.read_text(), "ran\n")  # the recipe ran once
        kept = [(path, path.read_bytes()) for path in (job_dir / "baseline.json", job_dir / "baseline-result.json",
                                                      job_dir / "checkpoint.json")]
        job_tools.begin_session(job_dir, "test")  # a later session, as an owner's call on the job would be
        for name, reason in (("capture_baseline", "captured once, before the contract is sealed"),
                             ("prepare_environment", "prepared already")):
            with self.subTest(tool=name):
                result = job_tools.invoke(config, name)
                self.assertEqual(result["outcome"], "blocked", result)
                self.assertIn(reason, result["reason"])
                self.assertEqual([(path, path.read_bytes()) for path, _ in kept], kept)
        self.assertEqual(notes.read_text(), "ran\n")

    def test_a_controller_job_keeps_the_original_in_a_worktree_of_its_own(self):
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy={
            "runner_argv": [sys.executable, "-c", "pass"]}))
        self.assertEqual(job_tools.layout(config), "separate")
        job_tools.begin_session(config["job_dir"], "test")
        self.assertEqual(job_tools.invoke(config, "create_workspace")["outcome"], "created")
        self.assertTrue((Path(config["job_dir"]) / "original-worktree").is_dir())
