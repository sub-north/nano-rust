# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An author call that its time limit stopped leaves its drafts for the next step and is not counted."""
import json
import sys
import unittest

import test_execution as fixture
import test_next_candidates as candidates
from nanolize import execution
from nanolize.job_tools import authoring
from nanolize.strategies import advice

# Writes what its number says and, on its first call, keeps running until it is stopped.
SLOW_FIRST = (
    "from pathlib import Path\nimport sys, time\nroot, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
    "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\ncounter.write_text(str(n))\n"
    "(root / 'core.py').write_text({first!r} if n == 1 else {later!r})\n(root / 'extra.py').unlink(missing_ok=True)\n"
    "if n == 1:\n    time.sleep(120)\n")


class FixedJobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_the_owners_one_call_is_not_spent_on_a_call_the_time_limit_stopped(self):
        # Before: the stopped call was the one call the owner allowed. Its regressing drafts were
        # verified, no repair could follow, and the job delivered the failures.
        self.runner.write_text(SLOW_FIRST.format(first=fixture.BAD, later=fixture.GOOD))
        controller = self.controller(max_attempts=1, runner_timeout=3)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.control(job, "count").read_text(), "2")  # the stopped call, then the repair
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), fixture.GOOD)
        progress = execution._progress(config)
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"]), (1, 1))  # the repair alone
        first = json.loads(self.private(job, "attempts/1/runner.json").read_text())
        self.assertEqual(first["exit_code"], execution.TIME_LIMITED)
        # The drafts of the stopped call were kept and verified as the first candidate.
        self.assertEqual(json.loads(self.private(job, "attempts/1/verification.json").read_text())["status"], "regressed")

    def test_a_stopped_call_that_left_nothing_is_counted_as_before(self):
        stopped = execution.TimeLimited(execution.TIME_LIMITED)  # as the author's launcher reports nanolize's limit
        self.assertTrue(authoring.uncounted(stopped, True))
        self.assertFalse(authoring.uncounted(stopped, False))      # nothing to keep
        self.assertFalse(authoring.uncounted(stopped, True, True))  # its output was refused
        self.assertFalse(authoring.uncounted(execution.TIME_LIMITED, True))  # the runner's own 124
        self.assertFalse(authoring.uncounted(1, True))             # it failed by itself
        self.assertFalse(authoring.uncounted(0, True))
        progress = {"author_attempts": 3, "repair_attempts": 2, "optimization_attempts": 1}
        authoring.refund(progress, ["repair", "optimize", "implement"])
        self.assertEqual(progress, {"author_attempts": 0, "repair_attempts": 1, "optimization_attempts": 0})


class ControllerJobTests(candidates.NextJob, unittest.TestCase):
    def test_a_controller_jobs_stopped_call_is_given_back_and_its_drafts_stay(self):
        self.start(max_attempts=2, runner_timeout=3)
        self.runner.write_text(SLOW_FIRST.format(first=candidates.GOOD, later=candidates.GOOD)
                               .replace("counter = control / 'count'", "counter = control / 'slow-count'"))
        called = self.call("run_agent", role="implement")
        self.assertEqual((called["outcome"], called["exit_code"], called["counted"]), ("failed", execution.TIME_LIMITED, False))
        self.assertEqual((self.job_dir / "authoring" / "core.py").read_text(), candidates.GOOD)  # the drafts stay
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 0)
        self.assertEqual(authoring.left(self.config, self.sealed()["progress"]), 2)
        # The repair policy's own count, rebuilt from the journal, agrees with what the job sealed.
        self.assertEqual(advice.policy_progress(self.job_state())["author_attempts"], 0)
        saved = self.call("save_candidate", reason="The drafts the stopped call left")
        self.assertEqual(saved["outcome"], "done", saved)
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        # A call that ends by itself is counted as ever.
        again = self.call("run_agent", role="implement")
        self.assertEqual((again["outcome"], "counted" in again), ("completed", False))
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 1)
        self.assertEqual(advice.policy_progress(self.job_state())["author_attempts"], 1)

    def test_a_workspace_call_that_was_stopped_is_given_back_too(self):
        self.start(max_attempts=2, runner_timeout=3, policy={"max_parallel_agents": 2})
        ids = [self.call("create_implementation_workspace", reason="An independent implementation")["workspace_id"] for _ in range(2)]
        # The first workspace's author keeps running until it is stopped; the second ends by itself.
        self.runner.write_text(
            "from pathlib import Path\nimport sys, time\nroot, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            f"(root / 'core.py').write_text({candidates.GOOD!r})\n"
            f"if root.parent.name == {ids[0]!r}:\n    time.sleep(120)\n")
        batch = self.call("run_workspace_agents", requests=[{"workspace_id": identity} for identity in ids])
        by_id = {call["workspace_id"]: call for call in batch["calls"]}
        self.assertEqual((by_id[ids[0]]["exit_code"], by_id[ids[0]].get("time_limited")), (execution.TIME_LIMITED, True))
        self.assertEqual((by_id[ids[1]]["exit_code"], by_id[ids[1]].get("time_limited")), (0, None))
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 1)  # two were charged, one was given back
        self.assertEqual(advice.policy_progress(self.job_state())["author_attempts"], 1)
        saved = self.call("save_workspace_candidate", workspace_id=ids[0], reason="What the stopped call left")
        self.assertEqual(saved["outcome"], "saved", saved)


if __name__ == "__main__":
    unittest.main()
