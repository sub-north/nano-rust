# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Change 4.5: a baseline and the candidates compared with it run in the same kind of place.

A job whose compute node can no longer be used stops and waits for its owner. Nothing moves by
itself (from the seal of the job's contract on; what a job does before it, where nothing can
wait: test_freeze_node_unusable). When the owner moves the job's checks to this machine, what was
observed on the node is no evidence here: the original's baseline is captured again before a
candidate is compared."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as nodes
import test_next_loop as loop

from nanolize import check_executor, execution
from nanolize.check_executor import CheckExecutorUnavailable
from nanolize.job_tools import ledger, read_state


class MovedChecksTests(loop.Loop, unittest.TestCase):
    def on_nodes(self):
        """Patches under which a job's checks run on a node of ``self.scheduler`` (this machine)."""
        self.scheduler = nodes.Scheduler()
        self.addCleanup(self.scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "_command", self.scheduler),
                        patch.object(check_executor, "POLL_SECONDS", 0.05),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def follow_until_the_comparison(self, context):
        if context["advice"]["step"]["tool"] == "compare_behavior":
            self.scheduler.stop()         # the allocation that stayed for the job's batches is gone,
            self.scheduler.refuse = True  # and from here on the scheduler takes no batch
        return loop.follow(context)

    def captures(self):
        return [entry for entry in self.ops() if entry["tool"] == "capture_baseline" and entry["status"] == "ok"]

    def test_a_job_whose_node_is_gone_waits_and_its_owner_moves_its_checks_here(self):
        self.on_nodes()
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(self.follow_until_the_comparison)), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            execution._pipeline(self.config)
        # The job stopped where it was: its checks still belong on the node, and nothing ran here.
        state = json.loads((self.job_dir / check_executor.STATE).read_text())
        self.assertEqual((state["kind"], state["node"]), ("slurm", nodes.HERE))
        self.assertEqual(len(self.captures()), 1)
        self.assertFalse((self.job_dir / "result.json").exists())
        on_node = ledger.environment(read_state(self.config))
        sent = len(self.scheduler.ran("sbatch"))
        # The owner moves the checks: the place is part of what every observation is bound to.
        check_executor.move_local(self.config)
        self.assertNotEqual(ledger.environment(read_state(self.config)), on_node)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow)):
            execution._pipeline(self.config)
        result = self.owner.status(self.job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(len(self.scheduler.ran("sbatch")), sent)  # nothing more was sent to the scheduler
        # The baseline observed on the node was not reused: a second one was captured here, and the
        # comparison that accepted the candidate is against it.
        first, second = self.captures()
        self.assertEqual((first["result"]["reused"], second["result"]["reused"]), (False, False))
        self.assertNotEqual(first["result"]["artifact"], second["result"]["artifact"])
        tools = [entry["tool"] for entry in self.ops() if entry["status"] == "ok"]
        self.assertLess(len(tools) - 1 - tools[::-1].index("capture_baseline"), tools.index("compare_behavior"))
        baselines = [ledger.get(self.job_dir, read_state(self.config).history, entry["result"]["artifact"])
                     for entry in (first, second)]
        observed = [json.loads(Path(record["original_baseline_path"]).read_text())["environment"].get("check_executor")
                    for record in baselines]
        self.assertEqual(observed, [{"kind": "slurm", "node": nodes.HERE}, None])

    def test_a_job_that_stays_on_its_node_reuses_its_baseline(self):
        # The control: without a move the saved baseline is the one every comparison uses.
        self.on_nodes()
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow)):
            execution._pipeline(self.config)
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "completed_with_gaps")
        self.assertEqual(len(self.captures()), 1)

    def test_the_move_is_refused_where_it_cannot_help(self):
        # A fixed job's baseline is sealed with its contract: no later step captures another.
        owner = self.controller()
        job, config = self.direct_job(owner, "fixed")
        with self.assertRaisesRegex(ValueError, "sealed with its contract"):
            owner.resume(job["job_id"], checks_local=True)
        # A job whose checks run here has nothing to move.
        self.submit()
        with self.assertRaisesRegex(ValueError, "nothing to move"):
            self.owner.resume(self.job["job_id"], checks_local=True)
        self.assertFalse((self.job_dir / check_executor.STATE).exists())


class WaitingWorkerTests(unittest.TestCase):
    synthetic_worker = __import__("test_execution_control").ExecutionControlTests.synthetic_worker

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_a_worker_whose_node_cannot_be_used_leaves_the_job_paused_with_the_reason_and_the_ways_on_that_work(self):
        # What each kind of job is told names only what it can do (before: every job was told to
        # resume or to move its checks, also where both are refused).
        waiting = ("paused", "check_executor_unavailable", True)
        cases = (  # (the job's state, its strategy, what is recorded, what it is told, what it is not told)
            ("checkpoint", "controller", waiting, "job-resume --checks-local", "sealed"),
            ("checkpoint, checks need a GPU", "controller", waiting, "cannot be moved here", "--checks-local"),
            ("checkpoint", "fixed", waiting, "A fixed job's baseline is sealed", "--checks-local"),
            ("nothing created", "fixed", waiting, "a resume asks again", "--checks-local"),
            ("freeze under way", "fixed", ("failed", None, False), "nothing continues a job from there", "Resume the job"))
        for state, strategy, recorded, told, untold in cases:
            with self.subTest(state=state, strategy=strategy):
                self.base = Path(self.base) / (state.replace(" ", "-").replace(",", "") + "-" + strategy)
                self.base.mkdir()
                directory = self.synthetic_worker()
                config = json.loads((directory / "config.json").read_text())
                config["strategy"] = {"name": strategy}
                if "GPU" in state:  # a move is offered only where it can be made
                    config["manifest"] = {"checks": [{"name": "render", "gpus": 1}]}
                (directory / "config.json").write_text(json.dumps(config))
                if state.startswith("checkpoint"):
                    (directory / "checkpoint.json").write_text("{}")
                if state == "freeze under way":
                    (directory / "worktree").mkdir()
                stopped = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(check_executor, "gpu_here", return_value=False), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), recorded)
                message = record["events"][-1]["message"] if recorded[0] == "paused" else record["error"]
                self.assertIn("compute node", message)
                self.assertIn(told, message)
                self.assertNotIn(untold, message)
                if recorded[0] == "paused":
                    self.assertEqual(execution._pause(directory)["reason"], "check_executor_unavailable")
                self.base = self.base.parent

    def test_a_job_that_asks_for_gpus_for_every_batch_is_told_what_it_needs(self):
        # Before: it was told to resume once the scheduler can run a batch, or to start a job with
        # check_executor local. Neither helps a job whose every batch asks for GPUs on a machine
        # that has none: no scheduler has to recover, and here its checks are never run.
        waiting = ("paused", "check_executor_unavailable", True)
        # (the job's state, what it had settled about its checks, what is recorded, what it is told)
        cases = (("nothing created", None, waiting, "a resume looks again"),
                 # A job that had settled is told what helps that job: no resume decides again for it
                 # (before: both were told to resume where a compute node with GPUs can be used).
                 ("checkpoint", "local", waiting, "Resume the job on a machine that has one"),
                 ("checkpoint", "slurm", waiting, "Resume the job without that variable"),
                 ("freeze under way", "local", ("failed", None, False), "nothing continues a job from where this one stopped"))
        for state, settled, recorded, told in cases:
            with self.subTest(state=state, settled=settled):
                self.base = Path(self.base) / (state.replace(" ", "-") + "-" + str(settled))
                self.base.mkdir()
                directory = self.synthetic_worker()
                if state == "checkpoint":
                    (directory / "checkpoint.json").write_text("{}")
                if state == "freeze under way":
                    (directory / "worktree").mkdir()
                stopped = check_executor.NoGpuHere("check_executor asks for GPUs, which this machine has not, so the job's "
                                                   "checks are not run here (not on a filesystem a compute node can see: "
                                                   "/home/someone/a job)")
                stopped.why, stopped.settled = "not on a filesystem a compute node can see: /home/someone/a job", settled
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(check_executor, "gpu_here", return_value=False), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), recorded)
                message = record["events"][-1]["message"] if recorded[0] == "paused" else record["error"]
                self.assertIn("asks for GPUs for every batch", message)
                self.assertIn(told, message)
                for untold in ("check_executor local", "scheduler can run", "--checks-local", "/home/someone", "a job)"):
                    self.assertNotIn(untold, message)
                if settled is None:  # why its checks would run here, without the path; and the other way on
                    self.assertIn("(not on a filesystem a compute node can see: <path>)", message)
                    self.assertIn("without check_executor gpus", message)
                elif recorded[0] == "paused":
                    self.assertNotIn("a resume looks again", message)
                self.base = self.base.parent


if __name__ == "__main__":
    unittest.main()
