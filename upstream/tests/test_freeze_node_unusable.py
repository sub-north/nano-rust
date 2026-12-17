# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job in its freeze whose compute node cannot be used moves its checks to this machine, when its owner left the place to nanolize.

Field report (two end-to-end runs, checks on Slurm under ``auto``, ``queue_timeout`` 1800). A job
had written its test facts, an hour of paid sessions, when the batch of its baseline could not get
a node: it sat in the queue with a start the scheduler estimated hours away. Nothing its owner
could do kept the job. A resume with ``checks_local`` moves nothing on a running job. A hold waits
for the seal of the contract. And when the batch's time in the queue was over (ten times
``queue_timeout``), the job was not paused, as it is after its first checkpoint: before the seal
there is no checkpoint, so the job failed, with everything its freeze had done. Its owner
cancelled it and started a new one with ``check_executor`` local, which wrote the facts again.

The scheduler here is the suite's (its node is this machine), with one thing more that a move
depends on: it forgets a batch that was cancelled.
"""
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import unittest
from unittest.mock import patch

import test_check_executor as nodes
import test_first_baseline_node_kind as kinds
import test_next_contract as contracts
from nanolize import check_executor, execution
from nanolize.check_executor import CheckExecutorUnavailable
from nanolize.job_tools import Context, freeze, invoke, read_journal, read_state
from check_scenes import beside_the_tree

MOVED = "checks_moved_here"
# What the baseline's batch can meet, by the ways a node cannot be used: (the scheduler's faults,
# the job's own executor settings, what the batch raised, whether its checks ran on the node).
FAULTS = {
    "the batch stays in the queue past its time": (
        {"pending": True}, {}, "the batch did not start within 1 s in the queue", 0),
    "the scheduler refuses the submission": (
        {"refuse": True}, {}, "the batch could not be submitted: Scheduler command failed: sbatch: invalid account", 0),
    "the node fails under the batch": (
        {"lose_result": True, "ended": "NODE_FAIL\n"}, {"keep_alive": 0},
        "the node wrote no result (the batch ended node_fail) (see <path>", 1),
    "its owner cancels the batch in the queue": (
        {"pending": True, "withdrawn": 1}, {}, "the node wrote no result (the batch ended cancelled) (see <path>", 0)}


class Queue(nodes.Scheduler):
    """The suite's scheduler, which shows a batch no more once it was cancelled (the suite's own
    keeps saying PENDING), by its id or by its name. ``deaf``: it takes no cancel. ``ending``: asked
    about a cancelled batch, it says COMPLETING that many times first, as a scheduler does while
    it ends the processes of a batch that was running. ``withdrawn``: a batch that stays in the
    queue is PENDING that many times and CANCELLED from then on, as one that somebody else
    cancelled there (its owner, with the scheduler's own command). ``counter``: read whenever a
    submission is over, into ``counted``: what a test counts had that value when the last batch
    had run on the node, or had not."""

    def __init__(self, deaf=False, ending=0, withdrawn=0, counter=None, **faults):
        super().__init__(**faults)
        self.deaf, self.ending, self.withdrawn, self.cancelled, self.asked = deaf, ending, withdrawn, set(), 0
        self.counter, self.counted = counter, None

    def __call__(self, argv):
        if argv[0] == "sbatch" and self.counter is not None:
            try:
                return super().__call__(argv)
            finally:
                self.counted = self.counter()
        if argv[0] == "scancel":
            if self.deaf:
                self.calls.append(argv)
                raise RuntimeError("Scheduler command failed: scancel: the controller does not answer")
            self.cancelled.add(argv[-1].replace("--name=", ""))
        if argv[0] == "squeue":
            asked = next(part.split("=", 1)[1] for part in argv if part.startswith(("--jobs=", "--name=")))
            if asked in self.cancelled:
                self.calls.append(argv)
                self.ending -= 1
                return "COMPLETING\n" if self.ending >= 0 else ""
            if self.withdrawn and self.pending and self.faulty():
                self.calls.append(argv)
                self.asked += 1
                return "PENDING\n" if self.asked <= self.withdrawn else "CANCELLED\n"
        return super().__call__(argv)


class FreezeTests(kinds.OnNodes, contracts.NextJob):
    """A real controller job, whose freeze a worker runs up to its first baseline capture."""

    def started(self, key, kind="auto", **executor):
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": contracts.PASS},
                                     check_executor={"kind": kind, "queue_timeout": 1, **executor})
        self.job, config = self.direct_job(self.owner, key)
        self.job_dir = Path(config["job_dir"])
        return config

    def launch(self, config, steps=kinds.FREEZE):
        """One launch of the job, and the record as its worker left it. The controller's status is
        not asked: it takes a running job that no backend started and whose record is older than
        five seconds for one whose worker died, and a capture made again takes longer than that."""
        with patch.object(self.owner, "status", side_effect=lambda job_id: execution._read(self.job_dir / "public.json")):
            return super().launch(config, steps)

    def counted(self):
        beside_the_tree(self)  # the count is kept beside the tree, where a confined check does not reach
        super().counted()

    def faulty(self, **faults):
        """A scheduler that runs the job's probe and then has ``faults``. A batch after the probe
        waits LATER_QUEUE_FACTOR times queue_timeout in the queue; here once, for the test's time."""
        patcher = patch.object(check_executor, "LATER_QUEUE_FACTOR", 1)
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.cluster(Queue(after_probe=True, **faults))

    def baseline(self, artifact=None):
        """An original baseline of the job (the one its freeze keeps, or a saved artifact's): its
        results and the environment they were observed in."""
        summary = (execution._read(self.job_dir / "baseline-result.json") if artifact is None
                   else freeze.ledger.get(self.job_dir, read_state(self.config).history, artifact))
        return execution._read(Path(summary["original_baseline_path"]))

    def test_a_job_under_auto_moves_its_checks_here_and_captures_its_whole_baseline_here(self):
        self.counted()
        # The same job with its checks on this machine from the start: what a capture runs and returns.
        status, _ = self.launch(self.started("here", kind="local"))
        usual, expected = self.runs(), self.captured()["result"]
        self.assertEqual((status, expected["outcome"], expected["reused"]), (0, "ready", False))
        self.assertGreater(usual, 0)
        for name, (faults, settings, raised, on_node) in FAULTS.items():
            with self.subTest(name):
                scheduler, before = self.faulty(counter=self.runs, **faults), self.runs()
                status, record = self.launch(self.started(name.replace(" ", "-"), **settings))
                # Before: the worker ended 1 and the job was failed, "nothing continues a job from there".
                self.assertEqual((status, record["status"], record.get("waits_for")), (0, "running", None), record.get("error"))
                self.assertFalse((self.job_dir / "failure.json").exists())
                result = self.captured()["result"]
                self.assertEqual({**result, "artifact": None}, {**expected, "artifact": None})
                # Nothing of the capture that met the node is in the baseline: after the last batch every
                # check ran here, as often as in any capture, and the baseline was observed here before
                # them and after them. (How often a check runs on a node depends on the node's CPUs.)
                self.assertEqual((scheduler.counted > before, self.runs() - scheduler.counted), (bool(on_node), usual))
                baseline = self.baseline()
                self.assertNotIn("check_executor", baseline["environment"])
                self.assertFalse([issue for issue in baseline.get("issues", []) if issue["code"].startswith("environment_changed")])
                self.assertEqual([entry["status"] for entry in read_journal(self.job_dir)
                                  if entry.get("kind") == "op" and entry["tool"] == "capture_baseline"], ["ok"])
                # What the job had with the scheduler is cancelled, and nothing more is sent to it.
                self.assertEqual([request["function"] for request in scheduler.requests],
                                 ["probe"] + ["_run_checks"] * (0 if "refuse" in faults else 1))
                self.assertEqual(len(scheduler.ran("sbatch")), 2)
                self.assertEqual(len(scheduler.cancelled), 1)
                self.assertFalse([path for path in (self.job_dir / check_executor.BATCHES).glob("*/request.json")])
                # The owner chose nothing here, so the record says what happened, and why.
                state = self.place()
                self.assertEqual({key: value for key, value in state.items() if key != "reason"},
                                 {"kind": "local", "requested": "auto", "confirmed": False,
                                  "moved_from": {"kind": "slurm", "node": nodes.HERE}})
                self.assertTrue(state["reason"].startswith("fell back in the freeze: " + raised.split(" (see")[0]), state)
                [said] = self.events(MOVED)
                for words in ("could not be used (" + raised + ")", "contract is not sealed yet", "(check_executor auto)",
                              "moved its checks to this machine by itself", "begins the capture of the baseline again here",
                              "check-executor.json keeps the move (moved_from)"):
                    self.assertIn(words, said)
                self.assertFalse(re.search(r"[0-9a-f]{32}|check-batches|" + re.escape(str(self.base)), said), said)
                # The freeze goes on from that baseline, on this machine.
                config = execution._read(self.job_dir / "config.json")
                for tool in ("design_leaf_tests", "seal_contract"):
                    self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
                self.assertTrue(execution._has_checkpoint(self.job_dir))
                self.assertEqual(len(scheduler.ran("sbatch")), 2)

    def test_a_job_whose_owner_named_slurm_fails_as_before_and_is_told_how_the_next_one_avoids_it(self):
        self.counted()
        for name in ("the batch stays in the queue past its time", "the node fails under the batch"):
            faults, settings, raised, on_node = FAULTS[name]
            with self.subTest(name):
                self.faulty(**faults)
                before = self.runs()
                status, record = self.launch(self.started("named-" + name.replace(" ", "-"), kind="slurm", **settings))
                self.assertEqual((status, record["status"], record["resume_available"], record.get("waits_for")),
                                 (1, "failed", False, None))
                self.assertEqual(self.runs() > before, bool(on_node))  # what ran, ran on the node: nothing ran here
                self.assertEqual((self.place()["kind"], self.place()["requested"]), ("slurm", "slurm"))
                self.assertNotIn("moved_from", self.place())
                self.assertEqual(self.events(MOVED), [])
                for words in ("could not be used while it was being frozen (" + raised + ")",
                              "nothing continues a job from there",
                              "Its owner asked for a compute node (check_executor slurm), so its checks were not moved",
                              "or with check_executor auto (the default)", "queue_timeout", "time_minutes"):
                    self.assertIn(words, record["error"])
                self.assertNotIn("Resume the job", record["error"])
                self.assertFalse(re.search(r"[0-9a-f]{32}|check-batches", record["error"]), record["error"])

    def test_a_later_capture_of_the_freeze_moves_too_and_no_baseline_of_the_node_is_used_again(self):
        # The capture inside design_leaf_tests, after the designed tests were committed, is this one:
        # a capture of a job that has a baseline and no checkpoint (freeze._capture).
        self.counted()
        scheduler = self.cluster(Queue())
        self.config = self.started("later")
        status, _ = self.launch(self.config)
        first, on_node = self.captured()["result"], self.runs()
        self.assertEqual((status, self.place()["kind"], on_node > 0), (0, "slurm", True))
        self.assertEqual(self.baseline(first["artifact"])["environment"]["check_executor"], {"kind": "slurm", "node": nodes.HERE})
        sent = len(scheduler.ran("sbatch"))
        scheduler.stop()  # the allocation that stayed for the job's batches is gone,
        scheduler.refuse = True  # and from here on the scheduler takes no batch
        second = invoke(self.config, "capture_baseline", {"force": True})
        # No batch ran since: what ran, ran here.
        self.assertEqual((second["outcome"], second["reused"], self.runs() > on_node), ("ready", False, True))
        self.assertNotEqual(second["artifact"], first["artifact"])
        self.assertEqual((self.place()["kind"], len(self.events(MOVED)), len(scheduler.ran("sbatch"))), ("local", 1, sent + 1))
        self.assertNotIn("check_executor", self.baseline(second["artifact"])["environment"])
        for tool in ("design_leaf_tests", "seal_contract"):
            self.assertNotEqual(invoke(self.config, tool)["outcome"], "blocked", tool)
        # The sealed contract's baseline is the one captured here, and so is the one a comparison finds.
        self.assertNotIn("check_executor", self.baseline()["environment"])
        with check_executor.active(self.config), \
                freeze.original_baseline(Context(self.config, read_state(self.config), "owner")) as found:
            self.assertEqual(found["artifact"], second["artifact"])

    def test_once_the_contract_is_sealed_a_job_under_auto_does_not_move_itself(self):
        # As before: from its first checkpoint on the job waits for its owner (tests/test_checks_moved.py).
        scheduler = self.cluster(Queue())
        config = self.started("sealed")
        self.assertEqual(self.launch(config, freeze.NEXT_ORDER)[0], 0)
        self.assertTrue(execution._has_checkpoint(self.job_dir))
        scheduler.stop()
        scheduler.refuse = True
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            invoke(config, "capture_baseline", {"force": True})
        self.assertEqual((self.place()["kind"], self.events(MOVED)), ("slurm", []))


class FixedJobTests(kinds.OnNodes, unittest.TestCase):
    """A fixed job captures its one baseline in the shared worktree; nothing captures it again."""
    setUp = nodes.JobTests.setUp
    git, write_runner, controller, selection = (nodes.JobTests.git, nodes.JobTests.write_runner,
                                                nodes.JobTests.controller, nodes.JobTests.selection)
    private, explain, direct_job = nodes.JobTests.private, nodes.JobTests.explain, nodes.JobTests.direct_job

    def submitted(self, key, kind):
        self.owner = self.controller(check_executor={"kind": kind, "queue_timeout": 1})
        self.job, config = self.direct_job(self.owner, key)
        self.job_dir = Path(config["job_dir"])
        return config

    def test_a_fixed_job_under_auto_ends_as_the_same_job_does_here_and_one_that_named_slurm_stops(self):
        execution._pipeline(self.submitted("here", "local"))
        usual = execution._read(self.job_dir / "verification.json")
        scheduler = self.cluster(Queue(after_probe=True, refuse=True))
        # Before: the pipeline raised "the batch could not be submitted" and the job was failed.
        execution._pipeline(self.submitted("under-auto", "auto"))
        result = self.owner.status(self.job["job_id"])
        report = execution._read(self.job_dir / "verification.json")
        self.assertEqual((result["status"], report["status"]), ("completed_with_gaps", "checks_passed"), self.explain(result))
        self.assertEqual([(item["name"], item["status"]) for item in report["checks"]],
                         [(item["name"], item["status"]) for item in usual["checks"]])
        baseline = execution._read(Path(execution._read(self.job_dir / "baseline-result.json")["original_baseline_path"]))
        self.assertNotIn("check_executor", baseline["environment"])
        environment = {"environment_changed", "environment_changed_during_checks"}
        self.assertEqual([issue["code"] for record in (baseline, report) for issue in record.get("issues", [])
                          if issue["code"] in environment], [])
        self.assertEqual((self.place()["kind"], self.place()["moved_from"]), ("local", {"kind": "slurm", "node": nodes.HERE}))
        self.assertEqual((len(self.events(MOVED)), len(scheduler.ran("sbatch"))), (1, 2))
        # The same scheduler for a job whose owner named slurm: its probe runs, its baseline's batch is refused.
        self.cluster(Queue(after_probe=True, refuse=True))
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            execution._pipeline(self.submitted("named-slurm", "slurm"))
        self.assertEqual((self.place()["kind"], self.events(MOVED)), ("slurm", []))
        self.assertFalse((self.job_dir / "baseline-result.json").exists())


class FallBackTests(unittest.TestCase):
    """check_executor.fall_back on a job directory that holds what a job leaves there."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "POLL_SECONDS", 0.01),
                        patch.object(check_executor, "gpu_here", return_value=False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def job(self, name, kind="auto", batch="a" * 32, **record):
        """A job on a node that sent one batch, whose wait is over; ``record``: of the batch."""
        directory = self.base / name
        (directory / check_executor.BATCHES / batch).mkdir(parents=True)
        execution._save(directory / check_executor.STATE, {"kind": "slurm", "reason": "test", "requested": kind,
                                                           "confirmed": True, "node": nodes.HERE, "avoid": ["node-b"]})
        execution._save(directory / check_executor.BATCHES / batch / "job.json", {
            "name": "nanolize-checks-" + batch, "pid": os.getpid(), "host": socket.gethostname(), **record})
        return {"job_dir": str(directory), "check_executor": {"kind": kind}}

    def scheduler(self, **options):
        scheduler = Queue(**options)
        patcher = patch.object(check_executor, "_command", scheduler)
        patcher.start()
        self.addCleanup(patcher.stop)
        return scheduler

    def place(self, config):
        return json.loads((Path(config["job_dir"]) / check_executor.STATE).read_text())

    def test_a_job_moves_only_when_its_owner_left_the_place_to_nanolize_and_its_checks_can_run_here(self):
        scheduler = self.scheduler(pending=True)
        error = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
        named = self.job("named", kind="slurm", job_id="4711")
        self.assertIsNone(check_executor.fall_back(named, error))
        self.assertEqual(error.kept, check_executor.ASKED_FOR_A_NODE)
        needs = {**self.job("needs-a-gpu", job_id="4712"), "manifest": {"checks": [{"name": "render", "gpus": 1}]}}
        error = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
        self.assertIsNone(check_executor.fall_back(needs, error))
        self.assertEqual(error.kept, check_executor.NEEDS_A_GPU)
        # Its checks were to run here already and cannot: no node was asked, and nothing is to be said of one.
        nowhere = check_executor.NoGpuHere("check_executor asks for GPUs, which this machine has not")
        self.assertIsNone(check_executor.fall_back(self.job("no-gpu-here", job_id="4713"), nowhere))
        self.assertFalse(hasattr(nowhere, "kept"))
        # None of them was touched: the scheduler was asked nothing, and each job is where it was.
        self.assertEqual(scheduler.calls, [])
        for config in (named, needs):
            self.assertEqual((self.place(config)["kind"], self.place(config)["avoid"]), ("slurm", ["node-b"]))
        here = self.job("already-here")
        execution._save(Path(here["job_dir"]) / check_executor.STATE, {"kind": "local", "reason": "no partition is up"})
        other = CheckExecutorUnavailable("not a node's")
        self.assertIsNone(check_executor.fall_back(here, other))
        self.assertEqual(self.place(here), {"kind": "local", "reason": "no partition is up"})
        # Only a job that names slurm is said to have asked for a node.
        self.assertIsNone(check_executor.fall_back(self.job("configured-here", kind="local", job_id="4714"), other))
        self.assertFalse(hasattr(other, "kept"))
        self.assertEqual(scheduler.calls, [])

    def test_a_job_whose_batch_the_scheduler_ended_for_its_memory_does_not_move(self):
        # Before: such a job under auto moved its checks to this machine like any other and made the capture
        # again here, with the same checks at once that had held more than a batch's memory on a node, beside
        # the job's own worker.
        scheduler = self.scheduler(pending=True)

        def held():
            return CheckExecutorUnavailable("the scheduler ended the batch for its memory: its processes held more than the "
                                            "65536 MB it had asked for", cause=check_executor.OUT_OF_MEMORY)
        for name, more in (("auto", {}), ("named", {"kind": "slurm"})):
            config, error = self.job("memory-" + name, job_id="4711", **more), held()
            self.assertIsNone(check_executor.fall_back(config, error))
            self.assertEqual(error.kept, check_executor.HELD_TOO_MUCH)  # whatever else would have kept it
            self.assertEqual((self.place(config)["kind"], self.place(config)["avoid"]), ("slurm", ["node-b"]))
        self.assertEqual(scheduler.calls, [])  # nothing of the job was cancelled for a move
        # in_freeze raises it, and the capture is made once.
        config, error, captures = self.job("memory-capture", job_id="4712"), held(), []

        def capture():
            captures.append(1)
            raise error
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            check_executor.in_freeze(config, capture, self.fail)
        self.assertIs(raised.exception, error)
        self.assertEqual((len(captures), self.place(config)["kind"]), (1, "slurm"))
        # The same job moves for any other end of a batch.
        other = CheckExecutorUnavailable("the node wrote no result", cause=check_executor.NO_RESULT)
        self.assertEqual(check_executor.fall_back(self.job("memory-not", job_id="4713"), other)["kind"], "local")

    def test_a_job_does_not_move_for_any_end_of_the_request_that_was_sent_once_more_after_memory_ended_the_batch(self):
        # Before: only where that request was ended for its memory too. Where it did not start in its time in
        # the queue (it queues once more, so that is the likely end) or its node failed, a job under auto moved
        # its checks to this machine and ran the full number at once here.
        scheduler = self.scheduler(pending=True)
        for name, more in (("auto", {}), ("named", {"kind": "slurm"})):
            for cause, said in ((check_executor.QUEUE_LIMIT, "the batch did not start within 12000 s in the queue"),
                                (check_executor.NO_RESULT, "the node wrote no result"),
                                (None, "the batch could not be written")):
                with self.subTest(job=name, cause=cause):
                    config = self.job("after-memory-%s-%s" % (name, cause), job_id="4711", **more)
                    error = CheckExecutorUnavailable(said, cause=cause)
                    error.after_memory = {"memory_mb": 65536, "at_once": 16, "fewer": 8}
                    self.assertIsNone(check_executor.fall_back(config, error))
                    self.assertEqual(error.kept, check_executor.HELD_TOO_MUCH)  # whatever else would have kept it
                    self.assertEqual((self.place(config)["kind"], self.place(config)["avoid"]), ("slurm", ["node-b"]))
        self.assertEqual(scheduler.calls, [])  # nothing of a job was cancelled for a move
        # The same end of a batch that memory had not ended moves the job, as before.
        plain = CheckExecutorUnavailable("the batch did not start within 12000 s in the queue", cause=check_executor.QUEUE_LIMIT)
        self.assertEqual(check_executor.fall_back(self.job("after-nothing", job_id="4713"), plain)["kind"], "local")

    def test_the_main_job_of_a_pair_is_told_that_memory_ended_its_batch_and_not_that_it_is_bound(self):
        # Both hold of such a job, and only one tells its owner what to change. The main job of a pair waits in
        # its freeze while it has time; one that has none left fails there, and its words go by this reason:
        # as one that is bound it would be told to start again once the scheduler can run a batch, or with its
        # checks on this machine.
        main = {"role": "main", "partner_job_id": "b" * 32, "partner_job_dir": "/nonexistent/b",
                "partner_root": "/nonexistent/r"}
        scheduler = self.scheduler(pending=True)
        config = {**self.job("memory-main", job_id="4711"), "pair": main}
        self.assertTrue(check_executor.bound(config))
        error = check_executor.SlurmExecutor._held_too_much(65536, "a" * 32, (16, 8))
        self.assertIsNone(check_executor.fall_back(config, error))
        self.assertEqual(error.kept, check_executor.HELD_TOO_MUCH)
        said = execution._node_lost_in_freeze(error, config)
        self.assertIn("Give the next job more memory for a batch (check_executor memory_mb, more than the 65536 MB this "
                      "one had), or fewer checks at once than the 8 the batch ran last in as much memory", said)
        self.assertNotIn("check_executor local", said)
        # Any other end of a batch of that job: it is bound, as before.
        other = CheckExecutorUnavailable("the node wrote no result", cause=check_executor.NO_RESULT)
        self.assertIsNone(check_executor.fall_back(config, other))
        self.assertEqual((other.kept, scheduler.calls), (check_executor.BOUND_TO_A_NODE, []))

    def test_what_a_move_records_is_the_same_from_run_to_run_but_for_the_name_of_the_batch(self):
        self.scheduler(pending=True)
        states, events = [], []
        for name, batch in (("first", "b" * 32), ("second", "c" * 32)):
            config = self.job(name, batch=batch, job_id="4711")
            execution._save(Path(config["job_dir"]) / check_executor.STATE, {
                **self.place(config), "node_moves": [{"from": {"cpu": "one"}, "to": nodes.HERE}], "time_limit_minutes": 240})
            execution._save(Path(config["job_dir"]) / "public.json", {"job_id": "e" * 32, "status": "running", "events": []})
            error = CheckExecutorUnavailable("the node wrote no result (the batch ended node_fail) (see check-batches/"
                                             + batch + "/batch.log)")
            states.append(check_executor.fall_back(config, error))
            execution.checks_moved(config["job_dir"])(states[-1], error)
            self.assertEqual(self.place(config), states[-1])
            events.append([(event["phase"], event["message"], event["codes"])
                           for event in execution._read(Path(config["job_dir"]) / "public.json")["events"]])
            # The batch the job had sent is cancelled and its record closed; the kinds it had settled on stay on record.
            self.assertTrue(execution._read(Path(config["job_dir"]) / check_executor.BATCHES / batch / "job.json")["ended"])
            self.assertEqual(sorted(states[-1]), ["confirmed", "kind", "moved_from", "node_moves", "reason", "requested"])
        self.assertEqual(events[0], events[1])
        self.assertEqual(len(events[0]), 1)
        self.assertNotEqual(states[0], states[1])
        self.assertEqual(*({**state, "reason": state["reason"].replace(batch, "<batch>")}
                           for state, batch in zip(states, ("b" * 32, "c" * 32))))
        self.assertEqual(states[0]["reason"], "fell back in the freeze: the node wrote no result (the batch ended "
                         "node_fail) (see check-batches/" + "b" * 32 + "/batch.log)")

    def test_a_job_does_not_move_while_the_scheduler_may_still_run_a_batch_of_it(self):
        error = CheckExecutorUnavailable("the scheduler stopped answering while the batch ran")
        # A batch that was running when the job gave it up: the scheduler ends it over some polls, and
        # the job moves once the scheduler shows it no more.
        scheduler = self.scheduler(pending=True, ending=3)
        config = self.job("being-ended", job_id="4711")
        self.assertEqual(check_executor.fall_back(config, error)["kind"], "local")
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "4711"]])
        self.assertEqual([argv[2] for argv in scheduler.ran("squeue")], ["--jobs=4711"] * 5)  # once before the cancel
        # A batch whose submission was interrupted is asked about by its name, the only one it has.
        scheduler = self.scheduler(pending=True, ending=2)
        config = self.job("no-id", batch="d" * 32)
        self.assertEqual(check_executor.fall_back(config, error)["kind"], "local")
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "--name=nanolize-checks-" + "d" * 32]])
        self.assertEqual([argv[2] for argv in scheduler.ran("squeue")], ["--name=nanolize-checks-" + "d" * 32] * 3)
        # A scheduler that takes no cancel: the batch may still start, or still run, in the job's trees.
        scheduler = self.scheduler(pending=True, deaf=True)
        config = self.job("not-cancelled", job_id="4711")
        with patch.object(check_executor, "GONE_SECONDS", 0.2):
            self.assertIsNone(check_executor.fall_back(config, error))
        self.assertEqual(error.kept, check_executor.NOT_GONE)
        self.assertEqual((self.place(config)["kind"], self.place(config)["avoid"]), ("slurm", ["node-b"]))
        self.assertGreater(len(scheduler.ran("scancel")), 1)  # asked again while it waited
        # in_freeze raises what the batch raised where the job did not move, and captures once.
        captures = []

        def capture():
            captures.append(1)
            raise error
        with patch.object(check_executor, "GONE_SECONDS", 0.2), self.assertRaises(CheckExecutorUnavailable) as raised:
            check_executor.in_freeze(config, capture, self.fail)
        self.assertIs(raised.exception, error)
        self.assertEqual(len(captures), 1)


class ToldTests(unittest.TestCase):
    """What a job that failed in its freeze for its node is told, by why it was not moved."""
    synthetic_worker = __import__("test_execution_control").ExecutionControlTests.synthetic_worker

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_a_batch_that_ran_out_in_the_freeze_is_told_what_helps_and_not_to_wait_for_the_scheduler(self):
        # The scheduler ran the batch: nothing is gained by asking it whether it takes one. Before, the
        # message and the skill sent a host to wait and submit again, and the new job ran out the same way.
        directory = self.synthetic_worker()
        config = json.loads((directory / "config.json").read_text())
        (directory / "config.json").write_text(json.dumps({**config, "check_executor": {"kind": "slurm"}}))
        (directory / "worktree").mkdir()
        stopped = check_executor._RanOut("the batch ran past its time on the node", 6)
        with patch.object(execution, "_pipeline", side_effect=stopped), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        error = json.loads((directory / "public.json").read_text())["error"]
        self.assertIn("The scheduler ran the batch, and the batch was not done in the time it had asked for: a new job "
                      "with the same settings asks for the same time and ends the same way. Give the next one a longer "
                      "time for a batch (check_executor time_minutes), or leave its check_executor at auto", error)
        self.assertLess(error.index("ends the same way"), error.index("This job cannot be resumed"))

    def test_a_job_that_was_not_moved_is_told_why_and_what_to_do(self):
        cases = (  # (the job's setting, what fall_back said on the error, what the job is told, what it is not told)
            ("slurm", check_executor.ASKED_FOR_A_NODE, "Its owner asked for a compute node (check_executor slurm)", "local."),
            ("slurm", None, "Its owner asked for a compute node (check_executor slurm)", "local."),
            ("auto", check_executor.NEEDS_A_GPU, "Its checks need a GPU, which this machine has not", "check_executor local"),
            ("auto", check_executor.NOT_GONE, "the scheduler did not show that the batches the job had sent are gone",
             "check_executor auto"),
            # Its batch was ended for its memory: what the next job changes is its memory or its checks at once.
            ("auto", check_executor.HELD_TOO_MUCH,
             "Its checks were not moved to this machine: as many of them at once would hold as much memory here, beside "
             "the job's own worker. A new job with the same settings asks for the same memory and ends the same way. "
             "Give the next job more memory for a batch (check_executor memory_mb), or fewer checks at once in as much "
             "memory: a lower check_executor workers where the batch was one of checks, a lower check_validation "
             "max_workers where it was the knockout matrix, and with either memory_mb at the megabytes this batch had, "
             "since a job that names no memory asks by the most it runs at once, which may then be less than this batch "
             "had.", "check_executor local"),
            ("slurm", check_executor.HELD_TOO_MUCH, "Give the next job more memory for a batch (check_executor memory_mb)",
             "Its owner asked for a compute node"),
            ("auto", None, "Start it again once the scheduler can run a batch, or with check_executor local.", "Its owner"))
        for number, (kind, kept, told, untold) in enumerate(cases):
            with self.subTest(kind=kind, kept=kept):
                self.base = Path(self.base) / str(number)
                self.base.mkdir()
                directory = self.synthetic_worker()
                config = json.loads((directory / "config.json").read_text())
                (directory / "config.json").write_text(json.dumps({**config, "check_executor": {"kind": kind}}))
                (directory / "worktree").mkdir()  # its freeze is under way
                stopped = CheckExecutorUnavailable("the node wrote no result (see check-batches/" + "a" * 32 + "/batch.log)")
                if kept:
                    stopped.kept = kept
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), ("failed", None, False))
                # (What the executor said ends where the path begins; the bracket that went with it is closed.)
                self.assertIn("could not be used while it was being frozen (the node wrote no result (see <path>)), and "
                              "nothing continues a job from there.", record["error"])
                self.assertIn(told, record["error"])
                self.assertNotIn(untold, record["error"])
                self.assertNotIn("a" * 32, record["error"])
                # And how it is started again: before, "start it again" named no step, and the one a host
                # tries first (a second Submit of its review) returns the job that failed.
                self.assertTrue(record["error"].endswith(
                    " This job cannot be resumed. Where it was submitted to a review by its owner "
                    "(submit_execution_review, the tool or the command), a second such submission of the same "
                    "selection is answered with this job: stop that review and start a new one for the same "
                    "selection, then submit. (A Submit of the review's page starts another job.)"), record["error"])
                self.assertNotIn("the same time and ends the same way", record["error"])  # no batch ran out here
                self.base = self.base.parent

    def test_a_job_whose_halved_batch_ended_another_way_is_told_of_its_memory_and_of_that_end(self):
        # What the record of such a job says, through the worker: that memory had ended the batch, what became
        # of the request that was sent once more, why nothing was moved, and what to give the next job.
        cases = ((CheckExecutorUnavailable("the batch did not start within 12000 s in the queue",
                                           cause=check_executor.QUEUE_LIMIT),
                  "Start the next job once the scheduler can run a batch."),
                 (check_executor._RanOut("the batch ran past its time on the node", 6),
                  "That request ran out of the time it had asked for: give the next job a longer time for a batch as well "
                  "(check_executor time_minutes)."))
        for number, (stopped, own) in enumerate(cases):
            with self.subTest(cause=stopped.cause):
                self.base = Path(self.base) / str(number)
                self.base.mkdir()
                directory = self.synthetic_worker()
                config = json.loads((directory / "config.json").read_text())
                (directory / "config.json").write_text(json.dumps({**config, "check_executor": {"kind": "auto"}}))
                (directory / "worktree").mkdir()  # its freeze is under way
                stopped.after_memory = {"memory_mb": 65536, "at_once": 16, "fewer": 8}
                stopped.kept = check_executor.HELD_TOO_MUCH  # what fall_back says of it (FallBackTests)
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                record = json.loads((directory / "public.json").read_text())
                self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), ("failed", None, False))
                self.assertIn(
                    "could not be used while it was being frozen (" + str(stopped) + "), and nothing continues a job from "
                    "there. The scheduler had ended that batch for its memory before (its processes held more than the "
                    "65536 MB it had asked for with 16 checks at once), and this was the request the job sent once more "
                    "with half of them at once (8) and the same memory. Its checks were not moved to this machine: as many "
                    "of them at once would hold as much memory here, beside the job's own worker. " + own + " A new job "
                    "with the same settings sends the batch with 16 checks at once again, and once more with 8 where the "
                    "scheduler ends it for its memory again. Give the next job more memory for a batch (check_executor "
                    "memory_mb, more than the 65536 MB this one had), or fewer checks at once than the 16 the batch ran "
                    "when the scheduler ended it, in as much memory: ", record["error"])
                for untold in ("check_executor local", "leave its check_executor at auto", "the same time and ends the same way"):
                    self.assertNotIn(untold, record["error"])
                self.assertTrue(record["error"].endswith("(A Submit of the review's page starts another job.)"))
                self.base = self.base.parent


if __name__ == "__main__":
    unittest.main()
