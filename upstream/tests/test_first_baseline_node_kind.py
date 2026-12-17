# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job whose probe landed on the fewer of two kinds of compute node gets its first baseline without its owner.

Field report (an 11 hour job, checks on Slurm; a partition of two CPU models that no node feature
tells apart, the second in far more nodes). The probe landed on a node of the first model, and the
job expected that kind. The first batch of its baseline landed on the second model three times and
ran nothing there, as designed. It then went out as the job's own request, landed on the second
model again and ran the whole baseline and knockout matrix there, 17.5 minutes. The job's state
then named the second model, the guard's observations before and after the capture differed, the
capture was dropped (``OriginalChanged ... (environment)``) and the job, which nobody attended,
was paused (``waits_for: original_changed``) until a person resumed it. The plain resume was all
it took: the job expected the second model from then on.

The scheduler here runs every batch on this machine; the node its probe lands on says it has
another CPU model, so every later batch lands on "the other kind".
"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_check_executor as nodes
import test_check_executor_scheduler as scheduling
import test_next_contract as contracts
from nanolize import baseline_guard, check_executor, execution
from nanolize import capability_verification as scoped
from nanolize.job_tools import freeze, invoke, read_journal
from check_scenes import beside_the_tree

FEWER = "the CPU model of the partition's fewer nodes"
CHANGED = "The original's inputs or environment changed during its baseline capture (environment)"
FREEZE = ("create_workspace", "capture_baseline")


class Field(nodes.Scheduler):
    """The probe lands on a node of another CPU model than this machine's; every later batch lands
    on this machine."""

    def __call__(self, argv):
        answer = super().__call__(argv)
        if argv[0] == "sbatch" and self.requests[-1]["function"] == "probe":
            result = Path(argv[-1]).parent / "result.json"
            value = json.loads(result.read_text())
            result.write_text(json.dumps({**value, "node": {**value["node"], "cpu": FEWER}}))
        return answer


class OnNodes:
    """Jobs whose checks run on the nodes of a test's scheduler, and their freeze as a worker runs it."""

    def cluster(self, scheduler):
        self.addCleanup(scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "_command", scheduler),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_executor, "POLL_SECONDS", 0.05)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; these jobs are on nodes
        return scheduler

    def counted(self):
        """A check of the job that leaves a line each time it runs; ``self.runs()`` counts them."""
        ran = self.base / "ran"
        self.manifest["checks"].append({"name": "count", "capabilities": ["extra"], "compare": "exit", "argv": [
            sys.executable, "-B", "-c", "open(%r, 'a').write('x\\n')" % str(ran)]})
        self.runs = lambda: len(ran.read_text().splitlines()) if ran.exists() else 0

    def place(self):
        return json.loads((self.job_dir / check_executor.STATE).read_text())

    def events(self, code):
        return [event["message"] for event in execution._read(self.job_dir / "public.json")["events"]
                if event.get("codes") == [code]]

    def launch(self, config, steps=FREEZE):
        """One launch of the job: its worker, which runs ``steps`` (the real tools) in the place of the
        job's own. Returns the worker's exit status and the record it left."""
        def pipeline(config):
            try:
                return [invoke(config, tool) for tool in steps]
            finally:
                check_executor.release(config)  # as the job's pipeline does when a launch ends
        with patch.object(execution, "_pipeline", side_effect=pipeline), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            saved = {**config, "launch_generation": "d" * 32, "launch_owner": config["job_id"] + "-" + "d" * 32}
            execution._save(self.job_dir / "config.json", saved)
            status = execution._worker(self.job_dir / "config.json")
        execution._save(self.job_dir / "config.json", config)  # no backend launched this fixture's worker
        return status, self.owner.status(self.job["job_id"])

    def captured(self):
        """The result of the job's last capture_baseline, as its journal keeps it."""
        return [entry for entry in read_journal(self.job_dir) if entry.get("kind") == "op"
                and entry["tool"] == "capture_baseline"][-1]


class FirstBaselineTests(OnNodes, contracts.NextJob):
    """A real controller job, whose freeze a worker runs up to its first baseline capture."""

    def started(self, key="direct", **executor):
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": contracts.PASS},
                                     check_executor={"kind": "slurm", "queue_timeout": 1, **executor})
        self.job, config = self.direct_job(self.owner, key)
        self.job_dir = Path(config["job_dir"])
        return config

    def baseline(self):
        """The job's original baseline: its results and the environment they were observed in."""
        summary = execution._read(self.job_dir / "baseline-result.json")
        return execution._read(Path(summary["original_baseline_path"]))

    def test_the_first_baseline_is_captured_on_the_kind_the_scheduler_gives_the_job_and_nothing_runs_twice(self):
        self.counted()
        # A job whose probe landed on the kind every batch lands on: what a capture runs, and how often.
        self.cluster(nodes.Scheduler(node={"SLURMD_NODENAME": "node-b"}))
        status, _ = self.launch(self.started("probe-on-the-many"))
        usual, expected = self.runs(), self.captured()["result"]
        self.assertEqual((status, expected["outcome"]), (0, "ready"))
        self.assertFalse({"node_kind_moves", "captured_again"} & set(expected))
        self.assertNotIn("node_moves", self.place())
        for key, keep_alive in (("allocations-stay", {}), ("a-job-for-each-batch", {"keep_alive": 0})):
            with self.subTest(**keep_alive):
                scheduler = self.cluster(Field(node={"SLURMD_NODENAME": "node-b"}))
                before = self.runs()
                status, record = self.launch(self.started("probe-on-the-few-" + key, **keep_alive))
                # Before: the worker ended 1 with the job paused, waits_for original_changed, after the
                # checks had run once on the other kind for a capture that was not kept.
                self.assertEqual((status, record["status"], record.get("waits_for")), (0, "running", None))
                self.assertFalse((self.job_dir / "failure.json").exists())
                self.assertEqual(self.captured()["result"], {**expected, "node_kind_moves": 1})
                self.assertEqual(self.runs() - before, usual)  # every check ran as often as in any capture
                # Three submissions landed on the other kind and ran nothing; then the batch ran there.
                self.assertEqual([request["function"] for request in scheduler.requests][:4],
                                 ["probe", "_run_checks", "_run_checks", "_run_checks"])
                if not keep_alive:  # the allocation that waited on that kind took it: nothing was queued again
                    self.assertEqual(len(scheduler.ran("sbatch")), 1 + check_executor.OTHER_NODE_TRIES)
                # The baseline was observed where its checks ran, before them and after them.
                environment = self.baseline()["environment"]["check_executor"]
                self.assertEqual(environment, {"kind": "slurm", "node": nodes.HERE})
                self.assertFalse([issue for issue in self.baseline().get("issues", [])
                                  if issue["code"].startswith("environment_changed")])
                # The owner chose nothing here, so the record says what happened, and why.
                state = self.place()
                [move] = state["node_moves"]
                self.assertEqual((state["node"], move["from"]["cpu"], move["to"], move["batch"], move["submissions"]),
                                 (nodes.HERE, FEWER, nodes.HERE, "_run_checks", 3))
                self.assertEqual(move["nodes"], ["node-b"] * 3)
                [said] = self.events("check_node_kind_moved")
                for words in ("reached no compute node of the kind the job expected (its probe's) in 3 submissions",
                              "Nothing ran on the kind it landed on", "instead of " + FEWER, str(nodes.HERE["cpu"]),
                              "check-executor.json (node_moves)"):
                    self.assertIn(words, said)
                self.assertNotIn("node-b", said)  # an event names no node
                self.assertEqual(self.events("baseline_captured_again"), [])
        # The freeze goes on from that baseline.
        config = execution._read(self.job_dir / "config.json")
        for tool in ("design_leaf_tests", "seal_contract"):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        self.assertTrue(execution._has_checkpoint(self.job_dir))

    def spent(self, config):
        """The job has moved as often as a job may: its probe ran, and its state says so."""
        with check_executor.active(config):
            check_executor.resolved(config)
        moves = [{"from": {"cpu": "one"}, "to": {"cpu": "another"}}] * check_executor.KIND_MOVES
        execution._save(self.job_dir / check_executor.STATE, {**self.place(), "node_moves": moves})
        return moves

    def test_a_first_capture_that_ended_on_another_kind_all_the_same_is_made_again_by_the_job(self):
        # The moves are used up, so the batch runs where it landed, as every batch did before: the capture
        # began on one kind and ended on another and is not kept. Before: the job was paused for a resume.
        self.counted()
        self.cluster(nodes.Scheduler(node={"SLURMD_NODENAME": "node-b"}))
        self.launch(self.started("probe-on-the-many"))
        usual, expected = self.runs(), self.captured()["result"]
        self.cluster(Field(node={"SLURMD_NODENAME": "node-b"}))
        config = self.started("probe-on-the-few")
        moves = self.spent(config)
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            status, record = self.launch(config)
        self.assertEqual((status, record["status"], record.get("waits_for")), (0, "running", None))
        self.assertEqual(self.captured()["result"], {**expected, "captured_again": 1})
        self.assertEqual((kernel.call_count, self.runs() - usual), (2, 2 * usual))  # one capture dropped, one kept
        self.assertEqual((self.place()["node"], self.place()["node_moves"]), (nodes.HERE, moves))
        self.assertEqual(self.baseline()["environment"]["check_executor"], {"kind": "slurm", "node": nodes.HERE})
        [said] = self.events("baseline_captured_again")
        for words in ("ended on another kind of compute node than its capture began on",
                      "nothing of that capture is kept", "captures its baseline again by itself", "(1 of at most 2 times)"):
            self.assertIn(words, said)
        self.assertEqual(self.events("check_node_kind_moved"), [])

    def test_on_three_kinds_of_node_a_job_moves_twice_captures_again_once_and_has_its_baseline(self):
        # Never the kind the job expects: its probe's, then B, then C. Two moves that run nothing; then
        # the batch runs where it lands, that capture is dropped, and the next one holds.
        self.counted()
        self.cluster(nodes.Scheduler())
        self.launch(self.started("one-kind", keep_alive=0))
        usual, expected = self.runs(), self.captured()["result"]
        self.cluster(scheduling.Elsewhere("B", "B", "B", "C", "C", "C", "D"))
        status, record = self.launch(self.started("three-kinds", keep_alive=0))
        self.assertEqual((status, record["status"], record.get("waits_for")), (0, "running", None))
        self.assertEqual(self.captured()["result"], {**expected, "node_kind_moves": 2, "captured_again": 1})
        self.assertEqual(self.runs() - usual, 2 * usual)  # the moves ran nothing; one capture was dropped
        self.assertEqual([(move["from"]["cpu"], move["to"]["cpu"]) for move in self.place()["node_moves"]],
                         [(nodes.HERE["cpu"], "B"), ("B", "C")])
        self.assertEqual(self.place()["node"], nodes.HERE)  # where the batch ran in the end
        first, second = self.events("check_node_kind_moved")
        self.assertIn("the kind the job expected (its probe's)", first)
        self.assertIn("the kind the job expected (the one it had settled on before)", second)
        self.assertIn("cpu C instead of B", second)
        self.assertEqual(len(self.events("baseline_captured_again")), 1)
        self.assertEqual(self.baseline()["environment"]["check_executor"], {"kind": "slurm", "node": nodes.HERE})

    def resume(self):
        with patch.object(self.owner, "_start", return_value=None) as started:
            self.owner.resume(self.job["job_id"])
        started.assert_called_once()

    def test_a_first_capture_that_keeps_ending_on_another_kind_pauses_the_job_after_three_captures(self):
        self.cluster(nodes.Scheduler())
        config = self.started()
        ended = baseline_guard.PlaceChanged(CHANGED + ": only the kind of compute node its checks ran on")
        with patch.object(baseline_guard, "capture", side_effect=ended) as capture:
            status, record = self.launch(config)
        self.assertEqual(capture.call_count, 1 + freeze.RECAPTURES)
        self.assertEqual((status, record["status"], record["resume_available"], record["pause"]["reason"]),
                         (1, "paused", True, "original_changed"))
        self.assertEqual(len(self.events("baseline_captured_again")), freeze.RECAPTURES)
        said = record["events"][-1]["message"]
        for words in ("(environment): only the kind of compute node its checks ran on, in each of the 3 captures the "
                      "job made (it captured again by itself after the first)", "Nothing of those captures was kept",
                      "Nothing has to be repaired: resume the job and its baseline is captured again",
                      "(nodelist, exclude, constraint)"):
            self.assertIn(words, said)
        self.assertNotIn("once the cause is gone", said)  # there is none to wait for
        self.resume()

    def test_any_other_change_of_the_original_pauses_the_job_at_once_as_before(self):
        self.cluster(nodes.Scheduler())
        for key, error in (("environment", baseline_guard.OriginalChanged(CHANGED)),
                           ("files", baseline_guard.OriginalChanged(CHANGED.replace("(environment)", "(tree)")))):
            with self.subTest(changed=key):
                config = self.started(key)
                with patch.object(baseline_guard, "unchanged", side_effect=error), \
                        patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
                    status, record = self.launch(config)
                self.assertEqual(kernel.call_count, 1)  # the checks ran once: nothing is captured again
                self.assertEqual((status, record["status"], record["resume_available"], record["pause"]["reason"]),
                                 (1, "paused", True, "original_changed"))
                self.assertEqual(execution._read(self.job_dir / "failure.json"),
                                 {"type": "OriginalChanged", "message": str(error)})
                self.assertEqual(self.events("baseline_captured_again"), [])
                said = record["events"][-1]["message"]
                self.assertEqual(said, str(error) + ". Nothing of that capture was kept, and what the job froze "
                                 "before it stands. Resume the job once the cause is gone: its baseline is captured again.")
                self.resume()

    def test_a_check_that_changes_what_it_reads_pauses_the_job_on_the_kind_it_moved_to(self):
        beside_the_tree(self)
        # A change of the original itself, under the capture of a job that moved first: the move runs
        # nothing and the capture begins again, its checks run once, and what they changed pauses the job.
        self.counted()
        self.cluster(nodes.Scheduler(node={"SLURMD_NODENAME": "node-b"}))
        self.launch(self.started("unchanged"))
        usual = self.runs()
        read = self.base / "read-and-written.txt"
        read.write_text("0")
        self.manifest["checks"].append({"name": "writes-what-it-reads", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-B", "-c",
                                                 "import sys; open(sys.argv[1], 'a').write('1')", str(read)]})
        self.cluster(Field(node={"SLURMD_NODENAME": "node-b"}))
        status, record = self.launch(self.started("changed"))
        self.assertEqual((status, record["status"], record["resume_available"], record["pause"]["reason"]),
                         (1, "paused", True, "original_changed"))
        failure = execution._read(self.job_dir / "failure.json")
        self.assertEqual((failure["type"], failure["message"]), (
            "OriginalChanged", "The original's inputs or environment changed during its baseline capture (named_files)"))
        self.assertEqual((self.runs() - usual, len(read.read_text()) - 1), (usual, usual))  # one capture's runs
        self.assertEqual((len(self.events("check_node_kind_moved")), self.events("baseline_captured_again")), (1, []))
        self.assertEqual(self.place()["node"], nodes.HERE)
        self.assertIn("Resume the job once the cause is gone", record["events"][-1]["message"])

    def test_once_a_baseline_exists_a_batch_that_ends_on_another_kind_is_a_change_as_before(self):
        self.counted()
        self.cluster(nodes.Scheduler(node={"SLURMD_NODENAME": "node-b"}))
        config = self.started()
        self.assertEqual(self.launch(config)[0], 0)
        usual, first = self.runs(), self.captured()["result"]["artifact"]
        # The job's kind is the one its baseline was observed on, and the next capture's batch lands on
        # another one three times: it runs where it landed, the job's state says so, and the capture,
        # begun on one kind and ended on another, is not kept. Nothing moves the job, nothing is made again.
        execution._save(self.job_dir / check_executor.STATE, {**self.place(), "node": {**nodes.HERE, "cpu": FEWER}})
        unbound = []
        capture = baseline_guard.capture

        def watched(*arguments, **options):
            unbound.append(dict(check_executor._UNBOUND))
            return capture(*arguments, **options)
        with patch.object(baseline_guard, "capture", side_effect=watched), \
                self.assertRaisesRegex(baseline_guard.PlaceChanged, "only the kind of compute node its checks ran on"):
            invoke(config, "capture_baseline", {"force": True})
        self.assertEqual(unbound, [{}])  # one capture, and the kind bound it
        self.assertEqual(self.runs() - usual, usual)  # its checks ran, on the other kind
        self.assertEqual(self.place()["node"], nodes.HERE)
        self.assertNotIn("node_moves", self.place())
        self.assertEqual([self.events(code) for code in ("check_node_kind_moved", "baseline_captured_again")], [[], []])
        self.assertEqual([item["id"] for item in freeze.ledger.index(read_journal(self.job_dir))
                          if item["kind"] == "baseline"], [first])


class FixedJobTests(OnNodes, unittest.TestCase):
    """A fixed job captures its one baseline in the shared worktree, and nothing captures it again."""
    setUp = nodes.JobTests.setUp
    git, write_runner, controller, selection = (nodes.JobTests.git, nodes.JobTests.write_runner,
                                                nodes.JobTests.controller, nodes.JobTests.selection)
    private, explain, direct_job = nodes.JobTests.private, nodes.JobTests.explain, nodes.JobTests.direct_job

    def finished(self, key):
        self.owner = self.controller(check_executor={"kind": "slurm", "queue_timeout": 1})
        self.job, config = self.direct_job(self.owner, key)
        self.job_dir = Path(config["job_dir"])
        execution._pipeline(config)
        result = self.owner.status(self.job["job_id"])
        baseline = execution._read(Path(execution._read(self.job_dir / "baseline-result.json")["original_baseline_path"]))
        return result, execution._read(self.job_dir / "verification.json"), baseline

    def test_a_fixed_job_whose_probe_landed_on_the_fewer_nodes_ends_as_one_whose_probe_did_not(self):
        self.cluster(nodes.Scheduler(node={"SLURMD_NODENAME": "node-b"}))
        usual, report, _ = self.finished("probe-on-the-many")
        self.assertEqual((usual["status"], report["status"]), ("completed_with_gaps", "checks_passed"), self.explain(usual))
        self.cluster(Field(node={"SLURMD_NODENAME": "node-b"}))
        result, moved, baseline = self.finished("probe-on-the-few")
        # Before: the baseline's batch ran on the other kind while the job expected the probe's, the
        # baseline recorded environment_changed_during_checks, and the job, whose baseline nothing
        # captures again, delivered a candidate its report calls unverified.
        self.assertEqual((result["status"], moved["status"]), ("completed_with_gaps", "checks_passed"), self.explain(result))
        self.assertEqual([(item["name"], item["status"]) for item in moved["checks"]],
                         [(item["name"], item["status"]) for item in report["checks"]])
        self.assertEqual(baseline["environment"]["check_executor"], {"kind": "slurm", "node": nodes.HERE})
        self.assertEqual([issue["code"] for issue in baseline.get("issues", [])], [])
        [move] = self.place()["node_moves"]
        self.assertEqual((move["from"]["cpu"], move["to"]), (FEWER, nodes.HERE))
        self.assertEqual(len(self.events("check_node_kind_moved")), 1)


if __name__ == "__main__":
    unittest.main()
