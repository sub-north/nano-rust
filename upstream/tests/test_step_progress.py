# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A4: a long step says how far it is in one field of the job's public record, never in an event.

Before, a capture said one event when it began and nothing until it ended, and a design nothing between
"Accepted ..." and its end: in four jobs 94 to 97 percent of the time passed in gaps of more than two minutes
between two public events, and one job was cancelled after 3 hours 15 minutes of such a gap. The events a
job says are pinned by the tests of its course, so progress is a field: ``step_progress`` of public.json,
written while the step runs and taken out when it ends.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_next_candidates as candidates
import test_regressions_freeze as frozen
from check_scenes import beside_the_tree
from nanolize import check_executor, execution, verification
from nanolize import leaf_test_validity as validity
from nanolize.job_tools import freeze, invoke, verify


class StepProgressFieldTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)
        execution._save(self.job / "public.json", {"status": "running", "phase": "baseline", "events": [
            {"phase": "baseline", "message": "Capturing.", "time": "t"}]})

    def record(self):
        return json.loads((self.job / "public.json").read_text())

    def test_the_field_is_written_without_an_event_and_taken_out_when_the_step_ends(self):
        execution.step_progress(self.job, "capture_baseline", stage="knockouts", knockouts={"leaves": 5, "leaves_done": 2})
        record = self.record()
        said = record["step_progress"]
        self.assertEqual({key: said[key] for key in ("tool", "stage", "knockouts")},
                         {"tool": "capture_baseline", "stage": "knockouts", "knockouts": {"leaves": 5, "leaves_done": 2}})
        self.assertRegex(said["updated"], r"^\d{4}-\d\d-\d\dT")
        self.assertEqual((record["status"], record["phase"], len(record["events"])), ("running", "baseline", 1))
        # An event that follows keeps the field: it is the step that takes it out.
        execution._event(self.job, "baseline", "Still capturing.")
        self.assertEqual(self.record()["step_progress"]["tool"], "capture_baseline")
        execution.step_progress(self.job, None)
        record = self.record()
        self.assertNotIn("step_progress", record)
        self.assertEqual(len(record["events"]), 2)
        execution.step_progress(self.job, None)  # nothing to take out: nothing written
        self.assertEqual(self.record(), record)

    def test_a_terminal_record_and_a_record_that_cannot_be_read_are_left_alone(self):
        execution._update_public(self.job, lambda record: {**record, "status": "cancelled"})
        before = (self.job / "public.json").read_bytes()
        execution.step_progress(self.job, "capture_baseline", stage="checks")
        self.assertEqual((self.job / "public.json").read_bytes(), before)
        execution.step_progress(self.job / "nowhere", "capture_baseline", stage="checks")  # no job there: no error
        (self.job / "public.json").write_text("{ not json")
        execution.step_progress(self.job, "capture_baseline", stage="checks")  # nothing a step fails for


    def test_a_record_that_leaves_running_keeps_no_progress(self):
        # The step takes its field out when it ends, and cannot where its worker was killed, the record ended
        # first or the step goes on in the background of a worker that stopped. Such a record kept, for good or
        # through a resume until the job's next capture ended, how far a step "is" that no longer ran.
        for settle in (lambda record: execution._with_event(record, "baseline", "The worker was lost.", "failed"),
                       lambda record: execution._with_event(record, "baseline", "Cancelled.", "cancelled"),
                       lambda record: execution._paused(record, "Waiting for its owner."),
                       lambda record: execution._with_event(record, "queued", "Resumed.", "queued")):
            execution._save(self.job / "public.json", {"status": "running", "phase": "baseline", "events": []})
            execution.step_progress(self.job, "capture_baseline", stage="knockouts")
            self.assertIn("step_progress", self.record())
            execution._update_public(self.job, settle)
            self.assertNotIn("step_progress", self.record())
            # A step that is still on its way in the background says nothing into a record that ended.
            execution.step_progress(self.job, "capture_baseline", stage="knockouts")
            self.assertEqual("step_progress" in self.record(), self.record()["status"] == "queued")


class StepProgressJobTests(frozen.DesignJob):
    """The freeze of a controller job whose leaf extra has no valid test, with every progress write recorded."""

    def told(self):
        """Run the block with every step_progress call recorded as (tool, fields), written as it would be."""
        said, real = [], execution.step_progress

        def record(job_dir, tool, **fields):
            said.append((tool, json.loads(json.dumps(fields))))
            return real(job_dir, tool, **fields)
        return said, patch.object(execution, "step_progress", side_effect=record)

    def events(self, directory):
        return json.loads((directory / "public.json").read_text())["events"]

    def test_a_capture_says_its_stage_and_how_far_its_knockouts_are_in_the_field_alone(self):
        config, directory = self.design_job()
        self.op(config, "create_workspace")
        said, recording = self.told()
        before = len(self.events(directory))
        with recording, patch.object(freeze, "PROGRESS_SECONDS", 0):
            self.op(config, "capture_baseline")
        # It starts with the checks, goes on to the knockouts, and the field is gone when the step ends.
        self.assertEqual(said[0], ("capture_baseline", {"stage": "checks"}))
        self.assertEqual(said[-1], (None, {}))
        self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))
        knocked = [fields for tool, fields in said if tool == "capture_baseline" and fields.get("stage") == "knockouts"]
        self.assertTrue(knocked)
        first, last = knocked[0]["knockouts"], knocked[-1]["knockouts"]
        self.assertEqual((first["pairs"], first["leaves"], first["leaves_done"]), ("declared", 2, 0))
        self.assertRegex(first["budget_ends"], r"^\d{4}-\d\d-\d\dT")
        # Both leaves were knocked out against their declared checks, and no kill is left to confirm at the end.
        declared = [item["knockouts"] for item in knocked if item["knockouts"]["pairs"] == "declared"]
        self.assertEqual(max(item["leaves_done"] for item in declared), 2)
        self.assertGreaterEqual(max(item["kills_to_confirm"] for item in declared), 1)  # core's check kills core
        self.assertEqual(last["kills_to_confirm"], 0)
        # Counts, stage names and times only: nothing a session or a check wrote, no name of a leaf, check or file.
        text = json.dumps(said)
        for name in ("core", "extra", "contract", ".py", str(directory)):
            self.assertNotIn(name, text.replace("core.py", ".py") if name == "core" else text, name)
        # And no event more than the capture said before (the events of a job's course are pinned by its tests).
        self.assertEqual([event["message"][:40] for event in self.events(directory)[before:]],
                         ["Capturing the original baseline in the o"])

    def test_a_design_says_its_stage_its_round_and_how_far_the_knockouts_of_its_trials_are(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        said, recording = self.told()
        with recording, patch.object(freeze, "PROGRESS_SECONDS", 0):
            designed = self.op(config, "design_leaf_tests")
        self.assertTrue(designed["plan_changed"])
        self.assertEqual(said[0], ("design_leaf_tests", {"stage": "design"}))
        self.assertEqual(said[-1], (None, {}))
        design = [fields for tool, fields in said if tool == "design_leaf_tests"]
        # The design's own stages, each with its round and counts (leaf_test_design.design_tests): first the
        # designers of round 1, one session for the one leaf, then the trial of the file they wrote.
        stages = [(fields["stage"], fields.get("round")) for fields in design]
        self.assertEqual(stages[1], ("designers", 1))
        self.assertEqual({key: design[1][key] for key in ("leaves", "sessions")}, {"leaves": 1, "sessions": 1})
        self.assertIn(("trial", 1), stages)
        self.assertLessEqual({stage for stage, _ in stages},
                             {"design", "designers", "trial", "review", "final_trial", "exclusion_review"})
        # What was said of a stage is gone with it: no trial's field says the designers' sessions.
        self.assertTrue(all("sessions" not in fields for fields in design if fields["stage"] == "trial"))
        self.assertTrue(all(value is not None for fields in design for value in fields.values()))
        trials = [fields for fields in design if "knockouts" in fields]
        self.assertTrue(trials)  # the trial of the designed file knocked its leaf out
        self.assertEqual({fields["stage"] for fields in trials} - {"trial", "final_trial"}, set())
        # When a trial's matrix is over, the field says the stage alone again: no counts of a matrix that
        # ended, with a budget end in the past, while the design goes on.
        last = max(index for index, fields in enumerate(design) if "knockouts" in fields)
        self.assertEqual(design[last + 1], {key: value for key, value in design[last].items() if key != "knockouts"})
        self.assertTrue(all(fields.get("stage") != "knockouts" for tool, fields in said if tool))  # a capture's stage
        self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))

    def test_a_step_that_is_refused_or_fails_leaves_no_field_behind(self):
        config, directory = self.design_job()
        self.op(config, "create_workspace")
        with patch.object(freeze.guard, "capture", side_effect=RuntimeError("the node went away")), \
                self.assertRaisesRegex(RuntimeError, "the node went away"):
            invoke(config, "capture_baseline")
        self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))
        self.op(config, "capture_baseline")
        refused = invoke(config, "design_leaf_tests", {"leaves": ["nowhere"]})
        self.assertEqual(refused["outcome"], "blocked")
        self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))

    def test_a_stop_of_the_job_raised_under_a_progress_write_goes_on_and_any_other_failure_changes_nothing(self):
        # A worker's stop is raised in the main thread wherever that thread is, also inside a write of the
        # field. Everything raised under the report was suppressed: the capture ran on in a job that was told
        # to stop, and after a stop for the deadline nothing watched it any more.
        config, directory = self.design_job()
        self.op(config, "create_workspace")
        real = execution.step_progress

        # Every stop of a worker (execution.WORKER_STOPS): the owner's cancel, and the watchdog's failure,
        # which is a RuntimeError and was still taken for a failed write.
        for stop in (execution.JobCancelled("the owner cancelled"),
                     execution.ResourceTrackingFailed("Owned resource tracking failed")):
            def stopped(job_dir, tool, stop=stop, **fields):
                if fields.get("stage") == "knockouts":
                    raise stop
                return real(job_dir, tool, **fields)
            with self.subTest(stop=type(stop).__name__), patch.object(execution, "step_progress", side_effect=stopped), \
                    patch.object(freeze, "PROGRESS_SECONDS", 0), self.assertRaises(type(stop)):
                invoke(config, "capture_baseline")
            self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))

        def broken(job_dir, tool, **fields):
            if fields.get("stage") == "knockouts":
                raise TypeError("a record nobody expected")
            return real(job_dir, tool, **fields)
        with patch.object(execution, "step_progress", side_effect=broken), patch.object(freeze, "PROGRESS_SECONDS", 0):
            self.assertEqual(self.op(config, "capture_baseline")["outcome"], "ready")

    def test_knockouts_outside_a_job_step_tell_nobody(self):
        self.assertIsNone(validity.PROGRESS.get())





class ComparisonProgressTests(candidates.NextJob, unittest.TestCase):
    """A comparison with the original says how many of its checks have their result, of how many, and how many
    may run at once: in the field alone, and gone when the step ends."""

    def told(self):
        said, real = [], execution.step_progress

        def record(job_dir, tool, **fields):
            said.append((tool, json.loads(json.dumps(fields))))
            return real(job_dir, tool, **fields)
        return said, patch.object(execution, "step_progress", side_effect=record)

    def test_a_comparison_counts_its_checks_in_the_field_alone(self):
        self.start(max_attempts=3)
        self.candidate()
        before = [event["message"] for event in json.loads((self.job_dir / "public.json").read_text())["events"]]
        said, recording = self.told()
        with recording, patch.object(freeze, "PROGRESS_SECONDS", 0):
            self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(said[0], ("compare_behavior", {"stage": "checks"}))
        self.assertEqual(said[-1], (None, {}))
        counted = [fields["checks"] for tool, fields in said if tool == "compare_behavior" and "checks" in fields]
        self.assertTrue(counted)
        total = counted[0]["total"]
        self.assertGreaterEqual(total, 1)
        self.assertEqual((counted[0]["done"], counted[-1]["done"]), (0, total))
        self.assertEqual({item["total"] for item in counted}, {total})
        self.assertTrue(all(set(item) == {"total", "done", "at_once"} and item["at_once"] >= 1 for item in counted))
        # Counts only: no name of a check, a file or a capability.
        text = json.dumps(said)
        for name in ("contract", ".py", "core", str(self.job_dir)):
            self.assertNotIn(name, text, name)
        record = json.loads((self.job_dir / "public.json").read_text())
        self.assertNotIn("step_progress", record)
        # And no event more than a comparison says without it: that it began, and what it found.
        self.assertEqual([event["message"][:30] for event in record["events"][len(before):]],
                         ["Comparing this candidate with ", "The full comparison of candida"])
        # The page reads the counts as they are, and nothing else of the field.
        from nanolize import run_dashboard
        shown = run_dashboard._step_progress({"step_progress": {"tool": "compare_behavior", "stage": "checks", "updated": "t",
                                                               "checks": {**counted[1], "place": "compute_node", "names": ["PRIVATE"]}}})
        self.assertEqual(shown, {"tool": "compare_behavior", "stage": "checks", "checks": {**counted[1], "place": "compute_node"}})
        # Of the knockouts also when the time they are given ends (the page says how long a step may still run):
        # a time as the job wrote it, and nothing that is no time.
        knocked = lambda ends: run_dashboard._step_progress({"step_progress": {"tool": "capture_baseline", "stage": "knockouts", "knockouts": {
            "leaves": 9, "leaves_done": 2, "budget_ends": ends}}})["knockouts"]
        self.assertEqual(knocked("2026-11-23T10:30:00+00:00"), {"leaves": 9, "leaves_done": 2, "budget_ends": "2026-11-23T10:30:00+00:00"})
        for no_time in (None, "soon", "2026-11-23T10:30:00", 1763000000, ["2026-11-23T10:30:00+00:00"]):
            self.assertEqual(knocked(no_time), {"leaves": 9, "leaves_done": 2}, no_time)


class Written:
    """A step's reporter over a job's record, with every write of the field recorded as it is made."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.job = self.base / "job"
        self.job.mkdir()
        execution._save(self.job / "public.json", {"status": "running", "phase": "verifying", "events": []})
        self.written, real = [], execution.step_progress

        def record(job_dir, tool, **fields):
            if tool is not None:
                self.written.append(json.loads(json.dumps(fields)))
            return real(job_dir, tool, **fields)
        recording = patch.object(execution, "step_progress", side_effect=record)
        recording.start()
        self.addCleanup(recording.stop)
        self.ctx = SimpleNamespace(job_dir=self.job)


class TurnOfABatchTests(Written, unittest.TestCase):
    """A comparison's batch turns from one phase to the next without a check ending: from the copies to the
    tree, from the node to this machine. With the spacing of writes as a job has it (PROGRESS_SECONDS, never
    shortened here), the record said the phase that was over until the next check ended: "0 of 6 checks done,
    up to 3 at once" for the eight seconds, or the many minutes, of the tree's first check, and "on a compute
    node" of a batch this machine ran. A report that says another ``at_once`` or ``place`` is written at once."""

    def setUp(self):
        super().setUp()
        beside_the_tree(self)
        self.root = self.base / "tree"
        self.root.mkdir()
        (self.root / "data.txt").write_text("frozen\n")
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        self.checks = verification._checks([{"name": name, "argv": [sys.executable, "-B", "-c", "pass"], "timeout": 30}
                                            for name in ("a", "b", "alone")])
        # The spacing a job has, never shortened here. A batch of these checks takes a fraction of it, so a turn
        # is what gets a report past it; the tests look only at the reports a slower machine writes as well.
        self.assertGreaterEqual(freeze.PROGRESS_SECONDS, 5)

    def counted(self):
        """The counts written while the batch ran under the step's own reporter; ``a`` and ``b`` are marked."""
        del self.written[:]
        with check_executor.active(self.config), verify._counting(self.ctx):
            results = verification._run_checks(self.root, self.checks, {}, parallel={"a", "b"})
        self.assertEqual([item["status"] for item in results], ["passed"] * 3)
        self.assertEqual(self.written[0], {"stage": "checks"})
        self.assertTrue(all(fields["stage"] == "checks" for fields in self.written))  # what was said before stays said
        return [fields["checks"] for fields in self.written[1:]]

    def test_the_turn_from_the_copies_to_the_tree_is_written_at_once(self):
        counted = self.counted()
        self.assertEqual(counted[0], {"total": 3, "done": 0, "at_once": 2})
        # The first thing the record says of the tree is said as the tree begins: both passes of the copies stand
        # and no check of the tree has run yet. Before, it was said when the tree's first check had ended, if then.
        self.assertEqual(next((item for item in counted if item["at_once"] == 1), None), {"total": 3, "done": 2, "at_once": 1})

    def test_a_batch_no_copy_could_be_made_for_says_at_once_that_the_tree_runs_it(self):
        with patch.object(verification, "_copy_tree", side_effect=OSError(28, "No space left on device")):
            counted = self.counted()
        self.assertEqual(counted[:2], [{"total": 3, "done": 0, "at_once": 2}, {"total": 3, "done": 0, "at_once": 1}])

    def test_a_batch_the_node_gave_back_no_longer_says_a_compute_node(self):
        node = SimpleNamespace(settings={"workers": 6}, call=lambda *args, **options: None)
        with patch.object(check_executor, "remote", return_value=node):
            counted = self.counted()
        self.assertEqual(counted[:2], [{"total": 3, "done": 0, "at_once": 6, "place": "compute_node"},
                                       {"total": 3, "done": 0, "at_once": 2}])  # here, and before any check has run
        self.assertEqual(next((item for item in counted if item["at_once"] == 1), None), {"total": 3, "done": 2, "at_once": 1})
        self.assertNotIn("step_progress", json.loads((self.job / "public.json").read_text()))


class SpacingTests(Written, unittest.TestCase):
    """Which reports of a step reach the record, on a clock the test moves: the first, one that begins another
    stage or round, and one made PROGRESS_SECONDS or more after the last write. A comparison's count is spaced
    the same way, but for the report that says another ``at_once`` or ``place``."""

    def setUp(self):
        super().setUp()
        self.now = [1000.0]
        # freeze reads the time of a report from its own name ``time``: the clock of everything else goes on.
        clock = patch.object(freeze, "time", SimpleNamespace(monotonic=lambda: self.now[0], time=time.time, sleep=time.sleep))
        clock.start()
        self.addCleanup(clock.stop)

    def said(self, tool, first, reports):
        """The fields written by a step whose reports are ``reports``: (seconds since its start, who reports:
        the step itself or its knockouts, the fields), in order; without the write of its start."""
        del self.written[:]
        with freeze._telling(self.ctx, tool, **first) as report:
            for after, who, fields in reports:
                self.now[0] = 1000.0 + after
                (report if who == "step" else validity.PROGRESS.get())(**fields)
        self.assertEqual(self.written[0], first)
        return self.written[1:]

    def test_a_capture_s_and_a_design_s_reports_are_spaced_as_they_were(self):
        matrix = lambda done, **more: {"pairs": "declared", "leaves": 9, "leaves_done": done, "kills_to_confirm": 0, **more}
        capture = self.said("capture_baseline", {"stage": "checks"}, [
            (1.0, "knockouts", matrix(0)),                         # the stage turns to knockouts: written
            (2.0, "knockouts", matrix(1)),                         # within the spacing: remembered
            (5.9, "knockouts", matrix(2, place="compute_node")),   # a place, an at_once: of the knockouts, so no turn
            (5.95, "knockouts", {**matrix(3), "at_once": 4}),
            (6.0, "knockouts", matrix(4)),                         # five seconds after the last write: written
            (10.9, "knockouts", matrix(5)),
            (11.0, "knockouts", matrix(6)),                        # and again
            (11.5, "step", {"stage": "checks"}),                   # the capture begins again with its checks: written
            (11.6, "step", {"at_once": 3, "place": "compute_node"}),  # no count of checks: spaced as any report
        ])
        self.assertEqual(capture, [
            {"stage": "knockouts", "knockouts": matrix(0)},
            {"stage": "knockouts", "knockouts": matrix(4)},
            {"stage": "knockouts", "knockouts": matrix(6)},
            {"stage": "checks"}])
        design = self.said("design_leaf_tests", {"stage": "design"}, [
            (0.5, "step", {"stage": "designers", "round": 1, "leaves": 2, "sessions": 2}),  # a stage begins: written
            (1.0, "step", {"sessions": 1}),
            (4.0, "step", {"sessions": 0}),
            (4.5, "step", {"stage": "trial", "round": 1}),                # another stage: written, and the sessions are gone
            (5.0, "knockouts", matrix(0)),
            (9.4, "knockouts", matrix(3)),
            (9.5, "knockouts", matrix(4)),                                # five seconds after the last write
            (9.6, "knockouts", {"ended": True}),                          # the matrix is over: the stage alone, at once
            (9.7, "step", {"stage": "designers", "round": 2, "leaves": 1, "sessions": 1}),  # another round: written
            (14.6, "step", {"sessions": 0}),
            (14.7, "step", {"sessions": 0, "leaves": 1}),                 # five seconds after the last write
        ])
        self.assertEqual(design, [
            {"stage": "designers", "round": 1, "leaves": 2, "sessions": 2},
            {"stage": "trial", "round": 1},
            {"stage": "trial", "round": 1, "knockouts": matrix(4)},
            {"stage": "trial", "round": 1},
            {"stage": "designers", "round": 2, "leaves": 1, "sessions": 1},
            {"stage": "designers", "round": 2, "leaves": 1, "sessions": 0}])

    def test_a_comparison_s_count_is_spaced_but_for_the_report_of_another_phase(self):
        count = lambda done, at_once, **more: {"checks": {"total": 9, "done": done, "at_once": at_once, **more}}
        written = self.said("compare_behavior", {"stage": "checks"}, [
            (0.1, "step", count(0, 3, place="compute_node")),  # the first count
            (0.2, "step", count(0, 3)),                        # the node gave the batch back: no place any more
            (0.3, "step", count(1, 3)),                        # the same phase: within the spacing
            (4.0, "step", count(2, 3)),
            (5.2, "step", count(3, 3)),                        # five seconds after the last write
            (5.3, "step", count(4, 3)),
            (5.4, "step", count(4, 1)),                        # the tree begins: another at_once
            (5.5, "step", count(5, 1)),
            (10.3, "step", count(6, 1)),
            (10.4, "step", count(7, 1)),                       # five seconds after the write of the turn
        ])
        self.assertEqual(written, [{"stage": "checks", **item} for item in (
            count(0, 3, place="compute_node"), count(0, 3), count(3, 3), count(4, 1), count(7, 1))])


if __name__ == "__main__":
    unittest.main()
