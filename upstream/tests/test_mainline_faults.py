# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four faults of the mainline that a fault-finding review of the branch reproduced, each pinned here.

1. An import whose worker was killed after its save sealed (no op line at all, only its start line) was not
   seen: the placeholder result of an operation without a line was read as the import's result, so the resumed
   main job counted no author call and wrote the first implementation again on top of the imported candidate.
2. A wait for the draft job that a hold ended, followed by the import the resumed job made, was two author calls
   to the advice: every import line without a result was given the job's one sealed import.
3. An unsafe first baseline turned the one design step into a not_run; after a forced capture that was safe
   again the mainline sealed without ever designing.
4. A draft job whose author session failed after it wrote files still ended draft_ready when the selection was
   one scope or the failure was in the last layer.
"""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_design_calls_job as jobs
from test_pair_jobs import Crash, PairJobs, fixture_crash
from test_parallel_mainline import scoped

from nanolize import execution, job_runner, pair, scopes
from nanolize.job_tools import JOURNAL, begin_session, freeze, invoke, read_state
from nanolize.job_tools import pair as tools
from nanolize.strategies import advice

MAINLINE = advice.CALLER


class KilledImportTests(PairJobs, unittest.TestCase):
    def resumed(self, kill):
        """The main job after its import sealed the draft and its worker ended before the outcome was sealed:
        with an exception (an op line, status error) or killed (``kill``: no op line, only the start line)."""
        self.submit(max_attempts=3)
        self.written()
        self.frozen(self.main)
        main_dir = Path(self.main["job_dir"])
        with patch.object(tools, "_sealed", side_effect=fixture_crash):
            with self.assertRaises(Crash):
                self.step(self.main, "import_draft")
        journal = main_dir / JOURNAL
        lines = journal.read_text().splitlines()
        last = json.loads(lines[-1])
        self.assertEqual((last["kind"], last["tool"], last["status"]), ("op", "import_draft", "error"))
        if kill:
            journal.write_text("\n".join(lines[:-1]) + "\n")
        begin_session(main_dir, "resume")
        return read_state(self.main)

    def check(self, kill):
        shape = scoped((), (1,))  # two scopes, scope-2 after scope-1: a job that would write layer by layer
        state = self.resumed(kill)
        op = next(op for op in state.history if op["tool"] == "import_draft")
        self.assertEqual(op["status"], "interrupted" if kill else "error")
        self.assertEqual(advice._imported(state, op).get("outcome"), "imported")
        # One author call, as the job sealed it, and the imported candidate is compared next.
        self.assertEqual([step["authors"] for step in advice.recorded(state)], [["initial"], []])
        self.assertEqual(state.progress["author_attempts"], 1)
        with patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(shape)):
            self.assertFalse(advice._authored(state)["layered"])
            step = advice.step(state)
        self.assertEqual((step.tool, step.params), ("compare_behavior", {}))

    def test_an_import_that_sealed_and_ended_with_an_error_is_the_jobs_first_implementation(self):
        self.check(kill=False)

    def test_an_import_that_sealed_and_whose_worker_was_killed_is_the_jobs_first_implementation(self):
        # Before: no author call was counted, and the step was an implement call of scope-1 on top of the import.
        self.check(kill=True)


class HeldImportTests(PairJobs, unittest.TestCase):
    def compared(self, held):
        """The main job after it imported a draft that fails a check and compared it; with ``held`` its first
        wait for the draft job was ended by the owner's hold, and the resumed job imported."""
        self.submit(max_attempts=2)
        self.frozen(self.draft)
        self.frozen(self.main)
        main_dir = Path(self.main["job_dir"])
        if held:
            execution._event(Path(self.draft["job_dir"]), "refactoring", "writing", status="running")
            job_runner.hold(main_dir)
            with patch.object(tools, "POLL", 0.05), self.assertRaises(execution.JobHeld):
                self.step(self.main, "import_draft")
            job_runner.release(main_dir)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad util")["outcome"], "completed")
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        self.assertEqual(self.call(self.draft, "finish_draft")["outcome"], "ready")
        begin_session(main_dir, "resume")
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")
        self.assertEqual(self.step(self.main, "compare_behavior")["outcome"], "regressed")
        return read_state(self.main)

    def check(self, held):
        state = self.compared(held)
        lines = [(op["status"], (op.get("result") or {}).get("outcome")) for op in state.history
                 if op["tool"] == "import_draft"]
        self.assertEqual(lines, [("stopped", None), ("ok", "imported")] if held else [("ok", "imported")])
        # One author call whatever the wait went through, so the repair the owner's limit of two still allows
        # is advised.
        self.assertEqual([step["authors"] for step in advice.recorded(state)], [["initial"], []])
        self.assertEqual(state.progress["author_attempts"], 1)
        advised = advice.advise(state)["next"]
        self.assertEqual((advised["action"], advised["reason"]), ("behavior_repair", "retrying_failed_checks"))
        self.assertEqual(advice.step(state).tool, "run_agent")

    def test_an_import_is_one_author_call(self):
        self.check(held=False)

    def test_a_wait_that_a_hold_ended_is_no_author_call(self):
        # Before: two calls for this job, and with the limit of two a delivery of the failing candidate.
        self.check(held=True)


class UnsafeBaselineDesignTests(jobs.DesigningJob):
    def test_an_unsafe_baseline_is_captured_again_before_the_design_and_the_design_is_made_once_it_is_safe(self):
        config, directory = self.job(jobs.REVISING)  # create_workspace and capture_baseline ran; leaf extra has no valid test
        with patch.object(freeze, "_unsafe", return_value=True):  # the baseline's checks changed frozen inputs
            # Before the design, not after it: a design that reads an unsafe baseline designs nothing.
            step = advice.step(read_state(config))
            self.assertEqual((step.tool, step.params), ("capture_baseline", {"force": True}))
            # A design made on it all the same (by hand, or by an earlier version's mainline) is no design:
            designed = invoke(config, "design_leaf_tests", {}, caller=MAINLINE)
            self.assertEqual((designed["outcome"], designed["reason"]), ("not_run", "unsafe_baseline"))
            step = advice.step(read_state(config))
            self.assertEqual((step.tool, step.params), ("capture_baseline", {"force": True}))
            invoke(config, "capture_baseline", {"force": True}, caller=MAINLINE)
            # Still unsafe after the one forced capture: the job stops for its owner, and designs nothing.
            stopped = advice.step(read_state(config))
            self.assertIsInstance(stopped, advice.Stop)
            self.assertIsInstance(stopped.error, execution.BaselineUnusable)
        self.assertEqual(len(self.logged()), 0)
        # The cause is gone and a capture is safe: the design step is taken, for every target (before: the
        # not_run design counted as the order's design step, and the next step was the seal).
        self.assertEqual(invoke(config, "capture_baseline", {"force": True}, caller=MAINLINE)["outcome"], "ready")
        state = read_state(config)
        self.assertEqual(freeze.left_to_design(state), {"leaves_without_valid_test": ["extra"]})
        step = advice.step(state)
        self.assertEqual((step.tool, step.params), ("design_leaf_tests", {}))
        self.assertEqual(invoke(config, step.tool, step.params, caller=MAINLINE)["outcome"], "done")
        self.assertGreater(len(self.logged()), 0)
        self.assertNotEqual(advice.step(read_state(config)).tool, "design_leaf_tests")


class FailedDraftAuthorTests(PairJobs, unittest.TestCase):
    def walk(self, shape, instructions, **options):
        """The draft job's mainline step by step; the author of each run_agent step is given ``instructions``
        in turn (the fixture's author exits with an error after writing where they say fail)."""
        for scope in shape:
            scope["capabilities"] = ["core"]  # the fixture's selection keeps core alone
        self.submit(**options)
        self.frozen(self.draft)
        taken, texts = [], list(instructions)
        with patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(shape)):
            for _ in range(12):
                step = advice.step(read_state(self.draft))
                if not isinstance(step, advice.Step):
                    taken.append("done" if step == advice.DONE else type(step.error).__name__)
                    break
                params = dict(step.params)
                if step.tool == "run_agent":
                    params["instructions"] = texts.pop(0) if texts else "good util"
                result = invoke(self.draft, step.tool, params, caller=advice.CALLER)
                taken.append((step.tool, result.get("outcome")))
        return taken, pair.draft_ready(read_state(self.draft))

    def check(self, shape, instructions):
        taken, ready = self.walk(shape, instructions)
        self.assertIn(("run_agent", "failed"), taken)
        self.assertEqual(taken[-1], "DraftIncomplete", taken)
        self.assertNotIn(("finish_draft", "ready"), taken)
        self.assertIsNone(ready)

    def test_a_failed_author_of_a_selection_of_one_scope_ends_the_draft_job_as_incomplete(self):
        self.check(scoped(()), ["good util fail"])  # before: draft_ready

    def test_a_failed_author_of_the_last_layer_ends_the_draft_job_as_incomplete(self):
        self.check(scoped((), (1,)), ["good", "util fail"])  # before: draft_ready

    def test_a_failed_author_of_the_first_layer_ends_the_draft_job_as_incomplete(self):
        self.check(scoped((), (1,)), ["good util fail", "good util"])  # as it was

    def test_a_draft_job_whose_authors_all_ended_well_is_ready(self):
        taken, ready = self.walk(scoped((), (1,)), ["good", "util"])
        self.assertEqual(taken[-2:], [("finish_draft", "ready"), "done"], taken)
        self.assertTrue(ready)

    def test_one_call_for_the_whole_selection_that_ended_well_is_a_complete_draft(self):
        # The owner's attempt limit is below the layers' calls, so the mainline has one author write the whole
        # selection. Before: the call was paid for and saved, and the job then ended incomplete ("no saved files
        # for scope-1, scope-2"), because only calls that name a scope counted as writing one.
        taken, ready = self.walk(scoped((), (1,)), ["good util"], max_attempts=1)
        self.assertEqual(taken, [("run_agent", "completed"), ("save_candidate", "done"), ("finish_draft", "ready"), "done"])
        self.assertTrue(ready)

    def test_a_call_that_failed_without_writing_is_made_again_and_the_draft_is_complete(self):
        # Refused output (the session failed and left no file) is no failed call of a scope: it is made again.
        taken, ready = self.walk(scoped(()), ["nothing", "good util"])
        self.assertEqual([step for step in taken if step[0] == "run_agent"],
                         [("run_agent", "rejected"), ("run_agent", "completed")])
        self.assertEqual(taken[-2:], [("finish_draft", "ready"), "done"], taken)
        self.assertTrue(ready)


if __name__ == "__main__":
    unittest.main()
