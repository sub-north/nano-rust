# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A4: design_leaf_tests ends at its commit, and the capture after it is the ordinary capture_baseline step.

Before, the design step captured the whole original baseline again inside itself, after it had committed
the tests it accepted: nothing could hold a job there, nothing said how far the capture was, and a job
whose capture took hours looked dead (one was cancelled after 3 hours 15 minutes without a word, with
9.9 hours of freeze behind it). Now:

- a design that committed files returns at once with ``recapture_owed``; the baseline on record is the one
  of the plan before it, and the job owes a capture (freeze.capture_owed, records only), which the mainline
  takes before the seal and which seal_contract insists on, in both layouts;
- that capture settles the design: the baseline holds the designed tests and the candidate's worktree takes
  their commit, or, when the original changed under it, every design since the last baseline is dropped
  and the job is back on the plan and the baseline it had; a capture that only ended on another kind of
  compute node is made again, and the design stays;
- designs made in several calls pay one capture, and a leaf a design since the last capture gave a designer
  is no target until that capture.
"""
import json
import unittest
from unittest.mock import patch

import test_flexible_freeze as flexible
import test_leaf_test_design as design
import test_regressions_freeze as frozen
from nanolize import baseline_guard, check_executor, execution
from nanolize import capability_verification as scoped
from nanolize.job_tools import freeze, invoke, ledger, read_state
from nanolize.strategies import Step, advice

DESIGNED = frozen.DESIGNED
OWED = "it was captured for the plan the job had before tests were designed, which the plan now holds"


class DesignThenCaptureTests(frozen.DesignJob):
    def baselines(self, config):
        return [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"]

    def heads(self, directory):
        return tuple(execution._text_git(directory / name, "rev-parse", "HEAD") for name in (freeze.ORIGINAL, "worktree"))

    def events(self, directory, code):
        return [event["message"] for event in json.loads((directory / "public.json").read_text())["events"]
                if code in (event.get("codes") or [])]

    def frozen_until_the_design(self, test=design.JOB_TEST, **options):
        config, directory = self.design_job(test, **options)
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        return config, directory

    def test_a_design_ends_at_its_commit_and_the_capture_is_the_jobs_next_step(self):
        config, directory = self.frozen_until_the_design()
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        designed = self.op(config, "design_leaf_tests")
        # Before: the result of the capture it made inside (reused, artifact, missing_leaves), minutes or hours later.
        self.assertEqual({key: designed[key] for key in ("outcome", "plan_changed", "recapture_owed", "committed")},
                         {"outcome": "done", "plan_changed": True, "recapture_owed": True,
                          "committed": {"tests": 1, "scenarios": 0, "performance": 0}})
        for key in ("reused", "artifact", "missing_leaves", "leaf_coverage", "unsafe"):
            self.assertNotIn(key, designed)
        self.assertEqual([(row["leaf"], row["accepted"]) for row in designed["per_leaf"]], [("extra", 1)])
        self.assertNotIn("without_valid_test", designed["per_leaf"][0])  # only a capture knows it
        self.assertEqual(self.baselines(config), ["baseline-1"])  # no check ran
        # The original holds the designed commit, which is the tree the job sealed; the candidate's worktree takes
        # it with the capture that keeps the tests.
        original, candidate = self.heads(directory)
        self.assertNotEqual(original, self.original_head)
        self.assertEqual(candidate, self.original_head)
        plan = execution._read(directory / "plan.json")
        self.assertEqual((plan["git_head"], self.head(config)["original"]["commit"]), (original, original))
        self.assertTrue((directory / freeze.ORIGINAL / DESIGNED).is_file())
        # The baseline on record is the plan's before the design: the job owes a capture, by its records alone.
        baseline = execution._read(directory / "baseline-result.json")
        self.assertNotEqual(baseline["plan_sha256"], scoped.plan_digest(plan))
        state = read_state(config)
        self.assertEqual((freeze.capture_owed(state), freeze.stale(state, baseline)), (OWED, OWED))
        self.assertEqual(advice.step(state), Step("capture_baseline", caller=advice.CALLER))
        sealed = invoke(config, "seal_contract")
        self.assertEqual((sealed["outcome"], sealed["reason"]), (
            "blocked", "The original baseline is not the one a comparison would use now: " + OWED
            + "; capture_baseline again before the seal"))
        self.assertFalse(execution._has_checkpoint(directory))
        self.assertEqual(self.events(directory, "designed_tests_baseline"), [
            "Committed 1 designed files on the original. The original baseline is captured again with them by the "
            "job's next step: 4 checks, validating leaf tests with repeated runs and leaf knockouts."])
        # The capture is the ordinary step: it settles the design.
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["outcome"], captured["reused"], captured["artifact"], captured["missing_leaves"],
                          captured["leaves_without_valid_test"]), ("ready", False, "baseline-2", 0, []))
        self.assertNotIn("designed_tests_dropped", captured)
        # And it says what came of the designed tests, as the design did while it captured inside its own step.
        self.assertEqual(self.events(directory, "designed_tests_baseline")[1:], [
            "The original baseline with the designed tests is captured (ready): 0 selected leaves are still "
            "without a valid test."])
        self.assertEqual(self.heads(directory), (original, original))  # both worktrees hold the designed tests
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(advice.step(read_state(config)), Step("seal_contract", caller=advice.CALLER))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertTrue(self.op(config, "capture_baseline")["reused"])  # the designed baseline is the current one

    def test_a_capture_under_which_the_original_changed_drops_the_design_and_returns_the_baseline_it_had(self):
        # The designed test writes a file only where the original's worktree has an ignored local file: its trial,
        # in the private tree, leaves nothing, and its run in the original's baseline does. Before, the design
        # step met that inside itself; the logic moved to the capture with the capture.
        config, directory = self.design_job(frozen.WRITES_THERE)
        self.ignore("local.cfg")
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        original = directory / freeze.ORIGINAL
        (original / "local.cfg").write_text("present in the original only\n")
        sealed, plan = self.head(config)["original"], (directory / "plan.json").read_bytes()
        designed = self.op(config, "design_leaf_tests")
        self.assertEqual((designed["plan_changed"], designed["recapture_owed"]), (True, True))
        self.assertNotEqual(self.head(config)["original"], sealed)
        captured = self.op(config, "capture_baseline")  # no OriginalChanged is raised: the job goes on
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "reason": "original_changed_in_baseline"})
        # The baseline in force for the plan the job is back on: the saved one, and no check ran for it.
        self.assertEqual((captured["outcome"], captured["reused"], captured["artifact"], captured["executed_checks"],
                          captured["leaves_without_valid_test"]), ("ready", True, "baseline-1", 0, ["extra"]))
        self.assertEqual(self.heads(directory), (self.original_head, self.original_head))
        self.assertFalse((original / "export-note.txt").exists())
        self.assertFalse((original / DESIGNED).exists())
        self.assertTrue((original / "local.cfg").exists())  # ignored: kept
        self.assertEqual(self.head(config)["original"], sealed)
        self.assertEqual(freeze._sealed(original), sealed)
        self.assertEqual((directory / "plan.json").read_bytes(), plan)
        record = self.designed(directory)
        self.assertEqual(record["accepted"], [])
        self.assertEqual([(item["path"], item["reasons"][0]) for item in record["rejected"] if item["round"] == "baseline"],
                         [(DESIGNED, "original_changed_in_baseline")])
        self.assertEqual(len(self.events(directory, "designed_tests_dropped")), 1)
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertTrue(self.op(config, "capture_baseline")["reused"])  # the first baseline holds

    def test_a_capture_that_ends_otherwise_leaves_the_design_waiting_and_is_made_again(self):
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        original = self.heads(directory)[0]
        with patch.object(baseline_guard, "capture", side_effect=RuntimeError("the node went away")), \
                self.assertRaisesRegex(RuntimeError, "the node went away"):
            invoke(config, "capture_baseline")
        self.assertEqual(len(execution._pending_designs(directory)), 1)
        self.assertEqual(self.heads(directory), (original, self.original_head))
        self.assertEqual(freeze.capture_owed(read_state(config)), OWED)
        self.assertEqual(advice.step(read_state(config)), Step("capture_baseline", caller=advice.CALLER))
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["reused"], captured["artifact"], captured["leaves_without_valid_test"]),
                         (False, "baseline-2", []))
        self.assertEqual(self.heads(directory), (original, original))

    def test_a_capture_stopped_before_its_designs_are_settled_is_finished_by_the_next(self):
        # The baseline's record is written before the designs are settled. The other way round, a call stopped
        # between the two left the designed plan beside the baseline before it with nothing pending: the next
        # capture was an ordinary one, and a change of the original under it could no longer drop the design.
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        original = self.heads(directory)[0]
        with patch.object(execution, "_settle_designs", side_effect=RuntimeError("stopped here")), \
                self.assertRaisesRegex(RuntimeError, "stopped here"):
            invoke(config, "capture_baseline")
        plan, baseline = execution._read(directory / "plan.json"), execution._read(directory / "baseline-result.json")
        self.assertEqual(baseline["plan_sha256"], scoped.plan_digest(plan))  # the baseline of the designed plan
        self.assertEqual(len(execution._pending_designs(directory)), 1)  # and the design still waits to be settled
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["outcome"], captured["leaves_without_valid_test"]), ("ready", []))
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.heads(directory), (original, original))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_forced_capture_that_drops_the_design_captures_the_plan_the_job_is_back_on(self):
        # force asks for a capture regardless. After a drop the plan before the design was asked for without
        # it, so the saved baseline came back as reused although the caller had asked for a new one.
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        real, calls = baseline_guard.unchanged, []

        def unchanged(*arguments, **options):
            calls.append(len(calls))
            if len(calls) == 1:  # under the capture with the designed tests only
                raise baseline_guard.OriginalChanged("The original's inputs or environment changed during its "
                                                     "baseline capture (tree)")
            return real(*arguments, **options)
        with patch.object(baseline_guard, "unchanged", side_effect=unchanged):
            captured = self.op(config, "capture_baseline", {"force": True})
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "reason": "original_changed_in_baseline"})
        self.assertEqual((captured["reused"], captured["artifact"], captured["leaves_without_valid_test"]),
                         (False, "baseline-2", ["extra"]))
        self.assertEqual(self.heads(directory), (self.original_head, self.original_head))
        self.assertEqual(execution._read(directory / "baseline-result.json")["plan_sha256"],
                         scoped.plan_digest(execution._read(directory / "plan.json")))
        self.assertEqual(self.events(directory, "designed_tests_baseline")[1:], [])  # no baseline holds designed tests
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_drop_after_a_capture_that_was_stopped_past_its_merge_takes_the_candidate_back_too(self):
        # A capture gives the candidate's worktree the designed commit before it settles the designs. Stopped
        # there, and followed by a capture under which the original changed, the designs were dropped from the
        # original and the plan while the candidate kept their files.
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        designed = self.heads(directory)[0]
        with patch.object(execution, "_settle_designs", side_effect=RuntimeError("stopped here")), \
                self.assertRaisesRegex(RuntimeError, "stopped here"):
            invoke(config, "capture_baseline")
        self.assertEqual(self.heads(directory), (designed, designed))
        real, calls = baseline_guard.unchanged, []

        def unchanged(*arguments, **options):
            calls.append(len(calls))
            if len(calls) == 1:
                raise baseline_guard.OriginalChanged("The original's inputs or environment changed during its "
                                                     "baseline capture (tree)")
            return real(*arguments, **options)
        with patch.object(baseline_guard, "unchanged", side_effect=unchanged):
            captured = self.op(config, "capture_baseline", {"force": True})
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "reason": "original_changed_in_baseline"})
        self.assertEqual(self.heads(directory), (self.original_head, self.original_head))
        self.assertFalse((directory / "worktree" / DESIGNED).exists())
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    MOVED = ("The original's inputs or environment changed during its baseline capture (environment): only the kind "
             "of compute node its checks ran on")

    def test_a_capture_that_ended_on_another_kind_of_node_is_made_again_and_the_design_stays(self):
        # Nothing that was measured changed but where the checks ran: no design is at fault for that, and its
        # sessions were paid for. Before the split such a capture dropped the design, as any change did.
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        original = self.heads(directory)[0]
        real, calls = baseline_guard.capture, []

        def capture(*arguments, **options):
            calls.append(len(calls))
            if len(calls) == 1:
                raise baseline_guard.PlaceChanged(self.MOVED)
            return real(*arguments, **options)
        with patch.object(baseline_guard, "capture", side_effect=capture):
            captured = self.op(config, "capture_baseline")
        self.assertEqual((len(calls), captured["captured_again"], captured["reused"], captured["artifact"],
                          captured["leaves_without_valid_test"]), (2, 1, False, "baseline-2", []))
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual(self.heads(directory), (original, original))
        self.assertEqual(len(self.designed(directory)["accepted"]), 1)
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(len(self.events(directory, "baseline_captured_again")), 1)
        self.assertEqual(self.events(directory, "designed_tests_dropped"), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_capture_that_keeps_changing_place_is_raised_with_the_design_waiting_for_a_resume(self):
        config, directory = self.frozen_until_the_design()
        self.op(config, "design_leaf_tests")
        original = self.heads(directory)[0]
        with patch.object(baseline_guard, "capture", side_effect=baseline_guard.PlaceChanged(self.MOVED)) as capture, \
                self.assertRaises(baseline_guard.PlaceChanged) as raised:
            invoke(config, "capture_baseline")
        self.assertEqual((capture.call_count, raised.exception.captures), (freeze.RECAPTURES + 1,) * 2)
        self.assertEqual(len(self.events(directory, "baseline_captured_again")), freeze.RECAPTURES)
        # The design is as it was, and the job stopped where a resumed launch goes on: at the capture.
        self.assertEqual(len(execution._pending_designs(directory)), 1)
        self.assertEqual(self.heads(directory), (original, self.original_head))
        self.assertEqual(freeze.capture_owed(read_state(config)), OWED)
        self.assertTrue(execution._recapturable(config))
        self.assertEqual(advice.step(read_state(config)), Step("capture_baseline", caller=advice.CALLER))
        self.assertEqual(self.op(config, "capture_baseline")["artifact"], "baseline-2")
        self.assertEqual(self.heads(directory), (original, original))

    def test_a_design_that_accepts_nothing_owes_no_capture(self):
        config, directory = self.frozen_until_the_design(flexible.WEAK)
        designed = self.op(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"], designed["recapture_owed"]), ("done", False, False))
        self.assertNotIn("committed", designed)
        self.assertEqual(self.heads(directory), (self.original_head, self.original_head))
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class SeveralDesignsOneCaptureTests(flexible.NarrowedDesignTests):
    """The fixture's job has leaf extra without a valid test and an original test of leaf core to migrate.
    (The fixture class's own tests are not run again here: see the end of this module.)"""

    def baselines(self, config):
        return [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"]

    def designed_twice(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        first = self.op(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((first["plan_changed"], first["recapture_owed"]), (True, True))
        return config, directory, first

    def test_designs_made_in_several_calls_pay_one_capture(self):
        config, directory, first = self.designed_twice()
        # Extra was given a designer since the baseline was captured: until the next capture it is no target.
        plan, baseline = execution._read(directory / "plan.json"), execution._read(directory / "baseline-result.json")
        targets = execution.design_targets(config, directory, plan, baseline)
        self.assertEqual((targets["missing"], targets["pending"], sorted(targets["migrate"])), ([], {"extra"}, ["core"]))
        again = self.op(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((again["outcome"], again["reason"], again["not_targeted"]),
                         ("not_run", "no_target", {"awaiting_capture": ["extra"]}))
        # A leaf of such a call that got no file is as the baseline found it: it waits for no capture.
        both = [{**execution._pending_designs(directory)[0], "leaves": ["core", "extra"]}]
        with patch.object(execution, "_pending_designs", return_value=both):
            self.assertEqual(execution.design_targets(config, directory, plan, baseline)["pending"], {"extra"})
        second = self.op(config, "design_leaf_tests")  # the rest: the original test of core to migrate
        self.assertEqual((second["outcome"], second["recapture_owed"]), ("done", True))
        self.assertEqual(self.baselines(config), ["baseline-1"])  # two designs, no capture yet
        self.assertEqual(len(execution._pending_designs(directory)), 1 + second["plan_changed"])
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["reused"], captured["artifact"]), (False, "baseline-2"))
        self.assertEqual(self.baselines(config), ["baseline-1", "baseline-2"])
        self.assertNotIn("extra", captured["leaves_without_valid_test"])
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_capture_that_cannot_be_kept_drops_every_design_since_the_last_baseline(self):
        config, directory, first = self.designed_twice()
        second = self.op(config, "design_leaf_tests")
        calls = execution._design_calls(directory)
        accepted = [len(record["accepted"]) + len(record.get("pinned") or []) for record in calls]
        self.assertEqual(accepted[0], 1)
        sealed = (directory / "plan.json").read_bytes()
        changed = baseline_guard.OriginalChanged("The original's inputs or environment changed during its baseline "
                                                 "capture (tree)")
        with patch.object(baseline_guard, "unchanged", side_effect=changed):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": sum(accepted), "performance": 0,
                                                              "reason": "original_changed_in_baseline"})
        self.assertEqual((captured["reused"], captured["artifact"]), (True, "baseline-1"))
        original = directory / freeze.ORIGINAL
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), self.original_head)
        self.assertNotEqual((directory / "plan.json").read_bytes(), sealed)
        self.assertEqual(execution._read(directory / "plan.json")["git_head"], self.original_head)
        record = self.designed(directory)
        self.assertEqual((record["accepted"], record.get("pinned")), ([], None))
        self.assertEqual([len(call["accepted"]) for call in record["calls"]], [0] * len(calls))
        dropped = [item for item in record["rejected"] if item.get("round") == "baseline"]
        self.assertEqual(len(dropped), sum(accepted))
        self.assertEqual({item["reasons"][0] for item in dropped}, {"original_changed_in_baseline"})
        # The original test of core is unverified again: the check that stood for it went with the commit.
        self.assertEqual(record["migration"]["migrated"], 0)
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class SharedLayoutCaptureTests(frozen.DesignJob):
    """A fixed job (one worktree, no reuse guard) at the tools: its capture before and after a design."""

    def fixed_job(self):
        self.repository()
        controller = self.controller(strategy="fixed", check_validation={
            **design.POLICY, "strict": False, "runner_argv": self.writer, "budget_seconds": 1200})
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, "design")
        return json.loads(self.private(job, "config.json").read_text()), self.private(job, "")

    def said(self, directory):
        return [(event["message"], event.get("codes")) for event in
                json.loads((directory / "public.json").read_text())["events"]]

    def test_a_capture_is_refused_while_nothing_is_owed_and_made_again_when_forced_or_after_a_design(self):
        config, directory = self.fixed_job()
        self.assertEqual(freeze.order(config), freeze.SHARED_ORDER)
        again = ("Freezing the original selected checks again, as the job's plan holds them now. Validating leaf "
                 "tests with repeated runs and leaf knockouts.", None)
        with patch.object(check_executor, "first_baseline", wraps=check_executor.first_baseline) as first:
            for name in freeze.SHARED_ORDER[:3]:
                self.op(config, name)
            self.assertEqual(first.call_count, 1)  # the job's first baseline: where it is observed binds nothing yet
            refused = invoke(config, "capture_baseline")
            self.assertEqual((refused["outcome"], refused["reason"]), (
                "blocked", "The original baseline is captured, and the plan it was captured for is the job's plan: "
                "nothing is owed (force captures it again regardless)"))
            self.assertEqual(self.op(config, "capture_baseline", {"force": True})["outcome"], "ready")
            self.assertEqual(self.said(directory)[-1], again)  # a forced capture designed nothing: no end event
            designed = self.op(config, "design_leaf_tests")
            self.assertEqual((designed["plan_changed"], designed["recapture_owed"]), (True, True))
            sealed = invoke(config, "seal_contract")
            self.assertEqual((sealed["outcome"], sealed["reason"]), (
                "blocked", "The original baseline is not the one a comparison would use now: " + OWED
                + "; capture_baseline again before the seal"))
            captured = self.op(config, "capture_baseline")
            self.assertEqual((captured["outcome"], captured["missing_leaves"]), ("ready", 0))
            # Neither later capture is a first baseline: the job observed its checks before, and stays on the
            # kind of node it settled on (before the split the capture inside the design was none either).
            self.assertEqual(first.call_count, 1)
        self.assertEqual(self.said(directory)[-2:], [again, (
            "The original baseline with the designed tests is captured (ready): 0 selected leaves are still without "
            "a valid test.", ["designed_tests_baseline"])])
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "blocked")  # nothing is owed again
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


# The fixture class brings its tests with it; they run in their own module.
for _name in [name for name in dir(flexible.NarrowedDesignTests) if name.startswith("test_")]:
    setattr(SeveralDesignsOneCaptureTests, _name, None)


if __name__ == "__main__":
    unittest.main()
