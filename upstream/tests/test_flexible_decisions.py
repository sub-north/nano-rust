# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's decisions on the evidence, candidate and delivery tools (implementation plan, section 2:
22, 24, 25, 27 and 28).

- 22: the drafts an author call changed before it ended without a result (cancelled, or its worker
  died) wait for a save too: a restore, a merge or the selection of another candidate refuses to
  replace them without discard_drafts, by the test the advice saves them by (authoring.unsaved).
- 24: what the owner excluded here (delivery checks, installation steps) cannot be closed, and after
  the seal an original baseline's problems can only while a capture could change them (a stale
  baseline after the original's environment was prepared again).
- 25: under a diagnostic contract, a comparison that saw frozen inputs change blocks the delivery
  with the frozen inputs' reason, the report's.
- 27: evidence_reuse false keeps evidence to exactly the binding it was observed under.
- 28 is in test_flexible_delivery: the selection a delivery makes says by deliver."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_background as backgrounds
import test_job_tools as tools
import test_next_acceptance as accepted
import test_next_candidates as candidates
from nanolize.job_tools import Context, Refused, acceptance, authoring, invoke, ledger, lookup, read_state
from nanolize.strategies import Step, advice, controller

GOOD, BAD = candidates.GOOD, candidates.BAD
# A second retained check that every body passes, so naming the first one is a screen (test_flexible_delivery's).
IMPORTS = {"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"], "capabilities": ["app"],
           "compare": "exit"}
# A retained check the original itself fails: no criterion, and a cap of delivery (B15).
STRICT = {"name": "strict-contract", "argv": [sys.executable, "-c", "raise SystemExit(1)"], "capabilities": ["core"],
          "compare": "exit"}
RECIPE = [{"name": "setup", "argv": [sys.executable, "-c", "pass"]}]


def gap(report, name):
    return report["details"][name]


class UnsavedStateTests(unittest.TestCase):
    """authoring.unsaved on journal states: one test for the advice and for the calls that keep drafts."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job_dir = Path(temporary.name)
        (self.job_dir / "authoring").mkdir()
        (self.job_dir / "authoring" / "core.py").write_text(BAD)

    def state(self, status, ops=(), before=GOOD):
        """A controller job whose author call 2 ended with ``status`` (running: no result) after the
        checkpoint sealed attempt 1; ``before``: the drafts it started from (None: its author never started)."""
        if before is not None:
            kept = authoring.drafts_before(self.job_dir, 2)
            kept.mkdir(parents=True, exist_ok=True)
            (kept / "core.py").write_text(before)
        return tools.state("edited", 1, ops, progress={"author_call": {"attempt": 2, "mode": "behavior_repair",
                                                                        "status": status}},
                           config={"job_dir": str(self.job_dir), "job_id": "a" * 32, "strategy": {"name": "controller"}})

    def test_a_call_that_ended_without_a_result_after_it_changed_the_drafts_left_unsaved_drafts(self):
        state = self.state("running")
        call = state.progress["author_call"]
        self.assertEqual(authoring.unsaved(state), (call, True))
        self.assertEqual(authoring.unsaved_call(state), call)  # before decision 22: None, and a restore replaced them
        self.assertEqual(advice._unsaved(state), (call, True))  # the advice saves them by the same test
        with patch.object(authoring, "unchanged_worktree"):
            with self.assertRaisesRegex(Refused, "author call 2 \\(behavior_repair\\), which ended without a result, "
                                                 "are not saved"):
                authoring.keep_drafts(Context(state.config, state, "owner"), False)
            authoring.keep_drafts(Context(state.config, state, "owner"), True)

    def test_one_that_still_runs_changed_nothing_or_never_started_left_none(self):
        running = self.state("running", [tools.op("run_agent", status="running")])
        self.assertEqual(authoring.unsaved(running), (running.progress["author_call"], False))  # it is still writing
        self.assertIsNone(authoring.unsaved_call(running))
        self.assertIsNone(authoring.unsaved(self.state("running", before=BAD)))  # it changed no draft
        self.setUp()
        self.assertIsNone(authoring.unsaved(self.state("running", before=None)))  # its author never started
        ended = self.state("completed", before=None)  # a call that returned: its drafts wait, whatever they are
        self.assertEqual(authoring.unsaved_call(ended), ended.progress["author_call"])


class CancelledCallTests(backgrounds.Job, unittest.TestCase):
    """A real cancel: the call's drafts are the next thing the advice saves, and what a restore keeps."""

    def test_a_restore_keeps_the_drafts_a_cancelled_call_changed_unless_it_discards_them(self):
        self.start()
        # The first call writes the good lookup at once; every later one writes another and waits for the gate.
        self.runner.write_text("\n".join([
            "from pathlib import Path", "import os, sys, time",
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()",
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1",
            "counter.write_text(str(n))",
            "(root / 'core.py').write_text(" + repr(GOOD) + " if n == 1 else " + repr(BAD) + ")",
            "gate = Path(" + repr(str(self.gate)) + ")",
            "(gate / (str(os.getpid()) + '.start')).write_text(root.parent.name)",
            "deadline = time.monotonic() + 120",
            "while n > 1 and not (gate / 'release').exists() and time.monotonic() < deadline:",
            "    time.sleep(0.02)", ""]))
        self.assertEqual(invoke(self.config, "run_agent")["outcome"], "completed")
        first = invoke(self.config, "save_candidate", {"reason": "The first lookup"})["candidate_id"]
        invoke(self.config, "run_agent", {"role": "repair"}, request_id="slow", background=True)
        self.authors(2)
        draft = self.job_dir / "authoring" / "core.py"
        backgrounds.await_true(self, lambda: draft.read_text() == BAD, "the drafts")
        self.assertEqual(invoke(self.config, "cancel_operation", {"operation_id": "slow"})["outcome"], "cancelled")
        self.ended("slow")
        state = read_state(self.config)
        call = state.progress["author_call"]
        self.assertEqual((call["attempt"], call["status"]), (2, "running"))  # it ended without a result
        self.assertEqual(advice.step(state), Step("save_candidate", {"reason": "The drafts of the " + call["mode"]
                                                                               + " author call"}, caller=advice.CALLER))
        # Before decision 22 the restore replaced them without a word.
        refused = invoke(self.config, "restore_candidate", {"candidate_id": first, "reason": "Back to the first"})
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("author call 2 (" + call["mode"] + "), which ended without a result", refused["reason"])
        self.assertEqual(draft.read_text(), BAD)
        merged = invoke(self.config, "merge_candidate_parts", {"reason": "Back", "parts": [
            {"candidate_id": first, "paths": ["core.py"]}]})
        self.assertEqual(merged["outcome"], "blocked")
        self.assertEqual(draft.read_text(), BAD)
        restored = invoke(self.config, "restore_candidate", {"candidate_id": first, "reason": "Back to the first",
                                                             "discard_drafts": True})
        self.assertEqual((restored["outcome"], draft.read_text()), ("done", GOOD))


class BaselineClosableTests(candidates.NextJob, unittest.TestCase):
    """Decision 24: an original baseline's cap after the seal closes only while a capture could change it."""

    def coverage(self):
        return gap(self.call("evaluate_acceptance"), "original_coverage_incomplete")

    def test_a_check_the_original_fails_is_a_cap_until_the_original_is_prepared_again(self):
        self.manifest["checks"].append(STRICT)
        self.start(max_attempts=3, prepare_checks=RECIPE)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["scope"], "full")
        capped = self.coverage()
        self.assertEqual((capped["baseline"], capped["baseline_checks"], capped["closable"]),
                         ("unverified", {"failed_on_original": ["check-2"]}, False))
        self.assertNotIn("stale", capped)
        # The original prepared again: a capture would observe it anew, so the cap may change.
        self.assertEqual(self.call("prepare_environment", target="original")["outcome"], "passed")
        stale = self.coverage()
        self.assertTrue(stale["closable"])
        self.assertIn("prepared since (revision 1)", stale["stale"])
        captured = self.call("capture_baseline")
        self.assertEqual((captured["outcome"], captured["reused"]), ("unverified", False))
        self.assertEqual(self.call("compare_behavior")["baseline"], captured["artifact"])  # compared with the new capture
        again = self.coverage()  # compared with the new capture, which the original failed the same way
        self.assertEqual((again["baseline_checks"], again["closable"]), ({"failed_on_original": ["check-2"]}, False))
        self.assertNotIn("stale", again)


class FrozenRefusalTests(accepted.NextJob, unittest.TestCase):
    """Decision 25: the tools table and the delivery give the reason the delivery acceptance report gives."""

    def test_frozen_inputs_that_changed_under_a_diagnostic_contract_are_the_reason_a_delivery_is_blocked(self):
        self.manifest["checks"].append(IMPORTS)
        _, config = self.job()
        candidate = self.save(config, fixture.GOOD)
        self.select(config, candidate)
        self.assertEqual(invoke(config, "save_contract", {"reason": "Diagnose the first check",
                                                          "check_names": ["check-1"]})["outcome"], "saved")
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        report = self.compare(config)
        spec = lookup("deliver")

        def judged():
            """The tools table's reason, and what the delivery acceptance report itself decides now."""
            state = read_state(config)
            plan, evidence = acceptance.bound_evidence(Context(config, state, "owner"))
            decided = acceptance.delivery(config, acceptance.evaluate_acceptance(config, plan, "delivery", **evidence))
            shown = {item["name"]: item["blocked"] for item in controller._tools(state)}["deliver"]
            return spec.requires(state), shown, decided.get("reason")
        self.assertEqual(judged(), (acceptance.UNDELIVERABLE["diagnostic"],) * 3)
        self.journal_op(config, "compare_behavior", "verification", {
            **report, "issues": [*report["issues"], {"code": "original_tests_changed", "paths": []}]})
        # Before decision 25 the tools table said "diagnostic" and the report "frozen_evidence_changed".
        frozen = acceptance.UNDELIVERABLE["frozen_evidence_changed"]
        self.assertEqual(judged(), (frozen,) * 3)
        self.assertEqual(invoke(config, "deliver", {"reason": "Deliver"}), {"outcome": "blocked", "reason": frozen})


class EvidenceReuseTests(candidates.NextJob, unittest.TestCase):
    """Decision 27: the owner's strategy setting evidence_reuse."""

    def test_the_setting_is_true_by_default_a_boolean_and_said_in_the_context(self):
        runner = {"runner_argv": [sys.executable, "-c", "pass"]}
        self.assertIs(controller.normalize_policy(runner)["evidence_reuse"], True)
        self.assertIs(controller.normalize_policy({**runner, "evidence_reuse": False})["evidence_reuse"], False)
        for value in ("no", 0, None):
            with self.assertRaisesRegex(ValueError, "evidence_reuse must be true or false"):
                controller.normalize_policy({**runner, "evidence_reuse": value})
        self.assertTrue(ledger.reuses({}))  # a job saved before the setting existed reuses, as it did
        self.assertTrue(ledger.reuses({"strategy": {"name": "controller"}}))
        self.assertFalse(ledger.reuses({"strategy": {"name": "controller", "evidence_reuse": False}}))
        self.start(max_attempts=3, policy={"evidence_reuse": False})
        state = self.job_state()
        with patch.object(controller, "_seconds_left", return_value=3600):
            context = controller._context(state, advice.step(state), 1, 600, None)
        self.assertIs(context["job"]["evidence_reuse"], False)

    def test_without_reuse_a_restored_candidate_is_compared_again_and_a_screen_still_reopens_nothing(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=3, policy={"evidence_reuse": False})
        first = self.candidate()
        compared = self.call("compare_behavior")
        self.candidate("bad util")
        self.call("restore_candidate", candidate_id=first, reason="Back to the passing files")
        state = self.job_state()
        self.assertEqual(ledger.binding(state)["content_sha256"],
                         next(op["binding"]["content_sha256"] for op in state.history if op["tool"] == "compare_behavior"))
        self.assertEqual(ledger.current(state, "verification"), (None, None))  # with reuse on: the first comparison
        self.assertEqual(advice.advise(state)["next"]["action"], "verify")
        self.assertEqual(lookup("deliver").requires(state), acceptance.UNDELIVERABLE["not_compared"])
        full = self.call("compare_behavior")
        self.assertNotEqual(full["artifact"], compared["artifact"])
        screen = self.call("compare_behavior", check_names=["check-1"])
        self.assertEqual(screen["scope"], "targeted")
        self.assertEqual(ledger.current(self.job_state(), "verification")[0]["id"], full["artifact"])
        delivered = self.call("deliver", reason="Its own full comparison passed")
        self.assertEqual(delivered["outcome"], "completed_with_gaps")
        self.assertNotIn("reused_evidence", delivered)


if __name__ == "__main__":
    unittest.main()
