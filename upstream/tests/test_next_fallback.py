# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller job does when its agent stops answering, and the stops its agent may override.

The advice's step (strategies.advice.step) is the job's fallback: it verifies or restores what can
still be delivered before it fails the job, works under the complete contract, and captures the
original baseline again before a comparison that would find none. A stop the agent may override
(an unusable baseline, a comparison that saw frozen inputs change, a fail while something may still
be delivered) never cuts the agent's batch or a running background call; it applies only when the
agent does not answer. The advice counts only the author calls the job charged."""
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_advice as scripted
import test_auto_repair as repair
import test_execution as fixture
import test_next_acceptance as acceptance
import test_next_loop as loop

from nanolize import baseline_guard, execution, job_runner
from nanolize.job_tools import begin_session, invoke, ledger, lookup, read_state, tools
from nanolize import prompts
from nanolize.strategies import Step, advice, controller

FREEZE = [(name, {}) for name in loop.FREEZE]
SAVE = ("save_candidate", {"reason": "Its drafts"})
SILENT = lambda context: None  # noqa: E731 - an agent that stops answering
# A first candidate whose checks write a source file beside it at test time: its comparison sees frozen inputs change.
# Code that writes the test runner's settings into the project while its checks run: a frozen input
# changed (verification.added_files_issue: a source file it adds is the candidate's own defect instead).
WRITES = (fixture.GOOD + "import pathlib\n"
          "pathlib.Path(__file__).with_name('pytest.ini').write_text('[pytest]\\n')\n")


class Fallback(loop.Loop):
    scripted_runner = fixture.ExecutionTests.scripted_runner

    def fallback(self):
        """(tool, params) of every step the advice took because the agent did not choose."""
        return [(entry["tool"], entry["params"]) for entry in self.ops() if entry["caller"] == loop.ADVICE]


class DeliverableTests(Fallback, unittest.TestCase):
    def test_a_refused_last_author_call_leaves_the_unverified_candidate_to_verify_and_deliver(self):
        self.scripted_runner(["good", "nothing"])  # the repair call exits 1 without output: refused
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}), SAVE, ("run_agent", {"role": "repair"})], then=SILENT),
            max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["candidate"], "candidate-1")
        self.assertEqual([tool for tool, _ in self.fallback()], ["compare_behavior", "select_candidate", "deliver"])
        advised = self.contexts[2]["advice"]["next"]
        self.assertEqual((advised["action"], advised["candidate"], advised["missing"]),
                         ("verify", "candidate-1", ["verification"]))

    def test_a_workspace_batch_that_spends_the_last_attempt_runs_to_its_end_and_its_drafts_are_delivered(self):
        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return [("create_implementation_workspace", {"reason": "An alternative"})]
            if context["round"] == 3:
                workspace = context["last_results"][0]["result"]["workspace_id"]
                return [("run_workspace_agents", {"requests": [{"workspace_id": workspace, "role": "implement"}]}),
                        ("save_workspace_candidate", {"workspace_id": workspace, "reason": "Its drafts"})]
        result = self.drive(answer, max_attempts=1)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        saved = next(entry for entry in self.ops() if entry["tool"] == "save_workspace_candidate")
        self.assertEqual(saved["status"], "ok")  # the batch's last call ran
        restored = saved["result"]["candidate_id"]
        self.assertEqual(self.fallback()[0], ("restore_candidate", {"candidate_id": restored,
                                                                     "reason": "attempt_limit_reached"}))
        self.assertEqual([tool for tool, _ in self.fallback()[1:]], ["compare_behavior", "select_candidate", "deliver"])
        self.assertEqual(self.author_calls(), 1)

    def test_with_nothing_to_deliver_and_no_attempt_left_the_job_stops_without_asking_again(self):
        self.scripted_runner(["nothing"])
        with self.assertRaises(execution.RejectedOutputLimit):
            self.drive(loop.rounds(FREEZE, [("run_agent", {"role": "implement"}), SAVE],
                                   then=lambda context: self.fail("asked with nothing left to deliver")),
                       max_attempts=1)
        self.assertEqual([(entry["tool"], entry["status"]) for entry in self.ops()][-2:],
                         [("run_agent", "ok"), ("save_candidate", "skipped")])


class BackgroundStopTests(Fallback, unittest.TestCase):
    def setUp(self):
        Fallback.setUp(self)
        self.manifest["checks"][0]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]  # fails on the original

    def test_a_background_author_call_ends_on_its_own_when_the_baseline_is_unusable(self):
        self.write_runner(delay=2)
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}, "author", True)],
            [("get_knowledge", {"limit": 1})],  # a round while the author runs
            [SAVE, ("compare_behavior", {})],
            [("select_candidate", {"candidate_id": "candidate-1", **loop.REASON}), ("deliver", loop.REASON)],
            then=lambda context: self.fail("asked after delivery")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        author = next(entry for entry in self.ops() if entry["tool"] == "run_agent")
        self.assertEqual((author["id"], author["status"]), ("author", "ok"))
        # The round after the look came once the author had returned.
        self.assertEqual([item["status"] for item in self.contexts[3]["operations"] if item["id"] == "author"], ["ok"])


class RoundTests(Fallback, unittest.TestCase):
    def test_an_owner_cancel_is_answered_while_a_round_asks_its_agent_and_a_change_waits_for_the_round(self):
        self.write_runner(delay=5)
        seen = {}

        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return [("run_agent", {"role": "implement"}, "author", True)]
            if context["round"] == 3:  # a look while the author runs (plan S8 hides get_operation_status)
                return [("get_knowledge", {"limit": 1})]
            return loop.follow(context)
        asked = self.agent(answer)

        def agent(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            # The owner calls while the first round (nothing runs) and the third (the author runs) ask the agent.
            calls = {0: [("a", "record_unknown", {"question": "Is a false value present?"})],
                     2: [("b", "cancel_operation", {"operation_id": "author"}),
                         ("c", "record_unknown", {"question": "Is a missing key an error?"})]}.get(len(self.contexts))
            if calls:
                requests = self.job_dir / job_runner.REQUESTS
                requests.mkdir(exist_ok=True)
                for ticket, tool, params in calls:
                    execution._save(requests / (ticket + ".call.json"), {
                        "request_id": None, "tool": tool, "params": params, "background": False, "time": ticket})
                guard()  # what the round's supervisor calls while its agent runs
                seen[len(self.contexts)] = (sorted(path.name for path in requests.glob("*.answer.json")),
                                            sorted(path.name for path in requests.glob("*.call.json")))
            return asked(role, workspace, prompt, schema, run_dir, config=config, guard=guard)
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            execution._pipeline(self.config)
        # Only the cancel answers beside a round; a change waits for it, whether an operation runs or not.
        self.assertEqual(seen, {0: ([], ["a.call.json"]), 2: (["a.answer.json", "b.answer.json"], ["c.call.json"])})
        ops = self.ops()
        cancelled = next(entry for entry in ops if entry["tool"] == "cancel_operation")
        author = next(entry for entry in ops if entry.get("id") == "author")
        self.assertEqual((cancelled["caller"], author["status"]), ("owner", "cancelled"))
        # The owner's changes ran once their rounds had chosen, between two steps.
        rounds = self.ops("decision")
        noted = [entry for entry in ops if entry["tool"] == "record_unknown"]
        self.assertEqual([entry["caller"] for entry in noted], ["owner", "owner"])
        self.assertTrue(rounds[0]["seq"] < noted[0]["seq"] and rounds[2]["seq"] < noted[1]["seq"])
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "completed_with_gaps")


class DiagnosticContractTests(Fallback, unittest.TestCase):
    def test_a_fallback_after_a_diagnostic_contract_saves_the_complete_contract_and_delivers(self):
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-c", "pass"]})
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}), SAVE,
                     ("save_contract", {"reason": "Diagnose core", "check_names": ["check-1"]})],
            then=SILENT), bodies=[fixture.GOOD], policy={"max_failures": 1})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([tool for tool, _ in self.fallback()],
                         ["save_contract", "capture_baseline", "compare_behavior", "select_candidate", "deliver"])
        self.assertNotIn("check_names", self.fallback()[0][1])
        state = read_state(self.config)
        record = ledger.get(self.job_dir, state.history, ledger.head(state.progress)["contract"])
        self.assertIsNone(record["checks"])  # every requirement's check


class FrozenEvidenceTests(Fallback, unittest.TestCase):
    def test_a_comparison_that_saw_frozen_inputs_change_lets_the_agent_finish_its_batch_and_repair(self):
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {}),
                     ("run_agent", {"role": "repair", "instructions": "Write no file"}), SAVE,
                     ("compare_behavior", {})],
            then=loop.follow), bodies=[WRITES, fixture.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        compared = [entry["result"]["unsafe"] for entry in self.ops() if entry["tool"] == "compare_behavior"]
        self.assertEqual(compared[:2], [True, False])
        self.assertEqual(result["result"]["candidate"], "candidate-2")
        self.assertNotIn("skipped", [entry["status"] for entry in self.ops()])

    def test_a_job_whose_agent_does_not_answer_stops_on_such_a_comparison(self):
        # It stops there, as the fixed pipeline does, but waits for its owner: a resume asks the agent again.
        with self.assertRaises(execution.ControllerUnanswered) as stopped:
            self.drive(loop.rounds(FREEZE, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})],
                                   then=SILENT), bodies=[WRITES], max_attempts=3)
        self.assertIsInstance(stopped.exception.stop, execution.CheckpointInvalid)
        self.assertIn("saw frozen inputs change", str(stopped.exception.stop))
        self.assertEqual(self.ops("decision")[-1]["result"]["default"], "stop")  # asked first, then stopped


class ControllerStopTests(Fallback, unittest.TestCase):
    def test_a_controller_stop_after_an_unverified_repair_binds_the_restored_candidate(self):
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}), SAVE, ("compare_behavior", {})],
            [("run_agent", {"role": "repair"}), SAVE],  # candidate-2 is never compared
            [("restore_candidate", {"candidate_id": "candidate-1", "reason": "controller_stopped"}),
             ("compare_behavior", {})], then=SILENT), bodies=[repair.B4] * 3, max_attempts=6)
        advised = self.contexts[4]["advice"]["next"]
        self.assertEqual((advised["action"], advised["stop_reason"], advised["candidate"]),
                         ("deliver", "controller_stopped", "candidate-3"))
        self.assertEqual(self.author_calls(), 2)  # no repair after the stop
        self.assertEqual(result["result"]["candidate"], "candidate-3")

    def test_the_replay_keeps_a_recorded_stop_after_an_attempt_without_evidence(self):
        stopped = {"stop_reason": "controller_stopped"}
        steps = [scripted.attempt(1, "initial", "a"),
                 scripted.attempt(2, "behavior_repair", missing=("verification",), decided=stopped),
                 scripted.attempt(3, "restore", "a", source="restore")]
        progress, decisions = advice.replay({"job_dir": "/nonexistent", "max_attempts": None}, scripted.PLAN, steps)
        self.assertEqual((decisions[2]["next_action"], decisions[2]["stop_reason"]), (None, "controller_stopped"))
        self.assertEqual(progress["stop_reason"], "controller_stopped")


class BaselineAgainTests(Fallback, unittest.TestCase):
    def test_after_the_original_is_prepared_the_fallback_captures_its_baseline_again_before_it_compares(self):
        # A preparation advances the original's revision only when it runs a recipe.
        recipe = {"name": "prepare-noop", "argv": [sys.executable, "-c", "pass"]}
        result = self.drive(loop.rounds(
            FREEZE, [("run_agent", {"role": "implement"}), SAVE, ("prepare_environment", {"target": "original"})],
            then=SILENT), prepare_checks=[recipe])
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([tool for tool, _ in self.fallback()],
                         ["capture_baseline", "compare_behavior", "select_candidate", "deliver"])
        captured = [entry for entry in self.ops() if entry["tool"] == "capture_baseline"]
        self.assertEqual([entry["result"]["reused"] for entry in captured], [False, False])

    def test_after_what_the_original_checks_read_drifted_the_fallback_captures_its_baseline_again(self):
        fingerprint, drifted = baseline_guard.fingerprint, []

        def measured(*args, **options):
            found = fingerprint(*args, **options)
            return {**found, "environment": "drifted"} if drifted else found

        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return [("run_agent", {"role": "implement"}), SAVE]
            drifted.append(True)  # an interpreter's distributions changed; the agent stops answering
        with patch.object(baseline_guard, "fingerprint", side_effect=measured):
            result = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([tool for tool, _ in self.fallback()],
                         ["capture_baseline", "compare_behavior", "select_candidate", "deliver"])


class ToolTests(acceptance.NextJob, unittest.TestCase):
    def test_a_peek_fingerprints_nothing(self):  # job-show peeks without the owner's execution authorization
        _, config = self.job()
        self.save(config, fixture.GOOD)
        with patch.object(baseline_guard, "fingerprint", side_effect=AssertionError("fingerprinted")):
            self.assertEqual(controller.peek(read_state(config)).tool, "compare_behavior")

    def test_an_author_call_that_raised_before_its_charge_spends_no_attempt_of_the_advice(self):
        _, config = self.job(max_attempts=1)
        (Path(config["job_dir"]) / "worktree" / "stray.txt").write_text("left by a killed check")
        with self.assertRaisesRegex(RuntimeError, "not its sealed candidate"):
            invoke(config, "run_agent", {"role": "implement"})
        execution._recover_checkpoint(config)  # what a resume does first
        begin_session(Path(config["job_dir"]), "resume")
        state = read_state(config)
        self.assertEqual(advice.policy_progress(state)["author_attempts"], 0)
        self.assertEqual(advice.advise(state)["next"]["action"], "initial")
        self.assertEqual(controller.peek(state), Step("run_agent", {"role": "implement"}, caller=loop.ADVICE))

    def test_an_author_call_stopped_after_its_charge_still_spends_its_attempt(self):
        _, config = self.job(max_attempts=1)
        with patch.object(execution, "_run_runner", side_effect=execution.JobStopped("The owner stopped the job")), \
                self.assertRaises(execution.JobStopped):
            invoke(config, "run_agent", {"role": "implement"})
        execution._recover_checkpoint(config)
        begin_session(Path(config["job_dir"]), "resume")
        state = read_state(config)
        self.assertEqual(advice.policy_progress(state)["author_attempts"], 1)
        self.assertEqual(advice.advise(state)["next"]["action"], "fail")


class GuideTests(unittest.TestCase):
    def test_the_guide_names_every_tool_whose_rounds_count_as_unusable(self):
        sentence = next(part for part in prompts.text("controller.guide").split(". ") if "counts as unusable" in part)
        named = set(re.findall(r"[a-z_]+", sentence)) & {spec.name for spec in tools()}
        # Of the tools a controller may call (plan S8).
        unusable = {spec.name for spec in controller.visible_tools()
                    if spec.neutral and spec.name not in controller.PROGRESS}
        self.assertEqual(named, unusable)
        self.assertTrue(all(lookup(name).neutral for name in named))


if __name__ == "__main__":
    unittest.main()
