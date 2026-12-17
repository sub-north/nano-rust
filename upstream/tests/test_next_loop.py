# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller loop: the agent decides every step of a controller job.

The agent decides every step, delivery included; its context carries the repair policy's advice
instead of a fixed next step and a decision; when it cannot answer, answers unusably or is out of
budget, the job takes the advice's step (strategies.advice.step). Calls may be named with a
request id and run in the background. In-process jobs stub the agent (as test_job_tools.drive
does); real-worker jobs launch the offline agent of controller_fixture.

A controller job holds no round before its first full comparison has returned
(strategies.controller.admission; tests/test_first_comparison.py). The in-process jobs here script
an agent from the first step all the same: the shared setup lifts the rule for them
(test_execution.ExecutionTests.setUp). No patch reaches a worker process, so the real-worker jobs
(WorkerTests) run under the rule: the mainline takes FIRST and the agent's rounds begin after it.
"""
import dataclasses
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
import test_job_tools as tools
import test_next_contract as contracts
from controller_fixture import TOKENS, ControllerAgent, batch

from nanolize import execution, job_debug, job_runner, job_tools
from nanolize.job_tools import begin_session, freeze, invoke, ledger, read_journal, read_state
from nanolize.job_tools.freeze import NEXT_ORDER as FREEZE
from nanolize import prompts
from nanolize.strategies import advice, controller, fixed

ADVICE = fixed.CALLER  # who takes the advice's step when the agent does not choose
EVIDENCE = ["compare_behavior"]  # the fixture's owner configured no delivery or installation checks
# The freeze the mainline takes for the fixture's job, which has no leaf test policy: without the steps that policy
# turns off (plan S6; before, the advice took FREEZE, design_leaf_tests returning not_run).
MAINLINE = [name for name in FREEZE if name not in freeze.SWITCHED]
# The calls of a job that follows the advice: the freeze, one author round, its evidence, the selection, the delivery.
FOLLOWED = [*MAINLINE, "run_agent", "save_candidate", *EVIDENCE, "select_candidate", "deliver"]
# Under the rule of the first comparison (a real worker's job): what the mainline takes before the agent's first
# round, which is numbered 1 (a step nobody was asked for takes no round number).
FIRST = FOLLOWED[:-2]
# The calls of such a job whose first implementation fails its comparison and whose repair passes
# (WorkerTests.failing_first): the agent is first asked for the repair, and five steps follow the mainline's.
REPAIRED = [*FIRST, "run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"]
REASON = {"reason": "The candidate to deliver"}
GOOD = "def read(config, key, default):\n    return config.get(key, default)\n"


def follow(context):
    """The advice's step, one call per round."""
    step = context["advice"]["step"]
    return [(step["tool"], step["params"])]


def rounds(*answers, then=follow):
    """An agent answering round n with ``answers[n - 1]`` (a list of calls, or None for no answer)
    and every later round with ``then``."""
    return lambda context: (answers[context["round"] - 1] if context["round"] <= len(answers) else then(context))


class Loop:
    """Jobs of the final tool set driven in-process: the controller agent is ``answer(context)``."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    parts_contract = tools.JobToolTests.parts_contract
    body_runner = tools.JobToolTests.body_runner

    def submit(self, bodies=None, **options):
        if bodies:
            self.parts_contract()
            self.body_runner(bodies)
        policy = {"runner_argv": [sys.executable, "-c", "pass"], **options.pop("policy", {})}
        self.owner = self.controller(strategy="controller", controller_policy=policy, **options)
        self.job, self.config = self.direct_job(self.owner)
        self.job_dir = Path(self.config["job_dir"])
        self.contexts = []  # the context of every round the agent was asked
        self.asked = []     # (round, run directory, prompt) of every answer it was asked for, corrections too
        self.correcting = None  # while the agent answers: the correction line of its prompt, if it has one

    def drive(self, answer, bodies=None, **options):
        """A job of the final tool set whose agent is ``answer(context)``: a list of calls
        ``(tool, params[, request_id[, background]])``, or None for a round without an answer.
        Returns the job's record; self.contexts has every context the agent saw."""
        self.submit(bodies, **options)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(answer)):
            execution._pipeline(self.config)
        return self.owner.status(self.job["job_id"])

    def agent(self, answer):
        def run(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            self.assertEqual(role, "controller")
            workspace = Path(workspace)
            context = json.loads((workspace / "context.json").read_text())
            lines = prompt.splitlines()
            # A round's second answer (see CorrectionTests): the same prompt, then one line saying what was wrong.
            self.correcting = lines.pop() if lines[-1].startswith("Correction. ") else None
            self.assertEqual(json.loads(lines[-1]), context)  # the whole context is in the prompt
            self.assertTrue(prompt.startswith(prompts.text("controller.guide")))
            self.assertFalse(any(path.suffix == ".py" for path in workspace.rglob("*")))  # source-free
            self.assertEqual(schema, controller.answer_schema())
            self.asked.append((context["round"], Path(run_dir).name, prompt))
            if self.correcting is None:
                self.contexts.append(context)
            reply = answer(context)
            if isinstance(reply, dict):  # a receipt as the run would return it
                return reply
            if reply is None:
                return {"status": "failed", "usage": {"total_tokens": None}, "result": None}
            calls = [{"tool": call[0], "arguments_json": json.dumps(call[1]),
                      "request_id": call[2] if len(call) > 2 else None,
                      "background": call[3] if len(call) > 3 else None} for call in reply]
            return {"status": "completed", "usage": {"total_tokens": 10}, "result": {"calls": calls, "reason": "test"}}
        return run

    def ops(self, kind="op"):
        return [entry for entry in read_journal(self.job_dir) if entry["kind"] == kind]

    def ran(self):
        """(tool, caller, status) of every operation of the job."""
        return [(entry["tool"], entry["caller"], entry["status"]) for entry in self.ops()]

    def outcomes(self):
        return [entry["outcome"] for entry in self.ops("decision")]

    def author_calls(self):
        return sum(entry["tool"] in {"run_agent", "run_workspace_agents"} and entry["status"] == "ok"
                   for entry in self.ops())


class FollowingTests(Loop, unittest.TestCase):
    def test_a_controller_that_follows_the_advice_freezes_writes_verifies_selects_and_delivers(self):
        result = self.drive(follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)  # the fixture's job has no installation
        ops = self.ops()
        self.assertEqual([entry["tool"] for entry in ops], FOLLOWED)
        # Delivery is the agent's choice too: every call ran as the round that chose it.
        self.assertEqual({entry["caller"] for entry in ops}, {controller.CALLER})
        self.assertEqual([entry["ref"] for entry in ops], [{"round": number, "index": 0} for number in
                                                             range(1, len(FOLLOWED) + 1)])
        self.assertTrue(ledger.head(read_state(self.config).progress)["delivered"])
        first, later = self.contexts[0], self.contexts[-1]
        # The advice and its step replace the fixed next step and the decision.
        for context in self.contexts:
            self.assertFalse({"default_next", "decision", "rounds"} & set(context))
        self.assertEqual(first["advice"]["step"], {"tool": "create_workspace", "params": {}})
        self.assertEqual(later["advice"]["step"]["tool"], "deliver")
        self.assertEqual(later["advice"]["next"]["action"], "deliver")
        self.assertEqual([row["candidate"] for row in later["advice"]["candidates"]], ["candidate-1"])
        # Each round's decision line records the advice it saw (the run page shows it), none before the freeze.
        advised = [entry["result"].get("advice") for entry in self.ops("decision")]
        self.assertEqual((advised[0], advised[-1]["action"]), (None, "deliver"))
        self.assertIsNone(first["contract"])  # nothing is frozen yet
        self.assertEqual((later["head"]["candidate"], later["head"]["selected"]["id"]), ("candidate-1", "candidate-1"))
        self.assertNotIn("records", later["head"])
        self.assertEqual((later["contract"]["id"], later["contract"]["owner_revision"]), ("initial", "initial"))
        self.assertEqual([item["id"] for item in later["contract"]["obligations"]], ["check-1"])
        self.assertEqual((later["contract"]["refreeze"], later["contract"]["revision_requests"]), ([], []))
        self.assertEqual([item["tool"] for item in later["operations"]], FOLLOWED[:-1])
        starts = [entry["seq"] for entry in read_journal(self.job_dir) if entry["kind"] == "start"]
        self.assertEqual([item["id"] for item in later["operations"]], ["op-" + str(seq) for seq in starts[:-1]])
        self.assertIn("candidate-1", [item["id"] for item in later["artifact_index"]])
        names = {item["name"] for item in later["tools"]}
        self.assertIn("run_agent", names)
        self.assertFalse(names & {"decide_next", "run_author", "adopt_workspace"})  # no repair policy gate
        summary = result["result"]["strategy"]
        self.assertEqual((summary["rounds"], summary["applied"], summary["calls"], summary["fixed_steps"]),
                         (len(FOLLOWED), len(FOLLOWED), len(FOLLOWED), 0))
        events = [event["message"] for event in result["events"] if event["phase"] == "controller"]
        self.assertIn("deliver", events[-1])
        self.assert_original_unchanged()

    def test_a_job_whose_controller_never_answers_follows_the_advice_to_delivery(self):
        result = self.drive(lambda context: None, policy={"max_failures": 2})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([entry["tool"] for entry in self.ops()], FOLLOWED)
        self.assertEqual({entry["caller"] for entry in self.ops()}, {ADVICE})
        # Two unusable rounds disable the agent for this launch: one more line says so, then no more rounds.
        self.assertEqual(self.outcomes(), ["unavailable", "unavailable", "disabled"])
        self.assertEqual(len(self.contexts), 2)
        self.assertEqual(result["result"]["strategy"]["fixed_steps"], len(FOLLOWED))
        events = [event["message"] for event in result["events"] if event["phase"] == "controller"]
        self.assertIn("the advised step (create_workspace) follows", events[1])
        self.assertIn("the job follows the advice", events[-1])


    def test_a_controller_that_follows_the_advice_repairs_a_failing_candidate_before_it_delivers(self):
        result = self.drive(follow, bodies=[repair.B4, GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        agents = [entry for entry in self.ops() if entry["tool"] == "run_agent"]
        self.assertEqual([entry["params"]["role"] for entry in agents], ["implement", "repair"])
        self.assertEqual([entry["result"]["mode"] for entry in agents], ["initial", "behavior_repair"])
        asked = next(context for context in self.contexts if context["advice"]["step"]["tool"] == "run_agent"
                     and context["advice"]["step"]["params"]["role"] == "repair")
        self.assertEqual(asked["advice"]["next"]["action"], "behavior_repair")
        self.assertEqual([row["accepted"] for row in asked["advice"]["candidates"]], [False])
        seen = json.loads((self.job_dir / "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual(seen["controller_request"]["role"], "repair")
        self.assertTrue(seen["failed_obligations"])  # the repair author was told what failed
        self.assertEqual(result["result"]["candidate"], "candidate-2")
        self.assertNotIn("current_full_behavior_comparison_missing_or_failed", result["result"]["acceptance"]["gaps"])


class AgentChoiceTests(Loop, unittest.TestCase):
    def test_an_unattended_controller_chooses_batches_and_delivers_with_its_gaps(self):
        # T's unattended_runner_chooses_batches_and_delivers and explicit_candidate_selection_and_partial_delivery:
        # the freeze, a candidate with its evidence, then the agent selects and delivers with the gaps the
        # evidence leaves (it no longer calls measure_code and evaluate_acceptance: plan S8 hides them).
        result = self.drive(rounds(
            [(name, {}) for name in FREEZE],
            [("run_agent", {"role": "implement", "instructions": "Keep falsy values."}),
             ("save_candidate", {"reason": "The first implementation"}), ("compare_behavior", {})],
            [("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("deliver", REASON)],
            then=lambda context: self.fail("asked after delivery")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(len(self.contexts), 3)
        self.assertEqual(self.author_calls(), 1)
        self.assertEqual({caller for _, caller, _ in self.ran()}, {controller.CALLER})
        # No installation was observed: missing evidence, never a pass (the job has no delivery checks).
        self.assertEqual(result["result"]["acceptance"]["gaps"], ["installation_not_passed"])
        self.assertEqual(("task_effort" in result["result"], result["result"]["report_site"]["status"]),
                         (False, "generated"))
        self.assertEqual(result["result"]["candidate"], "candidate-1")
        # The round that delivers saw the comparison's issues in its handoff and the acceptance it chose from.
        self.assertEqual(self.contexts[2]["handoff"]["current"]["candidate"], "candidate-1")
        self.assertEqual([item["tool"] for item in self.contexts[2]["last_results"]],
                         ["run_agent", "save_candidate", "compare_behavior"])
        # The advice saw the passing comparison: it would select and deliver.
        self.assertEqual((self.contexts[2]["advice"]["next"]["action"], self.contexts[2]["advice"]["step"]["tool"]),
                         ("deliver", "select_candidate"))

    def test_an_agent_restores_merges_and_selects_candidates_and_each_new_one_needs_evidence_of_its_files(self):
        save = ("save_candidate", {"reason": "An implementation"})
        verify = [(name, {}) for name in EVIDENCE]
        result = self.drive(rounds(
            [(name, {}) for name in FREEZE],
            [("run_agent", {"role": "implement"}), save, *verify, ("run_agent", {"role": "optimize"}), save],
            [("merge_candidate_parts", {"parts": [{"candidate_id": "candidate-1", "paths": ["core.py"]}],
                                        "reason": "candidate-1's core"}),
             ("restore_candidate", {"candidate_id": "candidate-2", "reason": "Back to the optimized one"}),
             ("select_candidate", {"candidate_id": "candidate-3", **REASON})],
            # The fixture's author writes the same files every call: the selected candidate is new, and its files
            # are candidate-1's, whose full comparison is its evidence (ledger.current).
            [("deliver", REASON)],
            [*verify, ("deliver", REASON)]), max_optimization_attempts=1, max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        state = read_state(self.config)
        made = {item["id"]: item["made"] for item in ledger.candidates(state)}
        self.assertEqual({key: value["by"] for key, value in made.items()},
                         {"candidate-1": "author", "candidate-2": "author", "candidate-3": "merge",
                          "candidate-4": "restore", "candidate-5": "restore"})
        self.assertEqual(made["candidate-5"]["restored_from"], "candidate-3")
        head = ledger.head(state.progress)
        self.assertEqual((head["candidate"], head["selected"]["id"], head["delivered"]), ("candidate-5", "candidate-5", True))
        delivered = next(entry for entry in self.ops() if entry["tool"] == "deliver")
        self.assertEqual((delivered["status"], delivered["ref"]), ("ok", {"round": 4, "index": 0}))
        self.assertEqual(result["result"]["candidate"], "candidate-5")
        compared = next(entry for entry in self.ops() if entry["tool"] == "compare_behavior")
        self.assertEqual(result["result"]["reused_evidence"],
                         {"verification": {"artifact": compared["artifacts"][0]["id"], "candidate": "candidate-1"}})
        # The round after the selection saw it in the state head, and delivered it.
        self.assertEqual((self.contexts[3]["head"]["candidate"], self.contexts[3]["head"]["selected"]["id"]),
                         ("candidate-5", "candidate-5"))
        self.assertEqual(len(self.contexts), 4)


class FallbackTests(Loop, unittest.TestCase):
    def test_a_round_without_a_usable_answer_takes_the_advices_step_and_the_next_round_asks_again(self):
        self.drive(rounds(None, [("capture_baseline", {"unknown": 1})],
                          [("capture_baseline", {}), ("design_leaf_tests", {})]))
        ran = self.ran()
        # The invalid call's receipt, then the advice's step in its place (the job has no leaf test policy, so the
        # mainline captures the baseline next: plan S6), then the next round's calls, which run as chosen.
        self.assertEqual(ran[:5], [("create_workspace", ADVICE, "ok"), ("capture_baseline", controller.CALLER, "invalid"),
                                   ("capture_baseline", ADVICE, "ok"), ("capture_baseline", controller.CALLER, "ok"),
                                   ("design_leaf_tests", controller.CALLER, "ok")])
        self.assertEqual(self.outcomes()[:3], ["unavailable", "invalid", "applied"])
        self.assertIn("unknown parameter unknown", self.ops("decision")[1]["result"]["errors"][0])
        self.assertEqual([entry["tool"] for entry in self.ops() if entry["status"] == "ok"],
                         [*FOLLOWED[:2], "capture_baseline", "design_leaf_tests", *FOLLOWED[2:]])

    def test_a_blocked_call_ends_its_batch_and_the_agent_is_asked_again_without_a_fallback_step(self):
        self.drive(rounds([("deliver", REASON), ("create_workspace", {})]))
        ran = self.ran()
        self.assertEqual(ran[:3], [("deliver", controller.CALLER, "blocked"),
                                   ("create_workspace", controller.CALLER, "skipped"),
                                   ("create_workspace", controller.CALLER, "ok")])
        self.assertIn("No candidate to deliver", self.contexts[1]["last_results"][0]["result"]["reason"])

    def test_rounds_that_only_look_are_unusable_and_the_advice_continues_without_the_agent(self):
        looks = [("get_knowledge", {}), ("list_candidate_files", {"candidate_id": "candidate-1"})]
        result = self.drive(lambda context: looks, policy={"max_failures": 2})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # The first round of looks is usable; each one after it moved nothing again and is unusable (plan S2).
        self.assertEqual(self.outcomes(), ["applied", "applied", "applied", "disabled"])
        steps = [(tool, caller) for tool, caller, _ in self.ran() if tool not in dict(looks)]
        self.assertEqual(steps, [(name, ADVICE) for name in FOLLOWED])

    def test_a_spent_round_budget_hands_the_job_to_the_advice(self):
        result = self.drive(follow, policy={"max_rounds": 2})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([caller for _, caller, _ in self.ran()], [controller.CALLER] * 2 + [ADVICE] * (len(FOLLOWED) - 2))
        self.assertEqual(self.outcomes(), ["applied", "applied", "budget_exhausted"])


class KnowledgeTests(Loop, unittest.TestCase):
    def test_the_workspace_holds_the_knowledge_index_and_get_knowledge_reads_the_records(self):
        # Change 6.7. Before: every round's workspace got a copy of the whole knowledge package.
        files, indexes, asked = [], [], []

        def answer(context):
            step = context["advice"]["step"]
            if step["tool"] == "run_agent" and not asked:
                asked.append(context["round"])  # look the capability's records up, then take the advised step
                return [("get_knowledge", {"capability_id": "core", "limit": 5}), (step["tool"], step["params"])]
            return follow(context)
        inner = self.agent(answer)

        def run(role, workspace, *arguments, **options):
            workspace = Path(workspace)
            files.append(sorted(path.relative_to(workspace).as_posix() for path in (workspace / "knowledge").rglob("*"))
                         if (workspace / "knowledge").exists() else None)
            if files[-1]:
                indexes.append(json.loads((workspace / "knowledge/index.json").read_text()))
            return inner(role, workspace, *arguments, **options)
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=run):
            execution._pipeline(self.config)
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "completed_with_gaps")
        # Before the contract is sealed there is no knowledge; from then on the workspace holds its index and, since
        # implementation plan S7, each selected capability's records in a file of its own and the global
        # requirements' (links of the job's cache, never the package itself).
        self.assertIsNone(files[0])
        index = indexes[-1]
        named = index["record_files"]
        self.assertEqual(sorted(named["capabilities"]), ["app", "core"])
        self.assertEqual({tuple(found) for found in files if found},
                         {tuple(sorted(["knowledge/index.json", "knowledge/" + named["global"],
                                        *("knowledge/" + name for name in named["capabilities"].values())]))})
        package = self.job_dir / "authoring/.nanolize-rewrite/knowledge"
        self.assertEqual(index["package_index"], json.loads((package / "index.json").read_text()))
        contracts = [json.loads(line) for line in (package / "contracts.jsonl").read_text().splitlines()]
        self.assertGreater(len(contracts), 0)
        self.assertEqual(sorted(index["contract_ids_by_capability"].get("core", [])),
                         sorted(item["id"] for item in contracts if "core" in item["capabilities"]))
        self.assertEqual(index["global_contract_ids"], [item["id"] for item in contracts if not item["capabilities"]])
        self.assertEqual(self.contexts[-1]["files"]["knowledge"], "knowledge/index.json")
        # The records come from the tool, a bounded slice, and the next round sees them.
        after = next(context for context in self.contexts if context["round"] == asked[0] + 1)
        read = next(item for item in after["last_results"] if item["tool"] == "get_knowledge")["result"]
        self.assertEqual(read["operation"], "knowledge_query")
        self.assertEqual(sorted(item["id"] for item in read["matches"]),
                         sorted(index["contract_ids_by_capability"]["core"])[:5])
        self.assertLessEqual(len(json.dumps(read)), 70_000)

    def test_get_knowledge_is_a_look_that_is_refused_before_there_is_knowledge(self):
        self.submit()
        begin_session(self.job_dir, "test")
        refused = invoke(self.config, "get_knowledge", {"capability_id": "core"})
        self.assertEqual(refused["outcome"], "blocked", refused)
        self.assertTrue(job_tools.lookup("get_knowledge").neutral)  # it moves no candidate: a round of looks is unusable
        for name in FREEZE:
            invoke(self.config, name)
        unknown = invoke(self.config, "get_knowledge", {"capability_id": "no-such-capability"})
        self.assertEqual(unknown["outcome"], "blocked", unknown)
        found = invoke(self.config, "get_knowledge", {"query": "zzz-no-record-says-this"})
        self.assertEqual((found["matches"], found["matched_contracts"]), ([], 0))


class TokenLimitTests(Loop, unittest.TestCase):
    def test_the_owners_token_limit_ends_the_rounds_and_the_job_waits_instead_of_delivering_what_fails(self):
        # Change 5.6: the owner's limit counts the controller's rounds (10 tokens each here) and the
        # authors together. It is spent once the first candidate is saved: the agent is not asked
        # again, the job verifies that candidate on its own, and with nothing accepted it stops for
        # its owner. Before, only author calls ended there and the rounds went on without a bound.
        asked = len(MAINLINE) + 2  # the freeze, the author call, the save
        self.submit([repair.B4, GOOD], max_attempts=3, max_total_tokens=10 * asked)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(follow)), \
                self.assertRaises(execution.TokenBudgetExceeded):
            execution._pipeline(self.config)
        self.assertEqual(self.outcomes(), ["applied"] * asked + ["budget_exhausted"])
        self.assertEqual(self.author_calls(), 1)
        self.assertFalse((self.job_dir / "result.json").exists())
        self.assertIn(("compare_behavior", ADVICE, "ok"), self.ran())  # verified without the agent
        # The advice says why the job stops, and it is the stop the job takes.
        state = read_state(self.config)
        self.assertEqual(advice.advise(state)["next"]["action"], "wait")
        self.assertIs(type(advice.step(state).error), execution.TokenBudgetExceeded)
        # The owner adds tokens: the agent is asked again and the repair call runs, on what was kept.
        more = self.owner._extension(self.config, {"status": "paused"}, tokens=10_000)
        execution._save(self.job_dir / "config.json", more)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(follow)):
            execution._pipeline(more)
        result = self.owner.status(self.job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.author_calls(), 2)
        self.assertEqual(result["result"]["candidate"], "candidate-2")


class UnusableBaselineTests(Loop, unittest.TestCase):
    """A sealed original baseline that is no usable oracle: plugin's seal stops the job, which is
    what the advice does; the agent may go on and deliver with gaps."""

    def setUp(self):
        Loop.setUp(self)
        self.manifest["checks"][0]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]  # fails on the original

    def test_a_job_whose_agent_does_not_answer_stops_on_an_unusable_baseline(self):
        # It stops there, as plugin's seal does, but waits for its owner: a resume asks the agent again.
        with self.assertRaises(execution.ControllerUnanswered) as stopped:
            self.drive(rounds([(name, {}) for name in FREEZE], then=lambda context: None))
        self.assertIsInstance(stopped.exception.stop, execution.BaselineUnusable)
        self.assertEqual([entry["tool"] for entry in self.ops()], list(FREEZE))
        self.assertEqual(self.ops()[-1]["result"]["baseline"], "unusable")
        step = self.contexts[1]["advice"]["step"]  # the agent was asked first, and told what the job would do
        self.assertEqual(step["stop"], "BaselineUnusable")
        self.assertEqual(self.ops("decision")[1]["result"]["default"], "stop")

    def test_an_agent_may_go_on_past_an_unusable_baseline_and_deliver_with_gaps(self):
        result = self.drive(rounds(
            [(name, {}) for name in FREEZE],
            [("run_agent", {"role": "implement"}), ("save_candidate", {"reason": "An implementation"}),
             ("compare_behavior", {})],
            [("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("deliver", REASON)],
            then=lambda context: self.fail("asked after delivery")))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertIn("original_retained_checks_not_passed", result["result"]["acceptance"]["gaps"])
        self.assertEqual({caller for _, caller, _ in self.ran()}, {controller.CALLER})


class RequestIdTests(Loop, unittest.TestCase):
    def test_a_named_call_runs_once_and_a_repeated_or_conflicting_name_gets_a_receipt(self):
        self.drive(rounds(
            [("create_workspace", {}, "env")],
            [("create_workspace", {}, "env"), ("capture_baseline", {})],  # recorded: nothing runs again
            [("get_knowledge", {}, "env")],  # another call under the same name
            [("capture_baseline", {}, "again"), ("seal_contract", {}, "again")],  # never twice in one answer
            [("capture_baseline", {}, "op-3")]))  # the journal's own form
        ops = self.ops()
        first = ops[0]
        self.assertEqual((first["tool"], first["id"], first["status"]), ("create_workspace", "env", "ok"))
        replay = ops[1]
        self.assertEqual((replay["tool"], replay["status"], replay["result"]["operation_id"], replay["ref"]),
                         ("create_workspace", "skipped", "env", {"round": 2, "index": 0}))
        self.assertIn("nothing ran again", replay["result"]["reason"])
        self.assertNotIn("id", replay)  # a receipt is its own operation, never the named one
        self.assertEqual((ops[2]["tool"], ops[2]["status"]), ("capture_baseline", "skipped"))
        conflict = ops[3]
        self.assertEqual((conflict["tool"], conflict["status"]), ("get_knowledge", "invalid"))
        self.assertIn("already names another call", conflict["result"]["reason"])
        errors = [entry["result"]["errors"] for entry in self.ops("decision")[3:5]]
        self.assertIn("names an earlier call of this answer", errors[0][0])
        self.assertIn("request_id is 1 to 100", errors[1][0])
        self.assertEqual(len([entry for entry in ops if entry["tool"] == "create_workspace"
                              and entry["status"] == "ok"]), 1)
        # The fourth answer's first call ran under its name; the rest of the job followed the advice.
        self.assertEqual([entry["id"] for entry in ops if entry["tool"] == "capture_baseline"
                          and entry["status"] == "ok" and "id" in entry], ["again"])
        self.assertTrue(ledger.head(read_state(self.config).progress)["delivered"])

    def test_single_steps_run_a_pending_call_under_its_request_id(self):
        self.submit()
        begin_session(self.job_dir, "test")
        answer = rounds([("create_workspace", {}, "env"), ("capture_baseline", {}, "first")])
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(answer)):
            taken = job_runner.step(self.config, 2)
        self.assertEqual([item["tool"] for item in taken], ["create_workspace", "capture_baseline"])
        self.assertEqual([entry["id"] for entry in self.ops()], ["env", "first"])

    def test_the_answer_schema_names_request_ids_and_background_and_parse_checks_them(self):
        call = controller.answer_schema()["properties"]["calls"]["items"]
        # Plan S3: each call also names its condition (when, null for none).
        self.assertEqual(call["required"], ["tool", "arguments_json", "request_id", "background", "when"])
        self.assertEqual(call["properties"]["background"], {"type": ["boolean", "null"]})
        # tomli (I13): the schema took any text of 100 characters as a request id, the call then refused
        # "repair-api-import-first correction " for its space, and the batch of three was lost. The schema
        # states the form every call requires, from the one definition both use.
        import itertools, re
        from nanolize import effort_runner, job_tools
        self.assertEqual(call["properties"]["request_id"], job_tools.REQUEST_ID_SCHEMA)
        self.assertEqual(job_tools.REQUEST_ID_SCHEMA, {"type": ["string", "null"], "maxLength": 100,
                                                       "pattern": "^" + job_tools.REQUEST_ID.pattern + "$"})

        def named(request_id):
            return {"calls": [{"tool": "run_checks", "arguments_json": "{}", "request_id": request_id, "background": None,
                               "when": None}], "reason": "r", "follow": None}
        # With a final line break too (review: the validator took "fix-1\n", which a call refuses).
        for refused in ("repair-api-import-first correction ", "a b", "", "op-3", "op-", "a" * 101, "caf\u00e9",
                        "fix-1\n", "op\n", "a" * 99 + "\n"):
            with self.subTest(request_id=refused):
                with self.assertRaisesRegex(ValueError, "does not match its pattern|length is outside the permitted range"):
                    effort_runner._validate(named(refused), controller.answer_schema())
                self.assertIn("request_id is 1 to 100", controller.parse(named(refused)["calls"])[2][0])  # the call's own check stays
        for taken in (None, "a", "o", "op", "opx", "op_1", "Op-1", "o-p", "repair-api-import-first", "a" * 100, "-", "_"):
            with self.subTest(request_id=taken):
                effort_runner._validate(named(taken), controller.answer_schema())
                self.assertEqual(controller.parse(named(taken)["calls"])[2], [])
        # The form is written without a lookahead (a schema's pattern is a plain expression): it takes
        # exactly the ids the form before took.
        before = re.compile(r"(?!op-)[A-Za-z0-9_-]{1,100}")
        for text in map("".join, itertools.chain.from_iterable(itertools.product("op-_aZ9 .", repeat=n) for n in range(6))):
            if bool(before.fullmatch(text)) != bool(job_tools.REQUEST_ID.fullmatch(text)):
                self.fail("the two forms differ on " + repr(text))
        # python-dotenv: an answer of eight calls was refused whole for a reason of 1,296 characters ("at most
        # 1000"), and the round fell back to the advised step. The record keeps 1,000; the answer may hold more.
        from nanolize import effort_runner
        long = {"calls": [{"tool": "run_checks", "arguments_json": "{}", "request_id": None, "background": None,
                           "when": None}], "reason": "because " * 162, "follow": None}
        self.assertEqual(len(long["reason"]), 1296)
        effort_runner._validate(long, controller.answer_schema())
        with self.assertRaisesRegex(ValueError, r"\(8008 characters; at most 8000\)"):
            effort_runner._validate({**long, "reason": "because " * 1001}, controller.answer_schema())
        calls, dropped, errors = controller.parse(
            [{"tool": "run_agent", "arguments_json": "{}", "request_id": "a", "background": True},
             {"tool": "save_candidate", "arguments_json": '{"reason": "r"}', "request_id": None, "background": None},
             {"tool": "run_checks", "arguments_json": "{}", "request_id": None, "background": "yes"}])
        self.assertEqual(calls, [{"tool": "run_agent", "params": {}, "request_id": "a", "background": True},
                                 {"tool": "save_candidate", "params": {"reason": "r"}}])
        self.assertIn("background is true, false or null", errors[0])
        self.assertEqual([item["status"] for item in dropped], ["invalid"])


class CorrectionTests(Loop, unittest.TestCase):
    """An answer refused before any of its calls ran is corrected once, in the same round."""
    LONG = "Keep the falsey values. " * 189  # 4,536 characters; an author's instructions hold 4,000

    def corrected(self, first, second, then=follow):
        """An agent whose second round answers ``first`` and, asked to correct it, ``second``."""
        def answer(context):
            if context["round"] == 1:
                return [(name, {}) for name in FREEZE]
            if context["round"] == 2:
                return second if self.correcting else first
            return then(context)
        return answer

    def second_round(self):
        return next(entry for entry in self.ops("decision") if entry["result"]["round"] == 2)["result"]

    def test_an_over_long_instruction_is_corrected_in_the_same_round_and_its_batch_runs(self):
        # tqdm: the controller's instructions for the author were 4,527 characters; the limit is 4,000. The call
        # was invalid, the batch was dropped, the round (two minutes, 310,000 tokens) was lost and the job took
        # the default step without the instructions. Now the same round says what was wrong and asks once more.
        self.assertGreater(len(self.LONG), 4000)
        short = self.LONG[:3000]
        result = self.drive(self.corrected([("run_agent", {"instructions": self.LONG}), ("save_candidate", REASON)],
                                           [("run_agent", {"instructions": short}), ("save_candidate", REASON)]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        record = self.second_round()
        self.assertEqual((record["outcome"], [call["tool"] for call in record["calls"]], record["errors"]),
                         ("applied", ["run_agent", "save_candidate"], []))
        wrong = ("call 1 (run_agent): parameter instructions: Result string length is outside the permitted range "
                 "(%d characters; at most 4000)" % len(self.LONG))
        # The record keeps what the refused answer was and cost; the round's own numbers are those of both answers.
        self.assertEqual(record["correction"], {"errors": [wrong], "tokens": 10, "cached_input_tokens": None,
                                                "answer": "applied"})
        self.assertEqual(record["tokens"], 20)
        ran = [(entry["tool"], entry["status"], entry["params"].get("instructions"))
               for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual(ran, [("run_agent", "ok", short), ("save_candidate", "ok", None)])  # no receipt of the refused calls
        # The second answer was asked with the same prompt, so a model service reads it from its cache, and one
        # more line: which call, which parameter, the length it had and the limit.
        asked = [(run, prompt) for number, run, prompt in self.asked if number == 2]
        self.assertEqual([run for run, _ in asked], ["run", "correction"])
        self.assertEqual(asked[1][1], asked[0][1] + "\n" + prompts.render("controller.correction", errors=json.dumps([wrong])))
        # One round was used, not two; the next round reads the batch's results, not a refusal.
        self.assertEqual((self.contexts[2]["round"], self.contexts[2]["budget"]["rounds_used"]), (3, 2))
        self.assertEqual([item["status"] for item in self.contexts[2]["last_results"]], ["ok", "ok"])
        self.assertEqual(self.outcomes()[:2], ["applied", "applied"])
        events = [event["message"] for event in result["events"] if event["phase"] == "controller"]
        self.assertIn("Controller round 2: the answer was refused before any call ran; asking once for a corrected one.", events)

    def test_two_refused_answers_lose_the_round_and_the_job_takes_the_advised_step(self):
        unknown = [("run_agent", {"depth": 3})]
        self.drive(self.corrected([("run_agent", {"instructions": self.LONG})], unknown))
        record = self.second_round()
        self.assertEqual((record["outcome"], record["calls"], record["tokens"], record["correction"]["answer"]),
                         ("invalid", [], 20, "invalid"))
        self.assertIn("unknown parameter depth", record["errors"][0])               # the second answer's fault
        self.assertIn("at most 4000", record["correction"]["errors"][0])            # the first one's
        self.assertEqual(len([run for number, run, _ in self.asked if number == 2]), 2)  # one correction, never two
        receipts = [(entry["tool"], entry["caller"], entry["status"]) for entry in self.ops()
                    if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual(receipts, [("run_agent", controller.CALLER, "invalid")])
        after = self.ran()[len(FREEZE) + 1]
        self.assertEqual(after, ("run_agent", ADVICE, "ok"))  # the advised step, as before
        self.assertEqual(self.contexts[2]["previous_rounds"][-1]["outcome"], "invalid")
        # The first round's freeze was the agent's (every step); the rest is the mainline's.
        self.assertEqual([entry["tool"] for entry in self.ops() if entry["status"] == "ok"],
                         [*FREEZE, *FOLLOWED[len(MAINLINE):]])

    def test_an_answer_whose_first_call_can_run_is_not_corrected(self):
        self.drive(self.corrected([("run_agent", {}), ("save_candidate", {"reason": "r", "depth": 1})],
                                  self.fail))
        record = self.second_round()
        self.assertEqual((record["outcome"], [call["tool"] for call in record["calls"]], "correction" in record,
                          record["tokens"]), ("applied", ["run_agent"], False, 10))
        self.assertEqual([(entry["tool"], entry["status"]) for entry in self.ops()
                          if (entry.get("ref") or {}).get("round") == 2], [("run_agent", "ok"), ("save_candidate", "invalid")])
        self.assertEqual([run for number, run, _ in self.asked if number == 2], ["run"])

    def test_an_answer_that_has_not_the_answers_form_is_corrected_too(self):
        # A runner that does not hold its model to the schema: the run refuses the answer (invalid_result),
        # and the agent is told what the form is.
        malformed = {"status": "invalid_result", "error": "Result string does not match its pattern",
                     "usage": {"total_tokens": 7}, "result": None}
        self.drive(self.corrected(malformed, [("run_agent", {}, "author-1")]))
        record = self.second_round()
        self.assertEqual((record["outcome"], record["calls"][0]["request_id"], record["tokens"]), ("applied", "author-1", 17))
        self.assertEqual(record["correction"]["errors"], [
            "the answer does not have the form of an answer (Result string does not match its pattern): "
            + controller.ANSWER_FORM])
        self.assertIn("request_id is null, or 1 to 100 letters, digits, - or _ and does not start with op-",
                      controller.ANSWER_FORM)
        # Twice malformed: the round is what the first answer made it, unavailable, as before.
        self.setUp()
        self.drive(self.corrected(malformed, malformed))
        record = self.second_round()
        self.assertEqual((record["outcome"], record["errors"], record["tokens"], record["correction"]["answer"]),
                         ("unavailable", ["invalid_result"], 14, "unavailable"))

    def test_no_answer_and_a_changed_workspace_are_not_corrected_and_a_correction_stays_within_the_budgets(self):
        for receipt, changed in (({"status": "failed", "result": None}, False), ({"status": "timeout"}, False),
                                 ({"status": "completed", "result": {"calls": [], "reason": ""}}, True)):
            with self.subTest(status=receipt["status"], changed=changed):
                self.assertIsNone(controller._refused(receipt, controller._judged(receipt, changed)))
        from types import SimpleNamespace

        def state(total_tokens=None, spent=(10,)):  # rounds of this session: unknown usage there ends the asking
            return SimpleNamespace(config={"strategy": {"total_tokens": total_tokens}}, session=1, decisions=[
                {"session": 1, "outcome": "applied", "result": {"tokens": tokens}} for tokens in spent])
        self.assertTrue(controller._correctable(state(), {"tokens": None}, controller.MIN_SECONDS))
        self.assertFalse(controller._correctable(state(), {"tokens": 10}, controller.MIN_SECONDS - 1))  # the round's time is spent
        self.assertTrue(controller._correctable(state(total_tokens=25), {"tokens": 10}, 60))
        self.assertFalse(controller._correctable(state(total_tokens=25), {"tokens": 15}, 60))  # the token budget is spent
        self.assertFalse(controller._correctable(state(total_tokens=25), {"tokens": None}, 60))  # unknown usage, a budget
        self.assertFalse(controller._correctable(state(total_tokens=25, spent=(None,)), {"tokens": 1}, 60))
        self.assertEqual(controller._both({"tokens": 10, "cached_input_tokens": 4}, {"tokens": 5, "cached_input_tokens": None}),
                         {"tokens": 15, "cached_input_tokens": None, "duration_seconds": None})


    def test_an_agent_that_wrote_into_its_workspace_is_not_asked_to_correct_a_malformed_answer(self):
        # Review: the workspace stays changed, so the second answer would be refused for it as well.
        malformed = {"status": "invalid_result", "error": "Result string does not match its pattern", "result": None}
        self.assertIsNotNone(controller._refused(malformed, controller._judged(malformed, False)))
        self.assertIsNone(controller._refused(malformed, controller._judged(malformed, True)))

    def test_a_run_that_wrote_no_answer_is_told_so_without_a_path_of_the_job_s_state(self):
        # Review: a runner that exits 0 without an answer gave "[Errno 2] No such file or directory:
        # '<state>/jobs/<id>/controller/0001/run/result.json'", which the correction sent to the controller
        # and the round's record kept.
        from nanolize import effort_runner
        workspace = self.base / "empty-workspace"
        workspace.mkdir()
        receipt = effort_runner.run_agent("controller", workspace, "prompt", controller.answer_schema(), self.base / "empty-run",
                                          config={"runner_argv": [sys.executable, "-c", "pass"], "run_timeout": 30})
        self.assertEqual(receipt["status"], "invalid_result")
        refused = controller._refused(receipt, controller._judged(receipt, False))
        self.assertEqual(refused, ["no answer was written: an answer is " + controller.ANSWER_FORM])
        self.assertEqual(receipt["error"], "No answer was written (FileNotFoundError)")  # what a caller may pass on
        self.assertNotIn(str(self.base), json.dumps(refused))

    def test_an_interrupted_round_that_had_asked_for_a_correction_meters_the_time_of_both_answers(self):
        # Review: the tokens of both answers were summed and the seconds of the first alone were kept, so
        # the controller's total_seconds undercounted.
        self.submit()
        for name, tokens, cached, seconds in (("run", 10, 4, 5.5), ("correction", 20, 6, 7.25)):
            run = self.job_dir / "controller" / "0001" / name
            run.mkdir(parents=True)
            execution._save(run / "run.json", {"status": "invalid_result", "duration_seconds": seconds,
                                               "cleanup": {"state": "released"},
                                               "usage": {"total_tokens": tokens, "cached_input_tokens": cached}})
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(follow)):
            job_runner.step(self.config, 1)
        interrupted = self.ops("decision")[0]["result"]
        self.assertEqual((interrupted["round"], interrupted["outcome"], interrupted["errors"]),
                         (1, "unavailable", ["the round was interrupted"]))
        self.assertEqual((interrupted["tokens"], interrupted["cached_input_tokens"], interrupted["duration_seconds"]),
                         (30, 10, 12.75))
        # A second run that left no receipt adds nothing known: the first answer's numbers stand, its tokens
        # counted and the round's usage incomplete (before, the tokens were unknown and the owner's limit lost them).
        self.assertEqual(controller._both({"tokens": 10, "cached_input_tokens": 4, "duration_seconds": 5.5},
                                          {"tokens": None, "cached_input_tokens": None, "duration_seconds": None}),
                         {"tokens": 10, "cached_input_tokens": None, "duration_seconds": 5.5, "usage_complete": False})


class BackgroundTests(Loop, unittest.TestCase):
    def test_a_background_author_call_lets_the_batch_go_on_and_one_look_later_the_job_waits_for_it(self):
        self.write_runner(delay=2)
        result = self.drive(rounds(
            [(name, {}) for name in FREEZE],
            [("run_agent", {"role": "implement"}, "author", True)],
            [("get_knowledge", {"limit": 1})],  # a look while it runs: the job then waits
            [("get_knowledge", {"limit": 1}), ("save_candidate", {"reason": "Its drafts"})]))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.contexts[2]["last_results"][-1]["status"], "running")
        looked = self.contexts[2]  # the round asked while the author ran: it saw the call running
        self.assertEqual((looked["last_results"][-1]["tool"], looked["last_results"][-1]["id"]), ("run_agent", "author"))
        # The next round came once the author had returned: no round in between only polled.
        self.assertEqual([item["tool"] for item in self.contexts[3]["last_results"]], ["get_knowledge", "run_agent"])
        self.assertEqual([item["status"] for item in self.contexts[3]["operations"] if item["id"] == "author"], ["ok"])
        author = next(entry for entry in self.ops() if entry["tool"] == "run_agent")
        self.assertEqual((author["id"], author["status"], author["ref"]), ("author", "ok", {"round": 2, "index": 0}))

    def test_a_background_call_does_not_end_its_batch_and_the_next_call_waits_for_it(self):
        self.write_runner(delay=1)
        self.drive(rounds([(name, {}) for name in FREEZE],
                          [("run_agent", {"role": "implement"}, None, True), ("save_candidate", {"reason": "Its drafts"})]))
        ops = [entry for entry in self.ops() if entry.get("ref", {}).get("round") == 2]
        self.assertEqual([(entry["tool"], entry["status"]) for entry in ops], [("run_agent", "ok"), ("save_candidate", "ok")])
        self.assertLessEqual(ops[0]["seq"], ops[1]["seq"])


    def test_a_workspace_whose_background_author_runs_is_shown_running(self):
        self.write_runner(delay=2)

        def answer(context):
            if context["round"] == 1:
                return [(name, {}) for name in FREEZE]
            if context["round"] == 2:
                return [("create_implementation_workspace", {"reason": "An alternative"})]
            if context["round"] == 3:
                self.workspace = context["last_results"][0]["result"]["workspace_id"]
                return [("run_workspace_agents", {"requests": [{"workspace_id": self.workspace}]}, None, True)]
            if context["round"] == 4:  # the owner looks while the author runs
                self.status = invoke(self.config, "get_workspace_status")
            return follow(context)
        self.drive(answer, max_attempts=3)
        # The next round was asked while the author still ran (its batch went on without it).
        looked = self.contexts[3]["last_results"]
        self.assertEqual([(item["tool"], item["status"]) for item in looked], [("run_workspace_agents", "running")])
        self.assertEqual([(item["id"], item["calls"]) for item in self.contexts[3]["workspaces"]["items"]],
                         [(self.workspace, [])])
        self.assertEqual([(item["id"], item["running"], item["calls"]) for item in self.status["workspaces"]],
                         [(self.workspace, True, [])])
        done = invoke(self.config, "get_workspace_status")["workspaces"][0]
        self.assertEqual((done["running"], len(done["calls"])), (False, 1))


class GuideTests(unittest.TestCase):
    def test_the_guide_of_the_final_tool_set_names_every_tool_and_the_answer_protocol(self):
        guide = prompts.text("controller.guide")
        # The test facts are gone from the guide: no step of a job writes them any more, so the guide names no tool
        # for them, and the registry has none.
        self.assertNotIn("write_test_facts", guide)
        self.assertIsNone(job_tools.lookup("write_test_facts"))
        # Every tool a controller may see (plan S8), of a job that has every switch on.
        for spec in controller.visible_tools({"performance": {}}):
            # A tool only some jobs have is named in the paragraph the guide of those jobs gains, and nowhere else.
            judged = not job_tools.offered(spec, None)
            self.assertIn(spec.name, prompts.text("controller.guide.performance") if judged else guide)
            self.assertEqual(spec.name in guide, not judged, spec.name)
        self.assertIn("compare_performance", [spec.name for spec in controller.visible_tools(config={"performance": {}})])
        for word in ("arguments_json", "request_id", "background", "advice.step", "advice.next", "check-N",
                     "candidate-check-N", "unstable", "obligations", "target original", "target candidate",
                     "force", "reused", "baseline unusable", "refreeze"):
            self.assertIn(word, guide)
        self.assertNotIn("decide_next", guide)
        self.assertNotIn("default_next", guide)

    def test_the_guide_says_what_a_rejected_author_output_ends_and_what_a_second_refused_answer_loses(self):
        # Review: the sentences on the correction stood between "you are asked again" and "So does an author
        # call ... when its output is rejected", which then read as: a rejected output loses the round and
        # the job takes advice.step. It ends the batch, and the controller is asked again.
        guide = prompts.text("controller.guide")
        self.assertIn("(invalid with what was wrong, or skipped), and you are asked again. So does an author call "
                      "(run_agent) or a call that saves a candidate", guide)
        self.assertIn("would have worked on the code from before. An answer that can run nothing (its first call is "
                      "invalid, or it does not have this form) is not lost at once", guide)
        self.assertIn("A second such answer loses the round, and the job takes advice.step. A batch that a hold", guide)

    def test_the_guide_gives_select_candidate_the_stage_the_context_names(self):
        # The context's stage is the stage tag of advice.step's tool (controller._stage), and a delegation's until is
        # judged on it: select_candidate's is rewrite, which the guide's mainline listed under deliver.
        from types import SimpleNamespace
        from nanolize.strategies import Step
        self.assertEqual(controller._stage(SimpleNamespace(checkpoint={}), Step("select_candidate", {})), "rewrite")
        guide = prompts.text("controller.guide")
        self.assertIn("and deliver (select_candidate, whose tool is of stage rewrite, then deliver)", guide)
        self.assertNotIn("deliver (select_candidate, deliver)", guide)

    def test_the_guide_names_every_source_of_the_caps_a_seal_returns(self):
        # acceptance.seal_caps' sources, as the freeze paragraph names them: the checks and installation steps their
        # owner excluded here and a coverage audit that is not ready were left out.
        paragraph = next(part for part in prompts.text("controller.guide").split("\n") if part.startswith("Freeze."))
        for source in ("installation not configured", "owner delivery checks or installation steps their owner excluded here",
                       "a coverage audit that is not ready", "a baseline that is no usable oracle",
                       "the original's own failures, instability or exclusions leave unverified",
                       "capabilities nothing verifies after the seal", "original tests nothing verifies"):
            self.assertIn(source, paragraph)
        self.assertNotIn("task effort", paragraph)  # a job assesses none, so no cap is of it

    def test_the_guide_says_the_freeze_prepares_the_environments_right_after_create_workspace(self):
        # No job has a step that writes test facts: the mainline prepares the original and then the candidate
        # after create_workspace and captures the baseline next. The guide's Environments paragraph said the
        # freeze prepares them "before write_test_facts".
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller"},
                  "prepare_checks": [{"name": "setup", "argv": [sys.executable, "-c", "pass"]}]}
        steps = []
        for _ in range(4):
            step = advice.step(tools.state(ops=[tools.op(name, params=params) for name, params in steps], config=config))
            steps.append((step.tool, step.params))
        self.assertEqual(steps, [("create_workspace", {}), ("prepare_environment", {"target": "original"}),
                                 ("prepare_environment", {"target": "candidate"}), ("capture_baseline", {})])
        paragraph = next(part for part in prompts.text("controller.guide").split("\n") if part.startswith("Environments."))
        self.assertIn("the usual freeze prepares the original and then the candidate right after create_workspace", paragraph)
        self.assertNotIn("before write_test_facts", paragraph)

    def test_the_guide_says_an_answer_of_follow_alone_whose_step_was_refused_moved_nothing(self):
        # An answer that only delegated, whose one step was a delivery best_reachable held back: the step is counted (the
        # context's follow, max_steps) yet it moved nothing, so the round is unusable (controller._effect, decision 30).
        # The guide said only that an answer of follow alone whose delegation took no step is unusable.
        from types import SimpleNamespace
        answer = {"round": 2, "outcome": "applied", "calls": [], "follow": {"until": "deliver", "max_steps": None}}
        held = {"seq": 4, "tool": "deliver", "status": "blocked", "outcome": "blocked", "caller": controller.CALLER,
                "params": {"reason": "Nothing left to close", "require": "best_reachable"}, "ref": {"round": 2, "follow": 1},
                "result": {"outcome": "blocked", "require": "best_reachable", "status": "completed_with_gaps"}}
        state = SimpleNamespace(history=(held,), session=1,
                                decisions=({"seq": 3, "session": 1, "outcome": "applied", "result": answer},))
        self.assertEqual(len(controller._delegated(state, 2)), 1)
        self.assertEqual(controller._effect(state, answer), "nothing")
        self.assertTrue(controller._unusable(state, answer))
        guide = prompts.text("controller.guide")
        self.assertIn("an answer with follow alone whose delegation took no such step is unusable: a refused step, such as "
                      "a delivery best_reachable held back, moves nothing", guide)
        self.assertNotIn("whose delegation took no step is unusable", guide)


class ContractContextTests(contracts.NextJob):
    def test_the_context_names_the_contract_its_obligations_requests_and_the_freeze_it_still_needs(self):
        config = self.frozen()
        state = read_state(config)
        section = controller._contract(state)
        self.assertEqual((section["id"], section["requirements"], section["owner_revision"], section["awaiting"]),
                         ("initial", "initial", "initial", None))
        self.assertEqual([(item["id"], item["current"]) for item in section["obligations"]],
                         [("check-1", "check-1"), ("check-2", "check-2")])
        self.assertEqual((section["refreeze"], section["revision_requests"]), ([], []))
        saved = invoke(config, "save_contract", {"reason": "Diagnose the export", "notes": "Only export",
                                                 "check_names": ["check-2"]})
        requested = invoke(config, "request_revision", {"revision": self.revision()})
        section = controller._contract(read_state(config))
        self.assertEqual(section["id"], saved["contract"])
        self.assertEqual([(item["id"], item["current"]) for item in section["obligations"]],
                         [("check-1", None), ("check-2", "check-1")])
        self.assertEqual([step["step"] for step in section["refreeze"]], ["capture_baseline"])
        self.assertEqual(section["revision_requests"], [requested["request_id"]])
        # A freeze step that ran under the new contract is no longer open.
        self.assertNotEqual(invoke(config, "capture_baseline")["outcome"], "blocked")
        self.assertEqual(controller._contract(read_state(config))["refreeze"], [])
        # The author learns why the contract in force was saved.
        invoke(config, "run_agent", {"role": "implement"})
        request = max((self.job_dir / "author-calls").glob("author-request-*.json"), key=lambda path: path.stat().st_mtime)
        self.assertEqual(json.loads(request.read_text())["contract_refinement"],
                         {"reason": "Diagnose the export", "notes": "Only export", "environment": {}})

    def test_an_author_under_the_reviewed_contract_is_told_so(self):
        config = self.frozen()
        invoke(config, "run_agent", {"role": "implement"})
        request, = (self.job_dir / "author-calls").glob("author-request-*.json")
        self.assertEqual(json.loads(request.read_text())["contract_refinement"]["reason"], "Owner-selected input")

    def test_an_authorization_ends_the_pending_requests(self):
        config = self.frozen()
        requested = invoke(config, "request_revision", {"revision": self.revision()})
        self.authorized(config)
        section = controller._contract(read_state(config))
        self.assertEqual(section["revision_requests"], [])
        self.assertNotEqual(section["owner_revision"], "initial")
        self.assertTrue(requested["request_id"])

    def test_a_job_before_its_freeze_has_no_contract_section(self):
        state = read_state(self.frozen())
        self.assertIsNotNone(controller._contract(state))
        self.assertIsNone(controller._contract(dataclasses.replace(state, checkpoint=None)))


class WorkerTests(unittest.TestCase):
    """Jobs of the final tool set in real job workers; each round launches the offline agent. The first round
    comes once the mainline's first comparison has returned (FIRST), so a script's round 1 is the selection of
    the candidate it compared, or, where the script needs more steps than a selection and a delivery, the
    repair of a first implementation that failed (failing_first)."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    body_runner = tools.JobToolTests.body_runner

    def failing_first(self, delay=0):
        """The author's first implementation fails its comparison and its next call repairs it (launch the job
        with max_attempts=3): the job takes REPAIRED. Each call leaves prompt-<n> beside the drafts when it
        starts; with ``delay`` the repair then lasts that long, so a test can act while it runs."""
        self.body_runner([repair.B4, GOOD])
        if delay:
            self.runner.write_text(self.runner.read_text() + "import time\nif n == 2: time.sleep(%r)\n" % delay)

    def launch(self, rounds_=(), otherwise="follow", policy=None, **options):
        agent = ControllerAgent(self.base / "controller-agent", rounds_, otherwise)
        owner = self.controller(strategy="controller", controller_policy=agent.policy(**(policy or {})), **options)
        job = owner.submit(self.selection(owner), "next")
        self.addCleanup(self.halt, owner, job["job_id"])
        return owner, job, agent

    @staticmethod
    def halt(owner, job_id):
        if owner.status(job_id)["status"] not in execution.TERMINAL:
            owner.cancel(job_id)

    def finish(self, owner, job, status="completed_with_gaps"):
        """The worker's terminal record. A job that ended is returned once its worker has exited: the worker
        writes the line of the step that ended the job into the operations log after that record (see
        test_controller_worker's finish)."""
        result = self.wait(owner, job, timeout=120)
        if result["status"] != status:
            directory = self.private(job, "")
            failure = directory / "failure.json"
            self.fail("\n".join([json.dumps(result, default=str)[-3000:], failure.read_text() if failure.exists() else "",
                                 *(path.read_text()[-3000:] for path in sorted(directory.glob("launches/*/worker.log")))]))
        if status in execution.ENDED:
            self.await_job_exit(owner, job)
        return result

    def journal(self, job, kind="op"):
        return [entry for entry in read_journal(self.private(job, "")) if entry["kind"] == kind]

    def test_a_worker_whose_controller_follows_the_advice_delivers_the_job(self):
        owner, job, agent = self.launch()
        result = self.finish(owner, job)
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], FOLLOWED)
        # The mainline's steps to the first comparison, then the agent's: the selection and the delivery.
        chosen = FOLLOWED[len(FIRST):]
        self.assertEqual([entry["caller"] for entry in ops], [ADVICE] * len(FIRST) + [controller.CALLER] * len(chosen))
        decisions = [entry["result"] for entry in self.journal(job, "decision")]
        self.assertEqual([(item["round"], item["outcome"], item["tokens"]) for item in decisions],
                         [(number, "applied", TOKENS) for number in range(1, len(chosen) + 1)])
        contexts = agent.contexts()
        self.assertEqual([contexts[number]["advice"]["step"]["tool"] for number in sorted(contexts)], chosen)
        self.assertEqual(result["result"]["strategy"]["calls"], len(chosen))
        self.assert_original_unchanged()

    def test_named_calls_reach_the_worker_and_a_worker_never_runs_one_twice(self):
        # The agent's first call is the selection of the candidate the mainline compared (before the rule of the
        # first comparison: the workspace, the job's first step).
        select = ["select_candidate", {"candidate_id": "candidate-1", **REASON}, "pick"]
        owner, job, agent = self.launch([[select], [select]])
        self.finish(owner, job)
        ops = self.journal(job)
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in ops[:len(FIRST)]], [(name, ADVICE) for name in FIRST])
        self.assertEqual([(entry["tool"], entry.get("id"), entry["status"]) for entry in ops[len(FIRST):len(FIRST) + 2]],
                         [("select_candidate", "pick", "ok"), ("select_candidate", None, "skipped")])

    def test_a_request_id_the_answer_schema_refuses_is_corrected_in_the_round_that_gave_it(self):
        # tomli (I13), through a real agent run: "first correction " has a space. The answer schema refuses
        # it now (before: the call did, and the round's batch was lost); the round asks once more and the
        # corrected batch runs. The round is the job's first, after the mainline's comparison.
        select = ["select_candidate", {"candidate_id": "candidate-1", **REASON}]
        owner, job, agent = self.launch([{"corrected": [[[*select, "first correction "]], [[*select, "first-correction"]]]}])
        self.finish(owner, job)
        decision = self.journal(job, "decision")[0]["result"]
        self.assertEqual((decision["outcome"], decision["calls"][0]["request_id"], decision["tokens"]),
                         ("applied", "first-correction", 2 * TOKENS))
        self.assertEqual(decision["correction"]["answer"], "applied")
        self.assertIn("does not match its pattern", decision["correction"]["errors"][0])
        self.assertIn("request_id is null, or 1 to 100 letters", decision["correction"]["errors"][0])
        first = self.journal(job)[len(FIRST)]  # the first call a round chose
        self.assertEqual((first["tool"], first["id"], first["status"], first["ref"]),
                         ("select_candidate", "first-correction", "ok", {"round": 1, "index": 0}))
        receipts = {name: json.loads(self.private(job, "controller/0001/" + name + "/run.json").read_text())
                    for name in ("run", "correction")}
        self.assertEqual({name: item["status"] for name, item in receipts.items()},
                         {"run": "invalid_result", "correction": "completed"})
        # The second answer was asked with the first prompt as it stood (a model service reads it from its
        # cache), then one line saying what was wrong, then the notice every prompt ends with.
        notice = "\n" + prompts.text("shared.isolation") + "\n"
        before = self.private(job, "controller/0001/run/prompt.txt").read_text()
        sent = self.private(job, "controller/0001/correction/prompt.txt").read_text()
        self.assertTrue(before.endswith(notice) and sent.endswith(notice))
        self.assertTrue(sent.startswith(before[:-len(notice)] + "\nCorrection. Your answer to this round was refused "
                                        "before any of its calls ran"), sent[-600:])
        self.assertEqual(len(agent.contexts()), len(self.journal(job, "decision")))  # one round, asked twice

    def test_a_clarification_pauses_the_worker_until_the_owner_answers_then_the_resumed_job_delivers(self):
        question = "Should a present but false value win over the default?"
        ask = [["request_clarification", {"question": question, "capabilities": ["core"], "wait": True}]]
        # The agent asks in its first round. The first implementation failed its comparison (failing_first), so an
        # author call follows the answer: the repair.
        self.failing_first()
        owner, job, agent = self.launch([ask], policy={"owner_attends": True}, max_attempts=3)
        directory = self.private(job, "")
        paused = self.finish(owner, job, "paused")
        self.assertFalse(paused["resume_available"], paused)
        self.await_job_exit(owner, job)  # the wait released the worker
        with self.assertRaisesRegex(execution.AwaitingAnswer, "clarification-1"):
            owner.resume(job["job_id"])
        job_debug.answer(directory, "clarification-1", "Yes: a present value is returned even when it is false.")
        self.finish(owner, owner.resume(job["job_id"]))
        self.assertEqual([entry["reason"] for entry in self.journal(job, "session")], ["start", "resume"])
        # The resumed worker asked again, and the agent saw the answer; so did the author of the repair.
        self.assertEqual(agent.contexts()[2]["clarifications"]["clarification-1"]["answer"],
                         "Yes: a present value is returned even when it is false.")
        request = max((directory / "author-calls").glob("author-request-*.json"), key=lambda path: path.stat().st_mtime)
        self.assertEqual(json.loads(request.read_text())["clarifications"][0]["request_id"], "clarification-1")
        self.assertEqual([entry["tool"] for entry in self.journal(job) if entry["status"] == "ok"], REPAIRED)

    def test_a_worker_out_of_the_owners_tokens_is_paused_until_the_owner_adds_some(self):
        # The offline author reports no usage, so the tokens spent are the rounds', and the first of them comes
        # after the first comparison. That one failed (failing_first): one round that only looks spends the
        # limit, and the repair the job needs is an author call it cannot pay for. Before the rule of the first
        # comparison two rounds of the freeze spent the limit before any author call.
        self.failing_first()
        owner, job, agent = self.launch([batch("get_knowledge")], max_total_tokens=TOKENS, max_attempts=3)
        paused = self.finish(owner, job, "paused")
        self.assertEqual((paused["waits_for"], paused["pause"]), ("token_budget_exhausted",
                         {"reason": "token_budget_exhausted", "awaiting": []}), paused)
        # The job holds the candidate the mainline compared, which failed: nothing accepted, but one to deliver.
        self.assertRegex(paused["events"][-1]["message"], "nothing accepted can be delivered.* add tokens .* or resume "
                         r"with --deliver \(or deliver\) for the best candidate there is")
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in self.journal(job)],
                         [*[(name, ADVICE) for name in FIRST], ("get_knowledge", controller.CALLER)])
        self.assertEqual([entry["outcome"] for entry in self.journal(job, "decision")], ["applied", "budget_exhausted"])
        # The pages' Resume sends no tokens, so they offer none (B35); a resume with tokens continues it.
        self.assertEqual((paused["actions"], paused["resume_available"]), (["cancel"], True))
        self.await_job_exit(owner, job)
        # A resume without tokens is refused with what the job lacks. (Whether a candidate could be delivered instead
        # it reads in this process, where the check environment is not the worker's and the comparison is no evidence
        # of the candidate: ledger.environment. So only the words both processes say are pinned here.)
        with self.assertRaisesRegex(execution.TokenBudgetExceeded, "nothing accepted can be delivered.* add tokens "):
            owner.resume(job["job_id"])
        self.assertEqual(owner.status(job["job_id"])["status"], "paused")  # it keeps waiting
        result = self.finish(owner, owner.resume(job["job_id"], extra_tokens=1_000_000))
        self.assertNotIn("waits_for", result)
        self.assertEqual(self.private(job, "config.json").read_text().count('"max_total_tokens_owner"'), 1)
        self.assertEqual([entry["reason"] for entry in self.journal(job, "session")], ["start", "resume"])
        # With tokens the agent is asked again, and the repair it chooses is delivered.
        resumed = [(entry["tool"], entry["caller"]) for entry in self.journal(job) if entry["session"] == 2]
        self.assertEqual(resumed, [(name, controller.CALLER) for name in REPAIRED[len(FIRST):]])
        self.assertEqual(result["result"]["candidate"], "candidate-2")

    def test_a_hold_during_an_author_call_stops_after_it_and_the_resumed_worker_asks_again(self):
        # The author call a round chose, after which there is an agent to ask again: the repair of the first
        # implementation (the first author call is the mainline's, before any round).
        self.failing_first(delay=1.5)
        owner, job, _ = self.launch(max_attempts=3)
        directory = self.private(job, "")
        self.await_file(directory / "authoring/.nanolize-rewrite/prompt-2", timeout=60)  # the repair's author runs
        owner.hold(job["job_id"])
        held = self.finish(owner, job, "paused")
        self.assertTrue(held["resume_available"], held)
        self.await_job_exit(owner, job)
        self.finish(owner, owner.resume(job["job_id"]))
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], REPAIRED)
        first = [entry for entry in ops if entry["session"] == 1]
        # The step the hold arrived in finished: the repair round 1 chose.
        self.assertEqual((first[-1]["tool"], first[-1]["caller"]), ("run_agent", controller.CALLER))
        resumed = next(entry for entry in ops if entry["session"] == 2)
        self.assertEqual((resumed["tool"], resumed["caller"]), ("save_candidate", controller.CALLER))

    def test_a_wait_for_an_authorization_releases_the_worker_and_the_paused_job_can_be_cancelled(self):
        # T's wait_exits_actual_local_worker_instead_of_holding_compute and paused_run_can_be_cancelled. The agent
        # asks in its first round, which comes once the mainline's first comparison has returned. (Its script
        # began with a freeze batch, the job's first steps before the rule of the first comparison; under the
        # rule that batch was a round of refused calls, and the test passed all the same.)
        revision = {"reason": "Observe the export", "checks": [{"name": "export-contract", "capabilities": ["core"],
                                                                "compare": "exit", "argv": [sys.executable, "-c", "pass"]}]}
        owner, job, _ = self.launch([[["request_revision", {"revision": revision, "wait": True}]]],
                                    policy={"owner_attends": True})
        paused = self.finish(owner, job, "paused")
        self.assertFalse(paused["resume_available"], paused)
        self.await_job_exit(owner, job)
        # The mainline's steps to the first comparison, then the one call of the agent's one round: every line.
        ops = self.journal(job)
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in ops],
                         [*[(name, ADVICE) for name in FIRST], ("request_revision", controller.CALLER)])
        self.assertEqual(ops[-1]["ref"], {"round": 1, "index": 0})
        self.assertEqual([entry["outcome"] for entry in self.journal(job, "decision")], ["applied"])
        cancelled = self.cancel(owner, job)
        self.assertEqual(cancelled["status"], "cancelled", cancelled)


if __name__ == "__main__":
    unittest.main()
