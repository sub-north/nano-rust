# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller agent receives: check aliases only, a compact tool list, honest token counts.

A round's prompt (the guide and the context) and its read-only workspace are everything the
controller agent reads, and its instructions reach the author: no real check name or test path
may appear in them. The tool list carries each tool's name, parameters and what blocks it now; the
guide describes every tool. A round's decision line records the cached input apart from its
tokens, and the delivered summary and the run page show both.
"""
import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_loop as loop
from test_next_loop import REASON, rounds

from nanolize import job_tools, run_dashboard
from nanolize.job_tools import ledger, read_state
from nanolize.job_tools.freeze import NEXT_ORDER as FREEZE
from nanolize import prompts
from nanolize.strategies import Step, controller

# The owner's names and the behavior check's test path: none may reach the controller agent.
ORACLE, GATE, PROBE, RECIPE, TEST = ("secret-oracle-name", "secret-delivery-gate", "secret-install-probe",
                                     "secret-prepare-recipe", "test_core.py")
SECRETS = (ORACLE, GATE, PROBE, RECIPE, TEST)


class PrivacyTests(loop.Loop, unittest.TestCase):
    """A controller job whose original fails its behavior check (an unusable baseline), whose owner
    recipe and delivery check fail, driven through the freeze, an author round, every evidence tool a
    controller sees, a delivery its require blocks, refused calls, its queries (the knowledge, the
    candidates' files; its history is history.jsonl, plan S8) and a diagnostic contract to delivery."""

    def setUp(self):
        loop.Loop.setUp(self)
        check = self.manifest["checks"][0]
        check["name"] = ORACLE
        check["argv"][-1] += "; raise SystemExit(1)"  # runs tests/test_core.py and fails on the original

    def scan(self, prompt, workspace):
        """Fail on any secret in a round's prompt or workspace files; self.files keeps their names."""
        texts = {"prompt": prompt, **{str(path.relative_to(workspace)): path.read_text()
                                      for path in Path(workspace).rglob("*") if path.is_file()}}
        leaks = ["round %d, %s: ...%s..." % (len(self.files) + 1, name, text[max(0, at - 200):at + 100])
                 for name, text in texts.items() for secret in SECRETS for at in [text.find(secret)] if at >= 0]
        self.assertEqual(leaks, [])
        self.files.append(sorted(texts))

    def agent(self, answer):
        run = loop.Loop.agent(self, answer)

        def scanned(role, workspace, prompt, schema, run_dir, **options):
            self.scan(prompt, workspace)
            return run(role, workspace, prompt, schema, run_dir, **options)
        return scanned

    def test_no_real_check_name_or_test_path_reaches_the_controller(self):
        self.files = []
        python = sys.executable
        failing = [python, "-c", "raise SystemExit(3)"]
        evidence = [("compare_behavior", {}), ("run_checks", {}), ("check_installation", {}),
                    ("run_checks", {"check_names": ["check-1", "candidate-check-1"]})]
        with patch.object(ledger, "STORED", 2000):  # a large query result is a results/ file of the next round
            result = self.drive(rounds(
                [("create_workspace", {}), ("prepare_environment", {"target": "original"}),
                 ("prepare_environment", {"target": "candidate"}), *[(name, {}) for name in FREEZE[1:]]],
                [("run_agent", {"role": "implement"}), ("save_candidate", {"reason": "An implementation"}), *evidence,
                 ("deliver", {**REASON, "require": "succeeded"})],  # blocked with its gaps: nothing changes
                [("compare_behavior", {"check_names": ["check-9"]})],
                [("prepare_environment", {"check_names": ["prepare-7"]})],
                [("save_contract", {"reason": "Diagnose", "check_names": ["check-1"]}), ("capture_baseline", {}),
                 ("compare_behavior", {}), ("get_knowledge", {}),
                 ("list_candidate_files", {"candidate_id": "candidate-1"}),
                 ("compare_candidates", {"a": "candidate-1", "b": "candidate-1"})],
                [("save_contract", {"reason": "The whole contract"}), ("capture_baseline", {}), *evidence,
                 ("select_candidate", {"candidate_id": "candidate-1", **REASON}), ("deliver", REASON)],
                then=lambda context: self.fail("asked after delivery")),
                policy={"max_failures": 10}, prepare_checks=[{"name": RECIPE, "argv": failing}],
                candidate_checks=[{"name": GATE, "argv": failing}], installation_python=python,
                installation_checks=[{"name": PROBE, "argv": ["{python}", "-c", "pass"]}])
        self.assertEqual(result["status"], "delivered_with_failures", result)
        sealed = next(entry for entry in self.ops() if entry["tool"] == "seal_contract")["result"]
        self.assertEqual(sealed["baseline"], "unusable")
        self.assertEqual(sealed["problems"], ["Behavior baseline did not pass its retained checks: check-1"])
        # Each round read its results, history and issues; every call above ran or was refused.
        self.assertEqual(len(self.contexts), 6)
        self.assertTrue(all({"history.jsonl", "issues.jsonl", "context.json"} <= set(files) for files in self.files))
        self.assertIn("results/", "".join(self.files[-1]))  # the knowledge the fifth round asked for
        statuses = {(entry["tool"], entry["status"]) for entry in self.ops()}
        self.assertTrue({("compare_behavior", "blocked"), ("prepare_environment", "blocked")} <= statuses)
        self.assertFalse({status for _, status in statuses} - {"ok", "blocked"})
        # A round after delivery (a reopened job's) would read the delivery's result too.
        later = self.base / "a-later-round"
        later.mkdir()
        context = controller._workspace(read_state(self.config), later, Step("deliver"), 7, 100.0)
        self.scan(prompts.text("controller.guide") + "\n" + controller._line(context), later)
        self.assertIn("deliver", [item["tool"] for item in context["last_results"]])
        # The owner's records keep the real names: only what the agent reads is aliased.
        self.assertIn(ORACLE, (self.job_dir / "baseline-result.json").read_text())


class ToolListTests(loop.Loop, unittest.TestCase):
    def test_each_round_lists_every_tool_by_name_parameters_and_what_blocks_it_and_no_summary(self):
        self.assertEqual(self.drive(loop.follow)["status"], "completed_with_gaps")
        # Every tool this job has but those a controller does not see (plan S8): one that belongs to a switch
        # its owner did not turn on is not among them.
        specs = controller.visible_tools()
        self.assertEqual([spec.name for spec in job_tools.tools() if not job_tools.offered(spec, None)],
                         ["compare_performance"])
        self.assertNotIn("compare_performance", [spec.name for spec in specs])
        # What the controller cannot use is left out of its table, and the questions of a job nobody attends
        # (the fixture's owner does not attend it) say that they are only recorded (plan S2).
        left_out = {"run_agent": {"charge"}, "evaluate_acceptance": {"adopt"}, "deliver": {"adopt"}}
        for context in self.contexts:
            sent = json.dumps(context, ensure_ascii=False)
            self.assertEqual([item["name"] for item in context["tools"]], [spec.name for spec in specs])
            for item, spec in zip(context["tools"], specs):
                params = {name: value for name, value in spec.params["properties"].items()
                          if name not in left_out.get(spec.name, ())}
                if spec.name == "run_agent":  # every role, the reviewer's too: its report comes back in the result
                    self.assertEqual(params["role"]["enum"], ["implement", "repair", "optimize", "reviewer"])
                # The fixture's owner configured no delivery check either: run_checks says it has nothing to run.
                note = (controller.UNATTENDED if spec.name in controller.ASKING
                        else controller.NO_DELIVERY_CHECKS if spec.name == "run_checks" else None)
                self.assertEqual(item, {"name": spec.name, "params": params,
                                        **({"required": spec.params["required"]} if "required" in spec.params else {}),
                                        **({"note": note} if note else {}), "blocked": item["blocked"]})
                self.assertNotIn(spec.summary, sent)  # the guide describes each tool once
        first, later = ({item["name"]: item["blocked"] for item in context["tools"]}
                        for context in (self.contexts[0], self.contexts[-1]))
        self.assertEqual((first["create_workspace"], first["seal_contract"]), (None, "Run create_workspace first"))
        self.assertEqual((later["create_workspace"], later["deliver"]), ("The job's contract is already frozen", None))

    def test_the_guide_names_every_parameter_of_every_tool(self):
        # Of every tool as the controller's table shows it: not the fixed strategy's charge and adopt (plan S2), and
        # of the tools it sees (plan S8).
        guide = prompts.text("controller.guide")
        unnamed = [(spec.name, name) for spec in controller.visible_tools()
                   for name in controller._definition(spec)["params"]
                   if not re.search(r"\b" + re.escape(name) + r"\b", guide)]
        # Every author call is lent the original's source, so the guide no longer names the parameter that asked
        # for more of it on a repair. The parameter leaves run_agent with the old ways of lending, and this
        # exception with it.
        self.assertNotIn("reference_capabilities", guide)
        self.assertEqual([item for item in unnamed if item != ("run_agent", "reference_capabilities")], [])


class UsageTests(loop.Loop, unittest.TestCase):
    """Each answered round used 1000 tokens, 600 of them input the model read from its cache."""

    def agent(self, answer):
        run = loop.Loop.agent(self, answer)

        def metered(*arguments, **options):
            receipt = run(*arguments, **options)
            return {**receipt, "usage": {"total_tokens": 1000, "cached_input_tokens": 600}}
        return metered

    def test_each_round_records_its_cached_input_apart_and_the_summary_and_run_page_show_both(self):
        result = self.drive(loop.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        rounds = [entry["result"] for entry in self.ops("decision")]
        self.assertEqual({(item["tokens"], item["cached_input_tokens"]) for item in rounds}, {(1000, 600)})
        count = len(rounds)
        summary = result["result"]["strategy"]
        self.assertEqual((summary["tokens"], summary["cached_input_tokens"]), (1000 * count, 600 * count))
        progress = run_dashboard._job_progress(self.job_dir, self.config)
        self.assertEqual((progress["strategy"]["tokens"], progress["strategy"]["cached_input_tokens"]),
                         (1000 * count, 600 * count))
        self.assertEqual({(item["tokens"], item["cached_input_tokens"]) for item in progress["ledger"]["rounds"]},
                         {(1000, 600)})

    def test_a_round_that_ran_no_agent_used_no_cached_input_either(self):
        self.assertEqual(controller._usage(controller.UNASKED), {"duration_seconds": None, "tokens": 0,
                                                                 "cached_input_tokens": 0})
        self.assertIsNone(controller._usage({"usage": {"total_tokens": None}})["cached_input_tokens"])  # unmetered


if __name__ == "__main__":
    unittest.main()
