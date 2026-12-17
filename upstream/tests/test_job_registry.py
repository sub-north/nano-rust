# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The job tool registry: one tool per name, which every job has whatever its strategy. The fixed
strategy calls the controller's tools in plugin's order (plan.md 4.13, phase 5)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
from nanolize import job_debug, job_tools, strategies
from nanolize.job_tools import Refused, invoke, read_journal, tool
from nanolize.strategies import controller as advice
from nanolize.strategies import fixed

REASON = {"reason": {"type": "string", "maxLength": 100}}


class RegistryTests(unittest.TestCase):
    """Test-only names, registered for the length of one test: ``probe`` takes a reason and is neutral."""

    def setUp(self):
        job_tools._load()
        restore = patch.dict(job_tools.TOOLS)
        restore.start()
        self.addCleanup(restore.stop)
        self.before = list(job_tools.TOOLS)

        @tool("probe", "verify", "A probe.", params=REASON, required=("reason",), effects="read_state", neutral=True)
        def probe(ctx, reason):
            if reason == "no":
                raise Refused("The probe refuses this reason")
            return {"outcome": ctx.config.get("strategy", {}).get("name", "fixed"), "reason": reason}
        self.probe = probe

    def job(self, strategy=None):
        """A bare job directory; a job saved without a strategy is a fixed job."""
        directory = tempfile.TemporaryDirectory(prefix="nanolize-registry-")
        self.addCleanup(directory.cleanup)
        return {"job_id": "a" * 32, "job_dir": directory.name, "root": directory.name,
                **({"strategy": {"name": strategy}} if strategy else {})}

    def test_a_name_is_one_tool_registered_once(self):
        self.assertIs(job_tools.lookup("probe").fn, self.probe)
        self.assertIsNone(job_tools.lookup("nope"))
        self.assertEqual([spec.name for spec in job_tools.tools()], [*self.before, "probe"])  # in registration order
        with self.assertRaisesRegex(ValueError, "already registered"):
            tool("probe", "verify", "Again.")(lambda ctx: {})
        self.assertIs(job_tools.lookup("probe").fn, self.probe)  # nothing half done
        # The final tools: the 39 every job has, among them the two steps of a pair (import_draft, finish_draft:
        # nanolize.pair) and the step that settles what the freeze cannot verify (settle_untested:
        # nanolize.untested), which its mainline takes, and one that only a job whose owner turned performance
        # acceptance on has (compare_performance). Each is of one of the four stages of the mainline.
        self.assertEqual(len(self.before), 40)
        self.assertEqual([spec.name for spec in job_tools.tools() if spec.available is not None], ["compare_performance"])
        self.assertEqual({spec.stage for spec in job_tools.tools()}, set(advice.STAGES))
        self.assertEqual(advice.STAGES, ("freeze", "rewrite", "verify", "deliver"))
        for gone in ("run_author", "decide_next", "adopt_workspace"):
            self.assertIsNone(job_tools.lookup(gone))
        # No job has a tool that prepares a task benchmark, measures a candidate on one or runs a task trial.
        for name in ("prepare_tasks", "compare_task_effort", "design_tasks", "save_task_suite", "run_task_trial",
                     "grade_task_trial", "compare_task_trials"):
            self.assertIsNone(job_tools.lookup(name))

    def test_every_job_runs_the_same_tool(self):
        from nanolize.job_tools import ledger
        pipeline, agent = self.job(), self.job("controller")
        setting = strategies.normalize("controller", {"runner_argv": [sys.executable, "-c", "pass"]})
        self.assertEqual((setting["name"], "tools" in setting, ledger.enabled({"strategy": setting})),
                         ("controller", False, True))
        self.assertEqual([job_tools.strategy_of({"strategy": value}) for value in (setting, {"name": "fixed"}, {})],
                         ["controller", "fixed", "fixed"])
        self.assertEqual((job_tools.read_state(pipeline).strategy, job_tools.read_state(agent).strategy),
                         ("fixed", "controller"))
        self.assertEqual(invoke(pipeline, "probe", {"reason": "look"}), {"outcome": "fixed", "reason": "look"})
        self.assertEqual(invoke(agent, "probe", {"reason": "look"}), {"outcome": "controller", "reason": "look"})
        self.assertEqual(invoke(agent, "probe", {"reason": "no"})["outcome"], "blocked")
        for config in (pipeline, agent):
            with self.assertRaises(ValueError):
                invoke(config, "probe")  # checked against the tool's parameters
            with self.assertRaisesRegex(ValueError, "Unknown job tool: nope"):
                invoke(config, "nope")
        self.assertEqual([(entry["tool"], entry["status"]) for entry in read_journal(pipeline["job_dir"])],
                         [("probe", "ok")])  # a fixed job journals no start lines, an unknown name no line

    def test_a_neutral_tool_is_no_step_of_any_job(self):
        ran = [tools.op("save_candidate"), tools.op("probe", "ok")]
        for config in ({"job_dir": "/nonexistent", "job_id": "a" * 32},
                       {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller"}}):
            self.assertEqual(tools.state("edited", 1, ran, config=config).last()["tool"], "save_candidate")
        only_looked = {"round": 1, "outcome": "applied"}
        agent = tools.state("edited", 1, config={"job_dir": "/nonexistent", "job_id": "a" * 32,
                                                  "strategy": {"name": "controller"}})
        probes = tuple({**tools.op("probe", "ok"), "ref": {"round": number, "index": 0}} for number in (1, 2))
        decisions = tuple({"kind": "decision", "session": 1, "outcome": "applied",
                           "result": {"round": number, "outcome": "applied"}} for number in (1, 2))
        looked = job_tools.JobState(agent.config, agent.checkpoint, agent.progress, (), probes[:1], 1, decisions[:1])
        # A round of neutral calls moved nothing: it may look once (plan S2), and a second such round is unusable.
        self.assertFalse(advice._unusable(looked, only_looked))
        twice = job_tools.JobState(agent.config, agent.checkpoint, agent.progress, (), probes, 1, decisions)
        self.assertTrue(advice._unusable(twice, {"round": 2, "outcome": "applied"}))

    def test_the_catalog_lists_every_tool_and_each_job_sees_what_it_can_run_now(self):
        listed = job_tools.catalog(tools.state("edited", 1))
        self.assertEqual([item["name"] for item in listed], [*self.before, "probe"])
        self.assertEqual(listed[-1], {"name": "probe", "stage": "verify", "summary": "A probe.",
                                      "params": {"type": "object", "properties": REASON, "additionalProperties": False,
                                                 "required": ["reason"]},
                                      "effects": ["read_state"], "neutral": True, "blocked": None})
        everything = job_tools.catalog()
        self.assertEqual([item["name"] for item in everything], [item["name"] for item in listed])
        self.assertFalse(any("blocked" in item or "strategy" in item for item in everything))
        # job-state and job-tools show a job every tool.
        with tempfile.TemporaryDirectory() as directory:
            config = {"job_id": "b" * 32, "job_dir": str(Path(directory).resolve()), "strategy": {"name": "controller"}}
            (Path(directory) / "config.json").write_text(json.dumps(config))
            with patch.object(advice, "peek", return_value=fixed.next_step(tools.state())):
                names = [item["name"] for item in job_debug.describe(directory)["tools"]]
        self.assertEqual(names, [item["name"] for item in listed])

    def test_the_controller_is_offered_and_may_choose_every_tool(self):
        offered = advice.answer_schema()["properties"]["calls"]["items"]["properties"]["tool"]["enum"]
        # Every tool every job has but those a controller does not see (plan S8): a tool registered later is
        # offered; the one of a switch is offered to the jobs that have the switch on.
        self.assertEqual(offered, sorted(spec.name for spec in job_tools.tools()
                                         if spec.available is None and spec.name not in advice.HIDDEN_TOOLS))
        self.assertIn("probe", offered)
        judged = advice.answer_schema(config={"performance": {}})["properties"]["calls"]["items"]["properties"]["tool"]["enum"]
        self.assertEqual(judged, sorted(spec.name for spec in job_tools.tools() if spec.name not in advice.HIDDEN_TOOLS))
        self.assertEqual(sorted(set(judged) - set(offered)), ["compare_performance"])
        self.assertEqual((len(offered), len(judged)), (28 + 1, 29 + 1))  # with the test's probe
        calls, dropped, errors = advice.parse([{"tool": "probe", "arguments_json": '{"reason": "look"}'},
                                               {"tool": "only_fixed", "arguments_json": "{}"},
                                               {"tool": "probe", "arguments_json": '{"reason": "again"}'}])
        self.assertEqual(calls, [{"tool": "probe", "params": {"reason": "look"}}])
        self.assertEqual([(item["tool"], item["status"]) for item in dropped],
                         [("only_fixed", "invalid"), ("probe", "skipped")])
        self.assertEqual(errors, ["call 2 (only_fixed): unknown tool"])
        self.assertEqual(advice.parse([{"tool": "probe", "arguments_json": "{}"}])[2],
                         ["call 1 (probe): missing parameter reason"])


class DrivenRegistryTests(unittest.TestCase):
    """A real controller job with a tool registered for the test."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    drive = tools.JobToolTests.drive
    follow = staticmethod(tools.JobToolTests.follow)

    def test_a_round_shows_the_tools_and_its_calls_run_them(self):
        job_tools._load()
        restore = patch.dict(job_tools.TOOLS)
        restore.start()
        self.addCleanup(restore.stop)
        tool("probe", "verify", "A probe.", params={"depth": {"type": "integer"}}, effects="read_state",
             neutral=True)(lambda ctx, depth=0: {"outcome": "controller", "python": sys.version_info[0]})

        def answer(context):
            return [("probe", {}), *self.follow(context)] if context["round"] == 1 else self.follow(context)
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        names = [item["name"] for item in contexts[0]["tools"]]
        self.assertEqual(names.count("probe"), 1)
        self.assertEqual(next(item for item in contexts[0]["tools"] if item["name"] == "probe")["params"],
                         {"depth": {"type": "integer"}})  # the context sends no summary
        probed = contexts[1]["last_results"][0]
        self.assertEqual((probed["tool"], probed["result"]), ("probe", {"outcome": "controller", "python": 3}))


if __name__ == "__main__":
    unittest.main()
