# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job assesses no task effort, and no entry can ask it to.

The measurement of what a task costs an agent on the original and on the rewritten code is a tool
of its own (nanolize task-effort-measure), run by a person on two repositories. A job freezes the
contract, rewrites, verifies and delivers:

- no job tool prepares a task benchmark, measures a candidate on one or runs a task trial, and the
  tools' stage tags are freeze, rewrite, verify and deliver;
- every entry refuses a setting for it the way it refuses any setting it does not know: the
  command line its flags, the MCP server its parameter, a selection its field, the controller's
  policy its key, the Python functions their keyword;
- the repair policy schedules no optimization, whatever a report carries;
- the step after the seal is the first author call, and in the main job of a pair the import of
  its draft: nothing is prepared in between;
- a fixed job verifies a candidate by its delivery checks, the comparison and the installation
  check, in that order, then the performance comparison where the owner asked for it, and a job
  whose checks and installation passed is delivered as succeeded, with nothing about task effort
  in its records.
"""
import asyncio
import contextlib
import inspect
import io
import json
import sys
import unittest
from unittest.mock import patch

import test_advice as evidence
import test_auto_repair as repair
import test_execution as fixture
import test_execution_installation as installation
import test_pair_jobs as pairs
from nanolize import execution, execution_server, job_tools, mcp_server, modes, runner_trial
from nanolize import rewrite_stages as stages
from nanolize.cli import main
from nanolize.job_tools import decide, read_state
from nanolize.strategies import advice, controller

TASK_TOOLS = ("prepare_tasks", "compare_task_effort", "design_tasks", "save_task_suite", "run_task_trial",
              "grade_task_trial", "compare_task_trials")
SUCCEEDED = ("Selected checks and installation passed. Code size is reported separately; functional repairs may "
             "exceed the initial size target.")


class ToolTests(unittest.TestCase):
    def test_no_job_tool_prepares_measures_or_tries_a_task(self):
        registered = [spec.name for spec in job_tools.tools()]
        self.assertEqual(len(registered), 40)
        for name in TASK_TOOLS:
            self.assertNotIn(name, registered)
            self.assertIsNone(job_tools.lookup(name))
        self.assertEqual({spec.stage for spec in job_tools.tools()}, {"freeze", "rewrite", "verify", "deliver"})
        self.assertFalse((set(advice.OBSERVE.values()) | set(advice.NORMAL) | set(controller.REFERABLE)
                          | set(controller.HIDDEN_TOOLS) | set(execution.WRAP_UP_TOOLS)) & set(TASK_TOOLS))

    def test_a_controller_sees_28_tools_and_delegates_up_to_one_of_four_stages(self):
        seen = [spec.name for spec in controller.visible_tools()]
        self.assertEqual(len(seen), 28)
        judged = [spec.name for spec in controller.visible_tools({"performance": {}})]  # a job with performance acceptance
        self.assertEqual(sorted(set(judged) - set(seen)), ["compare_performance"])
        self.assertFalse(set(judged) & set(TASK_TOOLS))
        self.assertEqual(controller.STAGES, ("freeze", "rewrite", "verify", "deliver"))
        self.assertEqual(controller.answer_schema()["properties"]["follow"]["properties"]["until"]["enum"],
                         list(controller.STAGES))
        for stage in ("tasks", "effort"):
            self.assertEqual(controller._follow({"until": stage, "max_steps": 3}),
                             (None, "follow.until is one of freeze, rewrite, verify, deliver"))
        for stage in controller.STAGES:
            self.assertIsNone(controller._follow({"until": stage, "max_steps": 3})[1])


class RefusalTests(unittest.TestCase):
    def test_no_python_entry_takes_task_effort_settings(self):
        entries = (execution.ExecutionController, execution_server.start_execution_review, runner_trial.settings,
                   runner_trial.try_runners, mcp_server.start_execution_review, mcp_server.try_runners)
        for entry in entries:
            self.assertNotIn("task_effort", inspect.signature(entry).parameters, entry.__qualname__)
        for call in (lambda: execution.ExecutionController("repository", {}, "state", task_effort={"enabled": False}),
                     lambda: execution_server.start_execution_review("repository", "manifest.json", "state",
                                                                     task_effort={"enabled": False}),
                     lambda: runner_trial.try_runners(task_effort={"enabled": False}, allow_execution=True)):
            with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'task_effort'"):
                call()

    def test_a_selection_that_names_the_assessment_is_refused_as_any_unknown_field(self):
        selection = {"schema_version": 3, "manifest_sha256": "0" * 64, "retain_percent": 50, "locked": [], "excluded": []}
        self.assertEqual(modes.validate_selection(selection), "rewrite")
        for value in (False, True):
            with self.assertRaises(ValueError) as refused:
                modes.validate_selection({**selection, "task_effort_enabled": value})
            self.assertEqual(str(refused.exception),
                             "Invalid selection fields for schema_version: unknown task_effort_enabled")

    def test_a_refused_selection_names_the_fields_that_are_unknown_and_those_that_miss(self):
        selection = {"schema_version": 3, "manifest_sha256": "0" * 64, "retain_percent": 50, "locked": [], "excluded": []}
        short = {key: value for key, value in selection.items() if key not in ("locked", "excluded")}
        for value, words in (({**selection, "scope": "all", "mode": "prune"}, "unknown mode, scope"),
                             (short, "missing excluded, locked"),
                             ({**short, "kept": []}, "unknown kept; missing excluded, locked")):
            with self.assertRaises(ValueError) as refused:
                modes.validate_selection(value)
            self.assertEqual(str(refused.exception), "Invalid selection fields for schema_version: " + words)
        # Bounded, whatever a file holds: ten names of a kind, eighty characters of each.
        with self.assertRaises(ValueError) as refused:
            modes.validate_selection({**selection, **{"field-%02d-" % number + "x" * 200: 1 for number in range(30)}})
        named = str(refused.exception).split("unknown ", 1)[1].split(", ")
        self.assertEqual((len(named), {len(name) for name in named}, named[0][:9]), (10, {80}, "field-00-"))

    def test_a_controller_policy_that_names_task_trials_is_refused_as_any_unknown_setting(self):
        self.assertNotIn("task_trials", controller.normalize_policy({}))
        for value in (False, True):
            with self.assertRaisesRegex(ValueError, "Unknown controller_policy settings: task_trials"):
                controller.normalize_policy({"task_trials": value})

    def test_the_command_line_does_not_know_the_flags(self):
        review = ["review", "target", "--capabilities", "caps.json", "--state-root", "private", "--allow-execution"]
        for extra in (["--no-task-effort"], ["--task-effort", "effort.json"], ["--task-check-python", sys.executable]):
            with self.subTest(extra=extra), patch("nanolize.execution_server.start_execution_review") as started:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as stopped:
                    main([*review, *extra])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn("unrecognized arguments: " + extra[0], stderr.getvalue())
                self.assertFalse(started.called)
        with patch("nanolize.runner_trial.try_runners") as tried:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as stopped:
                main(["runner-trial", "--allow-execution", "--no-task-effort"])
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("unrecognized arguments: --no-task-effort", stderr.getvalue())
            self.assertFalse(tried.called)

    def test_the_mcp_server_refuses_a_parameter_its_tool_does_not_have(self):
        async def schemas():
            return {tool.name: tool.input_schema["properties"] for tool in await mcp_server.server.list_tools()}
        known = asyncio.run(schemas())
        for name, arguments in (
                ("start_execution_review", {"path": "repository", "manifest_path": "manifest.json", "state_root": "state",
                                            "allow_execution": True}),
                ("try_runners", {"allow_execution": True})):
            self.assertNotIn("task_effort", known[name])
            # Nothing of the tool runs: the call is refused for its arguments.
            with patch.object(mcp_server, "_invoke", side_effect=AssertionError("the tool ran")), \
                    self.assertRaises(mcp_server.ToolError) as refused:
                asyncio.run(mcp_server.server.call_tool(name, {**arguments, "task_effort": {"enabled": False}}))
            # In a job tool's words: the unknown parameter, the ones the tool has, and what an old skill means.
            self.assertEqual(str(refused.exception), name + ": unknown parameter task_effort (parameters: "
                             + ", ".join(sorted(known[name])) + "). " + mcp_server.STALE_SKILL)
        self.assertEqual(mcp_server.STALE_SKILL, "If a skill of the nanolize plugin told you to pass it, the plugin's "
                         "skills are older than this runtime: install the plugin again.")
        # So is any other parameter a tool does not have, by name; one it has reaches the tool.
        with self.assertRaisesRegex(mcp_server.ToolError, r"operation_identity: unknown parameter digest, verbose "
                                    r"\(parameters: expected_digest, include_catalog\)\. "):
            asyncio.run(mcp_server.server.call_tool("operation_identity", {"verbose": True, "digest": "0" * 64}))
        answered = asyncio.run(mcp_server.server.call_tool("operation_identity", {"include_catalog": False}))
        self.assertFalse(answered.is_error)
        # A long or many-named call is answered in bounded words, and one without arguments is the library's.
        with self.assertRaises(mcp_server.ToolError) as refused:
            asyncio.run(mcp_server.server.call_tool("operation_identity", {"n%02d" % n + "x" * 200: 1 for n in range(30)}))
        named = str(refused.exception).split("unknown parameter ", 1)[1].split(" (parameters: ")[0].split(", ")
        self.assertEqual((len(named), {len(name) for name in named}), (mcp_server.LISTED, {mcp_server.NAMED}))
        self.assertFalse(asyncio.run(mcp_server.server.call_tool("operation_identity", {})).is_error)
        with self.assertRaises(mcp_server.ToolError) as crashed:
            asyncio.run(mcp_server.server.call_tool("operation_identity", None))
        self.assertNotIn("unknown parameter", str(crashed.exception))


class PolicyTests(unittest.TestCase):
    def decide(self, report, **progress):
        config = {"max_attempts": None, "max_optimization_attempts": 3}
        return execution._repair_decision(config, evidence.PLAN, report, True, {"status": "not_configured"}, 1,
                                          progress={**stages.initial_state(), **progress}, time_left=True,
                                          tokens_left=True)

    def test_the_policy_schedules_no_optimization_for_an_accepted_candidate(self):
        passed = evidence.report()  # a full comparison in which every retained check passed
        # Whatever a report carries beside the comparison: nothing in it asks for an optimization.
        for report in (passed, {**passed, "task_effort": {"status": "regressed",
                                                          "retry": {"requested": True, "allowed": True}}}):
            decision = self.decide(report)
            self.assertEqual((decision["next_action"], decision["retry"], decision["reason"], decision["stop_reason"]),
                             (None, False, "no_executed_failures", None))
            self.assertTrue(decision["behavior_accepted"])
        # Nor after an optimization a controller's agent asked for and whose candidate is accepted.
        self.assertIsNone(self.decide(passed, phase="task_optimization", optimization_attempts=1)["next_action"])
        # A candidate that fails is repaired as ever.
        self.assertEqual(self.decide(evidence.report("a"))["next_action"], "behavior_repair")

    def test_a_fixed_job_verifies_by_checks_comparison_and_installation_then_performance(self):
        steps = ("run_checks", "compare_behavior", "check_installation")
        self.assertEqual(decide.VERIFY, steps)
        self.assertEqual(decide.verify_steps({}), steps)
        self.assertEqual(decide.verify_steps({"performance": {}}), (*steps, "compare_performance"))


class FixedJobTests(unittest.TestCase):
    """One fixed job to its end on the execution fixture's repository, with the owner's installation checks."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    write_runner = fixture.ExecutionTests.write_runner
    body_runner = repair.StalledRepairTests.body_runner
    installation_checks = installation.ExecutionInstallationTests.installation_checks

    def test_a_job_whose_checks_and_installation_pass_succeeds_and_records_nothing_of_task_effort(self):
        self.body_runner([fixture.GOOD])
        job, config = self.direct_job(self.controller(installation_checks=self.installation_checks(),
                                                      installation_python=sys.executable))
        execution._pipeline(config)
        job_dir = self.private(job, "")
        public = json.loads((job_dir / "public.json").read_text())
        self.assertEqual(public["status"], "succeeded", public.get("error"))
        self.assertEqual(public["result"]["summary"], SUCCEEDED)
        self.assertEqual(public["result"]["publication_status"], "not_requested")
        # The seal is followed by the author, and the candidate by its verification steps, each once.
        steps = [entry["tool"] for entry in job_tools.read_journal(job_dir) if entry["kind"] == "op"]
        self.assertEqual(steps[steps.index("seal_contract") + 1], "run_agent")
        self.assertEqual(steps[steps.index("save_candidate") + 1:],
                         ["run_checks", "compare_behavior", "check_installation", "evaluate_acceptance", "deliver"])
        # Nothing of the job holds a record of task effort.
        saved = json.loads((job_dir / "config.json").read_text())
        for record in (saved, saved["selection"], public, public["result"],
                       json.loads((job_dir / "verification.json").read_text()),
                       json.loads((job_dir / stages.STATE).read_text()),
                       json.loads((job_dir / "attempts/1/author-feedback.json").read_text())):
            self.assertFalse([key for key in record if "task_effort" in key], sorted(record))
        self.assertFalse([event["phase"] for event in public["events"] if event["phase"].startswith("task_effort")])
        self.assertFalse(sorted(path.relative_to(job_dir).as_posix() for path in job_dir.rglob("*")
                                if path.name.startswith(("task-effort", "task-designs", "task-trials"))))


class SealTests(pairs.PairJobs, unittest.TestCase):
    """What a controller job's mainline does next once its contract is sealed."""

    def after_the_seal(self, config):
        self.frozen(config)
        state = read_state(config)
        self.assertEqual(state.last()["tool"], "seal_contract")
        self.assertFalse([key for key in state.progress if "task_effort" in key], sorted(state.progress))
        return advice.mainline(state)

    def test_the_first_author_call_follows_the_seal(self):
        self.submit(pair="off")
        step, action = self.after_the_seal(self.main)
        self.assertEqual((step.tool, step.params.get("role"), action), ("run_agent", "implement", "initial"))

    def test_the_main_job_of_a_pair_imports_its_draft_right_after_its_seal(self):
        self.submit()
        self.assertEqual(self.written()["outcome"], "ready")  # the draft job wrote, saved and handed over
        step, action = self.after_the_seal(self.main)
        self.assertEqual((step.tool, action), ("import_draft", None))
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")


if __name__ == "__main__":
    unittest.main()
