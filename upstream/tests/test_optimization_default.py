# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default cap of a job's optimization calls: one number, two, however a review is started,
and what leaving it means for an optimization call.

The command line, the MCP tool, the review service and the controller each had a literal 3 of
their own, and no test stated the default. An owner who leaves the default has named no number:
in such a job an optimization call could only be for size and is refused (advice.size_only),
until the job has made a performance repair. A number other than the default allows the calls
it names.
"""
import contextlib
import copy
import inspect
import io
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import test_execution as fixture
from nanolize import cli, execution, execution_server, job_tools, operations, prompts, repair_policy
from nanolize.job_tools import Refused, authoring, freeze
from nanolize.strategies import advice
from nanolize.strategies import controller as controller_strategy

ROOT = Path(__file__).resolve().parents[1]


def review_tool():
    return next(tool for tool in operations.operation_catalog() if tool["name"] == "start_execution_review")


class OptimizationDefaultTests(unittest.TestCase):
    def test_every_way_to_start_a_review_has_the_same_default_of_two_optimizations(self):
        parsed = cli._parser().parse_args(["review", "repository", "--capabilities", "capabilities.json",
                                           "--state-root", "state"])
        defaults = {
            "command line": parsed.max_optimization_attempts,
            "MCP tool": review_tool()["input_schema"]["properties"]["max_optimization_attempts"]["default"],
            "review service": inspect.signature(execution_server.start_execution_review)
            .parameters["max_optimization_attempts"].default,
            "controller": inspect.signature(execution.ExecutionController.__init__)
            .parameters["max_optimization_attempts"].default}
        self.assertEqual(defaults, dict.fromkeys(defaults, 2))  # before: 3 in each, written four times
        self.assertEqual(repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, 2)
        self.assertIs(execution.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS)

    def test_the_help_the_tool_and_the_documents_state_that_default(self):
        default = str(repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS)
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown), self.assertRaises(SystemExit):
            cli._parser().parse_args(["review", "--help"])
        said = {
            "command line help": (" ".join(shown.getvalue().split()), r"optimization cap \(0-20, default (\d+)\)"),
            "MCP tool": (review_tool()["description"], r"max_optimization_attempts \(default (\d+), range 0-20\)"),
            "MCP instructions": (prompts.text("host.mcp_instructions"),
                                 r"historical required-target simplification \(default (\d+)\)"),
            "docs/manual.md": (None, r"\(default \*\*(\d+)\*\*, range 0–20; 0 disables optimization\)"),
            "docs/manual.zh-CN.md": (None, r"`--max-optimization-attempts N` 独立限制[^（]*（默认 (\d+)，范围 0–20"),
            "skills/simplify-code/SKILL.md": (None, r"max_optimization_attempts allowance \(default (\d+), range 0–20\)"),
            "docs/reliable-workflows.md": (None, r"`--max-optimization-attempts` allowance \(default (\d+), 0–20\)")}
        for name, (text, pattern) in said.items():
            with self.subTest(place=name):
                text = (ROOT / name).read_text(encoding="utf-8") if text is None else text
                self.assertEqual(re.findall(pattern, text), [default])


class DefaultMeaningTests(unittest.TestCase):
    """What the cap means for an author call of role optimize (advice.size_only), read where the rule
    is applied: the budget a controller's agent is shown and the charge of the call (authoring.spend).
    A controller job with its contract sealed; no author runs."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def sealed(self):
        """The configuration and the progress of a controller job whose owner named no number."""
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        _, config = self.direct_job(owner)
        for name in freeze.order(config):
            self.assertNotEqual(job_tools.invoke(config, name)["outcome"], "blocked", name)
        return config, job_tools.read_state(config).progress

    def left(self, config, progress):
        """The optimization attempts the context's budget shows the controller's agent."""
        return controller_strategy._spare(SimpleNamespace(config=config, progress=progress))["optimization_attempts_left"]

    def test_the_default_allows_no_optimization_call_before_a_performance_repair(self):
        config, progress = self.sealed()
        self.assertEqual(config["max_optimization_attempts"], repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS)
        self.assertNotIn("task_effort", config)  # the cap is the job's one bound on optimization calls
        self.assertEqual((progress["optimization_attempts"], progress.get("performance_repair_attempts", 0)), (0, 0))
        self.assertEqual(advice.size_only(config, progress), advice.SIZE_ONLY)
        self.assertIn("One runs after a performance repair, or when the job's owner names a number of optimization "
                      "attempts other than the default of 2 (max_optimization_attempts)", advice.SIZE_ONLY)
        self.assertEqual(self.left(config, progress), 0)
        charged = copy.deepcopy(progress)
        with self.assertRaises(Refused) as refused:
            authoring.spend(config, charged, ["optimize"])
        self.assertEqual((str(refused.exception), charged), (advice.SIZE_ONLY, progress))  # refused, and nothing spent

    def test_a_performance_repair_or_a_number_the_owner_named_allows_the_call(self):
        config, progress = self.sealed()
        default = repair_policy.DEFAULT_MAX_OPTIMIZATION_ATTEMPTS
        allowed = {"a performance repair was made": (config, {**progress, "performance_repair_attempts": 1}, default),
                   "the owner named one attempt": ({**config, "max_optimization_attempts": 1}, progress, 1),
                   "the owner named three attempts": ({**config, "max_optimization_attempts": 3}, progress, 3)}
        for case, (settings, spent, attempts) in allowed.items():
            with self.subTest(case=case):
                self.assertIsNone(advice.size_only(settings, spent))
                self.assertEqual(self.left(settings, spent), attempts)
                charged = copy.deepcopy(spent)
                authoring.spend(settings, charged, ["optimize"])
                self.assertEqual((charged["optimization_attempts"], self.left(settings, charged)), (1, attempts - 1))
        # A number of none is a number the owner named: the call is refused by that limit, as any call over it.
        none = {**config, "max_optimization_attempts": 0}
        self.assertIsNone(advice.size_only(none, progress))
        self.assertEqual(self.left(none, progress), 0)
        with self.assertRaisesRegex(Refused, "The owner's limit on optimization calls leaves none"):
            authoring.spend(none, copy.deepcopy(progress), ["optimize"])


if __name__ == "__main__":
    unittest.main()
