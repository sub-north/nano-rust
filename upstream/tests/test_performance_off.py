# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job whose owner leaves performance acceptance off does nothing of it and keeps no trace of it.

Off is the absence of ``performance`` in a job's configuration, and every part of the feature asks
performance.enabled before it does anything. Each part holds its side of that in a class of its
own here; a class is added with the part it guards.
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_tools as tools
import test_performance_job as judged
from nanolize import execution, performance, prompts, rewrite
from nanolize.job_tools import acceptance, history, invoke, ledger, read_journal, read_state
from nanolize.strategies import advice, controller

# What two jobs of one review differ in, whatever their owner asked for. ``scratch``: the verifier's
# directory for copies of the tree, named after the job and settled when it is submitted.
OF_ONE_JOB = {"job_id", "job_dir", "branch", "created_epoch", "scratch"}


class OffConfigurationTests(unittest.TestCase):
    """What a job submitted without the option, or with an off form of it, keeps."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def test_a_job_submitted_without_the_option_holds_no_name_of_it(self):
        # With the leaf test policy a review starts with by default, so the job keeps its policy and
        # what the freeze steps are expected to cost as well.
        job, config = self.direct_job(self.controller(check_validation={}))
        self.assertFalse(performance.enabled(config))
        self.assertIsNone(performance.settings(config))
        directory = self.private(job, "config.json").parent
        kept = sorted(directory.rglob("*"))
        self.assertIn(directory / "config.json", kept)
        for path in kept:
            with self.subTest(path=str(path.relative_to(directory))):
                self.assertNotIn("performance", path.name.lower())
                if path.is_file():  # no key, at any depth, and no sentence
                    self.assertNotIn(b"performance", path.read_bytes().lower())

    def test_a_job_submitted_with_an_off_form_saves_the_configuration_of_one_without_the_option(self):
        def saved(key, **options):
            _, config = self.direct_job(self.controller(check_validation={}, **options), key)
            return {name: value for name, value in config.items() if name not in OF_ONE_JOB}

        plain = saved("plain")
        for number, off in enumerate((None, False, "off", {"enabled": False}, {"enabled": False, "max_repairs": 0})):
            with self.subTest(off=off):
                self.assertEqual(saved("off-" + str(number), performance=off), plain)


def _named(value, found=()):
    """The keys of ``value``, at any depth, that name performance."""
    if isinstance(value, dict):
        return [*found, *[key for key in value if "performance" in str(key).lower()],
                *[name for item in value.values() for name in _named(item)]]
    return [name for item in value for name in _named(item)] if isinstance(value, list) else list(found)


class OffFixedJobTests(unittest.TestCase):
    """A fixed job without the option, run whole: the steps, the records and the result it always had."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    scripted_runner = fixture.ExecutionTests.scripted_runner

    def test_a_fixed_job_runs_the_steps_it_always_ran_and_names_performance_in_no_record_of_its_own(self):
        self.scripted_runner(["bad", "good"])  # a behavior repair, so that the author reads feedback
        owner = self.controller()
        job, config = self.direct_job(owner)
        with patch.object(performance, "compare") as compare, patch.object(performance, "contract") as contract:
            execution._pipeline(config)
        compare.assert_not_called()
        contract.assert_not_called()
        public = owner.status(job["job_id"])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(job))
        directory = Path(config["job_dir"])
        called = [entry["tool"] for entry in read_journal(directory) if entry["kind"] == "op"]
        self.assertNotIn("compare_performance", called)
        self.assertEqual(called[:len(tools.FIXED_ORDER) - 2], tools.FIXED_ORDER[:-2])  # then the repair's round
        self.assertFalse([path for path in directory.rglob("*") if "performance" in path.name.lower()
                          and "worktree" not in path.relative_to(directory).parts])
        # The job's own records, the decision and the public result: no key that names performance.
        for name in ("config.json", "rewrite-progress.json", "public.json", "attempts/1/repair.json",
                     "attempts/1/verification.json", "attempts/2/verification.json", "attempts/1/feedback.json"):
            with self.subTest(record=name):
                self.assertEqual(_named(json.loads((directory / name).read_text())), [])
        # Nor anything of count checks, which only the count files of an on job are: no scope of theirs in the
        # plan, no mark on a check, no row of theirs in a comparison and no list of them in a decision.
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual((sorted(plan["checks"]), [check["name"] for check in plan["manifest"]["checks"] if "count" in check]),
                         (["needs_adaptation", "retained", "retired"], []))
        for name in ("attempts/1/repair.json", "attempts/1/verification.json", "attempts/2/verification.json"):
            with self.subTest(record=name):
                self.assertNotIn("count_checks", json.loads((directory / name).read_text()))
        # What the repair's author read: the stage's two priorities, and nothing of a comparison.
        told = json.loads((directory / "attempts/1/author-feedback.json").read_text())
        self.assertEqual(told["repair_strategy"]["priority"], ["retained_behavior", "source_configuration_tokens"])
        self.assertNotIn("performance", told)
        self.assertNotIn("reverted_performance", told["repair_strategy"])
        prompt = (directory / "authoring/.nanolize-rewrite/prompt-2").read_text()
        self.assertNotIn(prompts.text("author.prompt.performance"), prompt)


class OffControllerJobTests(judged.Judged):
    """A controller job without the option, one tool call at a time: its agents are shown and told
    nothing of performance, and the tool, called by hand, does nothing."""
    settings = None

    def test_the_tool_called_by_hand_says_the_job_has_it_off_and_keeps_nothing(self):
        config = self.frozen()
        self.assertFalse(performance.enabled(config))
        self.candidate(config)
        before = sorted(path.name for path in (self.job_dir / "artifacts").iterdir())
        with patch.object(performance, "compare") as compare:
            self.assertEqual(invoke(config, "compare_performance"), {"outcome": "disabled"})
        compare.assert_not_called()
        self.assertEqual(sorted(path.name for path in (self.job_dir / "artifacts").iterdir()), before)
        self.assertFalse((self.job_dir / "attempts" / "1" / "performance.json").exists())
        line = [op for op in read_journal(self.job_dir) if op.get("tool") == "compare_performance"][-1]
        self.assertNotIn("artifacts", line)
        self.assertEqual(ledger.latest(read_state(config), "performance"), (None, None))

    def test_the_controller_and_the_authors_of_such_a_job_read_nothing_of_performance(self):
        config = self.frozen(max_optimization_attempts=1)
        self.candidate(config)
        state = read_state(config)
        self.assertEqual(controller._performance(state), {})
        self.assertNotIn("compare_performance", [item["name"] for item in controller._tools(state)])
        self.assertNotIn("performance_repair_attempts", history.job(state))
        advised = advice.advise(state)
        self.assertEqual((advised["next"]["action"], _named(advised)), ("deliver", []))
        report = invoke(config, "evaluate_acceptance")
        self.assertNotIn(judged.GAP, report["gaps"])
        self.assertEqual(_named(report), [])
        # A repair call is a behavior repair, counted as one, and its author reads the feedback it always read.
        called = invoke(config, "run_agent", {"role": "repair"})
        self.assertEqual(called["mode"], "behavior_repair")
        progress = execution._progress(config)
        self.assertEqual((progress["repair_attempts"], _named(progress)), (1, []))
        feedback = self.request()
        self.assertNotIn("performance", feedback)
        self.assertEqual(feedback["repair_strategy"]["priority"], ["retained_behavior", "source_configuration_tokens"])
        self.assertNotIn("reverted_performance", feedback["repair_strategy"])

    def test_the_prompts_of_such_a_job_are_the_ones_without_the_feature(self):
        paths = rewrite.runner_paths(self.base / "authoring")
        self.assertEqual(rewrite.runner_prompt(paths, performance=False), rewrite.runner_prompt(paths))
        self.assertNotIn(prompts.text("author.prompt.performance"), rewrite.runner_prompt(paths))
        self.assertTrue(rewrite.runner_prompt(paths, performance=True).endswith(prompts.text("author.prompt.performance") + "\n"))
        context = {"round": 1, "tools": [], "job": {"phase": "frozen"}}
        self.assertEqual(controller._prompt(context), prompts.text("controller.guide") + "\n" + controller._line(context))
        self.assertEqual(acceptance.EVIDENCE[-1], "performance")  # read for every job; only a judged one has any


if __name__ == "__main__":
    unittest.main()
