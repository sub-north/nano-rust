# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job's authors are told of timing: nothing unless the job's contract holds a performance criterion,
the line of the designed benchmarks where one of them is a criterion, and for the project's own benchmark
commands which numbers the implementation is held to and which way is better. Contracts written by hand; no
author runs."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from test_performance_declared import case, claim, on
from test_performance_ways import Job, bench, command_row, designed
from nanolize import execution, performance, prompts, rewrite, rewrite_stages
from nanolize.job_tools import decide

DESIGNED = prompts.text("author.prompt.performance")
LEAVES = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}


def commands_line(numbers):
    return prompts.render("author.prompt.performance.commands", numbers=numbers)


def plan_of(job, nodes, kept=None, manifest=None):
    """Write the job's plan (what a job without a contract goes by) into its directory."""
    plan = {"capabilities": [{"id": name, "label": name, "parent": None, "files": files} for name, files in nodes],
            "selection": {"kept": [name for name, _ in nodes] if kept is None else kept}, "manifest": manifest or {}}
    (job.directory / "plan.json").write_text(json.dumps(plan))
    return plan


class ToldTests(unittest.TestCase):
    def test_nothing_is_said_unless_the_contract_holds_a_criterion(self):
        # The real run's shape: four claims, none of which can be measured. Every author read the line; now none does.
        nothing = Job(self, [designed(claim(1), "none", reason="language_without_designed_benchmark"),
                             designed(claim(2), "none", reason="kept_as_original"),
                             designed(claim(3), "none", reason="capability_not_selected")])
        # A benchmark that was measured and is no criterion decides nothing, and a command whose numbers are not steady.
        idle = Job(self, [designed(claim(1)), claim(2, command="speed")],
                   [bench("bench_a.py", case("bench_a", "claim-1", False, reason="slowdown_not_detected"))],
                   [command_row("speed", criteria=(False,))])
        for job in (nothing, idle):
            self.assertIsNone(performance.told(job.config))
            self.assertIsNone(execution.timing_note(job.config))
        # A job without the option, and one whose project declares nothing: as before.
        self.assertEqual((performance.told({}), performance.told(on()), execution.timing_note({})), (None, None, None))

    def test_a_designed_criterion_is_said_in_the_line_it_always_was(self):
        job = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        self.assertEqual(performance.told(job.config), {"designed": True, "commands": []})
        self.assertEqual(execution.timing_note(job.config), DESIGNED)

    def test_the_numbers_of_the_projects_own_command_are_named_with_which_way_is_better(self):
        speed = command_row("speed", criteria=(True, False, True))
        speed["numbers"][2].update(name="peak_memory", direction="lower", memory=True)
        one = Job(self, [claim(1, command="speed")], commands=[speed])
        self.assertEqual(performance.told(one.config), {"designed": False, "commands": [
            {"id": "speed", "numbers": [{"name": "tokens_per_second", "direction": "higher"},
                                        {"name": "peak_memory", "direction": "lower"}]}]})  # the unsteady number is none
        self.assertEqual(execution.timing_note(one.config),
                         commands_line("tokens_per_second (higher is better), peak_memory (lower is better)"))
        self.assertIn("holds your implementation to these numbers of it: tokens_per_second (higher is better), peak_memory "
                      "(lower is better). An implementation that comes out worse", execution.timing_note(one.config))
        # Several commands: each number under its command; a command without a criterion is not named; and where a
        # designed benchmark is a criterion too, both lines.
        latency = dict(command_row("latency"), numbers=[{**command_row("latency")["numbers"][0], "name": "first_token_ms",
                                                         "direction": "lower"}])
        both = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))],
                   [command_row("speed"), latency, command_row("unsteady", criteria=(False,))])
        self.assertEqual(execution.timing_note(both.config), DESIGNED + "\n" + commands_line(
            "speed: tokens_per_second (higher is better); latency: first_token_ms (lower is better)"))

    def test_a_contract_that_cannot_be_read_says_nothing(self):
        job = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        (job.directory / performance.CONTRACT).write_text("{}")
        self.assertIsNone(performance.told(job.config))

    def test_a_contract_that_lists_no_file_is_read_by_the_count_of_its_summary(self):
        # What stands in for a contract in many tests of a job, and what a controller's context goes by.
        job = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        for summary, expected in (({"criteria": 6}, {"designed": True, "commands": []}), ({"criteria": 0}, None), ({}, None)):
            with patch.object(performance, "contract", return_value={"summary": summary, "validation_seconds": 1.0}):
                self.assertEqual(performance.told(job.config), expected, summary)
        speed = command_row("speed")
        speed["numbers"][0]["id"] = "perf-1"
        only = {"summary": {"criteria": 1}, "commands": [speed]}
        with patch.object(performance, "contract", return_value=only):  # the one criterion is the command's number
            self.assertEqual(performance.told(job.config), {"designed": False, "commands": [
                {"id": "speed", "numbers": [{"name": "tokens_per_second", "direction": "higher"}]}]})

    def test_before_a_contract_is_there_the_plan_says_whether_anything_can_become_a_criterion(self):
        nodes = [("core", ["core.py"]), ("native", ["src/x.cpp"]), ("out", ["out.py"])]
        job = Job(self, [])
        (job.directory / performance.CONTRACT).unlink()

        def told(*claims, kept=("core", "native"), manifest=None, **config):
            plan_of(job, nodes, list(kept), manifest)
            return performance.told({**on(*claims), "job_dir": str(job.directory), **config})
        generic = {"designed": True, "commands": []}
        self.assertEqual(told(claim(1, "core")), generic)                           # a designer will write it
        self.assertEqual(told(claim(1, "native", command="speed")), generic)        # a command will measure it
        self.assertIsNone(told(claim(1, "native"), claim(2, "out")))                # no way, and not in the selection
        self.assertIsNone(told(claim(1, "core"), check_validation={"coverage_exemptions": [{"capability": "core"}]}))
        # A command claim of the manifest is measured under every scope, whatever the claims say.
        with patch.object(performance, "commands", return_value=[{"id": "speed"}]):
            self.assertEqual(told(claim(1, "out")), generic)
        # Scope "leaves": a leaf that gets performance files, or none.
        leaves = {"performance": LEAVES, "job_dir": str(job.directory)}
        plan_of(job, nodes, ["core", "native"])
        self.assertEqual(performance.told(leaves), generic)
        plan_of(job, nodes, ["native"])
        self.assertIsNone(performance.told(leaves))
        # A contract whose design has not ended is none yet; and without a plan to read, the job says what it always said.
        # (Its rows hold no criterion yet, and the plan says whether one can come: for the claim on the Python leaf,
        # not for the one on the C++ leaf.)
        undesigned = Job(self, [designed(claim(1, "core"), reason="design_not_run")])
        performance.write_contract(undesigned.directory, {**undesigned.contract, "designed": False})
        plan_of(undesigned, nodes, ["core", "native"])
        self.assertEqual(performance.told({**on(claim(1, "core")), "job_dir": str(undesigned.directory)}), generic)
        self.assertIsNone(performance.told({**on(claim(1, "native")), "job_dir": str(undesigned.directory)}))
        (job.directory / "plan.json").unlink()
        self.assertEqual(performance.told({**on(claim(1, "native")), "job_dir": str(job.directory)}), generic)

    def test_the_draft_job_of_a_pair_reads_its_main_jobs_contract(self):
        main = Job(self, [claim(1, command="speed")], commands=[command_row("speed")])
        draft = Job(self, [])
        (draft.directory / performance.CONTRACT).unlink()
        paired = {**main.config, "job_dir": str(draft.directory),
                  "pair": {"role": "draft", "partner_job_id": "main", "partner_job_dir": str(main.directory), "partner_root": "."}}
        self.assertEqual(execution.timing_note(paired), commands_line("tokens_per_second (higher is better)"))
        # The main job has frozen nothing yet: by the draft's own plan.
        (main.directory / performance.CONTRACT).unlink()
        plan_of(draft, [("core", ["core.py"])])
        self.assertEqual(performance.told(paired), {"designed": True, "commands": []})  # the command claim may yet be measured
        self.assertIsNone(performance.told({**paired, "performance": on(claim(1, "nowhere"))["performance"]}))


class PromptTests(unittest.TestCase):
    def test_the_authors_prompt_ends_with_the_lines_the_job_gives(self):
        plain = rewrite.author_prompt(Path("/w"), Path("/w/plan.json"))
        line = commands_line("tokens_per_second (higher is better)")
        self.assertEqual(rewrite.author_prompt(Path("/w"), Path("/w/plan.json"), performance=line), plain + line + "\n")
        self.assertEqual(rewrite.author_prompt(Path("/w"), Path("/w/plan.json"), performance=DESIGNED + "\n" + line),
                         plain + DESIGNED + "\n" + line + "\n")
        # True is the designed benchmarks' line, as every caller that says no more meant it; nothing says nothing.
        self.assertEqual(rewrite.author_prompt(Path("/w"), Path("/w/plan.json"), performance=True), plain + DESIGNED + "\n")
        for nothing in (None, False, ""):
            self.assertEqual(rewrite.author_prompt(Path("/w"), Path("/w/plan.json"), performance=nothing), plain)

    def test_an_authors_feedback_names_performance_among_its_priorities_only_where_something_is_held(self):
        progress = {"accepted": None, "optimization_attempts": 0, "phase": "behavior_repair"}
        held = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        nothing = Job(self, [designed(claim(1), "none", reason="kept_as_original")])
        self.assertEqual(decide._stage_feedback(held.config, progress, "behavior_repair")["priority"],
                         ["retained_behavior", "performance", "source_configuration_tokens"])
        self.assertEqual(decide._stage_feedback(nothing.config, progress, "behavior_repair"),
                         rewrite_stages.feedback(progress, "behavior_repair", None))  # as in a job without the option

    def test_the_feedback_an_author_call_builds_says_the_same(self):
        # job_tools.authoring.request_feedback, with everything else it reads stood in for: what it tells the
        # stage's feedback of performance.
        import tempfile
        from types import SimpleNamespace
        from nanolize import controller_memory, scopes
        from nanolize.job_tools import authoring, manage
        views = {"handoff": {"current": {"draft_matches_candidate": False}, "previous_attempt": None},
                 "repair_history": [], "repair_context": {}}
        asked = {"role": "repair", "capabilities": [], "issue_ids": [], "scope": None}

        def told(config):
            with tempfile.TemporaryDirectory() as directory:
                ctx = SimpleNamespace(config=config, state=SimpleNamespace(progress={}), job_dir=Path(directory),
                                      checkpoint={"attempt": 1}, read=lambda name: {})
                with patch.object(controller_memory, "feedback", lambda *arguments, **more: views), \
                        patch.object(authoring, "_replayed", lambda ctx: None), \
                        patch.object(authoring.ledger, "candidate", lambda state: "candidate-1"), \
                        patch.object(authoring, "role_mode", lambda ctx, role, base=None: "behavior_repair"), \
                        patch.object(authoring, "_policy", lambda ctx: {}), \
                        patch.object(authoring.stages, "feedback", lambda policy, mode, previous=None, performance=False: performance), \
                        patch.object(authoring.rewrite, "ignored_feedback", lambda *arguments: None), \
                        patch.object(authoring.rewrite, "unresolved_feedback", lambda *arguments: None), \
                        patch.object(scopes, "brief", lambda *arguments, **more: None), \
                        patch.object(manage, "answered", lambda job_dir: []), \
                        patch.object(authoring, "_refinement", lambda ctx: None), \
                        patch.object(authoring, "_overlap", lambda ctx, authoring=None: None):
                    return authoring.request_feedback(ctx, asked)["repair_strategy"]
        held = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        nothing = Job(self, [designed(claim(1), "none", reason="kept_as_original")])
        self.assertEqual([told(held.config), told(nothing.config), told({})], [True, False, False])


if __name__ == "__main__":
    unittest.main()
