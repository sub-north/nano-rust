# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Five rules of a task-effort study (nanolize task-effort-measure) that the tool has and that no
test held any more.

A review broke each of them in a copy of the source, one small change a rule, and ran the
task-effort tests against the copy: every test still passed. Here is one test a rule. Each fails
with the review's change and passes without it.

The agents are test_effort_study's stand-in, as test_effort's EffortScenario runs it: its solver
changes the source in a modify task only.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_effort as fixture
from test_effort_study import tasks
from nanolize import effort, effort_study
from nanolize.effort_schema import TASK_TYPES
from nanolize.execution_backends import process_identity


class KeptRuleTests(fixture.EffortScenario):
    def test_under_check_python_a_program_grades_modify_and_execute_tasks_and_a_judging_agent_the_others(self):
        # Rule 1: under --check-python a program grades the modify and execute tasks only; an understand
        # or a diagnose task is still graded by a judging agent. The review's mutation run found that no
        # test noticed a program grading the tasks of every type.
        suite = {"schema_version": 2, "tasks": [tasks(kind, kind=kind)["tasks"][0] for kind in TASK_TYPES]}
        result = self.measure(tasks=suite, check_python=sys.executable, runs=1)
        self.assertEqual((result["status"], result["stops"]), ("measured", []))
        runs = self.study / "sides/original/runs"
        graded = {kind: json.loads((runs / kind / "1/record.json").read_text())["judge"].get("grading")
                  for kind in TASK_TYPES}
        self.assertEqual(graded, {"understand": None, "diagnose": None, "modify": "programmatic",
                                  "execute": "programmatic"})
        # The two judging agents were given the rubric of their task. They are sessions and cost
        # tokens; the two programs are neither.
        self.assertEqual(sorted(call["payload"]["rubric"] for call in self.roles("judge") if "rubric" in call["payload"]),
                         ["Check diagnose", "Check understand"])
        cost = result["report"]["cost"]
        self.assertEqual((cost["judge_tokens"], cost["calls"], cost["sessions"]), (200, 8, 6))

    def test_a_fixture_is_never_written_over_what_is_already_at_its_path(self):
        # Rule 2: an input, a hidden check and the launcher are written only where nothing is. The kernel
        # refuses a path that is already there and leaves what it holds. A study's suite cannot give one
        # path twice (task_suite), so the kernel's own rule is reached directly here. The review's
        # mutation run found that no test noticed a fixture written over a file.
        workspace = self.base / "workspace"
        workspace.mkdir()
        effort._write_inputs(workspace, [{"path": "cases/first.json", "content": "frozen"}], "inputs")
        for path in ("cases/first.json", "cases"):  # a file that is there, and a directory
            with self.assertRaisesRegex(effort.BenchmarkIntegrityError,
                                        "Task fixture would overwrite an existing or unsafe path"):
                effort._write_inputs(workspace, [{"path": path, "content": "another"}], "inputs")
        self.assertEqual((workspace / ".task-effort/inputs/cases/first.json").read_text(), "frozen")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Process leases need Linux /proc")
    def test_a_call_an_interrupted_measurement_left_open_is_metered_also_when_its_run_is_not_made_again(self):
        # Rule 3: what an interrupted measurement left open is metered by the next measurement of that
        # side, whether or not its run is made again: the budget counts every call that was paid for.
        # The review's mutation run found that no test noticed such a call metered only with its run.
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        ended = process_identity(process.pid)
        process.kill()
        process.wait()

        def killed(role, workspace, prompt, schema, run_dir, **named):
            if role == "solver" and Path(run_dir).parent.name == "2":
                # What a measurement that is killed leaves of the call that was running: its request, its
                # lease and its events (300 tokens), and no receipt. Nothing of it is metered yet. (A call
                # that an interruption from the keyboard stops is metered as it ends.)
                fixture.HardKillRecoveryTests.abandon(Path(run_dir), role, ended)
                raise KeyboardInterrupt
            return self.agent(role, workspace, prompt, schema, run_dir, **named)
        with patch.object(effort.effort_runner, "run_agent", side_effect=killed):
            with self.assertRaises(KeyboardInterrupt):
                self.measure(runs=2, concurrency=1)
        self.assertEqual(self.billed("solver"), 1010)
        result = self.measure(runs=1)  # fewer runs than were begun: run 2 is not made again
        self.assertEqual((result["status"], [call["run"] for call in self.roles()]), ("measured", [1]))
        calls = effort._read_sealed(self.study / "usage.json")["calls"].values()
        self.assertEqual(sorted((call["status"], call["tokens"]) for call in calls if call["role"] == "solver"),
                         [("completed", 1010), ("interrupted", 300)])
        # The report names its tokens, and the budget counts it as the largest solver call (its usage is partial).
        cost = result["report"]["cost"]
        self.assertEqual((cost["solver_tokens"], cost["calls"], cost["counted_tokens"]), (1010 + 300, 3, 1010 + 100 + 1010))

    def test_a_design_with_other_types_or_another_number_of_tasks_than_asked_is_not_taken(self):
        # Rule 4: the examiner's answer is held against the request, the number of tasks and their types.
        # The review's mutation run found that no test noticed such a design frozen and measured.
        def answer(*kinds):
            return {"result": {"tasks": [tasks("designed-%d" % index, kind=kind)["tasks"][0]
                                         for index, kind in enumerate(kinds)]}}
        asked = {"tasks": None, "design": 2, "types": ["modify", "execute"], "runs": 1}
        for designed in (answer("modify", "modify"), answer("modify", "execute", "execute")):
            self.design = lambda call: designed
            result = self.measure(**asked)
            self.assertEqual([(stop["task"], stop["reason"]) for stop in result["stops"]], [(None, "invalid_task_design")])
            self.assertIn("The design does not have the tasks and types that were asked for. Run the command again "
                          "for a new design, or give your own tasks with --tasks.", result["stops"][0]["detail"])
            self.assertEqual(((self.study / "suite.json").exists(), result["report"]["tasks"], self.roles()),
                             (False, [], []))  # nothing is frozen, and no solver is paid
        self.assertEqual(len(list((self.study / "design").glob("examiner-refused-*"))), 2)
        self.design = lambda call: {}  # asked again, the examiner designs what was asked for
        result = self.measure(**asked)
        self.assertEqual((result["status"], [task["type"] for task in result["report"]["tasks"]]),
                         ("measured", ["modify", "execute"]))

    def test_a_snapshot_that_was_interrupted_is_no_side_and_is_removed_when_its_copy_is_measured_again(self):
        # Rule 5: a snapshot that was begun and not finished is not taken for a finished one and does not
        # stay. The review's mutation run found that no test noticed such a snapshot left in the study:
        # a study's first command removes the whole directory it made, so the rule shows only in a study
        # that is there already.
        self.measure(runs=1)
        real_copy = shutil.copy2

        def copy2(source, destination, *args, **kwargs):
            if Path(destination).is_relative_to(self.study / "sides/smaller"):
                Path(destination).write_text("VAL")  # half a file, as a copy that is stopped leaves it
                raise KeyboardInterrupt
            return real_copy(source, destination, *args, **kwargs)
        with patch.object(effort.shutil, "copy2", side_effect=copy2):
            with self.assertRaises(KeyboardInterrupt):
                self.measure(self.smaller, runs=1)
        self.assertEqual((self.study / "sides/smaller/source/core.py").read_text(), "VAL")
        self.assertEqual([side["label"] for side in effort_study.report(self.study)["sides"]], ["original"])
        result = self.measure(self.smaller, runs=1)
        self.assertEqual((result["status"], [side["label"] for side in result["report"]["sides"]]),
                         ("measured", ["original", "smaller"]))
        self.assertEqual(effort._files(self.study / "sides/smaller/source"), effort._files(self.smaller))


if __name__ == "__main__":
    unittest.main()
