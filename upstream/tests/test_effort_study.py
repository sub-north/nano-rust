# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task-effort study (nanolize task-effort-measure / task-effort-report): its directory, the
measuring loop, what a session may not read, and the report. Agents are stand-ins: one in the
process (StudyFixture.agent) and, for the whole path, a runner executable (WholeStudyTests)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from nanolize import cli, codex_boundary, confinement, effort, effort_study
from nanolize.effort_schema import design_schema, study_settings
from nanolize.execution_backends import process_identity

CHECK = "python -I -B .task-effort/runner/acceptance.py .task-effort/checks/accept.py"
RUNNER = [sys.executable, "-B", "agent.py"]
FAILED = {"result": {"status": "failed", "checks": [{"name": "accept", "passed": False, "evidence": "no"}]}}


def tasks(*names, kind="modify"):
    return {"schema_version": 2, "tasks": [
        {"id": name, "type": kind, "title": "Task " + name, "prompt": "Do " + name, "rubric": "Check " + name,
         "fixtures": [{"path": "input.txt", "content": "one"}],
         "checks": [{"path": "accept.py", "content": "assert True\n"}]} for name in names or ("change",)]}


class StudyFixture(unittest.TestCase):
    """Two copies of a small project, a study directory beside them, and an agent in the process.

    The agent's solver costs 1000 tokens on the first copy and 600 on the second, a little more
    with every run; ``self.solve`` may return another receipt status or answer for a call, and
    ``files`` to write into the workspace. A judge's change may name the ``exit`` code of its
    launcher run. With ``self.program`` set, checks that a program runs (--check-python) are run
    for real: the real launcher runs the task's check in the workspace the solver left."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.base / "cache")}))  # task workspaces
        self.original, self.smaller, self.study = self.base / "original", self.base / "smaller", self.base / "study"
        for copy, text in ((self.original, "VALUE = 1\n# the original\n"), (self.smaller, "VALUE = 1\n")):
            copy.mkdir()
            (copy / "core.py").write_text(text)
        self.calls, self.lock = [], threading.Lock()
        self.design = lambda call: {}
        self.solve = lambda call: {}
        self.judge = lambda call: {}
        self.program, self.real = False, effort.effort_runner.run_agent
        self.enterContext(patch.object(effort.effort_runner, "run_agent", side_effect=self.agent))

    def agent(self, role, workspace, prompt, schema, run_dir, *, config, guard=None, private=None):
        if self.program and role == "judge" and "effort_grading" in " ".join(map(str, config.get("runner_argv") or [])):
            return self.real(role, workspace, prompt, schema, run_dir, config=config, guard=guard)
        if guard:
            guard()
        workspace, run_dir = Path(workspace), Path(run_dir)
        payload = json.loads(prompt.rsplit("\n", 1)[-1])  # a programmatic grader's prompt is its payload alone
        run = int(run_dir.parent.name) if run_dir.parent.name.isdecimal() else None
        snapshot = run_dir.parents[3] / "source/core.py" if run is not None else workspace / "core.py"
        call = {"role": role, "workspace": str(workspace), "run_dir": str(run_dir), "payload": payload,
                "private": private, "config": config, "original": "the original" in snapshot.read_text(), "run": run}
        with self.lock:
            self.calls.append(call)
        tokens, status, change = 100, "completed", {}
        if role == "examiner":
            kinds = payload["task_types"]
            result = {"schema_version": 2, "tasks": [
                {**tasks("designed-%d" % index, kind=kinds[index % len(kinds)])["tasks"][0]}
                for index in range(payload["tasks"])]}
            change = self.design(call) or {}
        elif role == "solver":
            call["checks_present"] = (workspace / ".task-effort/checks").exists()
            (workspace / "core.py").write_text("VALUE = 2\n")
            result = {"status": "completed", "summary": "done", "artifacts": [],
                      "source_references": [{"path": "core.py", "line": 1}], "blocker": "none"}
            tokens = (1000 if call["original"] else 600) + 10 * (call["run"] or 0)
            change = self.solve(call) or {}
            for name, content in change.get("files", {}).items():
                (workspace / name).write_text(content)
        else:
            call["checks_present"] = (workspace / ".task-effort/checks/accept.py").is_file()
            result = {"status": "passed", "reason": "ran", "checks": [{"name": "accept", "passed": True, "evidence": "ok"}],
                      "source_references_valid": True, "artifacts_valid": True, "blocker": "none"}
            change = self.judge(call) or {}
        result = {**result, **change.get("result", {})}
        status = change.get("status", status)
        failed = role == "judge" and result["status"] == "failed"
        usage = change.get("usage", {"status": "complete", "input_tokens": tokens - 10, "output_tokens": 10,
                                     "cached_input_tokens": tokens // 2, "total_tokens": tokens})
        receipt = {"status": status, "result": result if status == "completed" else None, "usage": usage,
                   "duration_seconds": 2.0, "cleanup": {"state": "released"},
                   "command_evidence": change.get("commands", {"successful_commands": 1, "commands_complete": True, "commands": [
                       {"id": "check", "exit_code": change.get("exit", int(failed)), "command": CHECK}]
                       if role == "judge" else []}),
                   "session_id": str(run_dir), "settings": {"model_pinned": True}, "synthetic": True}
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps(receipt))
        if "events" in change:  # what the session's runner printed, as its record keeps it
            (run_dir / "stdout.ndjson").write_text("".join(json.dumps(event) + "\n" for event in change["events"]))
        return receipt

    def measure(self, copy=None, **options):
        copy = self.original if copy is None else copy
        # A runner that is on every machine: the built-in one needs codex on PATH. No test starts it.
        options = {"model": "fixture-model", "runner_argv": RUNNER, "runs": 3, "allow_execution": True,
                   "tasks": tasks(), **options}
        if (self.study / "study.json").exists() and options.get("model") == "fixture-model":
            del options["model"]  # a later measurement names what it likes; these tests name nothing again
            if options["runner_argv"] == RUNNER:
                del options["runner_argv"]
            if options["tasks"] == tasks():
                del options["tasks"]
        return effort_study.measure(copy, self.study, **options)

    def roles(self, role="solver", **where):
        return [call for call in self.calls if call["role"] == role
                and all(call[key] == value for key, value in where.items())]

    def side(self, result, label):
        return next(side for side in result["report"]["sides"] if side["label"] == label)


class StudyDirectoryTests(StudyFixture):
    def test_the_first_measurement_freezes_the_settings_and_the_tasks(self):
        result = self.measure()
        self.assertEqual((result["status"], result["stops"]), ("measured", []))
        study = json.loads((self.study / "study.json").read_text())
        self.assertEqual((study["settings"]["model"], study["primary_metric"]), ("fixture-model", "weighted_tokens"))
        self.assertEqual(study["weights"], {"uncached_input": 1.0, "cached_input": 0.1, "cache_write": 1.25, "output": 5.0})
        self.assertEqual(study["design"], {"source": "supplied"})
        # Neither how many runs nor the budget is part of what is frozen.
        self.assertFalse({"runs", "concurrency", "max_total_tokens", "keep_workspaces"} & set(study["settings"]))
        self.assertEqual(json.loads((self.study / "suite.json").read_text()), tasks())
        self.assertEqual(study["suite_sha256"], effort._digest(tasks()))
        side = json.loads((self.study / "sides/original/side.json").read_text())
        self.assertEqual((side["source"], side["git_head"]), (str(self.original), None))
        self.assertEqual((self.study / "sides/original/source/core.py").read_text(), "VALUE = 1\n# the original\n")
        for number in (1, 2, 3):
            record = json.loads((self.study / "sides/original/runs/change" / str(number) / "record.json").read_text())
            self.assertEqual((record["status"], record["binding"]["run"], record["binding"]["side"]),
                             ("passed", number, "original"))
            # What a record is bound to: the snapshot, the tasks and the settings; no plan of a job.
            self.assertEqual(set(record["binding"]), {"study", "settings_sha256", "suite_sha256", "side",
                                                      "source_snapshot_sha256", "task_id", "run", "task_sha256"})
        self.assertEqual((self.original / "core.py").read_text(), "VALUE = 1\n# the original\n")  # never changed
        self.assertEqual(list((self.base / "cache/nanolize/task-workspaces").iterdir()), [])  # every workspace is gone

    def test_another_model_runner_or_task_suite_is_refused_and_says_why(self):
        self.measure()
        before = len(self.calls)
        # A real run: the refusal named a field of study.json (check_runner_argv), not the option that was given.
        for options, said in (({"model": "another-model"}, "differs in --model\\."),
                              ({"runner_argv": [sys.executable, "-B", "runner.py"]}, "differs in --runner-argv\\."),
                              ({"run_timeout": 30}, "differs in --run-timeout\\."),
                              ({"judge_timeout": 30, "reasoning_effort": "high"}, "differs in --effort, --judge-timeout\\."),
                              ({"check_python": sys.executable}, "differs in --check-python\\."),
                              ({"tasks": tasks("other")}, "This study's tasks are frozen"),
                              ({"tasks": None, "design": 2}, "This study's tasks are frozen")):
            with self.assertRaisesRegex(ValueError, said):
                self.measure(self.smaller, **options)
        self.assertEqual(len(self.calls), before)
        self.assertFalse((self.study / "sides/smaller").exists())  # a refusal measures and keeps nothing
        # What is frozen may be named again as it is.
        self.assertEqual(self.measure(self.smaller, model="fixture-model", tasks=tasks())["status"], "measured")

    def test_a_replaced_runner_executable_is_refused(self):
        self.measure()
        study = json.loads((self.study / "study.json").read_text())
        study["settings"]["runner_executable"] = ["/somewhere/codex", "0" * 64]
        study["settings"]["settings_sha256"] = effort._digest(
            {key: value for key, value in study["settings"].items() if key != "settings_sha256"})
        (self.study / "study.json").write_text(json.dumps(effort._seal(study)))
        (self.study / "usage.json").unlink()
        with self.assertRaisesRegex(ValueError, "runner's executable was replaced"):
            self.measure(self.smaller)

    def test_no_model_is_refused_before_anything_is_kept(self):
        with self.assertRaisesRegex(ValueError, "No model is pinned"):
            effort_study.measure(self.original, self.study, tasks=tasks(), runner_argv=RUNNER, allow_execution=True)
        self.assertFalse(self.study.exists())  # the directory a refused first command made does not stay
        self.assertEqual(self.calls, [])

    def test_more_runs_add_only_the_difference(self):
        self.measure(runs=2)
        self.assertEqual([call["run"] for call in self.roles()], [1, 2])
        result = self.measure(runs=4)
        self.assertEqual(sorted(call["run"] for call in self.roles()), [1, 2, 3, 4])
        self.assertEqual(len(self.roles()), 4)
        self.assertEqual(self.side(result, "original")["tasks"][0]["attempts"], 4)
        self.measure(runs=3)  # fewer than there are: nothing runs, nothing goes
        self.assertEqual(len(self.roles()), 4)

    def test_a_directory_that_is_no_git_repository_and_one_that_is_are_both_measured(self):
        for argv in (["init", "--quiet"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                                                         "commit", "--quiet", "-m", "Smaller"]):
            subprocess.run(["git", *argv], cwd=self.smaller, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.smaller, text=True).strip()
        self.measure()
        result = self.measure(self.smaller)
        self.assertEqual([(side["label"], side["git_head"]) for side in result["report"]["sides"]],
                         [("original", None), ("smaller", head)])
        self.assertFalse((self.study / "sides/smaller/source/.git").exists())
        # The two were frozen by different rules (what Git ignores is left out of the one), and the report says so.
        self.assertEqual(result["report"]["comparisons"][0]["notes"], ["snapshot_rules_differ"])
        self.assertIn("One side is a Git repository and the other a plain directory", effort_study.render(result["report"]))

    def test_a_study_inside_the_measured_copy_is_refused(self):
        for study in (self.original, self.original / "study"):
            with self.assertRaisesRegex(ValueError, "must lie outside the measured repository"):
                effort_study.measure(self.original, study, model="fixture-model", tasks=tasks(), allow_execution=True)
        self.assertFalse((self.original / "study").exists())
        with self.assertRaisesRegex(ValueError, "inside the study directory"):
            (self.study / "copy").mkdir(parents=True)
            effort_study.measure(self.study / "copy", self.study, model="fixture-model", tasks=tasks(), allow_execution=True)

    def test_a_label_names_one_unchanged_copy(self):
        self.measure()
        with self.assertRaisesRegex(ValueError, "Label original names"):
            self.measure(self.smaller, label="original")
        (self.original / "core.py").write_text("VALUE = 3\n")
        with self.assertRaisesRegex(ValueError, "changed since it was frozen as original"):
            self.measure(runs=4)
        self.assertEqual(self.measure(label="edited", runs=1)["status"], "measured")  # the changed tree is another copy
        with self.assertRaisesRegex(ValueError, "A label is a short name"):
            self.measure(self.smaller, label="../elsewhere")

    def test_a_copy_that_cannot_be_frozen_leaves_no_study_behind(self):
        (self.original / "outside").symlink_to(self.base)
        # The refusal names the entry and where it leads, in the document's words ("the copy").
        with self.assertRaisesRegex(ValueError, "^The copy holds a link that leads out of it: outside -> "
                                    + re.escape(str(self.base)) + "\\. A snapshot holds only what lies in the copy"):
            self.measure()
        self.assertFalse(self.study.exists())
        (self.original / "outside").unlink()
        self.assertEqual(self.measure(model="another-model", runs=1)["status"], "measured")  # nothing was frozen

    def test_measuring_needs_the_permission_to_execute(self):
        with self.assertRaisesRegex(PermissionError, "--allow-execution"):
            effort_study.measure(self.original, self.study, model="fixture-model", tasks=tasks())
        self.assertFalse(self.study.exists())

    def test_two_measurements_of_one_study_do_not_run_at_once(self):
        self.study.mkdir()
        from nanolize.execution_backends import file_lock
        with file_lock(self.study / ".lock"):
            with self.assertRaisesRegex(ValueError, "Another measurement of this study is running"):
                self.measure()

    def test_changed_frozen_tasks_or_settings_are_changed_evidence(self):
        self.measure()
        suite = json.loads((self.study / "suite.json").read_text())
        suite["tasks"][0]["prompt"] = "Something easier"
        (self.study / "suite.json").write_text(json.dumps(suite))
        with self.assertRaisesRegex(effort.BenchmarkIntegrityError, "frozen task suite changed"):
            self.measure(self.smaller)
        with self.assertRaisesRegex(effort.BenchmarkIntegrityError, "frozen task suite changed"):
            effort_study.report(self.study)


class MeasuringLoopTests(StudyFixture):
    def test_a_task_whose_first_run_is_not_completed_goes_no_further_on_that_side(self):
        self.judge = lambda call: {"result": {"status": "failed", "checks": [{"name": "accept", "passed": False,
                                                                           "evidence": "no"}]}} if not call["original"] else {}
        self.measure(tasks=tasks("first", "second"), runs=3)
        result = self.measure(self.smaller, runs=3)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual([(stop["task"], stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("first", "first_run_not_completed", "acceptance_checks_failed"),
                          ("second", "first_run_not_completed", "acceptance_checks_failed")])
        self.assertEqual(len(self.roles(original=False)), 2)  # one run of each task, and no more
        rows = self.side(result, "smaller")["tasks"]
        self.assertEqual([(row["attempts"], row["completed"], row["stopped"]) for row in rows],
                         [(1, 0, "acceptance_checks_failed")] * 2)
        # Such a task is listed apart and is in no ratio.
        comparison = result["report"]["comparisons"][0]
        self.assertEqual((comparison["tasks"], comparison["combined"]), ([], None))
        self.assertEqual(comparison["excluded"], [{"id": "first", "sides": ["smaller"]}, {"id": "second", "sides": ["smaller"]}])
        again = self.measure(self.smaller, runs=5)  # asked again, it is still not run
        self.assertEqual((again["status"], len(self.roles(original=False))), ("incomplete", 2))

    def test_a_run_that_is_not_completed_counts_in_the_completion_rate_and_in_no_token_figure(self):
        self.judge = lambda call: ({"result": {"status": "failed", "checks": [{"name": "accept", "passed": False,
                                                                            "evidence": "no"}]}}
                                   if Path(call["run_dir"]).parent.name == "2" else {})
        result = self.measure(runs=3)
        self.assertEqual(result["status"], "measured")  # a run that was not completed is a measurement
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (3, 2, 0))
        self.assertAlmostEqual(row["completion_rate"], 2 / 3)
        self.assertEqual(row["not_completed_reasons"], ["acceptance_checks_failed"])
        self.assertEqual(row["metrics"]["total_tokens"]["runs"], 2)
        self.assertAlmostEqual(row["metrics"]["total_tokens"]["geometric_mean"], (1010 * 1030) ** .5)
        self.assertEqual(len(self.roles()), 3)  # and it is not run again
        self.measure(runs=3)
        self.assertEqual(len(self.roles()), 3)

    def test_an_agent_that_could_not_run_does_not_count_and_is_run_once_more_on_either_side(self):
        for copy, label in ((self.original, "original"), (self.smaller, "smaller")):
            seen = []

            def solve(call, seen=seen):
                seen.append(call)
                return {"status": "failed"} if len(seen) == 2 else {}  # the second call: an outage
            self.solve = solve
            result = self.measure(copy, runs=3, concurrency=1)
            self.assertEqual(result["status"], "measured")
            self.assertEqual([call["run"] for call in seen], [1, 2, 2, 3])
            row = self.side(result, label)["tasks"][0]
            self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (3, 3, 0))
            runs = self.study / "sides" / label / "runs/change"
            self.assertEqual(len(list(runs.glob("2-interrupted-*"))), 1)
            record = json.loads((runs / "2/record.json").read_text())
            # The measurement's usage is that of its own solver session, on either side.
            self.assertEqual(record["solver"]["usage"]["total_tokens"], (1000 if label == "original" else 600) + 20)
            self.assertNotIn("solver_invocations", record["solver"])

    def test_an_agent_that_could_not_run_twice_stops_the_side_and_its_run_counts_nowhere(self):
        self.solve = lambda call: {"status": "failed"} if call["run"] == 2 else {}
        result = self.measure(runs=3, concurrency=1)
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]), ("incomplete", ["agent_unavailable"]))
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (1, 1, 1))
        self.assertEqual([call["run"] for call in self.roles()], [1, 2, 2])  # run 3 was not started
        self.solve = lambda call: {}
        result = self.measure(runs=3, concurrency=1)  # the next measurement replaces it with new runs
        self.assertEqual(result["status"], "measured")
        self.assertEqual([call["run"] for call in self.roles()], [1, 2, 2, 3, 4])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (3, 3, 1))

    def test_a_solver_that_ran_out_of_time_did_not_complete_the_task(self):
        self.solve = lambda call: {"status": "timeout"} if call["run"] == 2 else {}
        result = self.measure(runs=3)
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((result["status"], row["attempts"], row["completed"], row["no_verdict"]), ("measured", 3, 2, 0))
        self.assertEqual(row["not_completed_reasons"], ["solver_timeout"])  # not the word for an agent that could not run

    def test_a_reached_budget_stops_the_measurement_and_a_larger_one_lets_it_go_on(self):
        # The first run costs 1010 for its solver and 100 for its judge; two more are expected to
        # cost 2220, and 1890 are left: nothing more is started.
        result = self.measure(runs=3, max_total_tokens=3000)
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]), ("incomplete", ["budget_short"]))
        stop = result["stops"][0]
        self.assertEqual((stop["expected_tokens"], stop["remaining_tokens"], stop["budget"]), (2220, 1890, 3000))
        self.assertIn("Raise --max-total-tokens to at least 3,330", stop["detail"])
        self.assertEqual(len(self.roles()), 1)
        # A budget the estimate fits, which the runs then pass: the calls that began are kept, no new one starts.
        result = self.measure(runs=3, max_total_tokens=3331, concurrency=1)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(len(self.roles()), 3)
        result = self.measure(runs=5, max_total_tokens=3400, concurrency=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["budget_short"])
        self.assertEqual(len(self.roles()), 3)
        result = self.measure(runs=5, max_total_tokens=100000)
        self.assertEqual((result["status"], len(self.roles())), ("measured", 5))
        self.assertEqual(result["report"]["cost"]["budget"], 100000)
        self.assertEqual(result["report"]["cost"]["solver_tokens"], sum(1000 + 10 * run for run in range(1, 6)))

    def test_a_budget_that_is_reached_while_runs_go_on_stops_new_calls(self):
        self.solve = lambda call: {"usage": {"status": "complete", "input_tokens": 4000, "output_tokens": 1000,
                                             "cached_input_tokens": 0, "total_tokens": 5000}} if call["run"] == 2 else {}
        result = self.measure(runs=4, max_total_tokens=6000, concurrency=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["budget_reached"])
        self.assertIn("Raise --max-total-tokens and run the command again", result["stops"][0]["detail"])
        self.assertEqual([call["run"] for call in self.roles()], [1, 2])
        # Run 2 was stopped before its judge: it is no measurement, and is run again from its solver.
        self.assertFalse(json.loads((self.study / "sides/original/runs/change/2/record.json").read_text())["complete"])
        self.solve = lambda call: {}
        result = self.measure(runs=4, max_total_tokens=60000, concurrency=1)
        self.assertEqual(result["status"], "measured")
        self.assertEqual([call["run"] for call in self.roles()], [1, 2, 2, 3, 4])
        record = json.loads((self.study / "sides/original/runs/change/2/record.json").read_text())
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1020)  # its own solver's, not the stopped one's
        self.assertEqual(result["report"]["cost"]["solver_tokens"], 1010 + 5000 + 1020 + 1030 + 1040)  # all are paid for

    def test_an_interrupted_measurement_goes_on_where_it_stopped(self):
        def solve(call):
            if call["run"] == 2:
                raise KeyboardInterrupt()
        self.solve = solve
        with self.assertRaises(KeyboardInterrupt):
            self.measure(runs=3, concurrency=1)
        runs = self.study / "sides/original/runs/change"
        self.assertTrue((runs / "1/record.json").is_file())
        self.assertFalse(json.loads((runs / "2/record.json").read_text())["complete"])
        self.solve = lambda call: {}
        result = self.measure(runs=3, concurrency=1)
        self.assertEqual(result["status"], "measured")
        self.assertEqual([call["run"] for call in self.roles()], [1, 2, 2, 3])  # run 1 is not repeated
        self.assertEqual(self.side(result, "original")["tasks"][0]["attempts"], 3)

    def test_an_agent_that_fails_once_in_a_run_that_was_interrupted_before_is_still_run_once_more(self):
        # Review: the one retry was told by a set-aside directory beside the run, which an interruption
        # leaves too; so in such a run one failure of the agent was sealed at once and stopped the side,
        # with a sentence that said "twice".
        def interrupt(call):
            if call["run"] == 2:
                raise KeyboardInterrupt()
        self.solve = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.measure(runs=3, concurrency=1)
        seen = []

        def once(call):
            seen.append(call["run"])
            return {"status": "failed"} if seen.count(2) == 1 and call["run"] == 2 else {}
        self.solve = once
        result = self.measure(runs=3, concurrency=1)
        self.assertEqual((result["status"], seen), ("measured", [2, 2, 3]))
        self.assertEqual(len(list((self.study / "sides/original/runs/change").glob("2-interrupted-*"))), 2)
        # Twice in a row is twice in one command, whatever the run's number saw before.
        self.solve = lambda call: {"status": "failed"} if call["run"] == 4 else {}
        result = self.measure(runs=4, concurrency=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["agent_unavailable"])
        self.assertIn("could not run twice in a row", result["stops"][0]["detail"])
        self.assertEqual([call["run"] for call in self.roles()][-2:], [4, 4])

    def test_the_budget_a_stop_asks_for_is_enough(self):
        # Review: "Raise --max-total-tokens to at least 1.51M" was not enough for 1,513,990.
        self.solve = lambda call: {"usage": {"status": "complete", "input_tokens": 500000, "output_tokens": 563,
                                             "cached_input_tokens": 0, "total_tokens": 500563}}
        result = self.measure(runs=4, max_total_tokens=600000)
        stop = result["stops"][0]
        self.assertEqual((stop["reason"], stop["expected_tokens"], stop["remaining_tokens"]), ("budget_short", 1501989, 99337))
        self.assertIn("and 99,337 of the budget of 600,000 are left", stop["detail"])
        self.assertIn("Raise --max-total-tokens to at least 2,002,652 (more if a run costs more than the dearest so far),",
                      stop["detail"])
        self.assertEqual(self.measure(runs=4, max_total_tokens=2002651)["stops"][0]["reason"], "budget_short")
        self.assertEqual(self.measure(runs=4, max_total_tokens=2002652, concurrency=1)["status"], "measured")

    def test_what_an_interrupted_run_left_is_cleared_also_when_its_run_is_not_asked_for_again(self):
        def interrupt(call):
            if call["run"] == 2:
                raise KeyboardInterrupt()
        self.solve = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.measure(runs=3, concurrency=1, keep_workspaces=False)
        workspaces = self.base / "cache/nanolize/task-workspaces"
        self.solve = lambda call: {}
        result = self.measure(runs=1)  # fewer runs than were begun: run 2 is not made again
        self.assertEqual((result["status"], len(self.roles())), ("measured", 2))
        self.assertEqual(list(workspaces.iterdir()), [])
        self.assertEqual(self.side(result, "original")["tasks"][0]["open"], 1)

    def test_runs_go_at_most_as_many_at_once_as_asked(self):
        active, peak, gate = [0], [0], threading.Lock()

        def solve(call):
            import time
            with gate:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(.05)
            with gate:
                active[0] -= 1
        self.solve = solve
        self.measure(tasks=tasks("a", "b", "c"), runs=3, concurrency=3)
        self.assertEqual((peak[0], len(self.roles())), (3, 9))


class IsolationTests(StudyFixture):
    def test_a_session_is_denied_the_study_both_copies_their_snapshots_and_the_other_workspaces(self):
        self.measure(tasks=None, runs=1)
        self.measure(self.smaller, runs=1)
        base = str(self.base / "cache/nanolize/task-workspaces")
        first = [str(self.study), str(self.original), str(self.study / "sides/original/source"), base]
        both = first[:-1] + [str(self.smaller), str(self.study / "sides/smaller/source"), base]
        self.assertEqual([(call["role"], call["private"]) for call in self.calls],
                         [("examiner", first), ("solver", first), ("judge", first), ("solver", both), ("judge", both)])
        for call in self.calls:
            # Its own workspace is none of them, and lies in none but the place all runs work in.
            self.assertTrue(call["workspace"].startswith(base + os.sep))
            self.assertFalse(any(call["workspace"] == path or call["workspace"].startswith(path + os.sep)
                                 for path in call["private"][:-1]))

    def test_the_file_the_tasks_were_given_in_is_denied_to_every_session_of_every_later_command(self):
        # Review: the file given as --tasks holds the hidden checks a second time and was on no list; a
        # session knows where the study lies, and a tasks file beside it was one listing away.
        given = self.base / "my tasks.json"
        given.write_text(json.dumps(tasks()))
        self.measure(tasks_file=str(given), runs=1)
        self.assertEqual(json.loads((self.study / "study.json").read_text())["private_files"], [str(given)])
        self.measure(self.smaller, runs=1)  # a later command does not name the file, and denies it all the same
        base = str(self.base / "cache/nanolize/task-workspaces")
        self.assertEqual([call["private"][-2:] for call in self.calls], [[str(given), base]] * 4)
        # What the list becomes for a Codex session and for a session of nanolize's Claude adapter.
        private = [path.replace(str(self.base), "/srv") for path in self.calls[-1]["private"]]
        rules = codex_boundary.rules("/srv/cache/nanolize/task-workspaces/run/workspace", private)
        self.assertEqual((rules["/srv/my tasks.json"], rules["/srv/study"]), ("deny", "deny"))
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", "s.json", "{result_path}", "{schema_path}"]
        told = codex_boundary.environment(self.calls[-1]["private"], adapter)[codex_boundary.ENVIRONMENT]
        self.assertIn(str(given), confinement.private({codex_boundary.ENVIRONMENT: told}))  # whole, with its space

    def test_the_file_of_the_scope_note_is_denied_too_and_another_file_given_later_is_added(self):
        note, copy = self.base / "note.txt", self.base / "elsewhere.json"
        note.write_text("Only reading values.\n")
        self.measure(tasks=None, scope_note="Only reading values.", scope_note_file=str(note), runs=1)
        self.assertEqual({tuple(call["private"][-2:-1]) for call in self.calls}, {(str(note),)})  # the examiner's too
        frozen = json.loads((self.study / "suite.json").read_text())
        copy.write_text(json.dumps(frozen))
        self.measure(self.smaller, tasks=frozen, tasks_file=str(copy), runs=1)  # the frozen tasks, named again from a file
        self.assertEqual(json.loads((self.study / "study.json").read_text())["private_files"], sorted([str(note), str(copy)]))
        self.assertEqual(self.calls[-1]["private"][-3:-1], sorted([str(note), str(copy)]))

    def test_more_paths_can_be_named_that_no_session_may_read(self):
        # Another study of the same tasks, or a directory of task files, lies on no list the tool could know.
        other = self.base / "another study"
        other.mkdir()
        self.measure(private=[str(other)], runs=1)
        self.measure(self.smaller, runs=1)
        self.assertEqual({call["private"][-2] for call in self.calls}, {str(other)})

    def test_a_private_path_that_does_not_exist_is_refused(self):
        # A real run: a mistyped path was taken without a word and kept, and the other study stayed readable.
        missing = self.base / "another stuyd"
        with self.assertRaisesRegex(ValueError, "--private names a path that does not exist: " + re.escape(str(missing))
                                    + " .*put the path right, or leave it out"):
            self.measure(private=[str(self.original), str(missing)], runs=1)
        self.assertEqual((self.study.exists(), self.calls), (False, []))  # refused before anything is kept
        self.measure(runs=1)
        with self.assertRaisesRegex(ValueError, "--private names a path that does not exist"):
            self.measure(self.smaller, private=["no-such-directory"], runs=1)
        self.assertEqual(json.loads((self.study / "study.json").read_text())["private_files"], [])

    def test_the_checks_are_in_a_workspace_only_after_its_solver_finished(self):
        self.measure(runs=2)
        self.assertEqual([(call["role"], call["checks_present"]) for call in self.calls],
                         [("solver", False), ("judge", True)] * 2)
        solver = self.roles()[0]
        self.assertEqual(solver["payload"], {"type": "modify", "task": "Do change", "inputs": [".task-effort/inputs/input.txt"]})
        self.assertNotIn("Check change", json.dumps(solver["payload"]))


class DesignTests(StudyFixture):
    def test_an_examiner_designs_the_tasks_on_a_copy_of_the_first_side(self):
        result = self.measure(tasks=None, design=3, types=["modify", "understand"], scope_note="Only the parser.\n", runs=1)
        examiner = self.roles("examiner")
        self.assertEqual(len(examiner), 1)
        self.assertEqual(examiner[0]["payload"], {"tasks": 3, "task_types": ["understand", "modify"],
                                                  "scope_note": "Only the parser."})
        self.assertNotIn(str(self.study), examiner[0]["workspace"])
        self.assertTrue((self.study / "design/examiner/run.json").is_file())
        self.assertEqual([task["id"] for task in result["report"]["tasks"]], ["designed-0", "designed-1", "designed-2"])
        self.assertEqual(json.loads((self.study / "study.json").read_text())["design"],
                         {"source": "designed", "tasks": 3, "task_types": ["understand", "modify"],
                          "scope_note": "Only the parser."})
        self.assertEqual(result["report"]["cost"]["examiner_tokens"], 100)
        self.measure(self.smaller, runs=1)  # the second side is measured on the frozen tasks: no new design
        self.assertEqual(len(self.roles("examiner")), 1)

    def test_one_modify_task_is_designed_when_nothing_is_asked_for(self):
        self.measure(tasks=None, runs=1)
        self.assertEqual(self.roles("examiner")[0]["payload"], {"tasks": 1, "task_types": ["modify"], "scope_note": None})
        prompt = effort._design_prompt(["modify"], 1)
        self.assertIn("Design exactly 1 real repository-user tasks", prompt)
        for said in ("another copy of this project, which has the same public behavior",
                     "rely on the project's public behavior only", "there is no second variant", "scope_note"):
            self.assertIn(said, prompt)
        for gone in ("heldout", "held-out", "retained", "candidate", "capabilit"):
            self.assertNotIn(gone, prompt)

    def test_a_design_that_breaks_a_task_rule_is_refused_with_the_rule_and_designed_anew_when_asked_again(self):
        refused = {"schema_version": 2, "tasks": [{**tasks("bad")["tasks"][0], "prompt": "Run accept.py to check"}]}
        with patch.object(self, "agent", wraps=self.agent):
            original = self.agent

            def agent(role, *args, **named):
                receipt = original(role, *args, **named)
                if role == "examiner" and len(self.roles("examiner")) == 1:
                    receipt["result"] = refused
                    (Path(args[3]) / "run.json").write_text(json.dumps(receipt))
                return receipt
            with patch.object(effort.effort_runner, "run_agent", side_effect=agent):
                result = self.measure(tasks=None, runs=1)
                self.assertEqual([(stop["reason"], stop["task"]) for stop in result["stops"]], [("invalid_task_design", None)])
                self.assertIn("names a hidden acceptance check", result["stops"][0]["detail"])
                self.assertEqual(self.roles("solver"), [])
                self.assertEqual(len(list((self.study / "design").glob("examiner-refused-*"))), 1)
                self.assertEqual(self.measure(tasks=None, runs=1)["status"], "measured")
        self.assertEqual(len(self.roles("examiner")), 2)

    def test_an_examiner_that_could_not_run_is_run_once_more(self):
        seen = []
        original = self.agent

        def agent(role, *args, **named):
            receipt = original(role, *args, **named)
            if role == "examiner":
                seen.append(role)
                if len(seen) <= 2:
                    receipt.update(status="failed", result=None)
                    (Path(args[3]) / "run.json").write_text(json.dumps(receipt))
            return receipt
        with patch.object(effort.effort_runner, "run_agent", side_effect=agent):
            result = self.measure(tasks=None, runs=1)
            self.assertEqual([stop["reason"] for stop in result["stops"]], ["examiner_unavailable"])
            self.assertEqual(len(seen), 2)
            self.assertEqual(self.measure(tasks=None, runs=1)["status"], "measured")
        self.assertEqual(len(seen), 3)

    def test_what_is_asked_of_a_design_is_checked_before_anything_is_kept(self):
        for options, said in (({"design": 1, "types": ["modify", "execute"]}, "fewer than the 2 types"),
                              ({"design": 0}, "--design must be a whole number from 1 to 20"),
                              ({"types": ["refactor"]}, "task_types"), ({"scope_note": " "}, "scope note"),
                              ({"tasks": tasks(), "design": 2}, "--tasks gives the tasks")):
            with self.assertRaisesRegex(ValueError, said):
                self.measure(**{"tasks": None, **options})
        self.assertFalse((self.study / "study.json").exists())

    def test_the_schema_of_a_design_asks_for_the_tasks_of_a_study(self):
        schema = design_schema(["modify", "understand"], 3)
        task = schema["properties"]["tasks"]
        self.assertEqual((task["minItems"], task["maxItems"], schema["properties"]["schema_version"]["const"]), (3, 3, 2))
        self.assertEqual(set(task["items"]["properties"]), {"id", "type", "title", "prompt", "rubric", "fixtures", "checks"})
        self.assertEqual(task["items"]["properties"]["type"]["enum"], ["understand", "modify"])


class ReportTests(StudyFixture):
    def test_one_side_is_reported_by_itself_and_a_second_adds_the_ratio(self):
        result = self.measure(runs=4)
        self.assertEqual(result["report"]["comparisons"], [])
        self.assertIn("One side is measured", effort_study.render(result["report"]))
        result = self.measure(self.smaller, runs=4)
        comparison = result["report"]["comparisons"][0]
        self.assertEqual((comparison["first"], comparison["second"], comparison["excluded"]), ("original", "smaller", []))
        total = comparison["combined"]["total_tokens"]
        expected = ((610 * 620 * 630 * 640) / (1010 * 1020 * 1030 * 1040)) ** .25
        self.assertAlmostEqual(total["ratio"], expected)
        self.assertTrue(total["low"] < total["ratio"] < total["high"] < 1)
        self.assertEqual(total["reading"], "lower")
        alone = comparison["tasks"][0]["metrics"]["total_tokens"]  # one task is the whole
        self.assertEqual((alone["runs"], alone["reading"]), ([4, 4], "lower"))
        for key in ("ratio", "low", "high"):
            self.assertAlmostEqual(alone[key], total[key])
        self.assertEqual(comparison["runs_now"], [[4, 4], [4, 4]])
        self.assertEqual(set(comparison["runs_needed"]["runs"]), {"10", "20", "30"})
        text = effort_study.render(result["report"])
        self.assertIn("smaller ÷ original", text)
        self.assertRegex(text, r"total tokens +0\.61   95% interval 0\.59 – 0\.63   saves 39% \(interval 37% to 41%\)")
        self.assertIn("(now 4 and 4)", text)
        self.assertIn("Both sides were measured on the same day", text)
        self.assertEqual(json.loads((self.study / "report.json").read_text()), result["report"])

    def test_the_categories_of_a_run_weigh_into_the_primary_figure_and_other_weights_recompute_it(self):
        self.measure(runs=3)
        result = self.measure(self.smaller, runs=3)
        row = self.side(result, "original")["tasks"][0]["metrics"]
        # Run 1 of the original: 1010 tokens, of which 505 were read from the cache and 10 are output.
        first = 495 * 1 + 505 * .1 + 10 * 5
        self.assertAlmostEqual(row["weighted_tokens"]["geometric_mean"],
                               (first * (500 + 51 + 50) * (505 + 51.5 + 50)) ** (1 / 3))
        self.assertAlmostEqual(row["cached_input"]["geometric_mean"], (505 * 510 * 515) ** (1 / 3))
        self.assertEqual(row["cache_write"], {"runs": 3, "geometric_mean": None})  # none was written: no mean of zeros
        self.assertEqual(result["report"]["cost"]["categories"]["cached_input"],
                         sum((1000 + 10 * run) // 2 + (600 + 10 * run) // 2 + 100 for run in (1, 2, 3)))
        again = effort_study.report(self.study, weights={"cached_input": 1.0, "output": 1.0})
        self.assertEqual(again["weights"], {"uncached_input": 1.0, "cached_input": 1.0, "cache_write": 1.25, "output": 1.0})
        self.assertEqual(again["study_weights"]["output"], 5.0)  # the study's own stay
        self.assertAlmostEqual(self.side({"report": again}, "original")["tasks"][0]["metrics"]["weighted_tokens"]["geometric_mean"],
                               (1010 * 1020 * 1030) ** (1 / 3))
        self.assertEqual(again["comparisons"][0]["combined"]["weighted_tokens"]["ratio"],
                         again["comparisons"][0]["combined"]["total_tokens"]["ratio"])
        self.assertIn("Weights of this report (not the ones the study froze)", effort_study.render(again))
        self.assertEqual(len(self.roles()), 6)  # a report starts no agent

    def test_fewer_than_three_completed_runs_a_side_give_a_ratio_without_an_interval(self):
        self.measure(runs=2)
        result = self.measure(self.smaller, runs=3)
        total = result["report"]["comparisons"][0]["combined"]["total_tokens"]
        self.assertEqual((total["low"], total["high"], total["reading"]), (None, None, None))
        self.assertIsNotNone(total["ratio"])
        self.assertIn("too few runs for an interval (3 completed runs a side are needed)", effort_study.render(result["report"]))

    def test_several_tasks_are_reported_each_and_together(self):
        self.measure(tasks=tasks("a", "b"), runs=3)
        result = self.measure(self.smaller, runs=3)
        comparison = result["report"]["comparisons"][0]
        self.assertEqual([task["id"] for task in comparison["tasks"]], ["a", "b"])
        self.assertEqual(comparison["combined"]["total_tokens"]["tasks"], 2)
        text = effort_study.render(result["report"])
        self.assertIn("Suite: 2 tasks (modify)", text)
        self.assertIn("all 2 tasks, each with the same weight", text)
        self.assertIn("Task a (modify): Task a", text)

    def test_completion_rates_that_differ_and_sides_measured_apart_are_said(self):
        self.measure(runs=5)
        self.judge = lambda call: ({"result": {"status": "failed", "checks": [{"name": "accept", "passed": False, "evidence": "no"}]}}
                                   if Path(call["run_dir"]).parent.name in {"2", "3"} else {})
        result = self.measure(self.smaller, runs=5)
        self.assertEqual(result["report"]["comparisons"][0]["notes"], ["completion_rates_differ"])
        self.assertEqual(result["report"]["comparisons"][0]["completion_rates"], [1.0, .6])
        side = json.loads((self.study / "sides/original/side.json").read_text())
        side["sessions"][0].update(started="2020-01-01T00:00:00+00:00", finished="2020-01-01T01:00:00+00:00")
        (self.study / "sides/original/side.json").write_text(json.dumps(effort._seal(side)))
        report = effort_study.report(self.study)
        self.assertEqual(report["comparisons"][0]["notes"], ["completion_rates_differ", "measured_on_different_days"])
        self.assertIn("were measured on different days", effort_study.render(report))
        self.assertNotIn("on the same day", effort_study.render(report))

    def test_completion_rates_exactly_twenty_points_apart_are_said(self):
        # Review: 10 of 10 against 8 of 10 got no note (1.0 - 0.8 is 0.19999999999999996).
        self.measure(runs=10)
        self.judge = lambda call: FAILED if Path(call["run_dir"]).parent.name in {"4", "7"} else {}
        result = self.measure(self.smaller, runs=10)
        comparison = result["report"]["comparisons"][0]
        self.assertEqual((comparison["completion_rates"], comparison["notes"]), ([1.0, 0.8], ["completion_rates_differ"]))
        self.judge = lambda call: FAILED if Path(call["run_dir"]).parent.name == "4" else {}
        result = self.measure(self.smaller, label="nine", runs=10)
        self.assertEqual([(found["second"], found["notes"]) for found in result["report"]["comparisons"]],
                         [("smaller", ["completion_rates_differ"]), ("nine", [])])  # 10 of 10 against 9 of 10: no note

    def test_a_combined_line_says_when_it_rests_on_fewer_tasks_than_its_heading(self):
        # Review: with one run of one task of three at zero cached input, the cached-input line of
        # "all 3 tasks" rested on two.
        def solve(call):
            if call["original"] and call["run"] == 1 and call["payload"]["task"] == "Do a":
                return {"usage": {"status": "complete", "input_tokens": 1000, "output_tokens": 10,
                                  "cached_input_tokens": 0, "total_tokens": 1010}}
        self.solve = solve
        self.measure(tasks=tasks("a", "b", "c"), runs=3)
        result = self.measure(self.smaller, runs=3)
        combined = result["report"]["comparisons"][0]["combined"]
        self.assertEqual((combined["cached_input"]["tasks"], combined["total_tokens"]["tasks"]), (2, 3))
        text = effort_study.render(result["report"])
        self.assertRegex(text, r"all 3 tasks, each with the same weight\n    weighted tokens +0\.\d\d ")
        self.assertNotRegex(text, r"(weighted|total) tokens .*\(over ")
        self.assertRegex(text, r"    cached input +0\.\d\d .* \(over 2 of the 3 tasks\)\n")

    def test_a_completed_run_that_reports_no_token_is_in_no_figure_and_voids_no_side(self):
        # Review: one completed run with a usage of zero left its side without a geometric mean and the
        # comparison without any ratio.
        self.solve = lambda call: ({"usage": {"status": "complete", "input_tokens": 0, "output_tokens": 0,
                                              "cached_input_tokens": 0, "total_tokens": 0}} if call["run"] == 2 else {})
        result = self.measure(runs=4)
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["completed"], row["unmetered"], row["metrics"]["total_tokens"]["runs"]), (4, 1, 3))
        self.assertAlmostEqual(row["metrics"]["total_tokens"]["geometric_mean"], (1010 * 1030 * 1040) ** (1 / 3))
        self.assertIn("1 completed run without usable usage, in no token or time figure", effort_study.render(result["report"]))

    def test_a_small_difference_is_not_read_as_none(self):
        found = {"ratio": 0.996, "low": 0.993, "high": 0.999, "reading": "lower"}
        self.assertEqual(effort_study._reading(found), "1.00   95% interval 0.99 – 1.00   saves 0.4% (interval 0.1% to 0.7%)")
        found = {"ratio": 1.22, "low": 1.04, "high": 1.43, "reading": "higher"}
        self.assertEqual(effort_study._reading(found), "1.22   95% interval 1.04 – 1.43   costs 22% more (interval 4% to 43%)")

    def test_a_report_of_no_study_is_refused(self):
        with self.assertRaisesRegex(ValueError, "No task-effort study in"):
            effort_study.report(self.study)


REFUSED = {"command_count": 2, "successful_commands": 0, "failed_commands": 2, "commands_complete": True, "commands": [
    {"id": "1", "exit_code": 1, "command": "/usr/bin/sh -c pwd"}, {"id": "2", "exit_code": 1, "command": "/usr/bin/sh -c ls"}]}


# What the record of a session holds when its sandbox could not start any command (a real run).
DENIED = "bwrap: execvp /home/someone/.codex/packages/standalone/bin/codex: Permission denied\n"
EVENTS = [{"type": "thread.started", "thread_id": "t"},
          {"type": "item.completed", "item": {"id": "item_1", "type": "command_execution", "command": "/usr/bin/sh -c pwd",
                                               "aggregated_output": DENIED, "exit_code": 1, "status": "failed"}},
          {"type": "item.completed", "item": {"id": "item_2", "type": "command_execution", "command": "/usr/bin/sh -c ls",
                                               "aggregated_output": DENIED, "exit_code": 1, "status": "failed"}}]


# A judge that reached no decision, and a judge's record without one run of the check through the launcher.
UNDECIDED = {"result": {"status": "blocked", "blocker": "data",
                        "reason": "Cannot establish that existing test files were left untouched."}}
NO_RUN = {"command_count": 1, "successful_commands": 1, "commands_complete": True, "commands": [
    {"id": "look", "exit_code": 0, "command": "ls"}]}


class NoVerdictTests(StudyFixture):
    """Real measurements: a session its environment kept from working, a check that could not
    start and a judge that reached no decision each closed a side after one run, with a sentence
    that blamed the task. None of them is a verdict on the task."""

    def test_a_solver_its_environment_kept_from_working_is_no_verdict_and_stops_the_command(self):
        # The sandbox refused every command of the session; the solver answered blocked, configuration.
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "configuration",
                                              "summary": "The sandbox denied execution of the command runner."},
                                   "commands": REFUSED, "events": EVENTS}
        result = self.measure(runs=3)
        stop = result["stops"][0]
        self.assertEqual((result["status"], len(result["stops"]), stop["task"], stop["reason"], stop["run_reason"]),
                         ("incomplete", 1, None, "environment", "solver_blocked_configuration"))
        # The sentence names what a person needs to find the cause: the session's own words, what its
        # first refused command returned, where the rest is, and what such a refusal means.
        for said in ("could not work in its environment", "no verdict on the task", "the task stays open on this side",
                     "The solver said: The sandbox denied execution of the command runner.",
                     "Its first command that failed returned: bwrap: execvp /home/someone/.codex/packages/standalone/bin/"
                     "codex: Permission denied.", "solver/stdout.ndjson",
                     "the session's sandbox keeps it from a program it needs",
                     'the document\'s section "What the built-in runner needs"'):
            self.assertIn(said, stop["detail"])
        self.assertNotIn("design is at fault", stop["detail"])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"], row["stopped"]), (0, 0, 1, None))
        self.assertEqual(len(self.roles()), 1)
        self.solve = lambda call: {}  # the environment put right: the side is open and takes its runs
        result = self.measure(runs=3)
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((result["status"], row["attempts"], row["completed"], row["no_verdict"]), ("measured", 3, 3, 1))

    def test_a_solver_none_of_whose_commands_succeeded_says_nothing_of_the_task(self):
        # It may answer "completed" all the same; without a pass that is its environment, not the task.
        self.solve = lambda call: {"commands": REFUSED}
        self.judge = lambda call: FAILED
        result = self.measure(runs=3)
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("environment", "solver_commands_refused")])
        self.assertNotIn("first command that failed returned", result["stops"][0]["detail"])  # a record without output
        self.assertEqual(self.side(result, "original")["tasks"][0]["stopped"], None)
        self.judge = lambda call: {}  # a run that passes although its recorded commands failed is a measurement
        self.assertEqual(self.measure(runs=2)["status"], "measured")

    def test_a_task_the_solver_calls_unsupported_was_not_completed(self):
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "unsupported", "summary": "No such command."}}
        result = self.measure(runs=3)
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("first_run_not_completed", "task_unsupported")])
        self.assertIn("The solver said: No such command.", result["stops"][0]["detail"])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["stopped"]), (1, 0, "task_unsupported"))

    def test_an_examiner_none_of_whose_commands_succeeded_designs_nothing(self):
        # It never saw a file of the copy, designed from what the model knows, and its design was frozen.
        self.design = lambda call: {"commands": REFUSED, "events": EVENTS}
        result = self.measure(tasks=None, runs=1)
        self.assertEqual([(stop["task"], stop["reason"]) for stop in result["stops"]], [(None, "environment")])
        for said in ("designed the tasks without reading the copy: the design is not taken",
                     "Its first command that failed returned: bwrap: execvp /home/someone/.codex/packages/standalone/bin/"
                     "codex: Permission denied.", "the session's sandbox keeps it from a program it needs"):
            self.assertIn(said, result["stops"][0]["detail"])
        self.assertFalse((self.study / "suite.json").exists())
        self.assertEqual((len(list((self.study / "design").glob("examiner-refused-*"))), self.roles()), (1, []))
        self.design = lambda call: {}
        self.assertEqual(self.measure(tasks=None, runs=1)["status"], "measured")

    def test_a_judge_that_reaches_no_decision_and_left_no_run_of_the_check_gives_no_verdict(self):
        # The judge blocked because it could not tell whether tests were untouched, and its record holds no
        # run of the check through the launcher: nothing decides, and nothing is closed.
        self.judge = lambda call: {**UNDECIDED, "commands": NO_RUN}
        result = self.measure(runs=3)
        stop = result["stops"][0]
        self.assertEqual((stop["task"], stop["reason"], stop["run_reason"]), ("change", "no_verdict", "grader_blocked_data"))
        self.assertIn("The grader said: Cannot establish that existing test files were left untouched.", stop["detail"])
        self.assertIn("the task stays open on this side", stop["detail"])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["no_verdict"], row["stopped"]), (0, 1, None))
        self.judge = lambda call: {}
        result = self.measure(runs=3)
        self.assertEqual((result["status"], sorted(call["run"] for call in self.roles())), ("measured", [1, 2, 3, 4]))

    def test_a_judge_that_answers_blocked_is_overruled_by_the_launcher_run_on_its_record(self):
        # The second review: every other judge of a side answered "blocked" after its launcher run had
        # failed; each such run was made again, and the side read 4 / 4 with a saving. The run decides.
        self.judge = lambda call: {**UNDECIDED, "exit": 1} if call["run"] % 2 == 0 else UNDECIDED
        result = self.measure(runs=4, concurrency=1)
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((result["status"], row["completed"], row["attempts"], row["no_verdict"]), ("measured", 2, 4, 0))
        self.assertEqual((row["not_completed_reasons"], len(self.roles())), (["acceptance_checks_failed"], 4))
        # A check the launcher could not start (its exit code says so) decides nothing.
        self.judge = lambda call: {**UNDECIDED, "exit": 78}
        result = self.measure(self.smaller, runs=4)
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("no_verdict", "grader_blocked_data")])

    def test_runs_without_a_verdict_are_counted_for_each_task_and_kept_from_one_command_to_the_next(self):
        # The second review: the three runs were counted across tasks and forgotten by the next command, so
        # every "run the command again" paid three more sessions for the same task: twelve after four
        # commands, and nothing said so.
        self.judge = lambda call: ({"result": {"status": "blocked", "blocker": "configuration", "reason": "No module named 'pkg'"},
                                    "commands": NO_RUN} if call["run"] != 1 else {})
        result = self.measure(runs=10, concurrency=1)
        stop = result["stops"][0]
        self.assertEqual((len(result["stops"]), stop["task"], stop["reason"], stop["run_reason"], len(self.roles())),
                         (1, "change", "no_verdicts", "grader_blocked_configuration", 4))
        for said in ("Task change gave no verdict in 3 runs in a row on original (grader_blocked_configuration), so it "
                     "is not run again there", "The grader said: No module named 'pkg'", "runs/change/4",
                     "the other tasks go on", "run the command again with --retry-no-verdict"):
            self.assertIn(said, stop["detail"])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (1, 1, 3))
        # The same command again starts nothing: what the saved records say holds the task.
        result = self.measure(runs=10, concurrency=1)
        self.assertEqual(([stop["reason"] for stop in result["stops"]], len(self.roles())), (["no_verdicts"], 4))
        # Once it is put right the person says so, and the task goes on to its runs.
        result = self.measure(runs=10, concurrency=1, retry_no_verdict=True)
        self.assertEqual(([stop["reason"] for stop in result["stops"]], len(self.roles())), (["no_verdicts"], 7))
        self.assertIn("gave no verdict in 6 runs in a row", result["stops"][0]["detail"])
        self.judge = lambda call: {}
        self.assertEqual(self.measure(runs=10)["stops"][0]["reason"], "no_verdicts")  # still held without the word
        result = self.measure(runs=10, retry_no_verdict=True)
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((result["status"], row["attempts"], row["completed"], row["no_verdict"]), ("measured", 10, 10, 6))

    def test_a_stop_names_the_retry_whenever_its_command_leaves_the_task_held(self):
        # The last real runs: after --retry-no-verdict, a command whose runs again gave no verdict said "Run the
        # command again to replace them" (or "to repeat it"), and the plain command it sent the person to started
        # nothing: the task was held again. Fewer than three runs were missing when the retry was given.
        undecided = {"result": {"status": "blocked", "blocker": "data", "reason": "undecided"}, "commands": NO_RUN}

        def commands(runs, *retries):
            """What each command of a row leaves: the reason of its one stop, whether its sentence names
            the retry or a plain command, and how many solver sessions there are by then."""
            found = []
            for retry in retries:
                result = self.measure(runs=runs, concurrency=1, retry_no_verdict=retry)
                (stop,) = result["stops"]
                found.append((stop["reason"], "--retry-no-verdict" in stop["detail"],
                              "Run the command again to" in stop["detail"], len(self.roles())))
            return found
        # A task with a verdict in its first run and none after it, three runs asked for.
        self.judge = lambda call: undecided if call["run"] != 1 else {}
        self.assertEqual(commands(3, False, False, False, True, False), [
            ("no_verdict", False, True, 3),   # V n n: a plain command goes on
            ("no_verdicts", True, False, 4),  # V n n n: held
            ("no_verdicts", True, False, 4),  # held: no session
            ("no_verdicts", True, False, 6),  # the retry: the two runs that were missing, again without a verdict
            ("no_verdicts", True, False, 6)])  # as that stop said: held, no session
        self.assertIn("gave no verdict in 5 runs in a row", self.measure(runs=3)["stops"][0]["detail"])
        # A task with no verdict at all, the commonest form: one run a command.
        self.study, before = self.base / "study-none", len(self.roles())
        self.judge = lambda call: undecided
        said = []
        real = self.measure

        def measure(*args, **named):
            result = real(*args, **named)
            said.append(result["stops"][0]["detail"])
            return result
        self.measure = measure
        self.assertEqual([(reason, retry, plain, sessions - before) for reason, retry, plain, sessions in
                          commands(2, False, False, False, False, True, False)], [
            ("no_verdict", False, True, 1), ("no_verdict", False, True, 2), ("no_verdicts", True, False, 3),
            ("no_verdicts", True, False, 3), ("no_verdicts", True, False, 4), ("no_verdicts", True, False, 4)])
        # A sentence counts what happened: the second run without a verdict is not called the first.
        self.assertIn("The first run of task change on original gave no verdict (grader_blocked_data)", said[0])
        self.assertIn("Task change has had 2 runs on original and none with a verdict (the last: grader_blocked_data)", said[1])
        self.assertIn("Run the command again to repeat it; after 3 in a row the task is held.", said[1])
        self.assertNotIn("The first run", said[1] + said[4])
        self.assertIn("gave no verdict in 4 runs in a row", said[4])

    def test_a_task_without_verdicts_does_not_keep_the_tasks_behind_it_from_their_runs(self):
        # The second review: with the task that gives no verdict first in the suite, the healthy task behind
        # it got no further run in three commands (nine sessions on the other), and with five tasks without a
        # verdict the last two had no first run after two commands.
        self.judge = lambda call: ({"result": {"status": "blocked", "blocker": "data", "reason": "undecided"}, "commands": NO_RUN}
                                   if Path(call["run_dir"]).parents[1].name == "first" and call["run"] != 1 else {})
        result = self.measure(tasks=tasks("first", "second"), runs=4, concurrency=1)
        rows = {row["id"]: (row["completed"], row["attempts"], row["no_verdict"]) for row in self.side(result, "original")["tasks"]}
        self.assertEqual(rows, {"first": (1, 1, 3), "second": (4, 4, 0)})
        self.assertEqual([(stop["task"], stop["reason"]) for stop in result["stops"]], [("first", "no_verdicts")])
        # With several at a time no more runs of a task are under way than would reach its limit.
        self.judge = lambda call: {"result": {"status": "blocked", "blocker": "data", "reason": "undecided"}, "commands": NO_RUN}
        for count in (1, 2, 3, 3):
            result = self.measure(self.smaller, runs=4, concurrency=4)
            self.assertEqual([row["no_verdict"] for row in self.side(result, "smaller")["tasks"]], [count] * 2)
        self.assertEqual([(stop["task"], stop["reason"]) for stop in result["stops"]],
                         [("first", "no_verdicts"), ("second", "no_verdicts")])

    def test_the_judge_is_told_how_a_check_is_run_and_what_it_can_import(self):
        # A real run: 13 of 16 judges first imported the package their own way, which fails where it lies under
        # src (nothing is installed), some tried the launcher on a probe, and grading cost more than solving.
        text = effort._judge_prompt(tasks()["tasks"][0], {})
        for said in ("python -I -B .task-effort/runner/acceptance.py CHECK.py",
                     "it starts the check in Python's isolated mode, which leaves PYTHONPATH and the current directory out",
                     "the workspace root and, where the project has one, its src directory",
                     "The project is installed in no interpreter of the workspace.",
                     "never a blocker and never a fault of the solution",
                     "that run is the evidence of where imports resolve, and no further probe is needed for it",
                     "sys.path[:0] = ['.', 'src']", "never install the project for it",
                     "The launcher takes the frozen checks under .task-effort/checks and no other file"):
            self.assertIn(said, text)
        # The examiner is told the same of the launcher, in its own words.
        designed = effort._design_prompt(["modify"], 1)
        self.assertIn("the launcher puts the workspace root and, where the project has one, its src directory on the import path",
                      designed)
        self.assertEqual(json.loads(text.rsplit("\n", 1)[1])["acceptance_runner"], ".task-effort/runner/acceptance.py")

    def test_the_judge_is_told_what_the_solver_changed_and_that_the_tests_were_put_back(self):
        (self.original / "tests").mkdir()
        (self.original / "tests/test_core.py").write_text("assert True\n")

        def solve(call):
            Path(call["workspace"], "tests/test_core.py").write_text("assert False\n")
            Path(call["workspace"], "new.py").write_text("x = 1\n")
        self.solve = solve
        self.measure(runs=1)
        judge = self.roles("judge")[0]
        self.assertEqual((judge["payload"]["changed_files"], judge["payload"]["changed_files_complete"],
                          judge["payload"]["tests_restored"]), (["core.py", "new.py"], True, ["tests/test_core.py"]))
        text = effort._judge_prompt(tasks()["tasks"][0], {}, {"changed_files": ["core.py"]})
        self.assertIn("changed_files names every file that differs from before the solver ran", text)
        self.assertIn("do not block or fail a run because you cannot establish it", text)
        self.assertEqual(json.loads(text.rsplit("\n", 1)[1])["changed_files"], ["core.py"])

    def test_a_declared_artifact_that_is_a_directory_is_named_in_the_record(self):
        # A real run: the record said invalid_task_evidence and not which reference or artifact, nor why.
        def solve(call):
            Path(call["workspace"], "out").mkdir()
            return {"result": {"artifacts": ["core.py", "out"]}}
        self.solve = solve
        result = self.measure(runs=2)
        record = json.loads((self.study / "sides/original/runs/change/1/record.json").read_text())
        self.assertEqual((record["reason"], record["detail"]),
                         ("invalid_task_evidence", "A declared artifact is a directory, and an artifact is a file: out"))
        self.assertIn("(invalid_task_evidence), so it is not run again there", result["stops"][0]["detail"])
        self.assertIn("A declared artifact is a directory, and an artifact is a file: out", result["stops"][0]["detail"])


# The check, the right solution and two wrong ones of the second review's probe of a biased study.
EMIT_CHECK = "from feature import emit\nassert emit(3) == '3'\nassert emit(None) == ''\n"
EMIT = "def emit(value):\n    return '' if value is None else str(value)\n"
EMIT_WRONG = "def emit(value):\n    return str(value)\n"  # emit(None) == 'None': the check's second assertion fails
EMIT_RAISES = "def emit(value):\n    return '' + value\n"  # emit(3) raises TypeError: no assertion fails
# The module the document's example task is about, before the task is done.
CLIENT = """class Result:
    def __init__(self, failed, value=None):
        self.failed, self.value = failed, value


class Client:
    def __init__(self, transport):
        self.transport = transport

    def get(self, path):
        try:
            return Result(False, self.transport(path))
        except TimeoutError:
            return Result(True)
"""


def adapter(settings):
    """The command line of nanolize's Claude role adapter with its settings file."""
    return [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", str(settings), "{result_path}",
            "{schema_path}"]


class SecondReviewTests(StudyFixture):
    """The second review of the tool: what its probes showed, each as a test."""

    def emit_tasks(self):
        value = tasks("emit")
        value["tasks"][0]["checks"] = [{"path": "accept.py", "content": EMIT_CHECK}]
        return value

    def two_sides(self, wrong, **options):
        """Four runs a side; on the second side the solutions of runs 2 and 4 are ``wrong`` (a change of the solver's
        call, or of the judge's). The result of the second side's command."""
        self.solve = lambda call: {"files": {"feature.py": EMIT}}
        self.measure(runs=4, tasks=self.emit_tasks(), **options)
        self.solve, self.judge = wrong
        return self.measure(self.smaller, runs=4)

    def test_a_wrong_solution_counts_against_its_side_however_the_check_or_the_grader_ends(self):
        # Probe p02: on the second side every other solution was wrong. Where the wrong solution failed an
        # assertion the side read 2 / 4. Where it made the check raise a TypeError, where a judging agent
        # answered "blocked" after its launcher run had failed, and where the solver itself gave up with
        # "blocked, resource", each such run was made again: 7 sessions, "4 / 4", completion rates 1.0 and 1.0,
        # "saves 35% (interval 31% to 39%)" and no note.
        right = {"files": {"feature.py": EMIT}}
        every_other = lambda bad: lambda call: bad if call["run"] % 2 == 0 else right
        blocked_judge = lambda call: ({"result": {"status": "blocked", "blocker": "configuration",
                                                   "reason": "The check could not be run to a result"}, "exit": 1}
                                      if call["run"] % 2 == 0 and not call["original"] else {})
        gave_up = {"result": {"status": "blocked", "blocker": "resource", "summary": "I could not finish this."}}
        cases = (("an assertion fails", True, (every_other({"files": {"feature.py": EMIT_WRONG}}), lambda call: {}),
                  "acceptance_checks_failed"),
                 ("the check raises a TypeError", True, (every_other({"files": {"feature.py": EMIT_RAISES}}), lambda call: {}),
                  "acceptance_checks_failed"),
                 ("the judge answers blocked after its launcher run failed", False, (lambda call: right, blocked_judge),
                  "acceptance_checks_failed"),
                 ("the solver gives up", False, (every_other(gave_up), lambda call: {}), "solver_gave_up"))
        for number, (name, program, wrong, word) in enumerate(cases):
            with self.subTest(case=name):
                self.study, self.program, self.judge = self.base / ("study-%d" % number), program, lambda call: {}
                before = len(self.roles())
                result = self.two_sides(wrong, **({"check_python": sys.executable} if program else {}))
                row = self.side(result, "smaller")["tasks"][0]
                self.assertEqual((result["status"], row["completed"], row["attempts"], row["no_verdict"]), ("measured", 2, 4, 0))
                self.assertEqual((row["not_completed_reasons"], len(self.roles()) - before), ([word], 8))
                found = result["report"]["comparisons"][0]
                self.assertEqual((found["completion_rates"], found["no_verdict_runs"]), ([1.0, 0.5], [0, 0]))
                self.assertIn("completion_rates_differ", found["notes"])
                self.assertRegex(effort_study.render(result["report"]), r"smaller +2 / 4 ")

    def test_the_documents_own_example_check_fails_every_wrong_solution(self):
        # Probe p08: the example task of the document ("Your own tasks") and its check, graded by a program.
        # Of three wrong solutions two were "no verdict": the one that does not take the setting (TypeError)
        # and the one that lets the timeout out (the launcher said "Acceptance check rejected").
        text = (Path(__file__).resolve().parents[1] / "docs/task-effort.md").read_text(encoding="utf-8")
        suite = json.loads(re.search(r"```json\n(\{\n  \"schema_version\": 2,.*?\n\})\n```", text, re.S).group(1))
        self.assertEqual([task["id"] for task in suite["tasks"]], ["retry-on-timeout"])
        takes = CLIENT.replace("def __init__(self, transport):\n        self.transport = transport",
                               "def __init__(self, transport, retries=0):\n        self.transport, self.retries = transport, retries")
        right = takes.replace(
            "        try:\n            return Result(False, self.transport(path))\n        except TimeoutError:\n"
            "            return Result(True)\n",
            "        for _ in range(self.retries + 1):\n            try:\n                return Result(False, self.transport(path))\n"
            "            except TimeoutError:\n                pass\n        return Result(True)\n")
        self.assertNotEqual(right, takes)
        lets_out = right.replace("        return Result(True)\n", "        raise TimeoutError('gave up after %d tries' % (self.retries + 1))\n")
        (self.original / "client.py").write_text(CLIENT)
        self.program = True
        for number, (name, solution, ended) in enumerate((
                ("a right solution", right, [("completed", "independent_checks_passed")] * 2),
                ("the setting is taken and nothing is sent again", takes, [("not_completed", "acceptance_checks_failed")]),
                ("no retries setting at all", CLIENT + "\n# looked at it, changed nothing that matters\n",
                 [("not_completed", "acceptance_checks_failed")]),
                ("retries, then lets the timeout out", lets_out, [("not_completed", "acceptance_checks_failed")]))):
            with self.subTest(solution=name):
                self.study = self.base / ("study-%d" % number)
                self.solve = lambda call, solution=solution: {"files": {"client.py": solution}}
                result = self.measure(runs=2, tasks=suite, check_python=sys.executable)
                runs = self.study / "sides/original/runs/retry-on-timeout"
                records = [json.loads((runs / name / "record.json").read_text()) for name in sorted(os.listdir(runs))]
                self.assertEqual([(effort_study.outcome(record), effort_study.reason(record)) for record in records], ended)
                row = self.side(result, "original")["tasks"][0]
                self.assertEqual((row["completed"], row["attempts"], row["no_verdict"]),
                                 (2, 2, 0) if len(ended) == 2 else (0, 1, 0))
        said = records[0]["judge"]["result"]["checks"][0]["evidence"]
        self.assertEqual(said, "Frozen check ended on TimeoutError (gave up after 3 tries) before its assertions held")

    def test_a_check_that_runs_out_of_time_counts_against_the_solution(self):
        # A wrong solution that never returns: the check's code started, so its end is the solution's.
        self.program = True
        self.solve = lambda call: {"files": {"feature.py": "def emit(value):\n    while True:\n        pass\n"}}
        result = self.measure(runs=2, tasks=self.emit_tasks(), check_python=sys.executable, judge_timeout=1)
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("first_run_not_completed", "acceptance_checks_failed")])
        self.assertIn("Frozen check ran out of time (1 second) before its assertions held", result["stops"][0]["detail"])

    def test_a_solver_that_gives_up_is_not_completed_and_its_stop_quotes_no_refused_command(self):
        # Probes p01 and p06: a solver that answered blocked (resource) after commands that ran, one test of
        # which failed, was "no verdict" and stopped the command as an environment that refuses every command,
        # with that test's output quoted as "Its first command that failed returned".
        ran = {"command_count": 3, "successful_commands": 2, "failed_commands": 1, "commands_complete": True, "commands": [
            {"id": "1", "exit_code": 0, "command": "ls"}, {"id": "2", "exit_code": 1, "command": "python -m pytest"},
            {"id": "3", "exit_code": 0, "command": "cat core.py"}]}
        events = [{"type": "item.completed", "item": {"id": "2", "type": "command_execution", "command": "python -m pytest",
                                                       "aggregated_output": "FAILED tests/test_core.py::test_value", "exit_code": 1}}]
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "resource",
                                              "summary": "I ran out of ideas \x1b[2Jand stop here."},
                                   "commands": ran, "events": events}
        result = self.measure(runs=3)
        stop = result["stops"][0]
        self.assertEqual((len(result["stops"]), stop["task"], stop["reason"], stop["run_reason"]),
                         (1, "change", "first_run_not_completed", "solver_gave_up"))
        # A control sequence of a session is not sent to the terminal as it is.
        self.assertIn("The solver said: I ran out of ideas  [2Jand stop here.", stop["detail"])
        for absent in ("first command that failed", "sandbox", "environment", "\x1b"):
            self.assertNotIn(absent, stop["detail"])
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"], row["stopped"]), (1, 0, 0, "solver_gave_up"))

    def test_a_design_is_taken_only_from_a_session_whose_record_shows_that_it_could_read_the_copy(self):
        # Probe p04: an examiner that ran no command, or one that failed, designed blind and its design was
        # frozen; and with a runner that reports shell commands only (the Claude adapter) an examiner that
        # read with a file tool and whose two shell commands failed (pytest is not installed, grep found
        # nothing) had its design refused as an environment that refuses every command.
        file = self.base / "claude.json"
        file.write_text("{}")
        nothing = {"command_count": 0, "successful_commands": 0, "failed_commands": 0, "commands_complete": True, "commands": []}
        one = {"command_count": 1, "successful_commands": 0, "failed_commands": 1, "commands_complete": True, "commands": [
            {"id": "1", "exit_code": 1, "command": "cat core.py"}]}
        read = [{"type": "nanolize.tool", "schema_version": 1, "tool": "Read", "ok": True}]
        for number, (name, runner, change, stops) in enumerate((
                ("the adapter: nothing on record", adapter(file), {"commands": nothing}, ["design_without_reading"]),
                ("the adapter: one command, failed", adapter(file), {"commands": one}, ["environment"]),
                ("the adapter: a file tool that worked, two commands that failed", adapter(file),
                 {"commands": REFUSED, "events": read}, []),
                ("the adapter: a file tool that worked, no command", adapter(file), {"commands": nothing, "events": read}, []),
                ("a runner of one's own: one command, failed", RUNNER, {"commands": one}, ["environment"]),
                ("a runner of one's own that reports no command", RUNNER, {"commands": nothing}, []))):
            with self.subTest(case=name):
                self.study, self.design = self.base / ("study-%d" % number), lambda call, change=change: change
                result = self.measure(tasks=None, runs=1, model="one", runner_argv=runner)
                self.assertEqual([stop["reason"] for stop in result["stops"]], stops)
                self.assertEqual((self.study / "suite.json").exists(), not stops)
        self.assertEqual([effort_study._records_work({"runner_argv": argv}) for argv in (
            None, ["codex", "exec", "--sandbox", "workspace-write"], adapter(file), RUNNER)], [True, True, True, False])

    def test_a_session_that_worked_with_file_tools_is_not_taken_for_one_the_sandbox_refused(self):
        # Probe p04, part 4: with the Claude adapter a solver that did its work with file tools, whose two
        # shell commands failed and whose solution failed an assertion, was "no verdict (solver_commands_refused)".
        file = self.base / "claude.json"
        file.write_text("{}")
        self.solve = lambda call: {"commands": REFUSED, "events": [
            {"type": "nanolize.tool", "schema_version": 1, "tool": "Read", "ok": True},
            {"type": "nanolize.tool", "schema_version": 1, "tool": "Write", "ok": True}]}
        self.judge = lambda call: FAILED
        result = self.measure(runs=2, model="one", runner_argv=adapter(file))
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("first_run_not_completed", "acceptance_checks_failed")])
        record = json.loads((self.study / "sides/original/runs/change/1/record.json").read_text())
        self.assertEqual(record["tools"], {"solver": {"calls": 2, "succeeded": 2}})

    def test_the_command_that_is_refused_for_the_lock_removes_nothing_of_the_one_that_runs(self):
        # Probes race1 and race2: two first commands started at one moment both found the study directory
        # missing; the one that lost the lock then removed the directory, with the lock, under the one that
        # was freezing its copy into it, and a third command was admitted beside the first.
        real_locked, real_side, events, results = effort_study._locked, effort_study._side, {}, {}
        for name in ("first in its snapshot", "second refused"):
            events[name] = threading.Event()

        def first():
            results["first"] = self.measure(runs=1)

        def locked(directory, made=()):
            if threading.current_thread().name == "second":
                # The second command has made the directory. Before it asks for the lock, the first takes it.
                results["made by the second"] = bool(made) and made[0] == directory
                threading.Thread(target=first, name="first").start()
                self.assertTrue(events["first in its snapshot"].wait(20))
            return real_locked(directory, made)

        def side(*args, **named):
            if threading.current_thread().name == "first":
                events["first in its snapshot"].set()
                self.assertTrue(events["second refused"].wait(20))  # the second command is refused meanwhile
            return real_side(*args, **named)

        def second():
            try:
                self.measure(runs=1)
            except ValueError as error:
                results["second"] = str(error)
            results["left by the second"] = (self.study.is_dir(), (self.study / ".lock").is_file())
            events["second refused"].set()
        with patch.object(effort_study, "_locked", side_effect=locked), patch.object(effort_study, "_side", side_effect=side):
            thread = threading.Thread(target=second, name="second")
            thread.start()
            thread.join(60)
            for other in threading.enumerate():
                if other.name == "first":
                    other.join(60)
        self.assertEqual((results["made by the second"], results["left by the second"]), (True, (True, True)))
        self.assertIn("Another measurement of this study is running", results["second"])
        self.assertEqual(results["first"]["status"], "measured")
        self.assertTrue((self.study / ".lock").is_file())
        usage = json.loads((self.study / "usage.json").read_text())
        self.assertEqual(sorted(call["role"] for call in usage["calls"].values()), ["judge", "solver"])
        # A command that is refused by a rule, and made the directory, still leaves nothing behind.
        other = self.base / "another-study"
        with self.assertRaisesRegex(ValueError, "No model is pinned"):
            effort_study.measure(self.original, other, runner_argv=RUNNER, tasks=tasks(), allow_execution=True)
        self.assertFalse(other.exists())
        # One that did not make it leaves it as it found it.
        other.mkdir()
        (other / "notes.txt").write_text("mine")
        with self.assertRaisesRegex(ValueError, "No model is pinned"):
            effort_study.measure(self.original, other, runner_argv=RUNNER, tasks=tasks(), allow_execution=True)
        self.assertEqual(sorted(os.listdir(other)), ["notes.txt"])

    def test_a_tasks_file_a_scope_note_or_a_private_path_inside_the_copy_is_refused(self):
        # Probe p07, part c: a tasks file inside the measured copy was put on the denied list and copied into
        # every workspace with the snapshot: the solver's workspace held the hidden check.
        (self.original / "tasks.json").write_text(json.dumps(tasks()))
        (self.original / "notes").mkdir()
        (self.original / "notes/scope.txt").write_text("Only the reader.")
        for options, said in (
                ({"tasks_file": str(self.original / "tasks.json")},
                 "--tasks names a path inside the copy to measure .*original/tasks.json.: a run copies the repository, so "
                 "every session would find it in its own workspace, the hidden checks with it. Keep it outside the copy"),
                ({"tasks": None, "scope_note": "Only the reader.", "scope_note_file": str(self.original / "notes/scope.txt")},
                 "--scope-note names a path inside the copy to measure"),
                ({"private": [str(self.original / "notes")]}, "--private names a path inside the copy to measure")):
            with self.assertRaisesRegex(ValueError, said):
                self.measure(runs=1, **options)
        self.assertEqual((self.study.exists(), self.calls), (False, []))
        # The copy itself, or a directory that holds it, may be named: nothing of it is copied anywhere.
        (self.original / "tasks.json").unlink()
        self.assertEqual(self.measure(runs=1, private=[str(self.original), str(self.base)])["status"], "measured")
        # A file an earlier command named and the second copy holds: the same.
        self.study = self.base / "study-2"
        (self.smaller / "tasks.json").write_text(json.dumps(tasks()))
        self.measure(runs=1, tasks_file=str(self.smaller / "tasks.json"))
        with self.assertRaisesRegex(ValueError, "A path this study keeps from its sessions lies inside the copy to measure .*"
                                                "smaller/tasks.json.*Take it out of the copy .* and run the command again, "
                                                "or measure a copy that does not hold it"):
            self.measure(self.smaller, runs=1)
        # The last real runs: the sentence said "Move it out of the copy", and with the file moved out the same
        # command was refused with the same sentence. What a run would copy is what lies at the path now.
        (self.smaller / "tasks.json").rename(self.base / "tasks-moved.json")
        self.assertEqual(self.measure(self.smaller, runs=1)["status"], "measured")
        self.assertFalse((self.study / "sides/smaller/source/tasks.json").exists())
        # A path inside a copy the study has measured cannot be named afterwards: that side's snapshot holds it.
        with self.assertRaisesRegex(ValueError, "lies inside a copy this study has measured .*original/core.py, in side "
                                                "original.: the side's snapshot holds it"):
            self.measure(self.smaller, runs=1, private=[str(self.original / "core.py")])

    def test_the_adapters_settings_file_is_named_once_written_out_and_by_an_absolute_path(self):
        # Probe p20, part B: with a relative path the study froze the digest of the file beside the command
        # while the adapter, started in the session's workspace, read a file of the measured copy (another
        # model, no sandbox) or none ("The agent could not run twice in a row"). A shortened option was
        # digested as nothing, and of two the study digested the first and the adapter read the last.
        file = self.base / "claude.json"
        file.write_text("{}")
        (self.original / "claude.json").write_text('{"sandbox": "none"}')
        base = adapter(file)
        for argv, said in (
                ([*base[:5], "claude.json", *base[6:]], "named by a path that is not absolute \\(claude.json\\): the adapter is "
                 "started in each session's workspace and would read another file there, or none. Name it by its absolute path"),
                ([*base[:4], "--settings=claude.json", *base[6:]], "named by a path that is not absolute"),
                ([*base[:4], "--setting", str(file), *base[6:]], "with a shortened option \\(--setting\\): write it out"),
                ([*base[:4], "--set=" + str(file), *base[6:]], "with a shortened option \\(--set\\)"),
                ([*base[:6], "--settings=" + str(file), *base[6:]], "more than once \\(--settings\\)")):
            with self.subTest(argv=argv[4:6]):
                with self.assertRaisesRegex(ValueError, said):
                    self.measure(model="one", runner_argv=argv, runs=1)
        self.assertEqual((self.study.exists(), self.calls), (False, []))
        for argv in (base, [*base[:4], "--settings=" + str(file), *base[6:]], ["env", "X=1", *base]):
            self.assertEqual(study_settings({"model": "one", "runner_argv": argv})["runner_settings_sha256"],
                             hashlib.sha256(b"{}").hexdigest())

    def test_a_check_interpreter_given_by_a_relative_path_is_kept_by_the_place_it_names(self):
        # Probe p07, part a: `--check-python py/bin/python3` named a program from where the command stood
        # and nothing in a run's workspace: the grading ended with an error, the run was made again from its
        # solver (two sessions paid), and the stop said "The agent could not run twice in a row".
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(self.base / "py")], check=True)
        self.program = True
        self.solve = lambda call: {"files": {"feature.py": EMIT}}
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.base)
        result = self.measure(runs=1, tasks=self.emit_tasks(), check_python="py/bin/python3")
        self.assertEqual((result["status"], len(self.roles())), ("measured", 1), result["stops"])
        study = json.loads((self.study / "study.json").read_text())
        self.assertEqual(study["settings"]["check_runner_argv"][0], str(self.base / "py/bin/python3"))
        os.chdir(before)  # the same study from another directory: the path names the same program
        self.assertEqual(self.measure(self.smaller, runs=1)["status"], "measured")
        with self.assertRaisesRegex(ValueError, "--check-python names no program that can be run: py/bin/python3"):
            self.measure(self.smaller, runs=2, check_python="py/bin/python3")

    def test_an_interpreter_of_the_checks_that_cannot_start_gives_no_verdict(self):
        # An interpreter that ends before the launcher's first line (a link to a Python outside its own
        # installation) exits like a check that failed. The program that grades reads the launcher's own
        # words, not the exit code: the check's code never started, which says nothing of the solution.
        (self.base / "py/bin").mkdir(parents=True)
        os.symlink(sys.executable, self.base / "py/bin/python3")
        self.program = True
        self.solve = lambda call: {"files": {"feature.py": EMIT}}
        result = self.measure(runs=2, tasks=self.emit_tasks(), check_python=str(self.base / "py/bin/python3"))
        if result["status"] == "measured":
            self.skipTest("this Python starts through a link outside its installation")
        self.assertEqual(([(stop["reason"], stop["run_reason"]) for stop in result["stops"]], len(self.roles())),
                         ([("no_verdict", "grader_blocked_configuration")], 1))

    def test_a_program_that_grades_and_ends_with_an_error_is_no_agent_that_could_not_run(self):
        # The same probe: the solver's session was run a second time for an error of the checks' program.
        self.judge = lambda call: {"status": "failed"}
        result = self.measure(runs=2, check_python=sys.executable)
        self.assertEqual(([(stop["reason"], stop["run_reason"]) for stop in result["stops"]], len(self.roles())),
                         ([("no_verdict", "judge_execution_unavailable")], 1))

    def test_a_study_made_before_the_settings_file_was_digested_is_refused_for_what_is_the_case(self):
        # Probe old1: such a study was refused with "the settings file of the runner's adapter changed
        # since", which it had not: the study holds no digest of it.
        file = self.base / "claude.json"
        file.write_text("{}")
        self.measure(model="one", runner_argv=adapter(file), runs=1)
        path = self.study / "study.json"
        study = json.loads(path.read_text())
        del study["settings"]["runner_settings_sha256"]
        path.write_text(json.dumps(effort._seal(study)))
        with self.assertRaisesRegex(ValueError, "this study was made by an earlier version of the tool, which kept no digest "
                                                "of the settings file of the runner's adapter: whether the file still has "
                                                "the content its runs were made under cannot be told\\. Runs under"):
            self.measure(self.smaller, runs=1)

    def test_a_run_that_is_set_aside_with_replaced_settings_leaves_no_workspace(self):
        # Probe p08b of the first review's set: after an interrupted run, the command that replaced the
        # model set the run aside and left its workspace behind.
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        ended = process_identity(process.pid)
        process.kill()
        process.wait()

        def killed(role, workspace, prompt, schema, run_dir, **named):
            # What a measurement that is killed leaves of the call that was running: its request, its lease
            # and its events, no receipt, and the workspace.
            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True)
            (run_dir / "request.json").write_text(json.dumps({"schema_version": 1, "invocation_id": "abandoned", "role": role,
                "synthetic": True, "max_output_bytes": 1 << 20, "settings": {"model_pinned": True}}))
            (run_dir / "processes.json").write_text(json.dumps({"invocation_id": "abandoned", "supervisor": ended,
                                                                "processes": [ended]}))
            (run_dir / "stdout.ndjson").write_text(json.dumps({"type": "turn.started"}) + "\n")
            raise KeyboardInterrupt
        with patch.object(effort.effort_runner, "run_agent", side_effect=killed):
            with self.assertRaises(KeyboardInterrupt):
                self.measure(runs=1)
        workspaces = self.base / "cache/nanolize/task-workspaces"
        self.assertEqual(len(list(workspaces.iterdir())), 1)
        self.solve = lambda call: {}
        result = self.measure(runs=1, model="another-model")
        self.assertEqual((result["status"], result["settings_replaced"], list(workspaces.iterdir())), ("measured", ["model"], []))

    def test_the_report_names_the_runs_without_a_verdict_beside_the_rate_and_in_the_comparison(self):
        # The second review: a side that lost runs that way read "4 / 4" with no note.
        self.measure(runs=2)
        self.judge = lambda call: {**UNDECIDED, "commands": NO_RUN} if call["run"] == 2 else {}
        self.measure(self.smaller, runs=2, concurrency=1)
        self.judge = lambda call: {}
        result = self.measure(self.smaller, runs=2)
        found = result["report"]["comparisons"][0]
        self.assertEqual((found["no_verdict_runs"], "no_verdict_runs_differ" in found["notes"],
                          [side["no_verdict"] for side in result["report"]["sides"]]), ([0, 1], True, [0, 1]))
        text = effort_study.render(result["report"])
        self.assertRegex(text, r"smaller +2 / 2  \+1 no verdict ")
        self.assertIn("  Runs without a verdict, in no figure: original 0, smaller 1.", text)
        self.assertIn("  Note: The two sides differ in their runs without a verdict, which are in no rate and no token "
                      "figure: see why those runs gave none before reading the comparison.", text)


class ThirdReviewTests(StudyFixture):
    """The third review of the tool: what its probes showed, each as a test."""

    def stand_in_codex(self):
        """A program named codex first on PATH, for the built-in runner: no session of a test starts it."""
        (self.base / "bin").mkdir(exist_ok=True)
        program = self.base / "bin/codex"
        program.write_text("#!/bin/sh\necho codex-cli 0.0.0\n")
        program.chmod(0o755)
        self.enterContext(patch.dict(os.environ, {"PATH": str(self.base / "bin") + os.pathsep + os.environ["PATH"]}))

    def test_a_path_the_codex_profile_cannot_deny_is_refused_where_the_profile_confines_the_sessions(self):
        # Probe a04b: the permission profile of a Codex session reads a path as a pattern. A private directory
        # named with a bracket, a star, a question mark, a tab or a line break was read under the real sandbox
        # with nothing said, and with "[2026-11-20] run" no command of a session started at all.
        self.stand_in_codex()
        odd = {"runs [v2]": "an opening bracket, a closing bracket", "what?": "a question mark", "star*": "a star",
               "tab\there": "a tab", "line\nbreak": "a line break", "cr\rhere": "a carriage return"}
        (self.base / "tasks.json").write_text(json.dumps(tasks()))
        for number, (name, said) in enumerate(odd.items()):
            place = self.base / name
            place.mkdir()
            (place / "copy").mkdir()
            (place / "copy/core.py").write_text("VALUE = 1\n")
            (place / "tasks.json").write_text(json.dumps(tasks()))
            for what, options in (("the study", {"study": place / "study"}), ("the copy", {"copy": place / "copy"}),
                                  ("the tasks file", {"tasks_file": str(place / "tasks.json")}),
                                  ("a private path", {"private": [str(place)]})):
                with self.subTest(name=name, what=what):
                    self.study = options.pop("study", self.base / ("study-%d" % number))
                    copy, before = options.pop("copy", self.original), len(self.calls)
                    with self.assertRaisesRegex(ValueError, "holds " + re.escape(said) + ": the permission profile that keeps "
                                                "a Codex session from a path reads it as a pattern and cannot deny such a "
                                                "path, so every session could read it. Move or rename it"):
                        self.measure(copy, runner_argv=None, runs=1, **options)
                    self.assertEqual((self.study.exists(), len(self.calls)), (False, before))  # before anything is kept
            # A Codex command of one's own that nanolize confines: the same profile, the same refusal.
            self.study = self.base / ("study-%d" % number)
            with self.assertRaisesRegex(ValueError, "cannot deny such a path"):
                self.measure(runner_argv=["codex", "exec", "--sandbox", "workspace-write"], runs=1, private=[str(place)])
            # A runner of one's own is not confined by nanolize, and its adapters hide such a path in their sandbox.
            file = self.base / "claude.json"
            file.write_text("{}")
            for runner in (RUNNER, adapter(file)):
                self.study = self.base / ("study-%d-%d" % (number, len(runner)))
                self.assertEqual(self.measure(model="one", runner_argv=runner, runs=1, private=[str(place)])["status"], "measured")
        # The directory of the workspaces is denied too.
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.base / "cache [x]")}):
            self.study = self.base / "study-base"
            with self.assertRaisesRegex(ValueError, re.escape("cache [x]/nanolize/task-workspaces (the directory of the "
                                                              "workspaces, in the cache directory) holds an opening bracket")):
                self.measure(runner_argv=None, runs=1)
        # Plain paths under the built-in runner are measured.
        self.study = self.base / "study-plain"
        self.assertEqual(self.measure(runner_argv=None, runs=1)["status"], "measured")

    def test_the_accounts_places_that_the_profile_is_handed_are_held_to_the_same_rule(self):
        # The re-check: the refusal looked at the study's own paths. With HOME, TMPDIR, CODEX_HOME or the real
        # place of the cache directory holding one of the characters, the profile did not deny the account's
        # keys, Codex's login and saved sessions or the shared temporary directories, and the tool said nothing.
        self.stand_in_codex()
        places = {"home": self.base / "ho[me]", "codex": self.base / "co[dex]", "temporary": self.base / "t?mp",
                  "cache": self.base / "real[cache]"}
        for place in places.values():
            place.mkdir()
        (places["home"] / ".ssh").mkdir()
        (places["codex"] / "sessions").mkdir()
        os.symlink(places["cache"], self.base / "cache-link")  # a plain name that leads to the other place
        for number, (changed, said) in enumerate((
                ({"HOME": str(places["home"])}, "ho[me]/.codex/sessions (where the coding agents keep their saved sessions, "
                                                "in the home directory, CODEX_HOME or CLAUDE_CONFIG_DIR) holds an opening "
                                                "bracket, a closing bracket"),
                ({"CODEX_HOME": str(places["codex"])}, "co[dex]/sessions (where the coding agents keep their saved "
                                                       "sessions, in the home directory, CODEX_HOME or CLAUDE_CONFIG_DIR) "
                                                       "holds an opening bracket, a closing bracket"),
                ({"TMPDIR": str(places["temporary"])}, "t?mp (a temporary directory the account's sessions share, TMPDIR) "
                                                       "holds a question mark"),
                ({"XDG_CACHE_HOME": str(self.base / "cache-link")},
                 "real[cache]/nanolize/task-workspaces (the directory of the workspaces, in the cache directory; where "
                 "its links lead) holds an opening bracket, a closing bracket"))):
            with self.subTest(changed=list(changed)):
                self.study, before = self.base / ("study-%d" % number), len(self.calls)
                # (The machine's own temporary directories hold this test's files, and one inside another is
                # covered by the outer one: the account's own is looked at alone here.)
                with patch.dict(os.environ, changed), patch.object(tempfile, "tempdir", None), \
                        patch.object(confinement, "TEMPORARY", ()):
                    with self.assertRaisesRegex(ValueError, re.escape(said) + ": the permission profile that keeps a Codex "
                                                "session from a path .* Move or rename it, or have what names it point "
                                                "elsewhere while you measure"):
                        self.measure(runner_argv=None, runs=1)
                    self.assertEqual((self.study.exists(), len(self.calls)), (False, before))
                    # A runner of one's own is not confined by the tool: nothing of this is its matter.
                    self.study = self.base / ("study-own-%d" % number)
                    self.assertEqual(self.measure(runs=1)["status"], "measured")
        # The account's logins and keys, where the saved sessions are not what is found first.
        with patch.dict(os.environ, {"HOME": str(places["home"])}), patch.object(codex_boundary, "session_stores", return_value=[]):
            self.study = self.base / "study-logins"
            with self.assertRaisesRegex(ValueError, re.escape("ho[me]/.ssh (where the account keeps its logins and keys, in "
                                                              "the home directory or CODEX_HOME) holds an opening bracket")):
                self.measure(runner_argv=None, runs=1)

    def test_what_a_solutions_own_code_does_to_the_workspace_while_a_program_runs_the_checks(self):
        # The re-check: two parts of the rule that no test held, and one way that was left. A check that ran
        # and did not pass stays a failure whatever the solution's own code changed, left or closed in the
        # workspace meanwhile; a wrong solution that closed .task-effort while its check ran was sealed
        # "no verdict (task_inventory_unavailable)".
        self.program = True
        value = tasks("emit")
        value["tasks"][0]["checks"] = [{"path": "accept.py", "content": EMIT_CHECK}]
        cases = (("writes a source file", "open('extra.py', 'w').write('X = 1\\n')\n"),
                 ("rewrites a file of the copy", "open('core.py', 'a').write('# changed\\n')\n"),
                 ("leaves a pipe", "import os\nos.mkfifo('pipe')\n"),
                 ("leaves a link out of the workspace", "import os\nos.symlink('/usr', 'libs')\n"),
                 ("closes the control directory", "import os\nos.chmod('.task-effort', 0)\n"))
        for number, (name, does) in enumerate(cases):
            with self.subTest(solution=name):
                # Wrong: the check's second assertion fails. Not completed, and the stop quotes the failed check.
                self.study = self.base / ("study-wrong-%d" % number)
                self.solve = lambda call, does=does: {"files": {"feature.py": does + EMIT_WRONG}}
                result = self.measure(runs=2, tasks=value, check_python=sys.executable)
                self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                                 [("first_run_not_completed", "acceptance_checks_failed")])
                self.assertIn("Frozen assertion check failed", result["stops"][0]["detail"])
                self.assertNotIn("After grading", result["stops"][0]["detail"])
                # Right: the check passes, and what the code did is said for what it is.
                self.study = self.base / ("study-right-%d" % number)
                self.solve = lambda call, does=does: {"files": {"feature.py": does + EMIT}}
                self.measure(runs=1, tasks=value, check_python=sys.executable)
                record = json.loads((self.study / "sides/original/runs/emit/1/record.json").read_text())
                self.assertEqual((record["status"], record["reason"]), {
                    "closes the control directory": ("failed", "workspace_leftover")}.get(
                        name, ("unverified", "judge_changed_solution")))
                if name == "closes the control directory":
                    self.assertIn("after grading .task-effort cannot be looked at as the directory the tool made: its "
                                  "permissions were taken away, or it was replaced, while the checks ran", record["detail"])
                elif name.startswith("leaves"):
                    self.assertIn("After grading the workspace cannot be taken stock of", record["detail"])
        self.assertEqual(list((self.base / "cache/nanolize/task-workspaces").iterdir()), [])  # no workspace stays

    def test_a_check_interpreter_given_by_a_bare_name_is_kept_as_the_program_path_names(self):
        # Probe refusals 9b: `--check-python python3` was kept as the word. The second side, started with
        # another python3 first on PATH, was accepted and graded by that program: the program that decides
        # every verdict had no fingerprint.
        for name in ("one", "two"):
            (self.base / name).mkdir()
            os.symlink(sys.executable, self.base / name / "python3")
        rest = os.environ["PATH"]
        with patch.dict(os.environ, {"PATH": str(self.base / "one") + os.pathsep + rest}):
            self.assertEqual(self.measure(runs=1, check_python="python3")["status"], "measured")
            study = json.loads((self.study / "study.json").read_text())
            self.assertEqual(study["settings"]["check_runner_argv"][0], str(self.base / "one/python3"))
            self.assertEqual(self.measure(self.smaller, runs=1, check_python="python3")["status"], "measured")  # the same
        with patch.dict(os.environ, {"PATH": str(self.base / "two") + os.pathsep + rest}):
            # The last real runs: the sentence named neither program, and its only advice was a new study,
            # although the person had typed the word the study was made with.
            with self.assertRaisesRegex(ValueError, "differs in --check-python\\. The study runs its checks with "
                                        + re.escape(str(self.base / "one/python3")) + ", and this command's --check-python "
                                        "names " + re.escape(str(self.base / "two/python3")) + " \\(a bare name is looked up on "
                                        "PATH and a path that is not absolute from the directory the command runs in; "
                                        "another path to the same program differs too\\)\\. Leave --check-python out to go "
                                        "on with the study's interpreter, or name it by that path\\. Runs under other "
                                        "settings cannot be compared"):
                self.measure(self.smaller, runs=2, check_python="python3")
            # The kept path, named as it is, is the study's own interpreter.
            self.assertEqual(self.measure(self.smaller, runs=2, check_python=str(self.base / "one/python3"))["status"],
                             "measured")
            self.assertEqual(self.measure(self.smaller, runs=3)["status"], "measured")  # left out: the study's own
        with self.assertRaisesRegex(ValueError, "--check-python names no program that can be run: python3.99"):
            self.measure(self.smaller, runs=4, check_python="python3.99")
        # A study whose runs a judging agent grades says so when a command names an interpreter.
        self.study = self.base / "study-judged"
        self.measure(runs=1)
        with self.assertRaisesRegex(ValueError, "differs in --check-python\\. The study has its runs graded by a judging "
                                                "agent, and this command's --check-python names .* Leave --check-python "
                                                "out to go on with the study's judging agent\\."):
            self.measure(runs=2, check_python=sys.executable)
        # An interpreter of the workspace a run makes is named as it was.
        self.study = self.base / "study-worktree"
        self.measure(runs=1, check_python="{worktree}/.venv/bin/python")
        study = json.loads((self.study / "study.json").read_text())
        self.assertEqual(study["settings"]["check_runner_argv"][0], "{worktree}/.venv/bin/python")

    def test_text_of_a_design_or_a_task_file_is_printed_without_its_control_characters(self):
        # Probe sentences: "... this one is not: a\x1b[2J\x1b]0;owned\x07b" reached the terminal as it was.
        from nanolize.effort_schema import task_suite
        owned = tasks("ok")["tasks"][0]
        owned["id"] = "a\x1b[2J\x1b]0;owned\x07b"
        with self.assertRaises(ValueError) as refused:
            task_suite({"schema_version": 2, "tasks": [owned]})
        self.assertIn("this one is not: a [2J ]0;owned b", str(refused.exception))
        self.assertTrue(str(refused.exception).isprintable())
        self.design = lambda call: {"result": {"schema_version": 2, "tasks": [owned]}}
        result = self.measure(tasks=None, runs=1)
        stop = result["stops"][0]
        self.assertEqual((stop["reason"], stop["detail"].isprintable()), ("invalid_task_design", True))
        self.assertIn("this one is not: a [2J ]0;owned b", stop["detail"])

    def test_a_solution_that_hides_the_launchers_start_has_still_failed_the_check(self):
        # Probe ends B9, B10: a wrong solution that removed what the launcher keeps of the start of a check
        # made the launcher leave like one that could not start it, and the run was sealed without a verdict
        # although the program that grades had read that the check started and did not pass.
        self.program = True
        value = tasks("emit")
        value["tasks"][0]["checks"] = [{"path": "accept.py", "content": EMIT_CHECK}]
        self.solve = lambda call: {"files": {"feature.py": "import os\nimport sys\nos.unlink(sys.orig_argv[-1])\n" + EMIT_WRONG}}
        result = self.measure(runs=2, tasks=value, check_python=sys.executable)
        self.assertEqual([(stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("first_run_not_completed", "acceptance_checks_failed")])
        record = json.loads((self.study / "sides/original/runs/emit/1/record.json").read_text())
        self.assertEqual(record["judge"]["command_evidence"]["commands"][0]["exit_code"], 78)  # as if it never started

    def test_a_refused_first_command_takes_back_the_directories_it_made_above_the_study(self):
        # The last real runs: a refused `--study "runs [v2]/study"` left no study directory, as documented, and
        # the directory above it, which the same command had made, stayed behind, empty.
        refused = lambda study: effort_study.measure(self.original, study, runner_argv=RUNNER, tasks=tasks(), allow_execution=True)
        with self.assertRaisesRegex(ValueError, "No model is pinned"):
            refused(self.base / "made/by/this/command/study")
        self.assertFalse((self.base / "made").exists())
        # A directory that was there before stays, whatever lies in it.
        (self.base / "there").mkdir()
        with self.assertRaisesRegex(ValueError, "No model is pinned"):
            refused(self.base / "there/new/study")
        self.assertEqual(os.listdir(self.base / "there"), [])
        # A directory this command made that is no longer empty stays, and so does what lies above it.
        above = self.base / "a"
        (above / "b/study").mkdir(parents=True)
        (above / "b/other.txt").write_text("someone else's")
        effort_study._withdraw([above / "b/study", above / "b", above])
        self.assertEqual((sorted(os.listdir(above)), os.listdir(above / "b")), (["b"], ["other.txt"]))
        # A study that is started keeps what was made for it.
        self.study = self.base / "kept/above/study"
        self.assertEqual((self.measure(runs=1)["status"], (self.study / "study.json").is_file()), ("measured", True))

    def test_an_empty_private_path_is_refused(self):
        # Probe refusals 10d: `--private ""` denied the directory the command ran in without a word.
        for value in ("", "  "):
            with self.assertRaisesRegex(ValueError, "--private names an empty path: name the path to keep from the "
                                                    "sessions, or leave the option out"):
                self.measure(private=[str(self.base / "tasks"), value], runs=1)
        self.assertEqual((self.study.exists(), self.calls), (False, []))


class BudgetCountTests(StudyFixture):
    def test_checks_a_program_runs_are_not_stopped_by_a_reached_budget(self):
        # A real run: at the budget's edge the token-free checks of solver sessions that had finished
        # were cancelled, and those sessions were paid for again.
        self.solve = lambda call: {"usage": {"status": "complete", "input_tokens": 4990, "output_tokens": 10,
                                             "cached_input_tokens": 0, "total_tokens": 5000}}
        result = self.measure(runs=3, check_python=sys.executable, max_total_tokens=4000)
        record = json.loads((self.study / "sides/original/runs/change/1/record.json").read_text())
        self.assertEqual((record["status"], record["complete"]), ("passed", True))  # graded, although the budget was passed
        self.assertEqual(([stop["reason"] for stop in result["stops"]], len(self.roles())), (["budget_short"], 1))
        self.assertEqual(self.side(result, "original")["tasks"][0]["completed"], 1)

    def test_what_the_budget_counts_for_a_call_without_usage_is_said_beside_what_was_spent(self):
        # A real run: "Spent 863,764 (budget 900,000)" stood beside "0 of the budget of 900,000 are left".
        seen = []

        def solve(call):
            seen.append(call["run"])
            if seen.count(2) == 1 and call["run"] == 2:  # stopped without reporting: counted as the largest solver call
                return {"status": "cancelled", "usage": {"status": "unavailable", "input_tokens": None, "output_tokens": None,
                                                         "cached_input_tokens": None, "total_tokens": None}}
        self.solve = solve
        result = self.measure(runs=3, concurrency=1)
        cost = result["report"]["cost"]
        self.assertEqual((result["status"], cost["total_tokens"], cost["calls_without_usage"]), ("measured", 3360, 1))
        self.assertEqual(cost["counted_tokens"], 3360 + 1030)
        self.assertIn("Spent: design 0, solving 3,060, grading 300, together 3,360 tokens (budget 6M)\n"
                      "The budget counts 4,390: 1 call ended without reporting its usage and is counted as the largest "
                      "call of its role.", effort_study.render(result["report"]))
        stop = self.measure(runs=4, max_total_tokens=4400)["stops"][0]
        self.assertEqual((stop["reason"], stop["remaining_tokens"]), ("budget_short", 10))
        self.assertIn("The one run still to do is expected to use about 1,130 tokens", stop["detail"])
        self.assertIn("and 10 of the budget of 4,400 are left (4,390 count against it: 3,360 that calls reported, and 1,030 "
                      "for calls that ended without reporting their usage, each counted as the largest call of its role)",
                      stop["detail"])
        self.assertIn("Raise --max-total-tokens to at least 5,520 ", stop["detail"])


class FreezingTests(StudyFixture):
    """What a study holds still, and from when: its tasks once it has them, its comparability
    settings from its first run with a verdict."""

    def test_tasks_that_were_never_frozen_give_way_to_other_task_options(self):
        # Review: after a design that failed the tool advised --tasks, and then refused it.
        self.design = lambda call: {"status": "failed"}
        result = self.measure(tasks=None, design=2, runs=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["examiner_unavailable"])
        self.assertIn("or give your own tasks with --tasks", result["stops"][0]["detail"])
        text = effort_study.render(result["report"])
        self.assertIn("Nothing is measured yet.", text)
        self.assertNotIn("One side is measured", text)
        result = self.measure(tasks=tasks("own"), runs=1)
        self.assertEqual((result["status"], [task["id"] for task in result["report"]["tasks"]]), ("measured", ["own"]))
        self.assertEqual(json.loads((self.study / "study.json").read_text())["design"], {"source": "supplied"})
        self.assertEqual(result["report"]["cost"]["calls"], 4)  # the examiner's two calls stay in the usage record
        with self.assertRaisesRegex(ValueError, "This study's tasks are frozen"):  # frozen now
            self.measure(self.smaller, tasks=None, design=2, runs=1)

    def test_another_design_may_be_asked_for_while_none_is_frozen(self):
        self.design = lambda call: {"status": "failed"}
        self.measure(tasks=None, design=2, runs=1)
        self.design = lambda call: {}
        result = self.measure(tasks=None, design=1, types=["execute"], runs=1)
        self.assertEqual([(task["id"], task["type"]) for task in result["report"]["tasks"]], [("designed-0", "execute")])

    def test_settings_under_which_no_run_has_a_verdict_give_way_to_others(self):
        # Review: a mistyped model froze the study although no session ran under it, and the corrected
        # command was sent to another study directory.
        self.solve = lambda call: {"status": "failed"}
        result = self.measure(model="mistyped-model", runs=2, concurrency=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["agent_unavailable"])
        self.solve = lambda call: {}
        result = self.measure(model="right-model", runs=2, concurrency=1)
        self.assertEqual((result["status"], result["settings_replaced"]), ("measured", ["model"]))
        self.assertEqual(json.loads((self.study / "study.json").read_text())["settings"]["model"], "right-model")
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["no_verdict"]), (2, 2, 0))
        # What was begun under the earlier settings is set aside and stays paid for.
        runs = self.study / "sides/original/runs/change"
        self.assertEqual(sorted(path.name.split("-")[0] for path in runs.iterdir()), ["1", "1", "1", "2"])
        self.assertEqual(result["report"]["cost"]["calls"], 6)
        self.assertEqual({call["config"]["model"] for call in self.calls[-4:]}, {"right-model"})
        # Its first run with a verdict froze them.
        again = self.measure(runs=2)
        self.assertEqual((again["status"], again["settings_replaced"]), ("measured", []))
        with self.assertRaisesRegex(ValueError, "frozen by its first run with a verdict, and this command differs in --model"):
            self.measure(self.smaller, model="mistyped-model")

    def test_a_program_that_is_not_there_is_refused_before_anything_is_kept(self):
        # Review: a runner that is not on PATH was frozen and "ended failed"; a missing --check-python
        # interpreter cost a design and a solver session and was blamed on the task.
        with self.assertRaisesRegex(ValueError, "runner's program is not found on PATH: no-such-program-xyz"):
            self.measure(runner_argv=["no-such-program-xyz", "{result_path}", "{schema_path}"])
        with self.assertRaisesRegex(ValueError, "--check-python names no program that can be run: /no/such/python3"):
            self.measure(check_python="/no/such/python3")
        self.assertFalse(self.study.exists())
        self.assertEqual(self.calls, [])
        # An interpreter of the workspace a run makes cannot be looked for now.
        self.assertEqual(self.measure(check_python="{worktree}/.venv/bin/python", runs=1)["status"], "measured")

    def test_the_settings_file_of_an_adapter_is_part_of_what_is_frozen(self):
        # Review: nanolize's Claude adapter takes the model, the effort and the sandbox from its settings
        # file at every call, so a second side under another model was neither refused nor noted.
        file = self.base / "claude.json"
        file.write_text('{"model": "one"}')
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", str(file), "{result_path}",
                   "{schema_path}"]
        first = study_settings({"model": "one", "runner_argv": adapter})
        self.assertEqual(first["runner_settings_sha256"], hashlib.sha256(b'{"model": "one"}').hexdigest())
        self.assertEqual(self.measure(model="one", runner_argv=adapter, runs=1)["status"], "measured")
        file.write_text('{"model": "another", "sandbox": "none"}')
        self.assertNotEqual(study_settings({"model": "one", "runner_argv": adapter})["settings_sha256"], first["settings_sha256"])
        with self.assertRaisesRegex(ValueError, "the settings file of the runner's adapter changed since"):
            self.measure(self.smaller, runs=1)
        file.write_text('{"model": "one"}')
        self.assertEqual(self.measure(self.smaller, runs=1)["status"], "measured")
        # A real run: with another difference beside it the sentence named a field of study.json
        # ("differs in --model, runner_settings_sha256"), which is no option and in no document.
        file.write_text('{"model": "another"}')
        with self.assertRaisesRegex(ValueError, "differs in --model, the content of the settings file the runner's "
                                                "command names\\. Runs under"):
            self.measure(self.smaller, model="another", runner_argv=adapter, runs=1)
        elsewhere = self.base / "claude-2.json"
        elsewhere.write_text('{"model": "one", "sandbox": "none"}')
        with self.assertRaisesRegex(ValueError, "differs in --runner-argv, the content of the settings file the "
                                                "runner's command names\\. Runs under"):
            self.measure(self.smaller, model="one", runner_argv=[*adapter[:5], str(elsewhere), *adapter[6:]], runs=1)
        file.unlink()
        with self.assertRaisesRegex(ValueError, "settings file of the runner's adapter cannot be read"):
            self.measure(self.smaller, runs=2)
        # Another runner's --settings is its own affair, and so is one that names no file that way.
        self.assertIsNone(study_settings({"model": "m", "runner_argv": [sys.executable, "-B", "x.py", "--settings", "none"]})[
            "runner_settings_sha256"])
        self.assertEqual(study_settings({"model": "m", "runner_argv": [
            sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings=" + str(self.base / "tasks.json")]}
            if (self.base / "tasks.json").write_text("{}") else {})["runner_settings_sha256"], hashlib.sha256(b"{}").hexdigest())

    def test_no_setting_a_command_can_differ_in_is_named_by_its_field(self):
        # Every setting that is compared has an option or words of its own in the refusal.
        from nanolize.effort_schema import STUDY_SETTINGS
        for key in (*STUDY_SETTINGS, "runner_executable", "runner_settings_sha256"):
            self.assertNotIn("_", effort_study._CALLED[key], key)

    def test_a_settings_file_that_changes_while_a_measurement_runs_stops_it(self):
        # A real run: the file's digest was compared once, when the command started, while the adapter reads
        # the file at every call. Two of three runs were made under "effort": "low" and sealed as measured
        # under the frozen settings; with the file put back afterwards nothing in the study showed it.
        file = self.base / "claude.json"
        file.write_text('{"effort": "high"}')
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", str(file), "{result_path}",
                   "{schema_path}"]

        def solve(call):
            if call["run"] == 2:
                file.write_text('{"effort": "low"}')  # while the solver's session of run 2 is under way
        self.solve = solve
        result = self.measure(model="one", runner_argv=adapter, runs=3, concurrency=1)
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]), ("incomplete", ["settings_changed"]))
        self.assertRegex(result["stops"][0]["detail"], "^The settings file of the runner's adapter changed while the study "
                         "measured: .* The run that was under way is not sealed and no further one starts; the runs "
                         "sealed before stay\\. Put the file back as it was and run the command again")
        # Run 1 stays as it was sealed. Run 2 is open: its solver's session is paid for and counted, it was
        # not graded, and it is no measurement. No run 3 was started.
        self.assertEqual([(call["role"], call["run"]) for call in self.calls], [("solver", 1), ("judge", 1), ("solver", 2)])
        runs = self.study / "sides/original/runs/change"
        self.assertEqual(sorted(path.name for path in runs.iterdir()), ["1", "2"])
        self.assertEqual((json.loads((runs / "1/record.json").read_text())["complete"],
                          json.loads((runs / "2/record.json").read_text())["complete"]), (True, False))
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["open"]), (1, 1, 1))
        self.assertEqual(result["report"]["cost"]["sessions"], 3)
        # While the file is changed the next command is refused, as between any two commands.
        with self.assertRaisesRegex(ValueError, "the settings file of the runner's adapter changed since"):
            self.measure(runs=3)
        # With the file as it was, the open run is made again and the measurement goes on to its end.
        file.write_text('{"effort": "high"}')
        self.solve = lambda call: {}
        result = self.measure(runs=3, concurrency=1)
        self.assertEqual((result["status"], result["stops"]), ("measured", []))
        row = self.side(result, "original")["tasks"][0]
        self.assertEqual((row["attempts"], row["completed"], row["open"]), (3, 3, 0))
        self.assertEqual(len([path for path in runs.iterdir() if path.name.startswith("2-interrupted-")]), 1)

    def test_a_settings_file_that_changed_between_two_sessions_starts_no_session(self):
        # Changed after the solver's session ended and before the judge's would start: the judge is not started
        # (it would run under the changed file), and the run is not sealed. A file that cannot be read is the same.
        file = self.base / "claude.json"
        file.write_text('{"effort": "high"}')
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", str(file), "{result_path}",
                   "{schema_path}"]
        self.assertEqual(self.measure(model="one", runner_argv=adapter, runs=1)["status"], "measured")
        real, seen = effort._save_changes, []

        def after_the_solver(*args, **named):
            seen.append(file.unlink())
            return real(*args, **named)
        with patch.object(effort, "_save_changes", side_effect=after_the_solver):
            result = self.measure(runs=2)
        self.assertEqual((len(seen), [stop["reason"] for stop in result["stops"]]), (1, ["settings_changed"]))
        self.assertRegex(result["stops"][0]["detail"], "^The settings file of the runner's adapter cannot be read")
        self.assertEqual([(call["role"], call["run"]) for call in self.calls][2:], [("solver", 2)])
        self.assertFalse(json.loads((self.study / "sides/original/runs/change/2/record.json").read_text())["complete"])
        # A runner that is no adapter of nanolize has no such file: nothing is compared, nothing stops.
        self.assertIsNone(effort._held_settings({"runner_settings_sha256": None, "runner_argv": RUNNER}))

    def test_a_file_whose_name_is_no_utf8_is_named_in_the_refusal(self):
        # Review: such a copy was refused with a codec's sentence that named no file.
        try:
            with open(os.path.join(os.fsencode(str(self.original)), b"caf\xe9.py"), "w") as stream:
                stream.write("x = 1\n")
        except OSError:
            self.skipTest("this file system takes no such name")
        with self.assertRaisesRegex(ValueError, "A file's name is not UTF-8 and cannot be recorded in a snapshot: "
                                                "caf.*py. Rename the file or take it out of the copy"):
            self.measure()
        self.assertFalse(self.study.exists())


class CommandLineTests(StudyFixture):
    def run_cli(self, *argv):
        if (argv[0] == "task-effort-measure" and "--runner-argv" not in argv and "--allow-execution" in argv
                and not (self.study / "study.json").exists()):
            argv += ("--runner-argv", json.dumps(RUNNER))  # the built-in runner needs codex on PATH
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def write_tasks(self, value=None):
        (self.base / "tasks.json").write_text(json.dumps(tasks() if value is None else value))
        return str(self.base / "tasks.json")

    def test_replaced_settings_are_named_by_their_options_and_held_tasks_are_retried_on_request(self):
        # The second review: "The study's settings were replaced (model, run_timeout)", and check_runner_argv
        # for --check-python: the fields of study.json, where the refusal beside it names the options.
        self.judge = lambda call: {**UNDECIDED, "commands": NO_RUN}  # no run with a verdict: nothing is frozen yet
        first = ("task-effort-measure", str(self.original), "--study", str(self.study), "--runs", "1", "--allow-execution")
        code, out, _ = self.run_cli(*first, "--model", "fixture-model", "--tasks", self.write_tasks())
        self.assertEqual(code, 1, out)
        code, out, _ = self.run_cli(*first, "--model", "another-model", "--run-timeout", "50", "--effort", "high")
        self.assertIn("The study's settings were replaced (--model, --effort, --run-timeout): no run under the earlier "
                      "ones had a verdict", out)
        # Three runs in a row without a verdict hold the task; the option gives it three more.
        for _ in range(2):
            code, out, _ = self.run_cli(*first)
        self.assertEqual(code, 1)
        self.assertIn("Stopped: Task change gave no verdict in 3 runs in a row on original", out)
        before = len(self.roles())
        self.assertEqual((self.run_cli(*first)[0], len(self.roles())), (1, before))
        self.judge = lambda call: {}
        code, out, _ = self.run_cli(*first, "--retry-no-verdict")
        self.assertEqual((code, len(self.roles())), (0, before + 1), out)
        self.assertRegex(out, r"original +1 / 1  \+3 no verdict ")

    def test_measure_and_report_in_text_and_in_json(self):
        code, out, err = self.run_cli("task-effort-measure", str(self.original), "--study", str(self.study), "--label",
                                      "before", "--runs", "3", "--model", "fixture-model", "--tasks", self.write_tasks(),
                                      "--allow-execution")
        self.assertEqual(code, 0, err)
        self.assertIn("Suite: 1 task (modify) · model fixture-model · primary metric: weighted tokens", out)
        self.assertRegex(out, r"before +3 / 3 +\d")
        self.assertIn("before: task change run 1 completed (independent_checks_passed)", err)
        code, out, _ = self.run_cli("task-effort-measure", str(self.smaller), "--study", str(self.study), "--runs", "3",
                                    "--allow-execution", "--json")
        result = json.loads(out)
        self.assertEqual((code, result["operation"], result["status"], result["side"]),
                         (0, "task_effort_measure", "measured", "smaller"))
        code, out, _ = self.run_cli("task-effort-report", "--study", str(self.study))
        self.assertEqual(code, 0)
        self.assertIn("smaller ÷ before", out)
        self.assertIn("Spent: design 0, solving 4,920, grading 600, together 5,520 tokens (budget 6M)", out)
        code, out, _ = self.run_cli("task-effort-report", "--study", str(self.study), "--json", "--weights",
                                    "cached_input=1,output=1")
        report = json.loads(out)
        self.assertEqual((code, report["operation"], report["weights"]["output"]), (0, "task_effort_report", 1.0))
        self.assertEqual(len(self.roles()), 6)

    def test_the_help_says_when_an_option_is_frozen_as_the_tool_holds_it(self):
        # A real run: the help said "First measurement only" of options that a later command may name again.
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(["task-effort-measure", "--help"])
        text = " ".join(out.getvalue().split())
        self.assertNotIn("First measurement only", text)
        self.assertEqual(text.count("Frozen by the study's first run with a verdict: until then a command that names "
                                    "another value replaces it; after that leave this out or name the same value, "
                                    "another is refused"), 6)  # model, effort, runner, check python, the two time limits
        self.assertEqual(text.count("Frozen with the study's tasks: until it has them a command may name others; after "
                                    "that leave this out or give the same again"), 4)  # tasks, design, types, scope note
        self.assertIn("--json Print the result as one JSON object (status, stops, the report) instead of text", text)
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(["task-effort-report", "--help"])
        self.assertIn("--json Print the report as one JSON object instead of text", " ".join(out.getvalue().split()))

    def test_measuring_without_allow_execution_is_refused(self):
        code, out, err = self.run_cli("task-effort-measure", str(self.original), "--study", str(self.study), "--model",
                                      "fixture-model", "--tasks", self.write_tasks())
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--allow-execution", err)
        self.assertFalse(self.study.exists())
        code, out, _ = self.run_cli("task-effort-measure", str(self.original), "--study", str(self.study), "--json")
        self.assertEqual((code, json.loads(out)["error"]), (2, "PermissionError"))

    def test_a_measurement_that_stopped_short_exits_1_and_says_why(self):
        code, out, _ = self.run_cli("task-effort-measure", str(self.original), "--study", str(self.study), "--runs", "3",
                                    "--model", "fixture-model", "--tasks", self.write_tasks(), "--max-total-tokens", "3000",
                                    "--allow-execution")
        self.assertEqual(code, 1)
        self.assertIn("Stopped: The 2 runs still to do are expected to use about 2,220 tokens", out)

    def test_refusals_exit_2_with_the_reason(self):
        for argv, said in (
                (["task-effort-report", "--study", str(self.study)], "No task-effort study"),
                (["task-effort-measure", str(self.original), "--study", str(self.original / "s"), "--model", "m",
                  "--allow-execution"], "must lie outside the measured repository"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--tasks",
                  str(self.base / "missing.json"), "--allow-execution"], "--tasks cannot be read as JSON"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--weights",
                  "output", "--allow-execution"], "--weights takes NAME=NUMBER pairs"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--weights",
                  "reasoning=2", "--allow-execution"], "Unknown token category"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--runner-argv",
                  "{}", "--allow-execution"], "--runner-argv is a JSON array of the command's words"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--runner-argv",
                  str(self.base / "no-runner.json"), "--allow-execution"], "--runner-argv cannot be read as JSON"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--runner-argv",
                  '["no-such-program-xyz", "{result_path}"]', "--allow-execution"], "runner's program is not found on PATH"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--check-python",
                  "/no/such/python3", "--allow-execution"], "--check-python names no program that can be run"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "bad model!",
                  "--allow-execution"], "--model is 1 to 100 letters, digits and the characters"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--run-timeout",
                  "0", "--allow-execution"], "--run-timeout is a number of seconds from 0.01 to 604800"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--runner-argv",
                  "[]", "--allow-execution"], "--runner-argv must be a command: a list of its words, none empty"),
                (["task-effort-measure", str(self.original), "--study", str(self.study), "--model", "m", "--tasks",
                  self.write_tasks({"schema_version": 1, "tasks": []}), "--allow-execution"], "has no held-out variant")):
            code, out, err = self.run_cli(*argv)
            self.assertEqual((code, out), (2, ""), argv)
            self.assertIn(said, err)
            self.assertFalse(self.study.exists(), argv)  # a refused first command leaves no study directory behind
        self.assertEqual(self.calls, [])

    def test_the_options_of_a_first_measurement_reach_the_study(self):
        (self.base / "note.txt").write_text("Only reading values.\n")
        (self.base / "runner.json").write_text(json.dumps([sys.executable, "-B", "runner.py", "--model", "pinned-model"]))
        code, _, err = self.run_cli(
            "task-effort-measure", str(self.original), "--study", str(self.study), "--runs", "1", "--design", "2",
            "--types", "modify", "execute", "--scope-note", str(self.base / "note.txt"), "--effort", "high",
            "--runner-argv", str(self.base / "runner.json"), "--check-python", sys.executable, "--run-timeout", "40",
            "--judge-timeout", "20", "--weights", "output=4", "cache_write=2", "--concurrency", "1", "--keep-workspaces",
            "--allow-execution")
        study = json.loads((self.study / "study.json").read_text())
        settings = study["settings"]
        self.assertEqual((settings["model"], settings["reasoning_effort"], settings["run_timeout"], settings["judge_timeout"]),
                         ("pinned-model", "high", 40.0, 20.0))
        self.assertEqual(settings["runner_argv"], [sys.executable, "-B", "runner.py", "--model", "pinned-model"])
        self.assertEqual(settings["check_runner_argv"], [sys.executable, "-I", "-B", "{acceptance_runner}", "{check_path}"])
        self.assertEqual(study["design"], {"source": "designed", "tasks": 2, "task_types": ["modify", "execute"],
                                           "scope_note": "Only reading values."})
        self.assertEqual((study["weights"]["output"], study["weights"]["cache_write"]), (4.0, 2.0))
        self.assertEqual(self.roles("examiner")[0]["config"]["keep_workspaces"], True)


if __name__ == "__main__":
    unittest.main()
