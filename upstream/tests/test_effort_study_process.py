# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A whole task-effort study through the command line with a runner executable: real processes for
the examiner, the solvers and the judges, real acceptance checks, no model. The runner is a
stand-in that reports usage the way a Codex session does (turn events) or the way nanolize's
Claude adapters do (one aggregate that names its cache writes and its cost)."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nanolize import cli, codex_boundary, effort, effort_runner

AGENT = r'''import json, pathlib, shlex, subprocess, sys
result_path, schema_path, control = (pathlib.Path(item) for item in sys.argv[1:4])
schema = json.loads(schema_path.read_text())
prompt = sys.stdin.read().split('\nEvaluation isolation:', 1)[0]
payload = json.loads(prompt[prompt.rfind('\n{') + 1:])
props = schema['properties']
role = 'examiner' if 'tasks' in props else 'solver' if 'source_references' in props else 'judge'
original = 'ORIGINAL' in pathlib.Path('core.py').read_text()
# What a call logs lies in a file of its own, named by where its record lies (a side's task and run): calls
# that run at the same time share nothing. A count of the files there would be the same for two of them.
where = result_path.parent.parts
run = int(where[-2]) if where[-2].isdecimal() else 1
(control / '-'.join([role, *where[-6:-1]]).replace('/', '_')).write_text(json.dumps({'role': role, 'original': original, 'cwd': str(pathlib.Path.cwd()),
    'checks': pathlib.Path('.task-effort/checks').exists(), 'inputs': sorted(str(item) for item in pathlib.Path('.task-effort/inputs').glob('*'))
    if pathlib.Path('.task-effort/inputs').exists() else []}))
if role == 'examiner':
    check = ("from core import read\nassert read({'x': False}, 'x', 9) is False\nassert read({}, 'x', 9) == 9\n"
             "from feature import emit\nassert emit(3) == '3'\n")
    result = {'schema_version': 2, 'tasks': [
        {'id': 'emit-%d' % index, 'type': payload['task_types'][index % len(payload['task_types'])], 'title': 'Add emit',
         'prompt': 'Add a module feature with emit(value), which returns the value as text; the settings to try are in '
                   '.task-effort/inputs/settings.txt.',
         'rubric': 'feature.emit returns text and core.read is unchanged.',
         'fixtures': [{'path': 'settings.txt', 'content': 'x = 3\n'}],
         'checks': [{'path': 'accept.py', 'content': check}]} for index in range(payload['tasks'])]}
elif role == 'solver':
    assert not pathlib.Path('.task-effort/checks').exists(), 'the hidden checks are in the solver workspace'
    pathlib.Path('feature.py').write_text('def emit(value):\n    return str(value)\n')
    result = {'status': 'completed', 'summary': 'Added feature.emit', 'artifacts': [],
              'source_references': [{'path': 'core.py', 'line': 1}], 'blocker': 'none'}
else:
    checks = []
    for index, check in enumerate(payload['checks']):
        argv = [sys.executable, '-I', '-B', payload['acceptance_runner'], check]
        run = subprocess.run(argv, capture_output=True, text=True)
        print(json.dumps({'type': 'item.completed', 'item': {'id': str(index), 'type': 'command_execution',
                                                             'exit_code': run.returncode, 'command': shlex.join(argv)}}))
        checks.append({'name': check, 'passed': run.returncode == 0, 'evidence': 'exit ' + str(run.returncode)})
    result = {'status': 'passed' if all(item['passed'] for item in checks) else 'failed', 'reason': 'The checks ran',
              'checks': checks, 'source_references_valid': True, 'artifacts_valid': True, 'blocker': 'none'}
result_path.write_text(json.dumps(result))
incoming = ((1000 if original else 600) + 20 * (run - 1)) if role == 'solver' else 40
if (control / 'aggregate').exists():
    print(json.dumps({'type': 'nanolize.usage', 'schema_version': 1, 'scope': 'all_calls', 'complete': True, 'cost_usd': 0.25,
                      'usage': {'input_tokens': incoming, 'cached_input_tokens': incoming // 2, 'cache_write_tokens': incoming // 4,
                                'output_tokens': 10}}))
else:
    print(json.dumps({'type': 'thread.started', 'thread_id': result_path.parent.name}))
    print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': incoming, 'cached_input_tokens': incoming // 2,
                                                          'output_tokens': 10, 'reasoning_output_tokens': 4}}))
'''


class WholeStudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.base / "cache")}))  # task workspaces
        self.original, self.smaller, self.study = self.base / "original", self.base / "smaller", self.base / "study"
        self.control = self.base / "control"
        self.control.mkdir()
        code = "def read(config, key, default):\n    return config.get(key, default)\n"
        for copy, text in ((self.original, code + "# ORIGINAL: with a long explanation\n"), (self.smaller, code)):
            copy.mkdir()
            (copy / "core.py").write_text(text)
        for argv in (["init", "--quiet"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                                                         "commit", "--quiet", "-m", "Original"]):
            subprocess.run(["git", *argv], cwd=self.original, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        (self.base / "agent.py").write_text(AGENT)
        (self.base / "runner.json").write_text(json.dumps(
            [sys.executable, "-B", str(self.base / "agent.py"), "{result_path}", "{schema_path}", str(self.control)]))
        self.private = []
        real = effort_runner.run_agent

        def seen(role, *args, **named):
            self.private.append((role, named.get("private")))
            return real(role, *args, **named)
        self.enterContext(patch.object(effort.effort_runner, "run_agent", side_effect=seen))

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def measure(self, copy, *options):
        return self.run_cli("task-effort-measure", str(copy), "--study", str(self.study), "--allow-execution", *options)

    def first(self, *options):
        return self.measure(self.original, "--model", "fixture-model", "--runner-argv", str(self.base / "runner.json"),
                            "--run-timeout", "60", *options)

    def held(self, copy):
        """Every file of a measured copy outside its Git directory, with its content."""
        return {str(path.relative_to(copy)): path.read_bytes() for path in sorted(copy.rglob("*"))
                if path.is_file() and ".git" not in path.relative_to(copy).parts}

    def calls(self, role):
        return [json.loads(path.read_text()) for path in sorted(self.control.glob(role + "-*"))]

    def test_two_small_trees_are_measured_and_compared(self):
        before = self.held(self.original), self.held(self.smaller)
        code, out, err = self.first("--runs", "3")
        self.assertEqual(code, 0, out + err)
        self.assertIn("One side is measured", out)
        code, out, err = self.measure(self.smaller, "--runs", "3", "--json")
        self.assertEqual(code, 0, out + err)
        result = json.loads(out)
        report = result["report"]
        self.assertEqual((result["status"], [side["label"] for side in report["sides"]]), ("measured", ["original", "smaller"]))
        self.assertEqual([(task["id"], task["type"]) for task in report["tasks"]], [("emit-0", "modify")])
        self.assertEqual((report["suite"], report["settings"]["runner"], report["settings"]["grading"]),
                         ("designed", "owner", "lightweight"))
        for side in report["sides"]:
            row = side["tasks"][0]
            self.assertEqual((row["attempts"], row["completed"], row["no_verdict"], row["unmetered"]), (3, 3, 0, 0), side["label"])
        self.assertRegex(report["sides"][0]["git_head"], "[0-9a-f]{40}")
        self.assertIsNone(report["sides"][1]["git_head"])  # a plain directory
        # Every solver worked in a new copy with the task's input and without its checks; every judge had them.
        solvers, judges = self.calls("solver"), self.calls("judge")
        self.assertEqual(([call["original"] for call in solvers], len({call["cwd"] for call in solvers})), ([True] * 3 + [False] * 3, 6))
        self.assertTrue(all(not call["checks"] and call["inputs"] == [".task-effort/inputs/settings.txt"] for call in solvers))
        self.assertTrue(all(call["checks"] for call in judges))
        self.assertEqual(len(self.calls("examiner")), 1)
        # The sessions were denied the study, both copies, their snapshots and the other runs' workspaces.
        base = str(self.base / "cache/nanolize/task-workspaces")
        first = [str(self.study), str(self.original), str(self.study / "sides/original/source"), base]
        both = first[:-1] + [str(self.smaller), str(self.study / "sides/smaller/source"), base]
        self.assertEqual(self.private[0], ("examiner", first))
        self.assertCountEqual(self.private[1:7], [("solver", first), ("judge", first)] * 3)  # two runs at a time
        self.assertCountEqual(self.private[7:], [("solver", both), ("judge", both)] * 3)
        # The categories of the turn events reach the record, the usage record and the report.
        record = json.loads((self.study / "sides/original/runs/emit-0/1/record.json").read_text())
        self.assertEqual(record["tokens"], {"solver": {"uncached_input": 500, "cached_input": 500, "cache_write": 0, "output": 10},
                                            "judge": {"uncached_input": 20, "cached_input": 20, "cache_write": 0, "output": 10}})
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        usage = json.loads((self.study / "usage.json").read_text())
        self.assertEqual(sorted(call["role"] for call in usage["calls"].values()), ["examiner"] + ["judge"] * 6 + ["solver"] * 6)
        self.assertTrue(all(sum(call["categories"].values()) == call["tokens"] for call in usage["calls"].values()))
        cost = report["cost"]
        self.assertEqual((cost["examiner_tokens"], cost["judge_tokens"], cost["calls"], cost["sessions"],
                          cost["reported_cost_usd"]), (50, 300, 13, 13, None))
        self.assertEqual(cost["solver_tokens"], sum(1010 + 20 * index for index in range(3)) + sum(610 + 20 * index for index in range(3)))
        self.assertEqual(sum(cost["categories"].values()), cost["total_tokens"])
        comparison = report["comparisons"][0]
        total = comparison["combined"]["total_tokens"]
        self.assertTrue(0.6 < total["ratio"] < 0.7 and total["low"] < total["ratio"] < total["high"], total)
        self.assertEqual(comparison["combined"]["output"]["ratio"], 1.0)
        # Neither copy was changed (nothing of the tool runs or imports there: no file is new, none
        # differs, no compiled file lies beside a module), and no workspace is left.
        self.assertEqual((self.held(self.original), self.held(self.smaller)), before)
        self.assertEqual(list((self.base / "cache/nanolize/task-workspaces").iterdir()), [])
        # More runs later: only the difference is run, and nothing is designed again.
        code, out, err = self.measure(self.original, "--runs", "5")
        self.assertEqual(code, 0, out + err)
        self.assertEqual((len(self.calls("solver")), len(self.calls("examiner"))), (8, 1))
        self.assertRegex(out, r"original +5 / 5 ")
        code, out, _ = self.run_cli("task-effort-report", "--study", str(self.study))
        self.assertEqual(code, 0)
        self.assertIn("smaller ÷ original", out)
        self.assertRegex(out, r"weighted tokens +0\.\d\d   95% interval 0\.\d\d – 0\.\d\d   saves \d+% \(interval \d+% to \d+%\)")
        self.assertIn("(now 5 and 3)", out)

    def test_your_own_tasks_are_graded_by_their_checks_without_a_judging_agent(self):
        (self.base / "tasks.json").write_text(json.dumps({"schema_version": 2, "tasks": [
            {"id": "emit", "type": "modify", "prompt": "Add a module feature with emit(value), which returns the value as text.",
             "rubric": "feature.emit returns text.",
             "checks": [{"path": "check_emit.py", "content": "from feature import emit\nassert emit(3) == '3'\n"}]},
            {"id": "emit-number", "type": "modify", "prompt": "Add a module feature with emit(value), which returns the value.",
             "rubric": "feature.emit returns the value itself.",
             "checks": [{"path": "check_emit.py", "content": "from feature import emit\nassert emit(3) == 3\n"}]}]}))
        code, out, err = self.first("--runs", "2", "--tasks", str(self.base / "tasks.json"), "--check-python", sys.executable,
                                    "--json")
        result = json.loads(out)
        self.assertEqual((code, result["status"]), (1, "incomplete"), out + err)
        # The second task's check fails on what the solver wrote: after its first run it goes no further.
        self.assertEqual([(stop["task"], stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("emit-number", "first_run_not_completed", "acceptance_checks_failed")])
        rows = result["report"]["sides"][0]["tasks"]
        self.assertEqual([(row["id"], row["attempts"], row["completed"]) for row in rows], [("emit", 2, 2), ("emit-number", 1, 0)])
        self.assertEqual((len(self.calls("examiner")), len(self.calls("judge")), len(self.calls("solver"))), (0, 0, 3))
        cost = result["report"]["cost"]
        self.assertEqual((cost["judge_tokens"], result["report"]["settings"]["grading"]), (0, "programmatic"))
        self.assertEqual((cost["calls"], cost["sessions"]), (6, 3))  # a program that ran the checks is no session
        # The file the tasks were given in is denied to every session, like the study that copied them.
        sessions = [private for role, private in self.private if role == "solver"]
        self.assertEqual((len(sessions), all(str(self.base / "tasks.json") in private for private in sessions)), (3, True))
        record = json.loads((self.study / "sides/original/runs/emit/1/record.json").read_text())
        self.assertEqual((record["judge"]["grading"], record["tokens"]["judge"]), ("programmatic", {
            "uncached_input": 0, "cached_input": 0, "cache_write": 0, "output": 0}))

    def test_a_check_that_raises_counts_against_the_solution_and_one_that_cannot_start_gives_no_verdict(self):
        # A real run's verifier: under --check-python a check that ends on another error than a failed assertion
        # (a TypeError: the function does not take the argument the task asks for) was "no verdict", so a solver
        # that had not made the change was counted nowhere and its run was made again.
        def task(name, check):
            return {"id": name, "type": "modify", "prompt": "Add a module feature with emit(value), which returns the "
                    "value as text (" + name + ").", "rubric": "feature.emit returns text.",
                    "checks": [{"path": "accept.py", "content": check}]}
        (self.base / "tasks.json").write_text(json.dumps({"schema_version": 2, "tasks": [
            task("emit-base", "from feature import emit\nassert emit(3, base=2) == '11'\n"),
            task("emit-broken", "from feature import emit\nassert emit(3) ==\n")]}))
        code, out, err = self.first("--runs", "2", "--concurrency", "1", "--tasks", str(self.base / "tasks.json"),
                                    "--check-python", sys.executable, "--json")
        result = json.loads(out)
        self.assertEqual((code, result["status"]), (1, "incomplete"), out + err)
        runs = self.study / "sides/original/runs"
        raised = json.loads((runs / "emit-base/1/record.json").read_text())
        self.assertEqual((raised["status"], raised["reason"]), ("failed", "acceptance_checks_failed"))
        self.assertIn("Frozen check ended on TypeError (emit() got an unexpected keyword argument 'base')",
                      raised["judge"]["result"]["checks"][0]["evidence"])
        unstarted = json.loads((runs / "emit-broken/1/record.json").read_text())
        self.assertEqual((unstarted["status"], unstarted["judge"]["result"]["blocker"]), ("blocked", "configuration"))
        # The first is a verdict on the task, which goes no further on this side; the second is none: the run
        # counts nowhere and the task stays open.
        rows = {row["id"]: (row["attempts"], row["completed"], row["no_verdict"]) for row in result["report"]["sides"][0]["tasks"]}
        self.assertEqual(rows, {"emit-base": (1, 0, 0), "emit-broken": (0, 0, 1)})
        self.assertEqual([(stop["task"], stop["reason"], stop["run_reason"]) for stop in result["stops"]],
                         [("emit-base", "first_run_not_completed", "acceptance_checks_failed"),
                          ("emit-broken", "no_verdict", "grader_blocked_configuration")])
        self.assertIn("Frozen check ended on TypeError (emit() got an unexpected keyword argument 'base') before its "
                      "assertions held", result["stops"][0]["detail"])

    def test_a_check_imports_a_package_that_lies_under_src(self):
        # A real run: on a repository with a src layout the check could not import the package, and a
        # correct solution was graded "blocked". Nothing of the project is installed where a check runs.
        (self.original / "src/pkg").mkdir(parents=True)
        (self.original / "src/pkg/__init__.py").write_text("def read(config, key, default):\n    return config.get(key, default)\n")
        (self.base / "tasks.json").write_text(json.dumps({"schema_version": 2, "tasks": [
            {"id": "emit", "type": "modify", "prompt": "Add a module feature with emit(value), which returns the value as text.",
             "rubric": "feature.emit returns text and pkg.read is unchanged.",
             "checks": [{"path": "check_emit.py", "content": "from pkg import read\nassert read({}, 'x', 9) == 9\n"
                                                             "from feature import emit\nassert emit(3) == '3'\n"}]}]}))
        code, out, err = self.first("--runs", "1", "--tasks", str(self.base / "tasks.json"), "--check-python", sys.executable,
                                    "--json")
        self.assertEqual((code, json.loads(out)["status"]), (0, "measured"), out + err)
        record = json.loads((self.study / "sides/original/runs/emit/1/record.json").read_text())
        self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))

    def test_a_runner_that_names_its_cache_writes_and_its_cost_has_them_reported_apart(self):
        (self.control / "aggregate").write_text("")
        code, out, err = self.first("--runs", "1", "--json")
        self.assertEqual(code, 0, out + err)
        record = json.loads((self.study / "sides/original/runs/emit-0/1/record.json").read_text())
        self.assertEqual(record["tokens"]["solver"], {"uncached_input": 250, "cached_input": 500, "cache_write": 250, "output": 10})
        self.assertEqual((record["solver"]["usage"]["total_tokens"], record["cost_usd"]), (1010, {"solver": 0.25, "judge": 0.25}))
        cost = json.loads(out)["report"]["cost"]
        self.assertEqual((cost["categories"]["cache_write"], cost["reported_cost_usd"], cost["calls_with_reported_cost"],
                          cost["sessions"]), (250 + 10 + 10, 0.75, 3, 3))
        row = json.loads(out)["report"]["sides"][0]["tasks"][0]["metrics"]
        self.assertAlmostEqual(row["weighted_tokens"]["geometric_mean"], 250 + 50 + 312.5 + 50)
        self.assertIn("The runner named a cost for 3 of 3 sessions: 0.75 USD together", self.run_cli(
            "task-effort-report", "--study", str(self.study))[1])

    def test_a_codex_session_is_started_with_the_studys_paths_denied(self):
        # What the list becomes for the built-in runner: a permission profile that denies each path
        # and opens the session's own workspace, which lies under one of them.
        named = ["/srv/study", "/srv/repo", "/srv/study/sides/a/source", "/srv/cache/nanolize/task-workspaces"]
        workspace = "/srv/cache/nanolize/task-workspaces/run/workspace"
        self.assertEqual(codex_boundary.rules(workspace, named), {
            "/srv/study": "deny", "/srv/repo": "deny", "/srv/cache/nanolize/task-workspaces": "deny", workspace: "write"})
        argv = codex_boundary.launch(effort_runner.default_runner({"model": "m"}), workspace, named)
        self.assertIn('"/srv/study"="deny"', " ".join(argv))
        self.assertNotIn("workspace-write", argv)


if __name__ == "__main__":
    unittest.main()
