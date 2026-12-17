# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-process checks exercise the lightweight grader without any model calls."""
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from nanolize.effort import _acceptance_launcher, _check_runs, _write_inputs
from nanolize.effort_grading import run_checks, validate_check_runner
from nanolize.effort_schema import study_settings


class LightweightGraderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        (self.workspace / "core.py").write_text("VALUE = 7\n")
        (self.workspace / "answer.txt").write_text("7\n")
        control = self.workspace / ".task-effort"
        (control / "checks").mkdir(parents=True)
        (control / "runner").mkdir()
        (control / "runner/acceptance.py").write_text(_acceptance_launcher())
        self.answer = {"source_references": [{"path": "core.py", "line": 1}],
                       "artifacts": ["answer.txt"]}
        self.config = study_settings({"model": "fixture-model", "synthetic": True,
            "run_timeout": 10, "judge_timeout": 5,
            "check_runner_argv": [sys.executable, "-I", "-B", "{acceptance_runner}", "{check_path}"]})

    def temporary_judge(self):
        """A grading's record directory is made once: the next grading of a test gets a new one."""
        self.count = getattr(self, "count", 0) + 1
        (self.base / "judge").rename(self.base / ("judge-%d" % self.count))

    def grade(self, text, **settings):
        (self.workspace / ".task-effort/checks/check.py").write_text(text)
        return run_checks(self.workspace, [{"path": "check.py", "content": text}], self.answer,
                          self.base / "judge", {**self.config, **settings})

    def test_actual_assertions_pass_with_no_model_usage_and_released_processes(self):
        receipt = self.grade("from core import VALUE\nassert VALUE == 7\n")
        self.assertEqual(receipt["status"], "completed", receipt)
        self.assertEqual(receipt["result"]["status"], "passed")
        self.assertEqual(receipt["usage"]["source"], "programmatic_checks")
        self.assertEqual(receipt["usage"]["total_tokens"], 0)
        self.assertEqual(receipt["model_calls"], 0)
        self.assertEqual(receipt["cleanup"]["state"], "released")
        self.assertEqual(_check_runs(receipt, [{"path": "check.py"}], self.workspace), "passed")
        self.assertEqual(json.loads((self.base / "judge/run.json").read_text()), receipt)

    def test_a_reference_to_a_file_of_the_task_is_dropped_not_invalid_evidence(self):
        # python-dotenv: an original run that changed the source as asked also cited the probe it wrote in
        # .task-effort/scratch; the run was "invalid_task_evidence" and the job had no task baseline.
        from nanolize.effort import _project_references, _safe_references
        scratch = self.workspace / ".task-effort/scratch"
        scratch.mkdir()
        (scratch / "probe.py").write_text("print(7)\n")
        probe = {"path": ".task-effort/scratch/probe.py", "line": 1}
        answer = {**self.answer, "source_references": [self.answer["source_references"][0], probe]}
        self.assertFalse(_safe_references(self.workspace, answer))  # the rule itself is as it was
        kept = _project_references(answer)
        self.assertEqual(kept["source_references"], [{"path": "core.py", "line": 1}])
        self.assertTrue(_safe_references(self.workspace, kept))
        self.assertEqual(len(answer["source_references"]), 2)  # the solver's own result is not edited
        self.assertIs(_project_references(self.answer), self.answer)
        # A deliverable it declared and an input it was given are files of the task as well.
        for path in (".task-effort/outputs/repro.py", ".task-effort/solutions/a.py", ".task-effort/answers/a.md",
                     ".task-effort/inputs/input.txt"):
            with self.subTest(path=path):
                self.assertEqual(_project_references({"source_references": [{"path": path, "line": 1}]}),
                                 {"source_references": []})
        # The hidden checks, the runner, a path spelled another way or a missing file stay invalid.
        for path in (".task-effort/checks/check.py", ".task-effort/runner/acceptance.py", "./.task-effort/scratch/probe.py",
                     ".task-effort/scratch/../checks/check.py", ".task-effort/scratch", ".task-effort/scratch//probe.py",
                     ".Task-Effort/scratch/probe.py", "missing.py"):
            other = _project_references({**self.answer, "source_references": [{"path": path, "line": 1}]})
            with self.subTest(path=path):
                self.assertFalse(_safe_references(self.workspace, other))
        # An answer whose only references were probes has none left (an understand task still needs one).
        self.assertEqual(_project_references({"source_references": [probe]})["source_references"], [])
        self.assertEqual(_project_references({"source_references": "x"}), {"source_references": "x"})

    def test_executed_assertion_failure_is_a_real_failure(self):
        receipt = self.grade("from core import VALUE\nassert VALUE == 8\n")
        self.assertEqual(receipt["status"], "completed", receipt)
        self.assertEqual(receipt["result"]["status"], "failed")
        self.assertEqual(receipt["result"]["blocker"], "none")
        self.assertEqual(receipt["command_evidence"]["failed_commands"], 1)

    def test_a_check_that_ran_and_raised_is_a_failure_of_the_solution(self):
        # A real run: a designed check ended on a TypeError where the change was not made (the function took no
        # such argument), and the grader answered "blocked": the wrong solution was no verdict and was made again.
        # What the launcher can tell apart is whether the check's code ran: an error it or the code it calls
        # raises, and an exit code that says failure, count against the solution as a failed assertion does.
        (self.workspace / "core.py").write_text("VALUE = 7\n\n\ndef read(key):\n    return VALUE\n\n\n"
                                                "def main(argv):\n    raise SystemExit(2)\n")
        for text, said in (
                ("from core import read\nassert read('x', default=3) == 7\n", "TypeError (read() got an unexpected keyword"),
                ("from core import read\nassert True\nread()\n", "TypeError (read() missing 1 required positional"),
                ("from core import MISSING\nassert MISSING\n", "ImportError (cannot import name 'MISSING'"),
                ("import core\nassert core.absent == 1\n", "AttributeError (module 'core' has no attribute 'absent'"),
                ("import absent_module_2731\nassert True\n", "ModuleNotFoundError (No module named 'absent_module_2731')"),
                ("from core import main\nmain(['--new'])\nassert True\n", "SystemExit (2)"),
                ("import sys\nassert True\nsys.exit('not done')\n", "SystemExit (not done)")):
            with self.subTest(check=text):
                receipt = self.grade(text)
                self.assertEqual(receipt["status"], "completed", receipt)
                self.assertEqual((receipt["result"]["status"], receipt["result"]["blocker"]), ("failed", "none"))
                self.assertIn("Frozen check ended on " + said, receipt["result"]["checks"][0]["evidence"])
                self.assertEqual(receipt["command_evidence"]["failed_commands"], 1)
                self.assertEqual(receipt["usage"]["total_tokens"], 0)
            self.temporary_judge()

    def test_once_a_checks_code_started_every_end_but_a_pass_counts_against_the_solution(self):
        # The second review: a real failure must never be "no verdict". Whatever ends a check whose code
        # started (no assertion was reached, an exit with code 0 before the end, a process that ends
        # itself, the time limit, more output than the limit), the solution did not pass it.
        (self.workspace / "core.py").write_text("VALUE = 7\n\n\ndef items():\n    return []\n\n\n"
                                                "def main(argv):\n    raise SystemExit(0)\n\n\n"
                                                "def wait():\n    import time\n    time.sleep(30)\n")
        for text, said, settings in (
                ("from core import items\nfor item in items():\n    assert item\n",
                 "Frozen check ended without one executed assertion", {}),
                ("def unused():\n    assert False\n", "Frozen check ended without one executed assertion", {}),
                ("from core import main\nassert True\nmain([])\nassert False\n",
                 "Frozen check left before its assertions were confirmed", {}),
                ("import os\nassert True\nos._exit(0)\n", "Frozen check left before its assertions were confirmed", {}),
                ("import os\nassert True\nos._exit(3)\n", "Frozen check left before its assertions were confirmed", {}),
                ("import os\nassert True\nos._exit(78)\n", "Frozen check left before its assertions were confirmed", {}),
                ("from core import wait\nwait()\nassert True\n",
                 "Frozen check ran out of time (0.5 seconds) before its assertions held", {"judge_timeout": .5}),
                ("print('x' * 100000)\nassert True\n", "Frozen check printed more than the limit before its assertions held",
                 {"max_output_bytes": 4096})):
            with self.subTest(check=text):
                receipt = self.grade(text, **settings)
                self.assertEqual(receipt["status"], "completed", receipt)
                self.assertEqual((receipt["result"]["status"], receipt["result"]["blocker"]), ("failed", "none"))
                self.assertEqual(receipt["result"]["checks"][0]["evidence"], said)
                self.assertEqual((receipt["cleanup"]["state"], receipt["usage"]["status"], receipt["usage"]["total_tokens"]),
                                 ("released", "complete", 0))
                self.assertTrue(all(path.stat().st_size <= 4096 for path in (self.base / "judge").glob("check-*.stdout"))
                                or "max_output_bytes" not in settings)
            self.temporary_judge()

    def test_a_check_that_could_not_be_started_gives_no_verdict(self):
        # No solution can pass or fail a check whose code never ran: one that does not compile, and one whose
        # interpreter cannot be started. That is all the launcher can tell apart, and all that is no verdict.
        for text in ("from core import VALUE\nassert (VALUE ==\n", "assert True\nreturn 1\n", "assert True\n\x00"):
            with self.subTest(check=text):
                receipt = self.grade(text)
                self.assertEqual((receipt["result"]["status"], receipt["result"]["blocker"]), ("blocked", "configuration"))
                self.assertEqual(receipt["result"]["checks"][0]["evidence"], "Check execution could not establish a verdict")
                self.assertEqual(receipt["command_evidence"]["commands"][0]["exit_code"], 78)
            self.temporary_judge()
        receipt = self.grade("assert True\n", check_runner_argv=[
            str(self.base / "missing" / "python3"), "-I", "-B", "{acceptance_runner}", "{check_path}"])
        self.assertEqual((receipt["result"]["status"], receipt["result"]["blocker"]), ("blocked", "configuration"))

    def test_the_launchers_exit_code_says_how_a_check_ended(self):
        # A judging agent's session records the exit code of its launcher runs and nothing else of them:
        # 0 is a pass, 78 a check that could not be started, every other code a check that ran and did not pass.
        import subprocess
        from nanolize import effort_check
        self.assertEqual(effort_check.UNSTARTED, 78)
        for text, code in (("from core import VALUE\nassert VALUE == 7\n", 0), ("assert (\n", 78),
                           ("from core import VALUE\nassert VALUE == 8\n", 1), ("from core import absent\nassert absent\n", 1),
                           ("import sys\nassert True\nsys.exit(78)\n", 1), ("import sys\nassert True\nsys.exit(5)\n", 5),
                           ("import sys\nassert True\nsys.exit(127)\n", 1), ("import os\nassert True\nos._exit(127)\n", 1),
                           ("import sys\nassert True\nsys.exit(0)\n", 1), ("x = 1\n", 1)):
            with self.subTest(check=text):
                (self.workspace / ".task-effort/checks/check.py").write_text(text)
                run = subprocess.run([sys.executable, "-I", "-B", ".task-effort/runner/acceptance.py",
                                      ".task-effort/checks/check.py"], cwd=self.workspace, capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        # A file that is no frozen check of the workspace is not started either.
        run = subprocess.run([sys.executable, "-I", "-B", ".task-effort/runner/acceptance.py", "core.py"],
                             cwd=self.workspace, capture_output=True, text=True)
        self.assertEqual((run.returncode, "Acceptance check rejected" in run.stderr), (78, True))

    def test_grading_gives_every_check_its_own_timeout(self):
        # Before: the whole grading run had one check's timeout, so two checks
        # that each fit their own timed out together.
        text = "import time\ntime.sleep(1.2)\nassert True\n"
        checks = [{"path": name, "content": text} for name in ("first.py", "second.py")]
        for check in checks:
            (self.workspace / ".task-effort/checks" / check["path"]).write_text(text)
        receipt = run_checks(self.workspace, checks, self.answer, self.base / "judge", {**self.config, "judge_timeout": 2})
        self.assertEqual(receipt["status"], "completed", receipt)
        self.assertEqual(receipt["result"]["status"], "passed")
        self.assertEqual([item["passed"] for item in receipt["result"]["checks"]], [True, True])

    def test_no_implicit_command_authorization(self):
        with self.assertRaises(ValueError):
            self.grade("assert True\n", check_runner_argv=None)
        self.assertFalse((self.base / "judge").exists())

    def test_solver_workspace_python_cannot_forge_a_check_receipt(self):
        fake = self.workspace / ".venv/bin/python"
        fake.parent.mkdir(parents=True)
        fake.write_text("#!/bin/sh\necho '{\"nanolize_acceptance\":\"passed\",\"assertions\":10}'\n")
        fake.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "outside the mutable"):
            self.grade("assert False\n", check_runner_argv=["{worktree}/.venv/bin/python", "-I", "-B",
                        "{acceptance_runner}", "{check_path}"])
        self.assertFalse((self.base / "judge").exists())

    def test_venv_interpreter_symlink_to_owner_python_is_supported(self):
        linked = self.workspace / ".venv/bin/python"
        linked.parent.mkdir(parents=True)
        linked.symlink_to(Path(sys.executable).resolve())
        receipt = self.grade("assert True\n", check_runner_argv=["{worktree}/.venv/bin/python", "-I", "-B",
                             "{acceptance_runner}", "{check_path}"])
        self.assertEqual(receipt["result"]["status"], "passed", receipt)

    def test_wrapper_optimization_and_selectors_are_rejected(self):
        for argv in (["sh", "-c", "true", "{check_path}"],
                     [sys.executable, "-O", "{acceptance_runner}", "{check_path}"],
                     [sys.executable, "-I", "-c", "print('passed')"],
                     [sys.executable, "-I", "{acceptance_runner}", "{check_path}", "--collect-only"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                validate_check_runner(argv)

    def test_every_accepted_interpreter_name_can_prove_its_checks(self):
        # One interpreter-name rule configures the runner and reads its evidence back.
        root = self.base / "proof"
        root.mkdir()
        _write_inputs(root, [{"path": "acceptance.py", "content": _acceptance_launcher()}], "runner")

        def proves(name):
            command = shlex.join([name, "-I", "-B", ".task-effort/runner/acceptance.py", ".task-effort/checks/check.py"])
            return "passed" == _check_runs({"command_evidence": {"commands_complete": True,
                "commands": [{"command": command, "exit_code": 0}]}}, [{"path": "check.py"}], root)
        for name in ("python", "python3", "python3.11", "python3.11.4", "python.exe", "/opt/py/bin/python3.12.1"):
            with self.subTest(name=name):
                validate_check_runner([name, "-I", "-B", "{acceptance_runner}", "{check_path}"])
                self.assertTrue(proves(name))
        for name in ("python_fake", "pythonw", "python3.x", "python٣"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    validate_check_runner([name, "-I", "-B", "{acceptance_runner}", "{check_path}"])
                self.assertFalse(proves(name))

    def test_symlink_check_outside_workspace_is_rejected_before_execution(self):
        path = self.workspace / ".task-effort/checks/check.py"
        outside = self.base / "outside.py"
        outside.write_text("assert True\n")
        path.symlink_to(outside)
        with self.assertRaises(ValueError):
            run_checks(self.workspace, [{"path": "check.py"}], self.answer,
                       self.base / "judge", self.config)
        self.assertFalse((self.base / "judge").exists())
