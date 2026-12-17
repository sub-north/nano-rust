# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a trial and a baseline say of a selection without Python source: no import of modules was made
and no runtime audit can be declared, and a case skipped without a reason is usually the project's own."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nanolize import check_trial, execution
from nanolize.job_tools import freeze

NODE = ["node", "node_modules/vitest/vitest.mjs", "run"]


def plan(files, checks):
    return {"selection": {"kept": ["app", "empty"]},
            "capabilities": [{"id": "app", "files": files}, {"id": "empty", "files": []}, {"id": "left", "files": ["old.py"]}],
            "manifest": {"checks": [{"name": name, "argv": argv, "capabilities": ["app"]} for name, argv in checks]},
            "checks": {"retained": [{"name": name, "capabilities": ["app"]} for name, _ in checks]}}


def tried(*names, kind="check", **more):
    return [{"kind": kind, "name": name, "outcome": "passed", "status": "passed", **more} for name in names]


class TrialWordsTests(unittest.TestCase):
    def test_a_selection_without_python_source_says_what_the_trials_python_notions_mean(self):
        node = plan(["src/index.ts"], [("vitest", NODE), ("node-test", ["node", "--test"])])
        items = tried("vitest", "node-test") + [{"kind": "check", "name": "later", "outcome": "not_tried", "reason": "not_sampled"}]
        counted = check_trial.summarize(items)["checks_without_runtime_audit"]
        self.assertEqual(counted, 2)  # what the summary counted before: every check, though none can declare one
        said = check_trial.without_python(node, items)
        self.assertEqual(said["checks_without_runtime_audit"], 0)
        self.assertEqual({key: said["without_python"][key] for key in ("capabilities", "checks_tried")},
                         {"capabilities": 1, "checks_tried": 2})
        self.assertIn("made no import", said["without_python"]["note"])
        self.assertIn("runtime audit is asked only of a check that starts a Python interpreter", said["without_python"]["note"])
        # A check of such a project that does start a Python interpreter is still counted.
        mixed = plan(["src/index.ts"], [("vitest", NODE), ("script", ["python3", "tools/check.py"])])
        self.assertEqual(check_trial.without_python(mixed, tried("vitest", "script"))["checks_without_runtime_audit"], 1)
        self.assertEqual(check_trial.without_python(mixed, tried("vitest") + tried("script", runtime_audit="passed"))
                         ["checks_without_runtime_audit"], 0)

    def test_a_selection_with_python_source_is_summarized_as_before(self):
        for files in (["pkg/core.py"], ["pkg/core.py", "web/app.ts"], []):
            with self.subTest(files=files):
                self.assertEqual(check_trial.without_python(plan(files, [("tests", ["python3", "-m", "pytest"])]), tried("tests")), {})


class BaselineWordsTests(unittest.TestCase):
    RESULTS = [{"name": "vitest", "status": "passed", "cases": {"passed": 99, "skipped": 2, "executed": 99}}]
    PYTHON = ("This is a warning about the test environment (a package, a GPU build, a compiled extension or a device "
              "that is not there) and no issue of the baseline.")

    def told(self, ctx):
        said = []
        with patch.object(execution.checks_api, "_load_baseline", return_value={"results": self.RESULTS}), \
                patch.object(execution, "_event", lambda job, phase, message, **more: said.append(message)):
            freeze._say_unverified_on_original(ctx, {"original_baseline_path": "/unused/baseline.json", "issues": []})
        message, = said
        return message

    def ctx(self, files):
        return SimpleNamespace(job_dir=Path("/unused"), config={}, read=lambda name: plan(files, []))

    def test_cases_skipped_without_a_reason_are_not_called_the_environments_for_a_node_selection(self):
        message = self.told(self.ctx(["src/index.ts"]))
        self.assertTrue(message.startswith("On the original, 2 cases of 1 retained check were skipped (no reason stated)."))
        self.assertIn("it.skip and it.todo", message)
        self.assertIn("no issue of the baseline", message)
        self.assertNotIn("GPU build", message)
        self.assertTrue(message.endswith("(case_skips; missing, under case_errors and output_errors)."))

    def test_a_python_projects_warning_is_word_for_word_what_it_was(self):
        before = ("On the original, 2 cases of 1 retained check were skipped (no reason stated). A skipped case verifies "
                  "nothing and a check that fails on the original is no criterion, so this job verifies none of what they "
                  "cover. " + self.PYTHON + " The original baseline's record holds the reasons and the modules with each "
                  "check's result (case_skips; missing, under case_errors and output_errors).")
        # Also a selection of another language (it.skip is no word of Go's runner), as before the Node sentence.
        for ctx in (self.ctx(["pkg/core.py"]), self.ctx(["pkg/core.py", "web/app.ts"]), self.ctx([]), self.ctx(["cmd/main.go"]),
                    SimpleNamespace(job_dir=Path("/unused"), config={}),  # a plan that cannot be read
                    SimpleNamespace(job_dir=Path("/unused"), config={}, read=lambda name: {"selection": None})):
            with self.subTest(ctx=ctx):
                self.assertEqual(self.told(ctx), before)


class OnlyAMissingModuleTests(BaselineWordsTests):
    RESULTS = [{"name": "vitest", "status": "failed", "output_errors": [{"type": "ModuleNotFoundError", "origin": "other", "missing": "x"}]}]

    def test_cases_skipped_without_a_reason_are_not_called_the_environments_for_a_node_selection(self):
        # No case was skipped: a check that failed for a module that is not there is the environment's, for a
        # Node selection too (before, the sentence on it.skip stood in its place).
        message = self.told(self.ctx(["src/index.ts"]))
        self.assertIn(self.PYTHON, message)
        self.assertNotIn("it.skip", message)

    def test_a_python_projects_warning_is_word_for_word_what_it_was(self):
        self.assertIn(self.PYTHON, self.told(self.ctx(["pkg/core.py"])))


class TrialRunTests(unittest.TestCase):
    def test_a_trial_of_a_selection_without_python_source_says_so_in_its_summary(self):
        import subprocess
        import tempfile
        from nanolize.capabilities import plan_capabilities
        with tempfile.TemporaryDirectory() as directory:
            root, state = Path(directory).resolve() / "repo", Path(directory).resolve() / "state"
            (root / "src").mkdir(parents=True)
            (root / "src" / "index.mjs").write_text("export const one = 1\n")
            for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "files"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            manifest = {"schema_version": 1, "name": "Fixture", "goal": "Try the checks",
                        "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True, "paths": ["src/index.mjs"]}],
                        "checks": [{"name": "runs", "capabilities": ["app"], "compare": "output", "argv": ["true"]}]}
            record = check_trial.run(root, plan_capabilities(root, manifest, excluded=[]), allow_execution=True,
                                     settings={"state_root": str(state), "run_seconds": 300})
        summary = record["summary"]
        self.assertEqual((summary["passed"], summary["checks_without_runtime_audit"]), (1, 0))
        self.assertEqual({key: summary["without_python"][key] for key in ("capabilities", "checks_tried")},
                         {"capabilities": 1, "checks_tried": 1})


if __name__ == "__main__":
    unittest.main()
