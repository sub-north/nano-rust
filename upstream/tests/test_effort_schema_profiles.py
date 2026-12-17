# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the settings a task-effort study freezes and of the lexical boundaries of its
suite; no model calls."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from nanolize.effort_runner import default_runner
from nanolize.effort_schema import (
    STUDY_SETTINGS, artifact_path, design_schema, relative_path, study_settings, task_suite,
)
from nanolize.owner_process import ACCOUNT, CODEX_DEFAULTS


def fixture_suite():
    return {"schema_version": 2, "tasks": [
        {"id": "modify", "type": "modify", "title": "Composite modify", "prompt": "Change modify",
         "rubric": "Verify behavior", "fixtures": [{"path": "case/data.json", "content": "{}\n"}],
         "checks": [{"path": "verify.py", "content": "assert 2 + 2 == 4\n"}]}]}


def frozen_again(settings):
    """The frozen ``settings`` as a later measurement of their study reads them."""
    return study_settings({key: settings[key] for key in STUDY_SETTINGS})


class ProfileSettingsTests(unittest.TestCase):
    def config(self, **values):
        return study_settings({"model": "fixture-model", **values})

    def adapter(self, directory, text="#!/bin/sh\n"):
        """An owner's runner program in ``directory``."""
        runner = Path(directory, "adapter")
        runner.write_text(text)
        runner.chmod(0o755)
        return runner

    def test_defaults_are_lightweight_and_what_is_frozen_is_independently_copied(self):
        first = self.config()
        self.assertEqual(first["grading"], "lightweight")
        self.assertEqual(first["judge_timeout"], 120)
        self.assertIsNone(first["check_runner_argv"])
        self.assertEqual(frozen_again(first), first)
        argv = [sys.executable, "-I", "-B", "{acceptance_runner}", "{check_path}"]
        self.config(check_runner_argv=argv)["check_runner_argv"].append("--collect-only")
        self.assertEqual(self.config(check_runner_argv=argv)["check_runner_argv"],
                         [sys.executable, "-I", "-B", "{acceptance_runner}", "{check_path}"])
        self.assertIsNone(self.config()["check_runner_argv"])

    def test_invalid_grading_and_timeouts_are_rejected(self):
        values = [{"grading": x} for x in (None, "automatic", [], True)]
        values += [{key: x} for key in ("judge_timeout", "run_timeout") for x in (0, -1, True, float("nan"), float("inf"), "120")]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.config(**value)

    def test_judge_timeout_is_independent_of_solver_limit(self):
        config = self.config(run_timeout=30, judge_timeout=120)
        self.assertEqual(config["run_timeout"], 30)
        self.assertEqual(config["judge_timeout"], 120)

    def test_fixed_check_argv_and_supported_templates(self):
        argv = ["{worktree}/.venv/bin/python", "-I", "-B", "-u", "{acceptance_runner}", "{check_path}"]
        self.assertEqual(self.config(check_runner_argv=argv)["check_runner_argv"], argv)
        for bad in ("python -m checks", [], [1], [""], ["a\x00b"], ["{unknown}"],
                    ["{worktree.parent}"], ["{worktree[0]}"], ["{worktree!r}"],
                    ["{worktree:>10}"], ["{"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.config(check_runner_argv=bad)

    def test_a_replaced_runner_executable_changes_the_settings_digest(self):
        # Before: sides measured across a runner upgrade shared one settings digest.
        with tempfile.TemporaryDirectory() as directory:
            runner = self.adapter(directory)
            first = self.config(runner_argv=[str(runner)])
            runner.write_text("#!/bin/sh\nexit 0\n")
            self.assertNotEqual(frozen_again(first)["settings_sha256"], first["settings_sha256"])

    def test_a_runner_replaced_with_its_size_and_time_kept_changes_the_settings_digest(self):
        # Before: the binding was path, size and mtime, so a copy that kept them (cp -p, rsync -a) matched.
        with tempfile.TemporaryDirectory() as directory:
            runner = self.adapter(directory, "#!/bin/sh\nexit 0\n")
            first = self.config(runner_argv=[str(runner)])
            stat = runner.stat()
            replacement = Path(directory, "new")  # rsync -a: a new file with the old times, renamed into place
            replacement.write_text("#!/bin/sh\nexit 1\n")
            replacement.chmod(0o755)
            os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            os.replace(replacement, runner)
            self.assertNotEqual(frozen_again(first)["settings_sha256"], first["settings_sha256"])

    def test_codex_config_model_is_not_a_pin_for_a_custom_adapter(self):
        # A model from the Codex user config is a pin only where it is passed.
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model="config-model"\nmodel_reasoning_effort="high"\n')
            adapter = str(self.adapter(home))
            # As in a process an owner started: the file is read there, and still no pin for an adapter.
            with patch.dict(os.environ, {"CODEX_HOME": home, CODEX_DEFAULTS: ACCOUNT}):
                custom = study_settings({"runner_argv": [adapter, "{worktree}"]})
                default = study_settings({})
                argv = study_settings({"runner_argv": [adapter, "--model", "argv-model"]})
                owner = study_settings({"runner_argv": [adapter], "model": "owner-model"})
        self.assertEqual((custom["model"], custom["reasoning_effort"]), (None, None))
        self.assertEqual(default["model"], "config-model")
        self.assertIn("config-model", default_runner(default))  # The default runner passes it.
        self.assertEqual(argv["model"], "argv-model")
        self.assertEqual(owner["model"], "owner-model")

    def test_unsupported_check_runner_protocol_is_rejected_before_anything_is_frozen(self):
        suffix = ["{acceptance_runner}", "{check_path}"]
        for argv in (["sh", "-c", "true", *suffix], ["wrapper", "-I", *suffix],
                     ["python_fake", "-I", *suffix], ["python", *suffix],
                     ["python", "-I", "-O", *suffix], ["python", "-I", "-c", "pass", *suffix],
                     ["python", "-I", "{check_path}", "{acceptance_runner}"],
                     ["python", "-I", *suffix, "extra"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.config(check_runner_argv=argv)

    def test_one_pattern_accepts_publishable_settings_and_rejects_others_before_any_call(self):
        # Before: any name was accepted and publication rejected "@" after all paid work.
        for model in ("claude-sonnet-4@20250514", "gpt-5.1-codex", "org/model:tag"):
            self.assertEqual(study_settings({"model": model, "reasoning_effort": "high"})["model"], model)
        for model in ("has space", "semi;colon", "x" * 101, "line\nbreak"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                study_settings({"model": model})
        with self.assertRaises(ValueError):
            study_settings({"model": "fixture-model", "reasoning_effort": "very high"})


class OwnerModelTests(unittest.TestCase):
    """The model of the built-in runner where the command names none: the owner's Codex default."""

    def test_settings_freeze_and_owner_model_resolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            (home / "config.toml").write_text('model="fixed-model"\nmodel_reasoning_effort="high"\nsecret="not-read"\n')
            # The owner's Codex defaults are read in a process an owner started (owner_process).
            with patch.dict(os.environ, {"CODEX_HOME": str(home), CODEX_DEFAULTS: ACCOUNT}):
                first = study_settings()
                self.assertEqual(first["model"], "fixed-model")
                self.assertEqual(first["reasoning_effort"], "high")
                self.assertNotIn("secret", json.dumps(first))
                (home / "config.toml").write_text('model="changed-model"\n')
                self.assertEqual(frozen_again(first), first)  # what was frozen is not read from the account again
                self.assertEqual(study_settings()["model"], "changed-model")

    def test_settings_frozen_in_a_process_no_owner_started_take_no_model_from_the_account(self):
        # Before: freezing task-effort settings read $CODEX_HOME/config.toml in every process, so a test
        # run on a machine with a Codex configuration froze that account's model into its jobs.
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model="account-model"\nmodel_reasoning_effort="high"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home}):
                os.environ.pop(CODEX_DEFAULTS, None)
                unmarked = study_settings()
                with patch.dict(os.environ, {CODEX_DEFAULTS: ACCOUNT}):
                    marked = study_settings()
        self.assertEqual((unmarked["model"], unmarked["reasoning_effort"]), (None, None))
        self.assertEqual((marked["model"], marked["reasoning_effort"]), ("account-model", "high"))

    def test_settings_take_the_model_of_the_profile_the_owners_configuration_selects(self):
        # Before: the settings took the file's top-level model while the other sessions of the built-in
        # command ran on the selected profile's, as the owner's own Codex sessions do.
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model="top"\nmodel_reasoning_effort="medium"\nprofile="work"\n'
                                                 '[profiles.work]\nmodel="work-model"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home, CODEX_DEFAULTS: ACCOUNT}):
                frozen = study_settings()
                level = study_settings({"reasoning_effort": "low"})
            Path(home, "config.toml").write_text('model="two words"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home, CODEX_DEFAULTS: ACCOUNT}), \
                    self.assertRaisesRegex(ValueError, "model"):
                study_settings()  # a name that cannot be published is refused as before, not dropped
        self.assertEqual((frozen["model"], frozen["reasoning_effort"]), ("work-model", "medium"))
        self.assertEqual((level["model"], level["reasoning_effort"]), ("work-model", "low"))


class ConfiguredSuiteTests(unittest.TestCase):
    def test_the_schema_of_a_design_is_made_anew_for_each_caller(self):
        schema = design_schema(["modify"], 1)
        task = schema["properties"]["tasks"]["items"]["properties"]
        self.assertEqual(task_suite(fixture_suite()), fixture_suite())
        task["prompt"]["maxLength"] = 1
        self.assertEqual(design_schema(["modify"], 1)["properties"]["tasks"]["items"]["properties"]["prompt"]["maxLength"],
                         16000)

    def test_the_types_of_a_design_are_a_nonempty_unique_subset_of_the_task_types(self):
        for kinds in ([], ["modify", "modify"], ["unknown"], "modify", [1]):
            with self.subTest(kinds=kinds), self.assertRaises(ValueError):
                design_schema(kinds, 1)

    def test_unsafe_cross_group_and_double_prefix_paths_rejected(self):
        values = ["../secret", "/absolute", "C:/absolute", "a\\b", "a//b", "a/./b", "a\nb",
                  ".task-effort/inputs/../checks/a.py", ".task-effort/inputs/",
                  ".task-effort/inputs/.task-effort/inputs/a", ".task-effort/inputs/.git/config",
                  ".task-effort/checks/file.py", ".task-effort/runner/acceptance.py"]
        for name in values:
            value = fixture_suite()
            value["tasks"][0]["fixtures"][0]["path"] = name
            with self.subTest(path=name), self.assertRaises(ValueError):
                task_suite(value)
        value = fixture_suite()
        value["tasks"][0]["checks"][0]["path"] = ".task-effort/inputs/check.py"
        with self.assertRaises(ValueError):
            task_suite(value)

    def test_duplicate_alias_and_file_directory_conflicts_rejected(self):
        for paths in (("case/data.json", ".task-effort/inputs/case/data.json"),
                      ("case", "case/data.json"), ("case/data.json", "case")):
            value = fixture_suite()
            value["tasks"][0]["fixtures"] = [{"path": p, "content": "data"} for p in paths]
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                task_suite(value)

    def test_symlink_declarations_and_runtime_control_symlinks_rejected(self):
        value = fixture_suite()
        value["tasks"][0]["fixtures"][0]["symlink_target"] = "elsewhere"
        with self.assertRaises(ValueError):
            task_suite(value)
        from nanolize.effort import BenchmarkIntegrityError, _write_inputs
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            workspace.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (workspace / ".task-effort").mkdir()
            (workspace / ".task-effort/inputs").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(BenchmarkIntegrityError):
                _write_inputs(workspace, [{"path": "file.txt", "content": "must not write"}], "inputs")
            self.assertEqual(list(outside.iterdir()), [])

    def test_artifacts_allow_only_output_control_namespaces(self):
        for group in ("scratch", "solutions", "answers", "outputs", "artifacts"):
            self.assertTrue(artifact_path(".task-effort/" + group + "/nested/result.json"))
        self.assertTrue(artifact_path("output/result.json"))
        for value in (".task-effort/inputs/a", ".task-effort/checks/a.py", ".task-effort/runner/a.py",
                      ".task-effort/private/a", ".task-effort/answers/../inputs/a", ".task-effort/answers/",
                      ".task-effort/answers/.git/config", "C:/outside", "/outside", "a\x00b"):
            with self.subTest(path=value):
                self.assertFalse(artifact_path(value))
        self.assertFalse(relative_path(".task-effort/answers/result.txt"))


if __name__ == "__main__":
    unittest.main()
