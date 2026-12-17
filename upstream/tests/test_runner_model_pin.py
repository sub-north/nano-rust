# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What nanolize reads out of a runner command that starts a Python module.

The Claude Code adapters are run as ``python -P -m nanolize.runners.<name>``. Whoever reads a model
out of a runner command (``-m``/``--model``: effort_schema._runner_model) took the module's name for
one, so a task assessment with the role adapter as its runner counted as pinned to the model
"nanolize.runners.claude_role" and never stopped as unresolved. And such a command without ``-P``
imports from the session's workspace before the adapter's first line runs, so it is refused where
runner commands are accepted (runners.require_safe_start).
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from nanolize import doctor, effort_runner, effort_schema, execution, leaf_test_validity, review_chat
from nanolize.runners import UNSAFE_START, require_safe_start, started_module
from nanolize.strategies import controller as controller_strategy

MODEL = "claude-test-model"


def as_started(argv, directory):
    """The adapter command ``argv`` with an interpreter that exists and a settings file in ``directory``
    in place of the ones its text only names: what stays is how the command starts its module."""
    settings = Path(directory, "claude-settings.json")
    settings.write_text("{}\n")
    return [sys.executable, *(str(settings) if Path(item).name.endswith("settings.json") else item for item in argv[1:])]


class ModelPinTests(unittest.TestCase):
    """``python -m nanolize.runners.<name>`` in a runner command names a module to run, never a model."""
    ADAPTER = ["/path/to/python", "-P", "-m", "nanolize.runners.claude_role", "--settings", "/path/to/claude-settings.json",
               "{result_path}", "{schema_path}"]
    AUTHOR = ["/path/to/python", "-P", "-m", "nanolize.runners.claude_author", "--settings", "/path/to/claude-settings.json"]

    def test_the_interpreters_module_flag_is_no_model_and_every_other_pin_still_is(self):
        for argv, model in ((self.ADAPTER, None), (self.AUTHOR, None), ([*self.ADAPTER, "--model", "pinned"], "pinned"),
                            (["python3.11", "-X", "utf8", "-m", "package.module"], None),
                            (["python", "adapter.py", "-m", "pinned"], "pinned"),  # an argument of the owner's script
                            (["python", "-c", "run()", "-m", "pinned"], "pinned"),
                            (["codex", "exec", "-m", "pinned", "-"], "pinned"), (["my-runner", "-m", "pinned"], "pinned"),
                            (["python", "-m", "adapter", "--model=pinned"], "pinned"), (["codex", "exec", "-"], None),
                            # The interpreter need not come first: a launcher in front of it changes nothing.
                            (["uv", "run", *self.ADAPTER], None), (["env", "LANG=C", *self.ADAPTER], None),
                            (["nice", "-n", "19", *self.ADAPTER], None), (["timeout", "600", *self.AUTHOR], None),
                            (["conda", "run", "-n", "work", "python3", "-Pm", "nanolize.runners.claude_role"], None),
                            (["uv", "run", "python", "-P", "-m", "nanolize.runners.claude_role", "--model", "pinned"], "pinned"),
                            # A program whose name only begins like an interpreter's is the owner's own runner.
                            (["python-runner", "-m", "pinned"], "pinned"), (["./python_wrapper.sh", "-m", "pinned"], "pinned"),
                            # Whatever the command, the name of one of nanolize's adapters is no model.
                            (["launcher", "-m", "nanolize.runners.claude_role"], None)):
            with self.subTest(argv=argv):
                self.assertEqual(effort_schema._runner_model(argv), model)

    def test_a_task_effort_runner_that_is_the_role_adapter_pins_no_model_by_its_command(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = as_started(self.ADAPTER, directory)  # a study freezes a runner that can be started
            frozen = effort_schema.study_settings({"runner_argv": adapter})
            self.assertIsNone(frozen["model"])  # so a study is refused as unpinned unless the owner names the model
            named = effort_schema.study_settings({"runner_argv": adapter, "model": MODEL})
            self.assertEqual(named["model"], MODEL)

    def test_a_job_whose_author_is_the_adapter_hands_no_module_name_to_codex(self):
        # Fact writers and test designers: skipped without a runner of their own, never run as codex with that "model".
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(execution, "_event") as said:
            config = {"runner_argv": self.AUTHOR, "check_validation": {"runner_argv": None}}
            self.assertIsNone(execution._leaf_runner(config, Path(directory)))
            self.assertEqual(said.call_args.kwargs["event_codes"], ["leaf_runner_unconfigured"])
            codex = execution._leaf_runner({**config, "runner_argv": ["codex", "exec", "-m", "pinned", "-"]}, Path(directory))
            self.assertEqual(codex["model"], "pinned")
        # The controller: refused without a runner of its own; with codex as the author, codex's model.
        with self.assertRaisesRegex(ValueError, "needs controller_policy.runner_argv"):
            controller_strategy.normalize_policy({}, job_runner=self.AUTHOR)
        default = controller_strategy._runner(controller_strategy.normalize_policy({}, job_runner=["codex"]),
                                              {"runner_argv": ["codex", "exec", "-m", "pinned", "-"]})
        self.assertEqual(default["runner_argv"][default["runner_argv"].index("--model") + 1], "pinned")
        # The review page's chat: the default codex run, without a model.
        chat = review_chat.runner(mock.Mock(_config={"runner_argv": self.AUTHOR, "strategy": {}}))
        self.assertEqual((chat[0], "--model" in chat, "nanolize.runners.claude_author" in chat), ("codex", False, False))

    def test_the_built_in_controller_command_keeps_the_model_and_the_level_it_names_for_the_record(self):
        # Three reports: the command named gpt-6-astra and xhigh, and the call's record said model null,
        # reasoning null, "unresolved" and "owner_adapter". The settings were used to build the command
        # and then dropped; and the read-only form of the built-in command was never recognised as built in.
        with mock.patch.object(effort_runner, "owner_defaults", return_value={"reasoning_effort": "xhigh"}):
            decides = controller_strategy._runner(controller_strategy.normalize_policy({}, job_runner=["codex"]),
                                                  {"runner_argv": ["codex", "exec", "-m", "pinned", "-"]})
            unnamed = controller_strategy._runner(controller_strategy.normalize_policy({}, job_runner=["codex"]),
                                                  {"runner_argv": ["codex", "exec", "-"]})
        argv = decides["runner_argv"]
        self.assertEqual((argv[argv.index("--model") + 1], 'model_reasoning_effort="xhigh"' in argv,
                          argv[argv.index("--sandbox") + 1]), ("pinned", True, "read-only"))  # the command is what it was
        self.assertEqual((decides["model"], decides["reasoning_effort"]), ("pinned", "xhigh"))
        settings = effort_runner._settings(decides)
        self.assertEqual({key: settings[key] for key in ("model", "reasoning_effort", "model_pinned", "transport",
                                                         "model_pin_source", "nested_agent_enforcement", "sandbox")},
                         {"model": "pinned", "reasoning_effort": "xhigh", "model_pinned": True, "transport": "codex_exec",
                          "model_pin_source": "explicit_cli_argument", "nested_agent_enforcement": "cli_feature_disabled",
                          "sandbox": "read-only"})
        # A job whose runner names no model, on an account that configures none: built in, and no pin claimed.
        self.assertEqual((unnamed["model"], unnamed["reasoning_effort"]), (None, "xhigh"))
        settings = effort_runner._settings(unnamed)
        self.assertEqual((settings["transport"], settings["model_pinned"], settings["model_pin_source"]),
                         ("codex_exec", False, "unresolved"))
        # An owner's own controller command is recorded as that, with nothing read into it.
        adapter = ["/opt/bin/owner-agent", "--model", "theirs", "{result_path}", "{schema_path}"]
        with mock.patch.object(effort_runner, "owner_defaults", return_value={"model": "owner-model", "reasoning_effort": "xhigh"}):
            own = controller_strategy._runner(
                controller_strategy.normalize_policy({"runner_argv": adapter}, job_runner=["codex"]),
                {"runner_argv": ["codex", "exec", "-m", "pinned", "-"]})
        settings = effort_runner._settings(own)
        self.assertEqual((own["runner_argv"], own["model"], own["reasoning_effort"], settings["transport"],
                          settings["model_pin_source"], settings["sandbox"]),
                         (adapter, None, None, "owner_adapter", "unresolved", None))


    def test_a_job_runner_that_names_an_empty_model_gives_the_controller_none(self):
        # Review: `--model=` or `-m ""` in a job's runner names no model. The controller's command was built
        # without one, as it always was, but the empty text was handed on beside it and refused as an
        # invalid model: the round raised where it used to run.
        policy = controller_strategy.normalize_policy({}, job_runner=["codex"])
        for argv in (["codex", "exec", "--model=", "-"], ["codex", "exec", "-m", "", "-"]):
            with self.subTest(argv=argv):
                with mock.patch.object(effort_runner, "owner_defaults", return_value={}):
                    decides = controller_strategy._runner(policy, {"runner_argv": argv})
                self.assertEqual((decides["model"], decides["reasoning_effort"], "--model" in decides["runner_argv"]),
                                 (None, None, False))
                settings = effort_runner._settings(decides)
                self.assertEqual((settings["transport"], settings["model_pin_source"]), ("codex_exec", "unresolved"))
                # Where the owner's Codex configuration names a model, that one applies, as for a runner that names none.
                with mock.patch.object(effort_runner, "owner_defaults", return_value={"model": "owner-model"}):
                    decides = controller_strategy._runner(policy, {"runner_argv": argv})
                self.assertEqual(decides["model"], "owner-model")


class SafeStartTests(unittest.TestCase):
    """An adapter command without -P is refused wherever a runner command is accepted."""
    SAFE = (["/path/to/python", "-P", "-m", "nanolize.runners.claude_role", "--settings", "/path/to/settings.json"],
            ["python3", "-I", "-m", "nanolize.runners.claude_author"], ["python", "-BPm", "nanolize.runners.claude_role"],
            ["uv", "run", "python", "-X", "utf8", "-P", "-m", "nanolize.runners.claude_controller"],
            ["python", "-m", "another.package"], ["python", "runner.py", "-m", "nanolize.runners.claude_role"],
            ["codex", "exec", "-m", "nanolize.runners.claude_role"], ["codex", "exec", "-"])
    UNSAFE = (["/path/to/python", "-m", "nanolize.runners.claude_role", "--settings", "/path/to/settings.json"],
              ["python3.11", "-B", "-m", "nanolize.runners.claude_author"], ["python", "-mnanolize.runners.claude_role"],
              ["python", "-Bm", "nanolize.runners.claude_controller"], ["uv", "run", "python", "-m", "nanolize.runners.claude_role"],
              ["env", "LANG=C", "python3", "-X", "utf8", "-m", "nanolize.runners.claude_role", "-P"])

    def test_what_a_python_command_starts_is_read_as_the_interpreter_reads_it(self):
        self.assertEqual(started_module(["python", "-P", "-m", "package.module", "-m", "x"]),
                         {"index": 2, "module": "package.module", "plain": True, "safe": True})
        self.assertEqual(started_module(["env", "A=1", "pypy3", "-Xdev", "-mpackage.module"]),
                         {"index": 4, "module": "package.module", "plain": False, "safe": False})
        for argv in (["python", "script.py", "-m", "x"], ["python", "-c", "pass", "-m", "x"], ["python"], ["codex", "-m", "x"],
                     ["python", "-", "-m", "x"], []):
            with self.subTest(argv=argv):
                self.assertIsNone(started_module(argv))

    def test_only_an_adapter_started_without_p_is_refused(self):
        for argv in self.SAFE:
            with self.subTest(argv=argv):
                require_safe_start(argv)
        for argv in self.UNSAFE:
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, "python -P"):
                    require_safe_start(argv)

    def test_every_place_that_accepts_a_runner_command_refuses_it(self):
        unsafe, safe = self.UNSAFE[0], self.SAFE[0]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        accepting = {
            "the author's": lambda argv: execution._runner_argv(argv),
            "a role's, a designer's, a controller's": lambda argv: effort_runner.normalize_runner_config({"runner_argv": argv}),
            "the controller policy's": lambda argv: controller_strategy.normalize_policy({"runner_argv": argv}, job_runner=safe),
            "the leaf test policy's": lambda argv: leaf_test_validity.validate_policy({"runner_argv": argv}),
            "a task-effort study's": lambda argv: effort_schema.study_settings({
                "runner_argv": as_started(argv, directory.name), "model": MODEL}),
        }
        for name, accept in accepting.items():
            with self.subTest(place=name):
                with self.assertRaises(ValueError) as refused:
                    accept(unsafe)
                self.assertEqual(str(refused.exception), UNSAFE_START)
                accept(safe)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError) as refused:
            doctor.task_doctor(directory, runner_argv=unsafe)
        self.assertEqual(str(refused.exception), UNSAFE_START)


if __name__ == "__main__":
    unittest.main()
