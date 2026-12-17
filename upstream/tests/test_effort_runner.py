# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport, metering and lifecycle tests use explicit synthetic executables."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nanolize.effort_runner import (
    command_evidence_from_events, default_runner, normalize_runner_config,
    recover_receipt, run_agent, usage_from_events,
)
from nanolize.execution_backends import process_identity, process_matches
from nanolize.owner_process import ACCOUNT, CODEX_DEFAULTS

OWNER = {CODEX_DEFAULTS: ACCOUNT}  # the environment of a process an owner started through nanolize's commands


SCHEMA = {"type": "object", "required": ["answer"], "additionalProperties": False,
          "properties": {"answer": {"type": "string", "minLength": 1}}}


def event(usage, **more):
    return json.dumps({"type": "turn.completed", "usage": usage, **more})


class UsageTests(unittest.TestCase):
    def test_all_turns_cached_and_reasoning_are_not_double_counted(self):
        text = "\n".join([
            '{"type":"thread.started","thread_id":"fresh-session"}',
            event({"input_tokens": 100, "output_tokens": 25, "cached_input_tokens": 80,
                   "output_tokens_details": {"reasoning_tokens": 20}}),
            event({"input_tokens": 50, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 30}}),
        ])
        usage = usage_from_events(text)
        self.assertEqual(usage["status"], "complete")
        self.assertEqual(usage["total_tokens"], 185)
        self.assertEqual(usage["cached_input_tokens"], 110)
        self.assertEqual(usage["reasoning_output_tokens"], 20)
        self.assertEqual(usage["observed_turns"], 2)

    def test_last_message_claim_is_not_metering(self):
        usage = usage_from_events(json.dumps({"type": "item.completed", "item": {
            "type": "agent_message", "text": '{"input_tokens":10,"output_tokens":2}'}}))
        self.assertEqual(usage["status"], "unavailable")
        self.assertIsNone(usage["total_tokens"])

    def test_failed_missing_invalid_and_nested_usage_are_not_complete(self):
        valid = event({"input_tokens": 10, "output_tokens": 2})
        cases = [valid + '\n{"type":"turn.failed"}', valid + "\nnot JSON",
                 valid + '\n{"type":"item.completed","item":{"type":"collab_tool_call"}}']
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(usage_from_events(text)["status"], "partial")
        self.assertEqual(usage_from_events(valid, process_succeeded=False)["status"], "partial")
        for invalid in [{"input_tokens": True, "output_tokens": 2}, {"input_tokens": -1, "output_tokens": 2},
                        {"input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 11},
                        {"input_tokens": 10, "output_tokens": 2, "reasoning_output_tokens": 3}]:
            self.assertEqual(usage_from_events(event(invalid))["status"], "unavailable")

    def test_explicit_adapter_aggregate_never_mixes_with_turn_totals(self):
        aggregate = json.dumps({"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls",
                                "complete": True, "usage": {"input_tokens": 100, "output_tokens": 20}})
        self.assertEqual(usage_from_events(aggregate)["total_tokens"], 120)
        self.assertEqual(usage_from_events(aggregate)["source"], "adapter_all_calls")
        mixed = usage_from_events(aggregate + "\n" + event({"input_tokens": 100, "output_tokens": 20}))
        self.assertEqual(mixed["status"], "unavailable")
        self.assertEqual(mixed["reason"], "ambiguous_aggregate_and_turn_usage")

    def test_command_evidence_uses_completed_exit_codes_and_deduplicates_ids(self):
        command = json.dumps({"type": "item.completed", "item": {"id": "a", "type": "command_execution", "exit_code": 0, "command": "python check.py"}})
        text = "\n".join([command, command,
            json.dumps({"type": "nanolize.command", "schema_version": 1, "command_id": "b", "exit_code": 1, "command": "python failed.py"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "I ran 99 tests"}})])
        evidence = command_evidence_from_events(text)
        self.assertEqual(evidence["command_count"], 2)
        self.assertEqual(evidence["successful_commands"], 1)
        self.assertEqual(evidence["failed_commands"], 1)
        self.assertEqual([item["command"] for item in evidence["commands"]], ["python check.py", "python failed.py"])
        self.assertTrue(evidence["commands_complete"])

    def test_fixed_fresh_runner_rejects_resume_and_shell(self):
        runner = default_runner({"model": "fixed-model", "reasoning_effort": "high"})
        self.assertIn("--ephemeral", runner)
        self.assertIn("--ignore-user-config", runner)
        self.assertIn("multi_agent", runner)
        self.assertIn("fixed-model", runner)
        for argv in [["codex", "exec", "resume", "--last"], ["bash", "-c", "echo unsafe"]]:
            with self.assertRaises(ValueError):
                normalize_runner_config({"runner_argv": argv})
        with self.assertRaises(ValueError):
            normalize_runner_config({"run_timeout": float("nan")})

    def test_the_built_in_runner_keeps_the_owners_configured_model_and_reasoning_level(self):
        # Before: with no model named, the built-in command had --ignore-user-config and named neither,
        # so fact writers, test designers and the controller ran on Codex's stock model and level while
        # the author ran on the owner's configured ones.
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model = "owner-model"\nmodel_reasoning_effort = "high"\n'
                                                 '[mcp_servers.tool]\ncommand = "tool"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home, **OWNER}):
                config, pinned = normalize_runner_config({}), normalize_runner_config({"model": "job-model"})
                level = normalize_runner_config({"reasoning_effort": "low"})
                own = normalize_runner_config({"runner_argv": ["agent", "{result_path}"]})
                frozen = normalize_runner_config({"settings_sha256": "0" * 64})
                self.assertEqual(config["runner_argv"], default_runner(config))  # a call's record still knows the built-in command
        argv = config["runner_argv"]
        self.assertIn("--ignore-user-config", argv)  # nothing else of the configuration reaches a session
        self.assertEqual((argv[argv.index("--model") + 1], 'model_reasoning_effort="high"' in argv), ("owner-model", True))
        self.assertEqual((config["model"], config["reasoning_effort"]), ("owner-model", "high"))
        # What the caller names stays: the model a job's own runner pins, a level the owner gave.
        self.assertEqual((pinned["model"], pinned["reasoning_effort"]), ("job-model", "high"))
        self.assertEqual((level["model"], level["reasoning_effort"]), ("owner-model", "low"))
        # An owner's own command is given nothing, and frozen task settings are used as they were frozen.
        self.assertEqual((own["runner_argv"], own["model"], own["reasoning_effort"]), (["agent", "{result_path}"], None, None))
        self.assertEqual((frozen["model"], "--model" in frozen["runner_argv"]), (None, False))

    def test_the_owners_profile_comes_first_and_a_configuration_that_cannot_be_read_changes_nothing(self):
        from nanolize.effort_runner import owner_defaults, with_owner_defaults
        with tempfile.TemporaryDirectory() as home:
            with patch.dict(os.environ, {"CODEX_HOME": home, **OWNER}):
                self.assertEqual(owner_defaults(), {})  # no file
                self.assertNotIn("--model", normalize_runner_config({})["runner_argv"])
                Path(home, "config.toml").write_text('model = "top"\nmodel_reasoning_effort = "medium"\nprofile = "work"\n'
                                                     '[profiles.work]\nmodel = "work-model"\n[profiles.other]\nmodel = "x"\n')
                self.assertEqual(owner_defaults(), {"model": "work-model", "reasoning_effort": "medium"})
                self.assertEqual(with_owner_defaults({"model": "job-model"}), {"model": "job-model", "reasoning_effort": "medium"})
                Path(home, "config.toml").write_text('model = 7\nmodel_reasoning_effort = ""\n')
                self.assertEqual(owner_defaults(), {})  # values no command line takes
                Path(home, "config.toml").write_text("model = \n")
                self.assertEqual(owner_defaults(), {})  # not TOML

    def test_the_controller_and_the_chat_of_a_codex_job_take_the_owners_model_and_another_jobs_chat_does_not(self):
        from unittest import mock
        from nanolize import review_chat
        from nanolize.strategies import controller as controller_strategy
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model = "owner-model"\nmodel_reasoning_effort = "high"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home, **OWNER}):
                job = {"runner_argv": ["codex", "exec", "-"]}  # the job's own runner names no model
                decides = controller_strategy._runner(controller_strategy.normalize_policy({}, job_runner=["codex"]), job)
                chat = review_chat.runner(mock.Mock(_config={**job, "strategy": {}}))
                pinned = review_chat.runner(mock.Mock(_config={"runner_argv": ["codex", "exec", "--model", "job-model"],
                                                               "strategy": {}}))
                other = review_chat.runner(mock.Mock(_config={"runner_argv": ["/opt/bin/claude", "-p"], "strategy": {}}))
        for argv in (decides["runner_argv"], chat):
            self.assertEqual((argv[argv.index("--model") + 1], 'model_reasoning_effort="high"' in argv,
                              argv[argv.index("--sandbox") + 1]), ("owner-model", True, "read-only"))
        self.assertEqual(pinned[pinned.index("--model") + 1], "job-model")  # the job's own pin comes first
        self.assertNotIn("--model", other)  # codex cannot run another runner's model, and is given none here

    def test_a_process_no_owner_started_reads_nothing_of_the_accounts_codex_configuration(self):
        # Before: every process that built the built-in runner read the account's file, so a test run
        # on a machine with a Codex configuration built other commands than one on a machine without.
        from nanolize import cli, execution, owner_process
        from nanolize.effort_runner import owner_defaults
        with tempfile.TemporaryDirectory() as home:
            Path(home, "config.toml").write_text('model = "owner-model"\nmodel_reasoning_effort = "high"\n')
            with patch.dict(os.environ, {"CODEX_HOME": home}):
                os.environ.pop(owner_process.CODEX_DEFAULTS, None)
                self.assertEqual(owner_defaults(), {})  # a library call, as every test is
                self.assertEqual(normalize_runner_config({})["runner_argv"], default_runner())
                self.assertNotIn(owner_process.CODEX_DEFAULTS, execution._worker_environment(scheduler=False))
                # A command of nanolize that is called with an argv is a caller's, not a process's entry.
                with patch.object(owner_process, "begin") as begun, patch("sys.stdout"):
                    cli.main(["count-tokens", home])
                    self.assertFalse(begun.called)
                    with patch.object(sys, "argv", ["nanolize", "count-tokens", home]):
                        cli.main()
                    self.assertEqual(begun.call_count, 1)
                # The owner's command marks its process, and the job's worker inherits the mark.
                owner_process.begin()
                self.assertEqual(owner_defaults(), {"model": "owner-model", "reasoning_effort": "high"})
                self.assertEqual(execution._worker_environment(scheduler=False)[owner_process.CODEX_DEFAULTS], "account")
            # An owner who set the variable to something else keeps Codex's own defaults.
            with patch.dict(os.environ, {"CODEX_HOME": home, owner_process.CODEX_DEFAULTS: "off"}):
                owner_process.begin()
                self.assertEqual((os.environ[owner_process.CODEX_DEFAULTS], owner_defaults()), ("off", {}))

    def test_long_helper_command_preserves_receipt_without_proving_acceptance(self):
        helper = "python -c " + "x" * 5000
        evidence = command_evidence_from_events(json.dumps({"type": "nanolize.command", "schema_version": 1,
            "command_id": "helper", "exit_code": 0, "command": helper}))
        self.assertTrue(evidence["commands_complete"])
        record = evidence["commands"][0]
        self.assertIsNone(record["command"])
        self.assertTrue(record["command_body_omitted"])
        self.assertEqual(record["command_characters"], len(helper))
        self.assertEqual(len(record["command_sha256"]), 64)

    def test_auth_home_and_allocated_resources_are_preserved_without_api_secrets(self):
        from nanolize.effort_runner import _environment
        with patch.dict(os.environ, {"CODEX_HOME": "/tmp/fixture-codex-auth-home", "CUDA_VISIBLE_DEVICES": "2",
                                     "SLURM_JOB_ID": "123", "OPENAI_API_KEY": "never-copy-this"}):
            environment = _environment()
        self.assertEqual(environment["CODEX_HOME"], "/tmp/fixture-codex-auth-home")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(environment["SLURM_JOB_ID"], "123")
        self.assertNotIn("OPENAI_API_KEY", environment)


@unittest.skipUnless(sys.platform.startswith("linux") or sys.platform == "darwin", "Owned lifecycle requires Linux or macOS")
class SchemaPatternTests(unittest.TestCase):
    def test_a_pattern_anchored_at_both_ends_holds_for_the_whole_value(self):
        # Review: a schema's pattern was looked for with re.search, where "$" also stands before a final line
        # break. "^[a-z-]+$" took "fix-1\n"-like values that the rule the pattern states refuses. A pattern
        # is read as JSON Schema reads it: "$" is the end of the value.
        from nanolize.effort_runner import _validate

        def takes(pattern, value):
            try:
                _validate(value, {"type": "string", "pattern": pattern})
                return True
            except ValueError:
                return False
        for pattern, value, expected in (
                ("^[a-z0-9-]+$", "fix-1", True), ("^[a-z0-9-]+$", "fix-1\n", False), ("^[a-z0-9-]+$", "fix 1", False),
                ("^(?:a|bc)$", "bc", True), ("^(?:a|bc)$", "bc\n", False), ("^(?:a|bc)$", "abc", False),
                ("^[\\s\\S]*$", "two\nlines\n", True),      # the value's own line breaks are the pattern's to take
                ("^a[|]b$", "a|b", True), ("^a[|]b$", "a|b\n", False), ("^a\\|b$", "a|b\n", False),
                # Not anchored at both ends: found anywhere in the value, as before.
                ("b", "abc", True), ("^a", "abc", True), ("c$", "abc", True), ("^a|b$", "ab", True), ("^a|b$", "cb", True),
                ("^a|b$", "ca", False), ("^a\\$", "a$x", True)):
            with self.subTest(pattern=pattern, value=value):
                self.assertEqual(takes(pattern, value), expected)


class HandedSchemaTests(unittest.TestCase):
    def test_a_runner_is_handed_a_schema_whose_objects_require_every_property(self):
        # A job with Codex runners designed no test: codex exec --output-schema answered HTTP 400,
        # "'required' is required to include every key in properties. Missing 'content'", for the
        # designer's schema, whose content may be left out. The file a runner gets now names every
        # property as required and lets an optional one be null; a null is read as the property left out.
        from nanolize.effort_runner import _validate, answered, given
        schema = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {
            "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["path"],
                                       "properties": {"path": {"type": "string"},
                                                      "content": {"type": "string", "maxLength": 9},
                                                      "kind": {"enum": ["a", "b"]},
                                                      "note": {"type": ["string", "null"]}}}}}}
        before = json.dumps(schema, sort_keys=True)
        handed = given(schema)
        item = handed["properties"]["items"]["items"]
        self.assertEqual(item["required"], ["path", "content", "kind", "note"])
        self.assertEqual(item["properties"], {"path": {"type": "string"},
                                              "content": {"type": ["string", "null"], "maxLength": 9},
                                              "kind": {"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]},
                                              "note": {"type": ["string", "null"]}})
        self.assertEqual(json.dumps(schema, sort_keys=True), before)  # the schema itself stays as it is
        self.assertEqual(given(SCHEMA), SCHEMA)  # one that requires every property already is handed on unchanged
        answer = {"items": [{"path": "a", "content": None, "kind": None, "note": None}, {"path": "b", "content": "x"},
                            {"path": "c"}]}
        _validate({"items": answer["items"][:1]}, handed)  # what an API that enforces the file lets through
        with self.assertRaises(ValueError):
            _validate(answer, schema)  # and what the schema itself does not take: a null is no string
        read = answered(answer, schema)
        # A null the schema takes stays; an answer that left the property out, as before, reads the same.
        self.assertEqual(read, {"items": [{"path": "a", "note": None}, {"path": "b", "content": "x"}, {"path": "c"}]})
        _validate(read, schema)
        with self.assertRaises(ValueError):
            _validate(answered({"items": [{"path": None}]}, schema), schema)  # a required property is never left out

    def test_no_schema_is_handed_with_a_type_that_an_api_which_enforces_it_refuses(self):
        # A job whose reviewers were Codex sessions accepted no designed test: a verdict's ground, a field that
        # is only counted, had been declared with every JSON type so that no value of it could make an answer
        # invalid, and codex exec --output-schema answered HTTP 400 for every review, "array schema must define
        # items", before a session started. (Runners that do not enforce the file went on working.)
        from nanolize import effort_schema, leaf_test_design, review_chat, runner_trial
        from nanolize.effort_runner import _validate, answered, given
        from nanolize.strategies import controller

        def refused(schema, where):
            """The places of a handed schema such an API refuses: a type that is or names array without
            its items, or object without its properties; a schema that names no type at all."""
            found = []
            if not isinstance(schema, dict):
                return [where + " (no schema)"]
            kinds = schema.get("type", [])
            kinds = [kinds] if isinstance(kinds, str) else list(kinds)
            if "array" in kinds and not isinstance(schema.get("items"), dict):
                found.append(where + ": array without items")
            if "object" in kinds and not isinstance(schema.get("properties"), dict):
                found.append(where + ": object without properties")
            if not kinds and not any(key in schema for key in ("enum", "const", "anyOf", "$ref")):
                found.append(where + ": no type")
            for name, part in (schema.get("properties") or {}).items():
                found += refused(part, where + "/properties/" + name)
            if "items" in schema:
                found += refused(schema["items"], where + "/items")
            for index, part in enumerate(schema.get("anyOf") or ()):
                found += refused(part, where + "/anyOf/" + str(index))
            for key in ("$defs", "definitions"):
                for name, part in (schema.get(key) or {}).items():
                    found += refused(part, where + "/" + key + "/" + name)
            return found
        schemas = {"design": leaf_test_design.DESIGN_SCHEMA, "performance design": leaf_test_design.PERFORMANCE_DESIGN_SCHEMA,
                   "claimed design": leaf_test_design.CLAIMED_DESIGN_SCHEMA, "review": leaf_test_design.REVIEW_SCHEMA,
                   "review of exclusions": leaf_test_design.EXCLUSION_REVIEW_SCHEMA,
                   "solver": effort_schema.SOLVER_SCHEMA, "judge": effort_schema.JUDGE_SCHEMA,
                   "suite": effort_schema.design_schema(["modify"], 1), "chat": review_chat.SCHEMA,
                   "trial": runner_trial.SCHEMA, "controller": controller.answer_schema()}
        for name, schema in schemas.items():
            with self.subTest(schema=name):
                self.assertEqual(refused(given(schema), name), [])
        # The check itself sees the form that was refused, and an empty schema that is handed on as it is.
        every = {"type": ["string", "array", "object", "number", "boolean", "null"]}
        verdict = {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "ground": every}}
        self.assertEqual(refused(given(verdict), "v"), ["v/properties/ground: array without items",
                                                       "v/properties/ground: object without properties"])
        self.assertEqual(refused({"type": "array", "items": {}}, "v"), ["v/items: no type"])
        # A property that takes any value where the answer is read has an empty schema, and a runner is handed
        # it as a string (or null, where it may be left out): the review's verdict has one.
        item = leaf_test_design.REVIEW_SCHEMA["properties"]["verdicts"]["items"]
        self.assertEqual(item["properties"]["ground"], {})
        handed = given(leaf_test_design.REVIEW_SCHEMA)["properties"]["verdicts"]["items"]
        self.assertEqual((handed["properties"]["ground"], handed["required"]),
                         ({"type": ["string", "null"]}, ["path", "accept", "reason", "ground"]))
        self.assertEqual(given({"type": "object", "required": ["word"], "properties": {"word": {}}})["properties"]["word"],
                         {"type": "string"})
        # What an API that enforces the file lets through is read as before: a word, or null for none.
        said = {"path": "tests/a.py", "accept": False, "reason": "it compares a value with itself"}
        strict = {"verdicts": [{**said, "ground": "tautological"}, {**said, "ground": None}]}
        _validate(strict, given(leaf_test_design.REVIEW_SCHEMA))
        read = answered(strict, leaf_test_design.REVIEW_SCHEMA)
        _validate(read, leaf_test_design.REVIEW_SCHEMA)
        self.assertEqual([verdict.get("ground", "left out") for verdict in read["verdicts"]], ["tautological", "left out"])
        # And what a runner that does not enforce it may answer costs no verdict: the tolerance is where the
        # answer is read, not in the file a runner is handed.
        for odd in (["tautological"], 3, {"word": "machine"}, True, "two words; " * 50):
            _validate(answered({"verdicts": [{**said, "ground": odd}]}, leaf_test_design.REVIEW_SCHEMA),
                      leaf_test_design.REVIEW_SCHEMA)

    def test_every_schema_an_agent_answers_to_is_handed_on_with_every_property_required(self):
        from nanolize import effort_schema, leaf_test_design, review_chat, runner_trial
        from nanolize.effort_runner import given
        from nanolize.strategies import controller

        def loose(schema, where):
            found = []
            if isinstance(schema, dict):
                if isinstance(schema.get("properties"), dict) and set(schema["properties"]) - set(schema.get("required", [])):
                    found.append(where)
                for key, value in schema.items():
                    found += loose(value, where + "/" + key)
            elif isinstance(schema, list):
                for index, value in enumerate(schema):
                    found += loose(value, where + "/" + str(index))
            return found
        schemas = {"design": leaf_test_design.DESIGN_SCHEMA, "review": leaf_test_design.REVIEW_SCHEMA,
                   "solver": effort_schema.SOLVER_SCHEMA, "judge": effort_schema.JUDGE_SCHEMA,
                   "suite": effort_schema.design_schema(["modify"], 1), "chat": review_chat.SCHEMA,
                   "trial": runner_trial.SCHEMA, "controller": controller.answer_schema()}
        # What a designer's answer may leave out: a file's content, what the file stands for and the GPUs it
        # asks for, and beside the tests the scenario files and what the answer leaves out of the tests it was
        # given to migrate, whole (excluded) or because their public behavior cannot be checked where a
        # designed test runs.
        self.assertEqual(loose(leaf_test_design.DESIGN_SCHEMA, "design"),
                         ["design", "design/properties/tests/items", "design/properties/scenarios/items"])
        for name, schema in schemas.items():
            with self.subTest(schema=name):
                self.assertEqual(loose(given(schema), name), [])
        # So a runner whose API enforces the file is handed every one of them as required and may answer
        # null, which reads as the property left out; an answer from before these properties still stands.
        from nanolize.effort_runner import _validate, answered
        design, handed = leaf_test_design.DESIGN_SCHEMA, given(leaf_test_design.DESIGN_SCHEMA)
        self.assertEqual(handed["required"], ["tests", "scenarios", "excluded", "unverifiable"])
        self.assertEqual([handed["properties"][name]["type"] for name in ("scenarios", "excluded", "unverifiable")],
                         [["array", "null"]] * 3)
        # A file of the answer may ask for GPUs since a designed test is told whether one can be had (gpus, an
        # optional integer of a test's and a scenario file's entry): handed on it is one more required
        # property that may be null, and a null is a file that asks for none.
        strict = {"tests": [{"path": "t.py", "content": None, "features": [], "knowledge_ids": [],
                             "migrates": None, "gpus": None}], "scenarios": None, "excluded": None,
                  "unverifiable": None}
        _validate(strict, handed)
        read = answered(strict, design)
        self.assertEqual(read, {"tests": [{"path": "t.py", "features": [], "knowledge_ids": []}]})
        _validate(read, design)
        full = {"tests": [], "excluded": [{"test": "tests/a.py::test_a", "reason": "internal"}],
                "unverifiable": [{"test": "tests/a.py::test_c", "reason": "it needs the network"}],
                "scenarios": [{"path": "s.py", "content": None, "features": [], "knowledge_ids": [],
                               "migrates": ["tests/a.py::test_b"], "gpus": 1}]}
        _validate(full, handed)
        _validate(answered(full, design), design)
        self.assertEqual(answered(full, design)["scenarios"][0]["gpus"], 1)  # a number that was said stays


class RecordedSettingsTests(unittest.TestCase):
    """What a call's record says of how its agent was started (effort_runner._settings)."""

    def said(self, config):
        from nanolize.effort_runner import _settings
        settings = _settings(normalize_runner_config(config))
        return (settings["transport"], settings["nested_agent_enforcement"], settings["model_pin_source"],
                settings["model_pinned"], settings["sandbox"])

    def test_the_built_in_command_is_recognised_in_both_of_its_sandbox_modes(self):
        # Before: "built in" was equality with the workspace-write command, so the read-only one a
        # controller and the review page's chat run was recorded as an owner's adapter.
        built_in = ("codex_exec", "cli_feature_disabled", "explicit_cli_argument", True)
        own = default_runner({"model": "job-model", "reasoning_effort": "high"})
        read_only = ["read-only" if part == "workspace-write" else part for part in own]
        self.assertNotEqual(own, read_only)
        named = {"model": "job-model", "reasoning_effort": "high"}
        self.assertEqual(self.said(named), (*built_in, "workspace-write"))  # no command given: the built-in one
        self.assertEqual(self.said({**named, "runner_argv": own}), (*built_in, "workspace-write"))
        self.assertEqual(self.said({**named, "runner_argv": read_only}), (*built_in, "read-only"))
        # The chat starts the review's own codex executable by its path.
        self.assertEqual(self.said({**named, "runner_argv": ["/opt/tools/bin/codex", *read_only[1:]]}), (*built_in, "read-only"))
        # Without a model the command is still the built-in one, and no pin is claimed.
        plain = default_runner({})
        self.assertEqual(self.said({"runner_argv": plain}), ("codex_exec", "cli_feature_disabled", "unresolved", False,
                                                             "workspace-write"))

    def test_any_other_command_is_an_owners_adapter(self):
        adapter = ("owner_adapter", "owner_adapter_contract")
        own = default_runner({"model": "job-model"})
        for argv in (["agent", "{result_path}"],
                     [sys.executable, "adapter.py", "{result_path}"],
                     ["wrapper", *own[1:]],                                          # another program with the same arguments
                     [*own[:-1], "--full-auto", "-"],                                # the built-in command with one more argument
                     ["danger-full-access" if part == "workspace-write" else part for part in own],  # a mode it never runs in
                     own[:own.index("--disable")] + own[own.index("--disable") + 2:]):               # without one of its options
            with self.subTest(argv=argv):
                self.assertEqual(self.said({"model": "job-model", "runner_argv": argv})[:3], (*adapter, "owner_adapter_contract"))
                self.assertEqual(self.said({"runner_argv": argv})[:4], (*adapter, "unresolved", False))
        # The command's own model is what counts as built in: with another model named beside it, it is not.
        self.assertEqual(self.said({"model": "other-model", "runner_argv": own})[0], "owner_adapter")
        self.assertIsNone(self.said({"runner_argv": ["agent", "{result_path}"]})[4])  # no sandbox mode of ours to state


    def test_the_model_and_the_level_of_the_built_in_command_are_read_back_from_it(self):
        # For a caller that kept the command alone (the review page's chat): what it gives run_agent beside it.
        from nanolize.effort_runner import built_in_settings
        named = {"model": "job-model", "reasoning_effort": "high"}
        own = default_runner(named)
        read_only = ["read-only" if part == "workspace-write" else part for part in own]
        for argv in (own, read_only, ["/opt/tools/bin/codex", *read_only[1:]]):
            self.assertEqual(built_in_settings(argv), named)
        self.assertEqual(built_in_settings(default_runner({})), {"model": None, "reasoning_effort": None})
        self.assertEqual(built_in_settings(default_runner({"model": "job-model"})), {"model": "job-model", "reasoning_effort": None})
        # Nothing is read into any other command, whatever it names.
        for argv in (["agent", "--model", "theirs", "{result_path}"], ["wrapper", *own[1:]], [*own[:-1], "--full-auto", "-"],
                     [*default_runner({"model": "job-model"})[:-1], "-c", "model_reasoning_effort=high", "-"],
                     [*default_runner({})[:-1], "--model", "", "-"], ["codex"], []):
            with self.subTest(argv=argv):
                self.assertIsNone(built_in_settings(argv))


class AgentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.workspace = self.directory / "workspace"
        self.workspace.mkdir()

    def invoke(self, code, *, name="run", config=None, guard=None, schema=None):
        script = self.directory / (name + ".py")
        script.write_text(code)
        options = {"runner_argv": [sys.executable, str(script), "{result_path}"],
                   "synthetic": True, "model": "fixture-model", "run_timeout": 3,
                   **(config or {})}
        return run_agent("solver", self.workspace, "Complete the synthetic task", schema or SCHEMA,
                         self.directory / name, config=options, guard=guard)

    def test_completed_run_persists_real_usage_and_validates_result(self):
        result = self.invoke("""import json, pathlib, sys
prompt = sys.stdin.read()
assert 'independent session' in prompt
assert 'OPENAI_API_KEY' not in __import__('os').environ
pathlib.Path(sys.argv[1]).write_text(json.dumps({'answer':'done'}))
print(json.dumps({'type':'thread.started','thread_id':'isolated-1'}))
print(json.dumps({'type':'item.completed','item':{'id':'c','type':'command_execution','exit_code':0}}))
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':100,'output_tokens':25,'cached_input_tokens':50}}))
""")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"], {"answer": "done"})
        self.assertEqual(result["usage"]["total_tokens"], 125)
        self.assertEqual(result["cleanup"]["state"], "released")
        self.assertEqual(result["session_id"], "isolated-1")
        self.assertEqual(result["command_evidence"]["successful_commands"], 1)
        self.assertTrue(result["settings"]["model_pinned"])
        self.assertEqual(result["settings"]["model_pin_source"], "owner_adapter_contract")
        self.assertEqual((result["settings"]["transport"], result["settings"]["sandbox"]), ("owner_adapter", None))
        saved = json.loads((self.directory / "run/run.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(json.loads((self.directory / "run/request.json").read_text())["settings"], result["settings"])
        self.assertEqual((self.directory / "run/request.json").stat().st_mode & 0o777, 0o600)

    def test_invalid_result_missing_usage_and_nonzero_exit_stay_distinct(self):
        result = self.invoke("import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('{\"answer\":\"ok\",\"tokens\":1}')")
        self.assertEqual(result["status"], "invalid_result")
        self.assertEqual(result["usage"]["status"], "unavailable")
        failed = self.invoke("raise SystemExit(7)", name="failed")
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["exit_code"], 7)
        self.assertEqual(failed["cleanup"]["state"], "released")

    def test_run_directory_is_fresh_and_private(self):
        result = self.invoke("import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('{\"answer\":\"ok\"}')")
        self.assertEqual(result["status"], "completed")
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.invoke("raise SystemExit(0)")
        with self.assertRaisesRegex(ValueError, "outside"):
            run_agent("solver", self.workspace, "task", SCHEMA, self.workspace / "private", config={"runner_argv": [sys.executable, "-V"]})

    @unittest.skipUnless(sys.platform.startswith("linux"), "Detached child adoption requires Linux")
    def test_success_reaps_detached_background_children(self):
        pid_path = self.directory / "detached.json"
        result = self.invoke("""import json,os,pathlib,subprocess,sys,time
child = subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
info = pathlib.Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()
pathlib.Path(%r).write_text(json.dumps({'pid':child.pid,'start':info[19],'uid':os.getuid()}))
pathlib.Path(sys.argv[1]).write_text('{"answer":"done"}')
""" % str(pid_path))
        child = json.loads(pid_path.read_text())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["cleanup"]["state"], "released")
        self.assertFalse(process_matches(child), "Successful task must not leak detached child processes")

    def test_timeout_kills_runner_and_children(self):
        result = self.invoke("import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)",
                             config={"run_timeout": .15})
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["cleanup"]["state"], "released")
        lease = json.loads((self.directory / "run/processes.json").read_text())
        self.assertFalse(any(process_matches(item) for item in lease["processes"]))

    def test_cancellation_saves_receipt_then_propagates(self):
        began = time.monotonic()
        class Cancelled(RuntimeError):
            pass
        def guard():
            if time.monotonic() - began > .4:
                raise Cancelled("stop")
        with self.assertRaises(Cancelled):
            self.invoke("import time; time.sleep(60)", guard=guard)
        saved = json.loads((self.directory / "run/run.json").read_text())
        self.assertEqual(saved["status"], "cancelled")
        self.assertEqual(saved["cleanup"]["state"], "released")

    def test_output_limit_stops_noisy_runner_without_deadlock(self):
        result = self.invoke("import sys,time; sys.stdout.write('x'*10000); sys.stdout.flush(); time.sleep(60)",
                             config={"max_output_bytes": 2048})
        self.assertEqual(result["status"], "output_limit")
        self.assertEqual(result["cleanup"]["state"], "released")
        self.assertLessEqual((self.directory / "run/stdout.ndjson").stat().st_size, 2048)

    def test_the_schema_file_requires_every_property_and_a_null_answer_is_the_property_left_out(self):
        schema = {"type": "object", "additionalProperties": False, "required": ["path"],
                  "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}
        result = self.invoke("import json, pathlib, sys\n"
                             "schema = json.loads((pathlib.Path(sys.argv[1]).parent / 'schema.json').read_text())\n"
                             "assert schema['required'] == ['path', 'content'], schema\n"
                             "assert schema['properties']['content'] == {'type': ['string', 'null']}, schema\n"
                             "pathlib.Path(sys.argv[1]).write_text(json.dumps({'path': 'a', 'content': None}))\n",
                             schema=schema)
        self.assertEqual((result["status"], result["result"]), ("completed", {"path": "a"}))
        left_out = self.invoke("import json, pathlib, sys\n"
                               "pathlib.Path(sys.argv[1]).write_text(json.dumps({'path': 'a'}))\n",
                               name="left-out", schema=schema)
        self.assertEqual((left_out["status"], left_out["result"]), ("completed", {"path": "a"}))

    def test_closed_nested_result_schema(self):
        schema = {"type": "object", "required": ["items"], "additionalProperties": False,
                  "properties": {"items": {"type": "array", "minItems": 1, "items": {
                      "type": "object", "required": ["outcome"], "additionalProperties": False,
                      "properties": {"outcome": {"type": "string", "enum": ["pass", "fail"]}}}}}}
        result = self.invoke("import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('{\"items\":[{\"outcome\":\"maybe\"}]}')", schema=schema)
        self.assertEqual(result["status"], "invalid_result")

    def test_lost_supervisor_with_no_surviving_process_is_released(self):
        # The agent finishes, then kills its supervisor before that writes
        # supervisor.json, and itself at once: nothing it leased survives.
        receipt = self.invoke("import json, os, pathlib, signal, sys\n"
                              "pathlib.Path(sys.argv[1]).write_text(json.dumps({'answer': 'done'}))\n"
                              "os.kill(os.getppid(), signal.SIGKILL)\n"
                              "os.kill(os.getpid(), signal.SIGKILL)\n", config={"run_timeout": 10})
        self.assertFalse((self.directory / "run/supervisor.json").exists())
        self.assertTrue((self.directory / "run/supervisor-process.json").is_file())
        self.assertEqual(receipt["cleanup"], {"state": "released", "reason": "missing_supervisor_receipt", "remaining": 0})

    def test_recovered_receipt_matches_a_live_receipt_shape(self):
        live = self.invoke("import json, pathlib, sys\n"
                           "pathlib.Path(sys.argv[1]).write_text(json.dumps({'answer': 'done'}))\n"
                           "print(json.dumps({'type':'turn.completed','usage':{'input_tokens':5,'output_tokens':1}}))\n")
        directory = self.directory / "recovered"
        directory.mkdir()
        (directory / "request.json").write_text(json.dumps({"invocation_id": "i", "role": "solver",
                                                            "max_output_bytes": 4096, "settings": {}}))
        (directory / "stdout.ndjson").write_text(
            json.dumps({"type": "thread.started", "thread_id": "t"}) + "\n"
            + json.dumps({"type": "item.completed", "item": {"id": "c", "type": "command_execution",
                                                              "exit_code": 0, "command": "ls"}}) + "\n")
        recovered = recover_receipt(directory)
        self.assertEqual(set(recovered) - set(live), {"recovered"})
        self.assertEqual((recovered["status"], recovered["session_id"]), ("interrupted", "t"))
        self.assertEqual(recovered["command_evidence"]["successful_commands"], 1)
        self.assertEqual(recovered["usage"]["status"], "unavailable")
        self.assertEqual(json.loads((directory / "run.json").read_text()), recovered)


if __name__ == "__main__":
    unittest.main()
