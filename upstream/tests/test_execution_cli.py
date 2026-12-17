# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The live-review CLI accepts owner recipes, never model calls in adapter tests."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from nanolize.cli import main


class ExecutionReviewCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-review-cli-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "private-state"
        self.args = ["review", str(self.root / "target"), "--capabilities", str(self.root / "caps.json"),
                     "--state-root", str(self.state), "--json"]

    def invoke(self, args, stdin=None):
        output = io.StringIO()
        with redirect_stdout(output), patch("sys.stdin", stdin or io.StringIO()):
            code = main(args)
        return code, json.loads(output.getvalue())

    def test_no_authorization_precedes_recipe_reads_stdin_and_background_creation(self):
        private_input = Mock()
        private_input.read.side_effect = AssertionError("stdin must remain private")
        code, error = self.invoke(self.args + ["--runner", str(self.root / "missing.json"),
                                              "--api-only", "--auth-token-stdin"], private_input)
        self.assertEqual(code, 2)
        self.assertEqual(error["error"], "PermissionError")
        self.assertFalse(self.state.exists())
        private_input.read.assert_not_called()

    def test_api_only_requires_private_stdin_channel(self):
        code, error = self.invoke(self.args + ["--allow-execution", "--api-only"])
        self.assertEqual(code, 2)
        self.assertIn("--auth-token-stdin", error["message"])
        self.assertFalse(self.state.exists())

    def test_fixed_recipes_and_stdin_token_are_forwarded_without_entering_output(self):
        runner = self.root / "runner.json"
        runner.write_text(json.dumps(["owner-agent", "--cd", "{worktree}"]))
        prepare = self.root / "prepare.json"
        prepare.write_text(json.dumps([{"name": "prepare", "argv": ["python", "-V"]}]))
        candidate = self.root / "candidate.json"
        candidate.write_text(json.dumps([{"name": "smoke", "argv": ["python", "-V"]}]))
        token = "PRIVATE_TOKEN_" + "a" * 40
        receipt = {"review_id": "a" * 32, "status": "ready", "url": "http://127.0.0.1:12345", "api_only": True}
        with patch("nanolize.execution_server.start_execution_review", return_value=receipt) as operation:
            code, result = self.invoke(self.args + ["--allow-execution", "--api-only", "--auth-token-stdin",
                "--runner", str(runner), "--prepare-checks", str(prepare), "--candidate-checks", str(candidate),
                "--publish-remote", "origin", "--base-ref", "main", "--port", "12345",
                "--max-optimization-attempts", "2"],
                io.StringIO(token + "\n"))
        self.assertEqual(code, 0)
        self.assertEqual(result, receipt)
        self.assertNotIn(token, json.dumps(result))
        self.assertEqual(operation.call_args.kwargs["auth_token"], token)
        self.assertEqual(operation.call_args.kwargs["runner_argv"], ["owner-agent", "--cd", "{worktree}"])
        self.assertEqual(operation.call_args.kwargs["prepare_checks"][0]["name"], "prepare")
        self.assertEqual(operation.call_args.kwargs["candidate_checks"][0]["name"], "smoke")
        self.assertEqual(operation.call_args.kwargs["publish_remote"], "origin")
        self.assertEqual(operation.call_args.kwargs["max_optimization_attempts"], 2)

    def test_the_limit_on_behavior_repairs_is_forwarded_as_a_number_or_as_no_limit(self):
        for given, limit in (([], 6), (["--max-behavior-repairs", "3"], 3), (["--max-behavior-repairs", "off"], None)):
            with self.subTest(given=given), patch(
                    "nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as operation:
                code, _ = self.invoke(self.args + ["--allow-execution", *given])
            self.assertEqual((code, operation.call_args.kwargs["max_behavior_repairs"]), (0, limit))
        with patch("nanolize.execution_server.start_execution_review") as operation:
            code, error = self.invoke(self.args + ["--allow-execution", "--max-behavior-repairs", "many"])
        self.assertEqual(code, 2)
        self.assertIn("--max-behavior-repairs is off or a whole number", error["message"])
        operation.assert_not_called()

    def test_the_page_is_local_unless_public_is_asked_for(self):
        # Safety recheck (F8): a review was public unless --local-only said otherwise.
        cloudflared = ["--cloudflared", "/owner/cloudflared", "--public-origin", "https://review.example.test",
                       "--public-port", "8443"]
        asked = {"public_origin": "https://review.example.test", "public_port": 8443, "cloudflared": "/owner/cloudflared"}
        unused = {"public_origin": None, "public_port": 0, "cloudflared": None}
        for arguments, public, options in (([], False, unused), (["--local-only"], False, unused),
                                           (["--public"], True, unused), (["--public", *cloudflared], True, asked),
                                           # An earlier command keeps running: with --local-only they were never used.
                                           (["--local-only", *cloudflared], False, unused),
                                           # Without either, the options go on and the review refuses to guess.
                                           (cloudflared, False, asked)):
            with self.subTest(arguments=arguments), patch(
                    "nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as operation:
                code, _ = self.invoke(self.args + ["--allow-execution", *arguments])
            self.assertEqual(code, 0)
            self.assertIs(operation.call_args.kwargs["public"], public)
            self.assertEqual({key: operation.call_args.kwargs[key] for key in options}, options)
            self.assertIs(operation.call_args.kwargs["unattended"], False)
        with patch("nanolize.execution_server.start_execution_review") as operation, \
                patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            main(self.args + ["--allow-execution", "--public", "--local-only"])
        operation.assert_not_called()

    def test_the_submit_code_is_printed_for_a_person_and_in_the_receipt_only_when_unattended(self):
        # Safety recheck (F17): the code is what review-submit needs. A script or an agent that reads
        # this command's output must not learn it by the way.
        code = "ABCD-EFGH-JKLM"

        class Terminal(io.StringIO):
            def isatty(self):
                return True

        def started(unattended):
            def start(*args, on_submit_code=None, **options):
                if on_submit_code is not None:
                    on_submit_code(code)
                return {"review_id": "a" * 32, "status": "ready", **({"submit_code": code} if unattended else {})}
            return start
        for arguments, stream, unattended in (([], io.StringIO(), False), ([], Terminal(), False),
                                              (["--unattended"], io.StringIO(), True),
                                              (["--unattended"], Terminal(), True)):
            with self.subTest(arguments=arguments, terminal=stream.isatty()), patch("sys.stderr", stream), patch(
                    "nanolize.execution_server.start_execution_review", side_effect=started(unattended)) as operation:
                status, receipt = self.invoke(self.args + ["--allow-execution", *arguments])
                self.assertEqual(status, 0)
                self.assertIs(operation.call_args.kwargs["unattended"], unattended)
                # On a terminal the code is said once, on a line of its own; elsewhere not at all.
                lines = [line for line in stream.getvalue().splitlines() if code in line]
                self.assertEqual(len(lines), 1 if stream.isatty() else 0)
                self.assertEqual(receipt.get("submit_code"), code if unattended else None)

    def test_runner_must_be_one_argv_array_before_starting_any_service(self):
        runner = self.root / "runner.json"
        for value in [{"argv": ["owner-agent"]}, None, [], "owner-agent"]:
            runner.write_text(json.dumps(value))
            with self.subTest(runner=value), patch("nanolize.execution_server.start_execution_review") as operation:
                code, error = self.invoke(self.args + ["--allow-execution", "--runner", str(runner)])
                self.assertEqual(code, 2)
                self.assertEqual(error["error"], "ValueError")
                operation.assert_not_called()

    def test_default_repairs_completed_failures_and_explicit_cap_is_preserved(self):
        for arguments, expected in (([], None), (["--max-attempts", "1"], 1),
                                    (["--max-attempts", "3"], 3)):
            with self.subTest(arguments=arguments), patch(
                "nanolize.execution_server.start_execution_review", return_value={"status": "ready"}
            ) as operation:
                code, _ = self.invoke(self.args + ["--allow-execution", *arguments])
            self.assertEqual(code, 0)
            self.assertIn("max_attempts", operation.call_args.kwargs)
            self.assertEqual(operation.call_args.kwargs["max_attempts"], expected)
            self.assertIsNone(operation.call_args.kwargs["job_timeout"])  # unnamed: sized by the original (default_budgets)

    def test_behavior_and_installation_policy_is_forwarded_to_the_owned_service(self):
        recipe = self.root / "installation.json"
        checks = [{"name": "install", "argv": ["{python}", "-I", "-m", "pip", "install", "{repo}"]}]
        recipe.write_text(json.dumps(checks))
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as operation:
            code, _ = self.invoke(self.args + ["--allow-execution",
                "--installation-checks", str(recipe), "--installation-python", "/owner/python"])
        self.assertEqual(code, 0)
        self.assertNotIn("require_behavior_checks", operation.call_args.kwargs)  # the audit is always on
        self.assertEqual(operation.call_args.kwargs["installation_checks"], checks)
        self.assertEqual(operation.call_args.kwargs["installation_python"], "/owner/python")

    def test_invalid_installation_configuration_never_starts_the_service(self):
        recipe = self.root / "installation.json"
        for value in (None, [], {}, "pip install"):
            recipe.write_text(json.dumps(value))
            with self.subTest(value=value), patch("nanolize.execution_server.start_execution_review") as operation:
                code, error = self.invoke(self.args + ["--allow-execution", "--installation-checks", str(recipe)])
                self.assertEqual(code, 2)
                self.assertIn("--installation-checks", error["message"])
                operation.assert_not_called()
        with patch("nanolize.execution_server.start_execution_review") as operation:
            code, error = self.invoke(self.args + ["--allow-execution", "--installation-python", "/owner/python"])
            self.assertEqual(code, 2)
            self.assertIn("requires --installation-checks", error["message"])
            operation.assert_not_called()

    def test_missing_status_is_an_actual_structured_error_and_creates_no_state(self):
        code, error = self.invoke(["review-status", "f" * 32, "--state-root", str(self.state), "--json"])
        self.assertEqual(code, 2)
        self.assertEqual(error["error"], "FileNotFoundError")
        self.assertFalse(self.state.exists())

    def test_stop_uses_the_service_control_channel_and_reports_stopped(self):
        receipt = {"review_id": "b" * 32, "status": "stopped"}
        with patch("nanolize.execution_server.stop_execution_review", return_value=receipt) as operation:
            code, result = self.invoke(["review-stop", "b" * 32, "--state-root", str(self.state), "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(result, receipt)
        operation.assert_called_once_with(str(self.state), "b" * 32)

    def test_run_progress_steps_accept_inline_json_or_a_file(self):
        # Before: --steps read only a file, so reporting one step from a batched script needed a temp file.
        rows = [{"id": "env", "status": "skipped"}]
        steps = self.root / "steps.json"
        steps.write_text(json.dumps(rows))
        base = ["run-progress", "a" * 32, "--state-root", str(self.state), "--stage", "discover", "--status", "active", "--json"]
        with patch("nanolize.run_dashboard.record_run_progress", return_value={}) as operation:
            for value in (json.dumps(rows), str(steps)):
                self.assertEqual(self.invoke(base + ["--steps", value])[0], 0)
                self.assertEqual(operation.call_args.kwargs["steps"], rows)


if __name__ == "__main__":
    unittest.main()
