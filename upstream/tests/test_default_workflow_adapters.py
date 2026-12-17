# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-facing adapters must preserve repair/public defaults and explicit opt-outs."""
from contextlib import chdir, redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from nanolize import cli, mcp_server, workflow
import test_standalone_repair as fixtures


class DefaultAdapterTests(unittest.TestCase):
    def invoke(self, args):
        with redirect_stdout(io.StringIO()) as output:
            code = cli.main(args + ["--json"])
        return code, json.loads(output.getvalue())

    def test_every_cli_verifier_defaults_to_repair_and_preserves_opt_out(self):
        for command, extra, kind in (
            ("verify", ["--baseline", "baseline.json"], "repository"),
            ("scope-verify", ["--baseline", "baseline.json"], "scope"),
            ("verify-bundle", ["--bundle", "bundle.json", "--expected-sha256", "a" * 64], "bundle"),
        ):
            for flags, expected in (([], True), (["--no-repair"], False)):
                with self.subTest(command=command, flags=flags), patch(
                    "nanolize.standalone_repair.verify_and_repair",
                    return_value={"status": "checks_passed", "budget_status": "met", "complete": True},
                ) as operation:
                    self.invoke([command, "candidate", *extra, "--allow-execution", *flags])
                    self.assertEqual(operation.call_args.args[0], kind)
                    self.assertEqual(operation.call_args.kwargs["auto_repair"], expected)
                    self.assertTrue(operation.call_args.kwargs["allow_execution"])

    def test_mcp_verifiers_default_to_repair_and_do_not_bypass_execution_authorization(self):
        for operation, args, kind in (
            (mcp_server.verify_repository, ["candidate", "baseline.json"], "repository"),
            (mcp_server.verify_capability_scope, ["candidate", "baseline.json"], "scope"),
            (mcp_server.verify_verification_bundle, ["candidate", "bundle.json", "a" * 64], "bundle"),
        ):
            with self.subTest(kind=kind), patch(
                "nanolize.standalone_repair.verify_and_repair", return_value={"status": "regressed"}
            ) as verify:
                operation(*args)
                self.assertEqual(verify.call_args.args[0], kind)
                self.assertTrue(verify.call_args.kwargs["auto_repair"])
                self.assertFalse(verify.call_args.kwargs["allow_execution"])
                operation(*args, auto_repair=False, allow_execution=True)
                self.assertFalse(verify.call_args.kwargs["auto_repair"])
                self.assertTrue(verify.call_args.kwargs["allow_execution"])

    def test_report_adapters_support_explicit_no_repair(self):
        with patch("nanolize.workflow.create_run_report", return_value={"status": "regressed"}) as report:
            for flags, expected in (([], True), (["--no-repair"], False)):
                self.invoke(["report", "candidate", "--verification", "failed.json", *flags])
                self.assertEqual(report.call_args.kwargs["auto_repair"], expected)
            mcp_server.create_run_report("candidate", "failed.json")
            self.assertTrue(report.call_args.kwargs["auto_repair"])
            mcp_server.create_run_report("candidate", "failed.json", auto_repair=False)
            self.assertFalse(report.call_args.kwargs["auto_repair"])

    def test_local_review_is_default_and_public_submit_is_explicit(self):
        # Safety recheck (F8): the command and the tool an agent calls gave a public link with a
        # live Submit unless told otherwise.
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            self.invoke(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state", "--allow-execution"])
            self.assertIs(start.call_args.kwargs["public"], False)
            self.assertEqual(start.call_args.kwargs["public_max_jobs"], 1)
            self.invoke(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state", "--allow-execution", "--local-only"])
            self.assertIs(start.call_args.kwargs["public"], False)
            self.invoke(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state", "--allow-execution", "--public"])
            self.assertIs(start.call_args.kwargs["public"], True)
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True)
            self.assertIs(start.call_args.kwargs["public"], False)
            self.assertIs(start.call_args.kwargs["unattended"], False)
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True, public=True,
                                              unattended=True)
            self.assertIs(start.call_args.kwargs["public"], True)
            self.assertIs(start.call_args.kwargs["unattended"], True)


class DefaultReportRepairTests(unittest.TestCase):
    setUp = fixtures.StandaloneRepairTests.setUp
    git = fixtures.StandaloneRepairTests.git
    write_runner = fixtures.StandaloneRepairTests.write_runner
    two_capabilities = fixtures.StandaloneRepairTests.two_capabilities
    prepare = fixtures.StandaloneRepairTests.prepare
    writer = fixtures.StandaloneRepairTests.writer
    options = fixtures.StandaloneRepairTests.options
    assert_untouched = fixtures.StandaloneRepairTests.assert_untouched

    def test_report_repairs_real_regression_and_renders_the_new_bound_candidate(self):
        self.prepare()
        self.writer()
        destination = self.base / "report.json"
        site = self.base / "site"
        result = workflow.create_run_report(self.root, self.saved, output=destination,
            site_output=site, mapping={"schema_version": 1, "capabilities": {"core": ["core.py"]}},
            **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertNotEqual(result["candidate_source_sha256"], self.failed["candidate_source_sha256"])
        self.assertEqual({item["status"] for item in result["verification"]["checks"]}, {"passed"})
        self.assertEqual(json.loads(destination.read_text())["repair"], result["repair"])
        self.assertTrue((site / "index.html").is_file())
        self.assert_untouched()

    def test_report_no_repair_renders_original_failure_without_runner_or_branch(self):
        self.prepare()
        with chdir(self.base), patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
            result = workflow.create_run_report(self.root, "failed.json", auto_repair=False, **self.options())
        self.assertEqual(result["repair"]["status"], "disabled")
        self.assertEqual(result["candidate_source_sha256"], self.failed["candidate_source_sha256"])
        self.assertFalse(self.state.exists())
        self.assert_untouched()
