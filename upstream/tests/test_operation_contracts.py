# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility identities follow real schemas and cannot hide missing tools."""

import copy
import io
import json
import sys
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

from nanolize.cli import main
from nanolize.operations import (_catalog_digest, operation_catalog, operation_contract_digest,
                            operation_identity, require_operation_contract)
from nanolize.public_view import _public_verification
from nanolize.viewer import _execution_config


class OperationContractTests(unittest.TestCase):
    def test_unknown_aligned_and_mismatch_are_distinct(self):
        identity = operation_identity()
        digest = identity["operation_contract_digest"]
        self.assertEqual(identity["compatibility"], "unknown")
        # One fewer since no tool writes test facts; one more since the structure index has a tool that installs
        # its indexer and a tool that builds the index, where Graphify had the installing one alone; one more
        # for the finder of a project's performance claims.
        self.assertEqual(identity["operation_count"], 51)
        self.assertEqual(operation_identity(digest)["compatibility"], "aligned")
        self.assertEqual(operation_identity("0" * 64)["compatibility"], "mismatch")
        for value in (None, "", "0" * 64, {"digest": digest}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Reload"):
                require_operation_contract(value, digest)
        require_operation_contract(digest, digest)

    def test_actual_input_output_and_policy_changes_change_identity(self):
        from nanolize.mcp_server import server
        tool = server._tool_manager.get_tool("inspect_repository")
        original = operation_contract_digest()
        schema = copy.deepcopy(tool.parameters)
        schema["properties"]["scope"]["default"] = "src"
        with patch.object(tool, "parameters", schema):
            self.assertNotEqual(operation_contract_digest(), original)
        output = {"type": "object", "required": ["new_required_field"]}
        with patch.object(tool.fn_metadata, "output_schema", output):
            self.assertNotEqual(operation_contract_digest(), original)
        catalog = copy.deepcopy(operation_catalog())
        catalog[0]["policy"]["target_content"] = "changed"
        self.assertNotEqual(_catalog_digest(catalog), original)
        self.assertEqual(operation_contract_digest(), original)

    def test_missing_tool_cannot_pass_by_agreement_between_interfaces(self):
        from nanolize.mcp_server import server
        tools = server._tool_manager.list_tools()
        with patch.object(server._tool_manager, "list_tools", return_value=tools[1:]):
            with self.assertRaisesRegex(RuntimeError, "missing="):
                operation_identity()

    def test_cli_contract_mismatch_has_nonzero_status(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["identity", "--expected-digest", "0" * 64, "--json"])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())["compatibility"], "mismatch")

    def test_routing_accepts_only_a_valid_public_contract_digest(self):
        config = {"mode": "api", "submit_url": "/api/jobs", "operation_contract_digest": "f" * 64}
        self.assertEqual(_execution_config(config), config)
        for value in (None, [], "old", "A" * 64):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _execution_config({**config, "operation_contract_digest": value})

    # As in test_execution_backends: the scheduler is not asked, whatever client this machine has.
    @patch.dict("os.environ", {"NANOLIZE_CHECK_EXECUTOR": "local"})
    def test_doctor_cli_returns_success_for_actual_static_readiness_without_execution(self):
        with tempfile.TemporaryDirectory(prefix="nanolize-doctor-cli-") as temporary:
            root = Path(temporary)
            marker = root / "unexpected-execution"
            (root / "project.py").write_text("from pathlib import Path\nPath(" + repr(str(marker)) + ").touch()\n")
            runner = root / "runner.json"
            runner.write_text(json.dumps([sys.executable, "-V"]))
            output = io.StringIO()
            with redirect_stdout(output):
                status = main(["doctor", str(root), "--runner", str(runner), "--json"])
            result = json.loads(output.getvalue())
            self.assertEqual(status, 0, result)
            self.assertEqual(result["status"], "ready_for_authorized_execution")
            self.assertEqual(result["executed_commands"], [])
            self.assertFalse(marker.exists())

    def test_public_ledger_keeps_unknown_denominator_and_strips_private_bindings(self):
        plan = {"capabilities": [{"id": "core"}, {"id": "other"}],
                "manifest": {"checks": [{"name": "behavior"}]}}
        raw = {"obligation_ledger": {"binding": {"private_path": "/private/SECRET"},
            "summary": {"complete": True}, "records": [
                {"capability": "core", "status": "verified", "obligations": [
                    {"kind": "declared_check", "check": "behavior", "status": "verified",
                     "stdout": "SECRET", "evidence_id": "/private/SECRET"}]},
                {"capability": ["hostile"], "status": {"bad": True}},
            ]}}
        public = _public_verification(raw, plan)
        self.assertNotIn("SECRET", json.dumps(public))
        summary = public["obligation_ledger"]["summary"]
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["unknown"], 1)
        self.assertFalse(summary["complete"])

    def test_public_result_does_not_turn_unconfigured_installation_into_a_pass(self):
        plan = {"capabilities": [], "manifest": {"checks": []}}
        absent = {"status": "not_configured", "checks_passed": 0, "checks_total": 0,
                  "environment_metadata_complete": False}
        public = _public_verification({"installation_evidence": absent}, plan)
        self.assertEqual(public["installation_evidence"], absent)
        with self.assertRaisesRegex(ValueError, "Invalid installation evidence"):
            _public_verification({"installation_evidence": {**absent, "argv": ["private"]}}, plan)


if __name__ == "__main__":
    unittest.main()
