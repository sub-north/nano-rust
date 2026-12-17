# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-scope rewrite contracts survive adapters and independent verification."""
import contextlib
import copy
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize.capabilities import plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.cli import main
from nanolize.execution_readiness import audit_execution_readiness
from nanolize.modes import validate_selection
from nanolize.public_view import render_public_preview
from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle
from nanolize.viewer import write_capability_view
from nanolize.workflow import create_run_report


class RewriteAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nanolize-rewrite-adapters-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "original"
        self.root.mkdir()
        (self.root / "api.py").write_text("# old public implementation\n" * 30 + "from internal import compute\ndef value():\n    return compute()\n")
        (self.root / "internal.py").write_text("# old helper\n" * 30 + "def compute():\n    return 7\n")
        (self.root / "optional.py").write_text("# optional but retained in rewrite\n" * 30 + "def other():\n    return 9\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check.py").write_text(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "from api import value\nfrom optional import other\nprint(value(), other())\n"
        )
        self.manifest = {
            "schema_version": 1, "name": "Functional contract", "goal": "Keep both public behaviors",
            "capabilities": [
                {"id": "core", "label": "Read value", "required": True, "paths": ["api.py", "internal.py"]},
                {"id": "optional", "label": "Read other value", "paths": ["optional.py"]},
            ],
            "checks": [{"name": "outputs", "argv": [sys.executable, "-B", "tests/check.py"],
                        "compare": "output", "capabilities": ["core", "optional"],
                        "inputs": ["tests/check.py"], "runtime": {"python": True, "modules": ["api", "optional"]}}],
        }
        self.manifest_path = self.base / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))

    def plan(self):
        return plan_capabilities(self.root, self.manifest, retain_percent=50, mode="rewrite", scope_preset="all")

    def regenerate(self, root=None):
        root = root or self.root
        (root / "internal.py").unlink()
        (root / "api.py").write_text("def value():\n    return 7\n")
        (root / "optional.py").write_text("def other():\n    return 9\n")

    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([*map(str, args), "--json"])
        return code, json.loads(output.getvalue())

    def test_cli_and_mcp_retain_full_scope_and_roundtrip_mode(self):
        from nanolize.mcp_server import plan_capabilities as tool_plan
        code, planned = self.cli("plan", self.root, "--capabilities", self.manifest_path,
                                 "--mode", "rewrite", "--scope", "all", "--retain", 25)
        self.assertEqual(code, 0, planned)
        self.assertEqual(planned["mode"], "rewrite")
        self.assertEqual(planned["selection"]["removed"], [])
        self.assertEqual(tool_plan(str(self.root), self.manifest, retain_percent=25, scope_preset="all")["selection"], planned["selection"])
        selection = {"schema_version": 3, "manifest_sha256": planned["manifest_sha256"],
                     "retain_percent": 25, "locked": [], "excluded": []}
        file = self.base / "selection.json"
        file.write_text(json.dumps(selection))
        code, restored = self.cli("plan", self.root, "--capabilities", self.manifest_path, "--selection", file)
        self.assertEqual(code, 0, restored)
        self.assertEqual(restored["mode"], "rewrite")
        old = {**selection, "schema_version": 1}
        file.write_text(json.dumps(old))
        code, refused = self.cli("plan", self.root, "--capabilities", self.manifest_path, "--selection", file)
        self.assertEqual(code, 2)
        self.assertIn("fresh review", refused["message"])
        self.assertEqual(validate_selection(selection), "rewrite")
        for invalid in [old, {**selection, "argv": ["evil"]}, {**selection, "schema_version": True},
                        {**selection, "mode": "unknown"}, {**selection, "schema_version": 2, "mode": "rewrite", "excluded": ["optional"]}]:
            with self.assertRaises(ValueError):
                validate_selection(invalid)

    def test_review_cli_passes_initial_mode_and_target_to_the_owned_service(self):
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            code, _ = self.cli("review", self.root, "--capabilities", self.manifest_path,
                               "--state-root", self.base / "jobs", "--mode", "rewrite",
                               "--retain", 35, "--allow-execution")
        self.assertEqual(code, 0)
        self.assertEqual(start.call_args.kwargs["mode"], "rewrite")
        self.assertEqual(start.call_args.kwargs["retain_percent"], 35)

    def test_review_mcp_keeps_default_failure_repair_and_explicit_attempt_caps(self):
        from nanolize.mcp_server import start_execution_review as start_tool
        for options, expected in (({}, None), ({"max_attempts": None}, None),
                                  ({"max_attempts": 2}, 2)):
            with self.subTest(options=options), patch(
                "nanolize.execution_server.start_execution_review", return_value={"status": "ready"}
            ) as start:
                result = start_tool(str(self.root), str(self.manifest_path),
                                    str(self.base / "jobs"), allow_execution=True, **options)
            self.assertEqual(result["status"], "ready")
            self.assertIn("max_attempts", start.call_args.kwargs)
            self.assertEqual(start.call_args.kwargs["max_attempts"], expected)
            self.assertIsNone(start.call_args.kwargs["job_timeout"])  # unnamed: sized by the original (default_budgets)

    def test_http_explicit_scope_survives_authenticated_schema3_handoff(self):
        from types import SimpleNamespace
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError
        from nanolize.execution_server import ReviewServer
        import threading

        received = []
        def submit(selection, key, **kwargs):
            received.append(selection)
            return {"status": "queued", "job_id": "b" * 32}
        controller = SimpleNamespace(operation_contract_digest="a" * 64, submit=submit)
        server = ReviewServer(controller, api_only=True, auth_token="x" * 40)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        payload = {"schema_version": 3, "retain_percent": 50,
                   "manifest_sha256": "c" * 64, "locked": [], "excluded": [],
                   "operation_contract_digest": "a" * 64}
        def request(value):
            req = Request(server.url + "/api/jobs", data=json.dumps(value).encode(), headers={
                "Authorization": "Bearer " + "x" * 40, "Content-Type": "application/json",
                "Idempotency-Key": "rewrite-mode-request"})
            try:
                response = urlopen(req, timeout=10)
            except HTTPError as error:
                response = error
            with response:
                return response.status
        self.assertEqual(request(payload), 202)
        self.assertEqual(received[0]["schema_version"], 3)
        self.assertNotIn("mode", received[0])
        self.assertEqual(request({**payload, "schema_version": 1}), 400)
        self.assertEqual(request({**payload, "runner_argv": ["untrusted"]}), 400)
        self.assertEqual(len(received), 1)

    def test_changed_layout_keeps_oracles_and_detects_wrong_output(self):
        plan = self.plan()
        baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        self.regenerate()
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        self.assertEqual(result["mode"], "rewrite")
        self.assertEqual(result["tests"]["retired"], 0)
        self.assertEqual(result["budget_status"], "met")
        self.assertIsNone(result["actual_size"]["estimated_source_lines"])
        self.assertIn("internal.py", result["contract_validation"]["removed_original_paths"])
        view = self.base / "view.html"
        write_capability_view(plan, view, result)
        public = render_public_preview(view, "2030-01-01T00:00:00+00:00").decode()
        payload = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', public, re.S)[1])
        self.assertEqual(payload["plan"]["mode"], "rewrite")
        self.assertIsNone(payload["verification"]["actual_size"]["estimated_source_lines"])
        self.assertNotIn(str(self.root), public)
        (self.root / "optional.py").write_text("def other():\n    return 90\n")
        regressed = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(regressed["status"], "regressed")

    def test_portable_bundle_binds_rewrite_mode_after_relocation(self):
        baseline = capture_capability_baseline(self.root, self.plan(), allow_execution=True)
        exported = export_verification_bundle(self.root, baseline["baseline_path"], self.base / "bundle.json")
        moved = self.base / "candidate"
        shutil.copytree(self.root, moved, ignore=shutil.ignore_patterns(".nanolize", "__pycache__"))
        self.regenerate(moved)
        result = verify_verification_bundle(moved, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        self.assertEqual(result["plan"]["mode"], "rewrite")
        self.assertFalse(result["contract_validation"]["full_equivalence_established"])

    def test_selected_scope_survives_public_view_bundle_and_original_budget(self):
        (self.root / "tests/core.py").write_text("import api; print(api.value())\n")
        (self.root / "tests/optional.py").write_text("import optional; print(optional.other())\n")
        self.manifest["checks"] = [
            {"name": name, "argv": [sys.executable, "-B", "-c",
              "import runpy; runpy.run_path('tests/" + name + ".py', run_name='__main__')"],
             "capabilities": [name], "compare": "output", "inputs": ["tests/" + name + ".py"],
             "runtime": {"python": True, "modules": ["api" if name == "core" else "optional"]}}
            for name in ("core", "optional")]
        full = plan_capabilities(self.root, self.manifest, 50)
        plan = plan_capabilities(self.root, self.manifest, 25, excluded=["optional"])
        self.assertEqual(plan["baseline"], full["baseline"])
        self.assertEqual(plan["selection"]["removed"], ["optional"])
        self.assertEqual(plan["scope_policy"], "explicit")
        baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        bundle = export_verification_bundle(self.root, baseline["baseline_path"], self.base / "selected.json")
        candidate = self.base / "selected-candidate"
        shutil.copytree(self.root, candidate, ignore=shutil.ignore_patterns(".nanolize", "__pycache__"))
        (candidate / "api.py").write_text("def value():\n    return 7\n")
        (candidate / "internal.py").unlink()
        (candidate / "optional.py").unlink()
        verified = verify_verification_bundle(candidate, bundle["bundle_path"], bundle["bundle_sha256"], allow_execution=True)
        self.assertEqual(verified["status"], "checks_passed", verified["issues"])
        self.assertEqual(verified["plan"]["scope_policy"], "explicit")
        self.assertEqual(verified["tests"]["retired"], 1)
        self.assertEqual(verified["actual_size"]["baseline_source_lines"], full["baseline"]["source_lines"])
        page = self.base / "selected.html"
        write_capability_view(plan, page, verified)
        public = render_public_preview(page, "2030-01-01T00:00:00+00:00").decode()
        payload = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', public, re.S)[1])
        self.assertEqual(payload["plan"]["scope_policy"], "explicit")
        self.assertEqual(payload["plan"]["selection"]["removed"], ["optional"])
        self.assertNotIn(str(self.root), public)

    def test_rewrite_cannot_retire_checks_or_modify_original_tests(self):
        plan = self.plan()
        forged = copy.deepcopy(plan)
        forged["mode"] = "prune"
        with self.assertRaises(ValueError):
            capture_capability_baseline(self.root, forged, allow_execution=True)
        baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        self.regenerate()
        (self.root / "tests/check.py").write_text("print(7, 9)\n")
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertNotEqual(result["status"], "checks_passed")
        self.assertTrue({"original_tests_changed", "verification_inputs_changed"} & {i["code"] for i in result["issues"]})

    def test_unmapped_source_blocks_rewrite_before_baseline(self):
        (self.root / "unmapped.py").write_text("SECRET_FEATURE = 1\n")
        plan = self.plan()
        readiness = audit_execution_readiness(self.root, plan)
        self.assertEqual(readiness["status"], "blocked")
        self.assertIn("rewrite_source_mapping_incomplete", {i["code"] for i in readiness["issues"]})
        with self.assertRaises(ValueError):
            capture_capability_baseline(self.root, plan, allow_execution=True)

    def test_rewritten_packaging_remains_visible_and_missing_install_is_a_gap(self):
        (self.root / "pyproject.toml").write_text('[project]\nname="old-name"\nversion="1.0"\n')
        baseline = capture_capability_baseline(self.root, self.plan(), allow_execution=True)
        self.regenerate()
        (self.root / "pyproject.toml").write_text('[project]\nname="rewritten-name"\nversion="1.0"\n')
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        self.assertTrue(result["dependency_changes"])
        self.assertFalse(result["dependency_changes"][0]["approved"])
        path = self.base / "verified.json"
        path.write_text(json.dumps(result))
        report = create_run_report(self.root, path)
        self.assertEqual(report["status"], "unverified")
        self.assertIsNone(report["estimated_size"])
        self.assertEqual(report["packaging_validation"]["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
