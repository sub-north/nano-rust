# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the new public commands with real plans, frozen checks and views."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CapabilityCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nanolize-cli-scope-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "app.py").write_text("def value():\n    return 0\n")
        (self.root / "extra.py").write_text("# optional source\n" * 20 + "VALUE = 2\n")
        (self.root / "tests").mkdir()
        setup = "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
        (self.root / "tests/core.py").write_text(
            setup + "from app import value\nassert value() == 0\n"
        )
        (self.root / "tests/extra.py").write_text(
            setup + "from extra import VALUE\nassert VALUE == 2\n"
        )
        self.manifest = {
            "schema_version": 1,
            "name": "Budget example",
            "goal": "Return zero",
            "capabilities": [
                {"id": "core", "label": "Core", "required": True, "paths": ["app.py"]},
                {"id": "extra", "label": "Extra", "paths": ["extra.py"]},
            ],
            "checks": [
                {
                    "name": "core",
                    "argv": [sys.executable, "-B", "tests/core.py"],
                    "capabilities": ["core"], "compare": "output",
                },
                {
                    "name": "extra",
                    "argv": [sys.executable, "-B", "tests/extra.py"],
                    "capabilities": ["extra"],
                },
            ],
        }
        # The owner's selection/check manifest is harness state, not a runtime
        # configuration file of the small application being budgeted.
        self.manifest_path = self.root / ".nanolize/capabilities.json"
        self.manifest_path.parent.mkdir()
        self.manifest_path.write_text(json.dumps(self.manifest))

    def run_cli(self, *args):
        result = subprocess.run(
            [sys.executable, "-m", "nanolize", *map(str, args), "--json"], capture_output=True, text=True
        )
        self.assertTrue(result.stdout, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def plan(self, *args):
        return self.run_cli("plan", self.root, "--capabilities", self.manifest_path, *args)

    def test_complete_cli_flow_and_correct_nonzero_for_regression(self):
        code, found = self.run_cli("discover", self.root)
        self.assertEqual(code, 0)
        self.assertTrue(found["requires_agent_mapping"])
        plan_path, tree = self.root / ".nanolize/plan.json", self.root / ".nanolize/tree.html"
        code, planned = self.plan("--retain", 50, "--exclude", "extra", "--output", plan_path, "--html", tree)
        self.assertEqual(code, 0, planned)
        self.assertTrue(tree.is_file())
        self.assertEqual(planned["selection"]["removed"], ["extra"])
        frozen = json.loads(plan_path.read_text())
        self.assertNotIn("html_path", frozen)
        code, denied = self.run_cli("scope-baseline", self.root, "--plan", plan_path)
        self.assertEqual(code, 2)
        self.assertEqual(denied["error"], "PermissionError")
        code, baseline = self.run_cli(
            "scope-baseline", self.root, "--plan", plan_path, "--allow-execution"
        )
        self.assertEqual(code, 0, baseline)
        # Leaf test validity runs by default with the non-strict policy; off turns it off.
        self.assertEqual((baseline["validity"]["policy"]["strict"], baseline["leaf_coverage"]["strict"]), (False, False))
        code, unvalidated = self.run_cli("scope-baseline", self.root, "--plan", plan_path, "--allow-execution",
                                         "--check-validation", "off", "--output", self.root / ".nanolize/plain.json")
        self.assertEqual(code, 0, unvalidated)
        self.assertNotIn("validity", unvalidated)
        (self.root / "extra.py").unlink()
        code, passed = self.run_cli(
            "scope-verify",
            self.root,
            "--baseline",
            baseline["baseline_path"],
            "--allow-execution",
            "--html",
            self.root / ".nanolize/result.html",
        )
        self.assertEqual(code, 0, passed)
        self.assertEqual(passed["tests"]["retired"], 1)
        self.assertEqual(passed["tests"]["passed"], 1)
        self.assertTrue(Path(passed["html_path"]).is_file())
        (self.root / "app.py").write_text("def value():\n    return 1\n")
        code, failed = self.run_cli(
            "scope-verify", self.root, "--baseline", baseline["baseline_path"], "--allow-execution", "--no-repair"
        )
        self.assertEqual(code, 1)
        self.assertEqual(failed["status"], "regressed")

    def test_exported_decisions_are_recomputed_and_bound_to_manifest(self):
        _, plan = self.plan()
        selection = {
            "schema_version": 3,
            "manifest_sha256": plan["manifest_sha256"],
            "retain_percent": 25,
            "locked": ["extra"],
            "excluded": [],
        }
        export = self.root / "selection.json"
        export.write_text(json.dumps(selection))
        code, locked = self.plan("--selection", export)
        self.assertEqual(code, 0)
        self.assertEqual(locked["status"], "rewrite_planned")
        self.assertIn("extra", locked["selection"]["kept"])
        selection["manifest_sha256"] = "forged"
        export.write_text(json.dumps(selection))
        code, rejected = self.plan("--selection", export)
        self.assertEqual(code, 2)
        self.assertIn("different capability manifest", rejected["message"])

    def test_a_selection_is_planned_once(self):
        # Before: `plan --selection` planned the repository twice, once only to read the manifest digest.
        import contextlib
        import io
        from unittest.mock import patch
        from nanolize import capabilities
        from nanolize.cli import main
        _, plan = self.plan()
        export = self.root / "selection.json"
        export.write_text(json.dumps({"schema_version": 3, "manifest_sha256": plan["manifest_sha256"],
                                      "retain_percent": 25, "locked": ["extra"], "excluded": []}))
        with patch.object(capabilities, "plan_capabilities", wraps=capabilities.plan_capabilities) as planner, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["plan", str(self.root), "--capabilities", str(self.manifest_path),
                                   "--selection", str(export), "--json"]), 0)
        self.assertEqual(planner.call_count, 1)

    def test_artifacts_never_overwrite_target_source_or_existing_files(self):
        code, refused = self.plan("--html", self.root / "app.py")
        self.assertEqual(code, 2)
        self.assertIn(".html", refused["message"])
        plan_path = self.root / ".nanolize/plan.json"
        self.assertEqual(self.plan("--output", plan_path)[0], 0)
        before = plan_path.read_bytes()
        self.assertEqual(self.plan("--output", plan_path)[0], 2)
        self.assertEqual(plan_path.read_bytes(), before)

    def test_soft_target_miss_can_export_verify_bundle_and_generate_report(self):
        path = self.root / ".nanolize/plan.json"
        self.plan("--output", path, "--retain", 1)
        code, baseline = self.run_cli("scope-baseline", self.root, "--plan", path, "--allow-execution")
        self.assertEqual(code, 0, baseline)
        bundle = self.root / ".nanolize/bundle.json"
        code, exported = self.run_cli("export-bundle", self.root, "--baseline", baseline["baseline_path"], "--output", bundle)
        self.assertEqual(code, 0, exported)
        code, portable = self.run_cli("verify-bundle", self.root, "--bundle", bundle,
            "--expected-sha256", exported["bundle_sha256"], "--python", sys.executable,
            "--allow-execution", "--no-repair")
        self.assertEqual((code, portable["status"], portable["budget_status"]), (0, "checks_passed", "unmet"))
        verification = self.root / ".nanolize/verification.json"
        code, result = self.run_cli("scope-verify", self.root, "--baseline", baseline["baseline_path"],
            "--allow-execution", "--no-repair", "--output", verification)
        self.assertEqual(code, 0, result)
        code, report = self.run_cli("report", self.root, "--verification", verification, "--no-repair")
        self.assertEqual((code, report["status"], report["budget_status"]), (1, "unverified", "unmet"))
        self.assertEqual(report["verification"]["status"], "checks_passed")
        self.assertIsNone(report["installation"])

    def test_behavior_pass_does_not_hide_unmet_actual_budget(self):
        plan_path = self.root / ".nanolize/plan.json"
        self.plan("--scope", "all", "--output", plan_path)
        code, baseline = self.run_cli(
            "scope-baseline", self.root, "--plan", plan_path, "--allow-execution"
        )
        self.assertEqual(code, 0, baseline)
        code, result = self.run_cli(
            "scope-verify", self.root, "--baseline", baseline["baseline_path"], "--allow-execution"
        )
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["budget_status"], "unmet")
        self.assertEqual(result["plan"]["source_budget"]["policy"], "advisory")
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
