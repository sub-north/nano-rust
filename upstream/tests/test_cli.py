# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliVerificationTests(unittest.TestCase):
    def run_cli(self, *args):
        p = subprocess.run(
            [sys.executable, "-m", "nanolize", *args, "--json"], capture_output=True, text=True
        )
        return p, json.loads(p.stdout)

    def test_cli_refuses_unapproved_execution_and_failed_baseline_is_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("def value():\n    return 0\n")
            manifest = root / "checks.json"
            manifest.write_text(
                json.dumps(
                    [{"name": "checks", "argv": [sys.executable, "-c", "raise SystemExit(1)"]}]
                )
            )
            denied, data = self.run_cli("baseline", str(root), "--checks", str(manifest))
            self.assertEqual(denied.returncode, 2)
            self.assertEqual(data["error"], "PermissionError")
            self.assertFalse((root / ".nanolize").exists())
            failed, data = self.run_cli(
                "baseline", str(root), "--checks", str(manifest), "--allow-execution"
            )
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(data["verification_status"], "unverified")
            compared, report = self.run_cli(
                "verify", str(root), "--baseline", data["baseline_path"], "--allow-execution"
            )
            self.assertEqual(compared.returncode, 1)
            self.assertEqual(report["status"], "unverified")

    def test_cli_real_baseline_and_regression_have_consistent_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = root / "app.py"
            app.write_text("def value():\n    return 0\n")
            checks = [
                {
                    "name": "contract",
                    "argv": [sys.executable, "-B", "-c", "from app import value; print(value())"],
                    "compare": "output",
                }
            ]
            manifest = root / "checks.json"
            manifest.write_text(json.dumps(checks))
            captured, baseline = self.run_cli(
                "baseline", str(root), "--checks", str(manifest), "--allow-execution"
            )
            self.assertEqual(captured.returncode, 0, captured.stderr)
            passed, data = self.run_cli(
                "verify", str(root), "--baseline", baseline["baseline_path"], "--allow-execution"
            )
            self.assertEqual(passed.returncode, 0)
            self.assertEqual(data["status"], "checks_passed")
            app.write_text("def value():\n    return 1\n")
            failed, data = self.run_cli(
                "verify", str(root), "--baseline", baseline["baseline_path"], "--allow-execution"
            )
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(data["status"], "regressed")


if __name__ == "__main__":
    unittest.main()
