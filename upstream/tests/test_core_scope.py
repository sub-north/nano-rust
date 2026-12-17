# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core presets preserve foundations and saved choices."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nanolize.capabilities import plan_capabilities
from nanolize.scope_summary import describe_scope, token_attribution


class CoreScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("infer", "train", "shared", "cli"):
            (self.root / (name + ".py")).write_text("VALUE = 1\n")
        self.manifest = {"schema_version": 1, "name": "Engine", "goal": "Local inference",
            "capabilities": [
                {"id": "core", "label": "Inference", "required": True,
                 "paths": ["infer.py"], "depends_on": ["runtime"]},
                {"id": "runtime", "label": "Runtime", "paths": ["shared.py"]},
                {"id": "train", "label": "Training", "paths": ["train.py"], "depends_on": ["runtime"]},
                {"id": "infer-cli", "label": "Inference CLI", "paths": ["cli.py"], "depends_on": ["core"]},
                {"id": "train-cli", "label": "Training CLI", "paths": ["cli.py"], "depends_on": ["train"]}],
            "checks": [
                {"name": "infer", "argv": [sys.executable, "-c", "print(1)"], "capabilities": ["core"]},
                {"name": "train", "argv": [sys.executable, "-c", "print(1)"], "capabilities": ["train"]},
                {"name": "both", "argv": [sys.executable, "-c", "print(1)"], "capabilities": ["core", "train"]}]}

    def test_default_core_is_independent_of_code_budget(self):
        for retain in (.1, 50, 100):
            plan = plan_capabilities(self.root, self.manifest, retain_percent=retain)
            self.assertEqual(plan["selection"]["kept"], ["core", "runtime"])
            self.assertEqual([c["name"] for c in plan["checks"]["retained"]], ["infer"])
            self.assertEqual([c["name"] for c in plan["checks"]["retired"]], ["train"])
            self.assertEqual([c["name"] for c in plan["checks"]["needs_adaptation"]], ["both"])

    def test_full_choice_does_not_change_foundations_and_saved_choices_roundtrip(self):
        original = copy.deepcopy(self.manifest)
        full = plan_capabilities(self.root, self.manifest, scope_preset="all")
        self.assertFalse(full["selection"]["removed"])
        self.assertEqual(self.manifest, original)
        self.assertEqual([n["id"] for n in full["capabilities"] if n["required"]], ["core"])
        for first in (full, plan_capabilities(self.root, self.manifest)):
            restored = plan_capabilities(self.root, self.manifest, locked=first["locked"], excluded=first["excluded"])
            self.assertEqual(restored, first)
        custom = plan_capabilities(self.root, self.manifest, excluded=["train-cli"])
        self.assertIn("train", custom["selection"]["kept"])
        self.assertEqual(full["manifest_sha256"], custom["manifest_sha256"])

    def test_selecting_inference_cli_does_not_pull_in_training_from_shared_file(self):
        plan = plan_capabilities(self.root, self.manifest, locked=["infer-cli"])
        self.assertEqual(plan["selection"]["kept"], ["core", "infer-cli", "runtime"])
        self.assertEqual(plan["selection"]["retained_files"], ["cli.py", "infer.py", "shared.py"])
        self.assertEqual(describe_scope(plan)["reasons"]["runtime"], "core_dependency")
        for key in ("core", "runtime"):
            with self.assertRaisesRegex(ValueError, "core/locked"):
                plan_capabilities(self.root, self.manifest, excluded=[key])

    def test_cli_and_mcp_have_the_same_presets(self):
        from nanolize.mcp_server import plan_capabilities as mcp_plan
        file = self.root / ".nanolize" / "manifest.json"
        file.parent.mkdir(); file.write_text(json.dumps(self.manifest))
        for preset in (None, "all"):
            argv = [sys.executable, "-m", "nanolize", "plan", str(self.root),
                    "--capabilities", str(file), "--json"]
            if preset: argv += ["--scope", preset]
            proc = subprocess.run(argv, text=True, capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            expected = mcp_plan(str(self.root), self.manifest, scope_preset=preset)
            self.assertEqual(json.loads(proc.stdout)["selection"], expected["selection"])

    def test_size_attribution_deduplicates_shared_files_and_marks_estimates(self):
        plan = plan_capabilities(self.root, self.manifest, locked=["infer-cli"])
        actual = {**plan["size_measurement"], "total_tokens": 5}
        report = token_attribution(plan, actual)
        self.assertTrue(report["estimate_only"])
        self.assertEqual(report["shared_scope_files"], ["cli.py"])
        self.assertEqual(report["scope_reduction_estimate"]["tokens"] + report["rewrite_reduction_estimate"]["tokens"], report["overall_reduction"]["tokens"])
        self.assertEqual(report["selected_original_estimate"], plan["selection"]["total_tokens"])
        actual["complete"] = False
        self.assertIsNone(token_attribution(plan, actual)["overall_reduction"]["tokens"])


if __name__ == "__main__":
    unittest.main()
