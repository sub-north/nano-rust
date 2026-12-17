# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary and injection regression coverage for the offline planner view."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize.viewer import write_capability_view

ROOT = Path(__file__).resolve().parents[1]


def example_plan():
    capabilities = [
        {"id": "app", "label": "Text generation", "parent": None, "required": True,
         "description": "Keep a complete text generation workflow.", "paths": [],
         "depends_on": [], "files": [], "own_lines": 0, "depth": 0, "evidence": ["README.md"]},
        {"id": "core", "label": "Generate text", "parent": "app", "required": True,
         "description": "Tokenize a prompt and return generated text.", "paths": ["src/core.py"],
         "depends_on": [], "files": ["src/core.py"], "own_lines": 40, "depth": 1},
        {"id": "cache", "label": "Prefix cache", "parent": "app", "required": False,
         "description": "Reuse repeated prompt prefixes.", "paths": ["src/cache.py", "src/shared.py"],
         "depends_on": ["core"], "files": ["src/cache.py", "src/shared.py"], "own_lines": 30, "depth": 1},
        {"id": "metrics", "label": "Metrics", "parent": "app", "required": False,
         "paths": ["src/metrics.py", "src/shared.py"], "depends_on": ["core"],
         "files": ["src/metrics.py", "src/shared.py"], "own_lines": 25, "depth": 1},
        {"id": "dashboard", "label": "Dashboard", "parent": "app", "required": False,
         "paths": ["src/dashboard.py"], "depends_on": ["metrics"],
         "files": ["src/dashboard.py"], "own_lines": 15, "depth": 1},
    ]
    checks = [
        {"name": "Generation contract", "capabilities": ["core"], "role": "original",
         "argv": ["python", "-B", "tests/core.py"], "inputs": ["tests/core.py"], "compare": "exit"},
        {"name": "Cache behavior", "capabilities": ["cache"], "role": "original",
         "argv": ["python", "-B", "tests/cache.py"], "inputs": ["tests/cache.py"], "compare": "exit"},
        {"name": "Cache metrics integration", "capabilities": ["cache", "metrics"],
         "role": "original", "argv": ["python", "tests/mixed.py"]},
    ]
    inventory = {path: {"lines": lines, "sha256": "a" * 64} for path, lines in [
        ("src/core.py", 40), ("src/cache.py", 20), ("src/metrics.py", 15),
        ("src/shared.py", 10), ("src/dashboard.py", 15), ("src/unmapped.py", 5)
    ]}
    return {
        "schema_version": 1, "operation": "capability_plan", "status": "planned",
        "name": "Nano inference", "goal": "A focused text inference engine.", "root": "/project",
        "git_head": "a" * 40, "complete": True, "warnings": [], "limitations": [],
        "manifest": {"schema_version": 1, "name": "Nano inference", "goal": "Generate text",
                     "capabilities": capabilities, "checks": checks}, "manifest_sha256": "b" * 64,
        "inventory": inventory, "capabilities": capabilities,
        "baseline": {"source_files": 6, "source_lines": 105}, "protected_files": ["src/unmapped.py"],
        "retain_percent": 50, "locked": [], "excluded": [], "steps": [],
        "selection": {"kept": ["app", "core"], "removed": ["cache", "dashboard", "metrics"],
                      "retained_files": ["src/core.py", "src/unmapped.py"],
                      "source_lines": 45, "source_files": 2, "retained_percent": 45 * 100 / 105, "step": 2},
        "checks": {"retained": [checks[0]], "retired": checks[1:], "needs_adaptation": []},
        "unverified_capabilities": [],
    }


class CapabilityViewerTests(unittest.TestCase):
    def test_self_contained_page_embeds_data_assets_and_verification(self):
        plan = example_plan()
        verification = {"capability_results": [{"id": "core", "status": "unverified"}],
                        "tests": {"passed": 0, "failed": 0, "not_run": 1}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "views" / "scope.html"
            result = write_capability_view(plan, output, verification)
            document = output.read_text()
            self.assertEqual(result, str(output.absolute()))
            self.assertNotIn("id=\"budget-slider\"", document)
            self.assertNotIn('id="budget-number"', document)
            self.assertIn("Automatic simplification", document)
            self.assertIn("NanolizePlanner", document)
            self.assertIn("NanolizeTreeLayout", document)
            self.assertIn("NanolizeProgressiveGraph", document)
            self.assertIn("NanolizeSemanticZoom", document)
            for control in ["scope-breadcrumbs", "scope-back", "scope-overview", "scope-prev", "scope-next"]:
                self.assertIn('id="' + control + '"', document)
            self.assertNotRegex(document, r"<(script|link)[^>]+(?:src|href)=")
            data = re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                             document, flags=re.S).group(1)
            self.assertEqual(json.loads(data), {"plan": plan, "verification": verification})
            self.assertEqual(sorted(p.name for p in output.parent.iterdir()), ["scope.html"])

    def test_hostile_labels_remain_inert_and_placeholders_are_not_reinterpreted(self):
        plan = example_plan()
        hostile = '</script><script>globalThis.pwned=true</script> & \u2028\u2029 __NANOLIZE_STYLE__'
        plan["name"] = hostile
        plan["capabilities"][1]["label"] = hostile
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "view.html"
            write_capability_view(plan, output, {"note": hostile})
            document = output.read_text()
            self.assertEqual(document.count("<script"), 4)
            self.assertNotIn("</script><script>globalThis.pwned", document)
            self.assertIn("&lt;/script&gt;&lt;script&gt;", document)
            data = re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                             document, flags=re.S).group(1)
            self.assertNotIn("<", data)
            self.assertNotIn("&", data)
            self.assertNotIn("\u2028", data)
            self.assertEqual(json.loads(data)["plan"]["name"], hostile)

    def test_existing_files_and_symlinks_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "existing.html"
            output.write_text("original source")
            with self.assertRaises(FileExistsError):
                write_capability_view(example_plan(), output)
            self.assertEqual(output.read_text(), "original source")
            dangling = root / "dangling.html"
            dangling.symlink_to(root / "missing.html")
            with self.assertRaises(FileExistsError):
                write_capability_view(example_plan(), dangling)
            self.assertFalse((root / "missing.html").exists())

    def test_invalid_output_or_plan_creates_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                write_capability_view(example_plan(), root / "sub" / "source.py")
            with self.assertRaises(ValueError):
                write_capability_view({"schema_version": 1}, root / "view.html")
            self.assertEqual(list(root.iterdir()), [])

    def test_atomic_publish_refuses_a_destination_created_during_rendering(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "view.html"
            actual_link = os.link

            def race(source, destination):
                Path(destination).write_text("another writer")
                actual_link(source, destination)

            with patch("nanolize.viewer.os.link", side_effect=race), self.assertRaises(FileExistsError):
                write_capability_view(example_plan(), output)
            self.assertEqual(output.read_text(), "another writer")
            self.assertEqual([path.name for path in output.parent.iterdir()], ["view.html"])

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed for browser/backend parity")
    def test_browser_planning_matches_backend_for_complete_scopes_and_conflicts(self):
        from nanolize.capabilities import _plan_from_inventory
        from plan_fixtures import token_measurement

        sample = example_plan()
        manifest = sample["manifest"]
        allowed = {"id", "label", "parent", "required", "description", "paths", "depends_on", "evidence"}
        manifest["capabilities"] = [
            {key: value for key, value in node.items() if key in allowed}
            for node in sample["capabilities"]
        ]
        fields = ["status", "retain_percent", "locked", "excluded", "steps", "selection",
                  "minimum", "checks", "unverified_capabilities"]
        inputs, expected = [], []
        for with_parent_cycle in [False, True]:
            if with_parent_cycle:
                manifest["capabilities"][3]["depends_on"] = ["core", "dashboard"]
                manifest["capabilities"][4]["parent"] = "metrics"
            measurement = token_measurement(sample["inventory"])
            plan = _plan_from_inventory("/unused", manifest, sample["inventory"], size_measurement=measurement)
            for retain in [0, 33.3, 50, 71.4, 100]:
                for locked in [[], ["cache"], ["dashboard"]]:
                    for excluded in [[], ["cache"], ["metrics"]]:
                        options = {"retainPercent": retain, "locked": locked, "excluded": excluded}
                        inputs.append({"plan": plan, "options": options})
                        try:
                            result = _plan_from_inventory(
                                "/unused", manifest, sample["inventory"],
                                retain_percent=retain, locked=locked, excluded=excluded,
                                size_measurement=measurement,
                            )
                        except ValueError:
                            expected.append({"error": True})
                        else:
                            expected.append({key: result[key] for key in fields})
        script = """
const fs = require('node:fs'), planner = require(process.argv[1]);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(input.cases.map(item => {
  try {
    const result = planner.planCapabilities(item.plan, item.options);
    return Object.fromEntries(input.fields.map(key => [key, result[key]]));
  } catch (error) { return {error: true}; }
})));
"""
        actual = subprocess.check_output(
            ["node", "-e", script, str(ROOT / "src/nanolize/assets/planner.js")],
            input=json.dumps({"cases": inputs, "fields": fields}), text=True, timeout=20,
        )
        self.assertEqual(json.loads(actual), expected)


if __name__ == "__main__":
    unittest.main()
