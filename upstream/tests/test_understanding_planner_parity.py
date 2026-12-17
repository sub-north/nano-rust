# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plans of a bound manifest have identical Python and offline-browser decisions, and the block changes none."""

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import understanding_fixture as shapes
from nanolize.capabilities import _plan_from_inventory, plan_capabilities
from nanolize.understanding import bind_understanding

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["status", "retain_percent", "locked", "excluded", "steps", "selection", "minimum",
        "checks", "unverified_capabilities"]


@unittest.skipUnless(shutil.which("node") and shutil.which("git"), "Node and Git are required")
class UnderstandingPlannerParityTests(unittest.TestCase):
    def test_bound_and_unbound_manifests_select_alike_in_python_and_in_the_browser(self):
        with tempfile.TemporaryDirectory(prefix="nanolize-understanding-parity-") as directory:
            project, index, _ = shapes.checkout(directory)
            # An empty capability that only groups two others: an earlier version retired such a node of an
            # imported graph with its last child. Nothing does now, with a block or without.
            reviewed = shapes.manifest()
            reviewed["capabilities"].append({"id": "outputs", "label": "Outputs"})
            for node in reviewed["capabilities"]:
                if node["id"] in ("render", "draw"):
                    node["parent"] = "outputs"
            result = bind_understanding(project, reviewed, index)
            self.assertEqual(result["status"], "bound", result)
            manifest = result["manifest"]
            base = plan_capabilities(project, manifest, retain_percent=50)
            self.assertIn("outputs", base["selection"]["removed"])  # not required: left out by the core preset
            kept = plan_capabilities(project, manifest, excluded=["render", "draw", "tools"])["selection"]["kept"]
            self.assertIn("outputs", kept)

            cases, expected, variants = [], [], {}
            for variant in ("bound", "unbound", "required-parent", "dependency-protected"):
                modified = copy.deepcopy(manifest)
                if variant == "unbound":
                    modified.pop("understanding")
                if variant == "required-parent":
                    next(node for node in modified["capabilities"] if node["id"] == "outputs")["required"] = True
                if variant == "dependency-protected":
                    next(node for node in modified["capabilities"] if node["id"] == "core")["depends_on"].append("outputs")
                frozen = _plan_from_inventory(project, modified, base["inventory"], size_measurement=base["size_measurement"])
                for retain in (0, 25, 50, 100):
                    for locked in ([], ["outputs"], ["render"]):
                        for excluded in ([], ["render"], ["render", "draw", "tools"], ["outputs"], ["core"]):
                            cases.append({"plan": frozen, "options": {"retainPercent": retain,
                                          "locked": locked, "excluded": excluded}})
                            try:
                                planned = _plan_from_inventory(project, modified, base["inventory"],
                                    retain_percent=retain, locked=locked, excluded=excluded,
                                    size_measurement=base["size_measurement"])
                                expected.append({key: planned[key] for key in KEYS})
                            except ValueError:
                                expected.append({"error": True})
                            variants.setdefault(variant, []).append(expected[-1])
            program = """
const fs = require('node:fs'), planner = require(process.argv[1]);
const keys = JSON.parse(process.argv[2]);
const results = JSON.parse(fs.readFileSync(0, 'utf8')).map(({plan, options}) => {
  try { const result = planner.planCapabilities(plan, options);
    return Object.fromEntries(keys.map(key => [key, result[key]]));
  } catch (_) { return {error:true}; }
});
process.stdout.write(JSON.stringify(results));
"""
            actual = json.loads(subprocess.check_output(["node", "-e", program,
                str(ROOT / "src/nanolize/assets/planner.js"), json.dumps(KEYS)], input=json.dumps(cases),
                text=True, timeout=60))
            self.assertEqual(len(actual), 240)
            self.assertTrue(any("error" in item for item in expected) and any("selection" in item for item in expected))
            for index, (python, browser) in enumerate(zip(expected, actual)):
                with self.subTest(case=index):
                    self.assertEqual(python, browser)
            # The block decides nothing: every case of the bound manifest is the unbound one's.
            self.assertEqual(variants["bound"], variants["unbound"])
            self.assertEqual(actual[:60], actual[60:120])


if __name__ == "__main__":
    unittest.main()
