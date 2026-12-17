# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A source target for a graph rewrite must never become permission to drop scope."""

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from nanolize.capabilities import _plan_from_inventory as _frozen_plan, plan_capabilities
from plan_fixtures import token_measurement

ROOT = Path(__file__).resolve().parents[1]


def _plan_from_inventory(root, manifest, inventory, **options):
    return _frozen_plan(root, manifest, inventory, size_measurement=token_measurement(inventory), **options)


def fixture():
    manifest = {
        "schema_version": 1,
        "name": "Complete engine",
        "goal": "Preserve public behavior while independently reimplementing it",
        "capabilities": [
            {"id": "app", "label": "Complete application", "required": True},
            {"id": "core", "label": "Core", "parent": "app", "required": True,
             "paths": ["core.py"]},
            {"id": "shared", "label": "Shared runtime", "parent": "app", "paths": ["shared.py"]},
            {"id": "export", "label": "Export", "parent": "app", "depends_on": ["shared"],
             "paths": ["export.py", "shared.py"]},
            {"id": "train", "label": "Training", "parent": "app", "depends_on": ["shared"],
             "paths": ["train.py", "shared.py"]},
        ],
        "checks": [
            {"name": "core", "argv": ["python", "check_core.py"], "capabilities": ["core"]},
            {"name": "mixed", "argv": ["python", "check_public.py"],
             "capabilities": ["core", "export", "train"]},
        ],
    }
    inventory = {name: {"lines": lines, "sha256": "a" * 64} for name, lines in [
        ("core.py", 20), ("shared.py", 10), ("export.py", 30), ("train.py", 35), ("unmapped.py", 5)
    ]}
    return manifest, inventory


class RewritePlanningTests(unittest.TestCase):
    def test_percentage_changes_only_the_implementation_target(self):
        manifest, inventory = fixture()
        expected = sorted(node["id"] for node in manifest["capabilities"])
        for percentage in [0.1, 25, 50, 99.5, 100]:
            with self.subTest(percentage=percentage):
                plan = _plan_from_inventory("/frozen", manifest, inventory,
                                            retain_percent=percentage, mode="rewrite")
                self.assertEqual(plan["mode"], "rewrite")
                self.assertEqual(plan["status"], "rewrite_planned")
                self.assertEqual(plan["selection"]["kept"], expected)
                self.assertEqual(plan["selection"]["removed"], [])
                self.assertEqual(plan["selection"]["retained_files"], sorted(inventory))
                self.assertEqual(plan["selection"]["source_lines"], 100)
                self.assertEqual(len(plan["steps"]), 1)
                self.assertEqual({key: plan["source_budget"][key] for key in (
                    "kind", "target_percent", "target_lines", "actual_lines", "target_tokens", "policy")}, {
                    "kind": "rewrite_target", "target_percent": percentage,
                    "target_lines": percentage, "actual_lines": None,
                    "target_tokens": int(percentage), "policy": "advisory",
                })
                self.assertEqual([c["name"] for c in plan["checks"]["retained"]], ["core", "mixed"])
                self.assertEqual(plan["checks"]["retired"], [])
                self.assertEqual(plan["checks"]["needs_adaptation"], [])
                self.assertEqual(plan["unverified_capabilities"], ["shared"])

    def test_empty_groups_and_dependency_cycles_remain_in_the_full_graph(self):
        manifest, inventory = fixture()
        manifest["capabilities"].append({"id": "empty-domain", "label": "External integration", "parent": "app"})
        manifest["capabilities"][2]["depends_on"] = ["export"]
        plan = _plan_from_inventory("/frozen", manifest, inventory, retain_percent=1, mode="rewrite")
        self.assertEqual(plan["selection"]["kept"], sorted(node["id"] for node in manifest["capabilities"]))
        self.assertEqual(plan["selection"]["removed"], [])
        self.assertEqual(len(plan["steps"]), 1)

    def test_legacy_policies_are_refused_rather_than_reinterpreted(self):
        manifest, inventory = fixture()
        for kwargs in [{"mode": "prune", "scope_policy": None}, {"scope_policy": None},
                       {"size_target_policy": "required"}]:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "legacy prune"):
                _plan_from_inventory("/frozen", manifest, inventory, **kwargs)
        with self.assertRaisesRegex(ValueError, "token measurement"):
            _frozen_plan("/frozen", manifest, inventory)
        with self.assertRaisesRegex(ValueError, "legacy prune"):
            plan_capabilities("/unused", manifest, mode="prune")

    def test_invalid_requests_are_rejected(self):
        manifest, inventory = fixture()
        for kwargs in [
            {"mode": "rewrite", "retain_percent": 0},
            {"mode": "rewrite", "retain_percent": True},
            {"mode": "rewrite", "retain_percent": float("nan")},
            {"mode": "rewrite", "retain_percent": 101},
            {"mode": "refactor"}, {"mode": {}}, {"mode": None},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _plan_from_inventory("/frozen", manifest, inventory, **kwargs)

    def test_public_rewrite_planning_never_executes_or_changes_original_source(self):
        manifest, inventory = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "executed"
            for name in inventory:
                (root / name).write_text(f"open({str(marker)!r}, 'w').write('bad')\n")
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            plan = plan_capabilities(root, manifest, retain_percent=25, mode="rewrite", scope_preset="all")
            self.assertEqual(plan["mode"], "rewrite")
            self.assertEqual(plan["scope_policy"], "explicit")
            self.assertEqual(plan["selection"]["removed"], [])
            self.assertFalse(marker.exists())
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_public_full_and_custom_scopes_never_auto_prune(self):
        manifest, inventory = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in inventory:
                (root / name).write_text("# source\n" * inventory[name]["lines"])
            complete = plan_capabilities(root, manifest, retain_percent=1, scope_preset="all")
            self.assertEqual(complete["selection"]["removed"], [])
            for percentage in [0.1, 20, 50, 100]:
                with self.subTest(percentage=percentage):
                    plan = plan_capabilities(root, manifest, retain_percent=percentage, excluded=["train"])
                    self.assertEqual(plan["scope_policy"], "explicit")
                    self.assertEqual(plan["selection"]["kept"], ["app", "core", "export", "shared"])
                    self.assertEqual(plan["selection"]["removed"], ["train"])
                    self.assertEqual(len(plan["steps"]), 1)
                    self.assertEqual(plan["source_budget"]["target_lines"], percentage)
                    self.assertEqual(plan["selection"]["source_lines"], 65)
                    self.assertEqual([check["name"] for check in plan["checks"]["needs_adaptation"]], ["mixed"])
                    self.assertEqual(plan["checks"]["retired"], [])

    def test_explicit_scope_respects_dependency_closure_and_fixed_core(self):
        manifest, inventory = fixture()
        plan = _plan_from_inventory("/frozen", manifest, inventory,
            excluded=["shared"], mode="rewrite", scope_policy="explicit")
        self.assertEqual(plan["selection"]["removed"], ["export", "shared", "train"])
        self.assertEqual(plan["selection"]["kept"], ["app", "core"])
        for arguments in [{"excluded": ["core"]}, {"locked": ["export"], "excluded": ["shared"]}]:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "conflict"):
                _plan_from_inventory("/frozen", manifest, inventory,
                    mode="rewrite", scope_policy="explicit", **arguments)
        with self.assertRaisesRegex(ValueError, "legacy prune"):
            _plan_from_inventory("/frozen", manifest, inventory, mode="prune", scope_policy="explicit")

    @unittest.skipUnless(shutil.which("node"), "Node needed for browser/backend parity")
    def test_browser_and_backend_rewrite_decisions_match(self):
        manifest, inventory = fixture()
        baseline = _plan_from_inventory("/frozen", manifest, inventory)
        fields = ["mode", "scope_policy", "status", "retain_percent", "locked", "excluded", "steps", "selection",
                  "minimum", "checks", "unverified_capabilities", "source_budget"]
        cases, expected = [], []
        for mode, policy in [("prune", None), ("rewrite", None), ("rewrite", "explicit")]:
            for retain in [0, 0.1, 25, 50, 100]:
                for locked, excluded in [([], []), (["train"], []), ([], ["export"])]:
                    cases.append({"plan": baseline, "options": {"mode": mode, "scopePolicy": policy,
                                 "retainPercent": retain, "locked": locked, "excluded": excluded}})
                    try:
                        plan = _plan_from_inventory("/frozen", copy.deepcopy(manifest), inventory,
                            retain_percent=retain, locked=locked, excluded=excluded, mode=mode, scope_policy=policy)
                        expected.append({key: plan.get(key) for key in fields})
                    except ValueError:
                        expected.append({"error": True})
        program = """
const fs = require('node:fs'), planner = require(process.argv[1]);
const fields = JSON.parse(process.argv[2]);
const results = JSON.parse(fs.readFileSync(0, 'utf8')).map(({plan, options}) => {
  try {const p = planner.planCapabilities(plan, options);
    return Object.fromEntries(fields.map(k => [k, p[k] ?? null]));}
  catch (_) {return {error: true};}
});
process.stdout.write(JSON.stringify(results));
"""
        actual = json.loads(subprocess.check_output([
            "node", "-e", program, str(ROOT / "src/nanolize/assets/planner.js"), json.dumps(fields)
        ], input=json.dumps(cases), text=True, timeout=30))
        self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()
