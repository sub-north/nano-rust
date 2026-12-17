# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The offline viewer and CLI must make identical decisions on the same graph."""

import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path

from nanolize.capabilities import _plan_from_inventory as _frozen_plan
from plan_fixtures import token_measurement

ROOT = Path(__file__).resolve().parents[1]
KEYS = [
    "status",
    "retain_percent",
    "locked",
    "excluded",
    "steps",
    "selection",
    "minimum",
    "checks",
    "unverified_capabilities",
]


def _plan_from_inventory(root, manifest, inventory, **options):
    return _frozen_plan(root, manifest, inventory, size_measurement=token_measurement(inventory), **options)


@unittest.skipUnless(shutil.which("node"), "Node is needed for browser/backend decision parity")
class PlannerParityTests(unittest.TestCase):
    def test_shared_files_cycles_pins_exclusions_and_budgets_match(self):
        randomizer = random.Random(1147)
        cases, expected = [], []
        for case in range(45):
            inventory = {
                f"unit-{i}.py": {"lines": randomizer.randrange(0, 100), "sha256": "a" * 64}
                for i in range(8)
            }
            nodes = [
                {
                    "id": "core",
                    "label": "Minimum workflow",
                    "required": True,
                    "paths": ["unit-0.py"],
                }
            ]
            ids = ["core"] + [f"feature-{i}" for i in range(9)]
            for i, identity in enumerate(ids[1:], 1):
                dependencies = randomizer.sample(
                    [key for key in ids if key != identity], randomizer.randrange(0, 3)
                )
                nodes.append(
                    {
                        "id": identity,
                        "label": identity,
                        "parent": randomizer.choice([None] + ids[:i]),
                        "paths": [f"unit-{randomizer.randrange(1, 7)}.py"],
                        "depends_on": dependencies,
                    }
                )
            manifest = {
                "schema_version": 1,
                "name": "Parity",
                "goal": "Keep a usable task",
                "capabilities": nodes,
                "checks": [
                    {"name": "core", "argv": ["python", "-c", "pass"], "capabilities": ["core"]},
                    {
                        "name": "shared",
                        "argv": ["python", "-c", "pass"],
                        "capabilities": [ids[1], ids[2]],
                    },
                ],
            }
            base = _plan_from_inventory("/frozen", manifest, inventory)
            for retain in [0, 37.5, 50, 100]:
                locked = randomizer.sample(ids, randomizer.randrange(0, 3))
                excluded = randomizer.sample(ids[1:], randomizer.randrange(0, 3))
                cases.append(
                    {
                        "plan": base,
                        "options": {
                            "retainPercent": retain,
                            "locked": locked,
                            "excluded": excluded,
                        },
                    }
                )
                try:
                    result = _plan_from_inventory(
                        "/frozen",
                        manifest,
                        inventory,
                        retain_percent=retain,
                        locked=locked,
                        excluded=excluded,
                    )
                    expected.append({key: result[key] for key in KEYS})
                except ValueError:
                    expected.append({"error": True})
        program = """
const fs = require('node:fs');
const planner = require(process.argv[1]);
const keys = JSON.parse(process.argv[2]);
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = cases.map(({plan,options}) => {
  try {
    const result = planner.planCapabilities(plan, options);
    return Object.fromEntries(keys.map(key => [key, result[key]]));
  } catch (_) { return {error:true}; }
});
process.stdout.write(JSON.stringify(results));
"""
        completed = subprocess.run(
            ["node", "-e", program, str(ROOT / "src/nanolize/assets/planner.js"), json.dumps(KEYS)],
            input=json.dumps(cases),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        actual = json.loads(completed.stdout)
        self.assertEqual(len(actual), 180)
        for index, (python, browser) in enumerate(zip(expected, actual)):
            with self.subTest(case=index):
                self.assertEqual(python, browser)

    def test_large_shared_graph_scope_is_one_explicit_stage(self):
        nodes = [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}]
        nodes += [
            {"id": f"feature-{i:04}", "label": str(i), "paths": ["shared.py"]} for i in range(499)
        ]
        manifest = {
            "schema_version": 1,
            "name": "Large graph",
            "goal": "Retain the core",
            "capabilities": nodes,
        }
        inventory = {
            "core.py": {"lines": 1, "sha256": "a" * 64},
            "shared.py": {"lines": 20, "sha256": "b" * 64},
        }
        plan = _plan_from_inventory("/frozen", manifest, inventory,
                                    excluded=[node["id"] for node in nodes[1:]])
        self.assertEqual(len(plan["steps"]), 1)
        self.assertEqual(len(plan["selection"]["removed_now"]), 499)
        self.assertEqual(plan["minimum"]["source_lines"], 1)
        self.assertEqual(plan["selection"]["kept"], ["core"])


if __name__ == "__main__":
    unittest.main()
