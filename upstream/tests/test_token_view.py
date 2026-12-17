# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token budget projections share the frozen Python/JS inventory and units."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from nanolize.capabilities import _plan_from_inventory
from nanolize.code_size import TOKENIZER
from nanolize.public_view import _public_plan, _public_verification

ROOT = Path(__file__).resolve().parents[1]


def token_fixture():
    facts = [("core.py", 2, 10), ("extra.py", 3, 900), ("verbose.py", 100, 40), ("unmapped.py", 1, 5)]
    inventory = {name: {"lines": lines, "sha256": "a" * 64} for name, lines, _ in facts}
    measured = {name: {**inventory[name], "tokens": tokens, "bytes": 1000, "category": "source"} for name, _, tokens in facts}
    measured["settings.json"] = {"lines": 1, "tokens": 300, "bytes": 800, "category": "configuration", "sha256": "b" * 64}
    measurement = {"schema_version": 1, "metric": "tokens", "tokenizer": dict(TOKENIZER), "inventory": measured,
                   "source_tokens": 955, "configuration_tokens": 300, "total_tokens": 1255,
                   "complete": True, "warnings": [], "excluded_files": {}}
    manifest = {"schema_version": 1, "name": "Token scope", "goal": "Preserve the selected behavior", "checks": [],
                "capabilities": [{"id": "root", "label": "Application", "required": True, "parent": None, "paths": []},
                                 {"id": "core", "label": "Core", "required": True, "parent": "root", "paths": ["core.py"]},
                                 {"id": "extra", "label": "Compact text", "parent": "root", "paths": ["extra.py"]},
                                 {"id": "verbose", "label": "Spaced source", "parent": "root", "paths": ["verbose.py"]}]}
    return _plan_from_inventory("/private/not-published", manifest, inventory, retain_percent=50,
                                size_measurement=measurement)


class TokenPublicViewTests(unittest.TestCase):
    def test_public_counts_preserve_configuration_cost_and_strip_private_metadata(self):
        plan = token_fixture()
        plan["size_measurement"]["excluded_files"] = {"/private/secret-test.py": {"secret": "SECRET_NOT_PUBLIC"}}
        plan["size_measurement"]["private_note"] = "SECRET_NOT_PUBLIC"
        public = _public_plan(plan)
        self.assertEqual(public["baseline"]["total_tokens"], 1255)
        self.assertEqual(public["protected_configuration_files"], ["settings.json"])
        self.assertEqual(public["source_budget"]["target_tokens"], 627)
        self.assertEqual(public["source_budget"]["metric"], "tokens")
        self.assertEqual(public["selection"]["source_lines"], 106)
        self.assertNotIn("excluded_files", public["size_measurement"])
        self.assertNotIn("SECRET_NOT_PUBLIC", json.dumps(public))
        self.assertNotIn("/private/", json.dumps(public))
        self.assertEqual(_public_plan(public), public)

    def test_corrupt_token_totals_policy_paths_and_source_binding_fail_closed(self):
        mutations = [lambda p: p["size_measurement"].update(total_tokens=1),
                     lambda p: p["size_measurement"]["tokenizer"].update(encoding="other"),
                     lambda p: p["size_measurement"]["inventory"]["core.py"].update(sha256="c" * 64),
                     lambda p: p["selection"].update(total_tokens=1),
                     lambda p: p["selection"].update(retained_percent=1),
                     lambda p: p["size_measurement"]["inventory"].update({"/private/file": p["size_measurement"]["inventory"].pop("settings.json")})]
        for mutation in mutations:
            plan = token_fixture();mutation(plan)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _public_plan(plan)

    def test_incomplete_measurement_uses_public_subtotal_notice(self):
        plan = token_fixture();plan["size_measurement"].update(complete=False, warnings=["/private/SECRET_NOT_PUBLIC"])
        public = _public_plan(plan)
        self.assertFalse(public["complete"])
        self.assertFalse(public["baseline"]["complete"])
        self.assertIn("subtotal", " ".join(public["size_measurement"]["warnings"]))
        self.assertNotIn("SECRET_NOT_PUBLIC", json.dumps(public))

    def test_actual_verification_keeps_tokens_separate_from_informational_lines(self):
        plan = _public_plan(token_fixture())
        actual = {"metric": "tokens", "tokenizer": dict(TOKENIZER), "source_lines": 80, "source_files": 4,
                  "baseline_source_lines": 106, "estimated_source_lines": None, "retained_percent": 40000 / 1255,
                  "source_retained_percent": 8000 / 106, "source_tokens": 100, "configuration_tokens": 300,
                  "total_tokens": 400, "baseline_tokens": 1255, "target_tokens": 627,
                  "target_percent": 50, "complete": True, "target_met": True}
        projected = _public_verification({"actual_size": actual, "budget_status": "met"}, plan)["actual_size"]
        self.assertEqual(projected["total_tokens"], 400)
        self.assertEqual(projected["source_lines"], 80)
        self.assertEqual(projected["retained_percent"], 40000 / 1255)
        changed = {**actual, "total_tokens": 999}
        with self.assertRaises(ValueError):_public_verification({"actual_size": changed}, plan)

    @unittest.skipUnless(shutil.which("node"), "Node needed for Python/browser parity")
    def test_python_and_js_share_token_stages_targets_and_protected_configuration(self):
        cases, expected = [], []
        fields = ["status", "source_budget", "selection", "steps", "minimum", "checks"]
        plan = token_fixture()
        for retain in [0.1, 25, 50, 80, 100]:
            for excluded in [[], ["extra"]]:
                options = {"retainPercent": retain, "excluded": excluded}
                result = _plan_from_inventory("/unused", plan["manifest"], plan["inventory"], retain_percent=retain,
                    excluded=excluded, size_measurement=plan["size_measurement"])
                expected.append({key: result[key] for key in fields});cases.append({"plan": _public_plan(plan), "options": options})
        script = "const x=JSON.parse(require('fs').readFileSync(0,'utf8')),p=require(process.argv[1]);process.stdout.write(JSON.stringify(x.cases.map(c=>{const r=p.planCapabilities(c.plan,c.options);return Object.fromEntries(x.fields.map(k=>[k,r[k]]))})))"
        actual = subprocess.check_output(["node", "-e", script, str(ROOT / "src/nanolize/assets/planner.js")],
            input=json.dumps({"cases": cases, "fields": fields}), text=True, timeout=30)
        self.assertEqual(json.loads(actual), expected)


if __name__ == "__main__": unittest.main()
