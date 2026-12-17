# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution routing is explicit, public-safe, and separate from the plan hash."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from nanolize.capabilities import _plan_from_inventory
from plan_fixtures import token_measurement
from nanolize.public_view import render_public_preview
from nanolize.viewer import _execution_config, _script_json, write_capability_view


def embedded(document):
    return json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                                document, re.S).group(1))


class ExecutionViewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-execution-view-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        manifest = {"schema_version": 1, "name": "Useful engine", "goal": "Run inference",
                    "capabilities": [{"id": "core", "label": "Inference", "required": True,
                                      "paths": ["core.py"]}], "checks": []}
        inventory = {"core.py": {"lines": 4, "sha256": "a" * 64}}
        self.plan = _plan_from_inventory("/private/project", manifest, inventory,
                                         size_measurement=token_measurement(inventory))

    def generate(self, execution=None, name="view.html"):
        path = self.root / name
        write_capability_view(self.plan, path, execution=execution)
        return path

    def test_offline_payload_does_not_enable_execution(self):
        document = self.generate().read_text()
        self.assertNotIn("execution", embedded(document))
        self.assertIn('id="submit-button" class="button button-primary" hidden', document)
        self.assertIn("Export selection", document)
        self.assertIn("NanolizeCapabilityExecution", document)

    def test_explicit_api_routing_is_separate_from_unchanged_manifest_and_plan(self):
        config = {"mode": "api", "submit_url": "/api/jobs"}
        document = self.generate(config).read_text()
        self.assertEqual(embedded(document)["execution"], config)
        self.assertEqual(embedded(document)["plan"], self.plan)
        self.assertEqual(document.count("<script"), 4)
        self.assertNotRegex(document, r'<(?:script|link)[^>]+(?:src|href)=')

    def test_public_preview_discards_api_routing_and_any_forged_execution_secrets(self):
        path = self.generate({"mode": "api", "submit_url": "/api/jobs"})
        document = path.read_text()
        data = embedded(document)
        data["execution"]["token"] = "SECRET_EXECUTION_CREDENTIAL"
        path.write_text(re.sub(r'(<script id="nanolize-data" type="application/json">).*?(</script>)',
                               lambda match: match[1] + _script_json(data) + match[2], document, flags=re.S))
        public = render_public_preview(path, "2030-01-01T00:00:00+00:00").decode()
        self.assertNotIn("execution", embedded(public))
        self.assertNotIn("SECRET_EXECUTION_CREDENTIAL", public)
        self.assertNotIn("/private/project", public)

    def test_public_portal_retains_only_explicit_https_routing_and_original_hash(self):
        config = {"mode": "portal", "portal_url": "https://owner.example/execute"}
        public = render_public_preview(self.generate(config), "2030-01-01T00:00:00+00:00").decode()
        self.assertEqual(embedded(public)["execution"], config)
        self.assertEqual(embedded(public)["plan"]["manifest_sha256"], self.plan["manifest_sha256"])
        self.assertNotIn("/private/project", public)

    def test_unsafe_routing_and_execution_policy_fields_are_rejected_before_writing(self):
        invalid = [
            {"mode": []}, {"mode": "api", "submit_url": "https://elsewhere.example/jobs"},
            {"mode": "api", "submit_url": "//elsewhere.example/jobs"},
            {"mode": "api", "submit_url": "/%2felsewhere.example/jobs"},
            {"mode": "api", "submit_url": "/api/../jobs"},
            {"mode": "api", "submit_url": "/api/jobs?token=SECRET"},
            {"mode": "api", "submit_url": "/api/jobs", "argv": ["runner"]},
            {"mode": "api", "submit_url": "/api/jobs", "task_effort_enabled": True},
            {"mode": "portal", "portal_url": "https://owner.example/execute", "task_effort_enabled": False},
            {"mode": "portal", "portal_url": "http://owner.example/execute"},
            {"mode": "portal", "portal_url": "https://user:SECRET@owner.example/execute"},
            {"mode": "portal", "portal_url": "https://owner.example/execute#secret"},
            {"mode": "portal", "portal_url": "https://owner.example/execute", "token": "SECRET"},
            {"mode": "api", "submit_url": "/api/jobs", "review_id": "../reviews"},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                write_capability_view(self.plan, self.root / "bad.html", execution=value)
        self.assertFalse((self.root / "bad.html").exists())
        self.assertIsNone(_execution_config(None))
        # A review id scopes the page's saved submission to that one review.
        scoped = {"mode": "api", "submit_url": "/api/jobs", "review_id": "a" * 32}
        self.assertEqual(_execution_config(scoped)["review_id"], "a" * 32)


if __name__ == "__main__":
    unittest.main()
