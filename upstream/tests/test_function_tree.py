# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional descriptions are browse-only; static discovery never runs a target."""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path

from nanolize.capabilities import discover_capabilities, plan_capabilities
from nanolize.public_view import _public_verification, render_public_preview
from nanolize.viewer import write_capability_view


def payload(document):
    return json.loads(re.search(
        r'<script id="nanolize-data" type="application/json">(.*?)</script>', document, re.S
    ).group(1))


class FunctionTreeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-function-tree-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def run():\n    return 1\n")
        (self.root / "extra.py").write_text("def decorate(value):\n    return str(value)\n")
        self.manifest = {"schema_version": 1, "name": "Example", "goal": "A usable engine",
                         "capabilities": [
                             {"id": "core", "label": "Run inference", "required": True,
                              "paths": ["core.py"]},
                             {"id": "extra", "label": "Format results", "paths": ["extra.py"]}
                         ], "checks": []}

    def test_features_change_manifest_hash_but_never_pruning_or_counts(self):
        plain = plan_capabilities(self.root, self.manifest)
        self.assertTrue(all("features" not in node for node in plain["manifest"]["capabilities"]))
        rich = copy.deepcopy(self.manifest)
        rich["capabilities"][1]["features"] = [
            {"id": "pretty", "label": "Readable results", "description": "Format model output."}
        ]
        detailed = plan_capabilities(self.root, rich)
        for key in ["selection", "baseline", "steps", "minimum", "checks", "protected_files"]:
            self.assertEqual(plain[key], detailed[key], key)
        self.assertNotEqual(plain["manifest_sha256"], detailed["manifest_sha256"])
        self.assertEqual(len(detailed["capabilities"]), 2)
        self.assertEqual(detailed["capabilities"][1]["features"], rich["capabilities"][1]["features"])

    def test_english_manifest_produces_english_local_and_public_function_tree_ui(self):
        self.manifest["capabilities"][0]["features"] = [
            {"id": "decode", "label": "Decode predictions",
             "description": "Convert model output into useful predictions."}
        ]
        plan = plan_capabilities(self.root, self.manifest)
        original = copy.deepcopy(plan)
        output = self.root / "english.html"
        write_capability_view(plan, output)
        local = output.read_text()
        public = render_public_preview(output, "2030-01-01T00:00:00+00:00").decode()
        for kind, document in [("local", local), ("public", public)]:
            with self.subTest(view=kind):
                self.assertIn('<html lang="en">', document)
                self.assertIn("NanolizeSemanticZoom", document)
                self.assertNotRegex(document,
                                    r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")
                for label in ["Jump to module", "Function details", "Hidden", "Show all steps",
                              "Steps follow their module; no independent selection or source cost.",
                              "not independently pruned, measured, or verified.", "Expand all", "Collapse branch",
                              "Overview", "Advanced display"]:
                    self.assertIn(label, document)
                embedded = payload(document)["plan"]
                self.assertEqual(embedded["manifest_sha256"], original["manifest_sha256"])
                for field in ["kept", "removed", "retained_files", "source_lines", "source_files",
                              "retained_percent", "step"]:
                    self.assertEqual(embedded["selection"][field], original["selection"][field])
                self.assertEqual(embedded["baseline"], original["baseline"])
                self.assertEqual(embedded["capabilities"][0]["features"],
                                 original["capabilities"][0]["features"])
        self.assertEqual(payload(local)["plan"], original)
        self.assertEqual(plan, original)

    def test_invalid_function_descriptions_cannot_smuggle_scope_or_large_payloads(self):
        malformed = [None, {}, [{"label": ""}], [{"label": "x", "description": 4}],
                     [{"label": "x", "paths": ["core.py"]}],
                     [{"label": "x", "required": True}],
                     [{"label": "x", "id": "../escape"}],
                     [{"label": "x", "id": "same"}, {"label": "y", "id": "same"}],
                     [{"label": "x"}] * 101, [{"label": "x" * 301}]]
        for value in malformed:
            with self.subTest(value=str(value)[:80]):
                manifest = copy.deepcopy(self.manifest)
                manifest["capabilities"][0]["features"] = value
                with self.assertRaises(ValueError):
                    plan_capabilities(self.root, manifest)

    def test_public_features_are_inert_keep_original_hash_and_do_not_publish_commands(self):
        hostile = '</script><script>globalThis.pwned=true</script>'
        self.manifest["capabilities"][0]["features"] = [
            {"id": "decode", "label": hostile, "description": "Return useful results."}]
        self.manifest["checks"] = [{"name": "Contract", "argv": ["python", "-c", "SECRET_COMMAND"],
                                     "capabilities": ["core"]}]
        plan = plan_capabilities(self.root, self.manifest)
        output = self.root / "view.html"
        write_capability_view(plan, output)
        document = render_public_preview(output, "2030-01-01T00:00:00+00:00").decode()
        public = payload(document)["plan"]
        self.assertEqual(public["manifest_sha256"], plan["manifest_sha256"])
        self.assertEqual(public["capabilities"][0]["features"][0]["label"], hostile)
        self.assertEqual(public["manifest"]["capabilities"][0]["features"],
                         public["capabilities"][0]["features"])
        self.assertNotIn("SECRET_COMMAND", document)
        self.assertNotIn(str(self.root), document)
        self.assertNotIn('</script><script>globalThis.pwned', document)
        self.assertNotRegex(document, r'<(?:script|link)[^>]+(?:src|href)=')
        self.assertIn('id="function-focus"', document)
        self.assertIn('id="function-depth"', document)

    def test_public_rebuild_rejects_forged_feature_scope_fields(self):
        # plan_capabilities validates features once; the direct view shows the plan it produced,
        # and the public rebuild, which reads an edited HTML file, validates them again.
        forged = json.loads(json.dumps(self.manifest))
        forged["capabilities"][0]["features"] = [{"label": "bad", "depends_on": ["extra"]}]
        with self.assertRaisesRegex(ValueError, "Feature fields"):
            plan_capabilities(self.root, forged)
        plan = plan_capabilities(self.root, self.manifest)
        plan["capabilities"][0].pop("features", None)
        output = self.root / "good.html"
        write_capability_view(plan, output)
        raw = output.read_text()
        value = payload(raw)
        value["plan"]["capabilities"][0]["features"] = [{"label": "bad", "paths": ["extra.py"]}]
        raw = re.sub(r'(<script id="nanolize-data" type="application/json">).*?(</script>)',
                     lambda m: m[1] + json.dumps(value) + m[2], raw, flags=re.S)
        output.write_text(raw)
        with self.assertRaises(ValueError):
            render_public_preview(output, "2030-01-01T00:00:00+00:00")

    def test_discovery_reports_symbols_registrations_local_import_risks_and_entrypoint_hints(self):
        package = self.root / "src" / "gadget"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("from . import engine, missing\n")
        marker = self.root / "EXECUTED"
        (package / "engine.py").write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).touch()\n"
            "@MODELS.register()\nclass Predictor:\n    '''Run a model.'''\n    def predict(self):\n        return 1\n"
        )
        entry = "src/gadget/cli.py"
        (self.root / entry).write_text("from .engine import Predictor\n"
                                      "if __name__ == '__main__':\n    raise RuntimeError('never run')\n")
        found = discover_capabilities(self.root, entrypoints=[entry])
        self.assertFalse(marker.exists())
        symbols = found["static_evidence"]["symbols"]
        self.assertTrue(any(item["name"] == "Predictor" and item["kind"] == "class" for item in symbols))
        self.assertTrue(any(item["name"] == "Predictor.predict" for item in symbols))
        self.assertEqual(found["static_evidence"]["registrations"][0]["registry"], "MODELS")
        self.assertTrue(any("src/gadget/engine.py" in item["local_targets"]
                            for item in found["static_evidence"]["imports"]))
        self.assertTrue(any("missing" in item["unresolved_names"] for item in found["import_risks"]))
        self.assertTrue(all(item["review_required"] for item in found["import_risks"]))
        self.assertEqual(found["entrypoints"]["selected"], [entry])
        self.assertIn(entry, [item["path"] for item in found["entrypoints"]["candidates"]])
        self.assertEqual(found["smoke_hints"][0]["argv"],
                         ["python", "-B", "-m", "gadget.cli", "--help"])
        self.assertTrue(found["smoke_hints"][0]["authorization_required"])
        self.assertFalse(found["smoke_hints"][0]["executed"])
        self.assertTrue(found["requires_agent_mapping"])
        for invalid in [["../escape.py"], ["src/gadget"], ["/tmp/external.py"], "core.py"]:
            with self.subTest(entrypoints=invalid), self.assertRaises(ValueError):
                discover_capabilities(self.root, entrypoints=invalid)

    def test_scoped_check_metadata_remains_part_of_frozen_manifest(self):
        (self.root / "test_example.py").write_text("def test_run():\n    pass\n")
        self.manifest["checks"] = [
            {"name": "original", "argv": ["python", "-m", "pytest", "test_example.py"],
             "test_nodes": ["test_example.py::test_run"], "capabilities": ["core", "extra"]},
            {"name": "adapted", "role": "adapted", "adapts": "original",
             "argv": ["python", "-m", "pytest", "test_example.py::test_run"],
             "test_nodes": ["test_example.py::test_run"], "capabilities": ["core"]}
        ]
        plan = plan_capabilities(self.root, self.manifest)
        self.assertEqual(plan["manifest"]["checks"][1]["adapts"], "original")
        self.assertEqual(plan["manifest"]["checks"][0]["test_nodes"], ["test_example.py::test_run"])
        self.manifest["checks"][1]["adapts"] = "missing"
        with self.assertRaises(ValueError):
            plan_capabilities(self.root, self.manifest)

    def test_runtime_and_environment_declarations_are_not_lost_by_normalization(self):
        check = {"name": "binding", "argv": ["python", "-c", "pass"],
                 "capabilities": ["core"],
                 "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["."],
                             "forbid_native_modules": ["core._C"]},
                 "env_allowlist": ["PATH"], "env": {"OMP_NUM_THREADS": "2"}}
        self.manifest["checks"] = [check]
        first = plan_capabilities(self.root, self.manifest)
        normalized = first["manifest"]["checks"][0]
        for field in ["runtime", "env_allowlist", "env"]:
            self.assertEqual(normalized[field], check[field])
        check["env"]["OMP_NUM_THREADS"] = "1"
        self.assertNotEqual(first["manifest_sha256"],
                            plan_capabilities(self.root, self.manifest)["manifest_sha256"])

    def test_installation_summary_has_a_strict_public_shape_separate_from_check_counts(self):
        plan = plan_capabilities(self.root, self.manifest)
        summary = {"status": "passed", "checks_passed": 2, "checks_total": 2,
                   "environment_metadata_complete": True}
        verification = {"tests": {"passed": 5}, "installation_evidence": summary}
        output = self.root / "installation.html"
        write_capability_view(plan, output, verification)
        public = payload(render_public_preview(output, "2030-01-01T00:00:00+00:00").decode())
        self.assertEqual(public["verification"]["installation_evidence"], summary)
        self.assertEqual(public["verification"]["tests"]["passed"], 5)
        self.assertEqual(public["plan"]["manifest_sha256"], plan["manifest_sha256"])
        for update in [{"argv": ["SECRET"]}, {"status": "maybe"}, {"checks_passed": True},
                       {"checks_passed": 3}, {"checks_total": -1},
                       {"environment_metadata_complete": 1}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                _public_verification({"installation_evidence": {**summary, **update}}, plan)

    def test_public_repair_summary_does_not_turn_original_failures_into_passes(self):
        self.manifest["checks"] = [{"name": "original", "argv": ["python", "-c", "SECRET"],
                                   "capabilities": ["core"]}]
        plan = plan_capabilities(self.root, self.manifest)
        verification = {"status": "unverified", "tests": {"passed": 0, "fixed_baseline_failure": 1},
                        "capability_results": [{"id": "core", "status": "unverified",
                            "check_status": "fixed_baseline_failure", "baseline_status": "failed",
                            "candidate_status": "passed", "checks": ["original"],
                            "blockers": [{"message": str(self.root)}]}],
                        "checks": [{"name": "original", "status": "fixed_baseline_failure",
                                    "current": {"stdout": "SECRET"}}]}
        output = self.root / "repaired.html"
        write_capability_view(plan, output, verification)
        document = render_public_preview(output, "2030-01-01T00:00:00+00:00").decode()
        summary = payload(document)["verification"]
        self.assertEqual(summary["tests"]["passed"], 0)
        self.assertEqual(summary["tests"]["fixed_baseline_failure"], 1)
        self.assertEqual(summary["capability_results"][0]["status"], "unverified")
        self.assertEqual(summary["capability_results"][0]["check_status"], "fixed_baseline_failure")
        self.assertEqual(summary["capability_results"][0]["candidate_status"], "passed")
        self.assertEqual(summary["checks"][0]["status"], "fixed_baseline_failure")
        self.assertNotIn("SECRET", document)
        self.assertNotIn(str(self.root), document)


if __name__ == "__main__":
    unittest.main()
