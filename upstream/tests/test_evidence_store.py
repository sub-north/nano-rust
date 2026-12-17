# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static evidence identity, source boundaries, focused views and cache rejection."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import evidence_store as store
from nanolize.capabilities import discover_capabilities
from nanolize.repository import collect_snapshot


class EvidenceStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nanolize-evidence-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "target"
        self.root.mkdir()
        (self.root / "pkg").mkdir()
        (self.root / "pkg/main.py").write_text(
            "from .helper import compute\ndef main():\n    return compute(2)\n"
            "if __name__ == '__main__':\n    main()\n")
        (self.root / "pkg/helper.py").write_text("def compute(value):\n    return value + 1\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/test_core.py").write_text(
            "from pkg.helper import compute\nclass TestCore:\n"
            "    def test_value(self):\n        assert compute(2) == 3\n")
        (self.root / "README.md").write_text("# Example\nCompute a value.\n")
        (self.root / "requirements.txt").write_text("example==1\n")
        self.manifest = {
            "schema_version": 1, "name": "Example", "goal": "Compute values",
            "capabilities": [
                {"id": "core", "label": "Core", "required": True, "paths": ["pkg"],
                 "evidence": ["Human explanation with no resolvable source citation"]}],
            "checks": [{"name": "value", "argv": ["pytest", "tests/test_core.py"],
                        "capabilities": ["core"],
                        "test_nodes": ["tests/test_core.py::TestCore::test_value"]}]}
        # Operation registry is integrated independently by the parent agent.
        operation = patch.object(store, "_operation_digest", return_value="operation-v1")
        operation.start()
        self.addCleanup(operation.stop)

    def discover(self, **options):
        return store.discover_evidence(self.root, **options)

    def inspect(self, result, **options):
        return store.inspect_evidence(self.root, result["evidence_id"], **options)

    def artifact(self, result):
        return self.root / ".nanolize/evidence" / (result["evidence_id"] + ".json")

    def test_summary_is_small_static_and_legacy_discovery_unchanged(self):
        marker = self.root / "executed"
        (self.root / "pkg/danger.py").write_text(
            "from pathlib import Path\nPath(" + repr(str(marker)) + ").touch()\n")
        before = {p.relative_to(self.root): p.read_bytes()
                  for p in self.root.rglob("*") if p.is_file()}
        legacy_before = discover_capabilities(self.root)
        result = self.discover()
        self.assertNotIn("records", result)
        self.assertNotIn("inventory", result)
        self.assertFalse(result["cache"]["reused"])
        self.assertFalse(result["cache"]["execution_results_reused"])
        self.assertTrue(result["summary"]["unknown"])
        self.assertFalse(marker.exists())
        for path, data in before.items():
            self.assertEqual((self.root / path).read_bytes(), data)
        self.assertEqual(legacy_before, discover_capabilities(self.root))

    def test_complete_static_cache_reuses_original_identity_without_rediscovery(self):
        first = self.discover()
        with patch.object(store, "discover_capabilities", side_effect=AssertionError("reanalyzed")):
            second = self.discover()
        self.assertEqual(first["evidence_id"], second["evidence_id"])
        self.assertTrue(second["cache"]["reused"])
        self.assertEqual(first["cache"]["original_created_at"],
                         second["cache"]["original_created_at"])
        self.assertEqual(first["summary"]["unknown"], second["summary"]["unknown"])

    def test_cache_and_focused_reads_hash_files_without_reparsing_python(self):
        first = self.discover()
        with patch("nanolize.repository.analyze_python", side_effect=AssertionError("parsed Python")):
            second = self.discover()
            page = self.inspect(first, section="symbol")
        self.assertTrue(second["cache"]["reused"])
        self.assertTrue(page["records"])

    def test_hash_only_snapshot_preserves_enumeration_hashes_and_boundaries(self):
        outside = Path(self.temp.name) / "outside.py"
        outside.write_text("private = True\n")
        (self.root / "external.py").symlink_to(outside)
        full = collect_snapshot(self.root)
        with patch("nanolize.repository.analyze_python", side_effect=AssertionError("parsed Python")):
            hashed = collect_snapshot(self.root, analyze=False)
        for key in ("files", "root", "repository_id", "git_head", "warnings", "complete"):
            self.assertEqual(full[key], hashed[key])
        self.assertNotIn("external.py", hashed["files"])
        self.assertEqual(hashed["analysis"], {})
        self.assertEqual(hashed["contracts"], {})
        self.assertEqual(hashed["metrics"]["function_count"], 0)
        self.assertGreater(full["metrics"]["function_count"], 0)

    def test_parse_failures_remain_unknown_and_are_not_replayed_as_complete(self):
        (self.root / "pkg/broken.py").write_text("def broken(:\n")
        first, second = self.discover(), self.discover()
        self.assertFalse(first["summary"]["complete"])
        self.assertFalse(second["cache"]["reused"])
        self.assertFalse(self.inspect(first)["source_complete"])

    def test_tracked_and_untracked_working_tree_changes_invalidate_same_git_head(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Fixture", "-c",
                        "user.email=fixture@example.invalid", "commit", "-qm", "fixture"],
                       check=True)
        previous = self.discover()
        head = previous["identity"]["git_head"]
        mutations = [("pkg/helper.py", "def compute(value):\n    return value + 2\n"),
                     ("tests/test_new.py", "def test_new():\n    pass\n"),
                     ("README.md", "# Changed promise\n"),
                     ("requirements.txt", "example==2\n"),
                     ("pkg/untracked.py", "value = 4\n")]
        for name, content in mutations:
            with self.subTest(path=name):
                (self.root / name).write_text(content)
                current = self.discover()
                self.assertFalse(current["cache"]["reused"])
                self.assertNotEqual(current["evidence_id"], previous["evidence_id"])
                self.assertEqual(current["identity"]["git_head"], head)
                with self.assertRaisesRegex(ValueError, "changed"):
                    self.inspect(previous)
                previous = current

    def test_configuration_scope_and_mapping_bind_reuse(self):
        first = self.discover()
        configurations = [
            {"scope": "pkg"}, {"entrypoints": ["pkg/main.py"]},
            {"manifest": self.manifest}, {"analysis_config": {"mode": "focused"}}]
        for options in configurations:
            with self.subTest(options=options):
                result = self.discover(**options)
                self.assertNotEqual(first["evidence_id"], result["evidence_id"])
                self.assertFalse(result["cache"]["reused"])
                self.assertTrue(self.discover(**options)["cache"]["reused"])

    def test_focused_capability_test_node_and_entrypoint_views_resolve_actual_sources(self):
        result = self.discover(manifest=self.manifest, entrypoints=["pkg/main.py"])
        cap = self.inspect(result, capability="core", limit=200)
        self.assertIn("source", {record["kind"] for record in cap["records"]})
        legacy = self.inspect(result, section="legacy")["records"][0]
        self.assertEqual(legacy["status"], "unknown")
        self.assertIsNone(legacy["reference"])
        check = self.inspect(result, check_id="value")
        self.assertEqual(check["total"], 1)
        self.assertEqual(check["records"][0]["reference"]["test_node"],
                         "tests/test_core.py::TestCore::test_value")
        self.assertEqual(check["verification_status"], "unverified")
        entry = self.inspect(result, entrypoint="pkg/main.py", section="symbol")
        self.assertEqual({item["reference"]["symbol"] for item in entry["records"]},
                         {"compute", "main"})
        for item in cap["records"]:
            ref = item["reference"]
            if ref:
                self.assertTrue((self.root / ref["path"]).is_file())
                self.assertEqual(len(ref["sha256"]), 64)
        query = self.inspect(result, query="compute", section="symbol")
        self.assertEqual(query["total"], 1)
        self.assertEqual(query["parent_evidence_id"], result["evidence_id"])

    def test_pagination_and_source_truncation_do_not_hide_unknown(self):
        (self.root / "README.md").write_text("# Promise\n" + "long " * 1500)
        result = self.discover()
        self.assertTrue(result["summary"]["truncated"])
        first = self.inspect(result, limit=1)
        self.assertTrue(first["truncated"])
        self.assertTrue(first["source_truncated"])
        self.assertEqual(first["next_offset"], 1)
        second = self.inspect(result, offset=1, limit=200)
        self.assertTrue(second["truncated"])
        self.assertIsNone(second["next_offset"])
        self.assertEqual(second["unknown"], first["unknown"])
        doc = self.inspect(result, section="documentation")
        self.assertTrue(doc["records"][0]["truncated"])
        self.assertEqual(len(doc["records"][0]["data"]["excerpt"]), 4000)

    def test_incomplete_snapshots_are_retained_but_never_cache_hits(self):
        original = store.collect_snapshot

        def partial(*args, **kwargs):
            snapshot = original(*args, **kwargs)
            snapshot["complete"] = False
            snapshot["warnings"] = ["File limit reached"]
            return snapshot

        with patch.object(store, "collect_snapshot", side_effect=partial):
            first, second = self.discover(), self.discover()
            self.assertFalse(first["cache"]["cacheable"])
            self.assertFalse(second["cache"]["reused"])
            page = self.inspect(first)
            self.assertFalse(page["source_complete"])
            self.assertTrue(page["source_truncated"])
            self.assertTrue(any("incomplete" in text for text in page["unknown"]))

    def test_modified_missing_and_symlinked_artifacts_are_rejected(self):
        for mutation in ["modified", "missing", "symlink"]:
            with self.subTest(mutation=mutation):
                result = self.discover(analysis_config={"case": mutation})
                path = self.artifact(result)
                if mutation == "modified":
                    data = json.loads(path.read_text())
                    data["content"]["summary"]["source_lines"] = 0
                    path.write_text(json.dumps(data))
                elif mutation == "missing":
                    path.unlink()
                else:
                    outside = Path(self.temp.name) / "artifact.json"
                    outside.write_bytes(path.read_bytes())
                    path.unlink()
                    path.symlink_to(outside)
                with self.assertRaises(ValueError):
                    self.inspect(result)
                with self.assertRaises(ValueError):
                    self.discover(analysis_config={"case": mutation})

    def test_source_deletion_cannot_replay_previous_result(self):
        result = self.discover()
        (self.root / "pkg/helper.py").unlink()
        with self.assertRaisesRegex(ValueError, "changed"):
            self.inspect(result)
        current = self.discover()
        self.assertNotEqual(result["evidence_id"], current["evidence_id"])

    def test_current_parser_environment_and_operation_contract_are_rechecked(self):
        result = self.discover()
        with patch.object(store, "_operation_digest", return_value="operation-v2"):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.inspect(result)
            self.assertFalse(self.discover()["cache"]["reused"])
        with patch.object(store, "_parser_identity", return_value={"parser": "changed"}):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.inspect(result)
            self.assertFalse(self.discover()["cache"]["reused"])
        changed = copy.deepcopy(result["identity"])
        changed["scope"] = "pkg"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.inspect(result, expected_identity=changed)
        self.inspect(result, expected_identity=result["identity"])

    def test_a_link_the_snapshot_holds_is_referenced_as_the_link_and_fails_no_discovery(self):
        # requests: tests/certs/mtls/client/ca -> ../../expired/ca. The snapshot holds such a link between test
        # directories as one file, bound to its text; a reference to it was refused as "following a link", and
        # the whole discovery failed, whatever scope was asked.
        (self.root / "tests/certs/expired/ca").mkdir(parents=True)
        (self.root / "tests/certs/expired/ca/ca.crt").write_text("certificate\n")
        (self.root / "tests/certs/valid").mkdir()
        (self.root / "tests/certs/valid/ca").symlink_to("../expired/ca")
        (self.root / "docs").mkdir()
        (self.root / "docs/readme.md").symlink_to("../README.md")  # a link to a file of the repository
        snapshot = collect_snapshot(self.root)
        self.assertEqual(snapshot["files"]["tests/certs/valid/ca"]["symlink_target"], "../expired/ca")
        for scope in (".", "pkg", "tests"):
            with self.subTest(scope=scope):
                result = self.discover(scope=scope)
                self.assertTrue(result["summary"]["complete"])
        tests = self.inspect(self.discover(), section="test", limit=50)["records"]
        linked = [record for record in tests if record["reference"]["path"] == "tests/certs/valid/ca"]
        self.assertEqual([record["reference"]["sha256"] for record in linked],
                         [snapshot["files"]["tests/certs/valid/ca"]["sha256"]])
        self.assertEqual(self.inspect(self.discover(scope="pkg"), section="test")["records"], [])
        # The link to a file is referenced the same way, and a reference to lines of a linked directory is refused.
        documents = self.inspect(self.discover(), section="documentation", limit=50)["records"]
        self.assertIn(snapshot["files"]["docs/readme.md"]["sha256"],
                      [record["reference"]["sha256"] for record in documents if record["reference"]["path"] == "docs/readme.md"])
        with self.assertRaisesRegex(ValueError, "no file"):
            store._reference(snapshot, "tests/certs/valid/ca", line=1)
        # A link on the way to a file is still not followed, and a link the snapshot does not hold is no file.
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            store._reference(snapshot, "tests/certs/valid/ca/ca.crt")
        (self.root / "outside").symlink_to(self.root.parent)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            store._reference(collect_snapshot(self.root), "outside")

    def test_structured_references_validate_lines_symbols_nodes_and_scope(self):
        good = {"kind": "symbol", "path": "pkg/helper.py", "symbol": "compute",
                "line": 1, "end_line": 2, "capabilities": ["core"]}
        result = self.discover(manifest=self.manifest, references=[good])
        self.assertTrue(self.inspect(result, capability="core")["records"])
        bad = [dict(good, path="../outside.py"), dict(good, line=999),
               dict(good, symbol="missing"), dict(good, capabilities=["missing"]),
               {"kind": "test", "path": "tests/test_core.py",
                "test_node": "tests/test_core.py::TestCore::missing"},
               {"kind": "symbol", "path": "pkg/helper.py"},
               {"kind": "documentation", "path": "/etc/passwd"}]
        for ref in bad:
            with self.subTest(reference=ref), self.assertRaises(ValueError):
                self.discover(manifest=self.manifest, references=[ref])
        with self.assertRaisesRegex(ValueError, "scope"):
            self.discover(scope="pkg", references=[{"path": "README.md"}])
        with self.assertRaisesRegex(ValueError, "scope"):
            self.discover(scope="pkg", manifest=self.manifest)
        manifest = copy.deepcopy(self.manifest)
        manifest["capabilities"][0]["paths"] = ["."]
        with self.assertRaisesRegex(ValueError, "scope"):
            self.discover(scope="tests", manifest=manifest)

    def test_scope_view_and_store_paths_never_escape_or_write_target_source(self):
        result = self.discover(scope="pkg")
        page = self.inspect(result, limit=200)
        self.assertTrue(all(item["reference"]["path"].startswith("pkg/")
                            for item in page["records"]))
        for scope in ["..", "/tmp", "missing"]:
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                self.discover(scope=scope)
        with self.assertRaisesRegex(ValueError, "under .nanolize"):
            self.discover(store_dir=self.root / "pkg/cache")
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        (self.root / "linked").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            self.discover(scope="linked")
        (self.root / ".nanolize/link").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            self.discover(store_dir=self.root / ".nanolize/link")

    def test_malformed_pagination_queries_and_missing_selectors_are_explicit(self):
        result = self.discover()
        invalid = [{"offset": -1}, {"offset": True}, {"limit": 0}, {"limit": 201},
                   {"limit": True}, {"query": 5}, {"query": "x" * 501},
                   {"capability": "absent"}, {"entrypoint": "absent"},
                   {"check_id": "absent"}, {"section": "dynamic_execution"}]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.inspect(result, **options)
        with self.assertRaises(ValueError):
            store.inspect_evidence(self.root, "../not-an-evidence-id")

    def test_repository_race_does_not_create_mixed_version_evidence(self):
        original = store.discover_capabilities

        def changing(*args, **kwargs):
            result = original(*args, **kwargs)
            (self.root / "new-data.txt").write_text("changed during discovery")
            return result

        with patch.object(store, "discover_capabilities", side_effect=changing):
            with self.assertRaisesRegex(ValueError, "changed during"):
                self.discover()


if __name__ == "__main__":
    unittest.main()
