# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent knowledge interfaces preserve scope and never execute project content."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import (
    build_agent_knowledge,
    export_agent_knowledge,
    query_agent_knowledge,
)

try:
    from mcp import Client, StdioServerParameters
except ImportError:
    Client = None


ROOT = Path(__file__).resolve().parents[1]


class KnowledgeFixture:
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-knowledge-interface-")
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.project = self.workspace / "project"
        self.project.mkdir()
        self.marker = self.workspace / "executed"
        (self.project / "core.py").write_text(
            f"from pathlib import Path\nPath({str(self.marker)!r}).touch()\n"
            "def value():\n    return 7\n")
        (self.project / "optional.py").write_text("def extra():\n    return 8\n")
        self.manifest = {
            "schema_version": 1, "name": "Knowledge fixture", "goal": "Preserve selected behavior",
            "capabilities": [
                {"id": "core", "label": "Core", "required": True, "paths": ["core.py"],
                 "description": "Retrieve stable values", "features": [{"label": "Value retrieval", "description": "Return seven"}]},
                {"id": "optional", "label": "Optional", "paths": ["optional.py"], "depends_on": ["core"]},
            ],
            "checks": [{"name": "core-check", "argv": [sys.executable, "core.py"], "capabilities": ["core"]}],
        }
        self.enrichment = {"schema_version": 1, "contracts": [{
            "id": "api.result", "capabilities": ["core"], "kind": "interface",
            "statement": "Produce one integer result.", "status": "reviewed",
            "evidence_ids": [], "details": {"outputs": ["An integer result."]},
        }]}

    def plan(self):
        enriched = build_agent_knowledge(self.project, self.manifest)["manifest"]
        return plan_capabilities(self.project, enriched, retain_percent=50, excluded=["optional"])

    def cli(self, *args):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        process = subprocess.run([sys.executable, "-m", "nanolize", *map(str, args), "--json"],
                                 env=environment, capture_output=True, text=True, timeout=60)
        self.assertTrue(process.stdout, process.stderr)
        return process.returncode, json.loads(process.stdout)


class KnowledgeInterfaceTests(KnowledgeFixture, unittest.TestCase):
    def test_build_returns_a_canonical_manifest_and_never_imports_source(self):
        original = {path.name: path.read_bytes() for path in self.project.iterdir()}
        output = self.workspace / "manifest.json"
        result = build_agent_knowledge(self.project, self.manifest, enrichment=self.enrichment, output_path=output)
        self.assertEqual(result["operation"], "agent_knowledge_build")
        self.assertEqual(result["manifest"]["knowledge"], result["library"])
        self.assertEqual(json.loads(output.read_text()), result["manifest"])
        self.assertEqual(result["summary"]["capability_count"], 2)
        self.assertFalse(result["summary"]["behavior_verified"])
        self.assertIn("api.result", {contract["id"] for contract in result["library"]["contracts"]})
        self.assertEqual(plan_capabilities(self.project, result["manifest"])["manifest"], result["manifest"])
        self.assertEqual(original, {path.name: path.read_bytes() for path in self.project.iterdir()})
        self.assertFalse(self.marker.exists())

    def test_build_rejects_invalid_source_mapping_before_writing(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["capabilities"][0]["paths"] = ["missing.py"]
        output = self.workspace / "not-created.json"
        with self.assertRaises(ValueError):
            build_agent_knowledge(self.project, manifest, output_path=output)
        self.assertFalse(output.exists())

    def test_new_artifacts_do_not_overwrite_or_follow_links_or_enter_source_tree(self):
        occupied = self.workspace / "occupied.json"
        occupied.write_text("preserve this")
        actual = self.workspace / "actual"
        actual.mkdir()
        linked = self.workspace / "linked"
        linked.symlink_to(actual, target_is_directory=True)
        for output in (occupied, self.project / "output.json", linked / "manifest.json", self.workspace / "bad.txt"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                build_agent_knowledge(self.project, self.manifest, output_path=output)
        self.assertEqual(occupied.read_text(), "preserve this")
        self.assertEqual(list(actual.iterdir()), [])
        plan = self.plan()
        for output in (actual, self.project / "package", linked / "package"):
            with self.subTest(package=output), self.assertRaises(ValueError):
                export_agent_knowledge(plan, output)

    def test_frozen_scope_exports_without_the_original_checkout_and_queries_match(self):
        plan = self.plan()
        self.assertEqual(plan["selection"]["kept"], ["core"])
        shutil.rmtree(self.project)
        result = export_agent_knowledge(plan, self.workspace / "package")
        self.assertEqual(result["operation"], "agent_knowledge_export")
        self.assertTrue(Path(result["index_path"]).is_file())
        expected = query_agent_knowledge(result["package"], capability_id="core", limit=1)
        self.assertEqual(query_agent_knowledge(result["output_dir"], capability_id="core", limit=1), expected)
        self.assertIn("global_contracts", expected)
        self.assertIn("blocking_issues", expected)
        self.assertFalse(self.marker.exists())

    def test_tampered_scope_inventory_or_manifest_cannot_create_a_package(self):
        plan = self.plan()
        mutations = [
            lambda value: value["selection"]["kept"].append("optional"),
            lambda value: value["manifest"].update(goal="Changed contract"),
            lambda value: value["inventory"]["core.py"].update(lines=99999),
            lambda value: value["checks"]["retained"].clear(),
        ]
        for index, mutate in enumerate(mutations):
            changed = copy.deepcopy(plan)
            mutate(changed)
            destination = self.workspace / f"tampered-{index}"
            with self.subTest(index=index), self.assertRaises(ValueError):
                export_agent_knowledge(changed, destination)
            self.assertFalse(destination.exists())

    def test_query_rejects_bad_digest_linked_directory_and_invalid_limits(self):
        result = export_agent_knowledge(self.plan(), self.workspace / "package")
        tampered = copy.deepcopy(result["package"])
        tampered["package_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            query_agent_knowledge(tampered)
        link = self.workspace / "package-link"
        link.symlink_to(result["output_dir"], target_is_directory=True)
        with self.assertRaises(ValueError):
            query_agent_knowledge(link)
        for limit in (0, True, -1, 1000000):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                query_agent_knowledge(result["package"], limit=limit)

    def test_cli_build_plan_export_and_query_round_trip(self):
        source = self.workspace / "source.json"
        source.write_text(json.dumps(self.manifest))
        enriched = self.workspace / "enriched.json"
        enrichment = self.workspace / "enrichment.json"
        enrichment.write_text(json.dumps(self.enrichment))
        code, built = self.cli("knowledge-build", self.project, "--capabilities", source,
                               "--enrichment", enrichment, "--output", enriched)
        self.assertEqual(code, 0, built)
        plan_file = self.workspace / "plan.json"
        code, plan = self.cli("plan", self.project, "--capabilities", enriched, "--exclude", "optional", "--output", plan_file)
        self.assertEqual(code, 0, plan)
        code, exported = self.cli("knowledge-export", "--plan", plan_file, "--output", self.workspace / "cli-package")
        self.assertEqual(code, 0, exported)
        code, queried = self.cli("knowledge-query", exported["output_dir"], "--capability", "core", "--limit", 1)
        self.assertEqual(code, 0, queried)
        self.assertEqual(queried, query_agent_knowledge(exported["package"], capability_id="core", limit=1))
        self.assertFalse(self.marker.exists())

    def test_cli_rejects_duplicate_json_keys_and_linked_inputs(self):
        source = self.workspace / "bad.json"
        source.write_text('{"capabilities": [], "capabilities": []}')
        code, error = self.cli("knowledge-build", self.project, "--capabilities", source)
        self.assertEqual(code, 2, error)
        self.assertIn("Duplicate JSON", error["message"])
        link = self.workspace / "link.json"
        link.symlink_to(source)
        code, error = self.cli("knowledge-export", "--plan", link, "--output", self.workspace / "absent")
        self.assertEqual(code, 2, error)
        self.assertIn("non-symlink", error["message"])
        self.assertFalse((self.workspace / "absent").exists())


@unittest.skipIf(Client is None, "Install the MCP dependency to exercise the stdio protocol")
class KnowledgeMcpTests(KnowledgeFixture, unittest.IsolatedAsyncioTestCase):
    async def test_real_protocol_shares_build_export_query_and_effect_annotations(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(command=sys.executable,
            args=["-m", "nanolize.mcp_server"], env=environment, cwd=self.workspace)
        async with Client(parameters, read_timeout_seconds=30) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            for name in ("build_agent_knowledge", "export_agent_knowledge", "query_agent_knowledge"):
                self.assertIn(name, tools)
                self.assertFalse(tools[name].annotations.open_world_hint)
                self.assertFalse(tools[name].annotations.destructive_hint)
            self.assertTrue(tools["query_agent_knowledge"].annotations.read_only_hint)
            built = await client.call_tool("build_agent_knowledge", {"path": str(self.project), "manifest": self.manifest})
            self.assertFalse(built.is_error, built.content)
            plan = plan_capabilities(self.project, built.structured_content["manifest"], excluded=["optional"])
            exported = await client.call_tool("export_agent_knowledge", {"plan": plan, "output_path": str(self.workspace / "mcp-package")})
            self.assertFalse(exported.is_error, exported.content)
            queried = await client.call_tool("query_agent_knowledge", {"package": exported.structured_content["output_dir"], "capability_id": "core", "limit": 1})
            self.assertFalse(queried.is_error, queried.content)
            self.assertEqual(queried.structured_content, query_agent_knowledge(exported.structured_content["package"], capability_id="core", limit=1))
            refused = await client.call_tool("export_agent_knowledge", {"plan": plan, "output_path": str(self.workspace / "mcp-package")})
            self.assertTrue(refused.is_error)
        self.assertFalse(self.marker.exists())


if __name__ == "__main__":
    unittest.main()
