# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a manifest to the structure index through the actual MCP stdio protocol."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import understanding_fixture as shapes
from test_understanding_cli import ROOT, prepare_project

try:
    from mcp import Client, StdioServerParameters
except ImportError:
    Client = None


@unittest.skipIf(Client is None, "Install nanolize's MCP dependency to run protocol tests")
class UnderstandingMcpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-understanding-mcp-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state, self.manifest = prepare_project(self.base)
        self.notes = self.manifest.parent
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            p for p in [str(ROOT / "src"), environment.get("PYTHONPATH", "")] if p)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self.parameters = StdioServerParameters(command=sys.executable,
            args=["-m", "nanolize.mcp_server"], env=environment, cwd=self.root)

    def arguments(self, output="bound.json", **changed):
        return {"path": str(self.root), "manifest_path": str(self.manifest), "output_path": str(self.notes / output),
                "state_root": str(self.state), **changed}

    async def test_the_tool_binds_a_manifest_file_and_the_bound_file_plans(self):
        async with Client(self.parameters, read_timeout_seconds=60) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            self.assertIn("bind_understanding", tools)
            self.assertNotIn("import_understanding", tools)
            tool = tools["bind_understanding"]
            # It runs nothing: no code of the project, no model, no network; and it is given files, not objects.
            self.assertFalse(tool.annotations.open_world_hint)
            self.assertFalse(tool.annotations.destructive_hint)
            self.assertEqual(sorted(tool.input_schema["properties"]), ["manifest_path", "output_path", "path", "state_root"])
            self.assertEqual(sorted(tool.input_schema["required"]), ["manifest_path", "output_path", "path", "state_root"])
            for word in ("Graphify", "graph.json", "codegraph", "draft"):
                self.assertNotIn(word, tool.description)
            for word in ("after the contract conversion", "before the plan that is reviewed", "unbound", "not a failure"):
                self.assertIn(word, tool.description)
            bound = await client.call_tool("bind_understanding", self.arguments())
            self.assertFalse(bound.is_error, bound.content)
            answer = bound.structured_content
            self.assertEqual((answer["status"], answer["manifest_path"]), ("bound", str(self.notes / "bound.json")))
            self.assertTrue(Path(answer["report_path"]).is_file())
            self.assertNotIn("manifest", answer)
            self.assertLess(len(json.dumps(answer)), 4000, "the answer is short whatever the project's size")
            manifest = json.loads((self.notes / "bound.json").read_text())
            self.assertEqual({(item["source"], item["target"]): (item["counts"], item["from_init"], item["modules"])
                              for item in manifest["understanding"]["relations"]}, shapes.RELATIONS)
            planned = await client.call_tool("plan_capabilities", {
                "path": str(self.root), "manifest_path": answer["manifest_path"], "excluded": ["tools"]})
            self.assertFalse(planned.is_error, planned.content)
            plan = planned.structured_content
            plain = await client.call_tool("plan_capabilities", {
                "path": str(self.root), "manifest_path": str(self.manifest), "excluded": ["tools"]})
            self.assertFalse(plain.is_error, plain.content)
            self.assertEqual(plan["selection"], plain.structured_content["selection"])
            self.assertEqual(plan["manifest_sha256"], answer["manifest_sha256"])
            # A second bind never writes over the first, and a parameter of the old tool is refused by name.
            again = await client.call_tool("bind_understanding", self.arguments())
            self.assertTrue(again.is_error)
            self.assertIn("exists already", str(again.content))
            old = await client.call_tool("bind_understanding", self.arguments("other.json", graph_path="graph.json"))
            self.assertTrue(old.is_error)
            self.assertIn("unknown parameter graph_path", str(old.content))
            gone = await client.call_tool("import_understanding", {"path": str(self.root), "graph": {}})
            self.assertTrue(gone.is_error)

    async def test_an_unbound_answer_is_a_result_and_a_bad_manifest_an_error(self):
        async with Client(self.parameters, read_timeout_seconds=60) as client:
            (self.root / "shapes" / "extra.py").write_text("VALUE = 1\n")
            unbound = await client.call_tool("bind_understanding", self.arguments())
            self.assertFalse(unbound.is_error, unbound.content)
            answer = unbound.structured_content
            self.assertEqual((answer["status"], answer["reason"], answer["manifest_path"]),
                             ("unbound", "source_untracked", str(self.manifest)))
            self.assertIn("A job does not start with such a file", answer["next_step"])
            self.assertFalse((self.notes / "bound.json").exists())
            (self.root / "shapes" / "extra.py").unlink()
            missing = await client.call_tool("bind_understanding", self.arguments(state_root=str(self.base / "elsewhere")))
            self.assertFalse(missing.is_error, missing.content)
            self.assertEqual(missing.structured_content["reason"], "index_missing")
            self.manifest.write_text(json.dumps({**shapes.manifest(), "capabilities": [{"id": "x", "label": "X"}]}))
            refused = await client.call_tool("bind_understanding", self.arguments())
            self.assertTrue(refused.is_error)
            self.assertIn("required", str(refused.content))
            self.assertFalse((self.notes / "bound.json").exists())


if __name__ == "__main__":
    unittest.main()
