# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""propose_contract: the conversion to a graph-contract manifest as an MCP tool.

Before: only ``nanolize contract-propose`` converted a manifest, so an agent that works through
the MCP tools could not take that step. The tool does what the command does with the same
arguments; nothing of the project runs.
"""
import json
import subprocess
from unittest.mock import patch

import test_graph_contract as fixture
from nanolize import cli, cli_workflow, graph_contract, mcp_server


class ProposeContractToolTests(fixture.Project):
    def setUp(self):
        super().setUp()
        self.source = self.base / "manifest.json"
        self.source.write_text(json.dumps(fixture.MANIFEST))

    def command(self, target, *options):
        """``nanolize contract-propose``: its exit code and what it printed."""
        argv = ["contract-propose", str(self.root), "--manifest", str(self.source), "--output", str(target), "--json"]
        with patch("builtins.print") as printed:
            code = cli.main([*argv, *options])
        return code, json.loads(printed.call_args[0][0]) if code == 0 else None

    def test_the_tool_writes_what_the_command_writes(self):
        for options, keywords in (((), {}), (("--keep-checks",), {"keep_checks": True})):
            with self.subTest(options=options):
                by_command, by_tool = self.base / ("command%d.json" % len(options)), self.base / ("tool%d.json" % len(options))
                code, printed = self.command(by_command, *options)
                self.assertEqual(code, 0)
                report = mcp_server.propose_contract(str(self.root), str(self.source), str(by_tool), **keywords)
                self.assertEqual(by_tool.read_bytes(), by_command.read_bytes())
                self.assertEqual((report["status"], report["manifest_path"]), ("written", str(by_tool)))
                self.assertEqual({**report, "manifest_path": None}, {**printed, "manifest_path": None})
        # The two differ as the option says: the check of a private module is left out, or kept.
        self.assertEqual(json.loads((self.base / "tool0.json").read_text()), self.graph)
        self.assertEqual(sorted(self.report["checks_left_out"]), ["util tests"])
        kept = json.loads((self.base / "tool1.json").read_text())
        self.assertEqual(len(kept["checks"]), len(self.graph["checks"]) + 1)
        self.assertEqual(json.loads(self.source.read_text()), fixture.MANIFEST)  # the owner's manifest is only read

    def test_the_tool_carries_a_data_table_unless_it_is_told_not_to_as_the_command_does(self):
        # The fixture has no file that is only data, so with it alone a tool that ignored carry would pass.
        # With a table in the project the two answers differ: carried by default, left to the author with carry false.
        table = "NAMES = [\n" + "".join("    {'id': %d, 'name': 'category number %d'},\n" % (n, n) for n in range(300)) + "]\n"
        (self.root / "pkg" / "names.py").write_text(table)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "A table that is only data"],
                       cwd=self.root, check=True)
        manifest = json.loads(self.source.read_text())
        manifest["capabilities"][3]["paths"].append("pkg/names.py")
        self.source.write_text(json.dumps(manifest))
        carried, left = self.base / "carried.json", self.base / "left.json"
        report = mcp_server.propose_contract(str(self.root), str(self.source), str(carried))
        self.assertEqual((json.loads(carried.read_text())["carry"], [item["path"] for item in report["carried"]["files"]]),
                         (["pkg/names.py"], ["pkg/names.py"]))
        report = mcp_server.propose_contract(str(self.root), str(self.source), str(left), carry=False)
        self.assertNotIn("carry", json.loads(left.read_text()))
        self.assertEqual(report["carried"]["files"], [])
        # And the command with --no-carry writes what the tool with carry false wrote.
        by_command = self.base / "command-left.json"
        code, _ = self.command(by_command, "--no-carry")
        self.assertEqual((code, by_command.read_bytes()), (0, left.read_bytes()))

    def test_the_tool_never_writes_over_a_file(self):
        target = self.base / "graph.json"
        mcp_server.propose_contract(str(self.root), str(self.source), str(target))
        written = target.read_bytes()
        for existing in (target, self.source):
            before = existing.read_bytes()
            with self.subTest(existing=existing.name), self.assertRaisesRegex(mcp_server.ToolError, "FileExistsError"):
                mcp_server.propose_contract(str(self.root), str(self.source), str(existing), keep_checks=True)
            self.assertEqual(existing.read_bytes(), before)
        self.assertEqual(target.read_bytes(), written)

    def test_a_manifest_that_cannot_be_converted_is_refused_and_nothing_is_written(self):
        target = self.base / "graph.json"
        with self.assertRaisesRegex(mcp_server.ToolError, "FileNotFoundError"):
            mcp_server.propose_contract(str(self.root), str(self.base / "missing.json"), str(target))
        self.source.write_text(json.dumps({"schema_version": 1, "name": "No capabilities"}))
        with self.assertRaisesRegex(mcp_server.ToolError, "ValueError: A manifest with capabilities is needed"):
            mcp_server.propose_contract(str(self.root), str(self.source), str(target))
        self.source.write_text("{not json")
        with self.assertRaisesRegex(mcp_server.ToolError, "JSONDecodeError"):
            mcp_server.propose_contract(str(self.root), str(self.source), str(target))
        self.assertFalse(target.exists())

    def test_what_the_conversion_takes_reaches_it_through_the_tools_operation(self):
        # One more keyword of the conversion is one more keyword of the tool: the operation hands on what it is given.
        with patch.object(graph_contract, "convert", return_value=({"capabilities": []}, {"operation": "x"})) as convert:
            report = cli_workflow.propose_contract_manifest(self.root, self.source, self.base / "out.json",
                                                            keep_checks=True, another=1)
        # With them the conversion is handed the list that takes the undoing of what it wrote (convert_to).
        convert.assert_called_once_with(self.root, fixture.MANIFEST, keep_checks=True, another=1, _undo=[])
        self.assertEqual(report, {"operation": "x", "status": "written", "manifest_path": str(self.base / "out.json")})
        self.assertEqual(json.loads((self.base / "out.json").read_text()), {"capabilities": []})
