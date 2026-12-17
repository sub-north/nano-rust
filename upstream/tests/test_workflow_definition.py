# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""assets/workflow.json: the stages that `nanolize workflow` prints and that the workflow tables of the
READMEs and of the skill are generated from (scripts/sync_workflow_docs.py)."""
import json
from pathlib import Path
import unittest

from nanolize import operations

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = json.loads((ROOT / "src" / "nanolize" / "assets" / "workflow.json").read_text(encoding="utf-8"))


class WorkflowDefinitionTests(unittest.TestCase):
    def test_every_stage_says_in_both_languages_what_completes_it(self):
        self.assertEqual(WORKFLOW["schema_version"], 1)
        for stage in WORKFLOW["stages"]:
            with self.subTest(stage["id"]):
                self.assertEqual(set(stage), {"id", "en", "zh", "tools", "condition", "condition_zh"})
                self.assertTrue(all(isinstance(stage[key], str) and stage[key].strip() for key in ("en", "zh", "condition", "condition_zh")))
                self.assertEqual(len(set(stage["tools"])), len(stage["tools"]))
                self.assertNotIn("|", stage["condition"] + stage["condition_zh"])  # a cell of a generated table

    def test_stage_01_is_described_by_the_structure_index_and_the_bind(self):
        # The stage told the host to review another tool's source ownership and named the import of its graph.
        discover = WORKFLOW["stages"][0]
        self.assertEqual(discover["id"], "discover")
        tools = discover["tools"]
        self.assertNotIn("import_understanding", tools)
        # In the order of the stage: the index is built, the manifest converted, the reviewed manifest bound.
        self.assertLess(tools.index("build_code_index"), tools.index("propose_contract"))
        self.assertLess(tools.index("propose_contract"), tools.index("bind_understanding"))
        self.assertIn("builds it on a copy of the commit", discover["condition"])
        self.assertIn("then bind the reviewed manifest to the index", discover["condition"])
        self.assertIn("a run without an index says so", discover["condition"])
        for said in ("结构索引", "副本", "绑定到索引", "没有索引的运行会明确说明"):
            self.assertIn(said, discover["condition_zh"])
        self.assertNotRegex(json.dumps(WORKFLOW, ensure_ascii=False).lower(), "graphify|codegraph")

    def test_every_tool_a_stage_names_is_a_tool_that_is_served(self):
        # No test read this file: a tool renamed or removed elsewhere left its old name in the tables the
        # READMEs print.
        named = {tool for stage in WORKFLOW["stages"] for tool in stage["tools"]}
        self.assertEqual(sorted(named - set(operations.OPERATIONS)), [])


if __name__ == "__main__":
    unittest.main()
