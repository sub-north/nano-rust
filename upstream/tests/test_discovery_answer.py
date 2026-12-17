# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How much the MCP tool discover_capabilities answers, and where the whole discovery goes.

A host reads a tool's answer whole and its connection has to carry it. The discovery of a repository
of 4,000 source files was 10 MB (nine tenths of it the rows of its imports) and closed the
connection. The tool writes the whole to a file where it is given one, and cuts the lists that
grow with the repository where it is not."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp.server.mcpserver.exceptions import ToolError

from nanolize import capabilities, mcp_server, operations


def discovery(files, imports, risks, python=0):
    """A discovery as the core gives it, of a repository of ``files`` source files with ``imports`` rows of
    TypeScript imports and ``risks`` files that may import more, after ``python`` rows and risks of Python files."""
    return {"schema_version": 1, "operation": "capability_discovery", "root": "/repository", "git_head": None,
            "complete": True, "warnings": ["Python analysis unavailable for tools/old.py: SyntaxError"],
            "source_files": files, "source_lines": 10 * files,
            "inventory": {"src/file%05d.ts" % number: {"lines": 10, "sha256": "0" * 64} for number in range(files)},
            "tool_files": [], "test_files": ["src/file%05d.test.ts" % number for number in range(files)],
            "groups": [{"path": "src", "lines": 10 * files}], "evidence": [], "requires_agent_mapping": True,
            "static_evidence": {"symbols": [], "registrations": [], "imports": [
                *({"path": "pkg/module%05d.py" % number, "module": "pkg.core", "level": 0, "line": 1, "resolved_module": "pkg.core",
                   "local_targets": [], "local": True} for number in range(python)),
                *({"path": "src/file%05d.ts" % (number % max(files, 1)), "line": 1, "module": "./other", "how": "static",
                   "local_targets": []} for number in range(imports))]},
            "entrypoints": {"selected": [], "candidates": []}, "smoke_hints": [],
            "import_risks": [*({"path": "pkg/module%05d.py" % number, "kind": "unresolved_local_import", "module": "pkg.gone",
                                "level": 0} for number in range(python)),
                             *({"path": "src/file%05d.ts" % number, "kind": "may_import_more"} for number in range(risks))],
            "next_step": "Map the source.", "limitations": ["Discovery is static."]}


class DiscoveryAnswerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-discovery-"))).resolve()
        self.project, self.notes = self.root / "project", self.root / "notes"
        self.project.mkdir()
        self.notes.mkdir()

    def answer(self, found, **arguments):
        with patch.object(mcp_server, "_discover_capabilities", return_value=found):
            return mcp_server.discover_capabilities(str(self.project), **arguments)

    def test_a_discovery_of_ordinary_size_is_answered_as_it_is(self):
        # A real small project of both languages: the tool's answer is the core's, with no word added.
        for name, text in {"core.py": "import helper\n", "helper.py": "VALUE = 1\n", "package.json": "{}\n",
                           "src/a.ts": "import { b } from './b'\n", "src/b.ts": "export const b = 1\n"}.items():
            (self.project / name).parent.mkdir(parents=True, exist_ok=True)
            (self.project / name).write_text(text)
        answered = mcp_server.discover_capabilities(str(self.project))
        self.assertEqual(json.dumps(answered), json.dumps(capabilities.discover_capabilities(str(self.project))))
        self.assertNotIn("cut", answered)
        # The number no fixture reaches: with exactly that many rows of TypeScript files the answer is the same object.
        self.assertEqual(mcp_server.DISCOVERY_LISTED, 1000)
        found = discovery(1000, 1000, 1000)
        self.assertIs(self.answer(found), found)

    def test_what_main_listed_is_whole_whatever_its_size(self):
        # After the first cut every list that grows was cut at 1000. A Python project of 5,000 files with 30,000
        # import rows and as many risks gets the answer main gave it: the same object, without a word.
        found = discovery(5000, 0, 0, python=30000)
        self.assertIs(self.answer(found), found)
        # Beside rows of TypeScript files that are cut, the Python rows, the inventory and the test files stay whole.
        mixed = self.answer(discovery(5000, 2000, 1500, python=3000))
        self.assertEqual(mixed["cut"]["of"], {"static_evidence.imports": 2000, "import_risks": 1500})
        self.assertEqual((len(mixed["inventory"]), len(mixed["test_files"]), len(mixed["static_evidence"]["imports"]),
                          len(mixed["import_risks"])), (5000, 5000, 3000 + 1000, 3000 + 1000))
        self.assertEqual([row["path"] for row in mixed["static_evidence"]["imports"][2999:3001]],
                         ["pkg/module02999.py", "src/file00000.ts"])

    def test_a_list_that_grows_with_the_repository_is_cut_and_the_answer_says_so(self):
        # Before: 28,964 import rows of a TypeScript repository made a 10 MB answer, and the connection closed.
        found = discovery(4029, 28668, 544, python=296)
        answered = self.answer(found)
        self.assertEqual(answered["cut"]["listed"], 1000)
        self.assertEqual(answered["cut"]["of"], {"static_evidence.imports": 28668})
        self.assertIn("output", answered["cut"]["note"])
        # The first rows of TypeScript files, in their order, after every Python row; what is no such row is as
        # it was (the inventory, the test files, the risks, which are not that many), and the discovery is not changed.
        self.assertEqual(answered["static_evidence"]["imports"], found["static_evidence"]["imports"][:296 + 1000])
        self.assertEqual({key: answered[key] for key in ("inventory", "test_files", "import_risks", "warnings", "groups")},
                         {key: found[key] for key in ("inventory", "test_files", "import_risks", "warnings", "groups")})
        self.assertEqual(len(found["static_evidence"]["imports"]), 28964)
        self.assertLess(len(json.dumps(answered)), len(json.dumps(found)) // 3)
        # One entry more than the number is cut; the risks of such files are cut like the rows.
        self.assertEqual(self.answer(discovery(3, 3, 1001))["cut"]["of"], {"import_risks": 1001})

    def test_with_an_output_the_whole_discovery_is_in_the_file_and_the_answer_is_short(self):
        found = discovery(4029, 28964, 544)
        answered = self.answer(found, output=str(self.notes / "discovery.json"))
        self.assertEqual(json.loads((self.notes / "discovery.json").read_text()), found)
        self.assertEqual(answered["output_path"], str(self.notes / "discovery.json"))
        self.assertEqual(answered["summary"], {
            "inventory": 4029, "tool_files": 0, "test_files": 4029, "groups": 1, "evidence": 0, "static_evidence.symbols": 0,
            "static_evidence.imports": 28964, "static_evidence.registrations": 0, "entrypoints.candidates": 0,
            "import_risks": 544})
        self.assertEqual(sorted(answered["left_out"]), ["import_risks", "inventory", "static_evidence.imports", "test_files"])
        self.assertEqual(answered["summary"]["static_evidence.imports"], len(found["static_evidence"]["imports"]))
        self.assertNotIn("cut", answered)
        # What a host acts on first stays: how the reading went, and the numbers.
        self.assertEqual((answered["warnings"], answered["source_files"], answered["complete"]), (found["warnings"], 4029, True))
        self.assertLess(len(json.dumps(answered)), 4096)

    def test_an_output_that_will_not_do_is_refused_before_anything_is_read(self):
        (self.notes / "taken.json").write_text("{}")
        (self.project / ".nanolize").mkdir()
        with patch.object(mcp_server, "_discover_capabilities", side_effect=AssertionError("read")):
            for output, words in ((self.notes / "taken.json", "Discovery output already exists"),
                                  (self.notes / "discovery.txt", "Discovery output must be a new .json file"),
                                  (self.project / "discovery.json", "Write the discovery outside the target repository")):
                with self.subTest(output=output.name), self.assertRaisesRegex(ToolError, words):
                    mcp_server.discover_capabilities(str(self.project), output=str(output))
        self.assertIn("output_path", self.answer(discovery(1, 1, 1), output=str(self.project / ".nanolize/discovery.json")))

    def test_the_tool_says_that_it_may_write_a_file(self):
        policy = operations.OPERATIONS["discover_capabilities"]
        self.assertEqual((policy["effects"], policy["annotations"]["readOnlyHint"], policy["annotations"]["destructiveHint"]),
                         (["read_target", "write_evidence"], False, False))
        for word in ("output", "cut", "left_out", "1000", "TypeScript"):
            self.assertIn(word, mcp_server.discover_capabilities.__doc__)


if __name__ == "__main__":
    unittest.main()
