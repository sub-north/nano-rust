# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a test environment proposal says of the project itself: which language its source is written in,
and which projects of other ecosystems its manifests declare. Nothing of the repository is run."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from nanolize import test_environment


class ProposalLanguageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "project"
        self.root.mkdir()

    def write(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def commit(self):
        for arguments in (["init", "-q"], ["add", "--all"],
                          ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Files"]):
            subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)

    def proposal(self, files, committed=True):
        self.write(files)
        if committed:
            self.commit()
        return test_environment.propose_test_environment(self.root)

    def noted(self, proposal):
        return any("no Python project" in note and "Tell the user" in note for note in proposal["notes"])

    def test_a_node_project_is_said_to_be_one_with_how_it_is_installed_and_tested(self):
        proposal = self.proposal({
            "package.json": json.dumps({"name": "tool", "engines": {"node": ">=22"}, "scripts": {"test": "vitest run"}}),
            "package-lock.json": "{}", ".nvmrc": "22.4.0\n",
            "src/index.ts": "export const a = 1;\n", "src/util.ts": "export const b = 2;\n"})
        self.assertEqual(proposal["languages"], {"python_project": False, "python_source_files": 0,
                                                 "other_source_files": 2, "by_suffix": {".ts": 2}})
        self.assertEqual(proposal["other_ecosystems"], [{
            "name": "node", "manifest": "package.json", "package_manager": "npm", "package_manager_declared": None,
            "lock_files": ["package-lock.json"], "install": "npm ci",
            "node_version": {"engines": ">=22", ".nvmrc": "22.4.0"}, "test_script": "vitest run", "workspaces": False}])
        self.assertTrue(self.noted(proposal))
        # No Python source: no test of it is a pytest file, a designed one included (before: ["pytest"]).
        self.assertEqual(proposal["suggested_requirements"], [])
        # The new facts stand beside ``project``, which says what it always said.
        self.assertEqual(proposal["project"], {"name": None, "requires_python": None, "import_names": []})

    def test_the_language_is_decided_by_the_source_and_not_by_a_metadata_file(self):
        node = {"package.json": json.dumps({"name": "tool"}), "src/index.ts": "export const a = 1;\n",
                "src/util.ts": "export const b = 2;\n", "scripts/release.py": "print('release')\n"}
        for label, more in (("a linter's pyproject.toml", {"pyproject.toml": "[tool.ruff]\nline-length = 100\n"}),
                            ("a requirement file for the documents", {"requirements.txt": "mkdocs\n"})):
            with self.subTest(label):
                proposal = self.proposal({**node, **more}, committed=False)
                self.assertFalse(proposal["languages"]["python_project"])
                self.assertEqual((proposal["languages"]["python_source_files"],
                                  proposal["languages"]["other_source_files"]), (1, 2))
                self.assertTrue(self.noted(proposal))
                for name in more:
                    (self.root / name).unlink()

    def test_python_files_without_any_metadata_are_a_python_project(self):
        proposal = self.proposal({"pkg/core.py": "def f():\n    return 1\n",
                                  "tests/test_core.py": "def test_f():\n    assert True\n"})
        self.assertEqual((proposal["languages"]["python_project"], proposal["languages"]["python_source_files"]),
                         (True, 2))
        self.assertEqual(proposal["other_ecosystems"], [])
        self.assertFalse(self.noted(proposal))

    def test_a_python_package_with_a_front_end_beside_it_stays_a_python_project(self):
        # More files of another language than Python ones, and a declared Python package: Python by its declaration.
        proposal = self.proposal({
            "pyproject.toml": '[project]\nname = "tool"\ndependencies = ["attrs"]\n', "tool/core.py": "VALUE = 1\n",
            "web/package.json": json.dumps({"name": "web"}),
            "web/a.ts": "export const a = 1;\n", "web/b.ts": "export const b = 2;\n", "web/c.ts": "export const c = 3;\n"})
        self.assertTrue(proposal["languages"]["python_project"])
        self.assertFalse(self.noted(proposal))
        # A manifest below the root is found too, and says where it lies.
        self.assertEqual([(entry["name"], entry["manifest"]) for entry in proposal["other_ecosystems"]],
                         [("node", "web/package.json")])

    def test_a_manifest_that_cannot_be_read_as_it_is_says_so(self):
        proposal = self.proposal({"package.json": "{not json", "yarn.lock": "", "pnpm-lock.yaml": "",
                                  "src/index.ts": "export const a = 1;\n"})
        entry = proposal["other_ecosystems"][0]
        self.assertEqual((entry["package_manager"], entry["install"]), (None, None))
        self.assertTrue(any("does not parse as JSON" in problem for problem in entry["problems"]))
        self.assertTrue(any("several package managers" in problem for problem in entry["problems"]))


if __name__ == "__main__":
    unittest.main()
