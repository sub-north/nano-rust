# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The keep rule's entry for a Node project: the files its package manager, compiler and test runner
read as they are are kept as the original's by ``carry=auto``, and listed where it was not asked for."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nanolize import keep_rule


class NodeProjectFilesTests(unittest.TestCase):
    def survey(self, files):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return keep_rule.survey(root, {name: len(text) for name, text in files.items()})

    def test_a_node_projects_own_files_are_kept_and_its_source_is_not(self):
        files = {"package.json": "{}", "package-lock.json": "{" + " " * 2000 + "}", "tsconfig.json": "{}",
                 "tsconfig.build.json": "{}", "vitest.config.ts": "export default {}\n", ".nvmrc": "20\n", ".npmrc": "a=b\n",
                 "packages/a/package.json": "{}", "src/index.ts": "export const a = 1\n", "src/data.json": "{}",
                 "src/index.test.ts": "import { it } from 'vitest'\n", "README.md": "# x\n"}
        found = self.survey(files)
        kept = sorted(found["kept"])
        self.assertEqual(kept, [".npmrc", ".nvmrc", "package-lock.json", "package.json", "packages/a/package.json",
                                "tsconfig.build.json", "tsconfig.json", "vitest.config.ts"])
        self.assertEqual({entry["by"] for entry in found["kept"].values()}, {"project_file"})
        self.assertIn("lock file", found["kept"]["package-lock.json"]["evidence"])
        # One group, by the rule: what carry=auto would keep, with the paths to type.
        group, = found["candidates"]
        self.assertEqual((group["kind"], group["by_rule"], group["files"], sorted(group["members"])),
                         ("project_files", True, 8, kept))
        self.assertEqual(group["tokens"], sum(len(files[name]) for name in kept))

    def test_a_project_without_node_source_is_judged_as_before_whatever_node_files_lie_in_it(self):
        python = {"pyproject.toml": "[project]\nname = 'x'\n", "pkg/core.py": "VALUE = 1\n",
                  "setup.cfg": "[metadata]\n", "tox.ini": "[tox]\n", "poetry.lock": "x\n", ".python-version": "3.11\n"}
        self.assertEqual((self.survey(python)["kept"], self.survey(python)["candidates"]), ({}, []))
        # A package.json beside the documents, a lock file, a version file of another tool: no Node project
        # (before, an all-Python repository got a group kept "as a Node project's own files").
        beside = self.survey({**python, "docs/package.json": "{}", "docs/package-lock.json": "{}", ".nvmrc": "20\n",
                              "tsconfig.json": "{}", "docs/types.d.ts": "export {}\n"})
        self.assertEqual((beside["kept"], beside["candidates"]), ({}, []))
        # A browser script makes no Node project either: without a package.json the tree declares none, and the
        # verifier answers the same (before, the suffix of the script alone had these files kept).
        script = {**python, "pkg/static/app.js": "function f() {}\n"}
        for more in ({".nvmrc": "20\n"}, {"tsconfig.json": "{}", "vite.config.js": "export default {}\n"},
                     {".nvmrc": "20\n", ".node-version": "20\n", "package-lock.json": "{}", ".npmrc": "a=b\n"}):
            with self.subTest(more=sorted(more)):
                found = self.survey({**script, **more})
                self.assertEqual((found["kept"], found["candidates"]), ({}, []))
                self.assertEqual(found, self.survey(script))            # what the tree without them gets
        # With Node source of its own and a manifest, the same files are kept.
        mixed = self.survey({**python, "docs/package.json": "{}", "web/app.ts": "export const a = 1\n"})
        self.assertEqual(sorted(mixed["kept"]), ["docs/package.json"])

    def test_a_declared_projects_manifest_is_found_in_the_tree_where_no_measurement_counts_it(self):
        # In a tree that declares Node the manifest and the lock file are the verifier's and are not measured:
        # the version file, which is measured, is still kept as the original's.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in {"package.json": "{}", "package-lock.json": "{}", ".nvmrc": "20\n", "src/index.ts": "export {}\n",
                               "packages/a/package.json": "{}", "packages/a/.node-version": "20\n",
                               "packages/a/src/index.ts": "export {}\n"}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            measured = {".nvmrc": 3, "src/index.ts": 5, "packages/a/.node-version": 3, "packages/a/src/index.ts": 5}
            self.assertEqual(sorted(keep_rule.survey(root, measured)["kept"]), [".nvmrc", "packages/a/.node-version"])
            # A manifest only below the top is found from the files beside and below it.
            (root / "package.json").unlink()
            self.assertTrue(keep_rule.declares(root, measured, "node"))
            (root / "packages/a/package.json").unlink()
            self.assertFalse(keep_rule.declares(root, measured, "node"))
            self.assertEqual(keep_rule.survey(root, measured)["kept"], {})
            # Source of the ecosystem is asked first: a manifest alone declares nothing.
            (root / "package.json").write_text("{}")
            self.assertFalse(keep_rule.declares(root, {".nvmrc": 3, "pkg/core.py": 5}, "node"))


if __name__ == "__main__":
    unittest.main()
