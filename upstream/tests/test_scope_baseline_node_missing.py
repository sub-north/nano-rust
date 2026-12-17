# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failing check's output names as missing on a Node project (scope_baseline.missing): the
messages of Node, Jest, vitest / Vite and TypeScript for a module that is not there, mapped to the
removed files and packages of a workspace."""
import tempfile
import types
import unittest
from pathlib import Path

from nanolize import scope_baseline

FILES = {
    "package.json": '{"name": "demo", "private": true, "workspaces": ["packages/*"]}\n',
    "packages/art/package.json": '{"name": "@demo/art"}\n',
    "packages/art/index.js": "module.exports = require('./Circle');\n",
    "packages/art/Circle.js": "module.exports = 1;\n",
    "packages/art/src/draw.js": "module.exports = 2;\n",
    "packages/core/package.json": '{"name": "@demo/core"}\n',
    "packages/core/src/a.js": "require('@demo/art');\nrequire('./gone');\n",
    "packages/core/src/gone.js": "module.exports = 3;\n",
    "pkg/__init__.py": "",
    "pkg/gone.py": "VALUE = 1\n",
    "pkg/kept.py": "from pkg.gone import VALUE\n",
}
OWNED = {"core": ["packages/core/src/a.js", "pkg/__init__.py", "pkg/kept.py"],
         "art": ["packages/art/index.js", "packages/art/Circle.js", "packages/art/src/draw.js"],
         "extra": ["packages/core/src/gone.js", "pkg/gone.py"]}


def plan(root):
    source = sorted(path for paths in OWNED.values() for path in paths)
    made = {"inventory": source,
            "capabilities": [{"id": name, "files": paths} for name, paths in OWNED.items()],
            "selection": {"kept": ["core"], "removed": ["art", "extra"]}, "manifest": {"carry": []},
            "size_measurement": {"inventory": {path: {"category": "source"} for path in source}}}
    return {**made, "root": str(root)} if root else made


class NodeMessagesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, text in FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8")
        self.plan = plan(self.root)
        self.found = scope_baseline.lists(self.plan)
        self.project = scope_baseline.Project(self.root, self.found["remove"], [name for name in FILES if name.endswith(".py")])

    def read(self, text, made=None, project=None):
        return scope_baseline.missing(text, project or self.project, self.found, made or self.plan)

    def test_nodes_require_names_a_workspace_package_or_a_relative_file_with_its_require_stack(self):
        root = self.root.as_posix()
        self.assertEqual(self.read(f"Error: Cannot find module '@demo/art'\nRequire stack:\n- {root}/packages/core/src/a.js\n"
                                   "  code: 'MODULE_NOT_FOUND',"),
                         {"module": "@demo/art", "file": "packages/art/index.js", "capabilities": ["art"]})
        # The importer is a path of another tree (the reduced copy): cut to the end that is a path of the plan.
        self.assertEqual(self.read("Error: Cannot find module './gone'\nRequire stack:\n"
                                   "- /elsewhere/copy/packages/core/src/a.js\n"),
                         {"module": "./gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})
        # An importer the plan does not count (a script beside its files) is cut where it lies in a directory of the plan.
        self.assertEqual(self.read("Error: Cannot find module './gone'\nRequire stack:\n"
                                   "- /elsewhere/copy/packages/core/src/b.js\n- /elsewhere/copy/packages/core/main.js\n"),
                         {"module": "./gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})

    def test_nodes_es_modules_name_an_absolute_file_or_a_package_imported_from_a_file(self):
        root = self.root.as_posix()
        self.assertEqual(self.read(f"Error [ERR_MODULE_NOT_FOUND]: Cannot find module '{root}/packages/core/src/gone.js' "
                                   f"imported from {root}/packages/core/src/c.mjs\n  code: 'ERR_MODULE_NOT_FOUND',\n"
                                   f"  url: 'file://{root}/packages/core/src/gone.js'"),
                         {"module": f"{root}/packages/core/src/gone.js", "file": "packages/core/src/gone.js",
                          "capabilities": ["extra"]})
        self.assertEqual(self.read("Error [ERR_MODULE_NOT_FOUND]: Cannot find package '@demo/art' imported from "
                                   "/x/packages/core/src/c.mjs"),
                         {"module": "@demo/art", "file": "packages/art/index.js", "capabilities": ["art"]})

    def test_jest_names_the_specifier_and_its_importer_relative_to_its_root(self):
        self.assertEqual(self.read("  ● Test suite failed to run\n    Cannot find module '@demo/art/Circle' from "
                                   "'packages/core/__tests__/z.test.js'\n    > 1 | require('@demo/art/Circle');"),
                         {"module": "@demo/art/Circle", "file": "packages/art/Circle.js", "capabilities": ["art"]})
        self.assertEqual(self.read("    Cannot find module '../src/gone' from 'packages/core/__tests__/y.test.js'\n"
                                   "    However, Jest was able to find:\n    \t'../src/gone.coffee'\n"),
                         {"module": "../src/gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})
        # A sub-path that resolves to no removed file: the capabilities of the package's removed files.
        self.assertEqual(self.read("    Cannot find module '@demo/art/missing' from 'packages/core/src/a.js'\n"
                                   "    Require stack:\n      packages/core/src/a.js\n"),
                         {"module": "@demo/art/missing", "capabilities": ["art"]})

    def test_vitest_and_vite_name_the_import_they_could_not_resolve(self):
        self.assertEqual(self.read('Error: Failed to resolve import "../src/gone" from "packages/core/test/x.test.ts". '
                                   "Does the file exist?"),
                         {"module": "../src/gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})
        self.assertEqual(self.read("Error: Cannot find module '/work/tree/packages/core/src/gone' imported from "
                                   "'/work/tree/packages/core/src/a.js'"),
                         {"module": "/work/tree/packages/core/src/gone", "file": "packages/core/src/gone.js",
                          "capabilities": ["extra"]})
        self.assertEqual(self.read("Error: Failed to load url /packages/art/src/draw (resolved id: /packages/art/src/draw) "
                                   "in /work/tree/packages/core/src/a.js. Does the file exist?"),
                         {"module": "/packages/art/src/draw", "file": "packages/art/src/draw.js", "capabilities": ["art"]})

    def test_typescript_names_the_importing_file_at_the_lines_start(self):
        self.assertEqual(self.read("packages/core/src/a.js(2,9): error TS2307: Cannot find module './gone' or its "
                                   "corresponding type declarations."),
                         {"module": "./gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})
        # tsc --pretty, run in the package's directory: the file is written from there, with colours.
        self.assertEqual(self.read("\x1b[96msrc/a.js\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m"
                                   "\x1b[90m TS2307: \x1b[0mCannot find module './gone' or its corresponding type "
                                   "declarations."),
                         {"module": "./gone", "file": "packages/core/src/gone.js", "capabilities": ["extra"]})
        self.assertEqual(self.read("packages/core/src/a.ts:1:15 - error TS2307: Cannot find module '@demo/art' or its "
                                   "corresponding type declarations."),
                         {"module": "@demo/art", "file": "packages/art/index.js", "capabilities": ["art"]})

    def test_what_names_nothing_removed_is_nothing(self):
        for text in ("Error: Cannot find module 'left-pad'\nRequire stack:\n- /x/packages/core/src/a.js",
                     "Cannot find module '@demo/core' from 'packages/core/src/a.js'",
                     "Cannot find module './stays' from 'packages/core/src/a.js'",
                     "Cannot find module 'node:fs' from 'packages/core/src/a.js'",
                     "Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'vitest' imported from /x/a.mjs"):
            self.assertIsNone(self.read(text), text)

    def test_python_first_then_node_then_paths(self):
        text = ("ModuleNotFoundError: No module named 'pkg.gone'\n"
                "Cannot find module '@demo/art' from 'packages/core/src/a.js'\n"
                "Cannot find module './gone' from 'packages/core/src/a.js'\n")
        self.assertEqual(self.read(text), {"module": "pkg.gone", "capabilities": ["art", "extra"], "more": 2})
        self.assertEqual(self.read("Cannot find module '@demo/art' from 'packages/core/src/a.js'\n"
                                   "ModuleNotFoundError: No module named 'pkg.gone'\n"),
                         {"module": "pkg.gone", "capabilities": ["art", "extra"], "more": 1})
        # A Python project's output reads as it did.
        self.assertEqual(self.read("ModuleNotFoundError: No module named 'pkg.gone'"),
                         {"module": "pkg.gone", "capabilities": ["extra"]})

    def test_without_a_repository_to_read_a_packages_directory_is_its_name(self):
        bare = types.SimpleNamespace(root=None)
        self.assertEqual(self.read("Cannot find module '@demo/art' from 'packages/core/src/a.js'", plan(None), bare),
                         {"module": "@demo/art", "file": "packages/art/index.js", "capabilities": ["art"]})
        self.assertEqual(self.read("Cannot find module 'art/src/draw' from 'packages/core/src/a.js'", plan(None), bare),
                         {"module": "art/src/draw", "file": "packages/art/src/draw.js", "capabilities": ["art"]})
        self.assertIsNone(self.read("Cannot find module 'left-pad' from 'packages/core/src/a.js'", plan(None), bare))

    def test_a_package_json_read_states_the_name_whatever_the_directory_is_called(self):
        # Read from the repository, the directory's name says nothing: ``art`` is no package of this workspace.
        self.assertIsNone(self.read("Cannot find module 'art' from 'packages/core/src/a.js'"))


if __name__ == "__main__":
    unittest.main()
