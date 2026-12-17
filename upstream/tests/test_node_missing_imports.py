# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the test files of an ES-module project import from the project and a candidate does not provide
is said before anything runs, as a Python check's missing import is."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nanolize import static_imports

TEST = '''import { describe, expect, it } from "vitest"
import { add, div, type Options, type Absent } from "../src/calc"
import { fixture } from "../fixtures/data"
import helper, { named } from "../src/helper.js"
import * as everything from "../src/all"
import "../src/side"
import { gone } from "../src/gone"
import { anything } from "../src/barrel"
import { old } from "../src/commonjs.cjs"
import { never } from "../src/unfinished"
import { foo, bar, baz } from "../src/legacy.js"
import type { Shape } from "../src/types"
const lazy = () => import("../src/lazy")
'''
TREE = {
    "tests/calc.test.ts": TEST,
    "src/calc.ts": "export function add(a: number, b: number) { return a + b }\nexport interface Options { strict: boolean }\n",
    "src/helper.ts": "export const named = 1\nexport function other() {}\n",          # no default export
    "src/all.ts": "export const one = 1\n",
    "src/barrel.ts": "export * from './inner'\n",                                        # hands on another module's names
    "src/commonjs.cjs": "module.exports = require('./impl')\n",                           # replaces its exports as a whole
    "src/unfinished.ts": "export const first = `an unclosed template\n",                 # not read to its end
    # A CommonJS file that hands out names in forms the reader does not read: what it exports is not known.
    "src/legacy.js": "exports['foo'] = 1\nObject.defineProperty(exports, 'bar', {value: 2})\n",
    "node_modules/gone/index.js": "export const gone = 1\n",                             # an installed package is no project file
}


def evidence(*imports, name="vitest", status="inspected"):
    return {"checks": [{"name": name, "status": status, "imports": [
        {"module": module, "source": "tests/calc.test.ts", "paths": paths, "conditional": conditional}
        for module, paths, conditional in imports]}]}


ALL = evidence(("vitest", [], False), ("../fixtures/data", [], False), ("../src/calc", ["src/calc.ts"], False), ("../src/helper.js", ["src/helper.ts"], False),
               ("../src/all", ["src/all.ts"], False), ("../src/side", ["src/side.ts"], False),
               ("../src/gone", ["src/gone.ts"], False), ("../src/barrel", ["src/barrel.ts"], False),
               ("../src/commonjs.cjs", ["src/commonjs.cjs"], False), ("../src/unfinished", ["src/unfinished.ts"], False), ("../src/legacy.js", ["src/legacy.js"], False),
               ("../src/types", ["src/types.ts"], True), ("../src/lazy", ["src/lazy.ts"], True))


class NodeMissingImportsTests(unittest.TestCase):
    def missing(self, scope, tree=TREE):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in tree.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return static_imports.missing_imports(scope, root)

    def test_a_file_or_a_name_a_test_imports_and_the_candidate_lacks_is_listed(self):
        found, omitted = self.missing(ALL)
        self.assertEqual(found, [
            {"module": "src/calc", "names": ["div"], "checks": ["vitest"]},           # the file is there, the name is not
            {"module": "src/gone", "names": [], "checks": ["vitest"]},                # no file at that place
            {"module": "src/helper.js", "names": ["default"], "checks": ["vitest"]},  # the default export, told as the test writes the place
            {"module": "src/side", "names": [], "checks": ["vitest"]}])
        self.assertEqual(omitted, 0)
        # Nothing is said of what cannot be said for certain or loads nothing: a type, an import() that runs
        # later, a file that hands on another module's names or replaces its exports, one not read to its end.
        for module in ("src/all", "src/barrel", "src/commonjs.cjs", "src/unfinished", "src/types", "src/lazy", "src/legacy.js"):
            self.assertNotIn(module, [item["module"] for item in found])
        # Nor of a type the test names (Absent of src/calc: no value is loaded for it), nor of a file that was
        # none of the original's (fixtures/data: the scope evidence gives it no path).
        self.assertNotIn("fixtures/data", [item["module"] for item in found])

    def test_only_the_candidates_own_source_files_are_what_a_specifier_can_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("src/a.ts", "src/types.d.ts", "src/b.mjs", "node_modules/pkg/index.js", "dist/a.js",
                         ".nanolize-rewrite/x.ts", "README.md", "src/data.json"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("export {}\n")
            self.assertEqual(static_imports._node_files(root), ["src/a.ts", "src/b.mjs"])

    def test_a_candidate_that_provides_everything_and_a_check_that_was_not_inspected_list_nothing(self):
        complete = {**TREE, "src/calc.ts": TREE["src/calc.ts"] + "export const div = (a: number, b: number) => a / b\n",
                    "src/helper.ts": TREE["src/helper.ts"] + "export default function helper() {}\n",
                    "src/side.ts": "globalThis.loaded = true\n", "src/gone/index.ts": "export const gone = 1\n"}
        self.assertEqual(self.missing(ALL, complete), ([], 0))
        self.assertEqual(self.missing(evidence(("../src/gone", ["src/gone.ts"], False), status="issue")), ([], 0))
        # An import of something that was no file of the original (no ``paths``) is none of the project's.
        self.assertEqual(self.missing(evidence(("../src/gone", [], False))), ([], 0))
        # Without the test file in the tree (an author's workspace) the place alone is judged.
        without = {name: text for name, text in TREE.items() if not name.startswith("tests/")}
        self.assertEqual(self.missing(ALL, without)[0], [{"module": "src/gone", "names": [], "checks": ["vitest"]},
                                                         {"module": "src/side", "names": [], "checks": ["vitest"]}])

    def test_python_modules_and_node_files_are_listed_together_and_an_author_reads_them_alike(self):
        scope = {"checks": [
            {"name": "pytest", "status": "inspected", "imports": [
                {"module": "pkg.core", "paths": ["pkg/core.py"], "conditional": False},
                {"module": "pkg.core.run", "paths": [], "conditional": False}]},
            {"name": "vitest", "status": "inspected", "imports": [
                {"module": "../src/gone", "source": "tests/calc.test.ts", "paths": ["src/gone.ts"], "conditional": False}]}]}
        found, _ = self.missing(scope, {**TREE, "pkg/__init__.py": "", "pkg/core.py": "VALUE = 1\n"})
        self.assertEqual(found, [{"module": "pkg.core", "names": ["run"], "checks": ["pytest"]},
                                 {"module": "src/gone", "names": [], "checks": ["vitest"]}])
        plan = {"manifest": {"checks": [{"name": "pytest", "capabilities": ["core"]}, {"name": "vitest", "capabilities": ["web"]}]},
                "selection": {"kept": ["core", "web"]}}
        self.assertEqual(static_imports.for_author(plan, found, {"pytest": "passed", "vitest": "failed"}), [
            {"module": "src/gone", "names": [], "obligations": ["check-2"], "capabilities": ["web"]}])
        # A Python check's evidence alone is read as before.
        self.assertEqual(self.missing({"checks": scope["checks"][:1]}, {"pkg/__init__.py": "", "pkg/core.py": "VALUE = 1\n"}),
                         ([{"module": "pkg.core", "names": ["run"], "checks": ["pytest"]}], 0))


if __name__ == "__main__":
    unittest.main()
