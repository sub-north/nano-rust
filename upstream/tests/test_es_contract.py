# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The evidence a conversion reads of an ES-module project: what its tests take and what its package.json names."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import es_contract, es_modules

FILES = {
    "package.json": json.dumps({
        "name": "fixture", "main": "./dist/index.js", "module": "./dist/index.mjs", "types": "./dist/types.d.ts",
        "exports": {".": {"import": "./dist/index.js", "types": "./dist/index.d.ts"}, "./text": "./dist/text.js",
                    "./missing": "./dist/missing.js", "./any/*": "./dist/*.js"},
        "imports": {"#internal/*": "./dist/_internal/*.js", "#gone": "./dist/gone.js"},
        "bin": {"fixture": "./dist/cli.js", "absent": "./dist/absent.js"},
        "devDependencies": {"vitest": "^1.0.0", "@scope/tool": "1"}}),
    "src/math.ts": "export function add(a: number, b: number) { return a + b; }\nexport const limit = 10;\n"
                   "export const _hidden = 1;\nexport type Num = number;\nexport function unused() { return 0; }\n",
    "src/text.ts": "export const join = (a: string, b: string) => a + b;\nexport default class Text {}\n",
    "src/index.ts": 'export { add } from "./math";\nexport * from "./text";\nexport * as text from "./text";\n'
                    'export { outside as renamed } from "some-package";\n',
    "src/types.ts": "export interface Shape { area(): number }\n",
    "src/_internal/secret.ts": "export const secret = 1;\n",
    "src/alone.ts": "export const alone = 1;\nexport const second = 2;\n",
    "src/untaken.ts": "export const untaken = 1;\n",
    "src/register.ts": "globalThis.registered = true;\n",
    "src/single.cjs": "module.exports = function single() { return 1; };\n",
    "src/several.cjs": "module.exports = { first, second };\nexports.third = 3;\n",
    "src/cli.ts": "export function main() { return 0; }\n",
    "src/data.json": "{}\n",
    "tests/math.test.ts": "\n".join([
        'import { add, _hidden, type Num, missing } from "../src/math";', 'import * as all from "../src/text";',
        'import { join } from "../src";', 'import { secret } from "#internal/secret";', 'import "../src/register";',
        'import helper from "./helper";', 'import data from "../src/data.json";', 'import { test } from "vitest";',
        'import fs from "node:fs";', 'import path from "path";', 'import tool from "@scope/tool/deep";',
        'import { second } from "fixture/src/alone";', 'import { join as joined } from "fixture/text";',
        'const single = require("../src/single.cjs"), several = require("../src/several.cjs");', ""]),
    "tests/helper.ts": "export default 1;\n",
    "examples/demo.mjs": 'const loaded = await import("../src/alone.ts");\n',
}
OWNER = {"src/math.ts": "math", "src/text.ts": "text", "src/index.ts": "app", "src/types.ts": "app",
         "src/_internal/secret.ts": "math", "src/alone.ts": "math", "src/untaken.ts": "math", "src/register.ts": "app",
         "src/single.cjs": "old", "src/several.cjs": "old", "src/cli.ts": "app"}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.write(FILES)
        self.every = set(FILES)
        self.inventory = {name for name in FILES if name.startswith("src/")}

    def write(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def evidence(self, changed=None, owner=OWNER):
        self.write(changed or {})
        self.every |= set(changed or {})
        self.inventory |= {name for name in changed or {} if name.startswith("src/")}
        return es_contract.evidence(self.root, self.every, self.inventory, owner)

    def test_what_a_test_takes_and_what_the_package_names_is_fixed(self):
        found = self.evidence()
        self.assertEqual(found["entries"], {
            "math": ["Export secret of src/_internal/secret.ts (constant)",  # by the package.json's imports; a private path
                     "Export alone of src/alone.ts (constant)", "Export second of src/alone.ts (constant)",  # a whole module
                     "Export add of src/index.ts (function)",  # through the barrel, to where it is defined
                     "Export Num of src/math.ts (type_alias)", "Export _hidden of src/math.ts (constant)",
                     "Export add of src/math.ts (function)", "Export missing of src/math.ts"],
            # The barrel's owner keeps what the barrel re-exports, beside the capability that defines it.
            "app": ["Export add of src/index.ts (function)", "Export join of src/index.ts (function)",
                    "Export renamed of src/index.ts", "Export text of src/index.ts (namespace)",
                    "Export Shape of src/types.ts (interface)",  # the package.json's types
                    es_contract.EFFECT_ENTRY % "src/register.ts",
                    "Program src/cli.ts: the command fixture of the package"],
            "text": ["Export join of src/index.ts (function)", "Export default of src/text.ts (class)",
                     "Export join of src/text.ts (function)"],
            # A CommonJS file: the names it assigns, and the module itself where it is one value.
            "old": ["Export first of src/several.cjs (commonjs)", "Export second of src/several.cjs (commonjs)",
                    "Export third of src/several.cjs (commonjs)", "Export = of src/single.cjs (commonjs)"]})
        self.assertEqual(found.pop("user_files"), ["examples/demo.mjs", "tests/helper.ts", "tests/math.test.ts"])
        self.assertEqual({key: value for key, value in found.items() if key != "entries"}, {
            "files": 12, "users": 3, "names": 18, "entry_points": ["src/index.ts", "src/text.ts", "src/types.ts"],
            "entry_points_not_found": ["./dist/*.js", "./dist/missing.js"], "programs": ["src/cli.ts"],
            "private_names": ["src/_internal/secret.ts:secret", "src/math.ts:_hidden"], "unresolved": ["src/math.ts:missing"],
            "unwritten": [], "unfollowed": [], "unfollowed_capabilities": [], "unreadable": []})
        # What nothing takes is no entry: limit and unused of math.ts, the whole of untaken.ts.
        self.assertFalse([entry for entries in found["entries"].values() for entry in entries
                          if "limit" in entry or "unused" in entry or "untaken" in entry])

    def test_an_import_that_is_not_followed_is_said_and_frees_nothing(self):
        found = self.evidence({"tests/alias.test.ts": 'import a from "@/alone";\nimport b from "#gone";\n'
                                                      'import c from "~nowhere/zzz.js";\nimport d from "./absent";\n'})
        self.assertEqual(found["unfollowed"], ["tests/alias.test.ts: #gone", "tests/alias.test.ts: @/alone",
                                               "tests/alias.test.ts: ~nowhere/zzz.js"])
        # A file's path ends as @/alone does: its capability. Nothing ends as the other two: every capability.
        self.assertEqual(found["unfollowed_capabilities"], ["app", "math", "old", "text"])
        stands = {capability: entries[-1] for capability, entries in found["entries"].items()}
        self.assertEqual(stands["math"], es_contract.UNFOLLOWED_STANDS % "#gone, @/alone, ~nowhere/zzz.js")
        self.assertEqual({stands[name] for name in ("app", "old", "text")}, {es_contract.UNFOLLOWED_STANDS % "#gone, ~nowhere/zzz.js"})
        only = self.evidence({"tests/alias.test.ts": 'import a from "@/alone";\n'})
        self.assertEqual((only["unfollowed"], only["unfollowed_capabilities"]), (["tests/alias.test.ts: @/alone"], ["math"]))

    def test_a_name_of_the_project_is_followed_as_the_import_table_follows_it(self):
        # A workspace's own name and a name from the tsconfig's baseUrl lead to a source file, as the import
        # table (es_imports.Project) has it. Before, the conversion knew the root package's name and the
        # tsconfig's paths alone: such an import left no record, and what it took was free to change.
        self.inventory.add("packages/tool/src/deep.ts")
        found = self.evidence({
            "package.json": json.dumps({**json.loads(FILES["package.json"]), "workspaces": ["packages/*"]}),
            "tsconfig.json": json.dumps({"compilerOptions": {"baseUrl": "src"}}),
            "packages/tool/package.json": json.dumps({"name": "@fixture/tool", "main": "./dist/index.js"}),
            "packages/tool/src/deep.ts": "export const deep = 1;\n", "packages/tool/tests/util.ts": "export const util = 1;\n",
            "tests/names.test.ts": 'import { deep } from "@fixture/tool/src/deep";\nimport { untaken } from "untaken";\n'
                                   'import tool from "@fixture/tool";\nimport { join } from "fixture/text";\n'
                                   'import { util } from "@fixture/tool/tests/util";\n'},
            owner={**OWNER, "packages/tool/src/deep.ts": "tool"})
        self.assertIn("Export deep of packages/tool/src/deep.ts (constant)", found["entries"]["tool"])
        self.assertIn("Export untaken of src/untaken.ts (constant)", found["entries"]["math"])
        # A name that leads into a build directory is still looked up as its source file (the root package's),
        # and the project's own name that leads to no file is said: nothing it reaches is freed. One that leads
        # to a file that is no source (a test's helper) is followed, and fixes nothing.
        self.assertIn("Export join of src/text.ts (function)", found["entries"]["text"])
        self.assertEqual(found["unfollowed"], ["tests/names.test.ts: @fixture/tool"])

    def test_a_package_that_nothing_of_the_project_lists_is_no_name_of_the_project(self):
        # Installed with another package, or from outside the tree: the import table cannot tell it from a
        # bundler's alias. Taken for the project's own, it would keep the structure of every capability.
        found = self.evidence({"tests/other.test.ts": 'import a from "undeclared-package";\nimport b from "@other/undeclared/deep";\n'})
        self.assertEqual((found["unfollowed"], found["unfollowed_capabilities"]), ([], []))

    def test_a_name_that_leads_to_several_files_takes_of_each(self):
        # A name the package.json gives one file for import and one for require: the import table names both.
        package = json.loads(FILES["package.json"])
        package["imports"]["#both"] = {"import": "./src/untaken.ts", "require": "./src/cli.ts"}
        found = self.evidence({"package.json": json.dumps(package),
                               "tests/both.test.ts": 'import * as both from "#both";\n'})
        self.assertIn("Export untaken of src/untaken.ts (constant)", found["entries"]["math"])
        self.assertIn("Export main of src/cli.ts (function)", found["entries"]["app"])
        self.assertEqual(found["unfollowed"], [])

    def test_a_name_that_leads_to_a_built_file_the_tree_holds_is_looked_up_as_its_source(self):
        # The build's output is tracked: the import table names that file, which is no source of the project.
        found = self.evidence({"dist/cli.js": "export function main() {}\n",
                               "tests/built.test.ts": 'import { main } from "fixture/any/cli";\n'})
        self.assertIn("Export main of src/cli.ts (function)", found["entries"]["app"])
        self.assertEqual(found["unfollowed"], [])

    def test_an_export_of_a_path_no_entry_can_hold_is_fixed_in_words_and_listed(self):
        self.inventory.add("src/odd name.ts")
        found = self.evidence({"src/odd name.ts": "export const odd = 1;\n",
                               "tests/odd.test.ts": 'import { odd } from "../src/odd name";\n'},
                              owner={**OWNER, "src/odd name.ts": "math"})
        self.assertEqual(found["unwritten"], ["src/odd name.ts:odd"])
        self.assertIn(es_contract.UNNAMED_ENTRY % ("odd", "src/odd name.ts"), found["entries"]["math"])
        self.assertFalse([entry for entry in found["entries"]["math"] if entry.startswith("Export odd")])

    def test_an_export_taken_through_a_declaration_file_is_the_javascript_file_s(self):
        # A JavaScript file with its declaration file beside it: an import of it is read as the declaration's.
        # Before, the entry named the declaration file, which a test never imports and which no entry can name.
        self.inventory |= {"scripts/tool.mjs", "scripts/tool.d.mts", "scripts/built.d.ts"}
        found = self.evidence({
            "scripts/tool.mjs": "export function run() { return 1; }\nexport const LIMIT = 2;\n",
            "scripts/tool.d.mts": "export declare function run(): number;\nexport declare const LIMIT: number;\n"
                                  "export interface Options { deep: boolean }\n",
            "scripts/built.d.ts": "export declare function built(): number;\n",  # the types of what a build makes
            "tests/tool.test.ts": 'import { run, Options } from "../scripts/tool.mjs";\nimport { built } from "../scripts/built";\n'},
            owner={**OWNER, "scripts/tool.mjs": "tool", "scripts/tool.d.mts": "tool", "scripts/built.d.ts": "tool"})
        self.assertEqual(found["entries"]["tool"], [
            es_contract.UNNAMED_ENTRY % ("built", "scripts/built.d.ts"),
            es_contract.UNNAMED_ENTRY % ("Options", "scripts/tool.d.mts"),  # a type: the declaration alone has it
            "Export run of scripts/tool.mjs (function)"])
        self.assertEqual(found["unwritten"], ["scripts/built.d.ts:built", "scripts/tool.d.mts:Options"])
        self.assertEqual(es_modules.declared_by("scripts/tool.d.mts", self.inventory), "scripts/tool.mjs")
        for path in ("scripts/built.d.ts", "scripts/tool.mjs", "src/math.ts", None):
            self.assertIsNone(es_modules.declared_by(path, self.inventory))
        self.assertEqual(es_modules.declared_by("a/x.d.ts", {"a/x.cjs", "a/x.js", "a/x.ts"}), "a/x.js")
        self.assertNotIn("user_files", found["entries"])
        self.assertEqual([name for name in found["user_files"] if "tool" in name], ["tests/tool.test.ts"])

    def test_how_an_import_of_a_user_file_is_followed(self):
        package = json.loads(FILES["package.json"])
        for specifier, expected in (("../src/math", ("src/math.ts", False)), ("../src/absent", (None, False)),
                                    ("#internal/secret", ("src/_internal/secret.ts", False)), ("#gone", (None, True)),
                                    ("#unknown", (None, True)), ("fixture", ("src/index.ts", False)),
                                    ("fixture/text", ("src/text.ts", False)), ("fixture/src/alone", ("src/alone.ts", False)),
                                    ("fixture/any/math", ("src/math.ts", False)), ("fixture/any/absent", (None, True)),
                                    ("fixture/nowhere", (None, True)),
                                    ("vitest", (None, False)), ("vitest/config", (None, False)), ("@scope/tool/deep", (None, False)),
                                    ("node:fs", (None, False)), ("fs/promises", (None, False)), ("https://example.test/x.js", (None, False)),
                                    # A package that is installed and not declared (another's dependency) is no file
                                    # of the project; what is written as an alias and given by nothing is missed.
                                    ("undeclared-package", (None, False)), ("@other/undeclared", (None, False)),
                                    ("@/alone", (None, True)), ("~/alone", (None, True)), ("$lib/alone", (None, True)),
                                    (None, (None, False))):
            with self.subTest(specifier=specifier):
                self.assertEqual(es_contract.followed(specifier, "tests/math.test.ts", self.every, self.inventory, package), expected)
        # A condition that only a run which asks for it has on gives no path, as in the import table.
        self.assertEqual(es_contract._mapped(".", {".": {"react-server": "./dist/server.js", "default": "./dist/index.js"}}),
                         ["./dist/index.js"])
        self.assertEqual(es_contract._mapped("./any/x", {"./any/*": {"worker": "./dist/w/*.js", "import": "./dist/*.js"}}),
                         ["./dist/x.js"])
        # With the aliases of a tsconfig.json: followed to the source file, or missed where it names none.
        paths = {"@/*": ["src/*"], "lib": ["src/index.ts"], "gone/*": ["nowhere/*"]}
        for specifier, expected in (("@/alone", ("src/alone.ts", False)), ("@/_internal/secret", ("src/_internal/secret.ts", False)),
                                    ("lib", ("src/index.ts", False)), ("gone/x", (None, True)), ("@/absent", (None, True))):
            with self.subTest(specifier=specifier):
                self.assertEqual(es_contract.followed(specifier, "tests/a.test.ts", self.every, self.inventory, package, paths), expected)

    def test_the_aliases_of_a_tsconfig(self):
        self.write({"tsconfig.json": '{\n  // comments, and a comma before a bracket\n  "extends": "./config/base",\n'
                                     '  "compilerOptions": { "strict": true, /* no paths here */ },\n}\n',
                    "config/base.json": '{"compilerOptions": {"baseUrl": "..", "paths": {"@/*": ["src/*", "generated/*"], '
                                        '"text": ["./src/text.ts"], "bad": "src"}}}'})
        self.assertEqual(es_contract.aliases(self.root), {"@/*": ["src/*", "generated/*"], "text": ["src/text.ts"]})
        found = self.evidence({"tests/alias.test.ts": 'import { alone } from "@/alone";\nimport { join } from "text";\n'})
        self.assertEqual((found["unfollowed"], found["unfollowed_capabilities"]), ([], []))
        self.assertIn("Export alone of src/alone.ts (constant)", found["entries"]["math"])
        self.write({"tsconfig.json": "{ not json"})
        self.assertEqual(es_contract.aliases(self.root), {})
        (self.root / "tsconfig.json").unlink()
        self.assertEqual(es_contract.aliases(self.root), {})

    def test_a_project_without_a_package_json_and_without_tests_shows_nothing(self):
        (self.root / "package.json").unlink()
        self.every = self.inventory = {name for name in FILES if name.startswith("src/")}
        found = es_contract.evidence(self.root, self.every, self.inventory, OWNER)
        self.assertEqual((found["entries"], found["users"], found["names"], found["entry_points"]), ({}, 0, 0, []))

    def test_files_that_re_export_each_other_end_and_a_file_that_cannot_be_read_is_said(self):
        found = self.evidence({"src/index.ts": 'export * from "./text";\nexport const own = 1;\n',
                               "src/text.ts": 'export * from "./index";\nexport const join = 1;\n'})
        names = sorted({entry for entries in found["entries"].values() for entry in entries if "src/index.ts" in entry})
        self.assertEqual(names, ["Export join of src/index.ts (constant)", "Export own of src/index.ts (constant)"])
        self.assertEqual(found["unresolved"], ["src/math.ts:missing"])
        (self.root / "src/alone.ts").write_bytes(b"\xff\xfe\x00export")  # no text: what it exports is not known
        found = self.evidence()
        self.assertEqual(found["unreadable"], ["src/alone.ts"])
        # The name a test takes of it by name is fixed all the same, and said to be exported by nothing that
        # was read; of the whole module another file takes, nothing is known.
        self.assertEqual([entry for entries in found["entries"].values() for entry in entries if "alone" in entry],
                         ["Export second of src/alone.ts"])
        self.assertIn("src/alone.ts:second", found["unresolved"])
        # A file outside the source that cannot be read was not read for what it takes: a check that names
        # it stays a check of which nothing is known.
        (self.root / "tests/helper.ts").write_bytes(b"\xff\xfe\x00import")
        found = self.evidence()
        self.assertEqual(found["user_files"], ["examples/demo.mjs", "tests/math.test.ts"])
        self.assertEqual(found["users"], 3)

    def test_layers_of_barrels_are_searched_once_for_each_name(self):
        # Two barrels a layer, each re-exporting both of the layer below, and the lowest back to the top: every
        # way down is a way to every name. Followed way by way that is 2 to the power of the layers for each name.
        layers, names = 14, 12
        files = {"src/leaf.ts": "".join("export const n%d = %d;\n" % (index, index) for index in range(names))}
        for layer in range(layers):
            below = ("./b%d_0" % (layer + 1), "./b%d_1" % (layer + 1)) if layer + 1 < layers else ("./leaf", "./b0_0")
            for side in (0, 1):
                files["src/b%d_%d.ts" % (layer, side)] = "".join('export * from "%s";\n' % name for name in below)
        files["tests/top.test.ts"] = 'import * as top from "../src/b0_0";\n'
        looked = []
        shape = es_contract._Files.shape
        with patch.object(es_contract._Files, "shape", lambda self, path: looked.append(path) or shape(self, path)):
            found = self.evidence(files, owner={**OWNER, **{name: "layers" for name in files if name.startswith("src/")}})
        self.assertEqual(sorted(entry for entry in found["entries"]["layers"] if "src/b0_0.ts" in entry),
                         sorted("Export n%d of src/b0_0.ts (constant)" % index for index in range(names)))
        self.assertLess(len(looked), 40 * names * layers)  # 6,720; the ways down are 16,384 for each name

    def test_the_source_file_a_path_of_a_package_json_names(self):
        inventory = {"src/index.ts", "src/cli/run.tsx", "index.js", "lib/keep.js", "tool.mjs", "src/types.d.ts", "src/deep/index.ts"}
        for path, expected in (("./dist/index.js", "src/index.ts"), ("dist/index.d.ts", "src/index.ts"),
                               ("./build/cli/run.js", "src/cli/run.tsx"), ("./index.js", "index.js"), ("index", "index.js"),
                               ("./lib/keep.js", "lib/keep.js"), ("./tool.mjs", "tool.mjs"), ("./esm/index.mjs", "src/index.ts"),
                               ("./dist/deep", "src/deep/index.ts"), ("src/deep", "src/deep/index.ts"),
                               ("./dist/absent.js", None), ("./dist/*.js", None), ("../outside.js", None), ("/abs.js", None),
                               ("./src/types.d.ts", None), (None, None), ("", None)):
            with self.subTest(path=path):
                self.assertEqual(es_contract.source_of(path, inventory), expected)
        self.assertEqual(es_contract.entry_points(self.root, self.inventory),
                         (["src/index.ts", "src/text.ts", "src/types.ts"], ["./dist/*.js", "./dist/missing.js"]))


if __name__ == "__main__":
    unittest.main()
