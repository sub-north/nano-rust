# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The import table of TypeScript and JavaScript files: its rows, what a plan carries of them, the
files that may import more, and what a set of files needs at run time in both ecosystems.

Small trees written here; nothing of them runs and no Node is needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import es_imports, es_modules, scopes, untested
from nanolize.capabilities import discover_capabilities, plan_capabilities, replan

# A library with a barrel, a directory's index file, types, a lazy part and a CommonJS file.
FILES = {
    "src/index.ts": "export * from './core'\n"
                    "export { render as draw } from './render/index.js'\n"
                    "export type { Options } from './types'\n"
                    "export * as extra from './extra/plugin'\n",
    "src/core.ts": "import type { Options } from './types'\n"
                   "import {\n  helper,\n  type Shape,\n} from './util';\n"
                   "import './setup'\n"
                   "import { z } from 'zod'\n"
                   "import { gone } from './gone'\n"
                   "export function core(o: Options): Shape { return helper(o) }\n",
    "src/util.ts": "import defaults, * as all from './setup'\n"
                   "export type Shape = typeof import('./types')\n"
                   "export const helper = (x: unknown) => [x, defaults, all]\n",
    "src/setup.ts": "export default {}\n",
    "src/types.ts": "import { type Shape, type Other } from './util'\nexport interface Options { a: Shape | Other }\n",
    "src/render/index.ts": "import { core } from '..'\n"
                           "import main, { core as again } from '../core'\n"
                           "export function render() { return core({a: 1}) }\n"
                           "export async function lazy() {\n  return (await import('../extra/plugin')).default\n}\n",
    "src/extra/plugin.ts": "const legacy = require('../util.js')\n"
                           "import old = require('../setup')\n"
                           "export default [legacy, old]\n",
    "src/ambient.d.ts": "import { Options } from './types'\nexport declare const ambient: Options\n",
    "src/core.test.ts": "import { core } from './core'\nimport { test, expect } from 'vitest'\n"
                        "test('core', () => { expect(core({a: 1})).toBeTruthy() })\n",
    "package.json": '{"name": "library", "dependencies": {"zod": "^3"}, "devDependencies": {"vitest": "^1"}}\n',
}
MANIFEST = {"schema_version": 1, "name": "Library", "goal": "Keep what a user asks for", "capabilities": [
    {"id": "core", "label": "Core", "required": True,
     "paths": ["src/index.ts", "src/core.ts", "src/util.ts", "src/setup.ts", "src/types.ts", "src/ambient.d.ts"]},
    {"id": "render", "label": "Rendering", "parent": "core", "paths": ["src/render"]},
    {"id": "extra", "label": "Extras", "parent": "core", "paths": ["src/extra"]}]}


def tree(test, files):
    root = Path(test.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-es-imports-")))
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (root / name).write_bytes(text)
        else:
            (root / name).write_text(text, encoding="utf-8")
    return root


def rows(found, path):
    """The rows of ``path``, each as (line, end_line, module, how, form, names, type_only, inside, targets)."""
    return [(row["line"], row["end_line"], row["module"], row["how"], row["form"], row.get("names"), row["type_only"],
             row["inside"], row["local_targets"]) for row in found["rows"] if row["path"] == path]


class ImportTableTests(unittest.TestCase):
    def setUp(self):
        self.root = tree(self, FILES)
        self.found = es_imports.table(self.root, set(FILES), FILES)

    def test_every_import_is_a_row_in_the_terms_of_pythons_table(self):
        # Before: the table was Python's alone, and a TypeScript file imported nothing.
        self.assertEqual(rows(self.found, "src/core.ts"), [
            (1, 1, "./types", "static", "names", ["Options"], True, False, ["src/types.ts"]),
            # a statement over four lines, one of whose names is a type: it loads the module
            (2, 5, "./util", "static", "names", ["helper", "Shape"], False, False, ["src/util.ts"]),
            (6, 6, "./setup", "side_effect", "module", None, False, False, ["src/setup.ts"]),
            (7, 7, "zod", "static", "names", ["z"], False, False, []),          # a package: not the project's
            (8, 8, "./gone", "static", "names", ["gone"], False, False, [])])   # names a file the tree has not
        self.assertEqual([(row["module"], row["local"]) for row in self.found["rows"] if row["path"] == "src/core.ts"],
                         [("./types", True), ("./util", True), ("./setup", True), ("zod", False), ("./gone", True)])
        # A default export is the name ``default``; a namespace beside it takes the module whole. An import
        # written in a type loads nothing.
        self.assertEqual(rows(self.found, "src/util.ts"), [
            (1, 1, "./setup", "static", "module", None, False, False, ["src/setup.ts"]),
            (2, 2, "./types", "dynamic", "module", None, True, False, ["src/types.ts"])])
        self.assertEqual(rows(self.found, "src/render/index.ts")[1],
                         (2, 2, "../core", "static", "names", ["default", "core"], False, False, ["src/core.ts"]))

    def test_an_index_file_is_its_directorys_file_and_an_export_from_is_an_import_of_the_barrels(self):
        # ``..`` and ``./render/index.js`` name index files, as a package's name names its __init__.py.
        self.assertEqual(rows(self.found, "src/render/index.ts")[0][-1], ["src/index.ts"])
        self.assertEqual(rows(self.found, "src/index.ts"), [
            (1, 1, "./core", "reexport", "star", None, False, False, ["src/core.ts"]),
            (2, 2, "./render/index.js", "reexport", "names", ["render"], False, False, ["src/render/index.ts"]),
            (3, 3, "./types", "reexport", "names", ["Options"], True, False, ["src/types.ts"]),
            (4, 4, "./extra/plugin", "reexport", "module", None, False, False, ["src/extra/plugin.ts"])])
        self.assertEqual([es_imports.is_index(name) for name in ("src/index.ts", "index.d.ts", "a/index.mjs", "index.json",
                                                                 "src/index.test.ts", "src/indexes.ts", "__init__.py")],
                         [True, True, True, False, False, False, False])

    def test_a_declaration_file_beside_a_javascript_file_names_the_file_that_loads_too(self):
        # ``./a.js`` and ``./b`` name a.d.ts and b.d.ts to TypeScript; a.js and b.cjs are what loads.
        files = {"lib/main.js": "import { a } from './a.js'\nimport b from './b'\nimport './alone'\n",
                 "lib/a.js": "export const a = 1\n", "lib/a.d.ts": "export declare const a: number\n",
                 "lib/b.cjs": "module.exports = 1\n", "lib/b.d.ts": "declare const b: number\nexport default b\n",
                 "lib/alone.d.ts": "export {}\n"}
        found = es_imports.table(tree(self, files), set(files), ["lib/main.js"])
        self.assertEqual([row["local_targets"] for row in found["rows"]],
                         [["lib/a.d.ts", "lib/a.js"], ["lib/b.d.ts", "lib/b.cjs"], ["lib/alone.d.ts"]])

    def test_an_import_of_types_alone_is_the_guarded_kind(self):
        # ``import type``, names that are all marked ``type``, an import in a type, and whatever a
        # declaration file imports: none loads a module when the file runs.
        guarded = {(row["path"], row["module"]) for row in self.found["rows"] if row["type_only"]}
        self.assertEqual(guarded, {("src/core.ts", "./types"), ("src/types.ts", "./util"), ("src/util.ts", "./types"),
                                   ("src/index.ts", "./types"), ("src/ambient.d.ts", "./types")})

    def test_an_import_and_a_require_in_code_count_and_say_where_they_stand(self):
        # ``import()`` in a function: a row, marked as standing inside. ``require`` at the top: whole modules.
        self.assertEqual(rows(self.found, "src/render/index.ts")[2],
                         (5, 5, "../extra/plugin", "dynamic", "module", None, False, True, ["src/extra/plugin.ts"]))
        self.assertEqual(rows(self.found, "src/extra/plugin.ts"), [
            (1, 1, "../util.js", "require", "module", None, False, False, ["src/util.ts"]),  # .js written for .ts
            (2, 2, "../setup", "require", "module", None, False, False, ["src/setup.ts"])])

    def test_a_file_that_may_import_more_is_listed_and_keeps_the_rows_that_were_read(self):
        self.assertEqual(self.found["undecided"], {})
        root = tree(self, {
            "computed.ts": "import { a } from './a'\nexport const load = (name: string) => import('./plugins/' + name)\n",
            "required.js": "const a = require('./a')\nmodule.exports = require(process.env.PLUGIN)\n",
            "open.ts": "import { a } from './a'\nexport const text = `never closed\n",
            "binary.ts": b"\xff\xfe\x00import",
            "large.ts": "import { a } from './a'\n",
            "a.ts": "export const a = 1\n",
            "plain.ts": "export const b = 2\n"})
        names = ["computed.ts", "required.js", "open.ts", "binary.ts", "large.ts", "a.ts", "plain.ts", "missing.ts", "notes.md"]
        (root / "large.ts").write_text("import { a } from './a'\n" + "// more\n" * 40)
        with patch.object(es_imports, "MAX_SOURCE", 200):  # the others are smaller
            found = es_imports.table(root, set(names), names)
        self.assertEqual(found["undecided"], {"computed.ts": "computed", "required.js": "computed", "open.ts": "incomplete",
                                              "binary.ts": "unread", "large.ts": "unread", "missing.ts": "unread"})
        # What was read of such a file is in the table; a file that imports nothing is no such file.
        self.assertEqual([(row["path"], row["module"], row["local_targets"]) for row in found["rows"]],
                         [("computed.ts", "./a", ["a.ts"]), ("computed.ts", None, []), ("open.ts", "./a", ["a.ts"]),
                          ("required.js", "./a", ["a.ts"]), ("required.js", None, [])])

    def test_a_reading_is_remembered_by_the_content_of_the_file(self):
        with patch.object(es_modules, "_Module", side_effect=AssertionError("read again")):
            self.assertEqual(es_imports.table(self.root, set(FILES), FILES), self.found)
        (self.root / "src/setup.ts").write_text("import './util'\nexport default {}\n")
        self.assertEqual(rows(es_imports.table(self.root, set(FILES), FILES), "src/setup.ts"),
                         [(1, 1, "./util", "side_effect", "module", None, False, False, ["src/util.ts"])])


class PlanTests(unittest.TestCase):
    def test_a_plan_of_a_typescript_project_carries_which_files_import_each_other(self):
        # Before: ``file_imports`` of such a plan was {}, so a group too large for one scope was cut in path
        # order and nothing said what staying code needs.
        root = tree(self, FILES)
        plan = plan_capabilities(root, MANIFEST)
        self.assertNotIn("src/core.test.ts", plan["inventory"])
        # Files of the inventory alone; an import of types, an ``import()`` and a ``require`` are rows too.
        self.assertEqual(plan["file_imports"], {
            "src/ambient.d.ts": ["src/types.ts"],
            "src/core.ts": ["src/setup.ts", "src/types.ts", "src/util.ts"],
            "src/extra/plugin.ts": ["src/setup.ts", "src/util.ts"],
            "src/index.ts": ["src/core.ts", "src/extra/plugin.ts", "src/render/index.ts", "src/types.ts"],
            "src/render/index.ts": ["src/core.ts", "src/extra/plugin.ts", "src/index.ts"],
            "src/types.ts": ["src/util.ts"],
            "src/util.ts": ["src/setup.ts", "src/types.ts"]})
        saved = {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(replan(saved), saved)
        # The core is cut where it is too large for one scope: a file after the files it imports.
        cut = [scope["files"] for scope in scopes._scopes(plan, max_tokens=1) if scope["capabilities"] == ["core"]]
        order = [files[0] for files in cut if len(files) == 1]
        self.assertLess(order.index("src/setup.ts"), order.index("src/core.ts"))
        self.assertLess(order.index("src/core.ts"), order.index("src/index.ts"))

    def test_a_project_of_both_languages_has_both_tables_in_one(self):
        root = tree(self, {**FILES, "tools/__init__.py": "", "tools/build.py": "from tools import helper\n",
                           "tools/helper.py": "VALUE = 1\n"})
        manifest = {**MANIFEST, "capabilities": [*MANIFEST["capabilities"],
                                                 {"id": "tools", "label": "Tools", "parent": "core", "paths": ["tools"]}]}
        table = plan_capabilities(root, manifest)["file_imports"]
        self.assertEqual(table["tools/build.py"], ["tools/__init__.py", "tools/helper.py"])
        self.assertEqual(table["src/types.ts"], ["src/util.ts"])

    def test_a_python_project_gets_the_table_it_got_and_the_reader_is_never_asked(self):
        root = tree(self, {"pkg/__init__.py": "from .zeta import last\nfrom . import alpha\nimport os\n",
                           "pkg/alpha.py": "from pkg.zeta import last\nimport pkg.alpha\nfrom missing import gone\n",
                           "pkg/zeta.py": "def last():\n    pass\n", "core.py": "import pkg\n"})
        manifest = {"schema_version": 1, "name": "Package", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "pkg", "label": "Package", "parent": "core", "paths": ["pkg"]}]}
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            plan = plan_capabilities(root, manifest)
        self.assertEqual(plan["file_imports"], {"core.py": ["pkg/__init__.py"],
                                                "pkg/__init__.py": ["pkg/alpha.py", "pkg/zeta.py"],
                                                "pkg/alpha.py": ["pkg/zeta.py"]})


# What a file exports as a type alone, as a value, as both, and what it hands on.
TYPES = {
    "src/types.ts": "export interface Options { a: number }\n"
                    "export type Kind = 'a' | 'b'\n"
                    "export class Box {}\n"
                    "export enum Mode { A }\n"
                    "export interface Merged { x: number }\n"
                    "export const Merged = { x: 1 }\n"
                    "interface Listed { y: number }\n"
                    "const Both = 1\n"
                    "interface Both { z: number }\n"
                    "export { Listed, Both }\n"
                    "export default interface Main { m: number }\n",
    "src/barrel.ts": "export { Options as Opts, Box } from './types'\n"
                     "export type { Kind } from './types'\n"
                     "export * from './more'\n"
                     "import { Options } from './types'\n"
                     "export { Options }\n",
    "src/more.ts": "export interface Extra { e: number }\nexport const helper = 1\n",
    "src/open.ts": "export interface Open { o: number }\nexport const text = `never closed\n",
    "src/external.ts": "export { Thing } from 'some-package'\nexport * from 'other-package'\nexport interface Local { l: number }\n",
    "src/a.ts": "export * from './b'\n",
    "src/b.ts": "export * from './a'\n",
    "src/uses.ts": "import { Options, Kind } from './types'\n"                 # 1: two types
                   "import { Options as O2, Box } from './types'\n"            # 2: one of them a class
                   "import { Merged } from './types'\n"                        # 3: an interface and a constant
                   "import { Listed } from './types'\n"                        # 4: an interface in an export list
                   "import { Both } from './types'\n"                          # 5: a constant and an interface, listed
                   "import Main from './types'\n"                              # 6: a default
                   "import * as all from './types'\n"                          # 7: a namespace
                   "import { Opts, Kind as K } from './barrel'\n"              # 8: handed on, and by export type
                   "import { Options as Again } from './barrel'\n"             # 9: imported and listed by the barrel
                   "import { Extra } from './barrel'\n"                        # 10: behind export *
                   "import { helper } from './barrel'\n"                       # 11: a value behind export *
                   "import { Missing } from './barrel'\n"                      # 12: no file has it
                   "import { Open } from './open'\n"                           # 13: a file not read to its end
                   "import { Thing } from './external'\n"                      # 14: handed on from a package
                   "import { Unknown } from './external'\n"                    # 15: export * of a package may bring it
                   "import { Local } from './external'\n"                      # 16: the file's own interface
                   "import { Mode } from './types'\n"                          # 17: an enum
                   "import { type Kind as K2, Options as O3 } from './types'\n"  # 18: one marked, one a type there
                   "import { Options as O4 } from 'some-package'\n"            # 19: a package
                   "import { Loop } from './a'\n"                              # 20: a circle of export *
                   "export { Options as Passed } from './types'\n",            # 21: an export from is no import of types
    "src/uses.js": "import { Options } from './types'\n",
    "src/only.ts": "import { Options } from './types'\nimport { Extra } from './barrel'\nexport const f = (o: Options, e: Extra) => 1\n",
    "src/again.ts": "import { Options } from './types'\n"       # 1: exported again in a list
                    "import { Kind } from './types'\n"          # 2: exported again as the default
                    "import { Listed } from './types'\n"        # 3: exported again with the word type
                    "import { Extra } from './more'\n"          # 4: written in a type and exported in no way
                    "export { Options }\nexport default Kind\nexport type { Listed }\n"
                    "export const f = (e: Extra) => 1\n",
    "package.json": '{"name": "library"}\n',
}


class TypeOnlyTests(unittest.TestCase):
    """A name imported without the word ``type`` that the imported file exports as a type alone."""

    def setUp(self):
        self.root = tree(self, TYPES)
        self.found = es_imports.table(self.root, set(TYPES), TYPES)

    def test_an_import_of_names_that_are_types_alone_in_the_file_they_come_from_loads_nothing(self):
        # Before: only the word ``type`` made an import the guarded kind, and a project that takes its types
        # by plain imports (most do) had every one of them read as a file the importer needs at run time.
        erased = [row["line"] for row in self.found["rows"] if row["path"] == "src/uses.ts" and row["type_only"]]
        self.assertEqual(erased, [1, 4, 8, 9, 10, 16, 18])

    def test_what_is_not_settled_stays_an_import_that_loads(self):
        loads = {row["line"]: row["module"] for row in self.found["rows"] if row["path"] == "src/uses.ts" and not row["type_only"]}
        self.assertEqual(sorted(loads), [2, 3, 5, 6, 7, 11, 12, 13, 14, 15, 17, 19, 20, 21])
        # In a JavaScript file nothing erases an import.
        self.assertEqual([row["type_only"] for row in self.found["rows"] if row["path"] == "src/uses.js"], [False])
        # The edge stays in the table either way: an author who writes the importer reads the types.
        self.assertEqual({row["line"]: row["local_targets"] for row in self.found["rows"] if row["path"] == "src/uses.ts"}[1],
                         ["src/types.ts"])

    def test_a_name_the_importer_exports_again_keeps_its_import(self):
        # Before: the file the name comes from was asked alone. ``import { A } from "./types"; export { A }``
        # was called an import of types, and a compiler that sees one file (esbuild, so vitest) keeps it: it
        # cannot know that A is a type. With types.ts left out the importer did not load, and the table said
        # that it needs nothing of it.
        typed = {row["line"]: row["type_only"] for row in self.found["rows"] if row["path"] == "src/again.ts"}
        self.assertEqual(typed, {1: False, 2: False, 3: True, 4: True})
        self.assertEqual([row["type_only"] for row in self.found["rows"] if row["path"] == "src/barrel.ts" and row["how"] == "static"],
                         [False])  # import { Options } from './types' beside export { Options }
        plan = {"inventory": {name: {} for name in TYPES}}
        self.assertEqual(es_imports.runtime_needs(self.root, plan, ["src/again.ts"], set(TYPES)), ({"src/types.ts"}, []))

    def test_with_a_setting_that_keeps_imports_only_import_type_loads_nothing(self):
        # verbatimModuleSyntax, preserveValueImports, importsNotUsedAsValues: a compiler then keeps an import it
        # does not see used, and writes ``import { type A }`` out without its names: the module still loads.
        files = {"package.json": "{}\n", "src/types.ts": "export interface Options { a: number }\n",
                 "src/uses.ts": "import { Options } from './types'\nimport { type Options as O } from './types'\n"
                                "import type { Options as P } from './types'\nexport type { Options as Q } from './types'\n"
                                "export { type Options as R } from './types'\n",
                 "tsconfig.base.json": '{"compilerOptions": {"importsNotUsedAsValues": "preserve"}}\n'}
        for settings, expected in (('{"compilerOptions": {}}', [True, True, True, True, True]),
                                   ('{"compilerOptions": {"verbatimModuleSyntax": true}}', [False, False, True, True, False]),
                                   ('{"compilerOptions": {"preserveValueImports": true}}', [False, False, True, True, False]),
                                   ('{"compilerOptions": {"importsNotUsedAsValues": "error"}}', [False, False, True, True, False]),
                                   ('{"compilerOptions": {"importsNotUsedAsValues": "remove"}}', [True, True, True, True, True]),
                                   ('{"extends": "./tsconfig.base"}', [False, False, True, True, False])):
            with self.subTest(settings=settings):
                root = tree(self, {**files, "tsconfig.json": settings + "\n"})
                found = es_imports.table(root, {*files, "tsconfig.json"}, ["src/uses.ts"])
                self.assertEqual([row["type_only"] for row in found["rows"]], expected)

    def test_what_a_file_exports_a_name_as(self):
        made = es_imports.Tree(self.root, set(TYPES))
        asked = [("src/types.ts", "Options"), ("src/types.ts", "Box"), ("src/types.ts", "Merged"), ("src/types.ts", "Both"),
                 ("src/types.ts", "default"), ("src/types.ts", "Nothing"), ("src/barrel.ts", "Opts"), ("src/barrel.ts", "Box"),
                 ("src/barrel.ts", "Kind"), ("src/barrel.ts", "Extra"), ("src/barrel.ts", "helper"), ("src/barrel.ts", "Nothing"),
                 ("src/open.ts", "Open"), ("src/external.ts", "Thing"), ("src/external.ts", "Unknown"), ("src/a.ts", "Loop"),
                 ("src/data.json", "name")]
        self.assertEqual([made.kind(path, name) for path, name in asked],
                         ["type", "value", "value", "value", "value", "absent", "type", "value",
                          "type", "type", "value", "absent", None, None, None, None, None])

    def test_a_file_that_takes_only_types_needs_nothing_at_run_time(self):
        plan = {"inventory": {name: {} for name in TYPES}}
        self.assertEqual(es_imports.runtime_needs(self.root, plan, ["src/only.ts"], set(TYPES)), (set(), []))
        self.assertEqual(es_imports.runtime_needs(self.root, plan, ["src/uses.js"], set(TYPES)), ({"src/types.ts"}, []))


# A project that names its own files by the names it gives them.
ALIASES = {
    "package.json": json.dumps({
        "name": "@acme/app", "main": "src/index.ts", "workspaces": ["packages/*"],
        "dependencies": {"zod": "^3", "@acme/ui": "workspace:*"}, "devDependencies": {"@types/estree": "^1"},
        "imports": {"#internal/*": "./src/internal/*.js", "#config": {"default": "./src/config.ts"},
                    "#db": {"browser": "./src/db-browser.ts", "default": "./src/db-node.ts"}}}),
    "tsconfig.json": '{\n  // what the project calls its own files\n  "compilerOptions": {\n    "baseUrl": ".",\n'
                     '    "paths": {"@/*": ["src/*"], "~lib": ["src/lib/index.ts"], "@gen/*": ["generated/*"],},\n'
                     '  }, /* and no more */\n}\n',
    "src/index.ts": "export const app = 1\n",
    "src/lib/index.ts": "export default 1\n",
    "src/util.ts": "export default 1\n",
    "src/config.ts": "export default 1\n",
    "src/internal/secret.ts": "export default 1\n",
    "src/db-browser.ts": "export default 1\n",
    "src/db-node.ts": "export default 1\n",
    "packages/ui/package.json": json.dumps({"name": "@acme/ui", "exports": {
        ".": {"types": "./dist/index.d.ts", "import": "./src/index.ts", "require": "./src/index.cts"},
        "./button": "./src/button.ts", "./icons/*": "./src/icons/*.ts"}}),
    "packages/ui/src/index.ts": "export default 1\n",
    "packages/ui/src/index.cts": "module.exports = 1\n",
    "packages/ui/src/button.ts": "export default 1\n",
    "packages/ui/src/icons/star.ts": "export default 1\n",
    "packages/core/package.json": json.dumps({"name": "@acme/core", "main": "lib/main.js"}),
    "packages/core/lib/main.ts": "export default 1\n",
    "packages/core/extra.ts": "export default 1\n",
    "packages/built/package.json": json.dumps({"name": "@acme/built", "main": "dist/index.js"}),
    "packages/built/src/index.ts": "export default 1\n",
    "packages/plain/package.json": json.dumps({"name": "plain"}),
    "packages/plain/index.ts": "export default 1\n",
    "src/app.ts": "import a from '@/util'\n"               # 1: a path of tsconfig.json with a star
                  "import b from '~lib'\n"                 # 2: a path of tsconfig.json as it is written
                  "import c from '@acme/app'\n"            # 3: the package's own name, by main
                  "import d from '@acme/ui'\n"             # 4: a workspace, by every condition of exports that is a file here
                  "import e from '@acme/ui/button'\n"      # 5: a path below it, by exports
                  "import f from '@acme/ui/icons/star'\n"  # 6: by a pattern of exports
                  "import g from '@acme/core'\n"           # 7: by main, .js written for .ts
                  "import h from '@acme/core/extra'\n"     # 8: no exports: the file at that path of the package
                  "import i from 'plain'\n"                # 9: no entry named: the package's index file
                  "import j from '#internal/secret'\n"     # 10: imports of the package.json, a pattern
                  "import k from '#config'\n"              # 11: imports of the package.json, a condition
                  "import l from 'src/util'\n"             # 12: a path from baseUrl
                  "import z from 'zod'\n"                  # 13: a dependency
                  "import fs from 'node:fs'\n"             # 14: the runtime's
                  "import p from 'path'\n"                 # 15: the runtime's without node:
                  "import db from '#db'\n"                 # 16: imports with conditions: every file one of them names
                  "import { Node } from 'estree'\n"        # 17: a package of which the project lists the types
                  "import x from 'https://esm.sh/x'\n",    # 18: a name with a scheme
    "src/marks/path.ts": "import x from '@/missing'\n",
    "src/marks/built.ts": "import x from '@acme/built'\n",
    "src/marks/hash.ts": "import x from '#nothing'\n",
    "src/marks/tilde.ts": "import x from '~/thing'\n",
    "src/marks/covered.ts": "import x from '@gen/api'\n",
    "src/marks/below.ts": "import x from '@acme/ui/unknown'\n",
    "src/marks/bare.ts": "import y from 'left-pad'\n",
    "src/marks/lib.ts": "import c from 'components/c'\n",
    "src/clean.ts": "import x from 'zod/v4'\nimport type T from '@/missing-types'\nimport w from './gone'\nimport os from 'os'\n",
}


class ProjectNamesTests(unittest.TestCase):
    def setUp(self):
        self.root = tree(self, ALIASES)
        self.found = es_imports.table(self.root, set(ALIASES), ALIASES)

    def test_a_name_the_project_gives_its_own_files_leads_to_the_file(self):
        # Before: every specifier that is no path was a package, and a project that imports its own files by
        # a name (a workspace, a path of its tsconfig.json) had a table with holes that nothing marked.
        named = {row["line"]: (row["module"], row["local_targets"], row["local"])
                 for row in self.found["rows"] if row["path"] == "src/app.ts"}
        self.assertEqual(named, {
            1: ("@/util", ["src/util.ts"], True), 2: ("~lib", ["src/lib/index.ts"], True),
            3: ("@acme/app", ["src/index.ts"], True),
            4: ("@acme/ui", ["packages/ui/src/index.ts", "packages/ui/src/index.cts"], True),
            5: ("@acme/ui/button", ["packages/ui/src/button.ts"], True),
            6: ("@acme/ui/icons/star", ["packages/ui/src/icons/star.ts"], True),
            7: ("@acme/core", ["packages/core/lib/main.ts"], True), 8: ("@acme/core/extra", ["packages/core/extra.ts"], True),
            9: ("plain", ["packages/plain/index.ts"], True), 10: ("#internal/secret", ["src/internal/secret.ts"], True),
            11: ("#config", ["src/config.ts"], True), 12: ("src/util", ["src/util.ts"], True),
            13: ("zod", [], False), 14: ("node:fs", [], False), 15: ("path", [], False),
            16: ("#db", ["src/db-browser.ts", "src/db-node.ts"], True), 17: ("estree", [], False),
            18: ("https://esm.sh/x", [], False)})

    def test_a_name_of_the_projects_that_leads_to_no_file_marks_its_importer(self):
        # A path of tsconfig.json without its file, a workspace whose entry a build makes, a path below a
        # workspace that its exports do not name, and every other bare name that no package.json of the project
        # lists and Node has not: what resolves it (a bundler's alias, a configuration that is not read) is not
        # known here. Before, such a name was a package, and its importer was read as importing nothing more.
        self.assertEqual(self.found["undecided"], {
            "src/marks/path.ts": "alias", "src/marks/built.ts": "alias", "src/marks/hash.ts": "alias",
            "src/marks/tilde.ts": "alias", "src/marks/covered.ts": "alias", "src/marks/below.ts": "alias",
            "src/marks/bare.ts": "alias", "src/marks/lib.ts": "alias"})
        # Not marked: a name a package.json lists as a dependency (also a path below it), a module of Node, an
        # import of types, a path without a file.
        self.assertEqual([(row["module"], row["local"], row["local_targets"]) for row in self.found["rows"]
                          if row["path"] == "src/clean.ts"],
                         [("zod/v4", False, []), ("@/missing-types", True, []), ("./gone", True, []), ("os", False, [])])
        # Such a file is among what the run-time question could not say.
        plan = {"inventory": {name: {} for name in ALIASES if es_imports.reads(name)}}
        self.assertEqual(es_imports.runtime_needs(self.root, plan, ["src/app.ts", "src/marks/built.ts"], set(plan["inventory"])),
                         ({name for row in self.found["rows"] if row["path"] == "src/app.ts" for name in row["local_targets"]},
                          ["src/marks/built.ts"]))

    def test_a_name_that_is_a_file_of_the_project_and_a_package_is_ambiguous(self):
        # Before: a name a lock file names was a package and nothing else. With baseUrl "src", imports of
        # utils/format and config (files of the project) beside a lock file that names packages utils and config
        # led to no file and marked nothing: the importer "imports nothing", and its code could be left out.
        files = {"package.json": json.dumps({"name": "library", "dependencies": {"express": "^4", "listed": "^1"}}),
                 "tsconfig.json": '{"compilerOptions": {"baseUrl": "src", "paths": {"vendor": ["../vendor/index.ts"]}}}\n',
                 "src/app.ts": "import { format } from 'utils/format'\nimport config from 'config'\n",
                 "src/own.ts": "import thing from 'local/thing'\nimport express from 'express'\n",
                 "src/declared.ts": "import listed from 'listed'\n",
                 "src/builtin.ts": "import path from 'path'\n",
                 "src/aliased.ts": "import vendor from 'vendor'\n",
                 "src/typed.ts": "import type { Config } from 'config'\n",
                 "src/utils/format.ts": "export const format = 1\n", "src/config.ts": "export default 1\n",
                 "src/local/thing.ts": "export default 1\n", "src/listed/index.ts": "export default 1\n",
                 "src/path.ts": "export default 1\n", "vendor/index.ts": "export default 1\n"}
        lock = json.dumps({"lockfileVersion": 3, "packages": {"": {}, "node_modules/express": {}, "node_modules/utils": {},
                                                              "node_modules/express/node_modules/config": {},
                                                              "node_modules/vendor": {}}})

        def rows(files, names):
            found = es_imports.table(tree(self, files), set(files), names)
            return [(row["path"], row["module"], row["local_targets"]) for row in found["rows"]], found["undecided"]

        # Without a lock file the two names are no package: each is the file baseUrl gives, as before.
        self.assertEqual(rows(files, ["src/app.ts"]), ([("src/app.ts", "utils/format", ["src/utils/format.ts"]),
                                                        ("src/app.ts", "config", ["src/config.ts"])], {}))
        # With one that names them, each is a file of the project and a package: no file is named, and the
        # importer may import more.
        locked = {**files, "package-lock.json": lock}
        self.assertEqual(rows(locked, ["src/app.ts"]), ([("src/app.ts", "utils/format", []), ("src/app.ts", "config", [])],
                                                        {"src/app.ts": "alias"}))
        plan = {"inventory": {name: {} for name in locked if name.endswith(".ts")}}
        self.assertEqual(es_imports.runtime_needs(tree(self, locked), plan, ["src/app.ts"], set(plan["inventory"])),
                         (set(), ["src/app.ts"]))
        # So is a name a package.json lists, a module of Node, and a name a paths entry gives a file for.
        self.assertEqual(rows(locked, ["src/declared.ts", "src/builtin.ts", "src/aliased.ts"]), (
            [("src/aliased.ts", "vendor", []), ("src/builtin.ts", "path", []), ("src/declared.ts", "listed", [])],
            {"src/aliased.ts": "alias", "src/builtin.ts": "alias", "src/declared.ts": "alias"}))
        # A file of the project that is no package is an edge, a package that is no file a package, and an
        # import of types marks nothing.
        self.assertEqual(rows(locked, ["src/own.ts", "src/typed.ts"]), (
            [("src/own.ts", "local/thing", ["src/local/thing.ts"]), ("src/own.ts", "express", []), ("src/typed.ts", "config", [])],
            {}))
        made = es_imports.Project(tree(self, locked), set(locked))
        self.assertEqual([made.ambiguous(name) for name in ("config", "utils/format", "local/thing", "express", "path", "vendor",
                                                            "library", "./config", "#config")],
                         [True, True, False, False, True, True, False, False, False])

    def test_a_package_that_a_lock_file_names_is_a_package_though_no_package_json_lists_it(self):
        # Before: only what a package.json lists was a package. A test file that imports a package which comes
        # with another (@jest/globals with jest) was marked as one that may import more, and the settle then
        # kept everything for such a project.
        files = {"package.json": json.dumps({"name": "library", "devDependencies": {"jest": "^29"}}),
                 "tests/known.test.ts": "import { test } from '@jest/globals'\nimport plain from 'pretty-format/build'\n",
                 "tests/unknown.test.ts": "import pad from 'left-pad'\n",
                 "packages/ui/package.json": '{"name": "ui"}\n'}
        locks = {
            "package-lock.json": json.dumps({"lockfileVersion": 3, "packages": {
                "": {"name": "library"}, "node_modules/jest": {"version": "29.7.0"},
                "node_modules/jest/node_modules/@jest/globals": {"version": "29.7.0"},
                "node_modules/pretty-format": {"version": "29.7.0"}, "packages/ui": {"link": True}}}),
            # the older format: dependencies below dependencies, and what each requires
            "npm-shrinkwrap.json": json.dumps({"lockfileVersion": 1, "dependencies": {"jest": {
                "version": "29.7.0", "requires": {"pretty-format": "^29.7.0"},
                "dependencies": {"@jest/globals": {"version": "29.7.0"}}}}}),
            "pnpm-lock.yaml": "lockfileVersion: '9.0'\n\nimporters:\n\n  .:\n    devDependencies:\n      jest:\n"
                              "        specifier: ^29\n        version: 29.7.0\n\npackages:\n\n"
                              "  '@jest/globals@29.7.0':\n    resolution: {integrity: sha512-x}\n\n"
                              "  /pretty-format/29.7.0_react@18.0.0:\n    resolution: {integrity: sha512-y}\n\n"
                              "snapshots:\n\n  jest@29.7.0(@types/node@20.0.0):\n    dependencies:\n      left-pad: 1.0.0\n",
            "yarn.lock": '# yarn lockfile v1\n\n\n__metadata:\n  version: 8\n\n'
                         '"@jest/globals@^29.7.0", "@jest/globals@npm:^29.0.0":\n  version "29.7.0"\n  dependencies:\n'
                         '    left-pad "^1.0.0"\n\npretty-format@^29.7.0:\n  version "29.7.0"\n',
            "packages/ui/yarn.lock": '"@jest/globals@^29.7.0":\n  version "29.7.0"\npretty-format@^29.7.0:\n  version "29.7.0"\n',
        }
        for lock, text in locks.items():
            with self.subTest(lock=lock):
                every = {**files, lock: text}
                found = es_imports.table(tree(self, every), set(every), ["tests/known.test.ts", "tests/unknown.test.ts"])
                # The package the lock file names marks nothing; a name nothing of the project knows still does
                # (left-pad stands in two of the lock files as what a package depends on, not as an entry).
                self.assertEqual(found["undecided"], {"tests/unknown.test.ts": "alias"})
                self.assertEqual([row["local"] for row in found["rows"]], [False, False, True])
        # A project without a lock file knows only what its package.json files list.
        found = es_imports.table(tree(self, files), set(files), ["tests/known.test.ts", "tests/unknown.test.ts"])
        self.assertEqual(found["undecided"], {"tests/known.test.ts": "alias", "tests/unknown.test.ts": "alias"})
        # And a lock file is not read where every bare name is listed.
        listed = {**files, "package-lock.json": locks["package-lock.json"], "tests/listed.test.ts": "import jest from 'jest'\n"}
        with patch.object(es_imports, "_locked", side_effect=AssertionError("read")):
            self.assertEqual(es_imports.table(tree(self, listed), set(listed), ["tests/listed.test.ts"])["undecided"], {})

    def test_the_packages_a_lock_file_names(self):
        self.assertEqual([es_imports._locked_package(key) for key in (
            "@jest/globals@29.7.0", "/@jest/globals/29.7.0", "'@scope/name@1.0.0(react@18.2.0)(@types/node@20.0.0)'",
            "name@1.2.3", "/name/1.2.3_peer@2.0.0", '"name@npm:^1.0.0"', "name@workspace:.", "__metadata", "", "a b@1")],
            ["@jest/globals", "@jest/globals", "@scope/name", "name", "name", "name", "name", "__metadata", None, None])
        self.assertEqual(es_imports._locked("yarn.lock", "__metadata:\n  version: 8\n\nname@^1:\n  version: 1.0.0\n"), {"name"})
        self.assertEqual(es_imports._locked("pnpm-lock.yaml", "importers:\n  .:\n    x: 1\npackages:\n  /a/1.0.0:\n    dev: true\n"),
                         {"a"})
        self.assertEqual(es_imports._locked("package-lock.json", "not json"), set())

    def test_what_the_roots_tsconfig_extends_by_a_relative_path_is_followed(self):
        # Before: only the file at the root was read, so the paths of a tsconfig.base.json (where a monorepo
        # keeps them) gave no edge, and the importer was not marked either.
        files = {"package.json": "{}\n",
                 "tsconfig.json": '{"extends": "./tsconfig.base", "compilerOptions": {"strict": true}}\n',
                 "tsconfig.base.json": '{"extends": ["./configs/far.json", "./configs/near.json"],\n'
                                       ' "compilerOptions": {"baseUrl": "."}}\n',
                 # paths are read from the baseUrl the chain states, whatever file has them; of a list the later
                 # entry is before the earlier, and what a file extends is behind it
                 "configs/far.json": '{"compilerOptions": {"paths": {"@far/*": ["src/*"]}}}\n',
                 "configs/near.json": '{"extends": "./deep.json", "compilerOptions": {"paths": {"@app/*": ["src/*"]}}}\n',
                 "configs/deep.json": '{"compilerOptions": {"paths": {"@deep/*": ["src/*"]}, "verbatimModuleSyntax": true}}\n',
                 "web/tsconfig.json": '{"compilerOptions": {"paths": {"@web/*": ["./src/*"]}}}\n',
                 "src/a.ts": "import b from '@app/b'\nimport c from '@web/c'\nimport d from '@far/b'\n", "src/b.ts": "export default 1\n",
                 "web/src/c.ts": "export default 1\n"}
        root = tree(self, files)
        found = es_imports.table(root, set(files), ["src/a.ts"])
        # @app from the file that states paths first; @web is of a tsconfig.json that is not the root's, and
        # @far of a file whose paths another one overrides: no edge, and the importer may import more.
        self.assertEqual(([row["local_targets"] for row in found["rows"]], found["undecided"]),
                         ([["src/b.ts"], [], []], {"src/a.ts": "alias"}))
        made = es_imports.Project(root, set(files))
        self.assertEqual((made.base, made.paths, made.keeps_imports), ("", [("@app/", "", True, ["src/*"])], True))
        # Without a baseUrl a path is read from the directory of the file that has it; a file that extends a
        # package has that package's settings unread, and a circle of files ends.
        files = {"package.json": "{}\n", "tsconfig.json": '{"extends": "./configs/paths.json"}\n',
                 "configs/paths.json": '{"extends": ["@tsconfig/node20/tsconfig.json", "../tsconfig.json"],\n'
                                       ' "compilerOptions": {"paths": {"@lib/*": ["../lib/*"]}}}\n',
                 "src/a.ts": "import b from '@lib/b'\nimport c from '@base/c'\n", "lib/b.ts": "export default 1\n"}
        found = es_imports.table(tree(self, files), set(files), ["src/a.ts"])
        self.assertEqual(([row["local_targets"] for row in found["rows"]], found["undecided"]),
                         ([["lib/b.ts"], []], {"src/a.ts": "alias"}))

    def test_a_plan_carries_the_edges_a_name_of_the_projects_gives(self):
        manifest = {"schema_version": 1, "name": "App", "goal": "Keep it", "capabilities": [
            {"id": "app", "label": "App", "required": True, "paths": ["src"]},
            {"id": "packages", "label": "Packages", "parent": "app", "paths": ["packages"]}]}
        table = plan_capabilities(self.root, manifest)["file_imports"]
        self.assertEqual(table["src/app.ts"], sorted({
            "src/util.ts", "src/lib/index.ts", "src/index.ts", "packages/ui/src/index.ts", "packages/ui/src/index.cts",
            "packages/ui/src/button.ts", "packages/ui/src/icons/star.ts", "packages/core/lib/main.ts",
            "packages/core/extra.ts", "packages/plain/index.ts", "src/internal/secret.ts", "src/config.ts",
            "src/db-browser.ts", "src/db-node.ts"}))


# A workspace whose package.json names its files under conditions, as a package of React's does.
CONDITIONS = {
    "package.json": json.dumps({"name": "root", "private": True, "workspaces": ["packages/*"],
                                "imports": {"#shim": {"react-server": "./shim.server.js", "default": "./shim.js"},
                                            "#loaded": {"import": "./shim.js", "require": "./shim.cjs"}}}),
    "shim.js": "export default 1\n", "shim.server.js": "export default 1\n", "shim.cjs": "module.exports = 1\n",
    "packages/lib/package.json": json.dumps({"name": "lib", "exports": {
        ".": {"react-server": "./lib.react-server.js", "default": "./index.js"},
        "./server": {"react-server": "./server.react-server.js", "workerd": "./server.edge.js", "bun": "./server.bun.js",
                     "worker": "./server.browser.js", "node": "./server.node.js", "edge-light": "./server.edge.js",
                     "browser": "./server.browser.js", "default": "./server.node.js"},
        "./both": {"import": "./both.mjs", "require": "./both.cjs", "default": "./both.js"},
        "./first": {"default": "./first.js", "node": "./late.js"},
        "./nested": {"node": {"import": "./nested.mjs", "require": "./nested.cjs"}, "default": "./nested.js"},
        "./deep": {"react-server": {"default": "./deep.server.js"}, "development": {"worker": "./deep.worker.js"},
                   "default": "./deep.js"},
        "./only": {"react-server": "./only.js"},
        "./blocked": {"require": None, "default": "./blocked.js"},
        "./listed": [{"deno": "./listed.deno.js"}, "./listed.js", "./listed.other.js"],
        "./pattern/*": {"react-server": "./pattern/*.server.js", "default": "./pattern/*.js"}}}),
    **{"packages/lib/" + name: "export default 1\n" for name in (
        "lib.react-server.js", "index.js", "server.react-server.js", "server.edge.js", "server.bun.js", "server.browser.js",
        "server.node.js", "both.mjs", "both.cjs", "both.js", "first.js", "late.js", "nested.mjs", "nested.cjs", "nested.js",
        "deep.server.js", "deep.worker.js", "deep.js", "only.js", "blocked.js", "listed.deno.js", "listed.js",
        "listed.other.js", "pattern/a.js", "pattern/a.server.js")},
    "src/app.js": "import a from 'lib'\n"              # 1
                  "import b from 'lib/server'\n"       # 2
                  "import c from 'lib/both'\n"         # 3
                  "const d = require('lib/both')\n"    # 4
                  "export * from 'lib/first'\n"        # 5
                  "import('lib/nested')\n"             # 6
                  "const e = require('lib/nested')\n"  # 7
                  "import f from 'lib/deep'\n"         # 8
                  "const g = require('lib/blocked')\n" # 9
                  "import h from 'lib/listed'\n"       # 10
                  "import i from 'lib/pattern/a'\n"    # 11
                  "import j from '#shim'\n"            # 12
                  "const k = require('#loaded')\n",    # 13
    "src/only.js": "import k from 'lib/only'\n",
}


class ConditionsTests(unittest.TestCase):
    def test_a_condition_that_only_a_run_which_asks_for_it_has_on_names_no_answer(self):
        # Before: every file that a condition of an ``exports`` entry names was an answer, so an import of a
        # package whose entry reads {"react-server": "./lib.react-server.js", "default": "./index.js"} was an
        # import of both files. No run has ``react-server`` on unless it is asked to: where the capability of
        # that file was removed, the scope check found uses of removed code in every kept file that imports
        # the package, which are none.
        found = es_imports.table(tree(self, CONDITIONS), set(CONDITIONS), CONDITIONS)
        named = {row["line"]: (row["module"], [name.removeprefix("packages/lib/") for name in row["local_targets"]])
                 for row in found["rows"] if row["path"] == "src/app.js"}
        self.assertEqual(named, {
            1: ("lib", ["index.js"]),
            # What one of the usual ways to run has on by itself is an answer, and the search goes on behind
            # it: Node takes ``node``, Jest with a browser's environment takes ``browser``.
            2: ("lib/server", ["server.node.js", "server.browser.js"]),
            # A module is loaded by ``import`` or by ``require``, and the one it is loaded by ends the search.
            # An ``import`` may be either (a compiler turns it into a ``require`` under Jest); a ``require()``
            # is one.
            3: ("lib/both", ["both.mjs", "both.cjs"]), 4: ("lib/both", ["both.cjs"]),
            # ``default`` ends the search where it stands: what is written after it is never reached.
            5: ("lib/first", ["first.js"]),
            # Conditions inside a condition that may be on: its answer, and then what stands behind it.
            6: ("lib/nested", ["nested.mjs", "nested.js", "nested.cjs"]), 7: ("lib/nested", ["nested.cjs", "nested.js"]),
            # Inside one that is passed over nothing counts, and one that leads nowhere ends no search.
            8: ("lib/deep", ["deep.js"]),
            # ``null`` leads nowhere and ends no search: the side that names more.
            9: ("lib/blocked", ["blocked.js"]),
            # Of a list every item may be the answer.
            10: ("lib/listed", ["listed.js", "listed.other.js"]),
            11: ("lib/pattern/a", ["pattern/a.js"]),
            # The names a package.json gives its own files are read the same way.
            12: ("#shim", ["shim.js"]), 13: ("#loaded", ["shim.cjs"])})
        self.assertEqual(found["undecided"], {"src/only.js": "alias"})  # an entry that only such a condition names
        # The scope baseline asks with the import's form too, and so does a caller that does not know it.
        project = es_imports.Project(tree(self, CONDITIONS), set(CONDITIONS))
        self.assertEqual(project.resolve("lib/both", "src/app.js", "require"), ["packages/lib/both.cjs"])
        self.assertEqual(project.resolve("lib/both", "src/app.js"), ["packages/lib/both.mjs", "packages/lib/both.cjs"])
        self.assertEqual(project.resolve("lib", "src/app.js"), ["packages/lib/index.js"])


class DiscoveryTests(unittest.TestCase):
    def test_a_discovery_lists_the_imports_of_typescript_files_and_what_is_not_settled(self):
        # Before: a host was given no import of a TypeScript project to map its capabilities by.
        root = tree(self, {**FILES, "src/loads.ts": "export const load = (name: string) => require(name)\n",
                           "tools/build.py": "import tools.helper\n", "tools/helper.py": "VALUE = 1\n"})
        found = discover_capabilities(root)
        imports = found["static_evidence"]["imports"]
        self.assertEqual([(row["path"], row["module"], row["local_targets"]) for row in imports if row["path"] == "tools/build.py"],
                         [("tools/build.py", "tools.helper", ["tools/helper.py"])])  # Python's rows as they were, first
        self.assertEqual(imports[0]["path"], "tools/build.py")
        self.assertIn({"path": "src/util.ts", "line": 1, "end_line": 1, "module": "./setup", "how": "static", "form": "module",
                       "type_only": False, "inside": False, "local": True, "local_targets": ["src/setup.ts"]}, imports)
        risks = [(item["path"], item["kind"], item.get("module"), item.get("why")) for item in found["import_risks"]]
        self.assertEqual(risks, [("src/core.ts", "unresolved_local_import", "./gone", None),
                                 ("src/loads.ts", "may_import_more", None, "computed")])
        self.assertTrue(all(item["review_required"] for item in found["import_risks"]))

    def test_a_discovery_of_a_python_project_is_what_it_was_and_the_reader_is_never_asked(self):
        root = tree(self, {"pkg/__init__.py": "from .zeta import last\n", "pkg/zeta.py": "from missing import gone\n",
                           "core.py": "from . import nothing\nimport pkg\n"})
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            found = discover_capabilities(root)
        self.assertEqual([sorted(row) for row in found["static_evidence"]["imports"]],
                         [["level", "line", "local", "local_targets", "module", "names", "path", "resolved_module"],
                          ["level", "line", "local", "local_targets", "module", "path", "resolved_module"],
                          ["level", "line", "local", "local_targets", "module", "names", "path", "resolved_module"],
                          ["level", "line", "local", "local_targets", "module", "names", "path", "resolved_module"]])
        self.assertEqual([item["kind"] for item in found["import_risks"]], ["unresolved_local_import"])
        self.assertFalse(any("TypeScript" in line for line in found["limitations"]))

    def test_the_limitations_say_which_files_are_read_for_their_imports_and_which_are_only_inventoried(self):
        # Before: "Non-Python source is inventoried only; no semantic analysis: .js, .ts", for files whose
        # imports the same discovery listed.
        root = tree(self, {**PackageTests.FILES, "web/src/view.js": "import { part } from './part'\n",
                           "tools/run.go": "package main\n"})
        limitations = discover_capabilities(root)["limitations"]
        self.assertIn("TypeScript and JavaScript source of a Node package (a package.json above it) is read for its "
                      "imports alone (static_evidence.imports, import_risks); no symbol, registration or entrypoint "
                      "of it is found: .js, .ts", limitations)
        # A script a Python package serves is not read (no package.json above it), and Go is not either.
        self.assertIn("Non-Python source is inventoried only; no semantic analysis: .go, .js", limitations)


class PackageTests(unittest.TestCase):
    """Which files are source of a Node project: those a package.json stands above."""

    FILES = {"pkg/__init__.py": "from . import core\n", "pkg/core.py": "VALUE = 1\n",
             "pkg/static/app.js": 'import { draw } from "./lib.js"\nexport const load = (name) => require(name)\n',
             "pkg/static/lib.js": "export const draw = () => 1\n",
             "web/package.json": '{"name": "web"}\n', "web/src/main.ts": "import { part } from './part'\n",
             "web/src/part.ts": "export const part = 1\n"}
    MANIFEST = {"schema_version": 1, "name": "Package", "goal": "Keep it", "capabilities": [
        {"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"]},
        {"id": "static", "label": "Scripts", "parent": "core", "paths": ["pkg/static"]},
        {"id": "web", "label": "Web", "parent": "core", "paths": ["web/src"]}]}

    def test_a_file_is_of_a_package_where_a_package_json_stands_above_it(self):
        files = set(self.FILES)
        self.assertEqual([es_imports.in_package(name, files) for name in ("pkg/static/app.js", "web/src/main.ts", "web/package.json",
                                                                         "web.ts", "pkg/core.py")],
                         [False, True, True, False, False])
        self.assertTrue(es_imports.in_package("pkg/static/app.js", files | {"package.json"}))
        self.assertEqual(es_imports.package_sources(sorted(files), files), ["web/src/main.ts", "web/src/part.ts"])

    def test_a_script_of_a_python_project_is_not_read_and_the_project_gets_what_it_got(self):
        # After the first half every .js file of an inventory was read: a Python package that serves scripts
        # to a browser got rows for them, and a script with a computed require made it one that may import more.
        files = {name: text for name, text in self.FILES.items() if not name.startswith("web/")}
        root = tree(self, files)
        manifest = {**self.MANIFEST, "capabilities": self.MANIFEST["capabilities"][:2]}
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            plan = plan_capabilities(root, manifest)
            found = discover_capabilities(root)
            needs = es_imports.runtime_needs(root, plan, sorted(files), set(files))
        self.assertEqual(plan["file_imports"], {"pkg/__init__.py": ["pkg/core.py"]})
        self.assertEqual(({row["path"] for row in found["static_evidence"]["imports"]}, found["import_risks"]),
                         ({"pkg/__init__.py"}, []))
        self.assertEqual(needs, untested.static_needs(root, plan, sorted(files), set(files)))

    def test_beside_it_the_files_of_a_package_are_read(self):
        root = tree(self, self.FILES)
        plan = plan_capabilities(root, self.MANIFEST)
        self.assertEqual(plan["file_imports"], {"pkg/__init__.py": ["pkg/core.py"], "web/src/main.ts": ["web/src/part.ts"]})
        self.assertEqual(es_imports.runtime_needs(root, plan, ["web/src/main.ts", "pkg/static/app.js"], set(self.FILES)),
                         ({"web/src/part.ts"}, []))
        # The reader itself reads whatever it is given: the question is asked by who reads for a project.
        self.assertEqual(es_imports.table(root, set(self.FILES), ["pkg/static/app.js"])["undecided"],
                         {"pkg/static/app.js": "computed"})

    def test_a_query_after_a_path_names_the_file_before_it(self):
        # Before: ``./icon.svg?raw`` named no file, and nothing said that the importer needs one.
        files = {"package.json": "{}\n", "src/a.ts": "import text from './icon.svg?raw'\nimport Job from './job?worker'\n"
                                                      "import gone from './gone?url'\n",
                 "src/icon.svg": "<svg/>\n", "src/job.ts": "export default 1\n"}
        found = es_imports.table(tree(self, files), set(files), ["src/a.ts"])
        self.assertEqual([(row["module"], row["local_targets"]) for row in found["rows"]],
                         [("./icon.svg?raw", ["src/icon.svg"]), ("./job?worker", ["src/job.ts"]), ("./gone?url", [])])


class CheckMappingTests(unittest.TestCase):
    """What the freeze's validity step says of a check's mapping, by what its test files import."""

    FILES = {**FILES,
             "src/render.test.ts": "import { test, expect } from 'vitest'\nimport { render } from './render'\n"
                                   "import type { Options } from './types'\ntest('renders', () => { expect(render()).toBe(1) })\n",
             "src/extra.test.ts": "import { test, expect } from 'vitest'\ntest('nothing of it', () => { expect(1).toBe(1) })\n",
             "tools/build.py": "VALUE = 1\n", "tests/test_build.py": "from tools import build\n\n\ndef test_value():\n    assert build.VALUE\n"}
    MANIFEST = {**MANIFEST,
                "capabilities": [*MANIFEST["capabilities"], {"id": "tools", "label": "Tools", "parent": "core", "paths": ["tools"]}],
                "checks": [
                    {"name": "core-test", "capabilities": ["core"], "argv": ["npx", "vitest", "run", "src/core.test.ts"], "compare": "exit"},
                    {"name": "render-test", "capabilities": ["render"], "argv": ["npx", "vitest", "run", "src/render.test.ts"],
                     "compare": "exit"},
                    {"name": "extra-test", "capabilities": ["extra"], "argv": ["npx", "vitest", "run", "src/extra.test.ts"],
                     "compare": "exit"},
                    {"name": "tools-test", "capabilities": ["tools"], "argv": ["python", "-m", "pytest", "tests/test_build.py"],
                     "compare": "exit"}]}

    def evidence(self, files):
        from nanolize.leaf_assignment import static_evidence
        root = tree(self, files)
        plan = plan_capabilities(root, self.MANIFEST, excluded=[])
        checks = {item["name"]: item for item in plan["manifest"]["checks"]}
        return static_evidence(root, plan, checks, {"provenance_ref": None}, {"core", "render", "extra", "tools"})

    def test_a_check_whose_typescript_test_imports_its_leafs_module_has_static_evidence(self):
        # Before: only Python test files were read, so every check of a Node test runner was told
        # mapping_without_static_evidence ("No test source imports these leaves' modules.") and had no
        # static_capabilities, though its test file imports the module.
        info, issues = self.evidence(self.FILES)
        self.assertEqual({name: item["static_capabilities"] for name, item in info.items()},
                         {"core-test": ["core"], "render-test": ["core", "render"], "extra-test": [], "tools-test": ["tools"]})
        said = {(issue["check"], issue["code"]): issue["capabilities"] for issue in issues}
        # The note is given where the table finds no import of the leaf's modules, and nowhere else.
        self.assertEqual({check for check, code in said if code == "mapping_without_static_evidence"}, {"extra-test"})
        # A test that imports a module of a leaf its check does not declare is said, as for Python (an import of
        # types counts as one under TYPE_CHECKING does).
        self.assertEqual(said[("render-test", "mapping_omits_imported_capability")], ["core"])
        self.assertNotIn(("core-test", "mapping_omits_imported_capability"), said)

    def test_a_script_without_a_package_json_above_it_is_not_read_and_python_checks_are_as_they_were(self):
        files = {name: text for name, text in self.FILES.items() if name != "package.json"}
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            info, issues = self.evidence(files)
        self.assertEqual({name: item["static_capabilities"] for name, item in info.items()},
                         {"core-test": [], "render-test": [], "extra-test": [], "tools-test": ["tools"]})
        self.assertEqual({issue["check"] for issue in issues if issue["code"] == "mapping_without_static_evidence"},
                         {"core-test", "render-test", "extra-test"})


class RuntimeNeedsTests(unittest.TestCase):
    """Which project files a set of files needs at run time: one question for both ecosystems."""

    def setUp(self):
        self.root = tree(self, {**FILES, "tools/__init__.py": "", "tools/build.py": "from tools import helper\n",
                                "tools/helper.py": "VALUE = 1\n", "src/data.json": "{}\n", "src/data/index.ts": "export {}\n",
                                "src/reads.ts": "import data from './data'\nexport default data\n",
                                "src/loads.ts": "export const load = (name: string) => require(name)\n"})
        self.plan = {"root": str(self.root), "inventory": {name: {} for name in (
            *(name for name in FILES if name.startswith("src/") and ".test." not in name),
            "tools/__init__.py", "tools/build.py", "tools/helper.py", "src/data/index.ts", "src/reads.ts", "src/loads.ts")}}
        self.everything = set(self.plan["inventory"])

    def needs(self, *sources):
        return es_imports.runtime_needs(self.root, self.plan, sources, self.everything)

    def test_a_typescript_file_needs_what_it_loads_and_not_what_it_takes_types_from(self):
        # core.ts: ``import type`` of types.ts is no need; util.ts (one name is a value) and setup.ts are.
        self.assertEqual(self.needs("src/core.ts"), ({"src/util.ts", "src/setup.ts"}, []))
        # A test is no file of the inventory and is read all the same; an ``import()`` in a function counts.
        self.assertEqual(self.needs("src/core.test.ts", "src/render/index.ts"),
                         ({"src/core.ts", "src/index.ts", "src/extra/plugin.ts"}, []))
        self.assertEqual(self.needs("src/ambient.d.ts", "src/types.ts"), (set(), []))
        self.assertEqual(es_imports.runtime_needs(self.root, self.plan, ["src/core.ts"], {"src/setup.ts"})[0], {"src/setup.ts"})

    def test_python_files_are_asked_as_before_and_both_answers_are_one(self):
        python = untested.static_needs(self.root, self.plan, ["tools/build.py"], self.everything)
        self.assertEqual(python, ({"tools/__init__.py", "tools/helper.py"}, []))
        self.assertEqual(self.needs("tools/build.py"), python)
        self.assertEqual(self.needs("tools/build.py", "src/core.ts"),
                         ({"tools/__init__.py", "tools/helper.py", "src/util.ts", "src/setup.ts"}, []))
        self.assertEqual(self.needs("package.json", "src/data.json"), (set(), []))

    def test_a_source_that_may_import_more_is_said_and_never_read_as_needing_nothing(self):
        (self.root / "tools/broken.py").write_text("def (:\n")
        self.assertEqual(self.needs("src/loads.ts", "tools/broken.py", "src/core.ts", "src/absent.ts"),
                         ({"src/util.ts", "src/setup.ts"}, ["tools/broken.py", "src/absent.ts", "src/loads.ts"]))

    def test_a_specifier_names_the_file_the_tree_holds_also_one_that_is_no_source(self):
        # ``./data`` is data.json, which the tree holds and no inventory names: not the directory's index file.
        self.assertEqual(self.needs("src/reads.ts"), (set(), []))
        (self.root / "src/data.json").unlink()
        self.assertEqual(self.needs("src/reads.ts"), ({"src/data/index.ts"}, []))


if __name__ == "__main__":
    unittest.main()
