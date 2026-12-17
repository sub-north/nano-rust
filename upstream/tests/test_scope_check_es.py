# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope check of a TypeScript project: the import table's rows of its files give the findings
that Python's rows give, without a structure index, and beside one the reader adds what the index
has not. A small tree written here; the index is rows written here too. Nothing runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import code_index_fixture as fixture

from nanolize import es_imports, es_modules, scope_check
from nanolize.capabilities import plan_capabilities

FILES = {
    # The barrel: three re-exports, and one import the file makes for itself.
    "src/index.ts": "export * from './core'\n"
                    "export { render } from './render'\n"
                    "export type { Theme } from './theme'\n"
                    "export * from './extras'\n"
                    "import { boot } from './plugins'\n"
                    "boot()\n",
    "src/core.ts": "import type { Theme } from './theme'\n"
                   "import { helper } from './util'\n"
                   "export const core = (theme: Theme) => helper(theme)\n",
    "src/util.ts": "export const helper = (x: unknown) => x\n",
    "src/cli.ts": "import {\n  render,\n} from './render'\n"
                  "import { format } from './fmt'\n"
                  "export const run = () => format(render())\n"
                  "export async function later() {\n  return (await import('./render')).render()\n}\n",
    "src/fmt.ts": "const legacy = require('./legacy.js')\nexport const format = (x: unknown) => legacy(x)\n",
    "src/report/index.ts": "export * as draw from './draw'\nexport { format } from '../fmt'\n",
    "src/report/draw.ts": "export const line = 1\n",
    "src/render.ts": "export const render = () => 1\n",
    "src/theme.ts": "export interface Theme { dark: boolean }\n",
    "src/extras.ts": "export const extra = 1\n",
    "src/plugins.ts": "export const boot = () => 1\n",
    "src/legacy.js": "module.exports = (x) => x\n",
    "package.json": '{"name": "library"}\n',
}
CAPABILITIES = [
    {"id": "core", "label": "Core", "required": True, "paths": ["src/index.ts", "src/core.ts", "src/util.ts"]},
    {"id": "cli", "label": "Command", "parent": "core", "paths": ["src/cli.ts"]},
    {"id": "fmt", "label": "Formatting", "parent": "core", "paths": ["src/fmt.ts"]},
    {"id": "report", "label": "Report", "parent": "core", "paths": ["src/report/index.ts"]},
    {"id": "draw", "label": "Drawing", "parent": "core", "paths": ["src/report/draw.ts"]},
    {"id": "render", "label": "Rendering", "parent": "core", "paths": ["src/render.ts"]},
    {"id": "theme", "label": "Themes", "parent": "core", "paths": ["src/theme.ts"]},
    {"id": "extras", "label": "Extras", "parent": "core", "paths": ["src/extras.ts"]},
    {"id": "plugins", "label": "Plugins", "parent": "core", "paths": ["src/plugins.ts"]},
    {"id": "legacy", "label": "Legacy", "parent": "core", "paths": ["src/legacy.js"]},
]
REMOVED = ["draw", "render", "theme", "extras", "plugins", "legacy"]


def manifest():
    return {"schema_version": 1, "name": "Library", "goal": "Keep what a user asks for",
            "capabilities": json.loads(json.dumps(CAPABILITIES))}


def pair(report, name, source, target):
    return next((item for item in report[name] if (item["source"], item["target"]) == (source, target)), None)


def index_rows():
    """What a structure index holds of two statements of the tree: ``import { render } from './render'`` of
    cli.ts (lines 1 to 3) with the call of what it imports, and the import of types of core.ts."""
    def file(name):
        return ("file", name.rsplit("/", 1)[-1], name, name, "typescript", 1, 9, None)
    nodes = {"cli": file("src/cli.ts"), "render": file("src/render.ts"), "core": file("src/core.ts"),
             "theme": file("src/theme.ts"),
             "render.render": ("function", "render", "render", "src/render.ts", "typescript", 1, 1, "render = () => 1"),
             "theme.Theme": ("interface", "Theme", "Theme", "src/theme.ts", "typescript", 1, 1, "interface Theme"),
             "cli:1": ("import", "./render", "./render", "src/cli.ts", "typescript", 1, 3, "import {\n  render,\n} from './render'"),
             "core:1": ("import", "./theme", "./theme", "src/core.ts", "typescript", 1, 1,
                        "import type { Theme } from './theme'")}
    by = json.dumps({"resolvedBy": "import", "refName": "render"})
    edges = [("cli", "render", "imports", json.dumps({"resolvedBy": "import", "refName": "./render"}), 1),
             ("cli", "render.render", "imports", by, 2), ("cli", "render.render", "calls", by, 5),
             ("core", "theme", "imports", json.dumps({"resolvedBy": "import", "refName": "./theme"}), 1),
             ("core", "theme.Theme", "imports", json.dumps({"resolvedBy": "import", "refName": "Theme"}), 1),
             ("core", "theme.Theme", "references", json.dumps({"resolvedBy": "import", "refName": "Theme"}), 3)]
    return {"nodes": nodes, "edges": edges, "unresolved": []}


class TypeScriptScopeCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-scope-es-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        for name, text in FILES.items():
            (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / name).write_text(text, encoding="utf-8")
        cls.plan = plan_capabilities(cls.root, manifest(), excluded=REMOVED)
        cls.report = scope_check.check_scope(cls.root, cls.plan)

    def test_a_kept_typescript_file_that_uses_a_removed_one_is_the_class_that_blocks(self):
        # Before: without an index the table had no row of a TypeScript file and the check found nothing.
        report = self.report
        self.assertEqual((report["index"], report["sources"]["import_table"]), ("none", {"references": 13}))
        found = pair(report, "kept_uses_removed", "src/cli.ts", "src/render.ts")
        self.assertEqual((found["source_capabilities"], found["target_capabilities"], found["evidence"]),
                         (["cli"], ["render"], ["import_table"]))
        # The statement at its first line, named as Python's is, and the ``import()`` in a function.
        self.assertEqual(found["sites"], [
            {"line": 1, "kind": "imports", "name": "./render import render", "by": "import_table"},
            {"line": 7, "kind": "imports", "name": "./render", "by": "import_table", "whole_module": True}])
        # A ``require`` is a use of the whole module.
        self.assertEqual(pair(report, "kept_uses_removed", "src/fmt.ts", "src/legacy.js")["sites"],
                         [{"line": 1, "kind": "imports", "name": "./legacy.js", "by": "import_table", "whole_module": True}])
        self.assertEqual(report["counts"]["kept_uses_removed"], {"pairs": 3, "guarded_pairs": 1, "sites": 4})
        self.assertEqual(scope_check.public(report)["blocking"], ["kept_uses_removed"])

    def test_an_import_of_types_alone_is_guarded_and_holds_nothing_back(self):
        found = pair(self.report, "kept_uses_removed", "src/core.ts", "src/theme.ts")
        self.assertEqual((found["guarded"], found["sites"]), (True, [
            {"line": 1, "kind": "imports", "name": "./theme import Theme", "by": "import_table", "guarded": "type_checking"}]))
        # The data keeps the word type_checking; the remedy calls the site what it is in such a file.
        said = self.report["remedies"]["kept_uses_removed"]
        self.assertTrue(said.endswith(scope_check.ES_GUARDED_REMEDY))
        self.assertIn("type-only import", said)
        self.assertNotIn("TYPE_CHECKING", said)
        # Beside a guarded finding of a Python file both are said, Python's as it was.
        both = {**self.report, "kept_uses_removed": [*self.report["kept_uses_removed"],
                                                     {"source": "tools/build.py", "target": "tools/gone.py", "guarded": True}]}
        self.assertTrue(scope_check._remedies(both)["kept_uses_removed"].endswith(
            scope_check.GUARDED_REMEDY + " " + scope_check.ES_GUARDED_ALSO))
        # With the unguarded pairs kept, the guarded one alone refuses nothing.
        plan = plan_capabilities(self.root, manifest(), excluded=["theme"])
        report = scope_check.check_scope(self.root, plan)
        self.assertEqual(report["counts"]["kept_uses_removed"], {"pairs": 0, "guarded_pairs": 1, "sites": 0})
        self.assertEqual(scope_check.public(report)["blocking"], [])

    def test_an_index_file_is_read_as_a_packages_init_and_its_own_import_is_a_use(self):
        report = self.report
        # ``export ... from`` in a directory's index file: the barrel's lines, which block nothing.
        self.assertEqual(pair(report, "init_reexports_removed", "src/index.ts", "src/render.ts"),
                         {"source": "src/index.ts", "target": "src/render.ts", "source_capabilities": ["core"],
                          "target_capabilities": ["render"], "evidence": ["import_table"], "star": False, "lines": [2],
                          "name_count": 1, "names": ["render"]})
        self.assertEqual(pair(report, "init_reexports_removed", "src/index.ts", "src/theme.ts")["names"], ["Theme"])
        self.assertEqual((pair(report, "init_reexports_removed", "src/index.ts", "src/extras.ts")["star"],
                          pair(report, "init_reexports_removed", "src/index.ts", "src/extras.ts")["names"]), (True, []))
        # ``export * as name from`` brings the module in whole.
        self.assertEqual(pair(report, "init_imports_removed_module", "src/report/index.ts", "src/report/draw.ts")["lines"], [1])
        # What the index file imports for itself and calls is a use like any file's.
        self.assertEqual(pair(report, "kept_uses_removed", "src/index.ts", "src/plugins.ts")["sites"],
                         [{"line": 5, "kind": "imports", "name": "./plugins import boot", "by": "import_table"}])
        self.assertIsNone(pair(report, "kept_uses_removed", "src/index.ts", "src/render.ts"))
        for name in ("init_imports_removed_module", "init_reexports_removed"):
            self.assertTrue(report["remedies"][name].endswith(scope_check.ES_INDEX_REMEDY), name)

    def test_kept_capabilities_that_import_each_other_without_a_declared_dependency(self):
        found = {(item["from"], item["to"]): item for item in self.report["undeclared_dependencies"]}
        self.assertEqual(sorted(found), [("cli", "fmt"), ("report", "fmt")])
        self.assertEqual(found[("cli", "fmt")], {
            "from": "cli", "to": "fmt", "evidence": ["import_table"], "file_pairs": 1, "site_count": 1,
            "sites": [{"source": "src/cli.ts", "target": "src/fmt.ts", "line": 4, "kind": "imports", "name": "./fmt import format"}]})
        # A re-export in a directory's index file is marked as one in an __init__.py is.
        self.assertIs(found[("report", "fmt")]["init_only"], True)
        # The same line as an import of the file's own is more than a re-export.
        (self.root / "src/report/index.ts").write_text("export * as draw from './draw'\nimport { format } from '../fmt'\n")
        self.addCleanup((self.root / "src/report/index.ts").write_text, FILES["src/report/index.ts"])
        plan = plan_capabilities(self.root, manifest(), excluded=REMOVED)
        again = {(item["from"], item["to"]): item for item in scope_check.check_scope(self.root, plan)["undeclared_dependencies"]}
        self.assertNotIn("init_only", again[("report", "fmt")])

    def test_the_report_says_how_many_files_may_import_more_than_the_table_holds(self):
        self.assertNotIn("may_import_more", self.report["sources"]["import_table"])
        (self.root / "src/fmt.ts").write_text(FILES["src/fmt.ts"] + "export const load = (name: string) => require(name)\n")
        self.addCleanup((self.root / "src/fmt.ts").write_text, FILES["src/fmt.ts"])
        plan = plan_capabilities(self.root, manifest(), excluded=REMOVED)
        self.assertEqual(scope_check.check_scope(self.root, plan)["sources"]["import_table"],
                         {"references": 13, "may_import_more": 1})

    def test_beside_an_index_the_reader_adds_what_the_index_has_not(self):
        # The index stays the source of the edges it has: the statement of cli.ts is listed by its edges and
        # not a second time by its row. The reader adds the ``import()`` the index has no edge for, and the
        # mark of an import of types on the index's own edges.
        with patch.object(scope_check, "index_state", return_value=("read", index_rows())), \
                patch.object(scope_check, "_bind_missing", return_value={"holds": False, "state": "bound"}):
            report = scope_check.check_scope(self.root, self.plan, self.root / "index.db")
        self.assertEqual(report["index"], "read")
        found = pair(report, "kept_uses_removed", "src/cli.ts", "src/render.ts")
        self.assertEqual(found["evidence"], ["import_table", "index"])
        self.assertEqual([(site["line"], site["kind"], site["by"]) for site in found["sites"]],
                         [(1, "imports", "import"), (2, "imports", "import"), (5, "calls", "import"),
                          (7, "imports", "import_table")])
        typed = pair(report, "kept_uses_removed", "src/core.ts", "src/theme.ts")
        self.assertEqual((typed["guarded"], [(site["line"], site["kind"], site.get("guarded")) for site in typed["sites"]]),
                         (True, [(1, "imports", "type_checking"), (1, "imports", "type_checking"),
                                 (3, "references", "type_checking")]))
        # A file the index says nothing of is still found by the table alone.
        self.assertEqual(pair(report, "kept_uses_removed", "src/fmt.ts", "src/legacy.js")["evidence"], ["import_table"])


class SettledByTheTreeTests(unittest.TestCase):
    """What the tree settles of an import: a name that is a type where it comes from, and a name the project gives a file."""

    FILES = {
        "tsconfig.json": '{"compilerOptions": {"paths": {"@/*": ["src/*"]}}}\n',
        "package.json": '{"name": "library"}\n',
        "src/main.ts": "import { Theme } from './theme'\n"
                       "import { Paint } from './paint'\n"
                       "import { brush } from '@/brush'\n"
                       "import { later } from '@/later'\n"
                       "export const draw = (theme: Theme) => new Paint(brush, later)\n",
        "src/theme.ts": "export interface Theme { dark: boolean }\n",
        "src/paint.ts": "export interface Paint { wet: boolean }\nexport class Paint {}\n",
        "src/brush.ts": "export const brush = 1\n",
    }
    CAPABILITIES = [{"id": "core", "label": "Core", "required": True, "paths": ["src/main.ts"]},
                    {"id": "theme", "label": "Themes", "parent": "core", "paths": ["src/theme.ts"]},
                    {"id": "paint", "label": "Paint", "parent": "core", "paths": ["src/paint.ts"]},
                    {"id": "brush", "label": "Brushes", "parent": "core", "paths": ["src/brush.ts"]}]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-tree-")))
        for name, text in self.FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8")
        plan = plan_capabilities(self.root, {"schema_version": 1, "name": "Library", "goal": "Keep it",
                                             "capabilities": json.loads(json.dumps(self.CAPABILITIES))},
                                 excluded=["theme", "paint", "brush"])
        self.report = scope_check.check_scope(self.root, plan)

    def test_a_plain_import_of_a_name_that_is_a_type_alone_is_guarded_and_one_of_a_class_blocks(self):
        # Before: ``import { Theme }`` of an interface blocked a submission like a use, though a compiler erases it.
        typed = pair(self.report, "kept_uses_removed", "src/main.ts", "src/theme.ts")
        self.assertEqual((typed["guarded"], typed["sites"]), (True, [
            {"line": 1, "kind": "imports", "name": "./theme import Theme", "by": "import_table", "guarded": "type_checking"}]))
        # A name that is an interface and a class is a value: the import loads its file.
        used = pair(self.report, "kept_uses_removed", "src/main.ts", "src/paint.ts")
        self.assertEqual(("guarded" in used, used["sites"]), (False, [
            {"line": 2, "kind": "imports", "name": "./paint import Paint", "by": "import_table"}]))
        self.assertEqual(self.report["counts"]["kept_uses_removed"], {"pairs": 2, "guarded_pairs": 1, "sites": 2})

    def test_a_file_named_by_a_path_of_tsconfig_is_found_and_one_that_is_not_there_is_counted(self):
        # Before: ``@/brush`` was a package, and the kept file's use of the removed one was not seen.
        named = pair(self.report, "kept_uses_removed", "src/main.ts", "src/brush.ts")
        self.assertEqual(named["sites"], [{"line": 3, "kind": "imports", "name": "@/brush import brush", "by": "import_table"}])
        # ``@/later`` names no file: the importer may import more than the table holds.
        self.assertEqual(self.report["sources"]["import_table"], {"references": 3, "may_import_more": 1})


class GuardOfAStatementTests(unittest.TestCase):
    """The guard is a statement's, and a line can hold more than one."""

    def report(self, text, index=None):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-guard-")))
        files = {"package.json": '{"name": "library"}\n', "src/main.ts": text,
                 "src/gone.ts": "export interface T { a: number }\nexport const g = () => 1\n"}
        for name, content in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(content, encoding="utf-8")
        plan = plan_capabilities(root, {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/main.ts"]},
            {"id": "gone", "label": "Gone", "parent": "core", "paths": ["src/gone.ts"]}]}, excluded=["gone"])
        if index is None:
            return scope_check.check_scope(root, plan)
        with patch.object(scope_check, "index_state", return_value=("read", index)), \
                patch.object(scope_check, "_bind_missing", return_value={"holds": False, "state": "bound"}):
            return scope_check.check_scope(root, plan, root / "index.db")

    def test_an_import_that_loads_on_the_line_of_a_type_only_import_is_not_guarded(self):
        # Before: the guard was looked up by the line, the first statement on it answered, and the import of
        # ``g`` was called guarded: the pair held nothing back though the kept file loads the removed one.
        for text in ('import type { T } from "./gone"; import { g } from "./gone";\nexport const x = g();\n',
                     'import type {\n  T,\n} from "./gone"; import { g } from "./gone";\nexport const x = g();\n'):
            with self.subTest(text=text):
                report = self.report(text)
                found = pair(report, "kept_uses_removed", "src/main.ts", "src/gone.ts")
                self.assertNotIn("guarded", found)
                self.assertEqual([(site["name"], site.get("guarded")) for site in found["sites"]],
                                 [("./gone import T", "type_checking"), ("./gone import g", None)])
                self.assertEqual(report["counts"]["kept_uses_removed"]["pairs"], 1)
                self.assertEqual(scope_check.public(report)["blocking"], ["kept_uses_removed"])

    def test_an_import_of_a_type_that_the_file_exports_again_is_not_guarded(self):
        # Before: ``T`` is an interface where it comes from, so the import was guarded and held nothing back.
        # A compiler that sees one file keeps an import whose name the file exports, and the kept file then
        # loads the removed one.
        report = self.report('import { T } from "./gone";\nexport { T };\n')
        found = pair(report, "kept_uses_removed", "src/main.ts", "src/gone.ts")
        self.assertEqual(("guarded" in found, scope_check.public(report)["blocking"]), (False, ["kept_uses_removed"]))
        # Written in a type and exported in no way, it is erased: guarded as before.
        report = self.report('import { T } from "./gone";\nexport const x = (t: T) => 1;\n')
        self.assertIs(pair(report, "kept_uses_removed", "src/main.ts", "src/gone.ts")["guarded"], True)

    def test_an_import_that_is_a_file_of_the_project_and_a_package_is_no_finding_and_is_counted(self):
        # ``gone`` from baseUrl is src/gone.ts; with a lock file that names a package gone it is that package
        # too. No use is asserted (it would refuse a submission for an import of a package), and the report
        # says that one file may import more than its rows say.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-ambiguous-")))
        files = {"package.json": '{"name": "library"}\n', "tsconfig.json": '{"compilerOptions": {"baseUrl": "src"}}\n',
                 "src/main.ts": "import { g } from 'gone'\nexport const x = g()\n", "src/gone.ts": "export const g = () => 1\n"}
        manifest = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/main.ts"]},
            {"id": "gone", "label": "Gone", "parent": "core", "paths": ["src/gone.ts"]}]}
        for lock, pairs, table in ((None, 1, {"references": 1}),
                                   ('{"lockfileVersion": 3, "packages": {"node_modules/gone": {}}}\n', 0,
                                    {"references": 0, "may_import_more": 1})):
            with self.subTest(lock=bool(lock)):
                for name, text in {**files, **({"package-lock.json": lock} if lock else {})}.items():
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    (root / name).write_text(text, encoding="utf-8")
                report = scope_check.check_scope(root, plan_capabilities(root, json.loads(json.dumps(manifest)), excluded=["gone"]))
                self.assertEqual((report["counts"]["kept_uses_removed"]["pairs"], report["sources"]["import_table"]),
                                 (pairs, table))

    def test_an_edge_of_the_index_on_such_a_line_is_not_guarded_either(self):
        text = 'import type { T } from "./gone"; import { g } from "./gone";\nexport const x = g();\n'
        nodes = {"main": ("file", "main.ts", "src/main.ts", "src/main.ts", "typescript", 1, 2, None),
                 "gone": ("file", "gone.ts", "src/gone.ts", "src/gone.ts", "typescript", 1, 2, None),
                 "g": ("function", "g", "g", "src/gone.ts", "typescript", 2, 2, "g = () => 1"),
                 "main:1": ("import", "./gone", "./gone", "src/main.ts", "typescript", 1, 1, text.splitlines()[0])}
        by = json.dumps({"resolvedBy": "import", "refName": "g"})
        edges = [("main", "gone", "imports", json.dumps({"resolvedBy": "import", "refName": "./gone"}), 1),
                 ("main", "g", "imports", by, 1), ("main", "g", "calls", by, 2)]
        report = self.report(text, {"nodes": nodes, "edges": edges, "unresolved": []})
        found = pair(report, "kept_uses_removed", "src/main.ts", "src/gone.ts")
        self.assertEqual(("guarded" in found, [site.get("guarded") for site in found["sites"]]), (False, [None, None, None]))
        # A line whose every statement is a type-only import is guarded, as before.
        typed = 'import type { T } from "./gone"; import type { T as U } from "./gone";\nexport type V = T | U;\n'
        nodes["main:1"] = (*nodes["main:1"][:7], typed.splitlines()[0])
        report = self.report(typed, {"nodes": nodes, "edges": edges[:1], "unresolved": []})
        self.assertIs(pair(report, "kept_uses_removed", "src/main.ts", "src/gone.ts")["guarded"], True)


class ScriptsOfAPythonProjectTests(unittest.TestCase):
    """A script that a Python package serves to a browser: no package.json stands above it."""

    FILES = {"pkg/__init__.py": "from . import core\n", "pkg/core.py": "VALUE = 1\n",
             "pkg/static/app.js": 'import { draw } from "./lib.js"\ndraw()\n', "pkg/static/index.js": 'import "./lib.js"\n',
             "pkg/static/lib.js": "export const draw = () => 1\n"}
    MANIFEST = {"schema_version": 1, "name": "Package", "goal": "Keep it", "capabilities": [
        {"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"]},
        {"id": "app", "label": "Page", "parent": "core", "paths": ["pkg/static/app.js", "pkg/static/index.js"]},
        {"id": "lib", "label": "Drawing", "parent": "core", "paths": ["pkg/static/lib.js"]}]}

    def report(self, files):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-scripts-")))
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        plan = plan_capabilities(root, json.loads(json.dumps(self.MANIFEST)), excluded=["lib"])
        return scope_check.check_scope(root, plan)

    def test_the_check_of_a_python_project_does_not_read_its_scripts(self):
        # After the first half the script's import of a removed script was a use that refuses a submission,
        # in a project where nothing of the kind was refused before.
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            report = self.report(self.FILES)
        self.assertEqual((report["kept_uses_removed"], report["sources"]["import_table"], scope_check.public(report)["blocking"]),
                         ([], {"references": 1}, []))
        # An index file of such a directory is no file of a package either.
        self.assertEqual([scope_check._package_file(name, node) for name, node in (
            ("pkg/static/index.js", ()), ("pkg/static/index.js", {"pkg/static/index.js"}), ("pkg/__init__.py", ()))],
            [False, True, True])

    def test_with_a_package_json_above_them_the_scripts_are_source_of_a_node_project(self):
        report = self.report({**self.FILES, "package.json": '{"name": "assets"}\n'})
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("pkg/static/app.js", "pkg/static/lib.js"), ("pkg/static/index.js", "pkg/static/lib.js")])
        self.assertEqual(scope_check.public(report)["blocking"], ["kept_uses_removed"])


class TestRunnerTests(unittest.TestCase):
    """What the test runner's configuration and the test files of the retained checks load: kept code that no
    capability owns."""

    FILES = {
        "package.json": '{"name": "library", "devDependencies": {"vitest": "^1"}}\n',
        "vitest.config.ts": "import { defineConfig } from 'vitest/config'\n"
                            "import { projects } from './scripts/projects.mjs'\n"
                            "import type { Options } from './src/types'\n"
                            "export default defineConfig({ test: { runner: './tests/runner.ts',\n"
                            "  setupFiles: ['./tests/setup.ts'], projects } })\n",
        "scripts/projects.mjs": "export const projects = []\n",
        "tests/runner.ts": "import { observe } from '../src/process/observe'\nexport default class Runner {}\n",
        "tests/setup.ts": "import '../src/kept'\n",
        "src/process/observe.ts": "import { deep } from './deep'\nexport const observe = () => deep\n",
        "src/process/deep.ts": "export const deep = 1\n",
        "src/kept.ts": "export const kept = 1\n",
        "src/types.ts": "export interface Options { a: number }\n",
        "src/extra.ts": "export const extra = 1\n",
        "src/a.test.ts": "import { test } from 'vitest'\nimport { kept } from './kept'\nimport { extra } from './extra'\n"
                         "test('a', () => { kept; extra })\n",
        "src/other.test.ts": "import { test } from 'vitest'\nimport { observe } from './process/observe'\ntest('o', () => observe)\n",
    }
    MANIFEST = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
        {"id": "core", "label": "Core", "required": True, "paths": ["src/kept.ts"]},
        {"id": "scripts", "label": "Scripts", "parent": "core", "paths": ["scripts"]},
        {"id": "process", "label": "Process", "parent": "core", "paths": ["src/process"]},
        {"id": "types", "label": "Types", "parent": "core", "paths": ["src/types.ts"]},
        {"id": "extra", "label": "Extra", "parent": "core", "paths": ["src/extra.ts"]}],
        "checks": [{"name": "a", "capabilities": ["core"], "argv": ["npx", "vitest", "run", "src/a.test.ts"], "compare": "exit"}]}

    def report(self, files=None, checks=None, **selection):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-runner-")))
        for name, text in (files or self.FILES).items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        manifest = json.loads(json.dumps(self.MANIFEST))
        if checks is not None:
            manifest["checks"] = [{"name": "check-%d" % number, "capabilities": ["core"], "argv": argv, "compare": "exit"}
                                  for number, argv in enumerate(checks)]
        plan = plan_capabilities(root, manifest, **selection)
        self.inventory = set(plan["inventory"])
        return scope_check.check_scope(root, plan)

    def pairs(self, report):
        return sorted((item["source"], item["target"]) for item in report["kept_uses_removed"])

    def test_a_source_file_the_configuration_names_that_a_candidate_lacks_is_a_finding_and_is_needed(self):
        # Before: a file named as a string (runner, setupFiles) was followed for what it loads and was no
        # finding itself. Where it is source of a capability left out, every candidate lacked the file vitest
        # loads for every test, and a selection cut by need left it out too.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-named-")))
        files = {"package.json": '{"name": "library", "devDependencies": {"vitest": "^1"}}\n',
                 "vitest.config.ts": "import { defineConfig } from 'vitest/config'\n"
                                     "export default defineConfig({ test: {\n  runner: './src/lib/runner.ts',\n"
                                     "  setupFiles: ['./src/lib/setup.ts'] } })\n",
                 "src/lib/runner.ts": "import { deep } from './deep'\nexport default class Runner { deep = deep }\n",
                 "src/lib/setup.ts": "import { late } from './late'\nexport const ready = late\n",
                 "src/lib/deep.ts": "export const deep = 1\n", "src/lib/late.ts": "export const late = 1\n",
                 "src/lib/other.ts": "export const other = 1\n", "src/kept.ts": "export const kept = 1\n",
                 "src/a.test.ts": "import { test } from 'vitest'\nimport { kept } from './kept'\ntest('a', () => kept)\n"}
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        manifest = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/kept.ts"]},
            {"id": "lib", "label": "Library", "parent": "core", "paths": ["src/lib"]}],
            "checks": [{"name": "a", "capabilities": ["core"], "argv": ["npx", "vitest", "run", "src/a.test.ts"], "compare": "exit"}]}
        plan = plan_capabilities(root, json.loads(json.dumps(manifest)), excluded=["lib"])
        # The runner is source of the capability; the setup file at the root's configuration is the verifier's,
        # in every candidate as the original has it, and no capability's.
        self.assertEqual(sorted(plan["inventory"]), ["src/kept.ts", "src/lib/deep.ts", "src/lib/late.ts", "src/lib/other.ts",
                                                     "src/lib/runner.ts"])
        report = scope_check.check_scope(root, plan)
        found = {(item["source"], item["target"]): item for item in report["kept_uses_removed"]}
        self.assertEqual(sorted(found), [("vitest.config.ts", "src/lib/deep.ts"), ("vitest.config.ts", "src/lib/late.ts"),
                                         ("vitest.config.ts", "src/lib/runner.ts")])
        self.assertEqual(found[("vitest.config.ts", "src/lib/runner.ts")], {
            "source": "vitest.config.ts", "target": "src/lib/runner.ts", "source_capabilities": [],
            "target_capabilities": ["lib"], "source_verifier": True, "evidence": ["configuration"], "site_count": 1,
            "sites": [{"line": 3, "kind": "names", "name": "src/lib/runner.ts", "by": "configuration"}]})
        self.assertEqual(found[("vitest.config.ts", "src/lib/deep.ts")]["sites"],
                         [{"line": 1, "kind": "imports", "name": "./deep import deep", "by": "import_table",
                           "through": "src/lib/runner.ts"}])
        self.assertEqual(scope_check.public(report)["blocking"], ["kept_uses_removed"])
        # The runner, what it loads and what the setup file loads are needed; not the file that nothing loads.
        self.assertEqual(report["closing"]["needed"], {
            "files": 3, "of": {"lib": 3}, "list": ["src/lib/deep.ts", "src/lib/late.ts", "src/lib/runner.ts"]})

    def test_a_configuration_a_check_names_is_read_with_jests_root_and_from_the_trees_root(self):
        # Before: a Jest configuration named with --config that writes ``<rootDir>/src/...`` named nothing (the
        # root's reader took the word off, this one did not), and a vitest configuration in a directory of its
        # own was read with its names from that directory, where vitest reads them from the directory it runs in.
        files = {"package.json": '{"name": "library", "devDependencies": {"jest": "^29", "vitest": "^1"}}\n',
                 "jest.alt.config.js": "module.exports = {\n  setupFiles: ['<rootDir>/src/lib/setup.ts'] };\n",
                 "configs/vitest.config.ts": "export default { test: {\n  setupFiles: ['./src/lib/setup.ts'] } }\n",
                 "src/lib/setup.ts": "import { deep } from './deep'\nexport const ready = deep\n",
                 "src/lib/deep.ts": "export const deep = 1\n", "src/lib/other.ts": "export const other = 1\n",
                 "src/kept.ts": "export const kept = 1\n",
                 "src/a.test.ts": "import { kept } from './kept'\ntest('a', () => kept)\n"}
        manifest = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/kept.ts"]},
            {"id": "lib", "label": "Library", "parent": "core", "paths": ["src/lib"]}]}
        for argv, source in ((["npx", "jest", "--config", "jest.alt.config.js", "src/a.test.ts"], "jest.alt.config.js"),
                             (["npx", "vitest", "run", "--config", "configs/vitest.config.ts", "src/a.test.ts"],
                              "configs/vitest.config.ts")):
            with self.subTest(source=source):
                root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-root-")))
                for name, text in files.items():
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    (root / name).write_text(text, encoding="utf-8")
                checked = {**manifest, "checks": [{"name": "a", "capabilities": ["core"], "argv": argv, "compare": "exit"}]}
                report = scope_check.check_scope(root, plan_capabilities(root, json.loads(json.dumps(checked)), excluded=["lib"]))
                found = {(item["source"], item["target"]): item for item in report["kept_uses_removed"]}
                self.assertEqual(sorted(found), [(source, "src/lib/deep.ts"), (source, "src/lib/setup.ts")])
                self.assertEqual(found[(source, "src/lib/setup.ts")]["sites"],
                                 [{"line": 2, "kind": "names", "name": "src/lib/setup.ts", "by": "configuration"}])
                self.assertEqual(report["closing"]["needed"]["list"], ["src/lib/deep.ts", "src/lib/setup.ts"])

    def test_a_check_that_names_no_test_file_keeps_the_remedy_from_offering_the_cut_by_need(self):
        # What the tests of ``npx vitest run`` load is whatever the configuration's patterns collect, which is
        # code and is not read: the needed files are then not known to be all, so the remedy does not send a
        # host to a capability of them alone. With the test file named in the command it does.
        files = {"package.json": '{"name": "library", "devDependencies": {"vitest": "^1"}}\n',
                 "vitest.config.ts": "export default { test: {\n  runner: './src/lib/runner.ts' } }\n",
                 "src/lib/runner.ts": "import { deep } from './deep'\nexport default class Runner { deep = deep }\n",
                 "src/lib/deep.ts": "export const deep = 1\n", "src/lib/other.ts": "export const other = 1\n",
                 "src/lib/more.ts": "export const more = 1\n", "src/kept.ts": "export const kept = 1\n",
                 **{"src/core%d.ts" % number: "export const value = %d\n" % number for number in range(6)},
                 "src/a.test.ts": "import { test } from 'vitest'\nimport { kept } from './kept'\ntest('a', () => kept)\n"}
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-unnamed-")))
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        manifest = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/kept.ts", *("src/core%d.ts" % number for number in range(6))]},
            {"id": "lib", "label": "Library", "parent": "core", "paths": ["src/lib"]}]}
        # A host's output check beside them: a program given in the command, which starts no test runner.
        smoke = {"name": "smoke", "capabilities": ["core"], "compare": "output",
                 "argv": ["node", "--import", "tsx", "--input-type=module", "-e", "import { kept } from './src/kept.ts'; console.log(kept)"]}
        said = {}
        for name, argv, more in (("named", ["npx", "vitest", "run", "src/a.test.ts"], []), ("unnamed", ["npx", "vitest", "run"], []),
                                 ("named and smoke", ["npx", "vitest", "run", "src/a.test.ts"], [smoke]),
                                 ("unnamed and smoke", ["npx", "vitest", "run"], [smoke])):
            checked = {**manifest, "checks": [{"name": "suite", "capabilities": ["core"], "argv": argv, "compare": "exit"}, *more]}
            with patch.object(scope_check, "MAX_CARRIED", 3):
                said[name] = scope_check.check_scope(root, plan_capabilities(root, json.loads(json.dumps(checked)),
                                                                             excluded=["lib"]))["closing"]
        self.assertEqual((said["named"]["files"], said["named"]["needed"]),
                         (4, {"files": 2, "of": {"lib": 2}, "list": ["src/lib/deep.ts", "src/lib/runner.ts"]}))
        self.assertEqual(said["named"]["remedy"], scope_check.CLOSING_REMEDY + scope_check.CLOSING_COARSE.format(brought=4, needed=2))
        self.assertEqual(said["unnamed"]["needed"], {**said["named"]["needed"], "unnamed_checks": ["suite"]})
        self.assertEqual(said["unnamed"]["remedy"], scope_check.CLOSING_REMEDY
                         + scope_check.CLOSING_UNNAMED.format(brought=4, needed=2, checks="suite names"))
        self.assertIn("suite names no test file", said["unnamed"]["remedy"])
        self.assertNotIn("cut too coarsely", said["unnamed"]["remedy"])
        # The output check runs no test file, so it changes neither answer: the advice on the cut stays where the
        # tests are named, and where they are not it is the suite alone that is named. (Every check that named no
        # test file was listed: one ``node -e`` check, which hosts write in nearly every run, took the advice
        # away for "smoke names no test file", whose way out, to name the test files, such a check does not have.)
        self.assertEqual((said["named and smoke"]["needed"], said["named and smoke"]["remedy"]),
                         (said["named"]["needed"], said["named"]["remedy"]))
        self.assertIn("cut too coarsely", said["named and smoke"]["remedy"])
        self.assertEqual((said["unnamed and smoke"]["needed"], said["unnamed and smoke"]["remedy"]),
                         (said["unnamed"]["needed"], said["unnamed"]["remedy"]))

    def test_a_command_starts_a_test_runner_or_none(self):
        # What a check collects by itself where it names no test file: a runner of Python tests, another
        # runner, or nothing where the command starts none.
        python = sys.executable
        for argv, scripts, collects in (
                # A program given in the command, and a script of the project's own: no test runner.
                (["node", "--import", "tsx", "--input-type=module", "-e", "import { kept } from './src/kept.ts'"], None, None),
                (["node", "-p", "require('./package.json').version"], None, None),
                ([python, "-c", "import pkg.app; print(pkg.app.go())"], None, None),
                ([python, "-c", "import pytest; pytest.main()"], None, None),
                (["node", "scripts/build.js"], None, None), ([python, "tools/report.py", "--json"], None, None),
                ([python, "-m", "pkg.cli", "--help"], None, None), (["make", "test"], None, None), ([], None, None),
                (["bash", "-c", "node -e 'console.log(1)'"], None, None),
                (["npm", "run", "build"], {"build": "tsc -p ."}, None), (["yarn", "smoke"], {"smoke": 'node -e "1"'}, None),
                (["npm", "run", "loop"], {"loop": "npm run loop"}, None),
                # What follows a program given in the command are that program's own words, whatever they name;
                # what follows a script are the script's, also a word that is an option of the interpreter.
                ([python, "-c", "import sys; print(sys.argv)", "-m", "pytest"], None, None),
                (["node", "-e", "console.log(process.argv)", "jest"], None, None), (["node", "-e", "jest"], None, None),
                (["node", "--import", "tsx", "-p", "1", "--test"], None, None),
                ([python, "tools/report.py", "-m", "pytest"], None, None), (["node", "scripts/run.js", "--test"], None, None),
                (["node", "node_modules/jest/bin/jest.js", "-e", "x"], None, "other"),
                (["node", "./scripts/jest/jest-cli.js"], None, None),  # a launcher of the project's own: not known here
                (["npm", "test"], {"test": "node ./scripts/jest/jest-cli.js"}, "other"),  # the same through the test script
                # Python's runners, also behind what launches them.
                ([python, "-m", "pytest", "-q"], None, "python"), ([python, "-m", "pytest", "-c", "pytest.ini"], None, "python"),
                ([python, "-W", "error", "-m", "unittest", "discover", "-s", "tests"], None, "python"),
                (["pytest", "-q"], None, "python"), (["/venv/bin/pytest"], None, "python"), (["uv", "run", "pytest"], None, "python"),
                (["coverage", "run", "-m", "pytest"], None, "python"), ([python, "-m", "coverage", "run", "-m", "pytest"], None, "python"),
                (["tox", "-e", "py311"], None, "python"), (["sh", "-c", "cd pkg && pytest -q"], None, "python"),
                (["npm", "test"], {"test": "pytest -q"}, "python"),
                # Every other runner, a package manager's test script whatever it starts, and one that names a runner.
                (["npx", "vitest", "run"], None, "other"), (["yarn", "jest"], None, "other"), (["npx", "mocha"], None, "other"),
                (["node", "node_modules/vitest/vitest.mjs", "run"], None, "other"), (["node", "--import", "tsx", "--test"], None, "other"),
                (["bun", "test"], None, "other"), (["deno", "test"], None, "other"), (["npm", "test"], None, "other"),
                (["npm", "test"], {"test": "node ./scripts/jest/jest-cli.js"}, "other"),
                (["npm", "run", "check"], {"check": "vitest run"}, "other"),
                (["npm", "run", "unit"], {"unit": "npm run inner", "inner": "mocha"}, "other")):
            self.assertEqual(scope_check._collects(argv, scripts), collects, (argv, scripts))

    def test_what_the_runners_configuration_loads_and_a_candidate_lacks_is_a_use_that_blocks(self):
        # Before: the check read the files capabilities own. A configuration that imports a removed module, and
        # a runner it names that imports another, were nobody's: the report counted no use, and every check
        # failed on every candidate ("Could not resolve './scripts/projects.mjs' in vitest.config.ts").
        report = self.report()
        self.assertNotIn("vitest.config.ts", self.inventory)  # the verifier's: in every candidate, no capability's
        found = {(item["source"], item["target"]): item for item in report["kept_uses_removed"]}
        self.assertEqual(sorted(found), [("src/a.test.ts", "src/extra.ts"), ("vitest.config.ts", "scripts/projects.mjs"),
                                         ("vitest.config.ts", "src/process/deep.ts"),
                                         ("vitest.config.ts", "src/process/observe.ts")])
        # What the configuration imports itself; no capability owns the source, the target's is named.
        self.assertEqual(found[("vitest.config.ts", "scripts/projects.mjs")], {
            "source": "vitest.config.ts", "target": "scripts/projects.mjs", "source_capabilities": [],
            "target_capabilities": ["scripts"], "source_verifier": True, "evidence": ["import_table"], "site_count": 1,
            "sites": [{"line": 2, "kind": "imports", "name": "./scripts/projects.mjs import projects", "by": "import_table"}]})
        # What the runner it names loads, and what that loads in turn: followed through the files a candidate lacks.
        self.assertEqual(found[("vitest.config.ts", "src/process/observe.ts")]["sites"], [
            {"line": 1, "kind": "imports", "name": "../src/process/observe import observe", "by": "import_table",
             "through": "tests/runner.ts"}])
        self.assertEqual(found[("vitest.config.ts", "src/process/deep.ts")]["sites"][0]["through"], "src/process/observe.ts")
        # A test file of a retained check is kept code as well.
        self.assertEqual((found[("src/a.test.ts", "src/extra.ts")]["source_test"],
                          found[("src/a.test.ts", "src/extra.ts")]["sites"][0]["line"]), (True, 3))
        # Not found: an import of types, kept source a setup file loads, and the test file of no retained check.
        self.assertEqual({target for _, target in found} & {"src/types.ts", "src/kept.ts"}, set())
        self.assertNotIn("src/other.test.ts", {source for source, _ in found})
        self.assertEqual((report["counts"]["kept_uses_removed"], scope_check.public(report)["blocking"]),
                         ({"pairs": 4, "guarded_pairs": 0, "sites": 4}, ["kept_uses_removed"]))
        self.assertTrue(report["remedies"]["kept_uses_removed"].endswith(scope_check.RUNNER_REMEDY))

    def test_a_check_that_names_no_test_file_adds_no_test_file(self):
        # After the first version every test file of the repository was kept code as soon as one retained check
        # named none (a smoke check, ``node src/kept.ts``): the tests of each removed capability then refused a
        # submission though no check runs them.
        report = self.report(checks=[["npx", "vitest", "run", "src/a.test.ts"], ["node", "src/kept.ts"]])
        self.assertEqual([source for source, _ in self.pairs(report) if source.endswith(".test.ts")], ["src/a.test.ts"])
        self.assertNotIn(("src/other.test.ts", "src/process/observe.ts"), self.pairs(report))
        # Where no check names a test file and the runner finds its files itself, nothing says which run: no
        # finding for a test file is made, and the runner's configuration is followed all the same.
        report = self.report(checks=[["npx", "vitest", "run"]])
        self.assertEqual(self.pairs(report), [("vitest.config.ts", "scripts/projects.mjs"),
                                              ("vitest.config.ts", "src/process/deep.ts"),
                                              ("vitest.config.ts", "src/process/observe.ts")])
        # A check that starts no test runner reads no configuration of one.
        self.assertEqual(self.pairs(self.report(checks=[["node", "src/kept.ts"]])), [])

    def test_a_runner_of_other_tests_that_names_no_file_is_not_read_as_a_run_of_the_python_tests(self):
        # A project with Python test files beside its Node tests. A check that starts a runner of Python tests and
        # names none runs them all; one that starts another runner (mocha here, which the configuration reader
        # does not know) collects files nothing here reads, so it is named and no Python test file is read for
        # it; one that starts no runner at all adds nothing and is not named.
        files = {"package.json": '{"name": "library", "scripts": {"unit": "mocha"}}\n',
                 "src/kept.ts": "import { used } from './lib/used'\nexport const kept = used\n",
                 "src/lib/used.ts": "export const used = 1\n", "src/lib/more.ts": "export const more = 1\n",
                 "tools/__init__.py": "", "tools/helper.py": "HELP = 1\n", "tools/kept.py": "KEPT = 1\n",
                 "tests/test_tools.py": "from tools.helper import HELP\n\n\ndef test_help():\n    assert HELP\n",
                 "test/unit.spec.js": "require('assert')(true)\n"}
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-es-mixed-")))
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        manifest = {"schema_version": 1, "name": "Library", "goal": "Keep it", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["src/kept.ts", "tools/kept.py", "tools/__init__.py"]},
            {"id": "lib", "label": "Library", "parent": "core", "paths": ["src/lib", "tools/helper.py"]}]}
        needed = {}
        for name, argv in (("python", [sys.executable, "-m", "pytest", "-q"]), ("other", ["npm", "run", "unit"]),
                           ("none", ["node", "-e", "console.log(require('./package.json').name)"])):
            checked = {**manifest, "checks": [{"name": "suite", "capabilities": ["core"], "argv": argv, "compare": "exit"}]}
            plan = plan_capabilities(root, json.loads(json.dumps(checked)), excluded=["lib"])
            needed[name] = scope_check.check_scope(root, plan)["closing"]["needed"]
        self.assertEqual(needed["none"], {"files": 1, "of": {"lib": 1}, "list": ["src/lib/used.ts"]})
        self.assertEqual(needed["python"], {"files": 2, "of": {"lib": 2}, "list": ["src/lib/used.ts", "tools/helper.py"]})
        self.assertEqual(needed["other"], {**needed["none"], "unnamed_checks": ["suite"]})

    def test_only_the_configuration_a_retained_checks_runner_reads_is_followed(self):
        # After the first version every vite.config.* and postcss.config.* at any depth was kept code: beside a
        # vitest.config.ts, which vitest reads and then never the vite.config.ts, a vite.config.ts that imports a
        # plugin of a removed capability refused a submission.
        files = {**self.FILES,
                 "vite.config.ts": "import { projects } from './scripts/projects.mjs'\nexport default { projects }\n",
                 "postcss.config.js": "import { extra } from './src/extra'\nexport default { plugins: [extra] }\n",
                 "packages/ui/package.json": '{"name": "ui"}\n',
                 "packages/ui/vitest.config.ts": "import { extra } from '../../src/extra'\nexport default { extra }\n",
                 "vitest.unit.config.ts": "export default { test: { setupFiles: ['./tests/unit.ts'] } }\n",
                 "tests/unit.ts": "import { deep } from '../src/process/deep'\n",
                 "vitest.config.ts": "export default {}\n"}
        check = ["npx", "vitest", "run", "src/kept.ts"]
        self.assertEqual(self.pairs(self.report(files, checks=[check])), [])
        # Without a vitest.config.* vitest reads the vite.config.*.
        bare = {name: text for name, text in files.items() if name != "vitest.config.ts"}
        self.assertEqual(self.pairs(self.report(bare, checks=[check])), [("vite.config.ts", "scripts/projects.mjs")])
        # The file a check's --config names, in place of the one at the root, with what it names from its own place.
        for stated in (["--config", "vitest.unit.config.ts"], ["--config=./vitest.unit.config.ts"], ["-c", "vitest.unit.config.ts"]):
            with self.subTest(stated=stated):
                self.assertEqual(self.pairs(self.report(bare, checks=[[*check[:3], *stated, "src/kept.ts"]])),
                                 [("vitest.unit.config.ts", "src/process/deep.ts")])
        # A configuration below the root, where a check names it or its directory.
        for named in (["--root", "packages/ui"], ["--config=packages/ui/vitest.config.ts"]):
            with self.subTest(named=named):
                self.assertIn(("packages/ui/vitest.config.ts", "src/extra.ts"),
                              self.pairs(self.report(files, checks=[[*check[:3], *named]])))

    def test_which_files_the_retained_checks_put_before_the_check(self):
        files = {"package.json", "vitest.config.ts", "vite.config.ts", "jest.config.js", "postcss.config.js", "babel.config.js",
                 "packages/ui/vite.config.mts", "packages/ui/src/a.test.ts", "src/a.test.ts", "src/b.test.ts", "tests/e2e/c.test.ts"}
        tests = {name: {"category": "test"} for name in files if ".test." in name}

        def asked(*commands, scripts=None, **parts):
            plan = {"size_measurement": {"excluded_files": tests},
                    "checks": {"retained": [{"name": "check", "argv": list(argv), **parts} for argv in commands]}}
            return scope_check._runner_files(plan, files, scripts)

        self.assertEqual(asked(["npx", "vitest", "run", "src/a.test.ts"]), (["vitest.config.ts"], ["src/a.test.ts"]))
        self.assertEqual(asked(["node", "node_modules/vitest/vitest.mjs", "run", "tests"]), (["vitest.config.ts"], ["tests/e2e/c.test.ts"]))
        self.assertEqual(asked(["pnpm", "exec", "jest", "src/b.test.ts"]), (["jest.config.js", "package.json"], ["src/b.test.ts"]))
        self.assertEqual(asked(["npx", "vitest", "run", "--root", "packages/ui"]),
                         (["vitest.config.ts", "packages/ui/vite.config.mts"], ["packages/ui/src/a.test.ts"]))
        self.assertEqual(asked(["node", "src/kept.ts"], ["node", "--test", "src/b.test.ts"]), ([], ["src/b.test.ts"]))
        self.assertEqual(asked(["npx", "vitest", "run"], test_nodes=["src/b.test.ts::suite > case"]),
                         (["vitest.config.ts"], ["src/b.test.ts"]))
        # A script of the package.json is read for the runner it starts; another program is none.
        self.assertEqual(asked(["npm", "test"], scripts={"test": "vitest run --coverage"}), (["vitest.config.ts"], []))
        self.assertEqual(asked(["npm", "run", "unit"], scripts={"unit": "node scripts/run.mjs"}), ([], []))
        self.assertEqual([scope_check._runner_of(argv) for argv in (
            ["vitest"], ["yarn", "jest"], ["node", "node_modules/jest/bin/jest.js"], ["npx", "tsx", "src/vitest.test.ts"],
            ["node", "src/kept.ts"], ["npm", "test"])], ["vitest", "jest", "jest", None, None, None])

    def test_with_everything_kept_or_carried_nothing_is_found(self):
        report = self.report(excluded=[])
        self.assertEqual((report["kept_uses_removed"], scope_check.public(report)["blocking"]), ([], []))
        self.assertNotIn("kept_uses_removed", report["remedies"])

    def test_a_tree_that_declares_no_node_package_is_not_asked(self):
        # The same files without a package.json: scripts of another kind of project, and nothing is read.
        files = {name: text for name, text in self.FILES.items() if name != "package.json"}
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_imports, "Tree", side_effect=AssertionError("asked")):
            report = self.report(files)
        self.assertEqual(report["kept_uses_removed"], [])


class PythonScopeCheckTests(unittest.TestCase):
    def test_a_python_project_gets_the_report_it_got_and_the_reader_is_never_asked(self):
        # The sample project of the structure-index fixture is all Python: its report has no key and no
        # word of the TypeScript table, and neither the table nor the reader is asked for anything.
        directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-python-")))
        root = directory / "project"
        fixture.project(root)
        import test_scope_check as python
        with patch.object(es_imports, "table", side_effect=AssertionError("asked")), \
                patch.object(es_imports, "_file", side_effect=AssertionError("read")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            plan = plan_capabilities(root, python.manifest(), excluded=["draw", "plugins", "square", "native"])
            report = scope_check.check_scope(root, plan)
        self.assertEqual(report["sources"], {"import_table": {"references": 17}, "index": None})
        self.assertEqual(report["counts"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 1})
        text = json.dumps(report)
        for word in ("may_import_more", "TypeScript", '"reexport"'):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
