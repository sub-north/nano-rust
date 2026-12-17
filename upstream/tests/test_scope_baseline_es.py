# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline of a TypeScript project: the import statements of kept files that bring
removed files in are taken out, left alone or named as violations, as Python's are. A small tree
written here; the reader reads it and nothing runs."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import es_imports, es_modules, scope_baseline

FILES = {
    "src/kept.ts": "import { used, unused } from './gone'\n"
                   "import { only } from './gone2'  // a comment stays\n"
                   "import type { Shape } from './gone'\n"
                   "import './effects'\n"
                   "import whole, * as all from './gone3';\n"
                   "import {\n  first,\n  second as other,\n} from './gone2'; import { keep } from './stays'\n"
                   "import { type Kind, value } from './gone3'\n"
                   "export const total = (shape: Shape, kind: Kind) => used + keep\n",
    "src/index.ts": "export * from './gone'\n"
                    "export { only as one } from './gone2'\n"
                    "export { keep } from './stays'\n"
                    "export type { Shape } from './gone'\n",
    "src/lazy.ts": "import old = require('./gone3')\n"
                   "export async function load() {\n  return (await import('./gone')).used\n}\n"
                   "const eager = require('./gone2')\n"
                   "export const loaded = [eager]\n",
    "src/names.ts": "import { used, only } from './gone'\n"
                    "export const table = { used: 1, only }\n"
                    "export const read = (box: { used: number }, used: number) => box.used\n",
    "src/reads.ts": "import data from './data.json' with { type: 'json' }\nimport { keep } from './stays'\nexport default keep\n",
    "src/open.ts": "import { only } from './gone2'\nexport const text = `never closed\n",
    "src/types.d.ts": "import { Shape } from './gone'\nexport declare const shape: Shape\n",
    "src/stays.ts": "export const keep = 1\n",
    "src/gone.ts": "export const used = 1, unused = 2\nexport interface Shape { a: number }\n",
    "src/gone2.ts": "export const only = 1, first = 2, second = 3\n",
    "src/gone3.ts": "export default 1\nexport const value = 2\nexport type Kind = string\n",
    "src/effects.ts": "globalThis.registered = true\n",
    "src/data.json": "{}\n",
    "tools/build.py": "from tools.gone import VALUE\n",
    "tools/gone.py": "VALUE = 1\n",
    "package.json": '{"name": "library"}\n',
}
REMOVED = {"src/gone.ts", "src/gone2.ts", "src/gone3.ts", "src/effects.ts", "src/data.json", "tools/gone.py"}
STRIPPED_KEPT = ("import { used, unused } from './gone'\n"
                 ";  // a comment stays\n"
                 "import type { Shape } from './gone'\n"
                 ";\n"
                 ";\n"
                 ";\n\n\n import { keep } from './stays'\n"
                 "import type { Kind } from './gone3';\n"
                 "export const total = (shape: Shape, kind: Kind) => used + keep\n")


def write(root, files):
    for name, text in files.items():
        (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
        (Path(root) / name).write_text(text, encoding="utf-8")


def plan(files, removed):
    """A plan of two capabilities: ``kept`` owns the source that stays and ``gone`` the source that goes."""
    source = sorted(name for name in files if not name.endswith(".json"))
    return {"inventory": source,
            "capabilities": [{"id": "kept", "files": sorted(set(source) - set(removed))},
                             {"id": "gone", "files": sorted(set(source) & set(removed))}],
            "selection": {"kept": ["kept"], "removed": ["gone"]}, "manifest": {"carry": []},
            "size_measurement": {"inventory": {path: {"category": "source"} for path in source}}}


class StripTypeScriptTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-")))
        write(self.root, FILES)

    def stripped(self, name):
        new, record = scope_baseline.strip_es_file(self.root, name, set(FILES), REMOVED)
        return (None if new is None else new.decode()), record

    def edits(self, record):
        return [(edit["line"], edit["end_line"], edit["kind"], edit["names"], edit["removed_modules"], edit["after"])
                for edit in record["edits"]]

    def test_a_statement_is_taken_out_whole_left_alone_or_named_as_the_rule_says(self):
        # Before: only Python files were read, and a kept TypeScript file kept every import of removed code.
        text, record = self.stripped("src/kept.ts")
        self.assertEqual(self.edits(record), [
            (2, 2, "statement_removed", ["only"], ["src/gone2.ts"], ";"),           # no name of it is written again
            (4, 4, "statement_removed", [], ["src/effects.ts"], ";"),               # an import for what the module does
            (5, 5, "statement_removed", ["whole", "all"], ["src/gone3.ts"], ";"),   # a default and a namespace
            (6, 9, "statement_removed", ["first", "other"], ["src/gone2.ts"], ";"), # four lines, one of two on a line
            # a name marked type is no use, and it stays as an import of types
            (10, 10, "names_removed", ["value"], ["src/gone3.ts"], "import type { Kind } from './gone3';")])
        # Every line keeps its number, a semicolon stands where a statement was, and what shares a line with
        # a statement stays.
        self.assertEqual(text, STRIPPED_KEPT)
        self.assertTrue(es_modules.read(text, "src/kept.ts")["complete"])
        self.assertEqual([(item["specifier"], item["type_only"]) for item in es_modules.read(text, "src/kept.ts")["imports"]],
                         [("./gone", False), ("./gone", True), ("./stays", False), ("./gone3", True)])
        # A name the file writes again is never stripped: the statement stays whole and is a violation.
        self.assertEqual(record["violations"], [{
            "line": 1, "end_line": 1, "statement": "import { used, unused } from './gone'", "level": "module", "name": "used",
            "removed_module": "src/gone.ts", "removed_file": "src/gone.ts", "used_at_lines": [11],
            "uses_only_inside_functions": True}])
        # An import of types loads nothing: left as it is.
        self.assertEqual(record["left_alone"], [{
            "line": 3, "end_line": 3, "statement": "import type { Shape } from './gone'", "level": "module",
            "why": "type_checking", "names": [], "removed_modules": ["src/gone.ts"]}])

    def test_the_lines_of_a_barrel_that_hand_on_removed_names_are_taken_out(self):
        text, record = self.stripped("src/index.ts")
        self.assertEqual(self.edits(record), [(1, 1, "statement_removed", [], ["src/gone.ts"], ";"),
                                              (2, 2, "statement_removed", [], ["src/gone2.ts"], ";")])
        self.assertEqual(text, ";\n;\nexport { keep } from './stays'\nexport type { Shape } from './gone'\n")
        self.assertEqual([item["why"] for item in record["left_alone"]], ["type_checking"])

    def test_an_import_in_code_cannot_be_taken_out_and_says_where_it_fails(self):
        text, record = self.stripped("src/lazy.ts")
        # ``import name = require()`` is a statement, and its name is written nowhere: out.
        self.assertEqual(self.edits(record), [(1, 1, "statement_removed", ["old"], ["src/gone3.ts"], ";")])
        self.assertEqual(text, FILES["src/lazy.ts"].replace("import old = require('./gone3')", ";"))
        self.assertEqual([(item["line"], item["level"], item["name"], item["removed_file"], item["statement"],
                           item["uses_only_inside_functions"]) for item in record["violations"]],
                         [(3, "function", "./gone", "src/gone.ts", "dynamic ./gone", True),
                          (5, "module", "./gone2", "src/gone2.ts", "require ./gone2", False)])

    def test_a_member_and_a_key_of_the_same_name_are_no_use_and_a_shorthand_is(self):
        _, record = self.stripped("src/names.ts")
        # ``used`` is written as a key, a member and a parameter only; ``only`` as a shorthand property.
        self.assertEqual([(item["name"], item["used_at_lines"]) for item in record["violations"]], [("only", [2])])
        self.assertEqual(record["edits"], [])

    def test_a_removed_javascript_file_is_named_though_its_declaration_stays(self):
        files = {"lib/main.js": "import { a } from './a.js'\nexport const b = 1\n", "lib/a.js": "export const a = 1\n",
                 "lib/a.d.ts": "export declare const a: number\n"}
        write(self.root, files)
        new, record = scope_baseline.strip_es_file(self.root, "lib/main.js", set(files), {"lib/a.js"})
        self.assertEqual((new, [edit["removed_modules"] for edit in record["edits"]]),
                         (b";\nexport const b = 1\n", [["lib/a.js"]]))

    def test_the_name_an_element_begins_with_is_a_use(self):
        # Before: the reader keeps an element as one token, the name it begins with was no name the file writes,
        # and the import of a component that kept code renders was taken out without a word.
        files = {"src/view.tsx": 'import { Gone } from "./gone"\nimport * as G from "./gone"\nimport { Idle } from "./gone"\n'
                                 "export const A = () => <Gone x={1} />\nexport const B = () => <G.Comp/>\n",
                 "src/list.jsx": 'import { Gone } from "./gone"\nexport const C = () => <><ul><Gone></Gone></ul></>\n',
                 "src/page.js": 'import { Gone } from "./gone"\nexport const D = () => <div>{[1].map(() => <Gone/>)}</div>\n',
                 "src/gone.ts": "export const Gone = () => null\nexport const Comp = Gone, Idle = Gone\n"}
        write(self.root, files)
        found = {name: scope_baseline.strip_es_file(self.root, name, set(files), {"src/gone.ts"})
                 for name in ("src/view.tsx", "src/list.jsx", "src/page.js")}
        self.assertEqual({name: [(item["name"], item["used_at_lines"]) for item in record["violations"]]
                          for name, (_, record) in found.items()},
                         {"src/view.tsx": [("Gone", [4]), ("G", [5])], "src/list.jsx": [("Gone", [2])],
                          "src/page.js": [("Gone", [2])]})
        # Only the import no element and no code names is taken out.
        self.assertEqual([[edit["names"] for edit in record["edits"]] for _, record in found.values()], [[["Idle"]], [], []])

    def test_the_code_around_a_statement_that_is_taken_out_stays_two_statements(self):
        # Before: only line breaks were left, and a semicolon that begins the next line went with the statement:
        # ``const a = f`` and the line after the import became one call, one index, one tagged template.
        for before, after in (
                ('const a = 1\nimport "./gone"\n;[1, 2].forEach(x => x)\n', "const a = 1\n;\n;[1, 2].forEach(x => x)\n"),
                ('const a = f\nimport "./gone"\n(function () {})()\n', "const a = f\n;\n(function () {})()\n"),
                ('let a = 1\nimport { g } from "./gone"\n`x`.length\n', "let a = 1\n;\n`x`.length\n"),
                ('import "./gone";\nconst b = 2\n', ";\nconst b = 2\n")):
            with self.subTest(before=before):
                files = {"src/code.ts": before, "src/gone.ts": "export const g = 1\n"}
                write(self.root, files)
                new, _ = scope_baseline.strip_es_file(self.root, "src/code.ts", set(files), {"src/gone.ts"})
                self.assertEqual(new.decode(), after)

    def test_an_import_after_typeof_in_code_runs_and_one_in_a_type_does_not(self):
        # Before: the reader's word was taken, and ``typeof import()`` was an import of types wherever it stood.
        files = {"src/code.ts": 'const loaded = typeof import("./gone")\nlet typed: typeof import("./gone")\n'
                                'type Whole = typeof import("./gone")\nexport type Part = Array<import("./gone").T>\n',
                 "src/code.js": 'const loaded = typeof import("./gone")\n', "src/gone.ts": "export type T = 1\n"}
        write(self.root, files)
        _, record = scope_baseline.strip_es_file(self.root, "src/code.ts", set(files), {"src/gone.ts"})
        self.assertEqual(([item["line"] for item in record["violations"]], [item["line"] for item in record["left_alone"]]),
                         ([1], [2, 3, 4]))
        _, record = scope_baseline.strip_es_file(self.root, "src/code.js", set(files), {"src/gone.ts"})
        self.assertEqual(([item["line"] for item in record["violations"]], record["left_alone"]), ([1], []))
        found = es_imports.table(self.root, set(files), files)
        self.assertEqual([(row["path"], row["line"], row["type_only"]) for row in found["rows"]],
                         [("src/code.js", 1, False), ("src/code.ts", 1, False), ("src/code.ts", 2, True),
                          ("src/code.ts", 3, True), ("src/code.ts", 4, True)])

    def test_a_text_that_no_longer_closes_once_its_statements_are_out_is_not_written(self):
        # The reader has to get to the end of the stripped text as it got to the end of the original's.
        read = es_imports.statements

        def once(text, path=""):  # the stripped text of the barrel begins with the semicolon of its first line
            return {**read(text, path), "complete": False} if text.startswith(";") else read(text, path)
        with patch.object(es_imports, "statements", side_effect=once):
            new, record = self.stripped("src/index.ts")
        self.assertEqual((new, record["edits"], record["unwritable"]), (None, [], 2))
        with patch.object(es_imports, "statements", side_effect=once):
            _, edits, report, _ = scope_baseline.strip(self.root, ["package.json", "src/index.ts", "src/gone.ts", "src/gone2.ts",
                                                                   "src/stays.ts"],
                                                       plan({name: FILES[name] for name in ("src/index.ts", "src/gone.ts",
                                                                                            "src/gone2.ts", "src/stays.ts")},
                                                            {"src/gone.ts", "src/gone2.ts"}))
        # The statements stay and fail where they stand: the file blocks, and the tree says nothing for the scope.
        self.assertEqual((edits, report["blocking"], report["sound"]), ({}, {"src/index.ts": []}, False))

    def test_an_exported_import_of_a_removed_file_goes_with_its_export_or_is_a_violation(self):
        # Before: the statement began at ``import``, and ``export ;`` was left, which is no statement.
        files = {"src/idle.ts": "export import Z = require('./gone')\nexport const x = 1\n",
                 "src/used.ts": "export import Z = require('./gone')\nexport const x = Z.a\n", "src/gone.ts": "export const a = 1\n",
                 "src/barrel.ts": "export { a, type T } from './gone'\nexport { a as b } from './gone'\n"}
        write(self.root, files)
        new, record = scope_baseline.strip_es_file(self.root, "src/idle.ts", set(files), {"src/gone.ts"})
        self.assertEqual((new, [(edit["kind"], edit["names"], edit["statement"]) for edit in record["edits"]]),
                         (b";\nexport const x = 1\n", [("statement_removed", ["Z"], "export import Z = require('./gone')")]))
        new, record = scope_baseline.strip_es_file(self.root, "src/used.ts", set(files), {"src/gone.ts"})
        self.assertEqual((new, [(item["name"], item["used_at_lines"]) for item in record["violations"]]), (None, [("Z", [2])]))
        # A barrel goes on handing on the types it marks: an export of types, not an import of them.
        new, record = scope_baseline.strip_es_file(self.root, "src/barrel.ts", set(files), {"src/gone.ts"})
        self.assertEqual(new.decode(), "export type { T } from './gone';\n;\n")

    def test_a_text_that_is_not_what_the_strip_meant_is_not_written(self):
        # The stripped text is held against the original: a statement cut in the wrong place leaves something
        # the reader is unsure of on the line that was edited (here ``export ;``, as the span was before).
        files = {"src/idle.ts": "export import Z = require('./gone')\nexport const x = 1\n", "src/gone.ts": "export const a = 1\n"}
        write(self.root, files)
        span = es_imports._span

        def after_export(module, index, how):
            return module.tokens[index][2], span(module, index, how)[1]
        with patch.object(es_imports, "_span", side_effect=after_export):
            new, record = scope_baseline.strip_es_file(self.root, "src/idle.ts", set(files), {"src/gone.ts"})
        self.assertEqual((new, record["edits"], record["unwritable"]), (None, [], 1))
        read = es_imports.statements
        before = read("export const a = 1\nimport './gone'\nexport { b } from './stays'\n", "a.ts")
        for text, meant in ((";\n".join(["export const a = 1", "", "export { b } from './stays'\n"]), True),
                            ("export const a = 1\n;\nexport { b, c } from './stays'\n", False),    # an export the original has not
                            ("export const a = 2 +\n;\nexport { b } from './stays'\n", True),       # what is not an import is not judged
                            ("export const z = 1\n;\nexport { b } from './stays'\n", False),        # an export of another line changed
                            ("export const a = 1\n;\n", False),                                     # an export of another line gone
                            ("export const a = 1\nexport ;\nexport { b } from './stays'\n", False),  # unsure on the edited line
                            ("export const a = `1\n;\nexport { b } from './stays'\n", False)):      # not read to its end
            with self.subTest(text=text):
                self.assertIs(scope_baseline._stripped_as_meant(before, read(text, "a.ts"), {2}), meant)

    def test_a_removed_resource_a_declaration_file_and_a_file_that_does_not_close(self):
        text, record = self.stripped("src/reads.ts")  # the attributes of an import go with its statement
        self.assertEqual((text, self.edits(record)), (";\nimport { keep } from './stays'\nexport default keep\n", [
            (1, 1, "statement_removed", ["data"], ["src/data.json"], ";")]))
        self.assertEqual(self.stripped("src/types.d.ts")[1]["left_alone"][0]["why"], "type_checking")
        # A file that was not read says why, in words: whoever runs the job has to find it.
        self.assertEqual(self.stripped("src/open.ts"), (None, {
            "edits": [], "violations": [], "left_alone": [], "star_losses": [], "unread": True,
            "why": "a string, a comment, a template or an element does not close at line 2"}))
        self.assertEqual(self.stripped("src/stays.ts"), (None, {"edits": [], "violations": [], "left_alone": [], "star_losses": []}))

    def test_the_tree_holds_both_languages_and_counts_them(self):
        _, edits, report, _ = scope_baseline.strip(self.root, list(FILES), plan(FILES, REMOVED))
        self.assertEqual(sorted(edits), ["src/index.ts", "src/kept.ts", "src/lazy.ts", "tools/build.py"])
        self.assertEqual(edits["src/kept.ts"].decode(), STRIPPED_KEPT)
        self.assertEqual(edits["tools/build.py"], b"pass\n")
        self.assertEqual({key: report["totals"][key] for key in (
            "kept_python_files", "kept_node_files", "files_changed", "statements_removed", "statements_shortened",
            "violations", "violations_at_import", "left_alone", "unread")},
            {"kept_python_files": 1, "kept_node_files": 8, "files_changed": 4, "statements_removed": 8,
             "statements_shortened": 1, "violations": 4, "violations_at_import": 3, "left_alone": 3, "unread": 1})
        # A violation names the removed file and whose it is; one in a function does not fail when its module loads.
        self.assertEqual([(item["path"], item["line"], item["name"], item["removed_module"], item["capabilities"],
                           item["level"], item["at_import"]) for item in report["violations"]], [
            ("src/kept.ts", 1, "used", "src/gone.ts", ["gone"], "module", True),
            ("src/lazy.ts", 3, "./gone", "src/gone.ts", ["gone"], "function", False),
            ("src/lazy.ts", 5, "./gone2", "src/gone2.ts", ["gone"], "module", True),
            ("src/names.ts", 1, "only", "src/gone.ts", ["gone"], "module", True)])
        # The kept files that still load removed code where they are loaded, and the file that was not read.
        self.assertEqual(report["blocking"], {"src/kept.ts": ["src/gone.ts"], "src/lazy.ts": ["src/gone2.ts"],
                                              "src/names.ts": ["src/gone.ts"]})
        self.assertEqual((report["unread"], report["sound"]), (["src/open.ts"], False))
        self.assertEqual(report["unread_why"], {"src/open.ts": "a string, a comment, a template or an element does not "
                                                               "close at line 2"})

    def test_a_kept_flow_file_is_read_and_stripped(self):
        # Before: the type parameters of a function type made the reader stop (an element that never closes), so
        # such a kept file was unread: its import of removed code stayed, and with one such file the tree
        # attributed no check to the scope.
        files = {**FILES, "src/flow.js": "/**\n * @flow\n */\nimport {only} from './gone2';\n"
                                         "import typeof {Shape} from './gone';\nimport {keep} from './stays';\n"
                                         "export opaque type Id = string;\n"
                                         "export type Dispatcher = {\n  use: <T>(Usable<T>) => T,\n};\n"
                                         "export function find(key: ?Id): ?Shape {\n  return keep;\n}\n"}
        write(self.root, files)
        new, record = scope_baseline.strip_es_file(self.root, "src/flow.js", set(files), REMOVED)
        self.assertNotIn("unread", record)
        self.assertEqual(self.edits(record), [(4, 4, "statement_removed", ["only"], ["src/gone2.ts"], ";")])
        # An import of a type of a removed file loads nothing: it stays, as TypeScript's does.
        self.assertEqual([(item["line"], item["why"]) for item in record["left_alone"]], [(5, "type_checking")])
        self.assertEqual(new.decode().split("\n")[3:6], [";", "import typeof {Shape} from './gone';",
                                                          "import {keep} from './stays';"])
        _, _, report, _ = scope_baseline.strip(self.root, list(files), plan(files, REMOVED))
        self.assertEqual(report["unread"], ["src/open.ts"])  # and no other
        # The other ways a file is not read, each said.
        (self.root / "src" / "bytes.ts").write_bytes(b"export const a = '\xff\xfe';\n")
        self.assertEqual(scope_baseline.strip_es_file(self.root, "src/bytes.ts", set(files) | {"src/bytes.ts"}, REMOVED)[1]["why"],
                         "it could not be read as text of UTF-8 (UnicodeDecodeError)")
        # A reader that fails on the text is not the text's encoding, and is not called so.
        with patch.object(es_imports, "statements", side_effect=RecursionError("deep")):
            self.assertEqual(scope_baseline.strip_es_file(self.root, "src/stays.ts", set(files), REMOVED)[1]["why"],
                             "it could not be read (RecursionError)")
        (self.root / "src" / "linked.ts").symlink_to("stays.ts")
        self.assertEqual(scope_baseline.strip_es_file(self.root, "src/linked.ts", set(files) | {"src/linked.ts"}, REMOVED)[1]["why"],
                         "it is a link, or larger than %d bytes" % scope_baseline.MAX_SOURCE)
        (self.root / "src" / "ways.ts").write_text("export const a = 1;\nawait /'/, run(), /'/;\n")
        self.assertEqual(scope_baseline.strip_es_file(self.root, "src/ways.ts", set(files) | {"src/ways.ts"}, REMOVED)[1]["why"],
                         "a slash or a < at line 2 may divide and compare, or begin a regular expression or an element, and "
                         "what stands around it does not say which")
        (self.root / "src" / "bracket.ts").write_text("export const list = [1, 2;\n")
        self.assertEqual(scope_baseline.strip_es_file(self.root, "src/bracket.ts", set(files) | {"src/bracket.ts"}, REMOVED)[1]["why"],
                         "a bracket does not close at line 1")

    def test_an_import_of_a_workspace_is_of_the_files_a_run_may_load_for_it(self):
        # Before: every file that a condition of a package's ``exports`` names was the import's, whatever the
        # condition and however the import loads. A kept file that imports the package then imported the file
        # of a condition no run has on unless it is asked to, and one that requires it the file ``import`` gets.
        files = {"package.json": '{"name": "root", "private": true, "workspaces": ["packages/*"]}\n',
                 "packages/lib/package.json": '{"name": "lib", "exports": {'
                                              '".": {"react-server": "./lib.server.js", "default": "./index.js"}, '
                                              '"./both": {"import": "./both.mjs", "require": "./both.cjs"}}}\n',
                 "packages/lib/index.js": "export default 1\n", "packages/lib/lib.server.js": "export default 2\n",
                 "packages/lib/both.mjs": "export default 1\n", "packages/lib/both.cjs": "module.exports = 1\n",
                 "src/uses.js": "import lib from 'lib'\nexport default lib\n",
                 "src/required.js": "const both = require('lib/both')\nmodule.exports = both\n",
                 "src/imported.js": "import both from 'lib/both'\nexport default both\n"}
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-conditions-")))
        write(root, files)
        removed = {"packages/lib/lib.server.js", "packages/lib/both.mjs"}
        found = {name: scope_baseline.strip_es_file(root, name, set(files), removed)[1]
                 for name in ("src/uses.js", "src/required.js", "src/imported.js")}
        self.assertEqual({name: (record["edits"], [item["removed_file"] for item in record["violations"]])
                          for name, record in found.items()},
                         {"src/uses.js": ([], []), "src/required.js": ([], []),
                          # An ``import`` may load by ``require`` or by ``import``: the file of either is its.
                          "src/imported.js": ([], ["packages/lib/both.mjs"])})

    def test_a_file_no_candidate_may_change_is_not_edited_and_blocks(self):
        made = plan(FILES, REMOVED)
        _, edits, report, _ = scope_baseline.strip(self.root, list(FILES), made, protected=["src/index.ts"])
        self.assertNotIn("src/index.ts", edits)
        self.assertEqual(report["refused"], [{"path": "src/index.ts", "edits": 2}])
        self.assertEqual(report["blocking"]["src/index.ts"], ["src/gone.ts", "src/gone2.ts"])

    def test_the_tree_is_built_without_the_removed_files_and_with_the_stripped_ones(self):
        def git(*arguments):
            return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                                   "-c", "commit.gpgsign=false", *arguments], cwd=self.root, check=True,
                                  capture_output=True, text=True).stdout.strip()
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "original")
        tree = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-tree-"))) / "tree"
        self.addCleanup(scope_baseline.remove, self.root, tree)
        scope_baseline.build(self.root, git("rev-parse", "HEAD"), tree, plan(FILES, REMOVED))
        self.assertFalse((tree / "src/gone.ts").exists())
        self.assertEqual((tree / "src/kept.ts").read_text(), STRIPPED_KEPT)
        self.assertEqual((tree / "src/stays.ts").read_text(), FILES["src/stays.ts"])


class ThroughAKeptFileTests(unittest.TestCase):
    """A name that a kept file hands on from a removed one, in the files that take it from the kept file."""

    FILES = {
        "package.json": '{"name": "library"}\n',
        "src/index.ts": "export { g, k } from './gone'\nexport * from './more'\nexport * from './gone2'\n"
                        "export { keep } from './stays'\n",
        "src/sub/index.ts": "export { g, keep as kept } from '../index'\nexport {\n  k,\n} from '../index'\n"
                            "export * from '../index'\n",
        "src/user.ts": "import { g, keep } from './index'\n"
                       "import { k, m } from './index'\n"
                       "import { s } from './index'\n"
                       "import { Shape, t } from './index'\n"
                       "import * as all from './index'\n"
                       "export const x = (shape: Shape) => g + keep + m + s + all.keep\n",
        "src/far.ts": "import { g, kept } from './sub'\nexport const y = kept\n",
        "src/more.ts": "export const m = 1\n",
        "src/stays.ts": "export const keep = 1\n",
        "src/gone.ts": "export const g = 1, k = 2\n",
        "src/gone2.ts": "export const s = 1, t = 2\nexport interface Shape { a: number }\n",
    }
    REMOVED = {"src/gone.ts", "src/gone2.ts"}

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-barrel-")))
        write(self.root, self.FILES)

    def stripped(self, name):
        new, record = scope_baseline.strip_es_file(self.root, name, set(self.FILES), self.REMOVED)
        return (None if new is None else new.decode()), record

    def test_a_name_the_file_writes_again_is_a_violation_that_names_the_kept_file(self):
        # Before: the barrel's own lines were taken out and the name was not followed: the importer kept its
        # statement, no violation was named, and the tree stood for the scope while the importer got nothing.
        text, record = self.stripped("src/user.ts")
        self.assertEqual([(item["line"], item["name"], item["removed_file"], item["through"], item["used_at_lines"])
                          for item in record["violations"]],
                         [(1, "g", "src/gone.ts", "src/index.ts", [6]),      # handed on by export { g } from
                          (3, "s", "src/gone2.ts", "src/index.ts", [6])])    # handed on by export * from
        # A name the file writes nowhere else leaves the braces, and the rest of the statement stays. A name
        # that is a type where it comes from stays, and a namespace of the kept file is not followed.
        self.assertEqual([(edit["line"], edit["kind"], edit["names"], edit["removed_modules"], edit["through"], edit["after"])
                          for edit in record["edits"]],
                         [(2, "names_removed", ["k"], ["src/gone.ts"], "src/index.ts", "import { m } from './index'"),
                          (4, "names_removed", ["t"], ["src/gone2.ts"], "src/index.ts", "import { Shape } from './index'")])
        self.assertEqual(text, self.FILES["src/user.ts"].replace("{ k, m }", "{ m }").replace("{ Shape, t }", "{ Shape }"))

    def test_a_name_is_followed_from_kept_file_to_kept_file_and_leaves_an_export_from(self):
        text, record = self.stripped("src/sub/index.ts")
        self.assertEqual([(edit["line"], edit["end_line"], edit["names"]) for edit in record["edits"]], [(1, 1, ["g"]), (2, 4, ["k"])])
        # Every line keeps its number; an export of nothing is left where every name went.
        self.assertEqual(text, "export { keep as kept } from '../index'\nexport {\n\n} from '../index'\nexport * from '../index'\n")
        self.assertEqual(record["violations"], [])
        text, record = self.stripped("src/far.ts")
        self.assertEqual((text, [edit["removed_modules"] for edit in record["edits"]]),
                         ("import { kept } from './sub'\nexport const y = kept\n", [["src/gone.ts"]]))

    def test_where_a_name_of_a_kept_file_comes_from(self):
        tree = es_imports.Tree(self.root, set(self.FILES))
        asked = [("src/index.ts", "g"), ("src/index.ts", "s"), ("src/index.ts", "Shape"), ("src/index.ts", "keep"),
                 ("src/index.ts", "m"), ("src/index.ts", "nothing"), ("src/sub/index.ts", "g"), ("src/sub/index.ts", "kept"),
                 ("src/sub/index.ts", "s"), ("src/stays.ts", "keep"), ("src/gone.ts", "g")]
        self.assertEqual([tree.lost(path, name, self.REMOVED) for path, name in asked],
                         ["src/gone.ts", "src/gone2.ts", "src/gone2.ts", None, None, None, "src/gone.ts", None,
                          "src/gone2.ts", None, "src/gone.ts"])

    def test_the_tree_does_not_stand_for_the_scope_while_a_kept_file_uses_such_a_name(self):
        _, edits, report, _ = scope_baseline.strip(self.root, list(self.FILES), plan(self.FILES, self.REMOVED))
        self.assertEqual(sorted(edits), ["src/far.ts", "src/index.ts", "src/sub/index.ts", "src/user.ts"])
        self.assertEqual(edits["src/index.ts"].decode(), ";\nexport * from './more'\n;\nexport { keep } from './stays'\n")
        self.assertEqual([(item["path"], item["name"], item["removed_module"], item["through"], item["capabilities"], item["at_import"])
                          for item in report["violations"]],
                         [("src/user.ts", "g", "src/gone.ts", "src/index.ts", ["gone"], True),
                          ("src/user.ts", "s", "src/gone2.ts", "src/index.ts", ["gone"], True)])
        self.assertEqual((report["blocking"], report["sound"]), ({"src/user.ts": ["src/gone.ts", "src/gone2.ts"]}, False))
        self.assertEqual((report["totals"]["statements_removed"], report["totals"]["statements_shortened"]), (2, 5))


class TakenWholeTests(unittest.TestCase):
    """A kept file that hands on names of a removed one, taken whole by another kept file."""

    FILES = {
        "package.json": '{"name": "library"}\n',
        "src/barrel.ts": "export * from './gone'\nexport { keep } from './stays'\n",
        "src/ns_lost.ts": "import * as B from './barrel'\nexport const x = B.g\n",
        "src/ns_kept.ts": "import * as B from './barrel'\nexport const x = B.keep\n",
        "src/ns_bare.ts": "import * as B from './barrel'\nexport const x = Object.keys(B)\n",
        "src/ns_idle.ts": "import * as B from './barrel'\nexport const x = 1\n",
        "src/req.js": "const { g } = require('./barrel')\nexport const x = g\n",
        "src/dyn.ts": "export const load = async () => (await import('./barrel')).g\n",
        "src/pass.ts": "export * as B from './barrel'\n",
        "src/stays.ts": "export const keep = 1\n",
        "src/gone.ts": "export const g = 1\nexport interface Shape { a: number }\n",
    }

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-whole-")))
        write(self.root, self.FILES)

    def violations(self, name, removed=("src/gone.ts",)):
        new, record = scope_baseline.strip_es_file(self.root, name, set(self.FILES), set(removed))
        self.assertIsNone(new)
        return [(item["line"], item["level"], item["name"], item["removed_file"], item["through"], item["used_at_lines"])
                for item in record["violations"]]

    def test_a_file_that_takes_such_a_kept_file_whole_is_a_violation_where_it_may_miss_a_name(self):
        # Before: only a name in braces was followed. A namespace, a require and an import() of the barrel gave
        # an empty record, and the tree stood for the scope while the file read undefined.
        self.assertEqual(self.violations("src/ns_lost.ts"), [(1, "module", "B", "src/gone.ts", "src/barrel.ts", [2])])
        self.assertEqual(self.violations("src/ns_bare.ts"), [(1, "module", "B", "src/gone.ts", "src/barrel.ts", [2])])
        self.assertEqual(self.violations("src/req.js"), [(1, "module", "./barrel", "src/gone.ts", "src/barrel.ts", [1])])
        self.assertEqual(self.violations("src/dyn.ts"), [(1, "function", "./barrel", "src/gone.ts", "src/barrel.ts", [1])])
        self.assertEqual(self.violations("src/pass.ts"), [(1, "module", "B", "src/gone.ts", "src/barrel.ts", [1])])
        # A namespace of which the file reads only what the kept file still has, or which it never writes: nothing.
        self.assertEqual((self.violations("src/ns_kept.ts"), self.violations("src/ns_idle.ts")), ([], []))
        # Nor where the kept file loses nothing.
        self.assertEqual(self.violations("src/ns_lost.ts", removed=()), [])

    def test_what_a_kept_file_loses(self):
        tree = es_imports.Tree(self.root, set(self.FILES))
        self.assertEqual((tree.loses("src/barrel.ts", {"src/gone.ts"}), tree.loses("src/barrel.ts", {"src/stays.ts"}),
                          tree.loses("src/pass.ts", {"src/gone.ts"}), tree.loses("src/stays.ts", {"src/gone.ts"})),
                         ({"g": "src/gone.ts"}, {"keep": "src/stays.ts"}, {}, {}))
        # A removed file that does not say what it has may have any name: then every member may be missed.
        files = {**self.FILES, "src/gone.ts": "module.exports = make()\n"}
        write(self.root, files)
        self.assertEqual(es_imports.Tree(self.root, set(files)).loses("src/barrel.ts", {"src/gone.ts"}), {"*": "src/gone.ts"})
        self.assertEqual([item[2:5] for item in self.violations("src/ns_kept.ts")], [("B", "src/gone.ts", "src/barrel.ts")])

    def test_the_tree_does_not_stand_for_the_scope(self):
        _, edits, report, _ = scope_baseline.strip(self.root, list(self.FILES), plan(self.FILES, {"src/gone.ts"}))
        self.assertEqual(sorted(edits), ["src/barrel.ts"])
        self.assertEqual((sorted(report["blocking"]), report["sound"]),
                         (["src/ns_bare.ts", "src/ns_lost.ts", "src/pass.ts", "src/req.js"], False))
        self.assertEqual({item["through"] for item in report["violations"]}, {"src/barrel.ts"})


class SettledByTheTreeTests(unittest.TestCase):
    FILES = {
        "package.json": '{"name": "library"}\n',
        "tsconfig.json": '{"compilerOptions": {"paths": {"@/*": ["src/*"]}}}\n',
        "src/kept.ts": "import { Shape as Form } from './gone'\n"
                       "import { Shape, Model } from './gone'\n"
                       "import { helper } from '@/gone'\n"
                       "import { other } from '@/gone'\n"
                       "export const area = (form: Form, shape: Shape, model: Model) => other\n",
        "src/kept.js": "import { Shape } from './gone'\nexport const read = (shape) => Shape\n",
        "src/again.ts": "import { Shape } from './gone'\nimport { Shape as Form } from './gone'\nexport { Shape }\n"
                        "export const area = (form: Form) => 1\n",
        "src/gone.ts": "export interface Shape { a: number }\nexport class Model {}\nexport const helper = 1, other = 2\n",
    }

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-es-tree-")))
        write(self.root, self.FILES)

    def test_an_import_of_a_name_the_removed_file_exports_as_a_type_alone_is_left_as_it_is(self):
        # Before: ``Form`` is written in a type, so the import counted as used and the file blocked the tree.
        new, record = scope_baseline.strip_es_file(self.root, "src/kept.ts", set(self.FILES), {"src/gone.ts"})
        self.assertEqual([(item["line"], item["why"], item["names"]) for item in record["left_alone"]],
                         [(1, "type_checking", ["Form"])])
        # One of whose names the removed file exports as a class is an import that loads: a violation as before.
        self.assertEqual([(item["line"], item["name"], item["removed_file"]) for item in record["violations"]],
                         [(2, "Shape", "src/gone.ts"), (2, "Model", "src/gone.ts"), (4, "other", "src/gone.ts")])
        # A removed file named by a path of tsconfig.json is found as one named by its place is.
        self.assertEqual([(edit["line"], edit["names"], edit["removed_modules"]) for edit in record["edits"]],
                         [(3, ["helper"], ["src/gone.ts"])])
        self.assertEqual(new.decode(), self.FILES["src/kept.ts"].replace("import { helper } from '@/gone'", ";"))

    def test_an_import_of_a_name_the_file_exports_again_is_not_left_as_one_of_types(self):
        # Before: ``import { Shape } from "./gone"; export { Shape }`` was left alone as an import of types. A
        # compiler that sees one file keeps it, so the kept file does not load without the removed one.
        _, record = scope_baseline.strip_es_file(self.root, "src/again.ts", set(self.FILES), {"src/gone.ts"})
        self.assertEqual(([(item["line"], item["name"], item["used_at_lines"]) for item in record["violations"]],
                          [item["line"] for item in record["left_alone"]]), ([(1, "Shape", [3])], [2]))

    def test_with_a_setting_that_keeps_imports_a_statement_of_marked_names_becomes_an_import_of_types(self):
        files = {**self.FILES, "tsconfig.json": '{"compilerOptions": {"verbatimModuleSyntax": true, "paths": {"@/*": ["src/*"]}}}\n',
                 "src/marked.ts": "import { type Shape } from './gone'\nimport { Shape as Form } from './gone'\n"
                                  "export const area = (shape: Shape) => 1\n"}
        write(self.root, files)
        new, record = scope_baseline.strip_es_file(self.root, "src/marked.ts", set(files), {"src/gone.ts"})
        # The first is written out as ``import {} from`` and loads the removed file: it becomes ``import type``.
        # The second is not erased under the setting: its name is written nowhere else, and it goes.
        self.assertEqual(([(edit["line"], edit["kind"], edit["after"]) for edit in record["edits"]], record["left_alone"]),
                         ([(1, "names_removed", "import type { Shape } from './gone';"), (2, "statement_removed", ";")], []))
        self.assertEqual(new.decode(), "import type { Shape } from './gone';\n;\nexport const area = (shape: Shape) => 1\n")

    def test_an_import_that_is_a_file_of_the_project_and_a_package_is_not_stripped(self):
        # With baseUrl, ``config`` is src/config.ts to TypeScript; a lock file that names a package config makes
        # it a package to Node. Nothing says which one a run loads, so the statement is left as it is.
        files = {"package.json": '{"name": "library"}\n', "tsconfig.json": '{"compilerOptions": {"baseUrl": "src"}}\n',
                 "src/kept.ts": "import config from 'config'\nexport const x = 1\n", "src/config.ts": "export default 1\n"}
        write(self.root, files)
        new, record = scope_baseline.strip_es_file(self.root, "src/kept.ts", set(files), {"src/config.ts"})
        self.assertEqual((new, [edit["names"] for edit in record["edits"]]), (b";\nexport const x = 1\n", [["config"]]))
        locked = {**files, "package-lock.json": '{"lockfileVersion": 3, "packages": {"node_modules/config": {}}}\n'}
        write(self.root, locked)
        new, record = scope_baseline.strip_es_file(self.root, "src/kept.ts", set(locked), {"src/config.ts"})
        self.assertEqual((new, record), (None, {"edits": [], "violations": [], "left_alone": [], "star_losses": []}))

    def test_in_a_javascript_file_nothing_erases_an_import(self):
        _, record = scope_baseline.strip_es_file(self.root, "src/kept.js", set(self.FILES), {"src/gone.ts"})
        self.assertEqual((record["left_alone"], [item["name"] for item in record["violations"]]), ([], ["Shape"]))

    def test_the_tree_reads_what_the_removed_file_exports_before_it_goes(self):
        _, edits, report, _ = scope_baseline.strip(self.root, list(self.FILES), plan(self.FILES, {"src/gone.ts"}))
        self.assertEqual((sorted(edits), report["totals"]["left_alone"], report["totals"]["violations"]), (["src/kept.ts"], 2, 5))
        self.assertEqual(report["blocking"], {"src/again.ts": ["src/gone.ts"], "src/kept.js": ["src/gone.ts"],
                                              "src/kept.ts": ["src/gone.ts"]})


class ScriptsOfAPythonProjectTests(unittest.TestCase):
    """A script that a Python package serves to a browser: no package.json stands above it."""

    FILES = {"pkg/__init__.py": "from .gone import g1\nfrom .kept import a\n", "pkg/kept.py": "a = 1\n", "pkg/gone.py": "g1 = 1\n",
             "pkg/static/app.js": 'import { draw } from "./lib.js"\ndraw()\n', "pkg/static/lib.js": "export const draw = () => 1\n"}
    REMOVED = {"pkg/gone.py", "pkg/static/lib.js"}

    def test_the_tree_of_a_python_project_leaves_its_scripts_as_they_are(self):
        # After the first half such a script was stripped like a module of a Node project: its import of a
        # removed script was a violation, the file blocked, and the tree no longer stood for the scope for a
        # file no check of the project loads.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-scripts-")))
        write(root, self.FILES)
        with patch.object(es_imports, "statements", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            _, edits, report, _ = scope_baseline.strip(root, list(self.FILES), plan(self.FILES, self.REMOVED))
        self.assertEqual((sorted(edits), report["violations"], report["blocking"], report["sound"]),
                         (["pkg/__init__.py"], [], {}, True))
        self.assertNotIn("kept_node_files", report["totals"])
        # With a package.json above it the script is source of a Node project, and is read.
        files = {**self.FILES, "package.json": '{"name": "assets"}\n'}
        write(root, files)
        _, _, report, _ = scope_baseline.strip(root, list(files), plan(files, self.REMOVED))
        self.assertEqual((report["totals"]["kept_node_files"], [item["path"] for item in report["violations"]], report["sound"]),
                         (1, ["pkg/static/app.js"], False))


class PythonTreeTests(unittest.TestCase):
    def test_a_python_project_gets_the_tree_it_got_and_the_reader_is_never_asked(self):
        files = {"pkg/__init__.py": "from .gone import g1\nfrom .kept import a\n", "pkg/kept.py": "a = 1\n",
                 "pkg/uses.py": "from .gone import g1\nX = g1\n", "pkg/gone.py": "g1 = 1\n"}
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-baseline-python-")))
        write(root, files)
        with patch.object(es_imports, "statements", side_effect=AssertionError("asked")), \
                patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            _, edits, report, _ = scope_baseline.strip(root, list(files), plan(files, {"pkg/gone.py"}))
        self.assertEqual(edits, {"pkg/__init__.py": b"pass\nfrom .kept import a\n"})
        self.assertEqual(report["totals"], {
            "kept_python_files": 3, "files_changed": 1, "statements_removed": 1, "statements_shortened": 0, "all_edits": 0,
            "names_removed": 1, "violations": 1, "violations_at_import": 1, "left_alone": 0, "unread": 0, "refused": 0,
            "removed_source": 1, "removed_resources": 0})
        self.assertEqual(list(report["files"]["pkg/uses.py"]["violations"][0]), [
            "line", "end_line", "statement", "level", "name", "removed_module", "used_at_lines", "uses_only_inside_functions"])


if __name__ == "__main__":
    unittest.main()
