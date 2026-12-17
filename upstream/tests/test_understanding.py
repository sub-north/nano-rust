# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Binding a manifest to the structure index: the block, the report, the refusals, the source check."""

import copy
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import code_index_fixture as fixture
import understanding_fixture as shapes
from nanolize.capabilities import discover_capabilities, plan_capabilities, replan
from nanolize.repository import collect_snapshot
from nanolize.understanding import (
    NEXT_STEPS,
    TOOL,
    bind_understanding,
    bindable,
    earlier_block,
    normalize_understanding,
    validate_understanding_source,
)

GRAPHIFY_BLOCK = {
    "schema_version": 1, "provider": "graphify", "review_status": "owner_reviewed", "behavior_verified": False,
    "graph_sha256": "a" * 64, "graph_schema_version": 1, "graphify_version": "0.9.100",
    "source": {"git_head": "c" * 40, "files": {"shapes/base.py": "b" * 64}, "content_sha256": "d" * 64},
    "nodes": [], "relations": [], "coverage": {"source_files": 1, "mapped_source_files": 1, "unmapped_source_files": 0},
    "diagnostics": [],
}


class Project(unittest.TestCase):
    """The sample project as a repository with one commit, and its recorded index beside it."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-understanding-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.index, self.head = shapes.checkout(self.base)
        self.manifest = shapes.manifest()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), "-c", "user.name=nanolize test",
                               "-c", "user.email=nanolize@example.invalid", "-c", "commit.gpgsign=false",
                               "-c", "core.hooksPath=/dev/null", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, message="A change"):
        self.git("add", "--all")
        self.git("commit", "-qm", message)
        self.head = self.git("rev-parse", "HEAD")
        return self.head

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def bind(self, index=None, **options):
        manifest = options.pop("manifest", self.manifest)
        if not options:
            options = {"index_path": self.index if index is None else index}
        return bind_understanding(self.root, manifest, **options)

    def bound(self, **options):
        result = self.bind(**options)
        self.assertEqual(result["status"], "bound", result)
        return result

    def block(self, **options):
        return self.bound(**options)["manifest"]["understanding"]

    def refused(self, reason, stopped=False, **options):
        """An unbound result with ``reason``: an answer with what to do next, never an exception.
        ``stopped``: a review of the checkout is refused whatever is selected for something the
        snapshot found, so the step is the one of an incomplete snapshot, whatever the reason."""
        result = self.bind(**options)
        self.assertEqual((result["status"], result.get("reason")), ("unbound", reason), result)
        self.assertEqual(set(result), {"status", "reason", "next_step", "detail"})
        step = "source_incomplete" if stopped else reason
        self.assertEqual(result["next_step"], NEXT_STEPS[step])
        # From every reason but four the run goes on unbound: a job does not start beside an untracked file,
        # and a review of a checkout whose snapshot is incomplete, that holds a submodule or has no commit
        # is refused.
        self.assertIn({"source_untracked": "A job does not start",
                       "source_incomplete": "A review of this checkout is refused for the same reason",
                       "source_submodule": "there is no going on unbound",
                       "source_not_committed": "there is no going on unbound"}.get(step, "plan it unbound"),
                      result["next_step"])
        return result


class BlockTests(Project):
    def test_the_block_of_the_sample_project(self):
        result = self.bound()
        manifest, block = result["manifest"], result["manifest"]["understanding"]
        # The host's manifest is returned as it was given, with the block added.
        self.assertEqual({key: value for key, value in manifest.items() if key != "understanding"}, shapes.MANIFEST)
        self.assertEqual(self.manifest, shapes.MANIFEST, "the manifest that was given is not changed")
        self.assertEqual(set(block), {"schema_version", "provider", "review_status", "behavior_verified", "graph_sha256",
                                      "tool", "source", "ownership_sha256", "nodes", "relations", "coverage", "diagnostics"})
        self.assertEqual((block["schema_version"], block["provider"], block["review_status"], block["behavior_verified"]),
                         (2, "codegraph", "owner_reviewed", False))
        self.assertEqual(block["tool"], {"version": "1.6.4", "extraction_version": "29"})
        # Which pairs, with how many references of each kind, how many of them written in an __init__, and
        # how many that import a whole module: the import of shapes/plugins in shapes/__init__.py is the one.
        relations = {(item["source"], item["target"]): (item["counts"], item["from_init"], item["modules"])
                     for item in block["relations"]}
        self.assertEqual(relations, shapes.RELATIONS)
        self.assertEqual(relations[("core", "plugins")], ({"imports": 1}, 1, 1))
        self.assertEqual([(item["source"], item["target"]) for item in block["relations"]], sorted(shapes.RELATIONS))
        self.assertEqual({(item["kind"], item["evidence"]) for item in block["relations"]}, {("related", "extracted")})
        self.assertEqual([tuple(item) for item in block["relations"]],
                         [("source", "target", "kind", "evidence", "counts", "from_init", "modules")] * len(shapes.RELATIONS))
        self.assertEqual(block["nodes"], [
            {"capability_id": "base", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 4},
            {"capability_id": "core", "kind": "capability", "files": 3, "indexed_files": 3, "symbols": 6},
            {"capability_id": "circle", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 3},
            {"capability_id": "square", "kind": "capability", "files": 3, "indexed_files": 3, "symbols": 4},
            {"capability_id": "plugins", "kind": "capability", "files": 2, "indexed_files": 2, "symbols": 0},
            {"capability_id": "render", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 1},
            {"capability_id": "draw", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 1},
            {"capability_id": "tools", "kind": "capability", "files": 2, "indexed_files": 1, "symbols": 1}])
        self.assertEqual(block["coverage"], {"source_files": 14, "mapped_source_files": 14, "unmapped_source_files": 0,
                                             "unindexed_source_files": 1})
        # The source binding is nanolize's own: every file that is no test, by its bytes, and the commit.
        self.assertEqual(block["source"]["git_head"], self.head)
        self.assertNotIn("tests/test_shapes.py", block["source"]["files"])
        self.assertEqual(block["source"]["files"]["shapes/config/default.yaml"],
                         hashlib.sha256((self.root / "shapes/config/default.yaml").read_bytes()).hexdigest())
        ids = [node["id"] for node in manifest["capabilities"]]
        self.assertEqual(normalize_understanding(block, ids), block)
        # No place of this machine is in the manifest, and none in the report of an index given as a file.
        self.assertNotIn(str(self.base), json.dumps(result))

    def test_the_report_holds_what_the_manifest_does_not(self):
        result = self.bound()
        report, block = result["report"], result["manifest"]["understanding"]
        self.assertEqual(set(report["sites"]), {a + " -> " + b for a, b in shapes.RELATIONS})
        for (a, b), (counts, _, _) in shapes.RELATIONS.items():
            found = report["sites"][a + " -> " + b]
            self.assertEqual(len(found), sum(counts.values()), (a, b))  # every site of every fact pair
            self.assertEqual({kind: sum(1 for site in found if site["kind"] == kind) for kind in counts}, counts)
        # A module imported whole is marked, and a named import has the file and the name.
        self.assertEqual(report["sites"]["core -> plugins"], [
            {"path": "shapes/__init__.py", "line": 6, "kind": "imports", "to": "shapes/plugins/__init__.py", "module": True}])
        self.assertEqual(report["sites"]["core -> circle"], [
            {"path": "shapes/__init__.py", "line": 3, "kind": "imports", "to": "shapes/circle.py"},
            {"path": "shapes/__init__.py", "line": 3, "kind": "imports", "to": "shapes/circle.py", "name": "Circle"}])
        self.assertEqual(report["not_indexed"], ["scripts/build.sh"])
        self.assertEqual(report["declared_without_edge"], ["draw -> base"])
        # Keeping core does not keep circle, plugins or square (its __init__ names them), nor render draw.
        self.assertEqual(report["undeclared_pairs"], ["core -> circle", "core -> plugins", "core -> square", "render -> draw"])
        self.assertEqual(report["counts"], {"capabilities": 8, "fact_pairs": 15, "fact_references": 37, "hint_pairs": 2,
                                            "hint_only_pairs": 1, "hint_references": 2})
        self.assertEqual((report["graph_sha256"], report["ownership_sha256"], report["coverage"]),
                         (block["graph_sha256"], block["ownership_sha256"], block["coverage"]))
        self.assertEqual(report["indexed_at_commit"], self.head)
        self.assertEqual(self.bound(index=fixture.load(self.base / "odd.db", commit="not a commit"))["report"]["indexed_at_commit"], None)
        self.assertFalse(report["behavior_verified"])
        # The digest the report is named by is the one a plan of the bound manifest has.
        plan = plan_capabilities(self.root, result["manifest"], excluded=[])
        self.assertEqual(report["manifest_sha256"], plan["manifest_sha256"])
        # None of it is in the manifest: no file of a site, no name, no line.
        text = json.dumps({key: value for key, value in block.items() if key != "source"})
        for private in ("shapes/", "Circle", "draw_text", "build.sh", "line"):
            self.assertNotIn(private, text)

    def test_the_whole_module_import_is_told_from_named_imports_and_a_star_import_is_marked(self):
        # With units a capability of its own, the star import of shapes/__init__.py crosses capabilities.
        manifest = shapes.manifest()
        manifest["capabilities"][1]["paths"].remove("shapes/units.py")
        manifest["capabilities"].append({"id": "units", "label": "Units", "paths": ["shapes/units.py"]})
        result = self.bound(manifest=manifest)
        relations = {(item["source"], item["target"]): item for item in result["manifest"]["understanding"]["relations"]}
        self.assertEqual((relations[("core", "units")]["counts"], relations[("core", "units")]["from_init"],
                          relations[("core", "units")]["modules"]), ({"imports": 1}, 1, 1))
        self.assertEqual(result["report"]["sites"]["core -> units"], [
            {"path": "shapes/__init__.py", "line": 7, "kind": "imports", "to": "shapes/units.py", "module": True, "name": "*"}])
        # square imports a name of units: the edge to the file of a named import is no whole-module import.
        self.assertEqual((relations[("square", "units")]["counts"], relations[("square", "units")]["modules"]),
                         ({"imports": 2, "calls": 1}, 0))
        # The C++ include inside one capability relates nothing; in two it is a whole-file import.
        manifest["capabilities"][3]["paths"] = ["shapes/square.py", "shapes/native/area.cpp"]
        manifest["capabilities"].append({"id": "header", "label": "Header", "paths": ["shapes/native/area.h"]})
        relations = {(item["source"], item["target"]): item for item in self.block(manifest=manifest)["relations"]}
        self.assertEqual((relations[("square", "header")]["counts"], relations[("square", "header")]["modules"]),
                         ({"imports": 1}, 1))

    def test_a_named_import_is_no_whole_module_import_whatever_else_the_index_holds(self):
        def relation(index, pair=("core", "plugins")):
            found = {(item["source"], item["target"]): item for item in self.block(index=index)["relations"]}
            return {key: found[pair][key] for key in ("counts", "from_init", "modules")}

        def copy(name):
            return fixture.load(self.base / (name + ".db"), commit=self.head)

        # A name whose definition the index does not have (one the module only passes on): the import's
        # only edge leads to the module's file, and it is still an import of a name.
        index = copy("passed-on")
        symbol = "kind = 'imports' AND line = 4 AND metadata LIKE '%\"refName\":\"Shape\"%' AND source = 'file:shapes/circle.py'"
        self.assertEqual(len(shapes.rows(index, "edges", symbol)), 1)
        shapes.change(index, "DELETE FROM edges WHERE " + symbol)
        self.assertEqual(relation(index, ("circle", "base")), {"counts": {"imports": 1, "extends": 1}, "from_init": 0, "modules": 0})
        # A hint edge on the line of a whole-module import (a name match of the index's) changes nothing of
        # the block: not the pair's whole-module count, not the digest.
        index = copy("guessed")
        shapes.change(index, "INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/__init__.py', "
                      "id, 'imports', ?, 6, 14 FROM nodes WHERE name = 'create'",
                      '{"confidence":0.9,"resolvedBy":"exact-match","refName":"plugins"}')
        self.assertEqual(relation(index), {"counts": {"imports": 1}, "from_init": 1, "modules": 1})
        self.assertEqual(self.block(index=index), self.block())
        # A statement of a language whose text is not read (the include) is whole when no fact edge of it
        # leads to a definition, and a Python statement without a recorded name falls back to the same.
        unnamed = "UPDATE edges SET metadata = '{\"resolvedBy\":\"import\"}' WHERE kind = 'imports' AND source = ?"
        guess = ("INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/__init__.py', id, "
                 "'imports', '{\"resolvedBy\":\"exact-match\"}', 6, 14 FROM nodes WHERE name = 'create'")
        index = copy("unnamed")
        shapes.change(index, unnamed + " AND line = 6", "file:shapes/__init__.py")
        self.assertEqual(relation(index), {"counts": {"imports": 1}, "from_init": 1, "modules": 1})
        shapes.change(index, unnamed, "file:shapes/circle.py")
        self.assertEqual(relation(index, ("circle", "base"))["modules"], 0)
        # There too a hint edge of the statement decides nothing.
        shapes.change(index, guess)
        self.assertEqual(relation(index), {"counts": {"imports": 1}, "from_init": 1, "modules": 1})
        # Two import statements whose lines overlap: the narrowest one that covers the line, whatever the
        # order the rows of the index come in. (Here the wider one imports names, the narrower a module.)
        lines = fixture.INDEX.read_text(encoding="utf-8").splitlines()
        blocks = []
        for name, ordered in (("forward", lines), ("backward", lines[::-1])):
            (self.base / (name + ".jsonl")).write_text("\n".join(ordered) + "\n", encoding="utf-8")
            index = fixture.load(self.base / (name + ".db"), source=self.base / (name + ".jsonl"), commit=self.head)
            shapes.change(index, "UPDATE nodes SET end_line = 6 WHERE kind = 'import' AND file_path = 'shapes/__init__.py' "
                          "AND start_line = 5")
            shapes.change(index, unnamed + " AND line = 6", "file:shapes/__init__.py")
            self.assertEqual(relation(index), {"counts": {"imports": 1}, "from_init": 1, "modules": 1})
            blocks.append(json.dumps(self.block(index=index)))
        self.assertEqual(blocks[0], blocks[1])

    def test_what_a_whole_module_import_is_is_one_rule_for_the_bind_and_the_scope_check(self):
        from nanolize import scope_check, understanding
        rule = understanding.whole_module_import
        # The rule, case by case: the statement's text and language as the index records them, the name the
        # index resolved for the edge, whether a fact edge of the statement leads to a definition.
        commented = "from .circle import (  # the names, no longer import *\n    Circle,\n)"
        for text, language, reference, named, expected in (
                ("from . import plugins", "python", "plugins", False, (True, False)),
                ("from . import builtin as _builtin", "python", "_builtin", False, (True, False)),
                ("from .base import Shape", "python", ".base", True, (False, False)),
                ("from .base import Shape", "python", ".base", False, (False, False)),  # a name the index did not find
                ("from shapes import Circle, create, render", "python", "render", True, (True, False)),  # a module among names
                ("from shapes import Circle, create, render", "python", "shapes", True, (False, False)),
                ("from .units import *", "python", ".units", False, (True, True)),
                ("from .units import (*)", "python", ".units", False, (True, True)),
                # A star is the statement's names, not a word of a comment the index keeps in its text.
                (commented, "python", ".circle", True, (False, False)),
                ("from .circle import Circle  # replaces: from .circle import *", "python", ".circle", False, (False, False)),
                ("import shapes.render", "python", "shapes.render", False, (True, False)),
                ("import shapes.render as drawn", "python", None, True, (True, False)),
                ("from .base import Shape", "python", None, True, (False, False)),  # no resolved name: by the edges
                ("from . import plugins", "python", None, False, (True, False)),
                # What the rule cannot tell, and says so: the index resolves one name for the edge to a package
                # and for the edge to its submodule of the same name, and such an edge counts with the names. (A
                # module named in full, app/config/config.py, has that shape too and is the module itself.)
                ("from plugins import plugins", "python", "plugins", False, (False, False)),
                ("from app.config.config import config", "python", "app.config.config", True, (False, False)),
                ("from tqdm import tqdm", "python", "tqdm", False, (False, False)),
                ('#include "area.h"', "cpp", None, False, (True, False)),
                ('#include "area.h"', "cpp", "area.h", True, (False, False)),
                # Another language's statement is not read: whole when none of its edges leads to a definition,
                # and never a star (the star of a Python statement is all this version tells apart).
                ("import * as shapes from './shapes'", "javascript", None, False, (True, False)),
                ("import { a } from './import *'", "typescript", "./x", True, (False, False)),
                ("", "", None, False, (True, False)),  # an edge the index has no statement for
                ("", "", "create", True, (False, False))):
            with self.subTest(text=text, reference=reference, named=named):
                self.assertEqual(rule(text, language, reference, named), expected)

        def both(index):
            """What the bind and the scope check each call a whole-module import in ``index``, as (source
            file, target file, by a star): the bind with every file a capability of its own."""
            snapshot = collect_snapshot(self.root)
            inventory = set(understanding._binding(snapshot)["files"]) & {
                name for name, entry in snapshot["files"].items() if entry["kind"] == "source"}
            rows = understanding._read_index(index)
            facts = understanding._relations(rows["nodes"], rows["edges"], inventory, {name: [name] for name in inventory})[0]
            bound = {(first, second, site.get("name") == "*") for (first, second), found in facts.items()
                     for _, site, _, whole in found if whole}
            graph = scope_check._index_references(scope_check._read_index(index), inventory)
            checked = {(*pair, False) for pair in graph["whole"]} | {(*pair, True) for pair in graph["star"]}
            return bound, checked

        with patch.object(understanding, "whole_module_import", wraps=rule) as asked:
            bound, checked = both(self.index)
            edges = asked.call_count
        self.assertEqual(bound, checked)
        self.assertEqual(bound, {("shapes/__init__.py", "shapes/plugins/__init__.py", False),
                                 ("shapes/plugins/__init__.py", "shapes/plugins/builtin.py", False),
                                 ("shapes/native/area.cpp", "shapes/native/area.h", False),
                                 ("shapes/__init__.py", "shapes/units.py", True)})
        self.assertGreater(edges, 0)
        self.assertEqual(edges % 2, 0)  # each of the two asked the rule about every import edge to a file
        # A statement that imports a module among names: the edge to the module is a whole-module import,
        # the one to the package the names come from is not. (Judged statement by statement, as the check
        # did before it asked the bind's rule, such a statement imported no module whole.)
        mixed = fixture.load(self.base / "mixed.db", commit=self.head)
        shapes.change(mixed, "UPDATE nodes SET signature = 'from shapes import Circle, create, render' WHERE kind = 'import' "
                      "AND file_path = 'tools/report.py' AND start_line = 2")
        shapes.change(mixed, "INSERT INTO edges (source, target, kind, metadata, line, col) VALUES ('file:tools/report.py', "
                      "'file:shapes/render.py', 'imports', ?, 2, 0)", '{"confidence":0.9,"resolvedBy":"import","refName":"render"}')
        bound, checked = both(mixed)
        self.assertEqual(bound, checked)
        self.assertIn(("tools/report.py", "shapes/render.py", False), bound)
        self.assertNotIn(("tools/report.py", "shapes/__init__.py", False), bound)
        # A comment in a statement's text makes no star import, for the bind (whose count is in the block and so
        # in the manifest's digest) or for the check.
        said = fixture.load(self.base / "commented.db", commit=self.head)
        shapes.change(said, "UPDATE nodes SET signature = ? WHERE kind = 'import' AND file_path = 'shapes/__init__.py' "
                      "AND start_line = 3", commented)
        self.assertEqual(both(said), both(self.index))
        self.assertEqual(self.block(index=said)["relations"], self.block()["relations"])

    def test_hint_edges_are_absent_from_the_block_and_present_in_the_report(self):
        result = self.bound()
        block, report = result["manifest"]["understanding"], result["report"]
        pairs = {(item["source"], item["target"]) for item in block["relations"]}
        # tools/report.py calls a method on a value whose type the index guessed: the only edge tools -> base.
        self.assertNotIn(("tools", "base"), pairs)
        self.assertEqual(report["hints"], {
            "render -> base": {"counts": {"calls": 1}, "sites": [
                {"path": "shapes/render.py", "line": 8, "kind": "calls", "to": "shapes/base.py",
                 "name": "Shape::describe", "resolved_by": "instance-method"}]},
            "tools -> base": {"counts": {"calls": 1}, "sites": [
                {"path": "tools/report.py", "line": 10, "kind": "calls", "to": "shapes/base.py",
                 "name": "Shape::describe", "resolved_by": "instance-method"}]}})
        # The hint between render and base is not counted with that pair's facts either.
        self.assertEqual(shapes.RELATIONS[("render", "base")][0], {"imports": 2})
        self.assertNotIn("tools -> base", report["sites"])
        self.assertNotIn("tools -> base", report["undeclared_pairs"])
        # An edge the index resolved by a qualified name, by a way this version does not know, or without
        # saying how, is a hint: the call render -> draw then leaves the block.
        edge = "kind = 'calls' AND line = 8 AND metadata LIKE '%draw_text%'"
        for resolution in ('"qualified-name"', '"exact-match"', '"a-way-of-a-later-version"', "null", "7"):
            with self.subTest(resolution=resolution):
                index = fixture.load(self.base / ("hint-%d.db" % len(list(self.base.glob("hint-*")))), commit=self.head)
                self.assertEqual(len(shapes.rows(index, "edges", edge)), 1)
                shapes.change(index, "UPDATE edges SET metadata = ? WHERE " + edge,
                              '{"confidence":0.9,"resolvedBy":%s,"refName":"draw_text"}' % resolution)
                changed = self.bound(index=index)
                self.assertNotIn(("render", "draw"), {(item["source"], item["target"])
                                                      for item in changed["manifest"]["understanding"]["relations"]})
                self.assertEqual(changed["report"]["hints"]["render -> draw"]["counts"], {"calls": 1})
                self.assertNotIn("render -> draw", changed["report"]["undeclared_pairs"])
        # file-path is the other way that counts as a fact (an include found by its path).
        index = fixture.load(self.base / "file-path.db", commit=self.head)
        shapes.change(index, "UPDATE edges SET metadata = ? WHERE " + edge, '{"resolvedBy":"file-path"}')
        self.assertEqual(self.block(index=index)["relations"], block["relations"])

    def test_a_hint_edge_of_a_kind_that_is_not_read_reaches_no_block(self):
        # The tool writes kinds of edges this version does not read (implements, overrides, ...). One that
        # the index guessed by a name, or resolved in a way it does not say, is a hint like any other:
        # before, it was counted into the block's diagnostic, and the manifest had another digest for it.
        first = self.bound()
        edge = ("INSERT INTO edges (source, target, kind, metadata, line, col) "
                "VALUES ('file:tools/report.py', 'file:shapes/base.py', ?, ?, 3, 0)")
        for number, metadata in enumerate(('{"confidence":0.5,"resolvedBy":"exact-match","refName":"Shape"}',
                                           '{"resolvedBy":"instance-method"}', "{}", None, "{not json")):
            with self.subTest(metadata=metadata):
                index = fixture.load(self.base / ("guessed-kind-%d.db" % number), commit=self.head)
                shapes.change(index, edge, "implements", metadata)
                result = self.bound(index=index)
                self.assertEqual(result["manifest"], first["manifest"])
                self.assertEqual(result["report"]["manifest_sha256"], first["report"]["manifest_sha256"])
                self.assertEqual(result["report"]["hints"], first["report"]["hints"])
        # The same edge resolved through an import is a fact of a kind that is not read: left out, and said.
        # A kind that is no plain word is said as "other".
        index = fixture.load(self.base / "resolved-kind.db", commit=self.head)
        for kind in ("implements", "implements", "odd kind"):
            shapes.change(index, edge, kind, '{"resolvedBy":"import"}')
        shapes.change(index, edge, "returns", '{"resolvedBy":"file-path"}')
        shapes.change(index, edge, "returns", '{"resolvedBy":"qualified-name"}')
        block = self.block(index=index)
        self.assertEqual(block["diagnostics"][-1], {"code": "unread_edge_kinds", "message":
                         "References of kinds this version does not read were left out: implements (2), other (1), returns (1)."})
        self.assertEqual({**block, "diagnostics": block["diagnostics"][:-1]}, first["manifest"]["understanding"])

    def test_the_second_of_two_includes_in_a_row_is_read_as_its_own_statement(self):
        # The index ends an include on the line after it: the include of line 1 covers lines 1 to 2, the one of
        # line 2 lines 2 to 3. The first one here brings a definition in, so it is no import of a whole file; the
        # second one is. Before, the edge of line 2 was read as part of the first statement.
        index = fixture.load(self.base / "includes.db", commit=self.head)
        self.assertEqual([row[6:8] for row in shapes.rows(index, "nodes", "kind = 'import' AND file_path = 'shapes/native/area.cpp'")],
                         [(1, 2)])  # (start_line, end_line) of the recorded include
        shapes.change(index, "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, "
                      "start_column, end_column, signature, updated_at) VALUES ('import:second', 'import', 'units.h', "
                      "'units.h', 'shapes/native/area.cpp', 'cpp', 2, 3, 0, 0, '#include \"units.h\"', 0)")
        fact = '{"confidence":0.9,"resolvedBy":"import"}'
        shapes.change(index, "INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/native/area.cpp', "
                      "id, 'imports', ?, 1, 0 FROM nodes WHERE name = 'create' AND file_path = 'shapes/registry.py'", fact)
        shapes.change(index, "INSERT INTO edges (source, target, kind, metadata, line, col) "
                      "VALUES ('file:shapes/native/area.cpp', 'file:shapes/units.py', 'imports', ?, 2, 0)", fact)
        result = self.bound(index=index)
        relation = next(item for item in result["manifest"]["understanding"]["relations"]
                        if (item["source"], item["target"]) == ("square", "core"))
        self.assertEqual((relation["counts"], relation["modules"]), ({"imports": 4, "calls": 1}, 1))
        self.assertEqual([site for site in result["report"]["sites"]["square -> core"] if site["path"].endswith(".cpp")], [
            {"path": "shapes/native/area.cpp", "line": 1, "kind": "imports", "to": "shapes/registry.py", "name": "create"},
            {"path": "shapes/native/area.cpp", "line": 2, "kind": "imports", "to": "shapes/units.py", "module": True}])
        # A statement that starts on the line is preferred also to a narrower one that only covers it. (Where
        # none starts there, the narrowest that covers the line is read, as before: the test of the named import.)
        shapes.change(index, "UPDATE nodes SET end_line = 9 WHERE id = 'import:second'")
        self.assertEqual(self.block(index=index)["relations"], result["manifest"]["understanding"]["relations"])

    def test_a_function_level_import_shows_as_the_call_it_makes(self):
        # shapes/render.py imports draw_text inside render(): the index has no import edge for it, only the call.
        result = self.bound()
        relation = next(item for item in result["manifest"]["understanding"]["relations"]
                        if (item["source"], item["target"]) == ("render", "draw"))
        self.assertEqual((relation["counts"], relation["from_init"], relation["modules"]), ({"calls": 1}, 0, 0))
        self.assertEqual(result["report"]["sites"]["render -> draw"], [
            {"path": "shapes/render.py", "line": 8, "kind": "calls", "to": "shapes/draw.py", "name": "draw_text"}])

    def test_a_report_with_more_sites_than_it_holds_says_how_many_it_left_out(self):
        whole = self.bound()
        with patch("nanolize.understanding.MAX_REPORT_SITES", 10):
            cut = self.bound()
        self.assertEqual(cut["manifest"], whole["manifest"])  # the counts of the block are always whole
        self.assertEqual(cut["report"]["counts"], whole["report"]["counts"])
        kept = sum(len(found) for found in cut["report"]["sites"].values()) \
            + sum(len(found["sites"]) for found in cut["report"]["hints"].values())
        self.assertEqual((kept, cut["report"]["sites_left_out"]), (10, 37 + 2 - 10))
        self.assertEqual(cut["report"]["hints"]["tools -> base"], {"counts": {"calls": 1}, "sites": []})
        self.assertNotIn("sites_left_out", whole["report"])

    def test_files_the_index_does_not_read_are_counted_and_named(self):
        result = self.bound()
        block = result["manifest"]["understanding"]
        tools = next(node for node in block["nodes"] if node["capability_id"] == "tools")
        self.assertEqual((tools["files"], tools["indexed_files"]), (2, 1))  # the shell script is not indexed
        self.assertEqual(block["coverage"]["unindexed_source_files"], 1)
        self.assertEqual(result["report"]["not_indexed"], ["scripts/build.sh"])
        self.assertEqual([item["code"] for item in block["diagnostics"]], ["planning_only", "unindexed_source"])
        self.assertIn(": 1. References to and from them are unknown, not absent.", block["diagnostics"][1]["message"])
        # A file the index lists without a node (the YAML file is one) is not indexed either.
        self.write("shapes/styles.css", "a { color: red }\n")
        self.commit()
        shapes.change(self.index, "INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at) "
                      "VALUES ('shapes/styles.css', ?, 'css', 17, 0, 0)",
                      hashlib.sha256((self.root / "shapes/styles.css").read_bytes()).hexdigest())
        manifest = shapes.manifest()
        manifest["capabilities"][1]["paths"].append("shapes/styles.css")
        result = self.bound(manifest=manifest)
        self.assertEqual(result["report"]["not_indexed"], ["scripts/build.sh", "shapes/styles.css"])
        core = next(node for node in result["manifest"]["understanding"]["nodes"] if node["capability_id"] == "core")
        self.assertEqual((core["files"], core["indexed_files"]), (4, 3))

    def test_source_no_capability_owns_is_counted_and_its_references_are_not(self):
        manifest = shapes.manifest()
        manifest["capabilities"] = [node for node in manifest["capabilities"] if node["id"] != "tools"]
        result = self.bound(manifest=manifest)
        block = result["manifest"]["understanding"]
        self.assertEqual(block["coverage"], {"source_files": 14, "mapped_source_files": 12, "unmapped_source_files": 2,
                                             "unindexed_source_files": 1})
        self.assertEqual({(item["source"], item["target"]) for item in block["relations"]},
                         {pair for pair in shapes.RELATIONS if "tools" not in pair})
        self.assertIn("unmapped_source", [item["code"] for item in block["diagnostics"]])
        self.assertFalse([key for key in result["report"]["hints"] if "tools" in key])

    def test_a_file_of_two_capabilities_relates_each_of_them_and_edges_inside_a_file_relate_nobody(self):
        manifest = shapes.manifest()
        manifest["capabilities"][2]["paths"].append("shapes/units.py")  # circle owns units too, beside core
        relations = {(item["source"], item["target"]): item["counts"] for item in self.block(manifest=manifest)["relations"]}
        self.assertEqual(relations[("square", "circle")], {"imports": 2, "calls": 1})  # what square -> core has for units
        self.assertEqual(relations[("square", "core")], shapes.RELATIONS[("square", "core")][0])
        # The package's star import of units is core's reference to a file of its own, whoever else owns it.
        self.assertEqual(relations[("core", "circle")], shapes.RELATIONS[("core", "circle")][0])
        # units itself refers to nothing, and the call inside tools/report.py (main, at the bottom) is no relation.
        self.assertNotIn(("circle", "core"), relations)
        self.assertNotIn(("tools", "tools"), relations)
        # A capability that owns a whole directory beside the capabilities of its files refers to none of
        # them: every file it refers to is its own. The others refer to it as they refer to each other.
        manifest = shapes.manifest()
        manifest["capabilities"].append({"id": "package", "label": "The whole package", "paths": ["shapes"]})
        result = self.bound(manifest=manifest)
        relations = {(item["source"], item["target"]): item["counts"] for item in result["manifest"]["understanding"]["relations"]}
        self.assertFalse([pair for pair in relations if pair[0] == "package"])
        self.assertEqual({pair: counts for pair, counts in relations.items() if "package" not in pair},
                         {pair: value[0] for pair, value in shapes.RELATIONS.items()})
        self.assertEqual(relations[("tools", "package")], {"imports": 5, "calls": 2, "instantiates": 1})
        self.assertFalse([pair for pair in result["report"]["undeclared_pairs"] if pair.startswith("package ")])

    def test_the_same_manifest_and_index_rows_give_the_same_block_byte_for_byte(self):
        first = self.bound()
        self.assertEqual(json.dumps(first), json.dumps(self.bound()))
        # The index built again: its rows in another order, with other row numbers and times, built at
        # another commit, and with rows of a test file that the first build did not have.
        lines = fixture.INDEX.read_text(encoding="utf-8").splitlines()
        random.Random(7).shuffle(lines)
        lines.append(json.dumps({"table": "nodes", "id": "function:" + "9" * 32, "kind": "function", "name": "test_new",
                                 "qualified_name": "test_new", "file_path": "tests/test_shapes.py", "language": "python",
                                 "start_line": 20, "end_line": 21, "start_column": 0, "end_column": 0}))
        lines.append(json.dumps({"table": "edges", "source": "function:" + "9" * 32, "target": "class:9b53f87f5ca6c019"
                                 + "0" * 16, "kind": "instantiates", "metadata": '{"resolvedBy":"import"}', "line": 21, "col": 4}))
        (self.base / "again.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        again = fixture.load(self.base / "again.db", source=self.base / "again.jsonl", commit="f" * 40)
        shapes.change(again, "UPDATE nodes SET updated_at = 1763800000")
        shapes.change(again, "UPDATE files SET modified_at = 1763800000, indexed_at = 1763800001")
        second = self.bound(index=again)
        self.assertEqual(json.dumps(second["manifest"]), json.dumps(first["manifest"]))
        self.assertEqual(second["report"]["manifest_sha256"], first["report"]["manifest_sha256"])
        self.assertEqual({**second["report"], "indexed_at_commit": None}, {**first["report"], "indexed_at_commit": None})
        # A commit of test files alone moves the recorded commit and nothing else of the block.
        self.write("tests/test_more.py", "def test_more():\n    assert True\n")
        self.commit("Tests alone")
        later = self.block()
        self.assertEqual({**later, "source": {**later["source"], "git_head": first["manifest"]["understanding"]["source"]["git_head"]}},
                         first["manifest"]["understanding"])
        self.assertNotEqual(later["source"]["git_head"], first["manifest"]["understanding"]["source"]["git_head"])
        # Another fact edge is another graph.
        shapes.change(again, "DELETE FROM edges WHERE kind = 'calls' AND line = 8 AND metadata LIKE '%draw_text%'")
        self.assertNotEqual(self.block(index=again)["graph_sha256"], later["graph_sha256"])

    def test_the_index_file_is_read_without_being_changed(self):
        # A real index is in write-ahead mode, and a plain read-only connection writes its side files.
        connection = sqlite3.connect(self.index)
        self.assertEqual(connection.execute("PRAGMA journal_mode = WAL").fetchone()[0], "wal")
        connection.execute("UPDATE project_metadata SET updated_at = 1")
        connection.commit()
        connection.close()
        before = (self.index.read_bytes(), sorted(path.name for path in self.base.iterdir()))
        self.bound()
        self.assertEqual((self.index.read_bytes(), sorted(path.name for path in self.base.iterdir())), before)
        # Nor in a directory nothing can be written to.
        os.chmod(self.base, 0o555)
        self.addCleanup(os.chmod, self.base, 0o755)
        self.bound()

    def test_a_bound_manifest_plans_to_the_same_selection_as_the_unbound_one(self):
        bound = self.bound()["manifest"]
        for options in ({}, {"excluded": []}, {"excluded": ["tools"]}, {"excluded": ["plugins", "draw"], "locked": ["render"]},
                        {"scope_preset": "all"}, {"retain_percent": 20, "excluded": ["circle", "plugins", "tools"]}):
            with self.subTest(options=options):
                plain = plan_capabilities(self.root, shapes.manifest(), **options)
                planned = plan_capabilities(self.root, bound, **options)
                differ = {key for key in set(plain) | set(planned) if plain.get(key) != planned.get(key)}
                self.assertEqual(differ, {"manifest", "manifest_sha256", "understanding", "limitations"})
                self.assertEqual(planned["understanding"], bound["understanding"])
                self.assertEqual(planned["limitations"][:-1], plain["limitations"])
                self.assertNotIn("Graphify", planned["limitations"][-1])
                self.assertIn("structure index", planned["limitations"][-1])
                saved = {key: value for key, value in planned.items() if key != "operation_contract_digest"}
                self.assertEqual(replan(saved), saved)  # a saved plan equals its recomputation
        # A capability without files stays in the selection when its last child leaves: nothing retires it.
        grouped = shapes.manifest()
        grouped["capabilities"].append({"id": "outputs", "label": "Outputs"})
        for node in grouped["capabilities"]:
            if node["id"] in ("render", "draw"):
                node["parent"] = "outputs"
        for manifest in (grouped, self.bound(manifest=grouped)["manifest"]):
            selection = plan_capabilities(self.root, manifest, excluded=["render", "draw", "tools"])["selection"]
            self.assertIn("outputs", selection["kept"])

    def test_ownership_that_changed_after_the_bind_asks_for_another_bind(self):
        bound = self.bound()["manifest"]
        plan = plan_capabilities(self.root, bound, excluded=[])
        moved = copy.deepcopy(bound)
        moved["capabilities"][5]["paths"].append("shapes/draw.py")  # render now owns the drawing code too
        with self.assertRaisesRegex(ValueError, "own other source files than when it was bound.*bind again"):
            plan_capabilities(self.root, moved, excluded=[])
        with self.assertRaisesRegex(ValueError, "bind again"):
            replan(plan, manifest=moved)
        # The same files under another spelling of the paths are the same ownership.
        respelled = copy.deepcopy(bound)
        respelled["capabilities"][4]["paths"] = ["shapes/plugins/__init__.py", "shapes/plugins/builtin.py"]
        plan_capabilities(self.root, respelled, excluded=[])
        # What does not move a file leaves the block current: a dependency, a label, a check.
        edited = copy.deepcopy(bound)
        edited["capabilities"][5]["depends_on"].append("draw")
        edited["capabilities"][5]["label"] = "Rendering to text"
        plan_capabilities(self.root, edited, excluded=[])
        # Bound again, the manifest plans, and the pair that was two capabilities' is gone.
        again = self.bound(manifest=moved)["manifest"]
        self.assertNotEqual(again["understanding"]["ownership_sha256"], bound["understanding"]["ownership_sha256"])
        self.assertEqual(again["understanding"]["graph_sha256"], bound["understanding"]["graph_sha256"])
        plan_capabilities(self.root, again, excluded=[])
        self.assertNotIn(("render", "draw"), {(item["source"], item["target"]) for item in again["understanding"]["relations"]})

    def test_a_block_is_validated_field_by_field(self):
        result = self.bound()
        block, ids = result["manifest"]["understanding"], [node["id"] for node in result["manifest"]["capabilities"]]
        mutations = {
            "an unknown key": lambda m: m.update(argv=["sh"]),
            "a missing key": lambda m: m.pop("tool"),
            "a claim of verified behavior": lambda m: m.update(behavior_verified=True),
            "a draft": lambda m: m.update(review_status="draft"),
            "another provider": lambda m: m.update(provider="other"),
            "a later schema": lambda m: m.update(schema_version=3),
            "a tool that is no version": lambda m: m["tool"].update(version="1.6.4; rm -rf"),
            "a tool with another key": lambda m: m["tool"].update(path="/usr/bin/tool"),
            "a changed file digest": lambda m: m["source"]["files"].update({"shapes/base.py": "a" * 64}),
            "a digest that is none": lambda m: m.update(ownership_sha256="abc"),
            "an unknown endpoint": lambda m: m["relations"][0].update(source="missing"),
            "a relation to itself": lambda m: m["relations"][0].update(target=m["relations"][0]["source"]),
            "a dependency": lambda m: m["relations"][0].update(kind="depends_on", evidence="owner"),
            "a hint": lambda m: m["relations"][0].update(evidence="inferred"),
            "a test relationship": lambda m: m["relations"][0].update(kind="tested_by", evidence="candidate"),
            "a site": lambda m: m["relations"][0].update(sites=[{"path": "shapes/base.py", "line": 1}]),
            "a kind that does not occur": lambda m: m["relations"][0]["counts"].update(calls=0),
            "an unknown kind": lambda m: m["relations"][0]["counts"].update(contains=1),
            "no count": lambda m: m["relations"][0].update(counts={}),
            "more from an __init__ than there are": lambda m: m["relations"][0].update(from_init=99),
            "more whole modules than imports": lambda m: m["relations"][0].update(modules=3),
            "a count that is no integer": lambda m: m["relations"][0].update(from_init=True),
            "the same pair twice": lambda m: m["relations"].append(dict(m["relations"][0])),
            "a node of another kind": lambda m: m["nodes"][0].update(kind="group"),
            "node ids of the index": lambda m: m["nodes"][0].update(graph_ids=["class:1"]),
            "a node without its counts": lambda m: m["nodes"][0].pop("symbols"),
            "more indexed files than files": lambda m: m["nodes"][0].update(indexed_files=2),
            "a capability without a node": lambda m: m["nodes"].pop(),
            "coverage that does not add up": lambda m: m["coverage"].update(mapped_source_files=999),
            "coverage without the unindexed count": lambda m: m["coverage"].pop("unindexed_source_files"),
            "more unindexed files than files": lambda m: m["coverage"].update(unindexed_source_files=15),
            "a diagnostic with another key": lambda m: m["diagnostics"][0].update(command="sh"),
        }
        for name, mutate in mutations.items():
            current = copy.deepcopy(block)
            mutate(current)
            with self.subTest(name=name), self.assertRaises(ValueError):
                normalize_understanding(current, ids)
        self.assertEqual(normalize_understanding(block, ids), block)
        # Another version of the tool is a valid record: what a plan froze stays readable when the pin moves.
        moved = copy.deepcopy(block)
        moved["tool"] = {"version": "1.7.0", "extraction_version": "31"}
        self.assertEqual(normalize_understanding(moved, ids), moved)
        with self.assertRaisesRegex(ValueError, "cover every capability"):
            normalize_understanding(block, ids + ["another"])
        with patch("nanolize.understanding.MAX_JSON_BYTES", 100), self.assertRaisesRegex(ValueError, "byte limit"):
            normalize_understanding(block, ids)

    def test_a_block_of_a_graphify_import_is_refused_with_one_message(self):
        ids = [node["id"] for node in self.manifest["capabilities"]]
        said = r"written by an earlier version of nanolize.*Graphify.*make the record again.*bind_understanding"
        for block in (GRAPHIFY_BLOCK, {**GRAPHIFY_BLOCK, "schema_version": 2}, {**self.block(), "schema_version": 1},
                      {"schema_version": 1}):
            with self.subTest(block=sorted(block)[:3]):
                self.assertRegex(earlier_block(block), said)
                with self.assertRaisesRegex(ValueError, said):
                    normalize_understanding(block, ids)
                with self.assertRaisesRegex(ValueError, said):
                    plan_capabilities(self.root, {**shapes.manifest(), "understanding": block}, excluded=[])
        for value in (None, [], {}, {"schema_version": True}, self.block()):
            self.assertIsNone(earlier_block(value))
        # A saved plan with such a block is an earlier version's wherever plans are asked (the run page, a
        # report site, a bundle), and its recomputation says the same.
        from nanolize.knowledge import earlier_version
        plan = plan_capabilities(self.root, shapes.manifest(), excluded=[])
        old = {**plan, "manifest": {**plan["manifest"], "understanding": GRAPHIFY_BLOCK}, "understanding": GRAPHIFY_BLOCK}
        self.assertRegex(earlier_version(old), said)
        self.assertRegex(earlier_version(old["manifest"]), said)
        self.assertIsNone(earlier_version(plan))
        self.assertIsNone(earlier_version(plan_capabilities(self.root, self.bound()["manifest"], excluded=[])))
        with self.assertRaisesRegex(ValueError, said):
            replan(old)
        # Binding the manifest again is how the record is made again: the old block is replaced.
        again = self.bound(manifest={**shapes.manifest(), "understanding": GRAPHIFY_BLOCK})
        self.assertEqual(again["manifest"]["understanding"], self.block())


class RefusalTests(Project):
    def test_an_index_of_other_contents_is_a_result_to_go_on_from(self):
        # A file of the index whose content is not the repository's.
        stale = fixture.load(self.base / "stale.db", commit=self.head)
        shapes.change(stale, "UPDATE files SET content_hash = ? WHERE path = 'shapes/circle.py'", "0" * 64)
        result = self.refused("index_not_current", index=stale)
        self.assertIn("shapes/circle.py", result["detail"])
        self.assertIn("build_code_index", result["next_step"])
        # The repository moved on: a source file changed and was committed after the index was built.
        self.write("shapes/draw.py", '"""Text output."""\n\n\ndef draw_text(text, width=60):\n    return text.center(width, "-")\n')
        self.commit("Wider")
        self.assertIn("shapes/draw.py", self.refused("index_not_current")["detail"])
        self.git("revert", "--no-edit", "HEAD")
        self.bound()
        # A file that is no source and no test counts too (the index lists the YAML file with its content).
        self.write("shapes/config/default.yaml", "shape: square\n")
        self.commit("Another default")
        self.assertIn("default.yaml", self.refused("index_not_current")["detail"])
        self.git("revert", "--no-edit", "HEAD")
        # A source file the repository no longer has.
        self.git("rm", "-q", "shapes/draw.py")
        self.commit("No drawing")
        manifest = shapes.manifest()
        manifest["capabilities"] = [node for node in manifest["capabilities"] if node["id"] != "draw"]
        self.assertIn("shapes/draw.py", self.refused("index_not_current", manifest=manifest)["detail"])

    def test_test_files_and_what_the_index_does_not_list_leave_it_current(self):
        first = self.block()
        # The conversion commits the tests it recovered after the index was built: the commit differs, test
        # files changed, were added and removed, and the index is as current as it was.
        self.write("tests/test_shapes.py", "def test_nothing():\n    assert True\n")
        self.write("tests/test_nanolize_recovered_shapes.py", "def test_area():\n    assert True\n")
        self.commit("Recovered tests")
        self.assertEqual(self.block()["graph_sha256"], first["graph_sha256"])
        self.git("rm", "-q", "tests/test_shapes.py")
        self.commit("A test file less")
        self.assertEqual(self.block()["relations"], first["relations"])
        # Never by the commit: an index that says it was built at another one, or at none, is current.
        for commit in ("0" * 40, ""):
            other = fixture.load(self.base / ("commit-%d.db" % len(commit)), commit=commit)
            self.assertEqual(self.block(index=other)["graph_sha256"], first["graph_sha256"])
        # A file the index does not list (a document, a script) may change and be added.
        self.write("README.md", "# shapes\n\nAnother text.\n")
        self.write("scripts/clean.sh", "#!/bin/sh\nrm -f area.o\n")
        self.commit("Documents and scripts")
        result = self.bound()
        self.assertEqual(result["report"]["not_indexed"], ["scripts/build.sh", "scripts/clean.sh"])
        self.assertEqual(result["manifest"]["understanding"]["relations"], first["relations"])
        # A tracked symbolic link is bound by its link text too, which no index hashes: left out.
        self.write("NOTES.md", "Notes.\n")
        (self.root / "docs").mkdir()
        (self.root / "docs/notes.md").symlink_to("../NOTES.md")
        self.commit("A linked document")
        shapes.change(self.index, "INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at) "
                      "VALUES ('docs/notes.md', ?, 'markdown', 7, 0, 0)", hashlib.sha256(b"Notes.\n").hexdigest())
        block = self.block()
        self.assertNotEqual(block["source"]["files"]["docs/notes.md"], hashlib.sha256(b"Notes.\n").hexdigest())
        # A directory nanolize never inspects is in no snapshot; the index may list its files.
        shapes.change(self.index, "INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at) "
                      "VALUES ('vendor/lib/util.py', ?, 'python', 1, 0, 0)", "1" * 64)
        self.bound()

    FILE_ROW = ("INSERT OR REPLACE INTO files (path, content_hash, language, size, modified_at, indexed_at, node_count) "
                "VALUES (?, ?, ?, ?, 0, 0, ?)")

    def listed(self, name, digest, nodes=0, language="cpp"):
        """A copy of the recorded index, built at the commit the checkout is at now, that lists the
        file ``name`` with ``digest`` and, with ``nodes``, has the file's own node."""
        self.copies = getattr(self, "copies", 0) + 1
        index = fixture.load(self.base / ("listed-%d.db" % self.copies), commit=self.head)
        shapes.change(index, self.FILE_ROW, name, digest, language, (self.root / name).stat().st_size, nodes)
        if nodes:
            shapes.change(index, "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, "
                          "end_line, start_column, end_column, updated_at) VALUES (?, 'file', ?, ?, ?, ?, 1, 2, 0, 0, 0)",
                          "file:" + name, Path(name).name, name, name, language)
        return index

    def not_current(self, index, name):
        """The freshness rule, as the scope check asks it and as a bind answers by it, refuses ``index`` for ``name``."""
        from nanolize.understanding import index_refusal
        refusal = index_refusal(index, collect_snapshot(self.root))
        self.assertEqual(refusal and refusal[0], "index_not_current", refusal)
        self.assertIn(name, refusal[1])
        self.assertIn(name, self.refused("index_not_current", index=index)["detail"])

    def test_a_file_larger_than_the_tool_reads_is_listed_by_its_size_and_current_until_its_size_changes(self):
        from nanolize.understanding import TOOL_MAX_SOURCE_BYTES, index_refusal

        def stamp(size):  # what the pinned tool hashes for a file it does not read
            return hashlib.sha256(b"codegraph:oversize:%d" % size).hexdigest()

        # The bound is the pinned version's (1 MiB; a file of exactly that size is still read). Whoever moves
        # the pin reads the new version's bound and moves both.
        self.assertEqual((TOOL["version"], TOOL_MAX_SOURCE_BYTES), ("1.6.4", 1024 * 1024))

        # A generated table of more than 1 MiB among the source: the tool lists it with the hash of a stamp and
        # has no node of it. Before, every bind of such a repository answered that the index was built from
        # other contents, and building it again gave the same index.
        name, table = "shapes/native/table.h", b"static const int TABLE[] = {\n" + b"    0x00000001,\n" * 70000 + b"};\n"
        self.assertGreater(len(table), TOOL_MAX_SOURCE_BYTES)
        (self.root / name).write_bytes(table)
        self.commit("A table")
        index = self.listed(name, stamp(len(table)))
        result = self.bound(index=index)
        self.assertIn(name, result["manifest"]["understanding"]["source"]["files"])
        self.assertIn(name, result["report"]["not_indexed"])  # counted as a file the index does not cover
        self.assertIsNone(index_refusal(index, collect_snapshot(self.root)))
        # The same from the store, where a build's receipt names the files by nanolize's own digests.
        self.bound(state_root=shapes.store(self.base / "state", index, root=self.root).parents[2])
        # The stamp of another size is another file's, and the sha256 of the bytes is always the file's own.
        self.not_current(self.listed(name, stamp(len(table) + 1)), name)
        self.bound(index=self.listed(name, hashlib.sha256(table).hexdigest()))
        # The file grows: the index lists the size it had.
        (self.root / name).write_bytes(table + b"/* more */\n")
        self.commit("A longer table")
        self.not_current(index, name)
        # Other bytes of the same size: the index, which read none of them, would be the same built again, so
        # its rows are current. The stored entry is not: its receipt names the bytes it was built from.
        (self.root / name).write_bytes(table.replace(b"0x00000001", b"0x00000002", 1))
        self.commit("Another table of that size")
        self.bound(index=index)
        self.refused("index_not_current", state_root=self.base / "state")
        # The bound is the tool's: a file of exactly that many bytes is read and hashed as text, one byte more
        # is not read.
        for size, by_size in ((TOOL_MAX_SOURCE_BYTES, False), (TOOL_MAX_SOURCE_BYTES + 1, True)):
            with self.subTest(size=size):
                data = b"/" + b"*" * (size - 4) + b"*/\n"
                (self.root / name).write_bytes(data)
                self.commit("A table of %d bytes" % size)
                snapshot = collect_snapshot(self.root)
                self.assertEqual(snapshot["files"][name]["size"], size)
                self.assertEqual(index_refusal(self.listed(name, stamp(size)), snapshot) is None, by_size)
                self.assertIsNone(index_refusal(self.listed(name, hashlib.sha256(data).hexdigest()), snapshot))

    def test_a_file_whose_bytes_are_no_utf8_is_listed_as_the_text_the_tool_read_and_current_until_it_changes(self):
        from nanolize import understanding

        def text(data):  # what the pinned tool hashes for a file it reads: the text, not the bytes
            return hashlib.sha256(data.decode("utf-8", "replace").encode("utf-8")).hexdigest()

        # An author's name in Latin-1 in a comment of an old file: the tool reads the byte as a replacement
        # character and hashes that text. Before, such a repository could never be bound.
        name, legacy = "shapes/legacy.py", "# -*- coding: latin-1 -*-\n# Auteur: Ren\xe9\nNAME = 'x'\n".encode("latin-1")
        self.assertNotEqual(text(legacy), hashlib.sha256(legacy).hexdigest())
        (self.root / name).write_bytes(legacy)
        self.commit("A legacy file")
        index = self.listed(name, text(legacy), nodes=1, language="python")
        result = self.bound(index=index)
        self.assertNotIn(name, result["report"]["not_indexed"])
        self.assertEqual(result["manifest"]["understanding"]["source"]["files"][name], hashlib.sha256(legacy).hexdigest())
        self.assertIsNone(understanding.index_refusal(index, collect_snapshot(self.root)))
        self.bound(state_root=shapes.store(self.base / "state", index, root=self.root).parents[2])
        # Not the text of other bytes, not another reading of these bytes, not the stamp of a large file.
        for other in (text(legacy.replace(b"NAME", b"TEXT")), hashlib.sha256(legacy.decode("utf-8", "ignore").encode()).hexdigest(),
                      hashlib.sha256(legacy.decode("latin-1").encode()).hexdigest(),
                      hashlib.sha256(b"codegraph:oversize:%d" % len(legacy)).hexdigest()):
            self.not_current(self.listed(name, other, nodes=1, language="python"), name)
        # The file changes, to other bytes that are no UTF-8 or to ones that are: the index is of the old text.
        for changed in (legacy.replace(b"NAME", b"TEXT"), legacy.replace(b"\xe9", b"\xe9\xe9"), legacy.replace(b"\xe9", b"e")):
            with self.subTest(changed=changed):
                (self.root / name).write_bytes(changed)
                self.commit("Another legacy file")
                self.not_current(index, name)
        # Another byte that is read as the same text: the index, which holds the text, would be the same built
        # again, so its rows are current. The stored entry is not: its receipt names the bytes it was built from.
        (self.root / name).write_bytes(legacy.replace(b"\xe9", b"\xe8"))
        self.commit("Another byte that is no UTF-8")
        self.assertEqual(self.block(index=index)["source"]["files"][name],
                         hashlib.sha256(legacy.replace(b"\xe9", b"\xe8")).hexdigest())
        self.refused("index_not_current", state_root=self.base / "state")
        # A header in another language, with a byte sequence that is cut short: read the same way.
        header, cut = "shapes/native/legacy.h", b"// \xe2\x82 price\n#define PRICE 1\n"
        (self.root / name).write_bytes(legacy)
        (self.root / header).write_bytes(cut)
        self.commit("A legacy header")
        both = self.listed(name, text(legacy), nodes=1, language="python")
        shapes.change(both, self.FILE_ROW, header, text(cut), "cpp", len(cut), 0)
        snapshot = collect_snapshot(self.root)
        self.assertIsNone(understanding.index_refusal(both, snapshot))
        # The bytes are read from the tree the snapshot was taken of, and count only as the bytes it hashed:
        # a file that changed since, that is gone or that became a link is not shown to be the indexed one.
        entry = snapshot["files"][header]
        self.assertTrue(understanding._hashed_by_the_tool(self.root, header, entry, text(cut)))
        self.assertFalse(understanding._hashed_by_the_tool(None, header, entry, text(cut)))
        with patch("nanolize.understanding.TOOL_MAX_SOURCE_BYTES", 16):  # no more is read than the tool reads
            self.assertFalse(understanding._hashed_by_the_tool(self.root, header, {**entry, "size": 10}, text(cut)))
        self.assertFalse(understanding._hashed_by_the_tool(self.root, header, {**entry, "size": None}, text(cut)))
        self.assertFalse(understanding._hashed_by_the_tool(self.base, header, entry, text(cut)))
        other = cut.replace(b"\x82", b"\x83")  # read as the same text, and not the bytes of the snapshot
        self.assertEqual(text(other), text(cut))
        (self.root / header).write_bytes(other)
        self.assertFalse(understanding._hashed_by_the_tool(self.root, header, entry, text(cut)))
        self.assertEqual(understanding.index_refusal(both, snapshot)[0], "index_not_current")
        (self.base / "elsewhere.h").write_bytes(cut)
        (self.root / header).unlink()
        (self.root / header).symlink_to(self.base / "elsewhere.h")
        self.assertFalse(understanding._hashed_by_the_tool(self.root, header, entry, text(cut)))
        # Nothing is read for a file whose sha256 the index has, and nothing of a test file.
        with patch("nanolize.understanding._hashed_by_the_tool", side_effect=AssertionError("read")):
            self.git("checkout", "-q", "--", header)
            (self.root / "tests" / "test_legacy.py").write_bytes(b"# -*- coding: latin-1 -*-\n# \xe9\ndef test_it():\n    pass\n")
            self.commit("A test in Latin-1")
            plain = self.listed(name, hashlib.sha256(legacy).hexdigest(), nodes=1, language="python")
            shapes.change(plain, self.FILE_ROW, "tests/test_legacy.py", "0" * 64, "python", 1, 0)
            self.assertIsNone(understanding.index_refusal(plain, collect_snapshot(self.root)))

    def test_a_repository_without_production_source_is_answered_before_its_manifest_is_held_to_it(self):
        plain = self.base / "documents"
        plain.mkdir()
        (plain / "README.md").write_text("# Documents\n")
        for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                                                       "-c", "commit.gpgsign=false", "commit", "-qm", "Documents"]):
            subprocess.run(["git", *arguments], cwd=plain, check=True, capture_output=True)
        # A manifest that names a path: before, the path that matches no production source raised, and the
        # host was never told that the repository has none.
        manifest = {"schema_version": 1, "name": "Documents", "goal": "Hold documents.",
                    "capabilities": [{"id": "all", "label": "Everything", "required": True, "paths": ["README.md"]}],
                    "checks": [{**shapes.MANIFEST["checks"][0], "capabilities": ["all"]}]}
        for answer in (bind_understanding(plain, manifest, self.index), bindable(plain, manifest, self.index)):
            self.assertEqual((answer["status"], answer["reason"], answer["next_step"]),
                             ("unbound", "source_empty", NEXT_STEPS["source_empty"]))
        # No manifest can be one of such a repository, so none is held to it: the answer is the same for
        # one that would be refused anywhere else, and for one whose index is missing.
        for other in ({}, {"schema_version": 99}, {"capabilities": "x"}, {**manifest, "commands": ["sh"]}):
            with self.subTest(manifest=other):
                self.assertEqual(bindable(plain, other, self.base / "absent.db")["reason"], "source_empty")
        # What is no manifest at all still raises there, and so does a call without an index.
        for wrong in (None, []):
            with self.assertRaises(ValueError):
                bind_understanding(plain, wrong, self.index)
        with self.assertRaisesRegex(ValueError, "not both"):
            bind_understanding(plain, manifest)

    def test_an_index_of_another_version_or_an_unfinished_one_is_a_result(self):
        def changed(name, statement, *parameters):
            index = fixture.load(self.base / (name + ".db"), commit=self.head)
            shapes.change(index, statement, *parameters)
            return index

        update = "UPDATE project_metadata SET value = ? WHERE key = ?"
        result = self.refused("index_version_mismatch", index=changed("version", update, "1.6.5", "indexed_with_version"))
        self.assertIn("1.6.5", result["detail"])
        self.assertIn(TOOL["version"], result["detail"])
        self.refused("index_version_mismatch", index=changed("extraction", update, "30", "indexed_with_extraction_version"))
        self.refused("index_version_mismatch",
                     index=changed("unversioned", "DELETE FROM project_metadata WHERE key = 'indexed_with_version'"))
        self.refused("index_not_current", index=changed("state", update, "indexing", "index_state"))
        self.refused("index_not_current", index=changed(
            "dirty", update, json.dumps({"commit": self.head, "paths": ["shapes/base.py"]}), "indexed_dirty_paths"))
        self.refused("index_unreadable", index=changed("undirty", "DELETE FROM project_metadata WHERE key = 'indexed_dirty_paths'"))
        # An index of another tree (or one whose paths start elsewhere): its files are none of the repository's.
        self.refused("index_not_current", index=changed("foreign", "UPDATE files SET path = 'elsewhere/' || path"))
        # Changes that still wait in a write-ahead log are not in the file an immutable connection reads.
        waiting = fixture.load(self.base / "waiting.db", commit=self.head)
        (self.base / "waiting.db-wal").write_bytes(b"\0" * 64)
        self.refused("index_unreadable", index=waiting)
        (self.base / "waiting.db-wal").write_bytes(b"")
        self.bound(index=waiting)
        # An edge kind this version does not read is left out and said, and a name of the index's that is
        # no plain word never reaches the manifest.
        index = changed("kinds", "UPDATE edges SET kind = 'overrides' WHERE kind = 'extends'")
        shapes.change(index, "UPDATE edges SET kind = ? WHERE kind = 'references'", "odd\nkind <script>")
        block = self.block(index=index)
        self.assertEqual(block["diagnostics"][-1], {"code": "unread_edge_kinds", "message":
                         "References of kinds this version does not read were left out: other (2), overrides (2)."})
        self.assertNotIn("extends", json.dumps(block["relations"]))
        # No file, a link, a directory, a file that is no database, a database without the tables.
        self.refused("index_missing", index=self.base / "absent.db")
        (self.base / "link.db").symlink_to(self.index)
        self.refused("index_missing", index=self.base / "link.db")
        self.refused("index_missing", index=self.base)
        (self.base / "text.db").write_text("no database\n" * 400)
        result = self.refused("index_unreadable", index=self.base / "text.db")
        # Which SQLite refused is said: a file that one release reads and another refuses is no damaged file.
        self.assertEqual(result["detail"], "The structure index cannot be read by SQLite %s of this Python "
                                           "(DatabaseError)." % sqlite3.sqlite_version)
        self.refused("index_unreadable", index=changed("tableless", "DROP TABLE edges"))
        self.refused("index_unreadable", index=changed("columnless", "ALTER TABLE files RENAME COLUMN content_hash TO digest"))
        # A view under a table's name is not read, and a row of another shape is refused whole.
        index = changed("view", "ALTER TABLE nodes RENAME TO real_nodes")
        shapes.change(index, "CREATE VIEW nodes AS SELECT * FROM real_nodes")
        self.refused("index_unreadable", index=index)
        self.refused("index_unreadable", index=changed("typed", "UPDATE edges SET line = 'eight' WHERE kind = 'calls'"))
        self.refused("index_unreadable", index=changed("blob", "UPDATE files SET path = x'00ff' WHERE path = 'shapes/draw.py'"))
        with patch("nanolize.understanding.MAX_INDEX_ROWS", 50):
            self.refused("index_too_large")
        with patch("nanolize.understanding.MAX_INDEX_BYTES", 1000):
            self.refused("index_too_large")
        with patch("nanolize.understanding.MAX_EDGES", 5):
            self.refused("index_too_large")
        with patch("nanolize.understanding.MAX_BOUND_RELATIONS", 14):  # the sample has 15 pairs
            self.refused("index_too_large")
        with patch("nanolize.understanding.MAX_BOUND_RELATIONS", 15):
            self.bound()
        # Metadata that is nested too deeply to read is no metadata: the edge is a hint, the index's word
        # about uncommitted files is missing.
        index = changed("deep-edge", "UPDATE edges SET metadata = ? WHERE kind = 'calls' AND line = 8 "
                        "AND metadata LIKE '%draw_text%'", "[" * 200000)
        self.assertEqual(self.bound(index=index)["report"]["hints"]["render -> draw"]["counts"], {"calls": 1})
        self.refused("index_unreadable", index=changed("deep-dirty", update, "[" * 200000, "indexed_dirty_paths"))
        # Nodes of a source file the index does not list: its content cannot be compared, so nothing of it is used.
        result = self.refused("index_unreadable", index=changed("unlisted", "DELETE FROM files WHERE path = 'shapes/render.py'"))
        self.assertIn("shapes/render.py", result["detail"])
        self.refused("index_unreadable", index=changed("dotted", "UPDATE files SET path = './' || path"))
        # A journal of an unfinished write beside the file is as little read as a write-ahead log.
        journal = fixture.load(self.base / "journal.db", commit=self.head)
        (self.base / "journal.db-journal").write_bytes(b"\0" * 64)
        self.refused("index_unreadable", index=journal)
        # An index that holds none of the repository's source: nothing to bind, and no use in building it again.
        empty = changed("empty", "DELETE FROM nodes")
        for table in ("edges", "files"):
            shapes.change(empty, "DELETE FROM " + table)
        result = self.refused("index_empty", index=empty)
        self.assertNotIn("bind again", result["next_step"])
        self.refused("index_empty", index=changed("tests-only", "DELETE FROM nodes WHERE file_path NOT LIKE 'tests/%'"))
        # An edge whose ends the index does not have, or whose metadata is no JSON, is skipped or a hint.
        index = changed("dangling", "UPDATE edges SET target = 'function:gone' WHERE kind = 'calls' AND line = 8 "
                        "AND metadata LIKE '%draw_text%'")
        shapes.change(index, "UPDATE edges SET metadata = '{not json' WHERE kind = 'extends'")
        relations = {(item["source"], item["target"]): item["counts"] for item in self.block(index=index)["relations"]}
        self.assertNotIn(("render", "draw"), relations)
        self.assertEqual(relations[("circle", "base")], {"imports": 2})

    def test_a_repository_that_is_not_its_commit_is_a_result_to_go_on_from(self):
        # An untracked file that is no test.
        extra = self.write("shapes/extra.py", "VALUE = 1\n")
        result = self.refused("source_untracked")
        self.assertIn("shapes/extra.py", result["detail"])
        self.assertIn("Commit the file, remove it or have Git ignore it", result["next_step"])
        self.assertNotIn("plan it unbound", result["next_step"])  # the job would stop when its workspace is made
        extra.unlink()
        # A changed file, unstaged and staged; a removed file; a file whose mode changed.
        for staged in (False, True):
            self.write("shapes/base.py", "# changed\n")
            if staged:
                self.git("add", "shapes/base.py")
            self.assertIn("shapes/base.py", self.refused("source_modified")["detail"])
            self.git("restore", "--staged", "--worktree", "shapes/base.py")
        (self.root / "shapes/native/area.h").unlink()  # a tracked file that is gone: the snapshot says which
        self.assertIn("shapes/native/area.h", self.refused("source_incomplete")["detail"])
        # A bind says the snapshot's warnings to its host. The check a job holds a bound manifest's tree to
        # (held_source) says how many there are and not their words: its refusal becomes the text of a failed
        # operation, which the job's controller reads, and a warning can be Git's own words or a directory of
        # this machine. Before: the first three warnings were part of that text.
        from nanolize import understanding
        snapshot = collect_snapshot(self.root)
        warned = {**snapshot, "warnings": [*snapshot["warnings"], "Git inventory warning: fatal: unable to read /srv/objects/ab/cd",
                                           "Cannot enumerate directory: /srv/checkouts/original/build"]}
        for warnings, said in ((warned["warnings"], "(%d warnings from reading the tree; a bind's answer for that tree says "
                                                    "them in words)" % len(warned["warnings"])),
                               (warned["warnings"][-1:], "(1 warning from reading the tree; a bind's answer for that tree says it "
                                                         "in words)")):
            with self.assertRaises(understanding.SourceRefusal) as refused:
                understanding.held_source(self.root, {**warned, "warnings": warnings})
            self.assertEqual((refused.exception.code, str(refused.exception)),
                             ("source_incomplete", "Understanding requires a complete repository snapshot " + said))
            for hidden in ("/srv", "fatal", "area.h", "Cannot enumerate"):
                self.assertNotIn(hidden, str(refused.exception))
        self.git("restore", "shapes/native/area.h")
        if os.name != "nt":
            os.chmod(self.root / "shapes/draw.py", 0o755)
            self.refused("source_modified")
            os.chmod(self.root / "shapes/draw.py", 0o644)
        # A tracked symbolic link that is no document.
        (self.root / "shapes/alias.py").symlink_to("base.py")
        self.commit("A link")
        self.assertIn("shapes/alias.py", self.refused("source_symlink")["detail"])
        self.git("rm", "-q", "shapes/alias.py")
        self.commit("No link")
        # The same link where it leads nowhere: source by its name, so every selection uses it and a review
        # is refused for it. The answer keeps the reason and does not say to go on unbound (review A-6:
        # the bind said "plan it unbound", and the review was then refused).
        (self.root / "shapes/alias.py").symlink_to("gone.py")
        self.commit("A link that leads nowhere")
        result = self.refused("source_symlink", stopped=True)
        self.assertRegex(result["detail"], r"cannot follow symbolic links: shapes/alias\.py: Cannot resolve "
                                           r"shapes/alias\.py: FileNotFoundError$")
        self.git("rm", "-q", "shapes/alias.py")
        self.commit("No link")
        # A link that leaves the repository: the snapshot is incomplete.
        (self.root / "outside.md").symlink_to(self.base / "index.db")
        self.commit("An outside link")
        self.refused("source_incomplete")
        self.git("rm", "-q", "outside.md")
        self.commit("No outside link")
        self.bound()
        # An untracked test file, or what Git ignores, is no part of what is bound.
        self.write("tests/test_untracked.py", "def test_it():\n    assert True\n")
        (self.root / ".git/info/exclude").write_text("ignored.py\n")
        self.write("ignored.py", "VALUE = 2\n")
        self.bound()

    def test_git_that_does_not_answer_and_names_a_binding_does_not_take_are_results(self):
        import nanolize.understanding as understanding
        real = understanding.run_git

        def slow(root, *arguments, **options):
            if arguments[0] == "ls-tree":
                raise subprocess.TimeoutExpired(["git", *arguments], options.get("timeout"))
            return real(root, *arguments, **options)

        def failing(root, *arguments, **options):
            result = real(root, *arguments, **options)
            return subprocess.CompletedProcess(result.args, 128, b"", b"fatal") if arguments[0] == "ls-files" else result

        for broken in (slow, failing):
            with patch("nanolize.understanding.run_git", broken):
                self.refused("source_unreadable")
                with self.assertRaisesRegex(ValueError, "Cannot verify understanding source Git objects"):
                    validate_understanding_source(self.root, {"source": {}})
        # A tracked file whose name a binding does not take (a colon: no name of a file everywhere).
        self.write("notes:draft.md", "A draft.\n")
        self.commit("A name with a colon")
        result = self.refused("source_unsupported")
        self.assertIn("notes:draft.md", result["detail"])

    def test_a_repository_without_production_source_is_a_result(self):
        plain = self.base / "documents"
        plain.mkdir()
        (plain / "README.md").write_text("# Documents\n")
        (plain / "tests").mkdir()
        (plain / "tests" / "test_nothing.py").write_text("def test_nothing():\n    assert True\n")
        for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                                                       "-c", "commit.gpgsign=false", "commit", "-qm", "Documents"]):
            subprocess.run(["git", *arguments], cwd=plain, check=True, capture_output=True)
        manifest = {"schema_version": 1, "name": "Documents", "goal": "Hold documents.",
                    "capabilities": [{"id": "all", "label": "Everything", "required": True}],
                    "checks": [{**shapes.MANIFEST["checks"][0], "capabilities": ["all"]}]}
        result = bind_understanding(plain, manifest, self.index)
        self.assertEqual((result["status"], result["reason"]), ("unbound", "source_empty"))

    def test_a_file_git_rewrites_on_checkout_is_a_result(self):
        # A line-ending rule: Git reports a clean tree, and the bytes of the file are not its blob's.
        self.write(".gitattributes", "*.py text eol=crlf\n")
        self.commit("Line endings")
        self.git("rm", "-rq", "--cached", ".")
        self.git("reset", "-q", "--hard")
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertIn(b"\r\n", (self.root / "shapes/base.py").read_bytes())
        result = self.refused("source_modified")
        self.assertIn("rewrites when it checks it out", result["next_step"])

    def test_a_file_of_any_size_is_compared_with_its_commit_block_by_block(self):
        # Review A-7: the source check read every file that is no test whole, and held it a second time behind
        # the blob's header: 539 MiB for one 256 MB video that the snapshot had hashed in 29 MiB.
        import tracemalloc
        from nanolize.understanding import _clean_source
        media = bytes(range(256)) * (8 * 4096)  # 8 MiB
        (self.root / "assets").mkdir()
        (self.root / "assets" / "demo.mp4").write_bytes(media)
        self.commit("A video")
        snapshot = collect_snapshot(self.root)
        tracemalloc.start()
        try:
            self.assertEqual(_clean_source(self.root, snapshot), set())
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 4 * 1024 * 1024, peak)
        # One changed byte, of the same length, is still a file that differs from its commit.
        (self.root / "assets" / "demo.mp4").write_bytes(media[:-1] + b"\0")
        with self.assertRaisesRegex(ValueError, "uncommitted changes: assets/demo.mp4"):
            _clean_source(self.root, collect_snapshot(self.root))

    def test_a_submodule_is_a_result(self):
        library = self.base / "library"
        library.mkdir()
        (library / "lib.py").write_text("VALUE = 1\n")
        for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                                                       "-c", "commit.gpgsign=false", "commit", "-qm", "Library"]):
            subprocess.run(["git", *arguments], cwd=library, check=True, capture_output=True)
        self.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(library), "third_party/library")
        self.commit("A submodule")
        # Review A-6: the step said "such a repository runs unbound", and the review of it was refused. A
        # submodule that is checked out (git submodule add leaves it so) holds another repository's files:
        # the answer keeps its reason, names what the review is refused for and does not offer to go on.
        # One that is not fetched is held by its commit and refuses nothing (tests/test_submodule_intake.py).
        result = self.refused("source_submodule", stopped=True)
        self.assertRegex(result["detail"], r"holds a Git submodule that is checked out, whose files are none of "
                                           r"this repository's: third_party/library: Git submodule that is "
                                           r"checked out here, .*: third_party/library$")
        self.assertNotIn("unbound.", result["next_step"])
        self.assertIn("A review of this checkout is refused for the same reason, so there is no going on unbound",
                      result["next_step"])
        # The bound manifest of before is refused where it is planned, as every plan of such a repository is.
        with self.assertRaisesRegex(ValueError, "submodule"):
            validate_understanding_source(self.root, {"source": {}})

    def test_a_folder_without_a_commit_is_a_result(self):
        plain = self.base / "plain"
        plain.mkdir()
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and ".git" not in path.parts:
                target = plain / path.relative_to(self.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
        result = bind_understanding(plain, shapes.manifest(), self.index)
        self.assertEqual((result["status"], result["reason"]), ("unbound", "source_not_committed"))
        # No review starts without a commit either, so the step does not say to go on unbound (review A-6).
        self.assertEqual(result["next_step"], NEXT_STEPS["source_not_committed"])
        self.assertNotIn("plan it unbound", result["next_step"])
        subprocess.run(["git", "init", "-q"], cwd=plain, check=True, capture_output=True)
        result = bind_understanding(plain, shapes.manifest(), self.index)
        self.assertEqual((result["status"], result["reason"]), ("unbound", "source_not_committed"))

    def test_a_manifest_without_checks_stays_unbound(self):
        # Execution refuses a bound manifest without checks; unbound, such a manifest runs as it did before.
        manifest = shapes.manifest()
        manifest["checks"] = []
        self.refused("no_checks", manifest=manifest)
        del manifest["checks"]
        self.refused("no_checks", manifest=manifest)

    def test_only_a_manifest_that_is_none_raises(self):
        wrong = shapes.manifest()
        wrong["capabilities"][0]["paths"] = ["shapes/absent.py"]
        unknown = shapes.manifest()
        unknown["capabilities"][0]["depends_on"] = ["nothing"]
        extra = {**shapes.manifest(), "commands": ["sh"]}
        for manifest in (None, [], {}, wrong, unknown, extra):
            with self.subTest(manifest=str(manifest)[:40]), self.assertRaises(ValueError):
                self.bind(manifest=manifest)
        # Also where the repository or the index could not be bound anyway: the manifest is looked at first.
        self.write("shapes/extra.py", "VALUE = 1\n")
        with self.assertRaises(ValueError):
            bind_understanding(self.root, wrong, self.base / "absent.db")
        with self.assertRaisesRegex(ValueError, "not both"):
            bind_understanding(self.root, shapes.manifest(), self.index, state_root=self.base)
        with self.assertRaisesRegex(ValueError, "not both"):
            bind_understanding(self.root, shapes.manifest())

    def test_every_reason_has_a_next_step_and_all_but_an_untracked_file_let_the_run_go_on(self):
        for reason, step in NEXT_STEPS.items():
            with self.subTest(reason=reason):
                if reason == "source_untracked":  # the one a run does not go on from as it is: the file has to go first
                    self.assertEqual(step, "Commit the file, remove it or have Git ignore it, then bind again. A job "
                                           "does not start with such a file in the checkout either: it stops when its "
                                           "workspace is made.")
                elif reason == "source_incomplete":
                    # Nor from this one: what makes the snapshot incomplete refuses the review of the same
                    # checkout (execution.ExecutionController), so "plan it unbound" would lead to that refusal.
                    self.assertIn("A review of this checkout is refused for the same reason, so there is no going "
                                  "on unbound: tell the user what the detail names, and bind again once it is "
                                  "cleared.", step)
                    self.assertNotIn("unbound.", step)
                    self.assertNotIn("plan it", step)
                elif reason in ("source_submodule", "source_not_committed"):
                    # Nor from these: a submodule's directory is no file of a snapshot, which is incomplete
                    # for it, and no review starts on a folder without a commit (review A-6).
                    self.assertIn("so there is no going on unbound: tell the user", step)
                    self.assertNotIn("plan it", step)
                else:
                    self.assertIn("plan it unbound, and say that no structure index is bound", step)
                self.assertNotIn("Graphify", step)
                self.assertNotIn("codegraph", step)


class StoreTests(Project):
    def test_the_index_is_found_in_the_store_of_the_state_directory(self):
        # The store is the tool's (codegraph_tool.stored_index): an entry is the index with the receipt of its build.
        state = self.base / "state"
        self.refused("index_missing", state_root=state)  # no state directory, no store, an empty store
        state.mkdir()
        self.refused("index_missing", state_root=state)
        (state / "code-index" / "empty").mkdir(parents=True)
        self.refused("index_missing", state_root=state)
        stored = shapes.store(state, self.index, "tree-a", root=self.root)
        result = self.bound(state_root=state)
        self.assertEqual(result["report"]["index_path"], str(stored))
        self.assertEqual(result["manifest"], self.bound()["manifest"])
        # Of several trees: the one whose receipt names this source, however old it is.
        other = dict(shapes.built_receipt(self.root, stored), source={"git_head": self.head, "tree": "tree-b",
                                                                      "files": {}, "content_sha256": "e" * 64})
        shapes.store(state, self.index, "tree-b", receipt=other)
        os.utime(stored.parent, (1, 1))
        self.assertEqual(self.bound(state_root=state)["report"]["index_path"], str(stored))
        # Of two that name it, the newest: what a build after a commit of tests alone leaves beside the first.
        again = shapes.store(state, self.index, "tree-c", root=self.root)
        self.assertEqual(self.bound(state_root=state)["report"]["index_path"], str(again))
        # An entry is whole or it is none: no receipt, a receipt of another file, a side file beside the index.
        (again.parent / "receipt.json").write_text("{not json")
        self.assertEqual(self.bound(state_root=state)["report"]["index_path"], str(stored))
        shapes.change(stored, "UPDATE files SET content_hash = ? WHERE path = 'shapes/circle.py'", "0" * 64)
        self.assertIn("receipt names another source", self.refused("index_not_current", state_root=state)["detail"])
        # The rows of a stored index are held to the rule of every index, whatever its receipt says.
        forged = self.base / "forged-state"
        shapes.store(forged, stored, root=self.root)
        self.assertIn("shapes/circle.py", self.refused("index_not_current", state_root=forged)["detail"])
        # A stored index whose receipt names another source is not current, whatever its rows say: a file
        # may have been added since it was built, which no row of the index shows.
        elsewhere = self.base / "elsewhere-state"
        shapes.store(elsewhere, self.index, receipt=other)
        self.assertIn("receipt names another source", self.refused("index_not_current", state_root=elsewhere)["detail"])
        added = self.base / "added-state"
        shapes.store(added, self.index, root=self.root)
        self.write("shapes/later.py", "VALUE = 1\n")
        self.commit("A source file the index was not built from")
        self.refused("index_not_current", state_root=added)
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.bound(state_root=added)
        # One built from exactly these files by another version of the tool says so.
        older = self.base / "older-state"
        shapes.store(older, self.index, receipt=shapes.built_receipt(self.root, self.index, version="1.5.0"))
        self.assertIn("another version", self.refused("index_version_mismatch", state_root=older)["detail"])
        # One of exactly these files by the pinned version that another release of nanolize stored, in another
        # form than this release stores or in a form its receipt does not name, is no index to bind either.
        for number, form in enumerate((1, 3, None)):
            earlier = self.base / ("earlier-state-%d" % number)
            receipt = shapes.built_receipt(self.root, self.index, schema_version=form)
            shapes.store(earlier, self.index, receipt={key: value for key, value in receipt.items() if value is not None})
            self.assertIn("another release of nanolize", self.refused("index_unreadable", state_root=earlier)["detail"])
        # A link in the store is no index.
        linked = self.base / "linked-state"
        (linked / "code-index" / "tree").mkdir(parents=True)
        (linked / "code-index" / "tree" / "codegraph.db").symlink_to(self.index)
        (linked / "code-index" / "tree" / "receipt.json").write_text(json.dumps(shapes.built_receipt(self.root, self.index)))
        self.refused("index_not_current", state_root=linked)

    def test_a_stored_index_is_bound_where_sqlite_does_not_count_its_json_functions_as_harmless(self):
        from nanolize import scope_check
        if sqlite3.sqlite_version_info < (3, 31):
            self.skipTest("this SQLite always trusts a file's schema")
        # The database as the pinned tool leaves it: with its index of the edges' metadata, which calls JSON
        # functions. Where SQLite counts them as harmless, that file is bound as any other.
        tool = fixture.load(self.base / "tool.db", commit=self.head)
        shapes.change(tool, fixture.SYNTHESIS_SITE)
        expected = self.bound(index=tool)["manifest"]
        state = shapes.store(self.base / "state", tool, root=self.root).parents[2]
        plan = plan_capabilities(self.root, self.manifest)
        with fixture.json_unsafe():
            # Where it does not, the reader (which does not trust a file's schema) is refused that whole file:
            # no bind, and no index for the scope check, though every row it would read is there. The answer
            # says that the schema was the reason and which SQLite refused it, in words of its own: SQLite's
            # words name the index it stopped at, and a name of the file's is data.
            detail = self.refused("index_unreadable", index=tool)["detail"]
            self.assertEqual(detail, "The structure index cannot be read: its schema uses a function or a kind of "
                                     "table that SQLite %s of this Python does not count as harmless, and the schema "
                                     "of an index file is not trusted (DatabaseError)." % sqlite3.sqlite_version)
            self.assertEqual(bindable(self.root, self.manifest, tool)["reason"], "index_unreadable")
            self.assertEqual(scope_check.check_scope(self.root, plan, tool)["index"], "index_unreadable")
            # What a build stored of the same database is read there too: it holds no such index.
            self.assertEqual(self.bound(state_root=state)["manifest"], expected)
            self.assertEqual(scope_check.check_scope(self.root, plan, state_root=state)["index"], "read")

    def test_one_pin_and_one_way_to_open_an_index(self):
        # The pin is the tool module's and nobody holds a copy of it; a block keeps the pin it was bound under.
        from nanolize import codegraph_tool, scope_check, understanding
        self.assertEqual(understanding.TOOL, {"version": codegraph_tool.VERSION,
                                              "extraction_version": codegraph_tool.EXTRACTION_VERSION})
        self.assertIs(scope_check.FACT, understanding.FACT_RESOLUTIONS)
        self.assertIs(scope_check.EDGE_KINDS, understanding.REFERENCE_KINDS)
        self.assertIs(scope_check.registration_like, codegraph_tool.registration_like)
        for name in ("PINNED", "STORE", "DATABASE", "_open", "_stale", "_statement_names"):
            self.assertFalse(hasattr(scope_check, name), name)
        self.assertFalse(hasattr(understanding, "_stored_indexes"))
        block = self.block()
        self.assertEqual(block["tool"], understanding.TOOL)
        with patch.object(codegraph_tool, "VERSION", "9.9.9"), patch.dict(understanding.TOOL, {"version": "9.9.9"}):
            # The pin moved: the manifest that was bound under the old one still plans (a frozen plan stays
            # readable), and the index of the old pin binds no more, for the bind and for the check alike.
            plan = plan_capabilities(self.root, {**self.manifest, "understanding": block})
            self.assertEqual(plan["manifest"]["understanding"]["tool"]["version"], "1.6.4")
            self.refused("index_version_mismatch")
            unbound = plan_capabilities(self.root, self.manifest)
            self.assertEqual(scope_check.check_scope(self.root, unbound, self.index)["index"], "index_version_mismatch")
        # Every reader opens an index in one place, which refuses one whose changes are not in its file yet.
        opened, counted = [], []
        real = codegraph_tool.open_index
        unbound = plan_capabilities(self.root, self.manifest)
        with patch.object(codegraph_tool, "open_index", side_effect=lambda path: opened.append(Path(path)) or real(path)):
            for read in (self.bound, lambda: scope_check.check_scope(self.root, unbound, self.index),
                         lambda: codegraph_tool.dump_index(self.index)):
                read()
                counted.append(len(opened))
        # The bind once; the check for the rule, for its rows and for its question to the bind; the dump once.
        # (Exactly: a reader that opened the index another way would be missing from the count.)
        self.assertEqual(counted, [1, 4, 5])
        self.assertEqual({path.resolve() for path in opened}, {Path(self.index).resolve()})
        for suffix in ("-wal", "-journal"):
            side = Path(str(self.index) + suffix)
            side.write_bytes(b"")
            real(self.index).close()  # an empty one holds nothing back
            side.write_bytes(b"pending")
            with self.assertRaises(codegraph_tool.PendingChanges):
                real(self.index)
            self.assertEqual(scope_check.check_scope(self.root, plan_capabilities(self.root, self.manifest),
                                                     self.index)["index"], "index_unreadable")
            self.refused("index_unreadable")
            side.unlink()


class SourceBindingTests(Project):
    """What a bound manifest is bound to, and what moves on without making it stale."""

    def test_freshness_rejects_implementation_resource_commit_and_inventory_changes(self):
        metadata = self.block()
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        for name, content in [("shapes/base.py", "class Shape:\n    pass\n"), ("shapes/config/default.yaml", "{}\n")]:
            original = (self.root / name).read_text()
            (self.root / name).write_text(content)
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                validate_understanding_source(self.root, metadata)
            (self.root / name).write_text(original)
        # A commit that changes a file the block describes makes it stale, and planning says to bind again.
        bound = self.bound()["manifest"]
        (self.root / "shapes/base.py").write_text("class Shape:\n    pass\n")
        self.git("commit", "-qam", "the source moved on")
        with self.assertRaisesRegex(ValueError, "stale.*build the structure index again and bind the manifest again"):
            validate_understanding_source(self.root, metadata)
        with self.assertRaisesRegex(ValueError, "stale"):
            plan_capabilities(self.root, bound, excluded=[])

    def test_a_file_git_does_not_hold_stops_a_plan_on_a_checkout_and_not_in_a_tree_nanolize_made_for_a_job(self):
        from nanolize.leaf_test_design import _private_repository, _with_tests, commit_tests
        from nanolize.repository import git_directory, made_by_nanolize
        manifest = self.bound()["manifest"]
        block = manifest["understanding"]
        # What the steps of a job leave in the tree they run in: the record of an installed package, a data
        # file of a test run, a build product beside the source, a generated module.
        left = ("shapes.egg-info/PKG-INFO", ".coverage", "shapes/native/area.o", "generated.py")

        # On a checkout (where a manifest is bound) the plan is as strict as the bind: each of them is named.
        self.assertIsNone(git_directory(self.root))
        for name in left:
            with self.subTest(checkout=name):
                path = self.write(name, "generated\n")
                for held in (lambda: validate_understanding_source(self.root, block),
                             lambda: plan_capabilities(self.root, manifest, excluded=[])):
                    with self.assertRaisesRegex(ValueError, "uncommitted changes: " + name.replace(".", "[.]")):
                        held()
                self.refused("source_untracked")
                self.assertEqual(bindable(self.root, self.manifest, self.index)["reason"], "source_untracked")
                path.unlink()
        self.assertEqual(validate_understanding_source(self.root, block)["status"], "current")

        # So it is on a checkout that is itself a worktree of a repository lying beside it under its name, as
        # some owners keep theirs: nanolize's own trees of that layout are told by the branch they are made with.
        subprocess.run(["git", "clone", "--quiet", "--bare", str(self.root), str(self.base / "work.git")], check=True,
                       capture_output=True)
        subprocess.run(["git", "worktree", "add", "--quiet", str(self.base / "work"), self.head], cwd=self.base / "work.git",
                       check=True, capture_output=True)
        work = self.base / "work"
        self.assertIsNotNone(git_directory(work))
        self.assertFalse(made_by_nanolize(work))
        self.assertEqual(plan_capabilities(work, manifest, excluded=[])["understanding"], block)
        (work / ".coverage").write_text("generated\n")
        with self.assertRaisesRegex(ValueError, "uncommitted changes: [.]coverage"):
            plan_capabilities(work, manifest, excluded=[])
        # An incomplete snapshot is refused, and the refusal says how many warnings the reading gave. What made
        # it so is said by a bind, to its host: this refusal is raised in a job, where its text is the
        # controller's to read, and a warning can be Git's own words or a directory of this machine.
        os.symlink(self.index, self.root / "OUTSIDE")
        with self.assertRaisesRegex(ValueError, r"complete repository snapshot \(1 warning from reading the tree; a bind's "
                                                r"answer for that tree says it in words\)$") as refused:
            validate_understanding_source(self.root, block)
        self.assertNotIn("OUTSIDE", str(refused.exception))
        self.assertIn("OUTSIDE", bind_understanding(self.root, shapes.manifest(), self.index)["detail"])
        (self.root / "OUTSIDE").unlink()
        # A link that leads nowhere makes no snapshot incomplete for a binding. It is a file Git does not
        # hold, named like any other.
        os.symlink("nowhere", self.root / "DANGLING")
        with self.assertRaisesRegex(ValueError, "uncommitted changes: DANGLING"):
            validate_understanding_source(self.root, block)
        self.assertEqual(bind_understanding(self.root, shapes.manifest(), self.index)["reason"], "source_untracked")
        (self.root / "DANGLING").unlink()

        # In a tree nanolize made from the commit (here as a test design makes its own: a worktree of a
        # repository beside it; a job's worktrees are told by the job's record) a file Git does not hold is
        # compared only where it is production source.
        (self.base / "design").mkdir()
        tree = _private_repository(self.root, self.head, self.base / "design" / "tree")
        self.assertTrue(made_by_nanolize(tree))
        before = plan_capabilities(tree, manifest, excluded=[])
        for name in left[:-1]:
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_text("generated\n")
        os.symlink("README.md", tree / "LATEST")
        self.assertTrue(collect_snapshot(tree)["complete"])
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")
        # A link that leads nowhere, or out of the tree, makes a snapshot incomplete, and a plan of a manifest
        # without a block goes on with it. What a left-out file did to the snapshot is left out with it.
        os.symlink("nowhere", tree / "DANGLING")
        os.symlink(str(self.base), tree / "OUTSIDE")
        self.assertFalse(collect_snapshot(tree)["complete"])
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")
        plan_capabilities(tree, self.manifest, excluded=[])
        # A file that is source by its name stays in the comparison also where the snapshot could not read
        # it (a link that leads out of the tree, which Python would import): the tree is refused for it.
        (self.base / "elsewhere.py").write_text("VALUE = 1\n")
        os.symlink(str(self.base / "elsewhere.py"), tree / "shapes/linked.py")
        with self.assertRaisesRegex(ValueError, r"complete repository snapshot \(\d+ warnings? from reading the tree; a bind's "
                                                r"answer for that tree says (it|them) in words\)$"):
            validate_understanding_source(tree, block)
        (tree / "shapes/linked.py").unlink()
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")
        after = plan_capabilities(tree, manifest, excluded=[])
        for key in ("manifest_sha256", "understanding", "git_head", "inventory"):
            self.assertEqual(after[key], before[key], key)
        # The plan itself still sees them, as the plan of a manifest without a block does: a job that compares
        # its tree with what was reviewed (the measurement) finds them there.
        unbound = plan_capabilities(tree, self.manifest, excluded=[])
        self.assertEqual(unbound["size_measurement"], after["size_measurement"])
        self.assertNotEqual(after["size_measurement"], before["size_measurement"])
        # Production source that Git does not hold is refused there too: no block covers it.
        for name in (left[-1], "shapes/plugins/later.py"):
            (tree / name).write_text("VALUE = 1\n")
            for held in (lambda: validate_understanding_source(tree, block), lambda: plan_capabilities(tree, manifest, excluded=[]),
                         lambda: _with_tests(manifest, [], tree)):
                with self.assertRaisesRegex(ValueError, "uncommitted changes: " + name + "|own other source files"):
                    held()
            plan_capabilities(tree, self.manifest, excluded=[])  # the manifest without a block plans it
            (tree / name).unlink()
        # The test design's move of the commit binds the same files: nothing that was left out enters the block.
        head = commit_tests(tree, [{"path": "tests/test_nanolize_designed.py", "content": "def test_it():\n    pass\n"}])
        moved = _with_tests(manifest, [], tree)["understanding"]["source"]
        self.assertEqual(moved, {**block["source"], "git_head": head})
        # Everything of a file Git holds is compared there as a bind compares it: changed, removed, staged,
        # and added by a commit.
        readme = (tree / "README.md").read_text()
        for change in (lambda: (tree / "README.md").write_text(readme + "more\n"), (tree / "README.md").unlink,
                       lambda: subprocess.run(["git", "add", ".coverage"], cwd=tree, check=True, capture_output=True)):
            change()
            for held in (lambda: plan_capabilities(tree, manifest, excluded=[]), lambda: _with_tests(manifest, [], tree)):
                with self.assertRaisesRegex(ValueError, "uncommitted changes: (README.md|.coverage)|complete repository snapshot"):
                    held()
            (tree / "README.md").write_text(readme)
            subprocess.run(["git", "reset", "-q"], cwd=tree, check=True, capture_output=True)
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")
        subprocess.run(["git", "add", ".coverage"], cwd=tree, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=nanolize test", "-c", "user.email=nanolize@example.invalid", "commit", "-qm",
                        "A file the block does not describe"], cwd=tree, check=True, capture_output=True)
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_understanding_source(tree, block)
        with self.assertRaisesRegex(ValueError, "Test design changed reviewed non-test source"):
            _with_tests(manifest, [], tree)
        subprocess.run(["git", "reset", "-q", "--hard", head], cwd=tree, check=True, capture_output=True)
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")
        # Where Git cannot say which files it does not hold (it does not answer, or fails), nothing is left
        # out: the file a check left is refused by name, as on a checkout.
        from nanolize import understanding
        real = understanding.run_git

        def unlisted(failure):
            def run(root, *arguments, **options):
                if "--others" in arguments:
                    if failure is None:
                        raise subprocess.TimeoutExpired("git", 20)
                    return subprocess.CompletedProcess(["git"], failure, b"", b"fatal")
                return real(root, *arguments, **options)
            return run

        (tree / "DANGLING").unlink()
        (tree / "OUTSIDE").unlink()
        (tree / ".coverage").write_text("generated\n")
        for failure in (None, 128):
            with patch.object(understanding, "run_git", side_effect=unlisted(failure)), \
                    self.assertRaisesRegex(ValueError, "uncommitted changes: [.]coverage"):
                validate_understanding_source(tree, block)
        self.assertEqual(validate_understanding_source(tree, block)["status"], "current")

    def test_a_commit_of_test_files_alone_leaves_the_block_current(self):
        # The conversion writes the recovered tests and has them committed, and the plan is made after that.
        manifest = self.bound()["manifest"]
        metadata = manifest["understanding"]
        self.write("tests/test_nanolize_recovered_core.py", "def test_it():\n    pass\n")
        self.commit("Add the test files nanolize recovered")
        self.assertNotEqual(self.head, metadata["source"]["git_head"])
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        self.assertEqual(plan_capabilities(self.root, manifest, excluded=[])["git_head"], self.head)
        self.git("commit", "--allow-empty", "-qm", "nothing changed")
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")

    def test_a_recovered_test_file_beside_the_source_leaves_the_block_current(self):
        # A nested module named like a test that imports neither pytest nor unittest is production source,
        # and the file a conversion writes from it lies beside it: a test, whatever it imports.
        self.write("shapes/test_time_augmentation.py", "def augment():\n    return 1\n")
        self.commit("A module named like a test")
        manifest = shapes.manifest()
        manifest["capabilities"][1]["paths"].append("shapes/test_time_augmentation.py")
        manifest = self.bound(manifest=manifest)["manifest"]
        metadata = manifest["understanding"]
        name = "shapes/test_nanolize_recovered_test_time_augmentation.py"
        self.assertIn("shapes/test_time_augmentation.py", metadata["source"]["files"])
        self.write(name, "# Generated by nanolize contract-propose from shapes/test_time_augmentation.py. Do not edit.\n"
                   "from shapes.test_time_augmentation import augment\n\n\ndef test_augment():\n    assert augment() == 1\n")
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")  # written, not committed
        self.commit("Add the test files nanolize recovered")
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        self.assertEqual(plan_capabilities(self.root, manifest, excluded=[])["git_head"], self.head)
        found = discover_capabilities(self.root)
        self.assertIn(name, found["test_files"])
        self.assertNotIn(name, found["inventory"])
        self.assertIn("shapes/test_time_augmentation.py", found["inventory"])

    def test_tests_and_analysis_artifacts_do_not_invalidate_the_block(self):
        metadata = self.block()
        self.write("tests/test_shapes.py", "# changed test still separately frozen\n")
        self.write("tests/test_new.py", "# new characterization test\n")
        for dirname in [".nanolize", "graphify-out"]:  # the second: what an earlier version left in a repository
            (self.root / dirname).mkdir()
            (self.root / dirname / "graph.json").write_text("{}")
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        self.bound()

    def test_tracked_files_in_unmeasured_directories_are_reported_and_do_not_block_a_bind(self):
        for name in ("vendor/lib.go", "shapes/build/gen.py", "build"):
            self.write(name, "x = 1\n")
        self.commit()
        snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"], "left out by design, not an incomplete inventory")
        self.assertEqual(snapshot["warnings"], [], "a warning would mark the size measurement incomplete")
        self.assertFalse([name for name in snapshot["files"] if name.startswith(("vendor/", "shapes/build/", "build"))])
        self.assertEqual(snapshot["unmeasured"], ["shapes/build/", "vendor/"], "a file named build is no directory")
        self.assertIn("Not inspected, measured or rewritten (kept unchanged): shapes/build/, vendor/",
                      discover_capabilities(self.root)["limitations"])
        self.assertEqual(self.block()["relations"], [
            {"source": a, "target": b, "kind": "related", "evidence": "extracted", "counts": counts,
             "from_init": from_init, "modules": modules}
            for (a, b), (counts, from_init, modules) in sorted(shapes.RELATIONS.items())])

    def test_tracked_internal_documentation_links_are_bound(self):
        (self.root / "docs").mkdir()
        for suffix in (".md", ".rst", ".txt"):
            self.write("guide" + suffix, "Documentation, not executable source.\n")
            (self.root / "docs" / ("guide" + suffix)).symlink_to("../guide" + suffix)
        self.commit()
        metadata = self.block()
        for suffix in (".md", ".rst", ".txt"):
            name = "docs/guide" + suffix
            target = (self.root / ("guide" + suffix)).read_bytes()
            expected = hashlib.sha256(b"symlink\0" + os.fsencode("../guide" + suffix) + b"\0" + target).hexdigest()
            self.assertEqual(metadata["source"]["files"][name], expected)
            self.assertNotEqual(metadata["source"]["files"][name], hashlib.sha256(target).hexdigest())
            self.assertTrue((self.root / name).is_symlink())
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")

    def test_a_documentation_link_to_a_file_without_a_suffix_is_bound(self):
        # docs/license.md -> ../LICENSE: the link that rewrite.protected_files keeps as a link.
        (self.root / "docs").mkdir()
        self.write("LICENSE", "MIT\n")
        (self.root / "docs/license.md").symlink_to("../LICENSE")
        self.commit()
        metadata = self.block()
        expected = hashlib.sha256(b"symlink\0" + os.fsencode("../LICENSE") + b"\0MIT\n").hexdigest()
        self.assertEqual(metadata["source"]["files"]["docs/license.md"], expected)
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")

    def test_a_tracked_link_to_a_directory_without_production_source_is_bound_by_its_text(self):
        # SWE-agent: docs/assets/readme_assets -> a directory of images. The snapshot holds the link as one
        # entry (its text), and the source check accepts exactly that entry: the commit's blob is the text.
        from nanolize import understanding
        self.write("assets/logo.svg", "<svg/>\n")
        (self.root / "docs").mkdir()
        link = self.root / "docs/assets"
        link.symlink_to("../assets")
        self.commit()
        snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"], snapshot["warnings"])
        self.assertEqual(understanding._clean_source(self.root, snapshot), {"docs/assets"})
        metadata = self.block()
        self.assertEqual(metadata["source"]["files"]["docs/assets"],
                         hashlib.sha256(b"symlink\0" + os.fsencode("../assets") + b"\0").hexdigest())
        self.assertNotIn("docs/assets/logo.svg", metadata["source"]["files"])
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        # The entry is held to the tree again: one that says ``directory`` of a link whose target holds what
        # may be production source, that leads elsewhere than its text says, or that is no link, is refused.
        forged = {**snapshot, "files": {**snapshot["files"], "assets/tool.py": {
            "sha256": "0" * 64, "size": 1, "kind": "source", "lines": 1}}}
        with self.assertRaises(understanding.SourceRefusal) as refused:
            understanding._directory_link(self.root, "docs/assets", forged)
        self.assertEqual(refused.exception.code, "source_symlink")
        for entry in ({**snapshot["files"]["docs/assets"], "symlink_target": "../shapes"},
                      {**snapshot["files"]["docs/assets"], "kind": "test"},
                      {key: value for key, value in snapshot["files"]["docs/assets"].items() if key != "directory"}):
            with self.subTest(entry=entry), self.assertRaises(understanding.SourceRefusal):
                understanding._directory_link(self.root, "docs/assets", {**snapshot, "files": {
                    **snapshot["files"], "docs/assets": entry}})
        # Another text for the same directory is a change that is not committed.
        link.unlink()
        link.symlink_to("./../assets")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            validate_understanding_source(self.root, metadata)
        link.unlink()
        link.symlink_to("../assets")
        # A link into production source is still no file of a snapshot, which is incomplete for it.
        (self.root / "docs/code").symlink_to("../shapes")
        self.commit()
        result = self.refused("source_incomplete")
        self.assertIn("Skipped symbolic link into an excluded or non-file target: docs/code", result["detail"])

    def test_a_source_file_that_does_not_parse_is_bound_by_its_bytes(self):
        # mypy: a stub written not to parse made every bind and every index build answer source_incomplete.
        # A binding holds each file that is no test by its bytes, which were read: whether the missing
        # analysis matters is the question of a selection, asked where one is known.
        from nanolize import understanding
        self.write("stubs/blocker.py", "def broken(\n")
        self.commit()
        snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], understanding.unread(snapshot)), (False, []))
        metadata = self.block()
        self.assertEqual(metadata["source"]["files"]["stubs/blocker.py"], hashlib.sha256(b"def broken(\n").hexdigest())
        self.assertEqual(validate_understanding_source(self.root, metadata)["status"], "current")
        # A committed link that leads nowhere is no reason to call the snapshot incomplete for a binding
        # either: it is a link no binding takes, refused by its name.
        (self.root / "notes.txt").symlink_to("nowhere")
        self.commit()
        self.assertEqual(understanding.unread(collect_snapshot(self.root)), [])
        self.assertIn("notes.txt", self.refused("source_symlink")["detail"])
        # In a test directory it is no file a binding holds at all.
        self.git("mv", "notes.txt", "tests/notes.txt")
        self.commit()
        self.bound()

    def test_a_documentation_link_without_a_suffix_leads_only_to_an_ordinary_file_that_is_no_source(self):
        self.write("NOTICE", "A notice.\n")
        self.write("Makefile", "all:\n")
        self.commit()
        for name, target in (("build.md", "Makefile"), ("copy.md", "COPYING"), ("ALIAS", "NOTICE"),
                             ("alias.json", "NOTICE"), ("source.md", "shapes/base.py")):
            link = self.root / name
            extra = self.root / "COPYING"
            if target == "COPYING":
                extra.symlink_to("NOTICE")  # a notice reached through a second link
            link.symlink_to(target)
            self.commit()
            with self.subTest(link=name):
                self.refused("source_symlink")
            link.unlink()
            extra.unlink(missing_ok=True)
            self.commit()

    def test_documentation_link_text_target_and_file_type_changes_are_rejected(self):
        (self.root / "docs").mkdir()
        target = self.write("guide.md", "Original documentation.\n")
        (self.root / "same-content.md").write_bytes(target.read_bytes())
        link = self.root / "docs/guide.md"
        link.symlink_to("../guide.md")
        self.commit()
        metadata = self.block()
        for replacement in ("./../guide.md", "../same-content.md"):
            link.unlink()
            link.symlink_to(replacement)
            with self.subTest(link=replacement), self.assertRaisesRegex(ValueError, "uncommitted"):
                validate_understanding_source(self.root, metadata)
        link.unlink()
        link.symlink_to("../guide.md")
        original = target.read_bytes()
        target.write_text("Changed documentation.\n")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            validate_understanding_source(self.root, metadata)
        target.write_bytes(original)
        link.unlink()
        link.write_text("../guide.md")
        with self.assertRaisesRegex(ValueError, "symbolic"):
            validate_understanding_source(self.root, metadata)

    def test_untracked_documentation_links_and_source_or_dependency_links_are_rejected(self):
        self.write("guide.md", "A guide.\n")
        self.write("requirements.txt", "example-package\n")
        self.commit()
        untracked = self.root / "untracked.md"
        untracked.symlink_to("guide.md")
        self.refused("source_untracked")
        untracked.unlink()
        for name, target in (("source.py", "shapes/base.py"), ("source.md", "shapes/base.py"),
                             ("requirements-alias.txt", "guide.md"),
                             ("dependency.md", "requirements.txt"), ("resource.json", "guide.md")):
            link = self.root / name
            link.symlink_to(target)
            self.commit()
            with self.subTest(link=name):
                self.refused("source_symlink")
            link.unlink()
            self.commit()

    def test_external_and_broken_documentation_links_leave_incomplete_snapshots(self):
        with tempfile.TemporaryDirectory(prefix="nanolize-external-doc-") as external:
            outside = Path(external) / "guide.md"
            outside.write_text("External documentation must not be bound.\n")
            for target in (outside, self.root / "missing.md"):
                link = self.root / "linked.md"
                link.symlink_to(target)
                self.commit()
                with self.subTest(target=target):
                    self.assertFalse(collect_snapshot(self.root)["complete"])
                    if target == outside:
                        self.assertIn("complete repository snapshot", self.refused("source_incomplete")["detail"])
                    else:  # a committed link that leads nowhere: a link no binding takes, by its name
                        self.assertIn("linked.md", self.refused("source_symlink")["detail"])
                link.unlink()
                self.commit()

    def test_documentation_target_cannot_traverse_even_an_internal_directory_symlink(self):
        (self.root / "docs").mkdir()
        self.write("real-docs/guide.md", "A tracked internal document.\n")
        (self.root / "route").symlink_to("real-docs", target_is_directory=True)
        # Excluding this untracked alias isolates the linked target validation:
        # the snapshot itself is complete and contains only tracked documents.
        (self.root / ".git/info/exclude").write_text("route\n")
        (self.root / "docs/guide.md").symlink_to("../route/guide.md")
        self.commit()
        self.assertTrue(collect_snapshot(self.root)["complete"])
        self.refused("source_symlink")

    def test_git_clean_filters_are_never_executed(self):
        marker = self.root / "filter-executed"
        self.write(".gitattributes", "*.py filter=unexpected\n")
        self.commit()
        # Configure after committing attributes: binding must only read raw
        # Git objects and never run a working-tree normalization filter.
        self.git("config", "filter.unexpected.clean", "touch filter-executed; cat")
        self.bound()
        self.assertFalse(marker.exists())
        (self.root / "shapes/base.py").write_text("# dirty body\n")
        self.refused("source_modified")
        self.assertFalse(marker.exists())

    def test_binding_is_read_only_and_runs_nothing_of_the_project(self):
        marker = self.base / "executed"
        self.write("shapes/units.py", f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
        self.commit()
        shapes.change(self.index, "UPDATE files SET content_hash = ? WHERE path = 'shapes/units.py'",
                      hashlib.sha256((self.root / "shapes/units.py").read_bytes()).hexdigest())
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts}
        result = self.bound()
        self.assertFalse(marker.exists())
        self.assertEqual(before, {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*")
                                  if p.is_file() and ".git" not in p.parts})
        self.assertEqual(result["manifest"]["checks"], shapes.MANIFEST["checks"])  # no check comes from an index
        self.assertFalse(result["manifest"]["understanding"]["behavior_verified"])
        self.assertIn('"behavior_verified": false', json.dumps(result))

    def test_malformed_metadata_is_rejected_where_a_source_is_checked(self):
        for metadata in [None, {"nodes": {}}, {"nodes": [{"capability_id": []}]}]:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                validate_understanding_source(self.root, metadata)


class KnowledgeTests(Project):
    """A bound manifest with knowledge: the manifest a conversion wrote, and what its job's authors read."""

    def converted(self):
        from nanolize.graph_contract import convert
        manifest, report = convert(self.root, shapes.manifest())
        self.assertEqual(report["recovered_files"]["commit"], [], "the sample's check has no test file to recover")
        return manifest

    def test_a_converted_manifest_with_its_knowledge_can_be_bound(self):
        # The manifest of a plan holds the knowledge that was derived from it. With a block attached that
        # knowledge is bound to another source and holds other relations: planning refuses it twice over.
        converted = self.converted()
        planned = plan_capabilities(self.root, converted, excluded=[])["manifest"]
        self.assertEqual(planned["knowledge"]["source_binding"], {})
        block = self.block(manifest=converted)
        with self.assertRaisesRegex(ValueError, "Knowledge source binding differs from understanding"):
            plan_capabilities(self.root, {**planned, "understanding": block}, excluded=[])
        # A bind leaves that knowledge out; it is derived again, with the block, where the manifest is planned.
        result = self.bound(manifest=planned)
        bound = result["manifest"]
        self.assertNotIn("knowledge", bound)
        self.assertEqual({key: value for key, value in bound.items() if key != "understanding"},
                         {key: value for key, value in planned.items() if key != "knowledge"})
        self.assertEqual(bound["understanding"], block)
        plan = plan_capabilities(self.root, bound, excluded=[])
        self.assertEqual(plan["manifest_sha256"], result["report"]["manifest_sha256"])
        self.assertEqual(plan["manifest"]["knowledge"]["source_binding"], {
            "graph_sha256": block["graph_sha256"], "content_sha256": block["source"]["content_sha256"],
            "git_head": block["source"]["git_head"]})
        self.assertEqual(replan({key: value for key, value in plan.items() if key != "operation_contract_digest"})["manifest"],
                         plan["manifest"])
        # Bound first and converted afterwards works too: the conversion keeps the block and drops the knowledge.
        from nanolize.graph_contract import convert
        later = convert(self.root, self.bound()["manifest"])[0]
        self.assertEqual(later["understanding"], block)
        self.assertEqual(plan_capabilities(self.root, later, excluded=[])["manifest_sha256"], plan["manifest_sha256"])

    def test_a_manifest_whose_knowledge_is_its_owners_keeps_it_bound_to_the_new_block(self):
        from nanolize.knowledge import build_knowledge
        manifest = shapes.manifest()
        enrichment = {"schema_version": 1, "contracts": [{
            "id": "api.area", "capabilities": ["circle"], "kind": "interface", "status": "reviewed",
            "statement": "A circle reports its area in square metres.", "evidence_ids": [], "details": {}}]}
        manifest["knowledge"] = build_knowledge(plan_capabilities(self.root, manifest, excluded=[])["manifest"], enrichment)
        result = self.bound(manifest=manifest)
        block, library = result["manifest"]["understanding"], result["manifest"]["knowledge"]
        self.assertEqual(library["source_binding"], {"graph_sha256": block["graph_sha256"], "git_head": self.head,
                                                     "content_sha256": block["source"]["content_sha256"]})
        self.assertEqual({key: value for key, value in library.items() if key != "source_binding"},
                         {key: value for key, value in manifest["knowledge"].items() if key != "source_binding"})
        self.assertEqual(manifest["knowledge"]["source_binding"], {}, "the manifest that was given is not changed")
        plan = plan_capabilities(self.root, result["manifest"], excluded=[])
        self.assertIn("api.area", {item["id"] for item in plan["manifest"]["knowledge"]["contracts"]})
        # Bound again with nothing changed, the knowledge follows once more.
        again = self.bound(manifest=result["manifest"])
        self.assertEqual(again["manifest"], result["manifest"])
        # A library that is bound already may hold the relationships of its block. It is refused where the
        # new block says something else (ownership that changed), where the manifest no longer has that
        # block, and where the block was a Graphify import, whose records an author must never be handed.
        said = "knowledge was built for another understanding block.*Remove the knowledge field.*build the knowledge again"
        moved = copy.deepcopy(result["manifest"])
        moved["capabilities"][5]["paths"].append("shapes/draw.py")
        orphan = {key: value for key, value in result["manifest"].items() if key != "understanding"}
        graphify = {**shapes.manifest(), "understanding": GRAPHIFY_BLOCK, "knowledge": {
            **manifest["knowledge"], "source_binding": {"graph_sha256": "a" * 64, "content_sha256": "d" * 64, "git_head": "c" * 40},
            "relations": [{"id": "r-old", "source": "render", "target": "draw", "kind": "related", "status": "inferred",
                           "evidence_ids": ["e-old"]}],
            "evidence": [*manifest["knowledge"]["evidence"], {"id": "e-old", "kind": "graph", "description":
                         "Graphify relationship metadata; a structural planning hint, not verified behavior."}]}}
        for stale in (moved, orphan, graphify):
            with self.assertRaisesRegex(ValueError, said):
                self.bind(manifest=stale)
        # Without the field the manifest binds, as the message says.
        self.bound(manifest={key: value for key, value in graphify.items() if key != "knowledge"})

    def test_the_knowledge_of_a_job_built_from_a_bound_manifest_holds_fact_relations_only(self):
        from nanolize.knowledge import compile_knowledge
        bound = self.bound(manifest=self.converted())["manifest"]
        plan = plan_capabilities(self.root, bound, excluded=[])
        library = plan["manifest"]["knowledge"]
        related = {(item["source"], item["target"]): item for item in library["relations"] if item["kind"] == "related"}
        # One record for each pair of the block, each extracted; the pair that only a hint names is none.
        self.assertEqual(set(related), set(shapes.RELATIONS))
        self.assertEqual({item["status"] for item in related.values()}, {"extracted"})
        self.assertNotIn(("tools", "base"), related)
        self.assertEqual({(item["kind"], item["status"]) for item in library["relations"]},
                         {("related", "extracted"), ("required", "reviewed")})
        # What the manifest declares stays what is required, whatever the index found or did not find.
        required = {(item["source"], item["target"]) for item in library["relations"] if item["kind"] == "required"}
        self.assertEqual(required, {(node["id"], target) for node in bound["capabilities"]
                                    for target in node.get("depends_on", [])})
        self.assertIn(("draw", "base"), required)       # declared, with no reference at all
        self.assertNotIn(("render", "draw"), required)  # a reference, and no declared dependency
        evidence = {item["id"]: item["description"] for item in library["evidence"]}
        text = evidence[related[("plugins", "core")]["evidence_ids"][0]]
        self.assertIn("resolved through an import: calls 2, imports 2.", text)
        self.assertNotIn("Graphify", json.dumps(library))
        # The same text whatever the order of the block's keys (a manifest read back from a file has them sorted).
        reread = json.loads(json.dumps(bound, sort_keys=True))
        self.assertEqual(plan_capabilities(self.root, reread, excluded=[])["manifest_sha256"], plan["manifest_sha256"])
        # What authors of the selected scope read: the relations with both ends kept, and no path, name or line.
        scope = plan_capabilities(self.root, bound, excluded=["tools", "render", "draw"])
        package = compile_knowledge(scope)
        kept = set(scope["selection"]["kept"])
        self.assertEqual({(item["source"], item["target"]) for item in package["relations"] if item["kind"] == "related"},
                         {pair for pair in shapes.RELATIONS if set(pair) <= kept})
        told = json.dumps(package)
        for private in ("shapes/", "Graphify", "codegraph", "instance-method", "draw_text"):
            self.assertNotIn(private, told)
        self.assertIn("Static relationships between capabilities cannot establish", told)

    def test_a_knowledge_package_of_an_earlier_version_is_refused_as_one(self):
        from nanolize import knowledge
        package = knowledge.compile_knowledge(plan_capabilities(self.root, shapes.manifest(), excluded=[]))
        self.assertEqual(knowledge.query_knowledge(package, "circle")["package_sha256"], package["package_sha256"])
        old = copy.deepcopy(package)
        old["limitations"][1] = "Static Graphify relationships cannot establish complete behavior or semantic equivalence."
        old["package_sha256"] = knowledge._digest({key: value for key, value in old.items() if key != "package_sha256"})
        # The message says what is true of every package of that version, with a graph behind it or without:
        # it carries the earlier sentence, and it is exported again. It claims nothing about where the
        # package's relationships came from.
        with self.assertRaisesRegex(ValueError, "written by an earlier version of nanolize: among its limitations it "
                                    "carries a sentence that packages of this version do not.*make the package again") as refused:
            knowledge.query_knowledge(old, "circle")
        self.assertIn(knowledge.EARLIER_LIMITATION, str(refused.exception))
        self.assertNotIn("came from", str(refused.exception))
        # A package that is altered in another way is still said to be altered.
        altered = copy.deepcopy(package)
        altered["limitations"][1] = "Relationships establish equivalence."
        altered["package_sha256"] = knowledge._digest({key: value for key, value in altered.items() if key != "package_sha256"})
        with self.assertRaisesRegex(ValueError, "limitations are missing or altered"):
            knowledge.query_knowledge(altered, "circle")


if __name__ == "__main__":
    unittest.main()
