# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The examples of the structure index: the sample project's helpers, its manifest and its binding.

Nothing here starts the indexing tool. The two offline demos copy the sample project, load its
recorded index (examples/structure_index/index.jsonl) and bind a reviewed manifest of the project
to it; the tests here hold what they start from. The demos themselves are run by
tests/test_understanding_cli.py and tests/test_understanding_delivery.py.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import code_index_fixture

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
# The pairs of capabilities of the sample manifest between whose files the recorded index holds an
# edge that the tool resolved through an import: what a binding of that manifest relates.
RELATED = {("api", "geometry"), ("api", "registry"), ("registry", "geometry"), ("render", "geometry"),
           ("report", "api"), ("report", "geometry"), ("report", "registry"), ("report", "render")}
KEPT = {"shapes/__init__.py", "shapes/base.py", "shapes/circle.py", "shapes/square.py", "shapes/units.py",
        "shapes/registry.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py"}
GONE = {"shapes/render.py", "shapes/draw.py", "tools/report.py", "shapes/native/area.cpp", "shapes/native/area.h",
        "scripts/build.sh"}


def sample():
    """The sample project's helpers, read as the demos read them."""
    path = EXAMPLES / "structure_index" / "sample.py"
    module = type(sys)("structure_index_sample_under_test")
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


def rows(database):
    connection = sqlite3.connect("file:%s?mode=ro&immutable=1" % Path(database).as_posix(), uri=True)
    try:
        tables = [name for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {table: (connection.execute("PRAGMA table_info(%s)" % table).fetchall(),
                        sorted(connection.execute("SELECT * FROM %s" % table).fetchall(), key=repr))
                for table in tables}
    finally:
        connection.close()


class SampleProjectTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-sample-test-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.before = self.left_beside_the_fixture()
        self.sample = sample()

    @staticmethod
    def left_beside_the_fixture():
        return sorted(str(path) for path in (EXAMPLES / "structure_index").rglob("*") if path.is_file())

    def test_the_examples_loader_writes_the_database_the_test_fixture_writes(self):
        # The demos ship without the tests, so they carry a copy of the fixture's loader: the two write
        # the same tables, columns and rows, or a demo would bind another index than the tests do.
        commit = "0123456789abcdef0123456789abcdef01234567"
        ours = self.sample.load_index(self.base / "ours.db", commit)
        theirs = code_index_fixture.load(self.base / "theirs.db", commit=commit)
        self.assertEqual(rows(ours), rows(theirs))
        self.assertEqual({table for table in rows(ours)},
                         {"nodes", "edges", "files", "unresolved_refs", "project_metadata"})
        self.assertEqual(self.sample.INDEX, code_index_fixture.INDEX)
        self.assertEqual(self.sample.PROJECT, code_index_fixture.PROJECT)

    def test_the_sample_repository_holds_the_bytes_the_index_was_built_from(self):
        project = self.base / "shapes"
        commit = self.sample.repository(project)
        self.assertRegex(commit, r"^[0-9a-f]{40}$")
        self.assertEqual(self.sample.git(project, "status", "--porcelain"), "")
        index = sqlite3.connect(self.sample.load_index(self.base / "index.db", commit))
        self.addCleanup(index.close)
        listed = dict(index.execute("SELECT path, content_hash FROM files"))
        self.assertGreaterEqual(len(listed), 15)
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((project / name).read_bytes()).hexdigest(), digest, name)
        # The delivery checks are in the commit, under the tests; nothing of the examples' own files is.
        tracked = set(self.sample.git(project, "ls-files").splitlines())
        self.assertLessEqual({"tests/delivery/snapshot.py", "tests/delivery/build_wheel.py",
                              "tests/delivery/smoke_installed.py", "tests/test_shapes.py"}, tracked)
        self.assertFalse({"capabilities.json", "index.jsonl", "sample.py"} & tracked)
        self.assertFalse([name for name in tracked if "__pycache__" in name or name.endswith(".pyc")])
        # The fixture itself is left as it was: a test repository is a copy of the whole project
        # directory, so a file a run left there would enter every one of them.
        self.assertEqual(self.left_beside_the_fixture(), self.before)

    def test_the_sample_manifest_owns_every_source_file_once_and_its_checks_pass_on_the_original(self):
        from nanolize.capabilities import discover_capabilities, plan_capabilities
        project = self.base / "shapes"
        self.sample.repository(project)
        manifest = self.sample.manifest(sys.executable)
        owned = [path for node in manifest["capabilities"] for path in node["paths"]]
        self.assertEqual(sorted(owned), sorted(discover_capabilities(project)["inventory"]))
        self.assertEqual(len(owned), len(set(owned)))
        self.assertEqual({path for node in manifest["capabilities"] if node["id"] in {"api", "geometry", "registry"}
                          for path in node["paths"]}, KEPT)
        self.assertEqual(set(owned) - KEPT, GONE)
        # Unbound, the manifest plans to the scope the demos select.
        plan = plan_capabilities(project, manifest, retain_percent=60, excluded=["native", "render", "report"])
        self.assertEqual(set(plan["selection"]["retained_files"]), KEPT)
        for check in manifest["checks"]:
            self.assertEqual(check["argv"][0], sys.executable)
            done = subprocess.run(check["argv"], cwd=project, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, check["name"] + ": " + done.stderr)
            self.assertTrue(json.loads(done.stdout), check["name"])
        self.assertEqual([str(path) for path in project.rglob("__pycache__")], [])  # the checks run with -B


class SampleBindingTests(unittest.TestCase):
    def test_binding_the_sample_manifest_relates_the_pairs_the_recorded_index_holds(self):
        # What both demos start from, without the demos (tests/test_understanding_cli.py and
        # tests/test_understanding_delivery.py run those): the reviewed manifest of the sample project,
        # bound to the recorded index.
        from nanolize.understanding import bind_understanding
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-sample-test-")
        self.addCleanup(temporary.cleanup)
        helpers, project = sample(), Path(temporary.name) / "shapes"
        commit = helpers.repository(project)
        reviewed = helpers.manifest(sys.executable)
        bound = bind_understanding(project, reviewed, helpers.load_index(Path(temporary.name) / "index.db", commit))
        self.assertNotEqual(bound.get("status"), "unbound", bound)
        manifest, report = bound["manifest"], bound["report"]
        # The manifest is the one that was given, plus the block.
        self.assertEqual({key: value for key, value in manifest.items() if key != "understanding"}, reviewed)
        block = manifest["understanding"]
        self.assertEqual((block["schema_version"], block["provider"]), (2, "codegraph"))
        by_pair = {(relation["source"], relation["target"]): relation for relation in block["relations"]}
        self.assertEqual(set(by_pair), RELATED)
        self.assertGreaterEqual(by_pair[("api", "registry")]["modules"], 1)  # `from . import plugins`
        self.assertGreater(by_pair[("api", "geometry")]["from_init"], 0)
        for relation in block["relations"]:
            self.assertTrue(relation["counts"] and all(count > 0 for count in relation["counts"].values()), relation)
        self.assertEqual(block["coverage"]["unmapped_source_files"], 0)
        self.assertEqual(block["coverage"]["unindexed_source_files"], 1)  # the shell script
        # What stays out of the manifest is in the report.
        self.assertEqual(report["not_indexed"], ["scripts/build.sh"])
        self.assertTrue(report["sites"])
        self.assertTrue(report["hints"])  # two method calls on a value whose type the tool guessed
        self.assertFalse({"sites", "hints", "not_indexed"} & set(block))
        # The same manifest and the same rows give the same block.
        again = bind_understanding(project, reviewed, helpers.load_index(Path(temporary.name) / "again.db", commit))
        self.assertEqual(again["manifest"], manifest)


class GraphRewriteDemoTextTests(unittest.TestCase):
    def test_the_demos_name_no_tool_that_was_replaced_and_read_no_file_that_is_gone(self):
        for name in ("run_understanding_demo.py", "run_understanding_delivery_demo.py", "run_graph_rewrite_demo.py",
                     "structure_index/sample.py", "knowledge-demo/README.md"):
            text = (EXAMPLES / name).read_text(encoding="utf-8")
            for gone in ("raphify", "import_understanding", "understanding_graphs", "built_at_commit"):
                self.assertNotIn(gone, text, name)
        # The graph rewrite demo keeps its own two delivery scripts; the understanding demos use the sample's.
        rewrite = (EXAMPLES / "run_graph_rewrite_demo.py").read_text(encoding="utf-8")
        for script in ("build_wheel.py", "smoke_installed.py"):
            self.assertIn(script, rewrite)
            self.assertTrue((EXAMPLES / "understanding_delivery" / script).is_file())
        self.assertFalse((EXAMPLES / "understanding_delivery" / "snapshot.py").exists())
        for name in ("run_understanding_demo.py", "run_understanding_delivery_demo.py"):
            text = (EXAMPLES / name).read_text(encoding="utf-8")
            self.assertIn("from nanolize.understanding import bind_understanding", text, name)
            self.assertIn('"structure_index" / "sample.py"', text, name)


if __name__ == "__main__":
    unittest.main()
