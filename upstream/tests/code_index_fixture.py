# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The structure-index fixture: a small sample project and the index codegraph 1.6.4 builds for it.

No test runs the real tool. ``examples/structure_index/index.jsonl`` holds that index as text, one JSON
object for each row (``{"table": ..., column: value, ...}``), in a fixed order and without the columns
that differ from one build to the next (timestamps, the row numbers of edges and unresolved references,
the commit the build saw). ``load`` writes the rows into a SQLite file with the tables of the real
index; ``project`` copies the sample project into a new Git repository with one commit, so that the
files a test reads are the bytes the index was built from. ``dump`` is how the text was made and what
the check against the real tool compares (nanolize.codegraph_tool.dump_index, which holds the columns
and the order). ``stored`` puts an index into the store of a state directory, by the build's own code
with the tool's two starts replaced: a test that needs a stored index gets it there and nowhere else,
since what a store's entry is belongs to the build (the database, the receipt that names the source,
the status, the log) and the bind and the scope check read no other.

The recorded index has rows and no index of the database's own. ``SYNTHESIS_SITE`` is the one index of
the real tool that calls JSON functions, for a test to add, and ``json_unsafe`` gives every reader an
SQLite to which those functions are not harmless, whatever SQLite the tests run on (``unsafe_functions``
does it for any function).
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from unittest.mock import patch

from nanolize import codegraph_tool

ROOT = Path(__file__).resolve().parents[1] / "examples" / "structure_index"
PROJECT = ROOT / "project"
INDEX = ROOT / "index.jsonl"

SCHEMA = """
CREATE TABLE nodes (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, qualified_name TEXT NOT NULL,
    file_path TEXT NOT NULL, language TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
    start_column INTEGER NOT NULL, end_column INTEGER NOT NULL, docstring TEXT, signature TEXT, visibility TEXT,
    is_exported INTEGER DEFAULT 0, is_async INTEGER DEFAULT 0, is_static INTEGER DEFAULT 0, is_abstract INTEGER DEFAULT 0,
    decorators TEXT, type_parameters TEXT, return_type TEXT, updated_at INTEGER NOT NULL);
CREATE TABLE edges (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, target TEXT NOT NULL, kind TEXT NOT NULL,
    metadata TEXT, line INTEGER, col INTEGER, provenance TEXT DEFAULT NULL);
CREATE TABLE files (path TEXT PRIMARY KEY, content_hash TEXT NOT NULL, language TEXT NOT NULL, size INTEGER NOT NULL,
    modified_at INTEGER NOT NULL, indexed_at INTEGER NOT NULL, node_count INTEGER DEFAULT 0, errors TEXT,
    generated INTEGER NOT NULL DEFAULT 0);
CREATE TABLE unresolved_refs (id INTEGER PRIMARY KEY AUTOINCREMENT, from_node_id TEXT NOT NULL, reference_name TEXT NOT NULL,
    reference_kind TEXT NOT NULL, line INTEGER NOT NULL, col INTEGER NOT NULL, candidates TEXT,
    file_path TEXT NOT NULL DEFAULT '', language TEXT NOT NULL DEFAULT 'unknown', status TEXT NOT NULL DEFAULT 'pending',
    name_tail TEXT NOT NULL DEFAULT '');
CREATE TABLE project_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at INTEGER NOT NULL);
"""

# table -> (columns kept in the text, the order rows are written in), and what a build records of itself
# (kept; the commit it saw is written by ``load`` instead): the module that reads an index holds both.
TABLES, METADATA = codegraph_tool.DUMP_TABLES, codegraph_tool.DUMP_METADATA
STAMPS = {"nodes": {"updated_at": 0}, "files": {"modified_at": 0, "indexed_at": 0}, "project_metadata": {"updated_at": 0}}
# The index of codegraph 1.6.4 whose definition calls JSON functions, word for word as the bundle's schema has
# it (lib/dist/db/schema.sql): the one a build drops before it stores the database (codegraph_tool.JSON_CALL).
SYNTHESIS_SITE = (
    "CREATE INDEX IF NOT EXISTS idx_edges_synthesis_site ON edges(CASE WHEN json_valid(metadata) THEN "
    "json_extract(metadata, '$.registeredAt') END)\n"
    "    WHERE CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.synthesizedBy') END IS NOT NULL;")


def dump(database):
    """The rows of an index as the lines of the fixture, read without changing the file."""
    return codegraph_tool.dump_index(database)


def load(target, source=INDEX, commit=""):
    """Write the fixture's rows into a new SQLite file at ``target`` and return its path. ``commit`` is
    recorded as the commit the index was built at, with no uncommitted path."""
    target = Path(target)
    connection = sqlite3.connect(target)
    try:
        connection.executescript(SCHEMA)
        for line in Path(source).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            table = record.pop("table")
            record.update(STAMPS.get(table, {}))
            connection.execute("INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(record), ", ".join("?" * len(record))),
                               list(record.values()))
        for key, value in (("indexed_at_commit", commit),
                           ("indexed_dirty_paths", json.dumps({"commit": commit, "paths": []}, separators=(",", ":")))):
            connection.execute("INSERT INTO project_metadata (key, value, updated_at) VALUES (?, ?, 0)", (key, value))
        connection.commit()
    finally:
        connection.close()
    return target


@contextlib.contextmanager
def unsafe_functions(*functions):
    """While this holds, whoever opens an index (codegraph_tool.open_index) gets a connection on which
    each of ``functions`` ((name, number of arguments), -1 for any number) is a function of the
    application. SQLite never counts such a function as harmless, so a reader that does not trust
    the file's schema is refused a file whose schema calls one: what a release of SQLite that does
    not flag a function of its own as harmless does to that reader, shown on whatever SQLite the
    tests run on (from 3.31, which brought the setting)."""
    real = codegraph_tool.open_index

    def opened(path):
        connection = real(path)
        for name, arguments in functions:
            connection.create_function(name, arguments, lambda *values: None, deterministic=True)
        return connection

    with patch.object(codegraph_tool, "open_index", opened):
        yield


def json_unsafe():
    """unsafe_functions for the two JSON functions the pinned tool's schema calls (SYNTHESIS_SITE)."""
    return unsafe_functions(("json_valid", 1), ("json_extract", -1))


def stored(state_root, root, index=None, name=None):
    """Build the structure index of the checkout ``root`` into the store of ``state_root`` and return
    the stored database's path. This is how a test gets an index into a store: the entry is made by
    the build itself (codegraph_tool.build_code_index), so it is what a run leaves there and stays
    so when the build changes: the database as one file, its receipt, the tool's status and the log
    in ``<state_root>/code-index/<tree id>/``, and the build's lock beside the entry.

    Two things of the build are replaced, the ones a test must not do: nothing is installed, and the
    tool is not started. Where the build starts it for the index, the rows of ``index`` (an index
    file of a test's own; by default the recorded index of the sample project) are written to the
    place the tool writes its database, with the commit of the copy recorded as the tool records
    it; where it asks the tool for its status, it gets one of the real tool's shape. The checkout
    must be one the build accepts (its files that are no tests are the commit's), and the state
    directory must lie outside it.

    ``name`` moves the entry to that name in the store: a test's way to hold several entries of one
    tree apart. An entry of this tree that is already in the store is a mistake of the test where
    it names an index or a name of its own: the build would return that entry and store nothing."""
    from nanolize import check_sandbox

    key = codegraph_tool.platform_key() or sorted(codegraph_tool.PACKAGES)[0]

    def prepare(allow_execution=False, timeout=600, archive=None):
        return {"status": "ready", "installed_now": False, "platform": key, "directory": str(Path(local) / "no-bundle"),
                "integrity": codegraph_tool.PACKAGES[key]["integrity"]}

    def run(bundle, command, target, scratch, copy, head, seconds):
        database = Path(target) / ".codegraph" / codegraph_tool.DATABASE
        if command == "init":
            database.parent.mkdir()
            if index is None:
                load(database, commit=head)
            else:
                shutil.copyfile(index, database)
                connection = sqlite3.connect(database)
                try:
                    for row in (("indexed_at_commit", head),
                                ("indexed_dirty_paths", json.dumps({"commit": head, "paths": []}, separators=(",", ":")))):
                        connection.execute("INSERT OR REPLACE INTO project_metadata (key, value, updated_at) "
                                           "VALUES (?, ?, 0)", row)
                    connection.commit()
                finally:
                    connection.close()
            return {"status": "passed", "exit_code": 0, "stdout": "Indexed the copy (a test's stand-in for the tool)\n",
                    "stderr": ""}
        return {"status": "passed", "exit_code": 0, "stdout": json.dumps(status(database)) + "\n", "stderr": ""}

    with tempfile.TemporaryDirectory(prefix="nanolize-index-fixture-") as local, \
            patch.object(codegraph_tool, "prepare_codegraph", prepare), patch.object(codegraph_tool, "_run", run), \
            patch.object(codegraph_tool, "_base_candidates", lambda: [local]), \
            patch.dict(os.environ, {check_sandbox.SWITCH: "none"}):
        answer = codegraph_tool.build_code_index(str(root), str(state_root), allow_execution=True)
    if answer["status"] != "ready":
        raise AssertionError("The build of the fixture's index answered %r" % (answer,))
    entry = Path(answer["db_path"]).parent
    if answer["reused"] and (index is not None or name is not None):
        raise AssertionError("The store holds an index of this tree already: " + str(entry))
    if name is not None:
        entry = entry.rename(entry.with_name(name))
    return entry / codegraph_tool.DATABASE


def status(database):
    """What the tool answers when it is asked for the status of the index at ``database``, in the
    shape of the real tool's answer (the stand-in bundle of tests/test_codegraph_tool.py answers
    with the same fields, and a test there holds the two together)."""
    connection = sqlite3.connect(database)
    try:
        files, nodes, edges = (connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                               for table in ("files", "nodes", "edges"))
    finally:
        connection.close()
    project = str(Path(database).parent.parent)
    extraction = int(codegraph_tool.EXTRACTION_VERSION)
    return {"initialized": True, "version": codegraph_tool.VERSION, "projectPath": project,
            "indexPath": project + "/.codegraph", "fileCount": files, "nodeCount": nodes, "edgeCount": edges,
            "journalMode": "wal", "unparsedLanguages": [], "rebuildInProgress": False,
            "pendingChanges": {"added": 0, "modified": 0, "removed": 0},
            "index": {"builtWithVersion": codegraph_tool.VERSION, "builtWithExtractionVersion": extraction,
                      "currentExtractionVersion": extraction, "state": "complete", "pendingRefs": 0,
                      "filesNeedingReindex": 0, "filesWithParseErrors": 0}}


def project(target):
    """Copy the sample project to ``target`` and make it a Git repository with one commit. Returns the
    commit."""
    target = Path(target)
    shutil.copytree(PROJECT, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    def git(*arguments):
        return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                               "-c", "commit.gpgsign=false", *arguments], cwd=target, check=True, capture_output=True,
                              text=True).stdout.strip()

    git("init", "--quiet", "--initial-branch=main")
    git("add", "--all")
    git("commit", "--quiet", "--message", "The sample project")
    return git("rev-parse", "HEAD")
