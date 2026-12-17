# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sample project of the structure-index examples, its recorded index and a reviewed manifest.

``project/`` is a small package written to show what nanolize reads from a structure index, and
``index.jsonl`` holds the index the pinned tool builds for it, one JSON object for each row. The
offline demos use both without starting the tool: ``repository`` makes a Git repository of the
project, ``load_index`` writes the recorded rows into a database file as a build leaves one, and
``manifest`` is a capability manifest of the project as a host agent would have reviewed it, with
the checks of ``delivery/`` (which ``repository`` copies in as ``tests/delivery``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "project"
INDEX = ROOT / "index.jsonl"
MANIFEST = ROOT / "capabilities.json"
DELIVERY = ROOT / "delivery"

# The tables of an index, with the columns the tool writes. What a build stamps (times, the commit it
# saw) is not in the recorded rows: the times are zero here, and ``load_index`` records the commit.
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
STAMPS = {"nodes": {"updated_at": 0}, "files": {"modified_at": 0, "indexed_at": 0}, "project_metadata": {"updated_at": 0}}


def load_index(target, commit=""):
    """Write the recorded rows into a new database file at ``target`` and return its path. ``commit``
    is recorded as the commit the index was built at, with no uncommitted path."""
    target = Path(target)
    connection = sqlite3.connect(target)
    try:
        connection.executescript(SCHEMA)
        for line in INDEX.read_text(encoding="utf-8").splitlines():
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


def git(root, *arguments):
    """Run Git in ``root`` as the demos' own author, with no hook of the account."""
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=nanolize demo", "-c",
                           "user.email=demo@example.invalid", "-c", "commit.gpgsign=false", "-c",
                           "core.hooksPath=" + os.devnull, *arguments],
                          check=True, capture_output=True, text=True, timeout=30).stdout.strip()


def repository(target):
    """Copy the sample project to the new directory ``target``, add the demos' check scripts as
    ``tests/delivery`` and commit both. The project's own files keep the bytes the index was built
    from. Returns the commit."""
    target = Path(target)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(PROJECT, target, ignore=ignore)
    shutil.copytree(DELIVERY, target / "tests" / "delivery", ignore=ignore)
    for path in target.rglob("*"):  # an installed copy of the examples may be read-only; a demo edits its copy
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    git(target, "init", "--quiet")
    git(target, "symbolic-ref", "HEAD", "refs/heads/main")  # whatever this Git calls a new repository's branch
    (target / ".git" / "info").mkdir(exist_ok=True)
    (target / ".git" / "info" / "exclude").write_text(".nanolize/\n__pycache__/\n", encoding="utf-8")
    git(target, "add", "--all")
    git(target, "commit", "--quiet", "--message", "The sample project and its delivery checks")
    return git(target, "rev-parse", "HEAD")


def manifest(python):
    """The reviewed manifest, with ``python`` as the interpreter of every check."""
    reviewed = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for check in reviewed["checks"]:
        check["argv"][0] = str(python)
    return reviewed
