# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A manifest for the sample project of the structure-index fixture, and that project bound to it.

``code_index_fixture`` gives the project (a repository with one commit) and its recorded index.
The manifest here splits the project so that each thing a bind has to tell apart is there once:
a package ``__init__`` that re-exports names of other capabilities and imports one of them
whole (core -> plugins), a module-level registration (plugins -> core), an import written in a
function that the index shows only by its call (render -> draw, with no declared dependency), a
pair that only a hint edge names (tools -> base, a method call on a value of unknown type), a
declared dependency that no reference supports (draw -> base) and a file the index does not
read (scripts/build.sh, owned by tools).
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import code_index_fixture as fixture

MANIFEST = {
    "schema_version": 1, "name": "shapes", "goal": "Compute, register and render simple shapes.",
    "capabilities": [
        {"id": "base", "label": "Shape base class", "required": True, "paths": ["shapes/base.py"]},
        {"id": "core", "label": "Package and registry", "required": True, "depends_on": ["base"],
         "paths": ["shapes/__init__.py", "shapes/registry.py", "shapes/units.py"]},
        {"id": "circle", "label": "Circles", "paths": ["shapes/circle.py"], "depends_on": ["base"]},
        {"id": "square", "label": "Squares", "paths": ["shapes/square.py", "shapes/native"], "depends_on": ["base", "core"]},
        {"id": "plugins", "label": "Built-in registrations", "paths": ["shapes/plugins"],
         "depends_on": ["circle", "square", "core"]},
        {"id": "render", "label": "Rendering", "paths": ["shapes/render.py"], "depends_on": ["base"]},
        {"id": "draw", "label": "Text drawing", "paths": ["shapes/draw.py"], "depends_on": ["base"]},
        {"id": "tools", "label": "Report command", "paths": ["tools", "scripts"], "depends_on": ["render", "circle", "core"]},
    ],
    "checks": [{"name": "package-imports", "argv": [sys.executable, "-B", "-c", "import shapes"], "capabilities": ["core"]}],
}

# Every relation of the block, as (source, target): (counts, from_init, modules).
RELATIONS = {
    ("circle", "base"): ({"imports": 2, "extends": 1}, 0, 0),
    ("core", "base"): ({"imports": 2}, 2, 0),
    ("core", "circle"): ({"imports": 2}, 2, 0),
    ("core", "plugins"): ({"imports": 1}, 1, 1),
    ("core", "square"): ({"imports": 2}, 2, 0),
    ("plugins", "circle"): ({"imports": 2, "references": 1}, 0, 0),
    ("plugins", "core"): ({"imports": 2, "calls": 2}, 0, 0),
    ("plugins", "square"): ({"imports": 2, "references": 1}, 0, 0),
    ("render", "base"): ({"imports": 2}, 0, 0),
    ("render", "draw"): ({"calls": 1}, 0, 0),
    ("square", "base"): ({"imports": 2, "extends": 1}, 0, 0),
    ("square", "core"): ({"imports": 2, "calls": 1}, 0, 0),
    ("tools", "circle"): ({"imports": 1, "instantiates": 1}, 0, 0),
    ("tools", "core"): ({"imports": 2, "calls": 1}, 0, 0),
    ("tools", "render"): ({"imports": 2, "calls": 1}, 0, 0),
}


def manifest():
    return copy.deepcopy(MANIFEST)


def checkout(directory):
    """The sample project as a repository under ``directory`` with its index beside it:
    (root, index file, commit)."""
    directory = Path(directory)
    root = directory / "project"
    commit = fixture.project(root)
    return root, fixture.load(directory / "index.db", commit=commit), commit


def store(state_root, index, name="tree", root=None, receipt=None):
    """``index`` in the store of ``state_root`` under ``name``; returns the stored database's path.

    With ``root`` (the checkout the index is of) the entry is the one a build leaves, made by the
    build itself (code_index_fixture.stored): the only way a test gets an index that the store's
    lookup finds for that checkout (codegraph_tool.stored_index). Without ``root`` the entry is
    put together here, for a test of what the store's readers make of an entry that is not whole
    or not this checkout's: the database alone, or with ``receipt`` beside it (a build's receipt
    in which the test changed something, built_receipt)."""
    import json
    import shutil
    if root is not None:
        return fixture.stored(state_root, root, index, name)
    place = Path(state_root) / "code-index" / name
    place.mkdir(parents=True)
    shutil.copyfile(index, place / "codegraph.db")
    if receipt is not None:
        (place / "receipt.json").write_text(json.dumps(receipt))
    return place / "codegraph.db"


def built_receipt(root, database, tree=None, **changes):
    """The receipt a build writes for ``database`` as the index of the checkout ``root`` (the
    build's own, read from an entry made in a state directory of this call's, which is removed),
    naming the file ``database`` itself as its database, with ``changes``: for an entry in which a
    test changes what its receipt says."""
    import json
    import tempfile
    from nanolize import codegraph_tool
    with tempfile.TemporaryDirectory(prefix="nanolize-receipt-") as state:
        receipt = json.loads(fixture.stored(state, root, database).with_name("receipt.json").read_text())
    if tree is not None:
        receipt["source"]["tree"] = tree
    return {**receipt, "db_sha256": codegraph_tool._sha256(database), **changes}


def rows(index, table, where="1", *parameters):
    """Rows of an index file, for a test that changes one."""
    import sqlite3
    connection = sqlite3.connect(index)
    try:
        return connection.execute("SELECT * FROM %s WHERE %s" % (table, where), parameters).fetchall()
    finally:
        connection.close()


def change(index, statement, *parameters):
    """Run one statement on an index file (a test's way to make a stale or foreign index)."""
    import sqlite3
    connection = sqlite3.connect(index)
    try:
        connection.execute(statement, parameters)
        connection.commit()
    finally:
        connection.close()


def written_index(target, root, commit, functions, edges):
    """An index file at ``target`` for a small project that a test wrote itself: every tracked
    Python file of ``root`` with its content and its file node, ``functions`` (name: (path, line))
    and ``edges`` ((source, target, kind, how the index resolved it, line); an end is a function's
    name or a file's path). The rows go through the fixture's loader, as the recorded index does."""
    import hashlib
    import json
    import subprocess
    root = Path(root)
    rows = []
    for name in subprocess.run(["git", "ls-files", "*.py"], cwd=root, check=True, capture_output=True,
                               text=True).stdout.split():
        data = (root / name).read_bytes()
        rows.append({"table": "files", "path": name, "content_hash": hashlib.sha256(data).hexdigest(),
                     "language": "python", "size": len(data), "node_count": 1})
        rows.append({"table": "nodes", "id": "file:" + name, "kind": "file", "name": Path(name).name,
                     "qualified_name": name, "file_path": name, "language": "python", "start_line": 1,
                     "end_line": len(data.splitlines()) + 1, "start_column": 0, "end_column": 0})
    for name, (path, line) in functions.items():
        rows.append({"table": "nodes", "id": "function:" + name, "kind": "function", "name": name,
                     "qualified_name": name, "file_path": path, "language": "python", "start_line": line,
                     "end_line": line + 1, "start_column": 0, "end_column": 0})

    def node(end):
        return ("function:" if end in functions else "file:") + end

    for source, goal, kind, resolved, line in edges:
        rows.append({"table": "edges", "source": node(source), "target": node(goal), "kind": kind, "line": line,
                     "col": 4, "metadata": json.dumps({"confidence": 0.9, "resolvedBy": resolved})})
    rows.extend({"table": "project_metadata", "key": key, "value": value} for key, value in (
        ("index_state", "complete"), ("indexed_with_version", "1.6.4"), ("indexed_with_extraction_version", "29")))
    target = Path(target)
    lines = target.with_name(target.name + ".jsonl")
    lines.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return fixture.load(target, source=lines, commit=commit)
