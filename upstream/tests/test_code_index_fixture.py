# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The stored index a test gets from the fixture is the entry a build leaves.

Every test that needs an index in a store takes it from ``code_index_fixture.stored``, which runs
the build with the installation and the tool's two starts replaced. Here that entry is held to the
one the build leaves when it installs and starts the stand-in bundle of test_codegraph_tool, through
the process runner: a test that passes on the fixture's entry then passes on a run's.
"""

from __future__ import annotations

import json
from pathlib import Path

import code_index_fixture
import test_codegraph_tool as tool_tests
import understanding_fixture as shapes
from nanolize import codegraph_tool, understanding
from nanolize.repository import collect_snapshot

ENTRY = ["codegraph.db", "codegraph.log", "receipt.json", "status.json"]
# What two builds of one checkout differ in: the time, the scratch directory's place, and the bytes of a
# database whose rows are the same.
DIFFER = ("seconds", "created_at", "base_directory", "db_sha256")


def names(directory):
    return sorted(path.name for path in Path(directory).iterdir())


def record(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class StoredTests(tool_tests.BuildCase):
    def test_the_fixtures_entry_is_the_entry_the_build_leaves(self):
        built = self.build()
        self.assertEqual((built["status"], built["reused"]), ("ready", False), built)
        ours = Path(built["db_path"]).parent
        other = self.base / "fixture-state"
        stored = code_index_fixture.stored(other, self.repository)
        theirs = stored.parent
        # The same place in the store (the tree), the same files in the entry, the build's lock beside it.
        self.assertEqual((theirs.parent, theirs.name), (other / codegraph_tool.STORE, ours.name))
        self.assertEqual((names(ours), names(theirs)), (ENTRY, ENTRY))
        self.assertEqual(names(theirs.parent), names(ours.parent))
        self.assertEqual(names(theirs.parent), [".build-%s.lock" % ours.name, ours.name])
        # The same receipt, field for field.
        receipt, expected = record(theirs / "receipt.json"), record(ours / "receipt.json")
        self.assertEqual(sorted(receipt), sorted(expected))
        self.assertEqual({key: value for key, value in receipt.items() if key not in DIFFER},
                         {key: value for key, value in expected.items() if key not in DIFFER})
        self.assertEqual(receipt["db_sha256"], codegraph_tool._sha256(stored))
        # The same rows, the same status of the tool but for the copy's place, the same two starts in the log.
        self.assertEqual(code_index_fixture.dump(stored), code_index_fixture.dump(built["db_path"]))
        places = ("projectPath", "indexPath")
        status, expected = record(theirs / "status.json"), record(ours / "status.json")
        self.assertEqual(sorted(status), sorted(expected))
        self.assertEqual({key: value for key, value in status.items() if key not in places},
                         {key: value for key, value in expected.items() if key not in places})
        started = [[line for line in (entry / "codegraph.log").read_text().splitlines() if line.startswith("$ ")]
                   for entry in (theirs, ours)]
        self.assertEqual(started[0], started[1])
        self.assertEqual(len(started[0]), 2)
        # The store's own lookup finds it, and a bind by the state directory binds to it.
        snapshot = collect_snapshot(self.repository)
        source = understanding._binding(snapshot, understanding._clean_source(self.repository, snapshot))
        self.assertEqual(codegraph_tool.stored_index(other, source)["db_path"], str(stored))
        bound = understanding.bind_understanding(self.repository, shapes.manifest(), state_root=other)
        self.assertEqual((bound["status"], bound["report"]["index_path"]), ("bound", str(stored)))
        # Nothing was installed and the tool was not started for it: the stand-in bundle saw one build.
        self.assertEqual(len(self.calls()), 2)

    def test_an_index_and_a_name_of_the_tests_own_and_what_the_build_refuses(self):
        state = self.base / "fixture-state"
        # An index of the test's own is stored with the commit the build ran at, as the tool records it.
        changed = code_index_fixture.load(self.base / "changed.db", commit="0" * 40)
        shapes.change(changed, "UPDATE files SET content_hash = 'x' WHERE path = 'shapes/base.py'")
        stored = code_index_fixture.stored(state, self.repository, changed, name="changed")
        self.assertEqual((stored.parent.name, names(stored.parent)), ("changed", ENTRY))
        self.assertEqual(shapes.rows(stored, "files", "path = 'shapes/base.py'")[0][1], "x")
        self.assertEqual(shapes.rows(stored, "project_metadata", "key = 'indexed_at_commit'")[0][1], self.head)
        self.assertEqual(record(stored.with_name("receipt.json"))["source"]["git_head"], self.head)
        # A second entry of the tree beside it, and the first found again by a call that names nothing.
        plain = code_index_fixture.stored(state, self.repository)
        self.assertEqual(plain.parent.name, self.git("rev-parse", "HEAD^{tree}"))
        self.assertEqual(code_index_fixture.stored(state, self.repository), plain)
        # A call that names an index or a name where the tree's entry is there already would store nothing.
        for more in ({"index": changed}, {"name": "again"}):
            with self.assertRaisesRegex(AssertionError, "already"):
                code_index_fixture.stored(state, self.repository, **more)
        # The receipt a test changes for an entry no build leaves is the build's, of the file it is given.
        receipt = shapes.built_receipt(self.repository, changed, version="1.5.0")
        self.assertEqual(sorted(receipt), sorted(record(plain.with_name("receipt.json"))))
        self.assertEqual((receipt["version"], receipt["db_sha256"]), ("1.5.0", codegraph_tool._sha256(changed)))
        # What the build refuses the fixture does not store: a checkout that is not its commit.
        (self.repository / "shapes" / "base.py").write_text("changed and not committed\n")
        with self.assertRaisesRegex(AssertionError, "source_not_clean"):
            code_index_fixture.stored(self.base / "another-state", self.repository)
        self.assertEqual(self.calls(), [])
