# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline's tree holds the original files a candidate will hold, class by class.

A job learns from that tree (and a host from a trial's reduced tree, which is made the same way) which kept
checks fail because of what the selection keeps. That is only true while the tree holds what a candidate
holds: a file the tree has and no candidate gets lets a check pass there that fails on every candidate.

Here one small repository holds a file of every class. Its tree is built as a job builds it, a candidate is
integrated as a job integrates one (with a single draft that is no file of the original, so that what is
left of the original is what the verifier keeps), and every tracked file of the original is held against a
table that says what it is and where it must be. A file of a class this table does not know fails the test.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_scope_baseline as fixture
from nanolize import capabilities, capability_verification, execution_readiness, rewrite, scope_baseline
from nanolize.source_reference import beside

VERIFIER, AUTHOR, NOBODY = "the verifier keeps it", "an author writes it", "nobody brings it"
# path: (its text, what it is, who brings it into a candidate, whether the tree holds it)
FILES = {
    "tests/test_core.py": ("from pkg.core import value\nassert value() == 1\n", "a test", VERIFIER, True),
    "pkg/core.py": ("def value():\n    return 1\n", "source of a capability an author writes", AUTHOR, True),
    "pkg/core.json": ("{}\n", "a resource beside source an author writes", AUTHOR, True),
    "lib/a.py": ("A = 1\n", "carried source of a capability kept whole", VERIFIER, True),
    "lib/kept.json": ("{}\n", "a carried resource", VERIFIER, True),
    "lib/__init__.py": ("", "source of a capability kept whole that is not carried", NOBODY, False),
    "lib/table.json": ("{}\n", "a resource beside a capability kept whole alone", NOBODY, False),
    # Under the kept capability's own paths, of kinds the lending rule never hands out or the size never counts.
    "lib/.cache/codes.json": ("{}\n", "a file under a kept capability's paths that nobody brings", NOBODY, False),
    "lib/schema.md": ("# Schema\n", "a file under a kept capability's paths that nobody brings", NOBODY, False),
    "lib/Makefile": ("all:\n\ttrue\n", "a file under a kept capability's paths that nobody brings", NOBODY, False),
    "lib/pytest.ini": ("[pytest]\n", "the verifier's by its own name", VERIFIER, True),
    # A shared runner file with a test runner's section: integration puts the section back into every candidate,
    # so the file is there whoever its directory belongs to. (Left out of the tree, a check that needs its
    # settings failed there alone, and the scope check said that every candidate lacks the file.)
    "lib/tox.ini": ("[pytest]\naddopts = -q\n", "a runner file whose section integration puts back", VERIFIER, True),
    "lib/setup.cfg": ("[tool:pytest]\naddopts = -q\n", "a runner file whose section integration puts back", VERIFIER, True),
    "gone/tox.ini": ("[pytest]\naddopts = -q\n", "a runner file whose section integration puts back", VERIFIER, True),
    # One that holds other settings beside the section: integration puts the section back and nothing else of
    # it, and no author writes the rest for a capability that has none. The file is in both, and both hold the
    # section alone (held below). (The tree kept the whole file: a check that reads the other settings passed
    # there and failed on every candidate, and nothing named the file.)
    "lib/sub/setup.cfg": ("[metadata]\nname = sub\n\n[tool:pytest]\naddopts = -q\n",
                          "a runner file with other settings, of which the section stays", VERIFIER, True),
    "gone/sub/pyproject.toml": ('[project]\nname = "sub"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n',
                                "a runner file with other settings, of which the section stays", VERIFIER, True),
    # The same names without such a section are files like any other under those paths.
    "lib/plain/tox.ini": ("[tox]\nenvlist = py\n", "a file under a kept capability's paths that nobody brings", NOBODY, False),
    "gone/mod.py": ("G = 1\n", "source of a removed capability", NOBODY, False),
    "gone/data.yaml": ("g: 1\n", "a resource beside a removed capability alone", NOBODY, False),
    "gone/codes.json": ("{}\n", "a carried file that left with its capability", NOBODY, False),
    # Under the removed capability's own paths, of kinds neither ownership nor place decides.
    "gone/.cache/codes.json": ("{}\n", "a file under a removed capability's paths that nobody brings", NOBODY, False),
    "gone/schema.md": ("# Schema\n", "a file under a removed capability's paths that nobody brings", NOBODY, False),
    "gone/Makefile": ("all:\n\ttrue\n", "a file under a removed capability's paths that nobody brings", NOBODY, False),
    # The classes in which the tree still holds more than a candidate: files that lie where an author writes
    # (under the paths of a capability that has one) or under no capability's paths, and that no rule lends.
    # Nothing keeps an author from writing such a file, so the tree does not say that no candidate can have it;
    # the scope check lists the counted ones (unreachable_resources).
    "misc/notes.yaml": ("n: 1\n", "a counted file no rule hands out, under no capability", NOBODY, True),
    "top.cfg": ("[top]\n", "a counted file no rule hands out, under no capability", NOBODY, True),
    "README.md": ("# Fixture\n", "a file the measurement does not count, under no capability", NOBODY, True),
    "pkg/notes.md": ("# Notes\n", "a file the measurement does not count, where an author writes", NOBODY, True),
    "pkg/.cache/core.json": ("{}\n", "a counted file no rule hands out, where an author writes", NOBODY, True),
}
PROBE = "probe_only.py"


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True).stdout


class TreeAndCandidateTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-tree-candidate-")))
        self.root = self.base / "original"
        self.commit = fixture.repository(self.root, {name: entry[0] for name, entry in FILES.items()})

    def plan(self, carry=(), depends=()):
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Keep the value",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["pkg"],
                              "depends_on": list(depends)},
                             {"id": "whole", "label": "Library", "parent": "app", "paths": ["lib"]},
                             {"id": "gone", "label": "Extras", "parent": "app", "paths": ["gone"]}],
            "checks": [{"name": "core", "argv": [sys.executable, "-B", "tests/test_core.py"], "inputs": ["tests/test_core.py"],
                        "capabilities": ["core"], "compare": "exit"}],
            "carry": sorted({"lib/a.py", "lib/kept.json", "gone/codes.json", *carry}),
            "carried_capabilities": [{"capability": "whole", "reason": "needed_by_scope"}]}
        return capabilities.plan_capabilities(self.root, manifest, locked=["whole"], excluded=["gone"])

    def both(self, plan, name):
        """(the files of the scope baseline's tree, the files of a candidate no author added to), made as a job
        makes them: the tree by scope_baseline.build, the candidate by rewrite.integrate, both with the files the
        seal protects for the plan's checks."""
        checks = capability_verification._all_checks(plan)
        held = execution_readiness._held(self.root, plan, checks, execution_readiness._input_names(self.root, checks))
        self.assertIsNotNone(held)
        self.assertTrue(scope_baseline.applies(plan))
        tree, candidate, authoring = (self.base / (name + part) for part in ("-tree", "-candidate", "-authoring"))
        scope_baseline.build(self.root, self.commit, tree, plan, held)
        git(self.root, "worktree", "add", "--quiet", "--detach", str(candidate), self.commit)
        authoring.mkdir()
        (authoring / PROBE).write_text("PROBE = 1\n")
        rewrite.integrate(authoring, candidate, sorted(held), carried=capabilities.carried_paths(plan))
        return ({name for name in git(tree, "ls-files", "-z").split("\0") if name},
                set(rewrite._tree_files(candidate)) - {PROBE, ".git"})  # a worktree's .git is a file

    def test_every_class_of_original_file_is_where_the_table_says_in_the_tree_and_in_a_candidate(self):
        plan = self.plan()
        self.assertEqual((plan["selection"]["kept"], plan["selection"]["removed"], capabilities.wholly_carried(plan)),
                         (["app", "core", "whole"], ["gone"], {"whole"}))
        tree, candidate = self.both(plan, "first")
        # Who an author is: the kept capabilities that are not kept whole. What it writes: their source, and what
        # the lending rule puts beside it.
        authored = set(plan["selection"]["kept"]) - scope_baseline.kept_whole(plan)
        written = {name for node in plan["capabilities"] if node["id"] in authored for name in node["files"]}
        written |= {name for name, near in beside(plan).items() if near & authored}
        self.assertEqual(written, {name for name, entry in FILES.items() if entry[2] == AUTHOR})
        # Every tracked file of the original, by the table: nothing the table does not know.
        tracked = {name for name in git(self.root, "ls-files", "-z").split("\0") if name}
        self.assertEqual(tracked, set(FILES))
        self.assertEqual({name: (name in tree, name in candidate) for name in sorted(tracked)},
                         {name: (entry[3], entry[2] == VERIFIER) for name, entry in sorted(FILES.items())})
        # So a candidate whose authors wrote what is theirs holds what the tree holds, but for the files no rule
        # hands out, and never anything the tree lacks.
        self.assertEqual(candidate - tree, set())
        self.assertEqual(tree - candidate - written, {"misc/notes.yaml", "top.cfg", "README.md", "pkg/notes.md", "pkg/.cache/core.json"})
        self.assertEqual({FILES[name][1] for name in tree - candidate - written}, {
            "a counted file no rule hands out, under no capability", "a file the measurement does not count, under no capability",
            "a file the measurement does not count, where an author writes", "a counted file no rule hands out, where an author writes"})
        # So of the files that belong to capabilities without an author, removed or kept whole, the tree holds
        # exactly what a candidate holds: each is in both or in neither.
        for name, entry in FILES.items():
            if name.startswith(("gone/", "lib/")):
                self.assertEqual(name in tree, name in candidate, name)
        # The counted ones are what the scope check lists, with the file beside the kept capability, which it says
        # of: put under carry and both sides hold it.
        counted = plan["size_measurement"]["inventory"]
        self.assertEqual({name for name in tree - candidate - written if name in counted},
                         {"misc/notes.yaml", "top.cfg", "pkg/.cache/core.json"})
        found = scope_baseline.lists(plan)
        self.assertEqual(found["kept"], {name: ["whole"] for name in (
            "lib/.cache/codes.json", "lib/Makefile", "lib/__init__.py", "lib/plain/tox.ini", "lib/schema.md",
            "lib/sub/setup.cfg", "lib/table.json")})
        # Of a runner file that holds other settings both hold the section alone, written as integration writes
        # it; one whose section is all it holds is the original's in both.
        parts = {"lib/sub/setup.cfg": "[tool:pytest]\naddopts = -q\n",
                 "gone/sub/pyproject.toml": '[tool.pytest.ini_options]\naddopts = "-q"\n'}
        self.assertEqual(found["sections"], parts)
        for name, text in parts.items():
            self.assertEqual(((self.base / "first-tree" / name).read_text(), (self.base / "first-candidate" / name).read_text()),
                             (text, text), name)
        for name in ("lib/setup.cfg", "lib/tox.ini", "gone/tox.ini"):
            self.assertEqual(((self.base / "first-tree" / name).read_text(), (self.base / "first-candidate" / name).read_text()),
                             (FILES[name][0], FILES[name][0]), name)
        # Carried, the whole file is in both: nothing of it is left out, and no section is written in its place.
        carried = self.plan(carry=["lib/sub/setup.cfg"])
        self.assertEqual((scope_baseline.lists(carried)["sections"], "lib/sub/setup.cfg" in scope_baseline.lists(carried)["remove"]),
                         ({"gone/sub/pyproject.toml": parts["gone/sub/pyproject.toml"]}, False))

    def test_no_call_of_any_kind_is_lent_a_table_beside_code_kept_whole_and_the_tree_leaves_it_out(self):
        # A resource file is lent where it lies beside source an author writes. The core depends on the library
        # here, which is kept whole: its table is the original's as its code is, carried or in no candidate. (A
        # call was lent the tables beside a kept-whole capability its own depend on, and the tree, to hold what
        # a candidate holds, kept what the first implementation's calls are lent. A repair is lent other files.)
        from nanolize.source_reference import describe, lent
        for depends in ([], ["whole"]):
            plan = self.plan(depends=depends)
            checks = capability_verification._all_checks(plan)
            held = execution_readiness._held(self.root, plan, checks, execution_readiness._input_names(self.root, checks))
            seal = {"protected_files": sorted(held), "frozen_test_modules": []}
            self.assertEqual(lent(plan), {"pkg/core.json"})
            self.assertIn("lib/table.json", scope_baseline.lists(plan, held)["kept"])
            for names in (["core"], ["whole"], ["core", "whole"], None):
                index = describe(plan, names, sealed=seal, first=["whole"]) or {}
                self.assertNotIn("lib/table.json", index.get("files") or (), (depends, names))
            self.assertEqual(describe(plan, ["core"], sealed=seal)["resources"], ["pkg/core.json"])  # beside its own source
        tree, candidate = self.both(self.plan(depends=["whole"]), "lent")
        self.assertEqual(("lib/table.json" in tree, "lib/table.json" in candidate), (False, False))

    def test_a_repair_is_lent_no_file_the_tree_left_out(self):
        # The case of a review. Two capabilities an author writes are one scope: ``a`` with a hundred tables beside
        # it, and ``b``, whose code reads a table of ``w``, which is kept whole and which ``b`` depends on. The
        # scope's call names a hundred resource files, all of them a's, so the tree, which asked the first
        # implementation's calls, left w's tables out. A repair that named ``b`` alone was lent all ten of them,
        # and with the table its author then wrote the check passed on the original and on the candidate and
        # failed in the tree alone, where it read as the selection's failure. Now no call of any kind is lent a
        # table beside w, so the tree and a candidate hold the same of them: none, until the manifest carries them.
        from nanolize import scopes
        from nanolize.source_reference import describe
        read = ("import json, os\ndef value():\n    return json.load(open(os.path.join(os.path.dirname(__file__), "
                "'..', 'w', 't000.json')))['v']\n")
        for case, tables, depends in (("dependency", 100, ["w"]), ("none", 50, [])):
            files = {"tests/test_a.py": "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom a.core import value\nassert value() == 1\n",
                     "tests/test_b.py": "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom b.mod import value\nassert value() == 2\n",
                     "a/core.py": "def value():\n    return 1\n", "b/mod.py": read, "w/lib.py": "W = 1\n",
                     **{"a/t%03d.json" % number: "{}\n" for number in range(tables)},
                     **{"w/t%03d.json" % number: '{"v": 2}\n' for number in range(10)}}
            root = self.base / case
            commit = fixture.repository(root, files)
            manifest = {"schema_version": 1, "name": "Fx", "goal": "Keep both",
                        "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                         {"id": "a", "label": "A", "parent": "app", "required": True, "paths": ["a"]},
                                         {"id": "b", "label": "B", "parent": "app", "required": True, "paths": ["b"],
                                          "depends_on": depends},
                                         {"id": "w", "label": "W", "parent": "app", "paths": ["w"]}],
                        "checks": [{"name": name, "argv": [sys.executable, "-B", "tests/test_%s.py" % name],
                                    "inputs": ["tests/test_%s.py" % name], "capabilities": [name], "compare": "exit"} for name in "ab"],
                        "carry": ["w/lib.py"], "carried_capabilities": [{"capability": "w", "reason": "needed_by_scope"}]}
            plan = capabilities.plan_capabilities(root, manifest, locked=["w"])
            checks = capability_verification._all_checks(plan)
            held = execution_readiness._held(root, plan, checks, execution_readiness._input_names(root, checks))
            seal = {"protected_files": sorted(held), "frozen_test_modules": []}
            self.assertEqual((scope_baseline.kept_whole(plan), [scope["capabilities"] for scope in scopes.partition(plan)]),
                             ({"w"}, [["a", "b"]]))
            of_w = sorted(name for name in files if name.startswith("w/t"))
            self.assertEqual(sorted(scope_baseline.lists(plan, held)["kept"]), of_w)
            # Every kind of call: the scope's, a repair for each capability and each pair of them (with and without
            # failed checks of ``b`` first), and a call that names nothing, which is for the whole selection.
            for names in (["a", "b"], ["a"], ["b"], ["w"], ["b", "w"], ["a", "w"], None):
                for first in ((), ["b"]):
                    index = describe(plan, names, sealed=seal, first=first) or {}
                    self.assertFalse(set(index.get("files") or ()) & set(of_w), (case, names, first))
            # So an author that writes what it is lent brings no table of w, and the check that reads one fails in
            # the tree and on the candidate alike: the selection's, and said before a candidate is made.
            tree, candidate, authoring = (root.parent / (case + part) for part in ("-tree", "-candidate", "-authoring"))
            scope_baseline.build(root, commit, tree, plan, held)
            git(root, "worktree", "add", "--quiet", "--detach", str(candidate), commit)
            fixture.write(authoring, {"a/core.py": files["a/core.py"], "b/mod.py": read})
            rewrite.integrate(authoring, candidate, sorted(held), carried=capabilities.carried_paths(plan))
            codes = [subprocess.run([sys.executable, "-B", "tests/test_b.py"], cwd=where, capture_output=True).returncode
                     for where in (root, tree, candidate)]
            self.assertEqual((codes, (tree / "w/t000.json").exists(), (candidate / "w/t000.json").exists()),
                             ([0, 1, 1], False, False), case)

    def test_the_capabilities_of_one_call_share_its_bound_and_what_is_beyond_it_is_lent_to_nobody(self):
        # Two small capabilities are one scope, so one call: it names a hundred resource files for both together.
        # Counted for each capability by itself, sixty tables beside each were 120 lent files, twenty of which
        # no call is lent, no candidate holds, and nothing listed.
        from nanolize import scope_check, scopes
        from nanolize.source_reference import MAX_RESOURCES, lent
        files = {"tests/test_a.py": "from a.core import value\nassert value() == 1\n", "a/core.py": "def value():\n    return 1\n",
                 "b/more.py": "def other():\n    return 2\n",
                 **{"%s/t%03d.json" % (name, number): "{}\n" for name in "ab" for number in range(60)}}
        root = self.base / "two"
        fixture.repository(root, files)
        manifest = {"schema_version": 1, "name": "Two", "goal": "Keep both",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                     {"id": "a", "label": "A", "parent": "app", "required": True, "paths": ["a"]},
                                     {"id": "b", "label": "B", "parent": "app", "required": True, "paths": ["b"]}],
                    "checks": [{"name": "a", "argv": [sys.executable, "-B", "tests/test_a.py"], "inputs": ["tests/test_a.py"],
                                "capabilities": ["a"], "compare": "exit"}]}
        plan = capabilities.plan_capabilities(root, manifest)
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(plan)], [["a", "b"]])
        got = lent(plan)
        tables = sorted(name for name in files if name.endswith(".json"))
        self.assertEqual(sorted(got), tables[:MAX_RESOURCES])
        report = scope_check.check_scope(root, plan)
        self.assertEqual([(item["path"], item["beside"]) for item in report["unreachable_resources"]["files"]],
                         [(name, ["b"]) for name in tables[MAX_RESOURCES:]])

    def test_carried_with_their_capability_the_files_beside_it_are_in_the_tree_and_in_every_candidate(self):
        beside = ["lib/__init__.py", "lib/table.json", "lib/.cache/codes.json", "lib/schema.md", "lib/Makefile",
                  "lib/plain/tox.ini", "lib/sub/setup.cfg"]
        plan = self.plan(carry=beside)
        self.assertEqual(scope_baseline.lists(plan)["kept"], {})
        tree, candidate = self.both(plan, "second")
        for name in (*beside, "lib/a.py", "lib/kept.json"):
            self.assertEqual((name in tree, name in candidate), (True, True), name)
        self.assertEqual(candidate - tree, set())
        # The runner file with other settings is the original's whole in both, once it is carried.
        whole = FILES["lib/sub/setup.cfg"][0]
        self.assertEqual(((self.base / "second-tree/lib/sub/setup.cfg").read_text(),
                          (self.base / "second-candidate/lib/sub/setup.cfg").read_text()), (whole, whole))


if __name__ == "__main__":
    unittest.main()
