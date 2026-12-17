# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope check: what a selection's kept part still asks of what it leaves out, class by class.

Every case reads the sample project of the structure-index fixture (examples/structure_index) with
a hand-written manifest; the index is the fixture's recorded one, loaded into a SQLite file. No
case runs the real tool or needs the network.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import code_index_fixture as fixture
import understanding_fixture as shapes
from nanolize import capability_verification as scoped
from nanolize import scope_check
from nanolize.capabilities import plan_capabilities
from nanolize.understanding import bind_understanding, bindable

# The sample project as capabilities: every production file has an owner. "shapes" is the core.
CAPABILITIES = [
    {"id": "shapes", "label": "Shapes", "required": True,
     "paths": ["shapes/__init__.py", "shapes/base.py", "shapes/circle.py", "shapes/registry.py"]},
    {"id": "square", "label": "Squares", "parent": "shapes", "paths": ["shapes/square.py", "shapes/units.py"]},
    {"id": "plugins", "label": "Built-in registration", "parent": "shapes", "paths": ["shapes/plugins"]},
    {"id": "render", "label": "Rendering", "parent": "shapes", "paths": ["shapes/render.py"]},
    {"id": "draw", "label": "Text output", "parent": "shapes", "paths": ["shapes/draw.py"]},
    {"id": "report", "label": "Report command", "parent": "shapes", "paths": ["tools/report.py"]},
    {"id": "native", "label": "Native helper", "parent": "shapes", "paths": ["shapes/native", "scripts/build.sh"]},
]
# The same project with the base class as a capability of its own, which a selection can leave out.
SPLIT = [
    {"id": "shapes", "label": "Shapes", "required": True, "paths": ["shapes/__init__.py", "shapes/registry.py"]},
    {"id": "base", "label": "Base class", "parent": "shapes", "paths": ["shapes/base.py"]},
    {"id": "circle", "label": "Circles", "parent": "shapes", "paths": ["shapes/circle.py"]},
    *CAPABILITIES[1:],
]


# The project's own tests as the one check of the core.
SUITE = {"name": "suite", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_shapes.py"],
         "capabilities": ["shapes"], "compare": "exit"}


def manifest(capabilities=None, **parts):
    return {"schema_version": 1, "name": "Shapes", "goal": "Keep the shapes a user asks for",
            "capabilities": copy.deepcopy(CAPABILITIES if capabilities is None else capabilities),
            "checks": [dict(SUITE)], **parts}


def git(root, *arguments):
    return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           "-c", "commit.gpgsign=false", *arguments], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


def pair(report, name, source, target):
    """The finding of the class ``name`` about ``source`` -> ``target``, or None."""
    return next((item for item in report[name] if (item["source"], item["target"]) == (source, target)), None)


class ScopeCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-scope-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name) / "project"
        cls.commit = fixture.project(cls.root)
        cls.index = fixture.load(Path(cls.directory.name) / "index.db", commit=cls.commit)
        # Kept: the core, rendering and the report command.
        cls.plan = plan_capabilities(cls.root, manifest(), excluded=["draw", "plugins", "square", "native"])
        cls.report = scope_check.check_scope(cls.root, cls.plan, cls.index)
        cls.bare = scope_check.check_scope(cls.root, cls.plan)

    def changed_index(self, *statements):
        """A copy of the fixture's index with ``statements`` (SQL) applied: a test's own file."""
        target = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-index-"))) / "index.db"
        fixture.load(target, commit=self.commit)
        connection = sqlite3.connect(target)
        try:
            for statement in statements:
                connection.execute(statement)
            connection.commit()
        finally:
            connection.close()
        return target

    def project(self, change):
        """A copy of the sample project that ``change`` (a function of its root) edits before the one commit."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-project-"))) / "project"
        fixture.project(root)
        change(root)
        git(root, "add", "--all")
        git(root, "commit", "--quiet", "--amend", "--no-edit")
        return root

    def test_a_kept_file_that_uses_a_removed_file_is_the_class_that_blocks(self):
        found = pair(self.report, "kept_uses_removed", "shapes/render.py", "shapes/draw.py")
        self.assertEqual((found["source_capabilities"], found["target_capabilities"]), (["render"], ["draw"]))
        # The import is written inside a function: only nanolize's import table has it. The call is the index's.
        self.assertEqual(found["evidence"], ["import_table", "index"])
        self.assertEqual([(site["line"], site["kind"], site["by"]) for site in found["sites"]],
                         [(6, "imports", "import_table"), (8, "calls", "import")])
        self.assertEqual(found["sites"][1]["to"], "draw_text")
        self.assertEqual(len(self.report["kept_uses_removed"]), 1)
        self.assertEqual(self.report["counts"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 2})
        self.assertNotIn("guarded", found)
        self.assertFalse(any("guarded" in site for site in found["sites"]))
        self.assertIn("kept_uses_removed", scope_check.public(self.report)["blocking"])
        self.assertIn("carry", self.report["remedies"].get("unreachable_resources", "carry"))
        self.assertIn("kept_uses_removed", self.report["remedies"])

    def test_what_closes_a_selection_is_one_answer_and_a_plan_with_it_holds_nothing_back(self):
        # Before: a host kept the capability of each finding and planned again, twelve findings an answer. A
        # run on a repository with 1,154 such pairs stopped there and asked its owner.
        for report in (self.report, self.bare):
            closing = report["closing"]
            self.assertEqual({key: closing[key] for key in ("status", "capabilities", "locked", "rounds", "files", "selection")}, {
                "status": "closed", "capabilities": ["draw"], "locked": ["draw"], "rounds": 1,
                # How much it brings: the one file of draw, which keeping it as the original's would put under carry.
                "files": 1,
                "selection": {"kept": 4, "removed": 3, "files_in_candidate": 7, "files_left_out": 7}})
            self.assertEqual(set(closing), {"status", "capabilities", "locked", "rounds", "files", "carry", "needed", "selection",
                                            "remedy"})
            self.assertNotIn("left", closing)
            # A closing as small as what is needed reads as it did.
            self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY)
            self.assertEqual(closing["needed"], {"files": 1, "of": {"draw": 1}, "list": ["shapes/draw.py"]})
            # The paths that carry would have to take are the file's: an answer has their number and never the list.
            self.assertEqual(closing["carry"], {"draw": ["shapes/draw.py"]})
            # An answer has how many files are needed and whose they are; the report's file has their names.
            self.assertEqual(scope_check.receipt(report)["closing"],
                             {**{key: value for key, value in closing.items() if key != "carry"},
                              "needed": {"files": 1, "of": {"draw": 1}}})
        # The remedies of the classes read as they did, and the public projection has no word of it.
        self.assertNotIn("closing", json.dumps(self.report["remedies"]))
        self.assertNotIn("closing", json.dumps(scope_check.public(self.report)))
        # The selection it names is the one a plan makes of its pins, and that one is closed.
        again = plan_capabilities(self.root, manifest(), locked=self.report["closing"]["locked"],
                                  excluded=["plugins", "square", "native"])
        closed = scope_check.check_scope(self.root, again, self.index)
        self.assertEqual(closed["counts"]["kept_uses_removed"]["pairs"], 0)
        self.assertNotIn("closing", closed)
        self.assertNotIn("closing", scope_check.receipt(closed))
        self.assertEqual(closed["selection"], {**self.report["closing"]["selection"],
                                               "carried_files": closed["selection"]["carried_files"]})

    def test_what_a_kept_capability_uses_in_turn_is_followed_and_the_plans_own_pins_stand_first(self):
        def change(root):
            # The text output now needs squares, and squares need the built-in registration.
            (root / "shapes/draw.py").write_text(
                '"""Text output."""\nfrom .square import Square\n\n\ndef draw_text(text, width=40):\n'
                '    return Square(width).describe() + text.center(width, "-")\n', encoding="utf-8")
            text = (root / "shapes/square.py").read_text(encoding="utf-8")
            (root / "shapes/square.py").write_text(text + "\n\ndef registered():\n    from .plugins import builtin\n"
                                                   "    return builtin\n", encoding="utf-8")
            # A table beside the registration's source alone, and one beside the core's (which an author is lent);
            # and under the registration's path two files the place hands to nobody: its notes, which the size
            # does not count, and a table in a directory whose name starts with a dot.
            (root / "shapes/plugins/presets.yaml").write_text("circle: 1\n")
            (root / "shapes/defaults.yaml").write_text("width: 40\n")
            (root / "shapes/plugins/NOTES.md").write_text("# Notes\n")
            (root / "shapes/plugins/.tables").mkdir()
            (root / "shapes/plugins/.tables/small.yaml").write_text("rows: 2\n")
            # And a notice, which the seal keeps in every candidate whatever is carried.
            (root / "shapes/plugins/LICENSE").write_text("MIT\n")
        root = self.project(change)
        plan = plan_capabilities(root, manifest(), locked=["report"], excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        self.assertEqual(report["counts"]["kept_uses_removed"]["pairs"], 1)  # the one use this selection shows
        closing = report["closing"]
        self.assertEqual((closing["status"], closing["capabilities"], closing["locked"], closing["rounds"]),
                         ("closed", ["draw", "plugins", "square"], ["report", "draw", "plugins", "square"], 3))
        self.assertEqual(closing["selection"]["removed"], 1)  # the native helper alone
        # What carry would have to take to keep the three unchanged: every file of theirs, and the table that lies
        # beside the registration's source and beside no capability an author writes. Before, the table was neither
        # counted nor named: kept as the original's, the registration has no author, so nobody is lent the table and
        # no candidate holds it.
        owned = {name for node in plan["capabilities"] if node["id"] in ("draw", "plugins", "square") for name in node["files"]}
        # And what else lies under the registration's path alone. The list is made by the rule the scope
        # baseline's tree is made with, so a host that copies it has everything in one round: before, the notes
        # and the table in the dot directory were not in it, and the next plan's check named them.
        beside = ["shapes/plugins/.tables/small.yaml", "shapes/plugins/NOTES.md", "shapes/plugins/presets.yaml"]
        self.assertEqual(closing["files"], len(owned) + 3)
        self.assertGreater(closing["files"], 6)
        self.assertEqual(sorted(closing["carry"]), ["draw", "plugins", "square"])
        self.assertEqual(sorted(name for names in closing["carry"].values() for name in names), sorted([*owned, *beside]))
        self.assertTrue(set(beside) <= set(closing["carry"]["plugins"]))
        # Not the notice under the same path: the seal keeps it in every candidate, so it is nothing carry has to
        # take. (The list was made without the seal's files and named it, and it counted against carry's bound.)
        self.assertNotIn("shapes/plugins/LICENSE", closing["carry"]["plugins"])
        self.assertNotIn("carry", scope_check.receipt(report)["closing"])
        self.assertEqual(scope_check.receipt(report)["closing"]["files"], closing["files"])
        # Kept so, by the list as it stands: the three are whole, and no route is missing for anything beside them.
        files = sorted(name for names in closing["carry"].values() for name in names)
        whole = plan_capabilities(root, manifest(carry=files, carried_capabilities=[
            {"capability": name, "reason": "needed_by_scope"} for name in closing["carry"]]),
            locked=closing["locked"], excluded=["native"])
        from nanolize import capabilities as planner, scope_baseline
        self.assertEqual(planner.wholly_carried(whole), {"draw", "plugins", "square"})
        self.assertEqual(scope_baseline.kept_alone(whole, scope_check._sealed(root, whole)), {})
        self.assertEqual(scope_check.check_scope(root, whole)["unreachable_resources"]["files"], [])
        # With the capabilities' source alone under carry, those three are the files beside kept code that no
        # candidate holds, and the check of that plan says so.
        bare = plan_capabilities(root, manifest(carry=sorted(owned), carried_capabilities=[
            {"capability": name, "reason": "needed_by_scope"} for name in closing["carry"]]),
            locked=closing["locked"], excluded=["native"])
        sealed = scope_check._sealed(root, bare)
        self.assertIn("shapes/plugins/LICENSE", sealed)
        self.assertEqual(scope_baseline.kept_alone(bare, sealed), {name: ["plugins"] for name in beside})
        told = scope_check.check_scope(root, bare)
        self.assertEqual(told["unreachable_resources"]["files"], [{"path": name, "kept_with": ["plugins"]} for name in beside])
        self.assertEqual(told["counts"]["unreachable_resources"], {"files": 3, "named": 0, "named_by_name": 0, "kept_with": 3})
        # The list is the tree's own answer: what the tree of that plan leaves out for the kept capabilities is
        # what the check names with kept_with, file for file.
        self.assertEqual({item["path"]: item["kept_with"] for item in told["unreachable_resources"]["files"]},
                         scope_baseline.lists(bare, sealed)["kept"])
        self.assertTrue(told["remedies"]["unreachable_resources"].endswith(scope_check.KEPT_WITH_REMEDY))
        again = plan_capabilities(root, manifest(), locked=closing["locked"], excluded=["native"])
        self.assertNotIn("closing", scope_check.check_scope(root, again))

    def test_the_closing_lists_in_files_what_the_kept_code_loads_each_followed_through_what_it_uses(self):
        # Before: the findings were the only list in files, and a finding of a kept file names what that file
        # uses itself. A host that moved the 222 files the findings named into a capability of their own was
        # told 474 more by the next plans; the closing in capabilities was 3,556 of 4,029 source files.
        def change(root):
            # The text output needs squares; squares need units and, in a function, the built-in registration,
            # whose package imports its module whole.
            (root / "shapes/draw.py").write_text(
                '"""Text output."""\nfrom .square import Square\n\n\ndef draw_text(text, width=40):\n'
                '    return Square(width).describe() + text.center(width, "-")\n', encoding="utf-8")
            text = (root / "shapes/square.py").read_text(encoding="utf-8")
            (root / "shapes/square.py").write_text(text + "\n\ndef registered():\n    from .plugins import builtin\n"
                                                   "    return builtin\n", encoding="utf-8")
        root = self.project(change)
        plan = plan_capabilities(root, manifest(), locked=["report"], excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        # The findings name the one file the kept file uses itself.
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("shapes/render.py", "shapes/draw.py")])
        needed = report["closing"]["needed"]
        self.assertEqual(needed, {"files": 5, "of": {"draw": 1, "plugins": 2, "square": 2},
                                  "list": ["shapes/draw.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py",
                                           "shapes/square.py", "shapes/units.py"]})
        brief = scope_check.receipt(report)["closing"]
        self.assertEqual(brief["needed"], {"files": 5, "of": {"draw": 1, "plugins": 2, "square": 2}})
        # The answer leaves out the two lists (the files needed, the paths carry would take); the report holds both.
        self.assertEqual({**brief, "needed": needed, "carry": report["closing"]["carry"]}, report["closing"])
        # The list is closed: a capability that owns exactly these files, kept, leaves no finding and no closing.
        cut = [*CAPABILITIES[:1], {"id": "loaded", "label": "What the kept code loads", "parent": "shapes",
                                   "paths": needed["list"]}, *CAPABILITIES[3:]]
        again = scope_check.check_scope(root, plan_capabilities(root, manifest(cut), locked=["report", "loaded"],
                                                                excluded=["draw", "native"]))
        self.assertEqual(again["counts"]["kept_uses_removed"]["pairs"], 0)
        self.assertNotIn("closing", again)

    def test_what_is_needed_goes_on_through_what_a_lacking_package_imports_whole_or_re_exports(self):
        def change(root):
            # The text output asks the plug-in package for a name. The package takes the name from a module of
            # its own and imports another module whole: kept as the original's it loads both.
            (root / "shapes/draw.py").write_text(
                '"""Text output."""\nfrom .plugins import MARK\n\n\ndef draw_text(text, width=40):\n'
                '    return text.center(width, MARK)\n', encoding="utf-8")
            (root / "shapes/plugins/__init__.py").write_text(
                '"""Importing this package registers the built-in shapes."""\nfrom . import builtin as _builtin  # noqa: F401\n'
                'from .marks import MARK  # noqa: F401\n', encoding="utf-8")
            (root / "shapes/plugins/marks.py").write_text('"""The mark of the text output."""\nMARK = "-"\n', encoding="utf-8")
        root = self.project(change)
        # The text output's file has two owners, both left out: it is counted for each.
        twice = [*CAPABILITIES, {"id": "banner", "label": "Banners", "parent": "shapes", "paths": ["shapes/draw.py"]}]
        plan = plan_capabilities(root, manifest(twice), excluded=["banner", "draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("shapes/render.py", "shapes/draw.py")])
        self.assertEqual(report["closing"]["needed"], {
            "files": 6, "of": {"banner": 1, "draw": 1, "plugins": 3, "square": 2},
            # The module imported whole brings squares and their units; the re-export brings the marks.
            "list": ["shapes/draw.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py", "shapes/plugins/marks.py",
                     "shapes/square.py", "shapes/units.py"]})

    def test_what_is_needed_does_not_go_on_through_a_guarded_import(self):
        guarded = 'from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    from .square import Square\n'

        def change(root):
            # Rendering and the text output name squares for a type checker alone: nothing of squares is loaded.
            (root / "shapes/draw.py").write_text(
                '"""Text output."""\n' + guarded
                + '\n\ndef draw_text(text, width=40, shape: "Square | None" = None):\n    return text.center(width, "-")\n',
                encoding="utf-8")
            text = (root / "shapes/render.py").read_text(encoding="utf-8")
            (root / "shapes/render.py").write_text(text.replace("from .base import Shape\n", "from .base import Shape\n" + guarded)
                                                   + '\n\ndef side(shape: "Square"):\n    return shape.side\n', encoding="utf-8")
        root = self.project(change)
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        # Neither the guarded finding of a kept file nor the guarded import of a needed file asks for squares.
        self.assertEqual([(item["target"], bool(item.get("guarded"))) for item in report["kept_uses_removed"]],
                         [("shapes/draw.py", False), ("shapes/square.py", True)])
        self.assertEqual(report["closing"]["needed"], {"files": 1, "of": {"draw": 1}, "list": ["shapes/draw.py"]})

    def test_a_closing_that_is_most_of_the_source_while_little_is_needed_says_that_the_cut_is_too_coarse(self):
        # One capability owns the text output together with everything else the core does not need: the
        # closing of the selection is that capability, 8 files of 14, for the one file rendering loads.
        coarse = [CAPABILITIES[0], CAPABILITIES[3], CAPABILITIES[5],
                  {"id": "rest", "label": "The rest", "parent": "shapes",
                   "paths": ["shapes/draw.py", "shapes/square.py", "shapes/units.py", "shapes/plugins", "shapes/native",
                             "scripts/build.sh"]}]
        plan = plan_capabilities(self.root, manifest(coarse), excluded=["rest"])
        for report in (scope_check.check_scope(self.root, plan, self.index), scope_check.check_scope(self.root, plan)):
            closing = report["closing"]
            self.assertEqual((closing["capabilities"], closing["files"], closing["needed"]),
                             (["rest"], 8, {"files": 1, "of": {"rest": 1}, "list": ["shapes/draw.py"]}))
            self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY
                             + scope_check.CLOSING_COARSE.format(brought=8, needed=1))
            self.assertIn("bring 8 files, and the kept code loads 1 ", closing["remedy"])
            self.assertIn("move the files of needed into a capability of their own", closing["remedy"])
        # Half of the source files is not most of them: 7 of 14 read as before (the plugins left to themselves).
        half = [*coarse[:3], {**coarse[3], "paths": [name for name in coarse[3]["paths"] if name != "scripts/build.sh"]},
                {"id": "build", "label": "Build script", "parent": "shapes", "paths": ["scripts/build.sh"]}]
        report = scope_check.check_scope(self.root, plan_capabilities(self.root, manifest(half), excluded=["rest", "build"]))
        self.assertEqual((report["closing"]["files"], report["closing"]["needed"]["files"]), (7, 1))
        self.assertEqual(report["closing"]["remedy"], scope_check.CLOSING_REMEDY)
        # The same closing where it does not fit under carry with what is carried already says it too.
        with patch.object(scope_check, "MAX_CARRIED", 6):
            report = scope_check.check_scope(self.root, plan_capabilities(self.root, manifest(half), excluded=["rest", "build"]))
        self.assertEqual(report["closing"]["remedy"], scope_check.CLOSING_REMEDY
                         + scope_check.CLOSING_COARSE.format(brought=7, needed=1))
        # And where the closing brings no more than is needed, nothing is cut too coarsely, however large it is.
        with patch.object(scope_check, "MAX_CARRIED", 0):
            self.assertEqual(scope_check.check_scope(self.root, self.plan)["closing"]["remedy"], scope_check.CLOSING_REMEDY)
        # Nor is a host sent to a carry a plan refuses: where the needed files do not fit under carry with what
        # is carried already, the remedy reads as before, and it names the cut again as soon as they fit.
        carried = {"carry": ["tools/report.py"]}
        for bound, said in ((1, ""), (2, scope_check.CLOSING_COARSE.format(brought=8, needed=1))):
            with patch.object(scope_check, "MAX_CARRIED", bound):
                report = scope_check.check_scope(self.root, plan_capabilities(self.root, manifest(coarse, **carried),
                                                                              excluded=["rest"]))
            self.assertEqual(report["closing"]["remedy"], scope_check.CLOSING_REMEDY + said, bound)
        # The files the selection leaves out and nothing kept loads are not read for it: squares import units,
        # both are left out, and the text output that rendering loads imports neither.
        with patch.object(scope_check, "_places", wraps=scope_check._places) as read:
            scope_check.check_scope(self.root, plan)
        self.assertEqual({call.args[1] for call in read.call_args_list} & {"shapes/square.py", "shapes/plugins/builtin.py"}, set())

    def test_a_scope_that_itself_loads_most_of_the_source_is_told_so_and_not_that_the_cut_is_too_coarse(self):
        # Before: wherever fewer files were needed than the closing brought, the remedy blamed the cut. For a
        # core that loads 3,012 of 4,029 source files (closing 3,506) no cut helps: the scope is what reaches.
        wide = [{"id": "tool", "label": "Report command", "required": True, "paths": ["tools/report.py"]},
                {"id": "library", "label": "Shapes", "parent": "tool", "paths": ["shapes"]},
                {"id": "build", "label": "Build script", "parent": "tool", "paths": ["scripts/build.sh"]}]
        plan = plan_capabilities(self.root, manifest(wide, checks=[{**SUITE, "capabilities": ["tool"]}]),
                                 excluded=["library", "build"])
        closing = scope_check.check_scope(self.root, plan)["closing"]
        # The command loads the package, and the package every Python file of it: 10 of the 14 source files.
        # (The closing brings the 12 source files of the directory and the one resource file beside them.)
        self.assertEqual((closing["capabilities"], closing["files"], closing["needed"]["files"], closing["needed"]["of"]),
                         (["library"], 13, 10, {"library": 10}))
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY + scope_check.CLOSING_WIDE.format(brought=13, needed=10))
        self.assertEqual(closing["needed"]["beside"], ["shapes/config/default.yaml"])
        # A table that a check names as its input is the seal's: every candidate holds it, so carry has nothing
        # to take beside the needed files or with the capability. (Both lists were made without the seal's files
        # and named it, and it counted against carry's bound.)
        read = {"name": "table", "argv": [sys.executable, "-c", "open('shapes/config/default.yaml').read()"],
                "inputs": ["shapes/config/default.yaml"], "capabilities": ["tool"], "compare": "exit"}
        held = plan_capabilities(self.root, manifest(wide, checks=[{**SUITE, "capabilities": ["tool"]}, read]),
                                 excluded=["library", "build"])
        sealed = scope_check.check_scope(self.root, held)["closing"]
        self.assertEqual((sealed["files"], sealed["needed"]["files"], "beside" in sealed["needed"]), (12, 10, False))
        self.assertNotIn("shapes/config/default.yaml", sealed["carry"]["library"])
        self.assertIn("the scope reaches most of the repository", closing["remedy"])
        self.assertNotIn("cut too coarsely", closing["remedy"])

    def test_a_capability_that_is_what_the_kept_code_loads_is_not_called_too_coarse(self):
        # Before: the closing counted a capability's empty files and the resource files beside it, and what is
        # needed only the source that holds something. A capability of an empty __init__.py, the one module
        # rendering loads and a table beside them read "bring 3 files, and the kept code loads 1 ... cut too
        # coarsely", and the capability the advice made read the same.
        def change(root):
            (root / "shapes/drawpkg").mkdir()
            (root / "shapes/drawpkg/__init__.py").write_text("", encoding="utf-8")
            (root / "shapes/drawpkg/draw.py").write_text((root / "shapes/draw.py").read_text(encoding="utf-8"), encoding="utf-8")
            (root / "shapes/drawpkg/glyphs.json").write_text('{"mark": "-"}\n', encoding="utf-8")
            (root / "shapes/draw.py").unlink()
            text = (root / "shapes/render.py").read_text(encoding="utf-8")
            (root / "shapes/render.py").write_text(text.replace("from .draw import", "from .drawpkg.draw import"), encoding="utf-8")
        root = self.project(change)
        package = [{**item, "paths": ["shapes/drawpkg"]} if item["id"] == "draw" else item for item in CAPABILITIES]
        plan = plan_capabilities(root, manifest(package), excluded=["draw", "plugins", "square", "native"])
        with patch.object(scope_check, "MAX_CARRIED", 2):
            closing = scope_check.check_scope(root, plan)["closing"]
        self.assertEqual((closing["capabilities"], closing["files"], closing["needed"]["list"]),
                         (["draw"], 3, ["shapes/drawpkg/draw.py"]))  # 3: the two files of its own and the table beside
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY)
        # A resource file beside a capability's source is no source file either: the directory of shapes is
        # half of the source files (7 of 14), and the one table beside it does not make it most of them.
        def narrow(root):
            (root / "tools/report.py").write_text('"""A small command."""\nfrom shapes.render import render\n\n\n'
                                                  "def main():\n    print(render(None))\n", encoding="utf-8")
            (root / "tests/test_shapes.py").write_text("from shapes.render import render\n\n\ndef test_render():\n"
                                                       "    assert render\n", encoding="utf-8")
        root = self.project(narrow)
        cut = [{"id": "tool", "label": "Report command", "required": True, "paths": ["tools/report.py"]},
               {"id": "half", "label": "Half of the shapes", "parent": "tool", "paths": [
                   "shapes/render.py", "shapes/base.py", "shapes/draw.py", "shapes/circle.py", "shapes/registry.py",
                   "shapes/square.py", "shapes/units.py"]},
               {"id": "other", "label": "The other half", "parent": "tool", "paths": [
                   "shapes/__init__.py", "shapes/plugins", "shapes/native", "scripts/build.sh"]}]
        plan = plan_capabilities(root, manifest(cut, checks=[{**SUITE, "capabilities": ["tool"]}]), excluded=["half", "other"])
        closing = scope_check.check_scope(root, plan)["closing"]
        self.assertEqual((closing["capabilities"], closing["files"], closing["needed"]["files"]), (["half"], 8, 3))
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY)
        # The table goes with the three needed files as it goes with the capability: carry has to take it, so it
        # is listed beside them and counted where the remedy asks whether they fit. Before: the list was the
        # source alone, the next plan named the table as a file no candidate holds, and "fits" was said of three.
        self.assertEqual(closing["needed"]["beside"], ["shapes/config/default.yaml"])
        self.assertEqual(scope_check.receipt(scope_check.check_scope(root, plan))["closing"]["needed"],
                         {"files": 3, "of": {"half": 3}, "beside": 1})
        for bound, said in ((3, ""), (4, scope_check.CLOSING_COARSE.format(brought=8, needed=3))):
            with patch.object(scope_check, "MAX_CARRIED", bound):
                self.assertEqual(scope_check.check_scope(root, plan)["closing"]["remedy"], scope_check.CLOSING_REMEDY + said, bound)

    def test_a_scope_that_loads_half_of_the_source_is_not_one_that_loads_most_of_it(self):
        def change(root):
            # The command takes what it uses from the modules themselves: 7 of the 14 source files in all.
            (root / "tools/report.py").write_text(
                '"""A small command."""\nfrom shapes.circle import Circle\nfrom shapes.registry import create\n'
                "from shapes.render import render\nfrom shapes.square import Square\n\n\ndef main():\n"
                '    print(render(Circle(2)), create("square", 3), Square(1))\n', encoding="utf-8")
            (root / "tests/test_shapes.py").write_text("from shapes.circle import Circle\n\n\ndef test_circle():\n"
                                                       "    assert Circle(1)\n", encoding="utf-8")
        root = self.project(change)
        wide = [{"id": "tool", "label": "Report command", "required": True, "paths": ["tools/report.py"]},
                {"id": "library", "label": "Shapes", "parent": "tool", "paths": ["shapes"]},
                {"id": "build", "label": "Build script", "parent": "tool", "paths": ["scripts/build.sh"]}]
        closing = scope_check.check_scope(root, plan_capabilities(root, manifest(wide, checks=[{**SUITE, "capabilities": ["tool"]}]),
                                                                  excluded=["library", "build"]))["closing"]
        self.assertEqual(closing["needed"]["list"], ["shapes/base.py", "shapes/circle.py", "shapes/draw.py", "shapes/registry.py",
                                                     "shapes/render.py", "shapes/square.py", "shapes/units.py"])
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY + scope_check.CLOSING_COARSE.format(brought=13, needed=7))

    def test_the_number_the_remedy_names_is_the_number_of_needed_files(self):
        def change(root):
            # The plug-in package's own file is empty: it is needed all the same, and carry takes it.
            (root / "shapes/plugins/__init__.py").write_text("", encoding="utf-8")
            (root / "shapes/draw.py").write_text(
                '"""Text output."""\nfrom .plugins import builtin\n\n\ndef draw_text(text, width=40):\n'
                '    return text.center(width, "-") if builtin else text\n', encoding="utf-8")
        root = self.project(change)
        coarse = [CAPABILITIES[0], CAPABILITIES[3], CAPABILITIES[5],
                  {"id": "rest", "label": "The rest", "parent": "shapes",
                   "paths": ["shapes/draw.py", "shapes/square.py", "shapes/units.py", "shapes/plugins", "shapes/native",
                             "scripts/build.sh"]}]
        plan = plan_capabilities(root, manifest(coarse), excluded=["rest"])
        self.assertEqual(plan["inventory"]["shapes/plugins/__init__.py"]["lines"], 0)
        closing = scope_check.check_scope(root, plan)["closing"]
        self.assertEqual(closing["needed"]["list"], ["shapes/draw.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py",
                                                     "shapes/square.py", "shapes/units.py"])
        # Before: the sentence counted the files that hold anything (4) beside an answer that said 5.
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY
                         + scope_check.CLOSING_COARSE.format(brought=closing["files"], needed=closing["needed"]["files"]))
        self.assertIn("the kept code loads 5 ", closing["remedy"])

    def test_what_the_python_test_files_of_the_checks_load_is_needed_too(self):
        # Before: the list held what kept code loads. A selection cut by need then lost a helper the check's
        # test file imports, which the capability kept whole had held: the next plan was clean and the check
        # failed in the reduced tree.
        def change(root):
            text = (root / "tests/test_shapes.py").read_text(encoding="utf-8")
            (root / "tests/test_shapes.py").write_text(
                "from typing import TYPE_CHECKING\n\nfrom shapes.units import to_metres\n\nif TYPE_CHECKING:\n"
                "    from shapes.plugins import builtin\n" + text, encoding="utf-8")
            # A conftest.py beside the test loads a helper beside it, and the helper squares.
            (root / "tests/conftest.py").write_text("import tests.helpers\n\ntry:\n    from shapes import plugins\n"
                                                    "except ImportError:\n    plugins = None\n", encoding="utf-8")
            (root / "tests/helpers.py").write_text("from shapes.square import Square\n\nSIDE = Square(1).side\n", encoding="utf-8")
            # Another test file, which the suite's check does not name, loads the built-in registration.
            (root / "tests/test_other.py").write_text("from shapes.plugins import builtin\n\n\ndef test_builtin():\n"
                                                      "    assert builtin\n", encoding="utf-8")
            # Rendering no longer loads the text output; the report command does.
            (root / "shapes/render.py").write_text('"""Rendering."""\nfrom .base import Shape\n\n\ndef render(shape: Shape):\n'
                                                   "    return shape.describe()\n", encoding="utf-8")
            (root / "tools/report.py").write_text((root / "tools/report.py").read_text(encoding="utf-8")
                                                  + "\n\ndef banner():\n    from shapes.draw import draw_text\n"
                                                  '    return draw_text("report")\n', encoding="utf-8")
        root = self.project(change)
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        # The findings are as they were: what the test files load is no finding of a Python project.
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("tools/report.py", "shapes/draw.py")])
        self.assertEqual(report["closing"]["capabilities"], ["draw"])
        # Needed: the finding's target; the units the test file imports; the squares the helper imports, which
        # the conftest.py beside the test loads. Not the built-in registration, which the test file imports for
        # a type checker alone and the conftest.py tries and may do without.
        self.assertEqual(report["closing"]["needed"], {
            "files": 3, "of": {"draw": 1, "square": 2},
            "list": ["shapes/draw.py", "shapes/square.py", "shapes/units.py"]})
        # The same for a check that names its test file as unittest does, by the module, also with a class or a
        # method behind it. (Before: a dotted name named nothing, and the list was the finding's target alone.)
        # A check that names no test file runs what its runner collects, here every test file of the tree, the
        # other one too; so does one that names their directory.
        named = {"files": 3, "of": {"draw": 1, "square": 2}, "list": ["shapes/draw.py", "shapes/square.py", "shapes/units.py"]}
        every = {"files": 5, "of": {"draw": 1, "plugins": 2, "square": 2},
                 "list": ["shapes/draw.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py", "shapes/square.py",
                          "shapes/units.py"]}
        for argv, expected in ((["-m", "unittest", "tests.test_shapes"], named),
                               (["-m", "unittest", "tests.test_shapes.Shapes.test_area"], named),
                               (["-m", "unittest", "discover", "-s", "tests"], every), (["-m", "pytest", "-q"], every)):
            other = plan_capabilities(root, manifest(checks=[{**SUITE, "argv": [sys.executable, *argv]}]),
                                      excluded=["draw", "plugins", "square", "native"])
            self.assertEqual(scope_check.check_scope(root, other)["closing"]["needed"], expected, argv)
        # A check that starts no test runner at all runs no test file: a host's output check, with its program in
        # the command, beside the suite that names its file adds nothing, and by itself it adds nothing either.
        # (Every check that named no test file was read as a run of every test file of the tree: one such check
        # brought in what the other test file loads, which no check runs.)
        smoke = {"name": "smoke", "argv": [sys.executable, "-c", "import tools.report; print(tools.report.banner())"],
                 "capabilities": ["report"], "compare": "output"}
        for checks, expected in (([SUITE, smoke], named), ([{**SUITE, "argv": [sys.executable, "-m", "pytest", "-q"]}, smoke], every),
                                 ([smoke], {"files": 1, "of": {"draw": 1}, "list": ["shapes/draw.py"]})):
            other = plan_capabilities(root, manifest(checks=checks), excluded=["draw", "plugins", "square", "native"])
            self.assertEqual(scope_check.check_scope(root, other)["closing"]["needed"], expected, [check["name"] for check in checks])
        # A dotted word that is no test file of the tree names nothing, and the check then names none.
        self.assertEqual(scope_check._runner_files(plan_capabilities(root, manifest(checks=[
            {**SUITE, "argv": [sys.executable, "-m", "unittest", "shapes.units"]}]), excluded=["draw", "plugins", "square", "native"]),
            (), None)[1], [])

    def test_a_selection_without_a_finding_that_holds_is_not_asked_what_it_needs(self):
        # Nothing changes for a selection that has none of the problem: no closing, and the walk is not made.
        plan = plan_capabilities(self.root, manifest(), locked=["draw"], excluded=["plugins", "square", "native"])
        expected = scope_check.check_scope(self.root, plan, self.index)
        self.assertEqual(expected["counts"]["kept_uses_removed"]["pairs"], 0)
        self.assertNotIn("closing", expected)
        with patch.object(scope_check, "_needed", side_effect=AssertionError("asked")):
            self.assertEqual(json.dumps(scope_check.check_scope(self.root, plan, self.index), sort_keys=True),
                             json.dumps(expected, sort_keys=True))
            self.assertNotIn("needed", json.dumps(scope_check.receipt(expected)))

    def test_the_closing_says_the_capabilities_can_be_kept_as_the_originals_for_the_scope(self):
        # Keeping what closes a selection selected has it rewritten too, which on a large repository turns a job on
        # a core into one on nearly all of it. The remedy names the other answer: keep it as the original's, with the
        # reason needed_by_scope, within the bound of the carry list.
        from nanolize.capabilities import MAX_CARRIED
        self.assertIn("carried_capabilities with the reason needed_by_scope", scope_check.CLOSING_REMEDY)
        self.assertIn("at most {:,} together".format(MAX_CARRIED), scope_check.CLOSING_REMEDY)
        self.assertTrue(self.report["closing"]["remedy"].startswith(scope_check.CLOSING_REMEDY))
        # A plan that does so: draw is selected and kept as the original's, and nothing is held back any more.
        carried = manifest(carry=["shapes/draw.py"], carried_capabilities=[
            {"capability": "draw", "reason": "needed_by_scope", "note": "rendering imports it"}])
        plan = plan_capabilities(self.root, carried, locked=["draw"], excluded=["plugins", "square", "native"])
        from nanolize import capabilities
        self.assertEqual(plan["manifest"]["carried_capabilities"],
                         [{"capability": "draw", "reason": "needed_by_scope", "note": "rendering imports it"}])
        self.assertIn("draw", capabilities.wholly_carried(plan))
        self.assertNotIn("draw", capabilities.carried_without_test(plan["manifest"]))
        self.assertEqual(capabilities.carried_report(plan)["for_scope"], ["draw"])
        # No leaf that wants a check of its own: the readiness audit exempts it (render and report still want theirs);
        # carried by the owner's choice instead, it is a leaf without a check, as before.
        from nanolize.execution_readiness import audit_execution_readiness

        def without_check(audited):
            return {name for issue in audited["issues"] if issue["code"] == "selected_leaf_checks_missing"
                    for name in issue["capabilities"]}
        audited = audit_execution_readiness(self.root, plan)
        self.assertNotIn("draw", without_check(audited))
        self.assertEqual(audited["coverage"]["exempted_source_leaves"], ["draw"])
        chosen = plan_capabilities(self.root, manifest(carry=["shapes/draw.py"], carried_capabilities=[
            {"capability": "draw", "reason": "owner_choice"}]), locked=["draw"], excluded=["plugins", "square", "native"])
        self.assertIn("draw", without_check(audit_execution_readiness(self.root, chosen)))
        self.assertEqual(without_check(audited), without_check(audit_execution_readiness(self.root, chosen)) - {"draw"})
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertIsNone(pair(report, "kept_uses_removed", "shapes/render.py", "shapes/draw.py"))
        self.assertEqual(report["counts"]["kept_uses_removed"]["pairs"], 0)
        self.assertNotIn("closing", report)

    def test_the_closing_counts_every_file_carry_takes_and_names_what_shares_a_file_with_the_rewritten_scope(self):
        # draw also owns shapes/render.py, which the selected render owns. Keeping draw as the original's needs both of
        # its files under carry (the entry is refused otherwise), and carrying render.py freezes render, which the user
        # selected for rewriting. Before: files 1 (only what the selection did not hold), and no word of render.
        shared = copy.deepcopy(CAPABILITIES)
        shared[4]["paths"].append("shapes/render.py")
        plan = plan_capabilities(self.root, manifest(shared), excluded=["draw", "plugins", "square", "native"])
        closing = scope_check.check_scope(self.root, plan)["closing"]
        self.assertEqual((closing["capabilities"], closing["files"], closing["shared"]),
                         (["draw"], 2, [{"capability": "draw", "with": ["render"], "files": 1}]))
        self.assertIn("not for one listed under shared", closing["remedy"])
        self.assertNotIn("dropped", closing)
        # What the manifest carries already is not counted again.
        carried = plan_capabilities(self.root, manifest(shared, carry=["shapes/draw.py"]),
                                    excluded=["draw", "plugins", "square", "native"])
        self.assertEqual(scope_check.check_scope(self.root, carried)["closing"]["files"], 1)
        # Without a shared file there is no such key (the sample as it is).
        self.assertNotIn("shared", self.report["closing"])

    def test_a_scope_declaration_that_would_freeze_the_selection_or_the_core_is_refused(self):
        # draw also owns shapes/render.py, which the selected render owns. Carrying both files for draw was accepted,
        # and render, the scope itself, was then kept as the original's and listed as needed by the scope.
        shared = copy.deepcopy(CAPABILITIES)
        shared[4]["paths"].append("shapes/render.py")
        declared = dict(carry=["shapes/draw.py", "shapes/render.py"],
                        carried_capabilities=[{"capability": "draw", "reason": "needed_by_scope"}])
        with self.assertRaisesRegex(ValueError, r"names draw with the reason needed_by_scope, and the selected render also "
                                                r"owns shapes/render\.py: carrying it would keep code the selection rewrites "
                                                r"as the original's\. Keep draw selected instead"):
            plan_capabilities(self.root, manifest(shared, **declared), locked=["draw"], excluded=["plugins", "square", "native"])
        # Accepted where render is not selected, or is itself declared carried (its owner wants it kept).
        plan_capabilities(self.root, manifest(shared, **declared), locked=["draw"], excluded=["render", "plugins", "square", "native"])
        both = dict(declared, carried_capabilities=[*declared["carried_capabilities"], {"capability": "render", "reason": "owner_choice"}])
        plan_capabilities(self.root, manifest(shared, **both), locked=["draw"], excluded=["plugins", "square", "native"])
        # Any other reason is as before: the owner's choice may freeze what it names.
        plan_capabilities(self.root, manifest(shared, **dict(declared, carried_capabilities=[{"capability": "draw", "reason": "owner_choice"}])),
                          locked=["draw"], excluded=["plugins", "square", "native"])
        # A required capability is in every selection: never one the scope needs.
        core = [name for node in CAPABILITIES if node["id"] == "shapes" for name in node["paths"]]
        with self.assertRaisesRegex(ValueError, "names shapes with the reason needed_by_scope, which is required"):
            plan_capabilities(self.root, manifest(carry=core, carried_capabilities=[{"capability": "shapes", "reason": "needed_by_scope"}]))
        plan_capabilities(self.root, manifest(carry=core, carried_capabilities=[{"capability": "shapes", "reason": "owner_choice"}]))

    def test_an_output_check_of_a_leaf_kept_for_the_scope_is_no_behavior_contract_of_the_rewrite(self):
        # An output check mapped to render alone and an exit check to report. With render kept as the original's for the
        # scope the selection read ready, though the rewritten report has an exit status alone.
        from nanolize.execution_readiness import audit_execution_readiness
        out = {**copy.deepcopy(SUITE), "name": "render-out", "compare": "output", "capabilities": ["render"]}
        ext = {**copy.deepcopy(SUITE), "name": "report-exit", "capabilities": ["report"]}
        excluded = ["draw", "plugins", "square", "native"]

        def audited(**parts):
            listed = manifest(**parts)
            listed["checks"] += [copy.deepcopy(out), copy.deepcopy(ext)]
            return audit_execution_readiness(self.root, plan_capabilities(self.root, listed, excluded=excluded))
        # Nothing carried: as it always was.
        plain = audited()
        self.assertEqual((plain["status"], plain["issues"], plain["coverage"]["output_contract_checks"]), ("ready", [], ["render-out"]))
        carried = audited(carry=["shapes/render.py"], carried_capabilities=[{"capability": "render", "reason": "needed_by_scope"}])
        self.assertEqual(carried["status"], "blocked")
        issue, = carried["issues"]
        self.assertEqual((issue["code"], issue["capabilities"]), ("behavior_output_contract_missing", ["report"]))
        self.assertIn("A leaf kept as the original's for the scope (needed_by_scope: render) counts for none", issue["detail"])
        self.assertEqual(carried["coverage"]["output_contract_checks"], [])
        # Carried by its owner's choice it counts as it always did (the older rule, unchanged).
        chosen = audited(carry=["shapes/render.py"], carried_capabilities=[{"capability": "render", "reason": "owner_choice"}])
        self.assertEqual(chosen["coverage"]["output_contract_checks"], ["render-out"])
        self.assertNotIn("behavior_output_contract_missing", [item["code"] for item in chosen["issues"]])

    def test_the_closing_keeps_an_owner_that_is_not_dropped_then_the_plans_order(self):
        # square owns shapes/draw.py too and comes first in the plan. Before: the alphabetically first owner (draw)
        # was kept, also where its host listed it under dropped_capabilities (nothing here can verify it).
        caps = copy.deepcopy(CAPABILITIES)
        caps[1]["paths"].append("shapes/draw.py")
        excluded = ["draw", "plugins", "square", "native"]
        for dropped, kept in (((), "square"), (("square",), "draw"), (("draw",), "square"), (("draw", "square"), "square")):
            with self.subTest(dropped=dropped):
                listed = [{"capability": name, "reason": "needs_gpu"} for name in dropped]
                plan = plan_capabilities(self.root, manifest(caps, **({"dropped_capabilities": listed} if listed else {})),
                                         excluded=excluded)
                closing = scope_check.check_scope(self.root, plan)["closing"]
                self.assertEqual(closing["capabilities"][0], kept)
                self.assertNotIn("draw" if kept == "square" else "square", closing["capabilities"])
                # Where only dropped owners are left, it is kept all the same and said.
                if len(dropped) == 2:
                    self.assertEqual(closing["dropped"], ["square"])
                    self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY + scope_check.CLOSING_DROPPED)
                else:
                    self.assertNotIn("dropped", closing)

    def test_an_exclusion_that_conflicts_with_a_pin_names_the_capability(self):
        # Planning the closing's locked with the same exclusion list raised without saying which capability conflicts.
        with self.assertRaisesRegex(ValueError, r"^Exclusion conflicts with a core/locked capability or its dependency: draw$"):
            plan_capabilities(self.root, manifest(), locked=["draw"], excluded=["draw", "plugins", "square", "native"])
        with self.assertRaisesRegex(ValueError, r"dependency: shapes, draw$"):
            plan_capabilities(self.root, manifest(), locked=["draw"], excluded=["shapes", "draw"])

    def test_a_finding_that_keeping_cannot_lift_leaves_the_closing_open_and_a_guarded_one_asks_for_nothing(self):
        scope = {**scope_check._plan_scope(self.plan), "root": self.root, "where": scope_check._Where(self.root), "node": set()}
        table = []  # no reference is read: what is asked is what becomes of the findings that are handed in
        use = {"source": "shapes/render.py", "target": "shapes/draw.py", "source_capabilities": ["render"],
               "target_capabilities": [], "site_count": 1, "sites": []}
        # A target no capability owns: nothing to keep.
        closing = scope_check._closing(self.root, self.plan, scope, table, None, None, [use])
        self.assertEqual((closing["status"], closing["capabilities"], closing["left"]),
                         ("open", [], {"pairs": 1, "why": "no_owner"}))
        self.assertEqual(closing["remedy"], scope_check.CLOSING_REMEDY + scope_check.CLOSING_OPEN)
        # A finding whose every site is guarded holds nothing back: nothing is kept for it.
        self.assertIsNone(scope_check._closing(self.root, self.plan, scope, table, None, None, [{**use, "guarded": True}]))
        self.assertIsNone(scope_check._closing(self.root, self.plan, scope, table, None, None, []))

    def test_an_answer_names_the_first_capabilities_of_a_long_closing_and_the_refusal_names_them_to_the_owner(self):
        with patch.object(scope_check, "MAX_CLOSING", 0):
            brief = scope_check.receipt({**self.report, "closing": {**self.report["closing"], "locked": ["report", "draw"]}})
        self.assertEqual((brief["closing"]["capabilities"], brief["closing"]["locked"], brief["closing"]["capabilities_count"]),
                         ([], ["report"], 1))
        self.assertIn("closing", brief["left_out"])
        refusal = scope_check.ScopeBlocked(self.report)
        self.assertIn("closing.locked", str(refusal))
        self.assertNotIn("draw", str(refusal))  # the sentence names no capability: it may be shown to anyone
        self.assertEqual((refusal.closing["locked"], refusal.closing["status"]), (["draw"], "closed"))  # the owner's
        self.assertEqual(len(refusal.details), 1)  # the findings, as before

    def test_without_an_index_the_import_table_still_gives_what_it_can_and_the_report_says_what_is_missing(self):
        self.assertEqual((self.report["index"], self.report["without_index"]), ("read", {"missing": [], "reduced": []}))
        self.assertEqual(self.bare["index"], "none")
        self.assertEqual(self.bare["without_index"],
                         {"missing": ["runs_at_import", "interface_gaps", "hints"],
                          "reduced": ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed",
                                      "undeclared_dependencies"]})
        found = pair(self.bare, "kept_uses_removed", "shapes/render.py", "shapes/draw.py")
        self.assertEqual((found["evidence"], [site["line"] for site in found["sites"]]), (["import_table"], [6]))
        self.assertEqual(pair(self.bare, "init_imports_removed_module", "shapes/__init__.py",
                              "shapes/plugins/__init__.py")["lines"], [6])
        self.assertEqual([(item["target"], item["star"]) for item in self.bare["init_reexports_removed"]],
                         [("shapes/square.py", False), ("shapes/units.py", True)])
        self.assertEqual([(item["from"], item["to"], item["evidence"]) for item in self.bare["undeclared_dependencies"]],
                         [("report", "render", ["import_table"])])
        for name in ("runs_at_import", "interface_gaps", "hints"):
            self.assertEqual(self.bare[name], [])
        self.assertIsNone(self.bare["sources"]["index"])
        # A remedy points to runs_at_import only in a report that has the class.
        for name in ("init_imports_removed_module", "init_reexports_removed"):
            self.assertIn("see runs_at_import", self.report["remedies"][name])
            self.assertNotIn("runs_at_import", self.bare["remedies"][name])
            self.assertIn("made without a structure index", self.bare["remedies"][name])

    def test_an_init_that_imports_a_removed_module_whole_is_its_own_class_with_what_the_module_runs_at_import(self):
        found = pair(self.report, "init_imports_removed_module", "shapes/__init__.py", "shapes/plugins/__init__.py")
        self.assertEqual((found["lines"], found["target_capabilities"], found["evidence"]),
                         ([6], ["plugins"], ["import_table", "index"]))
        self.assertIsNone(pair(self.report, "kept_uses_removed", "shapes/__init__.py", "shapes/plugins/__init__.py"))
        ran = pair(self.report, "runs_at_import", "shapes/__init__.py", "shapes/plugins/__init__.py")
        # The package's own file calls nothing; the module it imports whole in turn registers two shapes.
        self.assertEqual((ran["lines"], ran["calls"], ran["registrations"], ran["star"]), ([6], 2, 2, False))
        self.assertEqual(ran["modules"], [{"file": "shapes/plugins/builtin.py", "call_count": 2, "registrations": 2,
                                           "calls": [{"line": 6, "name": "register", "registration": True},
                                                     {"line": 7, "name": "register", "registration": True}]}])
        self.assertEqual(self.report["counts"]["runs_at_import"], {"imports": 1, "with_registrations": 1, "calls": 2})

    def test_an_init_that_only_re_exports_names_is_listed_for_information_and_a_star_import_is_told_apart(self):
        names = pair(self.report, "init_reexports_removed", "shapes/__init__.py", "shapes/square.py")
        self.assertEqual((names["star"], names["lines"], names["names"]), (False, [4], ["Square"]))
        star = pair(self.report, "init_reexports_removed", "shapes/__init__.py", "shapes/units.py")
        self.assertEqual((star["star"], star["lines"]), (True, [7]))
        # Neither is a whole-module import, and neither can block. The star import brings a module in
        # all the same, and that module calls nothing when it is imported.
        self.assertEqual([item["target"] for item in self.report["init_imports_removed_module"]],
                         ["shapes/plugins/__init__.py"])
        self.assertEqual([item["source"] for item in self.report["kept_uses_removed"]], ["shapes/render.py"])
        self.assertEqual([item["target"] for item in self.report["runs_at_import"]], ["shapes/plugins/__init__.py"])

    def test_a_named_import_whose_name_the_index_could_not_find_is_no_whole_module_import(self):
        # Without the edge to the class, the statement "from .square import Square" has only its edge to the file.
        index = self.changed_index("DELETE FROM edges WHERE kind = 'imports' AND source = 'file:shapes/__init__.py' "
                                   "AND line = 4 AND target LIKE 'class:%'")
        report = scope_check.check_scope(self.root, self.plan, index)
        self.assertEqual([item["target"] for item in report["init_imports_removed_module"]], ["shapes/plugins/__init__.py"])
        self.assertIsNotNone(pair(report, "init_reexports_removed", "shapes/__init__.py", "shapes/square.py"))

    def test_an_init_that_does_more_with_a_removed_module_than_import_it_is_a_use(self):
        index = self.changed_index(
            "INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/__init__.py', id, 'calls', "
            "'{\"confidence\":0.9,\"resolvedBy\":\"import\",\"refName\":\"Square\"}', 9, 0 FROM nodes "
            "WHERE kind = 'class' AND name = 'Square'")
        report = scope_check.check_scope(self.root, self.plan, index)
        found = pair(report, "kept_uses_removed", "shapes/__init__.py", "shapes/square.py")
        self.assertIn((9, "calls"), [(site["line"], site["kind"]) for site in found["sites"]])
        self.assertIsNone(pair(report, "init_reexports_removed", "shapes/__init__.py", "shapes/square.py"))

    def test_hint_edges_are_listed_as_hints_and_nowhere_else(self):
        # Kept: the core, circles and the report command; the base class is left out.
        plan = plan_capabilities(self.root, manifest(SPLIT), excluded=["base", "square", "plugins", "render", "draw", "native"])
        report = scope_check.check_scope(self.root, plan, self.index)
        # The command calls a method of the base class through a guessed receiver: a hint, and the only edge of the pair.
        hint = pair(report, "hints", "tools/report.py", "shapes/base.py")
        self.assertEqual((hint["also_fact"], [(site["line"], site["by"], site["to"]) for site in hint["sites"]]),
                         (False, [(10, "instance-method", "Shape::describe")]))
        self.assertEqual(hint["sites"][0]["confidence"], 0.7)
        self.assertIsNone(pair(report, "kept_uses_removed", "tools/report.py", "shapes/base.py"))
        # The circle extends the base class by an import: a fact, which blocks.
        fact = pair(report, "kept_uses_removed", "shapes/circle.py", "shapes/base.py")
        self.assertIn((7, "extends", "import"), [(site["line"], site["kind"], site["by"]) for site in fact["sites"]])
        # Both sources have the import of line 4: it is evidence of both and a site of the index alone.
        self.assertEqual((fact["evidence"], fact["site_count"]), (["import_table", "index"], 3))
        self.assertEqual([(site["line"], site["kind"], site["by"]) for site in fact["sites"]],
                         [(4, "imports", "import"), (4, "imports", "import"), (7, "extends", "import")])
        self.assertEqual(report["counts"]["hints"], {"pairs": 1, "pairs_without_fact": 1})
        # A way of resolving an edge that this version has never seen is a hint too.
        unknown = self.changed_index("UPDATE edges SET metadata = replace(metadata, '\"resolvedBy\":\"import\"', "
                                     "'\"resolvedBy\":\"newly-invented\"') WHERE kind = 'extends'")
        report = scope_check.check_scope(self.root, plan, unknown)
        fact = pair(report, "kept_uses_removed", "shapes/circle.py", "shapes/base.py")
        self.assertNotIn("extends", [site["kind"] for site in fact["sites"]])
        hint = pair(report, "hints", "shapes/circle.py", "shapes/base.py")
        self.assertEqual((hint["also_fact"], [(site["kind"], site["by"]) for site in hint["sites"]]),
                         (True, [("extends", "newly-invented")]))
        # Without the import table's rows and the index's facts, hints alone make no finding that blocks.
        plan = plan_capabilities(self.root, manifest(SPLIT),
                                 excluded=["base", "circle", "square", "plugins", "render", "draw", "native"])
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertIsNotNone(pair(report, "hints", "tools/report.py", "shapes/base.py"))
        self.assertNotIn("shapes/base.py", [item["target"] for item in report["kept_uses_removed"]
                                            if item["source"] == "tools/report.py"])

    def test_only_what_a_module_calls_at_module_level_runs_at_import_also_where_the_index_resolved_nothing(self):
        call = ("INSERT INTO edges (source, target, kind, metadata, line, col) SELECT '%s', id, 'calls', "
                "'{\"confidence\":0.9,\"resolvedBy\":\"import\",\"refName\":\"register\"}', %d, 4 FROM nodes "
                "WHERE kind = 'function' AND name = 'register'")
        unresolved = ("INSERT INTO unresolved_refs (from_node_id, reference_name, reference_kind, line, col) "
                      "VALUES ('%s', 'SHAPES.register', 'calls', %d, 0)")
        index = self.changed_index(
            # A function of the removed module and what it calls, resolved and not: nothing an import runs.
            "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, start_column, "
            "end_column, updated_at) VALUES ('function:later', 'function', 'later', 'later', 'shapes/plugins/builtin.py', "
            "'python', 9, 10, 0, 0, 0)",
            call % ("function:later", 10), unresolved % ("function:later", 10),
            # A call at module level that the index could not resolve: a real index has most registrations so.
            unresolved % ("file:shapes/plugins/builtin.py", 8))
        ran = pair(scope_check.check_scope(self.root, self.plan, index), "runs_at_import", "shapes/__init__.py",
                   "shapes/plugins/__init__.py")
        self.assertEqual(ran["modules"][0]["calls"], [{"line": 6, "name": "register", "registration": True},
                                                      {"line": 7, "name": "register", "registration": True},
                                                      {"line": 8, "name": "SHAPES.register", "registration": True}])
        self.assertEqual((ran["calls"], ran["registrations"], ran["form"]), (3, 3, "whole"))

    def test_an_import_by_a_star_or_by_names_runs_its_module_as_a_whole_import_does(self):
        # Before: only an import of a whole module or by a star started a chain, and a chain went on only
        # through such imports, so what a removed module registers was told for "from . import heads" and
        # not for "from .heads import Head". Here the square and the units each call something at module level.
        call = ("INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:%s', id, 'calls', "
                "'{\"confidence\":0.9,\"resolvedBy\":\"import\",\"refName\":\"register\"}', %d, 0 FROM nodes "
                "WHERE kind = 'function' AND name = 'register'")
        index = self.changed_index(call % ("shapes/square.py", 5), call % ("shapes/units.py", 4))
        report = scope_check.check_scope(self.root, self.plan, index)
        ran = {(item["source"], item["target"]): item for item in report["runs_at_import"]}
        self.assertEqual(sorted(ran), [("shapes/__init__.py", "shapes/plugins/__init__.py"),
                                       ("shapes/__init__.py", "shapes/square.py"), ("shapes/__init__.py", "shapes/units.py")])
        names = ran["shapes/__init__.py", "shapes/square.py"]
        # "from .square import Square" runs square.py, which imports to_metres from units.py in its turn.
        self.assertEqual((names["form"], names["star"], names["lines"], [item["file"] for item in names["modules"]]),
                         ("names", False, [4], ["shapes/square.py", "shapes/units.py"]))
        star = ran["shapes/__init__.py", "shapes/units.py"]
        self.assertEqual((star["form"], star["star"], star["lines"], star["calls"]), ("star", True, [7], 1))
        # The package that is imported whole imports builtin.py whole, which takes Square by its name.
        whole = ran["shapes/__init__.py", "shapes/plugins/__init__.py"]
        self.assertEqual((whole["form"], whole["star"], [item["file"] for item in whole["modules"]], whole["calls"]),
                         ("whole", False, ["shapes/plugins/builtin.py", "shapes/square.py", "shapes/units.py"], 4))
        self.assertEqual(report["counts"]["runs_at_import"], {"imports": 3, "with_registrations": 3, "calls": 7})
        # The star import is no whole-module import of the package's file: the index's word for it stands.
        self.assertEqual([item["target"] for item in report["init_imports_removed_module"]], ["shapes/plugins/__init__.py"])
        self.assertEqual(pair(report, "init_reexports_removed", "shapes/__init__.py", "shapes/units.py")["names"], [])
        self.assertIn("form: whole, by a star, or by names", report["remedies"]["runs_at_import"])
        self.assertIn("see runs_at_import", report["remedies"]["init_reexports_removed"])
        self.assertNotIn("For information", report["remedies"]["init_reexports_removed"])

    def test_the_second_of_two_includes_in_a_row_is_read_as_its_own_statement(self):
        # The index ends an include on the line after it: the include of line 1 covers lines 1 to 2, a second
        # one on line 2 covers lines 2 to 3. The first brings a definition in here, so it imports no whole
        # file; the second does. Before, the check took the edge of line 2 for part of the first statement
        # (the narrowest that covers the line, the earlier of two that are equally wide), where the bind
        # reads it as a statement of its own: the two said different things of one edge.
        fact = '{"confidence":0.9,"resolvedBy":"import"}'
        statements = (
            "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, start_column, "
            "end_column, signature, updated_at) VALUES ('import:second', 'import', 'units.h', 'units.h', "
            "'shapes/native/area.cpp', 'cpp', 2, 3, 0, 0, '#include \"units.h\"', 0)",
            "INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/native/area.cpp', id, "
            "'imports', '%s', 1, 0 FROM nodes WHERE name = 'create' AND file_path = 'shapes/registry.py'" % fact,
            "INSERT INTO edges (source, target, kind, metadata, line, col) VALUES ('file:shapes/native/area.cpp', "
            "'file:shapes/units.py', 'imports', '%s', 2, 0)" % fact,
            # Something the units call at module level, so that the import shows among what runs.
            "INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/units.py', id, 'calls', "
            "'%s', 4, 0 FROM nodes WHERE kind = 'function' AND name = 'register'" % fact)
        # The native source is kept and carried, and the squares, with their units, are left out.
        plan = plan_capabilities(self.root, manifest(carry=["shapes/native/area.cpp"]),
                                 excluded=["draw", "plugins", "square"])
        # A statement that starts on the line is preferred also to a narrower one that only covers it.
        wider = (*statements, "UPDATE nodes SET end_line = 9 WHERE id = 'import:second'")
        for label, changed in (("two one-line statements", statements), ("the second one wider", wider)):
            with self.subTest(index=label):
                report = scope_check.check_scope(self.root, plan, self.changed_index(*changed))
                used = pair(report, "kept_uses_removed", "shapes/native/area.cpp", "shapes/units.py")
                self.assertEqual([(site["line"], site["kind"], site.get("whole_module", False)) for site in used["sites"]],
                                 [(2, "imports", True)])
                ran = pair(report, "runs_at_import", "shapes/native/area.cpp", "shapes/units.py")
                self.assertEqual((ran["form"], ran["lines"], ran["calls"]), ("whole", [2], 1))

    def test_a_carried_file_takes_no_dependency_and_shows_no_interface(self):
        # Rendering is kept and its file is carried: every candidate holds it as it is, so no author is
        # lent it or writes it, and the command's use of it asks for no declared dependency.
        declared = manifest(carry=["shapes/render.py"])
        for node in declared["capabilities"]:
            node["surface"] = "internal"
        plan = plan_capabilities(self.root, declared, excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertEqual(report["undeclared_dependencies"], [])
        self.assertNotIn("render", [item["capability"] for item in report["interface_gaps"]])
        self.assertEqual(report["selection"]["carried_files"], 1)
        # Without the carry both are there (the same manifest otherwise).
        declared.pop("carry")
        plain = scope_check.check_scope(self.root, plan_capabilities(
            self.root, declared, excluded=["draw", "plugins", "square", "native"]), self.index)
        self.assertEqual([(item["from"], item["to"]) for item in plain["undeclared_dependencies"]], [("report", "render")])
        self.assertIn("render", [item["capability"] for item in plain["interface_gaps"]])

    def test_a_file_that_several_capabilities_own_is_reached_through_any_of_them(self):
        shared = copy.deepcopy(CAPABILITIES)
        shared[4]["paths"].append("shapes/render.py")  # the text output owns the renderer too
        shared[5]["depends_on"] = ["render"]           # and the command declares one of the two owners
        plan = plan_capabilities(self.root, manifest(shared), excluded=["plugins", "square", "native"])
        self.assertEqual(sorted(node["id"] for node in plan["capabilities"] if "shapes/render.py" in node["files"]),
                         ["draw", "render"])
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertEqual([item for item in report["undeclared_dependencies"] if item["from"] == "report"], [])

    def test_a_number_of_the_index_that_no_record_can_hold_is_left_out(self):
        # JSON as Python reads it has NaN and the infinities; a record is written without them. Before, such a
        # confidence on a hint failed the plan, the review's start and the Submit.
        plan = plan_capabilities(self.root, manifest(SPLIT), excluded=["base", "square", "plugins", "render", "draw", "native"])
        for number in ("NaN", "Infinity", "1e999"):
            with self.subTest(confidence=number):
                index = self.changed_index("UPDATE edges SET metadata = replace(metadata, '\"confidence\":0.7', "
                                           "'\"confidence\":%s') WHERE metadata LIKE '%%instance-method%%'" % number)
                report = scope_check.check_scope(self.root, plan, index)
                hint = pair(report, "hints", "tools/report.py", "shapes/base.py")
                self.assertEqual([(site["line"], "confidence" in site) for site in hint["sites"]], [(10, False)])
                json.dumps(report, allow_nan=False)  # what every record of it is written with

    def test_a_reference_between_two_carried_files_is_no_finding(self):
        # The native helper is kept and carried; its source includes its header.
        both = plan_capabilities(self.root, manifest(carry=["shapes/native/area.cpp", "shapes/native/area.h"]),
                                 excluded=["draw", "plugins", "square"])
        report = scope_check.check_scope(self.root, both, self.index)
        self.assertIsNone(pair(report, "kept_uses_removed", "shapes/native/area.cpp", "shapes/native/area.h"))
        self.assertEqual(report["selection"]["carried_files"], 2)
        # Left out, the helper takes its carried files with it: no candidate holds either, so nothing is found.
        gone = scope_check.check_scope(self.root, plan_capabilities(
            self.root, manifest(carry=["shapes/native/area.cpp", "shapes/native/area.h"]),
            excluded=["draw", "plugins", "square", "native"]), self.index)
        self.assertIsNone(pair(gone, "kept_uses_removed", "shapes/native/area.cpp", "shapes/native/area.h"))
        self.assertEqual(gone["selection"]["carried_files"], 0)
        # A carried source that no capability owns is in every candidate, and the header of the helper that is
        # left out is in none.
        apart = copy.deepcopy(CAPABILITIES)
        apart[-1]["paths"] = ["shapes/native/area.h", "scripts/build.sh"]
        one = plan_capabilities(self.root, manifest(apart, carry=["shapes/native/area.cpp"]),
                                excluded=["draw", "plugins", "square", "native"])
        found = pair(scope_check.check_scope(self.root, one, self.index), "kept_uses_removed",
                     "shapes/native/area.cpp", "shapes/native/area.h")
        self.assertEqual((found["source_carried"], found["source_capabilities"], found["evidence"]), (True, [], ["index"]))
        # Neither is carried, and both are left out: nothing in a candidate references the header.
        self.assertIsNone(pair(self.report, "kept_uses_removed", "shapes/native/area.cpp", "shapes/native/area.h"))

    def test_kept_capabilities_that_reference_each_other_without_a_declared_dependency(self):
        found = self.report["undeclared_dependencies"]
        self.assertEqual([(item["from"], item["to"], item["evidence"], item["file_pairs"]) for item in found],
                         [("report", "render", ["import_table", "index"], 1)])
        self.assertEqual({(site["source"], site["target"]) for site in found[0]["sites"]},
                         {("tools/report.py", "shapes/render.py")})
        # One site for each line and kind: the index has the import of line 3 as an edge to the file and as
        # one to the name, and the import table has it a third time.
        self.assertEqual(([(site["line"], site["kind"]) for site in found[0]["sites"]], found[0]["site_count"]),
                         ([(3, "imports"), (9, "calls")], 2))
        self.assertNotIn("init_only", found[0])  # the command calls what it imports
        self.assertNotIn("mutual", found[0])
        # The command also uses the core, which is its parent, and rendering uses the core's base class: declared.
        declared = manifest()
        declared["capabilities"][5]["depends_on"] = ["render"]
        plan = plan_capabilities(self.root, declared, excluded=["draw", "plugins", "square", "native"])
        self.assertEqual(scope_check.check_scope(self.root, plan, self.index)["undeclared_dependencies"], [])

    def test_symbols_other_capabilities_use_that_the_owners_interface_does_not_name(self):
        declared = manifest()
        for node in declared["capabilities"]:
            node["surface"] = "internal"
        declared["capabilities"][0].update(surface="external", interface=[
            "Public class shapes.Circle", "Public callable shapes.registry.register(name, factory)"])
        plan = plan_capabilities(self.root, declared, excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(self.root, plan, self.index)
        gaps = {item["capability"]: item for item in report["interface_gaps"]}
        # Of the core, the command uses Circle (named), create (not named); rendering uses the base class (not named).
        self.assertEqual([(item["symbol"], item["file"], item["used_by"]) for item in gaps["shapes"]["symbols"]],
                         [("Shape", "shapes/base.py", ["render"]), ("create", "shapes/registry.py", ["report"])])
        self.assertEqual(gaps["shapes"]["surface"], "external")
        # Rendering is internal: it declares no interface, so the command's use of it is listed.
        self.assertEqual([(item["symbol"], item["used_by"]) for item in gaps["render"]["symbols"]], [("render", ["report"])])
        self.assertEqual(report["counts"]["interface_gaps"], {"capabilities": 2, "symbols": 3})
        # A manifest that declares no contract has no interface to compare with.
        self.assertEqual(self.report["interface_gaps"], [])
        self.assertEqual(self.report["sources"]["index"]["interfaces"], "not_declared")

    def test_configuration_files_no_route_brings_into_a_candidate_and_who_names_them(self):
        def change(root):
            (root / "shapes/plugins/presets.yaml").write_text("circle: 1\n")
            (root / "shapes/plugins/tables").mkdir()
            (root / "shapes/plugins/tables/small.yaml").write_text("rows: 2\n")
            (root / "shapes/plugins/unused.yaml").write_text("none: 0\n")
            # A kept source file names the first by its name; a kept test names the second without its extension.
            (root / "shapes/presets.py").write_text('PRESETS = "plugins/presets.yaml"\n')
            with (root / "tests/test_shapes.py").open("a") as stream:
                stream.write('\n\nTABLE = "tables/small"\n')
        root = self.project(change)
        capabilities = copy.deepcopy(CAPABILITIES)
        capabilities[0]["paths"].append("shapes/presets.py")
        # The manifest's retained check names its test file: that file is a kept test.
        suite = dict(SUITE)
        plan = plan_capabilities(root, manifest(capabilities), excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan, self.index)  # the index lists no file that changed
        self.assertEqual(report["index"], "read")
        found = {item["path"]: item for item in report["unreachable_resources"]["files"]}
        # The plugins directory holds source of a removed capability alone; the project's own configuration
        # lies beside kept source and is lent.
        self.assertEqual(sorted(found), ["shapes/plugins/presets.yaml", "shapes/plugins/tables/small.yaml",
                                         "shapes/plugins/unused.yaml"])
        self.assertEqual(found["shapes/plugins/presets.yaml"]["named_by"],
                         [{"file": "shapes/presets.py", "kind": "source", "as": "name"}])
        self.assertEqual((found["shapes/plugins/presets.yaml"]["named_as"], found["shapes/plugins/tables/small.yaml"]["named_as"]),
                         (["name"], ["stem"]))
        self.assertEqual(found["shapes/plugins/tables/small.yaml"]["named_by"],
                         [{"file": "tests/test_shapes.py", "kind": "test", "as": "stem"}])
        self.assertNotIn("named_by", found["shapes/plugins/unused.yaml"])
        self.assertEqual(report["counts"]["unreachable_resources"], {"files": 3, "named": 2, "named_by_name": 1})
        self.assertIn("add to the manifest's carry list", report["remedies"]["unreachable_resources"])
        self.assertNotIn("kept_with", report["remedies"]["unreachable_resources"])  # no file of that kind: no word of it
        self.assertTrue(report["unreachable_resources"]["seal_read"])
        # An answer that cuts the list keeps the ones that are named: those are the ones to act on.
        early = {**report, "unreachable_resources": {"seal_read": True, "files": [
            {"path": "shapes/plugins/a-first.yaml"}, *report["unreachable_resources"]["files"]]}}
        cut = scope_check.receipt(early, entries=2)
        self.assertEqual(([item["path"] for item in cut["unreachable_resources"]["files"]], cut["left_out"]),
                         (["shapes/plugins/presets.yaml", "shapes/plugins/tables/small.yaml"], ["unreachable_resources"]))
        # And before those the ones beside capabilities kept whole: every candidate lacks them, named or not.
        beside = {**early, "unreachable_resources": {"seal_read": True, "files": [
            *early["unreachable_resources"]["files"], {"path": "shapes/zz-last.yaml", "kept_with": ["plugins"]}]}}
        self.assertEqual([item["path"] for item in scope_check.receipt(beside, entries=2)["unreachable_resources"]["files"]],
                         ["shapes/zz-last.yaml", "shapes/plugins/presets.yaml"])
        # Where the seal cannot be read, the list still leaves out what the manifest carries.
        with patch("nanolize.execution_readiness._held", return_value=None):
            unsealed = scope_check.check_scope(root, plan_capabilities(
                root, manifest(capabilities, carry=["shapes/plugins/presets.yaml"]),
                excluded=["draw", "plugins", "square", "native"]))["unreachable_resources"]
        self.assertEqual((unsealed["seal_read"], [item["path"] for item in unsealed["files"]]),
                         (False, ["shapes/plugins/tables/small.yaml", "shapes/plugins/unused.yaml"]))
        # A test no retained check runs is no kept test; a check that names no test file runs them all.
        other = {**suite, "argv": [sys.executable, "-c", "print(1)"]}
        for checks, named in (([], False), ([{**suite, "capabilities": ["plugins"]}], False), ([other], True)):
            plan = plan_capabilities(root, manifest(capabilities, checks=checks), excluded=["draw", "plugins", "square", "native"])
            found = {item["path"]: item for item in scope_check.check_scope(root, plan)["unreachable_resources"]["files"]}
            self.assertEqual("named_by" in found["shapes/plugins/tables/small.yaml"], named, checks)
        # Carried, a file is in every candidate; kept, the capability beside it is lent it.
        carried = plan_capabilities(root, manifest(capabilities, carry=["shapes/plugins/presets.yaml"]),
                                    excluded=["draw", "plugins", "square", "native"])
        self.assertEqual([item["path"] for item in scope_check.check_scope(root, carried)["unreachable_resources"]["files"]],
                         ["shapes/plugins/tables/small.yaml", "shapes/plugins/unused.yaml"])
        kept = plan_capabilities(root, manifest(capabilities), excluded=["draw", "square", "native"])
        self.assertEqual(scope_check.check_scope(root, kept)["unreachable_resources"]["files"], [])

    def test_every_file_that_goes_with_kept_code_is_listed_whatever_kind_it_is(self):
        # Under the paths of a capability kept whole nobody brings anything: not the table in a directory whose
        # name starts with a dot, which the lending rule never hands out, and not the notes, which the size does
        # not count. The list is the tree's own answer, so what the tree of the plan leaves out for kept code and
        # what a host is told to carry are the same files.
        def change(root):
            (root / "shapes/plugins/.tables").mkdir()
            (root / "shapes/plugins/.tables/small.yaml").write_text("rows: 2\n")
            (root / "shapes/plugins/NOTES.md").write_text("# Notes\n")
            (root / "shapes/plugins/presets.yaml").write_text("circle: 1\n")
        root = self.project(change)
        first = plan_capabilities(root, manifest(), excluded=["draw", "square", "native"])
        source = next(node["files"] for node in first["capabilities"] if node["id"] == "plugins")
        whole = plan_capabilities(root, manifest(carry=source, carried_capabilities=[
            {"capability": "plugins", "reason": "needed_by_scope"}]), locked=["plugins"], excluded=["draw", "square", "native"])
        from nanolize import scope_baseline
        report = scope_check.check_scope(root, whole)
        named = {item["path"]: item["kept_with"] for item in report["unreachable_resources"]["files"] if "kept_with" in item}
        self.assertEqual(named, {name: ["plugins"] for name in (
            "shapes/plugins/.tables/small.yaml", "shapes/plugins/NOTES.md", "shapes/plugins/presets.yaml")})
        self.assertEqual(named, scope_baseline.lists(whole)["kept"])
        self.assertEqual(report["counts"]["unreachable_resources"]["kept_with"], 3)
        # The rule is asked the same way of a plan that does not keep the capability whole yet: of that plan as it
        # would read with the capability's files under carry, it says what else keeping it whole would take.
        self.assertEqual(scope_baseline.kept_alone(scope_baseline.as_kept_whole(first, {"plugins"})), named)
        self.assertEqual(scope_baseline.kept_alone(first), {})  # as it stands the capability has an author

    def test_a_runner_file_with_a_section_reaches_every_candidate_and_is_not_listed(self):
        # Integration puts a shared runner file's test-runner section back into every candidate, so a route brings
        # such a file whoever its directory belongs to and whatever the seal's list names. Before, a setup.cfg
        # with a pytest section beside kept code was listed as reaching no candidate, with the sentence that every
        # candidate lacks it, and the tree left it out, where a check that needs its settings then failed alone.
        def change(root):
            (root / "shapes/plugins/setup.cfg").write_text("[tool:pytest]\naddopts = -q\n")
            (root / "shapes/plugins/tox.ini").write_text("[pytest]\naddopts = -q\n")
            (root / "shapes/plugins/plain.cfg").write_text("[other]\nx = 1\n")
            # One that holds other settings beside the section: a candidate has the section and nothing else of it.
            (root / "shapes/plugins/sub").mkdir()
            (root / "shapes/plugins/sub/setup.cfg").write_text("[metadata]\nname = sub\n\n[tool:pytest]\naddopts = -q\n")
        root = self.project(change)
        first = plan_capabilities(root, manifest(), excluded=["draw", "square", "native"])
        source = next(node["files"] for node in first["capabilities"] if node["id"] == "plugins")
        whole = plan_capabilities(root, manifest(carry=source, carried_capabilities=[
            {"capability": "plugins", "reason": "needed_by_scope"}]), locked=["plugins"], excluded=["draw", "square", "native"])
        from nanolize import scope_baseline
        report = scope_check.check_scope(root, whole)
        # The file with other settings is named with the capability it goes with, which is what says to carry
        # it: the tree holds its section alone, as a candidate does. (It was listed nowhere, and the tree held
        # all of it: a check that reads the other settings passed there and failed on every candidate.)
        self.assertEqual([(item["path"], item["kept_with"]) for item in report["unreachable_resources"]["files"]],
                         [("shapes/plugins/plain.cfg", ["plugins"]), ("shapes/plugins/sub/setup.cfg", ["plugins"])])
        found = scope_baseline.lists(whole)
        self.assertEqual(found["kept"], {"shapes/plugins/plain.cfg": ["plugins"], "shapes/plugins/sub/setup.cfg": ["plugins"]})
        self.assertEqual(found["sections"], {"shapes/plugins/sub/setup.cfg": "[tool:pytest]\naddopts = -q\n"})

    def test_a_resource_beyond_what_a_call_is_lent_is_listed_with_the_capabilities_it_lies_beside(self):
        # A call is lent the first hundred resource files beside its capabilities' source. Read off the place
        # alone, every file beside source an author writes counted as lent, and the five beyond the hundred, which
        # no author sees and no candidate holds, were listed nowhere (they were, before the place was asked).
        from nanolize.source_reference import MAX_RESOURCES
        tables = ["shapes/t%03d.yaml" % number for number in range(MAX_RESOURCES + 5)]

        def change(root):
            for name in tables:
                (root / name).write_text("rows: 1\n")
        root = self.project(change)
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        report = scope_check.check_scope(root, plan)
        # The place says which files lie beside the kept source (the sample has some of its own there); the
        # first hundred of them by path are what a call names.
        from nanolize.source_reference import beside
        there = [name for name, owners in beside(plan).items() if owners & set(plan["selection"]["kept"])]
        self.assertGreater(len(there), MAX_RESOURCES)
        beyond = [item for item in report["unreachable_resources"]["files"] if "beside" in item]
        self.assertEqual([item["path"] for item in beyond], there[MAX_RESOURCES:])
        self.assertTrue(set(tables[-5:]) <= {item["path"] for item in beyond})
        self.assertTrue(all(item["beside"] and "kept_with" not in item for item in beyond))
        self.assertEqual(report["counts"]["unreachable_resources"]["beside"], len(beyond))
        self.assertTrue(report["remedies"]["unreachable_resources"].endswith(scope_check.NOT_LENT_REMEDY))
        # Where a capability kept whole has source in that directory too, the file is the author's matter all the
        # same: a repair that names fewer capabilities has room for it, so the tree keeps it and the check names
        # it as it does without the kept-whole capability. (When the first implementation's calls decided what
        # the tree holds, such a file left the tree and was named with kept_with.)
        whole = plan_capabilities(root, manifest(carry=["shapes/draw.py"], carried_capabilities=[
            {"capability": "draw", "reason": "needed_by_scope"}]), locked=["draw"], excluded=["plugins", "square", "native"])
        from nanolize import scope_baseline
        told = scope_check.check_scope(root, whole)
        self.assertEqual([item["path"] for item in told["unreachable_resources"]["files"] if "beside" in item], there[MAX_RESOURCES:])
        self.assertFalse([item for item in told["unreachable_resources"]["files"] if "kept_with" in item])
        self.assertEqual(scope_baseline.lists(whole)["kept"], {})
        # With a hundred of them every one is lent, and nothing is said of the bound.
        fewer = self.project(lambda root: [(root / name).write_text("rows: 1\n") for name in tables[:MAX_RESOURCES - 20]])
        told = scope_check.check_scope(fewer, plan_capabilities(fewer, manifest(), excluded=["draw", "plugins", "square", "native"]))
        self.assertFalse([item for item in told["unreachable_resources"]["files"] if item["path"] in tables])
        self.assertNotIn("beside", told["counts"]["unreachable_resources"])
        self.assertNotIn(scope_check.NOT_LENT_REMEDY, told["remedies"].get("unreachable_resources", ""))

    def test_what_a_main_guard_calls_does_not_run_at_import(self):
        # Line 11 is what the guard holds. Its else branch (13) and the block of != (15) run at import; a guard
        # that stands in another block at module level, written the other way round, holds line 18.
        guarded = ('\n\nif __name__ == "__main__":\n    register("demo", Circle)\nelse:\n    register("other", Circle)\n'
                   'if __name__ != "__main__":\n    register("third", Circle)\n'
                   'try:\n    if "__main__" == __name__:\n        register("fourth", Circle)\nfinally:\n    pass\n')

        def change(root):
            with (root / "shapes/plugins/builtin.py").open("a") as stream:
                stream.write(guarded)
        root = self.project(change)
        digest = hashlib.sha256((root / "shapes/plugins/builtin.py").read_bytes()).hexdigest()
        index = self.changed_index(
            "UPDATE files SET content_hash = '%s' WHERE path = 'shapes/plugins/builtin.py'" % digest,
            *("INSERT INTO edges (source, target, kind, metadata, line, col) SELECT 'file:shapes/plugins/builtin.py', id, "
              "'calls', '{\"confidence\":0.9,\"resolvedBy\":\"import\",\"refName\":\"register\"}', %d, 4 FROM nodes "
              "WHERE kind = 'function' AND name = 'register'" % line for line in (11, 13, 15, 18)))
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        ran = pair(scope_check.check_scope(root, plan, index), "runs_at_import", "shapes/__init__.py",
                   "shapes/plugins/__init__.py")
        self.assertEqual([call["line"] for call in ran["modules"][0]["calls"]], [6, 7, 13, 15])

    def test_the_report_is_the_same_on_every_reading_and_names_no_place_of_this_machine(self):
        again = scope_check.check_scope(self.root, self.plan, self.index)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.report, sort_keys=True))
        # Nor does it depend on the order the index gives its rows in: here every table backwards. (A pair
        # of capabilities lists one site for each line, and which of the index's edges of that line it is must
        # not be the one that came first.)
        columns = {"edges": "source, target, kind, metadata, line, col, provenance",
                   "unresolved_refs": "from_node_id, reference_name, reference_kind, line, col, candidates, file_path, "
                                      "language, status, name_tail"}
        backwards = self.changed_index(*(statement for table, names in columns.items() for statement in (
            "CREATE TABLE turned AS SELECT %s FROM %s ORDER BY id DESC" % (names, table), "DELETE FROM %s" % table,
            "INSERT INTO %s (%s) SELECT %s FROM turned" % (table, names, names), "DROP TABLE turned")))
        self.assertEqual(json.dumps(scope_check.check_scope(self.root, self.plan, backwards)), json.dumps(self.report))
        self.assertEqual(json.dumps(again), json.dumps(self.report))  # the order of what it lists as well
        text = json.dumps(self.report)
        self.assertNotIn(str(self.root), text)
        self.assertNotIn(self.directory.name, text)
        self.assertEqual(set(scope_check.CLASSES) - set(self.report), set())
        # The index is not written to when it is read.
        before = hashlib.sha256(Path(self.index).read_bytes()).hexdigest()
        scope_check.check_scope(self.root, self.plan, self.index)
        self.assertEqual(hashlib.sha256(Path(self.index).read_bytes()).hexdigest(), before)
        self.assertEqual(sorted(path.name for path in Path(self.index).parent.iterdir() if path.name.startswith("index.db")),
                         ["index.db"])

    def test_the_public_projection_holds_classes_and_counts_only(self):
        shown = scope_check.public(self.report)
        self.assertEqual(set(shown), {"schema_version", "operation", "status", "index", "without_index", "classes", "blocking"})
        self.assertEqual(set(shown["classes"]), set(scope_check.CLASSES))
        self.assertEqual(shown["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 2})
        self.assertEqual(shown["blocking"], ["kept_uses_removed", "bind_missing"])
        # A page's view of a report names every count the check makes, and says of it what the check says.
        from nanolize import public_view
        self.assertEqual({name: sorted(self.report["counts"][name]) for name in public_view._SCOPE_COUNTS},
                         {name: sorted(keys) for name, keys in public_view._SCOPE_COUNTS.items()})
        self.assertEqual(public_view._public_scope_check(self.report), shown)
        text = json.dumps(shown)
        for private in ("shapes/", "tools/", "draw_text", "register", "render", "plugins"):
            self.assertNotIn(private, text)
        for value in shown["classes"].values():  # numbers, a status or a yes: never a list of findings
            self.assertTrue(all(isinstance(item, (int, str, bool)) for item in value.values()), value)
        self.assertEqual(scope_check.public({"operation": "scope_check", "status": "unavailable", "reason": "x"}),
                         {"schema_version": 1, "operation": "scope_check", "status": "unavailable"})
        self.assertIn("1 kept-to-removed reference;", scope_check.summary(self.report))
        self.assertIn("the import table alone", scope_check.summary(self.bare))

    def test_an_index_that_is_not_current_or_not_of_the_pinned_version_is_not_used_and_said(self):
        stale = self.changed_index("UPDATE files SET content_hash = 'not-these-bytes' WHERE path = 'shapes/draw.py'")
        other = self.changed_index("UPDATE project_metadata SET value = '1.7.0' WHERE key = 'indexed_with_version'")
        unfinished = self.changed_index("UPDATE project_metadata SET value = 'indexing' WHERE key = 'index_state'")
        # Built from a tree with an uncommitted path, or from one that held a source file this tree has not.
        dirty = self.changed_index("UPDATE project_metadata SET value = '{\"commit\":\"x\",\"paths\":[\"shapes/base.py\"]}' "
                                   "WHERE key = 'indexed_dirty_paths'")
        gone = self.changed_index("INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at) "
                                  "VALUES ('shapes/removed_since.py', 'x', 'python', 1, 0, 0)")
        broken = Path(self.enterContext(tempfile.TemporaryDirectory())) / "index.db"
        broken.write_bytes(b"this is no database")
        # Rows that are still in a write-ahead log beside the file would not be read.
        logged = self.changed_index("SELECT 1")
        Path(str(logged) + "-wal").write_bytes(b"pending rows")
        # A journal of a write that did not finish, nodes of a source file the index does not list, and an
        # index with none of the repository's source: what a bind refuses, the check does not read either.
        journal = self.changed_index("SELECT 1")
        Path(str(journal) + "-journal").write_bytes(b"an unfinished write")
        unlisted = self.changed_index("DELETE FROM files WHERE path = 'shapes/draw.py'")
        foreign = self.changed_index("DELETE FROM nodes", "DELETE FROM files")
        for index, reason in ((stale, "index_not_current"), (other, "index_version_mismatch"),
                              (unfinished, "index_not_current"), (dirty, "index_not_current"), (gone, "index_not_current"),
                              (broken, "index_unreadable"), (logged, "index_unreadable"), (journal, "index_unreadable"),
                              (unlisted, "index_unreadable"), (foreign, "index_empty"),
                              (broken.with_name("absent.db"), "index_missing")):
            with self.subTest(reason=reason, index=index.name):
                report = scope_check.check_scope(self.root, self.plan, index)
                self.assertEqual(report["index"], reason)
                # What the import table gives is all there; the classes of the index are named as missing.
                bare = {**self.bare, "bind_missing": report["bind_missing"]}
                self.assertEqual({key: report[key] for key in scope_check.CLASSES}, {key: bare[key] for key in scope_check.CLASSES})
                self.assertEqual(report["without_index"]["missing"], list(scope_check.INDEX_ONLY))
                # The bind is asked, and gives the same reason: one rule says whether an index can be used.
                self.assertEqual((report["bind_missing"]["holds"], report["bind_missing"]["state"]), (False, reason))
                answer = bind_understanding(self.root, manifest(), index)
                self.assertEqual((answer["status"], answer["reason"]), ("unbound", reason))
        # A file the index does not list is no reason: a shell script has no node, and it is counted. Nor
        # is a test the index lists and the tree has no more: a conversion moves tests after an index is built.
        self.assertEqual(self.report["sources"]["index"]["inventory_files_not_indexed"], 1)
        moved = self.changed_index("INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at) "
                                   "VALUES ('tests/test_moved_since.py', 'x', 'python', 1, 0, 0)")
        self.assertEqual(scope_check.check_scope(self.root, self.plan, moved)["index"], "read")

    def test_the_index_of_the_store_that_the_check_reads_for_a_checkout(self):
        # The store is the tool's, and so is what an entry is: the index with the receipt of its build.
        state = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-state-")))
        self.assertIsNone(scope_check.located(self.root, self.plan, state_root=state)[1])
        empty = scope_check.check_scope(self.root, self.plan, state_root=state)
        self.assertEqual((empty["index"], empty["bind_missing"]["state"]), ("none", "index_missing"))
        shapes.store(state, self.index, "a-no-receipt")
        stale = self.changed_index("UPDATE files SET content_hash = 'x' WHERE path = 'shapes/base.py'")
        shapes.store(state, stale, "b-other-contents", receipt=dict(
            shapes.built_receipt(self.root, stale), source={"files": {}, "content_sha256": "e" * 64}))
        # No entry can be read: the report says why the newest whole one cannot, not that there is none.
        unread = scope_check.check_scope(self.root, self.plan, state_root=state)
        self.assertEqual((unread["index"], unread["bind_missing"]["state"]), ("index_not_current", "index_not_current"))
        self.assertEqual({key: unread[key] for key in scope_check.CLASSES if key != "bind_missing"},
                         {key: self.bare[key] for key in scope_check.CLASSES if key != "bind_missing"})
        stored = shapes.store(state, self.index, "c-built", root=self.root)
        self.assertEqual(Path(bind_understanding(self.root, manifest(), state_root=state)["report"]["index_path"]), stored.resolve())
        # The check finds it by the state directory alone, reads it, and says which file it read to a caller
        # that asks (a review, for its submissions).
        self.assertEqual(scope_check.check_scope(self.root, self.plan, state_root=state), self.report)
        report, read = scope_check.located(self.root, self.plan, state_root=state)
        self.assertEqual((report, read), (self.report, stored.resolve()))
        self.assertEqual(scope_check.located(self.root, self.plan, state_root=state / "absent")[1], None)
        report, read = scope_check.located(self.root, self.plan, stale)
        self.assertEqual((report["index"], read), ("index_not_current", None))
        # Whatever goes wrong in it, also Git not answering in time: the caller goes on and is told.
        with patch.object(scope_check, "check_scope", side_effect=subprocess.TimeoutExpired("git", 20)):
            report, read = scope_check.located(self.root, self.plan, state_root=state)
        self.assertEqual((report["status"], read), ("unavailable", None))
        self.assertEqual(report["reason"], "TimeoutExpired: git did not end within 20 seconds")
        # The text of such an error holds the whole command, with the repository's path among its words.
        command = ["/usr/bin/git", "-C", str(self.root), "rev-parse", "HEAD"]
        for error, said in ((subprocess.TimeoutExpired(command, 20), "TimeoutExpired: git did not end within 20 seconds"),
                            (subprocess.CalledProcessError(128, command), "CalledProcessError: git ended with status 128")):
            self.assertEqual(scope_check.unavailable(error)["reason"], said)

        # A checkout a bind refuses (a file Git does not hold lies in it) has no source a receipt could name.
        # The check reads rows, and the rows of the stored index are still of this tree: it reads them, and
        # says what a bind makes of the checkout. (A run whose bind was refused goes on unbound, with the check.)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-project-"))) / "project"
        fixture.project(root)
        other = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-state-")))
        entry = shapes.store(other, self.index, root=root)
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        clean = scope_check.check_scope(root, plan, state_root=other)
        (root / ".coverage").write_text("left by a test run\n")
        left = scope_check.check_scope(root, plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"]),
                                       state_root=other)
        self.assertEqual((left["index"], left["bind_missing"]["state"]), ("read", "source_untracked"))
        for name in ("kept_uses_removed", "init_imports_removed_module", "runs_at_import", "hints"):
            self.assertEqual(left[name], clean[name], name)
        self.assertEqual(bind_understanding(root, manifest(), state_root=other)["reason"], "source_untracked")
        (root / ".coverage").unlink()
        # So for a source file the checkout gained since the build: the index says nothing of it, which the
        # report counts, and a bind is refused for it.
        (root / "shapes/later.py").write_text("VALUE = 1\n")
        git(root, "add", "shapes/later.py")
        git(root, "commit", "--quiet", "--message", "A module the index was not built from")
        later = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        gained = scope_check.check_scope(root, later, state_root=other)
        self.assertEqual((gained["index"], gained["bind_missing"]["state"]), ("read", "index_not_current"))
        self.assertEqual(gained["sources"]["index"]["inventory_files_not_indexed"],
                         clean["sources"]["index"]["inventory_files_not_indexed"] + 1)
        # A review reads the store once and checks each submission with the file it found there. Both ask the
        # bind the same question (an index that is a store's entry is bound by that store), so a submission is
        # not refused for a bind that the bind itself would not make.
        report, read = scope_check.located(root, later, state_root=other)
        self.assertEqual((report, read), (gained, entry.resolve()))
        submitted = scope_check.checked(root, later, read)
        self.assertEqual(submitted, gained)
        self.assertNotIn("bind_missing", scope_check.decide(submitted, "block", "the selection is the owner's")["blocking"])
        self.assertEqual(bind_understanding(root, manifest(), state_root=other)["reason"], "index_not_current")
        git(root, "reset", "--quiet", "--hard", "HEAD~1")
        # Of several entries whose rows are of this tree, the one that covers the most of it, whichever was
        # stored last: here the index of an earlier tree, which had no shapes/draw.py yet.
        earlier = self.changed_index("DELETE FROM files WHERE path = 'shapes/draw.py'",
                                     "DELETE FROM nodes WHERE file_path = 'shapes/draw.py'")
        older = shapes.store(other, earlier, "zz-earlier-tree", receipt=dict(
            shapes.built_receipt(root, earlier), source={"files": {}, "content_sha256": "d" * 64}))
        os.utime(entry.parent, (1, 1))
        (root / ".coverage").write_text("left by a test run\n")
        stray = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        report, read = scope_check.located(root, stray, state_root=other)
        self.assertEqual((read, report["sources"]["index"]["inventory_files_not_indexed"]),
                         (entry.resolve(), clean["sources"]["index"]["inventory_files_not_indexed"]))
        (root / ".coverage").unlink()
        import shutil
        shutil.rmtree(older.parent)
        # A stored database that cannot be read is no entry: nothing raises, for the check or for the bind.
        os.chmod(entry, 0)
        if not os.access(entry, os.R_OK):  # (an account that reads every file sees an ordinary entry)
            unreadable = scope_check.check_scope(root, plan, state_root=other)
            self.assertEqual((unreadable["index"], unreadable["bind_missing"]["state"]), ("none", "index_not_current"))
            answer = bind_understanding(root, manifest(), state_root=other)
            self.assertEqual((answer["status"], answer["reason"]), ("unbound", "index_not_current"))
        os.chmod(entry, 0o644)

    def test_an_index_whose_rows_are_no_text_does_not_break_the_check(self):
        # The file is another program's output. An import statement's language that is no text, twice at
        # one place, must not make the statements impossible to order.
        odd = self.changed_index(
            "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, start_column, "
            "end_column, signature, updated_at) VALUES ('odd:1', 'import', '.base', '.base', 'shapes/render.py', x'00', 2, 2, 0, 0, "
            "'from .base import Shape', 0)",
            "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, start_column, "
            "end_column, signature, updated_at) VALUES ('odd:2', 'import', '.base', '.base', 'shapes/render.py', 7, 2, 2, 0, 0, "
            "'from .base import Shape', 0)")
        report = scope_check.check_scope(self.root, self.plan, odd)
        self.assertEqual(report["index"], "read")
        self.assertEqual({key: report[key] for key in scope_check.CLASSES}, {key: self.report[key] for key in scope_check.CLASSES})

    def test_a_manifest_that_could_be_bound_and_is_not(self):
        self.assertEqual(self.report["bind_missing"], {"holds": True, "state": "unbound"})
        self.assertEqual(self.bare["bind_missing"], {"holds": False, "state": "no_index"})
        self.assertIn("bind_missing", self.report["remedies"])
        self.assertNotIn("bind_missing", self.bare["remedies"])
        # A manifest without checks is not bound by a bind (a bound one could not be executed): the first
        # manifest a host writes, checked before its conversion, misses nothing.
        draft = plan_capabilities(self.root, manifest(checks=[]), excluded=["draw", "plugins", "square", "native"])
        self.assertEqual(scope_check.check_scope(self.root, draft, self.index)["bind_missing"],
                         {"holds": False, "state": "no_checks"})
        # A checkout the bind refuses (a file Git does not hold) could not be bound: nothing is missing.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-project-"))) / "project"
        fixture.project(root)
        plan = plan_capabilities(root, manifest(), excluded=["draw", "plugins", "square", "native"])
        (root / "notes.cfg").write_text("untracked\n")
        refused = scope_check.check_scope(root, plan, self.index)["bind_missing"]
        # The state alone. The bind's detail for it is text that names the file (and, for a tree that could
        # not be read whole, what the snapshot warned of: Git's own words, a directory of this machine); a
        # report is kept in a review's record and in a job's, and the bind says the detail to its host itself.
        self.assertEqual(refused, {"holds": False, "state": "source_untracked"})
        self.assertIn("notes.cfg", bindable(root, plan["manifest"], self.index)["detail"])
        # In every case the state is the bind's own answer: the check asks the bind and holds no rule of its own.
        for tree, checked, answer in ((self.root, self.plan, "bindable"), (self.root, draft, "no_checks"), (root, plan, "source_untracked")):
            asked = bindable(tree, checked["manifest"], self.index)
            self.assertEqual(asked.get("reason", asked["status"]), answer)
            bound = bind_understanding(tree, checked["manifest"], self.index)
            self.assertEqual(bound.get("reason", "bindable" if bound["status"] == "bound" else None), answer)
        with patch.object(scope_check.understanding, "bindable", side_effect=ValueError("no manifest of this repository")):
            unasked = scope_check.check_scope(self.root, self.plan, self.index)["bind_missing"]
        self.assertEqual(unasked, {"holds": False, "state": "manifest_refused"})
        # A manifest that carries a block is bound.
        bound = copy.deepcopy(self.plan)
        bound["manifest"]["understanding"] = {"provider": "any"}
        with patch.object(scope_check, "_unreachable_resources", return_value={"seal_read": True, "files": []}):
            self.assertEqual(scope_check.check_scope(self.root, bound, self.index)["bind_missing"],
                             {"holds": False, "state": "bound"})

    def test_a_plan_of_another_tree_or_without_its_parts_is_refused(self):
        root = self.project(lambda root: (root / "shapes/draw.py").write_text("def draw_text(text):\n    return text\n"))
        with self.assertRaisesRegex(ValueError, "not of this tree"):
            scope_check.check_scope(root, self.plan, self.index)
        for broken in ({}, {"operation": "capability_plan"}, {**self.plan, "selection": {}}, None):
            with self.subTest(plan=type(broken).__name__), self.assertRaisesRegex(ValueError, "complete capability plan"):
                scope_check.check_scope(self.root, broken)

    def test_the_switch_reports_or_blocks_and_a_written_reason_lets_a_blocked_selection_start(self):
        self.assertEqual(scope_check.ENFORCEMENT, scope_check.BLOCK)  # the switch of this version
        self.assertEqual(scope_check.decide(self.report, "report"),
                         {"mode": "report", "blocking": ["kept_uses_removed", "bind_missing"], "decision": "reported"})
        with self.assertRaises(scope_check.ScopeBlocked) as refused:
            scope_check.decide(self.report, "block")
        # The refusal's own words are for any reader: classes and counts. The findings are the owner's.
        self.assertIn("1 pair of a kept file and a file it uses that only removed capabilities own (kept_uses_removed)",
                      str(refused.exception))
        self.assertIn("bind_missing", str(refused.exception))
        self.assertIn("scope_reason", str(refused.exception))
        self.assertNotIn("shapes/", str(refused.exception))
        self.assertEqual(refused.exception.public, scope_check.public(self.report))
        self.assertEqual(refused.exception.details,
                         ["kept_uses_removed: shapes/render.py -> shapes/draw.py (line 6, 8) [render -> draw]"])
        self.assertEqual(scope_check.decide(self.report, "block", "  The text output is not needed by this run.  "),
                         {"mode": "block", "reason": "The text output is not needed by this run.",
                          "blocking": ["kept_uses_removed", "bind_missing"], "decision": "waived"})
        # Nothing to block: every class that could is empty.
        everything = plan_capabilities(self.root, manifest(), scope_preset="all")
        clear = scope_check.check_scope(self.root, everything)
        self.assertEqual(clear["kept_uses_removed"], [])
        self.assertEqual(scope_check.decide(clear, "block"), {"mode": "block", "blocking": [], "decision": "clear"})
        # Information never blocks: the __init__ classes, what runs at import, hints, resources, dependencies.
        informed = {**self.report, "kept_uses_removed": [], "bind_missing": {"holds": False, "state": "bound"}}
        informed["counts"] = scope_check._counts(informed)
        self.assertTrue(all(informed[name] for name in ("init_imports_removed_module", "init_reexports_removed",
                                                        "runs_at_import", "undeclared_dependencies")))
        self.assertEqual(scope_check.decide(informed, "block")["decision"], "clear")
        # A receipt, which lists only the classes that hold something, decides as its report does.
        with self.assertRaises(scope_check.ScopeBlocked):
            scope_check.decide(scope_check.receipt(self.report), "block")
        self.assertEqual(scope_check.public(scope_check.receipt(self.bare)), scope_check.public(self.bare))
        # A check that could not be made refuses nothing.
        self.assertEqual(scope_check.decide({"operation": "scope_check", "status": "unavailable"}, "block")["decision"],
                         "unavailable")
        for wrong in ("", "   ", 7, "x" * 2001):
            with self.subTest(reason=str(wrong)[:8]), self.assertRaisesRegex(ValueError, "scope_reason"):
                scope_check.decide(self.report, "block", wrong)
        # The length is that of the reason as it is kept: the space around it is no part of it.
        self.assertEqual(scope_check.written_reason("  " + "x" * 2000 + "\n"), "x" * 2000)
        with self.assertRaisesRegex(ValueError, "report or block"):
            scope_check.decide(self.report, "off")

    def test_the_readiness_audits_of_the_main_job_and_of_a_draft_job_fill_their_class(self):
        self.assertEqual(self.report["readiness"], {"status": "not_run"})
        audits = scope_check.readiness(self.root, self.plan)
        # Rendering and the command have no check of their own: both audits are blocked, by codes that name the leaves.
        self.assertEqual({job: audits[job]["status"] for job in ("main", "draft")}, {"main": "blocked", "draft": "blocked"})
        codes = [issue["code"] for issue in audits["draft"]["issues"]]
        self.assertIn("selected_leaf_checks_missing", codes)
        self.assertEqual(next(issue for issue in audits["draft"]["issues"]
                              if issue["code"] == "selected_leaf_checks_missing")["capabilities"],
                         ["render", "report"])
        self.assertFalse(audits["main"]["refuses_submission"])  # a controller job reports a gap; nothing is certain to fail
        self.assertTrue(scope_check.readiness(self.root, self.plan, advisory=False)["main"]["refuses_submission"])
        filled = scope_check.with_readiness(self.report, audits)
        self.assertEqual(filled["counts"]["readiness"], {"status": "run", "main": "blocked", "draft": "blocked"})
        self.assertEqual(scope_check.public(filled)["classes"]["readiness"], {"status": "run", "main": "blocked", "draft": "blocked"})
        self.assertEqual(self.report["counts"]["readiness"], {"status": "not_run"})  # the report it was made from is as it was
        # A review of one job makes no draft job: its class holds the main job's audit alone. Before, its receipt
        # said "draft: blocked" of a job nobody makes.
        single = scope_check.readiness(self.root, self.plan, draft=False)
        self.assertEqual((sorted(single), single["main"]), (["main", "status"], audits["main"]))
        self.assertEqual(scope_check.with_readiness(self.report, single)["counts"]["readiness"], {"status": "run", "main": "blocked"})
        self.assertIn("readiness", filled["remedies"])
        # The texts of the audit's issues name checks and files; the class holds codes, checks and capabilities.
        self.assertTrue(all(set(issue) <= {"code", "check", "capabilities"} for job in ("main", "draft")
                            for issue in audits[job]["issues"]))
        # Both audits hold the missing leaves here (no policy designs tests), so the draft job's is not marked.
        self.assertNotIn("expected", audits["draft"])
        # Where the main job's test design writes what is missing, the draft job's blocked audit is what a pair
        # expects of a job that designs none: it says so, and nothing else of it changes.
        from nanolize import execution_readiness
        missing = {"code": "selected_leaf_checks_missing", "capabilities": ["render", "report"], "detail": "..."}
        waits = {"status": "ready", "issues": [], "notes": []}
        alone = {"status": "blocked", "issues": [missing], "notes": []}
        marked = scope_check.audited(waits, alone)
        self.assertEqual(marked["draft"], {"status": "blocked", "issues": [{"code": "selected_leaf_checks_missing",
                                                                            "capabilities": ["render", "report"]}],
                                           "notes": 0, "refuses_submission": False,
                                           "expected": execution_readiness.DRAFT_EXPECTED})  # before: no such key
        self.assertNotIn("expected", marked["main"])
        other = {"code": "check_inputs_unavailable", "check": "cli", "detail": "..."}
        self.assertNotIn("expected", scope_check.audited(waits, {**alone, "issues": [missing, other]})["draft"])
        self.assertNotIn("expected", scope_check.audited(alone, alone)["draft"])
        self.assertIn("draft_designs_no_tests", scope_check.with_readiness(self.report, marked)["remedies"]["readiness"])

    def test_files_of_removed_capabilities_found_again_in_a_delivered_candidate(self):
        candidate = ["shapes/__init__.py", "shapes/render.py", "shapes/draw.py", "shapes/plugins/builtin.py",
                     "shapes/new_helper.py", "README.md"]
        self.assertEqual(scope_check.scope_drift(self.plan, candidate),
                         {"files": ["shapes/draw.py", "shapes/plugins/builtin.py"], "capabilities": {"draw": 1, "plugins": 1}})
        self.assertIsNone(scope_check.scope_drift(self.plan, ["shapes/__init__.py", "shapes/render.py", "shapes/other.py"]))
        # A carried file of a removed capability goes with it (before, the manifest put it into every candidate):
        # found again, it is drift like the capability's other files. Kept, the capability's files are none.
        carried = plan_capabilities(self.root, manifest(carry=["shapes/native/area.h"]),
                                    excluded=["draw", "plugins", "square", "native"])
        self.assertEqual(scope_check.scope_drift(carried, ["shapes/native/area.h", "shapes/native/area.cpp"]),
                         {"files": ["shapes/native/area.cpp", "shapes/native/area.h"], "capabilities": {"native": 2}})
        self.assertIsNone(scope_check.scope_drift(plan_capabilities(
            self.root, manifest(carry=["shapes/native/area.h"]), excluded=["draw", "plugins", "square"]),
            ["shapes/native/area.h", "shapes/native/area.cpp"]))
        self.assertIsNone(scope_check.scope_drift({}, candidate))


class SmallProjectTests(unittest.TestCase):
    """Cases the sample project does not have, each on a project of a few lines: a name that is its
    module's, an import by names of a module that registers, guarded imports, and the pairs a
    declared dependency would do harm to. The index, where one is needed, is written by the case."""

    def project(self, files):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-small-"))) / "repo"
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        git(root, "init", "--quiet")
        git(root, "add", "--all")
        git(root, "commit", "--quiet", "--message", "one")
        return root

    def planned(self, root, capabilities, excluded):
        check = {"name": "suite", "argv": [sys.executable, "-c", "import pkg"], "capabilities": ["core"], "compare": "exit"}
        return plan_capabilities(root, {"schema_version": 1, "name": "Small", "goal": "Keep the core",
                                        "capabilities": capabilities, "checks": [check]}, excluded=excluded)

    def index(self, root, functions, edges, name="index.db"):
        return shapes.written_index(root.parent / name, root, git(root, "rev-parse", "HEAD"), functions, edges)

    def test_a_name_that_is_its_modules_own_is_a_name_and_a_module_below_the_package_is_a_module(self):
        # Before: "from .render import render" was read as an import of the module render, whole, because the
        # name is the module's: the __init__.py was listed as importing a removed module whole and the name
        # render was nowhere in the report; in an ordinary file the site said whole_module.
        root = self.project({
            "pkg/__init__.py": ("from .render import render\nfrom . import tools\nfrom .config.config import config\n"
                                "from .sub import mod\n"),
            "pkg/render.py": "def render():\n    return 1\n", "pkg/tools.py": "def tool():\n    return 2\n",
            "pkg/config/__init__.py": "", "pkg/config/config.py": "config = {}\n",
            "pkg/sub/__init__.py": "", "pkg/sub/mod.py": "VALUE = 1\n",
            "pkg/app.py": "from .render import render\nfrom . import tools\n\n\ndef run():\n    return render()\n"})
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/app.py"]},
                        {"id": "render", "label": "Render", "paths": ["pkg/render.py"]},
                        {"id": "tools", "label": "Tools", "paths": ["pkg/tools.py"]},
                        {"id": "config", "label": "Config", "paths": ["pkg/config"]},
                        {"id": "sub", "label": "Sub", "paths": ["pkg/sub"]}]
        plan = self.planned(root, capabilities, ["render", "tools", "config", "sub"])
        index = self.index(root, {"render": ("pkg/render.py", 1)}, [
            ("pkg/__init__.py", "pkg/render.py", "imports", "import", 1), ("pkg/__init__.py", "render", "imports", "import", 1),
            ("pkg/app.py", "pkg/render.py", "imports", "import", 1), ("pkg/app.py", "render", "imports", "import", 1),
            ("pkg/app.py", "render", "calls", "import", 6)])
        for label, report in (("import table", scope_check.check_scope(root, plan)),
                              ("index", scope_check.check_scope(root, plan, index))):
            with self.subTest(source=label):
                # "from .sub import mod" takes the module mod, whole, and no name of the package sub itself.
                self.assertEqual([(item["target"], item["lines"]) for item in report["init_imports_removed_module"]],
                                 [("pkg/sub/mod.py", [4]), ("pkg/tools.py", [2])])
                # The names, also from the import table alone: not the statement's words, and counted as names.
                self.assertEqual([(item["target"], item["names"], item["name_count"]) for item in report["init_reexports_removed"]],
                                 [("pkg/config/config.py", ["config"], 1), ("pkg/render.py", ["render"], 1)])
                used = pair(report, "kept_uses_removed", "pkg/app.py", "pkg/render.py")
                self.assertFalse(any(site.get("whole_module") for site in used["sites"]), used["sites"])
                self.assertEqual([site.get("whole_module") for site in pair(report, "kept_uses_removed", "pkg/app.py",
                                                                             "pkg/tools.py")["sites"]], [True])
        # Where the index has the statement, its answer stands. Here it resolved a name of tools.py for the
        # statement of line 2, so the import table's reading of that line as a whole-module import is not
        # joined to it (before, the table's line won whatever the index said).
        other = self.index(root, {"tool": ("pkg/tools.py", 1)}, [
            ("pkg/app.py", "pkg/tools.py", "imports", "import", 2), ("pkg/app.py", "tool", "imports", "import", 2)], "other.db")
        sites = pair(scope_check.check_scope(root, plan, other), "kept_uses_removed", "pkg/app.py", "pkg/tools.py")["sites"]
        self.assertEqual([(site["line"], site["by"], site.get("whole_module", False)) for site in sites],
                         [(2, "import", False), (2, "import", False)])

    def test_what_a_module_imported_by_names_registers_is_told_and_a_chain_goes_on_only_through_what_runs(self):
        root = self.project({
            "pkg/__init__.py": "from .heads import Head\n", "pkg/registry.py": "def register(name):\n    return name\n",
            "pkg/typed.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .heads import Head\n",
            "pkg/both.py": "from . import heads; from .heads import Head\n",
            "pkg/heads.py": ("from .registry import register\nfrom . import extra\n\n\ndef late():\n    from . import lazy\n"
                             "    return lazy\n\n\nregister('head')\n\n\nclass Head:\n    pass\n\n\n"
                             "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from . import hinted\n"),
            **{"pkg/%s.py" % name: "from .registry import register\nregister('%s')\n" % name
               for name in ("extra", "lazy", "hinted")}})
        capabilities = [{"id": "core", "label": "Core", "required": True,
                         "paths": ["pkg/__init__.py", "pkg/registry.py", "pkg/typed.py", "pkg/both.py"]},
                        {"id": "heads", "label": "Heads", "paths": ["pkg/heads.py", "pkg/extra.py", "pkg/lazy.py", "pkg/hinted.py"]}]
        plan = self.planned(root, capabilities, ["heads"])
        # The index has the calls; the imports are the import table's (it also has the one in the function).
        index = self.index(root, {"register": ("pkg/registry.py", 1)}, [
            ("pkg/heads.py", "register", "calls", "import", 10), *(
                ("pkg/%s.py" % name, "register", "calls", "import", 2) for name in ("extra", "lazy", "hinted"))])
        report = scope_check.check_scope(root, plan, index)
        # Two entries: the __init__.py's import by a name, and the file that imports the module twice on
        # one line, whole and by a name (the stronger form is said). The import under TYPE_CHECKING in
        # typed.py runs nothing and starts no chain.
        ran, both = report["runs_at_import"]
        self.assertEqual((ran["source"], ran["target"], ran["form"], ran["star"], ran["lines"]),
                         ("pkg/__init__.py", "pkg/heads.py", "names", False, [1]))
        self.assertEqual((both["source"], both["target"], both["form"], both["lines"]), ("pkg/both.py", "pkg/heads.py", "whole", [1]))
        # heads.py imports extra.py when it is imported; lazy.py only when its function is called, and
        # hinted.py never (its import stands under TYPE_CHECKING).
        self.assertEqual([(item["file"], item["registrations"]) for item in ran["modules"]],
                         [("pkg/heads.py", 1), ("pkg/extra.py", 1)])
        self.assertEqual(both["modules"], ran["modules"])
        self.assertEqual(report["counts"]["runs_at_import"], {"imports": 2, "with_registrations": 2, "calls": 4})
        # The statement is a re-export all the same, and the import under TYPE_CHECKING a guarded use.
        self.assertEqual([(item["target"], item["names"]) for item in report["init_reexports_removed"]],
                         [("pkg/heads.py", ["Head"])])
        typed = pair(report, "kept_uses_removed", "pkg/typed.py", "pkg/heads.py")
        self.assertEqual((typed["guarded"], [site["guarded"] for site in typed["sites"]]), (True, ["type_checking"]))

    def test_an_import_the_kept_code_is_written_to_do_without_is_marked_and_holds_no_submission_back(self):
        # Before: an import under "try: ... except ImportError" or "if TYPE_CHECKING:" was a finding like any
        # other, and under the switch block each one refused a Submit until a reason was written.
        root = self.project({
            "pkg/__init__.py": "", "pkg/core.py": (
                "from typing import TYPE_CHECKING\n"                                               # 1
                "try:\n    from . import fancy\nexcept ImportError:\n    fancy = None\n"            # 2-5
                "if TYPE_CHECKING:\n    from .typing_only import T\n"                              # 6-7
                "from . import needed\n"                                                           # 8
                "try:\n    from . import strict\nexcept ImportError:\n    raise SystemExit('strict is needed')\n"  # 9-12
                "try:\n    import json\nexcept ImportError:\n    from . import fallback\n"         # 13-16
                "try:\n    from . import broad\nexcept Exception:\n    broad = None\n"             # 17-20
                "\n\ndef run():\n    return needed.go() if fancy is None else fancy.go()\n"),      # 23-24
            **{"pkg/%s.py" % name: "def go():\n    return 1\n" for name in ("fancy", "needed", "strict", "fallback", "broad")},
            "pkg/typing_only.py": "T = int\n"})
        removed = ["fancy", "typing_only", "needed", "strict", "fallback", "broad"]
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"]},
                        *({"id": name, "label": name, "paths": ["pkg/%s.py" % name]} for name in removed)]
        plan = self.planned(root, capabilities, removed)
        # The index adds a call of each of the two modules the function uses.
        index = self.index(root, {"go_fancy": ("pkg/fancy.py", 1), "go_needed": ("pkg/needed.py", 1)}, [
            ("pkg/core.py", "go_fancy", "calls", "import", 24), ("pkg/core.py", "go_needed", "calls", "import", 24)])
        for label, report in (("import table", scope_check.check_scope(root, plan)),
                              ("index", scope_check.check_scope(root, plan, index))):
            with self.subTest(source=label):
                found = {item["target"]: item for item in report["kept_uses_removed"]}
                marks = {target: (item.get("guarded", False), sorted({site.get("guarded") or "" for site in item["sites"]}))
                         for target, item in found.items()}
                self.assertEqual(marks, {
                    "pkg/fancy.py": (True, ["import_error"]), "pkg/typing_only.py": (True, ["type_checking"]),
                    "pkg/needed.py": (False, [""]),
                    "pkg/strict.py": (False, [""]),    # the clause raises: the module is needed
                    "pkg/fallback.py": (False, [""]),  # imported where another import failed: that one is needed then
                    "pkg/broad.py": (False, [""])})    # a clause for every exception names no failed import
                # The call through the guarded import carries the mark of its import; the other call none.
                self.assertEqual(len(found["pkg/fancy.py"]["sites"]), 2 if label == "index" else 1)
                # The guarded findings stay listed and are counted apart: four pairs can refuse a Submit.
                counts = report["counts"]["kept_uses_removed"]
                self.assertEqual((counts["pairs"], counts["guarded_pairs"]), (4, 2))
                self.assertEqual(counts["sites"], sum(found[name]["site_count"] for name in found if not found[name].get("guarded")))
                self.assertIn("marked guarded", report["remedies"]["kept_uses_removed"])
                with self.assertRaises(scope_check.ScopeBlocked) as refused:
                    scope_check.decide(report, "block")
                self.assertEqual(sorted(detail.split(" -> ")[1].split(" ")[0] for detail in refused.exception.details),
                                 ["pkg/broad.py", "pkg/fallback.py", "pkg/needed.py", "pkg/strict.py"])
        # With the four others kept, what is left is guarded: nothing refuses, and the answer still lists it.
        left = scope_check.check_scope(root, self.planned(root, capabilities, ["fancy", "typing_only"]))
        self.assertEqual(left["counts"]["kept_uses_removed"], {"pairs": 0, "guarded_pairs": 2, "sites": 0})
        self.assertEqual(scope_check.decide(left, "block"), {"mode": "block", "blocking": [], "decision": "clear"})
        self.assertEqual(scope_check.public(left)["blocking"], [])
        told = scope_check.receipt(left)
        self.assertEqual([item["target"] for item in told["kept_uses_removed"]], ["pkg/fancy.py", "pkg/typing_only.py"])
        self.assertIn("leave it, and name it in the summary", told["remedies"]["kept_uses_removed"])
        # A selection with no guarded finding says nothing of guards.
        plain = scope_check.check_scope(root, self.planned(root, capabilities, ["needed"]))
        self.assertNotIn("marked guarded", plain["remedies"]["kept_uses_removed"])
        # An answer that has to cut the class lists the findings that can refuse before the guarded ones:
        # fancy.py sorts before needed.py, and needed.py is the one to act on.
        mixed = scope_check.check_scope(root, self.planned(root, capabilities, ["fancy", "needed"]))
        self.assertEqual([item["target"] for item in mixed["kept_uses_removed"]], ["pkg/fancy.py", "pkg/needed.py"])
        cut = scope_check.receipt(mixed, entries=1)
        self.assertEqual([item["target"] for item in cut["kept_uses_removed"]], ["pkg/needed.py"])
        self.assertIn("kept_uses_removed", cut["left_out"])

    def test_where_an_import_statement_stands_decides_whether_it_is_guarded_and_whether_it_runs_at_import(self):
        # Every way a statement can stand that the rule tells apart, one import each; the module's name says
        # what is expected of it. A finding stops refusing a Submit for a guard, so each row that is not
        # guarded is one where the code needs the module, or where nothing says that it does not.
        source = (
            "import sys\nfrom typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from . import typed\n    def only_for_types():\n        from . import typed_function\n"
            "else:\n    from . import else_of_typing\n"
            "try:\n    from . import caught\n    for _ in (1,):\n        from . import caught_in_a_loop\n"
            "    with open(__file__):\n        from . import caught_in_a_with\n"
            "    class Holder:\n        from . import caught_in_a_class\n"
            "    match 1:\n        case 1:\n            from . import caught_in_a_match\n"
            "    def later():\n        from . import function_in_a_try\n"
            "except ImportError:\n    caught = None\nelse:\n    from . import else_of_a_try\nfinally:\n    from . import finally_of_a_try\n"
            "try:\n    from . import exits\nexcept ImportError:\n    sys.exit('needed')\n"
            "try:\n    from . import raises_in_a_block\nexcept ImportError as error:\n    if error.name:\n        raise RuntimeError('needed')\n"
            "try:\n    try:\n        from . import inner_clause_raises\n    except ImportError:\n        raise RuntimeError('needed')\n"
            "except ImportError:\n    pass\n"
            "try:\n    try:\n        from . import inner_clause_is_for_another_error\n    except ValueError:\n        pass\n"
            "except ModuleNotFoundError:\n    pass\n"
            "try:\n    from . import every_exception\nexcept Exception:\n    every_exception = None\n"
            "try:\n    from . import first_clause_raises\nexcept Exception:\n    raise\nexcept ImportError:\n    pass\n"
            "try:\n    from . import clause_defines_a_function\nexcept (ImportError, AttributeError):\n"
            "    def missing():\n        raise RuntimeError('called without it')\n"
            "try:\n    from . import star_clause\nexcept* ImportError:\n    pass\n"
            "def function():\n    try:\n        from . import caught_in_a_function\n    except ImportError:\n        return None\n"
            "    from . import plain_in_a_function\n")
        root = self.project({"pkg/__init__.py": "", "pkg/many.py": source})
        lines = source.splitlines()
        places = scope_check._places(root, "pkg/many.py")
        found = {lines[first - 1].split()[-1]: (guard, inside) for first, last, guard, inside in places["imports"]}
        self.assertEqual(found, {
            "sys": (None, False), "TYPE_CHECKING": (None, False),
            "typed": ("type_checking", False), "typed_function": ("type_checking", True),
            "else_of_typing": (None, False),
            "caught": ("import_error", False), "caught_in_a_loop": ("import_error", False),
            "caught_in_a_with": ("import_error", False), "caught_in_a_class": ("import_error", False),
            "caught_in_a_match": ("import_error", False),
            "function_in_a_try": (None, True),      # a function defined in a try runs outside it
            "else_of_a_try": (None, False), "finally_of_a_try": (None, False),
            "exits": (None, False), "raises_in_a_block": (None, False),
            "inner_clause_raises": (None, False),   # also under a try that would catch a failed import
            "inner_clause_is_for_another_error": ("import_error", False),
            "every_exception": (None, False),       # names no failed import
            "first_clause_raises": (None, False),   # the first clause that takes the failure decides
            "clause_defines_a_function": ("import_error", False),
            "star_clause": ("import_error", False),
            "caught_in_a_function": ("import_error", True), "plain_in_a_function": (None, True)})
        where = scope_check._Where(root)
        typed = next(first for first, _, guard, _ in places["imports"] if guard == "type_checking")
        self.assertEqual((where.guard("pkg/many.py", typed), where.at_import("pkg/many.py", typed)), ("type_checking", False))
        # A line no import statement covers, a file that is no Python, a file that is not there: nothing is known.
        for name, line in (("pkg/many.py", 0), ("pkg/absent.py", 3), ("README.md", 1)):
            self.assertEqual((where.guard(name, line), where.at_import(name, line), where.main(name, line)), (None, True, False))

    def test_a_configuration_file_whose_name_starts_with_no_word_is_looked_for_in_every_reader(self):
        # A reader is split into its words once, and a file is looked for where the word its name starts
        # with stands. A name that starts with no word (a dot file, a dash) has no such word.
        root = self.project({
            "pkg/__init__.py": "", "pkg/extra/tool.py": "def tool():\n    return 1\n",
            "pkg/app.py": 'SETTINGS = "extra/.settings.yaml"\nOTHER = "extra/-dash.yaml"\nPLAIN = "extra/plain.yaml"\n',
            "pkg/extra/.settings.yaml": "a: 1\n", "pkg/extra/-dash.yaml": "b: 2\n", "pkg/extra/plain.yaml": "c: 3\n",
            "pkg/extra/unnamed.yaml": "d: 4\n"})
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/app.py"]},
                        {"id": "extra", "label": "Extra", "paths": ["pkg/extra/tool.py"]}]
        files = scope_check.check_scope(root, self.planned(root, capabilities, ["extra"]))["unreachable_resources"]["files"]
        self.assertEqual([(item["path"], [use["file"] for use in item.get("named_by", ())]) for item in files],
                         [("pkg/extra/-dash.yaml", ["pkg/app.py"]), ("pkg/extra/.settings.yaml", ["pkg/app.py"]),
                          ("pkg/extra/plain.yaml", ["pkg/app.py"]), ("pkg/extra/unnamed.yaml", [])])
        self.assertEqual([scope_check._first_word(name) for name in (".settings.yaml", "-dash.yaml", "extra/plain.yaml", None)],
                         [None, None, "plain", None])

    def test_what_a_main_guard_holds_starts_at_its_condition(self):
        root = self.project({"pkg/__init__.py": "", "pkg/tool.py": (
            "from .registry import register\n"                                # 1
            "if __name__ == '__main__':\n"                                    # 2
            "    @register('demo')\n    def main():\n        pass\n    main()\n"  # 3-6: the decorator is a call too
            "else:\n    register('at import')\n"                             # 7-8
            "def function():\n    if __name__ == '__main__':\n        register('in a function')\n")})  # 9-11
        places = scope_check._places(root, "pkg/tool.py")
        self.assertEqual(places["main"], [(2, 6)])

    def test_how_a_statement_imports_a_file_is_read_from_the_files_it_names(self):
        rule = scope_check._imported_as
        for targets, names, module, expected in (
                (["pkg/render.py"], ["render"], "pkg.render", ["names"]),                 # from .render import render
                (["pkg/__init__.py", "pkg/render.py"], ["render"], "pkg", ["names", "module"]),  # from . import render
                (["src/pkg/__init__.py", "src/pkg/tools.py"], ["tools", "run"], "pkg", ["names", "module"]),  # a src layout
                (["python/lib/pkg/sub/__init__.py", "python/lib/pkg/sub/mod.py"], ["mod"], "pkg.sub", ["names", "module"]),
                (["pkg/__init__.py", "pkg/pkg.py"], ["pkg"], "pkg", ["names", "module"]),  # a module named as its package
                (["lib/foo/foo/__init__.py"], ["foo"], "foo", ["names"]),                 # a package named as its directory
                (["lib/foo/foo/__init__.py", "lib/foo/foo/foo.py"], ["foo"], "foo", ["names", "module"]),
                (["src/src/src.py"], ["src"], "src.src", ["names"]),
                (["app/config/config.py"], ["config"], "app.config.config", ["names"]),
                (["a/b.py", "vendor/a/b.py"], ["b"], "a.b", ["names", "names"]),          # one module name under two roots
                (["helper.py"], ["helper"], "", ["module"]),                              # from . import helper, at the root
                (["__init__.py"], ["anything"], "", ["names"]),
                (["a/b.py"], None, "a.b", ["module"]),                                    # import a.b
                (["a/b.py"], ["*"], "a.b", ["star"])):
            with self.subTest(targets=targets, names=names, module=module):
                self.assertEqual(list(rule(targets, names, module).values()), expected)

    def test_a_pair_that_is_only_a_re_export_and_a_pair_listed_both_ways_are_marked(self):
        # Before: the remedy said to add depends_on where the reference is needed and no more. Followed for
        # every pair, it joined optional capabilities to the core: a dependency is part of every selection
        # that keeps its source.
        root = self.project({
            "pkg/__init__.py": "from .left import go_left\n",
            "pkg/left.py": "from .right import go_right\n\n\ndef go_left():\n    return go_right()\n",
            "pkg/right.py": "def go_right():\n    from .left import go_left\n    return go_left\n"})
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py"]},
                        {"id": "left", "label": "Left", "paths": ["pkg/left.py"]},
                        {"id": "right", "label": "Right", "paths": ["pkg/right.py"]}]
        report = scope_check.check_scope(root, self.planned(root, capabilities, []))
        self.assertEqual([(item["from"], item["to"], item.get("init_only", False), item.get("mutual", False))
                          for item in report["undeclared_dependencies"]],
                         [("core", "left", True, False), ("left", "right", False, True), ("right", "left", False, True)])
        remedy = " ".join(report["remedies"]["undeclared_dependencies"].split())
        for said in ("part of every selection that keeps the source", "init_only", "mutual"):
            self.assertIn(said, remedy)
        # Followed to the letter, the first pair would make the optional capability part of the core.
        followed = copy.deepcopy(capabilities)
        followed[0]["depends_on"] = ["left"]
        with self.assertRaisesRegex(ValueError, "core/locked capability or its dependency"):
            self.planned(root, followed, ["left"])

    def test_without_an_index_the_remedy_says_who_else_loses_a_re_exported_name(self):
        root = self.project({"pkg/__init__.py": "from .other import thing\n", "pkg/other.py": "def thing():\n    return 1\n",
                             "pkg/app.py": "from pkg import thing\n\n\ndef run():\n    return thing()\n"})
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/app.py"]},
                        {"id": "other", "label": "Other", "paths": ["pkg/other.py"]}]
        plan = self.planned(root, capabilities, ["other"])
        bare = scope_check.check_scope(root, plan)
        # The import table knows nothing below a module: the kept user of the name is not found.
        self.assertEqual((bare["kept_uses_removed"], [item["names"] for item in bare["init_reexports_removed"]]),
                         ([], [["thing"]]))
        self.assertIn("without a structure index", bare["remedies"]["init_reexports_removed"])
        self.assertIn("Look for the kept files that import the listed names", bare["remedies"]["init_reexports_removed"])
        # An index that names the defining file finds it, and the remedy has no such sentence.
        index = self.index(root, {"thing": ("pkg/other.py", 1)}, [
            ("pkg/__init__.py", "thing", "imports", "import", 1), ("pkg/__init__.py", "pkg/other.py", "imports", "import", 1),
            ("pkg/app.py", "thing", "imports", "import", 1)])
        read = scope_check.check_scope(root, plan, index)
        self.assertIsNotNone(pair(read, "kept_uses_removed", "pkg/app.py", "pkg/other.py"))
        self.assertNotIn("without a structure index", read["remedies"]["init_reexports_removed"])


class ScopeCheckBesideAPlanTests(unittest.TestCase):
    """The report beside a plan: what the plan tool attaches, where it is written, and that a plan
    with it is still the plan."""

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-"))).resolve()
        self.root = self.directory / "project"
        self.commit = fixture.project(self.root)
        self.index = fixture.load(self.directory / "index.db", commit=self.commit)
        self.plan = plan_capabilities(self.root, manifest(), excluded=["draw", "plugins", "square", "native"])

    def written(self, state, plan=None):
        """Where the whole report of ``plan`` lies in the state directory ``state``."""
        return state / "scope-checks" / (scoped.plan_digest(plan or self.plan)[:16] + ".json")

    def test_the_report_is_written_into_the_state_directory_and_the_answer_carries_a_bounded_receipt(self):
        state = self.directory / "state"
        shapes.store(state, self.index, root=self.root)  # as a build leaves it: the index and its receipt
        notes = self.directory / "notes"
        notes.mkdir()
        answer = scope_check.attach(self.root, self.plan, state)
        # In the state directory, under the plan's digest: where a job's sessions and checks are kept from it.
        written = self.written(state)
        self.assertEqual((scope_check.PLAN_REPORTS, scope_check.report_path(state, self.plan)), ("scope-checks", written))
        self.assertEqual(answer["path"], str(written))
        self.assertNotIn("not_written", answer)
        whole = json.loads(written.read_text())
        self.assertEqual(whole, scope_check.check_scope(self.root, self.plan, state / "code-index/tree/codegraph.db"))
        self.assertEqual((whole["index"], answer["index"], answer["left_out"]), ("read", "read", []))
        self.assertEqual(answer["kept_uses_removed"], whole["kept_uses_removed"])
        # The file is the account's alone, and what an interface attached beside a plan names no other file.
        self.assertEqual((written.stat().st_mode & 0o077, written.parent.stat().st_mode & 0o077), (0, 0))
        self.assertEqual(scope_check.report_path(state, {**self.plan, "plan_path": "x", "scope_check": answer}), written)
        # The same plan again is the same file; another selection is another.
        self.assertEqual(scope_check.attach(self.root, self.plan, state), answer)
        other = plan_capabilities(self.root, manifest(), excluded=["draw", "plugins", "native"])
        self.assertEqual(scope_check.attach(self.root, other, state)["path"], str(self.written(state, other)))
        self.assertEqual(sorted(path.name for path in (state / "scope-checks").iterdir()),
                         sorted([written.name, self.written(state, other).name]))
        # Without a state directory there is no index, and nothing is written anywhere: the answer says so, and
        # is a receipt all the same (the whole report of a real project is far more than an answer should hold).
        direct = scope_check.attach(self.root, self.plan)
        self.assertEqual((direct["index"], "path" in direct, direct["left_out"]), ("none", False, []))
        self.assertEqual(direct, {**scope_check.receipt(scope_check.check_scope(self.root, self.plan)),
                                  "not_written": scope_check.NO_STATE_ROOT})
        for said in ("state_root", "--state-root", "written nowhere", "first findings", "left_out"):
            self.assertIn(said, direct["not_written"])
        self.assertNotIn("selection", direct)
        self.assertEqual(list(notes.iterdir()), [])
        # A class with more findings than an answer carries is cut there, named, and whole in the file.
        cut = scope_check.receipt(whole, written, entries=1)
        self.assertEqual((len(cut["init_reexports_removed"]), cut["left_out"]), (1, ["init_reexports_removed"]))
        self.assertEqual(cut["counts"], whole["counts"])

    def test_a_job_s_sessions_are_kept_from_the_report_and_from_nothing_beside_a_plan_file(self):
        # Before: the whole report was written beside the plan file, in a directory nothing keeps a job's
        # sessions or the code its checks run from (the run skill's notes directory).
        from nanolize import codex_boundary
        state = self.directory / "run" / "state"
        job = state / "jobs" / "jobs" / ("ab" * 16)
        job.mkdir(parents=True)
        (state / "jobs" / "registry.lock").write_text("")
        shapes.store(state, self.index, root=self.root)
        notes = self.directory / "run" / "notes"
        notes.mkdir()
        answer = scope_check.attach(self.root, self.plan, state)
        private = codex_boundary.private_paths({"root": str(self.root), "job_dir": str(job)})
        self.assertTrue(any(Path(answer["path"]).is_relative_to(path) for path in private), private)
        self.assertFalse(any(notes.is_relative_to(path) for path in private), private)
        self.assertEqual(list(notes.iterdir()), [])
        self.assertIn(str(state / scope_check.PLAN_REPORTS), codex_boundary.state_paths(state / "jobs"))
        self.assertIn(scope_check.PLAN_REPORTS, codex_boundary.BESIDE)

    def test_the_plan_tool_and_the_plan_command_write_the_report_into_the_state_directory(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from nanolize import cli, mcp_server
        state, notes = self.directory / "state", self.directory / "notes"
        notes.mkdir()
        shapes.store(state, self.index, root=self.root)
        excluded = ["draw", "plugins", "square", "native"]
        answer = mcp_server.plan_capabilities(str(self.root), manifest=manifest(), excluded=excluded,
                                              plan_output=str(notes / "plan.json"), state_root=str(state))
        # The file holds the plan as it is recomputed, byte for byte; the report is in the state directory, in a
        # file of its own, and nothing but the plan lies in the directory the plan was written to.
        self.assertEqual(json.loads((notes / "plan.json").read_text()), self.plan)
        self.assertNotIn("scope_check", json.loads((notes / "plan.json").read_text()))
        receipt = answer["scope_check"]
        self.assertEqual((receipt["index"], receipt["path"]), ("read", str(self.written(state))))
        self.assertEqual(json.loads(self.written(state).read_text()),
                         scope_check.check_scope(self.root, self.plan, state / "code-index/tree/codegraph.db"))
        self.assertEqual(sorted(path.name for path in notes.iterdir()), ["plan.json"])
        self.assertEqual(receipt["kept_uses_removed"][0]["source"], "shapes/render.py")
        self.assertEqual(receipt["runs_at_import"][0]["registrations"], 2)
        # Without a plan file and with a state directory the report is written all the same: where the plan
        # went plays no part.
        unfiled = mcp_server.plan_capabilities(str(self.root), manifest=manifest(), excluded=excluded, state_root=str(state))
        self.assertEqual(unfiled["scope_check"], receipt)
        # Without a state directory there is no index and no file, with a plan file or without one, and the
        # receipt says both.
        whole = mcp_server.plan_capabilities(str(self.root), manifest=manifest(), excluded=excluded)
        self.assertEqual({key: value for key, value in whole.items() if key not in {"notice", "scope_check"}}, self.plan)
        self.assertEqual((whole["scope_check"]["index"], whole["scope_check"]["without_index"]["missing"]),
                         ("none", ["runs_at_import", "interface_gaps", "hints"]))
        self.assertEqual(whole["scope_check"], {**scope_check.receipt(scope_check.check_scope(self.root, self.plan)),
                                                "not_written": scope_check.NO_STATE_ROOT})
        filed = mcp_server.plan_capabilities(str(self.root), manifest=manifest(), excluded=excluded,
                                             plan_output=str(notes / "plan-stateless.json"))
        self.assertEqual(filed["scope_check"], whole["scope_check"])
        self.assertEqual(sorted(path.name for path in notes.iterdir()), ["plan-stateless.json", "plan.json"])
        for said in ("scope_check", "kept_uses_removed", "unreachable_resources", "state_root", "carry list", "guarded",
                     "init_only", "mutual", "part of every selection that keeps the source", "left_out",
                     "scope_check.path", "scope_check.not_written", "which job sessions cannot read",
                     "scope-checks/<the first 16 hex digits of the plan's digest>.json"):
            self.assertIn(said, " ".join(mcp_server.plan_capabilities.__doc__.split()))
        self.assertNotIn("written beside the plan", " ".join(mcp_server.plan_capabilities.__doc__.split()))
        # The command: the same report, the same file in the state directory.
        (notes / "manifest.json").write_text(json.dumps(manifest()))

        def command(*more):
            printed = io.StringIO()
            with redirect_stdout(printed), redirect_stderr(io.StringIO()):
                code = cli.main(["plan", str(self.root), "--capabilities", str(notes / "manifest.json"),
                                 *[item for name in excluded for item in ("--exclude", name)], "--json", *more])
            return code, json.loads(printed.getvalue())
        before = self.written(state).read_bytes()
        code, shown = command("--output", str(notes / "command.json"), "--state-root", str(state))
        self.assertEqual((code, shown["scope_check"]["index"], shown["scope_check"]["path"]), (0, "read", str(self.written(state))))
        self.assertEqual(json.loads((notes / "command.json").read_text()), self.plan)
        self.assertEqual(self.written(state).read_bytes(), before)
        code, shown = command("--output", str(notes / "command-stateless.json"))
        self.assertEqual((code, shown["scope_check"]["not_written"], "path" in shown["scope_check"]),
                         (0, scope_check.NO_STATE_ROOT, False))
        self.assertEqual(sorted(path.name for path in notes.iterdir()),
                         ["command-stateless.json", "command.json", "manifest.json", "plan-stateless.json", "plan.json"])

    def test_a_report_that_cannot_be_written_is_said_beside_its_receipt_and_the_plan_stands(self):
        # A file stands where the state directory's directory of reports would have to be: nothing can be written there.
        state = self.directory / "state"
        state.mkdir()
        (state / "scope-checks").write_text("no directory\n")
        answer = scope_check.attach(self.root, self.plan, state)
        self.assertEqual((answer["counts"]["kept_uses_removed"]["pairs"], "path" in answer), (1, False))
        # Why, in the system's words: the error's own text names the place, and an answer names none.
        self.assertRegex(answer["not_written"], r"^(NotADirectoryError|FileExistsError): [A-Z][a-z ]+$")
        self.assertNotIn(str(self.directory), json.dumps(answer))
        # A report that holds what no record can is said the same way, and raises nothing.
        with patch("nanolize.records.write_json", side_effect=ValueError("Out of range float values are not JSON compliant")):
            answer = scope_check.attach(self.root, self.plan, self.directory / "other-state")
        self.assertEqual(answer["not_written"], "ValueError: Out of range float values are not JSON compliant")
        self.assertEqual(answer["kept_uses_removed"][0]["source"], "shapes/render.py")
        # A state directory in the repository, outside its .nanolize directory: a file there would be a file of
        # the next plan (and one that Git does not hold keeps a job from starting), so none is written.
        inside = scope_check.attach(self.root, self.plan, self.root / "state")
        self.assertEqual((inside["not_written"], "path" in inside), (scope_check.STATE_ROOT_IN_REPOSITORY, False))
        self.assertFalse((self.root / "state").exists())
        private = scope_check.attach(self.root, self.plan, self.root / ".nanolize" / "state")
        self.assertEqual(private["path"], str(self.written(self.root / ".nanolize" / "state")))
        self.assertEqual(plan_capabilities(self.root, manifest(), excluded=["draw", "plugins", "square", "native"]), self.plan)

    def test_planning_never_fails_for_the_check(self):
        state = self.directory / "state"
        with patch.object(scope_check, "check_scope", side_effect=ValueError("the tree moved")):
            answer = scope_check.attach(self.root, self.plan, state)
        self.assertEqual(answer, {"schema_version": 1, "operation": "scope_check", "status": "unavailable",
                                  "reason": "ValueError: the tree moved"})
        self.assertFalse(state.exists())
        self.assertEqual(scope_check.public(answer)["status"], "unavailable")
        self.assertIn("could not be made", scope_check.summary(answer))

    def test_a_draft_manifest_that_was_not_converted_is_planned_and_checked_like_any_other(self):
        # No surface, no interface, no check: the first manifest a host writes.
        draft = manifest(checks=[])
        self.assertFalse(any("surface" in node or "interface" in node for node in draft["capabilities"]))
        plan = plan_capabilities(self.root, draft)  # the core preset
        report = scope_check.attach(self.root, plan)
        self.assertEqual(report["status"] if "status" in report else "checked", "checked")
        self.assertEqual([item["target"] for item in report["init_imports_removed_module"]], ["shapes/plugins/__init__.py"])

    def test_a_plan_with_the_report_beside_it_is_still_the_plan_a_capture_and_the_knowledge_accept(self):
        root = self.directory / "small"
        (root / "tests").mkdir(parents=True)
        (root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (root / "tests/test_core.py").write_text("from core import run\nassert run(3) == 6\nprint(run(3))\n")
        check = {"name": "core", "argv": [sys.executable, "-B", "-c",
                                          "import runpy; runpy.run_path('tests/test_core.py', run_name='__main__')"],
                 "inputs": ["tests/test_core.py"], "capabilities": ["core"], "compare": "output"}
        plan = plan_capabilities(root, {"schema_version": 1, "name": "Small", "goal": "Keep computation",
                                        "capabilities": [{"id": "core", "label": "Compute", "required": True,
                                                          "paths": ["core.py"]}], "checks": [check]})
        beside = {**plan, "scope_check": scope_check.attach(root, plan)}
        self.assertEqual(beside["scope_check"]["operation"], "scope_check")
        self.assertEqual(scoped.plan_digest(beside), scoped.plan_digest(plan))
        baseline = scoped.capture_capability_baseline(root, beside, allow_execution=True)
        self.assertEqual(baseline["verification_status"], "ready")
        from nanolize.knowledge import _validated_plan
        self.assertEqual(_validated_plan(beside), {key: value for key, value in plan.items()
                                                    if key != "operation_contract_digest"})


if __name__ == "__main__":
    unittest.main()
