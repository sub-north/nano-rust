# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The page that the plan tool and the plan command write holds the scope check of its plan.

Before: both wrote the page first and made the scope check afterwards, so the page of a plan held
no check of it. The check is made first now, and the page is written from the plan with the check
beside it as the page shows it: its public projection, the classes and their counts
(scope_check.public). The findings the answer lists, the hints and the path of the report file
(which lies in the state directory the plan named) stay with the answer and the file: a page is
a file a person may pass on. A check that could not
be made is said in the answer, and the page is then the plan's alone, as it always was.

The sample project and its recorded index are the structure-index fixture's. No test runs the
indexing tool or uses the network.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import understanding_fixture as shapes
from nanolize import cli, mcp_server, scope_check
from nanolize.viewer import write_capability_view


def embedded(page):
    """The data a written page holds: {"plan": ..., ...}."""
    return json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                                Path(page).read_text(encoding="utf-8"), re.S).group(1))


class Sample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-plan-page-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Path(cls.directory.name)
        cls.root, cls.index, cls.commit = shapes.checkout(cls.base)
        cls.notes = cls.base / "notes"
        cls.notes.mkdir()
        cls.manifest_path = cls.notes / "manifest.json"
        cls.manifest_path.write_text(json.dumps(shapes.manifest()))
        # A state directory whose store holds an index that is current for this checkout.
        cls.state = cls.base / "state"
        shapes.store(cls.state, cls.index, root=cls.root)

    def planned(self, name, **arguments):
        return mcp_server.plan_capabilities(str(self.root), manifest_path=str(self.manifest_path),
                                            plan_output=str(self.notes / (name + ".json")), **arguments)

    def projected(self, shown, report):
        """The check a page holds is the public projection of ``report``, and holds nothing a projection
        does not: no finding, no hint, no remedy and no path."""
        self.assertEqual(shown, scope_check.public(report))
        self.assertEqual(set(shown), {"schema_version", "operation", "status", "index", "without_index", "classes", "blocking"})
        self.assertEqual(sorted(shown["classes"]), sorted(scope_check.CLASSES))
        for name, counts in shown["classes"].items():  # counts and states: no list, no object, no file's name
            for key, value in counts.items():
                self.assertIn(type(value), (int, bool, str), (name, key))
                self.assertFalse(isinstance(value, str) and ("/" in value or "." in value), (name, key, value))
        told = json.dumps(shown)
        for private in ('"path"', '"lines"', '"source"', '"target"', "remedies", "left_out", "selection", "confidence",
                        str(self.base)):
            self.assertNotIn(private, told)


class PlanPageTests(Sample):
    def test_the_page_the_plan_tool_writes_holds_the_scope_check_of_its_plan(self):
        # Before: the page was written before the check was made, and held none.
        answer = self.planned("page-file", state_root=str(self.state), html_output=str(self.notes / "page-file.html"))
        self.assertEqual(Path(answer["html_path"]), self.notes / "page-file.html")
        shown = embedded(answer["html_path"])["plan"]
        # With a state directory the answer carries the receipt of the check: its first findings, what to do
        # about them and the path of the whole report, which lies in that state directory and not beside the
        # plan file. The page holds the classes and their counts, and none of that.
        written = scope_check.report_path(self.state, json.loads((self.notes / "page-file.json").read_text()))
        self.assertEqual(Path(answer["scope_check"]["path"]), written)
        self.assertFalse((self.notes / "page-file.scope-check.json").exists())
        report = json.loads(written.read_text())
        # The sample's selection has findings to leave out: an __init__.py that imports a removed module whole,
        # and what that module calls when it is imported, each with its files, lines and names.
        for name in ("init_imports_removed_module", "runs_at_import"):
            self.assertTrue(report[name] and answer["scope_check"][name], name)
        self.projected(shown["scope_check"], report)
        self.assertEqual(shown["scope_check"]["index"], "read")
        self.assertEqual(shown["scope_check"]["classes"], answer["scope_check"]["counts"])
        # Nothing a finding is made of is in the page's data, and the report file's name is nowhere in the page.
        data = json.dumps(embedded(answer["html_path"]))
        for key in ("target_capabilities", "source_capabilities", '"registration"', '"call_count"'):
            self.assertIn(key, json.dumps(report))
            self.assertNotIn(key, data)
        page = (self.notes / "page-file.html").read_text(encoding="utf-8")
        for name in (written.name, "scope-checks", str(self.state)):
            self.assertNotIn(name, page)
        # The plan in the page is the plan: the check stands beside it, as in the answer.
        plan = json.loads((self.notes / "page-file.json").read_text())
        self.assertEqual({key: value for key, value in shown.items() if key != "scope_check"},
                         embedded(write_capability_view(plan, self.notes / "page-file-plain.html"))["plan"])
        self.assertNotIn("scope_check", plan)
        # Without a state directory the answer carries the receipt too, and no report is written, which the
        # receipt says; the page holds its projection all the same.
        whole = mcp_server.plan_capabilities(str(self.root), manifest_path=str(self.manifest_path),
                                             html_output=str(self.notes / "page-whole.html"))
        self.assertEqual(whole["scope_check"]["index"], "none")
        self.assertNotIn("selection", whole["scope_check"])  # a receipt, as with a plan file: not the report itself
        self.assertIn("counts", whole["scope_check"])
        self.assertEqual((whole["scope_check"]["not_written"], "path" in whole["scope_check"]), (scope_check.NO_STATE_ROOT, False))
        held = embedded(whole["html_path"])["plan"]["scope_check"]
        self.projected(held, whole["scope_check"])
        self.assertEqual(held["without_index"], whole["scope_check"]["without_index"])

    def test_a_plan_whose_check_could_not_be_made_writes_the_page_it_always_wrote(self):
        with patch.object(scope_check, "check_scope", side_effect=OSError("the disk went away")):
            answer = self.planned("page-unchecked", html_output=str(self.notes / "page-unchecked.html"))
        self.assertEqual(answer["scope_check"]["status"], "unavailable")
        self.assertNotIn("scope_check", embedded(answer["html_path"])["plan"])
        plan = json.loads((self.notes / "page-unchecked.json").read_text())
        plain = write_capability_view(plan, self.notes / "page-unchecked-plain.html")
        self.assertEqual(embedded(answer["html_path"]), embedded(plain))

    def test_the_page_the_plan_command_writes_holds_the_check_it_prints(self):
        def command(name, *more):
            printed = io.StringIO()
            with redirect_stdout(printed), redirect_stderr(io.StringIO()):
                code = cli.main(["plan", str(self.root), "--capabilities", str(self.manifest_path),
                                 "--html", str(self.notes / (name + ".html")), "--json", *more])
            self.assertEqual(code, 0)
            return json.loads(printed.getvalue())
        result = command("command", "--output", str(self.notes / "command.json"), "--state-root", str(self.state))
        shown = embedded(result["html_path"])["plan"]
        # What is printed carries the receipt, with the report file's path; the page holds the projection.
        # The whole report lies in the state directory, not beside the plan file (scope_check.report_path).
        written = scope_check.report_path(self.state, json.loads((self.notes / "command.json").read_text()))
        self.assertEqual(Path(result["scope_check"]["path"]), written)
        self.assertFalse((self.notes / "command.scope-check.json").exists())
        self.projected(shown["scope_check"], json.loads(written.read_text()))
        self.assertEqual(shown["scope_check"]["index"], "read")
        self.assertEqual(shown["scope_check"]["classes"], result["scope_check"]["counts"])
        page = (self.notes / "command.html").read_text(encoding="utf-8")
        for name in (written.name, "scope-checks", str(self.state)):
            self.assertNotIn(name, page)
        self.assertNotIn("scope_check", json.loads((self.notes / "command.json").read_text()))
        with patch.object(scope_check, "check_scope", side_effect=OSError("the disk went away")):
            unchecked = command("command-unchecked")
        self.assertEqual(unchecked["scope_check"]["status"], "unavailable")
        self.assertNotIn("scope_check", embedded(unchecked["html_path"])["plan"])



if __name__ == "__main__":
    unittest.main()
