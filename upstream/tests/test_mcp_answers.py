# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How much two MCP tools answer a host agent.

A host agent reads every tool answer whole. For one small real project plan_capabilities with a
plan file still answered 15,866 characters (the inventory of 48 files, every entry small, and
lists that were small one by one), and audit_check_scope 39,387 with nothing to report: one row
for every import statement of every test file. The plan file and the audit itself are unchanged
(later tools read the first, baselines embed the second); the answers keep what a host acts on,
count the rest and name what they left out.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from nanolize import mcp_server, operations
from nanolize.capabilities import plan_capabilities
from nanolize.check_scope import inspect_check_scope

IMPORTS = "import collections\nimport functools\nimport itertools\nimport json\nimport os\nimport re\nimport sys\nimport unittest\n"


def size(value):
    return len(json.dumps(value, ensure_ascii=False))


class AuditAnswerTests(unittest.TestCase):
    """A project whose thirty test files each import eight modules of the standard library and one name of
    its own (``from core import run`` is two rows of the audit: the module and the name)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "retired.py").write_text("VALUE = 1\n" + "# optional code\n" * 40)
        (self.root / "tests").mkdir()
        checks = []
        for number in range(30):
            name = "tests/test_part_%02d.py" % number
            (self.root / name).write_text(IMPORTS + "from core import run\n\n\ndef test_run():\n    assert run(%d) == %d\n"
                                          % (number, 2 * number))
            checks.append({"name": "part-%02d" % number, "argv": [sys.executable, "-m", "pytest", "-q", name],
                           "capabilities": ["core"], "compare": "exit"})
        # One check imports the retired module without saying so, and one names no test at all.
        (self.root / "tests/test_mixed.py").write_text("import retired\nfrom core import run\n\n\ndef test_both():\n"
                                                       "    assert run(retired.VALUE) == 2\n")
        checks.append({"name": "mixed", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_mixed.py"],
                       "capabilities": ["core"], "compare": "exit"})
        checks.append({"name": "smoke", "argv": [sys.executable, "-c", "import core"], "capabilities": ["core"],
                       "compare": "exit"})
        self.manifest = {"schema_version": 1, "name": "Many tests", "goal": "Keep the computation", "capabilities": [
            {"id": "app", "label": "Application", "required": True},
            {"id": "core", "label": "Compute", "parent": "app", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Optional", "parent": "app", "paths": ["retired.py"]}], "checks": checks}
        self.plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.whole = inspect_check_scope(self.root, self.plan)

    def audit(self, **options):
        return mcp_server.audit_check_scope(str(self.root), plan=self.plan, **options)

    def test_the_audit_answers_its_issues_and_counts_and_not_a_row_for_every_import(self):
        rows = sum(len(check["imports"]) for check in self.whole["checks"])
        self.assertEqual(rows, 30 * 10 + 3)
        self.assertGreater(size(self.whole), 40000)  # what the tool answered before
        answer = self.audit()
        self.assertLess(size(answer), 2000)
        self.assertNotIn("checks", answer)
        self.assertEqual(answer["left_out"], ["checks"])
        self.assertEqual({key: answer[key] for key in ("schema_version", "operation", "status", "issues", "limitations")},
                         {key: self.whole[key] for key in ("schema_version", "operation", "status", "issues", "limitations")})
        self.assertEqual((answer["status"], [issue["code"] for issue in answer["issues"]]),
                         ("needs_review", ["check_scope_mapping_incomplete"]))
        self.assertEqual(answer["summary"], {"checks": 32, "inspected": 31, "not_inspected": 1, "invalid": 0, "test_nodes": 31,
                                             "imports": rows, "imports_of_retired_source": 1, "attention": 2})
        # By name: the check an issue names, then the one that was not inspected.
        self.assertEqual(answer["attention"], [
            {"name": "mixed", "status": "inspected", "issues": ["check_scope_mapping_incomplete"], "test_nodes": 1,
             "imports": 3, "retired_capabilities": ["extra"]},
            {"name": "smoke", "status": "not_inspected", "issues": [], "test_nodes": 0, "imports": 0, "retired_capabilities": []}])

    def test_an_audit_that_found_nothing_is_a_few_hundred_characters(self):
        self.manifest["checks"] = self.manifest["checks"][:30]
        self.plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        answer = self.audit()
        self.assertEqual((answer["status"], answer["issues"], answer["attention"], answer["summary"]["attention"]),
                         ("ready", [], [], 0))
        self.assertLess(size(answer), 800)

    def test_the_rows_of_one_check_come_back_when_the_host_names_it(self):
        answer = self.audit(check="part-07")
        (row,) = [check for check in self.whole["checks"] if check["name"] == "part-07"]
        self.assertEqual(answer["check"], row)
        self.assertEqual(len(row["imports"]), 10)
        default = self.audit()
        self.assertEqual({key: value for key, value in answer.items() if key != "check"}, default)  # beside the same answer
        with self.assertRaisesRegex(ToolError, "check names no check of this plan: part-99"):
            self.audit(check="part-99")

    def test_the_audit_names_at_most_twenty_checks_and_counts_the_others(self):
        self.manifest["checks"] = [{"name": "smoke-%02d" % number, "argv": [sys.executable, "-c", "import core"],
                                    "capabilities": ["core"], "compare": "exit"} for number in range(45)] + self.manifest["checks"][30:31]
        self.plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        answer = self.audit()
        self.assertEqual((len(answer["attention"]), answer["summary"]["attention"], answer["summary"]["not_inspected"]),
                         (mcp_server.AUDIT_ATTENTION, 46, 45))
        self.assertEqual(answer["attention"][0]["name"], "mixed")  # a check with an issue comes before those without
        self.assertLess(size(answer), 4000)

    def test_the_audit_stays_a_tool_that_only_reads(self):
        (tool,) = [item for item in operations.operation_catalog() if item["name"] == "audit_check_scope"]
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        self.assertEqual(sorted(tool["input_schema"]["properties"]), ["check", "path", "plan", "plan_path"])
        self.assertIn("check=", " ".join(tool["description"].split()))
        self.assertEqual(self.whole, inspect_check_scope(self.root, self.plan))  # the audit itself is what it was


class PlanAnswerTests(unittest.TestCase):
    """A project of two hundred modules, each a capability of its own."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.notes = base / "project", base / "notes"
        (self.root / "pkg").mkdir(parents=True)
        self.notes.mkdir()
        (self.root / "pkg" / "__init__.py").write_text("")
        capabilities = [{"id": "app", "label": "Application", "required": True, "paths": ["pkg/__init__.py"]}]
        for number in range(200):
            (self.root / "pkg" / ("module_%03d.py" % number)).write_text("def value_%03d():\n    return %d\n" % (number, number))
            capabilities.append({"id": "module-%03d" % number, "label": "Module %d" % number, "parent": "app",
                                 "paths": ["pkg/module_%03d.py" % number]})
        self.manifest = {"schema_version": 1, "name": "Many modules", "goal": "Keep every value", "capabilities": capabilities,
                         "checks": [{"name": "import", "argv": [sys.executable, "-c", "import pkg"], "capabilities": ["app"],
                                     "compare": "exit"}]}

    def answer(self):
        return mcp_server.plan_capabilities(str(self.root), manifest=self.manifest, scope_preset="all",
                                            plan_output=str(self.notes / "plan.json"))

    def test_a_plan_of_two_hundred_files_is_answered_within_a_few_thousand_characters(self):
        whole = plan_capabilities(self.root, self.manifest, scope_preset="all")
        self.assertEqual((len(whole["inventory"]), len(whole["selection"]["kept"])), (201, 201))
        # What stayed before, when a part's entries were measured one by one: every file of the inventory.
        short = lambda value: size(value) <= mcp_server.ANSWER_PART_BYTES
        before = {key: value if short(value) else {name: item for name, item in value.items() if short(item)}
                  for key, value in whole.items() if short(value) or isinstance(value, dict)}
        self.assertEqual(len(before["inventory"]), 201)
        self.assertGreater(size(before), 20000)
        answer = self.answer()
        # The plan's own part, and beside it the scope check's receipt, which is short while it has nothing to say:
        # the counts of each class, and, since no state directory was named here, the sentence that says the whole
        # report was written nowhere.
        self.assertLess(size({key: value for key, value in answer.items() if key != "scope_check"}), 8000)
        self.assertLess(size(answer["scope_check"]), 1200)
        self.assertIn("not_written", answer["scope_check"])
        for name in ("inventory", "capabilities", "manifest.capabilities", "selection.kept", "selection.retained_files",
                     "limitations"):
            self.assertIn(name, answer["left_out"])
        for name in answer["left_out"]:  # what is named as left out is not in the answer
            part, _, entry = name.partition(".")
            self.assertNotIn(entry or part, answer[part] if entry else answer)
        # What says how the planning went stays, and the file holds the whole plan.
        self.assertEqual((answer["status"], answer["manifest_sha256"], answer["selection"]["retained_percent"]),
                         (whole["status"], whole["manifest_sha256"], whole["selection"]["retained_percent"]))
        self.assertEqual(json.loads((self.notes / "plan.json").read_text()), whole)
        self.assertEqual(answer["plan_path"], str(self.notes / "plan.json"))

    def test_the_answer_counts_what_it_left_out(self):
        answer = self.answer()
        self.assertEqual(answer["summary"], {"capabilities": 201, "kept": 201, "removed": 0, "retained_files": 201,
                                             "inventory_files": 201, "checks": 1, "checks_needing_adaptation": 0,
                                             "retired_checks": 0, "unverified_capabilities": 200, "warnings": 0})
        # Two hundred modules have no check: the host is to add them, so their ids are in the answer.
        self.assertEqual(len(answer["unverified_capabilities"]), 200)

    def test_lists_that_ask_the_host_for_work_stay_while_they_are_short_and_are_always_counted(self):
        # Review: mixed checks, selected capabilities without a check and the planner's warnings are what a
        # plan asks its host to act on. Above 1,024 bytes they went like any list (three mixed checks are
        # enough), and nothing in the answer said how many there were.
        check = {"name": "mixed", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_mixed.py", "-k", "x" * 400],
                 "capabilities": ["app", "module-001"], "compare": "exit"}
        mixed = [{**check, "name": "mixed-%d" % number} for number in range(3)]
        uncovered = ["capability_number_%03d" % number for number in range(45)]
        warnings = ["Size measurement left out files that could not be decoded: " + ", ".join(
            "pkg/data/file_%02d.bin" % number for number in range(60))]
        plan = {"status": "ready", "warnings": warnings, "unverified_capabilities": uncovered,
                "checks": {"retained": [dict(check, name="kept-%d" % number) for number in range(4)],
                           "retired": [dict(check, name="gone-%d" % number) for number in range(5)], "needs_adaptation": mixed}}
        for part in (mixed, uncovered, warnings):
            self.assertGreater(size(part), mcp_server.ANSWER_COLLECTION_BYTES)
            self.assertLess(size(part), mcp_server.ANSWER_PART_BYTES)
        answer, left = mcp_server._brief(plan)
        self.assertEqual((answer["checks"], answer["unverified_capabilities"], answer["warnings"]),
                         ({"needs_adaptation": mixed}, uncovered, warnings))
        self.assertEqual(left, ["checks.retained", "checks.retired"])  # tables of the plan: read from its file
        counts = mcp_server._plan_counts(plan)
        self.assertEqual({key: counts[key] for key in ("checks_needing_adaptation", "retired_checks",
                                                        "unverified_capabilities", "warnings")},
                         {"checks_needing_adaptation": 3, "retired_checks": 5, "unverified_capabilities": 45, "warnings": 1})
        # Longer than a part may be, such a list goes too, by name, and the count still says what the file holds.
        many = {**plan, "unverified_capabilities": ["capability_number_%03d" % number for number in range(400)]}
        answer, left = mcp_server._brief(many)
        self.assertEqual(("unverified_capabilities" in answer, "unverified_capabilities" in left,
                          mcp_server._plan_counts(many)["unverified_capabilities"]), (False, True, 400))

    def test_a_work_list_within_its_own_limit_does_not_leave_with_its_part(self):
        # Second review: six mixed checks of 3,000 bytes fit a part's limit, but with one retained and one
        # retired check beside them the part as a whole did not, and all of it left the answer.
        check = {"name": "mixed", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_mixed.py", "-k", "x" * 400],
                 "capabilities": ["app", "module-001"], "compare": "exit"}
        checks = {"needs_adaptation": [dict(check, name="mixed-%d" % number) for number in range(6)],
                  "retained": [dict(check, name="kept")], "retired": [dict(check, name="gone")]}
        self.assertLess(size(checks["needs_adaptation"]), mcp_server.ANSWER_PART_BYTES)
        self.assertGreater(size(checks), mcp_server.ANSWER_PART_BYTES)
        answer, left = mcp_server._brief({"status": "ready", "checks": checks})
        self.assertEqual((answer["checks"], left), (checks, []))
        # A list longer than a part may be still goes, by name, and the rest of its part stays.
        checks["needs_adaptation"] = [dict(check, name="mixed-%d" % number) for number in range(9)]
        answer, left = mcp_server._brief({"status": "ready", "checks": checks})
        self.assertEqual((sorted(answer["checks"]), left), (["retained", "retired"], ["checks.needs_adaptation"]))

    def test_a_plan_names_the_files_whose_size_cannot_be_measured_before_any_review_is_started(self):
        # Field report (the issue's run of facebook/react): a file that is no text was a warning of the plan in
        # the measurement's words and was named as a reason only when the review was up and its Submit refused;
        # the correction (the manifest's carry) ended that review. The plan's answer says it, with the way out.
        self.assertNotIn("unmeasured_files", self.answer())
        (self.root / "weights.gguf").write_bytes(b"\x00\xff" * 600)
        (self.root / "table.npy").write_bytes(b"\x00\xfe" * 20)
        answer = mcp_server.plan_capabilities(str(self.root), manifest=self.manifest, scope_preset="all",
                                              plan_output=str(self.notes / "plan-2.json"))
        found = answer["unmeasured_files"]
        self.assertEqual((found["count"], found["bytes"], found["files"]),
                         (2, 1240, [{"path": "weights.gguf", "bytes": 1200}, {"path": "table.npy", "bytes": 40}]))
        self.assertIn("A Submit of a review of this plan is refused", found["consequence"])
        self.assertIn("carry list", " ".join(found["ways_out"]))
        # Beside the plan, like the scope check: the plan that later tools take holds no such field.
        self.assertNotIn("unmeasured_files", json.loads((self.notes / "plan-2.json").read_text()))
        self.assertIn("unmeasured_files", mcp_server.plan_capabilities.__doc__)
        # The way out it names: carried, the files are in every candidate as they are, and nothing is left to say.
        carried = mcp_server.plan_capabilities(str(self.root), manifest={**self.manifest, "carry": ["weights.gguf", "table.npy"]},
                                               scope_preset="all", plan_output=str(self.notes / "plan-3.json"))
        self.assertNotIn("unmeasured_files", carried)
        # A link to such a file says that it is one, and what clears it: the plan refuses to carry it, and with
        # the file it points at carried the answer still names it (review round2-a, W3).
        os.symlink("weights.gguf", self.root / "linked.gguf")
        both = {**self.manifest, "carry": ["weights.gguf", "table.npy"]}
        linked = mcp_server.plan_capabilities(str(self.root), manifest=both, scope_preset="all")["unmeasured_files"]
        self.assertEqual((linked["files"], len(linked["ways_out"])), ([{"path": "linked.gguf", "bytes": 1200, "link": True}], 3))
        self.assertIn("it is the owner's to replace by that file", linked["ways_out"][2])
        with self.assertRaisesRegex(Exception, "reached through a symbolic link cannot be carried\\): linked.gguf"):
            mcp_server.plan_capabilities(str(self.root), manifest={**self.manifest, "carry": [*both["carry"], "linked.gguf"]},
                                         scope_preset="all")
        self.assertIn("A file that is a symbolic link says link", mcp_server.plan_capabilities.__doc__)

    def test_a_plan_with_mixed_checks_names_them_in_its_answer(self):
        # Through the tool, on a real plan: by default only the required capability is selected, so a check
        # that also covers an optional module is mixed, and every module has no check of its own.
        long = "x" * 300
        self.manifest["checks"] += [{"name": "mixed-%d" % number, "argv": [sys.executable, "-c", "import pkg", long],
                                     "capabilities": ["app", "module-%03d" % number], "compare": "exit"} for number in range(3)]
        answer = mcp_server.plan_capabilities(str(self.root), manifest=self.manifest, plan_output=str(self.notes / "plan.json"))
        self.assertEqual([check["name"] for check in answer["checks"]["needs_adaptation"]], ["mixed-0", "mixed-1", "mixed-2"])
        self.assertGreater(size(answer["checks"]["needs_adaptation"]), mcp_server.ANSWER_COLLECTION_BYTES)
        self.assertEqual((answer["summary"]["checks_needing_adaptation"], answer["summary"]["retired_checks"],
                          answer["summary"]["checks"]), (3, 0, 4))
        self.assertLess(size(answer), 8000)

    def test_an_answer_that_left_parts_out_is_still_no_plan_to_pass_on(self):
        with self.assertRaisesRegex(ToolError, "left parts out"):
            mcp_server.audit_check_scope(str(self.root), plan=self.answer())

    def test_a_collection_is_kept_or_left_out_whole_and_at_a_quarter_of_a_parts_size(self):
        short, long = ["id-%03d" % number for number in range(100)], ["id-%03d" % number for number in range(120)]
        self.assertLessEqual(size(short), mcp_server.ANSWER_COLLECTION_BYTES)
        self.assertGreater(size(long), mcp_server.ANSWER_COLLECTION_BYTES)
        files = {"file_%02d.py" % number: {"lines": number, "sha256": "0" * 64} for number in range(20)}
        text = "x" * 3000  # one long value is not a collection: a part's own limit applies
        plan = {"status": "ready", "kept": short, "removed": long, "inventory": files, "goal": text,
                "selection": {"kept": short, "retained_files": long, "reason": text, "source_tokens": 10},
                "few": {"a": {"n": 1}, "b": {"n": 2}}}
        answer, left = mcp_server._brief(plan)
        self.assertEqual(left, ["removed", "inventory", "selection.retained_files"])
        self.assertEqual(answer, {"status": "ready", "kept": short, "goal": text, "few": plan["few"],
                                  "selection": {"kept": short, "reason": text, "source_tokens": 10}})
        self.assertGreater(size(files), mcp_server.ANSWER_COLLECTION_BYTES)  # every entry small: kept whole before

    def test_an_object_part_that_is_still_long_without_its_long_entries_is_left_out_whole(self):
        entry = "x" * 1500
        plan = {"status": "ready", "measurement": {"first": entry, "second": entry, "third": entry, "table": ["y" * 2000]}}
        answer, left = mcp_server._brief(plan)
        self.assertEqual((answer, left), ({"status": "ready"}, ["measurement"]))
        answer, left = mcp_server._brief({"status": "ready", "measurement": {"first": entry, "table": ["y" * 2000]}})
        self.assertEqual((answer, left), ({"status": "ready", "measurement": {"first": entry}}, ["measurement.table"]))


class UnexpectedFailureTests(unittest.TestCase):
    def test_a_failure_no_tool_expects_is_said_as_a_fault_with_its_kind_and_place_and_not_its_words(self):
        # A KeyError inside the start of a review reached the host as a tool's error without a word: it
        # could not tell a fault of nanolize from one of its own call. Through the tool itself. The host
        # gets the kind of the failure and where it was raised, not its words (a key can be a path or a
        # value of a record), and the library logs what is raised as a crash with its traceback.
        from nanolize import execution_server

        def faulty(*args, **kwargs):
            return {}["/state/of/an/owner/secret"]
        with patch.object(execution_server, "start_execution_review", faulty):
            with self.assertRaises(UnexpectedToolError) as raised:
                mcp_server.start_execution_review("project", "manifest.json", "state")
        self.assertRegex(str(raised.exception), r"^Unexpected failure inside nanolize \(a fault of nanolize, not of the "
                                                r"call\): KeyError \(at test_mcp_answers\.py line \d+, in faulty\)$")
        self.assertIsInstance(raised.exception.__cause__, KeyError)  # what the server's log holds
        # A sentence in a KeyError that nanolize's own code did not raise is no refusal of nanolize's either.
        with self.assertRaisesRegex(UnexpectedToolError, r"KeyError \(at test_mcp_answers\.py line \d+, in sentence\)$"):
            def sentence():
                raise KeyError("No such thing here")
            mcp_server._invoke(sentence)
        # What a tool expects is said as it was.
        with patch.object(execution_server, "start_execution_review", side_effect=ValueError("no such project")):
            with self.assertRaisesRegex(ToolError, r"^ValueError: no such project$") as refused:
                mcp_server.start_execution_review("project", "manifest.json", "state")
        self.assertNotIsInstance(refused.exception, UnexpectedToolError)

    def test_a_refusal_nanolize_raises_as_a_key_error_is_said_as_a_refusal(self):
        # A job nobody knows is refused with a KeyError that holds a sentence: that is no fault of nanolize.
        from types import SimpleNamespace
        from nanolize.execution import ExecutionController
        with tempfile.TemporaryDirectory() as state:
            with self.assertRaisesRegex(ToolError, r"^KeyError: Unknown job ID$") as refused:
                mcp_server._invoke(ExecutionController._status, SimpleNamespace(state_root=Path(state)), "0" * 32)
        self.assertNotIsInstance(refused.exception, UnexpectedToolError)


if __name__ == "__main__":
    unittest.main()
