# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's messages to a controller job: diagnostics bound to failed evidence that never resolve
it, evidence the controller's questions cite, the owner revision, and the controller branches'
names (control*, controller_* MCP tools) for the same commands."""
from contextlib import redirect_stdout
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp.server.mcpserver.exceptions import ToolError

import test_job_history as history_tests
import test_job_tools as tools
from nanolize import cli, execution, job_debug, mcp_server
from nanolize.job_tools import JOURNAL, catalog, context_providers, invoke, ledger, manage, read_state

ENTRY = {"summary": "A present false value is replaced by the default."}


class OwnerTests(unittest.TestCase):
    """The memory tests' bare controller job (real ledger artifacts), with its configuration saved."""

    CHECKS = tools.MemoryTests.CHECKS
    observe = tools.MemoryTests.observe
    author = tools.MemoryTests.author
    compare = tools.MemoryTests.compare
    views = tools.MemoryTests.views
    state = history_tests.FeedbackHistoryTests.state

    def setUp(self):
        tools.MemoryTests.setUp(self)
        (self.job / "config.json").write_text(json.dumps(self.config))
        files = tempfile.TemporaryDirectory(prefix="nanolize-owner-files-")
        self.addCleanup(files.cleanup)
        self.files = Path(files.name)

    def ids(self, current):
        """Issue ids by their check alias."""
        return {item["current_obligation_id"]: item["id"] for item in self.views(current)["issues"]}

    def call(self, tool, **params):
        return invoke(self.config, tool, params)

    def cli(self, *args, status=0):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main([*args, "--json"]), status, output.getvalue())
        return json.loads(output.getvalue())

    def document(self, name, value):
        path = self.files / name
        path.write_text(json.dumps(value))
        return str(path)

    def test_diagnostics_are_bound_to_failed_evidence_and_never_resolve_it(self):
        self.observe(1, a=False, b=False, c=False)  # checks-1
        self.author(2)  # agent-2
        self.observe(2, a=False, b=True, c=False)  # checks-3
        ids = self.ids(2)
        a, b, c = (ids["candidate-check-%d" % n] for n in (1, 2, 3))
        before = self.views(2)
        unrelated = self.views(2, issue_ids=[a])["repair_context"]
        self.assertNotIn(c, [item["id"] for item in unrelated["issues"]])  # another capability
        self.assertEqual(unrelated["diagnostic_groups"], [])
        earlier = manage.record_diagnostics(self.job, "checks-1", [{"issue_id": b, "summary": "Off by one."}])
        cause = "The lookup tests truthiness instead of presence."
        current = manage.record_diagnostics(self.job, "checks-3", [
            {"issue_id": a, **ENTRY, "module": "lookup", "cause": cause, "expected": "False", "actual": "None"},
            {"issue_id": c, "summary": "The extra path drops false values too.", "module": "lookup", "cause": cause}],
            expected_revision="initial")
        self.assertEqual({key: current[key] for key in ("diagnostics_id", "evidence_id", "candidate", "commit")},
                         {"diagnostics_id": "diagnostics-2", "evidence_id": "checks-3", "candidate": "candidate-2",
                          "commit": "%040d" % 2})  # where the ledger says the evidence was observed
        # The owner's, never a tool of any set (catalog() lists every registered version).
        self.assertNotIn("record_diagnostics", {item["name"] for item in catalog()})

        views = self.views(2)
        # Diagnostics change no status, count or observation: without them the views are the same.
        def plain(issues):
            return [{key: value for key, value in issue.items() if key != "diagnostics"} for issue in issues]
        self.assertEqual(plain(views["issues"]), plain(before["issues"]))
        self.assertEqual(plain(views["handoff"]["issues"]), plain(before["handoff"]["issues"]))
        self.assertEqual(views["handoff"]["issue_counts"], before["handoff"]["issue_counts"])
        handoff = {item["id"]: item for item in views["handoff"]["issues"]}
        self.assertEqual(handoff[a]["status"], "unresolved")
        self.assertEqual(handoff[a]["diagnostics"], [{
            "issue_id": a, **ENTRY, "module": "lookup", "cause": cause, "expected": "False", "actual": "None",
            "evidence_id": "checks-3", "candidate": "candidate-2", "recorded_at": current["recorded_at"],
            "applies_to_current_draft": True}])
        # b's failure was explained on candidate 1; b passed on this one and stays resolved.
        self.assertEqual((handoff[b]["status"], handoff[b]["diagnostics"][0]["candidate"],
                          handoff[b]["diagnostics"][0]["applies_to_current_draft"]),
                         ("verified_resolved", "candidate-1", False))
        self.assertEqual(handoff[b]["diagnostics"][0]["recorded_at"], earlier["recorded_at"])

        # The repair context: c is related through the module the owner diagnosed; one group per cause.
        context = self.views(2, issue_ids=[a])["repair_context"]
        self.assertEqual(context["target_issue_ids"], [a])
        self.assertEqual({item["id"] for item in context["issues"]}, {a, b, c})
        self.assertEqual(context["diagnostic_groups"], [{
            "module": "lookup", "owner_reported_cause": cause, "issue_ids": [a, c], "evidence_ids": ["checks-3"],
            # Which code each explanation describes: a group built from earlier code says so.
            "provenance": [{"evidence_id": "checks-3", "candidate": "candidate-2", "applies_to_current_draft": True}]}])

        changed = {item["id"]: item for item in self.views(2, drafts_match=False)["handoff"]["issues"]}
        self.assertEqual((changed[a]["status"], changed[a]["diagnostics"][0]["applies_to_current_draft"]),
                         ("awaiting_retest", False))
        # A later candidate passes: the diagnostic stays with its evidence and no longer applies.
        self.author(3)
        self.observe(3, a=True, b=True, c=True)
        later = {item["id"]: item for item in self.views(3)["issues"]}
        self.assertEqual(later[a]["status"], "verified_resolved")
        self.assertEqual([(item["candidate"], item["applies_to_current_draft"]) for item in later[a]["diagnostics"]],
                         [("candidate-2", False)])
        with patch("nanolize.job_tools.read_state", return_value=self.state(3)):
            page = self.call("get_feedback_history", issue_ids=[a])
        self.assertEqual(page["items"][0]["diagnostics"], later[a]["diagnostics"])

    def test_only_well_formed_diagnostics_of_issues_that_failed_there_are_recorded(self):
        self.observe(1, a=False, b=False)  # checks-1
        self.author(2)  # agent-2
        self.observe(2, a=False, b=True)  # checks-3
        ids = self.ids(2)
        a, b = ids["candidate-check-1"], ids["candidate-check-2"]
        valid = {"issue_id": a, **ENTRY}
        for evidence, diagnostics in (
                ("checks-3", [{**valid, "stdout": "RAW OUTPUT"}]),  # an unknown key
                ("checks-3", [{"issue_id": a}]),  # no summary
                ("checks-3", [{**valid, "cause": " \n"}]),  # empty text
                ("checks-3", [{**valid, "expected": "x" * 4001}]),
                ("checks-3", [{**valid, "module": 7}]),
                ("checks-3", []), ("checks-3", [valid] * 101), ("checks-3", {"diagnostics": [valid]}),
                ("checks-3", [valid, {**valid, "summary": "Another explanation"}]),  # one issue twice
                ("checks-3", [{**valid, "issue_id": "checks-" + "0" * 64}]),  # no such issue
                ("checks-3", [{**valid, "issue_id": "candidate-check-1"}]),  # an alias is no issue id
                ("checks-3", [valid, {**valid, "issue_id": b}]),  # b passed in this evidence
                ("agent-2", [valid]),  # an author receipt observes no checks
                ("checks-9", [valid])):  # not in the ledger
            with self.subTest(evidence=evidence, diagnostics=str(diagnostics)[:100]):
                with self.assertRaises(ValueError):
                    manage.record_diagnostics(self.job, evidence, diagnostics)
        self.assertFalse((self.job / manage.DIAGNOSTICS).exists())
        first = manage.record_diagnostics(self.job, "checks-3", [valid])
        again = manage.record_diagnostics(self.job, "checks-3", [{**valid, "summary": " " + ENTRY["summary"] + "\n"}])
        self.assertEqual(again, first)  # the same entries for the same evidence: the existing record
        self.assertEqual(first["diagnostics"][0], valid)
        # b failed in checks-1, so it can be explained there.
        other = manage.record_diagnostics(self.job, "checks-1", [{**valid, "issue_id": b}])
        self.assertEqual(other["diagnostics_id"], "diagnostics-2")
        self.assertEqual(list(manage.recorded_diagnostics(self.job)), ["diagnostics-1", "diagnostics-2"])
        self.assertEqual(job_debug.describe(self.job)["diagnostics"], [
            {"diagnostics_id": "diagnostics-1", "evidence_id": "checks-3", "issue_ids": [a]},
            {"diagnostics_id": "diagnostics-2", "evidence_id": "checks-1", "issue_ids": [b]}])
        # A damaged line inside a controller job's journal is changed evidence, never a line to skip.
        journal = self.job / JOURNAL
        lines = journal.read_bytes().splitlines(keepends=True)
        journal.write_bytes(b"".join([lines[0][:-9] + b"\n", *lines[1:]]))
        with self.assertRaises(execution.CheckpointInvalid):
            manage.record_diagnostics(self.job, "checks-3", [{**valid, "summary": "Another explanation."}])

    def test_a_comparison_is_explained_only_where_it_failed(self):
        self.compare(1, {"status": "failed", "exit_code": 1})  # verification-1
        self.compare(1, {"status": "timed_out", "exit_code": None}, "unverified")  # verification-2: no verdict
        diagnostics = [{"issue_id": self.ids(1)["check-1"], **ENTRY}]
        recorded = manage.record_diagnostics(self.job, "verification-1", diagnostics)
        self.assertEqual((recorded["evidence_id"], recorded["candidate"]), ("verification-1", "candidate-1"))
        with self.assertRaisesRegex(ValueError, "these did not"):
            manage.record_diagnostics(self.job, "verification-2", diagnostics)

    def test_owner_writes_are_refused_for_another_owner_revision(self):
        self.observe(1, a=False)
        diagnostic = [{"issue_id": self.ids(1)["candidate-check-1"], **ENTRY}]
        self.call("request_clarification", question="Is a false value present?")
        for stale in ("revision-2", "", "INITIAL"):
            with self.assertRaisesRegex(execution.IdempotencyConflict, "owner revision is initial"):
                manage.record_diagnostics(self.job, "checks-1", diagnostic, stale)
            with self.assertRaisesRegex(execution.IdempotencyConflict, "owner revision is initial"):
                manage.answer_clarification(self.job, "clarification-1", "Yes.", stale)
        self.assertFalse((self.job / manage.DIAGNOSTICS).exists())
        self.assertIsNone(manage._clarifications(self.job)["clarification-1"]["answer"])
        self.assertEqual(manage.record_diagnostics(self.job, "checks-1", diagnostic, "initial"),
                         manage.record_diagnostics(self.job, "checks-1", diagnostic))  # None: not checked
        self.assertEqual(manage.answer_clarification(self.job, "clarification-1", "Yes.", "initial")["answer"], "Yes.")
        self.assertEqual(ledger.owner_revision(self.job), "initial")

    def test_questions_cite_evidence_on_record_and_the_same_question_is_asked_once(self):
        self.observe(1, a=False)  # checks-1
        self.author(2)  # agent-2
        recorded = self.call("record_unknown", question="Is zero a value?", evidence=["checks-1", "agent-2", "checks-1"])
        asked = self.call("request_clarification", question="Is a false value present?", evidence=["checks-1"])
        again = self.call("request_clarification", question="Is a FALSE value present?", evidence=["agent-2"])
        self.assertEqual((recorded["unknown_id"], asked["request_id"], again["request_id"]),
                         ("unknown-1", "clarification-1", "clarification-1"))
        unknowns, requests = (json.loads((self.job / name).read_text()) for name in (manage.FILE, manage.CLARIFICATIONS))
        self.assertEqual(unknowns["unknown-1"]["evidence"], ["checks-1", "agent-2"])
        self.assertEqual(list(requests), ["clarification-1"])  # evidence is not part of the question
        self.assertEqual(requests["clarification-1"]["evidence"], ["checks-1", "agent-2"])
        before = [(self.job / name).read_bytes() for name in (manage.FILE, manage.CLARIFICATIONS)]
        for tool, question in (("record_unknown", "Is one a value?"), ("request_clarification", "Is one a value?")):
            refused = self.call(tool, question=question, evidence=["checks-1", "checks-9"])
            self.assertEqual(refused["outcome"], "blocked")
            self.assertIn("checks-9", refused["reason"])
            with self.assertRaises(ValueError):  # the parameter schema, before anything runs
                self.call(tool, question=question, evidence=["checks-1"] * 51)
        self.assertEqual([(self.job / name).read_bytes() for name in (manage.FILE, manage.CLARIFICATIONS)], before)
        # The controller's context and the owner's job-state show what the questions cite.
        providers, state = context_providers(), read_state(self.config)
        self.assertEqual(providers["unknowns"](state)["unknown-1"]["evidence"], ["checks-1", "agent-2"])
        self.assertEqual(providers["clarifications"](state)["clarification-1"]["evidence"], ["checks-1", "agent-2"])
        described = job_debug.describe(self.job)
        self.assertEqual((described["unknowns"][0]["evidence"], described["clarifications"][0]["evidence"]),
                         (["checks-1", "agent-2"], ["checks-1", "agent-2"]))

    def test_questions_about_capabilities_outside_the_selection_are_refused(self):
        for tool in ("record_unknown", "request_clarification"):
            refused = self.call(tool, question="Is zero a value?", capabilities=["core", "nope"])
            self.assertEqual(refused, {"outcome": "blocked", "reason": "capabilities outside the selection: nope"})
        self.assertFalse((self.job / manage.FILE).exists() or (self.job / manage.CLARIFICATIONS).exists())
        self.assertEqual(self.call("record_unknown", question="Is zero a value?", capabilities=["extra", "core"]),
                         {"outcome": "recorded", "unknown_id": "unknown-1", "status": "open"})
        self.assertEqual(manage.unknowns(read_state(self.config))["unknown-1"]["capabilities"], ["core", "extra"])

    def test_a_round_is_shown_a_bounded_number_of_questions_the_open_ones_first_and_how_many_exist(self):
        self.assertEqual(manage.SHOWN, 50)
        for number in range(1, 13):  # twelve of each: as text, the ids sort 1, 10, 11, 12, 2, ...
            self.call("record_unknown", question="Unknown %d?" % number)
            self.call("request_clarification", question="Question %d?" % number)
        for number in (3, 11, 12):  # the latest are settled; 1 and 2 stay open
            self.call("record_unknown", question="Unknown %d?" % number, unknown_id="unknown-%d" % number, status="resolved")
            manage.answer_clarification(self.job, "clarification-%d" % number, "Yes.")
        providers, state = context_providers(), read_state(self.config)
        with patch.object(manage, "SHOWN", 10):
            unknowns, asked = providers["unknowns"](state), providers["clarifications"](state)
            self.assertEqual(providers["question_counts"](state), {"unknowns": 12, "clarifications": 12})
        # Every open one, then the latest settled one, in the order they were recorded.
        self.assertEqual(list(unknowns), ["unknown-%d" % number for number in (1, 2, 4, 5, 6, 7, 8, 9, 10, 12)])
        self.assertEqual(list(asked), ["clarification-%d" % number for number in (1, 2, 4, 5, 6, 7, 8, 9, 10, 12)])
        self.assertEqual((unknowns["unknown-12"]["status"], asked["clarification-12"]["answer"]), ("resolved", "Yes."))
        self.assertEqual(len(providers["unknowns"](state)), 12)  # fewer than the bound: all of them

    def test_diagnose_has_the_same_core_under_every_name(self):
        self.observe(1, a=False)
        diagnostics = [{"issue_id": self.ids(1)["candidate-check-1"], **ENTRY}]
        document = self.document("diagnostics.json", {"diagnostics": diagnostics})
        job = str(self.job)
        results = [
            self.cli("job-diagnose", job, "--evidence-id", "checks-1", "--diagnostics", document),
            self.cli("control-diagnose", job, "--evidence-id", "checks-1", "--diagnostics", document,
                     "--expected-revision", "initial"),
            self.cli("control-diagnose", job, "--evidence-id", "checks-1", "--diagnostics", document,
                     "--expected-revision", "initial", "--allow-execution"),
            mcp_server.job_operation(job, "diagnose", params={"evidence_id": "checks-1", "diagnostics": diagnostics,
                                                              "expected_revision": "initial"})]
        self.assertEqual(results, [results[0]] * 4)
        self.assertEqual(list(manage.recorded_diagnostics(self.job)), ["diagnostics-1"])
        stale = self.cli("job-diagnose", job, "--evidence-id", "checks-1", "--diagnostics", document,
                         "--expected-revision", "revision-2", status=2)
        self.assertIn("owner revision is initial", stale["message"])
        wrapped = self.document("wrapped.json", {"diagnostics": diagnostics, "approved": True})
        self.assertIn("exactly one field", self.cli("control-diagnose", job, "--evidence-id", "checks-1", "--diagnostics",
                                                    wrapped, "--expected-revision", "initial", status=2)["message"])
        with self.assertRaisesRegex(ToolError, "owner revision is initial"):
            mcp_server.job_operation(job, "diagnose", params={"evidence_id": "checks-1", "diagnostics": diagnostics,
                                                              "expected_revision": "revision-2"})
        with self.assertRaisesRegex(ToolError, "checks, verification or installation"):
            mcp_server.job_operation(job, "diagnose", params={"evidence_id": "checks-9", "diagnostics": diagnostics})
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["control-diagnose", job, "--evidence-id", "checks-1", "--diagnostics", document])  # no revision
        self.assertEqual(list(manage.recorded_diagnostics(self.job)), ["diagnostics-1"])

    def test_answers_have_the_same_core_under_every_name(self):
        self.call("request_clarification", question="Is a false value present?")
        job, text = str(self.job), "Yes: a present value is returned even when it is false."
        document = self.document("answer.json", {"answer": text})
        results = [
            self.cli("job-answer", job, "clarification-1", "--answer", text),
            self.cli("control-answer", job, "--request-id", "clarification-1", "--answer", document,
                     "--expected-revision", "initial", "--allow-execution"),
            mcp_server.job_operation(job, "answer", params={"request_id": "clarification-1", "answer": text,
                                                            "expected_revision": "initial"})]
        self.assertEqual(results, [results[0]] * 3)  # answering again with the same text returns the answer
        self.assertEqual(results[0]["answer"], text)
        other = self.document("other.json", {"answer": "No."})
        self.assertIn("different answer", self.cli("control-answer", job, "--request-id", "clarification-1",
                                                   "--answer", other, "--expected-revision", "initial",
                                                   status=2)["message"])
        for command in (["job-answer", job, "clarification-1", "--answer", text],
                        ["control-answer", job, "--request-id", "clarification-1", "--answer", document]):
            stale = self.cli(*command, "--expected-revision", "revision-2", status=2)
            self.assertEqual(stale["error"], "IdempotencyConflict")
            self.assertIn("owner revision is initial", stale["message"])
        with self.assertRaisesRegex(ToolError, "owner revision is initial"):
            mcp_server.job_operation(job, "answer", params={"request_id": "clarification-1", "answer": text,
                                                            "expected_revision": "revision-2"})
        self.assertEqual(manage._clarifications(self.job)["clarification-1"]["answer"], text)
        # An answer is text, never another value written out as text.
        self.call("request_clarification", question="Is zero a value?")
        with self.assertRaisesRegex(ValueError, "1 to 4000 characters"):
            manage.answer_clarification(self.job, "clarification-2", {"text": "Yes"})
        shaped = self.document("object.json", {"answer": {"text": "Yes"}})
        refused = self.cli("control-answer", job, "--request-id", "clarification-2", "--answer", shaped,
                           "--expected-revision", "initial", status=2)
        self.assertIn("1 to 4000 characters", refused["message"])
        self.assertIsNone(manage._clarifications(self.job)["clarification-2"]["answer"])

    def test_owner_writes_go_to_the_job_a_path_resolves_to(self):
        self.observe(1, a=False)
        self.call("request_clarification", question="Is a false value present?")
        diagnostics = [{"issue_id": self.ids(1)["candidate-check-1"], **ENTRY}]
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.files)
        with patch.dict(os.environ, {"HOME": str(self.job.parent)}):  # "~/job", as an MCP client may pass it
            job_debug.answer("~/" + self.job.name, "clarification-1", "Yes.")
            job_debug.diagnose("~/" + self.job.name, "checks-1", diagnostics)
        self.assertEqual(list(self.files.iterdir()), [])
        self.assertEqual(manage._clarifications(self.job)["clarification-1"]["answer"], "Yes.")
        self.assertEqual(list(manage.recorded_diagnostics(self.job)), ["diagnostics-1"])

    def test_the_handoff_clips_diagnostic_texts_and_the_history_keeps_them_whole(self):
        from nanolize import controller_memory
        self.observe(1, a=False)
        long = "x" * manage.MAX_FIELD
        manage.record_diagnostics(self.job, "checks-1", [
            {"issue_id": self.ids(1)["candidate-check-1"], "summary": long, "cause": "Truthiness."}])
        views = self.views(1)
        shown, = views["handoff"]["issues"][0]["diagnostics"]
        self.assertEqual((len(shown["summary"]), shown["cause"], shown["clipped"]),
                         (controller_memory.CLIP, "Truthiness.", ["summary"]))
        with patch("nanolize.job_tools.read_state", return_value=self.state(1)):
            page = self.call("get_feedback_history")
        for whole in (views["repair_context"]["issues"][0]["diagnostics"][0], page["items"][0]["diagnostics"][0]):
            self.assertEqual((whole["summary"], "clipped" in whole), (long, False))

    def test_an_issue_carries_its_latest_diagnostics_and_counts_the_others(self):
        from nanolize import controller_memory
        self.observe(1, a=False)
        # Twelve: the file sorts the ids of its records as text, diagnostics-10 before diagnostics-2.
        issue, readings = self.ids(1)["candidate-check-1"], ["Reading %d." % n for n in range(12)]
        for summary in readings:  # separate records
            manage.record_diagnostics(self.job, "checks-1", [{"issue_id": issue, "summary": summary}])
        kept, shown = controller_memory.DIAGNOSTICS, self.views(1)["handoff"]["issues"][0]
        self.assertEqual(([item["summary"] for item in shown["diagnostics"]], shown["omitted_diagnostics"]),
                         (readings[-kept:], len(readings) - kept))

    def test_the_owner_reads_one_artifact_with_what_it_was_observed_on(self):
        self.observe(1, a=False)
        job = str(self.job)
        shown = self.cli("job-state", job, "--artifact", "checks-1")
        self.assertEqual((shown["artifact"]["id"], shown["artifact"]["candidate"], shown["content"]["all_passed"]),
                         ("checks-1", "candidate-1", False))
        self.assertEqual(mcp_server.job_state(job, artifact="checks-1"), shown)
        self.assertIn("No such artifact", self.cli("job-state", job, "--artifact", "checks-2", status=2)["message"])
        (self.job / "artifacts" / "checks-1.json").write_text("{}")  # changed evidence is never shown as evidence
        self.assertIn("artifact changed", self.cli("job-state", job, "--artifact", "checks-1", status=2)["message"])

    def test_the_other_names_are_command_line_aliases_only(self):
        # MCP tools are listed to every agent: a second name for job_state / job_operation would only cost context.
        for name in ("controller_state", "controller_operation", "answer_controller_clarification",
                     "record_controller_diagnostics"):
            self.assertFalse(hasattr(mcp_server, name), name)

    def test_control_is_job_state_or_job_call(self):
        job = str(self.job)
        self.observe(1, a=False)
        outputs = []
        for args in (["job-state", job], ["control", job]):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(cli.main(args), 0)
            outputs.append(output.getvalue())
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(mcp_server.job_state(job), json.loads(outputs[0]))
        params = self.document("params.json", {"name": "run_checks"})
        with patch.object(job_debug, "call", return_value={"outcome": "blocked", "reason": "r"}) as call:
            self.assertEqual(self.cli("job-call", job, "get_operation_history", "--params", params,
                                      "--allow-execution", status=1), {"outcome": "blocked", "reason": "r"})
            self.cli("control", job, "get_operation_history", "--arguments", params, "--allow-execution", status=1)
            mcp_server.job_operation(job, "call", "get_operation_history", {"name": "run_checks"}, allow_execution=True)
            self.cli("control", job, "get_run_state", status=1)
        self.assertEqual([(entry.args, entry.kwargs) for entry in call.call_args_list],
                         [((job, "get_operation_history", {"name": "run_checks"}), {"allow_execution": True})] * 3
                         + [((job, "get_run_state", None), {"allow_execution": False})])


if __name__ == "__main__":
    unittest.main()
