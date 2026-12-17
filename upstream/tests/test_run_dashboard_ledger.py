# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run page's view of a controller job's run ledger (run_dashboard._ledger): candidates instead of
attempt rounds, each controller round's calls, the state head, operations that have not ended and
what waits for the owner. A fixed job keeps no ledger and its page shows exactly what it showed.

The candidate and owner tests drive a real controller job with
job_tools.invoke, as job-call does; the round and operation tests write the journal lines with the
writers the controller loop and invoke use."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from types import SimpleNamespace

import test_job_background as background_job
import test_next_candidates as next_job
from nanolize import execution as ex
from nanolize import job_debug, run_dashboard as rd
from nanolize.job_tools import _append, begin_session, invoke, manage, read_journal
from nanolize.strategies import controller

CONTROLLER = {"strategy": {"name": "controller"}}


def view(job_dir, config, plan=None):
    """The ledger part of the page's progress record."""
    job_dir = Path(job_dir)
    return rd._ledger(job_dir, config, read_journal(job_dir), plan or {})


class LedgerCandidateTests(next_job.NextJob, unittest.TestCase):
    def selection(self, controller, percent=50):
        return {**super().selection(controller, percent), "excluded": []}

    def test_candidates_show_how_each_was_made_what_was_observed_on_it_and_the_selection(self):
        # A second retained check, so that naming check-1 alone is a screen.
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-c", "pass"]})
        self.start(max_attempts=4)
        bad = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        good = self.candidate("good util")
        # By name: without, a controller job's run_checks runs the owner's delivery checks alone (plan S7), and this
        # job has none.
        self.call("run_checks", check_names=["check-1", "check-2"])
        self.call("compare_behavior", check_names=["check-1"])  # a screen first,
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")  # then the full comparison
        self.call("check_installation")
        restored = self.call("restore_candidate", candidate_id=bad, reason="Back to compare")["candidate_id"]
        self.call("compare_behavior", check_names=["check-1"])  # only a screen of the restored one
        merged = self.call("merge_candidate_parts", reason="Good core, its helper", parts=[
            {"candidate_id": good, "paths": ["core.py", "util.py"]}])["candidate_id"]
        selected = self.call("select_candidate", candidate_id=good, reason="Every check passed on it")["candidate_id"]
        progress = rd._job_progress(self.job_dir, self.config)
        rows = {row["id"]: row for row in progress["ledger"]["candidates"]}
        self.assertEqual(list(rows), [bad, good, restored, merged, selected])
        self.assertEqual([rows[key]["made"]["by"] for key in rows], ["author", "author", "restore", "merge", "restore"])
        self.assertEqual((rows[bad]["made"]["mode"], rows[restored]["made"]["restored_from"], rows[selected]["made"]["restored_from"]),
                         ("initial", bad, good))
        self.assertEqual(rows[merged]["made"]["parts"], [{"id": good, "files": 2}])
        # What acceptance reads of each candidate's code decides its row: the newest full comparison of that code.
        self.assertEqual((rows[bad]["verification"]["scope"], rows[bad]["verification"]["checks"]["failed"], rows[bad]["accepted"]),
                         ("full", 1, False))
        self.assertEqual((rows[good]["verification"]["scope"], rows[good]["delivery_checks"], rows[good]["installation"],
                          rows[good]["accepted"]), ("full", "passed", "not_configured", True))
        # The restored candidate holds bad's files: the full comparison of them, observed on bad, is the one acceptance
        # reads (a screen never is), and the screen of its own made after it is named beside it (the coordinator's
        # decision on S11's first open question; before, the row showed its own screen alone).
        self.assertEqual((rows[restored]["verification"], rows[restored]["accepted"]), (rows[bad]["verification"], False))
        self.assertEqual(rows[restored]["reused_evidence"]["verification"]["candidate"], bad)
        self.assertEqual((rows[restored]["screen"]["scope"], rows[restored]["screen"]["checks"]["failed"]), ("targeted", 1))
        self.assertNotIn("screen", rows[good], "its screen came before its full comparison")
        # Nothing was observed on the merged candidate, which holds good's files: its row shows the evidence
        # observed on good, as the job's tools count it for those files, and names it (decision 26).
        self.assertEqual((rows[merged]["verification"], rows[merged]["accepted"]), (rows[good]["verification"], True))
        self.assertEqual({kind: item["candidate"] for kind, item in rows[merged]["reused_evidence"].items()},
                         {"verification": good, "checks": good, "installation": good})
        self.assertNotIn("reused_evidence", rows[good])
        self.assertEqual([key for key in rows if rows[key]["current"]], [selected])
        self.assertEqual([key for key in rows if rows[key]["selected"]], [selected])
        head = progress["ledger"]["head"]
        self.assertEqual((head["candidate"], head["selected"]), (selected, {"id": selected, "reason": "Every check passed on it"}))
        self.assertEqual({key: head[key] for key in ("contract", "owner_revision", "environment_revision")},
                         {"contract": "initial", "owner_revision": "initial", "environment_revision": 0})
        self.assertNotIn(str(self.base), json.dumps(progress["ledger"]))


    def test_a_comparison_too_large_to_read_keeps_its_place_and_its_scope_is_the_journals(self):
        # A comparison over the bound it is read with made the page's data fail. Now its row says that the record
        # is too large, with no count and no verdict, and which comparison counts for a candidate's code is still
        # decided: the journal's line says whether the call was a screen.
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-c", "pass"]})
        self.start(max_attempts=4)
        bad = self.candidate("bad")
        full = self.call("compare_behavior")
        good = self.candidate("good util")
        restored = self.call("restore_candidate", candidate_id=bad, reason="Back to compare")["candidate_id"]
        screen = self.call("compare_behavior", check_names=["check-1"])  # only a screen of the restored one
        self.assertEqual((full["scope"], screen["scope"]), ("full", "targeted"))
        read = {row["id"]: row for row in rd._job_progress(self.job_dir, self.config)["ledger"]["candidates"]}
        self.assertEqual((read[bad]["verification"]["checks"]["failed"], read[bad]["accepted"]), (1, False))
        large = lambda artifact: {"reason": "too_large", "bytes": (self.job_dir / "artifacts" / (artifact + ".json")).stat().st_size}
        with unittest.mock.patch.object(rd, "MAX_COMPARISON_BYTES", 100):
            rd._CACHE.clear()  # what the page made of each file's version, read whole a moment ago
            self.addCleanup(rd._CACHE.clear)
            progress = rd._job_progress(self.job_dir, self.config)
        rows = {row["id"]: row for row in progress["ledger"]["candidates"]}
        self.assertEqual(list(rows), list(read))
        unread = {"status": None, "scope": "full", "checks": {}, "unreadable": large(full["artifact"]), "accepted": None}
        self.assertEqual((rows[bad]["verification"], rows[bad]["accepted"]), (unread, None))
        # The restored candidate holds bad's files: the full comparison observed on bad counts for it, not its own
        # newer screen, which is named beside it. Neither record was read; the journal told the two apart.
        self.assertEqual((rows[restored]["verification"], rows[restored]["reused_evidence"]["verification"]["candidate"]), (unread, bad))
        self.assertEqual(rows[restored]["screen"], {"status": None, "scope": "targeted", "checks": {},
                                                    "unreadable": large(screen["artifact"])})
        self.assertIsNone(rows[good]["verification"])  # nothing was compared on it: no record, and no marker
        self.assertEqual({key: value for key, value in rows[good].items() if key != "current"},
                         {key: value for key, value in read[good].items() if key != "current"})


class WorkspaceCandidateTests(next_job.NextJob, unittest.TestCase):
    def test_a_workspace_candidate_names_its_workspace(self):
        self.start(max_attempts=3)
        workspace = self.call("create_implementation_workspace", reason="An independent attempt")["workspace_id"]
        self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "good"}])
        saved = self.call("save_workspace_candidate", workspace_id=workspace, reason="Its drafts")
        [row] = view(self.job_dir, self.config)["candidates"]
        self.assertEqual((row["id"], row["made"]["by"], row["made"]["mode"], row["made"]["workspaces"], row["current"]),
                         (saved["candidate_id"], "workspace", "initial", [{"id": workspace, "files": 1}], False))


class OwnerWaitTests(next_job.NextJob, unittest.TestCase):
    def test_unanswered_questions_and_revision_requests_not_yet_authorized_wait_for_the_owner(self):
        self.start(max_attempts=2)
        self.call("request_clarification", question="Is a missing key an error?")
        revision = {"reason": "Observe the helper too", "checks": [{"name": "helper-check", "capabilities": ["core"],
                                                                     "compare": "exit", "argv": [sys.executable, "-c", "pass"]}]}
        requested = self.call("request_revision", revision=revision)
        self.assertEqual(requested["outcome"], "requested", requested)
        ledger = view(self.job_dir, self.config)
        self.assertEqual(ledger["questions"], [{"id": "clarification-1", "question": "Is a missing key an error?", "waiting": False}])
        self.assertEqual(ledger["revisions"], [{"id": requested["request_id"], "waiting": False, "reason": "Observe the helper too"}])
        manage.answer_clarification(self.job_dir, "clarification-1", "No: the default is returned.")
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))  # as the worker settles a hold
        granted = job_debug.authorize(self.job_dir, revision, request_id=requested["request_id"], allow_execution=True)
        ledger = view(self.job_dir, self.config)
        self.assertEqual((ledger["questions"], ledger["revisions"]), ([], []))
        self.assertEqual({key: ledger["head"][key] for key in ("contract", "requirements_contract", "owner_revision",
                                                                "environment_revision", "original_environment_revision")},
                         {"contract": granted["contract"], "requirements_contract": granted["contract"],
                          "owner_revision": granted["owner_revision"], "environment_revision": 1,
                          "original_environment_revision": 1})


class RoundAndOperationTests(unittest.TestCase):
    """Journal lines as the controller loop and invoke write them, on an otherwise empty job."""

    def setUp(self):
        self.job_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.job_dir)
        begin_session(self.job_dir, "test")
        self.state = SimpleNamespace(job_dir=self.job_dir, session=1)

    def round(self, number, outcome, calls, default, dropped=(), advice=None):
        controller._record(self.job_dir, self.state, {"round": number, "default": default, "outcome": outcome,
                                                      "calls": calls, "dropped": list(dropped),
                                                      **({"advice": advice} if advice else {})})

    def ran(self, number, index, tool, status="ok"):
        _append(self.job_dir, {"kind": "op", "session": 1, "tool": tool, "caller": controller.CALLER, "params": {},
                               "started_at": "t", "status": status, "outcome": status, "result": {},
                               "ref": {"round": number, "index": index}})

    def started(self, tool, session=1, ref=None, **extra):
        """A start line, as invoke writes it before the tool runs (this process runs it)."""
        from nanolize.job_tools import _process
        _append(self.job_dir, {"kind": "start", "op": {"kind": "op", "session": session, "tool": tool,
                                                         "caller": controller.CALLER if ref else "owner", "params": {},
                                                         "started_at": "t", **({"ref": ref} if ref else {}), **extra},
                               "process": _process()})

    def test_each_round_lists_its_calls_with_their_receipts_and_whether_it_took_the_advice(self):
        self.round(1, "applied", [{"tool": "run_agent", "params": {}}, {"tool": "save_candidate", "params": {}},
                                  {"tool": "compare_behavior", "params": {}}], "run_agent",
                   advice={"action": "behavior_repair", "reason": "retrying_failed_checks"})
        self.ran(1, 0, "run_agent")
        self.ran(1, 1, "save_candidate", "blocked")
        controller._receipt(self.state, 1, 2, {"tool": "compare_behavior"}, "skipped", "after a blocked call")
        self.round(2, "applied", [{"tool": "restore_candidate", "params": {}}, {"tool": "compare_behavior", "params": {}}],
                   "run_agent")
        self.ran(2, 0, "restore_candidate")
        self.started("compare_behavior", ref={"round": 2, "index": 1})
        self.round(3, "invalid", [], "compare_behavior", dropped=[{"tool": "no_such_tool", "status": "invalid",
                                                                   "reason": "unknown tool"}])
        controller._receipt(self.state, 3, 0, {"tool": "no_such_tool"}, "invalid", "unknown tool")
        rounds = view(self.job_dir, CONTROLLER)["rounds"]
        self.assertEqual([[(call["tool"], call["status"]) for call in item["calls"]] for item in rounds],
                         [[("run_agent", "ok"), ("save_candidate", "blocked"), ("compare_behavior", "skipped")],
                          [("restore_candidate", "ok"), ("compare_behavior", "running")], [("no_such_tool", "invalid")]])
        self.assertEqual([(item["round"], item["outcome"], item["advice"], item["followed"]) for item in rounds],
                         [(1, "applied", "behavior_repair", True), (2, "applied", "run_agent", False),
                          (3, "invalid", "compare_behavior", None)])

    def test_a_chosen_call_has_no_receipt_until_it_runs(self):
        self.round(1, "applied", [{"tool": "run_checks", "params": {}}, {"tool": "compare_behavior", "params": {}}], "run_checks")
        self.ran(1, 0, "run_checks")
        [item] = view(self.job_dir, CONTROLLER)["rounds"]
        self.assertEqual([call["status"] for call in item["calls"]], ["ok", "pending"])

    def test_operations_that_started_and_did_not_end_are_listed_with_background_ones_marked(self):
        self.round(1, "applied", [{"tool": "run_workspace_agents", "params": {}, "background": True}], "run_agent")
        self.started("run_agent")  # ended: its op line follows
        _append(self.job_dir, {"kind": "op", "session": 1, "tool": "run_agent", "caller": "owner", "params": {},
                               "started_at": "t", "status": "ok", "outcome": "completed", "result": {}, "id": "op-3"})
        self.started("run_workspace_agents", ref={"round": 1, "index": 0})  # chosen to run in the background
        self.started("compare_behavior", background=True)  # an owner's background call
        self.assertEqual([(op["tool"], op["status"], op["background"]) for op in view(self.job_dir, CONTROLLER)["operations"]],
                         [("run_workspace_agents", "running", True), ("compare_behavior", "running", True)])
        begin_session(self.job_dir, "resume")  # the worker that ran them stopped: a new launch
        self.started("check_installation", session=2)
        self.assertEqual([(op["id"], op["tool"], op["status"], op["background"]) for op in view(self.job_dir, CONTROLLER)["operations"]],
                         [("op-5", "run_workspace_agents", "interrupted", True), ("op-6", "compare_behavior", "interrupted", True),
                          ("op-8", "check_installation", "running", False)])


class BackgroundOperationTests(background_job.Job, unittest.TestCase):
    def test_a_background_call_is_listed_as_running_in_the_background_until_it_ends(self):
        self.start()
        started = invoke(self.config, background_job.AUTHOR, request_id="drafts", background=True)
        self.authors(1)
        self.assertEqual(view(self.job_dir, self.config)["operations"], [
            {"id": "drafts", "tool": background_job.AUTHOR, "status": "running", "caller": "owner", "background": True}])
        self.release()
        self.assertEqual(self.ended(started["operation_id"])["status"], "ok")
        self.assertEqual(view(self.job_dir, self.config)["operations"], [])


class FixedJobTests(unittest.TestCase):
    def test_a_fixed_job_has_no_ledger_on_its_page(self):
        job_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, job_dir)
        begin_session(job_dir, "test")
        (job_dir / "attempts" / "1").mkdir(parents=True)
        (job_dir / "attempts" / "1" / "runner.json").write_text(json.dumps({"phase": "initial", "exit_code": 0}))
        for config in ({}, {"strategy": {"name": "fixed"}}):
            progress = rd._job_progress(job_dir, config)
            self.assertNotIn("ledger", progress)
            self.assertEqual([attempt["n"] for attempt in progress["attempts"]], [1])
        self.assertIn("ledger", rd._job_progress(job_dir, CONTROLLER))


if __name__ == "__main__":
    unittest.main()
