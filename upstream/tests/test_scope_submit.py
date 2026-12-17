# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope check at Submit: a switch that reports or blocks, and the written reason that lets a
blocked selection start.

Before: a selection whose kept code used a removed capability was submitted like any other, and
its job failed after its authors had written. A review that asks for the scope check now makes it
for every submission and keeps it with the job; under the switch "block" such a selection is
refused unless the submission carries a written reason. A review that does not ask (the command
line, every test that starts one) is never checked and never refused.

The repository is tiny: its core imports an optional module that the default selection leaves
out. No job runs here: the launch of a worker is stood in for, and nothing leaves loopback.
"""
import http.client
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_candidates as candidates
from nanolize import public_review, scope_check
from nanolize.execution import ExecutionController
from nanolize.job_tools import ledger
from nanolize.execution_server import (ReviewServer, _code_digest, start_execution_review, stop_execution_review,
                                       submit_execution_review)

CODE = "ABCD-EFGH-JKLM"
KEPT = {"salt": "5a" * 16, "sha256": _code_digest("5a" * 16, CODE)}
REASON = "The optional answer is not needed by this run."


class Fixture(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-submit-")))
        self.root = self.base / "repo"
        self.root.mkdir()
        # The kept core uses the optional module, by an import written inside a function.
        (self.root / "core.py").write_text("def answer():\n    from extra import optional\n    return 42 if optional() else 0\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"},
            {"name": "optional", "argv": [sys.executable, "-B", "-c", "import extra; print(extra.optional())"],
             "capabilities": ["extra"], "compare": "output"}]}
        self.manifest_path = self.base / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        self.argv = [sys.executable, str(runner), "{worktree}"]
        self.state = self.base / "state"
        self.secret = "private-test-token-" + "A" * 48
        # No worker is launched: a submission that is accepted leaves its job queued.
        self.enterContext(patch.object(ExecutionController, "_start", return_value=None))

    def controller(self, mode=None, index=None):
        setting = None if mode is None else {"mode": mode, "index": index}
        return ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                   allow_execution=True, strategy="fixed", scope_check=setting)

    def contract(self):
        """The fixture's manifest as a graph-contract manifest: its capabilities declare an external
        contract, so a job of it designs the tests of its leaves, and no check of it runs pytest."""
        for node in self.manifest["capabilities"]:
            node.update(surface="external", interface=["Public callable %s()" % ("core.answer" if node["id"] == "core"
                                                                                  else "extra.optional")])
        self.manifest_path.write_text(json.dumps(self.manifest))

    def selection(self, controller, excluded=("extra",)):
        return {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": 50,
                "locked": [], "excluded": list(excluded)}

    def jobs(self):
        directory = self.state / "jobs" / "jobs"
        return sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []

    def record(self, job_id):
        return json.loads((self.state / "jobs" / "jobs" / job_id / "scope-check.json").read_text())

    def events(self, job_id):
        return json.loads((self.state / "jobs" / "jobs" / job_id / "public.json").read_text())["events"]

    def serve(self, server):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def post(self, server, path, body, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
        try:
            connection.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()


class ControllerScopeCheckTests(Fixture):
    def test_a_review_that_asks_for_no_check_is_never_checked_or_refused(self):
        controller = self.controller()
        job = controller.submit(self.selection(controller), "request-0001")
        self.assertEqual(job["status"], "queued")
        self.assertFalse((self.state / "jobs" / "jobs" / job["job_id"] / "scope-check.json").exists())
        self.assertEqual([event.get("codes") for event in self.events(job["job_id"])], [None])
        # A reason nobody asked for changes nothing; one that says nothing is still no reason.
        again = controller.submit(self.selection(controller, ()), "request-0002", scope_reason=REASON)
        self.assertEqual(len(self.jobs()), 2)
        self.assertFalse((self.state / "jobs" / "jobs" / again["job_id"] / "scope-check.json").exists())
        with self.assertRaisesRegex(ValueError, "scope_reason must be text"):
            controller.submit(self.selection(controller), "request-0003", scope_reason="  ")

    def test_a_review_that_is_started_with_locked_opens_with_that_selection(self):
        # A host that planned with ``locked`` (what a scope check's closing or a trial's scope made it keep) starts
        # its review with the same list. Before, a review's start took none: it opened with the preset alone,
        # and its receipt's scope check held findings the host's own plan no longer had.
        from nanolize import mcp_server
        import inspect
        self.assertIn("locked", inspect.signature(mcp_server.start_execution_review).parameters)
        setting = {"mode": "block", "index": None}
        preset = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                     allow_execution=True, strategy="fixed", scope_check=setting)
        self.assertEqual((preset.plan["selection"]["kept"], preset.plan["locked"]), (["core"], []))
        with self.assertRaises(scope_check.ScopeBlocked):  # core.py uses extra.py, which the preset leaves out
            preset.submit({"schema_version": 3, "manifest_sha256": preset.plan["manifest_sha256"], "retain_percent": 50,
                           "locked": [], "excluded": ["extra"]}, "request-0001")
        opened = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                     allow_execution=True, strategy="fixed", scope_check=setting, locked=["extra"])
        self.assertEqual((opened.plan["selection"]["kept"], opened.plan["locked"]), (["core", "extra"], ["extra"]))
        # The selection the review opens with is submitted as it is: nothing is refused, and its check is clean.
        job = opened.submit({"schema_version": 3, "manifest_sha256": opened.plan["manifest_sha256"], "retain_percent": 50,
                             "locked": ["extra"], "excluded": []}, "request-0002")
        kept = self.record(job["job_id"])
        self.assertEqual((job["status"], kept["decision"], kept["report"]["counts"]["kept_uses_removed"]["pairs"]),
                         ("queued", "clear", 0))
        with self.assertRaises(ValueError):  # a name the manifest does not have is refused where it is given
            ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                allow_execution=True, strategy="fixed", locked=["absent"])

    def test_report_only_starts_the_job_and_keeps_the_check_with_it(self):
        controller = self.controller("report")
        job = controller.submit(self.selection(controller), "request-0001")
        kept = self.record(job["job_id"])
        self.assertEqual((kept["mode"], kept["decision"], kept["blocking"]), ("report", "reported", ["kept_uses_removed"]))
        self.assertNotIn("reason", kept)
        found = kept["report"]["kept_uses_removed"]
        self.assertEqual([(item["source"], item["target"], item["evidence"]) for item in found],
                         [("core.py", "extra.py", ["import_table"])])
        self.assertEqual(kept["report"]["index"], "none")
        # The audit the submission made for its job is the report's readiness.
        self.assertEqual(kept["report"]["readiness"]["main"]["status"], "ready")
        self.assertNotIn("draft", kept["report"]["readiness"])  # one job
        self.assertEqual(kept["report"]["counts"]["readiness"], {"status": "run", "main": "ready"})
        # Whoever follows the job reads that the check held something, in counts and without a file.
        [said] = [event["message"] for event in self.events(job["job_id"]) if event.get("codes") == ["scope_check_reported"]]
        self.assertIn("1 pair of a kept file and a file it uses that only removed capabilities own (kept_uses_removed)", said)
        self.assertIn("only reports", said)
        self.assertNotIn("core.py", said)

    def test_block_refuses_until_the_submission_carries_a_written_reason(self):
        controller = self.controller("block")
        with self.assertRaises(scope_check.ScopeBlocked) as refused:
            controller.submit(self.selection(controller), "request-0001")
        self.assertIn("kept_uses_removed", str(refused.exception))
        self.assertEqual(refused.exception.details, ["kept_uses_removed: core.py -> extra.py (line 2) [core -> extra]"])
        self.assertEqual(self.jobs(), [])  # nothing exists of a refused submission: no job, no request key
        self.assertFalse((self.state / "jobs" / "keys").exists() and any((self.state / "jobs" / "keys").iterdir()))
        job = controller.submit(self.selection(controller), "request-0001", scope_reason="  " + REASON + "\n")
        kept = self.record(job["job_id"])
        self.assertEqual((kept["mode"], kept["decision"], kept["reason"], kept["blocking"]),
                         ("block", "waived", REASON, ["kept_uses_removed"]))
        [said] = [event["message"] for event in self.events(job["job_id"]) if event.get("codes") == ["scope_check_waived"]]
        self.assertIn("carried a written reason", said)
        self.assertNotIn(REASON, said)  # the reason itself is the job's private record
        self.assertNotIn("core.py", said)
        # The same request again is the same job, with a reason or without.
        self.assertEqual(controller.submit(self.selection(controller), "request-0001")["job_id"], job["job_id"])

    def test_block_lets_a_selection_through_that_holds_nothing_against_it(self):
        controller = self.controller("block")
        job = controller.submit(self.selection(controller, ()), "request-0001")  # everything is kept
        kept = self.record(job["job_id"])
        self.assertEqual((kept["decision"], kept["blocking"], kept["report"]["kept_uses_removed"]), ("clear", [], []))
        self.assertEqual([event.get("codes") for event in self.events(job["job_id"])], [None])

    def test_a_check_that_cannot_be_made_refuses_nothing_and_is_recorded(self):
        controller = self.controller("block")
        gone = OSError(5, "Input/output error", str(self.root / "core.py"))
        with patch.object(scope_check, "check_scope", side_effect=gone):
            job = controller.submit(self.selection(controller), "request-0001")
        kept = self.record(job["job_id"])
        # Why, in the system's words: the text of the error names the file it failed on, and the record does not.
        self.assertEqual((kept["decision"], kept["report"]["status"], kept["report"]["reason"]),
                         ("unavailable", "unavailable", "OSError: Input/output error"))
        self.assertNotIn(str(self.root), json.dumps(kept))
        # Before: nothing told whoever follows the job that its selection was never checked.
        [said] = [event["message"] for event in self.events(job["job_id"]) if event.get("codes") == ["scope_check_unavailable"]]
        self.assertEqual(said, "The scope check could not be made for this selection, so nothing was refused for it.")
        # Under report the same: a job that started unchecked says so.
        reporting = self.controller("report")
        with patch.object(scope_check, "check_scope", side_effect=ValueError("The plan is not of this tree")):
            job = reporting.submit(self.selection(reporting), "request-0002")
        self.assertEqual([event.get("codes") for event in self.events(job["job_id"])], [None, ["scope_check_unavailable"]])
        self.assertEqual(self.record(job["job_id"])["report"]["reason"], "ValueError: The plan is not of this tree")

    def stored_index(self):
        """An index of the tiny repository in the store of the review's state directory, as a build leaves it:
        the call of the optional function, which the import table does not have."""
        import understanding_fixture as shapes
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True,
                                text=True).stdout.strip()
        index = shapes.written_index(self.base / "index.db", self.root, commit, {"optional": ("extra.py", 1)},
                                     [("core.py", "optional", "calls", "import", 3)])
        return shapes.store(self.state, index, root=self.root)

    def test_a_submission_is_checked_with_the_index_its_review_found(self):
        # Before: every Submit test built its controller without an index, so nothing held that a Submit reads
        # the index its review read, nor that both ask the bind the same question.
        from nanolize.execution_server import _scope_checked
        stored = self.stored_index()
        started, found = _scope_checked(self.controller("report"), self.state)
        self.assertEqual((started["index"], found), ("read", str(stored.resolve())))
        # The review is one job: its readiness class says nothing of a draft job (before: "draft: blocked").
        # A review whose owner asked for two jobs, of the strategy that makes them, says the draft job's too.
        self.assertEqual(sorted(started["readiness"]), ["main", "status"])
        paired = self.controller("report")
        paired._config.update({"pairing": "on", "strategy": {"name": "controller"}})
        self.assertEqual(sorted(_scope_checked(paired, self.state)[0]["readiness"]), ["draft", "main", "status"])
        paired._config["pairing"] = "off"
        self.assertEqual(sorted(_scope_checked(paired, self.state)[0]["readiness"]), ["main", "status"])
        controller = self.controller("report", found)
        job = controller.submit(self.selection(controller), "request-0001")
        kept = self.record(job["job_id"])["report"]
        self.assertEqual(kept["index"], "read")
        # The call is the index's alone; so is the class of what the index only guessed, which is there to be empty.
        [used] = kept["kept_uses_removed"]
        self.assertEqual((used["evidence"], [(site["line"], site["kind"]) for site in used["sites"]]),
                         (["import_table", "index"], [(2, "imports"), (3, "calls")]))
        self.assertEqual(kept["without_index"], {"missing": [], "reduced": []})
        self.assertEqual((kept["bind_missing"], started["bind_missing"]), ({"holds": True, "state": "unbound"},) * 2)

    def test_a_submission_asks_the_bind_what_its_review_asked(self):
        # The checkout gained a source file after the index was built. The check still reads the index (its
        # rows are of this tree), and a bind made by the state directory refuses it. Before, the review's start
        # asked the bind by the store and said so, and each Submit asked by the index file, where the bind
        # accepts: under block every Submit was refused for a bind that the bind itself would not make.
        from nanolize.execution_server import _scope_checked
        stored = self.stored_index()
        (self.root / "later.py").write_text("VALUE = 1\n")
        self.manifest["capabilities"][0]["paths"].append("later.py")
        for argv in [["add", "later.py"], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit",
                                           "-qm", "A module the index was not built from"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        started, found = _scope_checked(self.controller("block"), self.state)
        self.assertEqual((started["index"], found, started["bind_missing"]["state"]),
                         ("read", str(stored.resolve()), "index_not_current"))
        controller = self.controller("block", found)
        job = controller.submit(self.selection(controller, ()), "request-0001")  # everything kept: only the bind could hold
        kept = self.record(job["job_id"])
        self.assertEqual((kept["decision"], kept["blocking"]), ("clear", []))
        self.assertEqual((kept["report"]["index"], kept["report"]["bind_missing"]), ("read", started["bind_missing"]))

    def test_the_record_of_two_jobs_holds_the_audit_of_each(self):
        # A pair: the main job keeps the check, with its own audit and the draft job's.
        controller = self.controller("report")
        audit = {"status": "blocked", "issues": [{"code": "selected_leaf_checks_missing", "capabilities": ["core"]}], "notes": []}
        # What _second hands a submission for a pair on a compute node (nothing said of this machine: "here").
        second = {"clone": str(self.base / "clone"), "readiness": audit, "here": {}}
        with patch.object(ExecutionController, "_second", return_value=second), \
                patch.object(ExecutionController, "_draft", return_value={}):
            job = controller.submit(self.selection(controller), "request-0001")
        kept = self.record(job["job_id"])["report"]
        self.assertEqual(kept["counts"]["readiness"], {"status": "run", "main": "ready", "draft": "blocked"})
        # The draft job's audit is blocked only for leaves without checks, which a draft job of a pair designs
        # no tests for: the record marks it as expected (scope_check._draft_marked).
        self.assertEqual(kept["readiness"]["draft"], {"status": "blocked", "notes": 0, "refuses_submission": False, "issues": [
            {"code": "selected_leaf_checks_missing", "capabilities": ["core"]}], "expected": "draft_designs_no_tests"})

    def test_the_check_reads_the_tree_no_second_time(self):
        # Before: the check took a snapshot of the tree of its own and the seal another, at every plan, every
        # review's start and every Submit (on a large repository, seconds each, inside the Submit's request).
        import sys as system
        from nanolize import repository
        from nanolize.capabilities import plan_capabilities
        from nanolize.execution_server import _scope_checked
        taken = []

        def counted(*arguments, **options):
            taken.append(options.get("analyze", True))
            return real(*arguments, **options)
        real = repository.collect_snapshot
        for module in [module for name, module in list(system.modules.items()) if name.startswith("nanolize")
                       and getattr(module, "collect_snapshot", None) is real]:
            self.enterContext(patch.object(module, "collect_snapshot", counted))
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        del taken[:]
        report = scope_check.check_scope(self.root, plan)
        self.assertEqual(taken, [True])  # its own, with the analysis: the seal is asked with the same one
        self.assertTrue(report["unreachable_resources"]["seal_read"])
        # A caller that has just taken one hands it over, and the report is the same.
        snapshot = real(self.root)
        del taken[:]
        self.assertEqual(scope_check.check_scope(self.root, plan, snapshot=snapshot), report)
        self.assertEqual(scope_check.attach(self.root, plan, snapshot=snapshot),
                         {**scope_check.receipt(report), "not_written": scope_check.NO_STATE_ROOT})
        self.assertEqual(taken, [])
        with self.assertRaisesRegex(ValueError, "another repository path"):
            scope_check.check_scope(self.base, plan, snapshot=snapshot)
        # One that was taken without the analysis has no import to read: the check takes its own then.
        bare = real(self.root, analyze=False)
        del taken[:]
        self.assertEqual(scope_check.check_scope(self.root, plan, snapshot=bare), report)
        self.assertEqual(taken, [True])
        # A Submit takes as many with the check as without it: the check reads the one the Submit compared
        # the tree with its original by.
        counts = {}
        for mode in (None, "report"):
            controller = self.controller(mode)
            del taken[:]
            controller.submit(self.selection(controller), "request-%s" % mode)
            counts[mode] = len(taken)
        self.assertEqual(counts["report"], counts[None])
        # A review's start takes one for the check.
        controller = self.controller("report")
        del taken[:]
        _scope_checked(controller, self.state)
        self.assertEqual(taken, [True])

    def test_a_file_the_seal_keeps_in_every_candidate_is_no_drift_of_a_delivery(self):
        # The delivered tree holds the file of the capability the selection left out. That is drift, unless the
        # seal itself keeps the file in every candidate: a test module a check runs by name, a protected file.
        import types
        from nanolize.capabilities import plan_capabilities
        from nanolize.job_tools import deliver
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        job = self.base / "job"
        job.mkdir()
        context = types.SimpleNamespace(job_dir=job, worktree=self.root)
        found = {"files": 1, "capabilities": {"extra": 1}}
        for seal, drift in ((None, found), ({}, found), ({"frozen_test_modules": ["extra.py"]}, None),
                            ({"protected_files": ["extra.py"]}, None), ({"protected_files": ["core.py"]}, found)):
            with self.subTest(seal=seal), patch("nanolize.source_reference.sealed", return_value=seal):
                result = {}
                deliver._scope_drift(context, plan, "HEAD", result)
                self.assertEqual(result.get("scope_drift"), drift)
                self.assertEqual((job / "scope-drift.json").exists(), drift is not None)

    def test_a_commit_git_does_not_list_says_nothing_and_no_delivery_fails_for_it(self):
        # Before: a Git command that ended with an error raised a RuntimeError with Git's own words, which is
        # none of the errors the listing took for "says nothing". It failed the delivery, and the words (which
        # name object files and worktrees of the machine) became the text of the failed operation, which the
        # job's controller reads.
        import types
        from nanolize.capabilities import plan_capabilities
        from nanolize.job_tools import deliver
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        job, elsewhere = self.base / "job-drift", self.base / "no-repository"
        for made in (job, elsewhere):
            made.mkdir()
        (job / "scope-drift.json").write_text("{}")  # one an earlier, interrupted delivery left
        result = {}
        deliver._scope_drift(types.SimpleNamespace(job_dir=job, worktree=elsewhere), plan, "0" * 40, result)
        self.assertEqual((result, (job / "scope-drift.json").exists()), ({}, False))
        # One that cannot be removed fails nothing either, and is written over where this delivery has such files.
        (job / "scope-drift.json").write_text("{}")
        with patch.object(Path, "unlink", side_effect=PermissionError(13, "Permission denied", str(job))):
            deliver._scope_drift(types.SimpleNamespace(job_dir=job, worktree=self.root), plan, "HEAD", result)
        self.assertEqual((result, json.loads((job / "scope-drift.json").read_text())),
                         ({"scope_drift": {"files": 1, "capabilities": {"extra": 1}}}, {"files": ["extra.py"], "capabilities": {"extra": 1}}))
        (job / "scope-drift.json").unlink()
        result = {}
        with patch("nanolize.execution._git", side_effect=RuntimeError("Git operation failed: fatal: unable to read "
                                                                       "/srv/objects/ab/cdef")):
            deliver._scope_drift(types.SimpleNamespace(job_dir=job, worktree=self.root), plan, "HEAD", result)
        self.assertEqual(result, {})
        # A record that cannot be written leaves the delivery with its counts.
        context = types.SimpleNamespace(job_dir=job, worktree=self.root)
        with patch("nanolize.execution._save", side_effect=OSError(28, "No space left on device", str(job))):
            deliver._scope_drift(context, plan, "HEAD", result)
        self.assertEqual((result, (job / "scope-drift.json").exists()),
                         ({"scope_drift": {"files": 1, "capabilities": {"extra": 1}}}, False))

    def test_the_setting_is_a_mode_and_an_index_or_nothing(self):
        for wrong in ("block", {"mode": "off", "index": None}, {"mode": "block"}, {"mode": "block", "index": 3},
                      {"mode": "block", "index": None, "more": 1}):
            with self.subTest(setting=wrong), self.assertRaisesRegex(ValueError, "scope_check|report or block"):
                ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                    allow_execution=True, strategy="fixed", scope_check=wrong)
        # No part of a job's configuration or of the owner's profile: a review with the check owns the same jobs.
        self.assertEqual(self.controller("block")._profile, self.controller()._profile)
        self.assertNotIn("scope_check", self.controller("block")._config)


class ReviewServiceScopeCheckTests(Fixture):
    def review(self, mode="block", **options):
        self.served = self.controller(mode)
        return self.serve(ReviewServer(self.served, auth_token=self.secret, document=b"<html>Review</html>",
                                       submit=KEPT, **options))

    def page(self, server, key, **beside):
        body = {**self.selection(self.served), "operation_contract_digest": self.served.operation_contract_digest, **beside}
        return self.post(server, "/api/jobs", body, Authorization="Bearer " + self.secret, **{"Idempotency-Key": key})

    def owner(self, server, **choice):
        return self.post(server, "/_control/submit", {**choice, "submit_code": CODE},
                         Authorization="Bearer " + server.control_token)

    def test_the_page_is_told_in_counts_and_asked_for_a_reason(self):
        server = self.review()
        status, answer = self.page(server, "page-request-0001")
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertIn("1 pair of a kept file and a file it uses that only removed capabilities own", answer["error"])
        self.assertIn("scope_reason", answer["error"])
        # What a browser reads: classes and counts. No file, and no detail.
        self.assertEqual(answer["scope_check"]["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 1})
        self.assertEqual(answer["scope_check"]["blocking"], ["kept_uses_removed"])
        self.assertNotIn("detail", answer)
        self.assertNotIn("core.py", json.dumps(answer))
        self.assertEqual(self.jobs(), [])
        status, job = self.page(server, "page-request-0002", scope_reason=REASON)
        self.assertEqual((status, job["status"]), (202, "queued"))
        self.assertEqual(self.record(job["job_id"])["reason"], REASON)
        # The reason is no part of the selection the job keeps.
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual(set(saved["selection"]), {"schema_version", "manifest_sha256", "retain_percent", "locked", "excluded"})
        # A reason that is no text refuses the request whole.
        status, answer = self.page(server, "page-request-0003", scope_reason=["because"])
        self.assertEqual((status, len(self.jobs())), (400, 1))

    def test_a_refusal_carries_the_check_through_the_page_s_whitelist(self):
        # Before: the refusal carried scope_check.public as it was made, which copies each class's counts whole.
        # Every other public place goes through the public view's whitelist; this one, which a gateway relays
        # to every visitor of a public review, held whatever a class's counts held.
        from nanolize import public_view
        made = scope_check.public

        def with_more(report):
            shown = made(report)
            shown["classes"]["kept_uses_removed"]["first_file"] = "core.py"
            shown["first_finding"] = {"source": "core.py", "line": 2}
            return shown
        server = self.review()
        with patch.object(scope_check, "public", side_effect=with_more):
            status, answer = self.page(server, "page-request-planted-1")
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertEqual(answer["scope_check"]["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 1})
        self.assertNotIn("core.py", json.dumps(answer))
        # What a visitor reads is what the page's own whitelist makes of the check, with the switch that refused.
        self.assertEqual(answer["scope_check"], public_view._public_scope_check(answer["scope_check"]))
        self.assertEqual((answer["scope_check"]["mode"], answer["scope_check"]["blocking"]), ("block", ["kept_uses_removed"]))
        self.assertEqual(set(answer["scope_check"]), {"schema_version", "operation", "mode", "status", "index", "without_index",
                                                      "classes", "blocking"})
        # A check the whitelist refuses (a word it does not know, a count that is no number) is left out: the
        # refusal stands by its code and its sentence, nothing fails, and no job starts.
        for wrong in ({"index": "/srv/state/code-index"}, {"classes": {"kept_uses_removed": {"pairs": "core.py"}}}):
            with self.subTest(wrong=wrong), patch.object(scope_check, "public", side_effect=lambda report: {**made(report), **wrong}):
                status, answer = self.page(server, "page-request-planted-%d" % len(json.dumps(wrong)))
                self.assertEqual((status, answer["code"], "scope_check" in answer), (422, "scope_check_blocked", False))
                self.assertIn("scope_reason", answer["error"])
                self.assertNotIn("/srv/state", json.dumps(answer))
                self.assertNotIn("core.py", json.dumps(answer))
        self.assertEqual(self.jobs(), [])

    def test_the_owner_is_told_the_findings_and_submits_with_the_reason(self):
        server = self.review()
        status, answer = self.owner(server)
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertIn("The findings: kept_uses_removed: core.py -> extra.py (line 2) [core -> extra]", answer["detail"])
        # And what to keep so that none of them is left, as the list a submission takes: the owner's alone.
        self.assertTrue(answer["detail"].endswith(
            '. A submission with locked ["extra"] keeps what the kept files use (closing: closed)'), answer["detail"])
        self.assertNotIn("extra", answer["error"])
        self.assertEqual(self.jobs(), [])
        status, job = self.owner(server, scope_reason=REASON)
        self.assertEqual((status, job["status"]), (202, "queued"))
        self.assertEqual((self.record(job["job_id"])["decision"], self.record(job["job_id"])["reason"]), ("waived", REASON))
        # The same choice again is the same job: the reason made no second selection of it.
        status, again = self.owner(server)
        self.assertEqual((status, again["job_id"], len(self.jobs())), (202, job["job_id"], 1))

    def test_report_only_and_a_review_without_the_check_take_the_submission_as_they_always_did(self):
        for mode, recorded in (("report", True), (None, False)):
            with self.subTest(mode=mode):
                server = self.review(mode)
                status, job = self.page(server, "page-request-%s" % mode)
                self.assertEqual(status, 202)
                self.assertEqual((self.state / "jobs" / "jobs" / job["job_id"] / "scope-check.json").exists(), recorded)

    def test_the_public_gateway_passes_the_reason_on_and_counts_one_selection_once(self):
        private = self.review(public=True)
        gateway = self.serve(public_review.PublicReviewServer(
            private.url, self.secret, b"<html>Review</html>", origin="https://review.example.test",
            manifest_sha256=self.served.plan["manifest_sha256"],
            operation_contract_digest=self.served.operation_contract_digest, state_path=self.base / "public-jobs.json"))

        def browser(key, **beside):
            connection = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=30)
            try:
                connection.request("GET", "/", headers={"Host": "review.example.test"})
                response = connection.getresponse()
                response.read()
                cookie = response.headers["Set-Cookie"].split(";", 1)[0]
            finally:
                connection.close()
            body = {**self.selection(self.served), "retain_percent": 50.0,
                    "operation_contract_digest": self.served.operation_contract_digest, **beside}
            return self.post(gateway, "/api/jobs", body, Host="review.example.test", Origin="https://review.example.test",
                             Cookie=cookie, **{"Idempotency-Key": key})
        status, answer = browser("browser-key-1")
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertNotIn("detail", answer)
        # The refusal started nothing and left the review's one job free.
        self.assertEqual(json.loads((self.base / "public-jobs.json").read_text())["submissions"], {})
        status, answer = browser("browser-key-2", scope_reason=7)
        self.assertEqual(status, 400)
        status, job = browser("browser-key-3", scope_reason=REASON)
        self.assertEqual((status, job["status"]), (202, "queued"))
        self.assertEqual(self.record(job["job_id"])["reason"], REASON)
        # One selection, with a reason or without: the quota of one job is spent once, and the job is found again.
        state = json.loads((self.base / "public-jobs.json").read_text())
        self.assertEqual([record["job_id"] for record in state["submissions"].values()], [job["job_id"]])
        self.assertEqual(self.jobs(), [job["job_id"]])


class SubmissionRefusedTests(Fixture):
    """A Submit that is certain to be refused for how its review is configured.

    Before: a job of a graph-contract manifest whose selection retains no pytest check was refused
    when it was submitted, for want of a command that runs one designed test file. The page said
    "Invalid selection; reload the current review", and the review's receipt had said that no
    submission is refused. The review now says the sentence when it starts, and the page says it
    to whoever presses Submit."""

    SESSION = [sys.executable, "-c", "pass"]  # a runner for the test designers: never started here
    TEMPLATE = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}

    def start(self, **options):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True, **options)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        return receipt

    def test_the_receipt_names_what_a_submit_is_refused_for_and_the_submit_says_the_same(self):
        self.contract()
        receipt = self.start(scope_check="report", check_validation={"runner_argv": self.SESSION})
        refusals = receipt["submit_refusals"]
        self.assertEqual(len(refusals), 1)
        self.assertRegex(refusals[0], "nothing says how to run one designed test file: the selection retains no pytest "
                                      "check, so give check_validation test_template, as in .*design false$")
        audits = receipt["scope_check"]["readiness"]
        # The audit itself finds nothing (the selected leaf has its check): what refuses is said beside it.
        self.assertEqual((audits["main"]["status"], audits["main"]["refuses_submission"], audits["main"]["refusals"]),
                         ("ready", True, refusals))
        self.assertNotIn("draft", audits)  # a review of one job makes no draft job, and says nothing of one
        # The review's own record of the check holds it too, and the sentence names no place of this machine.
        whole = json.loads((self.state / "reviews" / receipt["review_id"] / "scope-check.json").read_text())
        self.assertEqual(whole["report"]["readiness"]["main"]["refusals"], refusals)
        self.assertNotIn(str(self.base), refusals[0])
        with self.assertRaisesRegex(ValueError, "refused this submission: This selection cannot start a job: "
                                    + re.escape(refusals[0])):
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True,
                                    submit_code=receipt["submit_code"])
        self.assertEqual(self.jobs(), [])

    def weights(self):
        """The original holds a file that is no text and of no kind that is left out: its size cannot be measured."""
        (self.root / "weights.gguf").write_bytes(b"\x00\xff" * 64)
        for argv in [["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Weights"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        return ("The size of these files of the original cannot be measured (they are not text, or hold more text than "
                "a measurement reads), so no candidate's size could be compared with it: weights.gguf. Name them in "
                "carry to have them carried into every candidate unchanged and uncounted, or remove them from the "
                "reviewed tree.")

    def test_the_receipt_says_first_what_a_submit_says_first_a_file_whose_size_cannot_be_measured(self):
        # Field report (the issue's run of facebook/react): the receipt's list was empty, the Submit was refused
        # for one file that is no text, and the host paid for a second start of the review (150 to 180 s there).
        refusal = self.weights()
        receipt = self.start(scope_check="report")
        self.assertEqual(receipt["submit_refusals"], [refusal])
        # The readiness class of the check says that a Submit is refused, with the sentence, as for a setting.
        main = receipt["scope_check"]["readiness"]["main"]
        self.assertEqual((main["status"], main["refuses_submission"], main["refusals"]), ("ready", True, [refusal]))
        with self.assertRaisesRegex(ValueError, "refused this submission: " + re.escape(refusal)):
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code=receipt["submit_code"])
        self.assertEqual(self.jobs(), [])
        # A review without the scope check says it too, and before what its settings lack.
        self.contract()
        plain = self.start(check_validation={})
        self.assertEqual(plain["submit_refusals"][0], refusal)
        self.assertRegex(plain["submit_refusals"][1], "the test designers have no runner")
        self.assertEqual(len(plain["submit_refusals"]), 2)

    def test_the_receipt_says_what_the_scope_check_and_the_readiness_audit_refuse_in_the_submits_own_words(self):
        # Under block the fixture's kept file uses a removed capability's file: the receipt held the findings,
        # and that a Submit is refused for them was for its reader to work out from the switch and the counts.
        receipt = self.start(scope_check="block")
        [blocked] = receipt["submit_refusals"]
        self.assertRegex(blocked, r"^The scope check refuses this selection: 1 pair of a kept file and a file it uses "
                                  r".*submit again with a written reason \(scope_reason\).*\(closing.locked in the "
                                  r"review's receipt names them all\)\.$")
        with self.assertRaisesRegex(ValueError, "refused this submission: " + re.escape(blocked[:-1])):
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code=receipt["submit_code"])
        # The audit's own class is as it was: the check is what refuses, and the list is where that is said.
        self.assertEqual(receipt["scope_check"]["readiness"]["main"]["refuses_submission"], False)
        # Where the switch only reports, nothing is refused for the check, and nothing is listed.
        self.assertNotIn("submit_refusals", self.start(scope_check="report"))
        # A selected leaf without a check, in a job that reports no gap by itself (the fixed strategy): the
        # readiness audit refuses the Submit. The audit was in the receipt; that it refuses was not in the list.
        self.manifest["checks"] = self.manifest["checks"][1:]
        self.manifest_path.write_text(json.dumps(self.manifest))
        unready = self.start(scope_check="block")
        # In the order a Submit says them: the audit, then the check, then what the review's settings or the
        # manifest lack (here: a selection that retains no check, which nothing would verify).
        audit, check, lack = unready["submit_refusals"]
        self.assertRegex(audit, r"^This selection cannot start: .*selected_leaf_checks_missing \(core\).*"
                                r"\(The audit is in this receipt: scope_check.readiness.main.\)$")
        self.assertRegex(check, "^The scope check refuses this selection")
        self.assertRegex(lack, "^Nothing would verify a rewrite of this selection")
        with self.assertRaisesRegex(ValueError, "refused this submission: This selection cannot start: "):
            submit_execution_review(self.state, unready["review_id"], allow_execution=True, submit_code=unready["submit_code"])
        self.assertEqual(self.jobs(), [])
        # A controller job reports a leaf without a check as a gap of what it delivers: its Submit is not
        # refused for the audit, and the list does not say that it is.
        controlled = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                            allow_execution=True, strategy="controller", unattended=True, scope_check="report",
                                            controller_policy={"runner_argv": self.SESSION})
        self.addCleanup(stop_execution_review, self.state, controlled["review_id"])
        self.assertEqual(controlled["scope_check"]["readiness"]["main"]["status"], "blocked")
        self.assertEqual([sentence[:30] for sentence in controlled["submit_refusals"]], ["Nothing would verify a rewrite"])

    def test_the_designers_runner_is_named_first_and_a_review_without_the_scope_check_says_it_too(self):
        self.contract()
        # As the command line starts a review: no scope check, so no audit is in the receipt. The sentence is.
        receipt = self.start(check_validation={})
        self.assertNotIn("scope_check", receipt)
        self.assertEqual(len(receipt["submit_refusals"]), 1)
        self.assertRegex(receipt["submit_refusals"][0], "the test designers have no runner: the job's runner is not "
                                                        "codex, so give check_validation runner_argv")

    def test_a_leaf_that_waits_for_designers_without_a_runner_is_refused_in_the_receipts_words(self):
        # Review finding A-17. A selected leaf without a check, whose tests the design would write, and
        # designers without a runner: the Submit said so in an older sentence, as a plain error that the page
        # turned into "Invalid selection", while the receipt had promised the sentence below.
        from nanolize import execution
        self.contract()
        self.manifest["checks"] = self.manifest["checks"][:1]  # the leaf extra has no check now
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", check_validation={"test_template": self.TEMPLATE})
        whole = self.selection(controller, excluded=())
        with self.assertRaises(execution.SubmissionRefused) as refused:
            controller.submit(whole, "request-0001")
        self.assertRegex(str(refused.exception), "^The leaf test policy keeps design on, and the test designers have no "
                                                 "runner: the job's runner is not codex, so give check_validation runner_argv")
        self.assertEqual(self.jobs(), [])
        server = self.serve(ReviewServer(controller, auth_token=self.secret, document=b"<html>Review</html>", submit=KEPT))
        status, answer = self.post(server, "/api/jobs", {**whole, "operation_contract_digest": controller.operation_contract_digest},
                                   Authorization="Bearer " + self.secret, **{"Idempotency-Key": "page-request-0002"})
        self.assertEqual((status, answer["code"], answer["error"]),
                         (422, "submission_refused", "This selection cannot start a job: " + str(refused.exception)))

    def test_the_refusal_is_of_the_selection_and_another_one_may_start(self):
        # Review finding A-18. The texts said "whatever is selected" and "this review cannot start a job" of a
        # refusal that depends on the checks a selection retains: here the selection the review opens with
        # retains no pytest check, and the one with every capability does, which shows how a designed file runs.
        from nanolize import execution
        self.contract()
        self.manifest["checks"][1] = {"name": "optional", "argv": [sys.executable, "-m", "pytest", "test_core.py"],
                                      "capabilities": ["extra"], "compare": "exit"}
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", check_validation={"runner_argv": self.SESSION})
        told = execution.submission_refusals(controller._config, controller._plan)
        self.assertEqual(len(told), 1)
        self.assertIn("the selection retains no pytest check", told[0])
        with self.assertRaises(execution.SubmissionRefused):
            controller.submit(self.selection(controller), "request-0001")
        self.assertEqual(controller.submit(self.selection(controller, excluded=()), "request-0002")["status"], "queued")

    def test_a_review_that_a_submit_is_not_refused_for_says_nothing(self):
        self.contract()
        configured = self.start(scope_check="report",
                                check_validation={"runner_argv": self.SESSION, "test_template": self.TEMPLATE})
        self.assertNotIn("submit_refusals", configured)
        self.assertEqual((configured["scope_check"]["readiness"]["main"]["refuses_submission"],
                          "refusals" in configured["scope_check"]["readiness"]["main"]), (False, False))
        # A manifest without an external contract designs nothing that needs the command: as before.
        self.manifest_path.write_text(json.dumps({**self.manifest, "capabilities": [
            {key: value for key, value in node.items() if key not in ("surface", "interface")}
            for node in self.manifest["capabilities"]]}))
        self.assertNotIn("submit_refusals", self.start(check_validation={}))

    def test_the_page_is_told_why_and_no_job_is_made(self):
        self.contract()
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed",
                                         check_validation={"runner_argv": self.SESSION})
        server = self.serve(ReviewServer(controller, auth_token=self.secret, document=b"<html>Review</html>", submit=KEPT))
        body = {**self.selection(controller), "operation_contract_digest": controller.operation_contract_digest}
        status, answer = self.post(server, "/api/jobs", body, Authorization="Bearer " + self.secret,
                                   **{"Idempotency-Key": "page-request-0001"})
        self.assertEqual((status, answer["code"]), (422, "submission_refused"))
        self.assertRegex(answer["error"], "^This selection cannot start a job: The leaf test policy keeps design on, and "
                                          "nothing says how to run one designed test file")
        self.assertNotIn("detail", answer)
        self.assertEqual(self.jobs(), [])
        # The owner's channel is told the same sentence.
        status, answer = self.post(server, "/_control/submit", {"submit_code": CODE},
                                   Authorization="Bearer " + server.control_token)
        self.assertEqual((status, answer["code"]), (422, "submission_refused"))


class DetachedReviewScopeCheckTests(Fixture):
    def start(self, **options):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True, **options)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        return receipt

    def test_a_review_started_with_locked_opens_clean_and_its_service_submits_that_selection(self):
        # The same review as the next test's, started with the capability its kept code uses: the receipt's scope
        # check is of the preset with it, and the service's own controller submits that selection without a word.
        receipt = self.start(scope_check="block", locked=["extra"])
        told = receipt["scope_check"]
        self.assertEqual((told["counts"]["kept_uses_removed"]["pairs"], told.get("kept_uses_removed"), told.get("closing")),
                         (0, None, None))
        job = submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code=receipt["submit_code"])
        self.assertEqual((job["status"], self.record(job["job_id"])["decision"]), ("queued", "clear"))
        config = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual((config["selection"]["locked"], config["selection"]["excluded"]), (["extra"], []))

    def test_a_submit_that_names_the_preset_alone_keeps_the_pins_its_review_was_started_with(self):
        # The unattended Submit names the preset and nothing else. Before, the service made the preset's selection
        # of it without the review's pins: a review whose trial had made the host keep a capability started its
        # job without it (nothing refuses where no import names it), and the job failed at its freeze.
        receipt = self.start(scope_check="block", locked=["extra"])
        submit = lambda **choice: submit_execution_review(self.state, receipt["review_id"], allow_execution=True,
                                                          submit_code=receipt["submit_code"], **choice)
        selection = lambda job: json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())["selection"]
        job = submit(scope_preset="core")
        self.assertEqual((job["status"], selection(job)["locked"], selection(job)["excluded"]), ("queued", ["extra"], []))
        # It is the selection the receipt showed: a Submit without a choice is answered with the same job.
        self.assertEqual(submit()["job_id"], job["job_id"])
        # A Submit that gives its own pins, an empty list too, decides for itself: the preset without them, which
        # this review's check refuses for what the pin had kept, and which starts with a written reason.
        with self.assertRaisesRegex(ValueError, "kept_uses_removed: core.py -> extra.py"):
            submit(scope_preset="core", locked=[])
        alone = submit(scope_preset="core", locked=[], scope_reason="The core is meant to lose its use of extra here.")
        self.assertNotEqual(alone["job_id"], job["job_id"])
        self.assertEqual((selection(alone)["locked"], selection(alone)["excluded"]), ([], ["extra"]))

    def test_a_review_started_with_the_check_makes_it_at_once_and_its_service_holds_submissions_to_it(self):
        receipt = self.start(scope_check="block")
        directory = self.state / "reviews" / receipt["review_id"]
        told = receipt["scope_check"]
        self.assertEqual((told["mode"], told["index"], told["path"]), ("block", "none", str(directory / "scope-check.json")))
        self.assertEqual(told["kept_uses_removed"][0]["source"], "core.py")
        # The readiness audit, as a submission makes it for its job: this review is one job, so no draft job's.
        self.assertEqual(told["counts"]["readiness"], {"status": "run", "main": "ready"})
        self.assertEqual(told["readiness"]["main"]["refuses_submission"], False)
        whole = json.loads((directory / "scope-check.json").read_text())
        self.assertEqual((whole["mode"], whole["report"]["kept_uses_removed"]), ("block", told["kept_uses_removed"]))
        # The page says the counts, and no file.
        page = (directory / "review.html").read_text()
        self.assertIn("Scope check of this selection, from the import table alone", page)
        self.assertIn("1 kept-to-removed reference;", page)
        # The service was started with the switch: its own controller refuses, and says what it found.
        with self.assertRaisesRegex(ValueError, "refused this submission: The scope check refuses this selection: 1 pair "
                                                "of a kept file and a file it uses .*The findings: kept_uses_removed: "
                                                "core.py -> extra.py"):
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code=receipt["submit_code"])
        self.assertEqual(self.jobs(), [])
        with self.assertRaisesRegex(ValueError, "scope_reason must be text"):  # refused here: nothing is sent
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True,
                                    submit_code=receipt["submit_code"], scope_reason=" ")

    def test_a_review_names_what_will_refuse_the_export_of_its_jobs_bundle(self):
        # A job exports its verification bundle when it seals its contract, and the export refuses what could be
        # a location of this machine: the route in a web handler's decorator reads as one. The owner learned of
        # it after the seal; the review now asks the export's rules when it starts and names the fields.
        self.assertNotIn("bundle_notes", self.start())
        (self.root / "core.py").write_text(
            "def route(path):\n    def wrap(function):\n        return function\n    return wrap\n\n\n"
            '@route("/answer")\ndef answer():\n    from extra import optional\n    return 42 if optional() else 0\n')
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qam", "A route"],
                       cwd=self.root, check=True, capture_output=True)
        notes = self.start()["bundle_notes"]
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], r"^A job of this review will not export its verification bundle: .* in 2 fields "
                                   r"\(baseline.snapshot.contracts.core.py.answer; "
                                   r"baseline.snapshot.analysis.core.py.contracts.answer\)\.")
        self.assertNotIn(str(self.base), notes[0])

    def test_a_review_started_on_the_input_worktree_names_the_branch_and_what_was_added_there(self):
        # The run's last report has to say where the test files are that were added before the job. The receipt
        # of a review that runs from the input branch names the branch, its worktree and those files.
        from nanolize import input_branch
        self.assertNotIn("input_branch", self.start())  # on the user's checkout there is none to name
        opened = input_branch.open_input(self.root, self.state)
        tree = Path(opened["path"])
        (tree / "test_extra.py").write_text("from extra import optional\nassert optional()\n")
        head = input_branch.commit_files(tree, ["test_extra.py"])["head"]
        receipt = start_execution_review(tree, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(receipt["input_branch"], {
            "branch": opened["branch"], "worktree": str(tree), "path": str(tree), "head": head,
            "base_commit": opened["base_commit"], "base_branch": opened["base_branch"], "repository": str(self.root.resolve()),
            "commits": 1, "files": ["test_extra.py"], "files_total": 1})

    def test_the_input_worktree_is_not_removed_under_a_running_review(self):
        # A review plans every Submit from the repository it was started on. Its record says which that is, so
        # the removal of an input worktree knows that the review still needs it, and goes on once it has stopped.
        from nanolize import input_branch
        opened = input_branch.open_input(self.root, self.state)
        tree = Path(opened["path"])
        receipt = start_execution_review(tree, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        directory = self.state / "reviews" / receipt["review_id"]
        self.assertEqual(json.loads((directory / "owner.json").read_text())["root"], str(tree))
        with self.assertRaisesRegex(ValueError, "still needed: review " + receipt["review_id"] + " \\(running\\)"):
            input_branch.close_input(tree)
        self.assertTrue(tree.is_dir())
        stop_execution_review(self.state, receipt["review_id"])
        deadline = time.monotonic() + 30
        while input_branch.users(tree, self.state) and time.monotonic() < deadline:
            time.sleep(.1)
        self.assertEqual(input_branch.close_input(tree)["worktree_removed"], True)

    def test_a_review_started_without_asking_has_no_check_and_the_switch_takes_two_values(self):
        receipt = self.start()
        self.assertNotIn("scope_check", receipt)
        # With the check or without: the directory of the plans' scope reports is there once a review has
        # started, for the account alone. A job's sessions are kept from what is there when they start, and a
        # plan that names this state may be made after a job has started.
        from nanolize import codex_boundary
        reports = self.state / scope_check.PLAN_REPORTS
        self.assertTrue(reports.is_dir())
        self.assertEqual(reports.stat().st_mode & 0o077, 0)
        self.assertIn(str(reports.resolve()), codex_boundary.state_paths(self.state / "jobs"))
        directory = self.state / "reviews" / receipt["review_id"]
        self.assertFalse((directory / "scope-check.json").exists())
        self.assertNotIn("Scope check of this selection", (directory / "review.html").read_text())
        with self.assertRaisesRegex(ValueError, "scope_check must be report or block"):
            self.start(scope_check="on")

    def test_a_check_that_cannot_be_made_does_not_stop_the_review(self):
        with patch.object(scope_check, "check_scope", side_effect=ValueError("the tree moved")):
            receipt = self.start(scope_check="report")
        self.assertEqual((receipt["status"], receipt["scope_check"]["status"], receipt["scope_check"]["reason"]),
                         ("ready", "unavailable", "ValueError: the tree moved"))
        page = (self.state / "reviews" / receipt["review_id"] / "review.html").read_text()
        self.assertIn("The scope check could not be made for this selection.", page)


class AdapterTests(unittest.TestCase):
    """What an agent's tools and the command hand on: the switch when a review starts, the reason when one is given."""

    def test_a_review_an_agent_starts_makes_the_check_under_the_switch_and_a_review_of_the_command_makes_none(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from nanolize import cli, mcp_server
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True)
            self.assertEqual(start.call_args.kwargs["scope_check"], scope_check.ENFORCEMENT)
            self.assertEqual(scope_check.ENFORCEMENT, "block")  # the switch of this version
            with patch.object(scope_check, "ENFORCEMENT", "report"):  # the one place the switch is read
                mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True)
            self.assertEqual(start.call_args.kwargs["scope_check"], "report")
            # The command line starts a review that is never checked: it passes nothing.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state", "--allow-execution"])
            self.assertNotIn("scope_check", start.call_args.kwargs)
        for said in ("scope_check in the receipt", "readiness", "scope_reason"):
            self.assertIn(said, mcp_server.start_execution_review.__doc__)

    def test_the_tool_and_the_command_pass_a_written_reason_on_and_nothing_when_none_is_given(self):
        import io
        from contextlib import redirect_stdout
        from nanolize import cli, mcp_server
        record = {"job_id": "b" * 32, "status": "queued"}
        with patch("nanolize.execution_server.submit_execution_review", return_value=record) as operation:
            mcp_server.submit_execution_review("state", "a" * 32, allow_execution=True, submit_code=CODE, scope_reason=REASON)
            self.assertEqual(operation.call_args.kwargs["scope_reason"], REASON)
            mcp_server.submit_execution_review("state", "a" * 32, allow_execution=True, submit_code=CODE)
            self.assertNotIn("scope_reason", operation.call_args.kwargs)
            with redirect_stdout(io.StringIO()):
                cli.main(["review-submit", "a" * 32, "--state-root", "state", "--allow-execution", "--submit-code", CODE,
                          "--scope-reason", REASON, "--json"])
                self.assertEqual(operation.call_args.kwargs["scope_reason"], REASON)
                cli.main(["review-submit", "a" * 32, "--state-root", "state", "--allow-execution", "--submit-code", CODE,
                          "--json"])
            self.assertNotIn("scope_reason", operation.call_args.kwargs)
        self.assertIn("scope_reason", mcp_server.submit_execution_review.__doc__)


class DeliveryScopeDriftTests(unittest.TestCase):
    """What a delivery says of files of removed capabilities that its candidate holds again.

    Before: a repair that could only pass a check by writing a removed capability back did so, and
    the delivery said nothing of it. These jobs run: a stand-in runner writes the candidate."""

    def setUp(self):
        import test_execution_server as fixtures
        fixtures.ReviewHTTPTests.setUp(self)  # the tiny repository: a core and an optional module, left out

    def delivered(self, runner):
        import time
        script = self.base / "runner.py"
        script.write_text(runner)
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", allow_execution=True,
                                         runner_argv=[sys.executable, str(script), "{worktree}"], strategy="fixed")
        job = controller.submit({key: value for key, value in self.selection.items() if key != "operation_contract_digest"},
                                "request-%d" % len(runner))
        deadline = time.monotonic() + 180
        record = controller.status(job["job_id"])
        while record["status"] not in {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed",
                                       "cancelled"} and time.monotonic() < deadline:
            time.sleep(.2)
            record = controller.status(job["job_id"])
        return record, self.state / "jobs" / "jobs" / job["job_id"]

    def test_a_delivery_names_the_removed_capability_whose_file_came_back_and_keeps_the_path_for_the_owner(self):
        write = ("from pathlib import Path\nimport sys\nsys.stdin.read()\np=Path(sys.argv[1])\n"
                 "(p/'core.py').write_text('def answer():\\n    return 42\\n')\n")
        back = write + "(p/'extra.py').write_text('def optional():\\n    return True\\n')\n"
        record, directory = self.delivered(back)
        self.assertEqual(record["status"], "completed_with_gaps", record)
        # In the public result: how many files, of which removed capabilities. The path is the owner's.
        self.assertEqual(record["result"]["scope_drift"], {"files": 1, "capabilities": {"extra": 1}})
        self.assertNotIn("extra.py", json.dumps(record["result"]["scope_drift"]))
        self.assertEqual(json.loads((directory / "scope-drift.json").read_text()),
                         {"files": ["extra.py"], "capabilities": {"extra": 1}})
        # A candidate that holds the selection and nothing else says nothing, and keeps no record.
        record, directory = self.delivered(write)
        self.assertEqual(record["status"], "completed_with_gaps", record)
        self.assertNotIn("scope_drift", record["result"])
        self.assertFalse((directory / "scope-drift.json").exists())


class ControllerDeliveryScopeDriftTests(candidates.NextJob, unittest.TestCase):
    """A controller job, tool by tool, whose author is test_next_candidates' offline runner."""

    def test_the_delivery_of_a_controller_job_says_it_as_that_of_a_fixed_job_does(self):
        self.start(max_attempts=3)
        # One more word for the author: it writes the file of the capability the selection left out.
        self.runner.write_text(self.runner.read_text() + "\nif 'back' in actions: (root / 'extra.py').write_text("
                                                         "'def export(value):\\n    return str(value)\\n')\n")
        self.candidate("good back")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("deliver", reason="The candidate that passed")["outcome"], "completed_with_gaps")
        result = ledger.latest(self.job_state(), "delivery")[1]["result"]
        self.assertEqual(result["scope_drift"], {"files": 1, "capabilities": {"extra": 1}})
        self.assertEqual(json.loads((self.job_dir / "scope-drift.json").read_text()),
                         {"files": ["extra.py"], "capabilities": {"extra": 1}})

    def test_a_delivery_of_the_selection_alone_says_nothing(self):
        self.start(max_attempts=3)
        self.candidate()
        self.call("compare_behavior")
        self.call("deliver", reason="The candidate that passed")
        self.assertNotIn("scope_drift", ledger.latest(self.job_state(), "delivery")[1]["result"])
        self.assertFalse((self.job_dir / "scope-drift.json").exists())


if __name__ == "__main__":
    unittest.main()
