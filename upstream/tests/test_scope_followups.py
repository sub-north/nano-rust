# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Things the documents say of the scope check, each held to the code.

- A run with the structure index turned off plans without the state directory: the check of such a
  plan reads no index, whatever a store holds, and ``bind_missing`` cannot hold. A review reads the
  store of its state directory by itself.
- A selection the check refuses can be made again on the same review: a submission is checked for
  the selection it sends, so one that keeps the capability a finding names starts a job, with no
  new manifest and no new review. The refusal says so, in pairs of files (what its number counts).
- The bind's ``undeclared_pairs`` and the check's ``undeclared_dependencies`` are two counts.
- A delivery whose code holds files of removed capabilities again says so on its report site too, in
  two counts.

The sample project and its recorded index are the structure-index fixture's; the review service is
the tiny repository of test_scope_submit. No test runs the indexing tool or uses the network.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import code_index_fixture as fixture
import test_scope_submit as submissions
import understanding_fixture as shapes
from nanolize import cli, mcp_server, scope_check
from nanolize.capabilities import plan_capabilities
from nanolize.execution import ExecutionController
from nanolize.execution_server import ReviewServer, _scope_checked
from nanolize.understanding import bind_understanding

CORE = ["circle", "square", "plugins", "render", "draw", "tools"]  # what the default selection leaves out


class Sample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-scope-followups-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Path(cls.directory.name)
        cls.root, cls.index, cls.commit = shapes.checkout(cls.base)
        cls.manifest = shapes.manifest()
        cls.notes = cls.base / "notes"
        cls.notes.mkdir()
        cls.manifest_path = cls.notes / "manifest.json"
        cls.manifest_path.write_text(json.dumps(cls.manifest))
        # The state directory of an earlier run: its store holds an index that is current for this checkout.
        cls.state = cls.base / "state"
        shapes.store(cls.state, cls.index, root=cls.root)

    def planned(self, name, **arguments):
        return mcp_server.plan_capabilities(str(self.root), manifest_path=str(self.manifest_path),
                                            plan_output=str(self.notes / (name + ".json")), **arguments)


class IndexOffTests(Sample):
    def test_a_plan_without_the_state_directory_reads_no_index_whatever_the_store_holds(self):
        # With the state directory the check finds the earlier run's index and misses a bind: what a run that
        # was told index=off would report although it binds nothing on purpose.
        told = self.planned("with-state", state_root=str(self.state))["scope_check"]
        self.assertEqual((told["index"], told["counts"]["bind_missing"]), ("read", {"holds": True}))
        self.assertNotIn("without_index", told)
        # Without it no index is read and the class cannot hold: this is how such a run plans.
        check = self.planned("without-state")["scope_check"]
        self.assertEqual(check["index"], "none")
        self.assertEqual(check["without_index"], {"missing": list(scope_check.INDEX_ONLY),
                                                  "reduced": list(scope_check.INDEX_REDUCED)})
        self.assertEqual(check["counts"]["bind_missing"], {"holds": False})
        self.assertNotIn("bind_missing", check)
        # A plan without the state directory has no file of the whole report (it is written into a state
        # directory alone), and its answer says so. The report itself says why the class does not hold.
        self.assertEqual((check["not_written"], "path" in check), (scope_check.NO_STATE_ROOT, False))
        self.assertEqual(list(self.notes.glob("*.scope-check.json")), [])
        self.assertEqual(Path(told["path"]), scope_check.report_path(self.state, json.loads((self.notes / "with-state.json").read_text())))
        whole = scope_check.check_scope(self.root, json.loads((self.notes / "without-state.json").read_text()))
        self.assertEqual(whole["bind_missing"], {"holds": False, "state": "no_index"})
        self.assertNotIn("bind_missing", scope_check.decide(whole, scope_check.BLOCK, "said by the owner")["blocking"])
        # The plan itself is the same plan: the state directory is the check's alone.
        self.assertEqual(json.loads((self.notes / "with-state.json").read_text()),
                         json.loads((self.notes / "without-state.json").read_text()))
        # The command line says the same.
        printed = io.StringIO()
        with redirect_stdout(printed), redirect_stderr(io.StringIO()):
            cli.main(["plan", str(self.root), "--capabilities", str(self.manifest_path), "--json"])
        self.assertEqual(json.loads(printed.getvalue())["scope_check"]["index"], "none")

    def test_a_review_reads_the_store_of_its_state_directory_by_itself(self):
        # What the skill tells a run with the index off to expect over such a state directory: the check a
        # review makes when it starts is given the state directory and nothing else, and reads its store.
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", allow_execution=True, strategy="fixed",
                                         runner_argv=[sys.executable, str(runner), "{worktree}"])
        report, index = _scope_checked(controller, self.state)
        self.assertEqual((report["index"], report["bind_missing"]["holds"]), ("read", True))
        self.assertEqual(Path(index), (self.state / "code-index" / "tree" / "codegraph.db").resolve())
        # Over a state directory without a store it reads none.
        report, index = _scope_checked(controller, self.base / "fresh-state")
        self.assertEqual((report["index"], report["bind_missing"]["holds"], index), ("none", False, None))


class TwoCountsTests(Sample):
    def pairs(self, plan, index):
        return {item["from"] + " -> " + item["to"]: item for item in scope_check.check_scope(self.root, plan, index)["undeclared_dependencies"]}

    def test_the_binds_pairs_and_the_checks_dependencies_count_different_things(self):
        bound = bind_understanding(self.root, self.manifest, self.index)
        listed = bound["report"]["undeclared_pairs"]
        self.assertEqual(listed, ["core -> circle", "core -> plugins", "core -> square", "render -> draw"])
        # A selection that keeps everything: the check lists the same pairs here, each with what says so.
        everything = plan_capabilities(self.root, self.manifest, scope_preset="all")
        kept = self.pairs(everything, self.index)
        self.assertEqual(sorted(kept), listed)
        self.assertEqual(kept["render -> draw"]["evidence"], ["import_table", "index"])
        # More: an import the index does not hold as a fact is only in the import table. Without the index's
        # reference from the one file to the other, the bind no longer lists the pair and the check still does.
        fewer = fixture.load(self.base / "fewer.db", commit=self.commit)
        shapes.change(fewer, "DELETE FROM edges WHERE source IN (SELECT id FROM nodes WHERE file_path = 'shapes/render.py') "
                             "AND target IN (SELECT id FROM nodes WHERE file_path = 'shapes/draw.py')")
        self.assertEqual(bind_understanding(self.root, self.manifest, fewer)["report"]["undeclared_pairs"], listed[:3])
        table = self.pairs(everything, fewer)
        self.assertEqual(sorted(table), listed)
        self.assertEqual(table["render -> draw"]["evidence"], ["import_table"])
        # Less: the bind has no selection, the check lists pairs of kept capabilities only. The default
        # selection leaves the second capability of each of the four pairs out, and the check lists none of them.
        default = plan_capabilities(self.root, self.manifest)
        self.assertEqual(sorted(default["excluded"]), sorted(CORE))
        report = scope_check.check_scope(self.root, default, self.index)
        self.assertEqual(report["undeclared_dependencies"], [])
        # A pair whose first capability is kept is reported as a reference into what is left out (here by the
        # package's __init__.py); one whose first capability is left out is in no class.
        crossing = {(item["source_capabilities"][0], item["target_capabilities"][0])
                    for name in ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed")
                    for item in report[name]}
        self.assertEqual(crossing, {("core", "circle"), ("core", "plugins"), ("core", "square")})
        # A reference into a carried file is no pair of the check's, and stays one of the bind's.
        carried = {**self.manifest, "carry": ["shapes/draw.py"]}
        self.assertNotIn("render -> draw", self.pairs(plan_capabilities(self.root, carried, scope_preset="all"), self.index))
        self.assertIn("render -> draw", bind_understanding(self.root, carried, self.index)["report"]["undeclared_pairs"])


class RefusalWordsTests(Sample):
    def test_the_refusal_counts_pairs_of_files_and_says_what_lifts_it(self):
        # Rendering is kept and the text output it uses is left out: one pair.
        plan = plan_capabilities(self.root, self.manifest, excluded=["circle", "square", "plugins", "draw", "tools"])
        report = scope_check.check_scope(self.root, plan)
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("shapes/render.py", "shapes/draw.py")])
        self.assertEqual(scope_check.blocking(report),
                         ["1 pair of a kept file and a file it uses that only removed capabilities own (kept_uses_removed)"])
        # The number is the findings': one kept file that uses two such files is two pairs, not "2 kept files".
        # The report command is kept without what it declared to need, and uses the circle and the rendering.
        alone = shapes.manifest()
        next(item for item in alone["capabilities"] if item["id"] == "tools")["depends_on"] = ["core"]
        two = scope_check.check_scope(self.root, plan_capabilities(
            self.root, alone, excluded=["circle", "square", "plugins", "render", "draw"]), self.index)
        self.assertEqual([(item["source"], item["target"]) for item in two["kept_uses_removed"]],
                         [("tools/report.py", "shapes/circle.py"), ("tools/report.py", "shapes/render.py")])
        self.assertEqual(scope_check.blocking(two)[0],
                         "2 pairs of a kept file and a file it uses that only removed capabilities own (kept_uses_removed)")
        with self.assertRaises(scope_check.ScopeBlocked) as refused:
            scope_check.decide(report, scope_check.BLOCK)
        said = str(refused.exception)
        self.assertIn("Correct the manifest (a correction ends this review: bind and plan again, then start a new one)", said)
        self.assertIn("a written reason (scope_reason)", said)
        self.assertIn("A selection that keeps the capabilities whose files the kept files use is not refused for these "
                      "uses: selecting those capabilities back on this review needs no new manifest and no new review", said)
        self.assertNotIn("shapes/", said)
        # What the refusal says is so: the same manifest, planned with that capability kept, holds nothing.
        again = plan_capabilities(self.root, self.manifest, excluded=["circle", "square", "plugins", "tools"])
        self.assertEqual(again["manifest_sha256"], plan["manifest_sha256"])
        self.assertEqual(scope_check.decide(scope_check.check_scope(self.root, again), scope_check.BLOCK)["decision"], "clear")
        # A refusal for a missing bind alone offers no such way: no selection binds a manifest.
        everything = plan_capabilities(self.root, self.manifest, scope_preset="all")
        unbound = scope_check.check_scope(self.root, everything, self.index)
        self.assertEqual((unbound["kept_uses_removed"], unbound["bind_missing"]["holds"]), ([], True))
        with self.assertRaises(scope_check.ScopeBlocked) as refused:
            scope_check.decide(unbound, scope_check.BLOCK)
        self.assertIn("(bind_missing)", str(refused.exception))
        self.assertNotIn("selecting those capabilities back", str(refused.exception))
        # The remedy an answer carries for the class says the same of the two ways to keep the capability.
        remedy = scope_check.REMEDIES["kept_uses_removed"]
        self.assertIn("Selecting that capability, in the selection that is planned or on the page of a review, changes no "
                      "manifest: a review that is open takes the new selection as it is", remedy)
        self.assertIn("Making the capability required or a declared dependency of the one that uses it, or moving the file "
                      "to a kept capability, changes the manifest: bind and plan again, and start a new review", remedy)
        self.assertNotIn("The first two change the manifest", remedy)


class SameReviewTests(submissions.Fixture):
    """The review service of test_scope_submit: its core imports an optional module the default selection leaves out."""

    def review(self):
        self.served = self.controller("block")
        return self.serve(ReviewServer(self.served, auth_token=self.secret, document=b"<html>Review</html>",
                                       submit=submissions.KEPT))

    def page(self, server, key, excluded):
        body = {**self.selection(self.served, excluded), "operation_contract_digest": self.served.operation_contract_digest}
        return self.post(server, "/api/jobs", body, Authorization="Bearer " + self.secret, **{"Idempotency-Key": key})

    def test_a_refused_selection_is_made_again_with_the_capability_kept_on_the_same_review(self):
        server = self.review()
        status, answer = self.page(server, "page-request-0001", ["extra"])
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertIn("1 pair of a kept file and a file it uses that only removed capabilities own", answer["error"])
        self.assertIn("selecting those capabilities back on this review needs no new manifest and no new review", answer["error"])
        self.assertEqual(self.jobs(), [])
        # The page's Submit with the capability selected back: the same service, the same manifest, no reason.
        status, job = self.page(server, "page-request-0002", [])
        self.assertEqual((status, job["status"]), (202, "queued"))
        kept = self.record(job["job_id"])
        self.assertEqual((kept["decision"], kept["blocking"], kept["report"]["kept_uses_removed"]), ("clear", [], []))
        self.assertNotIn("reason", kept)
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual((saved["selection"]["excluded"], saved["selection"]["manifest_sha256"]),
                         ([], self.served.plan["manifest_sha256"]))

    def test_a_submission_without_the_page_pins_the_capability_on_the_same_review(self):
        server = self.review()

        def owner(**choice):
            return self.post(server, "/_control/submit", {**choice, "submit_code": submissions.CODE},
                             Authorization="Bearer " + server.control_token)
        status, answer = owner()
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        status, job = owner(locked=["extra"])
        self.assertEqual((status, job["status"]), (202, "queued"))
        kept = self.record(job["job_id"])
        self.assertEqual((kept["decision"], kept["blocking"]), ("clear", []))
        self.assertNotIn("reason", kept)


class DriftReportTests(unittest.TestCase):
    """What the report site of a delivery says of files of removed capabilities in the delivered code. These
    jobs run: a stand-in runner writes the candidate (the tiny repository of test_execution_server)."""

    def setUp(self):
        import test_execution_server as fixtures
        fixtures.ReviewHTTPTests.setUp(self)  # a core and an optional module, which the selection leaves out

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
        self.assertEqual(record["status"], "completed_with_gaps", record)
        [site] = sorted((self.state / "jobs" / "jobs" / job["job_id"]).glob("report-site-*"))
        return record, json.loads((site / "data.json").read_text())["summary"]

    def test_the_report_of_a_delivery_that_holds_a_removed_capabilitys_file_again_says_so_in_two_counts(self):
        write = ("from pathlib import Path\nimport sys\nsys.stdin.read()\np=Path(sys.argv[1])\n"
                 "(p/'core.py').write_text('def answer():\\n    return 42\\n')\n")
        back = write + "(p/'extra.py').write_text('def optional():\\n    return True\\n')\n"
        record, summary = self.delivered(back)
        self.assertEqual(record["result"]["scope_drift"], {"files": 1, "capabilities": {"extra": 1}})
        self.assertEqual(record["result"]["report_site"]["status"], "generated")
        # The report's record of it: how many files, of how many capabilities, and no name of either. (The
        # report lists the delivered files as it always did: this job has no mapping, so the file stands among
        # the unmapped ones, and nothing there says that it is one of a removed capability.)
        self.assertEqual(summary["scope_drift"], {"files": 1, "capabilities": 1})
        self.assertIn("extra.py", summary["unmapped_candidate_files"])
        # A delivery of the selection alone hands its report the verification as it is: no such key.
        record, summary = self.delivered(write)
        self.assertNotIn("scope_drift", record["result"])
        self.assertNotIn("scope_drift", summary)

    def test_what_a_delivery_hands_its_report_is_the_verification_and_two_counts(self):
        from nanolize.job_tools import deliver
        verification = {"operation": "capability_verification", "status": "checks_passed"}
        self.assertIs(deliver.reported_verification(verification, {}), verification)
        told = deliver.reported_verification(verification, {"scope_drift": {"files": 4, "capabilities": {"extra": 3, "more": 1}}})
        self.assertEqual(told, {**verification, "scope_drift": {"files": 4, "capabilities": 2}})
        self.assertNotIn("scope_drift", verification)  # the delivery's own record is not changed


if __name__ == "__main__":
    unittest.main()
