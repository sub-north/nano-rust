# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a run had a structure index, as its job says it in what it delivers.

Before: a run that went on without the structure index, or with a manifest that was not bound to
it, said so only where its host agent chose to: nothing the job delivered did. A delivery now reads
it from what the job itself holds (the block of the manifest it ran on, else the job's own record
of the scope check its Submit made), puts it into its result as ``structure_index`` (which
execution_job_status returns with the finished job), and the report site says it in one sentence.

The states are read here from real reports of the scope check, from the records that real
submissions leave in their jobs, and from real deliveries. The sample project and its recorded
index are the structure-index fixture's; no test runs the indexing tool or uses the network.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import code_index_fixture as fixture
import test_next_candidates as candidates
import understanding_fixture as shapes
from nanolize import scope_check
from nanolize.capabilities import plan_capabilities
from nanolize.execution import ExecutionController
from nanolize.execution_server import _scope_checked
from nanolize.job_tools import deliver, ledger
from nanolize.understanding import bind_understanding

STALE = "UPDATE files SET content_hash = 'x' WHERE path = 'shapes/base.py'"  # an index of other file contents


def manifest():
    """The fixture's manifest with what each required leaf prints, so that a job of the default selection can start."""
    made = shapes.manifest()
    made["checks"] += [
        {"name": "base-shape", "capabilities": ["base"], "compare": "output",
         "argv": [sys.executable, "-B", "-c", "from shapes import Shape; print(Shape.__name__)"]},
        {"name": "core-names", "capabilities": ["core"], "compare": "output",
         "argv": [sys.executable, "-B", "-c", "import shapes; print(sorted(shapes.__all__))"]}]
    return made


class Sample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-index-state-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Path(cls.directory.name)
        cls.root, cls.index, cls.commit = shapes.checkout(cls.base)
        cls.manifest = manifest()
        cls.plan = plan_capabilities(cls.root, cls.manifest)
        bound = bind_understanding(cls.root, cls.manifest, cls.index)
        assert bound["status"] == "bound", bound
        cls.bound = bound["manifest"]
        cls.stale = fixture.load(cls.base / "stale.db", commit=cls.commit)
        shapes.change(cls.stale, STALE)


class StateTests(Sample):
    """scope_check.structure_index, from the manifest and from reports the scope check really makes."""

    def state(self, plan, *arguments, **named):
        return scope_check.structure_index(plan["manifest"], {"report": scope_check.check_scope(self.root, plan, *arguments, **named)})

    def test_a_manifest_with_the_binds_block_is_bound_whatever_a_record_says(self):
        plan = plan_capabilities(self.root, self.bound)
        self.assertEqual(scope_check.structure_index(plan["manifest"]), {"state": "bound", "reason": None})
        self.assertEqual(self.state(plan, self.index), {"state": "bound", "reason": None})
        # Also against a record that speaks of another manifest, or of nothing: the block is what the job ran on.
        for record in ({"report": scope_check.check_scope(self.root, self.plan)}, {"report": {"status": "unavailable"}}, {}):
            self.assertEqual(scope_check.structure_index(plan["manifest"], record), {"state": "bound", "reason": None})
        # A block that is no bind's (another provider, the schema of an earlier version) is none.
        for block in ({**self.bound["understanding"], "provider": "other"}, {**self.bound["understanding"], "schema_version": 1},
                      "bound", None):
            self.assertEqual(scope_check.structure_index({**self.manifest, "understanding": block}),
                             {"state": "unknown", "reason": None})

    def test_an_index_that_was_read_and_no_block_is_unbound_with_the_reason(self):
        # The manifest could have been bound: the class of that name holds, and that is the reason.
        report = scope_check.check_scope(self.root, self.plan, self.index)
        self.assertEqual((report["index"], report["bind_missing"]), ("read", {"holds": True, "state": "unbound"}))
        self.assertEqual(self.state(self.plan, self.index), {"state": "unbound", "reason": "bind_missing"})
        # A bind would refuse: the reason is the bind's own code. Here a file Git does not hold lies in the checkout.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-index-state-"))) / "project"
        fixture.project(root)
        (root / ".coverage").write_text("left by a test run\n")
        plan = plan_capabilities(root, self.manifest)
        report = scope_check.check_scope(root, plan, self.index)
        # The report keeps the bind's code and not its detail, which names the file: a job keeps the report.
        self.assertEqual((report["index"], report["bind_missing"]), ("read", {"holds": False, "state": "source_untracked"}))
        found = scope_check.structure_index(plan["manifest"], {"report": report})
        self.assertEqual(found, {"state": "unbound", "reason": "source_untracked"})
        # A manifest without checks is never bound.
        bare = plan_capabilities(self.root, {**self.manifest, "checks": []})
        self.assertEqual(self.state(bare, self.index), {"state": "unbound", "reason": "no_checks"})

    def test_a_check_that_read_no_index_is_none_with_the_reason_where_one_was_there(self):
        self.assertEqual(self.state(self.plan), {"state": "none", "reason": None})
        empty = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-index-state-")))
        self.assertEqual(self.state(self.plan, state_root=empty), {"state": "none", "reason": None})
        # An index that was given and cannot be used: why, by the code the report has for it.
        report = scope_check.check_scope(self.root, self.plan, self.stale)
        self.assertEqual(report["index"], "index_not_current")
        self.assertEqual(self.state(self.plan, self.stale), {"state": "none", "reason": "index_not_current"})
        self.assertEqual(self.state(self.plan, self.base / "absent.db"), {"state": "none", "reason": "index_missing"})

    def test_a_job_without_a_record_or_with_a_check_that_was_not_made_does_not_know(self):
        for record in (None, {}, {"report": None}, {"mode": "report"}, "none", {"report": {"index": "none"}},
                       {"report": {"operation": "scope_check", "index": "none"}}):  # no counts: no report of a check
            with self.subTest(record=record):
                self.assertEqual(scope_check.structure_index(self.manifest, record), {"state": "unknown", "reason": None})
        missing = scope_check.unavailable(OSError("the disk went away"))
        self.assertEqual(scope_check.structure_index(self.manifest, {"report": missing}),
                         {"state": "unknown", "reason": "scope_check_unavailable"})
        self.assertNotIn("disk", json.dumps(scope_check.structure_index(self.manifest, {"report": missing})))
        self.assertEqual(scope_check.structure_index(None), {"state": "unknown", "reason": None})

    def test_only_a_state_and_a_code_leave_the_record(self):
        report = scope_check.check_scope(self.root, self.plan, self.index)
        self.assertEqual(set(scope_check.structure_index(self.manifest, {"report": report})), {"state", "reason"})
        # Whatever a record holds where a code belongs: text that is no code is not passed on.
        for word in ("shapes/secret.py", "/srv/owner/project", "Index Not Current", "index-not-current", "", 7, None,
                     ["index_not_current"], "x" * 80):
            with self.subTest(word=word):
                named = {**report, "index": word}
                expected = {"state": "none", "reason": None} if isinstance(word, str) else {"state": "unknown", "reason": None}
                self.assertEqual(scope_check.structure_index(self.manifest, {"report": named}), expected)
                refused = {**report, "bind_missing": {"holds": False, "state": word, "detail": "shapes/secret.py"}}
                self.assertEqual(scope_check.structure_index(self.manifest, {"report": refused}),
                                 {"state": "unbound", "reason": None})
        self.assertEqual(scope_check.STRUCTURE_INDEX_STATES, ("bound", "unbound", "none", "unknown"))


class JobRecordTests(Sample):
    """What a delivery reads: the record a real submission leaves in its job (no worker is started)."""

    def submitted(self, manifest, setting, state=None):
        """(the job's directory, its controller's plan) for a submission of ``manifest``'s default selection
        to a review whose scope check is ``setting`` (None: a review that asked for none; a function: what a
        review makes of the store of its state directory when it starts). The plan is the review's: a job's
        own plan is its submission's, of the same manifest."""
        state = state or Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-index-state-jobs-")))
        runner = state / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        options = dict(allow_execution=True, strategy="fixed", runner_argv=[sys.executable, str(runner), "{worktree}"])
        if callable(setting):
            setting = setting(ExecutionController(self.root, manifest, state / "jobs", **options))
        with patch.object(ExecutionController, "_start", return_value=None):
            controller = ExecutionController(self.root, manifest, state / "jobs", scope_check=setting, **options)
            plan = controller.plan
            job = controller.submit({"schema_version": 3, "manifest_sha256": plan["manifest_sha256"], "retain_percent": 50,
                                     "locked": [], "excluded": plan["excluded"]}, "request-0001")
        return state / "jobs" / "jobs" / job["job_id"], plan

    def test_the_job_of_a_review_that_asked_for_no_check_does_not_know(self):
        directory, plan = self.submitted(self.manifest, None)
        self.assertFalse((directory / scope_check.JOB_RECORD).exists())
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "unknown", "reason": None})

    def test_the_job_of_a_review_that_read_no_index_says_none(self):
        directory, plan = self.submitted(self.manifest, {"mode": "report", "index": None})
        self.assertEqual(json.loads((directory / scope_check.JOB_RECORD).read_text())["report"]["index"], "none")
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "none", "reason": None})
        # An index the review had read and that can no longer be used when the Submit comes (here: the file
        # holds other contents by then): none, with why.
        directory, plan = self.submitted(self.manifest, {"mode": "report", "index": str(self.stale)})
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "none", "reason": "index_not_current"})

    def test_the_report_of_a_job_without_an_index_is_given_the_classes_that_cost_its_scope_check(self):
        # The result keeps its two words. What the report site is given also names, from the job's own record
        # of the check, the classes the check did not make and the ones it made from the import table alone.
        cost = {"missing": list(scope_check.INDEX_ONLY), "reduced": list(scope_check.INDEX_REDUCED)}
        for setting, reason in (({"mode": "report", "index": None}, None),
                                ({"mode": "report", "index": str(self.stale)}, "index_not_current")):
            directory, plan = self.submitted(self.manifest, setting)
            found = deliver.structure_index(directory, plan)
            self.assertEqual(found, {"state": "none", "reason": reason})
            kept = json.loads((directory / scope_check.JOB_RECORD).read_text())
            # The job's record: the report under "report", beside what the Submit decided (the skill says so).
            self.assertEqual(set(kept), {"mode", "blocking", "decision", "report"})
            self.assertEqual((kept["report"]["operation"], kept["report"]["without_index"]), ("scope_check", cost))
            self.assertEqual(deliver.reported_structure_index(directory, found), {**found, "without_index": cost})
            self.assertEqual(found, {"state": "none", "reason": reason})  # the result's record is not changed
        # Names of the check's classes alone, each once, in the check's order, whatever the record holds.
        record = json.loads((directory / scope_check.JOB_RECORD).read_text())
        record["report"]["without_index"] = {"missing": ["hints", "shapes/draw.py", "hints", {"path": "x"}, "runs_at_import"],
                                             "reduced": "kept_uses_removed", "files": ["shapes/draw.py"]}
        (directory / scope_check.JOB_RECORD).write_text(json.dumps(record))
        self.assertEqual(deliver.reported_structure_index(directory, found),
                         {**found, "without_index": {"missing": ["runs_at_import", "hints"], "reduced": []}})
        # A record that names no class, one that cannot be read and a job without one add nothing.
        for text in (json.dumps({**record, "report": {**record["report"], "without_index": {"missing": [], "reduced": []}}}),
                     json.dumps({**record, "report": {key: value for key, value in record["report"].items()
                                                      if key != "without_index"}}), "not json"):
            (directory / scope_check.JOB_RECORD).write_text(text)
            self.assertEqual(deliver.reported_structure_index(directory, found), found)
        (directory / scope_check.JOB_RECORD).unlink()
        self.assertEqual(deliver.reported_structure_index(directory, found), found)
        # Every other state goes to the report as it is, and so does no state: a check that read an index
        # lost nothing, and the record is not read for it.
        directory, plan = self.submitted(self.manifest, {"mode": "report", "index": str(self.index)})
        unbound = deliver.structure_index(directory, plan)
        self.assertEqual(unbound["state"], "unbound")
        for given in (unbound, {"state": "bound", "reason": None}, {"state": "unknown", "reason": None}, None):
            self.assertEqual(deliver.reported_structure_index(directory, given), given)

    def test_a_store_whose_index_the_review_could_not_use_leaves_none_without_a_reason(self):
        # The review reads the store once and hands its submissions the index it read, or none. Over a store
        # whose only index is of other file contents it says why it read none; its submissions are checked
        # without an index and say none, and so does the job: the reason stays in the review's own record.
        state = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-index-state-store-")))
        shapes.store(state, self.stale, receipt=shapes.built_receipt(self.root, self.stale))
        seen = {}

        def review(controller):
            seen["report"], index = _scope_checked(controller, state)
            return {"mode": "report", "index": index}
        directory, plan = self.submitted(self.manifest, review, state)
        self.assertEqual(seen["report"]["index"], "index_not_current")
        self.assertEqual(json.loads((directory / scope_check.JOB_RECORD).read_text())["report"]["index"], "none")
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "none", "reason": None})
        # The same review over a store whose index is current hands it on, and the job of the unbound manifest says so.
        state = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-index-state-store-")))
        stored = shapes.store(state, self.index, root=self.root)
        directory, plan = self.submitted(self.manifest, review, state)
        self.assertEqual(seen["report"]["index"], "read")
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "unbound", "reason": "bind_missing"})
        self.assertTrue(stored.is_file())

    def test_the_job_of_an_unbound_manifest_whose_review_read_an_index_says_unbound(self):
        directory, plan = self.submitted(self.manifest, {"mode": "report", "index": str(self.index)})
        record = json.loads((directory / scope_check.JOB_RECORD).read_text())
        self.assertEqual((record["report"]["index"], record["report"]["bind_missing"]["holds"]), ("read", True))
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "unbound", "reason": "bind_missing"})

    def test_the_job_of_a_bound_manifest_says_bound(self):
        directory, plan = self.submitted(self.bound, {"mode": "report", "index": str(self.index)})
        self.assertEqual(json.loads((directory / scope_check.JOB_RECORD).read_text())["report"]["bind_missing"]["state"], "bound")
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "bound", "reason": None})
        # Bound is the manifest's own word: a bound job whose review asked for no check says it too (and its
        # report carries it: only a job that does not know gets the report it always got).
        directory, plan = self.submitted(self.bound, None)
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "bound", "reason": None})

    def test_a_check_that_could_not_be_made_and_a_record_that_cannot_be_read_claim_nothing(self):
        with patch.object(scope_check, "check_scope", side_effect=OSError("the disk went away")):
            directory, plan = self.submitted(self.manifest, {"mode": "report", "index": str(self.index)})
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "unknown", "reason": "scope_check_unavailable"})
        (directory / scope_check.JOB_RECORD).write_text("not json")
        self.assertEqual(deliver.structure_index(directory, plan), {"state": "unknown", "reason": None})
        self.assertEqual(deliver.structure_index(directory, {}), {"state": "unknown", "reason": None})


class DeliveryTests(unittest.TestCase):
    """Real deliveries of a fixed job (a stand-in runner writes the candidate): the result a job's status
    returns and the report site that the delivery writes."""

    def setUp(self):
        import test_execution_server as fixtures
        fixtures.ReviewHTTPTests.setUp(self)  # the tiny repository: a core and an optional module, left out

    def delivered(self, setting):
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", allow_execution=True,
                                         runner_argv=self.argv, strategy="fixed", scope_check=setting)
        job = controller.submit({key: value for key, value in self.selection.items() if key != "operation_contract_digest"},
                                "request-" + ("checked" if setting else "unchecked"))
        deadline = time.monotonic() + 180
        record = controller.status(job["job_id"])
        while record["status"] not in {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed",
                                       "cancelled"} and time.monotonic() < deadline:
            time.sleep(.2)
            record = controller.status(job["job_id"])
        self.assertEqual(record["status"], "completed_with_gaps", record)
        directory = self.state / "jobs" / "jobs" / job["job_id"]
        [site] = sorted(directory.glob("report-site-*"))
        return record, directory, site

    def test_a_delivery_says_in_its_result_and_in_its_report_that_the_job_ran_without_an_index(self):
        record, directory, site = self.delivered({"mode": "report", "index": None})
        # What execution_job_status returns for the finished job is this record (ExecutionController.status).
        self.assertEqual(record["result"]["structure_index"], {"state": "none", "reason": None})
        self.assertEqual(json.loads((directory / "public.json").read_text())["result"]["structure_index"],
                         {"state": "none", "reason": None})
        self.assertEqual(record["result"]["report_site"]["status"], "generated")
        # The report also names what the missing index cost the scope check: the classes it did not make and
        # the ones it made from the import table alone, by their names.
        said = {"state": "none", "reason": None, "without_index": {"missing": list(scope_check.INDEX_ONLY),
                                                                   "reduced": list(scope_check.INDEX_REDUCED)}}
        summary = json.loads((site / "data.json").read_text())["summary"]
        self.assertEqual(summary["structure_index"], said)
        page = (site / "index.html").read_text()
        embedded = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', page, re.S).group(1))
        self.assertEqual(embedded["report"]["summary"]["structure_index"], said)
        # The job's own record of the check is read for it; nothing of the record but the two words is passed
        # on in the result, and nothing but them and the names of the check's classes in the report.
        kept = json.loads((directory / scope_check.JOB_RECORD).read_text())
        self.assertEqual(kept["report"]["index"], "none")
        self.assertEqual(kept["report"]["without_index"], said["without_index"])

    def test_the_delivery_of_a_job_without_a_record_has_no_such_key_and_its_report_says_nothing(self):
        record, directory, site = self.delivered(None)
        self.assertFalse((directory / scope_check.JOB_RECORD).exists())
        # A job whose review made no check does not know, and says nothing: its result has the keys it always had.
        self.assertEqual(deliver.structure_index(directory, self.controller.plan), {"state": "unknown", "reason": None})
        self.assertNotIn("structure_index", record["result"])
        self.assertNotIn("structure_index", json.loads((directory / "public.json").read_text())["result"])
        self.assertNotIn("structure_index", json.loads((site / "data.json").read_text())["summary"])


class ControllerDeliveryTests(candidates.NextJob, unittest.TestCase):
    """A controller job, tool by tool, whose author is test_next_candidates' offline runner: the delivery
    the job tools make (deliver_current), which every run of the skills ends with."""

    def delivered(self, **options):
        self.start(max_attempts=3, **options)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("deliver", reason="The candidate that passed")["outcome"], "completed_with_gaps")
        result = ledger.latest(self.job_state(), "delivery")[1]["result"]
        self.assertEqual(json.loads((self.job_dir / "public.json").read_text())["result"].get("structure_index"),
                         result.get("structure_index"))
        [site] = sorted(self.job_dir.glob("report-site-*"))
        return result, json.loads((site / "data.json").read_text())["summary"]

    def test_the_delivery_of_a_controller_job_says_it_as_that_of_a_fixed_job_does(self):
        result, summary = self.delivered(scope_check={"mode": "report", "index": None})
        self.assertEqual(json.loads((self.job_dir / scope_check.JOB_RECORD).read_text())["report"]["index"], "none")
        self.assertEqual(result["structure_index"], {"state": "none", "reason": None})
        self.assertEqual(summary["structure_index"], {"state": "none", "reason": None, "without_index": {
            "missing": list(scope_check.INDEX_ONLY), "reduced": list(scope_check.INDEX_REDUCED)}})

    def test_a_controller_job_without_a_record_has_no_such_key_and_its_report_says_nothing(self):
        result, summary = self.delivered()
        self.assertFalse((self.job_dir / scope_check.JOB_RECORD).exists())
        self.assertNotIn("structure_index", result)
        self.assertNotIn("structure_index", summary)


if __name__ == "__main__":
    unittest.main()
