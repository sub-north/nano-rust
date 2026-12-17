# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What of a job's scope baseline a visitor can read: counts and capability ids, and no name.

A delivery's result is in the job's public record, which the review service's job route serves
whole and a public review relays to every visitor. The job's own record of its scope baseline
names files, lines, names and modules of production code, checks and their cases: none of that
may be in the result, in the route's answer or in the report site. A real controller job, driven
one tool call at a time, whose record is given such names before its seal."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import test_next_candidates as candidates
from nanolize import run_dashboard, scope_baseline
from nanolize.execution_server import ReviewServer

# What only the owner may read, each where the job's record keeps it.
PATH, LINE, SYMBOL, MODULE = "pkg/kept_of_the_owner/painter.py", 987654321, "PainterOfTheOwner", "pkg.removed_of_the_owner.brush"
CHECK, CASE = "tests/test_of_the_owner.py::test_named_by_the_owner", "case_named_by_the_owner"
RESOURCE = "configs/zoo_of_the_owner.yaml"
HIDDEN = (PATH, str(LINE), SYMBOL, MODULE, CHECK, CASE, RESOURCE, "of_the_owner", "by_the_owner")
TOKEN = "scope-baseline-public-" + "t" * 48


def named(record):
    """``record`` with a failing check, a boundary violation and a blocking file that name what only
    the owner may read: a path and a module also where a capability's id stands."""
    return {**record, "status": "failed",
            "checks": {**record["checks"],
                       CHECK: {"cases": [CASE, "another_" + CASE], "exit_code": 1, "attributed": True, "batch": "original",
                               "missing": {"file": RESOURCE, "module": MODULE, "name": SYMBOL, "more": 2,
                                           "capabilities": ["extra", PATH, MODULE]}},
                       "registration::" + CASE: {"cases": None, "exit_code": 1, "attributed": False, "batch": "designed",
                                                 "missing": None}},
            "violations": [{"path": PATH, "line": LINE, "name": SYMBOL, "removed_module": MODULE,
                            "capabilities": ["extra", PATH], "level": "module", "at_import": True, "uses_deferred": False,
                            "used_at_lines": [LINE]},
                           {"path": PATH, "line": LINE + 1, "name": SYMBOL, "removed_module": MODULE, "capabilities": [MODULE],
                            "level": "function", "at_import": False, "uses_deferred": True, "used_at_lines": [LINE + 1]}],
            "blocking": {PATH: [MODULE]},
            "edits": {PATH: [{"line": LINE, "end_line": LINE, "kind": "statement_removed", "names": [SYMBOL], "after": "pass"}]},
            "removed": {"source": {PATH: ["extra"]}, "resources": {RESOURCE: ["extra"]}},
            "tree": {**record["tree"], "namespaces": [MODULE], "unread": 2}}


class DeliveredTests(candidates.NextJob, unittest.TestCase):
    """A controller job that delivers, with a scope baseline whose record names what the owner alone reads."""

    def controller(self, **options):
        self.service = candidates.NextJob.controller(self, **options)  # the review's controller: it answers the job route
        return self.service

    def call(self, name, **params):
        if name == "seal_contract":
            # The capture made the record; the seal freezes it as it stands now, names and all.
            path = self.job_dir / scope_baseline.RECORD
            self.real = json.loads(path.read_text())
            path.write_text(json.dumps(named(self.real)))
        return super().call(name, **params)

    def route(self, job_id):
        """The answer of the review service's job route, as its page and a public review's gateway get it."""
        server = ReviewServer(self.service, api_only=True, auth_token=TOKEN, document=b"<html>Review</html>")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        asked = Request(server.url + "/api/jobs/" + job_id, headers={"Authorization": "Bearer " + TOKEN})
        with build_opener(ProxyHandler({})).open(asked, timeout=30) as answer:  # this machine's service, never a proxy
            return answer.status, answer.read()

    def test_a_delivery_says_its_scope_baseline_in_counts_and_ids_wherever_a_visitor_reads(self):
        self.start(max_attempts=3)
        # The fixture's selection removes a capability with a file of its own, so its freeze made a scope baseline.
        self.assertEqual((self.real["status"], self.real["checks"], self.real["tree"]["removed_source"]), ("passed", {}, 1))
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        delivered = self.call("deliver", reason="Nothing more can be closed", require="best_reachable")
        self.assertEqual(delivered["outcome"], "completed_with_gaps", delivered)
        # The job's own record still names everything: it is the owner's, and the seal froze it.
        kept = (self.job_dir / scope_baseline.RECORD).read_text()
        for hidden in HIDDEN:
            self.assertIn(hidden, kept, hidden)
        self.assertIn(str(self.job_dir / scope_baseline.RECORD), self.sealed()["frozen_hashes"])
        # The public record: how the baseline stands, counts, and the ids of capabilities the plan removes. A path
        # or a module that stands where an id does is not one of them and is not said.
        public = (self.job_dir / "public.json").read_text()
        said = json.loads(public)["result"]["scope_baseline"]
        tree = {key: self.real["tree"][key] for key in ("removed_source", "removed_resources", "files_changed",
                                                         "statements_removed", "statements_shortened")}
        self.assertEqual(said, {"status": "failed", "checks": 2, "attributed": 1, "cases_lost": 2, "blocking": 1, "unread": 2,
                                "violations": 2, "violations_at_import": 1, "removed_capabilities": ["extra"],
                                "violation_capabilities": ["extra"], "tree": tree})
        self.assertEqual(tree["removed_source"], 1)
        for hidden in HIDDEN:
            self.assertNotIn(hidden, public, hidden)
        # The job route answers with that record, whole.
        status, body = self.route(self.config["job_id"])
        self.assertEqual((status, json.loads(body)["result"]["scope_baseline"]), (200, said))
        for hidden in HIDDEN:
            self.assertNotIn(hidden.encode(), body, hidden)
        # The report site: every file of it. (It was given nothing of the record before either: this holds the line.)
        site = Path(json.loads((self.job_dir / "report-site.json").read_text())["site_dir"])
        files = [path for path in site.rglob("*") if path.is_file()]
        self.assertIn(site / "index.html", files)
        for path in files:
            data = path.read_bytes()
            for hidden in HIDDEN:
                self.assertNotIn(hidden.encode(), data, (path.name, hidden))
        # The run page's delivery stage is given of those counts what it shows, whole: nothing is "20 or more".
        shown = run_dashboard._job_view(json.loads(public), {"extra"})["result"]["scope_baseline"]
        self.assertEqual(shown, {"status": "failed", "checks": 2, "attributed": 1, "cases_lost": 2, "unread": 2, "blocking": 1,
                                 "violations": 2, "violations_at_import": 1, "removed_capabilities": ["extra"],
                                 "removed_capabilities_total": 1, "violation_capabilities": ["extra"],
                                 "violation_capabilities_total": 1, "tree": tree})
        # The capture's own result is journaled, and the controller's context is made of the journal: it holds the
        # record in counts and capability ids too, and no list of places. (Before: a summary with each failing
        # check by its alias and each place in kept code by file, line and name.)
        captured = next(op["result"]["scope_baseline"] for op in self.job_state().history if op["tool"] == "capture_baseline")
        self.assertNotIn("failing", captured)
        self.assertEqual((captured["violations"], captured["blocking"], captured["checks"]), (0, 0, 0))


class CountsTests(unittest.TestCase):
    """scope_baseline.counts: every value by its name and type, every list whole, ids held to the plan's."""

    def test_a_record_is_counted_whole_and_names_nothing(self):
        record = named({"schema_version": 1, "status": "passed", "checks": {}, "runs": [],
                        "tree": {"removed_source": 345, "removed_resources": 140, "files_changed": 6, "statements_removed": 17,
                                 "statements_shortened": 3, "head": "f" * 40}})
        many = {"checks": {"check::%d" % number: {"cases": [CASE] * 3, "attributed": number < 30,
                                                  "missing": {"module": MODULE, "capabilities": ["removed-%d" % (number % 4)]}}
                           for number in range(45)},
                "violations": [{"path": PATH, "line": LINE, "at_import": number % 3 == 0,
                                "capabilities": ["removed-9", "removed-%d" % (number % 3), PATH]} for number in range(61)],
                "blocking": {PATH + str(number): [MODULE] for number in range(23)}}
        removed = ["removed-%d" % number for number in range(10)]
        said = scope_baseline.counts({**record, **many}, removed)
        # A summary names twenty of a kind (MAX_NAMED); the counts are the record's own.
        self.assertEqual(said, {"status": "failed", "checks": 45, "attributed": 30, "cases_lost": 90, "blocking": 23, "unread": 2,
                                "violations": 61, "violations_at_import": 21,
                                "removed_capabilities": ["removed-0", "removed-1", "removed-2", "removed-3"],
                                # In the order the record names them, as the run page shows them of the record.
                                "violation_capabilities": ["removed-9", "removed-0", "removed-1", "removed-2"],
                                "tree": {"removed_source": 345, "removed_resources": 140, "files_changed": 6,
                                         "statements_removed": 17, "statements_shortened": 3}})
        # An id is one the plan removes, or it is not said: without the plan's ids there is none.
        for none in ((), None, "removed-1", {"removed-1": 1}, 7):
            self.assertEqual([scope_baseline.counts({**record, **many}, none)[key]
                              for key in ("removed_capabilities", "violation_capabilities")], [[], []], none)
        self.assertEqual(scope_baseline.counts(record, {"extra", 7})["removed_capabilities"], ["extra"])

    def test_what_is_no_record_says_nothing_and_a_damaged_one_raises_nothing(self):
        for none in (None, [], "failed", 3):
            self.assertIsNone(scope_baseline.counts(none, ["extra"]))
        empty = {"status": None, "checks": 0, "attributed": 0, "cases_lost": 0, "blocking": 0, "unread": 0, "violations": 0,
                 "violations_at_import": 0, "removed_capabilities": [], "violation_capabilities": [], "tree": {}}
        self.assertEqual(scope_baseline.counts({}, ["extra"]), empty)
        odd = {"status": [PATH],
               "checks": {"a": PATH, "b": {"attributed": "yes", "cases": CASE, "missing": [PATH]},
                          "c": {"attributed": True, "cases": {CASE: 1}, "missing": {"capabilities": PATH}},
                          "d": {"attributed": True, "cases": [CASE],
                                "missing": {"capabilities": [7, None, ["extra"], "extra"]}}},
               "violations": [PATH, None, 3, {"at_import": "yes", "capabilities": "extra"},
                              {"at_import": True, "capabilities": {"extra": 1}}],
               "blocking": [PATH],
               "tree": {"unread": True, "removed_source": "9", "files_changed": -1, "statements_removed": 2.0,
                        "statements_shortened": 4, "head": PATH}}
        said = scope_baseline.counts(odd, ["extra"])
        self.assertEqual(said, {**empty, "checks": 3, "attributed": 2, "cases_lost": 1, "violations": 2, "violations_at_import": 1,
                                "removed_capabilities": ["extra"], "tree": {"statements_shortened": 4}})
        # A status is one a record can have, or none: the page's own list is this one.
        self.assertEqual(scope_baseline.STATES, run_dashboard._SCOPE_BASELINE_STATES)
        self.assertEqual(scope_baseline._TREE_COUNTS, run_dashboard._SCOPE_BASELINE_TREE)
        for status in scope_baseline.STATES:
            self.assertEqual(scope_baseline.counts({"status": status})["status"], status)

    def test_a_delivery_of_a_job_without_a_record_says_nothing_of_one(self):
        from nanolize.job_tools import deliver
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        job_dir, result = Path(tmp.name), {}
        deliver._scope_baseline(job_dir, {"selection": {"removed": ["extra"]}}, result)
        self.assertEqual(result, {})
        # A record, and a plan that names no removed capability (an old one, a damaged one): the counts, and no id.
        (job_dir / scope_baseline.RECORD).write_text(json.dumps(named({"checks": {}, "tree": {"removed_source": 1}, "runs": []})))
        for plan in ({}, {"selection": None}, {"selection": ["extra"]}, {"selection": {"removed": None}}, None):
            result = {}
            deliver._scope_baseline(job_dir, plan, result)
            self.assertEqual((result["scope_baseline"]["checks"], result["scope_baseline"]["removed_capabilities"]), (2, []), plan)
            for hidden in HIDDEN:
                self.assertNotIn(hidden, json.dumps(result), hidden)
        deliver._scope_baseline(job_dir, {"selection": {"removed": ["extra", "another"]}}, result)
        self.assertEqual(result["scope_baseline"]["removed_capabilities"], ["extra"])

if __name__ == "__main__":
    unittest.main()
