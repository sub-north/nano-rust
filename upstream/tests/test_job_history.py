# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History queries over a job's journal: complete ordered pages, a stable boundary, recoverable lookups."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import test_job_tools as tools
from nanolize import execution
from nanolize.effort_runner import _validate
from nanolize.job_tools import (JOURNAL, TOOLS, Refused, _append, begin_session, history, invoke, ledger, manage,
                                operation_id, operation_summary, read_journal)
from nanolize.strategies import controller as advice

QUERIES = ("get_run_state", "get_operation_status", "get_operation_history", "get_feedback_history")
CYCLE = ("run_checks", "compare_behavior", "record_unknown")


class HistoryTests(unittest.TestCase):
    """A bare controller job whose journal holds 61 operations of two sessions and two candidates."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-history-")
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        self.config = {"job_id": "a" * 32, "job_dir": str(self.job), "root": str(self.job),
                       "strategy": {"name": "controller"}}
        for session, candidate in ((1, "candidate-1"), (2, "candidate-2")):
            begin_session(self.job, "launch")
            for index in range(30):
                status, outcome = ("blocked", "blocked") if index % 10 == 9 else ("ok", "passed")
                _append(self.job, {"kind": "op", "session": session, "tool": CYCLE[index % 3],
                                   "caller": "strategy:controller", "params": {"index": index}, "status": status,
                                   "outcome": outcome, "result": {"outcome": outcome, "index": index,
                                                                  "evidence": {"stdout": "RAW OUTPUT"}},
                                   "candidate": candidate, "started_at": "t"})
            _append(self.job, {"kind": "decision", "session": session, "tool": "controller", "status": "ok",
                               "outcome": "applied", "result": {"round": session}})
        _append(self.job, {"kind": "op", "session": 2, "tool": "run_checks", "caller": "owner", "params": {},
                           "status": "error", "error": "OSError", "message": "disk full", "candidate": "candidate-2"})
        self.before = self.ops()  # seq 1 and 33 are sessions, 32 and 64 decisions, 65 the error

    def ops(self):
        return [entry for entry in read_journal(self.job) if entry["kind"] == "op"]

    def call(self, tool, /, **params):
        return invoke(self.config, tool, params)

    def test_every_operation_in_order_with_filters_and_a_boundary(self):
        self.assertEqual(len(self.before), 61)
        pages, offset, through = [], 0, None
        while offset is not None:
            pages.append(self.call("get_operation_history", offset=offset, through=through))
            offset, through = pages[-1]["next_offset"], pages[-1]["through"]
        self.assertEqual([(len(page["items"]), page["total"], page["next_offset"], page["through"]) for page in pages],
                         [(50, 61, 50, 65), (11, 61, None, 65)])
        self.assertEqual([item["id"] for page in pages for item in page["items"]],
                         [operation_id(op) for op in self.before])
        self.assertEqual(pages[0]["items"][0], {**operation_summary(self.before[0]), "params": {"index": 0},
                                                "result": {"outcome": "passed", "index": 0}})  # no raw evidence
        self.assertEqual(pages[1]["items"][-1]["message"], "disk full")

        def ids(**filters):
            page = self.call("get_operation_history", **{"limit": 200, "through": 65, **filters})
            self.assertEqual(page["total"], len(page["items"]))
            return [item["id"] for item in page["items"]]
        self.assertEqual(ids(candidate_id="candidate-1"), ["op-" + str(seq) for seq in range(2, 32)])
        self.assertEqual(len(ids(candidate_id="candidate-2")), 31)
        self.assertEqual(len(ids(name="compare_behavior")), 20)
        self.assertEqual(ids(status="blocked"), ["op-11", "op-21", "op-31", "op-43", "op-53", "op-63"])
        self.assertEqual(ids(status="error"), ["op-65"])
        self.assertEqual(ids(operation_id="op-34"), ["op-34"])
        self.assertEqual(ids(operation_id="op-32"), [])  # a decision line is no operation
        self.assertEqual(len(ids(candidate_id="candidate-2", name="run_checks", status="ok")), 9)
        self.assertEqual(ids(name="get_operation_history"), [])  # this test's own queries come after through
        self.assertEqual(ids(through=31), ids(candidate_id="candidate-1"))
        last = self.ops()[-1]["seq"]
        clamped = self.call("get_operation_history", through=10 ** 6)  # never past the call: paging on must end
        self.assertEqual((clamped["through"], clamped["total"]), (last, len(self.ops()) - 1))

    def test_paging_one_at_a_time_ends_although_each_query_is_journaled(self):
        seen, offset, through = [], 0, None
        for _ in range(len(self.before) + 1):
            page = self.call("get_operation_history", limit=1, offset=offset, through=through)
            seen += [item["id"] for item in page["items"]]
            offset, through = page["next_offset"], page["through"]
            if offset is None:
                break
        self.assertIsNone(offset)
        self.assertEqual(seen, [operation_id(op) for op in self.before])
        self.assertEqual(len(self.ops()), 2 * len(self.before))  # every query left its line
        # Without the boundary every query also counts the queries before it.
        totals = [self.call("get_operation_history", limit=1)["total"] for _ in range(2)]
        self.assertEqual(totals[1], totals[0] + 1)

    def test_a_query_in_history_shows_its_arguments_but_no_earlier_page(self):
        asked = self.call("get_operation_history", name="run_checks", limit=5)
        self.assertEqual(len(asked["items"]), 5)  # the caller gets the page
        receipt = operation_id(self.ops()[-1])
        shown = self.call("get_operation_status", operation_id=receipt)["operation"]
        keys = ("id", "tool", "caller", "status", "outcome", "params", "result")
        self.assertEqual({key: shown[key] for key in keys}, {
            "id": receipt, "tool": "get_operation_history", "caller": "owner", "status": "ok", "outcome": "page",
            "params": {"name": "run_checks", "limit": 5},
            "result": {"outcome": "page", "total": 21, "offset": 0, "next_offset": 5, "through": 65}})
        self.call("get_run_state")
        large = self.call("get_operation_history", limit=200)  # larger than the journal keeps (see ledger.STORED)
        self.assertEqual(len(large["items"]), large["total"])
        queries = self.call("get_operation_history", offset=61)["items"]
        self.assertEqual([item["tool"] for item in queries], ["get_operation_history", "get_operation_status",
                                                              "get_run_state", "get_operation_history"])
        self.assertEqual(queries[1]["result"], {"outcome": "found"})
        self.assertEqual(queries[2]["result"], {"outcome": "ok", "operations": 63, "candidate": None})
        self.assertEqual(queries[3]["result"], {"outcome": "page", "total": 64, "offset": 0, "next_offset": None,
                                                "through": 68, "stored": "result-1"})
        self.assertEqual(queries[3]["artifacts"], ["result-1"])
        self.assertLess(len(json.dumps(queries)), 4000)

    def test_operation_status_finds_reports_missing_and_refuses_malformed_ids(self):
        error = self.before[-1]
        self.assertEqual(self.call("get_operation_status", operation_id="op-65"), {"outcome": "found", "operation": {
            **operation_summary(error), "params": {}, "result": {}, "message": "disk full"}})
        for missing in ("op-1", "op-9999"):  # a session line, and no line at all
            result = self.call("get_operation_status", operation_id=missing)
            self.assertEqual((result["outcome"], result["operation_id"]), ("not_found", missing))
            self.assertIn("get_operation_history", result["hint"])
            self.assertEqual(self.ops()[-1]["status"], "ok")  # a normal result the caller recovers from
        for malformed in ("../escape", "op-0", "op-01", "op-x", "7 8", "op-7\n", ""):
            refused = self.call("get_operation_status", operation_id=malformed)
            self.assertEqual(refused["outcome"], "blocked", malformed)
            self.assertIn("op-<number>", refused["reason"])
            self.assertEqual(self.ops()[-1]["status"], "blocked")

    def test_a_strategys_agent_reads_only_the_outcome_of_a_call_the_owner_made_by_hand(self):
        by_hand = self.before[-1]  # op-65: the owner's run_checks, which failed with "disk full"
        for caller, own in (("owner", True), (advice.CALLER, False)):
            found = invoke(self.config, "get_operation_status", {"operation_id": "op-65"}, caller=caller)["operation"]
            page = invoke(self.config, "get_operation_history", {"operation_id": "op-65"}, caller=caller)["items"]
            self.assertEqual(page, [found])
            self.assertEqual(found, {**operation_summary(by_hand), "params": {}, "result": {}, "message": "disk full"}
                             if own else {**operation_summary(by_hand), "params": None, "result": {"outcome": None}})
        # A strategy's own calls stay whole for it.
        mine = invoke(self.config, "get_operation_status", {"operation_id": "op-2"}, caller=advice.CALLER)["operation"]
        self.assertEqual((mine["params"], mine["result"]), ({"index": 0}, {"outcome": "passed", "index": 0}))

    def test_a_damaged_line_in_a_controller_journal_is_not_a_query_result(self):
        journal = self.job / JOURNAL
        lines = journal.read_text().splitlines()
        lines[5] = lines[5][:-9]
        journal.write_text("\n".join(lines) + "\n")
        damaged = journal.read_bytes()
        for name, params in (("get_operation_status", {"operation_id": "op-2"}), ("get_operation_history", {}),
                             ("get_run_state", {})):
            with self.assertRaisesRegex(execution.CheckpointInvalid, "journal changed"):
                invoke(self.config, name, params)
        self.assertEqual(journal.read_bytes(), damaged)

    def test_page_bounds_are_refused_and_every_default_validates(self):
        for params in ({"limit": 0}, {"limit": 201}, {"limit": True}, {"limit": 1.5}, {"offset": -1}, {"through": -1},
                       {"status": "done"}):
            with self.assertRaises(ValueError):  # the parameter schema, before anything runs
                invoke(self.config, "get_operation_history", params)
            self.assertEqual(len(advice.parse([{"tool": "get_operation_history",
                                                "arguments_json": json.dumps(params)}])[1]), 1)
        self.assertEqual(self.ops(), self.before)
        for offset, limit in ((0, 0), (0, 201), (-1, 1), (0, True), (True, 1), (0, None)):
            with self.assertRaises(Refused):  # the shared page, for callers that skip the schema
                history.page([], offset, limit)
        self.assertEqual(history.page(list(range(5)), 4, 2),
                         {"outcome": "page", "items": [4], "total": 5, "offset": 4, "next_offset": None})
        self.assertEqual(history.page([1], 3, 1)["items"], [])
        statuses = TOOLS["get_operation_history"].params["properties"]["status"]["enum"]
        # not_triggered: the receipt of a controller's call whose condition was not met (plan S3).
        self.assertEqual(statuses, ["ok", "blocked", "error", "stopped", "cancelled", "invalid", "skipped", "not_triggered",
                                    "running", "interrupted", None])
        for name in QUERIES:
            spec = TOOLS[name]
            defaults = {key: parameter.default for key, parameter in inspect.signature(spec.fn).parameters.items()
                        if parameter.default is not parameter.empty}
            required = {key: "op-2" for key in spec.params.get("required", [])}  # operation_id has no default
            self.assertEqual(set(defaults) | set(required), set(spec.params["properties"]))
            _validate({**defaults, **required}, spec.params)
            call = {"tool": name, "arguments_json": json.dumps({**defaults, **required})}
            # A controller reads the same in its round (plan S8): its call is invalid, saying where.
            self.assertEqual(advice.parse([call])[2], ["call 1 (" + name + "): " + name + " is not in your tools "
                                                       "table: " + advice.HIDDEN_TOOLS[name]])
            self.assertTrue(spec.neutral and spec.requires is None and spec.effects == ("read_state",), name)
        self.assertEqual(self.call("get_operation_history", offset=0, limit=50, operation_id=None, candidate_id=None,
                                   name=None, status=None, through=None)["total"], 61)

    def test_a_fixed_job_is_answered_without_a_ledger(self):
        fixed = {key: value for key, value in self.config.items() if key != "strategy"}
        self.assertEqual(invoke(fixed, "get_run_state")["operations"], 61)
        self.assertEqual(invoke(fixed, "get_operation_history", {"limit": 1})["total"], 62)
        self.assertEqual(invoke(fixed, "get_operation_status", {"operation_id": "op-2"})["outcome"], "found")
        # Its lines name what they ran on, as every job's do since phase 5; a query saves no artifact.
        self.assertTrue(all("candidate" in op for op in self.ops()[61:]))
        self.assertFalse((self.job / ledger.ROOT).exists())


class FeedbackHistoryTests(unittest.TestCase):
    """Every recorded issue with all its observations, on the memory tests' bare job (real artifacts)."""

    CHECKS = tools.MemoryTests.CHECKS
    setUp = tools.MemoryTests.setUp
    observe = tools.MemoryTests.observe

    def call(self, **params):
        return invoke(self.config, "get_feedback_history", params)

    def test_every_issue_with_its_observations_and_each_filter(self):
        self.observe(1, a=False, b=False, c=False)
        self.observe(2, a=False, b=True, c=False)
        with tools.patch("nanolize.job_tools.read_state", return_value=self.state(2)):
            everything = self.call()
            self.assertEqual((everything["outcome"], everything["total"], everything["next_offset"]), ("page", 3, None))
            by_alias = {item["current_obligation_id"]: item for item in everything["items"]}
            a, b, c = (by_alias["candidate-check-%d" % n] for n in (1, 2, 3))
            self.assertEqual([item["status"] for item in b["observations"]], ["failed", "passed"])
            ids = lambda **filters: sorted(item["id"] for item in self.call(**filters)["items"])  # noqa: E731
            self.assertEqual(ids(status="unresolved"), sorted([a["id"], c["id"]]))
            self.assertEqual(ids(status="verified_resolved"), [b["id"]])
            self.assertEqual(ids(candidate_id="candidate-1"), sorted([a["id"], b["id"], c["id"]]))
            self.assertEqual(ids(candidate_id="candidate-3"), [])
            self.assertEqual(ids(capabilities=["extra"]), [c["id"]])
            self.assertEqual(ids(issue_ids=[b["id"]]), [b["id"]])
            self.assertEqual((self.call(limit=1)["next_offset"], self.call(limit=1, offset=2)["next_offset"]), (1, None))
            # A wrong selection is refused (an alias is not an issue id), and nothing but the query line is written.
            refused = self.call(issue_ids=["candidate-check-1"])
            self.assertEqual(refused["outcome"], "blocked")
            self.assertIn("recorded issue ids", refused["reason"])
        receipts = [entry for entry in read_journal(self.job) if entry.get("tool") == "get_feedback_history"]
        self.assertEqual({entry["status"] for entry in receipts}, {"ok", "blocked"})
        self.assertNotIn("items", history.view(receipts[0])["result"])  # history never embeds a page of history
        # Changed evidence is an integrity error, never a refused query.
        (self.job / "artifacts" / "checks-1.json").write_text("{}")
        self.config["root"] = str(self.job)  # the journal hides the job's private paths in an error's message
        with tools.patch("nanolize.job_tools.read_state", return_value=self.state(2)), \
                self.assertRaises(execution.CheckpointInvalid):
            self.call()

    def state(self, current):
        """The job state the memory tests build for candidate ``current`` (see MemoryTests.views)."""
        from nanolize import rewrite
        sealed = rewrite.authoring_snapshot(self.job / "authoring")
        job = tools.state("verified", current, config=self.config)
        ops = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")
        return tools.JobState(self.config, {**job.checkpoint, "authoring_files": sealed}, job.progress, ops, ops, 1)

    def test_before_the_contract_is_frozen_the_history_is_empty(self):
        self.assertEqual(self.call()["total"], 0)



class DrivenHistoryTests(unittest.TestCase):
    """History queries in a controller job driven by a scripted controller (see test_job_tools.JobToolTests)."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    drive = tools.JobToolTests.drive
    follow = staticmethod(tools.JobToolTests.follow)

    def test_a_round_reads_history_and_the_run_state_in_the_next_round(self):
        # A controller does not call the history queries (plan S8): the next round's workspace lists every
        # operation (history.jsonl) and its context holds the run state the owner's get_run_state gives below.
        def answer(context):
            if context["round"] == 2:
                return [("record_unknown", {"question": "Is zero a value?"}),
                        ("record_unknown", {"question": "Is None a value?", "status": "resolved"}),
                        ("request_clarification", {"question": "Is a false value present?"}), *self.follow(context)]
            return self.follow(context)
        job, result, contexts = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)  # neutral calls leave the job's steps alone
        prepared, step = contexts[1]["last_results"][0], contexts[1]["advice"]["step"]
        job_dir = self.private(job, "")
        lines = (job_dir / "controller" / "0003" / "workspace" / "history.jsonl").read_text().splitlines()
        self.assertEqual([(item["tool"], item["params"]) for item in map(json.loads, lines)],
                         [("create_workspace", {}), ("record_unknown", {"question": "Is zero a value?"}),
                          ("record_unknown", {"question": "Is None a value?", "status": "resolved"}),
                          ("request_clarification", {"question": "Is a false value present?"}),
                          (step["tool"], step["params"])])
        self.assertEqual(json.loads(lines[0])["id"], prepared["id"])
        early = contexts[2]
        self.assertEqual((early["job"]["phase"], early["head"]["candidate"], len(early["operations"])),
                         ("unfrozen", None, 5))
        self.assertEqual((sorted(item["status"] for item in early["unknowns"].values()), early["question_counts"]),
                         (["open", "resolved"], {"unknowns": 2, "clarifications": 1}))

        config = json.loads((job_dir / "config.json").read_text())
        manage.answer_clarification(job_dir, "clarification-1", "Yes.")
        journal = read_journal(job_dir)
        ops = [entry for entry in journal if entry["kind"] == "op"]
        state = invoke(config, "get_run_state")
        self.assertNotIn("artifacts", read_journal(job_dir)[-1])  # the index names no artifact this call saved
        self.assertEqual(set(state), {"outcome", "job", "candidate", "binding", "operations", "artifact_index",
                                      "unknowns", "clarifications", "history_tools"})  # no tool catalog or operations
        self.assertEqual((state["candidate"], state["binding"]["candidate"], state["operations"]),
                         ("candidate-1", "candidate-1", len(ops)))
        self.assertEqual(state["job"]["author_attempts"], 1)
        keys = ("id", "kind", "tool", "candidate", "time")
        self.assertEqual(state["artifact_index"], [{key: item[key] for key in keys} for item in ledger.index(journal)])
        self.assertEqual([(item["id"], item["tool"], item["candidate"]) for item in state["artifact_index"][:4]],
                         [("baseline-1", "capture_baseline", None), ("agent-2", "run_agent", None),
                          ("candidate-1", "save_candidate", None), ("verification-3", "compare_behavior", "candidate-1")])
        self.assertEqual(state["clarifications"], {"total": 1, "waiting": 0, "answered": 1})
        self.assertEqual(state["history_tools"], ["get_operation_history", "get_operation_status", "get_feedback_history"])
        for name, artifacts in (("run_agent", ["agent-2"]), ("save_candidate", ["candidate-1"])):
            made = next(op for op in ops if op["tool"] == name)
            shown = invoke(config, "get_operation_status", {"operation_id": operation_id(made)})["operation"]
            self.assertEqual((shown["tool"], shown["artifacts"], shown["candidate"]), (name, artifacts, None))


if __name__ == "__main__":
    unittest.main()
