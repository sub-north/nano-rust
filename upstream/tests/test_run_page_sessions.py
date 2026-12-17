# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sessions that work at the same time inside one step, as the run page is told of them.

A test design runs one designer session a leaf at once, and a parallel group one author a request.
Before, the page knew a group's authors by scope and state alone, and nothing of a design's
sessions: a design of a quarter of an hour was one step with a count of sessions under it. Now

- leaf_test_design.session_directories says where a design's designer sessions keep their records,
  by round, leaf and batch (names only: no record is opened);
- run_dashboard._design_sessions reads each one's state from those records (of a runner's record
  its status alone) into the job's progress (``freeze.design_sessions``);
- the flow's step of that design lists them (``detail.designers``, run_flow._designers), and a
  group's step says of each author which capabilities it writes (``detail.authors``,
  run_flow._authors), where the page's ledger says so.

Ids, enums and counts only, as every step of the flow. (How long each session ran was shown for a
day and taken out again: the page says who works on what, not for how long.)"""
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import test_run_flow as page

from nanolize import leaf_test_design as design
from nanolize import run_dashboard as rd
from nanolize import run_flow

BEGAN = datetime(2026, 11, 14, 10, 0, 6, tzinfo=timezone.utc)  # page.TIME % 6: when the design's call started


def session(root, *parts, start=None, end=None, status="completed", request=True):
    """One session's runner directory under ``root``: its request saved ``start`` seconds after BEGAN and, where
    it ended, its record ``end`` seconds after."""
    runner = Path(root).joinpath(*parts) / "runner"
    runner.mkdir(parents=True)
    for name, at, text in (("request.json", start, {"role": "test_designer", "argv": ["PRIVATE"]}),
                           ("run.json", end, {"status": status, "result": {"tests": ["PRIVATE"]}})):
        if at is None or (name == "request.json" and not request):
            continue
        (runner / name).write_text(json.dumps(text))
        os.utime(runner / name, (BEGAN.timestamp() + at, BEGAN.timestamp() + at))
    return runner


class SessionDirectoryTests(unittest.TestCase):
    def test_a_sessions_directory_is_read_back_to_its_round_its_leaf_and_its_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            session(root, "round-1", "gui")
            session(root, "round-1", "gui", "finish")  # a second session finished the files the first one left
            session(root, "round-1", "gui-b2")  # a further batch of the leaf's original tests
            session(root, "round-1", design._slug("Progress-Bar"))  # an id that is no slug by itself
            session(root, "round-2", "gui")
            session(root, "round-1", "stranger")  # the slug of no leaf of the plan
            (root / "round-1" / "tk").mkdir()  # its workspace is being made: no runner yet
            session(root, "review", "gui")  # a reviewer's, and no round
            (root / "round-x").mkdir()
            found = design.session_directories(root, ["gui", "Progress-Bar", "tk", None])
            self.assertEqual([(number, leaf, batch, [str(path.relative_to(root)) for path in runners])
                              for number, leaf, batch, runners in found],
                             [(1, "gui", 1, ["round-1/gui/runner", "round-1/gui/finish/runner"]),
                              (1, "gui", 2, ["round-1/gui-b2/runner"]),
                              (1, "Progress-Bar", 1, ["round-1/" + design._slug("Progress-Bar") + "/runner"]),
                              (2, "gui", 1, ["round-2/gui/runner"])])
            # A job that designed nothing has no such directory, and that is no error.
            self.assertEqual(design.session_directories(Path(tmp) / "none", ["gui"]), [])

    def test_the_newest_rounds_are_kept_when_there_are_more_sessions_than_a_page_is_told_of(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaves = ["leaf%d" % number for number in range(design.MAX_SESSIONS // 2 + 1)]
            for number in (1, 2, 3):
                for leaf in leaves:
                    (Path(tmp) / ("round-%d" % number) / leaf / "runner").mkdir(parents=True)
            found = design.session_directories(tmp, leaves)
            # Whole rounds, the newest first: round 3 alone fits, and round 2 beside it would be too many.
            self.assertEqual({number for number, _, _, _ in found}, {3})
            self.assertEqual(len(found), len(leaves))


class DesignSessionTests(unittest.TestCase):
    PLAN = {"capabilities": [{"id": "gui"}, {"id": "tk"}, {"id": "cli"}, "no node"]}

    def running(self, seq=6):
        return [page.session(1), page.start(seq, "design_leaf_tests", caller="strategy:fixed")]

    def sessions(self, job_dir, journal, running=True):
        from nanolize.job_tools import _operations
        return rd._design_sessions(job_dir, self.PLAN, _operations(journal, 1), running)

    def test_each_session_has_its_state_and_nothing_a_designer_wrote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            session(root, "round-1", "gui", start=2, end=302)
            session(root, "round-1", "tk", start=2, end=200, status="failed")
            first = session(root, "round-1", "cli", start=3, end=100, status="timeout")
            session(root, "round-1", "cli", "finish", start=101, end=160)  # its files were finished by a second session
            session(root, "round-2", "tk", start=900)  # still at work
            session(root, "round-2", "gui", request=False)  # its workspace is being made
            found = self.sessions(tmp, self.running())
            self.assertEqual(found, {"operation": "op-6", "sessions": [
                {"leaf": "cli", "round": 1, "batch": 1, "state": "ended", "status": "completed"},
                {"leaf": "gui", "round": 1, "batch": 1, "state": "ended", "status": "completed"},
                {"leaf": "tk", "round": 1, "batch": 1, "state": "ended", "status": "failed"},
                {"leaf": "tk", "round": 2, "batch": 1, "state": "running", "status": None}]})
            self.assertNotIn("PRIVATE", json.dumps(found))
            self.assertTrue(first.is_dir())
            # A design that no longer runs (it ended, or no worker runs the job): a session without its record never returned.
            for journal, live in ((self.running(), False), ([page.session(1), page.op(7, "design_leaf_tests", started=6)], True)):
                self.assertEqual([item["state"] for item in self.sessions(tmp, journal, live)["sessions"]],
                                 ["ended", "ended", "ended", "unknown"])

    def test_a_session_of_an_earlier_design_and_a_record_that_cannot_be_read_are_not_this_designs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            session(root, "round-1", "gui", start=-600, end=-300)  # the design before this one left it
            runner = session(root, "round-1", "tk", start=2, end=50)
            (runner / "run.json").write_text("{ not json")
            os.utime(runner / "run.json", (BEGAN.timestamp() + 50,) * 2)
            found = self.sessions(tmp, self.running())
            # The record is being written, or is no record: the session is shown as it was a moment ago.
            self.assertEqual(found["sessions"], [{"leaf": "tk", "round": 1, "batch": 1, "state": "running", "status": None}])

    def test_a_job_without_a_design_that_started_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            session(Path(tmp) / "design", "round-1", "gui", start=2, end=30)
            blocked = [page.session(1), page.op(6, "design_leaf_tests", status="blocked", outcome="blocked")]
            for journal in ([page.session(1)], blocked):
                self.assertIsNone(self.sessions(tmp, journal))
            # A design that started and has no session yet has none either: the step's own progress counts them.
            self.assertIsNone(self.sessions(Path(tmp) / "empty", self.running()))


class FlowTests(unittest.TestCase):
    DESIGNERS = [{"leaf": "gui", "round": 1, "batch": 1, "state": "ended", "status": "completed"},
                 {"leaf": "tk", "round": 2, "batch": 2, "state": "running", "status": None, "prompt": "PRIVATE"}]

    def design(self, operation="op-3", **options):
        journal = [page.session(1), page.start(3, "design_leaf_tests", caller="strategy:fixed")]
        progress = {"freeze": {"design_sessions": {"operation": operation, "sessions": self.DESIGNERS}}}
        return next(step for step in page.flow(page.job(), journal, progress=progress, **options)["steps"]
                    if step.get("tool") == "design_leaf_tests")

    def test_a_designs_step_lists_its_designer_sessions(self):
        step = self.design()
        self.assertEqual(step["detail"]["designers"], [
            {"leaf": "gui", "round": 1, "batch": 1, "state": "ended", "status": "completed"},
            {"leaf": "tk", "round": 2, "batch": 2, "state": "running", "status": None}])
        self.assertNotIn("PRIVATE", json.dumps(step))
        # The sessions are the newest design's: another call of the tool, and a job whose progress names none, list none.
        self.assertNotIn("designers", self.design("op-9")["detail"])
        self.assertEqual(run_flow._designers({"progress": {"freeze": {"design_sessions": {"operation": "not an id!", "sessions": self.DESIGNERS}}}}), {})
        self.assertEqual(run_flow._designers({}), {})

    def test_a_groups_authors_say_what_they_write_where_the_ledger_says(self):
        requests = [{"request": 1, "scope": "scope-1", "state": "ended", "status": "completed", "start": 0.8, "seconds": 2.6,
                     "capabilities": ["core", "fmt"], "workspace_id": "workspace-000000000001"},
                    {"request": 2, "scope": "scope-3", "state": "running", "status": None, "capabilities": []},
                    {"request": 3, "scope": None, "state": "waiting", "status": None, "capabilities": "core"}]
        view = {"progress": {"ledger": {"groups": [{"id": "op-3", "status": "running", "requests": requests}]}}}
        self.assertEqual(run_flow._authors(view)["op-3"], [
            # The ledger's times of a session stay the ledger's (its table of the group's requests): the step has none.
            {"scope": "scope-1", "state": "ended", "status": "completed", "capabilities": ["core", "fmt"]},
            {"scope": "scope-3", "state": "running", "status": None},
            # Capabilities that are no list are left out, as a ledger of an earlier version leaves them.
            {"scope": None, "state": "waiting", "status": None}])


class SingleCallTests(unittest.TestCase):
    """An author call by itself (run_agent): before, the function graph marked what the authors of a parallel
    group wrote and nothing of a single call, so a job that wrote its scopes one after another showed no
    capability as worked on through its whole rewrite."""
    MEMBERS = {"members": {"scope-1": ["reader", "schema"], "scope-2": ["merge"], "scope-3": ["bad id!", "export"]}}

    def written(self, journal):
        from unittest.mock import patch
        from nanolize.job_tools import _operations
        with tempfile.TemporaryDirectory() as tmp, patch.object(rd, "_cached", return_value=self.MEMBERS):
            return rd._call_writes(tmp, _operations(journal, 1))

    def test_the_ledger_says_what_each_single_call_works_on_in_ids_of_the_plan(self):
        journal = [page.session(1), page.op(3, "run_agent", params={"role": "implement", "scope": "scope-2"}),
                   page.op(4, "run_agent", params={"role": "repair"}),  # it names nothing: the whole selection
                   page.op(5, "run_parallel_agents", params={"group": "split", "requests": [{"scope": "scope-1"}]}),
                   page.start(6, "run_agent", scope="scope-3"), page.op(7, "run_agent", params={"scope": "scope-9"}),
                   page.op(8, "run_agent", params={"role": "repair", "capabilities": ["schema", "PRIVATE words", "stranger", 7]})]
        # A call for a scope: the ids the plan holds for it (what is no id is left out). A call that names
        # capabilities: those of them the plan holds, and nothing else it says. A group's requests say theirs in
        # the group, and a scope the plan does not hold has none.
        found = self.written(journal)
        self.assertEqual(found, {"op-3": ["merge"], "op-6": ["export"], "op-8": ["schema"]})
        self.assertNotIn("PRIVATE", json.dumps(found))
        self.assertEqual(self.written([page.session(1), page.op(3, "compare_behavior", params={"scope": "scope-2"})]), {})
        many = [page.session(1)] + [page.op(3 + number, "run_agent", params={"scope": "scope-1"}) for number in range(rd.MAX_CALL_WRITES + 5)]
        self.assertEqual(list(self.written(many))[0], "op-8")  # the newest calls
        self.assertEqual(len(self.written(many)), rd.MAX_CALL_WRITES)

    def test_the_calls_step_says_what_it_writes_and_takes_nothing_from_the_call_itself(self):
        view = {"progress": {"ledger": {"writes": {"op-3": ["merge", "schema", 7], "op-4": [], "not an id!": ["merge"], "op-5": "merge"}}}}
        self.assertEqual(run_flow._writes(view), {"op-3": ["merge", "schema"]})
        self.assertEqual(run_flow._writes({}), {})
        self.assertEqual(run_flow._writes({"progress": {"ledger": {"writes": ["no map"]}}}), {})
        long = {"progress": {"ledger": {"writes": {"op-3": ["leaf%d" % number for number in range(50)]}}}}
        self.assertEqual(len(run_flow._writes(long)["op-3"]), run_flow.MAX_WRITES)
        # The step of the flow carries it: the page's graph marks those capabilities while the call runs.
        journal = [page.session(1), page.start(3, "run_agent", caller="strategy:fixed", role="implement", scope="scope-2",
                                               capabilities=["PRIVATE"])]
        steps = lambda progress: page.flow(page.job(), journal, progress=progress)["steps"]
        step = next(step for step in steps(view["progress"]) if step.get("tool") == "run_agent")
        self.assertEqual((step["state"], step["detail"]["writes"], step["detail"]["scope"]), ("active", ["merge", "schema"], "scope-2"))
        # Without the ledger's word a step says nothing of it: what the call names itself stays a count.
        bare = next(step for step in steps({}) if step.get("tool") == "run_agent")
        self.assertEqual((bare["detail"].get("writes"), bare["detail"]["capabilities"]), (None, 1))
        self.assertNotIn("PRIVATE", json.dumps(steps(view["progress"])))


class DraftProgressTests(unittest.TestCase):
    def test_the_draft_jobs_view_says_how_far_its_long_step_is(self):
        """Before, the page said how far a comparison of the run's own job was and nothing of its draft job's, which
        compares and repairs at the same time in parallel mode."""
        config = {"pair": {"role": "main", "partner_job_id": "d" * 32}}
        counted = {"total": 10, "done": 4, "at_once": 8}
        record = {"status": "running", "phase": "verifying", "events": [{"message": "Comparing."}],
                  "step_progress": {"tool": "compare_behavior", "stage": "checks", "updated": "t", "checks": {**counted, "names": ["PRIVATE"]}}}
        with tempfile.TemporaryDirectory() as tmp:
            shown = rd._draft_view(lambda *_: record, Path(tmp), "r" * 32, config)
            self.assertEqual(shown["step_progress"], {"tool": "compare_behavior", "stage": "checks", "checks": counted})
            self.assertNotIn("PRIVATE", json.dumps(shown))
            # A step that reports nothing, and a job that is no main job of a pair.
            quiet = rd._draft_view(lambda *_: {**record, "step_progress": None}, Path(tmp), "r" * 32, config)
            self.assertNotIn("step_progress", quiet)
            self.assertIsNone(rd._draft_view(lambda *_: record, Path(tmp), "r" * 32, {}))

    def test_the_hand_written_pair_shows_the_draft_jobs_comparison_in_progress(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import run_page_cases as cases
        beside = cases.CASES["pair-par"][1]()["draft"]
        compare = next(item for item in beside["ops"] if item["tool"] == "compare_behavior")
        view, _ = cases.frame("pair-par", (compare["start"] + compare["end"]) // 2)
        # As many at once as parallel mode widens the checks of a job to (the example said eight while the code did).
        from nanolize import execution
        self.assertEqual(view["draft"]["step_progress"]["checks"],
                         {"total": 10, "done": 5, "at_once": execution.WIDE_CHECK_WORKERS})
        after, _ = cases.frame("pair-par", compare["end"] + 1)
        self.assertNotIn("step_progress", after["draft"])


if __name__ == "__main__":
    unittest.main()
