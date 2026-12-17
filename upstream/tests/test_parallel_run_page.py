# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run page of a job whose owner switched parallel mode on (implementation plan P10, the run page for step 3).

The page shows what a parallel job's records already hold, and changes nothing a job does:

- a parallel group (run_parallel_agents) is one step of the author, named by what it does with what its authors
  wrote (split or speculate) and how many authors it had; its facts are numbers, flags, enums and ids (its base, its
  sessions, a split's conflicts, removed files and reruns, a speculating group's versions, a group given back); what it
  made is a split's merged candidate, never the first workspace candidate it saved;
- an author call that writes a split's request again whose path the merge gave an earlier request is marked as such
  (run_flow.reruns), and an implementation call for scopes names their dependency layer;
- the page's ledger lists each group with a row for each request (scope, role, status, candidate, changes and when its
  session ran, from its workspace's record), a split's merge with the paths of its conflicts and removed files, the
  requests that lost a path and the later calls that wrote each again, and a speculating group's versions with how
  each compared (on a restore of it) and the one the job kept;
- while a group runs, the author's lane counts its sessions at work, waiting for a free slot and ended, as its pool
  starts the requests in order, max_agents at a time;
- the first implementation by layer: the selection's scopes in the layers of scopes.layers, with the calls that
  wrote them;
- the budgets: the context's parallel (settings, groups, speculate groups) and the concurrency settings of the
  job's configuration.

A job whose owner left the mode off is shown by the same rules where it does the same: its mainline still writes a
layer of several scopes in a group, and the draft job of a pair is drawn whatever the mode. The first tests write
journals by hand in the shape job_tools writes them; the later ones drive real jobs with test_parallel_agents'
offline author."""
import json
import sys
import threading
import time
import unittest
from unittest.mock import patch

import test_parallel_agents as parallel
import test_parallel_mainline as mainline
import test_run_flow as page

from nanolize import execution, run_flow, scopes
from nanolize import run_dashboard as rd
from nanolize.job_tools import read_journal, read_state
from nanolize.strategies import advice, controller

ON = {"strategy": {"name": "controller", "owner_attends": False,
                   "parallel": {"enabled": True, "max_agents": 3, "speculation": 2, "widen": True}}}
CALLER = controller.CALLER


def step(seq, tool, outcome="done", number=1, index=0, status="ok", **extra):
    """A tool's op line, a call of round ``number``."""
    return {"kind": "op", "seq": seq, "session": 1, "tool": tool, "caller": extra.pop("caller", CALLER), "status": status,
            "outcome": outcome, "params": extra.pop("params", {}), "result": extra.pop("result", {}),
            "started_at": page.TIME % (seq % 60), "duration_seconds": 2.0, "ref": {"round": number, "index": index}, **extra}


def decision(seq, number, *tools):
    return page.decision(seq, number, list(tools))


def entry(request, candidate, status="completed", scope=None, **extra):
    """A request's entry of a group's result, as run_parallel_agents returns it."""
    return {"request": request, **({"scope": scope} if scope else {}), "workspace_id": "workspace-%012d" % request,
            "status": status, "outcome": status, "exit_code": 0 if status == "completed" else 7, "mode": "initial",
            "role": "implement", "problem": None, "instruction": "PRIVATE INSTRUCTIONS",
            "changes": {"added": 1, "removed": 0, "modified": 1}, "generated_sha256": "0" * 64, "seconds": 3.0,
            "candidate_id": candidate, **extra}


SPLIT = {"group": "split", "reason": "PRIVATE REASON", "requests": [
    {"role": "implement", "scope": "scope-1", "instructions": "PRIVATE INSTRUCTIONS"}, {"role": "implement", "scope": "scope-3"}]}
MERGED = {"outcome": "partial", "group": "split", "base": None, "role": "implement", "mode": "initial",
          "requests": [entry(1, "candidate-1", scope="scope-1"), entry(2, "candidate-2", scope="scope-3")],
          "candidate_id": "candidate-3", "conflicts": [{"path": "pkg/private_helper.py", "kept": 1, "dropped": [2]}],
          "rerun": [2], "deleted": [{"path": "pkg/old_private.py", "requests": [2]}],
          "merge": {"outcome": "done", "candidate_id": "candidate-3", "parts": []}}
# The candidates a group saved, in the order its line names them: each request's version, then a split's merge.
SAVED = [{"id": "candidate-%d" % number, "kind": "candidate", "sha256": "0" * 64} for number in (1, 2, 3)]


class GroupStepTests(unittest.TestCase):
    """A group as one step of the flow, on journals written by hand."""

    def test_a_group_is_one_step_named_by_its_group_and_its_facts_are_numbers_flags_and_ids(self):
        journal = [page.session(1), decision(2, 1, "run_parallel_agents"),
                   step(3, "run_parallel_agents", "partial", params=SPLIT, result=MERGED, artifacts=SAVED)]
        built = page.flow(page.job(), journal, config=ON)
        [group] = [item for item in built["steps"] if item["kind"] == "tool"]
        self.assertEqual((group["stage"], group["actor"], group["moves"], group["tone"]), ("rewrite", "author", True, "warn"))
        # What it made is the split's merged candidate, the current one: not the first version it saved.
        self.assertEqual(group["made"], "candidate-3")
        self.assertEqual(group["detail"], {
            "group": "split", "requests": 2, "mode": "initial", "candidate_id": "candidate-3", "role": "implement",
            "conflicts": 1, "deleted": 1, "rerun": [2], "sessions": {"started": 2, "completed": 2, "failed": {}}})
        # A step names no path, prompt or reason: the paths are the ledger's (see GroupLedgerTests).
        self.assertNotIn("PRIVATE", json.dumps(built))
        self.assertNotIn("private_helper", json.dumps(built))
        # A speculating group's versions, the base its workspaces started from, a failed session and a group given back.
        versions = {"outcome": "partial", "group": "speculate", "base": "candidate-3", "role": "repair", "mode": "behavior_repair",
                    "counted": False, "candidates": ["candidate-4"],
                    "requests": [entry(1, "candidate-4"), entry(2, None, status="failed", not_saved="its author changed no file")]}
        journal += [decision(4, 2, "run_parallel_agents"),
                    step(5, "run_parallel_agents", "partial", 2, params={"group": "speculate", "reason": "x", "base": "candidate-3",
                                                                        "requests": [{"role": "repair"}, {"role": "repair"}]},
                         result=versions, artifacts=[{"id": "candidate-4", "kind": "candidate", "sha256": "0" * 64}])]
        speculating = [item for item in page.flow(page.job(), journal, config=ON)["steps"] if item["kind"] == "tool"][1]
        self.assertIsNone(speculating["made"])  # its versions are candidates, none the current one
        self.assertEqual(speculating["detail"], {
            "group": "speculate", "base": "candidate-3", "requests": 2, "mode": "behavior_repair", "role": "repair",
            "sessions": {"started": 2, "completed": 1, "failed": {"failed": 1}}, "versions": ["candidate-4"], "counted": False})
        # A group that runs, or waits its turn in the batch, says what its authors do before its result does.
        running = [page.session(1), decision(2, 1, "run_parallel_agents"),
                   page.start(3, "run_parallel_agents", 1, **{**SPLIT, "requests": [{"role": "repair"}, {"role": "repair"}]})]
        [live] = [item for item in page.flow(page.job(), running, config=ON)["steps"] if item["kind"] == "tool"]
        self.assertEqual((live["state"], live["detail"]), ("active", {"group": "split", "requests": 2, "role": "repair"}))
        queued = [page.session(1), page.decision(2, 1, ["run_agent", "run_parallel_agents"]), page.start(3, "run_agent", 1)]
        waiting = [item for item in page.flow(page.job(), queued, config=ON)["steps"] if item.get("state") == "queued"]
        self.assertEqual([item["detail"] for item in waiting], [{"role": "implement"}])  # its parameters were given as {}

    def test_merge_candidate_parts_counts_the_paths_its_earlier_parts_kept_and_the_files_it_did_not_delete(self):
        merged = {"outcome": "done", "candidate_id": "candidate-4", "parts": [], "conflicts": [{"path": "a.py", "kept": 1, "dropped": [2]}],
                  "deleted": [{"path": "b.py", "parts": [2]}, {"path": "c.py", "parts": [2]}]}
        journal = [page.session(1), decision(2, 1, "merge_candidate_parts"),
                   step(3, "merge_candidate_parts", params={"on_conflict": "first", "parts": [{}, {}], "reason": "x"}, result=merged)]
        [merge] = [item for item in page.flow(page.job(), journal, config=ON)["steps"] if item["kind"] == "tool"]
        self.assertEqual(merge["detail"], {"on_conflict": "first", "parts": 2, "candidate_id": "candidate-4", "conflicts": 1, "deleted": 2})

    def test_a_call_that_writes_a_request_a_split_lost_again_says_so(self):
        """run_flow.reruns: the same request (its scope, else its capabilities, else its instructions) of the same role,
        once, after the split and before another split or a call that replaced the drafts."""
        def split(seq, requests, rerun):
            return step(seq, "run_parallel_agents", "partial", params={"group": "split", "reason": "x", "requests": requests},
                        result={"outcome": "partial", "rerun": rerun, "requests": []}, id="op-%d" % seq)
        lost = [{"scope": "scope-2"}, {"capabilities": ["core", "extra"]}, {"instructions": "write it again"}, {}]
        found = run_flow.reruns([
            split(3, [{"scope": "scope-1"}, *lost], [2, 3, 4, 5]),
            step(4, "run_agent", "completed", params={"role": "repair", "scope": "scope-2"}, id="op-4"),  # another role
            step(5, "run_agent", "completed", params={"scope": "scope-2"}, id="op-5"),
            step(6, "run_agent", "completed", params={"scope": "scope-2"}, id="op-6"),  # taken once
            step(7, "run_agent", "completed", params={"capabilities": ["extra", "core"]}, id="op-7"),  # the same capabilities
            step(8, "run_agent", "completed", params={}, id="op-8"),  # a request that names nothing is never matched
            step(9, "run_parallel_agents", "done", params={"group": "speculate", "reason": "x", "requests": [
                {"role": "repair", "instructions": "write it again"}, {"instructions": "write it again"}]},
                 result={"outcome": "done"}, id="op-9"),
        ])
        self.assertEqual(found, [{"group": "op-3", "request": 2, "by": "op-5", "tool": "run_agent", "as": None},
                                 {"group": "op-3", "request": 3, "by": "op-7", "tool": "run_agent", "as": None},
                                 {"group": "op-3", "request": 4, "by": "op-9", "tool": "run_parallel_agents", "as": 2}])
        # A restore puts other files in the drafts: what follows is no longer the split's request written again; nor
        # after a later split, whose own rerun waits instead; a refused restore changed nothing.
        for between, expected in ((step(4, "restore_candidate", "done", id="op-4"), []),
                                  (step(4, "restore_candidate", "blocked", status="blocked", id="op-4"), ["op-3"]),
                                  (split(4, [{"scope": "scope-9"}, {"scope": "scope-8"}], [2]), [])):
            found = run_flow.reruns([split(3, [{"scope": "scope-1"}, {"scope": "scope-2"}], [2]), between,
                                     step(5, "run_agent", "completed", params={"scope": "scope-2"}, id="op-5")])
            self.assertEqual([item["group"] for item in found], expected, between["tool"])
        # On the flow: the call's label word and its facts name the request and the split.
        journal = [page.session(1), decision(2, 1, "run_parallel_agents", "run_agent"),
                   step(3, "run_parallel_agents", "partial", params=SPLIT, result=MERGED, artifacts=SAVED, id="op-3"),
                   step(4, "run_agent", "completed", 1, 1, params={"role": "implement", "scope": "scope-3"}, id="op-4")]
        redo = [item for item in page.flow(page.job(), journal, config=ON)["steps"] if item.get("tool") == "run_agent"][0]
        self.assertEqual(redo["detail"]["redoes"], {"group": "op-3", "request": 2})
        # A fixed job runs no group: nothing is read for it.
        self.assertNotIn("redoes", [item for item in page.flow(page.job(), journal, config=page.FIXED)["steps"]
                                    if item.get("tool") == "run_agent"][0]["detail"])

    def test_an_implementation_call_for_scopes_names_their_layer_as_the_ledger_reads_the_scopes(self):
        layers = [{"number": 1, "scopes": ["scope-1", "scope-3"]}, {"number": 2, "scopes": ["scope-2"]}]
        journal = [page.session(1), page.decision(2, 1, ["run_parallel_agents", "run_agent", "run_agent", "run_agent", "run_agent"]),
                   step(3, "run_parallel_agents", "done", params=SPLIT, result={**MERGED, "outcome": "done", "rerun": [], "conflicts": []}),
                   step(4, "run_agent", "completed", 1, 1, params={"scope": "scope-2"}),
                   step(5, "run_agent", "completed", 1, 2, params={"role": "repair", "scope": "scope-2"}),  # no implementation
                   step(6, "run_agent", "completed", 1, 3, params={"scope": "scope-9"})]  # a scope the layers lack
        built = page.flow(page.job(), journal, config=ON, progress={"ledger": {"layers": layers}})
        named = [item["detail"].get("layer") for item in built["steps"] if item["kind"] == "tool"]
        self.assertEqual(named, [{"numbers": [1], "of": 2}, {"numbers": [2], "of": 2}, None, None,
                                 None])  # the call that waits its turn names no scope
        # A group whose requests span two layers names both; without the ledger's layers no call names one.
        spanning = {**SPLIT, "requests": [{"scope": "scope-1"}, {"scope": "scope-2"}]}
        self.assertEqual(run_flow._layer(run_flow._layers({"progress": {"ledger": {"layers": layers}}}), "run_parallel_agents", spanning),
                         {"layer": {"numbers": [1, 2], "of": 2}})
        self.assertNotIn("layer", [item for item in page.flow(page.job(), journal, config=ON)["steps"] if item["kind"] == "tool"][0]["detail"])
        self.assertEqual(run_flow.implemented("run_parallel_agents", {"requests": [{"scope": "scope-1"}, {"role": "repair", "scope": "scope-2"}]}), [])

    def test_while_a_group_runs_the_authors_lane_counts_its_sessions(self):
        running = [page.session(1), decision(2, 1, "run_parallel_agents"), page.start(3, "run_parallel_agents", 1, **SPLIT)]
        states = ["ended", "running", "running", "waiting", "waiting"]
        progress = {"ledger": {"groups": [{"id": "op-3", "status": "running", "requests": [{"state": state} for state in states]}]}}
        built = page.flow(page.job(), running, config=ON, progress=progress)
        author = next(lane for lane in built["lanes"] if lane["actor"] == "author")
        self.assertEqual((author["state"], author["sessions"]), ("active", {"active": 2, "waiting": 2, "ended": 1, "total": 5}))
        self.assertEqual((built["focus"]["actor"], built["focus"]["what"]), ("author", "run_parallel_agents"))
        # Once the group ended, and for a group the ledger does not know, the lane is as it always was.
        ended = [*running[:2], step(3, "run_parallel_agents", "done", params=SPLIT, result=MERGED, id="op-3")]
        self.assertNotIn("sessions", next(lane for lane in page.flow(page.job(), ended, config=ON, progress=progress)["lanes"]
                                         if lane["actor"] == "author"))
        self.assertNotIn("sessions", next(lane for lane in page.flow(page.job(), running, config=ON)["lanes"] if lane["actor"] == "author"))


    def test_a_groups_step_names_each_author_session_as_the_ledger_reads_its_requests(self):
        """Before, a group's step said only how many authors it had: which scope each wrote, and which of them were
        at work, was in the ledger's table alone, so the flow could not draw the authors that write at the same time."""
        running = [page.session(1), decision(2, 1, "run_parallel_agents"), page.start(3, "run_parallel_agents", 1, **SPLIT)]
        requests = [{"request": 1, "scope": "scope-1", "state": "ended", "status": "completed", "workspace_id": "workspace-000000000001"},
                    {"request": 2, "scope": "scope-3", "state": "running", "status": None},
                    {"request": 3, "scope": None, "state": "waiting", "status": None}]
        progress = {"ledger": {"groups": [{"id": "op-3", "status": "running", "requests": requests}]}}

        def group(**options):
            return next(item for item in page.flow(page.job(), running, config=ON, **options)["steps"]
                        if item.get("tool") == "run_parallel_agents")
        self.assertEqual(group(progress=progress)["detail"]["authors"],
                         [{"scope": "scope-1", "state": "ended", "status": "completed"},
                          {"scope": "scope-3", "state": "running", "status": None},
                          {"scope": None, "state": "waiting", "status": None}])
        # A group the ledger does not list (it holds the newest ones) names none, as before.
        self.assertNotIn("authors", group()["detail"])

    def test_a_draft_jobs_tool_calls_are_steps_with_their_path_and_the_one_that_runs(self):
        """Before, the page had the draft job's status and its last event only: what the draft job did while its
        main job froze the contract was drawn nowhere."""
        journal = [page.session(1),
                   *(page.op(seq, tool, caller="strategy:fixed", started=seq)
                     for seq, tool in enumerate(("create_workspace", "capture_baseline", "seal_contract"), 2)),
                   page.start(5, "run_parallel_agents", caller="strategy:fixed", **SPLIT)]
        progress = {"ledger": {"groups": [{"id": "op-5", "status": "running", "requests": [
            {"scope": "scope-1", "state": "running", "status": None}, {"scope": "scope-3", "state": "waiting", "status": None}]}]}}
        draft = run_flow.draft_flow({"job": page.job(), "progress": progress}, journal, ON)
        self.assertEqual([(item["tool"], item["by"], item["state"]) for item in draft["steps"]],
                         [("create_workspace", "policy", "done"), ("capture_baseline", "policy", "done"),
                          ("seal_contract", "policy", "done"), ("run_parallel_agents", "policy", "active")])
        # One lap through the stages it has: the freeze of its own, then the first implementation.
        self.assertEqual([(visit["stage"], visit["lap"], visit["steps"], visit["state"]) for visit in draft["visits"]],
                         [("freeze", 0, [0, 1, 2], "done"), ("rewrite", 0, [3], "active")])
        self.assertEqual(draft["focus"], 3)
        self.assertEqual([author["state"] for author in draft["steps"][3]["detail"]["authors"]], ["running", "waiting"])
        # No launch and no round among them: the page draws its calls, each under who chose it.
        self.assertEqual({item["kind"] for item in draft["steps"]}, {"tool"})
        # Once it ended nothing runs; a draft job without a journal yet has no step and has used nothing.
        ended = run_flow.draft_flow({"job": page.job("draft_ready"), "progress": {}}, journal[:4], ON)
        self.assertEqual((len(ended["steps"]), ended["focus"]), (3, None))
        nothing = dict.fromkeys(("rounds", "author_calls", "author_tokens", "controller_tokens"))
        self.assertEqual(run_flow.draft_flow({"job": page.job("queued", phases=("queued",)), "progress": {}}, [], ON),
                         {"steps": [], "visits": [], "focus": None, "used": nothing})

    def test_a_draft_job_that_compares_and_repairs_is_several_laps_under_its_rounds_with_what_it_used(self):
        """In parallel mode a draft job does not end with its first implementation: it compares what it wrote with
        its own baseline and repairs it, its controller asked as in any job, until the main job seals
        (strategies.advice.planned). Before, the page's draft was read as one lap of the mainline's steps, and
        what the draft job used was nowhere: neither its rounds nor its tokens."""
        mainline_ = dict(caller="strategy:fixed")
        journal = [page.session(1),
                   *(page.op(seq, tool, started=seq, **mainline_)
                     for seq, tool in enumerate(("create_workspace", "capture_baseline", "seal_contract"), 2)),
                   decision(5, 1, "run_parallel_agents"),
                   step(6, "run_parallel_agents", params=SPLIT),
                   step(7, "compare_behavior", "regressed", ref={"round": 1, "follow": 1}, result={"scope": "full"}),
                   decision(8, 2, "run_agent", "save_candidate", "compare_behavior"),
                   step(9, "run_agent", "completed", 2, 0, params={"role": "repair"}),
                   step(10, "save_candidate", number=2, index=1),
                   page.start(11, "compare_behavior", 2, 2)]
        progress = {"strategy": {"name": "controller", "rounds": 2, "tokens": 30},
                    "counters": {"author_attempts": 2, "author_tokens": 500}}
        draft = run_flow.draft_flow({"job": page.job(), "progress": progress}, journal, ON)
        self.assertEqual([(item["tool"], item["by"], item["round"], item["state"]) for item in draft["steps"]],
                         [("create_workspace", "policy", None, "done"), ("capture_baseline", "policy", None, "done"),
                          ("seal_contract", "policy", None, "done"), ("run_parallel_agents", "controller", 1, "done"),
                          ("compare_behavior", "controller", 1, "done"), ("run_agent", "controller", 2, "done"),
                          ("save_candidate", "controller", 2, "done"), ("compare_behavior", "controller", 2, "active")])
        self.assertEqual(draft["steps"][4]["follow"], 1)  # the mainline's step that round 1 delegated
        # It went back once, to repair: a second lap, which the page draws as a second row of the draft job.
        self.assertEqual([(visit["stage"], visit["lap"], visit["steps"]) for visit in draft["visits"]],
                         [("freeze", 0, [0, 1, 2]), ("rewrite", 0, [3]), ("verify", 0, [4]),
                          ("rewrite", 1, [5, 6]), ("verify", 1, [7])])
        # The page draws these rows in the main job's columns, which it takes from the catalog by stage id: of its
        # six, the rewrite is the fourth and the verification the fifth.
        columns = [stage["id"] for stage in run_flow.catalog(rd.STAGES)["stages"]]
        self.assertEqual((len(columns), [columns.index(visit["stage"]) + 1 for visit in draft["visits"]]), (6, [3, 4, 5, 4, 5]))
        self.assertEqual((draft["focus"], draft["steps"][5]["detail"]["role"]), (7, "repair"))
        self.assertEqual(draft["used"], {"rounds": 2, "author_calls": 2, "author_tokens": 500, "controller_tokens": 30})


class SessionStateTests(unittest.TestCase):
    """A running group's sessions, read from its workspaces' records (the group's journal line comes once it ended)."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)

    def workspace(self, request, started=False, call=None):
        """The workspace the group op-3 made for ``request``: its record, the runner's log once its author started."""
        directory = self.job / "implementation-workspaces" / ("workspace-%012d" % request)
        directory.mkdir(parents=True)
        (directory / "record.json").write_text(json.dumps({"id": directory.name, "start": "empty", "calls": [call] if call else [],
                                                           "group": {"operation": "op-3", "kind": "split", "request": request}}))
        if started:
            (directory / "runner.log").write_text("")

    def states(self, status="running"):
        op = {"tool": "run_parallel_agents", "status": status, "outcome": status, "id": "op-3", "seq": 3, "result": {},
              "params": {**SPLIT, "requests": [{"scope": "scope-%d" % n} for n in (1, 2, 3, 4)]}, "started_at": "2026-11-14T10:00:00+00:00"}
        [group] = rd._groups(self.job, ON, [op], [], None)
        return [(row["state"], row.get("start"), row.get("seconds")) for row in group["requests"]]

    def test_a_session_runs_from_when_its_runner_opened_its_log_and_ended_once_its_call_is_on_record(self):
        # While the group makes its workspaces no author has started: every session waits.
        self.workspace(1)
        self.assertEqual(self.states(), [("waiting", None, None)] * 4)
        self.workspace(2, started=True)
        self.workspace(3, started=True, call={"status": "completed", "exit_code": 0, "seconds": 4.0, "time": "2026-11-14T10:00:06+00:00",
                                              "changes": {"added": 1, "removed": 0, "modified": 0}})
        self.assertEqual(self.states(), [("waiting", None, None), ("running", None, None), ("ended", 2.0, 4.0), ("waiting", None, None)])
        # A group whose worker stopped: what never returned is not known to have run.
        self.assertEqual([state for state, _, _ in self.states("interrupted")], ["unknown", "unknown", "ended", "unknown"])

    def test_a_groups_line_gives_each_requests_outcome_who_chose_it_and_why_its_merge_was_refused(self):
        refused = {**MERGED, "outcome": "no_candidate", "base": "candidate-1", "counted": False, "candidate_id": None,
                   "requests": [entry(1, None, scope="scope-1", status="rejected", reason="workspace_inputs_changed",
                                      not_saved="its author call was rejected (workspace_inputs_changed)"),
                                entry(2, None, scope="scope-3", status="failed", time_limited=True, not_saved="PRIVATE"),
                                entry(3, None, status="rejected", reason="runner_unavailable", unavailable=True)],
                   "conflicts": [{"path": "/etc/private", "kept": 1, "dropped": [2]}, {"path": "../outside.py", "kept": 1, "dropped": [2]},
                                 {"path": "pkg/a.py", "kept": 1, "dropped": [3]}],
                   "conflicts_total": 30, "deleted": [], "rerun": [3, 2, 3],
                   "merge": {"outcome": "blocked", "reason": "No request changed a file of candidate-1"}}
        op = {"tool": "run_parallel_agents", "status": "ok", "outcome": "no_candidate", "id": "op-3", "seq": 3, "caller": CALLER,
              "params": {**SPLIT, "requests": [*SPLIT["requests"], {"role": "implement"}]}, "result": refused,
              "started_at": "2026-11-14T10:00:00+00:00", "duration_seconds": 12.5, "ref": {"round": 4, "follow": 2}}
        [group] = rd._groups(self.job, ON, [op], [], None)
        self.assertEqual({key: group[key] for key in ("round", "follow", "by", "base", "outcome", "counted", "width", "at", "seconds")},
                         {"round": 4, "follow": True, "by": "controller", "base": "candidate-1", "outcome": "no_candidate",
                          "counted": False, "width": 3, "at": "2026-11-14T10:00:00+00:00", "seconds": 12.5})
        self.assertEqual([{key: row.get(key) for key in ("scope", "status", "exit_code", "reason", "time_limited", "unavailable",
                                                          "candidate_id", "not_saved", "state")} for row in group["requests"]],
                         [{"scope": "scope-1", "status": "rejected", "exit_code": 7, "reason": "workspace_inputs_changed",
                           "time_limited": None, "unavailable": None, "candidate_id": None, "not_saved": True, "state": "ended"},
                          {"scope": "scope-3", "status": "failed", "exit_code": 7, "reason": None, "time_limited": True,
                           "unavailable": None, "candidate_id": None, "not_saved": True, "state": "ended"},
                          {"scope": None, "status": "rejected", "exit_code": 7, "reason": "runner_unavailable", "time_limited": None,
                           "unavailable": True, "candidate_id": None, "not_saved": False, "state": "ended"}])
        # A path that is absolute or leaves the workspace is never shown; the totals say how many there were.
        self.assertEqual(group["merge"], {"candidate_id": None, "conflicts": [{"path": "pkg/a.py", "kept": 1, "dropped": [3]}],
                                          "deleted": [], "conflicts_total": 30, "rerun": [2, 3], "redone": [],
                                          "blocked": "No request changed a file of candidate-1"})
        self.assertNotIn("PRIVATE", json.dumps(group))

    def test_a_layer_is_active_while_a_call_for_one_of_its_scopes_runs(self):
        (self.job / "plan.json").write_text("{}")
        shape = {"scopes": ["scope-1", "scope-2", "scope-3"], "layers": [["scope-1", "scope-3"], ["scope-2"]]}
        history = [{"tool": "run_agent", "status": "ok", "outcome": "completed", "id": "op-3", "seq": 3, "params": {"scope": "scope-2"}},
                   {"tool": "run_parallel_agents", "status": "running", "outcome": "running", "id": "op-4", "seq": 4, "params": SPLIT,
                    "result": {}}]
        with patch.object(rd, "_partition", lambda path: shape):
            layers = rd._layers(self.job, ON, history)
            # With the mode off a controller job's mainline writes the same layers (job_tools.layering): shown the same.
            # (Before: no layers without the mode.) A fixed job has none: its one call writes scope after scope.
            self.assertEqual(rd._layers(self.job, {"strategy": {"name": "controller"}}, history), layers)
            self.assertIsNone(rd._layers(self.job, {"strategy": {"name": "fixed"}}, history))
        self.assertEqual([(layer["number"], layer["scopes"], layer["state"], [call["id"] for call in layer["calls"]]) for layer in layers],
                         [(1, ["scope-1", "scope-3"], "active", ["op-4"]), (2, ["scope-2"], "done", ["op-3"])])

    def test_a_scope_is_written_once_a_candidate_holds_it_as_the_mainline_reads_its_layers(self):
        """The page's layer states and the parallel mainline's view of what was written (advice._authored) on the same
        journals. Before, a layer was done once its calls' authors completed: also when the split's merge was refused
        or made nothing, or the save of a scope call's drafts was refused or they were replaced first, while the
        mainline wrote those scopes again or ended its layers; and a speculating group's versions wrote a layer."""
        from types import SimpleNamespace
        from nanolize.strategies import advice
        (self.job / "plan.json").write_text("{}")
        shape = {"scopes": ["scope-1", "scope-2", "scope-3"], "layers": [["scope-1"], ["scope-2"], ["scope-3"]]}

        def op(seq, tool, outcome="completed", **fields):
            return {"tool": tool, "status": "ok", "outcome": outcome, "id": "op-%d" % seq, "seq": seq, "params": {}, **fields}

        def group(seq, outcome, merged, kind="split"):
            return op(seq, "run_parallel_agents", outcome, params={
                "group": kind, "reason": "x", "requests": [{"scope": "scope-1"}, {"scope": "scope-2"}]}, result={
                "outcome": outcome, "group": kind, "candidate_id": merged, "rerun": [], "requests": [
                    entry(number, "candidate-%d" % number, scope="scope-%d" % number) for number in (1, 2)]})

        def scope(seq, name, outcome="completed"):
            return op(seq, "run_agent", outcome, params={"role": "implement", "scope": name})

        def both(*history):
            with patch.object(rd, "_partition", lambda path: shape):
                states = [layer["state"] for layer in rd._layers(self.job, ON, list(history))]
            written = advice._authored(SimpleNamespace(history=history, job_dir=self.job))["written"]
            self.assertEqual({name for name, state in zip(shape["scopes"], states) if state == "done"}, written)
            return states
        saved, refused = op(9, "save_candidate", "done"), op(9, "save_candidate", "rejected")
        self.assertEqual(both(group(3, "partial", "candidate-3")), ["done", "done", "pending"])
        self.assertEqual(both(group(3, "rejected", None)), ["gap", "gap", "pending"])  # the merge's save was refused
        self.assertEqual(both(group(3, "no_candidate", None)), ["gap", "gap", "pending"])  # a file met a directory
        self.assertEqual(both(scope(3, "scope-3"), saved), ["pending", "pending", "done"])
        self.assertEqual(both(scope(3, "scope-3"), refused), ["pending", "pending", "gap"])
        self.assertEqual(both(scope(3, "scope-3"), op(4, "restore_candidate", "done"), saved), ["pending", "pending", "gap"])
        # The drafts of several calls are saved together; a refused call puts back those of the calls before it.
        self.assertEqual(both(scope(3, "scope-1"), scope(4, "scope-2"), saved), ["done", "done", "pending"])
        self.assertEqual(both(scope(3, "scope-1"), scope(4, "scope-1", "rejected"), saved), ["done", "pending", "pending"])
        # A speculating group's versions are candidates of their own: none writes a layer, nor names one.
        self.assertEqual(both(group(3, "done", None, kind="speculate")), ["pending", "pending", "pending"])
        self.assertEqual(run_flow.implemented("run_parallel_agents", group(3, "done", None, kind="speculate")["params"]), [])

    def test_the_layers_of_a_main_job_that_took_its_draft_are_written_by_the_import(self):
        """Before, the page read no import_draft line: the layers of a pair's main job whose first implementation
        came from its draft job stayed pending, with no call, through comparison, repair and delivery, while the
        mainline read them as over (advice._authored)."""
        from types import SimpleNamespace
        from nanolize.strategies import advice
        (self.job / "plan.json").write_text("{}")
        shape = {"scopes": ["scope-1", "scope-2", "scope-3"], "layers": [["scope-1"], ["scope-2", "scope-3"]]}
        main = {**ON, "pair": {"role": "main", "partner_job_dir": "x", "partner_root": "y"}}
        draft = {"job_id": "draft-job", "candidate_id": "candidate-4", "scopes": shape["scopes"], "files": 3}

        def imported(outcome, returned=True, **result):
            line = {"tool": "import_draft", "status": "ok" if returned else "error", "id": "op-5", "seq": 5, "params": {}}
            return {**line, "outcome": outcome, "result": {"outcome": outcome, "draft": draft, **result}} if returned else line

        def layers(history, progress=None, config=main):
            with patch.object(rd, "_partition", lambda path: shape):
                found = rd._layers(self.job, config, history, progress)
            state = SimpleNamespace(history=history, job_dir=self.job, config=config, progress=progress or {})
            self.assertEqual({name for layer in found if layer["state"] == "done" for name in layer["scopes"]},
                             advice._authored(state)["written"])  # as the mainline reads the same journal
            return [(layer["state"], [(call["id"], call["tool"], call["outcome"]) for call in layer["calls"]]) for layer in found]
        took = ("done", [("op-5", "import_draft", "imported")])
        self.assertEqual(layers([imported("imported", candidate_id="candidate-1")]), [took, took])
        # A draft that integration refused stays as drafts that no candidate holds: a gap, left by the import.
        refused = ("gap", [("op-5", "import_draft", "rejected")])
        self.assertEqual(layers([imported("rejected", reason="protected_path")]), [refused, refused])
        # An import that found no draft changed nothing: the main job writes the layers, and its calls fill them.
        none = imported("unavailable", reason="failed")
        self.assertEqual(layers([none]), [("pending", []), ("pending", [])])
        own = [none, {"tool": "run_agent", "status": "ok", "outcome": "completed", "id": "op-6", "seq": 6,
                      "params": {"role": "implement", "scope": "scope-1"}},
               {"tool": "save_candidate", "status": "ok", "outcome": "done", "id": "op-7", "seq": 7, "params": {}}]
        self.assertEqual(layers(own), [("done", [("op-6", "run_agent", "completed")]), ("pending", [])])
        # A worker that died once the import was sealed left a line without a result: the sealed record is that
        # call's, and says how it ended. A line that sealed nothing, or another job's record, is no import.
        sealed = {"outcome": "imported", "operation": "op-5", "draft": draft, "candidate_id": "candidate-1", "artifact": "a"}
        self.assertEqual(layers([imported("imported", returned=False)], {"draft_import": sealed}), [took, took])
        self.assertEqual(layers([imported("imported", returned=False)], {"draft_import": {**sealed, "operation": "op-9"}}),
                         [("pending", []), ("pending", [])])
        self.assertEqual(layers([imported("imported", returned=False)], {"draft_import": sealed}, config=ON),
                         [("pending", []), ("pending", [])])


class PairTokenTests(unittest.TestCase):
    def test_a_main_jobs_tokens_are_counted_as_its_owners_limit_counts_them(self):
        """Before, the page's tokens were the job's own controller's and authors': a main job's row left out what
        its draft job used, which the owner's limit counts with them (execution._tokens_used: the draft job's
        authors, and its controller's rounds, which it holds in parallel mode), so a pair whose draft wrote the
        first implementation showed a fraction of what the limit had counted."""
        progress = {"strategy": {"name": "controller", "rounds": 1, "tokens": 20, "max_rounds": 9},
                    "counters": {"author_attempts": 1, "author_tokens": 100, "draft_author_tokens": 400,
                                 "draft_controller_tokens": 30},
                    "limits": {"max_total_tokens": 1000}}
        budgets = page.flow(page.job(), [page.session(1)], config=ON, progress=progress)["budgets"]
        self.assertEqual(budgets["tokens"], {"used": 550, "limit": 1000})
        # A draft job that held no round (the mode is off) adds its authors' alone.
        del progress["counters"]["draft_controller_tokens"]
        self.assertEqual(page.flow(page.job(), [page.session(1)], config=ON, progress=progress)["budgets"]["tokens"]["used"], 520)
        # A single job, and a main job whose draft job reported nothing, count their own.
        del progress["counters"]["draft_author_tokens"]
        self.assertEqual(page.flow(page.job(), [page.session(1)], config=ON, progress=progress)["budgets"]["tokens"]["used"], 120)


class BudgetTests(unittest.TestCase):
    # "task_effort", as a limit and as a setting, is what an earlier version's job recorded for its task
    # agents. No job has such agents now, and the page counts none whatever a job's files still say.
    PROGRESS = {"limits": {"task_effort": True}, "strategy": {"name": "controller", "rounds": 2, "max_rounds": 100}}
    CONFIG = {**ON, "check_validation": {"runner_workers": 16, "max_workers": 8}, "task_effort": {"concurrency": 4},
              "check_executor": {"kind": "local", "workers": 6}}

    def test_a_parallel_jobs_budgets_show_its_settings_the_groups_that_ran_and_its_concurrency(self):
        speculate = {"group": "speculate", "reason": "x", "requests": [{}, {}]}
        journal = [page.session(1), page.decision(2, 1, ["run_parallel_agents"] * 5),
                   step(3, "run_parallel_agents", "done", params=SPLIT, result={**MERGED, "outcome": "done"}),
                   step(4, "run_parallel_agents", "done", 1, 1, params=speculate),
                   step(5, "run_parallel_agents", "blocked", 1, 2, status="blocked", params=speculate),  # it never ran
                   step(6, "run_parallel_agents", "not_triggered", 1, 3, status="not_triggered", params=speculate)]
        budgets = page.flow(page.job(), journal, config=self.CONFIG, progress=self.PROGRESS)["budgets"]
        self.assertEqual(budgets["parallel"], {"max_agents": 3, "speculation": 2, "widen": True, "groups": 2, "speculate_groups": 1,
                                               # runner_workers is no setting the mode widens: a design gives every
                                               # target its own session, whatever the mode.
                                               # Nor is there an entry for the task agents (CONFIG).
                                               "concurrency": {"max_workers": 8, "check_workers": 6}})
        # As the controller's context counts them (the group that waits its turn has not run).
        self.assertEqual(run_flow._groups(page.flow(page.job(), journal, config=self.CONFIG)["steps"]), (2, 1))
        # A setting the configuration does not hold is its module's default.
        self.assertEqual(page.flow(page.job(), journal, config=ON, progress=self.PROGRESS)["budgets"]["parallel"]["concurrency"], {})

    def test_without_the_mode_a_jobs_budgets_are_what_they_were(self):
        for config in ({"strategy": {"name": "controller"}}, {**self.CONFIG, "strategy": {"name": "controller",
                                                                                         "parallel": {"enabled": False}}}):
            budgets = page.flow(page.job(), page.REPAIRED, config=config, progress=self.PROGRESS)["budgets"]
            self.assertNotIn("parallel", budgets)
            self.assertNotIn("layers", budgets)  # no group of authors ran in that job
        # With the mode off the mainline still writes a first implementation of several scopes layer by layer:
        # once a group ran for a layer, the budgets say how many authors a layer runs at once and how many groups ran.
        journal = [page.session(1), page.decision(2, 1, ["run_parallel_agents"]),
                   step(3, "run_parallel_agents", "done", params=SPLIT, result={**MERGED, "outcome": "done"})]
        off = page.flow(page.job(), journal, config={"strategy": {"name": "controller"}}, progress=self.PROGRESS)["budgets"]
        self.assertEqual((off.get("layers"), "parallel" in off), ({"max_agents": 4, "groups": 1}, False))
        on = page.flow(page.job(), journal, config=self.CONFIG, progress=self.PROGRESS)["budgets"]
        self.assertEqual(("layers" in on, on["parallel"]["groups"]), (False, 1))
        self.assertNotIn("layers", page.flow(page.job(), journal, config=page.FIXED, progress=self.PROGRESS)["budgets"])


class GroupLedgerTests(parallel.Job, unittest.TestCase):
    """The groups of real jobs, as the page's ledger and flow read them (test_parallel_agents' offline author)."""

    def page(self):
        progress = rd._job_progress(self.job_dir, self.config)
        view = {"stages": {"discover": {"status": "done"}, "scope": {"status": "done"}}, "review": None, "progress": progress,
                "job": {"job_id": "a" * 32, "status": "running", "phase": "controller", "events": []}}
        view["model"] = rd.stage_model(view)
        return progress["ledger"], run_flow.build(view, read_journal(self.job_dir), self.config)

    def operation(self, tool):
        return [op for op in self.job_state().history if op["tool"] == tool][-1]

    def test_a_split_shows_each_request_its_merge_and_the_request_written_again_after_its_conflict(self):
        self.start(max_attempts=5, parallel={"enabled": True})
        split = self.group("split", "good", "bad util")  # both change core.py: the second request loses it
        self.assertEqual((split["outcome"], split["rerun"], split["candidate_id"]), ("partial", [2], "candidate-3"))
        group_id = self.operation("run_parallel_agents")["id"]
        self.assertEqual(self.call("run_agent", instructions="bad util")["outcome"], "completed")  # the same request again
        redo_id = self.operation("run_agent")["id"]
        self.call("save_candidate", reason="The second request again")
        ledger, flow = self.page()
        # (A job of the mode whose selection is one scope has no layers to show, and its record no word of them.)
        self.assertEqual((self.config["strategy"]["parallel"]["layers"], [key for key in ("layers", "first_in_groups") if key in ledger]),
                         (False, []))
        [group] = ledger["groups"]
        self.assertEqual({key: group[key] for key in ("id", "kind", "role", "mode", "base", "status", "outcome", "counted", "width", "by")},
                         {"id": group_id, "kind": "split", "role": "implement", "mode": "initial", "base": None, "status": "ok",
                          "outcome": "partial", "counted": True, "width": 2, "by": "owner"})
        self.assertEqual([(row["request"], row["state"], row["status"], row["candidate_id"], row["changes"]) for row in group["requests"]],
                         [(1, "ended", "completed", "candidate-1", {"added": 1, "modified": 0, "removed": 0}),
                          (2, "ended", "completed", "candidate-2", {"added": 2, "modified": 0, "removed": 0})])
        for row in group["requests"]:  # when its session ran, from its workspace's record: after the group began
            self.assertTrue(row["start"] >= 0 and row["seconds"] >= 0, row)
            self.assertRegex(row["workspace_id"], r"^workspace-[0-9a-f]{12}$")
        self.assertEqual(group["merge"], {"candidate_id": "candidate-3", "conflicts": [{"path": "core.py", "kept": 1, "dropped": [2]}],
                                          "deleted": [], "rerun": [2], "redone": [
                                              {"request": 2, "by": redo_id, "tool": "run_agent", "as": None, "status": "ok",
                                               "outcome": "completed"}]})
        # Each candidate names the group that made it: a request's version, and the split's merge of them.
        made = {row["id"]: row["made"] for row in ledger["candidates"]}
        self.assertEqual((made["candidate-1"]["by"], made["candidate-1"]["group"]), ("workspace", {"id": group_id, "kind": "split", "request": 1}))
        self.assertEqual((made["candidate-3"]["by"], made["candidate-3"]["group"]), ("merge", {"id": group_id, "kind": "split"}))
        self.assertEqual([part["id"] for part in made["candidate-3"]["parts"]], ["candidate-1", "candidate-2"])
        # On the flow: one step that made the merged candidate, and the author call marked as the request written again.
        steps = {item.get("id"): item for item in flow["steps"] if item["kind"] == "tool"}
        self.assertEqual((steps[group_id]["made"], steps[group_id]["detail"]["rerun"], steps[group_id]["detail"]["conflicts"]),
                         ("candidate-3", [2], 1))
        self.assertEqual(steps[redo_id]["detail"]["redoes"], {"group": group_id, "request": 2})
        self.assertNotIn("core.py", json.dumps(flow))  # the paths are the ledger's, not a step's
        self.assertEqual(flow["budgets"]["parallel"]["groups"], 1)

    def test_a_speculating_group_shows_its_versions_how_each_compared_and_the_one_the_job_kept(self):
        self.start(max_attempts=6, parallel={"enabled": True})
        first = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        versions = self.group("speculate", "bad util", "good", role="repair")["candidates"]
        self.assertEqual(versions, ["candidate-2", "candidate-3"])

        def group():
            return self.page()[0]["groups"][0]
        self.assertEqual(group()["versions"], [{"candidate_id": "candidate-2", "request": 1, "compared": None, "kept": False},
                                               {"candidate_id": "candidate-3", "request": 2, "compared": None, "kept": False}])
        self.assertEqual((group()["base"], group()["role"], group()["mode"], "merge" in group()), (first, "repair", "behavior_repair", False))
        # Each version is compared on a restore of it; the job kept the one its current candidate comes from.
        for version, outcome in zip(versions, ("regressed", "checks_passed")):
            self.call("restore_candidate", candidate_id=version, reason="Try this version")
            self.assertEqual(self.call("compare_behavior")["outcome"], outcome)
        compared = group()["versions"]
        self.assertEqual([(item["compared"]["status"], item["compared"]["scope"], item["compared"]["on"], item["kept"]) for item in compared],
                         [("regressed", "full", "candidate-4", False), ("checks_passed", "full", "candidate-5", True)])
        self.assertEqual(compared[1]["compared"]["checks"]["failed"], 0)
        # A save of an author's drafts over the kept version still comes from it; going back to the base keeps none.
        self.candidate("good util")
        self.assertEqual([item["kept"] for item in group()["versions"]], [False, True])
        self.call("restore_candidate", candidate_id=first, reason="Back to the first")
        self.assertEqual([item["kept"] for item in group()["versions"]], [False, False])
        _, flow = self.page()
        [step_] = [item for item in flow["steps"] if item.get("tool") == "run_parallel_agents"]
        self.assertEqual((step_["made"], step_["detail"]["versions"], step_["detail"]["base"]), (None, versions, first))

    def test_a_split_lists_the_files_a_request_removed_which_its_merge_kept(self):
        self.start(max_attempts=3, parallel={"enabled": True})
        first = self.candidate("good util")
        self.group("split", "bad", "dropu")
        ledger, _ = self.page()
        [group] = ledger["groups"]
        self.assertEqual((group["base"], group["merge"]["deleted"], group["merge"]["conflicts"], group["merge"]["rerun"]),
                         (first, [{"path": "util.py", "requests": [2]}], [], []))
        self.assertEqual(group["requests"][1]["changes"], {"added": 0, "modified": 0, "removed": 1})
        merged = next(row for row in ledger["candidates"] if row["id"] == group["merge"]["candidate_id"])
        self.assertEqual([(part["id"], part["since"]) for part in merged["made"]["parts"]], [("candidate-2", first), ("candidate-3", first)])

    def test_while_a_group_runs_its_sessions_are_at_work_waiting_or_ended_as_its_pool_starts_them(self):
        self.start(max_attempts=2, parallel={"enabled": True, "max_agents": 2})
        gates, started, lock = {}, [], threading.Lock()

        def author(config, deadline, authoring=None, log_path=None, **_):
            log_path.touch()  # as the runner opens its log when it starts the author (execution._author_process)
            with lock:
                started.append(authoring.parent.name)
                gate = gates.setdefault(authoring.parent.name, threading.Event())
            gate.wait(60)
            (authoring / ("part_" + authoring.parent.name[-12:] + ".py")).write_text("X = 1\n")
            return 0

        def until(test):
            deadline = time.monotonic() + 30
            while not test():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)

        def states():
            ledger, flow = self.page()
            author_lane = next(lane for lane in flow["lanes"] if lane["actor"] == "author")
            return [row["state"] for row in ledger["groups"][0]["requests"]], author_lane.get("sessions")

        def request(name):  # the request a workspace was made for, as its record names it
            return parallel.candidates.read(self.job_dir / "implementation-workspaces" / name / "record.json")["group"]["request"]

        with patch.object(execution, "_run_runner", side_effect=author):
            worker = threading.Thread(target=self.group, args=("split", "first", "second", "third"))
            worker.start()
            try:
                until(lambda: len(started) == 2)
                time.sleep(0.2)  # the pool has two workers: the third waits
                self.assertEqual(sorted(map(request, started)), [1, 2])
                self.assertEqual(states(), (["running", "running", "waiting"], {"active": 2, "waiting": 1, "ended": 0, "total": 3}))
                with lock:
                    gates[next(name for name in started if request(name) == 1)].set()  # its author returns; the third starts
                until(lambda: len(started) == 3)
                until(lambda: states()[0].count("ended") == 1)
                self.assertEqual(states(), (["ended", "running", "running"], {"active": 2, "waiting": 0, "ended": 1, "total": 3}))
            finally:
                deadline = time.monotonic() + 60
                while worker.is_alive() and time.monotonic() < deadline:  # every author returns, whatever failed above
                    with lock:
                        for gate in gates.values():
                            gate.set()
                    worker.join(0.05)
        self.assertEqual(states(), (["ended", "ended", "ended"], None))
        [group] = self.page()[0]["groups"]
        spans = [(row["start"], row["start"] + row["seconds"]) for row in group["requests"]]
        self.assertLess(max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1]))  # the first two at the same time


class LayerTests(parallel.Job, unittest.TestCase):
    """The first implementation by layer, on a job whose selection is in two scopes (core's and extra's)."""

    def setUp(self):
        super().setUp()
        # Each capability that owns a file is a scope of its own, and the selection keeps both.
        self.enterContext(patch.object(scopes, "MAX_TOKENS", 1))
        self.manifest["checks"].append({"name": "export-contract", "capabilities": ["extra"], "compare": "output",
                                        "argv": [sys.executable, "-B", "-c", "from extra import export; print(export(7))"]})

    def selection(self, controller, percent=50):
        return {**super().selection(controller, percent), "excluded": []}

    def layers(self):
        return rd._job_progress(self.job_dir, self.config)["ledger"].get("layers")

    def test_each_layer_names_its_scopes_the_calls_that_wrote_them_and_whether_they_are_written(self):
        self.start(max_attempts=4, parallel={"enabled": True})  # extra builds on core: scope-2 after scope-1
        self.assertEqual([(layer["number"], layer["scopes"], layer["state"], layer["calls"]) for layer in self.layers()],
                         [(1, ["scope-1"], "pending", []), (2, ["scope-2"], "pending", [])])
        self.assertEqual(self.call("run_agent", scope="scope-1", instructions="good")["outcome"], "completed")
        first = [op for op in self.job_state().history if op["tool"] == "run_agent"][-1]["id"]
        self.call("save_candidate", reason="The first layer")
        self.assertEqual(self.call("run_agent", role="repair", scope="scope-2", instructions="util")["outcome"], "completed")
        layers = self.layers()  # a repair writes no first implementation
        self.assertEqual([(layer["state"], [call["id"] for call in layer["calls"]]) for layer in layers], [("done", [first]), ("pending", [])])
        self.assertEqual(layers[0]["calls"], [{"id": first, "tool": "run_agent", "status": "ok", "outcome": "completed"}])
        self.call("save_candidate", reason="A repair")
        self.assertEqual(self.call("run_agent", scope="scope-2", instructions="fail bad")["outcome"], "failed")
        self.assertEqual([layer["state"] for layer in self.layers()], ["done", "gap"])  # its author failed
        # Each implementation call names its layer on the flow.
        view = {"stages": {}, "review": None, "progress": rd._job_progress(self.job_dir, self.config),
                "job": {"job_id": "a" * 32, "status": "running", "phase": "controller", "events": []}}
        view["model"] = rd.stage_model(view)
        built = run_flow.build(view, read_journal(self.job_dir), self.config)
        self.assertEqual([item["detail"].get("layer") for item in built["steps"] if item.get("tool") == "run_agent"],
                         [{"numbers": [1], "of": 2}, None, {"numbers": [2], "of": 2}])
        # The job is in parallel mode and keeps no layers: its mainline writes the scopes at once, in one group or
        # two, and the page's record says so, by which the page's heading no longer says "by layer".
        ledger = lambda: rd._job_progress(self.job_dir, self.config)["ledger"]
        self.assertIs(ledger()["first_in_groups"], True)
        # A mode that keeps the layers writes by layer, as every job of the mode did before: no such word. Nor has
        # a job that was saved before the mode had the setting, which wrote by layer and reads what it read.
        self.config["strategy"]["parallel"]["layers"] = True
        self.assertNotIn("first_in_groups", ledger())
        del self.config["strategy"]["parallel"]["layers"]
        self.assertNotIn("first_in_groups", ledger())
        self.config["strategy"]["parallel"]["layers"] = False
        self.assertIs(ledger()["first_in_groups"], True)
        # Without the mode the page shows the same layers: the mainline writes them in every controller job,
        # layer by layer, and its record is what it was.
        self.config["strategy"].pop("parallel")
        self.assertNotIn("first_in_groups", ledger())
        self.assertEqual([layer["scopes"] for layer in ledger()["layers"]], [layer["scopes"] for layer in self.layers()])

    def test_the_scopes_of_one_layer_are_written_by_one_split_group(self):
        self.manifest["capabilities"][2].pop("depends_on")  # extra builds on nothing: one layer of two scopes
        self.start(max_attempts=3, parallel={"enabled": True})
        self.assertEqual([layer["scopes"] for layer in self.layers()], [["scope-1", "scope-2"]])
        split = self.call("run_parallel_agents", group="split", reason="The first layer", requests=[
            {"scope": "scope-1", "instructions": "good"}, {"scope": "scope-2", "instructions": "util"}])
        self.assertEqual(split["outcome"], "done")
        [layer] = self.layers()
        self.assertEqual((layer["state"], [call["tool"] for call in layer["calls"]]), ("done", ["run_parallel_agents"]))
        [group] = rd._job_progress(self.job_dir, self.config)["ledger"]["groups"]
        self.assertEqual((group["layer"], [row["scope"] for row in group["requests"]]), ({"numbers": [1], "of": 1}, ["scope-1", "scope-2"]))


class MainlineLayerTests(mainline.Job, unittest.TestCase):
    """The page's layers read a job's journal as the parallel mainline does (advice._authored) where a worker died after
    a save or a split sealed its candidate, and where the controller built a split on an earlier candidate (real jobs
    with tests/test_parallel_mainline.py's offline author). Before, the page showed a layer whose save or split was
    sealed as a gap once a later layer's split ran, while the mainline went on to that layer; and a scope as written
    that the split's candidate does not hold, while the mainline wrote it again."""

    def layers(self):
        return [(layer["scopes"], layer["state"]) for layer in rd._job_progress(self.job_dir, self.on)["ledger"]["layers"]]

    def written(self):
        return advice._authored(read_state(self.on))["written"]

    def test_a_layer_whose_save_was_sealed_before_its_worker_died_is_done(self):
        self.begin(mainline.scoped((), (1,), (1,)))  # scope-1, then a layer of scope-2 and scope-3
        self.walk_one()
        chosen = self.step()
        self.assertEqual(chosen.tool, "save_candidate")
        mainline.killed(self, self.on, chosen.tool, chosen.params, caller=chosen.caller)
        self.assertEqual(mainline.short(self.step()), ("split", ["scope-2", "scope-3"]))
        self.walk_one()
        self.assertEqual(self.written(), {"scope-1", "scope-2", "scope-3"})
        self.assertEqual(self.layers(), [(["scope-1"], "done"), (["scope-2", "scope-3"], "done")])

    def test_a_layer_whose_split_was_sealed_before_its_worker_died_is_done(self):
        self.begin(mainline.scoped((), (), (1, 2)))
        chosen = self.step()
        mainline.killed(self, self.on, chosen.tool, chosen.params, caller=chosen.caller)
        self.assertEqual([op["status"] for op in read_state(self.on).history if op["tool"] == "run_parallel_agents"],
                         ["interrupted"])
        self.assertEqual(self.written(), {"scope-1", "scope-2"})
        self.assertEqual(self.layers(), [(["scope-1", "scope-2"], "done"), (["scope-3"], "pending")])

    def test_a_scope_a_split_from_an_earlier_candidate_does_not_hold_is_a_gap_until_it_is_written_again(self):
        self.begin(mainline.scoped((), (), (), ()))
        for name in ("scope-1", "scope-2"):
            self.assertEqual(self.call("run_agent", scope=name)["outcome"], "completed")
            self.assertEqual(self.call("save_candidate", reason=name)["outcome"], "done")
        self.call("run_parallel_agents", group="split", base="candidate-1", reason="From the first candidate",
                  requests=[{"scope": "scope-3"}, {"scope": "scope-4"}])
        self.assertEqual(self.written(), {"scope-1", "scope-3", "scope-4"})
        self.assertEqual(self.layers(), [(["scope-1", "scope-2", "scope-3", "scope-4"], "gap")])
        self.walk()  # the mainline writes scope-2 again, compares and delivers
        self.assertEqual(self.layers(), [(["scope-1", "scope-2", "scope-3", "scope-4"], "done")])


if __name__ == "__main__":
    unittest.main()
