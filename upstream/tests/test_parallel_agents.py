# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel mode (implementation plan, step 3), its candidate tools:

- merge_candidate_parts (P4) names a part's files by paths or by changed_since, the files its candidate
  added or changed since another one, also with the parallel mode off. on_conflict first lets the
  earlier part keep a path two parts name, and lists each path a later part would have copied with
  other bytes (path, kept, dropped); refuse, the default, refuses such a merge as before. A merge
  deletes no file: the files a changed_since part's candidate no longer has are listed.
- run_parallel_agents (P5) runs a group of 2 to 20 author requests, each in a new workspace from one
  base candidate, at most max_agents at a time, and saves each workspace's changed drafts as a
  candidate. A split merges what the requests changed into one new candidate, the current one (the
  earlier request keeps a path two changed; rerun names the later); a speculating group keeps the
  versions side by side. The group is one author call and one repair round. It is blocked while the
  owner's parallel mode is off.

Each test drives a frozen controller job tool by tool, with test_next_candidates' offline author.
"""
import json
import os
import threading
import time
import unittest
from unittest.mock import patch

import test_next_candidates as candidates
from test_next_candidates import BAD, GOOD, UTIL
from nanolize import execution, job_tools, prompts
from nanolize.job_tools import ledger
from nanolize.strategies import advice, controller

# test_next_candidates' author, which also removes util.py when told "dropu".
RUNNER = candidates.RUNNER + "if 'dropu' in actions: (root / 'util.py').unlink(missing_ok=True)\n"
OFF = "The parallel mode is not on (the owner's strategy.parallel.enabled)"


class Job(candidates.NextJob):
    def start(self, parallel=None, **options):
        """The job, with ``parallel`` in its owner's controller_policy (strategy.parallel); its other
        concurrency settings are not widened, which these tests do not need."""
        if parallel is not None:
            options["policy"] = {**options.get("policy", {}), "parallel": {"widen": False, **parallel}}
        with patch.object(candidates, "RUNNER", RUNNER):
            super().start(**options)

    def worktree(self):
        return {name: (self.job_dir / "worktree" / name).read_text() if (self.job_dir / "worktree" / name).is_file()
                else None for name in ("core.py", "util.py")}

    def group(self, group, *instructions, role="implement", **params):
        return self.call("run_parallel_agents", group=group, reason="In parallel",
                         requests=[{"role": role, "instructions": text} for text in instructions], **params)

    def requests(self, result, *keys):
        return [tuple(entry.get(key) for key in keys) for entry in result["requests"]]


class MergeTests(Job, unittest.TestCase):
    def test_a_part_by_changed_since_copies_what_its_candidate_added_or_changed_and_deletes_nothing(self):
        self.start(max_attempts=4)
        first = self.candidate("good")  # core.py
        second = self.candidate("util")  # core.py as before, util.py new
        third = self.candidate("bad dropu")  # core.py changed, util.py gone
        self.assertEqual(self.worktree(), {"core.py": BAD, "util.py": None})
        merged = self.call("merge_candidate_parts", reason="The helper of the second",
                           parts=[{"candidate_id": second, "changed_since": first}])
        # Only util.py changed since the first: the drafts keep their own core.py.
        self.assertEqual((merged["outcome"], merged["candidate_id"], merged["parts"], merged["deleted"]),
                         ("done", "candidate-4", [{"candidate_id": second, "files": 1, "changed_since": first}], []))
        self.assertNotIn("conflicts", merged)  # the parts refuse overlap, as they always did
        self.assertEqual(self.worktree(), {"core.py": BAD, "util.py": UTIL})
        self.assertEqual(self.record("candidate-4")["made"]["parts"], merged["parts"])
        # The third deleted util.py since the second: the merge copies its core.py and says util.py stays.
        again = self.call("merge_candidate_parts", reason="The third's core",
                          parts=[{"candidate_id": third, "changed_since": second}])
        self.assertEqual((again["outcome"], again["parts"][0]["files"], again["deleted"]),
                         ("done", 1, [{"path": "util.py", "parts": [1]}]))
        self.assertEqual(self.worktree(), {"core.py": BAD, "util.py": UTIL})
        for part, problem in (({"candidate_id": second}, "by paths or by changed_since"),
                              ({"candidate_id": second, "paths": ["util.py"], "changed_since": first},
                               "by paths or by changed_since"),
                              ({"candidate_id": second, "changed_since": "candidate-9"}, "Unknown candidate"),
                              ({"candidate_id": first, "changed_since": first}, "name no file to copy")):
            refused = self.call("merge_candidate_parts", reason="Combine", parts=[part])
            self.assertEqual(refused["outcome"], "blocked", part)
            self.assertIn(problem, refused["reason"])
        # The rule on an author call's unsaved drafts stays.
        self.call("run_agent", role="repair", instructions="good")
        refused = self.call("merge_candidate_parts", reason="Combine",
                            parts=[{"candidate_id": second, "changed_since": first}])
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("discard_drafts", refused["reason"])

    def test_on_conflict_first_keeps_the_earlier_parts_file_and_lists_each_path_a_later_part_lost(self):
        self.start(max_attempts=4)
        first, second = self.candidate("good"), self.candidate("bad util")
        parts = [{"candidate_id": first, "paths": ["core.py"]}, {"candidate_id": second, "paths": ["core.py", "util.py"]}]
        refused = self.call("merge_candidate_parts", reason="Combine", parts=parts)  # refuse, the default
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("Parts overlap: core.py", refused["reason"])
        self.assertEqual(self.call("merge_candidate_parts", reason="Combine", parts=parts, on_conflict="refuse")["reason"],
                         refused["reason"])
        merged = self.call("merge_candidate_parts", reason="The first core", parts=parts, on_conflict="first")
        self.assertEqual((merged["outcome"], merged["candidate_id"], merged["conflicts"]),
                         ("done", "candidate-3", [{"path": "core.py", "kept": 1, "dropped": [2]}]))
        self.assertEqual([part["files"] for part in merged["parts"]], [1, 1])  # what each part copied
        self.assertNotIn("deleted", merged)
        self.assertEqual(self.worktree(), {"core.py": GOOD, "util.py": UTIL})
        # The same bytes at one path are no conflict: nothing is lost whichever part copies them.
        same = self.call("merge_candidate_parts", reason="One util", on_conflict="first", parts=[
            {"candidate_id": second, "paths": ["util.py"]}, {"candidate_id": "candidate-3", "changed_since": first}])
        self.assertEqual((same["outcome"], same["conflicts"], [part["files"] for part in same["parts"]]),
                         ("done", [], [1, 0]))
        self.assertEqual(self.worktree(), {"core.py": GOOD, "util.py": UTIL})


class GroupTests(Job, unittest.TestCase):
    def test_a_split_merges_what_each_request_changed_into_one_candidate_that_becomes_the_current_one(self):
        self.start(max_attempts=3, parallel={"enabled": True})
        first = self.candidate("bad")
        split = self.group("split", "good", "util")
        self.assertEqual((split["outcome"], split["group"], split["base"], split["mode"], split["candidate_id"]),
                         ("done", "split", first, "initial", "candidate-4"))
        # Each request's workspace started from the base; its changed drafts are a workspace's candidate.
        self.assertEqual(self.requests(split, "request", "status", "candidate_id", "changes"),
                         [(1, "completed", "candidate-2", {"added": 0, "removed": 0, "modified": 1}),
                          (2, "completed", "candidate-3", {"added": 1, "removed": 0, "modified": 0})])
        for entry in split["requests"]:
            record = candidates.read(self.job_dir / "implementation-workspaces" / entry["workspace_id"] / "record.json")
            self.assertEqual((record["start"], record["group"]["kind"], record["group"]["request"]),
                             (first, "split", entry["request"]))
        self.assertEqual((split["conflicts"], split["rerun"], split["deleted"]), ([], [], []))
        self.assertEqual(split["merge"]["parts"], [
            {"candidate_id": "candidate-2", "request": 1, "files": 1, "changed_since": first},
            {"candidate_id": "candidate-3", "request": 2, "files": 1, "changed_since": first}])
        # The merged candidate is the current one, with both changes; the workspaces' are not.
        self.assertEqual((ledger.candidate(self.job_state()), self.worktree()), ("candidate-4", {"core.py": GOOD,
                                                                                                "util.py": UTIL}))
        made = self.record("candidate-4")["made"]
        self.assertEqual((made["by"], made["mode"], made["group"]["kind"]), ("merge", "initial", "split"))
        self.assertEqual([self.record(name)["made"]["by"] for name in ("candidate-2", "candidate-3")],
                         ["workspace", "workspace"])
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assert_original_unchanged()

    def test_a_split_keeps_the_earlier_requests_file_where_two_changed_one_path_and_names_the_later_to_rerun(self):
        self.start(max_attempts=2, parallel={"enabled": True})
        split = self.group("split", "good", "bad util")  # before the first candidate: both start from no file
        self.assertEqual((split["outcome"], split["base"], split["candidate_id"]), ("partial", None, "candidate-3"))
        self.assertEqual((split["conflicts"], split["rerun"]), ([{"path": "core.py", "kept": 1, "dropped": [2]}], [2]))
        self.assertEqual([(part["request"], part["files"]) for part in split["merge"]["parts"]], [(1, 1), (2, 1)])
        self.assertEqual((ledger.candidate(self.job_state()), self.worktree()), ("candidate-3", {"core.py": GOOD,
                                                                                                "util.py": UTIL}))

    def test_a_speculating_group_saves_each_version_and_changes_no_candidate(self):
        self.start(max_attempts=3, parallel={"enabled": True})
        first = self.candidate("bad")
        head, drafts = self.head(), self.drafts()
        versions = self.group("speculate", "good", "good util", role="repair")
        self.assertEqual((versions["outcome"], versions["mode"], versions["candidates"]),
                         ("done", "behavior_repair", ["candidate-2", "candidate-3"]))
        self.assertNotIn("candidate_id", versions)
        self.assertEqual(self.requests(versions, "request", "candidate_id"), [(1, "candidate-2"), (2, "candidate-3")])
        # As saving the workspaces' drafts does: the job's candidate, worktree and drafts stay.
        self.assertEqual((ledger.candidate(self.job_state()), ledger.head(self.sealed()["progress"])["candidate"],
                          self.head(), self.drafts()), (first, first, head, drafts))
        self.assertEqual((self.progress()["author_attempts"], self.progress()["repair_attempts"]), (2, 1))
        self.assertEqual([sorted(self.record(name)["archive"]["files"]) for name in versions["candidates"]],
                         [["core.py"], ["core.py", "util.py"]])
        self.assertEqual([self.record(name)["made"]["group"]["kind"] for name in versions["candidates"]],
                         ["speculate", "speculate"])
        restored = self.call("restore_candidate", candidate_id="candidate-3", reason="The version with the helper")
        self.assertEqual((restored["outcome"], self.worktree()), ("done", {"core.py": GOOD, "util.py": UTIL}))

    def test_a_splits_author_of_a_scope_is_told_that_other_scopes_are_written_at_the_same_time(self):
        self.start(max_attempts=3, parallel={"enabled": True})
        concurrent = prompts.text("author.scope.concurrent")

        def seen(result):  # the feedback each request's author read (test_next_candidates' RUNNER keeps it)
            return [candidates.read(self.job_dir / "implementation-workspaces" / entry["workspace_id"] / "authoring"
                                    / ".nanolize-rewrite" / "seen-1.json") for entry in result["requests"]]
        split = self.call("run_parallel_agents", group="split", reason="By scope", requests=[
            {"scope": "scope-1", "instructions": "good"}, {"instructions": "util"}])
        told, other = seen(split)
        self.assertEqual((split["outcome"], [entry.get("scope") for entry in split["requests"]]),
                         ("done", ["scope-1", None]))
        self.assertEqual((told["controller_request"]["scope"], told["scope_brief"]["scope"],
                          told["scope_brief"]["concurrent"]), ("scope-1", "scope-1", concurrent))
        self.assertNotIn("scope_brief", other)  # a request without a scope or capabilities is told of none
        # A speculating group's versions each write the same scope: none is told of others.
        versions = self.call("run_parallel_agents", group="speculate", reason="Two tries", requests=[
            {"scope": "scope-1", "instructions": "good"}, {"scope": "scope-1", "instructions": "good util"}])
        self.assertEqual([("concurrent" in item["scope_brief"], item["scope_brief"]["scope"]) for item in seen(versions)],
                         [(False, "scope-1"), (False, "scope-1")])

    def test_the_group_is_blocked_while_the_parallel_mode_is_off(self):
        self.start(max_attempts=3, parallel={"enabled": False})  # left off: the job keeps no parallel at all
        self.assertNotIn("parallel", self.config["strategy"])
        for setting in (None, {"enabled": False, "max_agents": 4, "speculation": 2, "widen": True}):
            if setting is not None:
                self.config["strategy"]["parallel"] = setting
            state = self.job_state()
            self.assertEqual({item["name"]: item["blocked"] for item in job_tools.catalog(state)}["run_parallel_agents"],
                             OFF)
            self.assertEqual({item["name"]: item["blocked"] for item in controller._tools(state)}["run_parallel_agents"],
                             OFF)  # the controller's tools table
            self.assertEqual(self.group("split", "good", "util"), {"outcome": "blocked", "reason": OFF})
        self.assertFalse((self.job_dir / "implementation-workspaces").exists())
        self.assertEqual((self.progress()["author_attempts"], ledger.candidate(self.job_state())), (0, None))
        self.config["strategy"]["parallel"] = controller.normalize_policy({"parallel": {"enabled": True}})["parallel"]
        self.assertIsNone({item["name"]: item["blocked"] for item in job_tools.catalog(self.job_state())}[
            "run_parallel_agents"])

    def test_at_most_max_agents_authors_run_at_once_and_the_rest_wait(self):
        self.start(max_attempts=2, parallel={"enabled": True, "max_agents": 2})
        lock, running, times = threading.Lock(), [0, 0], {}

        def author(config, deadline, authoring=None, log_path=None, **_):
            with lock:
                running[0] += 1
                running[1] = max(running)
            started = time.monotonic()
            time.sleep(0.3)
            (authoring / ("part_" + authoring.parent.name[-12:] + ".py")).write_text("X = 1\n")
            with lock:
                running[0] -= 1
            times[authoring.parent.name] = (started, time.monotonic())
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            split = self.group("split", "first", "second", "third")
        self.assertEqual((split["outcome"], len(split["merge"]["parts"])), ("done", 3))
        self.assertEqual(running[1], 2)  # never more than max_agents at once
        spans = [times[entry["workspace_id"]] for entry in split["requests"]]
        self.assertLess(max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1]))  # the first two ran together
        self.assertGreaterEqual(spans[2][0], min(spans[0][1], spans[1][1]))  # the third waited for one to end
        self.assertIn("3 author sessions in implementation workspaces, 2 at a time",
                      json.dumps(candidates.read(self.job_dir / "public.json")["events"]))
        self.assertEqual(self.progress()["author_attempts"], 1)  # three sessions, one author call

    def test_a_group_is_one_author_call_and_one_repair_round(self):
        self.start(max_attempts=2, parallel={"enabled": True})
        first = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(advice.advise(self.job_state())["stalled_rounds"], 0)
        during = []

        def author(config, deadline, authoring=None, log_path=None, **_):
            during.append(candidates.read(self.job_dir / "checkpoint.json")["progress"]["author_attempts"])
            (authoring / "util.py").write_text(UTIL)
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            split = self.group("split", "util", "util", role="repair")
        self.assertEqual((split["outcome"], split["mode"], split["candidate_id"], during), ("done", "behavior_repair",
                                                                                             "candidate-4", [2, 2]))
        progress = self.progress()
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"]), (2, 1))  # charged before they ran
        self.assertEqual(self.call("run_agent", role="repair")["reason"], "No author attempt remains")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")  # the helper repairs nothing
        state = self.job_state()
        steps = advice.recorded(state)
        self.assertEqual([step["authors"] for step in steps if "attempt" not in step], [["initial"], ["behavior_repair"]])
        self.assertEqual([(step["attempt"], step["mode"], step["source"]) for step in steps if "attempt" in step],
                         [(1, "initial", "author"), (4, "behavior_repair", "merge")])
        self.assertEqual(advice.policy_progress(state)["author_attempts"], 2)
        self.assertEqual(advice.advise(state)["stalled_rounds"], 1)  # the group's candidate: one round
        self.assertEqual(first, "candidate-1")

    def test_a_group_charges_a_repair_round_or_an_optimization_attempt_only_as_its_role_says(self):
        # Decision 86: the tool's description (what the job tool catalog shows) said every group is "one author attempt
        # and one repair round". spend charges a repair round to a repair group alone and an optimization attempt to an
        # optimize group, as the controller's guide (controller.parallel) and docs/job-tools.md say.
        summary = job_tools.lookup("run_parallel_agents").summary
        self.assertNotIn("one author attempt and one repair round", summary)
        self.assertIn("one author attempt (a repair group also one repair round, an optimize group one optimization "
                      "attempt)", summary)
        # Three optimizations, a number of the owner's: under the default a group that could only optimize for
        # size is refused, as any optimize call is (advice.size_only).
        self.start(max_attempts=5, max_optimization_attempts=3, parallel={"enabled": True})
        self.candidate("good")

        def counts():
            progress = self.progress()
            return progress["author_attempts"], progress["repair_attempts"], progress["optimization_attempts"]
        before = counts()
        for role, charged in (("implement", (1, 0, 0)), ("repair", (1, 1, 0)), ("optimize", (1, 0, 1))):
            self.assertEqual(self.group("speculate", "util", "bad", role=role)["outcome"], "done", role)
            after = counts()
            self.assertEqual(tuple(now - then for now, then in zip(after, before)), charged, role)
            before = after

    def test_a_split_from_another_base_or_over_given_up_drafts_builds_on_the_bases_files(self):
        self.start(max_attempts=5, parallel={"enabled": True})
        first, second = self.candidate("good"), self.candidate("bad util")
        restorations = self.progress()["restorations"]
        split = self.group("split", "util", "good", base=first)  # the drafts are the second's
        self.assertEqual((split["outcome"], split["base"], split["candidate_id"]), ("partial", first, "candidate-4"))
        self.assertEqual(self.requests(split, "request", "candidate_id", "not_saved"),
                         [(1, "candidate-3", None), (2, None, "its author changed no file of " + first)])
        self.assertEqual(self.worktree(), {"core.py": GOOD, "util.py": UTIL})  # the first's core, not the drafts'
        self.assertEqual(self.progress()["restorations"], restorations + 1)  # the first's files went back first
        self.call("run_agent", instructions="bad dropu")  # drafts no save took
        self.assertIn("discard_drafts", self.group("split", "bad", "util")["reason"])
        again = self.group("split", "bad", "util", discard_drafts=True)  # from the current candidate
        self.assertEqual((again["outcome"], again["base"], again["candidate_id"]), ("partial", "candidate-4", "candidate-6"))
        self.assertEqual(self.worktree(), {"core.py": BAD, "util.py": UTIL})  # util.py is the base's, not gone
        self.assertNotIn("author_call", self.progress())
        self.assertEqual(second, "candidate-2")

    def test_a_group_whose_every_session_ran_out_of_time_with_drafts_is_given_back(self):
        self.start(max_attempts=2, parallel={"enabled": True})

        def author(config, deadline, authoring=None, log_path=None, **_):
            (authoring / "util.py").write_text(UTIL)
            return execution.TimeLimited(124)  # stopped at nanolize's time limit
        with patch.object(execution, "_run_runner", side_effect=author):
            split = self.group("split", "one", "two")
        self.assertEqual((split["outcome"], split["counted"], split["candidate_id"]), ("partial", False, "candidate-3"))
        self.assertEqual(self.requests(split, "status", "time_limited"), [("failed", True), ("failed", True)])
        self.assertEqual(self.progress()["author_attempts"], 0)  # their drafts are saved, and the call given back
        steps = advice.recorded(self.job_state())
        self.assertEqual([(step.get("attempt"), step["authors"]) for step in steps], [(3, [])])

    def test_a_request_that_removed_a_base_file_leaves_it_and_the_result_lists_it(self):
        self.start(max_attempts=2, parallel={"enabled": True})
        first = self.candidate("good util")
        split = self.group("split", "bad", "dropu")
        self.assertEqual((split["outcome"], split["deleted"], split["rerun"]),
                         ("done", [{"path": "util.py", "requests": [2]}], []))
        self.assertEqual([(part["request"], part["files"]) for part in split["merge"]["parts"]], [(1, 1), (2, 0)])
        self.assertEqual((self.record(split["candidate_id"])["made"]["parts"][0]["changed_since"], self.worktree()),
                         (first, {"core.py": BAD, "util.py": UTIL}))

    def test_a_split_that_merges_nothing_says_why_as_it_was(self):
        # merge.reason, which the controller reads for a split that ended no_candidate, said "No request changed a file
        # of candidate-1" whenever there was nothing to copy: also when the requests changed files and no save took
        # them (their calls were rejected, or a save refused), and when what they saved only removed a file.
        self.start(max_attempts=4, parallel={"enabled": True})
        first = self.candidate("good util")
        rejected = self.group("split", "bad tamper", "bad tamper")  # each changed its frozen inputs too
        self.assertEqual(self.requests(rejected, "status", "candidate_id", "not_saved"),
                         [("rejected", None, "its author call was rejected (workspace_inputs_changed)")] * 2)
        self.assertEqual([entry["changes"]["modified"] for entry in rejected["requests"]], [1, 1])  # they wrote
        self.assertEqual((rejected["outcome"], rejected["merge"]),
                         ("no_candidate", {"outcome": "blocked", "reason": "No request's drafts were saved to merge: "
                                                                           "each request's not_saved says why"}))
        removed = self.group("split", "dropu", "dropu")  # saved, but each only removed util.py
        self.assertEqual((removed["outcome"], removed["deleted"], [entry["candidate_id"] for entry in removed["requests"]]),
                         ("no_candidate", [{"path": "util.py", "requests": [1, 2]}], ["candidate-2", "candidate-3"]))
        self.assertEqual(removed["merge"]["reason"], "The saved requests added or changed no file of " + first
                         + ", and a merge deletes none: deleted lists the files they removed")
        self.assertEqual((ledger.candidate(self.job_state()), self.worktree()), (first, {"core.py": GOOD, "util.py": UTIL}))

    def test_a_split_refuses_its_merge_where_a_file_would_meet_a_directory_its_drafts_hold(self):
        # As merge_candidate_parts refuses it (decision 59): a directory the drafts hold that is no candidate's (an
        # author left it empty) where a request wrote a file of that name. Before, the drafts held the base's files,
        # so they stayed, and the merge copied the request's util.py into that directory (util.py/util.py).
        self.start(max_attempts=3, parallel={"enabled": True})
        first = self.candidate("good")
        (self.job_dir / "authoring" / "util.py").mkdir()
        split = self.group("split", "util", "bad")
        self.assertEqual((split["outcome"], split["candidate_id"], split["merge"]), (
            "no_candidate", None, {"outcome": "blocked",
                                   "reason": "A file and a directory of the same name would meet at: util.py"}))
        self.assertEqual(self.requests(split, "request", "candidate_id"), [(1, "candidate-2"), (2, "candidate-3")])
        # Nothing replaced the drafts or the candidate; the group counted.
        self.assertEqual((ledger.candidate(self.job_state()), self.sealed()["phase"], self.worktree()),
                         (first, "edited", {"core.py": GOOD, "util.py": None}))
        self.assertEqual(((self.job_dir / "authoring" / "core.py").read_text(), sorted(self.drafts())), (GOOD, ["core.py"]))
        self.assertTrue((self.job_dir / "authoring" / "util.py").is_dir())
        self.assertEqual(self.progress()["author_attempts"], 2)
        refused = self.call("merge_candidate_parts", reason="Its helper",
                            parts=[{"candidate_id": "candidate-2", "changed_since": first}])
        self.assertEqual((refused["outcome"], refused["reason"]), ("blocked", split["merge"]["reason"]))

    def test_a_split_replaces_a_file_its_drafts_hold_read_only(self):
        # An author left core.py read-only, and the base holds it so (its mode is part of the candidate). A request
        # that wrote core.py anew changed it: the merge puts the request's file in its place. Before, copying over the
        # read-only draft raised PermissionError once the drafts were sealed, and the group ended in an error.
        self.start(max_attempts=3, parallel={"enabled": True})
        self.call("run_agent", instructions="good")
        os.chmod(self.job_dir / "authoring" / "core.py", 0o444)
        first = self.call("save_candidate", reason="Its core read-only")["candidate_id"]
        self.assertEqual(self.record(first)["archive"]["modes"], {"core.py": 0o444})

        def author(config, deadline, authoring=None, log_path=None, **_):
            asked = candidates.read(authoring / ".nanolize-rewrite" / "feedback.json")["controller_request"]
            if asked["instructions"] == "anew":
                (authoring / "core.py").unlink()  # as an editor that writes a new file in place of the old one
                (authoring / "core.py").write_text(BAD)
            else:
                (authoring / "util.py").write_text(UTIL)
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            split = self.group("split", "anew", "helper")
        self.assertEqual((split["outcome"], split["candidate_id"], split["conflicts"]), ("done", "candidate-4", []))
        self.assertEqual(self.worktree(), {"core.py": BAD, "util.py": UTIL})
        written = self.record("candidate-2")["archive"]["modes"]["core.py"]  # the request's own file, as it wrote it
        self.assertNotEqual(written, 0o444)
        self.assertEqual(self.record("candidate-4")["archive"]["modes"], {"core.py": written, "util.py": written})

    def test_a_split_and_a_merge_copy_into_a_directory_the_drafts_hold_read_only(self):
        # Decision 71's other side: an author left its package directory read-only (its files writable; a directory's
        # mode is no part of a candidate). A split or a merge removed each draft before copying the candidate's file,
        # which that directory refuses: PermissionError once the drafts were sealed, the group charged, and the same
        # again on every try. Writing into the draft, as every copy did before decision 71, works there.
        self.start(max_attempts=4, parallel={"enabled": True})
        package = self.job_dir / "authoring" / "pkg"
        self.addCleanup(lambda: package.is_dir() and os.chmod(package, 0o755))  # so the test's folder can go

        def author(config, deadline, authoring=None, log_path=None, **_):
            authoring = authoring or self.job_dir / "authoring"  # run_agent's author works in the job's own
            asked = candidates.read(authoring / ".nanolize-rewrite" / "feedback.json")["controller_request"]
            (authoring / "pkg").mkdir(exist_ok=True)
            (authoring / "pkg" / "core.py").write_text(BAD if asked["instructions"] == "bad" else GOOD)
            if asked["instructions"] == "helper":
                (authoring / "util.py").write_text(UTIL)
            if asked["instructions"] == "seal":
                os.chmod(authoring / "pkg", 0o555)
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            self.call("run_agent", instructions="seal")
            first = self.call("save_candidate", reason="Its package read-only")["candidate_id"]
            self.assertEqual(os.stat(package).st_mode & 0o777, 0o555)
            split = self.group("split", "bad", "helper")
        self.assertEqual((split["outcome"], split["candidate_id"]), ("done", "candidate-4"))
        self.assertEqual(((self.job_dir / "worktree" / "pkg" / "core.py").read_text(), self.worktree()["util.py"]),
                         (BAD, UTIL))
        # merge_candidate_parts (decision 71, step 2) the same way: the first's core back over the split's.
        merged = self.call("merge_candidate_parts", reason="The first core",
                           parts=[{"candidate_id": first, "paths": ["pkg/core.py"]}])
        self.assertEqual((merged["outcome"], (package / "core.py").read_text()), ("done", GOOD))
        self.assertEqual(os.stat(package).st_mode & 0o777, 0o555)  # the author's directory, as it left it

    def test_a_group_is_refused_before_anything_is_made_or_spent(self):
        self.start(max_attempts=3, parallel={"enabled": True, "speculation": 2})
        self.candidate("bad")
        self.call("run_agent", instructions="good util")  # its drafts wait for a save
        for params, problem in (
                ({"group": "speculate", "requests": [{"instructions": "good"}] * 3}, "speculate with at most 2 versions"),
                ({"group": "split", "requests": [{"role": "repair"}, {"role": "optimize"}]}, "share one role"),
                ({"group": "split", "requests": [{}, {}], "base": "candidate-9"}, "Unknown candidate"),
                ({"group": "split", "requests": [{}, {"scope": "scope-9"}]}, "Request 2: scope names no scope"),
                ({"group": "split", "requests": [{}, {"capabilities": ["extra"]}]}, "Request 2: Guidance names"),
                # A split replaces the drafts, which an author call's unsaved drafts refuse.
                ({"group": "split", "requests": [{}, {}]}, "pass discard_drafts=true")):
            refused = self.call("run_parallel_agents", reason="r", **params)
            self.assertEqual(refused["outcome"], "blocked", params)
            self.assertIn(problem, refused["reason"])
        for params in ({"group": "split", "requests": [{}]}, {"group": "split", "requests": [{"role": "reviewer"}] * 2},
                       {"group": "both", "requests": [{}, {}]}):
            with self.assertRaises(ValueError):  # the tool's schema: what a controller's answer is checked against
                self.call("run_parallel_agents", reason="r", **params)
        self.assertFalse((self.job_dir / "implementation-workspaces").exists())
        self.assertEqual(self.progress()["author_attempts"], 2)
        self.config["strategy"]["parallel"]["speculation"] = 1  # 1 lets no group speculate
        self.assertIn("at most 1 version (", self.group("speculate", "good", "util")["reason"])

    def test_a_session_the_runner_could_not_run_pauses_the_job_and_saves_nothing(self):
        self.start(max_attempts=3, parallel={"enabled": True})
        with self.assertRaisesRegex(execution.RunnerOutputRejected, "usage limit"):
            self.group("split", "good", "limit")
        state = self.job_state()
        line = state.history[-1]
        self.assertEqual((line["tool"], line["status"]), ("run_parallel_agents", "stopped"))
        self.assertEqual([(entry["status"], entry.get("unavailable", False), entry["candidate_id"])
                          for entry in line["result"]["requests"]], [("completed", False, None), ("rejected", True, None)])
        self.assertEqual((state.progress["author_attempts"], ledger.candidates(state), ledger.candidate(state)),
                         (1, [], None))  # the group counted: one session ran
        self.assertEqual([step["authors"] for step in advice.recorded(state)], [["initial"]])

    def test_a_later_call_may_name_the_splits_candidate_and_a_group_without_one_ends_the_batch(self):
        calls = [{"tool": "run_parallel_agents", "arguments_json": json.dumps(
                     {"group": "split", "reason": "r", "requests": [{"scope": "scope-1"}, {"scope": "scope-2"}]})},
                 {"tool": "compare_behavior", "arguments_json": "{}"},
                 {"tool": "select_candidate", "arguments_json": json.dumps({"candidate_id": "$1.candidate_id",
                                                                           "reason": "r"})}]
        runnable, dropped, errors = controller.parse(calls)
        self.assertEqual((len(runnable), dropped, errors), (3, [], []))
        merged = {"tool": "run_parallel_agents", "status": "ok", "outcome": "done",
                  "result": {"outcome": "done", "candidate_id": "candidate-4"}}
        self.assertEqual(controller._fate(runnable[2], {0: merged, 1: {"tool": "compare_behavior", "status": "ok",
                                                                       "outcome": "checks_passed"}}, False),
                         ("run", {"candidate_id": "candidate-4", "reason": "r"}))
        for outcome, ends in (("done", False), ("partial", False), ("rejected", True), ("no_candidate", True)):
            line = {**merged, "outcome": outcome, "result": {"outcome": outcome}}
            self.assertEqual(controller._ends(line), ends, outcome)
            if ends:
                self.assertEqual(controller._fate(runnable[1], {0: line}, False)[1], controller.NO_CANDIDATE)

    def test_no_later_call_of_the_answer_may_name_the_candidate_id_of_a_speculating_group(self):
        # Decision 64: a speculating group returns its versions as candidates and never a candidate_id. Before, a
        # reference to one passed parse and its call was skipped once the group had run, as one that could not be
        # resolved; now parse refuses it, saying where the versions are, and the calls before it run as before.
        def call(tool, **params):
            return {"tool": tool, "arguments_json": json.dumps(params)}
        versions = call("run_parallel_agents", group="speculate", reason="r", requests=[{"instructions": "a"},
                                                                                    {"instructions": "b"}])
        restore = call("restore_candidate", candidate_id="$1.candidate_id", reason="r")
        runnable, dropped, errors = controller.parse([versions, restore, call("compare_behavior")])
        self.assertEqual([item["tool"] for item in runnable], ["run_parallel_agents"])
        self.assertEqual([(item["tool"], item["status"]) for item in dropped],
                         [("restore_candidate", "invalid"), ("compare_behavior", "skipped")])
        self.assertEqual(errors, ["call 2 (restore_candidate): reference $1.candidate_id: call 1 (run_parallel_agents) "
                                  "is a speculate group, which returns no candidate_id: its versions are its result's "
                                  "candidates, so restore the one to try (restore_candidate) in a later round"])
        self.assertEqual(dropped[0]["reason"], errors[0])  # the refused call's receipt says it
        # Wherever the reference stands, a later group's base too; a split's candidate stays referable.
        later = call("run_parallel_agents", group="split", reason="r", base="$1.candidate_id", requests=[{}, {}])
        self.assertIn(controller.SPECULATED.format(number=1), controller.parse([versions, later])[2][0])
        split = {**json.loads(versions["arguments_json"]), "group": "split"}
        merged = {**versions, "arguments_json": json.dumps(split)}
        self.assertEqual(controller.parse([merged, restore, later])[2], [])
        # A group whose own arguments are invalid makes the call naming it skipped, as before.
        broken = {**versions, "arguments_json": "{"}
        self.assertEqual([item["status"] for item in controller.parse([broken, restore])[1]], ["invalid", "skipped"])


if __name__ == "__main__":
    unittest.main()
