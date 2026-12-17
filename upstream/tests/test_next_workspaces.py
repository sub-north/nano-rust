# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implementation workspaces of controller jobs:
authors work in parallel in independent workspaces, each request with its own role,
charged before any author starts; a workspace's drafts become a saved candidate without touching
the job's current candidate, and only restore, select or merge integrates one."""
import unittest
from pathlib import Path
from unittest.mock import patch

from test_next_candidates import BAD, GOOD, REVIEW, UTIL, NextJob, read
from nanolize import execution, source_reference
from nanolize.job_tools import ledger, read_journal


def read_text(path):
    return Path(path).read_text()


class WorkspaceTests(NextJob, unittest.TestCase):
    def create(self, candidate_id=None):
        created = self.call("create_implementation_workspace", reason="An independent implementation",
                            candidate_id=candidate_id)
        self.assertEqual(created["outcome"], "created", created)
        return created["workspace_id"]

    def workspace(self, workspace_id):
        return self.job_dir / "implementation-workspaces" / workspace_id

    def batch(self, ids, instructions, **options):
        return self.call("run_workspace_agents", requests=[
            {"workspace_id": identity, "instructions": text} for identity, text in zip(ids, instructions)], **options)

    def keep(self, workspace_id):
        saved = self.call("save_workspace_candidate", workspace_id=workspace_id, reason="Keep this draft")
        self.assertEqual(saved["outcome"], "saved", saved)
        return saved["candidate_id"]

    def test_parallel_authors_overlap_and_their_saved_drafts_merge_into_a_candidate_verified_anew(self):
        self.start(max_attempts=2)
        head, ids = self.head(), [self.create(), self.create()]
        batch = self.batch(ids, ["barrier good", "barrier util"], max_parallel=2)
        self.assertEqual([call["status"] for call in batch["calls"]], ["completed", "completed"], batch)
        starts = [float(path.read_text()) for path in self.barrier.glob("*.start")]
        ends = [float(path.read_text()) for path in self.barrier.glob("*.end")]
        self.assertEqual((len(starts), len(ends)), (2, 2))
        self.assertLess(max(starts), min(ends))  # both ran at once
        self.assertEqual(self.progress()["author_attempts"], 2)
        self.assertEqual((self.head(), ledger.candidate(self.job_state()), self.drafts()), (head, None, {}))
        candidates = [self.keep(identity) for identity in ids]
        self.assertEqual((candidates, ledger.candidate(self.job_state()), self.head()),
                         (["candidate-1", "candidate-2"], None, head))
        merged = self.call("merge_candidate_parts", reason="One module from each", parts=[
            {"candidate_id": candidates[0], "paths": ["core.py"]}, {"candidate_id": candidates[1], "paths": ["util.py"]}])
        self.assertEqual((merged["outcome"], merged["candidate_id"]), ("done", "candidate-3"))
        self.assertEqual(ledger.latest(self.job_state(), "verification"), (None, None))
        self.call("run_checks")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(((self.job_dir / "worktree" / "core.py").read_text(),
                          (self.job_dir / "worktree" / "util.py").read_text()), (GOOD, UTIL))
        self.assert_original_unchanged()

    def test_what_a_workspaces_author_was_lent_is_on_record_with_the_mode_of_its_call(self):
        # Before: the call was started without its mode, so the record of what it was lent said null.
        self.start(max_attempts=2)
        identity = self.create()
        [call] = self.batch([identity], ["good"])["calls"]
        self.assertEqual((call["status"], call["mode"]), ("completed", "initial"), call)
        lent = source_reference.granted(self.job_dir)["calls"]
        self.assertEqual([(record["workspace"], record["mode"], record["files"]) for record in lent],
                         [(identity, "initial", 1)])

    def test_a_failed_author_keeps_its_drafts_and_its_successful_sibling(self):
        self.start(max_attempts=3)
        ids = [self.create(), self.create()]
        batch = self.batch(ids, ["good", "util fail"])
        self.assertEqual((batch["outcome"], [(call["status"], call["exit_code"]) for call in batch["calls"]]),
                         ("partial", [("completed", 0), ("failed", 7)]))
        self.assertEqual(sorted(self.drafts(self.workspace(ids[1]) / "authoring")), ["util.py"])  # kept
        self.assertEqual([self.keep(identity) for identity in ids], ["candidate-1", "candidate-2"])
        self.assertEqual((self.progress()["author_attempts"], ledger.candidate(self.job_state())), (2, None))

    def test_a_workspace_whose_author_changed_its_inputs_cannot_be_saved_but_its_sibling_can(self):
        self.start(max_attempts=3)
        ids = [self.create(), self.create()]
        batch = self.batch(ids, ["good", "good tamper"])
        self.assertEqual([call["status"] for call in batch["calls"]], ["completed", "rejected"])
        self.assertEqual(batch["calls"][1]["problem"], "changed the workspace's frozen inputs")
        self.assertEqual(self.keep(ids[0]), "candidate-1")
        refused = self.call("save_workspace_candidate", workspace_id=ids[1], reason="Unsafe")
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("had its frozen inputs changed", refused["reason"])
        self.assertEqual(self.call("run_workspace_agents", requests=[{"workspace_id": ids[1]}])["outcome"], "blocked")
        self.assertEqual([item["id"] for item in ledger.candidates(self.job_state())], ["candidate-1"])

    def test_a_batch_is_charged_before_any_author_starts_and_refused_whole_beyond_the_owners_limits(self):
        self.start(max_attempts=1)
        ids = [self.create(), self.create()]
        for requests, options, problem in (
                ([{"workspace_id": identity} for identity in ids], {}, "leaves 1 more author call"),
                ([{"workspace_id": ids[0]}], {"max_parallel": 3}, "allows 2 author calls at a time"),
                ([{"workspace_id": ids[0]}, {"workspace_id": ids[0]}], {}, "each workspace once"),
                ([{"workspace_id": "workspace-000000000000"}], {}, "Unknown workspace"),
                ([{"workspace_id": ids[0], "capabilities": ["extra"]}], {}, "outside the selection")):
            refused = self.call("run_workspace_agents", requests=requests, **options)
            self.assertEqual(refused["outcome"], "blocked", requests)
            self.assertIn(problem, refused["reason"])
        self.assertEqual(self.progress()["author_attempts"], 0)
        self.assertFalse(list((self.job_dir / "implementation-workspaces").glob("*/runner.log")))
        during = []

        def author(config, deadline, **options):
            during.append(read(self.job_dir / "checkpoint.json")["progress"]["author_attempts"])
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            self.assertEqual(self.call("run_workspace_agents", requests=[{"workspace_id": ids[0]}])["outcome"], "done")
        self.assertEqual(during, [1])  # sealed before the author started
        self.assertEqual(self.progress(), self.sealed()["progress"])

    def test_a_reviewer_in_a_workspace_that_writes_is_rejected_and_its_changes_discarded(self):
        self.start(max_attempts=3)
        first = self.candidate()
        identity = self.create(first)
        drafts = self.drafts(self.workspace(identity) / "authoring")
        batch = self.call("run_workspace_agents", requests=[{"workspace_id": identity, "role": "reviewer",
                                                              "instructions": "bad util"}])
        call, = batch["calls"]
        self.assertEqual((call["status"], call["role"], call["mode"]), ("rejected", "reviewer", "review"))
        self.assertIn("as a reviewer", call["problem"])
        self.assertEqual(self.drafts(self.workspace(identity) / "authoring"), drafts)
        self.assertEqual((self.workspace(identity) / "rejected-output" / "core.py").read_text(), BAD)
        self.assertEqual(ledger.candidate(self.job_state()), first)
        quiet = self.call("run_workspace_agents", requests=[{"workspace_id": identity, "role": "reviewer",
                                                             "instructions": "read"}])
        self.assertEqual(quiet["calls"][0]["status"], "completed")
        seen = read(self.workspace(identity) / "authoring" / ".nanolize-rewrite" / "seen-2.json")
        self.assertEqual(seen["controller_request"]["role"], "reviewer")

    def test_a_workspace_reviewers_report_comes_back_with_its_call(self):
        # The same gap as in the job's own workspace: a reviewer's call returned a status and counts only.
        self.start(max_attempts=6)
        first = self.candidate()
        identity, other = self.create(first), self.create(first)
        control = self.workspace(identity) / "authoring" / ".nanolize-rewrite"
        drafts = self.drafts(self.workspace(identity) / "authoring")
        batch = self.call("run_workspace_agents", requests=[
            {"workspace_id": identity, "role": "reviewer", "instructions": "report"},
            {"workspace_id": other, "role": "reviewer", "instructions": "read"}])
        reported, quiet = batch["calls"]
        self.assertEqual((batch["outcome"], reported["status"], quiet["status"]), ("done", "completed", "completed"))
        review = reported["review"]
        self.assertEqual({key: review[key] for key in ("status", "summary", "findings", "findings_total")},
                         {"status": "reported", **REVIEW, "findings_total": 1})
        self.assertEqual(quiet["review"], {"status": "missing"})  # nothing came back, which the result now says
        self.assertFalse((control / "review.json").exists())
        self.assertEqual(self.drafts(self.workspace(identity) / "authoring"), drafts)
        op = self.job_state().history[-1]
        self.assertEqual(sorted(item["kind"] for item in op["artifacts"]), ["agent", "agent", "review"])
        self.assertEqual(ledger.get(self.job_dir, self.job_state().history, review["artifact"]),
                         {"status": "reported", **REVIEW, "workspace_id": identity, "role": "reviewer"})
        # The workspace's own record of its calls holds it too (get_workspace_status).
        status = self.call("get_workspace_status", workspace_id=identity)
        self.assertEqual(status["workspaces"][0]["calls"][-1]["review"], review)
        # An implementing call in a workspace names no report.
        written = self.call("run_workspace_agents", requests=[{"workspace_id": other, "instructions": "util"}])
        self.assertNotIn("review", written["calls"][0])

    def test_a_workspace_reviewers_report_is_checked_like_any_reviewers(self):
        self.start(max_attempts=6)
        identity = self.create(self.candidate())
        authoring = self.workspace(identity) / "authoring"
        for instructions, expected in (
                ("strays", {"status": "reported", "summary": "Checked <private>/implementation-workspaces/" + identity
                            + "/authoring/core.py against <path>", "findings_total": 1,
                            "findings": [{"capabilities": ["core"], "path": None, "statement": "See <private>/"
                                          "implementation-workspaces/" + identity + "/authoring/core.py, line 2: the default wins."}]}),
                ("broken", {"status": "invalid", "reason": "the file is not JSON"}),
                ("linked", {"status": "invalid", "reason": "the file is a link or cannot be opened"})):
            with self.subTest(instructions=instructions):
                call, = self.call("run_workspace_agents", requests=[
                    {"workspace_id": identity, "role": "reviewer", "instructions": instructions}])["calls"]
                review = dict(call["review"])
                review.pop("artifact", None)
                self.assertEqual((call["status"], review), ("completed", expected))
                self.assertFalse((authoring / ".nanolize-rewrite" / "review.json").is_symlink())
        fenced, = self.call("run_workspace_agents", requests=[
            {"workspace_id": identity, "role": "reviewer", "instructions": "fenced"}])["calls"]
        self.assertEqual((fenced["status"], fenced["review"]["status"], set(fenced["review"])),
                         ("completed", "invalid", {"status", "reason"}))
        self.assertNotIn("config.get", read_text(self.workspace(identity) / "record.json"))

    def test_a_workspace_reviewer_that_wrote_a_generated_file_is_rejected_and_its_report_comes_back(self):
        self.start(max_attempts=4)
        identity = self.create(self.candidate())
        call, = self.call("run_workspace_agents", requests=[
            {"workspace_id": identity, "role": "reviewer", "instructions": "bad report"}])["calls"]
        self.assertEqual((call["status"], call["review"]["status"], call["review"]["findings"]),
                         ("rejected", "reported", REVIEW["findings"]))
        self.assertIn("as a reviewer", call["problem"])

    def test_a_workspace_starts_empty_or_with_only_a_saved_candidates_generated_files(self):
        self.start(max_attempts=3)
        self.assertEqual(self.drafts(self.workspace(self.create()) / "authoring"), {})
        first = self.candidate("good util")
        self.call("run_agent", instructions="bad")  # the job's drafts are no longer the candidate's
        identity = self.create(first)
        authoring = self.workspace(identity) / "authoring"
        self.assertEqual(self.drafts(authoring), self.record(first)["archive"]["files"])
        self.assertEqual((authoring / "core.py").read_text(), GOOD)
        self.assertFalse((authoring / "tests").exists())
        self.assertNotEqual(execution._git(authoring, "rev-parse", "--verify", "HEAD", check=False).returncode, 0)
        self.assertEqual(read(self.workspace(identity) / "record.json")["start"], first)
        for params in ({"candidate_id": "candidate-9", "reason": "x"}, {"reason": " "}):
            self.assertEqual(self.call("create_implementation_workspace", **params)["outcome"], "blocked")
        self.assertEqual(len(list((self.job_dir / "implementation-workspaces").iterdir())), 2)

    def test_a_new_workspace_gets_its_inputs_once_and_the_process_compiles_the_plan_once(self):
        # Making a workspace wrote its contract and knowledge twice (rewrite.make_workspace, then the installation of
        # the contract in force, which replaced them with the same bytes), each time from two compilations of the
        # same plan.json: four compilations for each workspace, and the workspaces of a group are made one after
        # another. For a project whose compilation took a minute and a half, 15 workspaces took 95 minutes.
        from nanolize import author_selfcheck, knowledge, rewrite
        from nanolize.job_tools import workspaces
        self.start(max_attempts=3)
        first = self.candidate("good util")
        knowledge._COMPILED.clear()  # a process that compiled nothing yet, as after a resume
        with patch.object(knowledge, "_compile", wraps=knowledge._compile) as compiled, \
                patch.object(knowledge, "write_knowledge_package", wraps=knowledge.write_knowledge_package) as written:
            ids = [self.create(), self.create(first), self.create()]
        self.assertEqual((compiled.call_count, written.call_count), (1, 3))
        # What each holds is what the job's own workspace holds, byte for byte, as its checkpoint sealed it.
        state, own = self.job_state(), self.job_dir / "authoring" / rewrite.CONTROL
        package = sorted(found.name for found in (own / "knowledge").iterdir())
        names = ["contract.json", *("knowledge/" + name for name in package)]
        self.assertEqual(len(package), 6)
        for identity in ids:
            directory = self.workspace(identity)
            control = directory / "authoring" / rewrite.CONTROL
            self.assertEqual([(control / name).read_bytes() for name in names], [(own / name).read_bytes() for name in names])
            self.assertEqual(sorted(found.name for found in (control / "knowledge").iterdir()), package)
            self.assertEqual(workspaces._inputs(directory), state.progress[workspaces.INPUTS][identity])
            self.assertEqual(workspaces._inputs(directory), workspaces._installed(state))
            self.assertIsNone(workspaces._usable(directory, state))
            self.assertTrue((control / author_selfcheck.SCRIPT_NAME).is_file())
        self.assertEqual((self.workspace(ids[1]) / "authoring" / "core.py").read_text(), GOOD)
        self.assertEqual([item.name for item in self.job_dir.iterdir() if item.name.startswith("knowledge-")], [])
        # Each takes an author call, which installs the contract in force again, from the package the process kept.
        with patch.object(knowledge, "_compile", wraps=knowledge._compile) as compiled:
            batch = self.batch(ids[:2], ["good util", "good util"])
        self.assertEqual(([call["status"] for call in batch["calls"]], compiled.call_count), (["completed", "completed"], 0))

    def test_saving_a_workspaces_drafts_keeps_the_current_candidate_until_one_is_restored(self):
        self.start(max_attempts=3)
        first = self.candidate()
        head, sealed = self.head(), self.sealed()
        empty = self.create()
        self.assertIn("holds no generated file", self.call("save_workspace_candidate", workspace_id=empty,
                                                           reason="Nothing yet")["reason"])
        identity = self.create(first)
        self.batch([identity], ["util"])
        saved = self.call("save_workspace_candidate", workspace_id=identity, reason="With a helper")
        self.assertEqual((saved["outcome"], saved["candidate_id"], saved["current_candidate"]),
                         ("saved", "candidate-2", first))
        record = self.record("candidate-2")
        self.assertEqual((record["commit"], record["made"]), (None, {
            "by": "workspace", "mode": "initial", "reason": "With a helper",
            "workspaces": [{"workspace_id": identity, "files": 2}]}))
        self.assertEqual(record["archive"]["files"], self.drafts(self.workspace(identity) / "authoring"))
        progress = self.sealed()["progress"]
        self.assertEqual((ledger.head(progress)["candidate"], self.head(), self.sealed()["phase"]),
                         (first, head, sealed["phase"]))
        self.assertEqual(self.progress(), progress)
        restored = self.call("restore_candidate", candidate_id="candidate-2", reason="Integrate the helper")
        self.assertEqual((restored["outcome"], restored["candidate_id"]), ("done", "candidate-3"))
        self.assertEqual((self.job_dir / "worktree" / "util.py").read_text(), UTIL)

    def test_workspace_status_reads_every_call_and_changes_nothing(self):
        self.start(max_attempts=3)
        ids = [self.create(), self.create()]
        self.batch(ids, ["good", "util fail"])
        files = {path: path.read_bytes() for path in self.job_dir.rglob("*") if path.is_file()
                 and path.name != "operations.jsonl"}
        status = self.call("get_workspace_status")
        self.assertEqual([(item["id"], item["usable"], [call["status"] for call in item["calls"]])
                          for item in status["workspaces"]], [(ids[0], True, ["completed"]), (ids[1], True, ["failed"])])
        one = self.call("get_workspace_status", workspace_id=ids[1])
        self.assertEqual([item["id"] for item in one["workspaces"]], [ids[1]])
        self.assertEqual(self.call("get_workspace_status", workspace_id="workspace-000000000000")["outcome"], "blocked")
        self.assertEqual({path: path.read_bytes() for path in self.job_dir.rglob("*") if path.is_file()
                          and path.name != "operations.jsonl"}, files)
        lines = [entry for entry in read_journal(self.job_dir) if entry.get("tool") == "get_workspace_status"]
        self.assertFalse(any(entry.get("artifacts") for entry in lines))
        self.assertEqual(status["workspaces"][1]["calls"][0]["exit_code"], 7)

    def test_a_workers_stop_during_a_call_leaves_its_line_stopped_and_a_failure_error(self):
        # Decision 86: a call that a stop of the job's worker ended says so on its line ("stopped"), as one a
        # cancellation, the deadline, a hold, a terminal record or a runner that cannot run ended always did. The
        # watchdog's own stop (ResourceTrackingFailed, decision 77's type) was journaled "error", as a failure.
        from nanolize.job_tools import workspaces
        self.start(max_attempts=3)
        for raised, status in ((execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk "
                                                                 "quota exceeded"), "stopped"),
                               (execution.JobHeld("The owner held the job"), "stopped"),
                               (execution.JobAlreadyTerminal("The job is terminal"), "stopped"),
                               (execution.JobCancelled("Owner requested cancellation"), "stopped"),
                               (execution.RunnerOutputRejected("The rewrite runner could not run", "runner_unavailable"),
                                "stopped"),
                               (RuntimeError("Git operation failed"), "error")):
            with self.subTest(raised=type(raised).__name__), \
                    patch.object(workspaces, "_create", side_effect=raised), self.assertRaises(type(raised)):
                self.call("create_implementation_workspace", reason="An independent implementation")
            line = read_journal(self.job_dir)[-1]
            self.assertEqual((line["tool"], line["status"], line["error"]),
                             ("create_implementation_workspace", status, type(raised).__name__))


if __name__ == "__main__":
    unittest.main()
