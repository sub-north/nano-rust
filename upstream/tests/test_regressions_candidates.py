# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the candidate tools, author calls and implementation workspaces: a merge that
saved an author's copy of the original, a save whose stop made the job unresumable, drafts that
could not be read or named, frozen inputs changed into links and directories, a runner's link
beside the frozen inputs, restore_drafts after a workspace save, the previous attempt after a stop
before a receipt, the usage a candidate reports and which workspaces the controller's context
lists. Each test drives a frozen job tool by tool through job_tools.invoke, as
test_next_candidates does."""
import json
import os
import subprocess
import unittest
import uuid
from unittest.mock import patch

import test_execution as fixture
import test_next_candidates as candidates
import test_original_overlap as overlap
import test_scopes
from nanolize import controller_memory, execution, records, scopes
from nanolize.job_tools import ledger, workspaces

read = candidates.read


def author(*lines):
    """test_next_candidates' author with more actions, one line each after its own."""
    return candidates.RUNNER + "".join(line + "\n" for line in lines)


class Job(candidates.NextJob):
    """A frozen controller job whose author is ``RUNNER`` (test_next_candidates' with more actions)."""
    RUNNER = candidates.RUNNER

    def start(self, **options):
        with patch.object(candidates, "RUNNER", self.RUNNER):
            super().start(**options)


class MergeTests(overlap.OverlapJob, unittest.TestCase):
    def test_a_merge_judges_the_drafts_it_leaves_in_place_as_a_save_of_them_does(self):
        # Before: save_candidate refused the copy, and merging one file of an earlier candidate saved it.
        self.start(max_attempts=6, original_overlap=overlap.AUTO)  # a job that sends drafts over the limits back
        self.call("run_agent", instructions="own util")
        first = self.call("save_candidate", reason="Its own code")["candidate_id"]
        head = self.head()
        self.assertEqual(self.call("run_agent", instructions="copy")["original_overlap"]["drafts"]["functions"], 5)
        # The copy is an author call's drafts no save took: the merge says it means to go over them (discard_drafts).
        refused = self.call("merge_candidate_parts", reason="The helper of the first", discard_drafts=True,
                            parts=[{"candidate_id": first, "paths": ["util.py"]}])
        self.assertEqual((refused["outcome"], refused["reason"]), ("rejected", "reproduces_original"))
        self.assertEqual({item["path"] for item in refused["original_overlap"]["listed_functions"]}, {"core.py"})
        self.assertEqual((self.head(), ledger.candidate(self.job_state())), (head, first))
        self.assertEqual(self.core(), overlap.ORIGINAL)  # the drafts stay for their author
        # A saved file merged over the copy: nothing that was not judged is left, and the merge goes through.
        merged = self.call("merge_candidate_parts", reason="Both files of the first",
                           parts=[{"candidate_id": first, "paths": ["core.py"]}])
        self.assertEqual((merged["outcome"], merged["candidate_id"]), ("done", "candidate-3"))
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), overlap.OWN)
        self.assert_original_unchanged()


class SaveTests(Job, unittest.TestCase):
    RUNNER = author(
        "if 'loglink' in actions: (control / 'run-1.log').write_text('log'); "
        "(control / 'latest.log').unlink(missing_ok=True); (control / 'latest.log').symlink_to('run-1.log')",
        "if 'badname' in actions: import os; (root / os.fsdecode(b'bad\\xff.py')).write_text('X = 1\\n')",
        "if 'big' in actions or 'small' in actions: "
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5000 if 'big' in actions else 7, "
        "'output_tokens': 1}}))")

    def test_a_save_stopped_after_it_replaced_the_job_s_runner_result_leaves_the_job_resumable(self):
        # The committed checkpoint was the last save's edited one, which seals runner-result.json: a stop
        # after the save rewrote that file made recovery refuse the job for good.
        self.start(max_attempts=4)
        first = self.candidate("good")
        self.assertEqual(self.sealed()["phase"], "edited")
        with patch.object(ledger, "archive", side_effect=execution.JobCancelled("Owner requested cancellation")), \
                self.assertRaises(execution.JobCancelled):
            self.call("save_candidate", reason="The same drafts again")
        execution._recover_checkpoint(self.config)  # what a resume does first
        self.assertEqual(ledger.candidate(self.job_state()), first)
        saved = self.call("save_candidate", reason="The same drafts again")
        self.assertEqual((saved["outcome"], saved["candidate_id"]), ("done", "candidate-2"))

    def test_a_link_a_runner_leaves_beside_the_frozen_inputs_is_neither_a_draft_nor_an_input(self):
        # Before: run_agent and integration passed it, and the edited checkpoint refused it after the commit.
        self.start(max_attempts=4)
        self.assertEqual(self.call("run_agent", instructions="good loglink")["outcome"], "completed")
        saved = self.call("save_candidate", reason="With a log beside the inputs")
        self.assertEqual((saved["outcome"], saved["candidate_id"]), ("done", "candidate-1"))
        sealed = self.sealed()
        self.assertEqual(sealed["phase"], "edited")
        self.assertIn(".nanolize-rewrite/contract.json", sealed["authoring_files"])
        self.assertFalse({".nanolize-rewrite/latest.log", ".nanolize-rewrite/run-1.log"}
                         & set(sealed["authoring_files"]))
        execution._validate_checkpoint(self.config)
        self.assertEqual(self.call("save_candidate", reason="Again")["outcome"], "done")

    def test_a_checkpoint_that_bound_a_runner_s_file_beside_the_inputs_still_validates(self):
        # Sealed before such files were left out: the record names one, which the snapshot now leaves out.
        self.start(max_attempts=4)
        self.candidate("good")
        record, count = self.sealed(), ".nanolize-rewrite/count"
        record["authoring_files"][count] = execution._sha256(self.job_dir / "authoring" / count)
        name = str(record["attempt"]) + "-edited.json"
        execution._save(self.job_dir / "checkpoints" / name, record)
        execution._save(self.job_dir / "checkpoint-seal.json", {"sha256": records.digest(record), "record": name})
        execution._save(self.job_dir / "checkpoint.json", record)
        execution._validate_checkpoint(self.config)

    def test_a_draft_whose_name_is_no_text_is_refused_before_anything_is_committed(self):
        # Before: run_agent raised after its call was sealed, and every save raised after its commit.
        self.start(max_attempts=5)
        first = self.candidate("good")
        head = self.head()
        called = self.call("run_agent", instructions="good badname")
        self.assertEqual((called["outcome"], called["changes"]), ("completed", None))  # no text: drafts unread
        refused = self.call("save_candidate", reason="With a name that is no text")
        self.assertEqual((refused["outcome"], refused["codes"]),
                         ("rejected", ["integration_rejected", "non_utf8_name"]))
        self.assertEqual((self.head(), ledger.candidate(self.job_state())), (head, first))
        rejection = read(self.job_dir / "attempts" / str(refused["attempt"]) / "rejection.json")
        self.assertEqual(rejection["categories"], {"non_utf8_name": ["bad\\xff.py"]})
        back = self.call("save_candidate", reason="Put back the drafts from before", restore_drafts=True)
        self.assertEqual(back["outcome"], "rejected")
        self.assertEqual(sorted(path.name for path in (self.job_dir / "authoring").glob("*.py")), ["core.py"])
        self.assertEqual(self.call("run_agent", instructions="util")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Its helper")["outcome"], "done")

    def test_restore_drafts_puts_back_the_drafts_of_the_author_call_after_a_workspace_save(self):
        # Before: the workspace's candidate took the attempt number under which run_agent kept them.
        self.start(max_attempts=5)
        workspace = self.call("create_implementation_workspace", reason="Another try")["workspace_id"]
        self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "util"}])
        self.call("run_agent", instructions="good tests")  # a test file of its own: integration refuses it
        saved = self.call("save_workspace_candidate", workspace_id=workspace, reason="Keep its helper")
        self.assertEqual(saved["candidate_id"], "candidate-1")
        refused = self.call("save_candidate", reason="With a test of my own", restore_drafts=True)
        self.assertEqual((refused["outcome"], refused["reason"]), ("rejected", "integration_rejected"))
        self.assertEqual(self.drafts(), {})  # the job's drafts from before the call: none
        kept = self.job_dir / "attempts" / str(refused["attempt"]) / "rejected-output"
        self.assertEqual((kept / "core.py").read_text(), candidates.GOOD)

    def test_a_call_stopped_before_its_receipt_is_the_previous_attempt_the_next_author_is_told_of(self):
        # Before: the handoff named the call before it (here a failure), as if this one had not run.
        self.start(max_attempts=5)
        self.candidate("good")
        self.assertEqual(self.call("run_agent", role="repair", instructions="fail")["outcome"], "rejected")
        real = ledger.put

        def put(job_dir, kind, value):
            if kind == "agent":
                raise execution.JobCancelled("Owner requested cancellation")
            return real(job_dir, kind, value)
        with patch.object(ledger, "put", side_effect=put), self.assertRaises(execution.JobCancelled):
            self.call("run_agent", role="repair", instructions="util")  # it ended and was sealed, then the stop
        execution._recover_checkpoint(self.config)
        self.assertEqual(controller_memory.handoff(self.config, self.job_state())["previous_attempt"], {
            "attempt": 3, "mode": "behavior_repair", "exit_code": 0, "author_called": True, "status": "completed"})

    def test_a_candidate_reports_what_the_author_call_that_wrote_its_drafts_used(self):
        # Before: the job's newest usage line, here a reviewer's that wrote nothing.
        self.start(max_attempts=5)
        self.call("run_agent", instructions="good big")
        self.call("run_agent", role="reviewer", instructions="small")
        saved = self.call("save_candidate", reason="The implementation")
        runner = read(self.job_dir / "attempts" / str(saved["attempt"]) / "runner.json")
        self.assertEqual(runner["usage"], {"status": "reported", "tokens": 5001, "cost": None, "input_tokens": 5000,
                                           "output_tokens": 1})


@unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root reads every file")
class UnreadableDraftTests(Job, unittest.TestCase):
    RUNNER = author("if 'lock' in actions: import os; (root / 'secret.py').write_text('X = 1\\n'); "
                    "os.chmod(root / 'secret.py', 0)")

    def test_an_unreadable_draft_costs_no_author_call_and_a_save_refuses_it_without_touching_the_candidate(self):
        self.start(max_attempts=5)
        first = self.candidate("good")
        head, files = self.head(), sorted(path.name for path in (self.job_dir / "worktree").iterdir())
        self.assertEqual(self.call("run_agent", instructions="good lock")["outcome"], "completed")
        sealed = self.sealed()
        blocked = self.call("run_agent", instructions="good")  # before: charged, sealed, then PermissionError
        self.assertEqual(blocked["outcome"], "blocked")
        self.assertIn("cannot be read", blocked["reason"])
        self.assertEqual(self.sealed(), sealed)  # nothing was spent
        refused = self.call("save_candidate", reason="With an unreadable file")  # before: PermissionError
        self.assertEqual((refused["outcome"], refused["reason"]), ("rejected", "integration_rejected"))
        self.assertEqual((self.head(), ledger.candidate(self.job_state())), (head, first))
        self.assertEqual(sorted(path.name for path in (self.job_dir / "worktree").iterdir()), files)
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), candidates.GOOD)
        self.assertEqual(self.git_status(), "")
        # The drafts from before the call that left the file come back, and the next call can start.
        self.assertEqual(self.call("save_candidate", reason="Put back", restore_drafts=True)["outcome"], "rejected")
        self.assertFalse((self.job_dir / "authoring" / "secret.py").exists())
        self.assertEqual(self.call("run_agent", instructions="good")["outcome"], "completed")

    def git_status(self):
        return subprocess.check_output(["git", "status", "--porcelain"], cwd=self.job_dir / "worktree", text=True)


class FrozenInputTests(Job, unittest.TestCase):
    RUNNER = author(
        "if 'kdir' in actions: (control / 'knowledge' / 'notes').mkdir(exist_ok=True)",
        "if 'klink' in actions: (control / 'knowledge' / 'notes.md').symlink_to(control / 'contract.json')",
        "if 'khard' in actions: import os; os.link(control / 'contract.json', control / 'knowledge' / 'notes.json')")

    def test_a_directory_or_a_link_among_a_workspace_s_frozen_inputs_is_a_change_of_them(self):
        # Before: "an unusable authoring repository", a workspace that stayed usable and was saved, and
        # every later call in it charged and failed before any author ran.
        self.start(max_attempts=8)
        made = {word: self.call("create_implementation_workspace", reason=word)["workspace_id"]
                for word in ("kdir", "klink", "khard")}
        ran = self.call("run_workspace_agents", requests=[{"workspace_id": identity, "instructions": "good " + word}
                                                          for word, identity in made.items()])
        self.assertEqual([call["problem"] for call in ran["calls"]], ["changed the workspace's frozen inputs"] * 3)
        self.assertEqual([item["usable"] for item in self.call("get_workspace_status")["workspaces"]], [False] * 3)
        spent = self.progress()["author_attempts"]
        for identity in made.values():
            self.assertIn("frozen inputs changed",
                          self.call("save_workspace_candidate", workspace_id=identity, reason="Keep")["reason"])
            self.assertIn("frozen inputs changed",
                          self.call("run_workspace_agents", requests=[{"workspace_id": identity}])["reason"])
        self.assertEqual(self.progress()["author_attempts"], spent)  # no call was charged
        self.assertEqual(ledger.candidates(self.job_state()), [])

    def test_a_directory_among_the_job_s_own_frozen_inputs_is_a_change_no_resume_undoes(self):
        # Before: a plain ValueError, which kept the resume that every time failed the same way.
        self.start(max_attempts=6)
        with self.assertRaises(execution.CheckpointInvalid):
            self.call("run_agent", instructions="good kdir")
        with self.assertRaises(execution.CheckpointInvalid):
            execution._recoverable_checkpoint(self.config)


class WorkspaceListTests(Job, unittest.TestCase):
    def test_the_context_lists_the_newest_workspaces(self):
        # Before: the twenty last by id, a random name.
        self.start(max_attempts=3)
        numbers = iter(range(99, 0, -1))  # each workspace's id sorts before the one made before it
        with patch.object(workspaces.uuid, "uuid4", side_effect=lambda: uuid.UUID(int=next(numbers) << 80)):
            made = [self.call("create_implementation_workspace", reason="Try " + str(n))["workspace_id"]
                    for n in range(22)]
        listed = [item["id"] for item in workspaces.workspaces(self.job_state())["items"]]
        self.assertEqual(listed, made[-20:])


class ScopedUsageTests(unittest.TestCase):
    """A fixed job's first implementation, written scope by scope: one call of several sessions."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    selection = test_scopes.FixedJobScopeTests.selection
    finish = test_scopes.FixedJobScopeTests.finish

    def test_the_call_reports_what_all_of_its_sessions_used(self):
        # Before: the last session's usage alone.
        test_scopes.FixedJobScopeTests.scoped_runner(self)
        self.runner.write_text(self.runner.read_text() + "print(json.dumps({'type': 'turn.completed', 'usage': "
                               "{'input_tokens': 100 if 'core' in wanted else 20, 'output_tokens': 1}}))\n")
        with patch.object(scopes, "MAX_TOKENS", 1):
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(len(sessions), 2)
        runner = json.loads(self.private(job, "attempts/1/runner.json").read_text())
        self.assertEqual(runner["usage"], {"status": "reported", "tokens": 122, "cost": None, "input_tokens": 120,
                                           "output_tokens": 2})


if __name__ == "__main__":
    unittest.main()
