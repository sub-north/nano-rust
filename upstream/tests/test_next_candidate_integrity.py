# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller job observes, seals and delivers is one candidate:
an author that writes outside its drafts, a worktree a killed check left changed, or a stop in the
middle of a restore never turns into evidence of other bytes than deliver ships, nor into a job
that cannot be resumed. Driven tool by tool through job_tools.invoke, as test_next_candidates."""
import unittest
from unittest.mock import patch

import test_next_acceptance as acceptance
import test_next_candidates as candidates
from nanolize import execution
from nanolize.job_tools import ledger
from test_next_candidates import BAD, GOOD

# Runner actions on top of test_next_candidates.RUNNER: write the job's own worktree (root is the
# authoring workspace, beside it), or leave a link among the drafts.
EXTRA = ("\nif 'escape' in actions: (root.parent / 'worktree' / 'core.py').write_text(" + repr(GOOD) + ")"
         "\nif 'link' in actions: (root / 'alias.py').symlink_to('core.py')\n")


class Job(candidates.NextJob):
    journal_op = acceptance.NextJob.journal_op
    remote = acceptance.NextJob.remote
    refs = staticmethod(acceptance.NextJob.refs)

    def start(self, **options):
        super().start(**options)
        self.runner.write_text(self.runner.read_text() + EXTRA)  # read by every author call

    def worktree(self, name="core.py"):
        return (self.job_dir / "worktree" / name).read_text()

    def seal_as_found(self):
        """A frozen checkpoint of whatever the worktree holds now, as run_agent sealed one around
        its author before it compared the worktree with the candidate."""
        sealed = self.sealed()
        execution._checkpoint(self.config, "frozen", sealed["frozen_hashes"], sealed["attempt"],
                              progress=self.progress())


class WorktreeTests(Job, unittest.TestCase):
    def test_an_author_that_writes_the_jobs_worktree_stops_the_job_and_a_resume_returns_its_candidate(self):
        self.start(max_attempts=5)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        sealed = self.sealed()["candidate_tree"]
        # A reviewer that leaves the drafts alone but writes good code into the job's worktree.
        with self.assertRaisesRegex(RuntimeError, "not its sealed candidate"):
            self.call("run_agent", role="reviewer", instructions="escape")
        self.assertEqual(self.worktree(), GOOD)
        checkpoint = self.sealed()  # the call was counted and sealed before the author started
        self.assertEqual((checkpoint["candidate_tree"], checkpoint["progress"]["author_attempts"]), (sealed, 2))
        execution._recover_checkpoint(self.config)  # what a resume does first
        self.assertEqual(self.worktree(), BAD)
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        statuses = [op["result"].get("outcome") for op in self.job_state().history if op["tool"] == "compare_behavior"]
        self.assertEqual(statuses, ["regressed", "regressed"])  # nothing ever passed on the good bytes

    def test_a_changed_worktree_is_never_sealed_or_integrated_by_an_author_call_a_save_or_a_restore(self):
        self.start(max_attempts=5)
        first = self.candidate("bad")
        self.call("run_agent", instructions="good")
        before = self.sealed()
        (self.job_dir / "worktree" / "core.py").write_text(GOOD)  # as a check killed mid-write leaves it
        for name, params in (("run_agent", {}), ("save_candidate", {"reason": "Good code"}),
                             ("restore_candidate", {"candidate_id": first, "reason": "Back"}),
                             ("merge_candidate_parts", {"parts": [{"candidate_id": first, "paths": ["core.py"]}],
                                                        "reason": "Mix"})):
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, "not its sealed candidate"):
                self.call(name, **params)
        self.assertEqual(self.sealed(), before)  # nothing spent, sealed or saved
        self.assertEqual(ledger.candidate(self.job_state()), first)
        self.assertEqual([item["id"] for item in ledger.candidates(self.job_state())], [first])
        execution._recover_checkpoint(self.config)
        self.assertEqual(self.call("save_candidate", reason="Good code")["outcome"], "done")
        self.assertEqual(self.worktree(), GOOD)

    def test_evidence_and_delivery_refuse_a_sealed_tree_that_is_not_the_candidates_commit(self):
        self.start(max_attempts=5)
        first = self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        passed = ledger.latest(self.job_state(), "verification")[1]
        self.call("select_candidate", candidate_id=first, reason="The only one")
        (self.job_dir / "worktree" / "core.py").write_text(BAD)
        self.seal_as_found()  # a sealed worktree that differs from the commit deliver would ship
        with self.assertRaisesRegex(execution.CheckpointInvalid, "sealed worktree differs from its commit"):
            self.call("compare_behavior")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "sealed worktree differs from its commit"):
            self.call("run_checks", check_names=["check-1"])  # by name: without, it runs only delivery checks (S7)
        # Even a passing comparison on record for that sealed tree delivers nothing.
        self.journal_op(self.config, "compare_behavior", "verification", passed)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "not the commit of " + first):
            self.call("deliver", reason="Ship it")
        self.assertFalse((self.job_dir / "export.json").exists())
        self.assertFalse(ledger.head(self.progress())["delivered"])

    def test_delivery_refuses_a_sealed_tree_with_a_file_its_commit_lacks(self):
        self.start(max_attempts=5)
        first = self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        passed = ledger.latest(self.job_state(), "verification")[1]
        self.call("select_candidate", candidate_id=first, reason="The only one")
        (self.job_dir / "worktree" / "notes.txt").write_text("observed, never shipped\n")  # untracked
        self.seal_as_found()
        self.journal_op(self.config, "compare_behavior", "verification", passed)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "not the commit of " + first):
            self.call("deliver", reason="Ship it")
        self.assertFalse((self.job_dir / "export.json").exists())

    def test_deliver_validates_the_checkpoint_and_ships_nothing_from_a_worktree_changed_after_its_evidence(self):
        remote = self.remote()
        self.start(max_attempts=5, publish_remote="nanolize")
        first = self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.call("run_checks")
        self.call("select_candidate", candidate_id=first, reason="Observed passing")
        (self.job_dir / "worktree" / "core.py").write_text(BAD)  # after the evidence, before the delivery
        with self.assertRaisesRegex(execution.CheckpointInvalid, "resource bytes changed"):
            self.call("deliver", reason="Ship it")
        self.assertEqual(self.refs(remote), [])
        self.assertFalse((self.job_dir / "export.json").exists())


class StoppedRestoreTests(Job, unittest.TestCase):
    """A restore, merge or select replaces the drafts and then saves them; a stop in that save
    (cancellation, deadline, kill) leaves the job resumable at the candidate it held."""

    def stopped_while_saving(self, tool, params):
        self.start(max_attempts=5)
        first = self.candidate("good")
        second = self.candidate("bad util")
        sealed, head = self.sealed(), self.head()
        with patch.object(execution, "_commit", side_effect=execution.JobCancelled("Owner requested cancellation")), \
                self.assertRaises(execution.JobCancelled):
            self.call(tool, **params(first))
        execution._recover_checkpoint(self.config)  # what a resume does first
        self.assertEqual((self.progress(), self.head(), ledger.candidate(self.job_state())),
                         (sealed["progress"], head, second))
        self.assertEqual(self.worktree(), BAD)
        again = self.call(tool, **params(first))
        self.assertEqual((again["outcome"], again["candidate_id"]), ("done", "candidate-3"))
        self.assertEqual(self.worktree(), GOOD)

    def test_a_stopped_restore_is_resumable(self):
        self.stopped_while_saving("restore_candidate", lambda first: {"candidate_id": first, "reason": "Back"})

    def test_a_stopped_merge_is_resumable(self):
        self.stopped_while_saving("merge_candidate_parts", lambda first: {
            "parts": [{"candidate_id": first, "paths": ["core.py"]}], "reason": "Good core, kept helper"})

    def test_a_stopped_selection_of_another_candidate_is_resumable(self):
        self.stopped_while_saving("select_candidate", lambda first: {"candidate_id": first, "reason": "Back"})


class ReviewerTests(Job, unittest.TestCase):
    def test_a_reviewer_that_writes_beside_a_link_in_the_drafts_is_rejected_and_its_writes_discarded(self):
        self.start(max_attempts=5)
        self.assertEqual(self.call("run_agent", instructions="good link")["outcome"], "completed")
        reviewed = self.call("run_agent", role="reviewer", instructions="bad util")
        self.assertEqual((reviewed["outcome"], reviewed["reason"]), ("rejected", "reviewer_changed_files"))
        authoring = self.job_dir / "authoring"
        self.assertEqual(((authoring / "core.py").read_text(), (authoring / "util.py").exists()), (GOOD, False))
        kept = self.job_dir / "attempts" / str(reviewed["attempt"]) / "rejected-output"
        self.assertEqual(((kept / "core.py").read_text(), (kept / "alias.py").is_symlink()), (BAD, True))


if __name__ == "__main__":
    unittest.main()
