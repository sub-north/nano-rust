# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The options of the controller's final tools that the fixed pipeline needs (plan.md 4.13), so that
it can run on the same tools in phase 5: save_candidate puts the drafts from before the author call
back when integration refuses them (restore_drafts), and run_checks stops at the first owner
delivery check that does not pass (stop_at_first_failure). Without them the tools behave as the
controller's tests expect (test_next_candidates, test_next_evidence). Each test drives a frozen
controller job tool by tool, as job-call does."""
import sys
import unittest

import test_next_candidates as candidates
from nanolize import records
from nanolize import rewrite_stages as stages
from nanolize.job_tools import ledger, read_journal
from check_scenes import beside_the_tree

BAD, GOOD, NextJob, read = candidates.BAD, candidates.GOOD, candidates.NextJob, candidates.read


class SaveOptionTests(NextJob, unittest.TestCase):
    def test_a_refused_save_can_put_back_the_drafts_from_before_the_author_call(self):
        self.start(max_attempts=4)
        first = self.candidate()
        head, before = self.head(), self.drafts()
        self.call("run_agent", instructions="bad tests")  # a test file of its own: integration refuses it
        refused = self.call("save_candidate", reason="With a test of my own", restore_drafts=True)
        self.assertEqual((refused["outcome"], refused["reason"]), ("rejected", "integration_rejected"), refused)
        # The drafts are the first candidate's again; the refused ones are kept as the attempt's evidence.
        self.assertEqual(self.drafts(), before)
        kept = self.job_dir / "attempts" / str(refused["attempt"]) / "rejected-output"
        self.assertEqual(((kept / "core.py").read_text(), (kept / "tests" / "test_mine.py").is_file()), (BAD, True))
        self.assertEqual((self.head(), ledger.candidate(self.job_state())), (head, first))
        sealed = self.sealed()
        self.assertEqual((sealed["phase"], sealed["attempt"], sealed["progress"]["rejected_attempts"]),
                         ("frozen", refused["attempt"], 1))
        # The drafts that came back are no author call's to save again: the next save needs a new call.
        self.assertNotIn("author_call", sealed["progress"])
        self.assertEqual(self.progress(), sealed["progress"])
        # The call's receipt describes the refused drafts, not the ones that came back.
        line = [entry for entry in read_journal(self.job_dir) if entry.get("tool") == "save_candidate"][-1]
        receipt = ledger.get(self.job_dir, self.job_state().history, line["artifacts"][0]["id"])
        self.assertEqual((receipt["status"], receipt["generated_sha256"]),
                         ("rejected", records.digest(stages.generated_files(kept))))

    def test_drafts_can_be_put_back_only_once_an_author_call_saved_them(self):
        self.start()
        before = (self.sealed(), self.drafts(), sorted(path.name for path in self.job_dir.iterdir()))
        result = self.call("save_candidate", reason="Nothing to put back", restore_drafts=True)
        self.assertEqual(result["outcome"], "blocked")
        self.assertIn("restore_drafts follows run_agent", result["reason"])
        self.assertEqual((self.sealed(), self.drafts(), sorted(path.name for path in self.job_dir.iterdir())), before)


class RunChecksOptionTests(NextJob, unittest.TestCase):
    def gates(self, *codes):
        """Owner delivery checks named gate-N that note each run in a file and exit with their code."""
        self.ran = self.base / "gates-ran"
        note = "import sys; open(sys.argv[1], 'a').write(sys.argv[2] + '\\n'); sys.exit(int(sys.argv[3]))"
        return [{"name": "gate-" + str(number), "argv": [sys.executable, "-c", note, str(self.ran), str(number), str(code)]}
                for number, code in enumerate(codes, 1)]

    def runs(self):
        runs = self.ran.read_text().split() if self.ran.is_file() else []
        self.ran.unlink(missing_ok=True)
        return runs

    def test_run_checks_can_stop_at_the_first_delivery_check_that_does_not_pass(self):
        beside_the_tree(self)
        self.start(candidate_checks=self.gates(0, 3, 0))
        self.candidate()
        self.runs()
        # Since S7 a controller job's run_checks without check_names runs the owner's delivery checks alone.
        whole = self.call("run_checks")
        self.assertEqual((whole["outcome"], whole["checks"], "stopped_at" in whole, self.runs()),
                         ("failed", 3, False, ["1", "2", "3"]))
        stopped = self.call("run_checks", stop_at_first_failure=True)
        self.assertEqual((stopped["outcome"], stopped["checks"], stopped["stopped_at"], self.runs()),
                         ("failed", 2, "candidate-check-2", ["1", "2"]))
        record = ledger.get(self.job_dir, self.job_state().history, stopped["artifact"])
        self.assertEqual(([row["name"] for row in record["results"]], record["all_passed"], record["stopped_at"]),
                         (["gate-1", "gate-2"], False, "candidate-check-2"))
        number = ledger.candidate(self.job_state()).rsplit("-", 1)[1]
        self.assertEqual(read(self.job_dir / "attempts" / number / "candidate-checks.json"), record)  # the run page's

    def test_a_failing_behavior_check_does_not_stop_the_run(self):
        beside_the_tree(self)
        self.start(candidate_checks=self.gates(0, 0))
        self.candidate("bad")  # the contract's own check fails on this code
        self.runs()
        every = ["check-1", "candidate-check-1", "candidate-check-2"]  # the behavior check by name (S7)
        result = self.call("run_checks", check_names=every, stop_at_first_failure=True)
        self.assertEqual((result["checks"], "stopped_at" in result, [row["id"] for row in result["not_passed"]],
                          self.runs()), (3, False, ["check-1"], ["1", "2"]))
        self.assertIs(ledger.get(self.job_dir, self.job_state().history, result["artifact"])["all_passed"], True)


if __name__ == "__main__":
    unittest.main()
