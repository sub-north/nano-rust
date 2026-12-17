# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A controller job's public events say how a save, a comparison and an installation check ended.

The events said that each of them began ("Comparing this candidate with the original frozen
checks and source budget") and never what came of it. In one job (tqdm, 2026-11-17) the first
save was refused for repeating the original and the first candidate failed one check: the event
after each was "Controller round N: choosing the next tool calls", and the refusal and the
failed check were in the job's journal and status alone. Whoever followed the events (the run
page's log, the host's watch) missed both.
"""
import unittest
import unittest.mock

import test_next_candidates as candidates
from nanolize import execution, job_tools
from nanolize.job_tools import outcome_event


class OutcomeSentenceTests(unittest.TestCase):
    """outcome_event: the sentence and the codes, from a tool's result alone."""

    def test_a_refused_save_says_why_and_how_far_the_drafts_repeat_the_original(self):
        overlap = {"compared_lines": 1767, "percent": 58, "limit_percent": 40, "functions": 30, "function_limit_percent": 60,
                   "listed_functions": [{"function": "tqdm.update", "path": "tqdm/std.py", "percent": 95}]}
        said, codes = outcome_event("save_candidate", {"outcome": "rejected", "attempt": 1, "reason": "reproduces_original",
                                                       "codes": ["reproduces_original"], "original_overlap": overlap})
        self.assertEqual(said, "The save of the drafts was refused (reproduces_original): 58% of 1767 compared lines repeat "
                               "the original, where the owner allows 40%, and 30 functions are over the limit of 60% for one "
                               "function. No candidate was made.")
        self.assertEqual(codes, ["save_refused", "reproduces_original"])
        self.assertNotIn("tqdm", said)  # no function and no path of the drafts
        # Any other refusal says its codes; text that is no code (a path, a sentence) is left out.
        said, codes = outcome_event("save_candidate", {"outcome": "rejected", "reason": "protected_files_changed",
                                                       "codes": ["protected_files_changed", "tests/secret path.py"]})
        self.assertEqual((said, codes), ("The save of the drafts was refused (protected_files_changed). No candidate was made.",
                                         ["save_refused", "protected_files_changed"]))

    def test_a_save_names_its_candidate(self):
        self.assertEqual(outcome_event("save_candidate", {"outcome": "done", "candidate_id": "candidate-2", "attempt": 2}),
                         ("The drafts are saved as candidate-2.", ["candidate_saved"]))
        self.assertIn("those of an earlier candidate", outcome_event(
            "save_candidate", {"outcome": "done", "candidate_id": "candidate-3", "unchanged": True})[0])
        self.assertIsNone(outcome_event("save_candidate", {"outcome": "blocked", "reason": "No drafts"}))

    def test_a_comparison_says_its_scope_what_failed_and_what_was_not_run(self):
        result = {"outcome": "regressed", "scope": "full", "failures": 1, "failed_checks_total": 1, "failed_checks": ["check-7"],
                  "failed_capabilities": ["cli"], "unverified_checks": 0, "unsafe": False}
        self.assertEqual(outcome_event("compare_behavior", result, "candidate-2"),
                         ("The full comparison of candidate-2 found 1 failed check, in cli (regressed).", ["comparison_regressed"]))
        self.assertEqual(outcome_event("compare_behavior", {"outcome": "checks_passed", "scope": "full", "failures": 0,
                                                            "failed_capabilities": [], "unverified_checks": 0}, "candidate-3"),
                         ("The full comparison of candidate-3 found no failed check (checks_passed).", ["comparison_checks_passed"]))
        self.assertEqual(outcome_event("compare_behavior", {"outcome": "unverified", "scope": "targeted", "failures": 0,
                                                            "unverified_checks": 53}, "candidate-3")[0],
                         "The targeted comparison of candidate-3 found no failed check; 53 checks were not run (unverified).")
        many = {"outcome": "regressed", "scope": "full", "failed_checks_total": 9,
                "failed_capabilities": ["a", "b", "c", "d", "e", "f", "not an id!"]}
        self.assertEqual(outcome_event("compare_behavior", many)[0],
                         "The full comparison found 9 failed checks, in a, b, c, d, e and others (regressed).")
        self.assertIn("saw frozen inputs change and is no evidence", outcome_event(
            "compare_behavior", {"outcome": "failed", "scope": "full", "unsafe": True, "failures": 2}, "candidate-1")[0])
        self.assertIsNone(outcome_event("compare_behavior", {"outcome": "blocked", "reason": "No candidate"}))

    def test_an_installation_check_and_a_performance_comparison_say_their_counts(self):
        self.assertEqual(outcome_event("check_installation", {"outcome": "passed", "status": "passed", "checks_passed": 3,
                                                              "checks_total": 3}, "candidate-2"),
                         ("The installation check of candidate-2 ended passed: 3 of 3 steps passed.", ["installation_passed"]))
        # A job without installation checks runs none: nothing is said of nothing.
        self.assertIsNone(outcome_event("check_installation", {"outcome": "not_run", "reason": "not_configured"}))
        self.assertEqual(outcome_event("compare_performance", {"outcome": "failed", "criteria": 171, "slower": 1,
                                                               "failed_total": 2}, "candidate-3"),
                         ("The performance comparison of candidate-3 ended failed: 2 of 171 criteria failed, 1 of them slower "
                          "than the owner allows.", ["performance_failed"]))
        self.assertEqual(outcome_event("compare_performance", {"outcome": "not_evaluated", "reason": "no_contract"}, "candidate-1"),
                         ("The performance of candidate-1 was not compared with the original (no_contract).",
                          ["performance_not_evaluated"]))

    def test_no_other_tool_and_no_malformed_result_says_anything(self):
        for name, result in (("run_agent", {"outcome": "completed"}), ("deliver", {"outcome": "completed_with_gaps"}),
                             ("compare_behavior", None), ("compare_behavior", {"outcome": "Not A Code"}),
                             ("compare_performance", {"outcome": "passed"})):
            self.assertIsNone(outcome_event(name, result), name)


class JobEventTests(candidates.NextJob, unittest.TestCase):
    """A real controller job, its tools called in this process."""

    def events(self):
        return [(event["phase"], event["message"], event.get("codes"))
                for event in candidates.read(self.job_dir / "public.json")["events"]]

    def test_the_events_say_how_each_save_and_comparison_of_the_job_ended(self):
        self.start(max_attempts=9)
        before = len(self.events())
        first = self.candidate()
        self.assertEqual(self.events()[-1], ("refactoring", "The drafts are saved as " + first + ".", ["candidate_saved"]))
        compared = self.call("compare_behavior")
        self.assertEqual(self.events()[-1], (
            "verifying", "The full comparison of " + first + " found no failed check (" + compared["outcome"] + ").",
            ["comparison_" + compared["outcome"]]))
        # A candidate that loses a behavior: the event counts the failed checks and names their capability.
        second = self.candidate("bad", reason="A regression")
        regressed = self.call("compare_behavior")
        self.assertGreater(regressed["failed_checks_total"], 0)
        phase, said, codes = self.events()[-1]
        self.assertEqual((phase, codes), ("verifying", ["comparison_" + regressed["outcome"]]))
        self.assertTrue(said.startswith("The full comparison of " + second + " found "
                                        + str(regressed["failed_checks_total"]) + " failed check"), said)
        for capability in regressed["failed_capabilities"]:
            self.assertIn(capability, said)
        # A refused save: before, the last event was the author's ("The configured agent is ...").
        self.call("run_agent", instructions="tests")
        refused = self.call("save_candidate", reason="With a test of my own")
        self.assertEqual(refused["outcome"], "rejected")
        phase, said, codes = self.events()[-1]
        self.assertEqual((phase, codes[0]), ("refactoring", "save_refused"))
        self.assertTrue(said.startswith("The save of the drafts was refused (" + refused["reason"]), said)
        self.assertTrue(said.endswith("No candidate was made."), said)
        self.assertGreaterEqual(len(self.events()) - before, 5)

    def test_a_fixed_job_says_what_it_always_said(self):
        # Its events are plugin's, sentence by sentence (tests/fixed_parity_golden.json): the tools add none.
        said = []
        with unittest.mock.patch.object(execution, "_event", side_effect=lambda *args, **fields: said.append(args)):
            for name, result in (("save_candidate", {"outcome": "done", "candidate_id": "candidate-1"}),
                                 ("compare_behavior", {"outcome": "checks_passed", "scope": "full", "failures": 0})):
                job_tools._announce({"job_dir": "/nowhere", "strategy": {"name": "fixed"}}, name, result, "candidate-1")
                self.assertEqual(said, [])
                job_tools._announce({"job_dir": "/nowhere", "strategy": {"name": "controller"}}, name, result, "candidate-1")
                self.assertEqual(len(said), 1)
                said.clear()


if __name__ == "__main__":
    unittest.main()
