# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A candidate's time limit follows what the check took on the original, not only what it declares."""
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import prompts, verification
from nanolize.repair_policy import classify_verification_failures


class CandidateTimeoutTests(unittest.TestCase):
    def test_a_check_may_declare_an_hour(self):
        # Before: 300 seconds at most, so a long test file could not be declared as one check.
        check = {"name": "long", "argv": [sys.executable, "-c", "pass"], "timeout": 3600}
        self.assertEqual(verification._checks([check])[0]["timeout"], 3600)
        with self.assertRaisesRegex(ValueError, "at most 3600 seconds"):
            verification._checks([{**check, "timeout": 3601}])

    def test_the_candidate_limit_is_three_times_the_originals_run_plus_ten_seconds(self):
        checks = [{"name": name, "timeout": 30} for name in ("quick", "slow", "huge", "unmeasured", "odd")]
        baseline = [{"name": "quick", "duration_seconds": 5.0},       # 25 s: the declared 30 s already allow more
                    {"name": "slow", "duration_seconds": 100.2},
                    {"name": "huge", "duration_seconds": 10 ** 6},
                    {"name": "unmeasured"}, {"name": "odd", "duration_seconds": "12"}, "not a result"]
        self.assertEqual(verification.candidate_timeouts(checks, baseline),
                         {"slow": 311, "huge": verification.MAX_CANDIDATE_TIMEOUT})

    def test_a_run_given_more_time_passes_and_says_which_limit_it_had(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            check = verification._checks([{"name": "sleeper", "argv": [sys.executable, "-c", "import time; time.sleep(1.5)"],
                                           "timeout": 0.5}])[0]
            declared = verification._run_checks(root, [check], {})[0]
            self.assertEqual(declared["status"], "timed_out")
            self.assertNotIn("timeout_seconds", declared)
            given = verification._run_checks(root, [check], {}, timeouts={"sleeper": 20})[0]
            self.assertEqual((given["status"], given["timeout_seconds"]), ("passed", 20))
            # A run that stayed within its declared timeout says nothing of the other limit. Before: every
            # result carried it, and it follows the original's measured run time, so the same job's records
            # differed from run to run.
            quick = verification._checks([{"name": "quick", "argv": [sys.executable, "-c", "pass"], "timeout": 30}])[0]
            for limit in (31, 40):
                within = verification._run_checks(root, [quick], {}, timeouts={"quick": limit})[0]
                self.assertEqual((within["status"], "timeout_seconds" in within), ("passed", False))

    def test_running_out_of_the_given_limit_is_a_failure_to_repair(self):
        plan = {"selection": {"kept": ["core"]},
                "manifest": {"checks": [{"name": "c", "capabilities": ["core"], "compare": "exit", "timeout": 300}]}}
        passed = {"status": "passed", "exit_code": 0, "duration_seconds": 200.0}

        def classified(current):
            report = {"status": "unverified", "checks": [
                {"name": "c", "scope": "retained", "status": "unverified", "baseline": passed, "current": current}]}
            return classify_verification_failures(plan, report)

        # The original took 200 of its declared 300 seconds: a run stopped at 300 s proves nothing (it was this before).
        declared = classified({"status": "timed_out", "exit_code": None})
        self.assertEqual((declared["failed_checks"], [item["reason"] for item in declared["unverified_checks"]]),
                         ([], ["verification_timed_out"]))
        # Given 610 s (three times its own run plus ten), running out is the candidate's regression.
        given = classified({"status": "timed_out", "exit_code": None, "timeout_seconds": 610})
        self.assertEqual([(item["failure_kind"], item["timeout_seconds"]) for item in given["failed_checks"]],
                         [("timed_out_beyond_baseline", 610)])

    def test_the_guide_calls_that_timeout_a_failure_and_only_a_check_that_was_not_run_a_gap(self):
        # Before: "A check that was not run or timed out is a gap, not proof of a candidate bug". A candidate's
        # timeout is compared as regressed and listed with the failed checks (the test above).
        guide = prompts.text("controller.guide")
        self.assertNotIn("not run or timed out", guide)
        self.assertIn("A check that was not run is a gap, not proof of a candidate bug", guide)
        self.assertIn("A retained check that ran out of its time limit on the candidate is a failed check to repair, "
                      "not a gap", guide)
        self.assertIn("failure_kind timed_out_beyond_baseline", guide)
        self.assertEqual(verification.compare_result(
            {"name": "c", "compare": "exit"}, {"status": "passed", "exit_code": 0},
            {"status": "timed_out", "exit_code": None}), ("regressed", None))
        # What that ground is the ground of stands with it: the same code compared again, or an unknown recorded
        # for it, was what the old sentence ("a gap, not proof of a candidate bug") invited.
        self.assertIn("so the run was slower by more than noise: comparing the same code again does not close it, it is no "
                      "unknown to record", guide)
        # A timeout is that failure where the original met the limit in half of it or less, and with a time on
        # record it always did: a check declares at most MAX_CHECK_TIMEOUT seconds, so three times its run plus ten
        # stays under the most a candidate may be given. Only a check without a time on record is named under
        # unverified, and the guide says only that.
        self.assertIn("(only where the original's time is not on record is the check named under unverified instead, as "
                      "verification_timed_out", guide)
        longest = verification.MAX_CHECK_TIMEOUT
        limit = verification.candidate_timeouts([{"name": "c", "timeout": longest}],
                                                [{"name": "c", "duration_seconds": float(longest)}])["c"]
        self.assertEqual((limit, limit <= verification.MAX_CANDIDATE_TIMEOUT, longest <= limit / 2),
                         (3 * longest + 10, True, True))
        # So it is in a screen: before, a full comparison was said to "also run after a screen that a timeout left
        # unverified", an outcome no timeout gives.
        self.assertNotIn("a timeout left unverified", guide)
        # Nor does a screen "that finds no failure" always end unverified: one whose check could not start ends
        # regressed (the test below), and the sentence on conditions says what every screen ends with.
        self.assertNotIn("that finds no failure ends unverified", guide)
        # The whole of it, since a condition reads the outcome word alone: what a screen never ends with, what one
        # ends with whose checks all passed, and that a screen with a check that did not pass ends regressed unless
        # the comparison is left unverified by something else it found (its status is decided by such an issue
        # before any check is looked at), in which case the conditional call runs.
        self.assertIn('compare_behavior checks_passed for a full comparison that passed, while a comparison of some checks '
                      '(a screen) never ends so: one whose checks all passed ends unverified, and a full comparison that '
                      'is to follow it takes {"call": N, "outcome": ["unverified"]} (after a screen that ends regressed '
                      'the call is not_triggered: a screen ends so where one of its checks failed, ran out of its time '
                      'limit or could not start, unless something else the comparison found, such as a candidate defect '
                      'or changed evidence, leaves it unverified, and then the call runs too).', guide)
        from nanolize import job_tools
        self.assertNotIn("its outcome is unverified all the same", job_tools.lookup("compare_behavior").summary)
        # An owner delivery check has no run on the original to be held to: one that ran out of its time gave no
        # verdict, the job counts it as not passed all the same, and the guide says to run it again before a repair.
        self.assertIn("An owner delivery check that ran out of its time limit or could not start (run_checks: under "
                      "not_passed with status timed_out or execution_failed, and the outcome inconclusive when no check "
                      "failed) gave no verdict, and the job counts it as failed all the same: the acceptance lists it under "
                      "failed_checks of owner_delivery_checks_not_passed with failed true, and where the comparison leaves "
                      "nothing to repair and the owner set an attempt limit (job.max_attempts a number) the advice names a "
                      "delivery_repair. It opens no issue", guide)
        # What the job makes of such a row: it is observed as unverified, and only a failed row opens an issue;
        # its verdict is "not passed", which the acceptance lists with the failed checks.
        from nanolize import controller_memory
        from nanolize.job_tools import acceptance
        job = {"selection": {"kept": ["core"]}, "manifest": {"checks": []}}
        config = {"candidate_checks": [{"name": "owner", "argv": [sys.executable, "-c", "pass"]}]}
        for status, code, observed in (("timed_out", None, "unverified"), ("execution_failed", None, "unverified"),
                                       ("failed", 1, "failed")):
            record = {"results": [{"name": "owner", "status": status, "exit_code": code}]}
            self.assertEqual([seen for _, seen, _ in controller_memory._observations(job, config, "checks", record)],
                             [observed])
            self.assertEqual(acceptance._verdicts(job, config, "checks", record), {"candidate-check-1": False})
        # Every one of them: what a run that leaves one out is, the paragraph says once, above.
        self.assertIn("run the owner's delivery checks again (run_checks without check_names) before you ask for a "
                      "repair", guide)
        self.assertEqual(guide.count("leaves an owner delivery check out is partial"), 1)
        # The author of a repair that was called for nothing but such a check is told what that state is.
        told = prompts.text("author.prompt.controller_job")
        # A call without any instructions is named too: one of eight sessions on the sentence without "or there are
        # none" took "the Controller gave no instructions" for a case the sentence did not cover, and changed code.
        self.assertIn("do what the Controller's instructions ask you to change, and where they ask for no change, or there "
                      "are none, leave your implementation as it is", told)
        # The sentence is for a repair call (an optimize or an implement call reads the paragraph too, and has its
        # own work), it does not call the state certain (a check also cannot start where the candidate is to provide
        # its program), and it points at the list that holds a failed owner check: before, "the feedback's issues",
        # which is the list of the comparison's codes.
        self.assertIn("In a call with the role repair, where it is false and the feedback names nothing to repair or to "
                      "provide", told)
        self.assertIn("one of those checks usually gave no verdict", told)
        # One thing is no guess: a behavior of the selected capabilities that the records or the lent original
        # state and the code lacks. The prompt's standing rule is never to drop one, and nothing an author says
        # reaches the controller, so leaving it would deliver the edition without it. Real sessions: without
        # the sentence seven of eight left such a behavior out, with it sixteen of sixteen provided it and
        # touched nothing else, and where nothing was missing none of sixteen changed anything.
        # It is said of that repair call and of the capabilities the call is for: every call of a controller job
        # reads the paragraph, a reviewer's among them, which writes no code, and a call for a scope leaves
        # the files of other capabilities as they are. For a while it read "a behavior of the selected
        # capabilities ...: provide it, as in every call".
        self.assertIn("can break what passed. In such a call, only a behavior of the capabilities it is for that the "
                      "records or the original files you are lent state and your code lacks is no guess: provide it, "
                      "without taking it for a repair of that check, which gave no verdict either way.", told)
        self.assertIn("a reviewer's changes are discarded and its call is rejected", told)
        self.assertIn("Leave the files of other capabilities as they are", prompts.text("author.scope.rule"))
        self.assertIn("read it in the original files you are lent; never guess it and never drop it",
                      prompts.text("author.prompt"))
        self.assertIn("one of them that failed is an issue with kind checks in feedback.handoff.issues, with the status "
                      "unresolved (awaiting_retest in a workspace started from another saved candidate)", told)
        # The status decides: an issue of an owner check that failed on an earlier candidate stays in the handoff
        # once it is resolved, and without the status the sentence stopped applying from then on.
        self.assertIn("or such an issue of the handoff with that status)", told)
        self.assertNotIn("among the feedback's issues", told)
        # The two ends of that call name each other: the controller asks for a change in its instructions.
        self.assertIn("says in its instructions which check it is, what it did and what the author is to change for it, "
                      "because an author whose feedback names nothing else is told to leave its files as they are where "
                      "the instructions ask for no change, but for a behavior of the call's capabilities that its code "
                      "lacks, a change that is no repair of the check.", guide)
        # That exception is the author's own sentence: a behavior that the records or the lent original state and
        # its code lacks is provided in such a call too, and is not taken for a repair of the check.
        self.assertIn("your code lacks is no guess: provide it", told)

    def test_a_screen_whose_check_gave_no_verdict_is_clear_and_ends_regressed_and_the_guide_says_so(self):
        # Before: the guide knew a clear screen only as "unverified with cleared true". One whose named check could
        # not start on the candidate, while none failed, is compared as regressed: nothing to repair (cleared), no
        # failed check, and neither a condition on unverified nor a delegation goes on from it.
        from nanolize.job_tools import verify
        from nanolize.strategies import advice
        plan = {"selection": {"kept": ["core"]},
                "manifest": {"checks": [{"name": "c", "capabilities": ["core"], "compare": "exit", "timeout": 300}]}}
        passed = {"status": "passed", "exit_code": 0, "duration_seconds": 2.0}
        current = {"status": "execution_failed", "exit_code": None}
        status = verification.compare_result({"name": "c", "compare": "exit"}, passed, current)[0]
        report = {"status": status, "verification_scope": "targeted", "checks": [
            {"name": "c", "scope": "retained", "status": status, "baseline": passed, "current": current}]}
        found = classify_verification_failures(plan, report)
        self.assertEqual((status, found["failed_checks"], verify.unverified(found), verify._cleared(plan, report)),
                         ("regressed", [], {"execution_unavailable": ["check-1"]}, True))
        self.assertFalse(advice.normal(None, {"tool": "compare_behavior", "outcome": status, "result": {"cleared": True}}))
        self.assertIn("Its outcome is unverified, or regressed where one of its checks gave no verdict on the candidate "
                      "while none failed (it could not start, say): failed_checks is then empty and unverified names "
                      "that check with why, and a delegation stops there, so call the full comparison yourself.",
                      prompts.text("controller.guide"))


if __name__ == "__main__":
    unittest.main()
