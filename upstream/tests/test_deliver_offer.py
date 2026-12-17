# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a job has verified a candidate is the job's own answer, whoever asks.

A job that ran out of its owner's tokens or time is paused, and where it holds a verified candidate
its pause offers a resume that delivers the best there is. The worker makes that offer; the owner's
resume, in another process, checks it again before it starts anything."""
import os
import sys
import unittest
from unittest.mock import patch

from test_next_candidates import NextJob
from nanolize import execution, runtime_guard
from nanolize.job_tools import ledger


class DeliverOfferTests(NextJob, unittest.TestCase):
    def elsewhere(self):
        """The environment of another process of the account: another shell's PATH."""
        return runtime_guard.inheriting_environment({**os.environ, "PATH": "/another/shell/bin" + os.pathsep
                                                     + os.environ.get("PATH", "")})

    def test_the_offer_of_a_delivery_and_the_resume_that_takes_it_agree_whatever_process_asks(self):
        self.start(max_attempts=3)
        self.candidate()
        # A candidate nothing was observed on is no verified one, here or anywhere.
        self.assertFalse(execution._verified_candidate(self.config))
        with self.elsewhere():
            self.assertFalse(execution._verified_candidate(self.config))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        observed = ledger.environment(self.job_state())
        self.assertTrue(execution._verified_candidate(self.config))  # the worker's own answer
        offer = execution._budget_pause("token_budget_exhausted", self.config, self.job_dir)
        self.assertIn("or resume with --deliver (or deliver) for the best candidate there is", offer)
        for label, other in (("another shell", self.elsewhere()),
                             ("another interpreter", patch.object(sys, "executable", "/another/python"))):
            with self.subTest(process=label), other:
                # This process's check environment is not the one the comparison was made in ...
                self.assertNotEqual(ledger.environment(self.job_state()), observed)
                self.assertEqual(ledger.current(self.job_state(), "verification"), (None, None))
                # ... and the job has verified a candidate all the same. Before: False here, so the owner's
                # resume answered "No candidate of this job was verified yet" to the pause's own offer.
                self.assertTrue(execution._verified_candidate(self.config))
                self.assertEqual(execution._budget_pause("token_budget_exhausted", self.config, self.job_dir), offer)
                # Nothing else is read as the worker saw it: an observation made here is bound to this place.
                self.assertNotEqual(ledger.binding(self.job_state())["environment"], observed)

    def test_inside_the_context_the_job_is_read_as_its_newest_observation_saw_it_and_only_there(self):
        self.start(max_attempts=3)
        state = self.job_state()
        with ledger.as_last_observed(state):  # a job that observed nothing: this process's environment, as before
            self.assertEqual(ledger.environment(state), ledger.environment(state))
        self.candidate()
        self.call("compare_behavior")
        state, observed = self.job_state(), ledger.environment(self.job_state())
        with self.elsewhere():
            with ledger.as_last_observed(state):
                self.assertEqual(ledger.environment(state), observed)
                self.assertIsNotNone(ledger.current(state, "verification")[1])
            self.assertNotEqual(ledger.environment(state), observed)  # gone with the context


if __name__ == "__main__":
    unittest.main()
