# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job says of a claim before it is submitted is what the job holds the claim to afterwards.

A claim's way (a designed benchmark, a command, or none with a reason that excuses it) is said for the
selection that is submitted and kept with the job. Whatever the job itself does to the claim's capability
after that (it leaves the capability out because nothing can verify it here, it keeps it as the original's)
is no answer of the plan before the Submit: the claim stays owed. The job's own freeze step runs here with
stand-in designers (the harness of test_design_calls_performance): what is under test is the contract it
writes when a design is asked twice and the plan changed in between.
"""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import test_design_calls_performance as harness
from test_performance_declared import CHECK, case, claim, settings
from nanolize import execution, performance, performance_claims, performance_evidence

FILE = {"path": "bench_extra.py", "kind": "time", "capability": "extra", "check": dict(CHECK), "device": "cpu",
        "run_seconds": 2.0, "cases": [case("bench_extra", "claim-1")]}


class TwoDesignCallsTests(unittest.TestCase):
    contract = harness.DesignCallsWithPerformanceTests.contract

    def setUp(self):
        harness.DesignCallsWithPerformanceTests.setUp(self)  # the harness's job: its plan, its policy, its baseline
        for name in ("core.py", "extra.py", "bench_extra.py"):
            (self.base / name).write_text("def run(value):\n    return value * 2\n")
        self.config["performance"] = settings(claim(1, "extra"), scope="declared")
        self.config["job_dir"] = str(self.base)

    def call(self, plan, files=(), stop=False):
        """One design call of the job on ``plan``; ``stop``: its designers break, as a session that dies does."""
        def designers(tree, base, plan, targets, policy, template, directory, identity, designer, reviewer=None, **asked):
            if stop:
                raise RuntimeError("the design was stopped")
            if asked.get("measured") is not None:
                asked["measured"].update(files=list(files), declined={}, seconds=1.0, place="local", claims={},
                                         leaves={leaf: "no_accepted_file" for leaf in asked["measure"]
                                                 if leaf not in {item["capability"] for item in files}})
            return [], [], [], None
        with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_validity._lend_built"), \
                patch("nanolize.leaf_test_design.design_tests", side_effect=designers), \
                patch("nanolize.leaf_test_design.commit_tests"), \
                patch("nanolize.leaf_test_design._with_tests", side_effect=lambda manifest, tests, tree: manifest), \
                patch.object(execution, "_replan", side_effect=lambda config, tree, manifest, like=None: plan):
            try:
                execution._freeze_designed_tests(self.config, plan, self.baseline, self.base, self.base, call={})
            except RuntimeError:
                self.assertTrue(stop)

    def rows(self):
        return [(row["id"], row["status"], row["way"], row.get("reason")) for row in self.contract()["claims"]]

    def gaps(self):
        return [performance_evidence.gap(self.config, record) for record in (None, {"status": "no_criteria"})]

    def without_extra(self):
        """The plan after the job left ``extra`` out of the edition (it had no valid test on this machine)."""
        left = copy.deepcopy(self.plan)
        left["selection"]["kept"] = ["app", "core"]
        return left

    def test_the_receipt_says_designed_and_both_orders_of_the_two_events_end_with_the_claim_owed(self):
        said, = performance_claims.review_ways(self.config, self.plan)
        self.assertEqual((said["way"], said["language"]), ("designed", "python"))
        # The design ends, and the capability leaves afterwards: the seal takes its benchmark out, the way stays.
        self.call(self.plan, files=[FILE])
        self.assertEqual(self.rows(), [("claim-1", "measured", "designed", None)])
        performance.write_contract(self.base, performance.for_edition(self.contract(), self.without_extra()["selection"]["kept"]))
        self.assertEqual((self.rows(), self.gaps()), ([("claim-1", "not_measured", "designed", "capability_not_selected")],
                                                      [performance_evidence.UNMEASURED] * 2))

    def test_a_design_that_did_not_end_leaves_the_way_that_was_said_for_the_call_that_designs(self):
        # The first design call stops before a designer ran: the contract says that the design did not end.
        self.call(self.plan, stop=True)
        self.assertEqual((performance.undesigned(self.contract()), self.rows()),
                         (True, [("claim-1", "not_measured", "designed", "design_not_run")]))
        # The job leaves the capability out, and the next call (still the one that writes the benchmark files)
        # asks the plan as it is now: no benchmark for the claim. Its way is the one that was said, so it is owed.
        # Before: the row read way "none", capability_not_selected, "the plan's answer before Submit", and the
        # delivery had no gap although the receipt had said "designed".
        self.call(self.without_extra())
        self.assertEqual((performance.undesigned(self.contract()), self.rows(), self.gaps()),
                         (False, [("claim-1", "not_measured", "designed", "capability_not_selected")],
                          [performance_evidence.UNMEASURED] * 2))

    def test_the_answer_of_the_submission_decides_where_the_job_kept_one(self):
        # The submission said "designed" (kept with the job); the job's first design call already finds the
        # capability gone. The claim is owed all the same.
        performance.write_ways(self.base, performance_claims.review_ways(self.config, self.plan))
        self.call(self.without_extra())
        self.assertEqual((self.rows(), self.gaps()), ([("claim-1", "not_measured", "designed", "capability_not_selected")],
                                                      [performance_evidence.UNMEASURED] * 2))

    def test_a_claim_the_submission_excused_is_owed_nothing(self):
        # The user left the capability out before the Submit: the submission's answer is way "none", not
        # applicable, and that is what the contract says however often the design is asked.
        left = self.without_extra()
        performance.write_ways(self.base, performance_claims.review_ways(self.config, left))
        self.call(left, stop=True)
        self.call(left)
        self.assertEqual((self.rows(), self.gaps()), ([("claim-1", "not_measured", "none", "capability_not_selected")],
                                                      [None, None]))


if __name__ == "__main__":
    unittest.main()
