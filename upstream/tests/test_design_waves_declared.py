# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job that measures what the project declares (scope "declared": the unit is the claim, the cap counts timed
functions, the owner's order of the claims decides) designed in waves (design_tests' ``waves``), with the
scripted designers and timing of test_performance_declared_rounds (two capabilities, core and extra).

Such a job takes a round's benchmark files in the owner's order of their claims, each while it fits under the
cap: a question to the round's files together. So under this scope the benchmark files of a round wait for the
settling that follows the round's last session wherever they are timed, on this machine or on a node. (Taken
wave by wave, the file of a later claim whose designer ended first took the room, and the owner's first claim
ended without a benchmark: which claim was measured followed which designer was slower.)

Each scenario is designed five times: without waves, and with waves where the timing runs on this machine and
where a node times the files, the designer of core or of extra ending later each time. The later designer's
session is held until a settling of its round has begun (an event, no clock). With waves as without: the files
the job holds, every refusal with its reasons, what the record says of each claim, the functions refused for the
cap, what every session was asked (its claims, the room, why a claim's last file was refused, its feedback), and
the files of every timing, which is one a round."""

from __future__ import annotations

import re
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_declared_rounds as rounds
from test_performance_declared import claim
from nanolize import leaf_test_design

SCENARIOS = {
    # Two claims and room for four functions: one is kept for each claim; the file of the owner's first claim has
    # two functions, the second's three. Both fit alone, not together: the owner's first claim is the one measured.
    "two_files_that_do_not_fit_together": ({"extra": {"1": [[2, "ok", 0]]}, "core": {"1": [[3, "ok", 0]]}},
                                           [claim(1, "extra"), claim(2, "core")], {"max_benchmarks": 4}),
    # Claims beyond the cap are served in the owner's order (extra's first; the design reads core's answer first).
    "beyond_the_cap_in_the_owners_order": ({leaf: {"1": [[1, "ok", 0]], "2": [[1, "ok", 0]]} for leaf in ("core", "extra")},
                                           [claim(1, "extra"), claim(2, "core")], {"rounds": 2, "max_benchmarks": 1}),
    # One file goes back for a function that is no criterion, the other waits for room.
    "one_goes_back_one_waits": ({"extra": {"1": [[2, "half", 0]]}, "core": {"1": [[2, "ok", 0]]}},
                                [claim(1, "extra"), claim(2, "core")], {"rounds": 2, "max_benchmarks": 2}),
    # Both files fit: the record lists them in the owner's order of their claims (extra's first), which is not
    # the order of the round's sessions (core's first).
    "both_fit": ({"extra": {"1": [[1, "ok", 0]]}, "core": {"1": [[1, "ok", 0]]}}, [claim(1, "extra"), claim(2, "core")], {}),
    # A designer declines one claim beside a file for another, and one declines its only claim.
    "declines": ({"extra": {"1": {"files": [[1, "ok", 0]], "none": "The second needs weights the tree does not hold."}},
                  "core": {"1": {"none": "Nothing of it can be timed here."}}},
                 [claim(1, "extra"), claim(2, "extra"), claim(3, "core")], {"rounds": 2}),
}


class Order:
    """The designer of ``late`` ends, in a round with another session, once a settling of that round has begun."""

    def __init__(self, late):
        self.late, self.began, self.sessions = late, threading.Event(), {}

    def progress(self, stage, round, **counts):
        if stage == "designers" and round not in self.sessions:
            self.sessions[round] = counts["sessions"]
            self.began.clear()



class DeclaredWaveTests(unittest.TestCase):
    def setUp(self):
        self.fixture = rounds.ClaimRoundsTests("test_a_capability_is_asked_again_while_a_claim_of_it_has_no_benchmark")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def one(self, name, waves=False, here=True, late=None):
        plan, claims, more = SCENARIOS[name]
        rounds.TRIED.clear()
        if not waves:
            self.fixture.design(plan, claims, **more)
        else:
            order, real, run, changing = (Order(late), leaf_test_design.design_tests, leaf_test_design._run,
                                          leaf_test_design._Turns.changing)
            waited = []

            def designing(*arguments, **options):
                return real(*arguments, waves=True, together=False, progress=order.progress, **options)

            def running(role, tree, prompt, payload, schema, directory, *arguments, **options):
                receipt = run(role, tree, prompt, payload, schema, directory, *arguments, **options)
                if role == "test_designer" and payload["leaf"]["id"] == order.late:
                    number = int(re.search(r"round-(\d+)", str(directory)).group(1))
                    if order.sessions.get(number, 1) > 1:
                        waited.append((number, order.began.wait(120)))
                return receipt

            def begun(turns):
                order.began.set()
                return changing(turns)
            with patch.object(leaf_test_design, "design_tests", designing), patch.object(leaf_test_design, "_run", running), \
                    patch.object(leaf_test_design._Turns, "changing", begun), \
                    patch.object(leaf_test_design, "_timed_here", lambda timing=None: here):
                self.fixture.design(plan, claims, **more)
            self.assertTrue(all(seen for _, seen in waited), waited)  # every wait ended by its event
        found = self.fixture
        return {"files": [Path(item["path"]).name for item in found.measured["files"]],  # in the record's order
                "accepted": sorted(Path(item["path"]).name for item in found.accepted),
                "refusals": sorted((Path(item["path"]).name, item["round"], item["reasons"]) for item in found.rejected),
                "claims": found.measured["claims"], "refused": found.measured["refused"],
                "declined": found.measured.get("declined"), "failures": found.failures,
                "sessions": [{key: item[key] for key in ("leaf", "round", "given", "room", "earlier", "wanted", "feedback")}
                             for item in found.sessions()],
                "timings": [list(map(list, files)) for files in rounds.TRIED]}

    def compared(self, name):
        plain = self.one(name)
        for here in (True, False):
            for late in ("extra", "core"):
                found = self.one(name, waves=True, here=here, late=late)
                self.assertEqual(found, plain, "%s, the timing %s, the designer of %s ends later" % (
                    name, "on this machine" if here else "on a node", late))
        return plain

    def test_two_files_that_do_not_fit_together_leave_the_owner_s_first_claim_its_benchmark(self):
        plain = self.compared("two_files_that_do_not_fit_together")
        self.assertEqual((plain["files"], plain["claims"]), (["bench_extra_ok_r1_0.py"], {"claim-2": "beyond_max_benchmarks"}))

    def test_files_that_both_fit_stand_in_the_owner_s_order_of_their_claims(self):
        plain = self.compared("both_fit")
        self.assertEqual(plain["files"], ["bench_extra_ok_r1_0.py", "bench_core_ok_r1_0.py"])

    def test_claims_beyond_the_cap_are_served_in_the_owner_s_order(self):
        self.compared("beyond_the_cap_in_the_owners_order")

    def test_a_file_that_goes_back_and_one_that_waits_end_as_without_waves(self):
        self.compared("one_goes_back_one_waits")

    def test_what_a_designer_declines_is_declined_as_without_waves(self):
        self.compared("declines")


if __name__ == "__main__":
    unittest.main()
