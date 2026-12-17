# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rounds of a design that measures what the project itself declares: the unit is the claim.

A capability is asked again while a claim of it has no benchmark, and its session is given the open
claims with why the last benchmark of each was refused; a designer declines single claims; the cap
of timed functions counts what is accepted, keeps room for every claim that has no benchmark yet
and serves the claims in the owner's order; a file that does not fit waits and is taken at the end
if it fits then; a claim whose file found no GPU is closed. Scripted designers and a scripted
trial; no model, no GPU. The gates of one answer are tests/test_performance_declared_design.py.
"""

from __future__ import annotations

import importlib.util
import json
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_design as fixture
from test_leaf_test_validity import POLICY
from test_performance_declared import claim, saved, settings
from nanolize import check_executor, execution, leaf_test_design, performance
from nanolize.capabilities import plan_capabilities
from nanolize.leaf_test_validity import validate_policy

# The designers' stand-in. Its mode is "plan:" and a JSON object {leaf: {round: answer}}: what the
# leaf's session of that round answers (its rounds counted in a file beside the log). An answer is a
# list of files, each [functions, tag, claim] or [functions, tag, claim, name]: a benchmark file of
# so many functions, all of the claim (an index into the claims the session was given, or the text
# to put in its place; a list gives each function its own), named after the tag, by which the trial
# below decides how the file fares, or ``name`` (a path a session returns a file at again); or
# {"files": [...], "none": a sentence for performance_none, "test": true for a test file beside
# them}. A round the plan does not name answers with nothing. As a reviewer it accepts what it is
# shown, but for the files its plan names by a part of their path ({"review": {"veto": [...],
# "silent": [...], "until": epoch}}): it vetoes the first and gives no verdict for the second, and
# answers no earlier than ``until``. It writes down what each of its sessions was shown.
RUNNER = """import json, os, sys
mode, result, log = sys.argv[1:4]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" not in payload:
    said = json.loads(mode[len("plan:"):]).get("review") or {}
    import time
    time.sleep(max(0.0, said.get("until", 0) - time.time()))
    with open(log + ".reviews", "a") as stream:
        stream.write(json.dumps(sorted(test["path"].rsplit("/", 1)[1] for test in payload["tests"])) + "\\n")
    named = lambda test, kind: any(word in test["path"] for word in said.get(kind, []))
    open(result, "w").write(json.dumps({"verdicts": [
        {"path": test["path"], "accept": not named(test, "veto"), "reason": "It measures something else." if named(test, "veto") else "checked"}
        for test in payload["tests"] if not named(test, "silent")]}))
    sys.exit(0)
leaf, asked = payload["leaf"]["id"], payload.get("performance") or {}
given = [item["id"] for item in asked.get("claims", [])]
counter = log + "." + leaf
number = int(open(counter).read()) + 1 if os.path.exists(counter) else 1
open(counter, "w").write(str(number))
with open(log, "a") as stream:
    stream.write(json.dumps({"leaf": leaf, "round": number, "given": given, "room": asked.get("room"),
                             "earlier": {item["id"]: item["earlier"] for item in asked.get("claims", []) if "earlier" in item},
                             "wanted": payload.get("wanted"),
                             "feedback": [item["reasons"][0] for item in payload.get("feedback", [])]}) + "\\n")
answer = json.loads(mode[len("plan:"):]).get(leaf, {}).get(str(number), [])
answer = answer if isinstance(answer, dict) else {"files": answer}
directory, files = payload["directory"], []
for index, (count, tag, named, *path) in enumerate(answer.get("files", [])):
    names = ["bench_%s_%s_%d_%d" % (leaf, tag, index, each) for each in range(count)]
    each_claim = named if isinstance(named, list) else [named] * count
    content = "import extra\\n" + "".join(
        '\\n\\ndef %s():\\n    \\"\\"\\"Exporting the number seven, workload %d of %d.\\"\\"\\"\\n    extra.export(7)\\n' % (name, each, count)
        for each, name in enumerate(names))
    files.append({"path": directory + (path[0] if path else "bench_%s_%s_r%d_%d.py" % (leaf, tag, number, index)),
                  "content": content, "kind": "time",
                  "claims": [{"function": name, "claim": mine if isinstance(mine, str) else given[mine]}
                             for name, mine in zip(names, each_claim)]})
tests = [{"path": directory + "test_export.py", "content": TEST, "features": [], "knowledge_ids": []}] if answer.get("test") else []
open(result, "w").write(json.dumps({"tests": tests, "performance": files,
                                    **({"performance_none": answer["none"]} if "none" in answer else {})}))
""".replace("TEST", repr("import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n"))

TRIED = []  # the names of the files of every trial, with their devices


def trial(tree, plan, files, chosen, policy, deadline, snapshot=None):
    """The kernel's trial, scripted by the tag in the names of a file's functions: ``fail`` raises on the original;
    ``origfail`` has its calls fixed and a run of the original then fails in it; ``idle`` is timed and
    does not notice the slowdown; ``half``: its first function is a criterion and the others are
    not; ``slowstop``: the slowed arm's run did not end; ``nogpu``: no GPU could be had for the
    file's batch (the trial says what the executor said); ``lost``: the trial's batch ended on its
    node without a result, which the trial raises; ``gpulost``: the batch of the GPU files did, and
    the trial says so of those files alone; ``held``: the worker was held while the trial ran. Any
    other file's functions are criteria."""
    TRIED.append([(Path(item["path"]).name, item.get("device")) for item in files])
    tags = {item["path"]: item["functions"][0]["name"].split("_")[2] for item in files}
    if "held" in tags.values():
        raise execution.JobHeld("the owner held the job")
    if "lost" in tags.values():
        raise check_executor.CheckExecutorUnavailable("the batch's process on the node ended without a result (exit 1) "
                                                      "(see batches/b1/batch.log)", cause=check_executor.NO_RESULT)

    def tagged(item):
        return item["functions"][0]["name"].split("_")[2]

    def cases(item):
        tag = tagged(item)
        found = []
        for index, function in enumerate(item["functions"]):
            base = {"function": function["name"], "measures": function["measures"]}
            timed = {**base, "calls": 12, "original_seconds": 0.01, "noise_percent": 2.0, "allowed_percent": 20, "widened": False}
            found.append({**base, "criterion": False, "reason": "no_gpu_available"} if tag == "nogpu"
                         else {**base, "criterion": False, "reason": "trial_unavailable"} if tag == "gpulost"
                         else {**base, "criterion": False, "reason": "fails_on_original", "error_type": "RuntimeError"} if tag == "fail"
                         else {**base, "criterion": False, "reason": "original_failed", "calls": 12} if tag == "origfail"
                         else {**timed, "criterion": False, "reason": "slowed_run_stopped"} if tag == "slowstop"
                         else {**timed, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                         if tag == "idle" or tag == "half" and index else {**timed, "criterion": True, "slowed_percent": 80.0})
        return found
    whole = {"nogpu": "no_gpu_available", "gpulost": "trial_unavailable"}  # tag -> why nothing of the file was measured
    return {"files": [{**item, "reason": whole.get(tagged(item)), "cases": cases(item)} for item in files],
            "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.5,
            **({"gpu_not_had": {"cause": "queue_limit", "said": "the batch did not start within 1200 s in the queue"}}
               if "nogpu" in tags.values() else {}),
            **({"unavailable": {"type": "CheckExecutorUnavailable", "place": True,
                                "message": "the batch's process on the node ended without a result (see batches/g1/batch.log)"}}
               if "gpulost" in tags.values() else {})}


def beyond(most, room, holds):
    return ["beyond_max_benchmarks", "this job accepts at most %d timed benchmark functions in all and has room for %d more; "
            "the file holds %d" % (most, room, holds) + (": send one with fewer functions" if room else "")]


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class ClaimRoundsTests(unittest.TestCase):
    runner = fixture.PerformanceDesignTests.runner

    def setUp(self):
        fixture.PerformanceDesignTests.setUp(self)
        (self.root.parent / "runner.py").write_text(RUNNER)
        TRIED.clear()
        for name, stand_in in (("trial", trial), ("explained", lambda case, chosen, claimed=False: (
                case["function"] + ": " + case["reason"] + ": of a claim."))):
            patcher = patch.object(performance, name, stand_in)  # in the place of the fixture's
            patcher.start()
            self.addCleanup(patcher.stop)

    def design(self, plan, claims, rounds=1, reviewer=False, **more):
        """A design for ``claims`` (in the owner's order) whose designers answer by ``plan``; every capability
        has its valid tests. What it returns is kept: the files it accepted, by name. With more claims than
        ``max_benchmarks`` the setting is one a configuration saved before such a list was refused holds
        (test_performance_declared.saved): a job that is resumed still designs with it."""
        chosen = (saved if len(claims) > more.get("max_benchmarks", performance.MAX_BENCHMARKS) else settings)(
            *claims, **{key: value for key, value in more.items() if key != "start_by"})
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.measured, given = {}, {}
        for position, item in enumerate(claims):
            given.setdefault(item["capability"], []).append({**item, "position": position})
        leaves = sorted(given)  # the design's own order of its targets, which is not the owner's order of the claims
        for path in self.log.parent.glob(self.log.name + "*"):
            path.unlink()
        self.accepted, self.rejected, self.failures, _ = leaf_test_design.design_tests(
            self.tree, base, plan_capabilities(self.tree, self.manifest, excluded=[]), leaves, validate_policy(POLICY),
            leaf_test_design._template(self.template), directory, identity, self.runner("plan:" + json.dumps(plan)),
            self.runner("plan:" + json.dumps({"review": reviewer} if isinstance(reviewer, dict) else {})) if reviewer else None,
            rounds, time.time() + 3000, covered=leaves, **({"start_by": more.pop("start_by")} if "start_by" in more else {}),
            performance=chosen, measure=leaves, measured=self.measured, claims=given)
        return sorted(Path(item["path"]).name for item in self.measured["files"])

    def sessions(self):
        """What each designer session was asked, by capability and round (the sessions of a round run beside
        each other, so the order they were logged in says nothing)."""
        asked = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return sorted(asked, key=lambda item: (item["leaf"], item["round"]))

    def refusals(self):
        return [(Path(item["path"]).name, item["reasons"][0]) for item in self.rejected]

    def reviews(self):
        """What each session of the stand-in reviewer was shown, in order."""
        shown = Path(str(self.log) + ".reviews")
        return [json.loads(line) for line in shown.read_text().splitlines()] if shown.exists() else []

    def test_a_capability_is_asked_again_while_a_claim_of_it_has_no_benchmark(self):
        claims = [claim(1, "extra"), claim(2, "extra")]
        # Its designer writes for one claim a round. Before: a capability with one accepted file was done, and
        # the second claim ended without a benchmark though a round was left.
        files = self.design({"extra": {"1": [[1, "ok", 0]], "2": [[1, "ok", 0]]}}, claims, rounds=2)
        self.assertEqual([(item["round"], item["given"], item["wanted"], item["earlier"]) for item in self.sessions()],
                         [(1, ["claim-1", "claim-2"], "performance", {}), (2, ["claim-2"], "performance", {})])
        self.assertEqual((files, self.measured["claims"], self.rejected), (["bench_extra_ok_r1_0.py", "bench_extra_ok_r2_0.py"], {}, []))
        self.assertEqual([{case["claim"] for case in item["cases"]} for item in self.measured["files"]], [{"claim-1"}, {"claim-2"}])
        # With one round the second claim stays without one, and nobody said why.
        self.design({"extra": {"1": [[1, "ok", 0]]}}, claims)
        self.assertEqual(self.measured["claims"], {"claim-2": "no_accepted_file"})

    def test_a_claim_whose_benchmark_was_refused_is_asked_for_again_with_why(self):
        claims = [claim(1, "extra"), claim(2, "extra")]
        plan = {"extra": {"1": [[1, "ok", 0], [1, "fail", 1]], "2": [[1, "ok", 0]]}}
        files = self.design(plan, claims, rounds=2)
        first, second = self.sessions()
        # The second session is given the open claim alone, with the code of why its file was refused; the
        # feedback holds the refused file with the sentences.
        self.assertEqual((second["given"], second["earlier"], second["feedback"]),
                         (["claim-2"], {"claim-2": "fails_on_original"}, ["no_performance_criterion"]))
        self.assertEqual((files, self.measured["claims"], self.refusals()),
                         (["bench_extra_ok_r1_0.py", "bench_extra_ok_r2_0.py"], {}, [("bench_extra_fail_r1_1.py", "no_performance_criterion")]))
        self.design(plan, claims)  # one round: the claim says what its trial said
        self.assertEqual(self.measured["claims"], {"claim-2": "fails_on_original"})

    def test_a_designer_declines_one_claim_beside_a_file_for_another(self):
        claims = [claim(1, "extra"), claim(2, "extra"), claim(3, "core")]
        files = self.design({"extra": {"1": {"files": [[1, "ok", 0]], "none": "The second needs  weights the tree does not hold."}},
                             "core": {"1": {"none": "Nothing of it can be timed here."}}}, claims, rounds=2)
        # One session each: a declined claim is asked for no more, and each says designer_declined.
        self.assertEqual([(item["leaf"], item["round"]) for item in self.sessions()], [("core", 1), ("extra", 1)])
        self.assertEqual((files, self.measured["claims"]), (["bench_extra_ok_r1_0.py"],
                                                            {"claim-2": "designer_declined", "claim-3": "designer_declined"}))
        self.assertEqual((self.measured["declined"], self.measured["leaves"]),
                         ({"core": "Nothing of it can be timed here.", "extra": "The second needs weights the tree does not hold."},
                          {"core": "designer_declined"}))
        # A claim that is neither measured nor declined stays open: without the sentence it is asked for again.
        self.design({"extra": {"1": [[1, "ok", 0]]}, "core": {"1": {"none": "Nothing of it can be timed here."}}}, claims, rounds=2)
        self.assertEqual([(item["leaf"], item["round"], item["given"]) for item in self.sessions()],
                         [("core", 1, ["claim-3"]), ("extra", 1, ["claim-1", "claim-2"]), ("extra", 2, ["claim-2"])])

    def test_a_file_that_its_trial_refuses_takes_no_room_of_the_cap(self):
        # core's file of two functions fails on the original; extra's file of one is read after it. Before: the
        # first file was charged when it passed its gates, and the second was refused for the cap in a job
        # that accepted nothing.
        claims = [claim(1, "core"), claim(2, "extra")]
        files = self.design({"core": {"1": [[2, "fail", 0]]}, "extra": {"1": [[1, "ok", 0]]}}, claims, max_benchmarks=2)
        self.assertEqual((files, self.refusals(), self.measured["claims"], self.measured["refused"]),
                         (["bench_extra_ok_r1_0.py"], [("bench_core_fail_r1_0.py", "no_performance_criterion")],
                          {"claim-1": "fails_on_original"}, 0))
        self.assertEqual(TRIED, [[("bench_core_fail_r1_0.py", "cpu"), ("bench_extra_ok_r1_0.py", "cpu")]])

    def test_no_claim_takes_the_room_of_another_that_has_no_benchmark_yet(self):
        # One designer writes twenty functions for its claim, in three files, under the default cap of twenty.
        claims = [claim(1, "core"), claim(2, "extra")]
        files = self.design({"core": {"1": [[8, "ok", 0], [8, "ok", 0], [4, "ok", 0]]}, "extra": {"1": [[1, "ok", 0]]}}, claims, rounds=2)
        # Its third file would leave nothing for the other claim: it waits, and the other claim's file is taken.
        self.assertEqual(files, ["bench_core_ok_r1_0.py", "bench_core_ok_r1_1.py", "bench_extra_ok_r1_0.py"])
        refused, = self.rejected
        self.assertEqual((Path(refused["path"]).name, refused["reasons"]), ("bench_core_ok_r1_2.py", beyond(20, 3, 4)))
        self.assertEqual((self.measured["claims"], self.measured["refused"]), ({}, 4))  # four functions, each once
        self.assertEqual([item["room"] for item in self.sessions()], [19, 19])  # the cap, less one for the other's claim
        # Every claim has its benchmark: nobody is asked in the second round, and the file that waited stays out.
        self.assertEqual(len(self.sessions()), 2)
        # Where the other claim's designer sends nothing, nobody needs the room that was kept: when the rounds
        # are over the file that only lacked room is taken. No file ends refused for the cap where it fits.
        files = self.design({"core": {"1": [[8, "ok", 0], [8, "ok", 0], [4, "ok", 0]]}}, claims, rounds=2)
        self.assertEqual((files, self.rejected, self.measured["refused"], self.measured["claims"]),
                         (["bench_core_ok_r1_0.py", "bench_core_ok_r1_1.py", "bench_core_ok_r1_2.py"], [], 0,
                          {"claim-2": "no_accepted_file"}))
        self.assertEqual([(item["leaf"], item["round"], item["room"]) for item in self.sessions()],
                         [("core", 1, 19), ("extra", 1, 19), ("extra", 2, 4)])  # core's claim has its benchmark
        # One function more, and it does not fit when the rounds are over either: it ends refused for the cap.
        files = self.design({"core": {"1": [[8, "ok", 0], [8, "ok", 0], [5, "ok", 0]]}}, claims)
        self.assertEqual((len(files), self.refusals(), self.measured["refused"]),
                         (2, [("bench_core_ok_r1_2.py", "beyond_max_benchmarks")], 5))

    def test_claims_beyond_the_cap_are_served_in_the_owners_order_and_none_is_asked_without_room(self):
        # Two claims and room for one function: nothing can be kept for both. The owner named extra's claim first;
        # the design reads core's answer first. (No owner can hand in more claims than the cap any more; a job
        # that was submitted before that was refused is resumed with such a list, and its design serves it so.)
        claims = [claim(1, "extra"), claim(2, "core")]
        plan = {leaf: {"1": [[1, "ok", 0]], "2": [[1, "ok", 0]]} for leaf in ("core", "extra")}
        files = self.design(plan, claims, rounds=2, max_benchmarks=1)
        self.assertEqual((files, self.refusals()), (["bench_extra_ok_r1_0.py"], [("bench_core_ok_r1_0.py", "beyond_max_benchmarks")]))
        self.assertEqual(self.rejected[0]["reasons"], beyond(1, 0, 1))
        # The job holds its one function: core's claim has no room, so no session is started for it again.
        self.assertEqual([(item["leaf"], item["round"], item["room"]) for item in self.sessions()], [("core", 1, 1), ("extra", 1, 1)])
        self.assertEqual((self.measured["claims"], self.measured["refused"]), ({"claim-2": "beyond_max_benchmarks"}, 1))

    def test_the_record_counts_a_function_the_cap_refused_once_however_often_it_was_sent(self):
        # Room for two and two claims: one function is kept for each. core's designer sends two functions, twice.
        claims = [claim(1, "extra"), claim(2, "core")]
        files = self.design({"extra": {"1": [[1, "ok", 0]]}, "core": {"1": [[2, "ok", 0]], "2": [[2, "ok", 0]]}}, claims,
                            rounds=2, max_benchmarks=2)
        self.assertEqual((files, self.refusals()), (["bench_extra_ok_r1_0.py"], [
            ("bench_core_ok_r1_0.py", "beyond_max_benchmarks"), ("bench_core_ok_r2_0.py", "beyond_max_benchmarks")]))
        self.assertEqual([item["reasons"] for item in self.rejected], [beyond(2, 1, 2)] * 2)
        again, = [item for item in self.sessions() if item["round"] == 2]  # told the room it has, and why its file was refused
        self.assertEqual((again["leaf"], again["room"], again["earlier"], again["feedback"]),
                         ("core", 1, {"claim-2": "beyond_max_benchmarks"}, ["beyond_max_benchmarks"]))
        self.assertEqual((self.measured["refused"], self.measured["claims"]), (2, {"claim-2": "beyond_max_benchmarks"}))

    def test_a_file_that_waits_is_taken_at_the_end_when_it_fits_and_refused_for_the_cap_when_it_does_not(self):
        claims = [claim(1, "extra"), claim(2, "core")]
        # extra's file of two has a function that is no criterion and goes back; core's file of two would leave
        # no room for extra's claim and waits. Neither designer sends another. At the end no room is kept for a
        # round to come: the owner's first claim's file is taken, and the other does not fit beside it.
        files = self.design({"extra": {"1": [[2, "half", 0]]}, "core": {"1": [[2, "ok", 0]]}}, claims, rounds=2, max_benchmarks=2)
        self.assertEqual((files, self.refusals()), (["bench_extra_half_r1_0.py"], [("bench_core_ok_r1_0.py", "beyond_max_benchmarks")]))
        self.assertEqual((self.measured["claims"], self.measured["refused"]), ({"claim-2": "beyond_max_benchmarks"}, 2))
        kept, = self.measured["files"]
        self.assertEqual([(case["criterion"], case.get("reason")) for case in kept["cases"]], [(True, None), (False, "slowdown_not_detected")])
        # With room for both, both are taken at the end: a file that waited for room is no file that was refused.
        files = self.design({"extra": {"1": [[2, "half", 0]]}, "core": {"1": [[3, "ok", 0]]}}, claims, rounds=2, max_benchmarks=5)
        self.assertEqual((files, self.rejected, self.measured["refused"]), (["bench_core_ok_r1_0.py", "bench_extra_half_r1_0.py"], [], 0))
        # A file that was refused for the room kept for another claim, which its designer then declines: at the
        # end it fits, it is taken, and no function of it counts as refused.
        files = self.design({"core": {"1": [[2, "ok", 0]]}, "extra": {"2": {"none": "Nothing of it can be timed here."}}}, claims,
                            rounds=2, max_benchmarks=2)
        self.assertEqual((files, self.rejected, self.measured["refused"], self.measured["claims"]),
                         (["bench_core_ok_r1_0.py"], [], 0, {"claim-1": "designer_declined"}))
        # A file that went back for a function that is no criterion and does not fit at the end says the cap.
        files = self.design({"extra": {"1": [[1, "ok", 0]]}, "core": {"1": [[2, "half", 0]], "2": []}}, claims, rounds=2, max_benchmarks=2)
        self.assertEqual((files, self.refusals(), self.rejected[0]["reasons"], self.measured["refused"]),
                         (["bench_extra_ok_r1_0.py"], [("bench_core_half_r1_0.py", "beyond_max_benchmarks")], beyond(2, 1, 2), 2))

    def test_a_file_that_waits_keeps_room_of_its_own_size_against_the_files_of_later_claims(self):
        # Room for three. The owner's first claim is extra's: its file of two goes back for a function that is
        # no criterion and waits. core's first file fails on the original; its second, of two functions, passes
        # its trial in the round after. Before: one function was kept for extra's claim, core's file was taken,
        # and the file of the owner's first claim no longer fitted when the rounds were over.
        plan = {"extra": {"1": [[2, "half", 0]]}, "core": {"1": [[2, "fail", 0]], "2": [[2, "ok", 0]]}}
        files = self.design(plan, [claim(1, "extra"), claim(2, "core")], rounds=2, max_benchmarks=3)
        self.assertEqual((files, self.measured["claims"], self.measured["refused"]),
                         (["bench_extra_half_r1_0.py"], {"claim-2": "beyond_max_benchmarks"}, 2))
        self.assertEqual(self.rejected[-1]["reasons"], beyond(3, 1, 2))  # core's designer reads the room it had
        asked = {(item["leaf"], item["round"]): item["room"] for item in self.sessions()}
        self.assertEqual(asked, {("core", 1): 2, ("extra", 1): 2, ("core", 2): 1, ("extra", 2): 2})
        # A file of one function fits beside the file that waits: both claims are measured.
        files = self.design({**plan, "core": {"1": [[2, "fail", 0]], "2": [[1, "ok", 0]]}}, [claim(1, "extra"), claim(2, "core")],
                            rounds=2, max_benchmarks=3)
        self.assertEqual((files, self.measured["claims"], self.rejected[1:]),
                         (["bench_core_ok_r2_0.py", "bench_extra_half_r1_0.py"], {}, []))
        # The other way round the file that waits is the later claim's: it keeps one function, as any open
        # claim does, and the earlier claim's file is taken.
        files = self.design(plan, [claim(1, "core"), claim(2, "extra")], rounds=2, max_benchmarks=3)
        self.assertEqual((files, self.measured["claims"]), (["bench_core_ok_r2_0.py"], {"claim-2": "beyond_max_benchmarks"}))
        self.assertEqual({(item["leaf"], item["round"]): item["room"] for item in self.sessions()}[("core", 2)], 2)

    def test_room_that_a_review_frees_is_offered_to_the_files_that_wait(self):
        # Room for two. extra's file of one is taken; core's file of two does not fit beside it and waits. The
        # review then vetoes extra's file. extra's designer is asked again and sends nothing, and the file
        # that waits is taken into the room the veto freed, and reviewed. (Nothing asserted the second look
        # at the files that wait: without it core's claim ends refused for the cap in a job that holds nothing.)
        claims = [claim(1, "extra"), claim(2, "core")]
        plan = {"extra": {"1": [[1, "ok", 0]]}, "core": {"1": [[2, "ok", 0]]}}
        files = self.design(plan, claims, max_benchmarks=2, reviewer={"veto": ["bench_extra_ok"]})
        self.assertEqual((files, self.refusals(), self.measured["claims"], self.measured["refused"]),
                         (["bench_core_ok_r1_0.py"], [("bench_extra_ok_r1_0.py", "reviewer_veto")], {"claim-1": "no_accepted_file"}, 0))
        self.assertEqual(self.reviews(), [["bench_extra_ok_r1_0.py"], ["bench_core_ok_r1_0.py"]])  # no file is frozen unread
        self.assertEqual([(item["leaf"], item["round"]) for item in self.sessions()], [("core", 1), ("extra", 1), ("extra", 2)])
        # The same where no round follows the review: it gave no verdict for extra's file, which goes back to
        # nobody. Before: the files that wait were not looked at again, and the job ended holding nothing.
        files = self.design(plan, claims, max_benchmarks=2, reviewer={"silent": ["bench_extra_ok"]})
        self.assertEqual((files, self.refusals(), self.measured["claims"]),
                         (["bench_core_ok_r1_0.py"], [("bench_extra_ok_r1_0.py", "not_reviewed")], {"claim-1": "no_accepted_file"}))
        self.assertEqual((len(self.sessions()), self.reviews()[-1]), (2, ["bench_core_ok_r1_0.py"]))
        # And for a file that did not fit when it came, in the last round: it is tried all the same and waits.
        # Before: it was refused before its trial, and nothing could take the room the veto freed.
        files = self.design({"extra": {"1": [[2, "ok", 0]]}, "core": {"2": [[2, "ok", 0]]}}, claims, rounds=2, max_benchmarks=3,
                            reviewer={"veto": ["bench_extra_ok"]})
        self.assertEqual((files, self.measured["claims"], TRIED[-1]),
                         (["bench_core_ok_r2_0.py"], {"claim-1": "no_accepted_file"}, [("bench_core_ok_r2_0.py", "cpu")]))

    def test_a_file_with_more_functions_than_the_job_accepts_is_refused_before_it_is_tried(self):
        files = self.design({"extra": {"1": [[3, "ok", 0]]}}, [claim(1, "extra")], max_benchmarks=2)
        self.assertEqual((files, TRIED, self.rejected[0]["reasons"], self.measured["claims"], self.measured["refused"]),
                         ([], [], beyond(2, 2, 3), {"claim-1": "beyond_max_benchmarks"}, 3))

    def test_a_file_the_review_vetoed_does_not_come_back_from_an_earlier_copy(self):
        # Room for two. core's file of two waits (extra's claim keeps its function). Its designer, which starts
        # from the refused file, returns it as it is at its path: it waits again, and the copy of the round
        # before is withdrawn. When the rounds are over it is taken, and the review vetoes it. The designer
        # sends nothing more. Before: the earlier copy was then taken from the list and frozen, after a
        # second reviewer had read the text the first had vetoed.
        claims = [claim(1, "core"), claim(2, "extra")]
        again = [2, "ok", 0, "bench_a.py"]
        files = self.design({"core": {"1": [again], "2": [again]}}, claims, rounds=2, max_benchmarks=2, reviewer={"veto": ["bench_a"]})
        self.assertEqual((files, self.reviews(), self.refusals()),
                         ([], [["bench_a.py"]], [("bench_a.py", "beyond_max_benchmarks"), ("bench_a.py", "reviewer_veto")]))
        self.assertEqual(self.measured["claims"], {"claim-1": "no_accepted_file", "claim-2": "no_accepted_file"})

    def test_a_later_file_for_a_claim_stands_in_the_place_of_the_one_that_waits(self):
        # Room for five and three claims. core's file of four waits. Told so, its designer sends one function
        # under another name, which is taken; the other claims are declined, so there is room again when the
        # rounds are over. Before: the file of four was then taken beside its replacement, and one workload
        # was a criterion twice. (At the same path one file stood: which, was the designer's choice of a name.)
        claims = [claim(1, "core"), claim(2, "extra"), claim(3, "extra")]
        files = self.design({"core": {"1": [[4, "ok", 0]], "2": [[1, "ok", 0, "bench_small.py"]]},
                             "extra": {"2": {"none": "Neither can be made small enough."}}}, claims, rounds=2, max_benchmarks=5)
        # The file its designer replaced is none that the cap keeps out of the job: the record counts none.
        self.assertEqual((files, self.refusals(), self.measured["refused"]),
                         (["bench_small.py"], [("bench_core_ok_r1_0.py", "beyond_max_benchmarks")], 0))
        self.assertEqual(self.measured["claims"], {"claim-2": "designer_declined", "claim-3": "designer_declined"})
        # A later file that its trial refuses replaces nothing: the file that waits is still the claim's.
        files = self.design({"core": {"1": [[4, "ok", 0]], "2": [[1, "fail", 0, "bench_small.py"]]},
                             "extra": {"2": {"none": "Neither can be made small enough."}}}, claims, rounds=2, max_benchmarks=5)
        self.assertEqual((files, self.refusals()), (["bench_core_ok_r1_0.py"], [("bench_small.py", "no_performance_criterion")]))

    def test_a_claim_its_designer_declines_is_not_measured_by_the_file_that_waited_for_it(self):
        # core's file went back for a function that is no criterion and waits. Its designer then says that
        # the claim cannot be measured within the limits. Before: the file was taken when the rounds were
        # over, and the job's record said of one claim that it is measured and that it was declined.
        claims = [claim(1, "core"), claim(2, "extra")]
        files = self.design({"core": {"1": [[2, "half", 0]], "2": {"none": "It cannot be made smaller."}}}, claims, rounds=2)
        self.assertEqual((files, self.refusals(), self.measured["declined"]),
                         ([], [("bench_core_half_r1_0.py", "benchmark_not_a_criterion")], {"core": "It cannot be made smaller."}))
        # The decline is the claim's last word, whatever its file's trial had said of it.
        self.assertEqual((self.measured["claims"], self.measured["leaves"]),
                         ({"claim-1": "designer_declined", "claim-2": "no_accepted_file"},
                          {"core": "designer_declined", "extra": "no_accepted_file"}))

    def test_of_two_files_of_one_answer_that_went_back_for_one_claim_the_first_is_taken_and_keeps_its_room(self):
        # One answer, two files for the owner's first claim, each with a function that is no criterion: both
        # go back and wait. A later claim's session is told the room beside one of them, not beside both.
        claims = [claim(1, "extra"), claim(2, "core")]
        files = self.design({"extra": {"1": [[2, "half", 0], [2, "half", 0]]}}, claims, rounds=2, max_benchmarks=6)
        asked = {(item["leaf"], item["round"]): item["room"] for item in self.sessions()}
        self.assertEqual((asked[("core", 1)], asked[("core", 2)]), (5, 4))
        # When the rounds are over the first is taken for the claim. The second, which went back for a function
        # that is no criterion, is none that only lacked room: it stays what its round made of it.
        self.assertEqual((files, self.refusals(), self.measured["claims"]),
                         (["bench_extra_half_r1_0.py"], [("bench_extra_half_r1_1.py", "benchmark_not_a_criterion")],
                          {"claim-2": "no_accepted_file"}))

    def test_a_file_goes_back_for_a_claim_without_another_benchmark_whatever_its_capability_has(self):
        # One capability, two claims, one answer: a file whose function is a criterion for the first, and a
        # file with a function that is no criterion for the second. The second goes back, since its claim
        # has no other benchmark, though its capability has an accepted file (which decides under "leaves").
        claims = [claim(1, "extra"), claim(2, "extra")]
        files = self.design({"extra": {"1": [[1, "ok", 0], [2, "half", 1]]}}, claims, rounds=2)
        first, second = self.sessions()
        self.assertEqual((second["given"], second["earlier"], second["feedback"]),
                         (["claim-2"], {"claim-2": "slowdown_not_detected"}, ["benchmark_not_a_criterion"]))
        self.assertEqual((files, self.rejected, self.measured["claims"]),
                         (["bench_extra_half_r1_1.py", "bench_extra_ok_r1_0.py"], [], {}))  # kept when the rounds are over

    def test_a_claim_ends_with_what_was_last_found_of_it(self):
        # A file that failed on the original, then one that is taken, which the review vetoes: what the first
        # trial said is no longer the claim's reason. Before the acceptance forgot it, nothing asserted that.
        files = self.design({"extra": {"1": [[1, "fail", 0]], "2": [[1, "ok", 0]]}}, [claim(1, "extra")], rounds=2,
                            reviewer={"veto": ["bench_extra_ok"]})
        self.assertEqual((files, self.measured["claims"]), ([], {"claim-1": "no_accepted_file"}))
        # A capability says designer_declined only when every claim of it was declined: here one was, beside a
        # file for the other that fails on the original.
        claims = [claim(1, "extra"), claim(2, "extra")]
        self.design({"extra": {"1": {"files": [[1, "fail", 0]], "none": "The second needs weights the tree does not hold."}}}, claims)
        self.assertEqual((self.measured["claims"], self.measured["leaves"], sorted(self.measured["declined"])),
                         ({"claim-1": "fails_on_original", "claim-2": "designer_declined"}, {"extra": "no_accepted_file"}, ["extra"]))

    def test_a_trial_that_could_not_run_keeps_what_was_said_for_the_jobs_record(self):
        # The batch of the round's benchmark files ended on its node without a result. Its files are asked for
        # again, as they were; what the error said (it names the batch's log) was kept nowhere.
        files = self.design({"extra": {"1": [[1, "lost", 0]]}}, [claim(1, "extra")])
        self.assertEqual((files, self.refusals(), self.measured["claims"]),
                         ([], [("bench_extra_lost_r1_0.py", "no_performance_criterion")], {"claim-1": "trial_unavailable"}))
        self.assertEqual(self.rejected[0]["reasons"][1], "trial_unavailable: the benchmark files of this round could not be "
                         "timed (CheckExecutorUnavailable). Nothing was found wrong with this file: send it again as it is.")
        self.assertEqual(self.measured["unavailable"], [{"type": "CheckExecutorUnavailable", "message": (
            "the batch's process on the node ended without a result (exit 1) (see batches/b1/batch.log)")}])
        # A design whose trials all ran has no such key.
        self.design({"extra": {"1": [[1, "ok", 0]]}}, [claim(1, "extra")])
        self.assertNotIn("unavailable", self.measured)

    def test_a_file_of_two_claims_waits_on_for_the_claim_its_designer_neither_wrote_again_nor_declined(self):
        # Room for four, four claims. extra's file of three functions, two of its first claim and one of its
        # second, would leave core's two claims one function: it waits. Asked again, its designer sends one
        # function for the first claim and says nothing of the second. Before: the whole file was withdrawn,
        # and the second claim ended "beyond the cap" in a job that held one function of four.
        claims = [claim(1, "extra"), claim(2, "extra"), claim(3, "core"), claim(4, "core")]
        two = [3, "ok", [0, 0, 1], "bench_two.py"]
        files = self.design({"extra": {"1": [two], "2": [[1, "ok", 0]]}}, claims, rounds=2, max_benchmarks=4)
        self.assertEqual((files, self.rejected, self.measured["claims"], self.measured["refused"]),
                         (["bench_extra_ok_r2_0.py", "bench_two.py"], [], {"claim-3": "no_accepted_file", "claim-4": "no_accepted_file"}, 0))
        # The same where the designer declines the second claim beside a file for the first that fails: the file
        # that waits is still the first claim's. It is taken, and a claim that it measures is not said to be declined.
        files = self.design({"extra": {"1": [two], "2": {"files": [[1, "fail", 0]], "none": "The second cannot be made smaller."}}},
                            claims, rounds=2, max_benchmarks=4)
        self.assertEqual((files, self.measured["claims"], self.measured["declined"]),
                         (["bench_two.py"], {"claim-3": "no_accepted_file", "claim-4": "no_accepted_file"}, {}))
        # Where its designer declines both, nothing of it is taken, and the cap is said to have refused nothing.
        files = self.design({"extra": {"1": [two], "2": {"none": "Neither can be made smaller."}}}, claims, rounds=2, max_benchmarks=4)
        self.assertEqual((files, self.measured["claims"]["claim-1"], self.measured["claims"]["claim-2"], self.measured["refused"]),
                         ([], "designer_declined", "designer_declined", 0))
        # A later file at its path takes its place whatever it measures: the claim that loses its file so has no
        # accepted file, and the cap is not why.
        files = self.design({"extra": {"1": [two], "2": [[1, "ok", 0, "bench_two.py"]]}}, claims, rounds=2, max_benchmarks=4)
        kept, = self.measured["files"]
        self.assertEqual((files, [case["claim"] for case in kept["cases"]], self.measured["claims"]["claim-2"], self.measured["refused"]),
                         (["bench_two.py"], ["claim-1"], "no_accepted_file", 0))

    def test_a_later_file_that_decides_nothing_does_not_replace_one_that_decides(self):
        # extra's file of three functions, all criteria, waits for room. In the last round its designer sends one
        # function that is timed and does not notice the slowdown: it is kept, measured and deciding nothing.
        # Before: it stood in the place of the file that waited, and the claim ended with no criterion.
        claims = [claim(1, "extra"), claim(2, "core"), claim(3, "core")]
        files = self.design({"extra": {"1": [[3, "ok", 0]], "2": [[1, "idle", 0]]}}, claims, rounds=2, max_benchmarks=4)
        self.assertEqual((files, self.rejected), (["bench_extra_idle_r2_0.py", "bench_extra_ok_r1_0.py"], []))
        self.assertEqual(sum(case["criterion"] for item in self.measured["files"] for case in item["cases"]), 3)

    def test_the_gpu_files_of_a_trial_whose_gpu_batch_failed_are_asked_for_again_and_the_others_stand(self):
        # The batch of the GPU files ended without a result, in both rounds. The processor's file was timed and
        # is taken. Before: the whole trial was lost, and the processor's claim was asked for again with it.
        claims = [claim(1, "extra", device="gpu"), claim(2, "extra")]
        files = self.design({"extra": {"1": [[1, "gpulost", 0], [1, "ok", 1]], "2": [[1, "gpulost", 0]]}}, claims, rounds=2)
        self.assertEqual((files, self.measured["claims"]), (["bench_extra_ok_r1_1.py"], {"claim-1": "trial_unavailable"}))
        first, second = self.sessions()
        self.assertEqual((second["given"], second["earlier"], second["feedback"]),
                         (["claim-1"], {"claim-1": "trial_unavailable"}, ["no_performance_criterion"]))
        self.assertEqual(self.rejected[0]["reasons"][1], "trial_unavailable: the benchmark files of this round could not be "
                         "timed (CheckExecutorUnavailable). Nothing was found wrong with this file: send it again as it is.")
        # What failed is kept for the job's record, once for each trial, without what only the line needs.
        self.assertEqual(self.measured["unavailable"], [{"type": "CheckExecutorUnavailable", "message": (
            "the batch's process on the node ended without a result (see batches/g1/batch.log)")}] * 2)

    def test_a_workers_stop_while_benchmark_files_are_tried_is_no_trial_that_could_not_run(self):
        # A hold of the job raised while the round's files were tried was taken for a trial that could not run:
        # the design went on and asked for the files again. It passes, as it does from every other step.
        with self.assertRaises(execution.JobHeld):
            self.design({"extra": {"1": [[1, "held", 0]]}}, [claim(1, "extra")], rounds=2)
        self.assertEqual(len(self.sessions()), 1)

    def test_room_that_a_veto_frees_too_late_for_a_round_is_still_offered(self):
        # The review ends after the time in which a round may start: the capability whose file it vetoed is not
        # asked again (said as a round that came too late), and the file that waits is taken into the room.
        claims = [claim(1, "extra"), claim(2, "core")]
        plan = {"extra": {"1": [[1, "ok", 0]], "2": [[1, "ok", 0]]}, "core": {"1": [[2, "ok", 0]]}}
        late = time.time() + 20
        files = self.design(plan, claims, max_benchmarks=2, reviewer={"veto": ["bench_extra_ok"], "until": late}, start_by=late)
        self.assertEqual((files, self.measured["claims"], [(item["leaf"], item["round"]) for item in self.sessions()]),
                         (["bench_core_ok_r1_0.py"], {"claim-1": "no_accepted_file"}, [("core", 1), ("extra", 1)]))
        self.assertEqual(self.failures, [{"round": 2, "capability": "extra", "status": "design_deadline"}])
        self.assertEqual(self.reviews(), [["bench_extra_ok_r1_0.py"], ["bench_core_ok_r1_0.py"]])

    def test_a_file_returned_at_its_path_stands_in_the_place_of_the_one_that_waited_there(self):
        # A session that is asked again starts from its refused file and may return it at its path. Three
        # claims and room for three: core's file of two would leave extra's two claims one function, so it
        # waits. Its designer returns it with one function, which is taken. extra's designer sends nothing,
        # so when the rounds are over there is room for the file of two again: it is not taken beside the
        # file that lies at its path. (It was, and the job froze two files at one path.)
        claims = [claim(1, "core"), claim(2, "extra"), claim(3, "extra")]
        files = self.design({"core": {"1": [[2, "ok", 0, "bench_again.py"]], "2": [[1, "ok", 0, "bench_again.py"]]}}, claims,
                            rounds=2, max_benchmarks=3)
        kept, = self.measured["files"]
        self.assertEqual((files, [case["function"] for case in kept["cases"]], self.refusals(), self.rejected[0]["round"]),
                         (["bench_again.py"], ["bench_core_ok_0_0"], [("bench_again.py", "beyond_max_benchmarks")], 1))
        # The file that waited was replaced by its designer: the cap keeps none of its functions out of the job.
        self.assertEqual((self.measured["refused"], self.measured["claims"]),
                         (0, {"claim-2": "no_accepted_file", "claim-3": "no_accepted_file"}))
        # The same for a file that went back for a function that is no criterion: its designer returns it
        # without that function, and the claim the function was of ends with what its trial said.
        claims = [claim(1, "extra"), claim(2, "extra")]
        files = self.design({"extra": {"1": [[2, "half", [0, 1], "bench_two.py"]], "2": [[1, "ok", 0, "bench_two.py"]]}}, claims, rounds=2)
        kept, = self.measured["files"]
        self.assertEqual((files, [(case["function"], case["claim"]) for case in kept["cases"]], self.refusals()),
                         (["bench_two.py"], [("bench_extra_ok_0_0", "claim-1")], [("bench_two.py", "benchmark_not_a_criterion")]))
        self.assertEqual(self.measured["claims"], {"claim-2": "slowdown_not_detected"})
        second = self.sessions()[1]
        self.assertEqual((second["given"], second["earlier"]), (["claim-1", "claim-2"], {"claim-2": "slowdown_not_detected"}))
        # Of two files that wait at one path the last stands: the first is not taken when the rounds are over.
        files = self.design({"extra": {"1": [[2, "half", [0, 1], "bench_two.py"]], "2": [[2, "half", [1, 0], "bench_two.py"]]}}, claims,
                            rounds=3)
        kept, = self.measured["files"]
        self.assertEqual((files, [(case["claim"], case["criterion"]) for case in kept["cases"]], self.measured["claims"]),
                         (["bench_two.py"], [("claim-2", True), ("claim-1", False)], {}))

    def test_a_file_that_waits_gives_way_to_a_later_file_at_its_path_whatever_claim_that_one_is_of(self):
        # The file of the first claim went back for a function that is no criterion and waits. Its designer then
        # writes the second claim's file at the same path, and it is taken. The one that waited is withdrawn:
        # two files cannot stand at one path, and the first claim ends with what its trial said.
        claims = [claim(1, "extra"), claim(2, "extra")]
        files = self.design({"extra": {"1": [[2, "half", 0, "bench_one.py"]], "2": [[1, "ok", 1, "bench_one.py"]]}}, claims, rounds=2)
        kept, = self.measured["files"]
        self.assertEqual((files, [(case["function"], case["claim"]) for case in kept["cases"]], self.measured["claims"]),
                         (["bench_one.py"], [("bench_extra_ok_0_0", "claim-2")], {"claim-1": "slowdown_not_detected"}))

    def test_a_session_that_declines_a_gpu_claim_beside_a_file_for_a_processor_claim_is_taken_at_its_word(self):
        # The texts tell a designer that "no GPU here" is no reason to decline a GPU claim. One that declines all
        # the same is taken at its word, as before: no code judges the sentence. The processor claim's file is
        # tried and taken, the GPU claim ends designer_declined and is asked for no more, and the job's record
        # says so with the designer's sentence.
        from nanolize import execution
        claims = [claim(1, "extra", device="gpu", claimed_gpus=8), claim(2, "extra")]
        said = "The first is a GPU claim; the design workspace has no GPU, so no workload for it could be built and run here."
        files = self.design({"extra": {"1": {"files": [[1, "ok", 1]], "none": said}}}, claims, rounds=2)
        self.assertEqual((files, TRIED, len(self.sessions())), (["bench_extra_ok_r1_0.py"], [[("bench_extra_ok_r1_0.py", "cpu")]], 1))
        self.assertEqual((self.measured["claims"], self.measured["declined"], self.rejected),
                         ({"claim-1": "designer_declined"}, {"extra": said}, []))
        ended = [{**item, **({"reason": self.measured["claims"][item["id"]]} if item["id"] in self.measured["claims"] else {})}
                 for item in claims]
        record, event = execution._performance_designed(self.measured, {}, claims=ended)
        self.assertEqual((record["performance_declined"], record["performance_claims"]),
                         ([{"capability": "extra", "reason": said}],
                          {"claims": 2, "measured": 1, "not_measured": {"claim-1": "designer_declined"}}))
        self.assertIn("Not measured: claim-1 (designer_declined).", event)

    def test_a_file_that_found_no_gpu_closes_its_claim_and_nobody_is_asked_for_it_again(self):
        claims = [claim(1, "extra", device="gpu", claimed_gpus=8), claim(2, "extra")]
        files = self.design({"extra": {"1": [[1, "nogpu", 0], [1, "ok", 1]], "2": [[1, "nogpu", 0]]}}, claims, rounds=2)
        self.assertEqual(TRIED, [[("bench_extra_nogpu_r1_0.py", "gpu"), ("bench_extra_ok_r1_1.py", "cpu")]])
        self.assertEqual((files, self.refusals(), self.measured["claims"]),
                         (["bench_extra_ok_r1_1.py"], [("bench_extra_nogpu_r1_0.py", "no_gpu_available")], {"claim-1": "no_gpu_available"}))
        # No fault of the file and nothing its designer could change: one session, and no "send it again".
        self.assertEqual(len(self.sessions()), 1)
        self.assertEqual(self.rejected[0]["reasons"], ["no_gpu_available", "bench_extra_nogpu_0_0: no_gpu_available: of a claim."])
        self.assertEqual(self.failures, [])
        # What the executor said of the batch goes from the trial's answer into what the design hands back.
        self.assertEqual(self.measured["gpu_not_had"], [{"cause": "queue_limit", "said": "the batch did not start within 1200 s in the queue"}])

    def test_a_function_that_failed_on_the_original_is_no_measurement_of_its_claim(self):
        claims = [claim(1, "extra"), claim(2, "extra")]
        # Its calls were fixed and a run of the original then failed in it: the file is not kept for it. One whose
        # slowed run did not end was timed on the original: it is kept, measured and never decides.
        files = self.design({"extra": {"1": [[1, "origfail", 0], [1, "slowstop", 1]]}}, claims)
        self.assertEqual((files, self.refusals(), self.measured["claims"]),
                         (["bench_extra_slowstop_r1_1.py"], [("bench_extra_origfail_r1_0.py", "no_performance_criterion")],
                          {"claim-1": "original_failed"}))
        kept, = self.measured["files"]
        self.assertEqual([(case["claim"], case["criterion"], case["reason"]) for case in kept["cases"]],
                         [("claim-2", False, "slowed_run_stopped")])

    def test_an_answer_with_too_many_functions_or_a_sentence_for_a_claim_loses_that_file_and_keeps_the_rest(self):
        # Before: the answer's schema refused nine entries, and a claim longer than its id may be, so the whole
        # answer was lost with its test file and its designer read no reason.
        self.design({"extra": {"1": {"files": [[9, "ok", 0]], "test": True}}}, [claim(1, "extra")])
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in self.accepted], self.failures, self.refusals()),
                         (["test_export.py"], [], [("bench_extra_ok_r1_0.py", "too_many_benchmark_functions")]))
        self.design({"extra": {"1": {"files": [[1, "ok", "One training step of the small model, claim 1."]], "test": True}}},
                    [claim(1, "extra")])
        self.assertEqual((len(self.accepted), self.failures, self.refusals()),
                         (1, [], [("bench_extra_ok_r1_0.py", "benchmark_without_claim")]))
        self.assertTrue(self.rejected[0]["reasons"][1].endswith("(claims: function, claim): bench_extra_ok_0_0"))

    def test_a_reviewed_design_takes_the_files_that_wait_before_and_after_the_round_that_follows_a_veto(self):
        # With a reviewer (who accepts): the file that went back is taken before the review reads the files.
        claims = [claim(1, "extra")]
        files = self.design({"extra": {"1": [[2, "half", 0]]}}, claims, rounds=2, reviewer=True)
        self.assertEqual((files, self.rejected, self.measured["claims"]), (["bench_extra_half_r1_0.py"], [], {}))


if __name__ == "__main__":
    unittest.main()
