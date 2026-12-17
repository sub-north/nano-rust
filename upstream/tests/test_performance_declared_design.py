# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The design of a job that measures what the project itself declares (performance scope "declared"):
which capabilities get a session for benchmark files and which claims are not measured, what such a
session is asked and what its answer is refused for (a function without a claim, a count file, the
two devices in one file, the cap), how a GPU claim's file is tried, and what the job freezes: the
contract by claim, also for a project that declares nothing. Scripted runners; no model, no GPU.
Scope "leaves" is tests/test_performance_design.py, which this module shares its fixture with."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_design_calls_performance as calls
import test_execution as jobs
import test_performance_design as fixture
from test_leaf_test_validity import POLICY
from test_performance_declared import claim, saved, settings
from nanolize import check_executor, execution, leaf_test_design, performance
from nanolize.capabilities import plan_capabilities
from nanolize.leaf_test_validity import validate_policy

FOLDER = fixture.FOLDER
# One function on a GPU, in a file of its own.
GPU = fixture.BENCH.split("def bench_one")[0].replace("bench_many", "bench_device").replace("setup_many", "setup_device")
FILES = {"bench_export.py": fixture.BENCH, "bench_gpu.py": GPU, "bench_idle.py": fixture.SHARED, "count_export.py": fixture.COUNT}
RUNNER = """import json, sys
mode, result, log = sys.argv[1:4]
text = sys.stdin.read()
payload = next(json.loads(line) for line in text.splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "for_claims": "for the claims the payload gives" in text,
                             "for_leaf": "write performance files for this leaf" in text,
                             "against_claims": "Judge the file against its claims" in text}) + "\\n")
directory = payload.get("directory", "")
FILES = %(files)r
given = [item["id"] for item in (payload.get("performance") or {}).get("claims", [])]
def bench(name, **claims):
    return {"path": directory + name, "content": FILES[name], "kind": "time",
            "claims": [{"function": function, "claim": claim} for function, claim in claims.items()]}
answer = {
    # Both functions of the file measure the session's first claim.
    "claims": lambda: {"tests": [], "performance": [bench("bench_export.py", bench_many=given[0], bench_one=given[0])]},
    # One function names no claim; one names a claim this session was not given; the entry names none at all.
    "unnamed": lambda: {"tests": [], "performance": [bench("bench_export.py", bench_many=given[0])]},
    "stranger": lambda: {"tests": [], "performance": [bench("bench_export.py", bench_many=given[0], bench_one="claim-9")]},
    "silent": lambda: {"tests": [], "performance": [{"path": directory + "bench_export.py", "content": FILES["bench_export.py"],
                                                     "kind": "time"}]},
    "count": lambda: {"tests": [], "performance": [{"path": directory + "count_export.py", "content": FILES["count_export.py"],
                                                    "kind": "count"}]},
    # The functions of one file name the claim of the processor and the one of the GPU.
    "mixed": lambda: {"tests": [], "performance": [bench("bench_export.py", bench_many=given[0], bench_one=given[1])]},
    # A file for each device.
    "split": lambda: {"tests": [], "performance": [bench("bench_export.py", bench_many=given[0], bench_one=given[0]),
                                                   bench("bench_gpu.py", bench_device=given[1])]},
    # A file whose only function does not notice its capability slowed (the trial below says so); asked again, nothing.
    "idle": lambda: {"tests": [], "performance": [] if payload["feedback"] else [bench("bench_idle.py", bench_idle=given[0])]},
    "none": lambda: {"tests": [], "performance": [], "performance_none": "It needs weights the tree does not hold."},
    "accept": lambda: {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]},
}[mode]()
open(result, "w").write(json.dumps(answer))
""" % {"files": FILES}


def trial(tree, plan, files, chosen, policy, deadline, snapshot=None):
    """The kernel's trial, scripted: every function is a criterion but bench_idle (measured, and it did not
    notice the slowdown) and one of a file named in FAILING (it raises on the original)."""
    TRIED.append([(Path(item["path"]).name, item.get("device"), item["check"].get("gpus")) for item in files])

    def case(function, path):
        base = {"function": function["name"], "measures": function["measures"]}
        if Path(path).name in FAILING:
            return {**base, "criterion": False, "reason": "fails_on_original", "error_type": "RuntimeError"}
        timed = {**base, "calls": 12, "original_seconds": 0.01, "noise_percent": 2.0, "allowed_percent": 20, "widened": False}
        return ({**timed, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                if function["name"] == "bench_idle" else {**timed, "criterion": True, "slowed_percent": 80.0})
    gpu = any(item.get("device") == "gpu" for item in files)
    return {"files": [{**item, "reason": None, "cases": [case(function, item["path"]) for function in item["functions"]]}
                      for item in files],
            "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.5,
            **({"gpu_place": {"kind": "slurm", "node": {"machine": "y", "gpu": ["Model X"]}}} if gpu else {})}


TRIED, FAILING = [], set()


class ClaimTargetsTests(unittest.TestCase):
    PLAN = {"capabilities": [{"id": "app", "parent": None, "files": []}, {"id": "core", "parent": "app", "files": ["core.py"]},
                             {"id": "extra", "parent": "app", "files": ["extra.py"]},
                             {"id": "data", "parent": "app", "files": ["data.json"]},
                             {"id": "spare", "parent": "app", "files": ["spare.py"]},
                             {"id": "gone", "parent": "app", "files": ["gone.py"]}],
            "selection": {"kept": ["app", "core", "extra", "data", "spare"]}, "manifest": {}}

    def test_only_the_capabilities_the_claims_name_are_targets_each_once_and_the_other_claims_say_why_not(self):
        claims = [claim(1, "extra"), claim(2, "core"), claim(3, "extra", device="gpu"), claim(4, "gone"), claim(5, "app"),
                  claim(6, "data"), claim(7, "spare"), claim(8, "nowhere")]
        policy = {"coverage_exemptions": [{"capability": "spare"}]}
        targets, given, unmeasured = leaf_test_design.claim_targets(self.PLAN, policy, claims, True)
        self.assertEqual(targets, ["extra", "core"])  # in the order of the claims; no other leaf gets a session
        self.assertEqual({leaf: [item["id"] for item in items] for leaf, items in given.items()},
                         {"extra": ["claim-1", "claim-3"], "core": ["claim-2"]})
        self.assertEqual(unmeasured, {"claim-4": "capability_not_selected",     # left out of this job
                                      "claim-5": "capability_groups_others",    # a branch of selected leaves: it owns no function to slow
                                      "claim-6": "no_exclusive_source", "claim-7": "exempted",
                                      "claim-8": "capability_not_selected"})
        self.assertTrue(set(unmeasured.values()) <= set(performance.NOT_MEASURED))
        # Where no GPU can be had, a claim that needs one is not measured, and its capability keeps its other claims.
        targets, given, unmeasured = leaf_test_design.claim_targets(self.PLAN, policy, claims, False)
        self.assertEqual((targets, [item["id"] for item in given["extra"]], unmeasured["claim-3"]),
                         (["extra", "core"], ["claim-1"], "no_gpu_available"))
        only = leaf_test_design.claim_targets(self.PLAN, policy, [claim(3, "extra", device="gpu")], False)
        self.assertEqual(only, ([], {}, {"claim-3": "no_gpu_available"}))
        self.assertEqual(leaf_test_design.claim_targets(self.PLAN, policy, [], True), ([], {}, {}))
        # Scope "leaves" is what it was: every selected leaf with source of its own.
        self.assertEqual(leaf_test_design.performance_targets(self.PLAN, policy),
                         (["core", "extra"], {"data": "no_exclusive_source", "spare": "exempted"}))

    def test_the_estimate_counts_the_sessions_of_the_claims_capabilities(self):
        sized = {"checks": 3, "leaves": 4}
        policy = dict(validate_policy({}), budget_seconds=5400)
        estimate = lambda chosen: leaf_test_design.freeze_estimate(None, self.PLAN, policy, sized, performance=chosen)  # noqa: E731
        declared = estimate(settings(claim(1, "extra"), claim(2, "extra"), claim(3, "gone")))
        self.assertEqual((declared["performance_leaves"], declared["performance_claims"]), (1, 2))
        self.assertIn(", and benchmark files for 2 performance claims of the project are written in the sessions of 1 selected "
                      "leaf (a leaf that has its valid tests gets a session for them alone)", leaf_test_design.freeze_note(declared))
        nothing = estimate(settings())
        self.assertEqual((nothing["performance_leaves"], nothing["performance_claims"]), (0, 0))
        self.assertNotIn("erformance", leaf_test_design.freeze_note(nothing))
        # No session and no file more than a job without the setting has.
        self.assertEqual(nothing["model_calls"], estimate(None)["model_calls"])
        leaves = estimate(performance.normalize({"scope": "leaves"}))
        self.assertEqual((leaves["performance_leaves"], "performance_claims" in leaves), (3, False))  # core, extra, spare
        self.assertEqual(leaves, estimate({"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}))  # as before there were scopes
        self.assertGreater(leaves["model_calls"]["leaf_test_design"][1], declared["model_calls"]["leaf_test_design"][0])


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class DeclaredDesignTests(unittest.TestCase):
    runner = fixture.PerformanceDesignTests.runner
    logged = fixture.PerformanceDesignTests.logged

    def setUp(self):
        fixture.PerformanceDesignTests.setUp(self)
        (self.root.parent / "runner.py").write_text(RUNNER)
        TRIED.clear()
        FAILING.clear()
        patcher = patch.object(performance, "trial", trial)  # in the place of the fixture's
        patcher.start()
        self.addCleanup(patcher.stop)
        self.explained = patch.object(performance, "explained", lambda case, chosen, claimed=False: (
            case["function"] + ": " + case["reason"] + (": of a claim." if claimed else ": of a leaf.")))
        self.explained.start()
        self.addCleanup(self.explained.stop)

    def design(self, mode, claims, reviewer=None, rounds=1, **more):
        """A design for ``claims``, all of the capability extra, which has its valid tests. With more
        claims than ``max_benchmarks`` the setting is one a configuration saved before such a list was
        refused holds (test_performance_declared.saved): no owner can hand it in, and a job that is
        resumed still designs with it."""
        chosen = (saved if len(claims) > more.get("max_benchmarks", performance.MAX_BENCHMARKS) else settings)(*claims, **more)
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.measured = {}
        return leaf_test_design.design_tests(
            self.tree, base, plan_capabilities(self.tree, self.manifest, excluded=[]), ["extra"], validate_policy(POLICY),
            leaf_test_design._template(self.template), directory, identity, self.runner(mode), reviewer and self.runner(reviewer),
            rounds, time.time() + 3000, covered=["extra"], performance=chosen, measure=["extra"],
            measured=self.measured, claims={"extra": list(claims)})

    def test_a_session_is_given_its_capabilitys_claims_and_its_benchmarks_name_them(self):
        claims = [claim(1, "extra", run="python tools/benchmark.py --task train", claimed_gpus=8), claim(2, "extra")]
        schemas, run = [], leaf_test_design._run

        def recording(role, tree, prompt, payload, schema, *more):
            schemas.append((role, schema))
            return run(role, tree, prompt, payload, schema, *more)
        with patch.object(leaf_test_design, "_run", recording):
            accepted, rejected, failures, _ = self.design("claims", claims, reviewer="accept")
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        asked, = self.logged("claims")
        # The instructions are those for benchmark files of claims, and the answer's form lets a file name them.
        self.assertEqual((asked["for_claims"], asked["for_leaf"], asked["payload"]["wanted"]), (True, False, "performance"))
        self.assertIs(schemas[0][1], leaf_test_design.CLAIMED_DESIGN_SCHEMA)
        self.assertEqual(asked["payload"]["performance"], {
            "tolerance_percent": 20, "min_seconds": 0.001, "max_seconds": 5.0, "max_benchmarks": 20, "room": 20,
            "claims": [{"id": "claim-1", "source": claims[0]["source"], "kind": "statement", "measures": claims[0]["measures"],
                        "run": "python tools/benchmark.py --task train", "device": "cpu"},  # not the GPUs the project names
                       {"id": "claim-2", "source": claims[1]["source"], "kind": "statement", "measures": claims[1]["measures"],
                        "device": "cpu"}]})
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["device"], [(item["function"], item["claim"], item["criterion"]) for item in entry["cases"]]),
                         (FOLDER + "bench_export.py", "cpu", [("bench_many", "claim-1", True), ("bench_one", "claim-1", True)]))
        # Its check declares what the command for a test file declares (no GPU here), and hides the devices.
        self.assertEqual(("gpus" in entry["check"], entry["check"]["env"]["CUDA_VISIBLE_DEVICES"]), (False, ""))
        # The second claim got no benchmark, and nobody said why.
        self.assertEqual((self.measured["claims"], self.measured["refused"]), ({"claim-2": "no_accepted_file"}, 0))
        # The reviewer is given the file's claims, which function measures which, and judges the file against them.
        review, = self.logged("accept")
        told, = review["payload"]["tests"]
        self.assertTrue(review["against_claims"])
        self.assertEqual(([item["id"] for item in told["claims"]], [(item["name"], item["claim"]) for item in told["measures"]]),
                         (["claim-1"], [("bench_many", "claim-1"), ("bench_one", "claim-1")]))

    def test_a_function_that_names_no_claim_of_its_session_is_refused_with_its_name(self):
        for mode, unnamed in (("unnamed", "bench_one"), ("stranger", "bench_one"), ("silent", "bench_many, bench_one")):
            with self.subTest(mode=mode):
                accepted, (refused,), _, _ = self.design(mode, [claim(1, "extra")])
                self.assertEqual((refused["reasons"][0], refused["performance"]), ("benchmark_without_claim", "time"))
                self.assertTrue(refused["reasons"][1].endswith("(claims: function, claim): " + unnamed), refused["reasons"][1])
                self.assertEqual((self.measured["files"], self.measured["claims"]), ([], {"claim-1": "no_accepted_file"}))
        self.assertEqual(TRIED, [])  # none of them was tried

    def test_a_count_file_is_refused_here_and_accepted_where_the_job_measures_its_leaves(self):
        accepted, (refused,), _, _ = self.design("count", [claim(1, "extra")])
        self.assertEqual((refused["reasons"][0], refused["performance"], self.measured["files"]), ("count_files_not_offered", "count", []))
        self.assertIn("no count file", refused["reasons"][1])
        reasons = leaf_test_design._performance_reasons
        count = {"path": FOLDER + "count_export.py", "content": fixture.COUNT, "kind": "count"}
        self.assertEqual(reasons(count, "extra", self.root, set()), [])  # scope "leaves": no claims are given
        self.assertEqual(reasons(count, "extra", self.root, set(), claims=[])[0], "count_files_not_offered")

    def test_a_file_holds_functions_of_one_device_and_a_gpu_claims_file_is_tried_with_one_gpu(self):
        claims = [claim(1, "extra"), claim(2, "extra", device="gpu", claimed_gpus=8)]
        _, (refused,), _, _ = self.design("mixed", claims)
        self.assertEqual((refused["reasons"][0], TRIED), ("mixed_devices", []))
        self.assertEqual(self.design("split", claims)[1], [])
        # Both files in one trial, each with its device; the GPU claim's check asks for one GPU, the other for
        # what the command for a test file asks (nothing here), and no device is visible to its benchmark.
        self.assertEqual(TRIED, [[("bench_export.py", "cpu", None), ("bench_gpu.py", "gpu", 1)]])
        files = {Path(entry["path"]).name: entry for entry in self.measured["files"]}
        self.assertEqual({name: (entry["device"], entry["check"].get("gpus"), entry["check"].get("env", {}).get("CUDA_VISIBLE_DEVICES"),
                                 sorted({item["claim"] for item in entry["cases"]})) for name, entry in files.items()},
                         {"bench_export.py": ("cpu", None, "", ["claim-1"]), "bench_gpu.py": ("gpu", 1, None, ["claim-2"])})
        self.assertEqual((self.measured["claims"], self.measured["gpu_place"]["node"]["gpu"], self.measured["place"]["kind"]),
                         ({}, ["Model X"], "local"))

    def test_the_job_accepts_as_many_timed_functions_as_its_cap_and_refuses_the_file_beyond_it(self):
        claims = [claim(1, "extra"), claim(2, "extra", device="gpu")]
        kept = lambda: [Path(entry["path"]).name for entry in self.measured["files"]]  # noqa: E731
        # Two functions and then one: with room for three both files stay.
        self.assertEqual(self.design("split", claims, max_benchmarks=3)[1], [])
        self.assertEqual((len(self.measured["files"]), self.measured["refused"]), (2, 0))
        # With room for two, one function is kept for each claim: the first claim's file of two would leave the
        # second without, so it is refused whole, and the second claim's file is taken. Both were tried: the
        # cap counts what is accepted, after the trial.
        _, (refused,), _, _ = self.design("split", claims, max_benchmarks=2)
        self.assertEqual((refused["path"], refused["reasons"]), (FOLDER + "bench_export.py", [
            "beyond_max_benchmarks", "this job accepts at most 2 timed benchmark functions in all and has room for 1 more; "
            "the file holds 2: send one with fewer functions"]))
        self.assertEqual((kept(), self.measured["refused"], self.measured["claims"]),
                         (["bench_gpu.py"], 2, {"claim-1": "beyond_max_benchmarks"}))
        self.assertEqual(TRIED[-1], [("bench_export.py", "cpu", None), ("bench_gpu.py", "gpu", 1)])
        # With room for one, a file of two can never be taken: it is refused before any trial, and the other fits.
        # (Two claims and a cap of one: the setting of a job that was submitted before such a list was refused.)
        _, (refused,), _, _ = self.design("split", claims, max_benchmarks=1)
        self.assertEqual((refused["path"], refused["reasons"][1]), (
            FOLDER + "bench_export.py", "this job accepts at most 1 timed benchmark functions in all and has room for 1 more; "
            "the file holds 2: send one with fewer functions"))
        self.assertEqual((kept(), self.measured["refused"], TRIED[-1]), (["bench_gpu.py"], 2, [("bench_gpu.py", "gpu", 1)]))
        asked = self.logged("split")
        self.assertEqual([(item["payload"]["performance"]["max_benchmarks"], item["payload"]["performance"]["room"]) for item in asked],
                         [(3, 3), (2, 2), (1, 1)])

    def test_a_benchmark_that_was_timed_and_decides_nothing_is_kept_as_a_measurement_of_its_claim(self):
        # In a job that measures its leaves such a file is refused: nothing says that the leaf has to be measured.
        accepted, rejected, _, _ = self.design("idle", [claim(1, "extra")])
        entry, = self.measured["files"]
        self.assertEqual((rejected, [(item["function"], item["claim"], item["criterion"], item["reason"], item["calls"])
                                     for item in entry["cases"]]),
                         ([], [("bench_idle", "claim-1", False, "slowdown_not_detected", 12)]))
        self.assertEqual(self.measured["claims"], {})
        # While a round may follow it goes back once, with what was measured in a claim's words; its designer has
        # nothing better, and the file is kept at the end.
        accepted, rejected, _, _ = self.design("idle", [claim(1, "extra")], rounds=2)
        first, second = self.logged("idle")[-2:]
        self.assertEqual(second["payload"]["feedback"], [{"path": FOLDER + "bench_idle.py", "reasons": [
            "benchmark_not_a_criterion", "bench_idle: slowdown_not_detected: of a claim."]}])
        self.assertEqual((rejected, [entry["path"] for entry in self.measured["files"]], self.measured["claims"]),
                         ([], [FOLDER + "bench_idle.py"], {}))

    def test_a_claim_whose_benchmark_fails_on_the_original_says_so(self):
        FAILING.add("bench_export.py")
        _, (refused,), _, _ = self.design("claims", [claim(1, "extra")])
        self.assertEqual((refused["reasons"][0], self.measured["files"], self.measured["claims"]),
                         ("no_performance_criterion", [], {"claim-1": "fails_on_original"}))
        # A designer who says that nothing can be measured within the limits: the claims of its capability say that.
        self.design("none", [claim(1, "extra"), claim(2, "extra")])
        self.assertEqual((self.measured["claims"], self.measured["declined"]),
                         ({"claim-1": "designer_declined", "claim-2": "designer_declined"},
                          {"extra": "It needs weights the tree does not hold."}))

    def test_a_designer_and_a_reviewer_are_told_that_a_gpu_claim_needs_no_gpu_in_their_session(self):
        # A designer declined the one GPU claim of a project because "the design workspace has no GPU, so no
        # workload for it could be built and run on the original in this session". A session need not have
        # one (no device is hidden from it, but on a scheduler it runs where the job's worker runs): the job
        # tries a GPU file with one GPU in a batch of its own. Nothing told the designer so.
        designer = leaf_test_design._designer_prompt(30, performance=settings(), declared=True)
        for said in (
                "Your session may have no GPU, and needs none.",
                "You write the file of a gpu claim to run on the device, and the job tries it with exactly one GPU in a batch "
                "of its own, whatever number of GPUs the project names; where that trial refuses the file, the next round "
                "says why.",
                # The number the project names keeps no claim out: only code that cannot run with one GPU does.
                "only a workload whose code cannot run with one GPU cannot be measured here.",
                "So where this session has none, write such a file without running it here, and check what the processor "
                "can show: that the file imports, "
                "that setup_<name> builds its inputs and, where the project's code lets the device be chosen, that the same "
                "call runs at a tiny size on the processor, in a scratch file you remove before you answer.",
                "That this session has no GPU, or that the project measured with several, is no reason to decline a gpu claim.",
                # A claim is declined only where no workload of it can be written at all.
                "A claim of which no workload can be written at all within these limits (it needs the network, data or "
                "weights the tree does not hold, or code that cannot run on fewer than several GPUs) gets no benchmark, and a "
                "gpu claim is none of these because this session cannot run it: say why in performance_none",
                "the device the workload runs on where the job measures it (device: cpu or gpu)"):
            self.assertIn(said, designer)
        # The reviewer, whose session may have none either, does not veto such a file for not having been run on one.
        reviewer = leaf_test_design._reviewer_prompt(performance=True, declared=True)
        self.assertIn("A designer's session and yours may have no GPU: a gpu claim's file is written to run on the device "
                      "and was tried by the job with exactly one, so do not veto it because no session ran it on a GPU, or "
                      "because the project's own statement names more GPUs than one.", reviewer)
        # A job that measures its leaves names no device for a workload: what its designers and reviewers read of
        # devices is what every designer and reviewer of test files reads (whether a GPU can be had for a file
        # that asks for one), and the paragraphs on performance files add nothing to it.
        # (A review that holds a performance file is also given the word that names a veto resting on those
        # paragraphs, in the list of such words: that word apart, it begins as every review does.)
        word = ", performance, other."
        measured = leaf_test_design._reviewer_prompt(performance=True)
        self.assertEqual((measured.count(word), leaf_test_design._reviewer_prompt().count(", other.")), (1, 1))
        self.assertNotIn("performance", leaf_test_design._reviewer_prompt())
        for told, plain in ((leaf_test_design._designer_prompt(30, performance=performance.normalize({"scope": "leaves"})),
                             leaf_test_design._designer_prompt(30)),
                            (measured.replace(word, ", other."), leaf_test_design._reviewer_prompt())):
            self.assertTrue(told.startswith(plain))
            self.assertNotIn("GPU", told[len(plain):])

    def test_a_job_that_measures_its_leaves_asks_what_it_asked_before_there_were_scopes(self):
        def asked(chosen):
            self.log.unlink(missing_ok=True)
            (self.root.parent / "runner.py").write_text(fixture.RUNNER)
            with patch.object(performance, "trial", fixture.trial), patch.object(performance, "explained", fixture.explained), \
                    patch.object(leaf_test_design, "_run", side_effect=leaf_test_design._run) as run:
                _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
                tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
                measured = {}
                leaf_test_design.design_tests(
                    tree, base, plan_capabilities(tree, self.manifest, excluded=[]), ["extra"], validate_policy(POLICY),
                    leaf_test_design._template(self.template), directory, identity, self.runner("both"), None, 1,
                    time.time() + 3000, performance=chosen, measure=["extra"], measured=measured)
            prompt, payload, schema = run.call_args_list[0].args[2:5]
            return (prompt, {key: value for key, value in payload.items() if key != "session_seconds"}, schema,
                    [(item["path"], item["kind"], sorted(item)) for item in measured["files"]], sorted(measured))
        before = asked(fixture.SETTINGS)
        self.assertEqual(asked(performance.normalize({"scope": "leaves"})), before)
        self.assertIs(before[2], leaf_test_design.PERFORMANCE_DESIGN_SCHEMA)
        self.assertEqual((sorted(kind for _, kind, _ in before[3]), before[4]),
                         (["count", "time"], ["declined", "files", "leaves", "place", "seconds"]))
        self.assertTrue(all("device" not in keys and "claimed" not in keys for _, _, keys in before[3]))


class FreezeStepTests(unittest.TestCase):
    """execution._freeze_designed_tests in a job of scope "declared", with stand-ins for the designers."""
    setUp = calls.DesignCallsWithPerformanceTests.setUp
    designers = calls.DesignCallsWithPerformanceTests.designers
    drop = calls.DesignCallsWithPerformanceTests.drop
    contract = calls.DesignCallsWithPerformanceTests.contract
    record = calls.DesignCallsWithPerformanceTests.record

    def design(self, claims, files=(), gpus=None, **more):
        """A design call of the job with the owner's ``claims``; ``gpus``: whether a GPU can be had (None: the
        job must not ask); ``stops``: the design ends on an error of a session."""
        self.config["performance"] = settings(*claims)
        available = patch.object(check_executor, "gpus_available", create=True, **(
            {"side_effect": AssertionError("no claim needs a GPU")} if gpus is None else {"return_value": gpus}))
        asked, why, refused, stops = {}, more.pop("why", {}), more.pop("refused", 0), more.pop("stops", False)
        said = {key: more.pop(key) for key in ("unavailable", "gpu_not_had") if key in more}  # what the trials left of errors

        def design(tree, base, plan, targets, policy, template, directory, identity, designer, reviewer=None, **keys):
            asked.update(targets=list(targets), **{key: keys.get(key) for key in ("covered", "performance", "measure", "claims")})
            if stops:
                raise RuntimeError("a designer's session broke")
            if keys.get("measured") is not None:
                keys["measured"].update(files=list(files), declined={}, seconds=1.5, place={"kind": "local", "node": {}},
                                        leaves={}, claims=dict(why), refused=refused, **said)
            return [], [], [], None
        self.designers = lambda files, tests: design  # in the place of the fixture's stand-in
        with available:
            result = calls.DesignCallsWithPerformanceTests.design(self, files, **more)
        self.asked_of = asked
        return result

    def test_only_the_claims_capabilities_get_a_session_and_the_contract_keeps_every_claim(self):
        claims = [claim(1, "extra"), claim(2, "elsewhere"), claim(3, "extra")]
        plan, call = self.design(claims, why={"claim-1": "too_slow", "claim-3": "no_accepted_file"})
        self.assertIs(plan, self.plan)
        # core lacks a test and gets its designer for that; of the two leaves only extra is measured.
        self.assertEqual((self.asked_of["targets"], self.asked_of["measure"], self.asked_of["covered"]),
                         (["core", "extra"], ["extra"], ["extra"]))
        self.assertEqual({leaf: [item["id"] for item in items] for leaf, items in self.asked_of["claims"].items()},
                         {"extra": ["claim-1", "claim-3"]})
        contract = self.contract()
        self.assertEqual((contract["scope"], contract["files"], contract["leaves"], contract["summary"]["claims"]),
                         ("declared", [], {}, 3))
        self.assertEqual([(row["id"], row["status"], row["reason"]) for row in contract["claims"]], [
            ("claim-1", "not_measured", "too_slow"), ("claim-2", "not_measured", "capability_not_selected"),
            ("claim-3", "not_measured", "no_accepted_file")])
        said = " ".join(self.events)
        self.assertIn("1 of the project's 3 performance claims get no benchmark and are reported as not measured: "
                      "1 capability_not_selected.", said)
        self.assertIn(" Benchmark files are designed for 2 performance claims of the project, in the sessions of 1 selected leaves.", said)
        self.assertIn(" Accepted 0 benchmark files with 0 criteria for 0 of the project's 3 performance claims; 0 performance "
                      "files rejected. Not measured: claim-1 (too_slow), claim-2 (capability_not_selected), claim-3 "
                      "(no_accepted_file).", said)
        self.assertEqual(self.record()["performance_claims"], {"claims": 3, "measured": 0, "not_measured": {
            "claim-1": "too_slow", "claim-2": "capability_not_selected", "claim-3": "no_accepted_file"}})
        self.assertNotIn("performance_not_designed", self.record())

    def test_each_claim_goes_into_the_contract_with_its_way_and_one_that_names_a_command_gets_no_session(self):
        from test_performance_ways import command_row
        claims = [claim(1, "extra"), claim(2, "elsewhere"), claim(3, "core", command="speed"),
                  claim(4, "elsewhere", command="speed"), claim(5, "extra", command="unsteady")]
        frozen = {"rows": [command_row("speed", criteria=(True, True)), command_row("unsteady", criteria=(False,))], "place": None}
        with patch.object(execution, "_frozen_commands", return_value=frozen):
            self.design(claims, why={"claim-1": "too_slow"})
        # Only the claim a designer is to measure is given to a session: extra's own, and none of core's.
        self.assertEqual((self.asked_of["measure"], {leaf: [item["id"] for item in items]
                                                     for leaf, items in self.asked_of["claims"].items()}),
                         (["extra"], {"extra": ["claim-1"]}))
        contract = self.contract()
        self.assertEqual([(row["id"], row["way"], row["status"], row.get("reason"), row.get("benchmarks")) for row in contract["claims"]], [
            ("claim-1", "designed", "not_measured", "too_slow", None),
            ("claim-2", "none", "not_measured", "capability_not_selected", None),
            # The command's numbers are the claim's benchmarks, also where its capability is none of the selection.
            ("claim-3", "command", "measured", None, ["perf-1", "perf-2"]),
            ("claim-4", "command", "measured", None, ["perf-1", "perf-2"]),
            ("claim-5", "command", "measured", "command_without_criterion", ["perf-3"])])
        self.assertEqual((contract["summary"]["claims"], contract["summary"]["claims_measured"]), (5, 3))
        said = " ".join(self.events)
        # What gets no benchmark is counted without the claims a command measures, and so is what was not measured.
        self.assertIn("1 of the project's 5 performance claims get no benchmark and are reported as not measured: "
                      "1 capability_not_selected.", said)
        # The sentence of the accepted files counts the claims those files measure (none here) and says the claims
        # a command measures apart. Before, it read "Accepted 0 benchmark files with 0 criteria for 3 of the
        # project's 5 performance claims": the three were the command's.
        self.assertIn(" Accepted 0 benchmark files with 0 criteria for 0 of the project's 5 performance claims; 3 more are "
                      "measured by the project's own benchmark commands; 0 performance files rejected. Not measured: "
                      "claim-1 (too_slow), claim-2 (capability_not_selected).", said)
        self.assertEqual(self.record()["performance_claims"], {"claims": 5, "measured": 3, "not_measured": {
            "claim-1": "too_slow", "claim-2": "capability_not_selected"}})

    def test_the_sentence_counts_the_claims_its_files_measure_and_says_a_commands_claims_apart(self):
        # Both ways in one job: a designed benchmark for one claim, the project's command for another.
        from test_performance_ways import command_row
        path = "tests/nanolize_contracts/extra/bench_run.py"
        (self.base / path).parent.mkdir(parents=True)
        (self.base / path).write_text("def bench_run():\n    pass\n")
        files = [{"path": path, "kind": "time", "capability": "extra", "content": "def bench_run():\n    pass\n", "device": "cpu",
                  "check": {"name": "performance-extra-1", "argv": [sys.executable, "-B", path], "compare": "exit"},
                  "cases": [{"function": "bench_run", "measures": "One run.", "criterion": True, "calls": 5, "claim": "claim-1"}]}]
        claims = [claim(1, "extra"), claim(2, "core", command="speed"), claim(3, "elsewhere"), claim(4, "core", command="broken")]
        frozen = {"rows": [command_row("speed", criteria=(True,)), command_row("broken", status="not_measured", reason="command_failed")],
                  "place": None}
        with patch.object(execution, "_frozen_commands", return_value=frozen):
            self.design(claims, files)
        self.assertEqual([(row["id"], row["way"], row["status"]) for row in self.contract()["claims"]], [
            ("claim-1", "designed", "measured"), ("claim-2", "command", "measured"), ("claim-3", "none", "not_measured"),
            ("claim-4", "command", "not_measured")])
        # Before, the sentence read "Accepted 1 benchmark files with 1 criteria for 2 of the project's 4 performance
        # claims": the second of the two is the command's, and no file of the design measures it. A claim whose
        # command did not run on the original is counted with neither.
        self.assertIn(" Accepted 1 benchmark files with 1 criteria for 1 of the project's 4 performance claims; 1 more is "
                      "measured by the project's own benchmark commands; 0 performance files rejected. Not measured: "
                      "claim-3 (capability_not_selected), claim-4 (command_not_measured).", " ".join(self.events))
        # The record counts every measured claim, whichever way: unchanged.
        self.assertEqual(self.record()["performance_claims"], {"claims": 4, "measured": 2, "not_measured": {
            "claim-3": "capability_not_selected", "claim-4": "command_not_measured"}})

    def test_a_gpu_claim_is_measured_only_where_a_gpu_can_be_had_and_the_job_goes_on_without(self):
        claims = [claim(1, "extra"), claim(2, "core", device="gpu", claimed_gpus=8)]
        self.design(claims, gpus=False)
        self.assertEqual((self.asked_of["measure"], sorted(self.asked_of["claims"])), (["extra"], ["extra"]))
        ended = {row["id"]: row for row in self.contract()["claims"]}
        self.assertEqual((ended["claim-2"]["status"], ended["claim-2"]["reason"], ended["claim-2"]["claimed_gpus"]),
                         ("not_measured", "no_gpu_available", 8))
        self.assertIn("1 no_gpu_available", " ".join(self.events))
        (self.base / performance.CONTRACT).unlink()
        self.design(claims, gpus=True)
        self.assertEqual(self.asked_of["measure"], ["extra", "core"])
        # A job without a claim that needs one asks nothing about GPUs (the stand-in would raise).
        (self.base / performance.CONTRACT).unlink()
        self.design([claim(1, "extra")])

    def test_accepted_benchmark_files_are_frozen_by_claim_and_go_with_a_design_that_is_dropped(self):
        path = "tests/nanolize_contracts/extra/bench_train.py"
        (self.base / path).parent.mkdir(parents=True)
        (self.base / path).write_text("def bench_train():\n    pass\n")
        files = [{"path": path, "kind": "time", "capability": "extra", "content": "def bench_train():\n    pass\n", "device": "gpu",
                  "check": {"name": "performance-extra-1", "argv": [sys.executable, "-B", path], "compare": "exit", "gpus": 1},
                  "cases": [{"function": "bench_train", "measures": "One training step.", "criterion": True, "calls": 5,
                             "claim": "claim-1"}]}]
        claims = [claim(1, "extra", device="gpu", claimed_gpus=8), claim(2, "extra")]
        designed, call = self.design(claims, files, gpus=True, why={"claim-2": "designer_declined"}, refused=2)
        self.assertEqual(designed["git_head"], "1" * 40)
        contract = self.contract()
        self.assertEqual([(row["id"], row["status"], row.get("benchmarks"), row.get("reason")) for row in contract["claims"]],
                         [("claim-1", "measured", ["perf-1"], None), ("claim-2", "not_measured", None, "designer_declined")])
        self.assertEqual((contract["files"][0]["device"], contract["files"][0]["check"]["gpus"], contract["summary"]["beyond_max_benchmarks"]),
                         ("gpu", 1, 2))
        self.assertEqual(self.record()["performance"], [{"path": path, "capability": "extra", "kind": "time",
                                                         "check": "performance-extra-1", "functions": 1, "criteria": 1,
                                                         "device": "gpu", "claims": ["claim-1"]}])
        self.assertEqual(self.record()["performance_claims"], {"claims": 2, "measured": 1, "not_measured": {
            "claim-2": "designer_declined"}, "beyond_max_benchmarks": 2})
        self.assertIn(" Accepted 1 benchmark files with 1 criteria for 1 of the project's 2 performance claims; 0 performance "
                      "files rejected. 2 benchmark functions were refused because the job has its most timed functions. "
                      "Not measured: claim-2 (designer_declined).", " ".join(self.events))
        # The original changes under the capture that follows: the files go, and no claim has a benchmark any more.
        self.drop()
        contract = self.contract()
        self.assertEqual((contract["scope"], contract["files"], contract["original_git_head"]), ("declared", [], self.plan["git_head"]))
        self.assertEqual([(row["id"], row["status"], row["reason"]) for row in contract["claims"]],
                         [("claim-1", "not_measured", "no_accepted_file"), ("claim-2", "not_measured", "designer_declined")])
        self.assertEqual(contract["summary"]["beyond_max_benchmarks"], 2)

    def test_a_project_that_declares_nothing_gets_no_session_for_performance_and_a_contract_that_says_so(self):
        plan, call = self.design([])
        # core lacks a test: its designer runs, asked for no performance file. extra, which has its tests, gets none.
        self.assertEqual((self.asked_of["targets"], self.asked_of["measure"], self.asked_of["claims"]), (["core"], [], {}))
        contract = self.contract()
        self.assertEqual((contract["scope"], contract["claims"], contract["files"], contract["leaves"]), ("declared", [], [], {}))
        self.assertTrue(performance.nothing_declared(contract))
        self.assertEqual(self.events[0], "The project declares no performance (the owner's performance setting lists no claim), "
                         "so no benchmark is designed and no candidate is measured. The job's result will say that no performance "
                         "was declared: that is neither passed nor a gap.")
        self.assertNotIn("Benchmark files are designed", " ".join(self.events))
        self.assertEqual(self.record()["performance_claims"], {"claims": 0, "measured": 0, "not_measured": {}})
        # A job whose leaves all have their tests has nothing to design at all: the contract is written all the same.
        (self.base / performance.CONTRACT).unlink()
        self.baseline = {"leaf_coverage": {"missing": [], "valid": ["core", "extra"], "exempted": [], "why_missing": {}}}
        plan, call = self.design([])
        self.assertEqual((call["reason"], self.asked_of, performance.nothing_declared(self.contract())), ("no_target", {}, True))

    def test_however_the_design_step_ends_the_contract_gives_each_claim_the_reason_the_event_gave(self):
        # One claim is owed a session; one names a capability outside the selection; one needs a GPU where none
        # can be had. Before: the step wrote no contract on these ways out, and the job's result read
        # design_not_run for all three, against the event.
        claims = [claim(1, "extra"), claim(2, "elsewhere"), claim(3, "core", device="gpu")]
        policy, plan = self.config["check_validation"], json.dumps(self.plan)
        ways = {"design_off": lambda: self.config.update(check_validation={**policy, "design": False}),
                "no_knowledge": lambda: self.plan["manifest"].pop("knowledge"),
                "no_test_template": lambda: (self.config.update(check_validation={**policy, "test_template": None}),
                                             self.plan["manifest"]["checks"][0].update(argv=["make", "test"])),
                "no_runner": lambda: self.config.update(runner_argv=["claude"]),
                "design_stopped": lambda: None}
        for reason, arrange in ways.items():
            with self.subTest(reason):
                self.config.update(check_validation=policy, runner_argv=["codex"])
                self.plan = json.loads(plan)
                for name in (performance.CONTRACT, "designed-tests.json"):
                    (self.base / name).unlink(missing_ok=True)
                arrange()
                _, call = self.design(claims, gpus=False, stops=reason == "design_stopped")
                self.assertEqual(call["reason"], reason)
                contract = self.contract()
                self.assertEqual([(row["id"], row["status"], row["reason"]) for row in contract["claims"]], [
                    ("claim-1", "not_measured", "design_not_run"), ("claim-2", "not_measured", "capability_not_selected"),
                    ("claim-3", "not_measured", "no_gpu_available")])
                self.assertIn("2 of the project's 3 performance claims get no benchmark and are reported as not measured: "
                              "1 capability_not_selected, 1 no_gpu_available.", self.events)
                # The job's result reads the same, and nothing of it is a benchmark that was compared.
                self.assertEqual([(row["id"], row["status"], row["reason"], "compared" in row)
                                  for row in performance.claim_results(contract, [])],
                                 [("claim-1", "not_measured", "design_not_run", False),
                                  ("claim-2", "not_measured", "capability_not_selected", False),
                                  ("claim-3", "not_measured", "no_gpu_available", False)])
                # A claim is owed a session: the contract says that the design of its benchmark did not end.
                self.assertTrue(performance.undesigned(contract))
                self.assertFalse(performance.nothing_declared(contract))
        # With no claim owed a session, the contract of such a way out is the job's last word on its claims.
        (self.base / performance.CONTRACT).unlink()
        _, call = self.design(claims[1:], gpus=False, stops=True)
        self.assertEqual((call["reason"], performance.undesigned(self.contract())), ("design_stopped", False))
        self.assertEqual([row["reason"] for row in self.contract()["claims"]], ["capability_not_selected", "no_gpu_available"])

    def test_a_design_call_after_one_that_did_not_end_writes_the_benchmark_files_and_says_nothing_twice(self):
        claims = [claim(1, "extra"), claim(2, "elsewhere")]
        self.config["runner_argv"] = ["claude"]  # the designers have no runner: the call ends before a session
        _, call = self.design(claims)
        said = "1 of the project's 2 performance claims get no benchmark and are reported as not measured: 1 capability_not_selected."
        self.assertEqual((call["reason"], self.asked_of, self.events.count(said)), ("no_runner", {}, 1))
        self.assertTrue(performance.undesigned(self.contract()))
        # The next call is still the one that designs the benchmark files, and the contract is the design's.
        self.config["runner_argv"] = ["codex"]
        self.design(claims, why={"claim-1": "designer_declined"})
        self.assertEqual((self.asked_of["measure"], sorted(self.asked_of["claims"])), (["extra"], ["extra"]))
        contract = self.contract()
        self.assertEqual(([(row["id"], row["reason"]) for row in contract["claims"]], "designed" in contract),
                         ([("claim-1", "designer_declined"), ("claim-2", "capability_not_selected")], False))
        self.assertNotIn(said, self.events)  # said once in a job
        # A call after that one writes no benchmark file and leaves the contract as it is.
        written = (self.base / performance.CONTRACT).read_bytes()
        self.design(claims)
        self.assertEqual((self.asked_of["measure"], self.asked_of["claims"], (self.base / performance.CONTRACT).read_bytes()),
                         (None, None, written))
        self.assertNotIn("erformance", " ".join(self.events))

    def test_a_project_that_declares_nothing_is_told_so_once_in_a_job(self):
        said = "The project declares no performance (the owner's performance setting lists no claim)"
        self.config["runner_argv"] = ["claude"]
        _, call = self.design([])
        self.assertEqual((call["reason"], [text.startswith(said) for text in self.events]), ("no_runner", [True, False]))
        contract = self.contract()
        self.assertEqual((performance.nothing_declared(contract), performance.undesigned(contract)), (True, False))
        written = (self.base / performance.CONTRACT).read_bytes()
        # Before: every call of a job that had no contract yet said it again.
        self.config["runner_argv"] = ["codex"]
        self.design([])
        self.assertEqual((self.asked_of["targets"], [text for text in self.events if "erformance" in text]), (["core"], []))
        self.assertEqual((self.base / performance.CONTRACT).read_bytes(), written)

    def test_the_record_and_the_event_give_a_claim_the_reason_its_contract_gives(self):
        path = "tests/nanolize_contracts/extra/bench_train.py"
        (self.base / path).parent.mkdir(parents=True)
        (self.base / path).write_text("def bench_train():\n    pass\n\n\ndef bench_load():\n    pass\n")
        # A file kept for its first function; the second, of another claim, raised on the original.
        files = [{"path": path, "kind": "time", "capability": "extra", "content": (self.base / path).read_text(), "device": "cpu",
                  "check": {"name": "performance-extra-1", "argv": [sys.executable, "-B", path], "compare": "exit"},
                  "cases": [{"function": "bench_train", "measures": "One training step.", "criterion": True, "calls": 5,
                             "claim": "claim-1"},
                            {"function": "bench_load", "measures": "Loading the weights.", "criterion": False,
                             "reason": "fails_on_original", "error_type": "RuntimeError", "claim": "claim-2"}]}]
        claims = [claim(1, "extra"), claim(2, "extra"), claim(3, "extra")]
        self.design(claims, files, why={"claim-3": "designer_declined"})
        rows = lambda: {row["id"]: row.get("reason") for row in self.contract()["claims"] if row["status"] == "not_measured"}  # noqa: E731
        # Before: the record and the event said no_accepted_file for the second claim, a file of which was accepted.
        self.assertEqual(rows(), {"claim-2": "fails_on_original", "claim-3": "designer_declined"})
        self.assertEqual(self.record()["performance_claims"], {"claims": 3, "measured": 1, "not_measured": rows()})
        self.assertIn(" Accepted 1 benchmark files with 1 criteria for 1 of the project's 3 performance claims; 0 performance "
                      "files rejected. Not measured: claim-2 (fails_on_original), claim-3 (designer_declined).", " ".join(self.events))
        # The capture drops the design: no claim has a benchmark, and the record no longer counts one as measured.
        self.drop()
        self.assertEqual(rows(), {"claim-1": "no_accepted_file", "claim-2": "no_accepted_file", "claim-3": "designer_declined"})
        record = self.record()
        self.assertEqual((record["performance_claims"], record["performance_dropped"], "performance" in record),
                         ({"claims": 3, "measured": 0, "not_measured": rows()}, 1, False))

    def test_the_record_keeps_what_was_said_of_a_trial_that_could_not_run_and_of_a_gpu_that_was_not_had(self):
        claims = [claim(1, "extra"), claim(2, "extra", device="gpu")]
        lost = [{"type": "CheckExecutorUnavailable", "message": "the batch's process on the node ended without a result "
                 "(see batches/b1/batch.log)"}]
        not_had = [{"cause": "measurement_not_sent", "said": "the measurement was not sent: it asks for 90 minutes, and "
                    "partition gpu_short lets a job run 60"}]
        self.design(claims, gpus=True, why={"claim-1": "trial_unavailable", "claim-2": "no_gpu_available"},
                    unavailable=lost, gpu_not_had=not_had)
        record = self.record()
        # Before: a claim read trial_unavailable or no_gpu_available, and what the error or the executor had said
        # was kept nowhere. A partition whose time limit is too short reads apart from a queue that gave no GPU.
        self.assertEqual((record["performance_trials_unavailable"], record["performance_gpu_not_had"]), (lost, not_had))
        self.assertIn(" 1 trials of benchmark files could not run (CheckExecutorUnavailable); designed-tests.json keeps what "
                      "was said. Not measured: claim-1 (trial_unavailable), claim-2 (no_gpu_available).", " ".join(self.events))
        # The event names the kind alone: the words may name a path.
        self.assertNotIn("batch.log", " ".join(self.events))
        # A design whose trials all ran keeps neither key and says nothing of it.
        (self.base / performance.CONTRACT).unlink()
        (self.base / "designed-tests.json").unlink()
        self.design(claims, gpus=True, why={"claim-1": "no_accepted_file", "claim-2": "no_accepted_file"})
        self.assertFalse({"performance_trials_unavailable", "performance_gpu_not_had"} & set(self.record()))
        self.assertNotIn("could not run", " ".join(self.events))

    def test_a_contract_file_that_cannot_be_read_is_not_written_over_by_a_later_design_call(self):
        # Such a file is a contract the job has (a comparison says of it that it cannot be read): it is none
        # that was written before a design ended, so the call designs no benchmark file and leaves it.
        (self.base / performance.CONTRACT).write_text("{")
        self.assertFalse(calls.execution._undesigned(self.base))
        self.design([claim(1, "extra")])
        self.assertEqual((self.asked_of["measure"], self.asked_of["claims"], (self.base / performance.CONTRACT).read_text()),
                         (None, None, "{"))
        self.assertNotIn("erformance", " ".join(self.events))

    def test_a_job_that_measures_its_leaves_freezes_what_it_froze_before_and_says_its_scope(self):
        def frozen(chosen):
            (self.base / performance.CONTRACT).unlink(missing_ok=True)
            (self.base / "designed-tests.json").unlink(missing_ok=True)
            self.config["performance"] = chosen
            calls.DesignCallsWithPerformanceTests.design(self)
            asked = {key: value for key, value in self.asked[-1].items() if key != "directory"}  # each call has its own
            return self.contract(), self.record()["calls"][0] if "calls" in self.record() else self.record(), self.events, asked
        before = frozen({"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2})
        chosen = frozen(performance.normalize({"scope": "leaves"}))
        self.assertEqual(chosen[0], {**before[0], "scope": "leaves"})
        self.assertNotIn("scope", before[0])
        self.assertEqual(chosen[1:3], before[1:3])
        self.assertEqual({key: value for key, value in chosen[3].items() if key != "performance"},
                         {key: value for key, value in before[3].items() if key != "performance"})
        self.assertEqual(before[3]["measure"], ["core", "extra"])


SESSION = [sys.executable, "-c", "pass"]  # stands where the designers' runner is named; nothing here calls it
STARTS_PYTHON = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
NO_INTERPRETER = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"]}


class SubmitTests(unittest.TestCase):
    """What a review and a Submit ask of the designers' setup: only of a job whose designers are asked for a
    benchmark. The fixture's selection keeps the capability core and leaves out extra; its manifest has no
    knowledge library and its job's runner is no codex."""
    setUp = jobs.ExecutionTests.setUp
    git = jobs.ExecutionTests.git
    write_runner = jobs.ExecutionTests.write_runner
    controller = jobs.ExecutionTests.controller
    selection = jobs.ExecutionTests.selection
    private = jobs.ExecutionTests.private
    direct_job = jobs.ExecutionTests.direct_job
    # Every setup a job without the option is submitted with, each lacking what the designers of benchmarks need:
    # no runner for them; no command for a designed file; a command that starts no interpreter; no knowledge library
    # (the fixture's manifest has none in any of them); the design off; no leaf test validation at all.
    SETUPS = ({"test_template": STARTS_PYTHON}, {"runner_argv": SESSION}, {"runner_argv": SESSION, "test_template": NO_INTERPRETER},
              {"runner_argv": SESSION, "test_template": STARTS_PYTHON}, {"design": False}, None, False)

    def stated(self, number, capability, **more):
        """A claim whose quoted words the fixture's repository holds."""
        return {**claim(number, capability, **more), "source": {"file": "core.py", "line": 1, "quote": "def read(config, key, default)"}}

    def submit(self, key, policy, **options):
        return self.direct_job(self.controller(check_validation=policy, **options), key)

    def test_a_job_whose_project_declares_nothing_is_submitted_wherever_a_job_without_the_option_is(self):
        for number, policy in enumerate(self.SETUPS):
            with self.subTest(policy=policy):
                plain, _ = self.submit("plain-%d" % number, policy)
                job, config = self.submit("on-%d" % number, policy, performance=True)
                self.assertEqual((plain["status"], job["status"]), ("queued", "queued"))
                self.assertEqual((config["performance"]["scope"], config["performance"]["claims"]), ("declared", []))

    def test_a_job_with_a_claim_that_can_be_measured_needs_what_its_designers_need(self):
        refusals = ("have no runner", "nothing says how to run one designed file", "does not start a Python interpreter",
                    "the manifest has no knowledge library")
        # A claim of the processor, and one that needs a GPU: whether a GPU can be had is known only when the job runs.
        for claimed in (self.stated(1, "core"), self.stated(1, "core", device="gpu", claimed_gpus=8)):
            for number, (policy, said) in enumerate(zip(self.SETUPS, refusals)):
                with self.subTest(device=claimed["device"], policy=policy), self.assertRaisesRegex(
                        ValueError, "^Performance acceptance is on, and .*" + said + ".*, or turn performance off$"):
                    self.submit("claimed-%d" % number, policy, performance={"claims": [claimed]})
        self.assertEqual(list(self.state.glob("jobs/*")), [])
        # And the review of such a job is not started with the design off, as before.
        for policy in self.SETUPS[4:]:
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "^performance needs the leaf test design"):
                self.controller(check_validation=policy, performance={"claims": [self.stated(1, "core")]})

    def test_a_job_none_of_whose_claims_can_carry_a_benchmark_is_not_refused_for_what_its_designers_lack(self):
        # extra is left out of the selection, and app is no leaf: no designer is asked for a benchmark, whatever
        # the designers have. The job then says of each claim why it was not measured, and delivers with that gap.
        claims = [self.stated(1, "extra"), self.stated(2, "app", device="gpu")]
        for number, policy in enumerate(self.SETUPS[:4]):
            with self.subTest(policy=policy):
                job, config = self.submit("unmeasurable-%d" % number, policy, performance={"claims": claims})
                self.assertEqual((job["status"], [item["id"] for item in config["performance"]["claims"]]),
                                 ("queued", ["claim-1", "claim-2"]))
        # One claim that can be measured beside them brings the designers' needs back.
        with self.assertRaisesRegex(ValueError, "^Performance acceptance is on, and .*have no runner"):
            self.submit("one-measurable", self.SETUPS[0], performance={"claims": [*claims, self.stated(3, "core")]})
        # A job that measures its leaves is held to the designers' needs whatever its leaves are, as it was.
        with self.assertRaisesRegex(ValueError, "^Performance acceptance is on, and .*have no runner"):
            self.submit("leaves", self.SETUPS[0], performance={"scope": "leaves"})

    def test_a_saved_job_with_more_claims_than_its_cap_is_read_as_it_was_saved(self):
        # A list of claims longer than the cap is refused where a review starts. A job that was submitted before
        # such a list was refused keeps one in its saved configuration, and nothing checks the setting again:
        # the job stays its owner's to read and control, and its design serves the claims in the owner's order
        # (test_performance_declared_rounds).
        asked = {"claims": [self.stated(1, "extra"), self.stated(2, "app", device="gpu")], "max_benchmarks": 1}
        with self.assertRaisesRegex(ValueError, r"2 claims are more than max_claims \(1\)"):
            self.controller(check_validation=self.SETUPS[0], performance=asked)
        self.assertEqual(list(self.state.glob("jobs/*")), [])
        taken = performance.normalize  # the setting as it was read then: the cap was no bound of the list

        def before(value):
            return {**taken({**value, "max_benchmarks": performance.MOST_BENCHMARKS}), "max_benchmarks": value["max_benchmarks"]}
        with patch.object(performance, "normalize", before):
            job, config = self.submit("before", self.SETUPS[0], performance=asked)
        self.assertEqual((job["status"], config["performance"]["max_benchmarks"], len(config["performance"]["claims"])),
                         ("queued", 1, 2))
        with patch.object(performance, "normalize", side_effect=AssertionError("the saved setting was checked again")):
            loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
            self.assertEqual((loaded.status(job["job_id"])["status"], loaded._config["performance"]),
                             ("queued", config["performance"]))
            self.assertEqual(loaded.cancel(job["job_id"])["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
