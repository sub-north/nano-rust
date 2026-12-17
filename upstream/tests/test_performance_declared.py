# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job that measures what the project itself declares (performance scope "declared"): the contract
and a comparison's record by claim, the files of the two devices in batches of their own, a GPU
file's check, its clock and the runner's wait for the device, and what a job makes of a project that
declares no performance: ``not_declared``, which is neither passed nor a gap, and no measurement
anybody waits for. The design that writes the files is tests/test_performance_declared_design.py.
No model and no GPU: the runs' reports and the device are given."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_evidence as records
import test_performance_measure as measure
from nanolize import benchmark_runner, check_executor, performance, performance_evidence as evidence
from nanolize.job_tools import acceptance
from nanolize.strategies import advice

NUMBERS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}


def claim(number, capability="core", device="cpu", **more):
    """A claim as the owner's setting keeps it (performance_claims)."""
    return {"id": "claim-%d" % number, "source": {"file": "README.md", "line": 20 + number,
                                                   "quote": "It trains much faster, claim %d" % number},
            "kind": "statement", "measures": "One training step of the small model, claim %d." % number,
            "capability": capability, "device": device, **more}


def settings(*claims, **more):
    """The owner's setting with ``claims`` (a claim may carry the ``reason`` a job gives it: no part of the setting)."""
    return performance.normalize({"claims": [{key: value for key, value in item.items() if key != "reason"}
                                             for item in claims], **more})


def saved(*claims, max_benchmarks, **more):
    """The setting as a configuration holds it that was saved before a list of claims longer than its
    cap was refused (performance.normalize): what the setting gave then. A job that is resumed, and a
    design in it, are still given such a list; no owner can hand one in any more."""
    return {**settings(*claims, **more), "max_benchmarks": max_benchmarks}


def on(*claims, **more):
    return {"performance": settings(*claims, **more)}


UNDECLARED = on()                     # performance acceptance on, and the project declares nothing
LEAVES = {"performance": NUMBERS}     # a configuration saved before a setting had a scope
PLAN = {"selection": {"kept": ["core", "extra"]}, "manifest": {"checks": []}}
CHECK = {"name": "performance-core-1", "argv": [sys.executable, "-B", "bench.py"], "timeout": 60}
# What only the owner's pages may show of a claim: its quoted words, its file and its sentence.
OWNERS = ("It trains much faster", "README.md", "One training step")


def case(function, claim_id, criterion=True, calls=12, **more):
    return {"function": function, "measures": "Running %s once." % function, "criterion": criterion, "claim": claim_id,
            **({"calls": calls} if calls else {}), **more}


def timed_file(path, capability, cases, device="cpu"):
    return {"path": path, "kind": "time", "capability": capability, "check": {**CHECK, **({"gpus": 1} if device == "gpu" else {})},
            "device": device, "run_seconds": 2.0, "cases": cases}


class Tree:
    """A directory that holds the files a contract names (build_contract reads their digests)."""
    def __init__(self, test, *paths):
        temporary = tempfile.TemporaryDirectory()
        test.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for path in paths:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text("def bench_a():\n    pass\n")


class ScopeTests(unittest.TestCase):
    def test_a_saved_setting_may_hold_more_claims_than_its_cap_which_no_owner_can_hand_in(self):
        claims = [claim(1), claim(2)]
        with self.assertRaisesRegex(ValueError, r"2 claims are more than max_claims \(1\)"):
            settings(*claims, max_benchmarks=1)
        kept = saved(*claims, max_benchmarks=1)
        self.assertEqual((kept["max_benchmarks"], [item["id"] for item in kept["claims"]], kept["scope"]),
                         (1, ["claim-1", "claim-2"], "declared"))
        # What reads a job's configuration reads such a setting as any other: nothing checks it again.
        config = {"performance": kept}
        self.assertEqual((performance.settings(config), performance.scope(config), len(performance.claims(config)),
                          performance.held(config)), (kept, "declared", 2, True))

    def test_a_job_whose_project_declares_nothing_is_undeclared_and_every_other_job_is_not(self):
        self.assertTrue(performance.undeclared(UNDECLARED))
        for config in ({}, {"performance": None}, LEAVES, on(claim(1)), {"performance": performance.normalize({"scope": "leaves"})},
                       # Under "leaves" the claims are not kept, and the leaves are measured whatever the project says.
                       {"performance": performance.normalize({"scope": "leaves", "claims": [claim(1)]})}):
            with self.subTest(config=config):
                self.assertFalse(performance.undeclared(config))
        self.assertEqual(performance.numbers(settings(claim(1), tolerance_percent=35)),
                         {"tolerance_percent": 35, "repetitions": 5, "max_repairs": 2})

    def test_a_gpu_claims_file_asks_for_one_gpu_and_a_cpu_claims_file_sees_none(self):
        template = {"argv": ["python", "-m", "pytest", "{test_file}"], "env": {"A": "1"}, "timeout": 60, "inputs": ["data"]}
        made = lambda device, base=template: performance.benchmark_check(base, ["python"], "performance-core-1", "core", "b.py", device)  # noqa: E731
        self.assertEqual(made("gpu")["gpus"], 1)
        # A file of the processor declares no GPU of its own: the command for one designed test file, which the
        # template is, can declare none in any job (the owner's is refused with one, and one taken from a
        # retained check keeps its command, environment and time limit alone). What its batch asks the
        # scheduler for is the executor's rule for such a measurement.
        self.assertNotIn("gpus", made("cpu"))
        from nanolize.leaf_test_validity import validate_policy
        with self.assertRaisesRegex(ValueError, "test_template needs argv"):
            validate_policy({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}"], "gpus": 2}})
        greedy = {**template, "env": {"A": "1", "CUDA_VISIBLE_DEVICES": "0,1"}}  # a command that names devices itself
        self.assertEqual((made("gpu", greedy)["gpus"], "gpus" in made("cpu", greedy)), (1, False))
        # What keeps a workload of the processor off a GPU is its environment: no device is visible to its
        # process, whatever the allocation holds and whatever the template's environment says.
        self.assertEqual((made("cpu")["env"], made("cpu", greedy)["env"]),
                         ({"A": "1", "CUDA_VISIBLE_DEVICES": ""}, {"A": "1", "CUDA_VISIBLE_DEVICES": ""}))
        self.assertEqual(made("cpu", {key: value for key, value in template.items() if key != "env"})["env"],
                         {"CUDA_VISIBLE_DEVICES": ""})
        from nanolize import runtime_guard
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3"}):  # what a scheduler gave the allocation
            self.assertEqual(runtime_guard.check_environment(made("cpu", greedy))["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(runtime_guard.check_environment(made("gpu"))["CUDA_VISIBLE_DEVICES"], "3")
        # A GPU file's environment is the template's: the device it was given is the one it sees.
        self.assertEqual((made("gpu")["env"], made("gpu", greedy)["env"]), (template["env"], greedy["env"]))
        self.assertEqual(template["env"], {"A": "1"})  # the template itself is not changed
        # Scope "leaves" names no device: the check is the template's, as it always was.
        self.assertEqual(("gpus" in made(None, greedy), made(None, greedy)["env"]), (False, greedy["env"]))
        self.assertEqual(made(None), performance.benchmark_check(template, ["python"], "performance-core-1", "core", "b.py"))
        self.assertEqual({key: value for key, value in made("gpu").items() if key != "gpus"}, made(None))


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tree = Tree(self, "t/bench_a.py", "t/bench_g.py", "t/bench_idle.py", "t/bench_bad.py")

    def contract(self, files, claims, **more):
        return performance.build_contract(self.tree.root, settings(*claims), "0" * 40, {"kind": "local", "node": {}}, files, {},
                                          3.0, scope="declared", claims=claims, **more)

    def test_the_contract_lists_every_claim_as_it_ended(self):
        claims = [claim(1), claim(2, device="gpu", claimed_gpus=8), claim(3), claim(4), {**claim(5, "left_out"), "reason": "capability_not_selected"},
                  {**claim(6, device="gpu"), "reason": "no_gpu_available"}, claim(7), {**claim(8), "reason": "something else"}]
        files = [timed_file("t/bench_a.py", "core", [case("bench_a", "claim-1"), case("bench_b", "claim-1", False, reason="too_noisy")]),
                 timed_file("t/bench_g.py", "core", [case("bench_g", "claim-2")], device="gpu"),
                 # Timed on the original, and a slowdown of its capability did not show in it.
                 timed_file("t/bench_idle.py", "core", [case("bench_idle", "claim-3", False, reason="slowdown_not_detected")]),
                 # In an accepted file, and it could not be timed at all.
                 timed_file("t/bench_bad.py", "core", [case("bench_bad", "claim-4", False, calls=None, reason="fails_on_original"),
                                                      case("bench_ok", "claim-1")])]
        contract = self.contract(files, claims, gpu_place={"kind": "slurm", "node": {"gpu": ["Model X"]}}, refused=3)
        self.assertEqual(performance._checked(contract), contract)
        self.assertEqual((contract["scope"], contract["max_benchmarks"], contract["gpu_place"]["node"]["gpu"]),
                         ("declared", 20, ["Model X"]))
        self.assertEqual(contract["settings"], {**NUMBERS, "slowdown_factor": 1.0})  # the numbers: no claim, no scope
        self.assertEqual([(item["path"], item["device"]) for item in contract["files"]],
                         [("t/bench_a.py", "cpu"), ("t/bench_g.py", "gpu"), ("t/bench_idle.py", "cpu"), ("t/bench_bad.py", "cpu")])
        self.assertEqual([entry["claim"] for item in contract["files"] for entry in item["cases"]],
                         ["claim-1", "claim-1", "claim-2", "claim-3", "claim-4", "claim-1"])
        ended = {row["id"]: row for row in contract["claims"]}
        self.assertEqual([row["id"] for row in contract["claims"]], [item["id"] for item in claims])  # the owner's order
        self.assertEqual({name: (row["status"], row.get("benchmarks"), row.get("criteria"), row.get("reason")) for name, row in ended.items()}, {
            "claim-1": ("measured", ["perf-1", "perf-2", "perf-6"], 2, None),
            "claim-2": ("measured", ["perf-3"], 1, None),
            "claim-3": ("measured", ["perf-4"], 0, "slowdown_not_detected"),   # measured, and never decides
            "claim-4": ("not_measured", None, None, "fails_on_original"),       # the trial's own reason
            "claim-5": ("not_measured", None, None, "capability_not_selected"),
            "claim-6": ("not_measured", None, None, "no_gpu_available"),
            "claim-7": ("not_measured", None, None, "no_accepted_file"),        # nobody said why
            "claim-8": ("not_measured", None, None, "no_accepted_file")})       # a reason outside the closed list
        self.assertTrue(all(row["reason"] in performance.NOT_MEASURED for row in ended.values() if "reason" in row))
        # What the owner said of a claim stays with it; the GPUs the project named are kept, not used.
        self.assertEqual((ended["claim-2"]["device"], ended["claim-2"]["claimed_gpus"], ended["claim-2"]["source"]),
                         ("gpu", 8, claims[1]["source"]))
        self.assertEqual({key: contract["summary"][key] for key in ("claims", "claims_measured", "beyond_max_benchmarks",
                                                                    "benchmarks", "criteria")},
                         {"claims": 8, "claims_measured": 3, "beyond_max_benchmarks": 3, "benchmarks": 6, "criteria": 3})

    def test_a_claim_reported_as_measured_always_has_a_benchmark_of_the_contract(self):
        contract = self.contract([timed_file("t/bench_a.py", "core", [case("bench_a", "claim-1")])], [claim(1), claim(2)])
        for broken in ({**contract["claims"][1], "status": "measured"},                          # measured, and no benchmark
                       {**contract["claims"][1], "status": "measured", "benchmarks": []},
                       {**contract["claims"][1], "status": "measured", "benchmarks": ["perf-9"]},  # one the contract has not
                       {**contract["claims"][1], "status": "passed"}, {**contract["claims"][1], "id": "claim-1"}, "claim-2"):
            with self.subTest(broken=broken), self.assertRaisesRegex(ValueError, "a claim of the contract"):
                performance._checked({**contract, "claims": [contract["claims"][0], broken]})
        for key, value, said in (("scope", "everything", "a scope that is none"), ("claims", {}, "a claim of the contract")):
            with self.assertRaisesRegex(ValueError, said):
                performance._checked({**contract, key: value})
        with self.assertRaisesRegex(ValueError, "a device that is none"):
            performance._checked({**contract, "files": [{**contract["files"][0], "device": "tpu"}]})

    def test_a_job_of_scope_leaves_and_one_from_before_there_were_scopes_keep_the_contract_they_had(self):
        leaf = {"path": "t/bench_a.py", "kind": "time", "capability": "core", "check": CHECK, "run_seconds": 2.0,
                "cases": [{"function": "bench_a", "measures": "Running it once.", "criterion": True, "calls": 12}]}
        before = performance.build_contract(self.tree.root, NUMBERS, "0" * 40, None, [leaf], {"extra": "no_accepted_file"}, 3.0)
        self.assertEqual(sorted(before), ["files", "leaves", "original_git_head", "place", "schema_version", "settings",
                                          "summary", "validation_seconds"])
        self.assertEqual(sorted(before["summary"]), ["benchmarks", "criteria", "leaves", "leaves_without_criteria",
                                                     "not_criteria", "widened"])
        self.assertEqual((sorted(before["files"][0]), sorted(before["files"][0]["cases"][0])),
                         (["capability", "cases", "check", "kind", "path", "run_seconds", "sha256"],
                          ["calls", "criterion", "function", "id", "measures"]))
        # A job whose owner chose "leaves": the same contract, and it says the scope.
        chosen = performance.build_contract(self.tree.root, performance.normalize({"scope": "leaves"}), "0" * 40, None, [leaf],
                                            {"extra": "no_accepted_file"}, 3.0, scope="leaves")
        self.assertEqual(chosen, {**before, "scope": "leaves"})
        self.assertFalse(performance.nothing_declared(before) or performance.nothing_declared(chosen))

    def test_a_project_that_declares_nothing_freezes_a_contract_that_says_so(self):
        nothing = self.contract([], [])
        self.assertEqual((nothing["scope"], nothing["claims"], nothing["files"], nothing["summary"]["claims"]), ("declared", [], [], 0))
        self.assertTrue(performance.nothing_declared(nothing))
        performance.write_contract(self.tree.root, nothing)
        self.assertEqual(performance.contract(self.tree.root), nothing)
        # Claims that all ended without a benchmark are another thing: the project declares performance.
        self.assertFalse(performance.nothing_declared(self.contract([], [{**claim(1), "reason": "no_gpu_available"}])))

    def test_a_function_that_failed_on_the_original_was_not_timed_there_whatever_its_number_of_calls(self):
        timed = performance.timed_on_original
        self.assertEqual([timed({"calls": 12, **more}) for more in ({}, {"reason": "slowdown_not_detected"}, {"reason": "too_noisy"},
                                                                {"reason": "fails_when_slowed"}, {"reason": "slowed_run_stopped"},
                                                                {"reason": "original_failed"}, {"reason": "runtime_audit"})],
                         [True, True, True, True, True, False, False])
        self.assertFalse(timed({"reason": "fails_on_original"}))  # never called a fixed number of times
        claims = [claim(1), claim(2), claim(3)]
        contract = self.contract([
            timed_file("t/bench_a.py", "core", [case("bench_a", "claim-1", False, reason="original_failed"), case("bench_ok", "claim-3")]),
            timed_file("t/bench_idle.py", "core", [case("bench_idle", "claim-2", False, reason="fails_when_slowed")])], claims)
        self.assertEqual([(row["id"], row["status"], row.get("benchmarks"), row.get("criteria"), row.get("reason"))
                          for row in contract["claims"]], [
            ("claim-1", "not_measured", None, None, "original_failed"),      # a run of the original failed in it
            ("claim-2", "measured", ["perf-3"], 0, "fails_when_slowed"),      # timed on the original; no criterion
            ("claim-3", "measured", ["perf-2"], 1, None)])

    def test_a_contract_written_before_the_design_ended_says_so_until_a_design_ends(self):
        claims = [claim(1), {**claim(2, "left_out"), "reason": "capability_not_selected"}]
        owed = [{**claims[0], "reason": "design_not_run"}, claims[1]]
        early = self.contract([], owed, designed=False)
        self.assertEqual((early["designed"], performance.undesigned(early), performance._checked(early) is early), (False, True, True))
        self.assertEqual([(row["id"], row["status"], row["reason"]) for row in early["claims"]],
                         [("claim-1", "not_measured", "design_not_run"), ("claim-2", "not_measured", "capability_not_selected")])
        ended = self.contract([timed_file("t/bench_a.py", "core", [case("bench_a", "claim-1")])], claims)
        self.assertEqual(("designed" in ended, performance.undesigned(ended), performance.undesigned(None)), (False, False, False))
        with self.assertRaisesRegex(ValueError, "says of its design"):
            performance._checked({**ended, "designed": True})
        # For the job's own word such a contract is none: nothing can be measured against it, and a comparison
        # says that it did not run and why. Before, it answered no_criteria, which says that benchmarks were
        # designed and none became a criterion, of a job whose design had made nothing.
        self.assertEqual([performance.unusable(contract) for contract in (None, early, ended)], ["no_contract", "design_not_run", None])
        with patch.object(performance, "_batch", side_effect=AssertionError("nothing is measured")):
            record = performance.compare(on(*claims), PLAN, early, original={"root": self.tree.root, "commit": "0" * 40},
                                         candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 60)
        self.assertEqual(record, performance.not_evaluated("design_not_run"))
        # What the result then says: not measured, with that reason, and each claim with its own.
        shown = evidence.public(on(*claims), PLAN, record, early)
        self.assertEqual((shown["status"], shown["reason"], [(row["id"], row["status"], row["reason"]) for row in shown["claims"]]),
                         ("not_measured", "design_not_run", [("claim-1", "not_measured", "design_not_run"),
                                                             ("claim-2", "not_measured", "capability_not_selected")]))
        self.assertEqual(evidence.gap_words(evidence.gap_detail(on(*claims), record)),
                         "performance not measured: the design of the job's benchmarks did not run to its end")


class CompareTests(unittest.TestCase):
    """performance.compare on a contract of scope "declared", with the batches' findings given."""
    def setUp(self):
        self.tree = Tree(self, "t/bench_a.py", "t/bench_g.py", "t/bench_idle.py")
        self.claims = [claim(1), claim(2, device="gpu", claimed_gpus=8), claim(3), {**claim(4, device="gpu"), "reason": "no_gpu_available"}]
        self.contract = performance.build_contract(
            self.tree.root, settings(*self.claims), "0" * 40, {"kind": "local", "node": {}},
            [timed_file("t/bench_a.py", "core", [case("bench_a", "claim-1"), case("bench_b", "claim-1")]),
             timed_file("t/bench_g.py", "core", [case("bench_g", "claim-2")], device="gpu"),
             timed_file("t/bench_idle.py", "core", [case("bench_idle", "claim-3", False, reason="slowdown_not_detected")])],
            {}, 3.0, scope="declared", claims=self.claims)

    def compare(self, findings, contract=None, config=None):
        """The record of one comparison; ``findings``: function -> the ratio its candidate ran at (1.0: as
        fast as the original), or a status the kernel gives a function it could not time."""
        batches = []

        def batch(root, original, third, files, sources, chosen, deadline, calibrate, snapshot):
            batches.append([(item["path"], item.get("device"), item["check"].get("gpus")) for item in files])
            found = {}
            for item in files:
                cases = {}
                for name in item["functions"]:
                    ratio = findings[name]
                    if isinstance(ratio, str):
                        cases[name] = {"status": ratio, "calls": 12}
                        continue
                    rounds = [(1.0, 1.0, ratio)] * 3
                    cases[name] = {"status": "measured", "calls": 12, "first": {
                        **performance.decided(rounds, rounds, 20), "seconds": {"original": 1.0, "original_again": 1.0, "candidate": ratio},
                        "samples": {arm: [1.0] * 3 for arm in performance.ARMS}}}
                found[item["path"]] = {"reason": None, "run_seconds": 1.0, "cases": cases}
            gpu = performance._on_gpu(files)
            return found, {"kind": "slurm" if gpu else "local", "node": {"machine": "x", **({"gpu": ["Model X"]} if gpu else {})}}, None

        with patch.object(performance, "_batch", batch):
            record = performance.compare(config or on(*self.claims), PLAN, contract or self.contract,
                                         original={"root": self.tree.root, "commit": "0" * 40},
                                         candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
        return record, batches

    def test_the_two_devices_are_measured_in_batches_of_their_own_and_only_one_asks_for_a_gpu(self):
        record, batches = self.compare({"bench_a": 1.0, "bench_b": 1.05, "bench_g": 1.0, "bench_idle": 1.0})
        self.assertEqual(batches, [[("t/bench_a.py", None, None), ("t/bench_idle.py", None, None)], [("t/bench_g.py", "gpu", 1)]])
        self.assertEqual((record["status"], record["place"]["kind"], record["gpu_place"]["kind"], record["gpu_place"]["node"]["gpu"]),
                         ("passed", "local", "slurm", ["Model X"]))
        self.assertEqual([(item["id"], item["claim"], item["device"], item["status"]) for item in record["benchmarks"]], [
            ("perf-1", "claim-1", "cpu", "passed"), ("perf-2", "claim-1", "cpu", "passed"), ("perf-3", "claim-2", "gpu", "passed"),
            ("perf-4", "claim-3", "cpu", "measured")])

    def test_the_record_lists_every_claim_with_the_worst_of_its_criteria(self):
        record, _ = self.compare({"bench_a": 1.0, "bench_b": 1.6, "bench_g": "error", "bench_idle": 1.9})
        rows = {row["id"]: row for row in record["claims"]}
        self.assertEqual(record["status"], "failed")
        self.assertEqual({name: (row["status"], row["device"], row["gpus"], row.get("claimed_gpus"), row.get("outcome"), row.get("reason"))
                          for name, row in rows.items()}, {
            "claim-1": ("measured", "cpu", 0, None, "slower", None),                    # one of its two criteria ran slower
            "claim-2": ("measured", "gpu", 1, 8, "error", None),                        # one GPU, whatever the project named
            "claim-3": ("measured", "cpu", 0, None, None, "slowdown_not_detected"),     # no criterion: no outcome, however slow
            "claim-4": ("not_measured", "gpu", 0, None, None, "no_gpu_available")})
        self.assertEqual((rows["claim-1"]["benchmarks"], rows["claim-1"]["criteria"], rows["claim-3"]["criteria"]),
                         (["perf-1", "perf-2"], 2, 0))
        self.assertEqual(rows["claim-1"]["source"], self.claims[0]["source"])
        self.assertNotIn("benchmarks", rows["claim-4"])
        # The worst a claim's criteria showed: a failure before what could not be decided before a pass.
        for found, outcome in (({"bench_a": 1.0, "bench_b": 1.0}, "passed"), ({"bench_a": "original_failed", "bench_b": 1.0}, "inconclusive"),
                               ({"bench_a": "timed_out", "bench_b": 1.6}, "timed_out"), ({"bench_a": "error", "bench_b": "timed_out"}, "error")):
            record, _ = self.compare({"bench_g": 1.0, "bench_idle": 1.0, **found})
            self.assertEqual(record["claims"][0]["outcome"], outcome, found)

    def test_a_gpu_batch_that_found_no_gpu_decides_nothing_and_passes_nothing(self):
        def batch(root, original, third, files, sources, chosen, deadline, calibrate, snapshot):
            if performance._on_gpu(files):
                return {}, {"kind": "local", "node": {"gpu": []}}, "no_gpu_available"
            return {item["path"]: {"reason": None, "cases": {}} for item in files}, {"kind": "local", "node": {}}, None
        with patch.object(performance, "_batch", batch):
            record = performance.compare(on(*self.claims), PLAN, self.contract, original={"root": self.tree.root, "commit": "0" * 40},
                                         candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
        gpu, = [item for item in record["benchmarks"] if item["device"] == "gpu"]
        self.assertEqual((gpu["status"], gpu["reason"], record["status"]), ("inconclusive", "no_gpu_available", "inconclusive"))
        # The claim's benchmark is frozen, and this comparison did not measure the candidate against it: no GPU is
        # counted for a batch that ran nothing, and the row says why.
        first, second = record["claims"][:2]
        self.assertEqual((second["status"], second["compared"], second["gpus"], second["uncompared"], "outcome" in second),
                         ("measured", False, 0, "no_gpu_available", False))
        self.assertEqual((first["compared"], first["gpus"], "uncompared" in first), (True, 0, False))

    def test_a_gpu_batch_that_cannot_be_had_is_no_error_and_what_the_processor_measured_stands(self):
        asked = []

        def batch(root, original, third, files, sources, chosen, deadline, calibrate, snapshot):
            asked.append("gpu" if performance._on_gpu(files) else "cpu")
            if performance._on_gpu(files):
                raise check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                                 cause=check_executor.QUEUE_LIMIT)
            rounds = [(1.0, 1.0, 1.0)] * 3
            measured = {"status": "measured", "calls": 12, "first": {
                **performance.decided(rounds, rounds, 20), "seconds": {arm: 1.0 for arm in performance.ARMS},
                "samples": {arm: [1.0] * 3 for arm in performance.ARMS}}}
            return ({item["path"]: {"reason": None, "cases": {name: measured for name in item["functions"]}} for item in files},
                    {"kind": "slurm", "node": {"machine": "x"}}, None)
        with patch.object(performance, "_batch", batch):
            record = performance.compare(on(*self.claims), PLAN, self.contract, original={"root": self.tree.root, "commit": "0" * 40},
                                         candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
        self.assertEqual(asked, ["cpu", "gpu"])
        self.assertEqual([(item["id"], item["status"], item.get("reason")) for item in record["benchmarks"] if item["criterion"]],
                         [("perf-1", "passed", None), ("perf-2", "passed", None), ("perf-3", "inconclusive", "no_gpu_available")])
        self.assertEqual((record["status"], record["place"]["kind"], "gpu_place" in record), ("inconclusive", "slurm", False))
        self.assertEqual([(row["id"], row.get("compared"), row["gpus"], row.get("uncompared")) for row in record["claims"]], [
            ("claim-1", True, 0, None), ("claim-2", False, 0, "no_gpu_available"), ("claim-3", True, 0, None),
            ("claim-4", None, 0, None)])
        # The same error of the batch of the processor is the job's own place that cannot be used: it leaves as it did.
        def unusable(*arguments):
            raise check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                             cause=check_executor.QUEUE_LIMIT)
        with patch.object(performance, "_batch", unusable), self.assertRaises(check_executor.CheckExecutorUnavailable):
            performance.compare(on(*self.claims), PLAN, self.contract, original={"root": self.tree.root, "commit": "0" * 40},
                                candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)

    def test_only_a_gpu_batch_that_the_scheduler_gave_no_gpu_reads_no_gpu_available(self):
        # Before: every error of the place of the GPU batch read "no GPU could be had", also one of a batch
        # that had its GPU: whatever the measurement raised on its node arrives as no_result, and a fault of
        # the measuring path then closed the claim for good with a sentence that says nothing was wrong.
        # The errors as the executor makes them. "No GPU" is one of a batch that did not start, with a cause:
        executor = check_executor
        not_had = {
            executor.REFUSED: executor._NotStarted("the batch could not be submitted: invalid qos", cause=executor.REFUSED),
            executor.QUEUE_LIMIT: executor._NotStarted("the batch did not start within 1200 s in the queue", cause=executor.QUEUE_LIMIT),
            executor.NOT_SENT: executor._NotStarted("the measurement was not sent: it needs 41 minutes, and partition gpu lets "
                                                    "a job run 30", cause=executor.NOT_SENT),
            executor.UNANSWERED: executor._Unanswered("the batch could not be submitted: timed out", absent=True),
            executor.SEVERAL_JOBS: executor._Unanswered("the scheduler shows 2 jobs of the batch's name", cause=executor.SEVERAL_JOBS),
            "silent at the submission": executor._Unanswered("the scheduler did not answer when it was asked for the batch",
                                                             cause=executor.SCHEDULER_SILENT),
            "no GPU on this machine": executor.NoGpuHere("this machine has none")}
        # A batch that started, or may have: it had, or may have had, its GPU. The scheduler's silence while a
        # batch waited or ran is of this kind (before, the cause was read whole, also for a batch that ran).
        had = {
            executor.NO_RESULT: executor.CheckExecutorUnavailable("the batch's process ended without a result (see batch.log)",
                                                                  cause=executor.NO_RESULT),
            executor.RAN_OUT: executor._RanOut("the batch ran out of the time it asked for"),
            executor.ALLOCATION_ENDED: executor.CheckExecutorUnavailable("the allocation ended while the batch ran",
                                                                         cause=executor.ALLOCATION_ENDED),
            # Ended by the scheduler for its memory: it ran, with whatever it had asked for.
            executor.OUT_OF_MEMORY: executor.SlurmExecutor._held_too_much(32768, "b1", (1,)),
            "silent while the batch ran": executor.CheckExecutorUnavailable("the scheduler stopped answering while the batch ran",
                                                                            cause=executor.SCHEDULER_SILENT),
            "no cause": executor.CheckExecutorUnavailable("the batch could not be written"),
            "not submitted, in words the executor does not know": executor._NotStarted("the batch could not be submitted: ?")}
        # Every cause the executor knows is among them: a new one has to be put on a side.
        self.assertEqual({error.cause for error in (*not_had.values(), *had.values())} - {None}, set(executor.CAUSES))
        self.assertEqual(([performance.gpu_not_had(error) for error in not_had.values()],
                          [performance.gpu_not_had(error) for error in had.values()]), ([True] * 7, [False] * 7))
        rounds = [(1.0, 1.0, 1.0)] * 3
        measured = {"status": "measured", "calls": 12, "first": {
            **performance.decided(rounds, rounds, 20), "seconds": {arm: 1.0 for arm in performance.ARMS},
            "samples": {arm: [1.0] * 3 for arm in performance.ARMS}}}

        def compared(error):
            def batch(root, original, third, files, sources, chosen, deadline, calibrate, snapshot):
                if performance._on_gpu(files) and error is not None:
                    raise error
                return ({item["path"]: {"reason": None, "cases": {name: measured for name in item["functions"]}} for item in files},
                        {"kind": "slurm", "node": {"machine": "x"}}, None)
            with patch.object(performance, "_batch", batch):
                return performance.compare(on(*self.claims), PLAN, self.contract, original={"root": self.tree.root, "commit": "0" * 40},
                                           candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
        for name, error in not_had.items():
            with self.subTest(name):
                record = compared(error)
                self.assertEqual([(item["status"], item.get("reason")) for item in record["benchmarks"] if item["criterion"]],
                                 [("passed", None), ("passed", None), ("inconclusive", "no_gpu_available")])
                # What the executor said is kept in the record: a partition that lets no job run long enough for
                # the measurement reads apart from a queue that gave no GPU.
                self.assertEqual(record["gpu_not_had"], {"cause": error.cause, "said": str(error)})
        self.assertNotIn("gpu_not_had", compared(None))
        # The executor's sentence is kept to its first 500 characters: it may carry what a scheduler printed.
        wordy = executor._NotStarted("the batch could not be submitted: " + "x" * 600, cause=executor.REFUSED)
        self.assertEqual(compared(wordy)["gpu_not_had"]["said"], str(wordy)[:500])
        # Any other failure of the GPU batch leaves as the same failure of the processor's batch does, with its
        # words: the comparison makes no record that would say what was not found out.
        for name, error in had.items():
            with self.subTest(name), self.assertRaises(executor.CheckExecutorUnavailable) as raised:
                compared(error)
            self.assertIs(raised.exception, error)
        # An error that is none of the place's passes too, as it did.
        with self.assertRaises(ZeroDivisionError):
            compared(ZeroDivisionError("a fault of the measurement where it runs in this process"))

    def test_a_slowdown_an_earlier_gpu_request_found_stays_in_the_record_when_a_later_one_is_given_no_gpu(self):
        # Two GPU files that the partition lets no job run long enough for together: each is asked for alone.
        # The first is measured, slower than allowed; the second request is not started in its time in the
        # queue. Before: that error left with what the first request had found, both benchmarks read "no GPU
        # could be had", and the record was inconclusive and named no place for a batch that had run.
        tree = Tree(self, "t/bench_g.py", "t/bench_h.py")
        claims = [claim(1, device="gpu"), claim(2, device="gpu")]
        contract = performance.build_contract(
            tree.root, settings(*claims), "0" * 40, {"kind": "local", "node": {}},
            [timed_file("t/bench_g.py", "core", [case("bench_g", "claim-1")], device="gpu"),
             timed_file("t/bench_h.py", "core", [case("bench_h", "claim-2")], device="gpu")], {}, 3.0, scope="declared", claims=claims)
        rounds = [(1.0, 1.0, 1.6)] * 3
        slower = {"status": "measured", "calls": 12, "first": {
            **performance.decided(rounds, rounds, 20), "seconds": {"original": 1.0, "original_again": 1.0, "candidate": 1.6},
            "samples": {arm: [1.0] * 3 for arm in performance.ARMS}}}
        sent = []

        class Remote:
            def batch_seconds(self, seconds):
                return seconds + 600

            def call(self, function, seconds, **request):
                names = [item["path"] for item in request["files"]]
                if len(names) > 1:
                    raise check_executor._NotStarted("the measurement was not sent: it needs 41 minutes, and partition gpu lets a "
                                                     "job run 30", cause=check_executor.NOT_SENT)
                sent.append(names)
                if names == ["t/bench_h.py"]:
                    raise check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                                     cause=check_executor.QUEUE_LIMIT)
                return {"node": {"machine": "g"}, "reason": None,
                        "files": {names[0]: {"reason": None, "run_seconds": 1.0, "cases": {"bench_g": slower}}}}
        with patch.object(check_executor, "remote", lambda: Remote()):
            record = performance.compare(on(*claims), PLAN, contract, original={"root": tree.root, "commit": "0" * 40},
                                         candidate={"root": tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
        self.assertEqual(sent, [["t/bench_g.py"], ["t/bench_h.py"]])
        self.assertEqual([(item["function"], item["status"], item.get("reason")) for item in record["benchmarks"]],
                         [("bench_g", "slower", None), ("bench_h", "inconclusive", "no_gpu_available")])
        self.assertEqual((record["status"], record["gpu_place"], record["gpu_not_had"]), (
            "failed", {"kind": "slurm", "node": {"machine": "g"}},
            {"cause": "queue_limit", "said": "the batch did not start within 1200 s in the queue"}))
        self.assertEqual([(row["id"], row["compared"], row["gpus"], row.get("outcome"), row.get("uncompared")) for row in record["claims"]],
                         [("claim-1", True, 1, "slower", None), ("claim-2", False, 0, None, "no_gpu_available")])

    def test_a_changed_contract_file_ends_the_measurement_and_is_what_the_record_says(self):
        def batches(reasons):
            asked = []

            def batch(root, original, third, files, sources, chosen, deadline, calibrate, snapshot):
                asked.append("gpu" if performance._on_gpu(files) else "cpu")
                return {}, {"kind": "local", "node": {}}, reasons[asked[-1]]
            with patch.object(performance, "_batch", batch):
                record = performance.compare(on(*self.claims), PLAN, self.contract, original={"root": self.tree.root, "commit": "0" * 40},
                                             candidate={"root": self.tree.root, "commit": "1" * 40}, deadline=time.time() + 600)
            return asked, record["status"], record.get("reason")
        # In the first batch: no batch for the GPU files is sent for a record that says nothing.
        self.assertEqual(batches({"cpu": "contract_files_changed"}), (["cpu"], "not_evaluated", "contract_files_changed"))
        # In the second, after the first could export nothing: not evaluated, not inconclusive.
        self.assertEqual(batches({"cpu": "export_unavailable", "gpu": "contract_files_changed"}),
                         (["cpu", "gpu"], "not_evaluated", "contract_files_changed"))
        self.assertEqual(batches({"cpu": "export_unavailable", "gpu": None})[1], "inconclusive")

    def test_a_contract_without_a_claim_measures_nothing_and_says_not_declared(self):
        nothing = performance.build_contract(self.tree.root, settings(), "0" * 40, None, [], {}, 0.0, scope="declared", claims=[])
        record, batches = self.compare({}, contract=nothing, config=UNDECLARED)
        self.assertEqual((record["status"], record["benchmarks"], record["claims"], batches, record["duration_seconds"]),
                         ("not_declared", [], [], [], 0.0))
        self.assertNotIn("place", record)

    def test_claims_without_any_criterion_are_no_criteria_as_ever_and_the_record_still_names_them(self):
        only = performance.build_contract(
            self.tree.root, settings(claim(3)), "0" * 40, None,
            [timed_file("t/bench_idle.py", "core", [case("bench_idle", "claim-3", False, reason="slowdown_not_detected")])],
            {}, 1.0, scope="declared", claims=[claim(3), {**claim(4), "reason": "designer_declined"}])
        record, batches = self.compare({}, contract=only)
        self.assertEqual((record["status"], batches, record["benchmarks"]), ("no_criteria", [], []))
        self.assertEqual([(row["id"], row["status"], row.get("reason"), "outcome" in row) for row in record["claims"]],
                         [("claim-3", "measured", "slowdown_not_detected", False), ("claim-4", "not_measured", "designer_declined", False)])

    def test_a_contract_frozen_before_there_were_claims_is_compared_as_it_was(self):
        old = {key: value for key, value in self.contract.items() if key not in ("scope", "claims", "max_benchmarks")}
        old["files"] = [{key: value for key, value in item.items() if key != "device"} | {
            "cases": [{key: value for key, value in entry.items() if key != "claim"} for entry in item["cases"]]}
            for item in old["files"] if item["path"] != "t/bench_g.py"]
        old["summary"] = {key: value for key, value in old["summary"].items() if "claims" not in key and "beyond" not in key}
        record, batches = self.compare({"bench_a": 1.0, "bench_b": 1.0, "bench_idle": 1.0}, contract=old, config=LEAVES)
        self.assertEqual((record["status"], len(batches)), ("passed", 1))
        self.assertTrue(all(device is None and gpus is None for _, device, gpus in batches[0]))
        self.assertFalse({"claims", "gpu_place"} & set(record))
        self.assertFalse(any({"claim", "device"} & set(item) for item in record["benchmarks"]))


class DeviceTests(unittest.TestCase):
    def test_a_gpu_file_is_never_judged_by_the_processor_clock(self):
        held_up = [(1.0, 1.0, 1.5), (1.0, 3.5, 5.0), (4.0, 1.0, 1.5), (1.0, 1.0, 0.4), (1.0, 0.3, 1.5)]
        steady = [(1.0, 1.0, 1.5)] * 5
        self.assertEqual(performance.decided(held_up, steady, 20)["clock"], "processor")  # a file of the processor
        found = performance.decided(held_up, steady, 20, True)
        self.assertEqual((found["clock"], found["widened"], performance.within(found)), ("wall", True, "too_noisy"))
        self.assertEqual(found["clocks"]["processor"]["noise_percent"], 0.0)  # kept in the record, and it did not decide
        self.assertFalse(performance.settled(held_up, steady, 20, True))
        # The same through one file's measurement, where the runner is told that the device has to be waited for.
        script = measure.Script({"bench_a": {"original": [1.0, 1.0, 4.0, 1.0, 1.0], "original_again": [1.0, 3.5, 1.0, 1.0, 0.3],
                                             "candidate": [1.5, 5.0, 1.5, 0.4, 1.5]}},
                                processor={"bench_a": measure.flat(candidate=1.5)})

        def measured(device):
            script.runs.clear()
            with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
                return performance._time_file(measure.ARMS, measure.CHECK, ["bench_a"], {"bench_a": 4}, NUMBERS, 3600, 60, False,
                                              {"bench_a"}, False, device=device)["cases"]["bench_a"]["first"]
        self.assertEqual(measured("gpu")["clock"], "wall")
        self.assertTrue(all(options == {"calls": {"bench_a": 4}, "only": ["bench_a"], "device": "gpu"} for _, options, _ in script.runs))
        for device in ("cpu", None):
            self.assertEqual(measured(device)["clock"], "processor")
            self.assertTrue(all("device" not in options for _, options, _ in script.runs))  # run as it always was

    def test_the_calibrating_run_of_a_gpu_file_waits_for_the_device_too(self):
        script = measure.Script({"bench_a": measure.flat()}, calibration={"bench_a": {"name": "bench_a", "calls": 4}})
        with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
            performance._time_file(measure.ARMS, measure.CHECK, ["bench_a"], {}, NUMBERS, 3600, 60, True, set(), False, device="gpu")
        self.assertEqual(script.runs[0][1], {"calls": None, "sample_seconds": 0.2, "max_call_seconds": 5.0, "device": "gpu"})

    def test_gpu_files_are_not_run_where_the_measuring_process_has_no_gpu(self):
        files = [{"path": "bench_g.py", "kind": "time", "capability": "core", "check": {**CHECK, "gpus": 1}, "functions": ["bench_g"],
                  "device": "gpu"}]
        with patch.object(check_executor, "gpu_here", lambda: False), patch.object(check_executor, "gpu_models", lambda: []), \
                patch.object(performance.core, "_checks", side_effect=AssertionError("nothing is prepared")):
            answer = performance._measure_here(Path("/nonexistent"), {"root": "/nonexistent", "commit": "0" * 40}, {"commit": "1" * 40},
                                               files, {}, NUMBERS, time.monotonic() + 60, False, None)
        self.assertEqual((answer["reason"], answer["files"], answer["node"]["gpu"]), ("no_gpu_available", {}, []))
        # And through the batches: the files of the processor are measured, the GPU file says why it was not.
        both = [*files, {"path": "bench_c.py", "kind": "time", "capability": "core", "check": CHECK, "functions": ["bench_c"]}]
        asked = []

        def here(root, original, third, group, sources, chosen, deadline, calibrate, snapshot):
            asked.append([item["path"] for item in group])
            if performance._on_gpu(group):
                return {"node": {"gpu": []}, "seconds": 0.0, "reason": "no_gpu_available", "files": {}}
            return {"node": {}, "seconds": 1.0, "reason": None, "files": {item["path"]: {"reason": None, "cases": {}} for item in group}}
        with patch.object(performance, "_measure_here", here), patch.object(check_executor, "remote", lambda: None):
            found, places, reason, lost = performance._batches(Path("."), {}, {"commit": "1"}, both, {}, NUMBERS, time.time() + 60, False, None)
        self.assertEqual(asked, [["bench_c.py"], ["bench_g.py"]])  # the processor's first, the GPU's in a batch of their own
        self.assertEqual((found, sorted(places), reason),
                         ({"bench_c.py": {"reason": None, "cases": {}}, "bench_g.py": {"reason": "no_gpu_available"}}, ["cpu", "gpu"],
                          "no_gpu_available"))

    def test_a_batch_on_a_node_is_given_the_numbers_and_never_the_claims(self):
        sent = {}

        class Node:
            def batch_seconds(self, seconds):
                return seconds

            def call(self, function, seconds, **arguments):
                sent.update(arguments)
                return {"node": {}, "seconds": 0.0, "reason": None, "files": {"b.py": {"reason": None, "cases": {}}}}
        files = [{"path": "b.py", "kind": "time", "capability": "core", "check": {**CHECK, "gpus": 1}, "functions": ["bench_g"], "device": "gpu"}]
        with patch.object(check_executor, "remote", lambda: Node()):
            performance._batch(Path("."), {}, {"commit": "1"}, files, {}, settings(claim(1)), time.time() + 60, False, None)
        self.assertEqual((sent["settings"], sent["checks"]), (NUMBERS, [{**CHECK, "gpus": 1}]))
        self.assertNotIn("README", json.dumps(sent))

    def test_the_process_of_a_processor_files_benchmark_sees_no_device_whatever_its_allocation_holds(self):
        # The file's batch may run in an allocation that holds the GPUs the job's other checks ask for. A run of
        # each kind of check, started as every check is, says what its process sees of the allocation's device.
        from nanolize import verification
        template = {"argv": [sys.executable, "-m", "pytest", "{test_file}"], "timeout": 60}  # as a job has it: no gpus
        seen = {}
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3"}):
            for device in ("cpu", "gpu", None):
                check = performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-1", "core", "b.py", device)
                prepared = verification._checks([performance._plain(check)])[0]
                ran = verification._run_check_once(Path(root), {**prepared, "inputs": [], "argv": [
                    sys.executable, "-c", "import os; print(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))"]})
                seen[device] = (ran["status"], ran["stdout"].strip(), prepared.get("gpus"))
        self.assertEqual(seen, {"cpu": ("passed", "''", None), "gpu": ("passed", "'3'", 1), None: ("passed", "'3'", None)})

    def test_whether_a_gpu_files_measurement_ends_early_is_decided_on_the_seconds_that_pass_alone(self):
        # The seconds are unsteady and the processor time is steady and well within its limit: for a file of the
        # processor that clock decides, and its measurement is done after three rounds. A GPU file's is not.
        held_up = [(1.0, 1.0, 1.0), (1.0, 3.5, 5.0), (4.0, 1.0, 1.5), (1.0, 1.0, 0.4), (1.0, 0.3, 1.5)]
        steady = [(1.0, 1.0, 1.0)] * 5
        self.assertEqual((performance.settled(held_up[:3], steady[:3], 20), performance.settled(held_up[:3], steady[:3], 20, True)),
                         (True, False))
        script = measure.Script({"bench_a": {"original": [1.0, 1.0, 4.0, 1.0, 1.0], "original_again": [1.0, 3.5, 1.0, 1.0, 0.3],
                                             "candidate": [1.0, 5.0, 1.5, 0.4, 1.5]}}, processor={"bench_a": measure.flat()})

        def rounds(device):
            script.runs.clear()
            script.counts.clear()
            with patch.object(performance, "_run", script), patch.object(performance.time, "monotonic", script.now):
                found = performance._time_file(measure.ARMS, measure.CHECK, ["bench_a"], {"bench_a": 4}, NUMBERS, 3600, 60, False,
                                               {"bench_a"}, False, device=device)["cases"]["bench_a"]["first"]
            return found["rounds"], found["clock"], len(script.runs)
        self.assertEqual(rounds(None), (3, "processor", 9))
        self.assertEqual(rounds("gpu"), (5, "wall", 15))

    def test_a_trial_tries_a_gpu_file_in_a_batch_of_its_own_with_its_device(self):
        files = [{"path": "bench_c.py", "capability": "core", "check": CHECK, "functions": [{"name": "bench_c", "measures": "C."}]},
                 {"path": "bench_g.py", "capability": "core", "check": {**CHECK, "gpus": 1}, "device": "gpu",
                  "functions": [{"name": "bench_g", "measures": "G.", "claim": "claim-2"}]}]
        asked = []

        def batch(root, original, third, group, sources, chosen, deadline, calibrate, snapshot):
            asked.append([(item["path"], item.get("device"), item["check"].get("gpus"), calibrate, sorted(third)) for item in group])
            gpu = performance._on_gpu(group)
            if gpu and unavailable:
                raise check_executor._NotStarted("the scheduler refused the batch", cause=check_executor.REFUSED)
            return ({item["path"]: {"reason": None, "run_seconds": 1.0, "cases": {}} for item in group},
                    {"kind": "slurm" if gpu else "local", "node": {"gpu": ["Model X"]} if gpu else {}}, None)
        plan = {"capabilities": [], "selection": {"kept": []}}
        for unavailable in (False, True):
            asked.clear()
            with patch.object(performance, "_batch", batch), patch.object(performance, "_head", lambda tree: "0" * 40), \
                    patch("nanolize.leaf_test_validity.exclusive_sources", lambda plan: {"core": ["core.py"]}):
                found = performance.trial(Path("."), plan, files, NUMBERS, {"light_seconds": 30}, time.time() + 60)
            # The processor's file first, the GPU file in a batch of its own, each calibrating against the slowed original.
            self.assertEqual(asked, [[("bench_c.py", None, None, True, ["slow"])], [("bench_g.py", "gpu", 1, True, ["slow"])]])
            by_path = {item["path"]: item for item in found["files"]}
            self.assertEqual((by_path["bench_c.py"]["reason"], found["place"]["kind"]), (None, "local"))
            if unavailable:
                # No GPU could be had: the file says so, function by function, and the other file's trial stands.
                self.assertEqual((by_path["bench_g.py"]["reason"], "gpu_place" in found), ("no_gpu_available", False))
                self.assertEqual(found["gpu_not_had"], {"cause": "submission_refused", "said": "the scheduler refused the batch"})
                self.assertEqual(by_path["bench_g.py"]["cases"], [{"function": "bench_g", "measures": "G.", "criterion": False,
                                                                  "reason": "no_gpu_available"}])
            else:
                self.assertEqual((by_path["bench_g.py"]["reason"], found["gpu_place"]),
                                 (None, {"kind": "slurm", "node": {"gpu": ["Model X"]}}))
        # The file's device goes with it into the answer: the contract's file says it.
        self.assertEqual((by_path["bench_g.py"]["device"], "device" in by_path["bench_c.py"]), ("gpu", False))
        # A GPU batch that started and ended without a result is no GPU that could not be had, and no reason
        # to lose what the processor's batch measured: the GPU file alone could not be timed, to be tried again,
        # and the trial says what failed. (Before: the trial raised, and the design then asked for the
        # processor's file again too, which had just been timed.)
        lost = check_executor.CheckExecutorUnavailable("the batch's process on the node ended without a result",
                                                       cause=check_executor.NO_RESULT)

        def tried(error, bound=False):
            def failing(root, original, third, group, sources, chosen, deadline, calibrate, snapshot):
                if performance._on_gpu(group):
                    raise error
                return {item["path"]: {"reason": None, "run_seconds": 1.0, "cases": {}} for item in group}, {"kind": "local", "node": {}}, None
            with patch.object(performance, "_batch", failing), patch.object(performance, "_head", lambda tree: "0" * 40), \
                    patch("nanolize.leaf_test_validity.exclusive_sources", lambda plan: {"core": ["core.py"]}), \
                    patch.object(check_executor, "bound", lambda config=None: bound):
                return performance.trial(Path("."), plan, files, NUMBERS, {"light_seconds": 30}, time.time() + 60)
        found = tried(lost)
        by_path = {item["path"]: item for item in found["files"]}
        self.assertEqual((by_path["bench_c.py"]["reason"], by_path["bench_g.py"]["reason"], by_path["bench_g.py"]["cases"]),
                         (None, "trial_unavailable", [{"function": "bench_g", "measures": "G.", "criterion": False,
                                                       "reason": "trial_unavailable"}]))
        self.assertEqual((found["unavailable"], "gpu_place" in found, "gpu_not_had" in found), (
            {"type": "CheckExecutorUnavailable", "message": "the batch's process on the node ended without a result", "place": True},
            False, False))
        # So does a fault of the measurement where it runs in this process: no error of the place.
        self.assertEqual(tried(RuntimeError("the export of an arm failed"))["unavailable"],
                         {"type": "RuntimeError", "message": "the export of an arm failed", "place": False})
        # In a job that is bound to its compute node (a pair's main job) a node that cannot be used goes up as
        # it does from the processor's batch; a worker's stop always passes.
        from nanolize import execution
        for error, bound in ((lost, True), (execution.JobHeld("held"), False), (execution.JobStopped("stopped"), False)):
            with self.subTest(type(error).__name__), self.assertRaises(type(error)) as raised:
                tried(error, bound)
            self.assertIs(raised.exception, error)

    def test_gpu_files_that_need_too_long_together_are_sent_in_batches_that_fit(self):
        # The time asked for is that of all the files together. A partition for GPU measurements that lets no
        # job run that long gets no request at all. Before: every file of the round then ended no_gpu_available,
        # also those that would each have been sent alone, and a comparison was refused where the trial was sent.
        sent = []

        class Remote:
            def batch_seconds(self, seconds):
                return seconds + 600

            def call(self, function, seconds, **request):
                names = [item["path"] for item in request["files"]]
                if len(names) > 2 or "bench_huge.py" in names:  # more than the partition lets a job run
                    raise check_executor._NotStarted("the measurement was not sent: it needs %d minutes, and partition gpu "
                                                     "lets a job run 30 (%s)" % (seconds // 60, "x" * 600), cause=check_executor.NOT_SENT)
                sent.append(names)
                return {"node": {"machine": "g"}, "reason": None,
                        "files": {name: {"reason": None, "cases": {}} for name in names}}
        files = [{"path": "bench_%s.py" % name, "kind": "time", "capability": "core", "check": {**CHECK, "gpus": 1},
                  "functions": ["bench_g"], "device": "gpu"} for name in ("a", "b", "huge", "c", "d")]
        with patch.object(check_executor, "remote", lambda: Remote()):
            found, places, reason, said = performance._batches(Path("."), {}, {"commit": "1"}, files, {}, NUMBERS, time.time() + 600,
                                                              False, None)
        # Five files: not sent; two: sent. Then three (with the file that needs too long): not sent, and that
        # file alone neither. The last two together.
        self.assertEqual(sent, [["bench_a.py", "bench_b.py"], ["bench_c.py", "bench_d.py"]])
        self.assertEqual({name: item["reason"] for name, item in found.items()}, {
            "bench_a.py": None, "bench_b.py": None, "bench_c.py": None, "bench_d.py": None, "bench_huge.py": "no_gpu_available"})
        self.assertEqual((said["gpu_not_had"]["cause"], said["gpu_not_had"]["said"][:32], places["gpu"]["kind"], reason),
                         ("measurement_not_sent", "the measurement was not sent: it", "slurm", None))
        self.assertEqual(len(said["gpu_not_had"]["said"]), 500)  # the executor's sentence, cut
        self.assertTrue(all("not_had" not in item for item in found.values()))
        # Where no file can be sent, no batch ran and no place is named.
        with patch.object(check_executor, "remote", lambda: Remote()):
            found, places, reason, said = performance._batches(Path("."), {}, {"commit": "1"}, files[2:3], {}, NUMBERS,
                                                              time.time() + 600, False, None)
        self.assertEqual((found, places, said["gpu_not_had"]["cause"]),
                         ({"bench_huge.py": {"reason": "no_gpu_available"}}, {}, "measurement_not_sent"))
        # Another refusal of the request is no matter of its time: it leaves as it did, with every file.
        with patch.object(Remote, "call", side_effect=check_executor._NotStarted("refused", cause=check_executor.REFUSED)), \
                patch.object(check_executor, "remote", lambda: Remote()):
            found, places, reason, said = performance._batches(Path("."), {}, {"commit": "1"}, files, {}, NUMBERS, time.time() + 600,
                                                              False, None)
        self.assertEqual(({item["reason"] for item in found.values()}, said["gpu_not_had"]["cause"]),
                         ({"no_gpu_available"}, "submission_refused"))

    def test_what_an_earlier_request_of_gpu_files_measured_stands_when_a_later_one_raises(self):
        # GPU files that are too long together for the partition are measured by several requests. Before: an
        # error of a later request left with everything, so the files the requests before it had measured
        # ended "no GPU could be had", for good, or were all asked for again, and no place was named.
        from nanolize import execution
        sent, first = [], {"reason": None, "run_seconds": 1.0, "cases": {"bench_g": "what its request found"}}

        class Remote:
            def batch_seconds(self, seconds):
                return seconds + 600

            def call(self, function, seconds, **request):
                names = [item["path"] for item in request["files"]]
                if not performance._on_gpu(request["files"]):  # the processor's: its time reaches one file a request
                    sent.append(names)
                    if len(sent) > 1:
                        raise error
                    return {"node": {"machine": "c"}, "reason": None, "files": {
                        name: dict(first) if name == names[0] else {"reason": "budget_exhausted"} for name in names}}
                if len(names) > 2 or "bench_huge.py" in names:  # more than the partition lets a job run
                    raise check_executor._NotStarted("the measurement was not sent: partition gpu lets no job run that long",
                                                     cause=check_executor.NOT_SENT)
                sent.append(names)
                if "bench_c.py" in names:
                    raise error
                return {"node": {"machine": "g"}, "reason": None, "files": {name: dict(first) for name in names}}

        def measured(names, apart=False, bound=False, device="gpu"):
            sent.clear()
            files = [{"path": "bench_%s.py" % name, "kind": "time", "capability": "core", "functions": ["bench_g"],
                      **({"check": {**CHECK, "gpus": 1}, "device": "gpu"} if device == "gpu" else {"check": CHECK})} for name in names]
            with patch.object(check_executor, "remote", lambda: Remote()), \
                    patch.object(check_executor, "bound", lambda config=None: bound):
                found, places, reason, said = performance._batches(Path("."), {}, {"commit": "1"}, files, {}, NUMBERS,
                                                                  time.time() + 600, False, None, apart)
            self.assertIsNone(reason)
            self.assertTrue(all(found[name] == first for name in found if found[name]["reason"] is None))
            return {name[6:-3]: item["reason"] for name, item in found.items()}, places, said
        place = {"gpu": {"kind": "slurm", "node": {"machine": "g"}}}
        # The second of two requests is given no GPU: its files alone say so, in a trial and in a comparison.
        error = check_executor._NotStarted("the batch did not start within 1200 s in the queue", cause=check_executor.QUEUE_LIMIT)
        for apart in (False, True):
            self.assertEqual(measured("abcd", apart), ({"a": None, "b": None, "c": "no_gpu_available", "d": "no_gpu_available"}, place, {
                "gpu_not_had": {"cause": "queue_limit", "said": "the batch did not start within 1200 s in the queue"}}))
            self.assertEqual(sent, [["bench_a.py", "bench_b.py"], ["bench_c.py", "bench_d.py"]])
        # It ends without a result. In a trial its files alone could not be timed and are asked for again.
        error = lost = check_executor.CheckExecutorUnavailable("the batch's process on the node ended without a result",
                                                               cause=check_executor.NO_RESULT)
        self.assertEqual(measured("abcd", True), ({"a": None, "b": None, "c": "trial_unavailable", "d": "trial_unavailable"}, place, {
            "unavailable": {"type": "CheckExecutorUnavailable", "message": str(lost), "place": True}}))
        # A file whose own request is never sent keeps that reason, which is final, when a later request fails;
        # no batch ran, so no place is named.
        self.assertEqual(measured(["huge", "c"], True), ({"huge": "no_gpu_available", "c": "trial_unavailable"}, {}, {
            "gpu_not_had": {"cause": "measurement_not_sent", "said": "the measurement was not sent: partition gpu lets no job run that long"},
            "unavailable": {"type": "CheckExecutorUnavailable", "message": str(lost), "place": True}}))
        # Where a later request is given no GPU either, the record keeps what was said first.
        error = check_executor._NotStarted("the batch did not start within 1200 s in the queue", cause=check_executor.QUEUE_LIMIT)
        self.assertEqual(measured(["huge", "c"], True), ({"huge": "no_gpu_available", "c": "no_gpu_available"}, {}, {
            "gpu_not_had": {"cause": "measurement_not_sent", "said": "the measurement was not sent: partition gpu lets no job run that long"}}))
        # As before: the failure leaves a comparison, a job that is bound to its node, and a worker's stop always;
        # and any error of a later request for the processor's files.
        for error, apart, bound, device in ((lost, False, False, "gpu"), (lost, True, True, "gpu"),
                                            (execution.JobHeld("held"), True, False, "gpu"), (lost, True, False, "cpu"),
                                            (OSError("the node is gone"), True, False, "cpu")):
            with self.subTest(type(error).__name__, apart=apart, bound=bound, device=device), self.assertRaises(type(error)) as raised:
                measured("abcd", apart, bound, device)
            self.assertIs(raised.exception, error)
            self.assertEqual(len(sent), 2)  # the first request had measured
        # An error of the first request leaves the batch itself, as it did: nothing was measured before it.
        alone = [{"path": "bench_c.py", "kind": "time", "capability": "core", "functions": ["bench_g"], "check": {**CHECK, "gpus": 1},
                  "device": "gpu"}]
        error = lost
        with patch.object(check_executor, "remote", lambda: Remote()), self.assertRaises(check_executor.CheckExecutorUnavailable) as raised:
            performance._batch(Path("."), {}, {"commit": "1"}, alone, {}, NUMBERS, time.time() + 600, False, None)
        self.assertIs(raised.exception, lost)
        # The trial's answer: the files the first request timed with their place, the others with the reason.
        tried = [{"path": "bench_%s.py" % name, "capability": "core", "check": {**CHECK, "gpus": 1}, "device": "gpu",
                  "functions": [{"name": "bench_g", "measures": "G.", "claim": "claim-1"}]} for name in "abcd"]
        error = check_executor._NotStarted("the batch did not start within 1200 s in the queue", cause=check_executor.QUEUE_LIMIT)
        first["cases"] = {}
        with patch.object(check_executor, "remote", lambda: Remote()), patch.object(performance, "_head", lambda tree: "0" * 40), \
                patch("nanolize.leaf_test_validity.exclusive_sources", lambda plan: {"core": ["core.py"]}):
            found = performance.trial(Path("."), {"capabilities": [], "selection": {"kept": []}}, tried, NUMBERS, {"light_seconds": 30},
                                      time.time() + 600)
        self.assertEqual(([item["reason"] for item in found["files"]], found["place"], found["gpu_place"], found["gpu_not_had"]["cause"]),
                         ([None, None, "no_gpu_available", "no_gpu_available"], place["gpu"], place["gpu"], "queue_limit"))

    def test_the_sentence_of_a_file_without_a_gpu_asks_nobody_to_send_it_again(self):
        # What the designer of the file reads, and the record keeps: nothing it could change, and final.
        case = {"function": "bench_g", "measures": "One step on the device.", "criterion": False, "reason": "no_gpu_available"}
        said = performance.explained(case, NUMBERS, claimed=True)
        self.assertEqual(said, "bench_g: no_gpu_available: no GPU could be had for this file where the job's checks run, so its claim is not "
                               "measured. Nothing was found wrong with the file, and nobody is asked for it again.")


FAKE_TORCH = '''
import sys, types
calls = []
torch = types.ModuleType("torch")
torch.cuda = types.SimpleNamespace(is_available=lambda: %(available)s, synchronize=lambda: calls.append("wait"))
sys.modules["torch"] = torch
'''
RUNNER_FILE = '''%(head)s
import sys


def setup_two():
    return [1, 2]


def bench_one():
    """One."""
    events.append("one")


def bench_two(data):
    """Two."""
    events.append("two")
'''


class RunnerTests(unittest.TestCase):
    """benchmark_runner's wait for the device, in the process that runs it."""
    def run_file(self, head, options):
        with tempfile.TemporaryDirectory() as directory:
            path, report, log = (Path(directory) / name for name in ("bench_x.py", "report.json", "log.json"))
            path.write_text(RUNNER_FILE % {"head": head} + "\nimport atexit, json\natexit.register(lambda: open(%r, 'w').write("
                            "json.dumps({'events': events, 'torch': 'torch' in sys.modules})))\n" % str(log))
            done = subprocess.run([sys.executable, "-B", "-c", Path(benchmark_runner.__file__).read_text(), str(path), str(report),
                                   json.dumps(options)], capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            found = performance.read(report)
            self.assertTrue(found["complete"] and all("seconds" in item for item in found["cases"].values()), found)
            return json.loads(log.read_text())

    def test_the_runner_waits_for_the_device_around_every_timed_call_of_a_gpu_file(self):
        options = {"calls": {"bench_one": 3, "bench_two": 2}, "device": "gpu"}
        events = self.run_file(FAKE_TORCH % {"available": "True"} + "events = calls\n", options)["events"]
        # The first, untimed call and each timed one: the device is waited for before the clock starts and
        # before it stops, so nothing a setup or an earlier call left on it is in a call's time.
        self.assertEqual(events, ["wait", "one", "wait"] * 4 + ["wait", "two", "wait"] * 3)

    def test_the_runner_waits_for_nothing_without_the_option_without_torch_or_without_cuda(self):
        options = {"calls": {"bench_one": 3, "bench_two": 2}}
        plain = ["one"] * 4 + ["two"] * 3
        # A file of the processor, in a process that has torch with CUDA: run as it always was.
        self.assertEqual(self.run_file(FAKE_TORCH % {"available": "True"} + "events = calls\n", options)["events"], plain)
        # A GPU file whose workload loaded no torch: nothing is imported for the wait, and nothing waited.
        found = self.run_file("events = []\n", {**options, "device": "gpu"})
        self.assertEqual((found["events"], found["torch"]), (plain, False))
        # A GPU file in a process whose torch has no CUDA.
        self.assertEqual(self.run_file(FAKE_TORCH % {"available": "False"} + "events = calls\n", {**options, "device": "gpu"})["events"], plain)

    def test_a_wait_that_raises_is_no_fault_of_the_function_that_is_timed(self):
        broken = types.ModuleType("torch")
        broken.cuda = types.SimpleNamespace(is_available=lambda: 1 / 0, synchronize=lambda: None)
        with patch.dict(sys.modules, {"torch": broken}):
            benchmark_runner._device_wait()
            record = benchmark_runner.timed(lambda: None, None, 2, {"device": "gpu"})
        self.assertEqual(record["calls"], 2)


def declared_record(status="passed", **outcomes):
    """A comparison's record of a contract with three claims: one measured on the processor, one on a GPU and
    one that is not measured."""
    claims = [claim(1), claim(2, device="gpu", claimed_gpus=8), {**claim(3, "left_out"), "reason": "capability_not_selected"}]
    rows = [{**claims[0], "status": "measured", "compared": True, "gpus": 0, "benchmarks": ["perf-1"], "criteria": 1,
             "outcome": outcomes.get("first", "passed")},
            {**claims[1], "status": "measured", "compared": True, "gpus": 1, "benchmarks": ["perf-2"], "criteria": 1,
             "outcome": outcomes.get("second", "passed")},
            {**claims[2], "status": "not_measured", "gpus": 0}]
    return records.record(records.benchmark(1, capability="core", claim="claim-1", device="cpu"),
                          records.benchmark(2, capability="core", claim="claim-2", device="gpu"), status=status, claims=rows,
                          gpu_place={"kind": "slurm", "node": {"gpu": ["Model X"]}}), claims


class EvidenceTests(unittest.TestCase):
    def test_not_declared_is_a_status_of_its_own_and_no_gap(self):
        record = {"schema_version": 1, "operation": "performance_comparison", "status": "not_declared", "benchmarks": [], "claims": []}
        self.assertEqual((evidence.status(record), evidence.acceptance(record)), ("not_declared", "not_declared"))
        self.assertIn("not_declared", evidence.STATUSES)
        self.assertIn("not_declared", evidence.ACCEPTANCE)
        # Whatever record the job has or lacks: nothing was to be held.
        for found in (None, record, records.FAILED, performance.not_evaluated("no_contract")):
            self.assertEqual((evidence.established(UNDECLARED, found), evidence.missed(UNDECLARED, found)), ("not_declared", False))
        self.assertEqual(evidence.verdict(UNDECLARED, {}), {"status": "not_declared", "failed": []})
        self.assertEqual(evidence.remembered(UNDECLARED, {}), "not_measured")  # no candidate is ranked above another for it
        self.assertEqual(evidence.result(record, "performance-3"), {"outcome": "not_declared", "artifact": "performance-3"})
        self.assertEqual(evidence.attempt_summary(record), {"status": "not_declared"})
        self.assertEqual(evidence.progress_fields(UNDECLARED, None, {})["performance_acceptance"], "not_declared")
        self.assertEqual(evidence.progress_fields(on(claim(1)), None, {})["performance_acceptance"], "not_established")
        # A job that declares performance, and one that measures its leaves, have the gap they always had.
        for config in (on(claim(1)), LEAVES):
            self.assertEqual([evidence.missed(config, found) for found in (None, records.record(status="passed"), records.FAILED,
                                                                           {"status": "no_criteria"})], [True, False, True, True])
            self.assertEqual(evidence.established(config, None), "not_measured")
        self.assertFalse(evidence.missed({}, None))

    def test_a_tool_and_a_controller_read_a_claims_id_and_how_it_ended_and_nothing_of_its_words(self):
        record, claims = declared_record("failed", second="slower")
        told = evidence.result(record, "performance-2")
        self.assertEqual(told["claims"], [
            {"id": "claim-1", "device": "cpu", "status": "measured", "compared": True, "gpus": 0, "outcome": "passed",
             "capability": "core"},
            {"id": "claim-2", "device": "gpu", "status": "measured", "compared": True, "gpus": 1, "outcome": "slower",
             "capability": "core"},
            {"id": "claim-3", "device": "cpu", "status": "not_measured", "gpus": 0, "reason": "capability_not_selected",
             "capability": "left_out"}])
        frozen = {"summary": {"criteria": 2}, "claims": [{**claims[0], "status": "measured", "benchmarks": ["perf-1"], "criteria": 1},
                                                         {**claims[2], "status": "not_measured"}]}
        context = evidence.controller_context(on(*claims), {}, frozen)
        self.assertEqual((context["scope"], context["declared"], [row["id"] for row in context["claims"]], context["criteria"]),
                         ("declared", True, ["claim-1", "claim-3"], 2))
        # The contract's rows say how each claim ended when the contract was frozen, and nothing of a comparison:
        # whether a candidate was measured against a claim is the tool's result to say. Before, a controller read
        # "compared": false and "gpus": 0 of every measured claim in every round, also after a comparison passed.
        self.assertEqual(context["claims"], [{"id": "claim-1", "device": "cpu", "status": "measured", "capability": "core"},
                                             {"id": "claim-3", "device": "cpu", "status": "not_measured",
                                              "reason": "capability_not_selected", "capability": "left_out"}])
        nothing = evidence.controller_context(UNDECLARED, {}, {"summary": {"criteria": 0}, "scope": "declared", "claims": []})
        self.assertEqual((nothing["declared"], nothing["claims"], nothing["criteria"]), (False, [], 0))
        self.assertNotIn("scope", evidence.controller_context(LEAVES, {}, records.CONTRACT))
        summary = evidence.attempt_summary(record)
        for said in (told, context, nothing, summary, evidence.gap_detail(on(*claims), record),
                     evidence.author_feedback(PLAN, record, 1), evidence.author_feedback(PLAN, record, findings=False)):
            for private in OWNERS:
                self.assertNotIn(private, json.dumps(said))
        self.assertEqual([row["id"] for row in summary["claims"]], ["claim-1", "claim-2", "claim-3"])

    def test_the_delivered_result_lists_the_claims_with_their_source_device_and_gpus(self):
        record, claims = declared_record()
        config = on(*claims)
        frozen = {"summary": {"benchmarks": 2, "criteria": 2}, "scope": "declared", "claims": [
            {**claims[0], "status": "measured", "benchmarks": ["perf-1"], "criteria": 1},
            {**claims[1], "status": "measured", "benchmarks": ["perf-2"], "criteria": 1},
            {**claims[2], "status": "not_measured", "reason": "capability_not_selected"}]}
        public = evidence.public(config, PLAN, record, frozen)
        self.assertEqual((public["status"], public["scope"], public["gpu_models"]), ("passed", "declared", ["Model X"]))
        self.assertEqual(public["claims"][1], {
            "id": "claim-2", "device": "gpu", "status": "measured", "compared": True, "gpus": 1, "outcome": "passed", "capability": "core",
            "source": {"file": "README.md", "line": 22, "quote": "It trains much faster, claim 2"}, "kind": "statement",
            "measures": "One training step of the small model, claim 2.", "claimed_gpus": 8, "criteria": 1})
        self.assertEqual((public["claims"][2]["status"], public["claims"][2]["reason"], "outcome" in public["claims"][2]),
                         ("not_measured", "capability_not_selected", False))
        self.assertEqual(evidence.public_view(public), public)  # a page shows every field of it
        # The batch of the GPU files had its node and measured no claim (its time ran out before the first file):
        # the record names the node, and the result names no GPU, since no claim was measured on one.
        unmeasured = {**record, "status": "inconclusive", "claims": [
            row if row["id"] != "claim-2" else {**{key: value for key, value in row.items() if key != "outcome"},
                                                "compared": False, "gpus": 0, "uncompared": "budget_exhausted"}
            for row in record["claims"]]}
        self.assertEqual(unmeasured["gpu_place"]["node"]["gpu"], ["Model X"])
        without = evidence.public(config, PLAN, unmeasured, frozen)
        self.assertEqual(("gpu_models" in without, without["claims"][1]["gpus"], without["claims"][1]["uncompared"]),
                         (False, 0, "budget_exhausted"))
        # Without a comparison the claims are the contract's, as they were frozen: a benchmark of the first two was
        # timed on the original, and the delivered code was measured against none: no outcome, and no GPU was used.
        waiting = evidence.public(config, PLAN, None, frozen)
        self.assertEqual((waiting["status"], [(row["id"], row["status"], row.get("compared"), row["gpus"], "outcome" in row)
                                             for row in waiting["claims"]]),
                         ("not_measured", [("claim-1", "measured", False, 0, False), ("claim-2", "measured", False, 0, False),
                                           ("claim-3", "not_measured", None, 0, False)]))
        self.assertNotIn("gpu_models", waiting)
        # Without a contract either (the design did not run): the owner's claims, none measured.
        bare = evidence.public(config, PLAN, None, None)
        self.assertEqual([(row["status"], row["reason"]) for row in bare["claims"]], [("not_measured", "design_not_run")] * 3)
        # A project that declares nothing: the status says so, with no claim and no number of a measurement.
        nothing = evidence.public(UNDECLARED, PLAN, None, {"scope": "declared", "claims": [], "summary": {}})
        self.assertEqual((nothing["status"], nothing["scope"], nothing["claims"], nothing["criteria"], "reason" in nothing),
                         ("not_declared", "declared", [], 0, False))
        self.assertEqual(evidence.public_view(nothing), nothing)
        # A job from before there were scopes says none, and one whose owner chose "leaves" says that.
        self.assertFalse({"scope", "claims"} & set(evidence.public(LEAVES, PLAN, records.FAILED, records.CONTRACT)))
        chosen = evidence.public({"performance": performance.normalize({"scope": "leaves"})}, PLAN, records.FAILED, records.CONTRACT)
        self.assertEqual((chosen["scope"], "claims" in chosen), ("leaves", False))

    def test_a_page_shows_of_a_claim_only_what_has_its_form(self):
        rows = evidence.claim_rows([
            {"id": "claim-1", "status": "measured", "device": "gpu", "outcome": "exploded", "reason": "Not An Enum",
             "source": {"file": "../secret", "line": 0, "quote": "a\nb   c"}, "measures": " two\twords ", "kind": "rumour",
             "claimed_gpus": "eight", "criteria": -1, "run": "x" * 900, "capability": 7},
            {"id": "Claim 2", "status": "measured"}, {"id": "claim-3", "status": "unknown"}, "claim-4",
            {"id": "claim-5", "status": "not_measured", "device": "quantum", "reason": "no_gpu_available", "outcome": "passed"}])
        self.assertEqual(rows, [
            {"id": "claim-1", "device": "gpu", "status": "measured", "compared": False, "gpus": 0, "source": {"quote": "a b c"},
             "measures": "two words", "run": "x" * 500},
            {"id": "claim-5", "device": "cpu", "status": "not_measured", "gpus": 0, "reason": "no_gpu_available"}])
        self.assertEqual(evidence.public_view({"status": "passed", "claims": "many", "scope": "everything", "gpu_models": [7, "A" * 300]}),
                         {"status": "passed", "gpu_models": ["A" * 200]})
        self.assertEqual(len(evidence.claim_rows([{"id": "claim-%d" % number, "status": "not_measured"} for number in range(300)])), 200)
        # The view keeps the path the owner's setting takes: of its length, inside the repository.
        long = "docs/" + "d" * 395 + ".md"
        kept, = performance.normalize({"claims": [{**claim(1), "source": {"file": long, "line": 2, "quote": "It is fast there"}}]})["claims"]
        self.assertEqual(evidence.claim_rows([{**kept, "status": "not_measured"}])[0]["source"]["file"], long)
        for outside in ("/etc/passwd", "docs/../../x.md", "d" * 1001):
            self.assertNotIn("file", evidence.claim_rows([{**claim(1), "status": "not_measured",
                                                           "source": {"file": outside, "quote": "It is fast there"}}])[0]["source"])

    def test_only_a_comparison_that_ran_says_that_the_delivered_code_was_measured_and_with_a_gpu(self):
        gpu = {**claim(2, device="gpu", claimed_gpus=8), "status": "measured", "benchmarks": ["perf-2"], "criteria": 1}
        state = lambda row: {key: evidence.claim_rows([row])[0].get(key) for key in ("compared", "gpus", "outcome", "uncompared")}  # noqa: E731
        # The contract's row: a benchmark is frozen, and nothing says that the candidate was measured.
        self.assertEqual(state(gpu), {"compared": False, "gpus": 0, "outcome": None, "uncompared": None})
        # A comparison that measured it on the device; one whose GPU batch could not be had; one whose time ran out.
        self.assertEqual(state({**gpu, "compared": True, "gpus": 1, "outcome": "slower"}),
                         {"compared": True, "gpus": 1, "outcome": "slower", "uncompared": None})
        self.assertEqual(state({**gpu, "compared": False, "gpus": 1, "outcome": "inconclusive", "uncompared": "no_gpu_available"}),
                         {"compared": False, "gpus": 0, "outcome": None, "uncompared": "no_gpu_available"})
        self.assertEqual(state({**gpu, "compared": False, "uncompared": "Not A Code"})["uncompared"], None)
        # A row from before there was the key: compared exactly when it has an outcome.
        self.assertEqual(state({**gpu, "gpus": 1, "outcome": "passed"}), {"compared": True, "gpus": 1, "outcome": "passed", "uncompared": None})
        self.assertEqual(state({**gpu, "gpus": 1})["compared"], False)
        # A tool and a controller read the same of it, by id and enums.
        self.assertEqual(evidence.claim_outcomes([gpu]), [{"id": "claim-2", "device": "gpu", "status": "measured", "compared": False,
                                                          "gpus": 0, "capability": "core"}])

    def test_a_record_that_says_not_declared_is_no_comparison_of_a_job_with_claims(self):
        record = {"schema_version": 1, "operation": "performance_comparison", "status": "not_declared", "benchmarks": [], "claims": []}
        config = on(claim(1))
        self.assertEqual((evidence.established(config, record), evidence.missed(config, record)), ("not_measured", True))
        self.assertEqual(evidence.progress_fields(config, record, {})["performance_acceptance"], "not_established")
        self.assertEqual(evidence.public(config, PLAN, record, None)["status"], "not_measured")
        self.assertEqual(evidence.established(LEAVES, record), "not_measured")


class AcceptanceTests(unittest.TestCase):
    """What reads a job's performance status: a project that declares nothing leaves no gap and nothing to wait for."""
    def evaluate(self, config, record=None):
        plan = {"capabilities": [], "selection": {"kept": [], "removed": []}, "checks": {"retained": []}, "manifest": {"checks": []}}
        report = acceptance.evaluate_acceptance(
            config, plan, binding={"candidate": "candidate-1"}, verification=None, checks=None, installation=None, coverage=None,
            baseline={}, selected="candidate-1", unstable=[], performance=record)
        return next((report["details"][name] for name in evidence.GAPS if name in report["details"]), None)

    def test_a_delivery_has_no_performance_gap_where_nothing_was_declared(self):
        self.assertIsNone(self.evaluate(UNDECLARED))
        self.assertIsNone(self.evaluate(UNDECLARED, performance.not_evaluated("no_contract")))
        self.assertIsNone(self.evaluate({}))
        # A job with a claim, and one that measures its leaves, have the gap until a comparison passed.
        for config in (on(claim(1)), LEAVES):
            self.assertEqual(self.evaluate(config)["status"], "not_measured")
            self.assertIsNone(self.evaluate(config, records.record(status="passed")))
            self.assertEqual(self.evaluate(config, {"status": "no_criteria"})["status"], "no_criteria")

    def test_the_seal_caps_nothing_for_a_project_that_declares_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            job = {"job_dir": directory}
            # No contract at all (the design did not run): still nothing that could have been measured.
            self.assertIsNone(acceptance._unmeasurable({**job, **UNDECLARED}))
            self.assertEqual(acceptance._unmeasurable({**job, **on(claim(1))})["reason"], "no_contract")
            tree = Tree(self)
            performance.write_contract(directory, performance.build_contract(tree.root, settings(), "0" * 40, None, [], {}, 0.0,
                                                                             scope="declared", claims=[]))
            self.assertIsNone(acceptance._unmeasurable({**job, **UNDECLARED}))
            # Claims of which none could be measured: the contract has no criterion, and that is the cap it was.
            performance.write_contract(directory, performance.build_contract(
                tree.root, settings(claim(1)), "0" * 40, None, [], {}, 0.0, scope="declared",
                claims=[{**claim(1), "reason": "no_gpu_available"}]))
            self.assertEqual(acceptance._unmeasurable({**job, **on(claim(1))})["status"], "no_criteria")
            # The contract the design step wrote when it began, and no design ended after it: the seal caps what
            # a job without a contract caps, with its own reason. (It capped no_criteria: "none became a criterion".)
            performance.write_contract(directory, performance.build_contract(
                tree.root, settings(claim(1)), "0" * 40, None, [], {}, 0.0, scope="declared",
                claims=[{**claim(1), "reason": "design_not_run"}], designed=False))
            self.assertEqual(acceptance._unmeasurable({**job, **on(claim(1))}), performance.not_evaluated("design_not_run"))

    def test_a_job_whose_project_declares_nothing_reads_to_its_agents_as_one_without_performance_acceptance(self):
        from types import SimpleNamespace
        from nanolize import job_tools
        from nanolize.job_tools import decide
        from nanolize.strategies import controller
        self.assertEqual([performance.held(config) for config in ({}, UNDECLARED, on(claim(1)), LEAVES)], [False, False, True, True])
        # No step of a fixed job asks for a comparison, the tool is not a controller's, and no context names performance.
        self.assertEqual(decide.verify_steps(UNDECLARED), decide.VERIFY)
        self.assertEqual(decide.verify_steps(on(claim(1))), (*decide.VERIFY, "compare_performance"))
        tool = next(spec for spec in job_tools.tools() if spec.name == "compare_performance")
        self.assertEqual([job_tools.offered(tool, config) for config in ({}, UNDECLARED, on(claim(1)), LEAVES)], [False, False, True, True])
        state = lambda config: SimpleNamespace(config=config, progress={}, job_dir=Path("/nonexistent"))  # noqa: E731
        self.assertEqual(controller._performance(state(UNDECLARED)), {})
        self.assertEqual(sorted(controller._performance(state(on(claim(1))))), ["performance"])
        # An author's stage feedback is worded for a job that holds its candidates to the behavior alone.
        with patch.object(decide.stages, "feedback", side_effect=lambda state, action, previous=None, performance=False: performance):
            self.assertEqual([decide._stage_feedback(config, {}, "behavior_repair") for config in ({}, UNDECLARED, on(claim(1)), LEAVES)],
                             [False, False, True, True])

    def test_the_mainline_goes_on_from_a_comparison_that_had_nothing_to_measure(self):
        normal = lambda outcome: advice.normal(None, {"tool": "compare_performance", "outcome": outcome, "result": {"outcome": outcome}})  # noqa: E731
        self.assertEqual([outcome for outcome in ("passed", "no_criteria", "not_declared", "failed", "inconclusive", "not_evaluated")
                          if normal(outcome)], ["passed", "no_criteria", "not_declared"])


class UndeclaredJobTests(unittest.TestCase):
    """Each place that keeps a job whose project declares no performance from measuring, from waiting for a
    measurement and from telling its agents of one: asked alone, with what surrounds it given. A whole job of
    this kind is tests/test_performance_not_declared_job.py."""
    CONFIGS = ({}, UNDECLARED, on(claim(1)), LEAVES)  # off; on and nothing declared; a claim; the leaves

    def test_the_advice_never_asks_for_a_comparison_that_nothing_could_measure(self):
        # A candidate whose behavior is accepted and whose size is measured, with no comparison of its performance.
        # Asked of a job that declares nothing, the next step would be compare_performance for ever: the tool
        # answers not_declared and binds no record, so the comparison would stay missing.
        from types import SimpleNamespace
        report = {"status": "checks_passed", "verification_scope": "full"}

        def missing(config):
            state = SimpleNamespace(config=config, history=[])
            with patch.object(advice.ledger, "compared", lambda state: (None, report)), \
                    patch.object(advice.ledger, "current", lambda state, kind: (None, None)), \
                    patch.object(advice, "classify_verification_failures", lambda plan, report: {"repairable": [], "unsafe": False}), \
                    patch.object(advice.stages, "checks_accepted", lambda *arguments: True), \
                    patch.object(advice, "size_target_allows_delivery", lambda report: True):
                return advice._observed(state, {}, "candidate-1", True)["missing"]
        self.assertEqual([missing(config) for config in self.CONFIGS], [[], [], ["performance"], ["performance"]])

    def test_the_draft_job_of_a_pair_reads_and_waits_for_nothing_of_a_measurement(self):
        # A draft job keeps its owner's setting (its authors write for a job that is held to it) and freezes no
        # performance contract: its main job measures. Before: its controller still read a candidate's
        # performance and the repairs spent on it, its advice missed a comparison, and it had the gap of one.
        from types import SimpleNamespace
        from nanolize.job_tools import history
        draft, main = ({**on(claim(1)), "pair": {"role": role}} for role in ("draft", "main"))
        self.assertEqual([performance.measures(config) for config in (*self.CONFIGS, draft, main)],
                         [False, False, True, True, False, True])
        self.assertEqual((performance.held(draft), performance.enabled(draft)), (True, True))  # what its authors are told stays
        report = {"status": "checks_passed", "verification_scope": "full"}
        steps = [{"candidate": "candidate-1", "mode": "initial", "source": "author", "evidence": None}]

        def read(config):
            state = SimpleNamespace(config=config, history=[], progress={}, checkpoint=None, phase=None)
            with patch.object(advice.ledger, "compared", lambda state: (None, report)), \
                    patch.object(advice.ledger, "current", lambda state, kind: (None, None)), \
                    patch.object(advice, "classify_verification_failures", lambda plan, report: {"repairable": [], "unsafe": False}), \
                    patch.object(advice.stages, "checks_accepted", lambda *arguments: True), \
                    patch.object(advice, "size_target_allows_delivery", lambda report: True), \
                    patch.object(advice.ex, "_unresolved_failures", lambda plan, report: []):
                return (advice._observed(state, {}, "candidate-1", True)["missing"],
                        ["performance" in row for row in advice._candidates(config, {}, steps)],
                        "performance_repair_attempts" in history.job(state), evidence.missed(config, None))
        self.assertEqual(read(draft), ([], [False], False, False))
        self.assertEqual(read(main), (["performance"], [True], True, True))
        with tempfile.TemporaryDirectory() as directory:  # the seal caps no gap of a measurement for it
            self.assertIsNone(acceptance._unmeasurable({"job_dir": directory, **draft}))
            self.assertEqual(acceptance._unmeasurable({"job_dir": directory, **main})["reason"], "no_contract")
            # And its controller's context has no job.performance, as it had none.
            from nanolize.strategies import controller
            told = lambda config: controller._performance(SimpleNamespace(config=config, job_dir=Path(directory), progress={}))  # noqa: E731
            self.assertEqual((told(draft), sorted(told(main))), ({}, ["performance"]))

    def test_a_controllers_context_names_no_performance_of_a_candidate_or_a_repair(self):
        from types import SimpleNamespace
        from nanolize.job_tools import history
        steps = [{"candidate": "candidate-1", "mode": "initial", "source": "author", "evidence": None},
                 {"candidate": "candidate-2", "mode": "behavior_repair", "source": "author",
                  "evidence": {"report": {}, "passed": True, "installation": {"status": "passed"}}}]

        def rows(config):
            with patch.object(advice.ex, "_unresolved_failures", lambda plan, report: []), \
                    patch.object(advice.stages, "checks_accepted", lambda *arguments: True):
                return ["performance" in row for row in advice._candidates(config, {}, steps)]
        self.assertEqual([rows(config) for config in self.CONFIGS], [[False, False], [False, False], [True, True], [True, True]])
        state = lambda config: SimpleNamespace(config=config, progress={}, checkpoint=None, phase=None)  # noqa: E731
        self.assertEqual(["performance_repair_attempts" in history.job(state(config)) for config in self.CONFIGS],
                         [False, False, True, True])

    def test_an_author_is_told_of_no_timing_in_its_prompt(self):
        from nanolize import execution, original_overlap, rewrite

        class Asked(Exception):
            pass

        def told(config):
            def prompt(paths, **said):
                raise Asked(said["performance"])
            with tempfile.TemporaryDirectory() as directory, patch.object(execution, "_authoring_repository"), \
                    patch.object(execution, "_progress", lambda config: {}), \
                    patch.object(original_overlap, "prompt_note", lambda config, progress: None), \
                    patch.object(rewrite, "runner_prompt", prompt), self.assertRaises(Asked) as raised:
                execution._run_runner({**config, "job_dir": directory}, time.time() + 60)
            return raised.exception.args[0]
        # Nothing, or the line itself (execution.timing_note): here that of the designed benchmarks, since the job
        # has no contract yet and nothing shows that none of them can become a criterion.
        from nanolize import prompts
        line = prompts.text("author.prompt.performance")
        self.assertEqual([told(config) for config in self.CONFIGS], [None, None, line, line])

    def test_a_repair_call_is_told_of_no_performance_in_its_strategy(self):
        from types import SimpleNamespace
        from nanolize import controller_memory, scopes
        from nanolize.job_tools import authoring, manage
        views = {"handoff": {"current": {"draft_matches_candidate": False}, "previous_attempt": None},
                 "repair_history": [], "repair_context": {}}
        asked = {"role": "repair", "capabilities": [], "issue_ids": [], "scope": None}

        def told(config):
            with tempfile.TemporaryDirectory() as directory:
                ctx = SimpleNamespace(config=config, state=SimpleNamespace(progress={}), job_dir=Path(directory),
                                      checkpoint={"attempt": 1}, read=lambda name: {})
                with patch.object(controller_memory, "feedback", lambda *arguments, **more: views), \
                        patch.object(authoring, "_replayed", lambda ctx: None), \
                        patch.object(authoring.ledger, "candidate", lambda state: "candidate-1"), \
                        patch.object(authoring, "role_mode", lambda ctx, role, base=None: "behavior_repair"), \
                        patch.object(authoring, "_policy", lambda ctx: {}), \
                        patch.object(authoring.stages, "feedback", lambda policy, mode, previous=None, performance=False: performance), \
                        patch.object(authoring.rewrite, "ignored_feedback", lambda *arguments: None), \
                        patch.object(authoring.rewrite, "unresolved_feedback", lambda *arguments: None), \
                        patch.object(scopes, "brief", lambda *arguments, **more: None), \
                        patch.object(manage, "answered", lambda job_dir: []), \
                        patch.object(authoring, "_refinement", lambda ctx: None), \
                        patch.object(authoring, "_overlap", lambda ctx, authoring=None: None):
                    return authoring.request_feedback(ctx, asked)["repair_strategy"]
        self.assertEqual([told(config) for config in self.CONFIGS], [False, False, True, True])

    def test_the_tool_called_all_the_same_answers_not_declared_and_touches_nothing(self):
        from types import SimpleNamespace
        from nanolize.job_tools import verify
        # Nothing of the job is read: no plan, no evidence, no contract, and nothing is saved.
        self.assertEqual(verify.observe_performance(SimpleNamespace(config=UNDECLARED, state=None)), {"outcome": "not_declared"})
        self.assertEqual(verify.observe_performance(SimpleNamespace(config={}, state=None)), {"outcome": "disabled"})
        with self.assertRaises(AttributeError):  # a job with a claim goes on to read its plan and its evidence
            verify.observe_performance(SimpleNamespace(config=on(claim(1)), state=None))

    def test_a_delivery_words_no_gap_where_nothing_was_declared(self):
        from nanolize.job_tools import deliver
        spent = {"repairs": {"used": 0, "max": 2}}
        self.assertFalse(deliver._performance_gap(UNDECLARED, None, {"status": "not_declared", **spent}))
        self.assertFalse(deliver._performance_gap({}, None, None))
        for config in (on(claim(1)), LEAVES):
            self.assertEqual(deliver._performance_gap(config, None, {"status": "not_measured", **spent}),
                             "performance not measured: no comparison with the original is bound to the delivered candidate")
            self.assertFalse(deliver._performance_gap(config, records.record(status="passed"), {"status": "passed", **spent}))

    def test_a_call_that_answered_not_declared_says_nothing_of_what_a_measurement_takes(self):
        from nanolize import execution
        journal = [{"kind": "op", "status": "ok", "tool": "compare_behavior", "params": {}, "duration_seconds": 30.0},
                   {"kind": "op", "status": "ok", "tool": "compare_performance", "outcome": "passed", "duration_seconds": 400.0},
                   {"kind": "op", "status": "ok", "tool": "compare_performance", "outcome": "not_declared", "duration_seconds": 0.01}]
        with patch("nanolize.job_tools.read_journal", lambda job_dir: journal):
            self.assertEqual(execution._wrap_up("job"), {"compare_behavior": 30.0, "compare_performance": 400.0})


if __name__ == "__main__":
    unittest.main()
