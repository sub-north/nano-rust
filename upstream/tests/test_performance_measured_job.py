# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A controller job's performance comparison with the measurement kernel itself, nothing replaced:
the tool hands the kernel the two trees it measures (the original's own worktree at the commit that
holds the benchmark file, the job's worktree at the candidate's commit), and the job acts on the
record that comes back.

The benchmark's entry in the contract is written by hand: which benchmark becomes a criterion is
decided by a trial that times a slowed leaf, and that is the kernel's own test
(test_performance_measure). What is judged here is decided by no clock: the candidate's code raises
on the workload, which the kernel reports as a failed benchmark with the type of what was raised.
"""
import json
import sys
import unittest
from pathlib import Path

import test_performance_job as judged
from nanolize import execution as ex
from nanolize import performance, performance_evidence, records
from nanolize.job_tools import invoke, ledger, read_state

BENCH_PATH = "tests/nanolize_contracts/core/bench_read.py"
SENTENCE = "Reading 300 keys from a mapping of 200 entries, present and absent."
BENCH = ('from core import read\n\n\ndef bench_read_large():\n    """' + SENTENCE + '"""\n'
         "    config = {str(number): number for number in range(200)}\n"
         "    for number in range(300):\n        read(config, str(number), None)\n")
# Keeps what the behavior check pins (small mappings) and cannot run the workload.
RAISES = ("def read(config, key, default):\n    if len(config) > 100:\n        raise RecursionError('too deep')\n"
          "    return config.get(key, default)\n")


class MeasuredJobTests(judged.Judged):
    def setUp(self):
        judged.contracts.NextJob.setUp(self)  # without the stand-in for the job's contract: this job has a real one
        (self.root / BENCH_PATH).parent.mkdir(parents=True)
        (self.root / BENCH_PATH).write_text(BENCH)
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "A designed benchmark of the core")
        self.original_head = self.git("rev-parse", "HEAD")

    def freeze_contract(self):
        """The job's performance contract as the freeze writes it, with one timed criterion of the core."""
        original = self.job_dir / "original-worktree"
        check = performance.benchmark_check({"timeout": 60}, [sys.executable, "-B"], "performance-core-1", "core", BENCH_PATH)
        measured = {"path": BENCH_PATH, "kind": "time", "capability": "core", "check": check, "reason": None, "cases": [{
            "function": "bench_read_large", "measures": SENTENCE, "criterion": True, "calls": 3, "original_seconds": 0.0001,
            "noise_percent": 2.0, "allowed_percent": 20, "widened": False, "slowed_percent": 90.0}]}
        head = ex._text_git(original, "rev-parse", "HEAD")
        contract = performance.build_contract(original, judged.SETTINGS, head, {"kind": "local", "node": {}}, [measured],
                                              {"extra": "designer_declined"}, 1.5)
        performance.write_contract(self.job_dir, contract)
        return contract

    def test_a_candidate_that_cannot_run_a_workload_fails_its_benchmark_and_gets_a_performance_repair(self):
        config = self.frozen()
        contract = self.freeze_contract()
        self.assertEqual(performance.contract(self.job_dir), contract)
        self.runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\n"
                               "(Path(sys.argv[1]) / 'core.py').write_text(%r)\n" % RAISES)
        self.assertEqual(invoke(config, "run_agent", {"role": "implement"})["outcome"], "completed")
        candidate = invoke(config, "save_candidate", {"reason": "The first implementation"})["candidate_id"]
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        sealed = ex._candidate_tree(self.job_dir / "worktree")
        result = invoke(config, "compare_performance")
        self.assertEqual({key: result[key] for key in ("outcome", "criteria", "passed", "error", "failed", "failed_total", "place")},
                         {"outcome": "failed", "criteria": 1, "passed": 0, "error": 1, "failed_total": 1, "place": "local",
                          "failed": [{"id": "perf-1", "capability": "core", "kind": "time", "result": "error",
                                      "error_type": "RecursionError"}]})
        # Measured on private exports: the job's worktree is still its sealed candidate, the original untouched.
        self.assertEqual(ex._candidate_tree(self.job_dir / "worktree"), sealed)
        entry, record = ledger.latest(read_state(config), "performance")
        self.assertEqual((entry["candidate"], record["original_git_head"], record["candidate_git_head"]),
                         (candidate, contract["original_git_head"], sealed["head"]))
        self.assertEqual(record["contract_sha256"], records.digest(contract))
        benchmark, = record["benchmarks"]
        self.assertEqual((benchmark["status"], benchmark["file"], benchmark["function"], benchmark["measures"]),
                         ("error", BENCH_PATH, "bench_read_large", SENTENCE))
        # The job acts on it: the gap, the advice, and a repair whose author reads the sentence and the type.
        report = invoke(config, "evaluate_acceptance")
        self.assertEqual((report["details"][judged.GAP]["status"], report["details"][judged.GAP]["slower"]), ("failed", ["perf-1"]))
        self.assertEqual(self.advised(config)["action"], "performance_repair")
        self.write_runner()
        self.assertEqual(invoke(config, "run_agent", {"role": "repair"})["mode"], "performance_repair")
        feedback = self.request()
        self.assertEqual(feedback["performance"]["findings"], [{
            "benchmark": "perf-1", "kind": "time", "capabilities": ["core"], "measures": SENTENCE, "result": "error",
            "error_type": "RecursionError"}])
        self.assertNotIn("bench_read", json.dumps(feedback))
        # The time kept for the last verification no longer adds the freeze's estimate: the job has measured.
        self.assertEqual(ex._performance_reserve(config, self.job_dir, ex._wrap_up(self.job_dir)), 0)
        self.assertEqual(ex._performance_reserve(config, self.job_dir, {}), 1.5)
        self.assertEqual(performance_evidence.controller_context(config, ex._progress(config), contract)["criteria"], 1)

    def test_the_benchmark_of_a_capability_the_job_left_out_is_not_measured_and_is_no_failure(self):
        # A job with performance acceptance on. Its contract is written before the job settles what it cannot
        # verify here: extra has an accepted benchmark and no valid test, and leaves the edition. Before, the
        # sealed contract kept extra's benchmark: the comparison ran it on a candidate that has no extra.py, the
        # criterion failed with an error, and the job asked an author for a performance repair of a capability
        # that is not there. Now the seal takes it out of the contract, and says so.
        from nanolize.job_tools import freeze
        path = "tests/nanolize_contracts/extra/bench_export.py"
        (self.root / path).parent.mkdir(parents=True)
        (self.root / path).write_text("from extra import export\n\n\ndef bench_export():\n    \"\"\"Exporting 300 values.\"\"\"\n"
                                      "    for number in range(300):\n        export(number)\n")
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "A designed benchmark of extra")
        self.original_head = self.git("rev-parse", "HEAD")
        # extra's only check passes whatever extra does: no valid test of it. The manifest's policy for such a
        # capability is drop (stated: with none stated the job would keep it), so the job leaves it out.
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": judged.contracts.PASS})
        self.manifest["untested_capabilities"] = "drop"
        self.settings = {"tolerance_percent": 500, "repetitions": 3, "max_repairs": 2}  # no clock decides this test
        self.owner = self.controller(
            strategy="controller", controller_policy={"runner_argv": judged.contracts.PASS, "owner_attends": True},
            check_validation={"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False})
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        order = freeze.order(config)
        for tool in order[:-1]:
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        # The contract as the design wrote it: one timed criterion of core, one of extra.
        original = self.job_dir / "original-worktree"
        files = [{"path": where, "kind": "time", "capability": leaf, "reason": None,
                  "check": performance.benchmark_check({"timeout": 60}, [sys.executable, "-B"], "performance-" + leaf + "-1", leaf, where),
                  "cases": [{"function": function, "measures": sentence, "criterion": True, "calls": 3, "original_seconds": 0.0001,
                             "noise_percent": 2.0, "allowed_percent": 100, "widened": False, "slowed_percent": 90.0}]}
                 for where, leaf, function, sentence in ((BENCH_PATH, "core", "bench_read_large", SENTENCE),
                                                         (path, "extra", "bench_export", "Exporting 300 values."))]
        written = performance.build_contract(original, self.settings, ex._text_git(original, "rev-parse", "HEAD"),
                                             {"kind": "local", "node": {}}, files, {}, 1.5)
        performance.write_contract(self.job_dir, written)
        self.assertEqual(written["summary"]["criteria"], 2)
        settled = invoke(config, "settle_untested")
        self.assertEqual((settled["outcome"], settled["dropped"]), ("done", ["extra"]), settled)
        self.assertEqual(invoke(config, "capture_baseline", {"force": True})["outcome"], "ready")
        self.assertNotEqual(invoke(config, order[-1])["outcome"], "blocked")
        # The sealed contract holds core's benchmark alone, with its id, and says what is not in this edition.
        sealed = performance.contract(self.job_dir)
        self.assertEqual([(item["capability"], [case["id"] for case in item["cases"]]) for item in sealed["files"]],
                         [("core", ["perf-1"])])
        self.assertEqual((sealed["not_in_edition"], sealed["summary"]["criteria"], sorted(sealed["leaves"])),
                         ({"capabilities": ["extra"], "files": 1, "benchmarks": 1, "criteria": 1}, 1, ["core"]))
        said = [event["message"] for event in self.owner.status(self.job["job_id"])["events"]
                if event.get("codes") == ["performance_not_in_edition"]]
        self.assertEqual(said, ["The performance contract no longer holds what belongs to extra, which is not in this "
                                "edition: 1 benchmark file with 1 benchmark (1 criterion). They are not measured and are "
                                "no failure of a candidate."])
        state = read_state(config)
        self.assertIn(performance.CONTRACT, [name.rsplit("/", 1)[-1] for name in state.checkpoint["frozen_hashes"]])
        # The comparison of a candidate that has core alone measures core's benchmark, and nothing raises.
        self.runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\n"
                               "(Path(sys.argv[1]) / 'core.py').write_text(%r)\n" % judged.fixture.GOOD)
        self.assertEqual(invoke(config, "run_agent", {"role": "implement"})["outcome"], "completed")
        invoke(config, "save_candidate", {"reason": "The first implementation"})
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.assertFalse((self.job_dir / "worktree" / "extra.py").exists())
        result = invoke(config, "compare_performance")
        self.assertEqual((result["criteria"], result["error"]), (1, 0), result)
        _, record = ledger.latest(read_state(config), "performance")
        self.assertEqual([(item["id"], item["capability"]) for item in record["benchmarks"]], [("perf-1", "core")])
        self.assertNotIn(record["benchmarks"][0]["status"], ("error", "timed_out"))
        shown = performance_evidence.public(config, json.loads((self.job_dir / "plan.json").read_text()), record, sealed)
        self.assertEqual((shown["not_in_edition"], shown["criteria"]),
                         ({"capabilities": ["extra"], "files": 1, "benchmarks": 1, "criteria": 1}, 1))


if __name__ == "__main__":
    unittest.main()
