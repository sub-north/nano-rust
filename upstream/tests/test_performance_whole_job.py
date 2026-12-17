# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance from the owner's option to the delivery, in one fixed job that a real worker
runs with nothing replaced but the agents: the designers' stand-in writes a count file for the
core, the job freezes it in its performance contract and, as a count check, in its plan, the
author's first implementation looks a key up three times where the count's bound allows two, the
behavior comparison runs the count check and passes all the same, the performance comparison reads
the failed benchmark from it, the performance repair's author is told the designer's sentence, and
its implementation is measured again and delivered.

A second job's first implementation also breaks the behavior: the repair of the behavior is told
the count finding beside its failed checks, and one author call repairs both. In a third no repair
brings the count back under its bound: the job delivers with the performance gap, never as a failure.

The test is about the job's flow, so nothing in it is decided by a clock: the designers write no
timed benchmark here, and a count is compared by what its test asserts, whatever the machine is
doing. Timing is the kernel's own subject (tests/test_performance_measure.py).
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import test_auto_repair as repair
import test_execution as fixture
import test_performance_design as design
from nanolize import performance, performance_evidence, run_dashboard
from nanolize.job_tools import read_journal
from nanolize.knowledge_operations import build_agent_knowledge

# The test designers' stand-in: a test for a leaf that is asked for one, a count file for the core
# when performance files are asked for, nothing worth measuring in any other leaf; as a reviewer it
# accepts what it is shown.
DESIGNER = """import json, sys
result = sys.argv[1]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    directory = payload["directory"]
    answer = {"tests": [] if payload.get("wanted") == "performance" else [
        {"path": directory + "test_read.py", "content": %(read)r, "features": [], "knowledge_ids": []}]}
    if "performance" in payload and payload["leaf"]["id"] == "core":
        answer["performance"] = [{"path": directory + "count_reads.py", "content": %(count)r, "kind": "count"}]
    elif "performance" in payload:
        answer.update(performance=[], performance_none="It only turns a value into text.")
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""
# Three lookups of a key that is present (the bound is two), the behavior as the checks pin it.
THRICE = ("def read(config, key, default):\n    if key in config and key in config and key in config:\n"
          "        return config[key]\n    return default\n")
# The same three lookups, and no default for a key that is missing: a behavior check fails too, while
# the count test's own read of a key that is present holds, so it is the bound that it fails.
BROKEN = THRICE.replace("    return default\n", "    return None\n")
SENTENCE = "Reading a key that is present looks the key up at most twice."
COUNT = "tests/nanolize_contracts/core/count_reads.py"


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class WholeJobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private
    await_job_exit = fixture.ExecutionTests.await_job_exit
    explain = fixture.ExecutionTests.explain
    body_runner = repair.StalledRepairTests.body_runner

    def run_job(self, bodies):
        """A fixed job with performance acceptance on, as an owner starts one: the leaf test design with a
        designers' runner and a command for one designed file, and an author that writes ``bodies``."""
        (self.base / "leaf.py").write_text(DESIGNER % {"read": design.READ, "count": design.COUNT_READS})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.body_runner(list(bodies))
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        # Scope "leaves": the job measures every selected leaf, which is what these tests are about (a count
        # file its designer wrote for the leaf). A job of the default scope measures the project's own claims.
        owner = self.controller(performance={"scope": "leaves"}, check_validation={
            **design.POLICY, "strict": False, "test_template": template,
            "runner_argv": [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}"]})
        self.job = owner.submit(self.selection(owner), "whole")
        public = self.wait(owner, self.job, timeout=1800)  # a loaded machine is slow, not wrong
        # The worker journals the step that ended the job after this record: the tests read the journal.
        self.await_job_exit(owner, self.job)
        self.directory = Path(self.private(self.job, "plan.json")).parent
        return public

    def read(self, name):
        return json.loads((self.directory / name).read_text())

    def test_a_count_the_first_implementation_exceeds_is_repaired_and_the_repaired_code_is_delivered(self):
        public = self.run_job([THRICE, fixture.GOOD])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))  # no installation check, as ever
        contract = performance.contract(self.directory)
        frozen, = contract["files"]
        counted, = frozen["cases"]
        self.assertEqual((frozen["path"], frozen["kind"], counted["id"], counted["criterion"], counted["measures"]),
                         (COUNT, "count", "perf-1", True, SENTENCE))
        # The first candidate keeps the behavior and exceeds the bound: its comparison failed on the count.
        first = self.read("attempts/1/performance.json")
        benchmark, = first["benchmarks"]
        self.assertEqual((first["status"], benchmark["id"], benchmark["kind"], benchmark["status"], benchmark["reason"]),
                         ("failed", "perf-1", "count", "slower", "bound_exceeded"))
        self.assertEqual(first["original_git_head"], contract["original_git_head"])
        # The count file is a count check of the plan. The behavior comparison of that candidate ran it,
        # kept it apart from the behavior checks and passed: a failed count check fails no comparison.
        plan, compared = self.read("plan.json"), self.read("attempts/1/verification.json")
        marked, = [check for check in plan["manifest"]["checks"] if check.get("count")]
        self.assertEqual((marked["name"], marked["test_nodes"], [check["name"] for check in plan["checks"]["count"]]),
                         (frozen["check"]["name"], [COUNT], [frozen["check"]["name"]]))
        row, = compared["count_checks"]
        self.assertEqual((compared["status"], compared["verification_scope"], row["name"], row["status"]),
                         ("checks_passed", "full", marked["name"], "regressed"))
        self.assertNotIn(marked["name"], [check["name"] for check in compared["checks"]])
        # The performance comparison ran no count file: its record holds what that comparison showed.
        self.assertEqual([{key: value for key, value in item.items()} for item in first["benchmarks"]],
                         performance.count_benchmarks(contract, plan, compared))
        decision = self.read("attempts/1/repair.json")
        self.assertEqual((decision["failed_checks"], [item["status"] for item in decision["count_checks"]]), ([], ["failed"]))
        self.assertEqual((decision["next_action"], decision["reason"], decision["behavior_accepted"], decision["performance"]),
                         ("performance_repair", "retrying_performance", True, {"status": "failed", "failed": ["perf-1"]}))
        # The repair's author read the designer's sentence and what happened, and never the file.
        feedback = self.read("authoring/.nanolize-rewrite/seen-2.json")
        self.assertEqual(feedback["performance"]["findings"], [{
            "benchmark": "perf-1", "kind": "count", "capabilities": ["core"], "measures": SENTENCE,
            "result": "bound_exceeded"}])
        self.assertEqual((feedback["performance"]["status"], feedback["performance"]["repairs_left"],
                          feedback["repair_strategy"]["phase"]), ("failed", 1, "performance_repair"))
        from nanolize import source_reference
        self.assertEqual([(call["mode"], call["files"]) for call in source_reference.granted(self.directory)["calls"]],
                         [("initial", 1), ("performance_repair", 1)])
        self.assertNotIn("source_reference", feedback)  # the files are lent where the author starts, by no feedback
        self.assertNotIn("count_reads", json.dumps(feedback))
        # The repaired candidate was measured again, holds the count and is the delivery.
        called = [entry["tool"] for entry in read_journal(self.directory) if entry["kind"] == "op"]
        self.assertEqual((called.count("compare_performance"), called.count("run_agent")), (2, 2))
        # Each candidate's last verification step, right after its installation check; the decision follows it.
        measured = called.index("compare_performance")
        self.assertEqual(called[measured - 1:measured + 2],
                         ["check_installation", "compare_performance", "evaluate_acceptance"])
        second = self.read("attempts/2/performance.json")
        self.assertEqual((second["status"], second["benchmarks"][0]["status"]), ("passed", "passed"))
        result = public["result"]
        self.assertEqual(result["attempts"], 2)
        self.assertEqual({key: result["performance"][key] for key in (
            "status", "benchmarks", "criteria", "passed", "slower", "error", "timed_out", "inconclusive", "repairs",
            "rolled_back_optimizations", "by_processor_time")},
            {"status": "passed", "benchmarks": 1, "criteria": 1, "passed": 1, "slower": 0, "error": 0, "timed_out": 0,
             "inconclusive": 0, "repairs": {"used": 1, "max": 2}, "rolled_back_optimizations": 0, "by_processor_time": 0})
        self.assertEqual(result["performance"]["capabilities"], {"core": {"criteria": 1, "passed": 1, "slower": 0,
                                                                          "inconclusive": 0}})
        self.assertEqual({key: result["rewrite_progress"][key] for key in (
            "performance_acceptance", "performance_repair_attempts", "max_performance_repairs", "repair_attempts")},
            {"performance_acceptance": "passed", "performance_repair_attempts": 1, "max_performance_repairs": 2,
             "repair_attempts": 0})
        self.assertNotIn("performance not", result["summary"])
        self.assertEqual((self.directory / "worktree" / "core.py").read_text(), fixture.GOOD)
        self.assertNotIn("count_reads", json.dumps(public))  # no public record names a performance file
        # The report site was made from the same public numbers, which a page reads back unchanged.
        self.assertEqual(performance_evidence.public_view(result["performance"]), result["performance"])
        site = Path(self.read("report-site.json")["site_dir"])
        self.assertEqual(json.loads((site / "data.json").read_text())["summary"]["performance"], result["performance"])
        self.assertNotIn("count_reads", (site / "data.json").read_text() + (site / "evidence.json").read_text())
        # The run page reads the job's own records: each measured candidate's counts, the repairs and the limit.
        progress = run_dashboard._job_progress(self.directory, self.read("config.json"))
        shown = {row["n"]: row.get("performance") for row in progress["attempts"]}
        self.assertEqual((shown[1]["status"], shown[1]["slower"], shown[2]["status"], shown[2]["passed"]),
                         ("failed", 1, "passed", 1))
        self.assertEqual((progress["counters"]["performance_repair_attempts"], progress["limits"]["performance"]),
                         (1, {"tolerance_percent": 20, "max_repairs": 2}))
        self.assertNotIn("count_reads", json.dumps(progress))
        # The baseline ran the count check with the behavior checks; the page counts the behavior checks alone.
        shown = progress["freeze"]["baseline"]
        self.assertEqual((shown["total"], shown["checks"]["passed"] + shown["checks"]["not_run"] + shown["checks"]["failed"]),
                         (len(plan["manifest"]["checks"]) - 1, len(plan["manifest"]["checks"]) - 1))

    def test_a_first_implementation_that_breaks_behavior_and_a_count_has_both_repaired_by_one_call(self):
        public = self.run_job([BROKEN, fixture.GOOD])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        plan, compared = self.read("plan.json"), self.read("attempts/1/verification.json")
        marked = next(index for index, check in enumerate(plan["manifest"]["checks"], 1) if check.get("count"))
        self.assertEqual((compared["status"], compared["count_checks"][0]["status"]), ("regressed", "regressed"))
        decision = self.read("attempts/1/repair.json")
        self.assertEqual((decision["next_action"], decision["behavior_accepted"]), ("behavior_repair", False))
        self.assertTrue(decision["failed_checks"])
        self.assertNotIn("check-%d" % marked, [item["id"] for item in decision["failed_checks"]])
        # The repair of the behavior read its failed checks and, beside them, the count criterion the same
        # comparison showed failing: the sentence and the result. Nothing was measured for that code.
        feedback = self.read("authoring/.nanolize-rewrite/seen-2.json")
        self.assertTrue(feedback["failed_obligations"])
        self.assertNotIn("check-%d" % marked, [item["id"] for item in feedback["failed_obligations"]])
        told = feedback["performance"]
        self.assertEqual(told["findings"], [{"benchmark": "perf-1", "kind": "count", "capabilities": ["core"],
                                             "measures": SENTENCE, "result": "bound_exceeded"}])
        self.assertEqual((told["status"], "repairs_left" in told, feedback["repair_strategy"]["phase"]),
                         ("not_measured", False, "behavior_repair"))
        self.assertIn("fails no behavior check", told["counted"])
        # Never the count file, its test or what that test compared. The owner's record of the comparison
        # holds the assertion that failed (three lookups against a bound of two), so the words looked for
        # are there to be leaked.
        kept = json.dumps(compared["count_checks"][0]["current"])
        self.assertTrue([word for word in ("looked", "<= 2") if word in kept], kept[:2000])
        control = self.directory / "authoring" / ".nanolize-rewrite"
        read = json.dumps(feedback) + "".join((control / name).read_text() for name in ("contract.json", "reference.json")
                                              if (control / name).is_file())
        self.assertFalse([word for word in ("count_reads", "Counting", "looked", "<= 2", "test_one_lookup",
                                            plan["manifest"]["checks"][marked - 1]["name"]) if word in read])
        self.assertNotIn("check-%d" % marked, [item["id"] for item in json.loads(
            (control / "contract.json").read_text())["behavior_obligations"]])
        # One call repaired both: the repaired candidate holds the behavior and the count, and no
        # performance repair was spent.
        second = self.read("attempts/2/performance.json")
        self.assertEqual((second["status"], [item["status"] for item in second["benchmarks"]]), ("passed", ["passed"]))
        result = public["result"]
        self.assertEqual({key: result["rewrite_progress"][key] for key in (
            "performance_acceptance", "performance_repair_attempts", "repair_attempts")},
            {"performance_acceptance": "passed", "performance_repair_attempts": 0, "repair_attempts": 1})
        self.assertEqual((result["attempts"], result["performance"]["repairs"]), (2, {"used": 0, "max": 2}))
        self.assertEqual((self.directory / "worktree" / "core.py").read_text(), fixture.GOOD)

    def test_a_count_no_repair_brings_under_its_bound_is_the_performance_gap_of_the_delivery(self):
        # Three implementations that keep the behavior and look the key up three times: the first, and the
        # owner's two performance repairs.
        public = self.run_job([THRICE, THRICE + "# a second try\n", THRICE + "# a third try\n"])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))  # a gap, never a failure
        result = public["result"]
        self.assertEqual({key: result["performance"][key] for key in ("status", "criteria", "passed", "slower", "repairs")},
                         {"status": "failed", "criteria": 1, "passed": 0, "slower": 1, "repairs": {"used": 2, "max": 2}})
        self.assertIn("performance not preserved: 1 of 1 benchmarks did not hold the original's performance after 2 "
                      "performance repairs", result["summary"])
        self.assertEqual({key: result["rewrite_progress"][key] for key in (
            "performance_acceptance", "performance_repair_attempts", "repair_attempts")},
            {"performance_acceptance": "not_preserved", "performance_repair_attempts": 2, "repair_attempts": 0})
        # Every candidate passed its behavior comparison with the count check failing in it, and each
        # record is what that comparison showed.
        plan, contract = self.read("plan.json"), performance.contract(self.directory)
        for attempt in (1, 2, 3):
            compared = self.read("attempts/%d/verification.json" % attempt)
            record = self.read("attempts/%d/performance.json" % attempt)
            self.assertEqual((compared["status"], compared["count_checks"][0]["status"], record["status"]),
                             ("checks_passed", "regressed", "failed"), attempt)
            self.assertEqual(record["benchmarks"], performance.count_benchmarks(contract, plan, compared), attempt)
        self.assertEqual(result["attempts"], 3)


if __name__ == "__main__":
    unittest.main()
