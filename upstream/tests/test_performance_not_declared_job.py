# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A whole job with performance acceptance on whose project declares no performance: the owner's
option names no claim, which is what the default scope measures. A real worker runs the fixed job
with nothing replaced but the agents. The designers are asked for no performance file, the job
freezes a contract that says that nothing is declared, no step asks for a comparison (there is
nothing it could measure), and the delivery says ``not_declared``: neither passed nor a gap.

A second job, with a claim whose capability the selection leaves no benchmark for, shows the other
case beside it: the project declares performance, the job could not hold it, and that is the gap
it always was, with the claim and its reason in the result.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import test_auto_repair as repair
import test_execution as fixture
import test_performance_design as design
from test_performance_declared import claim
from unittest.mock import patch

from nanolize import execution, leaf_test_design, performance, performance_evidence, run_dashboard
from nanolize.job_tools import read_journal
from nanolize.knowledge_operations import build_agent_knowledge

# The test designers' stand-in: a test for a leaf that is asked for one; asked for performance files it
# would write a benchmark file, and it writes down that it was asked.
DESIGNER = """import json, sys
result, log = sys.argv[1:3]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    directory = payload["directory"]
    answer = {"tests": [] if payload.get("wanted") == "performance" else [
        {"path": directory + "test_read.py", "content": %(read)r, "features": [], "knowledge_ids": []}]}
    if "performance" in payload:
        open(log, "a").write(payload["leaf"]["id"] + "\\n")
        answer.update(performance=[], performance_none="Nothing of it can be measured here.")
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class NotDeclaredJobTests(unittest.TestCase):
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

    def run_job(self, setting):
        """A fixed job with the owner's performance ``setting``, as an owner starts one, and an author that
        writes the implementation the checks hold."""
        (self.base / "leaf.py").write_text(DESIGNER % {"read": design.READ})
        self.asked = self.base / "asked-for-performance.log"
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.body_runner([fixture.GOOD])
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        owner = self.controller(performance=setting, check_validation={
            **design.POLICY, "strict": False, "test_template": template,
            "runner_argv": [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}", str(self.asked)]})
        self.job = owner.submit(self.selection(owner), "whole")
        public = self.wait(owner, self.job, timeout=1800)  # a loaded machine is slow, not wrong
        self.await_job_exit(owner, self.job)
        self.directory = Path(self.private(self.job, "plan.json")).parent
        return public

    def read(self, name):
        return json.loads((self.directory / name).read_text())

    def test_a_job_whose_project_declares_nothing_measures_nothing_and_delivers_without_a_performance_gap(self):
        public = self.run_job(True)  # on, and no claim: the default scope
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))  # no installation check, as ever
        config = self.read("config.json")
        self.assertEqual((config["performance"]["scope"], config["performance"]["claims"]), ("declared", []))
        # No designer was asked for a performance file, and the contract says that nothing is declared.
        self.assertFalse(self.asked.exists())
        contract = performance.contract(self.directory)
        self.assertEqual((contract["scope"], contract["claims"], contract["files"], contract["leaves"]), ("declared", [], [], {}))
        events = [event.get("message") or "" for event in self.read("public.json")["events"]]
        said = [text for text in events if "declares no performance" in text]
        self.assertEqual(len(said), 1, events)
        # No step asked for a comparison: the candidate's verification is that of a job without the option.
        called = [entry["tool"] for entry in read_journal(self.directory) if entry["kind"] == "op"]
        self.assertNotIn("compare_performance", called)
        self.assertEqual(called.count("run_agent"), 1)
        self.assertFalse((self.directory / "attempts/1/performance.json").exists())
        decision = self.read("attempts/1/repair.json")
        self.assertEqual((decision["next_action"], decision["behavior_accepted"], decision["performance"]),
                         (None, True, {"status": "not_declared", "failed": []}))
        # The delivery: not declared, with no claim and no number of a measurement; no gap for it, and no word of one.
        result = public["result"]
        self.assertEqual({key: result["performance"][key] for key in ("status", "scope", "claims", "benchmarks", "criteria", "repairs")},
                         {"status": "not_declared", "scope": "declared", "claims": [], "benchmarks": 0, "criteria": 0,
                          "repairs": {"used": 0, "max": 2}})
        self.assertNotIn("reason", result["performance"])
        self.assertEqual((result["rewrite_progress"]["performance_acceptance"], result["attempts"]), ("not_declared", 1))
        self.assertNotIn("performance", result["summary"].lower())
        self.assertEqual(performance_evidence.public_view(result["performance"]), result["performance"])
        site = Path(self.read("report-site.json")["site_dir"])
        self.assertEqual(json.loads((site / "data.json").read_text())["summary"]["performance"], result["performance"])
        progress = run_dashboard._job_progress(self.directory, config)
        self.assertTrue(all("performance" not in row for row in progress["attempts"]))

    def test_a_claim_that_could_not_be_measured_is_the_gap_it_always_was_and_the_result_says_why(self):
        # The claim's capability is one of the plan that the selection keeps; its designer says that nothing
        # of it can be measured here.
        declared = {**claim(1, "core"), "source": {"file": "core.py", "line": 1, "quote": "def read(config, key, default)"}}
        public = self.run_job({"claims": [declared]})
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        self.assertEqual(self.asked.read_text().split(), ["core"])  # the claim's capability, and no other leaf
        contract = performance.contract(self.directory)
        ended, = contract["claims"]
        self.assertEqual((ended["id"], ended["status"], ended["reason"], contract["files"]),
                         ("claim-1", "not_measured", "designer_declined", []))
        # The job asks for the comparison as ever; nothing can decide, which is no_criteria and the gap.
        called = [entry["tool"] for entry in read_journal(self.directory) if entry["kind"] == "op"]
        self.assertEqual(called.count("compare_performance"), 1)
        result = public["result"]
        shown, = result["performance"]["claims"]
        self.assertEqual((result["performance"]["status"], shown["id"], shown["status"], shown["reason"], shown["gpus"],
                          shown["source"]["quote"]), ("no_criteria", "claim-1", "not_measured", "designer_declined", 0, "def read(config, key, default)"))
        self.assertIn("performance not measured: no designed benchmark could be made a criterion", result["summary"])
        self.assertEqual(result["rewrite_progress"]["performance_acceptance"], "not_established")

    def test_a_job_whose_design_stops_says_that_nothing_was_measured_because_the_design_did_not_end(self):
        # A fixed job with a claim on a selected leaf, run in this process so that its design can stop: the
        # designers' entry point raises, as a session that breaks does. The step wrote the contract when it
        # began, marked as not designed. Before: the job sealed it, announced a measurement against the frozen
        # benchmarks, recorded no_criteria and delivered "no designed benchmark could be made a criterion".
        declared = {**claim(1, "core"), "source": {"file": "core.py", "line": 1, "quote": "def read(config, key, default)"}}
        (self.base / "leaf.py").write_text(DESIGNER % {"read": design.READ})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.body_runner([fixture.GOOD])
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        owner = self.controller(performance={"claims": [declared]}, check_validation={
            **design.POLICY, "strict": False, "test_template": template,
            "runner_argv": [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}", str(self.base / "asked.log")]})
        with patch.object(owner, "_launch"):
            self.job = owner.submit(self.selection(owner), "stops")
        config = json.loads(self.private(self.job, "config.json").read_text())
        self.directory = Path(config["job_dir"])
        with patch.object(leaf_test_design, "design_tests", side_effect=RuntimeError("a designer's session broke")):
            execution._pipeline(config)
        public = owner.status(self.job["job_id"])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        contract = performance.contract(self.directory)
        self.assertEqual((performance.undesigned(contract), [(row["id"], row["reason"]) for row in contract["claims"]]),
                         (True, [("claim-1", "design_not_run")]))
        # The job asks for its comparison as ever. Nothing is announced and nothing is measured: the record says why.
        called = [entry["tool"] for entry in read_journal(self.directory) if entry["kind"] == "op"]
        self.assertEqual(called.count("compare_performance"), 1)
        self.assertEqual(self.read("attempts/1/performance.json"), performance.not_evaluated("design_not_run"))
        events = [event.get("message") or "" for event in self.read("public.json")["events"]]
        self.assertFalse([text for text in events if "Measuring this candidate" in text], events)
        result = public["result"]
        shown, = result["performance"]["claims"]
        self.assertEqual((result["performance"]["status"], result["performance"]["reason"], shown["status"], shown["reason"]),
                         ("not_measured", "design_not_run", "not_measured", "design_not_run"))
        self.assertIn("performance not measured: the design of the job's benchmarks did not run to its end", result["summary"])
        self.assertNotIn("criterion", result["summary"])
        self.assertEqual(result["rewrite_progress"]["performance_acceptance"], "not_established")


if __name__ == "__main__":
    unittest.main()
