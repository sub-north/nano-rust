# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the verify and workspace tools return in a controller job (implementation plan S7, part B; controller-tools-
design 7.3 and 7.4).

- run_checks without check_names runs the owner's delivery checks alone (plan section 7, change 6): not_run with
  reason not_configured when the owner configured none, and a run of every one of them is the evidence acceptance
  reads (ledger.current), whatever its scope. timing adds each check's duration.
- compare_behavior names the checks it left unverified, by why, and the size it measured, and (decision 40) whether
  a screen cleared, as a fixed job's result does; its outcome stays unverified.
- run_workspace_agents gives each call run_agent's result fields."""
import sys
import unittest

import test_next_candidates as candidates
import test_next_workspaces as workspaces
from nanolize.job_tools import ledger, lookup, verify
from nanolize.strategies import controller

# Two owner delivery checks that pass.
GATES = [{"name": "gate-" + str(number), "argv": [sys.executable, "-c", "pass"]} for number in (1, 2)]
# A second retained check that every body passes (test_flexible_delivery's), so naming the first one is a screen.
IMPORTS = {"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"], "capabilities": ["app"],
           "compare": "exit"}


class RunChecksTests(candidates.NextJob, unittest.TestCase):
    def test_without_check_names_a_controller_job_runs_the_owners_delivery_checks_alone(self):
        self.start(max_attempts=3, candidate_checks=GATES)
        self.candidate()
        ran = self.call("run_checks")
        self.assertEqual((ran["outcome"], ran["checks"], ran["passed"], ran["scope"]), ("passed", 2, 2, "targeted"))
        record = ledger.get(self.job_dir, self.job_state().history, ran["artifact"])
        self.assertEqual(([row["name"] for row in record["results"]], record["behavior"], record["all_passed"]),
                         (["gate-1", "gate-2"], [], True))
        # Every delivery check ran: the evidence of the owner's checks acceptance reads, also beside a screen.
        self.assertEqual(ledger.current(self.job_state(), "checks")[0]["id"], ran["artifact"])
        self.call("run_checks", check_names=["candidate-check-1"])
        self.assertEqual(ledger.current(self.job_state(), "checks")[0]["id"], ran["artifact"])
        # Named, the behavior checks run as they are, as before; an empty list names nothing.
        named = self.call("run_checks", check_names=["check-1", "candidate-check-1", "candidate-check-2"])
        self.assertEqual((named["checks"], named["scope"]), (3, "full"))
        self.assertEqual(self.call("run_checks", check_names=[])["reason"], "no_target")
        self.assertNotIn("seconds", ran)
        timed = self.call("run_checks", timing=True)
        self.assertEqual(sorted(timed["seconds"]), ["candidate-check-1", "candidate-check-2"])
        self.assertTrue(all(isinstance(value, (int, float)) for value in timed["seconds"].values()))
        self.assertTrue(timed["limitations"])

    def test_without_delivery_checks_it_runs_nothing_and_says_why(self):
        self.start(max_attempts=3)
        self.candidate()
        before = self.job_state().history
        self.assertEqual(self.call("run_checks"), {"outcome": "not_run", "reason": "not_configured", "checks": 0})
        line = self.job_state().history[-1]
        self.assertEqual((line["tool"], line["status"], line.get("artifacts")), ("run_checks", "ok", None))
        self.assertEqual(ledger.current(self.job_state(), "checks"), (None, None))  # nothing was observed
        self.assertEqual(len(self.job_state().history), len(before) + 1)
        # What the tools table shows of the parameter: the controller sees timing.
        table = {item["name"]: item for item in controller._tools(self.job_state())}
        self.assertIn("timing", table["run_checks"]["params"])
        self.assertEqual(lookup("run_checks").params["properties"]["timing"]["default"], False)


class ComparisonResultTests(candidates.NextJob, unittest.TestCase):
    def test_a_comparison_names_what_it_left_unverified_and_the_size_it_measured(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=3)
        self.candidate()
        full = self.call("compare_behavior")
        self.assertEqual((full["outcome"], full["unverified"]), ("checks_passed", {}))
        report = ledger.get(self.job_dir, self.job_state().history, full["artifact"])
        size = report["actual_size"]
        self.assertEqual(full["size"], {"total_tokens": size["total_tokens"], "target_tokens": size["target_tokens"],
                                        "baseline_tokens": size["baseline_tokens"],
                                        "retained_percent": size["retained_percent"], "complete": size["complete"],
                                        "status": report["budget_status"]})
        self.assertIn(full["size"]["status"], ("met", "unmet"))
        # A screen leaves the other retained check unverified, and says why.
        screen = self.call("compare_behavior", check_names=["check-1"])
        self.assertEqual(screen["scope"], "targeted")
        self.assertEqual(sum(len(ids) for ids in screen["unverified"].values()), screen["unverified_checks"])
        self.assertIn("check-2", [alias for ids in screen["unverified"].values() for alias in ids])

    def test_a_screen_says_whether_it_cleared_and_ends_unverified_all_the_same(self):
        # Decision 40 (implementation plan, section 12): cleared was a fixed job's alone, and a controller read a clear
        # screen only as outcome unverified, which a screen also ends with when something left it unverified.
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=3)
        self.candidate("bad")  # fails check-1, passes check-2
        seen = {}
        for name, params in (("failing full", {}), ("failing screen", {"check_names": ["check-1"]})):
            seen[name] = self.call("compare_behavior", **params)
        self.candidate("good")
        for name, params in (("clear screen", {"check_names": ["check-1"]}), ("passing full", {})):
            seen[name] = self.call("compare_behavior", **params)
        self.assertEqual({name: (item["outcome"], item["scope"], item["cleared"]) for name, item in seen.items()}, {
            "failing full": ("regressed", "full", False), "failing screen": ("regressed", "targeted", False),
            "clear screen": ("unverified", "targeted", True), "passing full": ("checks_passed", "full", False)})
        # It is verify._cleared of the comparison's report, which the fixed pipeline decides by.
        state, plan = self.job_state(), candidates.read(self.job_dir / "plan.json")
        for item in seen.values():
            self.assertIs(item["cleared"], verify._cleared(plan, ledger.get(self.job_dir, state.history,
                                                                             item["artifact"])))


class WorkspaceResultTests(candidates.NextJob, unittest.TestCase):
    create = workspaces.WorkspaceTests.create
    batch = workspaces.WorkspaceTests.batch

    def test_each_workspace_call_carries_the_fields_of_an_author_calls_result(self):
        self.start(max_attempts=8)
        ids = [self.create(), self.create(), self.create()]
        batch = self.batch(ids, ["good", "util fail", "good tamper"])
        completed, failed, rejected = batch["calls"]
        own = self.call("run_agent", instructions="good")
        expected = set(own) - {"attempt", "counted", "original_overlap"}  # a workspace call takes no attempt number
        for call in (completed, failed, rejected):
            self.assertLessEqual(expected, set(call), call)
            self.assertEqual(call["outcome"], call["status"])
        self.assertEqual([call["outcome"] for call in batch["calls"]], ["completed", "failed", "rejected"])
        self.assertEqual((completed["role"], completed["mode"], failed["exit_code"]), ("implement", "initial", 7))
        self.assertEqual((rejected["reason"], rejected["codes"]), ("workspace_inputs_changed", ["workspace_inputs_changed"]))
        self.assertNotIn("reason", completed)
        # A reviewer that writes is rejected with run_agent's code for it.
        first = self.candidate()
        reviewed = self.call("run_workspace_agents", requests=[{"workspace_id": self.create(first), "role": "reviewer",
                                                                 "instructions": "bad"}])
        self.assertEqual(reviewed["calls"][0]["reason"], "reviewer_changed_files")


if __name__ == "__main__":
    unittest.main()
