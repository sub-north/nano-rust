# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Change 6.6: a check the original itself fails is no criterion for a candidate.

Before, one such check stopped a fixed job at its freeze, and where a job went on it kept every
comparison "unverified" and every candidate unaccepted, whatever the author did."""
import json
import sys
import unittest
from pathlib import Path

import test_execution as fixture
from nanolize import execution


class NotCriteriaTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def finish(self):
        controller = self.controller(max_attempts=3)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        return job, controller.status(job["job_id"])

    def test_a_job_is_accepted_on_its_other_checks_and_its_result_lists_the_one_the_original_fails(self):
        self.manifest["checks"].append({"name": "broken-on-original", "capabilities": ["core"], "compare": "exit",
                                        "argv": [sys.executable, "-B", "-c", "raise SystemExit(3)"]})
        self.write_runner()
        job, result = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        # One author call: the candidate was accepted at once, on the check that is a criterion.
        self.assertEqual(result["result"]["attempts"], 1)
        self.assertEqual(result["result"]["not_criteria"], {"checks": 1, "by_reason": {"failed_on_original": ["check-2"]}})
        report = json.loads(self.private(job, "verification.json").read_text())
        self.assertEqual(report["status"], "checks_passed")
        self.assertEqual(report["not_criteria"], [{"name": "broken-on-original", "reason": "failed_on_original"}])
        broken = next(check for check in report["checks"] if check["name"] == "broken-on-original")
        self.assertEqual((broken["status"], broken["criterion"]), ("preexisting_failure", False))  # never a pass
        self.assertIn("preexisting_failure", [issue["code"] for issue in report["issues"]])  # still said of the original
        core = next(item for item in report["capability_results"] if item["id"] == "core")
        self.assertEqual((core["status"], core["blockers"]), ("passed", []))
        # The public record names no check: a number and aliases.
        self.assertNotIn("broken-on-original", json.dumps(result["result"]))

    def test_the_delivery_report_of_such_a_job_is_made_and_shows_the_check_as_no_criterion(self):
        # Before: the report's own validation asked every retained check to have passed, so the delivery
        # of a job that had accepted its candidate beside a check the original fails had no report:
        # "Behavior acceptance requires full passing comparison evidence".
        self.manifest["checks"].append({"name": "broken-on-original", "capabilities": ["core"], "compare": "exit",
                                        "argv": [sys.executable, "-B", "-c", "raise SystemExit(3)"]})
        self.write_runner()
        job, result = self.finish()
        self.assertEqual(result["result"]["rewrite_progress"]["behavior_acceptance"], "passed", self.explain(result))
        error = self.private(job, "report-site-error.json")
        self.assertEqual(result["result"]["report_site"]["status"], "generated", error.read_text() if error.exists() else "")
        site = json.loads(self.private(job, "report-site.json").read_text())
        data = json.loads((Path(site["site_dir"]) / "data.json").read_text())
        self.assertEqual(data["rewrite_progress"]["behavior_acceptance"], "passed")
        shown = {check["name"]: (check["status"], check.get("not_criterion"))
                 for node in data["nodes"] for check in node["validation"]["checks"]}
        self.assertEqual(shown["broken-on-original"], ("preexisting_failure", "failed_on_original"))

    def test_a_criterion_that_regresses_is_still_repaired_and_the_broken_check_is_never_the_authors_task(self):
        self.manifest["checks"].append({"name": "broken-on-original", "capabilities": ["core"], "compare": "exit",
                                        "argv": [sys.executable, "-B", "-c", "raise SystemExit(3)"]})
        self.write_runner("regression")
        job, result = self.finish()
        feedback = json.loads(self.private(job, "attempts/1/repair.json").read_text())
        self.assertEqual([check["id"] for check in feedback["failed_checks"]], ["check-1"])
        self.assertEqual([item["id"] for item in feedback["not_criteria"]], ["check-2"])
        self.assertEqual(feedback["unverified_checks"], [])
        self.assertGreaterEqual(result["result"]["attempts"], 2)

    def test_a_check_that_gave_no_verdict_on_the_original_still_stops_the_job_before_authoring(self):
        # Only a check the original ran and failed is set aside. One that ran out of time there gave
        # no verdict: that is a hole in the baseline, not a reason to judge candidates without it.
        self.manifest["checks"].append({"name": "hangs-on-original", "capabilities": ["core"], "compare": "exit", "timeout": 1,
                                        "argv": [sys.executable, "-B", "-c", "import time; time.sleep(30)"]})
        controller = self.controller()
        job, config = self.direct_job(controller)
        with self.assertRaisesRegex(execution.BaselineUnusable, "did not pass its retained checks: hangs-on-original"):
            execution._pipeline(config)

    def test_a_job_whose_every_check_the_original_fails_still_stops_before_authoring(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "raise SystemExit(1)"]
        self.manifest["checks"][0].pop("runtime")
        controller = self.controller()
        job, config = self.direct_job(controller)
        with self.assertRaisesRegex(execution.BaselineUnusable, "did not pass its retained checks"):
            execution._pipeline(config)


if __name__ == "__main__":
    unittest.main()
