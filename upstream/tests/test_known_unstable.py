# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An owner declares checks unstable when a job starts, or while it runs."""
import io
import json
import unittest
from contextlib import redirect_stdout

import test_execution as fixture
from nanolize import execution
from nanolize.cli import main
from nanolize.job_tools import acceptance


class KnownUnstableTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def test_only_checks_of_the_job_can_be_declared(self):
        declared = self.controller(known_unstable_checks=["core-contract"])
        self.assertEqual(declared._config["known_unstable_checks"], ["core-contract"])
        self.assertNotIn("known_unstable_checks", self.controller()._config)  # nothing declared: the configuration is as it was
        for names in (["no-such-check"], "core-contract", [7]):
            with self.assertRaisesRegex(ValueError, "known_unstable_checks names checks of this job"):
                self.controller(known_unstable_checks=names)

    def test_the_owner_can_declare_a_check_while_the_job_exists(self):
        controller = self.controller()
        job, config = self.direct_job(controller)
        self.assertEqual(acceptance.known_unstable(config), set())
        answer = controller.mark_unstable(job["job_id"], ["core-contract"])
        self.assertEqual(answer["known_unstable_checks"], ["core-contract"])
        self.assertEqual(acceptance.known_unstable(config), {"core-contract"})
        self.assertEqual(json.loads(self.private(job, acceptance.KNOWN_UNSTABLE).read_text())["checks"], ["core-contract"])
        with self.assertRaises(ValueError):
            controller.mark_unstable(job["job_id"], ["someone-elses-check"])
        self.assertEqual(acceptance.known_unstable(config), {"core-contract"})  # a refused call changes nothing

    def test_the_command_declares_a_check_of_a_job_whose_review_is_no_longer_in_memory(self):
        # Before: the command loads the job's controller from its saved configuration, which has no
        # plan, and the names were checked against the plan: every job-unstable call crashed.
        self.state = self.base / "review-state" / "jobs"
        controller = self.controller()
        job, config = self.direct_job(controller)
        review = self.base / "review-state" / "reviews" / ("a" * 32)
        review.mkdir(parents=True)
        (review / "owner.json").write_text(json.dumps({"execution_state_root": str(self.state),
                                                       "owner_profile": controller._profile}))
        output = io.StringIO()
        arguments = ["job-unstable", "a" * 32, job["job_id"], "--state-root", str(self.base / "review-state"), "--json"]
        with redirect_stdout(output):
            code = main(arguments + ["--check", "core-contract"])
        self.assertEqual((code, json.loads(output.getvalue())["known_unstable_checks"]), (0, ["core-contract"]))
        self.assertEqual(acceptance.known_unstable(config), {"core-contract"})
        with redirect_stdout(io.StringIO()) as refused:
            code = main(arguments + ["--check", "no-such-check"])
        self.assertEqual((code, json.loads(refused.getvalue())["error"]), (2, "ValueError"))
        self.assertEqual(acceptance.known_unstable(config), {"core-contract"})


if __name__ == "__main__":
    unittest.main()
