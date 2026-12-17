# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No job tool runs a task.

No job tool designs a task, runs or grades a trial of one, or measures what a task costs on a
candidate, and job_tools has no module of such tools.
"""
from __future__ import annotations

import importlib.util
import unittest

from nanolize import job_tools

TASK_TOOLS = ("prepare_tasks", "compare_task_effort", "design_tasks", "save_task_suite", "run_task_trial",
              "grade_task_trial", "compare_task_trials")


class TaskToolTests(unittest.TestCase):
    def test_no_job_tool_prepares_runs_or_measures_a_task(self):
        for name in TASK_TOOLS:
            with self.subTest(name):
                self.assertIsNone(job_tools.lookup(name))
        self.assertEqual({tool.stage for tool in job_tools.tools()}, {"freeze", "rewrite", "verify", "deliver"})
        self.assertIsNone(importlib.util.find_spec("nanolize.job_tools.tasks"))
        # Such a name is refused as any name no tool has, before the job is read.
        with self.assertRaisesRegex(ValueError, "Unknown job tool: run_task_trial"):
            job_tools.invoke({"job_dir": "unused"}, "run_task_trial", {"task_id": "modify", "arm": "original"})


if __name__ == "__main__":
    unittest.main()
