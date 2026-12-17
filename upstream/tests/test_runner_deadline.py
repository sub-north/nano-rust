# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An author's process is told when it will be stopped."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

from nanolize import execution, rewrite


class RunnerDeadlineTests(unittest.TestCase):
    def _run(self, runner_timeout, seconds_left):
        with tempfile.TemporaryDirectory() as directory:
            authoring = Path(directory) / "authoring"
            (authoring / rewrite.CONTROL).mkdir(parents=True)
            argv = [sys.executable, "-c",
                    "import os, sys; sys.stdin.read(); "
                    "open('seen.txt', 'w').write(os.environ.get('NANOLIZE_RUNNER_DEADLINE', ''))"]
            before = time.time()
            code = execution._run_author(
                {"runner_timeout": runner_timeout}, before + seconds_left, authoring, Path(directory) / "runner.log",
                {"worktree": str(authoring)}, "prompt", rewrite.control_snapshot(authoring), argv)
            return code, before, (authoring / "seen.txt").read_text()

    def test_the_environment_names_the_earlier_of_the_two_limits(self):
        code, before, seen = self._run(runner_timeout=50.0, seconds_left=1000.0)
        self.assertEqual(code, 0)
        self.assertAlmostEqual(float(seen), before + 50.0, delta=5.0)
        code, before, seen = self._run(runner_timeout=1000.0, seconds_left=70.0)
        self.assertEqual(code, 0)
        self.assertAlmostEqual(float(seen), before + 70.0, delta=5.0)

    def test_the_name_is_the_documented_one(self):
        self.assertEqual(execution.RUNNER_DEADLINE, "NANOLIZE_RUNNER_DEADLINE")


if __name__ == "__main__":
    unittest.main()
