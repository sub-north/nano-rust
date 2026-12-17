# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tool called by hand (job-call, job-step, MCP job_operation) runs its checks in a job worker's
environment, and only its own: the process's environment, and so every other thread's children
(the MCP server runs requests in threads), stay the owner's."""
import os
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import unittest
from unittest.mock import patch

from nanolize import execution, job_debug, runtime_guard, test_environment

CHECK = {"name": "probe", "argv": [sys.executable, "-c", "pass"]}
SHELL_ONLY = "NANOLIZE_OWNER_SHELL_ONLY"  # what the owner's shell exports and a worker never gets


class ManualEnvironmentTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {SHELL_ONLY: "1", "PIP_INDEX_URL": "https://owner.example/simple"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_manual_call_runs_its_checks_in_a_workers_environment_and_no_other_thread_does(self):
        shell = dict(os.environ)
        with patch.dict(os.environ, execution._worker_environment(), clear=True):  # a job worker's process
            worker = runtime_guard.check_environment(CHECK)
        inside, done, seen = threading.Event(), threading.Event(), {}

        def manual_call():
            with job_debug._as_worker():
                seen["check"] = runtime_guard.check_environment(CHECK)
                seen["install"] = test_environment._environment()
                inside.set()
                done.wait(10)
        thread = threading.Thread(target=manual_call)
        thread.start()
        self.assertTrue(inside.wait(10))
        try:
            # Another request of the same process meanwhile (an MCP verify or capture_baseline).
            other = runtime_guard.check_environment(CHECK)
            self.assertEqual(dict(os.environ), shell)
        finally:
            done.set()
            thread.join()
        self.assertEqual(seen["check"], worker)
        self.assertNotIn(SHELL_ONLY, seen["check"])
        self.assertNotIn("PIP_INDEX_URL", seen["install"])  # an environment preparation, as a worker's
        self.assertEqual(other[SHELL_ONLY], "1")
        self.assertEqual(test_environment._environment()["PIP_INDEX_URL"], "https://owner.example/simple")
        # Two manual calls may run at once in one process: each gives its checks a worker's environment.
        with job_debug._as_worker(), job_debug._as_worker():
            self.assertEqual(runtime_guard.check_environment(CHECK), worker)
        self.assertEqual(dict(os.environ), shell)

    def test_a_pool_a_manual_call_starts_runs_its_checks_in_the_calls_environment(self):
        with job_debug._as_worker(), ThreadPoolExecutor(max_workers=2) as pool:
            inherited = list(pool.map(runtime_guard.inheriting(lambda _: runtime_guard.check_environment(CHECK)),
                                      range(2)))
            plain = list(pool.map(lambda _: runtime_guard.check_environment(CHECK), range(2)))
        self.assertEqual([SHELL_ONLY in env for env in inherited], [False, False])
        self.assertEqual([SHELL_ONLY in env for env in plain], [True, True])  # what inheriting carries over


if __name__ == "__main__":
    unittest.main()
