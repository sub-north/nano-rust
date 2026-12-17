# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`nanolize stop`: which processes it finds, which it signals, and in what order.

Every test lists only processes it spawned (``stop._pids`` is patched for the whole class),
so no real job, page, service or MCP server of the user is ever signalled.
"""

import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from nanolize import mcp_server, stop
from nanolize.cli import main
from nanolize.runtime import PINNED

SLEEP = "import time; print(flush=True); time.sleep(60)"  # the empty line says it is ready
IGNORE_TERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(60)"
JOB = ("-m", "nanolize.execution", "--worker", "/state/jobs/jobs/x/config.json")
REVIEW = ("-m", "nanolize.execution_server", "--worker")
PAGE = ("-m", "nanolize.run_dashboard", "--worker")
MCP = ("-m", "nanolize", "plugin-serve", "--expected-version", "1.0")
INSTALLER = ("-m", "nanolize.test_environment", "--worker", "/runs/demo/test-env", "env-0123456789ab")


class StopTests(unittest.TestCase):
    def setUp(self):
        self.pids = []
        self.enterContext(patch.object(stop, "_pids", lambda: list(self.pids)))
        home = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-stop-")))
        self.base = home
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(home)}))

    def spawn(self, *words, code=SLEEP, runtime=None):
        """A sleeping child whose command line carries ``words``; ``python -c CODE`` ignores them."""
        environment = {key: value for key, value in os.environ.items() if key not in {PINNED, "PYTHONPATH"}}
        if runtime:
            environment[PINNED] = runtime
        process = subprocess.Popen([sys.executable, "-c", code, *words], env=environment, stdout=subprocess.PIPE)
        self.addCleanup(lambda: (process.kill(), process.wait(), process.stdout.close()))
        process.stdout.readline()
        self.pids.append(process.pid)
        return process

    def actions(self, result):
        return {item["pid"]: (item["kind"], item["code"], item["action"]) for item in result["processes"]}

    def test_command_lines_are_classified_and_others_ignored(self):
        cases = {"job": [sys.executable, *JOB], "review_service": [sys.executable, "-I", *REVIEW],
                 "run_page": [sys.executable, "-c", SLEEP, *PAGE], "mcp_server": [sys.executable, *MCP]}
        for kind, argv in cases.items():
            self.assertEqual(stop._kind(argv), kind, argv)
        # The worker of a test environment's installation, as test_environment._launch starts it. Before, a stop
        # did not know it, and an installation went on (for up to two hours) after everything else had stopped.
        self.assertEqual(stop._kind([sys.executable, "-P", *INSTALLER]), "environment_installer")
        self.assertIsNone(stop._kind([sys.executable, "-m", "nanolize.test_environment"]))  # no worker: not ours to stop
        for argv in (["/venv/bin/nanolize", "plugin-serve"], ["/venv/bin/python3.11", "/venv/bin/nanolize", "plugin-serve"]):
            self.assertEqual(stop._kind(argv), "mcp_server", argv)
        for argv in ([sys.executable, "-m", "nanolize.execution"], ["grep", "nanolize", "plugin-serve"],
                     ["bash", "-c", "python -m nanolize.run_dashboard --worker"], ["/venv/bin/nanolize", "serve"],
                     [sys.executable, "-m", "nanolize", "run-dashboard"], ["sh", "-m", "nanolize.execution", "--worker"], []):
            self.assertIsNone(stop._kind(argv), argv)

    def test_dry_run_lists_and_signals_nothing(self):
        job, page, mcp = self.spawn(*JOB), self.spawn(*PAGE), self.spawn(*MCP)
        (self.base / "config.toml").write_text('\n[projects."/s/jobs/jobs/' + "a" * 32 + '/authoring"]\ntrust_level = "trusted"\n')
        result = stop.stop_processes(dry_run=True)
        self.assertEqual(self.actions(result), {job.pid: ("job", "other", "would_cancel"),
                                                page.pid: ("run_page", "other", "would_stop"),
                                                mcp.pid: ("mcp_server", "other", "would_stop")})
        self.assertEqual(len(result["codex_trust_entries"]), 1)
        time.sleep(0.2)
        self.assertEqual([process.poll() for process in (job, page, mcp)], [None, None, None])
        self.assertIn("trusted", (self.base / "config.toml").read_text())

    def test_jobs_are_cancelled_first_then_services_pages_and_old_mcp_servers_stop(self):
        mcp, page, review, job = self.spawn(*MCP), self.spawn(*PAGE), self.spawn(*REVIEW), self.spawn(*JOB)
        installer = self.spawn(*INSTALLER)
        (self.base / "config.toml").write_text('\n[projects."/s/jobs/jobs/' + "a" * 32 + '/authoring"]\ntrust_level = "trusted"\n')
        signalled, kill = [], os.kill
        with patch.object(stop.os, "kill", lambda pid, signum: (signalled.append(pid), kill(pid, signum))):
            result = stop.stop_processes()
        self.assertEqual(signalled, [job.pid, installer.pid, review.pid, page.pid, mcp.pid])
        self.assertEqual(installer.wait(5), -signal.SIGTERM)
        self.assertEqual(self.actions(result), {job.pid: ("job", "other", "cancelled"),
                                                installer.pid: ("environment_installer", "other", "stopped"),
                                                review.pid: ("review_service", "other", "stopped"),
                                                page.pid: ("run_page", "other", "stopped"),
                                                mcp.pid: ("mcp_server", "other", "stopped")})
        self.assertEqual([process.wait(5) for process in (job, review, page, mcp)], [-signal.SIGTERM] * 4)
        self.assertEqual((self.base / "config.toml").read_text(), "")
        self.assertIn("1 cancelled, 4 stopped", result["summary"])

    def test_mcp_servers_on_the_callers_code_are_kept_unless_all_is_asked(self):
        current = self.spawn(*MCP, runtime=stop._runtime())
        other = self.spawn(*MCP, runtime=str(Path(stop._runtime()).with_name("0.7.0-0123456789abcdef")))
        unpinned = self.spawn(*MCP)
        result = stop.stop_processes()
        self.assertEqual(self.actions(result), {current.pid: ("mcp_server", "current", "kept"),
                                                other.pid: ("mcp_server", "other", "stopped"),
                                                unpinned.pid: ("mcp_server", "other", "stopped")})
        self.assertIsNone(current.poll())
        result = stop.stop_processes(include_current=True)
        self.assertEqual(self.actions(result), {current.pid: ("mcp_server", "current", "stopped")})
        self.assertEqual(current.wait(5), -signal.SIGTERM)

    def test_the_caller_and_its_ancestors_are_never_touched(self):
        child = self.spawn(*PAGE)
        self.pids += [os.getpid(), os.getppid()]
        self.assertLessEqual({os.getpid(), os.getppid()}, stop._protected())
        with patch.object(stop, "_kind", return_value="run_page"):  # even if they looked like run pages
            result = stop.stop_processes(dry_run=True)
        self.assertEqual([item["pid"] for item in result["processes"]], [child.pid])

    def test_a_process_whose_identity_changed_is_not_signalled(self):
        child = self.spawn(*PAGE)
        found = stop.find_processes()
        found[0]["identity"] = {**found[0]["identity"], "start": "1"}  # as if its PID now belonged to another process
        with patch.object(stop, "find_processes", return_value=found):
            result = stop.stop_processes()
        self.assertEqual(result["processes"][0]["action"], "stopped")  # the process found is gone
        time.sleep(0.2)
        self.assertIsNone(child.poll())

    def test_a_job_that_ignores_sigterm_is_reported_and_never_killed_while_services_are(self):
        job, page = self.spawn(*JOB, code=IGNORE_TERM), self.spawn(*PAGE, code=IGNORE_TERM)
        with patch.object(stop, "JOB_WAIT", 0.3), patch.object(stop, "SERVICE_WAIT", 0.3):
            result = stop.stop_processes()
        self.assertEqual(self.actions(result), {job.pid: ("job", "other", "still_running"),
                                                page.pid: ("run_page", "other", "stopped")})
        self.assertIsNone(job.poll())
        self.assertEqual(page.wait(5), -signal.SIGKILL)

    def test_cli_and_mcp_expose_the_same_operation(self):
        job, mcp = self.spawn(*JOB, code=IGNORE_TERM), self.spawn(*MCP)
        planned = {job.pid: ("job", "other", "would_cancel"), mcp.pid: ("mcp_server", "other", "would_stop")}
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["stop", "--dry-run", "--json"]), 0)
        self.assertEqual(self.actions(json.loads(output.getvalue())), planned)
        self.assertEqual(self.actions(mcp_server.stop_nanolize_processes(dry_run=True)), planned)
        output = io.StringIO()
        with redirect_stdout(output):
            main(["stop", "--dry-run"])
        self.assertIn(f"- would cancel job {job.pid}", output.getvalue())
        self.assertIn("Dry run: 1 would cancel, 1 would stop", output.getvalue())
        with patch.object(stop, "JOB_WAIT", 0.3), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["stop", "--json"]), 1)  # the job is still running
        self.assertIsNone(job.poll())

    def test_other_systems_get_a_clear_error(self):
        with patch.object(stop, "_MACOS", False), patch.object(Path, "is_file", return_value=False), \
             self.assertRaisesRegex(RuntimeError, "Linux and macOS only"):
            stop.find_processes()


if __name__ == "__main__":
    unittest.main()
