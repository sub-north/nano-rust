# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job tool called by hand names as private to the checks it starts (job_debug._as_worker).

A tool called by hand runs its checks in a job worker's environment, and that environment names
the job's private paths as a worker's does: in two variables (confinement.told), of which a
reader takes the array. The job here keeps its state and its original in a directory named by a
time of day, so their paths hold a colon, which the earlier variable alone cannot carry.

The check is a real process. Where this machine has a usable bubblewrap it runs in the sandbox
of a check, and the scene lies beside this file, where a sandbox shows it as it shows the
machine: the temporary directory is replaced in every sandbox.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from nanolize import check_sandbox, codex_boundary, confinement, job_debug, runtime_guard, verification

JOB = "0123456789abcdef0123456789abcdef"
# A check that says which of the files it was given it could read, and what its environment names as private.
SEES = ("import json, os, sys\n"
        "def read(path):\n    try:\n        return bool(open(path).read())\n    except OSError:\n        return False\n"
        "print(json.dumps({'read': [read(path) for path in sys.argv[1:]],\n"
        "                  'told': sorted(name for name in os.environ if 'PRIVATE' in name)}))\n")


def beside():
    """Where a scene lies that a real sandbox shows as it shows the machine: beside this file, under a name
    Git ignores. None where that is in the temporary directory too or cannot be written."""
    here = Path(__file__).resolve().parent
    return None if here.is_relative_to(os.path.realpath("/tmp")) or not os.access(here, os.W_OK) else here


class ByHandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix=".nanolize-test-", dir=beside())
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        day = self.top / "2026-11-20T15:30"  # a working root named by a time of day
        self.state, self.original, self.tree = day / "state", day / "original", self.top / "tree"
        self.baseline = self.state / "jobs" / JOB / "baseline.json"
        for path, text in ((self.baseline, "expected output\n"), (self.state / "registry.lock", ""),
                           (self.original / "core.py", "ORIGINAL = 1\n"), (self.tree / "core.py", "CANDIDATE = 1\n"),
                           (self.top / "home/notes.txt", "notes\n"), (self.top / "tmp/kept", "")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.config = {"job_dir": str(self.baseline.parent), "root": str(self.original)}
        # The account of these tests, and its temporary directory, in which a job's checks make their trees:
        # both in the scene, and neither holds the job.
        for patched in (mock.patch.dict(os.environ, {"HOME": str(self.top / "home")}),
                        mock.patch.object(tempfile, "tempdir", str(self.top / "tmp"))):
            patched.start()
            self.addCleanup(patched.stop)
        for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR",
                     "XDG_RUNTIME_DIR", "TMPDIR", check_sandbox.SWITCH,
                     confinement.PRIVATE, confinement.PRIVATE_JSON):
            os.environ.pop(name, None)
        verification._NO_TRIPWIRE.clear()
        self.addCleanup(verification._NO_TRIPWIRE.clear)

    def sees(self):
        """What a check started from here reads of the job's baseline, the original and its own tree, and
        which variables of the private paths its environment holds."""
        check = verification._checks([{"name": "sees", "timeout": 60, "argv": [
            sys.executable, "-B", "-c", SEES, str(self.baseline), str(self.original / "core.py"), "core.py"]}])[0]
        result = verification._run_process(self.tree, check)
        self.assertEqual(result["status"], "passed", result["stderr"])
        return json.loads(result["stdout"])

    def test_a_tool_called_by_hand_names_a_private_path_with_a_colon_whole(self):
        # Third review: with the line that names a job's private paths for a tool called by hand put back to the
        # list separated like PATH, no test failed: none named a path with a colon through it.
        private = codex_boundary.private_paths(self.config)
        self.assertEqual(private[:2], [str(self.state), str(self.original)])
        with job_debug._as_worker(self.config):
            told = runtime_guard.inherited()
            self.assertEqual((confinement.private(told), confinement.misnamed(told)), (private, []))
            self.assertEqual(json.loads(told[confinement.PRIVATE_JSON]), private)
            # Beside the array, the list as a worker always wrote it, for a reader that knows nothing else.
            self.assertEqual(told[confinement.PRIVATE], os.pathsep.join(private))
            # Neither is a check's to know, and neither is in what a check's environment is compared by.
            environment = runtime_guard.check_environment({"name": "sees", "argv": ["true"]})
            self.assertEqual([name for name in environment if "PRIVATE" in name], [])
        with job_debug._as_worker():  # no job: nothing is named
            told = runtime_guard.inherited()
            self.assertEqual([name for name in told if "PRIVATE" in name], [])
            self.assertEqual(confinement.private(told), [])

    def test_a_check_started_by_a_tool_called_by_hand_reads_nothing_of_a_job_in_a_path_with_a_colon(self):
        # Review: a job whose state root and original lie in a path with a colon had them hidden from no check, a
        # check of a tool called by hand among them: the list separated like PATH named half a path.
        if beside() is None:
            self.skipTest("these tests lie in the temporary directory, which every sandbox replaces")
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap on this machine")
        self.assertEqual(self.sees(), {"read": [True, True, True], "told": []})  # outside a job the attempts succeed
        with job_debug._as_worker(self.config):
            self.assertEqual(self.sees(), {"read": [False, False, True], "told": []})


if __name__ == "__main__":
    unittest.main()
