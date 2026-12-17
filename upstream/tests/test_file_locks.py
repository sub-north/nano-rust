# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A state directory on a filesystem without file locks is named, with what to do about it.

Field reports (2 runs): submitting a job answered ``HTTP 503 The execution service could not accept
this job``; only the private service log showed ``OSError: [Errno 38] Function not implemented`` at
``fcntl.flock``. The filesystem is simulated: flock raises what such a mount raises.
"""
import errno
import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from nanolize import execution_server
from nanolize.execution_backends import FileLocksUnsupported, file_lock, require_file_locks


def unsupported(code=errno.ENOSYS):
    """flock on a filesystem that has no file locks."""
    return patch.object(fcntl, "flock", side_effect=OSError(code, "Function not implemented"))


class FileLockTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name) / "state"

    def test_a_filesystem_without_file_locks_is_named_with_what_to_do(self):
        for code in (errno.ENOSYS, errno.ENOTSUP, errno.ENOLCK):
            for timeout in (None, 0):
                with self.subTest(code=code, timeout=timeout), unsupported(code):
                    # Before: OSError: [Errno 38] Function not implemented.
                    with self.assertRaises(FileLocksUnsupported) as raised:
                        with file_lock(self.state / "jobs" / "registry.lock", timeout=timeout):
                            self.fail("no lock was taken")
                    message = str(raised.exception)
                    self.assertIn(str(self.state / "jobs"), message)
                    self.assertIn("does not support file locks", message)
                    self.assertIn("--state-root", message)
                    self.assertEqual(raised.exception.errno, code)
        self.assertTrue(issubclass(FileLocksUnsupported, OSError))  # callers that handle an OSError still do

    def test_no_lock_is_ever_skipped(self):
        with unsupported(), self.assertRaises(FileLocksUnsupported):
            with file_lock(self.state / "registry.lock"):
                self.fail("the body ran without its lock")

    def test_other_lock_failures_are_what_they_were(self):
        with patch.object(fcntl, "flock", side_effect=OSError(errno.EBADF, "Bad file descriptor")):
            with self.assertRaises(OSError) as raised:
                with file_lock(self.state / "registry.lock"):
                    pass
        self.assertNotIsInstance(raised.exception, FileLocksUnsupported)
        with patch.object(fcntl, "flock", side_effect=BlockingIOError(errno.EAGAIN, "held")):
            with self.assertRaisesRegex(TimeoutError, "Another process holds registry.lock"):
                with file_lock(self.state / "registry.lock", timeout=0):
                    pass

    def test_a_directory_with_file_locks_passes_the_probe_and_keeps_no_probe_file(self):
        require_file_locks(self.state)
        self.assertEqual(list(self.state.iterdir()), [])

    def test_the_probe_refuses_a_directory_without_file_locks_and_keeps_no_probe_file(self):
        with unsupported(), self.assertRaisesRegex(FileLocksUnsupported, "--state-root"):
            require_file_locks(self.state)
        self.assertEqual(list(self.state.iterdir()), [])


class ReviewStartTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.state, self.git = self.base / "state", self.base / "repository" / ".git"
        self.git.mkdir(parents=True)
        # What a controller keeps of the repository: the lock its jobs take turns on, in the repository's Git directory.
        # And, since a review asks when it starts what its Submit would be refused for, a plan that question can
        # read: execution.submission_refusals now reads the selection of every plan (a selection that retains no
        # check and can get no designed test is refused), where it read one only under a leaf test policy or
        # with performance acceptance on. This selection retains a check, so nothing refuses it.
        self.controller = Mock(_config={"active_lock": str(self.git / "nanolize-execution.lock")},
                               _plan={"checks": {"retained": ["smoke"]}}, root=str(self.base / "repository"),
                               # What a review reads of the plan to find the latest trial of this commit: none here.
                               plan={"git_head": "0" * 40, "checks": {"retained": ["smoke"]}})

    def start(self):
        with patch.object(execution_server, "ExecutionController", return_value=self.controller), \
                patch.object(execution_server.subprocess, "Popen") as started:
            try:
                return execution_server.start_execution_review(self.base / "repository", "manifest.json", self.state,
                                                               allow_execution=True, api_only=True, auth_token="t" * 32)
            finally:
                started.assert_not_called()

    def test_a_review_is_not_started_on_a_state_root_without_file_locks(self):
        with unsupported():
            # Before: the service started, and each submitted job failed with HTTP 503.
            with self.assertRaisesRegex(FileLocksUnsupported, "does not support file locks"):
                self.start()
        self.assertFalse((self.state / "reviews").exists())

    def test_a_review_is_not_started_for_a_repository_whose_git_directory_has_no_file_locks(self):
        # Review: with the state root on a filesystem that has locks and the repository's Git directory on
        # one that has none, the review started and each job ended in its worker ("The execution pipeline
        # could not complete."): the jobs of one repository take turns on a lock kept there.
        probed = []

        def probe(directory):
            probed.append(Path(directory))
            if Path(directory) == self.git:
                raise FileLocksUnsupported(38, "The filesystem of " + str(directory) + " does not support file locks")
        with patch.object(execution_server, "require_file_locks", side_effect=probe):
            with self.assertRaisesRegex(FileLocksUnsupported, str(self.git)):
                self.start()
        self.assertEqual(probed, [self.git])  # the repository's first: no state root is made for a review that cannot be
        self.assertFalse(self.state.exists())

    def test_both_directories_are_probed_and_no_probe_file_stays(self):
        probed = []

        def probe(directory):
            probed.append(Path(directory))
            require_file_locks(directory)
        with patch.object(execution_server, "require_file_locks", side_effect=probe), \
                patch.object(execution_server, "_directory", side_effect=RuntimeError("both probes passed")):
            with self.assertRaisesRegex(RuntimeError, "both probes passed"):
                self.start()
        self.assertEqual(probed, [self.git, self.state.resolve()])
        self.assertEqual((list(self.git.iterdir()), list(self.state.iterdir())), ([], []))


if __name__ == "__main__":
    unittest.main()
