# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The parallel test runner: every test runs exactly once, and a failure fails the run."""
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_tests.py"
spec = importlib.util.spec_from_file_location("run_tests", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
SLOW = "test_repair_policy.MixedAdaptationTests"
OK = "class OkTests(unittest.TestCase):\n" + "".join("    def test_%s(self): pass\n" % name for name in ("one", "two", "three"))
# A test that never ends: it ignores interrupts (STUBBORN), writes its process id beside its module and starts a HELPER.
HANG = """class {name}(unittest.TestCase):
    def test_never_ends(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN if os.environ.get("STUBBORN") else signal.default_int_handler)
        Path(__file__).with_name("{name}.pid").write_text(str(os.getpid()))
        helper = os.environ.get("HELPER") and subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        Path(__file__).with_name("{name}.helper").write_text(str(helper.pid) if helper else "")
        time.sleep(120)
"""
LEAVES = """class Leaves(unittest.TestCase):
    def test_passes_and_leaves_a_helper_that_holds_its_output(self):
        helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        Path(__file__).with_name("Leaves.helper").write_text(str(helper.pid))
"""


class RunTestsTests(unittest.TestCase):
    def tree(self, **modules):
        """A copy of the runner beside a tests directory of its own, which holds only ``modules``."""
        root = Path(tempfile.mkdtemp(prefix="nanolize-run-tests-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for name in ("scripts", "tests"):
            (root / name).mkdir()
        shutil.copy(SCRIPT, root / "scripts")
        for name, body in modules.items():
            (root / "tests" / (name + ".py")).write_text(
                "import os, signal, subprocess, sys, time, unittest\nfrom pathlib import Path\n" + body)
        return root

    @staticmethod
    def launch(root, *arguments, **options):
        return subprocess.run([sys.executable, str(root / "scripts" / "run_tests.py"), "-j", "2", *arguments],
                              capture_output=True, text=True, timeout=60, **options)

    def gone(self, pid):
        """Wait until process ``pid`` has ended (a killed orphan is a zombie until it is reaped)."""
        deadline = time.monotonic() + 20
        while True:
            try:
                state = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()[0]
            except OSError:
                return
            self.assertTrue(state == "Z" or time.monotonic() < deadline, "process " + str(pid) + " is still running")
            if state == "Z":
                return
            time.sleep(0.05)

    def test_a_slow_class_is_split_into_processes_that_run_each_of_its_tests_once(self):
        expected = sorted(test.id() for test in runner._cases(unittest.defaultTestLoader.loadTestsFromName(SLOW)))
        units = runner.units(["test_repair_policy"], {SLOW: 3 * runner.SPLIT})
        split = [names for names, _, _ in units if names[0].startswith(SLOW + ".")]
        self.assertGreater(len(split), 1)
        self.assertEqual(sorted(name for names in split for name in names), expected)
        # Every other class of the module is one process, named by the class; the slowest come first.
        whole = [names for names, _, _ in units if not names[0].startswith(SLOW)]
        self.assertTrue(whole and all(len(names) == 1 and names[0].startswith("test_repair_policy.") for names in whole))
        self.assertEqual([seconds for _, seconds, _ in units], sorted((seconds for _, seconds, _ in units), reverse=True))
        self.assertEqual(runner.units([SLOW], {}), [([SLOW], 1, expected)])  # not recorded as slow: one process

    def test_a_module_that_cannot_be_imported_is_still_run_so_its_error_is_reported(self):
        self.assertEqual(runner.units(["test_no_such_module"], {}),
                         [(["test_no_such_module"], 1, ["unittest.loader._FailedTest.test_no_such_module"])])

    def test_a_test_named_alone_runs_alone_and_each_given_name_is_run(self):
        one, two = [test.id() for test in runner._cases(unittest.defaultTestLoader.loadTestsFromName(SLOW))][:2]
        # Before: a named test ran its whole class, and names of one class were merged into one run of it.
        self.assertEqual(runner.units([two, one, two], {}), [([two], 1, [two]), ([one], 1, [one]), ([two], 1, [two])])
        root = self.tree(test_ok=OK)
        alone = self.launch(root, "test_ok.OkTests.test_two")
        self.assertEqual(alone.returncode, 0, alone.stdout + alone.stderr)
        self.assertIn("Ran 1 tests in ", alone.stdout)
        twice = self.launch(root, "test_ok", "test_ok.OkTests", "test_ok.OkTests.test_two")  # as unittest runs them
        self.assertIn("Ran 7 tests in ", twice.stdout)

    def test_a_name_that_matches_nothing_fails_the_run(self):
        # Before: the name was run as its last part ("json", a module without tests) and the run passed.
        self.assertEqual(runner.units([SLOW + ".json"], {}), [([SLOW + ".json"], 1, ["unittest.loader._FailedTest.json"])])
        missing = self.launch(self.tree(test_ok=OK), "test_ok.OkTests.json", "test_ok.OkTests.test_one")
        self.assertEqual(missing.returncode, 1, missing.stdout)
        self.assertIn("type object 'OkTests' has no attribute 'json'", missing.stdout)
        self.assertIn("Ran 2 tests in ", missing.stdout)  # the loader's stand-in for the name, and the test
        self.assertIn("FAILED (processes=1)", missing.stdout)

    def test_a_process_that_loads_other_tests_than_planned_fails(self):
        root = self.tree(test_ok=OK)
        ids = ["test_ok.OkTests.test_" + name for name in ("one", "three", "two")]
        with patch.object(runner, "TESTS", root / "tests"):
            planned = runner.run((["test_ok.OkTests"], 1, ids), 60, None)
            other = runner.run((["test_ok.OkTests"], 1, ids[:2]), 60, None)  # the class has a test more
        self.assertEqual((planned["code"], planned["ran"], "tests" in planned), (0, 3, False))
        self.assertEqual((other["code"], other["ran"]), (1, 3))
        self.assertIn("loaded 3 tests, not the 2 planned for it. Not in both: test_ok.OkTests.test_two", other["output"])

    def test_the_result_is_read_after_an_unfinished_line_and_beside_bytes_that_are_not_text(self):
        root = self.tree(test_ok=OK, test_odd="""class Unfinished(unittest.TestCase):
    def test_leaves_a_line_unfinished(self):
        sys.stdout.write("progress: 100%")
class RawBytes(unittest.TestCase):
    def test_writes_bytes_that_are_not_utf8(self):
        sys.stdout.flush()
        sys.stdout.buffer.write(b"\\xff\\xfe raw\\n")
        self.fail("shown")
""")
        # Before: the unfinished line hid the result (a passing class failed), and the bytes ended the whole run.
        passed = self.launch(root, "test_odd.Unfinished", "test_ok")
        self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
        self.assertIn("Ran 4 tests in ", passed.stdout)
        failed = self.launch(root, "test_odd.RawBytes", "test_ok")
        self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
        self.assertIn("\ufffd\ufffd raw\n", failed.stdout)
        self.assertIn("Ran 4 tests in ", failed.stdout)
        self.assertIn("FAILED (processes=1)", failed.stdout)

    def test_a_process_that_times_out_is_killed_with_its_helper_and_a_finished_one_waits_for_none(self):
        root = self.tree(test_hang=HANG.format(name="Hangs") + LEAVES)
        pid = lambda name: int((root / "tests" / name).read_text())  # noqa: E731
        self.addCleanup(lambda: subprocess.run(["kill", "-KILL", str(pid("Leaves.helper"))], capture_output=True))
        # Before: a timeout killed only the process, so its helper lived on, and a process that had
        # finished was waited for (and timed out) while a helper still held its output.
        late = self.launch(root, "--timeout", "5", env={**os.environ, "HELPER": "1"})
        self.assertEqual(late.returncode, 1, late.stdout + late.stderr)
        self.assertIn("No result after 5 seconds; the process was killed.", late.stdout)
        self.assertIn("Ran 1 tests in ", late.stdout)
        self.assertIn("FAILED (processes=1)", late.stdout)
        for name in ("Hangs.pid", "Hangs.helper"):
            self.gone(pid(name))

    def begun(self, root, **environment):
        """A run of the tests under ``root``, one process at a time, once the first test has begun."""
        process = subprocess.Popen([sys.executable, str(root / "scripts" / "run_tests.py"), "-j", "1"], text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, **environment})
        self.addCleanup(lambda: (process.poll() is None and os.killpg(process.pid, signal.SIGKILL), process.wait(),
                                 process.stdout.close()))
        deadline = time.monotonic() + 30
        while not list((root / "tests").glob("*.helper")):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        return process

    def test_an_interrupt_stops_the_running_tests_and_starts_no_others(self):
        root = self.tree(test_hang=HANG.format(name="First") + HANG.format(name="Second"))
        # Each process is in a session of its own, so a Ctrl-C at the terminal reaches only the runner.
        process = self.begun(root)
        os.kill(process.pid, signal.SIGINT)
        self.assertEqual(process.wait(timeout=30), 130)
        self.assertIn("Interrupted", process.stdout.read())
        started, = (root / "tests").glob("*.pid")  # the other process never started
        self.gone(int(started.read_text()))

    def test_a_second_interrupt_kills_a_test_that_ignores_the_first(self):
        root = self.tree(test_hang=HANG.format(name="Stubborn"))
        process = self.begun(root, STUBBORN="1")
        os.kill(process.pid, signal.SIGINT)
        self.assertTrue(any("Interrupted" in line for line in process.stdout))  # handled, and the test lives on
        os.kill(process.pid, signal.SIGINT)
        self.assertEqual(process.wait(timeout=30), 130)
        self.gone(int((root / "tests" / "Stubborn.pid").read_text()))

    def test_the_run_counts_its_tests_and_fails_when_any_process_fails(self):
        def run(*names):
            return subprocess.run([sys.executable, str(SCRIPT), "-j", "2", *names], capture_output=True, text=True, timeout=300)
        count = len(list(runner._cases(unittest.defaultTestLoader.loadTestsFromName(SLOW))))
        passed = run(SLOW)
        self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
        self.assertIn("Ran " + str(count) + " tests in ", passed.stdout)
        self.assertTrue(passed.stdout.rstrip().endswith("OK"), passed.stdout)
        failed = run(SLOW, "test_no_such_module")
        self.assertEqual(failed.returncode, 1, failed.stdout)
        self.assertIn("No module named 'test_no_such_module'", failed.stdout)  # the failing process's output is shown
        self.assertIn("FAILED (processes=1)", failed.stdout)


if __name__ == "__main__":
    unittest.main()
