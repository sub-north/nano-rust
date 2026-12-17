# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The program that times the benchmark functions of one file (benchmark_runner)."""
import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import benchmark_runner, performance

SOURCE = Path(benchmark_runner.__file__).read_text()
FILE = '''import os

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.log")


def note(word):
    with open(LOG, "a") as stream:
        stream.write(word + "\\n")


def bench_second():
    """Defined first in the file."""
    note("second")


def setup_first():
    note("setup")
    return [1, 2, 3]


def bench_first(data):
    """Defined after bench_second."""
    assert data == [1, 2, 3]
    note("first")


def helper_not_a_benchmark():
    note("helper")
'''


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_file(self, text, **options):
        (self.root / "bench_file.py").write_text(text)
        report = self.root / "report.json"
        done = subprocess.run([sys.executable, "-B", "-c", SOURCE, "bench_file.py", str(report), json.dumps(options)],
                              cwd=self.root, capture_output=True, text=True, timeout=120)
        return done, json.loads(report.read_text())

    def calls(self):
        return (self.root / "calls.log").read_text().split()

    def test_every_benchmark_function_is_called_once_untimed_and_then_as_often_as_asked_in_file_order(self):
        done, report = self.run_file(FILE, calls={"bench_second": 3, "bench_first": 4})
        self.assertEqual((done.returncode, report["loaded"], report["complete"]), (0, True, True), done.stderr)
        self.assertEqual([(case["name"], case["calls"], len(case["seconds"])) for case in report["cases"]],
                         [("bench_second", 3, 3), ("bench_first", 4, 4)])
        # One call that is not timed, then the timed ones; what setup_<name> builds is built before every
        # call and passed as data; a function that is no bench_ function is never called.
        self.assertEqual(self.calls(), ["second"] * 4 + ["setup", "first"] * 5)
        for case in report["cases"]:
            # Two times of every call: the seconds that passed and the processor time the process used.
            for key in ("seconds", "processor_seconds"):
                self.assertEqual(len(case[key]), case["calls"])
                self.assertTrue(all(isinstance(item, float) and item >= 0 for item in case[key]))
            self.assertEqual(sorted(case), ["calls", "first_seconds", "name", "processor_seconds", "seconds"])
        self.assertEqual(performance.read(self.root / "report.json")["cases"]["bench_first"]["calls"], 4)

    def test_the_time_of_a_call_is_the_call_alone_without_what_setup_builds(self):
        text = ("import time\n\n\ndef setup_work():\n    time.sleep(1.0)\n\n\n"
                "def bench_work(data):\n    time.sleep(0.02)\n")
        _, report = self.run_file(text, calls={"bench_work": 3})
        seconds = report["cases"][0]["seconds"]
        # Never shorter than the call's own wait, and far from the second the setup waits (half of
        # it would take a machine that keeps a process from running for half a second, three times).
        self.assertTrue(all(item >= 0.02 for item in seconds), seconds)
        self.assertLess(sorted(seconds)[1], 0.5, seconds)
        # A call that only waits uses next to no processor time: the second clock does not count the waiting.
        self.assertLess(sorted(report["cases"][0]["processor_seconds"])[1], 0.015, report["cases"][0])

    def test_a_function_without_a_number_of_calls_gets_one_from_how_long_a_call_takes(self):
        # A wait is never shorter than asked: four calls of 0.05 s would fill a sample, so the least
        # number is taken, whatever the machine adds to a wait (short of half a second, three times).
        text = ("import time\n\n\ndef bench_long():\n    time.sleep(0.05)\n\n\ndef bench_short():\n    pass\n")
        _, report = self.run_file(text, sample_seconds=0.2)
        self.assertEqual({case["name"]: case["calls"] for case in report["cases"]},
                         {"bench_long": benchmark_runner.MIN_CALLS, "bench_short": benchmark_runner.MAX_CALLS})
        # A call of more than half a second is timed three times at least, not five: a moment of
        # being held up changes it little, and every call of it is long.
        _, report = self.run_file("import time\n\n\ndef bench_very_long():\n    time.sleep(0.6)\n", sample_seconds=0.2)
        self.assertEqual(report["cases"][0]["calls"], benchmark_runner.LONG_CALLS)
        # The number is fixed from the shortest of three calls: one call that was held up does not
        # make every later run call the function too rarely.
        text = ("import os, time\nCALLS = []\n\n\ndef bench_held_up_once():\n    CALLS.append(1)\n"
                "    time.sleep(0.4 if len(CALLS) == 2 else 0.004)\n")
        _, report = self.run_file(text, sample_seconds=0.2)
        # About 0.2 / 0.004 = 50 calls. From the call that was held up it would be 0.2 / 0.4, which is
        # the least number (5); the bound leaves room for a machine on which a wait of 4 ms takes 13.
        self.assertGreaterEqual(report["cases"][0]["calls"], 15)

    def test_what_setup_takes_counts_when_the_number_of_calls_is_fixed(self):
        # Before: the number came from the timed part alone, so a setup of milliseconds before a call
        # of microseconds gave a thousand calls and a run of seconds for a fraction of a millisecond timed.
        text = ("import time\n\n\ndef setup_quick():\n    time.sleep(0.02)\n\n\ndef bench_quick(data):\n    pass\n")
        _, report = self.run_file(text, sample_seconds=0.2)
        self.assertLessEqual(report["cases"][0]["calls"], 12)  # about 0.2 / 0.02, never the thousand of an empty call
        self.assertGreaterEqual(report["cases"][0]["calls"], benchmark_runner.MIN_CALLS)

    def test_only_the_functions_asked_for_are_called(self):
        _, report = self.run_file(FILE, calls={"bench_first": 3}, only=["bench_first"])
        self.assertEqual([case["name"] for case in report["cases"]], ["bench_first"])
        self.assertNotIn("second", self.calls())

    def test_a_function_that_raises_is_recorded_by_the_type_of_what_it_raised_and_the_others_are_timed(self):
        text = ("def bench_broken():\n    raise ValueError('a secret message')\n\n\n"
                "def setup_unbuilt():\n    raise KeyError('x')\n\n\ndef bench_unbuilt(data):\n    pass\n\n\n"
                "def bench_exits():\n    raise SystemExit(3)\n\n\ndef bench_fine():\n    pass\n")
        done, report = self.run_file(text, calls={"bench_fine": 3})
        self.assertEqual(done.returncode, 1)
        self.assertEqual(report["cases"][:3], [
            {"name": "bench_broken", "error": {"type": "ValueError", "importing": False}},
            {"name": "bench_unbuilt", "error": {"type": "KeyError", "importing": False}},
            {"name": "bench_exits", "error": {"type": "SystemExit", "importing": False}}])
        self.assertEqual((report["cases"][3]["name"], report["cases"][3]["calls"], report["complete"]), ("bench_fine", 3, True))
        self.assertNotIn("secret", json.dumps(report))  # the report holds the type alone
        self.assertIn("a secret message", done.stderr)  # the traceback goes where any program's goes

    def test_a_file_that_does_not_load_has_no_case(self):
        done, report = self.run_file("import a_module_that_is_not_there\n\n\ndef bench_x():\n    pass\n")
        self.assertEqual((done.returncode, report["loaded"], report["cases"]), (1, False, []))
        self.assertEqual(report["error"]["type"], "ModuleNotFoundError")
        self.assertNotIn("complete", report)
        self.assertEqual(performance.read(self.root / "report.json"),
                         {"loaded": False, "complete": False, "error": report["error"], "cases": {}})

    def test_the_report_is_written_after_every_function_so_a_stopped_run_leaves_what_it_reached(self):
        text = "import os\n\n\ndef bench_done():\n    pass\n\n\ndef bench_dies():\n    os._exit(7)\n"
        done, report = self.run_file(text, calls={"bench_done": 3, "bench_dies": 3})
        self.assertEqual(done.returncode, 7)
        self.assertEqual(([case["name"] for case in report["cases"]], "complete" in report), (["bench_done"], False))

    def test_a_first_call_beyond_the_limit_is_not_timed(self):
        text = "import time\n\n\ndef bench_slow():\n    time.sleep(1.0)\n\n\ndef bench_fast():\n    pass\n"
        _, report = self.run_file(text, calls={"bench_fast": 3}, max_call_seconds=0.5)
        self.assertEqual(sorted(report["cases"][0]), ["name", "too_slow"])
        self.assertGreaterEqual(report["cases"][0]["too_slow"], 1.0)  # a wait is never shorter than asked
        self.assertEqual(report["cases"][1]["calls"], 3)  # an empty call is far from half a second on any machine
        # A first call pays for what only a first call pays for (an import, a cache): the limit is held
        # against the call after it. Before: a slow first call alone made the function too slow.
        text = ("import time\nCALLS = []\n\n\ndef bench_warms_up():\n    CALLS.append(1)\n"
                "    time.sleep(1.0 if len(CALLS) == 1 else 0)\n")
        _, report = self.run_file(text, calls={"bench_warms_up": 3}, max_call_seconds=0.5)
        self.assertEqual((report["cases"][0]["calls"], "too_slow" in report["cases"][0]), (3, False))

    def test_what_a_workload_prints_goes_nowhere(self):
        text = ("import os, sys\n\n\ndef bench_loud():\n    print('x' * 100000)\n    sys.stderr.write('y' * 100000)\n"
                "    os.write(1, b'z' * 100000)\n")
        done, report = self.run_file(text, calls={"bench_loud": 3})
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))
        self.assertEqual(report["cases"][0]["calls"], 3)

    def test_the_runner_keeps_to_the_standard_library_and_to_syntax_an_old_interpreter_reads(self):
        tree = ast.parse(SOURCE, feature_version=(3, 4))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertLessEqual(imported, set(sys.stdlib_module_names))
        self.assertNotIn("nanolize", imported)
        self.assertTrue(SOURCE.isascii())
        self.assertFalse([node for node in ast.walk(tree) if isinstance(node, (ast.JoinedStr, ast.NamedExpr))])


class ReportTests(unittest.TestCase):
    """What the verifier believes of a report the process under test wrote."""

    def read(self, value):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(value if isinstance(value, str) else json.dumps(value))
            return performance.read(path)

    def test_a_report_that_is_not_the_runners_says_nothing(self):
        case = {"name": "bench_x", "calls": 3, "seconds": [0.1, 0.1, 0.1], "processor_seconds": [0.1, 0.1, 0.09],
                "first_seconds": 0.1}
        good = {"schema_version": 1, "loaded": True, "complete": True, "cases": [case]}
        self.assertEqual(self.read(good), {"loaded": True, "complete": True, "error": None, "cases": {"bench_x": case}})
        nothing = {"loaded": False, "complete": False, "error": None, "cases": {}}
        for bad in ("not json", [], {**good, "schema_version": 2}, {**good, "cases": {}},
                    {**good, "cases": [{**case, "name": "test_x"}]},              # no benchmark function's name
                    {**good, "cases": [case, case]},                               # a function twice
                    {**good, "cases": [{**case, "seconds": [0.1, 0.1]}]},          # fewer times than calls
                    {**good, "cases": [{**case, "seconds": [0.1, -1.0, 0.1]}]},    # a time below zero
                    {**good, "cases": [{**case, "seconds": [0.1, float("nan"), 0.1]}]},
                    {**good, "cases": [{**case, "processor_seconds": [0.1, 0.1]}]},  # one clock with fewer times
                    {**good, "cases": [{key: value for key, value in case.items() if key != "processor_seconds"}]},
                    {**good, "cases": [{**case, "calls": 0, "seconds": []}]},
                    {**good, "cases": [{**case, "calls": True}]},
                    {**good, "cases": [{**case, "extra": 1}]},
                    {**good, "cases": [{"name": "bench_x", "error": {"type": "E" * 300, "importing": False}}]},
                    {**good, "error": "text"}):
            self.assertEqual(self.read(bad), nothing, bad)
        self.assertEqual(performance.read("/nowhere/report.json"), nothing)

    def test_the_command_is_the_checks_own_with_the_runner_as_the_program(self):
        check = {"name": "performance-core-1", "argv": [sys.executable, "-B", "tests/nanolize_contracts/core/bench_a.py"]}
        command = performance.command(check, "/private/times.json", {"calls": {"bench_a": 5}, "only": ["bench_a"]})
        self.assertEqual(command[:2] + command[4:6], [sys.executable, "-B", "tests/nanolize_contracts/core/bench_a.py",
                                                      "/private/times.json"])
        self.assertEqual(command[2:4], ["-c", SOURCE])  # passed as text: no file of the tree it measures
        self.assertEqual(json.loads(command[6]), {"calls": {"bench_a": 5}, "only": ["bench_a"]})

    def test_the_check_of_a_benchmark_file_is_the_owners_template_with_the_file_as_what_runs(self):
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}, "timeout": 120, "inputs": ["data"]}
        check = performance.benchmark_check(template, [sys.executable, "-B"], "performance-core-1", "core", "tests/x/bench_a.py")
        self.assertEqual(check, {"name": "performance-core-1", "argv": [sys.executable, "-B", "tests/x/bench_a.py"],
                                 "env": {"PYTHONPATH": "."}, "timeout": 120, "inputs": ["data", "tests/x/bench_a.py"],
                                 "compare": "exit"})
        from nanolize import verification
        self.assertEqual(verification._checks([check])[0]["argv"], check["argv"])  # a check the verifier takes as it is
        self.assertEqual(template["env"], {"PYTHONPATH": "."})
        check["env"]["PYTHONPATH"] = "changed"
        self.assertEqual(template["env"], {"PYTHONPATH": "."})  # the template is not shared with the check


if __name__ == "__main__":
    unittest.main()
