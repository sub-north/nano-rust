# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cases a test runner prints (case_reports: go test -json), read from a check's own output.

The events are those Go 1.27 printed for a small package; no Go is needed to run this: where a check
is run here, a program named go that prints the same events stands in for it.
"""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import case_reports
from nanolize import verification as legacy

PACKAGE = "example.test/fail"


def events(*rows, package=PACKAGE):
    """Lines as go test -json prints them: each row an action and a test (None: the package's own event)."""
    lines = [json.dumps({"Time": "2026-11-27T12:35:19Z", "Action": "start", "Package": package})]
    for action, test in rows:
        lines.append(json.dumps({"Time": "2026-11-27T12:35:19Z", "Action": action, "Package": package,
                                 **({"Test": test} if test else {}), **({"Output": "--- line\n"} if action == "output" else {})}))
    return "\n".join(lines) + "\n"


RAN = events(("run", "TestPasses"), ("output", "TestPasses"), ("pass", "TestPasses"), ("run", "TestFails"),
             ("output", "TestFails"), ("fail", "TestFails"), ("run", "TestSkips"), ("skip", "TestSkips"),
             ("run", "TestGroup"), ("run", "TestGroup/one"), ("pass", "TestGroup/one"), ("run", "TestGroup/two"),
             ("fail", "TestGroup/two"), ("fail", "TestGroup"), ("output", None), ("fail", None))
GO = ["go", "test", "-json", "-count=1", "./..."]


class KindTests(unittest.TestCase):
    def test_which_command_prints_its_cases(self):
        for argv in (GO, ["/opt/go/bin/go", "test", "-json"], ["go.exe", "test", "./...", "--json"],
                     ["go", "-C", "module", "test", "-run", "^TestX$", "-json", "./..."], ["go", "test", "-json=true"]):
            self.assertEqual(case_reports.kind(argv), case_reports.GO, argv)
        for argv in (["go", "test", "./..."], ["go", "vet", "-json", "./..."], ["go", "test", "-args", "-json"],
                     ["gotestsum", "--", "-json"], ["sh", "-c", "go test -json ./..."], ["go"], [], ["go", "-C", "module"],
                     [sys.executable, "-m", "pytest", "-json"]):
            self.assertIsNone(case_reports.kind(argv), argv)


class ReadTests(unittest.TestCase):
    def test_the_events_of_a_run_are_its_cases(self):
        parsed = case_reports.read(GO, {"stdout": RAN, "output_truncated": False})
        self.assertEqual(parsed["case_evidence"], "available")
        self.assertEqual(parsed["case_status"], {
            PACKAGE + "::TestPasses": "passed", PACKAGE + "::TestFails": "failed", PACKAGE + "::TestSkips": "skipped",
            PACKAGE + "::TestGroup": "failed", PACKAGE + "::TestGroup/one": "passed", PACKAGE + "::TestGroup/two": "failed"})
        self.assertEqual(parsed["cases"], {"passed": 2, "failed": 3, "errors": 0, "skipped": 1, "executed": 5})

    def test_a_test_that_never_ended_is_an_error_and_lines_that_are_no_events_are_passed_over(self):
        text = "warning: something\n" + events(("run", "TestHangs"), ("output", "TestHangs"), ("run", "TestDone"),
                                                 ("pass", "TestDone"), ("fail", None)) + "{broken\n[1, 2]\n"
        parsed = case_reports.read(GO, {"stdout": text})
        self.assertEqual(parsed["case_status"], {PACKAGE + "::TestHangs": "errors", PACKAGE + "::TestDone": "passed"})
        self.assertEqual(parsed["cases"], {"passed": 1, "failed": 0, "errors": 1, "skipped": 0, "executed": 2})

    def test_a_benchmark_is_no_case(self):
        # As Go 1.27 prints a run with -bench: a benchmark that ran has an event for its start, lines of
        # output, and no event for its end. It was read as a test that never ended, an error, and a passing
        # check with a benchmark failed on the original.
        ran = events(("run", "TestAdd"), ("pass", "TestAdd"), ("run", "BenchmarkAdd"), ("output", "BenchmarkAdd"),
                     ("run", "BenchmarkGroup"), ("run", "BenchmarkGroup/small"), ("output", "BenchmarkGroup/small"),
                     ("output", None), ("pass", None))
        parsed = case_reports.read(GO, {"stdout": ran})
        self.assertEqual(parsed["case_status"], {PACKAGE + "::TestAdd": "passed"})
        self.assertEqual(parsed["cases"], {"passed": 1, "failed": 0, "errors": 0, "skipped": 0, "executed": 1})
        # One that failed has an ending event; it is no case either: the package's own event says how the run ended.
        broken = events(("run", "TestAdd"), ("pass", "TestAdd"), ("run", "BenchmarkBroken"), ("fail", "BenchmarkBroken"),
                        ("fail", None))
        self.assertEqual(case_reports.read(GO, {"stdout": broken})["case_status"], {PACKAGE + "::TestAdd": "passed"})
        # A run of benchmarks alone is a report without a case.
        alone = case_reports.read(GO, {"stdout": events(("run", "BenchmarkAdd"), ("output", "BenchmarkAdd"), ("pass", None))})
        self.assertEqual((alone["case_evidence"], alone["case_status"], alone["cases"]["executed"]), ("available", {}, 0))

    def test_a_package_that_did_not_build_has_no_case(self):
        built = ('{"ImportPath":"example.test/fail [example.test/fail.test]","Action":"build-output","Output":"./b.go:3:14: '
                 'syntax error\\n"}\n{"ImportPath":"example.test/fail [example.test/fail.test]","Action":"build-fail"}\n'
                 + events(("output", None), ("fail", None)))
        parsed = case_reports.read(GO, {"stdout": built})
        self.assertEqual((parsed["case_evidence"], parsed["case_status"], parsed["cases"]["executed"]), ("available", {}, 0))

    def test_an_output_that_is_no_report_gives_no_case_evidence(self):
        for result, reason in (({"stdout": RAN, "output_truncated": True}, "output_cut_at_256_kib"),  # names the bound
                               ({"stdout": "ok  \texample.test/fail\t0.002s\n"}, "invalid_report"),
                               ({"stdout": ""}, "invalid_report"), ({}, "invalid_report")):
            parsed = case_reports.read(GO, result)
            self.assertEqual(parsed["case_evidence"], "unavailable", result)
            self.assertIn(reason, parsed["case_evidence_reason"].lower().replace(" ", "_"))
        self.assertEqual(case_reports.read(["go", "test", "./..."], {"stdout": RAN}), {})  # no such runner: nothing read
        self.assertEqual((case_reports.cut_reason(), case_reports.cut("output_cut_at_256_kib"),
                          case_reports.cut("report_too_large"), case_reports.cut(None)),
                         ("output_cut_at_256_kib", True, False, False))
        self.assertIn("cut at 256 KiB, the most that is kept of a check's output", case_reports.cut_said())


class RunTests(unittest.TestCase):
    """A check that runs go test -json, with a program named go that prints the events and exits as told."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-cases-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "tree"
        (self.root / "bin").mkdir(parents=True)

    def ran(self, text, code=0, argv=GO):
        program = self.root / "bin/go"
        program.write_text("#!%s\nimport sys\nsys.stdout.write(%r)\nsys.exit(%d)\n" % (sys.executable, text, code))
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        check = legacy._checks([{"name": "go-cases", "argv": argv,
                                 "env": {"PATH": str(self.root / "bin") + os.pathsep + os.environ.get("PATH", "")}}])[0]
        return legacy._run_check(self.root, check)

    def test_a_go_check_has_its_cases_and_a_failed_case_fails_it(self):
        passed = self.ran(events(("run", "TestA"), ("pass", "TestA"), ("run", "TestB"), ("skip", "TestB"), ("pass", None)))
        self.assertEqual((passed["status"], passed["case_evidence"]), ("passed", "available"))
        self.assertEqual(passed["case_status"], {PACKAGE + "::TestA": "passed", PACKAGE + "::TestB": "skipped"})
        self.assertEqual(passed["cases"]["executed"], 1)
        failed = self.ran(RAN, code=1)
        self.assertEqual((failed["status"], failed["cases"]["failed"]), ("failed", 3))
        # A run that exits with success and reports a failed case is a failed check, as with a JUnit report.
        self.assertEqual(self.ran(RAN, code=0)["status"], "failed")
        # A run with benchmarks passes: a benchmark is no case, and none of the run's tests failed.
        benched = self.ran(events(("run", "TestA"), ("pass", "TestA"), ("run", "BenchmarkA"), ("output", "BenchmarkA"),
                                  ("pass", None)), argv=["go", "test", "-json", "-bench", ".", "./..."])
        self.assertEqual((benched["status"], benched["cases"]), (
            "passed", {"passed": 1, "failed": 0, "errors": 0, "skipped": 0, "executed": 1}))
        # A run that prints more than is kept of a check's output has lost events: no report, and the reason
        # names the bound. The check still ends as its run did.
        many = self.ran(events(*(pair for number in range(4000) for pair in (
            ("run", "TestNumber%04d" % number), ("pass", "TestNumber%04d" % number))), ("pass", None)))
        self.assertEqual((many["status"], many["output_truncated"], many["case_evidence"], many["case_evidence_reason"]),
                         ("passed", True, "unavailable", "output_cut_at_256_kib"))
        self.assertNotIn("cases", many)
        # Without -json the same program is one exit status, as it was.
        plain = self.ran(RAN, code=0, argv=["go", "test", "./..."])
        self.assertEqual(plain["status"], "passed")
        self.assertNotIn("case_status", plain)


if __name__ == "__main__":
    unittest.main()
