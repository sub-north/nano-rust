# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A check that is a program of its own: its repair is told what the failed assertion compared, or
where the printed output first differs, from a second run that is no evidence."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_execution as fixture
import test_next_candidates as candidates
from nanolize import assertion_feedback, controller_memory, execution, probe_diagnosis, verification

PROBE = {"name": "core-probe", "capabilities": ["core"],
         "argv": [sys.executable, "-B", "-c", "from core import read\nassert read({'x': 0}, 'x', 9) == 0"]}
PRINTED = {"name": "core-printed", "capabilities": ["core"], "compare": "output",
           "argv": [sys.executable, "-B", "-c", "from core import read\nprint('values')\nprint(read({'x': 0}, 'x', 9))"]}


def check(code, *arguments, **fields):
    return {"name": "program", "argv": [sys.executable, "-B", "-c", code, *arguments], "timeout": 30, **fields}


class WrappedTests(unittest.TestCase):
    def both(self, code, *arguments):
        """(the plain program's exit status, the wrapped one's, the line the wrapped one reports)."""
        plain = check(code, *arguments)
        runs = [subprocess.run(item["argv"], capture_output=True, text=True, timeout=60)
                for item in (plain, probe_diagnosis.wrapped(plain))]
        return runs[0].returncode, runs[1].returncode, probe_diagnosis.line({"stderr": runs[1].stderr})

    def test_a_failed_comparison_is_reported_as_the_two_values_it_compared(self):
        self.assertEqual(self.both("def fmt(x): return '%g' % x\nassert fmt(1e6) == '1e+6'"), (1, 1, "assert '1e+06' == '1e+6'"))
        self.assertEqual(self.both("import sys\nassert len(sys.argv) == 2\nassert sys.argv[1] in [1, 2], 'a message'", "3"),
                         (1, 1, "assert '3' in [1, 2]"))
        self.assertEqual(self.both("def inner():\n    for value in (1, 2, 3):\n        assert value != 3\ninner()"), (1, 1, "assert 3 != 3"))
        self.assertEqual(self.both("x = lambda: 5\nassert x() is None, (x(), 'said')"), (1, 1, "assert 5 is None"))

    def test_the_program_runs_as_it_does_plainly(self):
        # The same module, the same arguments and the same end, also where nothing fails.
        self.assertEqual(self.both("import sys, __main__\nvalue = 3\nassert __main__.value == 3\nsys.exit(len(sys.argv))", "a", "b"),
                         (3, 3, None))
        self.assertEqual(self.both("from __future__ import annotations\nassert 1 == 1\nprint('fine')"), (0, 0, None))
        # Each operand is evaluated once: a second evaluation would pop another value.
        self.assertEqual(self.both("values = [1, 2]\nassert values.pop() == 7"), (1, 1, "assert 2 == 7"))
        self.assertEqual(self.both("raise ValueError('no assertion at all')"), (1, 1, None))

    def test_only_the_assertion_that_ended_the_program_and_only_a_plain_comparison_is_reported(self):
        caught = "try:\n    assert 1 == 2\nexcept AssertionError:\n    pass\n"
        self.assertEqual(self.both(caught + "raise SystemExit(3)"), (3, 3, None))
        self.assertEqual(self.both(caught + "assert 3 == 4"), (1, 1, "assert 3 == 4"))
        # A comparison that failed earlier and was caught is not what ended the program: an assertion of
        # another form did, or an error raised by hand, or one raised where the wrapper reads no code.
        self.assertEqual(self.both(caught + "flag = 0\nassert flag"), (1, 1, None))
        self.assertEqual(self.both(caught + "raise AssertionError('by hand')"), (1, 1, None))
        self.assertEqual(self.both(caught + "import unittest\nunittest.TestCase().assertEqual(1, 2)"), (1, 1, None))
        for other in ("assert not [1]", "assert 1 < 2 < 1", "assert False", "assert (1 == 2) or (3 == 4)"):
            self.assertEqual(self.both(other), (1, 1, None), other)
        # The message of an assertion is the error's, as in the plain program, and no part of the line.
        plain, wrapped = [subprocess.run(item["argv"], capture_output=True, text=True, timeout=60).stderr.splitlines()[-1]
                          for item in (check("assert 1 == 2, 'the message'"),
                                       probe_diagnosis.wrapped(check("assert 1 == 2, 'the message'")))]
        self.assertEqual((plain, wrapped), ("AssertionError: the message",) * 2)
        # Where the interpreter leaves assertions out, the wrapped program leaves them out too.
        optimized = {"name": "program", "argv": [sys.executable, "-B", "-O", "-c", "assert 1 == 2\nprint('ran')"], "timeout": 30}
        runs = [subprocess.run(item["argv"], capture_output=True, text=True, timeout=60)
                for item in (optimized, probe_diagnosis.wrapped(optimized))]
        self.assertEqual([(run.returncode, run.stdout) for run in runs], [(0, "ran\n")] * 2)

    def test_a_value_is_cut_and_one_that_cannot_be_shown_is_named_by_its_type(self):
        code, _, line = self.both("class Odd:\n    def __repr__(self):\n        raise RuntimeError\nassert Odd() == 'x' * 500")
        self.assertTrue(line.startswith("assert <Odd> == '" + "x" * 100), line)
        self.assertLessEqual(len(line), 2 * probe_diagnosis.MAX_VALUE + 20)
        self.assertTrue(line.endswith("…"))

    def test_only_the_program_a_python_interpreter_is_given_is_one(self):
        # Another command's -c is no program of the check: a shell's, a test runner's configuration file, an
        # argument of the module or the script that the interpreter runs.
        for argv in (["python", "-m", "pytest", "tests"], ["python", "tests/run.py"], ["python", "-c"], ["make", "check"],
                     "python -c x", ["bash", "-lc", "python -m pytest"], ["pytest", "-c", "pytest.ini", "tests"],
                     ["python", "-m", "pkg", "-c", "settings.toml"], ["python", "run.py", "-c", "assert 1"],
                     ["python", "-cassert 1"], ["python", "-", "-c", "assert 1"]):
            self.assertIsNone(probe_diagnosis.program({"argv": argv}), argv)
            self.assertIsNone(probe_diagnosis.wrapped({"argv": argv}), argv)
        for argv, found in ((["env", "X=1", "python3", "-Bc", "assert 1", "arg"], (4, "assert 1")),
                            (["/usr/bin/python3.11", "-X", "dev", "-W", "error", "-c", "assert 2"], (6, "assert 2")),
                            (["pypy3", "-IBc", "assert 3"], (2, "assert 3"))):
            self.assertEqual(probe_diagnosis.program({"argv": argv}), found, argv)

    def test_only_a_failed_program_that_ended_in_an_assertion_is_run_again(self):
        program = check("assert 1 == 2")
        failed = {"status": "failed", "exit_code": 1, "output_errors": [{"type": "AssertionError", "origin": "verifier"}]}
        self.assertTrue(probe_diagnosis.wanted(program, failed))
        for other in ({**failed, "status": "timed_out"}, {**failed, "status": "passed"}, {**failed, "case_status": {}},
                      {**failed, "output_errors": [{"type": "ValueError"}]}, {"status": "failed", "exit_code": 1}):
            self.assertFalse(probe_diagnosis.wanted(program, other), other)
        self.assertFalse(probe_diagnosis.wanted({"argv": ["python", "tests/run.py"]}, failed))
        ran = []

        def run(again):
            ran.append(again)
            return {"status": "failed", "exit_code": 1, "stderr": "Traceback ...\n" + probe_diagnosis.MARK + '"assert 1 == 2"\nAssertionError\n'}
        result = probe_diagnosis.diagnose(program, {**failed, "duration_seconds": 0.5, "stdout": "kept"}, run)
        # The first run's result with one field more; the second run got a short limit of its own.
        self.assertEqual(result, {**failed, "duration_seconds": 0.5, "stdout": "kept", "case_assertions": {"program": ["assert 1 == 2"]}})
        self.assertEqual((ran[0]["timeout"], ran[0]["argv"][:3], "assert 1 == 2" in ran[0]["argv"][3]), (5.0, program["argv"][:3], True))
        # A second run that says nothing, or something that is no such line, leaves the result as it was.
        for stderr in ("", probe_diagnosis.MARK + "not json", probe_diagnosis.MARK + '"something else"', probe_diagnosis.MARK + "[1]"):
            said = probe_diagnosis.diagnose(program, dict(failed), lambda again, stderr=stderr: {"stderr": stderr})
            self.assertNotIn("case_assertions", said, stderr)
        # The two runs together stay within the check's own limit, which is what a batch is given time for:
        # the second gets three times the first one's time, five seconds at least, of what the first left.
        for took, seconds in ((4, 12), (20, 10), (0.2, 5.0), (29.5, None), (31, None)):
            self.assertEqual(probe_diagnosis._time({"timeout": 30}, {"duration_seconds": took}), seconds, took)
        ran.clear()
        late = probe_diagnosis.diagnose(program, {**failed, "duration_seconds": 29.5}, run)
        self.assertEqual((ran, "case_assertions" in late), ([], False))  # no time left: no second run
        # Whoever printed a line after the mark (the candidate's code runs in that process too): it is cut to
        # what a wrapper's own line can be, and only the last one counts.
        forged = probe_diagnosis.line({"stderr": probe_diagnosis.MARK + '"assert 1 == 2"\n' + probe_diagnosis.MARK
                                       + json.dumps("assert " + "x" * 2000)})
        self.assertEqual((len(forged), forged[:12]), (probe_diagnosis.MAX_SAID, "assert xxxxx"))
        self.assertLessEqual(probe_diagnosis.MAX_SAID, assertion_feedback.MAX_LINE)

    def test_a_candidates_run_of_such_a_check_keeps_the_line_and_the_originals_run_never_asks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "core.py").write_text("def double(value):\n    return value * 3\n")
            declared, = verification._checks([check("from core import double\nassert double(2) == 4")])
            import os
            from unittest.mock import patch
            passed = {"name": "program", "status": "passed", "exit_code": 0}
            with patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}):
                plain = verification._run_check(root, declared)  # as a baseline runs it
                candidate, = verification.as_candidate([declared], [passed])
                compared = verification._run_check(root, candidate)
                # A check the original itself failed is no criterion of any candidate: it is not run a second time.
                for original in ([], [{**passed, "status": "failed", "exit_code": 1}], [{**passed, "status": "not_run"}]):
                    unjudged, = verification.as_candidate([declared], original)
                    self.assertNotIn("case_assertions", verification._run_check(root, unjudged), original)
            self.assertEqual((plain["status"], "case_assertions" in plain), ("failed", False))
            self.assertEqual((compared["status"], compared["exit_code"], compared["case_assertions"]),
                             ("failed", 1, {"program": ["assert 6 == 4"]}))
            # What the first run printed is the result's output: nothing of the second run is in it.
            self.assertNotIn(probe_diagnosis.MARK, compared["stderr"])
            self.assertEqual((compared["stdout_sha256"], compared["stderr"]), (plain["stdout_sha256"], plain["stderr"]))


class JobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_the_repair_of_a_failed_program_is_told_what_it_compared_and_what_it_printed_differently(self):
        # Before: "AssertionError, 1 case" for the one, "output_mismatch" for the other, and a repair by trial.
        self.manifest["checks"] += [PROBE, PRINTED]
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"(root / 'core.py').write_text({fixture.BAD!r} if n == 1 else {fixture.GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        seen = json.loads(self.control(job, "seen-2.json").read_text())
        own, probe, printed = seen["failed_obligations"]
        # The fixture's own check runs a test file: the assertion that failed is the file's, and no line of it is told.
        self.assertFalse({"assertions", "output_difference"} & set(own))
        self.assertEqual((probe["id"], probe["assertions"]), ("check-2", [{"compared": ["assert 9 == 0"]}]))
        self.assertEqual((printed["id"], printed["failure_kind"], printed["output_difference"]),
                         ("check-3", "output_mismatch", {"stream": "stdout", "line": 2, "lines": ["0", "9"]}))
        self.assertIn("output_difference is there for a check that compares what a program prints", seen["assertion_values"]["use"])
        self.assertNotIn("read({", json.dumps(seen))  # no line of a program
        # The comparison is what it was: the first run's results, and the baseline's never held such a line.
        report = json.loads(self.private(job, "attempts/1/verification.json").read_text())
        compared = {item["name"]: item for item in report["checks"]}
        self.assertEqual((compared["core-probe"]["status"], compared["core-probe"]["current"]["exit_code"],
                          compared["core-probe"]["current"]["case_assertions"]), ("regressed", 1, {"program": ["assert 9 == 0"]}))
        self.assertNotIn("case_assertions", compared["core-probe"]["baseline"])
        self.assertNotIn("case_assertions", compared["core-contract"]["current"])
        # Recorded for the call that was told, like every such hand-out.
        self.assertEqual(assertion_feedback.given(self.private(job, ".")),
                         {"author_calls": 1, "cases": 1, "output_differences": 1, "checks": ["check-2", "check-3"]})


class ControllerJobTests(candidates.NextJob, unittest.TestCase):
    def test_an_issue_counts_what_its_repair_is_told_and_only_a_repair_reads_it(self):
        self.manifest["checks"] += [PROBE, PRINTED]
        self.start(max_attempts=5)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        # The controller's handoff: three counts on each failed issue, and none of the lines. Before: it did
        # not know whether an author would read anything of a failure, and once told one it would.
        views = controller_memory.feedback(self.config, self.job_state(), controller=True)
        told = {issue["failure"]["id"]: issue["failure"]["author_told"] for issue in views["issues"]}
        self.assertEqual(told, {"check-1": {"assertion_cases": 0, "output_difference": 0, "lent_capabilities": 2},
                                "check-2": {"assertion_cases": 1, "kinds": {"compared": 1}, "output_difference": 0,
                                            "lent_capabilities": 2},
                                "check-3": {"assertion_cases": 0, "output_difference": 1, "lent_capabilities": 2}})
        text = json.dumps(views)
        # (The kind of an entry is counted under its name, "kinds": {"compared": 1}; the entry itself is not there.)
        for line in ("assert 9 == 0", '"compared": [', '"output_difference": {', '"assertions"'):
            self.assertNotIn(line, text)
        # A call that is no repair reads the failures without what was compared; the repair reads it.
        self.call("run_agent", role="implement", instructions="bad")
        blind = self.seen(2)
        self.assertEqual([item["id"] for item in blind["failed_obligations"]], ["check-1", "check-2", "check-3"])
        self.assertNotIn("assert 9 == 0", json.dumps(blind))
        self.assertNotIn('"output_difference": {', json.dumps(blind))
        self.assertEqual(self.call("save_candidate", reason="The same code again")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.call("run_agent", role="repair", instructions="good")
        seen = self.seen(3)
        self.assertEqual(seen["failed_obligations"][1]["assertions"], [{"compared": ["assert 9 == 0"]}])
        self.assertEqual(seen["failed_obligations"][2]["output_difference"], {"stream": "stdout", "line": 2, "lines": ["0", "9"]})
        # The author's own handoff holds the counts too, and the lines only where the feedback states them.
        self.assertEqual(seen["handoff"]["issues"][0]["failure"]["author_told"]["lent_capabilities"], 2)
        self.assertEqual(assertion_feedback.given(self.job_dir),
                         {"author_calls": 1, "cases": 1, "output_differences": 1, "checks": ["check-2", "check-3"]})


if __name__ == "__main__":
    unittest.main()
