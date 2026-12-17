# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_capability_verification as capability_fixture
from nanolize.repair_policy import (
    CANDIDATE_DEFECT_ISSUES, FROZEN_INPUT_ISSUES, classify_verification_failures, failing_tests, passed_tests,
    repair_check_names, unstable_checks,
)
from nanolize.rewrite_stages import checks_accepted


def passed(output="a", errors="b"):
    return {"status": "passed", "exit_code": 0,
            "stdout_sha256": output * 64, "stderr_sha256": errors * 64}


# pytest -v with -rxs, as tqdm configures it: no FAILED lines in the short summary.
VERBOSE = """\
tests/tests_tqdm.py::test_format_interval FAILED                         [  1%]
tests/tests_tqdm.py::test_format_num PASSED                              [  2%]
tests/tests_tqdm.py::TestBar::test_ascii[unicode] FAILED                 [  3%]
tests/tests_utils.py::test_envwrap ERROR                                 [  4%]
=================================== FAILURES ===================================
_____________________________ test_format_interval _____________________________
tests/tests_tqdm.py:120: in test_format_interval
    assert format_interval(-61) == '-00:01'
E   AssertionError: assert '-1:59:59' == '-00:01'
E     - -00:01
_________________________ TestBar.test_ascii[unicode] __________________________
E   \x1b[31mValueError: bad bar\x1b[0m
_______________________ ERROR at setup of test_envwrap ________________________
E   OSError: fixture missing
=========================== short test summary info ============================
SKIPPED [1] tests/tests_keras.py:9: could not import 'keras'
========================= 2 failed, 1 passed, 1 error in 0.03s ==================
"""

# python -m unittest -v, as it reports on standard error: the list of failures and errors at the end.
RULE, LINE = "=" * 70, "-" * 70
UNITTEST = f"""\
test_nonseq_reversed (tests.test_more.AlwaysReversibleTests.test_nonseq_reversed) ... FAIL

{RULE}
FAIL: test_nonseq_reversed (tests.test_more.AlwaysReversibleTests.test_nonseq_reversed)
{LINE}
Traceback (most recent call last):
  File "tests/test_more.py", line 1, in test_nonseq_reversed
    self.assertNotEqual(a, b)
AssertionError: <class 'x'> == <class 'x'>

{RULE}
ERROR: test_even (tests.test_more.ChunkedTests)
{LINE}
Traceback (most recent call last):
  File "more/more.py", line 9, in chunked
    return _table[n]
KeyError: 0

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "tests/test_more.py", line 20, in test_even
    list(chunked([1], 0))
ValueError: n must be positive

{RULE}
ERROR: setUpClass (tests.test_more.WindowedTests)
{LINE}
Traceback (most recent call last):
  File "tests/test_more.py", line 30, in setUpClass
    raise OSError("no fixture")
OSError: no fixture

{RULE}
ERROR: setUpModule (tests.test_recipes)
{LINE}
Traceback (most recent call last):
  File "tests/test_recipes.py", line 3, in setUpModule
    os.environ["HOME"]
KeyError: 'HOME'

{RULE}
ERROR: tests.test_gone (unittest.loader._FailedTest.tests.test_gone)
{LINE}
ImportError: Failed to import test module: tests.test_gone
Traceback (most recent call last):
  File "tests/test_gone.py", line 1, in <module>
    import nothing
ModuleNotFoundError: No module named 'nothing'


{RULE}
FAIL: test_sizes (tests.test_more.SpyTests.test_sizes) (size=3)
Every size is spied on.
{LINE}
Traceback (most recent call last):
  File "tests/test_more.py", line 40, in test_sizes
    self.assertEqual(size, 4)
AssertionError: 3 != 4

{RULE}
FAIL: test_sizes (tests.test_more.SpyTests.test_sizes) (size=5)
Every size is spied on.
{LINE}
Traceback (most recent call last):
  File "tests/test_more.py", line 40, in test_sizes
    self.assertEqual(size, 4)
AssertionError: 5 != 4

{RULE}
FAIL: take (more.recipes)
Doctest: more.recipes.take
{LINE}
Traceback (most recent call last):
  File "doctest.py", line 2241, in runTest
    raise self.failureException(self.format_failure(new.getvalue()))
AssertionError: Failed doctest test for more.recipes.take
  File "more/recipes.py", line 10, in take

{LINE}
Ran 935 tests in 12.345s

FAILED (failures=4, errors=4, skipped=3)
"""
# What a run of unittest printed for a candidate, cut down: the tests of a kept upstream suite, one of
# them with ten failing subtests of which three are left here; the last line is the run's own.
NATIVE = f"""\
...............F........................
{RULE}
ERROR: test_concurrent_consumers (tests.test_more.TestConcurrentTee.test_concurrent_consumers)
{LINE}
Traceback (most recent call last):
  File "/work/tree/tests/test_more.py", line 7178, in test_concurrent_consumers
    self.assertEqual(len({{id(t_obj.lock) for t_obj in tees}}), 1)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/work/tree/tests/test_more.py", line 7178, in <setcomp>
    self.assertEqual(len({{id(t_obj.lock) for t_obj in tees}}), 1)
                             ^^^^^^^^^^
AttributeError: '_SharedReader' object has no attribute 'lock'

{RULE}
FAIL: test_nonseq_reversed (tests.test_more.AlwaysReversibleTests.test_nonseq_reversed)
{LINE}
Traceback (most recent call last):
  File "/work/tree/tests/test_more.py", line 4058, in test_nonseq_reversed
    self.assertNotEqual(
AssertionError: <class 'reversed'> == <class 'reversed'>

{RULE}
FAIL: test_elements_lifecycle (tests.test_more.IsliceExtendedTests.test_elements_lifecycle) [06] (testCase=TestCase(initialSize=3, slice=(-3, None, 1), expectedAliveStates=[[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]]))
{LINE}
Traceback (most recent call last):
  File "/work/tree/tests/test_more.py", line 3713, in test_elements_lifecycle
    self.assertEqual(aliveStates, testCase.expectedAliveStates)
AssertionError: Lists differ: [[True, True, True], [True, True, True], [T[55 chars]lse]] != [[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]]

First differing element 1:
[True, True, True]
[0, 1, 1]

+ [[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]]
- [[True, True, True],
-  [True, True, True],
-  [True, True, True],
-  [True, True, True],
-  [False, False, False]]

{RULE}
FAIL: test_elements_lifecycle (tests.test_more.IsliceExtendedTests.test_elements_lifecycle) [07] (testCase=TestCase(initialSize=3, slice=(-2, 2, 1), expectedAliveStates=[[1, 1, 1], [0, 0, 1], [0, 0, 0]]))
{LINE}
Traceback (most recent call last):
  File "/work/tree/tests/test_more.py", line 3713, in test_elements_lifecycle
    self.assertEqual(aliveStates, testCase.expectedAliveStates)
AssertionError: Lists differ: [[True, True, True], [False, True, True], [False, False, False]] != [[1, 1, 1], [0, 0, 1], [0, 0, 0]]

First differing element 1:
[False, True, True]
[0, 0, 1]

- [[True, True, True], [False, True, True], [False, False, False]]
+ [[1, 1, 1], [0, 0, 1], [0, 0, 0]]

{RULE}
FAIL: test_elements_lifecycle (tests.test_more.IsliceExtendedTests.test_elements_lifecycle) [24] (testCase=TestCase(initialSize=6, slice=(-2, 1, -2), expectedAliveStates=[[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]))
{LINE}
Traceback (most recent call last):
  File "/work/tree/tests/test_more.py", line 3713, in test_elements_lifecycle
    self.assertEqual(aliveStates, testCase.expectedAliveStates)
AssertionError: Lists differ: [[True, True, True, True, True, True], [Fal[118 chars]lse]] != [[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0[32 chars], 0]]

First differing element 1:
[False, False, True, False, True, False]
[0, 0, 1, 1, 1, 1]

+ [[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]
- [[True, True, True, True, True, True],
-  [False, False, True, False, True, False],
-  [False, False, True, False, True, False],
-  [False, False, False, False, False, False]]

{LINE}
Ran 740 tests in 5.169s

FAILED (failures=11, errors=1)
"""


class FailingTestTests(unittest.TestCase):
    def test_verbose_results_name_failures_with_their_first_error_line(self):
        self.assertEqual(failing_tests(VERBOSE), {
            "tests/tests_tqdm.py::test_format_interval": "AssertionError: assert '-1:59:59' == '-00:01'",
            "tests/tests_tqdm.py::TestBar::test_ascii[unicode]": "ValueError: bad bar",
            "tests/tests_utils.py::test_envwrap": "OSError: fixture missing"})

    def test_short_summary_reasons_win_and_repeats_are_dropped(self):
        output = ("tests/t.py::test_a FAILED [ 50%]\n_____ test_a _____\nE   assert 1 == 2\n"
                  "FAILED tests/t.py::test_a - AssertionError: from the summary\nFAILED tests/t.py::test_b\n"
                  "FAILED tests/t.py::test_a - repeated")
        self.assertEqual(failing_tests(output), {"tests/t.py::test_a": "AssertionError: from the summary",
                                                 "tests/t.py::test_b": None})
        self.assertEqual(failing_tests(None), {})

    def test_unittest_s_list_of_failures_names_each_failing_test_as_pytest_would(self):
        # Before: only pytest's lines were read. A unittest run that printed its failing test gave 931
        # passed tests and no failing one, so the delivery listed "1 check without test names".
        # A method's failing subtests are counted one by one in unittest's last line and once in "Ran": the
        # headings say which tests failed (before: 935 less the eleven of that line, 924).
        self.assertEqual(passed_tests({"stderr": UNITTEST}), 925)
        self.assertEqual(passed_tests("Ran 935 tests in 1s\n\nFAILED (failures=4, errors=4, skipped=3)\n"), 924)  # no heading is read
        self.assertEqual(passed_tests("Ran 3 tests in 1s\n\nFAILED (failures=9)\n"), 0)
        self.assertEqual(passed_tests("Ran 3 tests in 1s\n\nOK (skipped=1, expected failures=1)\n"), 1)
        # unittest's last line as real runs wrote it: what failed as expected is counted as that, and is no
        # failure (a pattern that finds "failures=1" inside "expected failures=1" would count it as one).
        self.assertEqual(passed_tests("Ran 3 tests in 0.004s\n\nFAILED (failures=2, expected failures=1)\n"), 0)
        self.assertEqual(passed_tests("Ran 5 tests in 0.004s\n\nFAILED (failures=1, expected failures=3)\n"), 1)
        self.assertEqual(passed_tests("Ran 3 tests in 0.004s\n\nFAILED (failures=2, skipped=1)\n"), 0)
        self.assertEqual(passed_tests(
            "Ran 60 tests in 0.058s\n\nFAILED (failures=34, errors=8, skipped=1, expected failures=1, unexpected successes=1)\n"), 15)
        # Of two runs in one output the last counts, with its own headings.
        self.assertEqual(passed_tests(UNITTEST + "Ran 5 tests in 1s\n\nFAILED (failures=2)\n"), 3)
        self.assertEqual(failing_tests({"stdout": "", "stderr": UNITTEST}), {
            "tests/test_more.py::AlwaysReversibleTests::test_nonseq_reversed": "AssertionError: <class 'x'> == <class 'x'>",
            # Of two errors in a row the test's is the last; the heading of Python 3.10 and before names no method.
            "tests/test_more.py::ChunkedTests::test_even": "ValueError: n must be positive",
            # A class that could not be set up, a module that could not, and one that could not be imported.
            "tests/test_more.py::WindowedTests::setUpClass": "OSError: no fixture",
            "tests/test_recipes.py::setUpModule": "KeyError: 'HOME'",
            "tests/test_gone.py": "ModuleNotFoundError: No module named 'nothing'",
            # A test's subtests are one test, and a docstring under the heading is no part of the name.
            "tests/test_more.py::SpyTests::test_sizes": "AssertionError: 3 != 4",
            # A doctest is named by the module unittest was given and by the object, as pytest names it.
            "more/recipes.py::more.recipes.take": None})
        # unittest's last line is no test (before: a test called "(failures=1)").
        self.assertEqual(failing_tests("Ran 3 tests in 0.1s\n\nFAILED (failures=1)\n"), {})
        self.assertEqual(failing_tests("Ran 3 tests in 0.1s\n\nFAILED (errors=2)\n"), {})
        # A line of a program that merely reads like a heading stands under no rule of unittest's.
        self.assertEqual(failing_tests("ERROR: failed (timeout)\n" + "-" * 70 + "\nTraceback (most recent call last):\nOSError: x\n"), {})

    def test_reading_the_failing_tests_stays_linear_in_the_output(self):
        import time
        # Review: the check's output is the candidate's to write. One heading with 120000 dotted parts,
        # inside the output limit, cost 40 seconds a call: every leading part was joined and compared.
        forged = RULE + "\nFAIL: t (" + "a." * 120000 + "b)\n" + LINE + "\nTraceback (most recent call last):\nAssertionError\n"
        started = time.perf_counter()
        self.assertEqual(failing_tests({"stdout": forged, "stderr": ""}, ["tests/test_more.py"]), {})
        self.assertLess(time.perf_counter() - started, 5)
        # A heading names a module, its classes and a test: no more parts than MAX_DOTTED, and a name of a name's length.
        deep = "a." * 40 + "b"
        self.assertEqual(failing_tests(RULE + "\nFAIL: t (" + deep + ")\n"), {})
        self.assertEqual(failing_tests(RULE + "\nFAIL: " + "t" * 5000 + " (tests.test_more.SomeTests)\n"), {})
        # Second review: what follows the names may be long (a subtest's parameters); a heading of more than
        # 2000 characters named no test.
        long = RULE + "\nFAIL: test_a (tests.test_more.SomeTests.test_a) (row={'id': 1, 'payload': '" + "x" * 5000 + "'})\n"
        self.assertEqual(list(failing_tests(long)), ["tests/test_more.py::SomeTests::test_a"])
        self.assertEqual(list(failing_tests(RULE + "\nFAIL: t (" + "a." * 20 + "B)\n")), ["/".join("a" * 20) + ".py::B::t"])
        # Thousands of headings, each with its lines below: every line is looked at a few times, not once a heading.
        many = "".join(RULE + "\nFAIL: test_%d (tests.test_more.SomeTests.test_%d)\n" % (index, index) + LINE
                       + "\nTraceback (most recent call last):\n" + "  File x\n" * 20 + "AssertionError: %d\n\n" % index
                       for index in range(4000))
        started = time.perf_counter()
        found = failing_tests({"stdout": "", "stderr": many}, ["tests/test_more.py"])
        self.assertLess(time.perf_counter() - started, 5)
        self.assertEqual((len(found), found["tests/test_more.py::SomeTests::test_3999"]), (4000, "AssertionError: 3999"))
        started = time.perf_counter()
        self.assertEqual(passed_tests(many + "Ran 4000 tests in 1s\n"), 0)
        self.assertLess(time.perf_counter() - started, 5)

    def test_what_unittest_itself_printed_tells_a_repair_no_compared_value(self):
        from nanolize import repair_policy
        from nanolize.repair_policy import _assertions
        # The run of the report: the upstream tests ran under "python -m unittest", which writes no case
        # report, and the output holds "AssertionError: <class 'reversed'> == <class 'reversed'>". For a
        # while that printed report was read for what the failed tests compared. It is free text that the
        # test, the code under test and unittest all write into, and three reviews each found a shape in
        # which a test's own words came through. So it is not read: such a check tells the types alone.
        result = {"status": "failed", "exit_code": 1, "stdout": "", "stderr": NATIVE}
        files = ["tests/test_more.py"]
        check = {"name": "upstream-more", "argv": ["python", "-m", "unittest", "tests.test_more"], "test_nodes": files}
        original = {"status": "passed", "exit_code": 0, "stdout": "", "stderr": "." * 740 + "\n" + LINE + "\nRan 740 tests in 5.2s\n\nOK\n"}
        self.assertIn("AssertionError: <class 'reversed'> == <class 'reversed'>", NATIVE)
        self.assertEqual(_assertions(check, original, result), {})
        # What a result kept of that reading while it existed (output_assertions) tells nothing either.
        kept = {"tests/test_more.py::AlwaysReversibleTests::test_nonseq_reversed": ["<class 'reversed'> == <class 'reversed'>"]}
        self.assertEqual(_assertions(check, original, {**result, "output_assertions": kept}), {})
        self.assertEqual(_assertions({}, {"status": "passed"}, {**result, "output_assertions": kept}), {})
        for name in ("unittest_assertions", "_unittest_list", "_unittest_failure", "_unittest_run"):
            self.assertFalse(hasattr(repair_policy, name), name)
        # What is read of unittest's list stays, for the run page and the owner's record: which tests failed,
        # and that a method with failing subtests is one of them (before: 728 passed, less every subtest).
        self.assertEqual(sorted(failing_tests(result, files)), [
            "tests/test_more.py::AlwaysReversibleTests::test_nonseq_reversed", "tests/test_more.py::IsliceExtendedTests::test_elements_lifecycle",
            "tests/test_more.py::TestConcurrentTee::test_concurrent_consumers"])
        self.assertEqual(passed_tests(result), 737)
        # A case report's lines are told as before, also of a unittest-style test that pytest ran.
        case = "tests/test_more.py::AlwaysReversibleTests::test_nonseq_reversed"
        reported = _assertions(check, {"status": "passed", "case_status": {case: "passed"}},
                               {"status": "failed", "case_status": {case: "failed"}, "case_assertions": {case: ["<class 'reversed'> == <class 'reversed'>"]}})
        self.assertEqual(reported, {"assertions": [{"compared": ["<class 'reversed'> == <class 'reversed'>"]}]})

    def test_a_unittest_module_is_named_by_the_declared_test_file_it_is(self):
        def heading(dotted, name="test_a"):
            return "=" * 70 + "\nFAIL: %s (%s)\n" % (name, dotted) + "-" * 70 + "\nTraceback (most recent call last):\nAssertionError\n\n"
        # unittest names a module from where it started: discover -s tests says "test_more", and a file
        # that is run itself is "__main__". Its consumers compare a name's file with the check's test_nodes.
        declared = ["tests/test_more.py", "tests/unit/test_api.py"]
        for dotted, node in (("test_more.SomeTests.test_a", "tests/test_more.py::SomeTests::test_a"),
                             ("tests.test_more.SomeTests.test_a", "tests/test_more.py::SomeTests::test_a"),
                             ("unit.test_api.SomeTests.test_a", "tests/unit/test_api.py::SomeTests::test_a"),
                             ("test_more.SomeTests", "tests/test_more.py::SomeTests::test_a"),  # Python 3.10
                             ("test_more.Outer.Inner.test_a", "tests/test_more.py::Outer::Inner::test_a"),
                             ("test_other.SomeTests.test_a", "test_other.py::SomeTests::test_a")):  # no declared file
            self.assertEqual(list(failing_tests(heading(dotted), declared)), [node], dotted)
        self.assertEqual(list(failing_tests(heading("__main__.SomeTests.test_a"), ["tests/test_more.py"])),
                         ["tests/test_more.py::SomeTests::test_a"])
        self.assertEqual(list(failing_tests(heading("__main__.SomeTests.test_a"), declared)), ["__main__.py::SomeTests::test_a"])
        # Two declared files that end the same way: the module is not known to be either.
        self.assertEqual(list(failing_tests(heading("test_more.SomeTests.test_a"), ["a/test_more.py", "b/test_more.py"])),
                         ["test_more.py::SomeTests::test_a"])
        # Without declared files the last part is the class and what stands before it the module.
        self.assertEqual(list(failing_tests(heading("pkg.tests.test_more.SomeTests.test_a"))), ["pkg/tests/test_more.py::SomeTests::test_a"])

    def test_the_consumers_of_failing_tests_list_a_unittest_test_under_its_declared_file(self):
        from nanolize import execution, run_dashboard
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "suite", "capabilities": ["core"], "compare": "exit", "test_nodes": ["tests/test_more.py"]}]}}
        original = {"status": "passed", "exit_code": 0, "stdout": "", "stderr": "Ran 935 tests in 1.0s\n\nOK (skipped=3)\n"}
        discovered = UNITTEST.replace("(tests.", "(")  # as "discover -s tests" names the modules
        for output in (UNITTEST, discovered):
            current = {"status": "failed", "exit_code": 1, "stdout": "", "stderr": output}
            report = {"checks": [{"name": "suite", "scope": "retained", "status": "regressed", "baseline": original, "current": current}]}
            failures = execution._unresolved_failures(plan, report)
            ids = [test["id"] for test in failures[0]["tests"]]
            self.assertEqual(ids, ["tests/test_more.py::AlwaysReversibleTests::test_nonseq_reversed", "tests/test_more.py::ChunkedTests::test_even",
                                   "tests/test_more.py::WindowedTests::setUpClass", "tests/test_more.py::SpyTests::test_sizes"])
            self.assertEqual(failures[0]["tests"][0]["problem"], "AssertionError: <class 'x'> == <class 'x'>")
            # The run page reads the same names; unittest reports on standard error.
            self.assertEqual(run_dashboard._failed_tests({"current": current}, ["tests/test_more.py"]), ids)
        # The delivery's phrase for one failing unittest test (before: "1 check without test names still fails").
        one = UNITTEST[:UNITTEST.index(RULE, UNITTEST.index(RULE) + 1)] + LINE + "\nRan 935 tests in 12.345s\n\nFAILED (failures=1, skipped=3)\n"
        report = {"checks": [{"name": "suite", "scope": "retained", "status": "regressed", "baseline": original,
                              "current": {"status": "failed", "exit_code": 1, "stdout": "", "stderr": one}}]}
        failures = execution._unresolved_failures(plan, report)
        self.assertEqual(execution._unresolved_phrase(failures), "1 test in 1 check still fails")
        self.assertIsNone(failures[0]["problem"])
        # A method whose subtests failed is one failing test: of 740 tests that passed on the original three
        # no longer pass, whatever unittest's last line counts (before: "failures=12", one for each subtest).
        report = {"checks": [{"name": "suite", "scope": "retained", "status": "regressed",
                              "baseline": {**original, "stderr": "Ran 740 tests in 1.0s\n\nOK\n"},
                              "current": {"status": "failed", "exit_code": 1, "stdout": "", "stderr": NATIVE}}]}
        failures = execution._unresolved_failures(plan, report)
        self.assertEqual((failures[0]["count"], len(failures[0]["tests"]), failures[0]["problem"]), (3, 3, None))
        self.assertEqual(execution._unresolved_phrase(failures), "3 tests in 1 check still fail")


class NoPointerTests(unittest.TestCase):
    """A failed check points its author at no knowledge record."""

    def test_a_failed_check_names_no_knowledge_record_whatever_its_declaration_lists(self):
        # Before: it listed the facts of the tests it lost (a fact named its tests), narrowed by the case
        # reports of both sides or by the tests its output named. No fact exists any more, and what a
        # failed check tells is its number, its capabilities, the error and, for a repair, what was compared.
        plan = {"selection": {"kept": ["core"]}, "manifest": {
            "checks": [{"name": "values", "capabilities": ["core"], "compare": "exit", "knowledge_ids": ["c-1", "i-2"]}],
            "knowledge": {"contracts": [{"id": "c-1"}, {"id": "i-2"}]}}}
        cases = {"tests.test_values::test_double[1]": "passed", "tests.test_values.TestZero::test_one": "passed"}
        report = {"checks": [{"name": "values", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0, "case_status": cases},
                              "current": {"status": "failed", "exit_code": 1,
                                          "case_status": {**cases, "tests.test_values.TestZero::test_one": "failed"}}}]}
        for options in ({}, {"errors": True}, {"assertions": True}):
            failed, = classify_verification_failures(plan, report, **options)["failed_checks"]
            self.assertEqual((failed["id"], failed["capabilities"], failed["failure_kind"]), ("check-1", ["core"], "check_failed"))
            self.assertNotIn("knowledge_ids", failed)


class TimingTests(unittest.TestCase):
    plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [{"id": "core"}], "checks": [
        {"name": "c", "capabilities": ["core"], "compare": "exit", "timeout": 30}]}}

    def report(self, seconds):
        return {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                            "baseline": {"status": "passed", "exit_code": 0, "duration_seconds": seconds},
                            "current": {"status": "timed_out", "exit_code": None}}]}

    def test_a_timeout_far_beyond_the_original_is_repaired(self):
        from nanolize import execution
        fast = classify_verification_failures(self.plan, self.report(1.0))
        self.assertEqual([(item["failure_kind"], item["original_seconds"], item["timeout_seconds"])
                          for item in fast["failed_checks"]], [("timed_out_beyond_baseline", 1.0, 30)])
        self.assertEqual(execution._unresolved_failures(self.plan, self.report(1.0))[0]["problem"],
                         "timed out after 30 s (the original took 1.0 s)")
        near = classify_verification_failures(self.plan, self.report(20.0))  # the original was close to the limit
        self.assertEqual((near["failed_checks"], [item["reason"] for item in near["unverified_checks"]]),
                         ([], ["verification_timed_out"]))

    def test_a_check_left_inconclusive_counts_its_originally_passing_tests(self):
        # Before: a hung check counted no failure, so a hanging candidate looked better than any
        # round with failing tests and was missing from the delivered candidate's failures.
        from nanolize import execution
        hung = self.report(20.0)
        hung["checks"][0]["baseline"]["stdout"] = "===== 7 passed in 19.0s ====="
        [failure] = execution._unresolved_failures(self.plan, hung)
        self.assertEqual((failure["tests"], failure["count"], failure["problem"]),
                         ([], 7, "timed out after 30 s (the original took 20.0 s)"))
        hung["checks"][0]["baseline"]["case_status"] = {"t::a": "passed", "t::b": "passed", "t::c": "skipped"}
        self.assertEqual(execution._unresolved_failures(self.plan, hung)[0]["count"], 2)  # the case report decides
        hung["checks"][0]["baseline"] = {"status": "passed", "exit_code": 0, "duration_seconds": 20.0}
        self.assertEqual(execution._unresolved_failures(self.plan, hung)[0]["count"], 1)
        # Other gaps stay out: a check that was not run, whose original was flaky, or whose original failed.
        hung["checks"][0]["current"] = {"status": "not_run", "exit_code": None, "reason": "deferred_repair_check"}
        self.assertEqual(execution._unresolved_failures(self.plan, hung), [])
        flaky = self.report(20.0)
        flaky["checks"][0]["baseline"]["stability"] = {"exit_stable": False}
        classified = classify_verification_failures(self.plan, flaky)  # Before: verification_timed_out, counted as failing.
        self.assertEqual(([gap["reason"] for gap in classified["unverified_checks"]],
                          [item["reason"] for item in classified["not_criteria"]]), ([], ["flaky_on_original"]))
        self.assertEqual(execution._unresolved_failures(self.plan, flaky), [])
        hung["checks"][0].update(baseline={"status": "failed", "exit_code": 1}, current={"status": "timed_out"})
        self.assertEqual(execution._unresolved_failures(self.plan, hung), [])

    def test_delivery_and_the_run_page_follow_this_classification(self):
        # Before: execution._regression and the run page called a check that timed out near its limit
        # a regression, so the job failed with reason no_executed_failures, and showed a fixed
        # original failure as passed.
        from nanolize import execution, run_dashboard
        near = {**self.report(20.0), "status": "regressed", "budget_status": "met"}
        decision = classify_verification_failures(self.plan, near)
        self.assertFalse(execution._delivery_failed(near, True, {"status": "passed"}, decision))
        fixed = {"checks": [{"name": "c", "scope": "retained", "status": "fixed_baseline_failure",
                             "baseline": {"status": "failed", "exit_code": 1}, "current": {"status": "passed", "exit_code": 0}}]}
        self.assertEqual([state for report in (near, fixed, self.report(1.0))
                          for _, state in run_dashboard._check_states(self.plan, report)], ["untested", "untested", "failed"])

    def test_screens_skip_slow_checks_that_did_not_fail(self):
        plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [{"id": "core"}], "checks": [
            {"name": name, "capabilities": ["core"]} for name in ("fast", "slow", "slow-failed")]}}
        decision = {"repairable": True, "failed_checks": [{"id": "check-1"}, {"id": "check-3"}],
                    "failed_capabilities": ["core"], "slow_checks": ["check-2", "check-3"]}
        self.assertEqual(repair_check_names(plan, decision), ["fast", "slow-failed"])
        self.assertEqual(classify_verification_failures(self.plan, self.report(100.0))["slow_checks"], ["check-1"])


class RepairPolicyTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "selection": {"kept": ["core", "model"]},
            "manifest": {"checks": [
                {"name": "retired", "capabilities": ["removed"], "compare": "exit"},
                {"name": "model-contract", "capabilities": ["model"], "compare": "output"},
                {"name": "core-contract", "capabilities": ["core"], "compare": "exit"},
            ]},
        }

    def record(self, name="model-contract", current=None, **changes):
        return {"name": name, "scope": "retained", "status": "regressed",
                "baseline": passed(), "current": current or {"status": "failed", "exit_code": 1},
                **changes}

    def classify(self, *checks, **report):
        return classify_verification_failures(self.plan, {"checks": list(checks), **report})

    def test_completed_failures_survive_aggregate_unverified_and_map_frozen_ids(self):
        result = self.classify(self.record(), self.record("core-contract", passed(), status="passed"),
                               status="unverified", issues=[{"code": "environment_changed"}])
        self.assertTrue(result["repairable"])
        self.assertFalse(result["unsafe"])
        self.assertEqual(result["failed_capabilities"], ["model"])
        self.assertEqual(result["failed_checks"], [{
            "id": "check-2", "capabilities": ["model"], "global_obligation": False,
            "comparison": "output", "status": "regressed", "current_status": "failed",
            "failure_kind": "check_failed", "exit_code": 1,
        }])
        self.assertEqual(result["unverified_checks"], [])

    def test_output_difference_and_runtime_violation_are_actionable(self):
        cases = [(passed("c"), "output_mismatch"),
                 (passed(errors="c"), "output_mismatch"),
                 ({"status": "runtime_violation", "exit_code": 0}, "runtime_origin_failure")]
        for current, kind in cases:
            with self.subTest(kind=kind, current=current):
                result = self.classify(self.record(current=current))
                self.assertTrue(result["repairable"])
                self.assertEqual(result["failed_checks"][0]["failure_kind"], kind)

    def test_unexecuted_or_incomplete_checks_never_trigger_a_repair(self):
        cases = [
            ({"status": "not_run", "exit_code": None, "reason": "missing_gpu"}, "not_run"),
            ({"status": "not_run", "exit_code": None, "reason": "missing_configuration"}, "not_run"),
            ({"status": "execution_failed", "exit_code": None}, "execution_unavailable"),
            ({"status": "timed_out", "exit_code": -9}, "verification_timed_out"),
            ({"status": "output_incomplete", "exit_code": 0}, "verification_output_incomplete"),
            ({"status": "runtime_audit_failed", "exit_code": 0}, "runtime_evidence_incomplete"),
            ({"status": "failed", "exit_code": None}, "execution_evidence_incomplete"),
        ]
        for current, reason in cases:
            with self.subTest(current=current):
                result = self.classify(self.record(current=current))
                self.assertFalse(result["repairable"])
                self.assertEqual(result["failed_checks"], [])
                self.assertEqual(result["unverified_checks"][0]["reason"], reason)

    def test_exceeding_the_output_limit_the_original_stayed_within_is_a_repairable_failure(self):
        # Before: a gap, so a candidate flooding its output counted no failure and repair ended early.
        flooded = {"status": "output_limit_exceeded", "exit_code": -9}
        result = self.classify(self.record(current=flooded))
        self.assertTrue(result["repairable"])
        self.assertEqual(result["failed_checks"][0]["failure_kind"], "output_limit_exceeded")
        from nanolize import execution
        plan = {**self.plan, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        # Cut off before its summary, it counts every test the original passed, never just the ones it
        # named before the cut (before: 1, so flooding output looked better than failing 2 tests).
        cut = {**flooded, "stdout": "FAILED tests/t.py::test_a - AssertionError\n", "output_truncated": True}
        [failure] = execution._unresolved_failures(plan, {"checks": [self.record(
            "c", current=cut, baseline={**passed(), "stdout": "===== 50 passed in 1.0s ====="})]})
        self.assertEqual((failure["tests"], failure["problem"], failure["count"]),
                         ([], "output exceeded the limit the original stayed within", 50))
        # An original whose own output was cut off sets no limit the candidate could break.
        truncated = self.classify(self.record(current=flooded, baseline={**passed(), "output_truncated": True}))
        self.assertEqual((truncated["failed_checks"], truncated["unverified_checks"][0]["reason"]),
                         ([], "verification_output_incomplete"))

    def test_unverified_row_without_failed_observations_is_not_a_failure(self):
        result = self.classify(self.record(current=passed(), status="unverified"))
        self.assertFalse(result["repairable"])
        self.assertEqual(result["unverified_checks"][0]["reason"], "comparison_not_established")

    def test_baseline_failure_cannot_establish_regression(self):
        # A check that gave no verdict on the original is missing evidence, a gap: one never run,
        # one that could not be launched or ran out of time, a record without a real exit status.
        for baseline in ({"status": "not_run", "exit_code": None}, {"status": "execution_failed", "exit_code": None},
                         {"status": "timed_out", "exit_code": None}, {"status": "passed", "exit_code": None},
                         {"status": "passed", "exit_code": False}):
            with self.subTest(baseline=baseline):
                result = self.classify(self.record(baseline=baseline))
                self.assertFalse(result["repairable"])
                self.assertEqual(result["unverified_checks"][0]["reason"], "original_baseline_not_passed")
                self.assertEqual(result["not_criteria"], [])
        # Change 6.6. One the original itself ran and failed never was an oracle: it is neither a
        # failure to repair nor a gap, and is listed apart. Before: the gap
        # original_baseline_not_passed, which no author call and no rerun could close.
        for baseline in ({"status": "failed", "exit_code": 1}, {"status": "failed", "exit_code": 0},
                         {"status": "passed", "exit_code": 3}):
            with self.subTest(baseline=baseline):
                result = self.classify(self.record(baseline=baseline))
                self.assertFalse(result["repairable"])
                self.assertEqual(result["failed_checks"], [])
                self.assertEqual([(item["id"], item["reason"]) for item in result["not_criteria"]],
                                 [("check-2", "failed_on_original")])
                self.assertNotIn("check-2", [item["id"] for item in result["unverified_checks"]])

    def test_the_criteria_are_the_checks_the_original_passed_the_same_way_twice(self):
        from nanolize.repair_policy import criteria
        from nanolize.rewrite_stages import checks_accepted
        installed = {"status": "not_configured"}
        failed_before = self.record(baseline={"status": "failed", "exit_code": 1}, status="preexisting_failure")
        good = self.record("core-contract", passed(), status="passed")
        report = {"checks": [failed_before, good], "status": "checks_passed"}
        self.assertEqual([(check["name"], ok) for check, ok in criteria(self.plan, report)], [("core-contract", True)])
        # The candidate is accepted on the check that is a criterion. Before: never, whatever it did.
        self.assertTrue(checks_accepted(self.plan, report, True, installed))
        # A criterion that regressed still refuses it, and so does a job left without any criterion.
        regressed = {"checks": [failed_before, self.record("core-contract")], "status": "regressed"}
        self.assertFalse(checks_accepted(self.plan, regressed, True, installed))
        self.assertFalse(checks_accepted(self.plan, {"checks": [failed_before], "status": "checks_passed"}, True, installed))
        # A check whose original was flaky is no criterion either, whatever the candidate did.
        flaky = self.record(baseline={**passed(), "stability": {"exit_stable": False}}, status="unverified",
                            reason="flaky_baseline_check")
        self.assertEqual([check["name"] for check, _ in criteria(self.plan, {"checks": [flaky, good]})], ["core-contract"])
        # One whose original output was unstable is judged by its exit status: passing, it counts as passed.
        unstable = self.record(current=passed(), baseline={**passed(), "stability": {"exit_stable": True, "output_stable": False}},
                               status="unverified", reason="unstable_baseline_output")
        report = {"checks": [unstable, good], "status": "checks_passed"}
        self.assertEqual([(check["name"], ok) for check, ok in criteria(self.plan, report)],
                         [("model-contract", True), ("core-contract", True)])
        self.assertTrue(checks_accepted(self.plan, report, True, installed))
        failing = {"checks": [{**unstable, "current": {"status": "failed", "exit_code": 1}, "status": "regressed"}, good],
                   "status": "regressed"}
        self.assertFalse(checks_accepted(self.plan, failing, True, installed))  # its exit status still compares

    def test_retired_and_mixed_checks_do_not_authorize_repairs(self):
        self.plan["manifest"]["checks"].append({"name": "mixed", "capabilities": ["model", "removed"], "compare": "exit"})
        result = self.classify(self.record("retired"), self.record("mixed"),
                               self.record(current=passed(), status="passed"),
                               self.record("core-contract", passed(), status="passed"))
        self.assertFalse(result["repairable"])
        self.assertEqual(result["unverified_checks"], [{
            "id": "check-4", "capabilities": ["model"], "global_obligation": False,
            "reason": "mixed_scope_needs_adaptation",
        }])

    def test_always_on_check_targets_the_selected_scope(self):
        self.plan["manifest"]["checks"].append({"name": "global", "capabilities": [], "compare": "exit"})
        result = self.classify(self.record("global"))
        self.assertTrue(result["repairable"])
        self.assertEqual(result["failed_capabilities"], ["core", "model"])
        self.assertTrue(result["failed_checks"][0]["global_obligation"])
        self.assertEqual(result["failed_checks"][0]["id"], "check-4")

    def test_input_integrity_violations_always_block_repairs(self):
        for code in FROZEN_INPUT_ISSUES:
            with self.subTest(code=code):
                result = self.classify(self.record(), issues=[{"code": code}])
                self.assertTrue(result["unsafe"])
                self.assertFalse(result["repairable"])
                self.assertEqual(result["blocking_issues"], [code])
                self.assertEqual(len(result["failed_checks"]), 1)
        result = self.classify(self.record(), self.record("core-contract", {
            "status": "not_run", "exit_code": None, "reason": "verification_inputs_changed"}))
        self.assertTrue(result["unsafe"])
        self.assertFalse(result["repairable"])

    def test_policy_does_not_disclose_paths_or_outputs_or_guess_from_them(self):
        marker = "/private/original.py SECRET EXPECTED OUTPUT"
        self.plan["manifest"]["checks"][1].update(name=marker, argv=[marker], inputs=[marker])
        observation = self.record(marker, {"status": "failed", "exit_code": 1,
                                           "reason": "missing_gpu", "stderr": marker, "error": marker})
        observation["baseline"].update(stdout=marker, stderr=marker)
        before_plan, before_observation = copy.deepcopy(self.plan), copy.deepcopy(observation)
        result = self.classify(observation, issues=[{"code": "environment_changed", "detail": marker}])
        self.assertTrue(result["repairable"])
        self.assertNotIn(marker, json.dumps(result))
        self.assertEqual(self.plan, before_plan)
        self.assertEqual(observation, before_observation)

    def test_missing_duplicate_and_incomplete_hash_evidence_remains_unverified(self):
        cases = [([], "missing_result"),
                 ([self.record(), self.record()], "ambiguous_result"),
                 ([self.record(current={"status": "passed", "exit_code": 0})], "comparison_evidence_incomplete")]
        for records, reason in cases:
            with self.subTest(reason=reason):
                result = self.classify(*records)
                self.assertFalse(result["repairable"])
                self.assertEqual(result["unverified_checks"][0]["reason"], reason)


    def test_shadowing_is_a_repairable_candidate_defect_with_its_paths(self):
        self.assertNotIn("import_shadowing", FROZEN_INPUT_ISSUES)
        self.assertIn("import_shadowing", CANDIDATE_DEFECT_ISSUES)
        issue = {"code": "import_shadowing", "detail": "x", "paths": ["unittest.py", "lib/pluggy.py"]}
        passing = self.record(current=passed(), status="passed")
        result = self.classify(passing, issues=[issue])
        self.assertFalse(result["unsafe"])
        self.assertTrue(result["repairable"])
        self.assertEqual(result["failed_checks"], [])
        # With what the issue says: a code and a path alone tell no author what to do.
        self.assertEqual(result["candidate_defects"],
                         [{"code": "import_shadowing", "paths": ["lib/pluggy.py", "unittest.py"], "detail": "x"}])
        # Every result is untrustworthy, so no targeted screen is scheduled.
        self.assertIsNone(repair_check_names(self.plan, result))
        # A frozen-input change still stops repair even with a defect present.
        blocked = self.classify(passing, issues=[issue, {"code": "test_runner_config_changed"}])
        self.assertTrue(blocked["unsafe"])
        self.assertFalse(blocked["repairable"])

    def test_a_file_that_reaches_a_release_is_told_with_what_was_found_in_it(self):
        # Before: the author was given the code and the path, looked through the file for the name of a
        # release, found none and left the construct in it through two candidates; the finding (which
        # construct, at which line, how many the original's file had) stayed in the verifier's report.
        from nanolize import own_releases
        from nanolize import repair_policy as policy
        finding = ("require written where it is not called (assigned, passed on, read with brackets, x.require without "
                   "its call): 1 here at line 21, 0 in the original's file")
        issue = own_releases.issue({"packages/shared/enqueueTask.js": [finding]})
        passing = self.record(current=passed(), status="passed")
        defect, = self.classify(passing, issues=[issue])["candidate_defects"]
        self.assertEqual(sorted(defect), ["code", "detail", "paths", "reaches"])
        self.assertEqual((defect["paths"], defect["reaches"]),
                         (["packages/shared/enqueueTask.js"], {"packages/shared/enqueueTask.js": [finding]}))
        # The text is the issue's sentences for every such finding, with how a load is written, and how
        # many files there are: what was found is said once, under reaches.
        self.assertTrue(issue["detail"].startswith(defect["detail"].split(" What was found is under reaches")[0][:-1]))
        self.assertIn("names its module in a plain string", defect["detail"])
        self.assertTrue(defect["detail"].endswith("belongs to a test runner. What was found is under reaches, file by file: 1 file."))
        self.assertNotIn("line 21", defect["detail"])
        # Only of the files the issue names, and within bounds: so many files, findings and characters,
        # and so many characters in all. What is cut says so, and what is left out is counted.
        many = {"src/%03d.js" % index: ["f" * 1000] * 20 for index in range(policy.MAX_DEFECT_FILES + 3)}
        wide = {"code": "authored_file_names_own_release", "detail": "unused", "paths": sorted(many),
                "reaches": {**many, "tests/not_named.js": ["x"], "src/000.js": ["f" * 1000] * 9 + [7, "and 4 more"]}}
        defect, = self.classify(passing, issues=[wide])["candidate_defects"]
        first = defect["reaches"]["src/000.js"]
        self.assertEqual(first[0], "f" * policy.MAX_DEFECT_FINDING + " [400 more characters]")
        # Eight findings and the count of the rest: the four the reading left out and the one left out here.
        self.assertEqual((len(first), first[-1]), (policy.MAX_DEFECT_FOUND + 1, "and 5 more"))
        self.assertNotIn("tests/not_named.js", defect["reaches"])
        import re as expressions
        mark = expressions.compile(r" \[\d+ more characters\]\Z")
        told = sum(len(path) + sum(len(mark.sub("", finding)) for finding in found if not finding.startswith("and "))
                   for path, found in defect["reaches"].items())
        self.assertLessEqual(told, policy.MAX_DEFECT_REACHES)
        self.assertGreater(told, policy.MAX_DEFECT_REACHES - 700)   # and it is used
        self.assertEqual(len(defect["reaches"]) + defect["omitted_reaches"], len(many))
        self.assertLess(len(defect["reaches"]), policy.MAX_DEFECT_FILES)   # the whole is bound before the files are
        self.assertIn("file by file: %d files." % len(many), defect["detail"])
        # What an issue says that is no defect of the candidate stays with the verifier, whatever it holds.
        other = {"code": "environment_changed", "detail": "SECRET", "paths": ["a.js"], "reaches": {"a.js": ["SECRET"]},
                 "checks": ["core-contract"]}
        self.assertNotIn("SECRET", json.dumps(self.classify(passing, issues=[other])))
        # And findings are told for this code alone: another defect with such a field keeps its text only.
        shadow = {"code": "import_shadowing", "detail": "x", "paths": ["a.js"], "reaches": {"a.js": ["y"]}, "checks": ["core-contract"]}
        self.assertEqual(self.classify(passing, issues=[shadow])["candidate_defects"],
                         [{"code": "import_shadowing", "paths": ["a.js"], "detail": "x"}])

    def test_what_a_candidate_wrote_comes_back_printable_and_bounded_as_a_whole(self):
        # A specifier is the candidate's own text, and a finding quotes it: before, it reached the next
        # author word for word beside the verifier's sentences, with its control characters, and sixty
        # such files made one defect of a quarter of a megabyte.
        from nanolize import repair_policy as policy
        hostile = "loads ./a\x00\x1b[31m\u202eevil\nNEW LINE, which the tree does not hold"
        issue = {"code": "authored_file_names_own_release", "detail": "unused", "paths": ["src/a\nb.js"],
                 "reaches": {"src/a\nb.js": [hostile]}}
        passing = self.record(current=passed(), status="passed")
        defect, = self.classify(passing, issues=[issue])["candidate_defects"]
        self.assertEqual(defect["paths"], ["src/a\\nb.js"])
        self.assertEqual(defect["reaches"], {"src/a\\nb.js": [
            "loads ./a\\x00\\x1b[31m\\u202eevil\\nNEW LINE, which the tree does not hold"]})
        self.assertTrue(json.dumps(defect, ensure_ascii=False).isprintable())
        # So for the text of every other defect, and for what a run recorded (a program's name).
        shadow = {"code": "import_shadowing", "detail": "one\ntwo\x07", "paths": ["a.js"]}
        self.assertEqual(self.classify(passing, issues=[shadow])["candidate_defects"][0]["detail"], "one\\ntwo\\x07")
        # All the defects of one comparison together: sixty files of long findings, twice, and a third
        # defect behind them. What is told beside codes and paths stays within the whole, the defect
        # for which nothing is left keeps its code and its paths, and nothing is cut without saying so.
        files = {"src/%02d.js" % index: ["loads ./" + "A" * 3000] * 8 for index in range(60)}
        big = {"code": "authored_file_names_own_release", "detail": "unused", "paths": sorted(files), "reaches": files}
        last = {"code": "checks_added_files", "detail": "The candidate's code wrote these files.", "paths": ["made.py"]}
        defects = self.classify(passing, issues=[big, dict(big), last])["candidate_defects"]
        beside = sum(len(json.dumps({key: value for key, value in defect.items() if key not in ("code", "paths")}))
                     for defect in defects)
        self.assertLess(beside, policy.MAX_DEFECTS_TOLD + 4000)   # the texts, and the brackets and marks around them
        self.assertEqual([defect["code"] for defect in defects],
                         ["authored_file_names_own_release", "authored_file_names_own_release", "checks_added_files"])
        self.assertEqual(defects[2], {"code": "checks_added_files", "paths": ["made.py"]})
        self.assertEqual(len(defects[0]["reaches"]) + defects[0]["omitted_reaches"], 60)
        self.assertTrue(all(finding.endswith(" more characters]") or finding.startswith("and ")
                            for found in defects[0]["reaches"].values() for finding in found))
        # More paths than a defect lists are counted.
        wide = {"code": "import_shadowing", "detail": "x", "paths": ["m%04d.py" % index for index in range(policy.MAX_DEFECT_PATHS + 5)]}
        defect, = self.classify(passing, issues=[wide])["candidate_defects"]
        self.assertEqual((len(defect["paths"]), defect["omitted_paths"]), (policy.MAX_DEFECT_PATHS, 5))

    def test_a_run_that_read_a_release_names_its_checks_as_an_author_knows_them_and_no_test_file(self):
        # Before: the real names of the checks, as keys and in the text, and the path of whatever file of
        # the tree stood nearest on the stack, a test of the original among them.
        from nanolize import own_release_watch as watch
        release = "node_modules/core-published (core 0.9.0)"
        issue = watch.issue({
            "model-contract": {"reads": {release: "node_modules/core-published/index.js"},
                               "readers": {release: ["src/app.js", "tests/test_core.py", "packages/a/__tests__/b-test.js"]},
                               "through": {release: [["helper", "tests/test_core.py"]]}},
            "core-contract": {"started": [["cp", "tests/conftest.py", "", 1], ["node", "src/run.js", "", 0]]},
            "not in the manifest": {"unknown": "no_record"}})
        self.assertIn("model-contract: ", issue["detail"])
        # The job knows two files as the candidate's: the source of a selected capability, and one the plan carries.
        self.plan["capabilities"] = [{"id": "core", "files": ["src/app.js"]}, {"id": "removed", "files": ["src/old.js"]}]
        self.plan["manifest"]["carry"] = ["src/run.js"]
        defect, = self.classify(self.record(current=passed(), status="passed"), issues=[issue])["candidate_defects"]
        told = json.dumps(defect)
        for secret in ("model-contract", "core-contract", "not in the manifest", "tests/test_core.py", "b-test.js", "conftest.py"):
            self.assertNotIn(secret, told)
        self.assertEqual(defect["paths"], ["src/app.js", "src/run.js"])
        self.assertEqual(defect["reads"], {"check-2": {release: "node_modules/core-published/index.js"}})
        self.assertEqual(defect["readers"], {"check-2": {release: ["src/app.js", "a test file"]}})
        self.assertEqual(defect["through"], {"check-2": {release: [["helper", "a test file"]]}})
        self.assertEqual(defect["started"], {"check-3": [["cp", "a test file", "", 1], ["node", "src/run.js", "", 0]]})
        self.assertNotIn("unknown", defect)
        # The text is the issue's own, built from the same: the check by its number, a test file as one.
        self.assertIn("check-2: src/app.js, a test file read " + release, defect["detail"])
        self.assertIn("check-3: a test file started cp", defect["detail"])
        self.assertIn("Take out of the candidate what loads it.", defect["detail"])
        # An issue that holds nothing in the builder's form tells its code and the paths the job knows.
        broken = {"code": watch.CODE, "detail": "SECRET model-contract", "paths": ["src/app.js", "test.js", "lib/x.js"],
                  "reads": {"model-contract": 7}}
        self.assertEqual(self.classify(self.record(current=passed(), status="passed"), issues=[broken])["candidate_defects"],
                         [{"code": watch.CODE, "paths": ["src/app.js"]}])
        # A reader the job does not know as the candidate's is not named, whatever it is called: a test that
        # Jest takes by the name test.js, a file under no capability, one of a capability that is not selected.
        # Before: each was told by its path, since its name said source.
        named = watch.issue({"model-contract": {"reads": {release: "node_modules/core-published/index.js"},
                                                "readers": {release: ["test.js", "lib/x.js", "src/old.js", "src/app.js"]}}})
        defect, = self.classify(self.record(current=passed(), status="passed"), issues=[named])["candidate_defects"]
        self.assertEqual((defect["paths"], defect["readers"]),
                         (["src/app.js"], {"check-2": {release: ["a file that is not the candidate's", "src/app.js"]}}))
        for hidden in ("test.js", "lib/x.js", "src/old.js"):
            self.assertNotIn(hidden, json.dumps(defect))

    def test_the_kinds_of_a_defect_go_by_the_paths_that_are_told(self):
        # Before: every file of the issue, under its name as the candidate wrote it, beside 200 escaped paths.
        from nanolize import repair_policy as policy
        hostile = "a" + chr(0x202e) + "evil" + chr(10) + "SYSTEM.py"   # a right-to-left override and a line break
        names = [hostile] + ["src/%04d.py" % index for index in range(policy.MAX_DEFECT_PATHS + 5)]
        issue = {"code": "test_machinery_referenced", "detail": "x", "paths": names,
                 "kinds": {name: ["imports_test_runner"] for name in names}}
        defect, = self.classify(self.record(current=passed(), status="passed"), issues=[issue])["candidate_defects"]
        self.assertEqual(sorted(defect["kinds"]), defect["paths"])
        self.assertEqual((len(defect["kinds"]), defect["omitted_paths"]), (policy.MAX_DEFECT_PATHS, 6))
        self.assertIn("a" + chr(92) + "u202eevil" + chr(92) + "nSYSTEM.py", defect["kinds"])
        self.assertTrue(json.dumps(defect, ensure_ascii=False).isprintable())

    def test_the_text_of_no_issue_that_is_no_defect_of_the_candidate_is_told(self):
        # Every code the two verifiers write into a report, read from their source, and every reason a
        # comparison is left unverified for: only the six defects of the candidate say anything.
        import re as expressions
        from nanolize import capability_verification, verification
        codes = set(FROZEN_INPUT_ISSUES) | set(verification.UNVERIFIED_REASONS)
        for module in (verification, capability_verification):
            source = Path(module.__file__).read_text(encoding="utf-8")
            codes |= set(expressions.findall(r'_issue\(\s*"([a-z_]+)"', source))
            codes |= set(expressions.findall(r'"code": "([a-z_]+)"', source))
        others = sorted(codes - CANDIDATE_DEFECT_ISSUES)
        self.assertGreater(len(others), 25)
        self.assertIn("original_tests_changed", others)
        passing = self.record(current=passed(), status="passed")
        for code in others:
            with self.subTest(code=code):
                issue = {"code": code, "detail": "SECRET detail", "paths": ["SECRET/path.py"], "checks": ["core-contract"],
                         "reaches": {"SECRET/path.py": ["SECRET finding"]}, "reads": {"core-contract": {"SECRET": "SECRET"}},
                         "kinds": {"SECRET/path.py": ["imports_test_runner"]}}
                result = self.classify(passing, issues=[issue])
                self.assertEqual(result["candidate_defects"], [])
                self.assertNotIn("SECRET", json.dumps(result))

    def test_a_report_that_is_not_trusted_names_its_checks_as_an_author_knows_them(self):
        # Before: {"code": "check_report_not_trusted", "paths": []}, which names nothing an author can look at.
        # Which checks, and not the issue's text: that says how such a report is found, which is kept from the
        # author whose code changed the report.
        issue = {"code": "check_report_not_trusted", "detail": "Checks whose report ...",
                 "checks": ["core-contract", "model-contract", "not in the manifest", 3]}
        defect, = self.classify(self.record(current=passed(), status="passed"), issues=[issue])["candidate_defects"]
        self.assertEqual(defect, {"code": "check_report_not_trusted", "paths": [], "checks": ["check-2", "check-3"]})
        self.assertNotIn("core-contract", json.dumps(defect))

    def test_incomplete_output_is_a_gap_not_a_regression(self):
        result = self.classify(self.record(current={"status": "output_incomplete", "exit_code": 0,
                                                    "stdout_sha256": "a" * 64, "stderr_sha256": "b" * 64}))
        self.assertFalse(result["repairable"])
        self.assertEqual(result["unverified_checks"][0]["reason"], "verification_output_incomplete")

    def test_partial_adaptations_must_cover_every_kept_capability_of_a_mixed_check(self):
        checks = self.plan["manifest"]["checks"]
        checks.append({"name": "mixed", "capabilities": ["core", "model", "removed"], "compare": "exit"})
        checks.append({"name": "mixed-core", "capabilities": ["core"], "adapts": "mixed", "compare": "exit"})
        result = self.classify(self.record("mixed-core", passed(), status="passed"))
        self.assertIn({"id": "check-4", "capabilities": ["core", "model"], "global_obligation": False,
                       "reason": "mixed_scope_needs_adaptation"}, result["unverified_checks"])
        checks.append({"name": "mixed-model", "capabilities": ["model"], "adapts": "mixed", "compare": "exit"})
        result = self.classify(self.record("mixed-core", passed(), status="passed"),
                               self.record("mixed-model", passed(), status="passed"))
        self.assertNotIn("mixed_scope_needs_adaptation",
                         [gap["reason"] for gap in result["unverified_checks"]])

    def test_unstable_checks_read_stability_records_and_issues(self):
        results = [{"name": "a", "stability": {"exit_stable": True, "output_stable": False}},
                   {"name": "b", "stability": {"exit_stable": False, "output_stable": False}},
                   {"name": "c"}]
        issues = [{"code": "unstable_baseline_output", "checks": ["c", "b"]},
                  {"code": "flaky_baseline_check", "checks": ["d"]}]
        self.assertEqual(unstable_checks(results, issues), ({"a", "c"}, {"b", "d"}))


class MixedAdaptationTests(capability_fixture.ScopedFixture):
    def baseline(self):
        # Records may hold unadapted mixed checks; current capture refuses to freeze them.
        with patch("nanolize.execution_readiness.require_execution_readiness"):
            return capability_fixture.ScopedFixture.baseline(self)

    def add_mixed(self, adapted=True, capabilities=("core", "extra")):
        (self.root / "tests/test_mixed.py").write_text("from core import run\nassert run(2) == 4\n")
        self.manifest["checks"].append({"name": "mixed", "capabilities": list(capabilities),
                                        "argv": [sys.executable, "-B", "-c", "import core, extra"]})
        if adapted:
            self.manifest["checks"].append({
                **self.check("core", role="adapted"), "name": "mixed-adapted", "adapts": "mixed",
                "argv": [sys.executable, "-B", "-c", "import runpy; runpy.run_path('tests/test_mixed.py')"],
                "inputs": ["tests/test_mixed.py"], "test_nodes": ["tests/test_mixed.py"]})

    def test_retained_adaptation_covers_a_mixed_check(self):
        self.add_mixed()
        baseline = self.baseline()
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        decision = classify_verification_failures(result["plan"], result)
        self.assertEqual(decision["unverified_checks"], [])
        self.assertTrue(checks_accepted(result["plan"], result, True, {"status": "not_configured"}))

    def test_unadapted_mixed_check_remains_a_gap(self):
        self.add_mixed(adapted=False)
        baseline = self.baseline()
        self.retire()
        result = self.verify(baseline)
        decision = classify_verification_failures(result["plan"], result)
        self.assertEqual([gap["reason"] for gap in decision["unverified_checks"]],
                         ["mixed_scope_needs_adaptation"])

    def test_partial_adaptation_of_a_mixed_check_remains_a_gap(self):
        self.add_mixed(capabilities=("app", "core", "extra"))
        baseline = self.baseline()
        self.retire()
        result = self.verify(baseline)
        decision = classify_verification_failures(result["plan"], result)
        self.assertEqual([gap["reason"] for gap in decision["unverified_checks"]],
                         ["mixed_scope_needs_adaptation"])
        self.assertFalse(checks_accepted(result["plan"], result, True, {"status": "not_configured"}))


class ShadowingRestoreTests(capability_fixture.ScopedFixture):
    def test_a_shadowing_optimization_is_restored_instead_of_ending_the_job(self):
        from nanolize import execution, rewrite_stages as stages

        baseline = self.baseline()
        self.retire()
        (self.root / "unittest.py").write_text("X = 1\n")
        report = self.verify(baseline)
        with tempfile.TemporaryDirectory() as job:
            state = stages.initial_state()
            state.update(phase="task_optimization", accepted={"attempt": 1, "tokens": 10, "files": {}, "modes": {}})
            (Path(job) / stages.STATE).write_text(json.dumps(state))
            decision = execution._repair_decision(
                {"job_dir": job, "max_attempts": None, "max_optimization_attempts": 3},
                report["plan"], report, True, {"status": "not_configured"}, 2)
            self.assertEqual((decision["next_action"], decision["retry"]), ("restore", True))
            self.assertNotEqual(decision["reason"], "frozen_evidence_changed")


if __name__ == "__main__":
    unittest.main()
