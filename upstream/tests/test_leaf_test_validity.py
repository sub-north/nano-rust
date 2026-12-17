# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Leaf test validity: JUnit parsing, case comparisons, repeated baselines and leaf knockouts."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as execution_fixture
from nanolize import capability_verification as scoped
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities
from nanolize import leaf_test_validity as validity
from nanolize.leaf_test_validity import parse_junit, requested_policy, validate_policy
from nanolize.leaf_test_validity import leaf_tests as validity_tests
from nanolize.repair_policy import classify_verification_failures

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": True}
# A tiny JUnit writer: each case catches its own failure, like pytest.
CASES = """import sys
def case(test):
    try:
        return bool(test())
    except Exception:
        return False
from core import run
cases = {"doubles": case(lambda: run(3) == 6), "zero": case(lambda: run(0) == 0)}
with open(sys.argv[-1], "w") as report:
    report.write("<testsuite>" + "".join(
        '<testcase classname="core" name="%s">%s</testcase>' % (name, "" if ok else "<failure/>")
        for name, ok in cases.items()) + "</testsuite>")
sys.exit(0 if all(cases.values()) else 1)
"""


# A pytest stand-in: writes a JUnit report only to a --junitxml path it is given.
FAKE_PYTEST = """import sys
from core import run
report = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--junitxml=")), None)
cases = {"doubles": run(3) == 6, "zero": run(0) == 0}
if report:
    open(report, "w").write("<testsuite>" + "".join(
        '<testcase classname="tests.check_core" name="%s">%s</testcase>' % (name, "" if ok else "<failure/>")
        for name, ok in cases.items()) + "</testsuite>")
sys.exit(0 if all(cases.values()) else 1)
"""

# A pytest stand-in that collects before it runs: a test module that cannot be imported is reported
# as pytest reports it, and no case runs.
COLLECTING = """import importlib, sys, traceback
name, report = sys.argv[1], sys.argv[2]
try:
    module = importlib.import_module(name)
except Exception:
    traceback.print_exc()
    print("ERROR collecting " + name, file=sys.stderr)
    sys.exit(2)
cases = {}
for test in sorted(item for item in dir(module) if item.startswith("test")):
    try:
        getattr(module, test)()
        cases[test] = ""
    except Exception:
        cases[test] = "<failure/>"
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (name, test, mark)
                                         for test, mark in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""
# A pytest stand-in that reports a failing case as pytest does: the frames of its traceback, one a
# line as ``file:line: in function``, in the case's report and in what it prints.
REPORTING = """import importlib, os, sys, traceback
from xml.sax.saxutils import escape
name, report = sys.argv[1], sys.argv[2]
module = importlib.import_module(name)
def short(error):
    return "".join("%s:%d: in %s\\n" % (os.path.relpath(frame.filename), frame.lineno, frame.name)
                   for frame in traceback.extract_tb(error.__traceback__)[1:]) + "E   %s: %s\\n" % (type(error).__name__, error)
cases = {}
for test in sorted(item for item in dir(module) if item.startswith("test")):
    try:
        getattr(module, test)()
        cases[test] = ""
    except Exception as error:
        cases[test] = "<failure>" + escape(short(error)) + "</failure>"
        print("____ " + test + " ____\\n" + short(error))
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (name, test, mark)
                                         for test, mark in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""
# An interpreter that does not say which modules are being imported: every knocked-out function raises at once.
BLIND = "def _nanolize_importing():\n    return False\n"


def report(path, body):
    Path(path).write_text("<testsuite>" + body + "</testsuite>")
    return parse_junit(path)


class JUnitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_case_statuses_and_counts(self):
        parsed = report(self.directory / "r.xml",
                        '<testcase classname="a" name="ok"/><testcase classname="a" name="bad">'
                        '<failure>Traceback (most recent call last):\n  File "tests/a.py", line 9, in test_bad\n'
                        '  File "core.py", line 4, in &lt;module&gt;</failure></testcase>'
                        '<testcase classname="a" name="skip"><skipped/></testcase>'
                        '<testcase classname="a" name="err"><error type="ImportError"/></testcase>')
        self.assertEqual(parsed["case_status"], {"a::ok": "passed", "a::bad": "failed",
                                                 "a::skip": "skipped", "a::err": "errors"})
        self.assertEqual(parsed["cases"], {"passed": 1, "failed": 1, "errors": 1, "skipped": 1, "executed": 3})
        self.assertEqual(parsed["module_failures"], ["a::bad"])  # it failed while importing a module

    def test_a_property_test_that_vitest_names_with_its_seed_is_one_case_in_every_run(self):
        # Before: @fast-check/vitest names a property test "label (with seed=<number>)", another number in
        # every run. On the original itself two cases were lost and two were new in every repeat, so a check
        # of five test files was unstable, had no knockout and was no criterion on any candidate.
        file, group = "src/server/toolResultEncoding.test.ts", "zero-allocation escaped JSON measurement parity &gt; "
        ascii = "matches JSON.stringify and Buffer.byteLength across ASCII control and punctuation ranges"
        utf16 = "matches JSON.stringify across arbitrary UTF-16 code units including unpaired surrogates"

        def run(first, second):
            return report(self.directory / "r.xml", "".join(
                '<testcase classname="%s" name="%s%s" time="0.005"></testcase>' % (file, group, name) for name in (
                    "counts actual UTF-8 structured and escaped text bytes", ascii + " (with seed=%s)" % first,
                    utf16 + " (with seed=%s)" % second)))["case_status"]
        once, again = run("193545332", "-1087122677"), run("506477215", "2122712693")
        self.assertEqual(once, again)
        plain = group.replace("&gt;", ">")
        self.assertEqual(once, {file + "::" + plain + "counts actual UTF-8 structured and escaped text bytes": "passed",
                                file + "::" + plain + ascii: "passed", file + "::" + plain + utf16: "passed"})
        # Nothing else of a name changes: a seed that is not the name's end, one that is no number, a name of
        # another runner (pytest's class name is a module, the Node runner's is "test").
        kept = report(self.directory / "k.xml",
                      '<testcase classname="src/a.test.ts" name="a (with seed=12) and more"/>'
                      '<testcase classname="src/a.test.ts" name="b (with seed=abc)"/>'
                      '<testcase classname="src/a.test.ts" name="c (with seed=12) "/>'
                      '<testcase classname="src/a.test.ts" name="d(with seed=12)"/>'
                      '<testcase classname="tests.test_a" name="test_e (with seed=12)"/>'
                      '<testsuite disabled="0"><testcase classname="test" name="f (with seed=12)"/></testsuite>')["case_status"]
        self.assertEqual(sorted(kept), ["src/a.test.ts::a (with seed=12) and more", "src/a.test.ts::b (with seed=abc)",
                                        "src/a.test.ts::c (with seed=12) ", "src/a.test.ts::d(with seed=12)",
                                        "test::f (with seed=12)", "tests.test_a::test_e (with seed=12)"])
        # Two cases that would fall on one name keep theirs: two property tests of one label, and a test of the
        # label's own name beside a property test. Before, the two were one case with the worse outcome, and a
        # passed case was hidden behind a failed one.
        both = report(self.directory / "b.xml",
                      '<testcase classname="src/a.test.ts" name="g &gt; prop (with seed=1)"><failure message="no"/></testcase>'
                      '<testcase classname="src/a.test.ts" name="g &gt; prop (with seed=2)"/>'
                      '<testcase classname="src/a.test.ts" name="h &gt; plain"/>'
                      '<testcase classname="src/a.test.ts" name="h &gt; plain (with seed=-7)"/>'
                      '<testcase classname="src/a.test.ts" name="h &gt; alone (with seed=3)"/>')
        self.assertEqual(both["case_status"], {"src/a.test.ts::g > prop (with seed=1)": "failed",
                                               "src/a.test.ts::g > prop (with seed=2)": "passed",
                                               "src/a.test.ts::h > plain": "passed", "src/a.test.ts::h > plain (with seed=-7)": "passed",
                                               "src/a.test.ts::h > alone": "passed"})
        self.assertEqual(both["cases"], {"passed": 4, "failed": 1, "errors": 0, "skipped": 0, "executed": 5})

    def test_two_tests_of_one_name_in_a_node_runners_report_are_two_cases(self):
        # The Node test runner gives every case the class name "test": a test in a group and one of the
        # same name beside it were one case, and so were two in two files. Told apart by the groups
        # around a case and, where the report names files, by the file, relative to the tree.
        path = self.directory / "node.xml"
        path.write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n<testsuites>\n'
            '\t<testcase name="adds" time="0.0007" classname="test"/>\n'
            '\t<testsuite name="group" time="0.0003" disabled="0" errors="0" tests="2" failures="0" skipped="1" hostname="h">\n'
            '\t\t<testcase name="adds" time="0.0001" classname="test"/>\n'
            '\t\t<testcase name="skipped" time="0.0001" classname="test"><skipped type="skipped" message="true"/></testcase>\n'
            '\t\t<testsuite name="inner" time="0.0003" disabled="0" errors="0" tests="1" failures="1" skipped="0" hostname="h">\n'
            '\t\t\t<testcase name="adds" time="0.001" classname="test" failure="3 == 4"><failure type="testCodeFailure" '
            'message="3 == 4">Error [ERR_TEST_FAILURE]: 3 == 4</failure></testcase>\n'
            '\t\t</testsuite>\n\t</testsuite>\n\t<!-- tests 4 -->\n</testsuites>\n')
        parsed = parse_junit(path)
        self.assertEqual(parsed["case_status"], {"test::adds": "passed", "test::group > adds": "passed",
                                                 "test::group > skipped": "skipped", "test::group > inner > adds": "failed"})
        self.assertEqual(parsed["cases"], {"passed": 2, "failed": 1, "errors": 0, "skipped": 1, "executed": 3})
        # A report that names the files: two top-level tests of one name in two files are two cases, called
        # by the file as the tree has it, whatever directory the tree lies in.
        tree = self.directory / "tree"
        (tree / "tests").mkdir(parents=True)
        named = ('<testsuites><testcase name="adds" classname="test" file="%s"/>'
                 '<testcase name="adds" classname="test" file="%s"><failure message="3 == 4"/></testcase>'
                 '<testsuite name="group" disabled="0" file="tests/c.test.mjs"><testcase name="adds" classname="test"/></testsuite>'
                 '<testcase name="adds" classname="test" file="/elsewhere/d.test.mjs"/></testsuites>'
                 % (tree / "tests/a.test.mjs", tree / "tests/b.test.mjs"))
        path.write_text(named)
        self.assertEqual(parse_junit(path, tree)["case_status"], {
            "tests/a.test.mjs::adds": "passed", "tests/b.test.mjs::adds": "failed",
            "tests/c.test.mjs::group > adds": "passed", "test::adds": "passed"})  # a file outside the tree names nothing
        # Without the tree an absolute name says nothing that is the same on both sides: as without files.
        self.assertEqual(parse_junit(path)["case_status"], {"test::adds": "failed", "tests/c.test.mjs::group > adds": "passed"})

    def test_the_cases_of_pytest_and_vitest_are_called_as_before(self):
        path = self.directory / "other.xml"
        # pytest, with a module named test at the root: its class name is "test" too, inside the suite "pytest".
        path.write_text('<testsuites><testsuite name="pytest" errors="0" failures="0" skipped="0" tests="2" time="0.1" '
                        'timestamp="2026-01-01T00:00:00" hostname="h"><testcase classname="test" name="test_adds" '
                        'file="test.py" line="3"/><testcase classname="pkg.tests.test_core.TestCore" name="test_runs"/>'
                        '</testsuite></testsuites>')
        self.assertEqual(parse_junit(path, self.directory)["case_status"],
                         {"test::test_adds": "passed", "pkg.tests.test_core.TestCore::test_runs": "passed"})
        # vitest: the class name is the file, and a group is part of the name.
        path.write_text('<testsuites name="vitest tests" tests="2" failures="0" errors="0" time="0.2">'
                        '<testsuite name="tests/calc.test.ts" timestamp="2026-01-01T00:00:00.000Z" hostname="h" tests="2" '
                        'failures="0" errors="0" skipped="0" time="0.01"><testcase classname="tests/calc.test.ts" '
                        'name="group &gt; adds" time="0.001"/><testcase classname="tests/calc.test.ts" name="adds" time="0.001"/>'
                        '</testsuite></testsuites>')
        self.assertEqual(parse_junit(path, self.directory)["case_status"],
                         {"tests/calc.test.ts::group > adds": "passed", "tests/calc.test.ts::adds": "passed"})

    def test_the_stated_reasons_of_skipped_cases_are_kept_bounded_and_counted(self):
        # Before: only that a case was skipped was read, so nothing could say "212 cases want a GPU".
        def skip(name, message=None, text=""):
            stated = "" if message is None else ' message="%s"' % message
            return '<testcase classname="a" name="%s"><skipped%s>%s</skipped></testcase>' % (name, stated, text)
        parsed = report(self.directory / "r.xml",
                        skip("gpu1", "CUDA is not available", "/work/tree/tests/a.py:3: CUDA is not available")
                        + skip("gpu2", "CUDA is not available") + skip("plain") + skip("empty", "")
                        + skip("lib", "could not import 'torch': No module named 'torch'")
                        + skip("long", "x" * 500) + skip("place", "needs   /srv/data/models/big.bin here")
                        # Skipped in its setup, then an error in its teardown: the case was not skipped.
                        + skip("twice", "only here") + '<testcase classname="a" name="twice"><error/></testcase>'
                        + '<testcase classname="a" name="ok"/>')
        self.assertEqual(parsed["cases"], {"passed": 1, "failed": 0, "errors": 1, "skipped": 7, "executed": 2})
        self.assertEqual(parsed["case_skips"], [
            {"reason": "CUDA is not available", "cases": 2},  # the message, never the text with the tree's path
            {"reason": "could not import 'torch': No module named 'torch'", "cases": 1},
            {"reason": "needs <path> here", "cases": 1},  # one line, no absolute path
            {"reason": "x" * (validity.MAX_SKIP_REASON - 1) + "…", "cases": 1}])
        # No more different reasons than the bound: the cases of the others are counted as skipped, without one.
        with patch.object(validity, "MAX_SKIP_REASONS", 2):
            few = report(self.directory / "r.xml", "".join(skip("c%d" % index, "reason %d" % (index % 3))
                                                           for index in range(9)))
        self.assertEqual((few["cases"]["skipped"], few["case_skips"]),
                         (9, [{"reason": "reason 0", "cases": 3}, {"reason": "reason 1", "cases": 3}]))
        # A report that states no reason holds no such entry, as before.
        self.assertNotIn("case_skips", report(self.directory / "r.xml", skip("plain") + '<testcase classname="a" name="ok"/>'))
        # A test module that is skipped as a whole (pytest.importorskip at its top): pytest writes one case
        # for the module, its constant as the message, and the reason in the text behind the file and the
        # line. Before, the record held "collection skipped" and nothing said which package was not there.
        def module(name, text):
            return '<testcase classname="" name="%s"><skipped message="collection skipped">%s</skipped></testcase>' % (name, text)
        absent = "could not import 'torch': No module named 'torch'"
        whole = report(self.directory / "r.xml",
                       module("tests.test_a", """('/work/tree/tests/test_a.py', 2, "Skipped: %s")""" % absent)
                       + module("tests.test_b", """('/work/tree/tests/test_b.py', 14, "Skipped: %s")""" % absent)
                       + skip("one", absent)
                       # repr of a reason that holds both quotation marks; and one that names a path of the tree
                       + module("tests.test_c", r"""('/work/tree/tests/test_c.py', 1, 'Skipped: needs "lib\'s" /work/tree/data here')""")
                       + module("tests.test_d", "not what pytest writes") + module("tests.test_e", "('x', 1, 'Skipped: a' + 'b')")
                       + '<testcase classname="a" name="ok"/>')
        self.assertEqual(whole["cases"], {"passed": 1, "failed": 0, "errors": 0, "skipped": 6, "executed": 1})
        self.assertEqual(whole["case_skips"], [
            {"reason": absent, "cases": 3, "modules": 2},  # each module is one case, whatever number of tests it holds
            {"reason": "collection skipped", "cases": 2, "modules": 2},  # a text that does not read so: the constant
            {"reason": 'needs "lib\'s" <path> here', "cases": 1, "modules": 1}])  # never the file of the module
        self.assertNotIn("/work/tree", json.dumps(whole["case_skips"]))
        # What gives a result's cases up gives the reasons up with them.
        result = {"name": "c", "status": "passed", **parsed}
        legacy._without_case_evidence(result)
        self.assertEqual(result, {"name": "c", "status": "passed", "case_evidence": "unavailable",
                                  "case_evidence_reason": "records_too_large"})

    def test_a_case_reported_twice_keeps_its_worse_outcome(self):
        # pytest reports a test that fails and then errors in teardown as two cases with one name.
        parsed = report(self.directory / "r.xml", '<testcase classname="a" name="x"><failure/></testcase>'
                        '<testcase classname="a" name="y"/><testcase classname="a" name="x"><error/></testcase>')
        self.assertEqual((parsed["case_status"], parsed["cases"]["executed"]), ({"a::x": "errors", "a::y": "passed"}, 2))

    def test_a_program_a_case_runs_is_no_import_failure(self):
        # A case that ran a script and kept its traceback: the script's own top level is its entry.
        parsed = report(self.directory / "r.xml",
                        '<testcase classname="a" name="cli"><failure>Traceback (most recent call last):\n'
                        '  File "cli.py", line 9, in &lt;module&gt;\n  File "cli.py", line 4, in main</failure></testcase>'
                        '<testcase classname="a" name="lib"><failure>tests/a.py:3: in test_lib\n'
                        'core.py:5: in &lt;module&gt;\ncore.py:2: in run</failure></testcase>')
        self.assertEqual(parsed["module_failures"], ["a::lib"])
        # The same in the frames pytest prints: a program a test runs with runpy is entered, not imported.
        ran = ("tests/a.py:3: in test_cli\n    runpy.run_path('cli.py', run_name='__main__')\n"
               "&lt;frozen runpy&gt;:291: in run_path\n    ???\n&lt;frozen runpy&gt;:98: in _run_module_code\n    ???\n"
               "&lt;frozen runpy&gt;:88: in _run_code\n    ???\ncli.py:9: in &lt;module&gt;\n    main()\n"
               "cli.py:4: in main\n    raise NotImplementedError('nanolize knockout')\n")
        parsed = report(self.directory / "r.xml",
                        '<testcase classname="a" name="cli"><failure>' + ran + '</failure></testcase>'
                        '<testcase classname="a" name="lib"><failure>tests/a.py:3: in test_lib\n    import core\n'
                        'core.py:5: in &lt;module&gt;\n    VALUE = run()\ncore.py:2: in run</failure></testcase>')
        self.assertEqual(parsed["module_failures"], ["a::lib"])

    def test_unsafe_missing_nameless_and_linked_reports_are_unavailable(self):
        # Each is no report that can be read, and the result says so (it said nothing but "unavailable").
        unread = {"case_evidence": "unavailable", "case_evidence_reason": "invalid_report"}
        path = self.directory / "r.xml"
        path.write_text('<!DOCTYPE x [<!ENTITY e "boom">]><testsuite/>')
        self.assertEqual(parse_junit(path), unread)
        self.assertEqual(parse_junit(self.directory / "missing.xml"), unread)
        self.assertEqual(report(path, '<testcase classname="a"/>'), unread)
        link = self.directory / "link.xml"
        link.symlink_to(path)
        self.assertEqual(parse_junit(link), unread)
        for text in ("<testsuite><testcase classname='a' name='x'/>", "<report><testcase classname='a' name='x'/></report>",
                     "<testsuite><testcase classname='a' name='x\x00'/></testsuite>", "no report at all", ""):
            path.write_text(text)
            self.assertEqual(parse_junit(path), unread, text)
        path.write_bytes("<testsuite><testcase classname='a' name='é'/></testsuite>".encode("latin-1"))
        self.assertEqual(parse_junit(path), unread)  # a report is UTF-8 text, whatever its declaration says
        self.assertEqual(parse_junit(self.directory), unread)  # a directory where the report should be
        if os.path.isdir("/proc/self/fd"):  # and its descriptor is closed again
            before = len(os.listdir("/proc/self/fd"))
            parse_junit(self.directory)
            self.assertEqual(len(os.listdir("/proc/self/fd")), before)

    @staticmethod
    def many(count, name="test_version[%d]", classname="tests.test_version", body=""):
        """The text of a report of ``count`` passing cases."""
        return "<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (classname, name % index, body)
                                       for index in range(count)) + "</testsuite>"

    def test_a_report_of_fifty_thousand_cases_is_read(self):
        # packaging: the check of its version tests reports 51,511 cases, with identifiers of 4.5 MB in a report
        # of 7 MB. Each of three bounds (20,000 cases, 2 MiB of identifiers, 8 MiB) refused the report whole: the
        # check was judged by its exit status alone, was no valid test of its leaves and ran twice at the baseline.
        path = self.directory / "r.xml"
        name = "test_compare[" + "left-and-right-version-of-a-comparison-" * 3 + "%d]"
        path.write_text(self.many(51_511, name))
        self.assertGreater(path.stat().st_size, 8 * 1024 * 1024)
        parsed = parse_junit(path)
        self.assertEqual(parsed["case_evidence"], "available")
        self.assertEqual(parsed["cases"], {"passed": 51_511, "failed": 0, "errors": 0, "skipped": 0, "executed": 51_511})
        self.assertGreater(sum(map(len, parsed["case_status"])), 2 * 1024 * 1024)
        self.assertEqual(parsed["case_status"]["tests.test_version::" + name % 51_510], "passed")
        self.assertEqual((validity.MAX_CASES, validity.MAX_CASE_BYTES, validity.MAX_JUNIT_BYTES),
                         (100_000, 8 * 1024 * 1024, 32 * 1024 * 1024))

    def test_a_report_that_is_too_large_to_read_says_which_bound_it_exceeds(self):
        # Every refusal was the same bare "unavailable": a report of too many cases read like one that was
        # never written.
        path = self.directory / "r.xml"
        path.write_text(self.many(4))
        with patch.object(validity, "MAX_CASES", 4):
            self.assertEqual(parse_junit(path)["cases"]["executed"], 4)  # at the bound: read
            # A case reported twice is one case, also at the bound.
            path.write_text(self.many(4) .replace("</testsuite>", '<testcase classname="tests.test_version" '
                                                                  'name="test_version[0]"><error/></testcase></testsuite>'))
            self.assertEqual(parse_junit(path)["cases"], {"passed": 3, "failed": 0, "errors": 1, "skipped": 0, "executed": 4})
            path.write_text(self.many(5))
            self.assertEqual(parse_junit(path), {"case_evidence": "unavailable", "case_evidence_reason": "too_many_cases"})
        size = sum(len("tests.test_version::test_version[%d]" % index) for index in range(5))
        with patch.object(validity, "MAX_CASE_BYTES", size):
            self.assertEqual(parse_junit(path)["cases"]["executed"], 5)
        with patch.object(validity, "MAX_CASE_BYTES", size - 1):
            self.assertEqual(parse_junit(path),
                             {"case_evidence": "unavailable", "case_evidence_reason": "case_identities_too_large"})
        with patch.object(validity, "MAX_JUNIT_BYTES", path.stat().st_size):
            self.assertEqual(parse_junit(path)["cases"]["executed"], 5)
        with patch.object(validity, "MAX_JUNIT_BYTES", path.stat().st_size - 1):
            self.assertEqual(parse_junit(path), {"case_evidence": "unavailable", "case_evidence_reason": "report_too_large"})
        # A report that is too large is not read to its end to learn what else is wrong with it.
        path.write_text(self.many(5) + "<trailing")
        with patch.object(validity, "MAX_CASES", 4):
            self.assertEqual(parse_junit(path)["case_evidence_reason"], "too_many_cases")
        self.assertEqual(parse_junit(path)["case_evidence_reason"], "invalid_report")

    def test_a_report_is_read_in_pieces_as_it_is_read_whole(self):
        # The report is read piece by piece. What the reading of the whole text refused or kept is the same
        # wherever a piece ends: inside a character, inside a declaration, between a case and its failure.
        path = self.directory / "r.xml"
        text = ('<?xml version="1.0" encoding="utf-8"?>\n<testsuites><testsuite name="s"><properties><property name="p" '
                'value="v"/></properties><testcase classname="tests.t" name="test_é[日本語-%d]"><failure message="m">'
                'tests/t.py:3: in test_é\ncore.py:5: in &lt;module&gt;\n</failure><system-out>é</system-out></testcase>'
                '<testcase classname="tests.t" name="skip"><skipped/></testcase></testsuite>'
                '<testsuite><testcase classname="tests.u" name="ok"/></testsuite></testsuites>')
        path.write_text(text, encoding="utf-8")
        whole = parse_junit(path)
        self.assertEqual(whole["case_status"], {"tests.t::test_é[日本語-%d]": "failed", "tests.t::skip": "skipped",
                                                "tests.u::ok": "passed"})
        self.assertEqual(whole["module_failures"], ["tests.t::test_é[日本語-%d]"])
        for size in (1, 2, 3, 5, 7, 64):
            with self.subTest(size=size), patch.object(validity, "_PIECE", size):
                self.assertEqual(parse_junit(path), whole)
                encoded = text.encode()
                path.write_bytes(b"\xef\xbb\xbf" + encoded)  # with a byte order mark, as before
                self.assertEqual(parse_junit(path), whole)
                for unsafe in (b'<!DOCTYPE x [<!ENTITY e "boom">]>' + encoded,           # a declaration
                               encoded.replace(b"</testsuites>", b"<!-- <!entity --></testsuites>"),  # its words in a comment
                               encoded.replace(b"<system-out>", b"<system-out><![CDATA[<! \n DOCTYPE html>]]>"),
                               encoded.replace("日本語".encode(), "日本語\x00".encode()),  # a NUL
                               encoded.replace("é".encode(), b"\xc3"),                    # half a character
                               encoded[:-1], encoded + b"\xe6\x97"):                      # cut off, in a tag or in a character
                    path.write_bytes(unsafe)
                    self.assertEqual(parse_junit(path), {"case_evidence": "unavailable",
                                                         "case_evidence_reason": "invalid_report"}, unsafe[:60])
                path.write_bytes(encoded)

    def test_the_time_to_read_a_report_grows_with_its_cases_and_not_with_their_square(self):
        # Review: a failed case whose traceback passes through a module's top level was looked up in the list of
        # all such cases before it. 100,000 of them, a report inside every bound, took 158 s to read, after the
        # check had ended, where no check's timeout bounds it; the same cases without that frame took 1.2 s.
        failure = ("<failure message=\"ModuleNotFoundError: No module named 'pkg._gone'\">tests/test_version.py:9: in test\n"
                   "    compare()\npkg/version.py:3: in &lt;module&gt;\n    import pkg._gone\nE   ModuleNotFoundError</failure>")
        path = self.directory / "r.xml"

        def seconds(count):
            path.write_text(self.many(count, body=failure))
            best = float("inf")
            for _ in range(2):  # the processor's time, the better of two readings: other work on the machine is not counted
                started = time.process_time()
                parsed = parse_junit(path)
                best = min(best, time.process_time() - started)
            self.assertEqual((parsed["cases"]["failed"], len(parsed["module_failures"])), (count, count))
            return best

        few, many = seconds(4_000), seconds(32_000)
        self.assertLess(many, 20 * few)  # eight times the cases: about eight times the time, and forty with the list

    def test_white_space_after_an_opening_mark_is_scanned_once_however_long_it_is(self):
        # Review: text that holds "<!" and then white space only (the captured output of a test can) was kept
        # whole for the scan of the next piece and scanned again with every piece: 8 MiB took 27 s to read, where
        # the whole text is scanned once (0.4 s).
        path = self.directory / "r.xml"

        def report(inside):
            path.write_bytes(b'<testsuite><testcase classname="a" name="x"><system-out><![CDATA[' + inside
                             + b"]]></system-out></testcase></testsuite>")

        class Counting:
            """The pattern of the scan, counting the characters it is given."""
            def __init__(self, pattern):
                self.pattern, self.characters = pattern, 0

            def search(self, text):
                self.characters += len(text)
                return self.pattern.search(text)

        report(b"<!" + b" \n" * 100_000)
        counting = Counting(validity._DECLARATION_FOLLOWED)
        with patch.object(validity, "_PIECE", 1024), patch.object(validity, "_DECLARATION_FOLLOWED", counting):
            parsed = parse_junit(path)
        self.assertEqual(parsed["case_status"], {"a::x": "passed"})
        self.assertLess(counting.characters, 2 * path.stat().st_size)
        # A run of white space before a declaration's word is still the beginning of one, wherever a piece
        # ends in it, and before any other word it is none: as in the text read whole.
        for size in (1, 7, 1024):
            with self.subTest(size=size), patch.object(validity, "_PIECE", size):
                report(b"<!" + b" \n\t" * 700 + b"DOCTYPE html>")
                self.assertEqual(parse_junit(path), {"case_evidence": "unavailable", "case_evidence_reason": "invalid_report"})
                report(b"x <!" + b" \n\t" * 700 + b"entity")
                self.assertEqual(parse_junit(path), {"case_evidence": "unavailable", "case_evidence_reason": "invalid_report"})
                report(b"<!" + b" \n\t" * 700 + b"DOCTYPES and <! ENTITYX")
                self.assertEqual(parse_junit(path)["case_status"], {"a::x": "passed"})

    def test_a_large_report_is_not_held_in_memory(self):
        # Read at once, a report of 32 MiB is that much as bytes, as much again as text and several times
        # that as a tree. Read in pieces, what is held is the piece, the case being read and the statuses.
        import tracemalloc
        path = self.directory / "r.xml"
        path.write_text(self.many(1000, body="<system-out>" + "captured output of the case. " * 150 + "</system-out>"))
        size = path.stat().st_size
        self.assertGreater(size, 4 * 1024 * 1024)
        tracing = tracemalloc.is_tracing()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            parsed = parse_junit(path)
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not tracing:
                tracemalloc.stop()
        self.assertEqual(parsed["cases"]["executed"], 1000)
        self.assertLess(peak, size // 4)

    def test_policy_defaults_and_rejections(self):
        self.assertIsNone(validate_policy(None))
        self.assertIsNone(validate_policy(False))
        self.assertEqual((validate_policy({})["repetitions"], validate_policy({})["strict"]), (3, False))
        # Interfaces validate by default and only warn; False turns validation off.
        self.assertEqual(validate_policy(requested_policy(None)), validate_policy({}))
        self.assertIsNone(validate_policy(requested_policy(False)))
        for bad in ({"unknown": 1}, {"repetitions": 1}, {"max_workers": 0}, {"strict": 1}, {"knockout_scope": "parents"},
                    {"provenance_ref": "HEAD"},
                    {"coverage_exemptions": [{"capability": "a", "reason": "x"}, {"capability": "a", "reason": "y"}]}):
            with self.assertRaises(ValueError):
                validate_policy(bad)


class CaseComparisonTests(unittest.TestCase):
    check = {"name": "c", "compare": "exit"}
    passed = {"status": "passed", "exit_code": 0, "case_status": {"a::x": "passed", "a::y": "passed"}}

    def compare(self, cases):
        current = {"status": "passed", "exit_code": 0}
        if cases is not None:
            current["case_status"] = cases
        return legacy.compare_result(self.check, self.passed, current)

    def test_originally_passing_cases_must_still_pass(self):
        self.assertEqual(self.compare({"a::x": "passed", "a::y": "passed", "a::new": "skipped"}), ("passed", None))
        self.assertEqual(self.compare({"a::x": "passed", "a::y": "skipped"}),
                         ("regressed", "baseline_cases_not_executed"))
        self.assertEqual(self.compare({"a::x": "passed"}), ("regressed", "baseline_cases_not_executed"))
        self.assertEqual(self.compare({"a::x": "failed", "a::y": "skipped"}), ("regressed", "baseline_cases_failed"))
        self.assertEqual(self.compare(None), ("unverified", "case_report_missing"))

    def test_conclusive_regressions_outrank_a_missing_case_report(self):
        output = {**self.check, "compare": "output"}
        previous = {**self.passed, "stdout_sha256": "a", "stderr_sha256": "a"}
        current = {"status": "passed", "exit_code": 0, "stdout_sha256": "b", "stderr_sha256": "a"}
        self.assertEqual(legacy.compare_result(output, previous, current), ("regressed", None))
        self.assertEqual(legacy.compare_result(output, previous, {**current, "stdout_sha256": "a"}),
                         ("unverified", "case_report_missing"))
        # Stable cases still compare when the original's output differed between runs.
        skipped = {**current, "case_status": {"a::x": "passed", "a::y": "skipped"}}
        self.assertEqual(legacy.compare_result(output, previous, skipped, unstable={"c"}),
                         ("regressed", "baseline_cases_not_executed"))
        # A missing report is a reported gap, so verification cannot pass with it.
        self.assertEqual([issue["code"] for issue in legacy.unverified_comparison_issues(
            [{"name": "c", "reason": "case_report_missing"}])], ["case_report_missing"])

    def test_pytest_commands_get_a_case_report_only_at_run_time(self):
        def argv(*items):
            return legacy.with_case_report({"name": "c", "argv": list(items)})["argv"]
        self.assertEqual(argv("python", "-m", "pytest", "tests"), ["python", "-m", "pytest", "--junitxml={junit_path}", "tests"])
        self.assertEqual(argv("pytest", "-q", "--", "tests"), ["pytest", "--junitxml={junit_path}", "-q", "--", "tests"])
        self.assertEqual(argv("pytest", "--junit-xml=own.xml"), ["pytest", "--junit-xml=own.xml"])  # the owner's report
        self.assertEqual(argv("python", "-c", "import pytest"), ["python", "-c", "import pytest"])

    def test_pytest_is_detected_only_where_it_is_the_program(self):
        from nanolize.check_scope import _nodes
        from nanolize.execution import _test_template
        def argv(*items):
            return legacy.with_case_report({"name": "c", "argv": list(items)})["argv"]
        self.assertEqual(argv("uv", "run", "--with", "pytest", "--", "pytest", "t"),
                         ["uv", "run", "--with", "pytest", "--", "pytest", "--junitxml={junit_path}", "t"])
        for command in (["tox", "-e", "pytest"], ["nox", "-s", "pytest"], ["make", "test", "PYTEST=bin/pytest"]):
            self.assertEqual(argv(*command), command)
        command = ["poetry", "run", "python", "-m", "pytest", "tests/test_x.py"]
        self.assertEqual(_nodes({"argv": command}, Path(".")), ["tests/test_x.py"])
        plan = {"checks": {"retained": [{"name": "c"}]},
                "manifest": {"checks": [{"name": "c", "argv": ["uv", "run", "--with", "pytest", "pytest", "-x"]}]}}
        self.assertEqual(_test_template(plan)["argv"],
                         ["uv", "run", "--with", "pytest", "pytest", "{test_file}", "--junitxml={junit_path}"])

    def test_kill_kinds_follow_the_originally_passing_cases(self):
        from nanolize.leaf_test_validity import _kill_kind
        failed = {"status": "failed", "case_status": {"a::x": "failed", "a::y": "passed"}}
        vanished = {"status": "failed", "case_status": {"a::y": "passed", "b::module": "errors"}}
        self.assertEqual(_kill_kind(failed, self.passed, ["core.py"]), "behavior")
        self.assertEqual(_kill_kind(vanished, self.passed, ["core.py"]), "import")

    def test_a_case_that_fails_while_importing_is_no_behavioral_kill(self):
        from nanolize.leaf_test_validity import _kill_kind
        importing = {"status": "failed", "case_status": {"a::x": "failed", "a::y": "passed"}, "module_failures": ["a::x"]}
        self.assertEqual(_kill_kind(importing, self.passed, ["core.py"]), "import")
        self.assertEqual(_kill_kind({**importing, "module_failures": []}, self.passed, ["core.py"]), "behavior")

    def test_only_a_module_being_imported_is_an_import_failure(self):
        script = ('Traceback (most recent call last):\n  File "/x/cli.py", line 9, in <module>\n    main()\n'
                  '  File "/x/cli.py", line 4, in main\n    raise NotImplementedError\n')
        runpy = ('Traceback (most recent call last):\n  File "<frozen runpy>", line 198, in _run_module_as_main\n'
                 '  File "<frozen runpy>", line 88, in _run_code\n  File "/x/cli.py", line 9, in <module>\n'
                 '  File "/x/cli.py", line 4, in main\n')
        imported = ('Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
                    '  File "/x/cli.py", line 12, in <module>\n  File "/x/cli.py", line 4, in main\n')
        doctest = ('Traceback (most recent call last):\n  File "/usr/lib/doctest.py", line 1368, in __run\n'
                   '  File "<doctest cli.main[0]>", line 1, in <module>\n  File "/x/cli.py", line 4, in main\n')
        self.assertEqual([validity._imports_knocked(text, ["cli.py"]) for text in (script, runpy, imported, doctest)],
                         [False, False, True, False])
        self.assertEqual(validity._kill_kind({"status": "failed", "stderr": script}, {}, ["cli.py"]), "behavior")
        self.assertEqual(validity._kill_kind({"status": "failed", "stderr": imported}, {}, ["cli.py"]), "import")

    def test_a_program_a_test_runs_with_runpy_fails_by_behavior(self):
        # A test function runs a command-line program with runpy.run_path(..., run_name="__main__") and the
        # knocked-out program raises: pytest reports one failed case and no collection error. The
        # program's <module> frame is its entry, below runpy's _run_code, not an import of a module.
        def frames(runpy, entry):
            return "".join(f"{runpy}:{line}: in {name}\n    ???\n" for line, name in (
                (291, "run_path"), (98, "_run_module_code"), (88, "_run_code"))) + entry
        entry = "tool.py:9: in <module>\n    main()\n"
        raised = 'tool.py:4: in main\n    raise NotImplementedError("nanolize knockout")\nE   NotImplementedError: nanolize knockout\n'
        short = "tests/test_cli.py:6: in test_cli\n    runpy.run_path('tool.py', run_name='__main__')\n"
        ran = short + frames("<frozen runpy>", entry) + raised
        older = short + frames("/usr/lib/python3.10/runpy.py", entry) + raised  # before runpy was a frozen module
        # pytest's default style: the first and the last entry in full, the ones between them short.
        auto = ("    def test_cli():\n>       runpy.run_path('tool.py', run_name='__main__')\n\ntests/test_cli.py:6: \n"
                + "_ " * 20 + "\n" + frames("<frozen runpy>", entry) + "_ " * 20 + "\n\n    def main():\n"
                ">       raise NotImplementedError('nanolize knockout')\nE       NotImplementedError: nanolize knockout\n\n"
                "tool.py:4: NotImplementedError\n")
        for text in (ran, older, auto):
            self.assertEqual(validity._module_frames(text), set())
            self.assertFalse(validity._imports_knocked(text, ["tool.py"]))
            observed = {"status": "failed", "stdout": text, "case_status": {"a::x": "failed", "a::y": "passed"}}
            self.assertEqual(validity._kill_kind(observed, self.passed, ["tool.py"]), "behavior")
        # A real import stays one: a test that imports lazily, a module the program itself imports, a
        # module frame that only follows another failure's runpy frames, and a function merely named alike.
        lazy = "tests/test_cli.py:6: in test_lazy\n    import tool\n" + entry + raised
        inner = short + frames("<frozen runpy>", "cli.py:2: in <module>\n    import tool\n") + entry + raised
        apart = (short + frames("<frozen runpy>", "") + "_ " * 20 + "\n\n>   main()\n\ntool.py:9: NotImplementedError\n"
                 + "_ " * 20 + "\n" + entry + raised)
        named = "tests/helpers.py:3: in _run_code\n    import tool\n" + entry + raised
        for text in (lazy, inner, apart, named):
            self.assertEqual(validity._module_frames(text), {"tool.py"})
            observed = {"status": "failed", "stdout": text, "case_status": {"a::x": "failed", "a::y": "passed"}}
            self.assertEqual(validity._kill_kind(observed, self.passed, ["tool.py"]), "import")

    def test_an_internal_error_of_the_runner_is_no_import_failure(self):
        # Before: any "INTERNALERROR>" line made the kill an import failure. In one run 19 cases had failed
        # by behavior when pytest itself broke while it formatted a traceback, and the leaf's tests were
        # recorded as breaking the import.
        def internal(*lines):
            return "tests/test_a.py F.F\n" + "".join("INTERNALERROR> " + line + "\n" for line in (
                "Traceback (most recent call last):", '  File "/venv/_pytest/main.py", line 333, in wrap_session',
                "    session.exitstatus = doit(config, session) or 0", *lines))
        own = internal('  File "/venv/_pytest/_code/code.py", line 800, in repr_traceback',
                       "RecursionError: AST constructor recursion depth mismatch")
        reported = {"a::x": "failed", "pytest::internal": "errors"}  # what pytest's report holds after such an end
        self.assertEqual(validity._kill_kind({"status": "failed", "stdout": own, "case_status": reported},
                                             self.passed, ["core.py"]), "behavior")
        # Nothing of the project's had failed when the runner broke: no behavior was measured, and no import either.
        for observed in ({"status": "failed", "stdout": own, "case_status": {"pytest::internal": "errors"}},
                         {"status": "failed", "stdout": own}):
            self.assertEqual(validity._kill_kind(observed, self.passed if "case_status" in observed else {},
                                                 ["core.py"]), "framework")
        # The runner broke on a knocked function it called itself (a hook of the project's conftest), or on
        # the top level of a knocked file: the session never ran its tests, as with an import that fails.
        hook = internal('  File "/x/conftest.py", line 4, in pytest_configure', "    core.run()",
                        '  File "/x/core.py", line 2, in run', "RuntimeError: nanolize knockout")
        loading = internal('  File "/x/conftest.py", line 1, in <module>', "    import core",
                           '  File "/x/core.py", line 9, in <module>', "    table = build()", "KeyError: 'x'")
        for text in (hook, loading):
            for observed in ({"status": "failed", "stdout": text, "case_status": {"pytest::internal": "errors"}},
                             {"status": "failed", "stdout": text}):
                self.assertEqual(validity._kill_kind(observed, self.passed if "case_status" in observed else {},
                                                     ["core.py"]), "import", text)
        # What pytest says of a collection that failed is still an import failure.
        collecting = "ERROR collecting tests/test_a.py\nImportError while importing test module\n"
        self.assertEqual(validity._kill_kind({"status": "failed", "stdout": collecting, "case_status": reported},
                                             self.passed, ["core.py"]), "import")

    def test_a_knockout_that_broke_the_runner_is_named_as_that(self):
        valid = {"baseline_passed": True, "stability": "stable"}
        self.assertEqual(validity.test_problems(valid, {"outcome": "killed", "kill_kind": "framework"}),
                         ["knockout_runner_error"])
        self.assertEqual(validity.test_problems(valid, {"outcome": "killed", "kill_kind": "import"}),
                         ["import_only_knockout_failure"])
        self.assertEqual(validity.test_problems(valid, {"outcome": "killed", "kill_kind": "unknown"}),
                         ["no_behavioral_knockout_failure"])
        # Neither a kill by behavior nor one of the import failures that make a leaf's knockout break importing.
        self.assertFalse(validity.discriminates({"outcome": "killed", "kill_kind": "framework"}))
        self.assertFalse(validity._import_only({"c": {"outcome": "killed", "kill_kind": "framework"}}))
        self.assertEqual(validity.knockout_evidence({"matrix": {"c": {"core": {"outcome": "killed", "kill_kind": "framework"}}}}),
                         {"c": {}})
        # A designer whose file ends so is told that its assertions are not what was wrong.
        from nanolize import leaf_test_design
        note, = leaf_test_design._knockout_notes("knockout_runner_error", {"outcome": "killed", "kill_kind": "framework"})
        self.assertIn("no weakness of the assertions", note)

    def test_failed_cases_of_a_zero_exit_are_repairable(self):
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        current = {"status": "failed", "exit_code": 0, "cases": {"failed": 1, "errors": 0}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed", "baseline": self.passed,
                              "current": current}]}
        self.assertEqual(classify_verification_failures(plan, report)["failed_checks"][0]["failure_kind"], "check_failed")

    def test_lost_cases_are_repair_targets(self):
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                              "reason": "baseline_cases_not_executed", "baseline": self.passed,
                              "current": {"status": "passed", "exit_code": 0}}]}
        decision = classify_verification_failures(plan, report)
        self.assertEqual([item["failure_kind"] for item in decision["failed_checks"]], ["baseline_cases_not_executed"])


class LeafKnockoutTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check_core.py").write_text(CASES)
        (self.root / "tests/check_extra.py").write_text(
            "import extra\nassert extra.export(2) == '4'\nextra.VALUE = 1\n")
        python = [sys.executable, "-B", "-c"]
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Validate leaf tests",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
            ],
            "checks": [
                {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                 "argv": [sys.executable, "-B", "tests/check_core.py", "{junit_path}"]},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [*python, "from core import run; print(run(3))"]},
                # extra.py is also a frozen input: knocking it out must still be assessed.
                {"name": "extra-calls", "capabilities": ["extra"], "inputs": ["tests/check_extra.py", "extra.py"],
                 "role": "contract", "argv": [*python, "import runpy; runpy.run_path('tests/check_extra.py')"]},
                {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "import extra"]},
            ],
        }
        self.commit("original")

    def commit(self, message):
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", message]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()

    def baseline(self, policy=POLICY):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        return scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy)

    def test_whether_a_knockout_is_tried_is_read_from_the_run_a_result_names_for_its_weight(self):
        # A baseline's result whose first run in its copy took longer than the light limit names the run that
        # says whether the check is light (verification.WEIGHED): the fastest of its repeats there, or one more
        # run alone. Its time on record stays the first run's. Before: the one time decided both, and a check
        # whose first run carried the start of sixteen processes at once had no knockout.
        real = legacy._run_checks_here

        def observed(weighed):
            def run(root, checks, inputs, blocked, **options):
                found = real(root, checks, inputs, blocked, **options)
                for result in found:
                    if result["name"] == "core-cases" and options.get("probe_copies"):
                        result["duration_seconds"] = 70.0  # its first run: over the limit of 60 s
                        if weighed:
                            result["weighed"] = weighed
                return found
            return patch.object(legacy, "_run_checks_here", run)

        policy = {**POLICY, "knockout_scope": "declared", "max_workers": 1}
        with observed(None):
            heavy = self.baseline(policy)
        self.assertEqual(heavy["validity"]["matrix"]["core-cases"], {"core": {"outcome": "not_assessed", "reason": "heavy_check"}})
        self.assertIs(heavy["validity"]["checks"]["core-cases"]["light"], False)
        for run in (legacy.REPEAT_IN_COPY, legacy.ALONE_IN_COPY):
            with self.subTest(run=run), observed({"seconds": 8.5, "run": run}):
                light = self.baseline(policy)
            self.assertEqual(light["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior", run)  # tried, and it kills
            self.assertIs(light["validity"]["checks"]["core-cases"]["light"], True)
            recorded = next(result for result in light["checks"] if result["name"] == "core-cases")
            self.assertEqual((recorded["duration_seconds"], recorded["weighed"]), (70.0, {"seconds": 8.5, "run": run}))
        # The run it names may say that the check is heavy: alone it took longer than the limit too.
        with observed({"seconds": 61.0, "run": legacy.ALONE_IN_COPY}):
            still = self.baseline(policy)
        self.assertEqual(still["validity"]["matrix"]["core-cases"], {"core": {"outcome": "not_assessed", "reason": "heavy_check"}})

    def test_a_file_that_a_checkout_writes_with_other_line_endings_does_not_keep_a_knockout_from_running(self):
        # A repository whose attributes have Git write a file with CRLF (`*.cmd text eol=crlf`): the commit
        # stores it with LF, the checkout that was frozen holds it with CRLF. An export wrote the commit's
        # bytes and was compared with the frozen ones, so every knockout of such a repository ended as a
        # mismatch with the frozen tree and no leaf had a valid test. The export now holds the file as a
        # checkout writes it, where that is what was frozen, and the knockouts run.
        (self.root / ".gitattributes").write_text("*.cmd text eol=crlf\n")
        (self.root / "tests/launch.cmd").write_bytes(b"echo one\r\necho two\r\n")
        commit = self.commit("a script for another system")
        stored = subprocess.check_output(["git", "cat-file", "blob", "HEAD:tests/launch.cmd"], cwd=self.root)
        self.assertEqual(stored, b"echo one\necho two\n")  # what the commit holds
        held, export = [], validity.export

        def recording(root, commit, snapshot, tree, *rest, **options):
            reason = export(root, commit, snapshot, tree, *rest, **options)
            held.append((reason, (tree / "tests/launch.cmd").read_bytes()))
            return reason
        with patch.object(validity, "export", recording):
            baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertTrue(held)
        self.assertEqual(set(held), {(None, b"echo one\r\necho two\r\n")})  # every export stands, as the checkout is
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")
        # A file that is not what a checkout of the commit holds is a mismatch as before: one that was changed
        # after the commit, with the line endings a checkout gives it or without.
        from nanolize.repository import collect_snapshot
        for changed in (b"echo three\r\n", b"echo one\necho two\n\n"):
            (self.root / "tests/launch.cmd").write_bytes(changed)
            snapshot = collect_snapshot(self.root, analyze=False)
            with tempfile.TemporaryDirectory() as scratch:
                self.assertEqual(validity.export(self.root, commit, snapshot, Path(scratch) / "tree", time.monotonic() + 60),
                                 "frozen_tree_mismatch", changed)
        # And one that a filter driver writes: the program the repository's settings name is not run.
        (self.root / "tests/launch.cmd").write_bytes(b"ECHO ONE\r\nECHO TWO\r\n")
        (self.root / ".gitattributes").write_text("*.cmd text eol=crlf filter=upper\n")
        subprocess.run(["git", "config", "filter.upper.smudge", "tr a-z A-Z"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "filter.upper.clean", "tr A-Z a-z"], cwd=self.root, check=True)
        commit = self.commit("a filter")
        snapshot = collect_snapshot(self.root, analyze=False)
        with tempfile.TemporaryDirectory() as scratch:
            self.assertEqual(validity.export(self.root, commit, snapshot, Path(scratch) / "tree", time.monotonic() + 60),
                             "frozen_tree_mismatch")

    def test_the_files_a_checkout_writes_in_another_form_are_converted_by_one_git_process_and_within_the_exports_time(self):
        # A repository that has many files written with CRLF: one Git process was started for each of them in
        # every export, and none stopped at the export's deadline (2,000 files took 159 seconds of an export
        # that had 5). One process converts them all, a path its batch cannot name gets a call of its own,
        # and no command starts after the deadline or runs past it.
        from nanolize.repository import fingerprint, write_commit_tree
        (self.root / ".gitattributes").write_text("*.cmd text eol=crlf\n")
        names = ["tests/s%02d.cmd" % number for number in range(30)] + [
            "tests/with space.cmd", "tests/empty.cmd", " blank first.cmd", "tests/two\nlines.cmd"]
        for number, name in enumerate(names):
            (self.root / name).write_bytes(b"" if "empty" in name else b"echo %d\r\nrem nanolize-end- missing\r\n" % number)
        commit = self.commit("many scripts for another system")
        snapshot = {"files": {name: {"kind": "test", "sha256": fingerprint((self.root / name).read_bytes())}
                              for name in names}}
        calls, run = [], validity.run_git

        def counting(root, *args, **options):
            calls.append(args)
            return run(root, *args, **options)
        with tempfile.TemporaryDirectory() as scratch, patch.object(validity, "run_git", counting):
            tree = Path(scratch) / "tree"
            write_commit_tree(self.root, commit, tree)
            differing = [name for name in names if (tree / name).read_bytes() != (self.root / name).read_bytes()]
            self.assertEqual(len(differing), len(names) - 1)  # all but the empty one are stored with LF
            self.assertEqual(validity._as_checked_out(self.root, commit, snapshot, tree, differing, time.monotonic() + 60), [])
            self.assertEqual([name for name in names if (tree / name).read_bytes() != (self.root / name).read_bytes()], [])
            self.assertEqual(([args[:3] for args in calls if args[0] == "cat-file" and args[1] == "--batch"],
                              sorted(args[2].partition(":")[2] for args in calls if args[:2] == ("cat-file", "--filters"))),
                             ([("cat-file", "--batch", "--filters")], [" blank first.cmd", "tests/two\nlines.cmd"]))
            # A file that was changed is still no file of the frozen tree, among many that are.
            (tree / "tests/s07.cmd").write_bytes(b"echo 7\n")
            other = {"files": {**snapshot["files"], "tests/s07.cmd": {"kind": "test", "sha256": fingerprint(b"echo seven\r\n")}}}
            self.assertEqual(validity._as_checked_out(self.root, commit, other, tree, ["tests/s07.cmd", "tests/s08.cmd"],
                                                      time.monotonic() + 60), ["tests/s07.cmd"])
            # Past the deadline nothing is started: a timeout, which says what ran out of time.
            del calls[:]
            with self.assertRaises(subprocess.TimeoutExpired) as stopped:
                validity._as_checked_out(self.root, commit, snapshot, tree, differing, time.monotonic() - 1)
            self.assertEqual(calls, [])
            self.assertIn("ran out while Git converted 33 of the original's files to the form a checkout has of them",
                          stopped.exception.said)
        # A knockout whose export ran out of time so is not assessed, and its pair says why.
        with patch.object(validity, "_as_checked_out", side_effect=validity.ConversionExhausted(33)):
            baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        pair = baseline["validity"]["matrix"]["core-cases"]["core"]
        self.assertEqual((pair["outcome"], pair["reason"]), ("not_assessed", validity.EXHAUSTED))
        self.assertIn("ran out while Git converted 33", pair["why"])

    def test_a_knocked_out_export_has_a_cache_of_its_own_and_the_control_the_originals(self):
        # Where the manifest declares a cache directory: a check that runs in an export with a leaf knocked
        # out must not find what the intact original compiled (it would pass with it, and the test would
        # count as one that does not depend on the leaf), and the checks of one export share what they compile.
        from nanolize import check_sandbox
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        kernels = Path(outside.name).resolve() / "kernels"
        kernels.mkdir()
        self.manifest["cache_directories"] = [str(kernels)]
        sides, tree_runs = [], validity._tree_runs

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            if names:
                sides.append((tree.name.split("-")[0], check_sandbox._told()["side"]))
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with patch.object(validity, "_tree_runs", recording):
            baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")
        control = [side for name, side in sides if name == "control"]
        knocked = [side for name, side in sides if name != "control"]
        self.assertEqual(set(control), {"original"})  # before: no side at all, and an empty directory for each check
        self.assertTrue(knocked and all(side.startswith("knockout-") for side in knocked), sides)
        self.assertEqual(len(set(knocked)), len(knocked))  # every export its own
        self.assertEqual(list(kernels.iterdir()), [])  # and each went with its export

    def with_a_leaf_that_is_not_python(self):
        """The fixture with a capability whose source no knockout can rewrite (Ruby: a JavaScript file's
        functions are knocked out, es_knockout) and a check of it that passes in the checkout alone:
        it needs a directory an install left there, which Git ignores and no export holds."""
        (self.root / "web").mkdir()
        (self.root / "web/app.rb").write_text("def twice(value) = value * 2\n")
        (self.root / ".gitignore").write_text("node_modules\n")
        self.manifest["capabilities"].append({"id": "web", "label": "Web", "parent": "app", "paths": ["web/app.rb"]})
        self.manifest["checks"].append({"name": "web-runs", "capabilities": ["web"], "argv": [
            sys.executable, "-B", "-c",
            "import pathlib\nassert pathlib.Path('node_modules/dep.js').is_file(), 'no install here'\n"
            "assert 'twice' in pathlib.Path('web/app.rb').read_text()\n"]})
        self.commit("a capability that is not Python")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules/dep.js").write_text("module.exports = 1;\n")

    def test_in_a_plan_with_python_source_every_leaf_is_judged_as_before(self):
        # The rule for a leaf with nothing to knock out is for a project of another language. Here the
        # production source holds Python, so a leaf of other source is the code "no knockout reaches" of
        # a Python project: its check has to reproduce in the pristine export and be light, as it had to.
        self.with_a_leaf_that_is_not_python()
        baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(baseline["validity"]["matrix"]["web-runs"],
                         {"web": {"outcome": "not_assessed", "reason": "export_control_not_passed"}})
        self.assertIn("web", baseline["leaf_coverage"]["missing"])
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")

    def test_a_shell_script_of_a_python_project_does_not_count_by_a_heavy_check_that_never_touches_it(self):
        # A capability that is a shell script, with a check that only prints: heavy, so nothing repeats it
        # or knocks anything out. It is no valid test of the script, as it never was: the leaf stays
        # without one, and the policy for code that cannot be verified keeps deciding what becomes of it.
        (self.root / "tools").mkdir()
        (self.root / "tools/release.sh").write_text("#!/bin/sh\necho released\n")
        self.manifest["capabilities"].append({"id": "release", "label": "Release", "parent": "app", "paths": ["tools/release.sh"]})
        self.manifest["checks"].append({"name": "suite", "capabilities": ["release"],
                                        "argv": [sys.executable, "-B", "-c", "print('ok')"]})
        self.commit("a release script")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared", "light_seconds": 0})
        self.assertEqual(baseline["validity"]["matrix"]["suite"], {"release": {"outcome": "not_assessed", "reason": "heavy_check"}})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"].get("release") or [], [])
        self.assertIn("release", baseline["leaf_coverage"]["missing"])

    def test_what_an_install_left_outside_the_tree_is_lent_to_every_export(self):
        # A check of a Python leaf that also needs a directory an install left (the manifest's
        # dependency_directories): it finds the directory in the pristine export and in the export with
        # its leaf knocked out, so it reproduces and its knockout is a kill by behavior. Before, no
        # export held such a directory and the check was "not reproduced" there.
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        install = Path(outside.name).resolve() / "environment/project/node_modules"
        (install / "dep").mkdir(parents=True)
        (install / "dep/index.js").write_text("module.exports = 1;\n")
        (install.parent.parent / "nanolize-environment.json").write_text(json.dumps({  # the environment's receipt
            "operation": "test_environment", "status": "ready", "project_dir": str(install.parent),
            "dependencies": [{"path": "node_modules", "directory": str(install)}]}))
        (self.root / ".gitignore").write_text("node_modules\n")
        self.commit("ignore what an install leaves")
        self.manifest["dependency_directories"] = [{"path": "node_modules", "directory": str(install)}]
        self.manifest["checks"].append({"name": "core-with-install", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                                        "argv": [sys.executable, "-B", "-c",
                                                 "import pathlib, core\n"
                                                 "assert pathlib.Path('node_modules/dep/index.js').is_file(), 'no install'\n"
                                                 "assert core.run(2) == 4\n"]})
        baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(baseline["validity"]["matrix"]["core-with-install"]["core"]["kill_kind"], "behavior")
        self.assertIn("core-with-install", baseline["leaf_coverage"]["valid_tests"]["core"])
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in baseline["validity"]["issues"]})
        self.assertEqual(sorted(item.name for item in install.iterdir()), ["dep"])  # and nothing was written there

    def test_which_leaves_have_nothing_to_knock_out(self):
        plan = {"selection": {"kept": ["app", "node", "ruby", "go", "mixed", "data", "types", "python", "built"]},
                "capabilities": [
                    {"id": "app", "parent": None, "files": []},
                    {"id": "node", "parent": "app", "files": ["web/a.ts", "web/b.mjs"]},  # its functions are knocked out
                    {"id": "ruby", "parent": "app", "files": ["tool/run.rb"]},
                    {"id": "go", "parent": "app", "files": ["tool/main.go"]},
                    {"id": "mixed", "parent": "app", "files": ["web/c.ts", "scripts/gen.py"]},  # a Python file: as it was
                    {"id": "data", "parent": "app", "files": ["conf/table.yaml"]},               # no source at all
                    {"id": "types", "parent": "app", "files": ["web/types.d.ts"]},               # declarations alone
                    {"id": "python", "parent": "app", "files": ["pkg/shared.py"]},
                    {"id": "built", "parent": "app", "files": ["ext/kernel.c"]}]}
        sources = {leaf: [] for leaf in ("node", "ruby", "go", "mixed", "data", "types", "python", "built")}
        # In a plan that holds Python source the line is drawn leaf by leaf: the leaves that are a compiled
        # language's by their own source (Go, C) are the leaves they are in a plan without Python. A Python leaf, a
        # leaf with a script for half of its files, and a leaf of a language no table has (Ruby) are judged there
        # as they always were; a leaf of ES modules is judged by knockouts, and one of declarations holds no source.
        self.assertEqual(validity.nothing_to_knock_out(plan, sources, {"built": ["ext/kernel.so"]}), {"go"})
        self.assertEqual(validity.nothing_to_knock_out(plan, sources), {"go", "built"})
        # In a plan without Python source: the leaves that hold source, none a knockout can rewrite, and
        # nothing built from it. Not one of data alone, nor one of declarations alone, nor one of
        # JavaScript or TypeScript, whose functions a knockout rewrites.
        other = {"selection": {"kept": ["app", "node", "ruby", "go", "data", "types", "built"]},
                 "capabilities": [node for node in plan["capabilities"] if node["id"] not in ("mixed", "python")]}
        self.assertEqual(validity.nothing_to_knock_out(other, sources, {"built": ["ext/kernel.so"]}), {"ruby", "go"})
        self.assertEqual(validity.nothing_to_knock_out(other, sources), {"ruby", "go", "built"})
        # The selection decides it, not the plan's inventory: a Python file that no selected capability owns (a
        # helper script of a project of another language) leaves the selection one without Python source, and
        # the same plan with the capability that owns a Python file deselected is one too.
        self.assertEqual(validity.nothing_to_knock_out({**other, "inventory": {"tool/main.go": {}, "setup.py": {}}}, sources),
                         {"ruby", "go", "built"})
        self.assertEqual(validity.nothing_to_knock_out({**other, "inventory": {"tool/main.go": {}, "web/a.ts": {}}}, sources),
                         {"ruby", "go", "built"})
        deselected = {**plan, "selection": {"kept": ["app", "node", "ruby", "go", "data", "types", "built"]}}
        self.assertEqual(validity.nothing_to_knock_out(deselected, sources), {"ruby", "go", "built"})
        # The rule asks the table which source a knockout can rewrite: where it can rewrite a leaf's (a
        # JavaScript or TypeScript file's), the leaf is judged by knockouts, also where it owns no file
        # alone; under a table that does not say so of them, it has nothing to knock out.
        from nanolize import ecosystems
        with patch.object(ecosystems, "knockable", lambda files: any(name.endswith(".py") for name in files)):
            self.assertEqual(validity.nothing_to_knock_out(other, sources), {"node", "ruby", "go", "built"})

    def test_compiled_code_alone_in_a_python_project_is_judged_as_a_leaf_of_its_own_language(self):
        # A capability that is a C kernel and nothing else is C's by its own source, also in a selection with
        # Python: no knockout can rewrite it, so its check counts as it passed on the original, as in a project
        # without Python. (Before, the selection decided: the check had to reproduce in a pristine export, which a
        # check that needs the built tree never does, and the leaf had no valid test.)
        (self.root / "native").mkdir()
        (self.root / "native/kernel.c").write_text("int twice(int value) { return value * 2; }\n")
        (self.root / ".gitignore").write_text("build\n")
        self.manifest["capabilities"].append({"id": "kernel", "label": "Kernel", "parent": "app", "paths": ["native/kernel.c"]})
        self.manifest["checks"].append({"name": "kernel-built", "capabilities": ["kernel"], "argv": [
            sys.executable, "-B", "-c", "import pathlib\nassert pathlib.Path('build/kernel.o').is_file(), 'not built'\n"]})
        self.commit("a kernel in C")
        (self.root / "build").mkdir()
        (self.root / "build/kernel.o").write_text("built here, in no commit\n")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(baseline["validity"]["matrix"]["kernel-built"], {"kernel": {
            "outcome": "not_assessable", "reason": "no_exclusive_python_source", "nothing_to_knock_out": True}})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["kernel"], ["kernel-built"])
        self.assertNotIn("kernel", baseline["leaf_coverage"]["missing"])
        # The Python leaves beside it are knocked out as they always were.
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")

    def test_a_runner_that_breaks_under_a_knockout_is_neither_an_import_failure_nor_a_weak_test(self):
        # A stand-in for pytest that ends as pytest does when something of its own breaks: its
        # INTERNALERROR lines, exit status 3 and a report with what it had and one case of its own.
        # "late": a case of the check had failed by then; "early": none had.
        (self.root / "tests/check_runner.py").write_text("""import sys
from core import run
report, early = sys.argv[1], sys.argv[2] == "early"
try:
    ok = run(3) == 6
except Exception:
    ok = False
body = '<testcase classname="core" name="doubles">%s</testcase>' % ("" if ok else "<failure/>")
if not ok:
    body = ("" if early else body) + '<testcase classname="pytest" name="internal"><error message="internal error"/></testcase>'
    for line in ("Traceback (most recent call last):", '  File "/venv/_pytest/main.py", line 333, in wrap_session',
                 "RecursionError: AST constructor recursion depth mismatch"):
        print("INTERNALERROR> " + line)
with open(report, "w") as stream:
    stream.write("<testsuite>" + body + "</testsuite>")
sys.exit(0 if ok else 3)
""")
        kept = self.manifest["checks"]
        self.manifest["checks"] = kept + [
            {"name": "runner-" + when, "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "tests/check_runner.py", "{junit_path}", when]} for when in ("early", "late")]
        self.commit("a runner that breaks")
        validity = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(validity["matrix"]["runner-late"], {"core": {
            "outcome": "killed", "kill_kind": "behavior", "failed_cases": ["core::doubles"]}})
        self.assertEqual(validity["matrix"]["runner-early"]["core"]["kill_kind"], "framework")
        self.assertNotIn("detail", validity["matrix"]["runner-early"]["core"])
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        problems = validity_tests(plan, validity)["core"]
        self.assertEqual((problems["runner-early"], problems["runner-late"]), (["knockout_runner_error"], []))
        found = [issue for issue in validity["issues"] if issue["code"] == "knockout_runner_error"]
        self.assertEqual([(issue["check"], issue["capabilities"], issue["evidence"]) for issue in found],
                         [("runner-early", ["core"], "RecursionError: AST constructor recursion depth mismatch")])
        # Alone, the check does not make its leaf one whose knockout breaks importing.
        self.manifest["checks"] = [self.manifest["checks"][len(kept)]]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        validity = scoped.capture_capability_baseline(
            self.root, plan, allow_execution=True, check_validation={**POLICY, "knockout_scope": "declared"},
            _require_readiness=False)["validity"]
        self.assertEqual(validity["matrix"]["runner-early"]["core"], {
            "outcome": "killed", "kill_kind": "framework", "failed_cases": ["core::doubles"]})

    def test_repeated_runs_case_reports_and_leaf_knockouts(self):
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        validity = baseline["validity"]
        self.assertEqual(baseline["verification_status"], "ready")
        self.assertEqual(validity["checks"]["core-cases"], {
            "static_capabilities": ["core"], "provenance": "unknown", "mapping_warnings": [],
            "baseline_passed": True, "light": True, "stability": "stable", "case_evidence": "available",
            "cases": {"passed": 2, "failed": 0, "errors": 0, "skipped": 0, "executed": 2}})
        self.assertEqual(validity["checks"]["core-output"]["stability"], "stable")
        self.assertEqual(validity["matrix"]["core-cases"], {"core": {
            "outcome": "killed", "kill_kind": "behavior", "failed_cases": ["core::doubles", "core::zero"]}})
        self.assertEqual(validity["matrix"]["core-output"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertEqual(validity["matrix"]["extra-calls"], {"extra": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertEqual(validity["matrix"]["extra-weak"], {"extra": {"outcome": "survived"}})
        self.assertEqual(sorted((i["code"], i["check"]) for i in validity["issues"]), [
            ("check_not_discriminative", "extra-weak"), ("mapping_without_static_evidence", "core-output"),
            ("mapping_without_static_evidence", "extra-weak"), ("structure_coupled_test", "extra-calls")])
        self.assertEqual(validity["checks"]["extra-calls"]["structure_symbols"], ["extra.VALUE"])
        # The sealed original baseline keeps the same evidence for later verification.
        wrapper = json.loads(Path(baseline["baseline_path"]).read_text())
        original = json.loads(Path(wrapper["original_baseline"]["path"]).read_text())
        self.assertEqual(original["validity"], validity)
        self.assertEqual(original["results"][0]["stability"]["runs"], 2)

    def test_a_scope_names_the_pairs_a_capture_knocks_out(self):
        plan = {"selection": {"kept": ["app", "core", "extra"]},
                "capabilities": [{"id": "app", "parent": None, "files": []},
                                 {"id": "core", "parent": "app", "files": ["core.py"]},
                                 {"id": "extra", "parent": "app", "files": ["extra.py"]},
                                 {"id": "gone", "parent": "app", "files": ["gone.py"]}],
                "checks": {"retained": [{"name": "one", "capabilities": ["core"]},
                                        {"name": "both", "capabilities": ["extra", "core"]},
                                        {"name": "whole", "capabilities": []}]}}
        self.assertEqual(validity.knockout_pairs(plan, "declared"), {"one": ["core"], "both": ["core", "extra"], "whole": []})
        self.assertEqual(validity.knockout_pairs(plan, "all"),
                         dict.fromkeys(("one", "both", "whole"), ["core", "extra"]))

    def test_every_declared_pair_runs_before_any_undeclared_one(self):
        # With a short budget, a late leaf's declared checks must not wait behind earlier leaves' undeclared ones.
        self.assertEqual(validate_policy({})["knockout_scope"], "all")
        order, run = [], legacy._run_check
        def recording(root, check):
            index = re.search(r"\d+", Path(root).name)  # the knocked-out leaf's index; the control has none
            if index and "nanolize-knockout-" in str(root):
                order.append((["core", "extra"][int(index.group())], check["name"]))
            return run(root, check)
        with patch.object(validity.core, "_run_check", recording):
            matrix = self.baseline({**POLICY, "max_workers": 1})["validity"]["matrix"]
        declared = [leaf in {"core-cases": "core", "core-output": "core"}.get(name, "extra")
                    for leaf, name in dict.fromkeys(order)]  # case reports recurse once; kills run twice
        self.assertEqual((declared, len(declared)), (sorted(declared, reverse=True), 8))
        self.assertEqual(matrix["extra-calls"]["core"]["kill_kind"], "behavior")  # undeclared pairs still ran

    def test_a_check_that_asks_git_for_its_files_is_knocked_out_like_any_other(self):
        # A harness that lists the tracked files and reads the head before it runs anything: an export is
        # a repository of its own, clean in the control and in the knocked exports alike.
        self.manifest["checks"].append({"name": "core-tracked", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import subprocess\n"
            "git = lambda *argv: subprocess.check_output(['git', *argv], text=True).strip()\n"
            "assert 'core.py' in git('ls-files').split() and len(git('rev-parse', 'HEAD')) >= 40\n"
            "assert git('status', '--porcelain', '--untracked-files=no') == '', 'the tree differs from its head'\n"
            "from core import run\nassert run(3) == 6\n"]})
        # One that only asks whether the tree is clean: the knocked code is committed too, so it is no test of core.
        self.manifest["checks"].append({"name": "core-clean", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import subprocess, core\n"
            "assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'])\n"]})
        validity = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(validity["matrix"]["core-tracked"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertEqual(validity["matrix"]["core-clean"], {"core": {"outcome": "survived"}})
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in validity["issues"]})

    def test_what_a_check_builds_in_an_export_is_no_changed_input_and_what_it_rewrites_is(self):
        # more-itertools: a documentation build writes scripts and style sheets into docs/_build, which the
        # project ignores. In an export no ignore rule is read, so they were taken for changed inputs and every
        # pair of the batch ended as an error.
        (self.root / ".gitignore").write_text("docs/_build/\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        self.commit("ignore the documentation build")
        self.manifest["checks"].append({"name": "docs", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "from pathlib import Path\nfrom core import run\nassert run(3) == 6\n"
            "out = Path('docs/_build/_static')\nout.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'searchtools.js').write_text('var built = true;\\n')\n(out / 'basic.css').write_text('body {}\\n')\n"]})
        found = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(found["matrix"]["docs"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertNotIn("error", {pair["outcome"] for row in found["matrix"].values() for pair in row.values()})
        # What still counts as a changed input: a file the export held that is rewritten or gone, a new file in
        # a directory the export already had (a later check would find it there), a directory made a link.
        export = self.root.parent / (self.root.name + "-altered")
        self.addCleanup(shutil.rmtree, export, True)

        def altered(change):
            shutil.rmtree(export, True)
            (export / "docs").mkdir(parents=True)
            (export / "tests").mkdir()
            (export / "core.py").write_text("def run(value):\n    return value * 2\n")
            (export / "tests" / "test_core.py").write_text("def test_it():\n    pass\n")
            (export / "docs" / "index.rst").write_text("Title\n")
            before, held = validity._signature(export), validity._directories(export)
            self.assertEqual(held, {"", "docs", "tests"})
            change()
            return validity._altered(export, before, held)

        def linked():
            (export / "tests").rename(export / "moved")
            (export / "tests").symlink_to("moved")

        built = export / "docs" / "_build" / "_static"
        self.assertFalse(altered(lambda: (built.mkdir(parents=True), (built / "searchtools.js").write_text("var b;\n"))))
        self.assertFalse(altered(lambda: (export / "docs" / "notes.txt").write_text("no monitored kind\n")))
        self.assertTrue(altered(lambda: (export / "core.py").write_text("def run(value):\n    return value\n")))
        self.assertTrue(altered(lambda: (export / "core.py").unlink()))
        self.assertTrue(altered(lambda: (export / "tests" / "conftest.py").write_text("collect_ignore = ['test_core.py']\n")))
        self.assertTrue(altered(lambda: (export / "_generated.py").write_text("VALUE = 1\n")))
        self.assertTrue(altered(linked))

    def test_a_check_that_needs_a_file_another_check_made_is_not_taken_for_a_test_of_a_leaf(self):
        # "uses" passes only where "makes" ran before it in the same tree. In the export that knocks out extra,
        # only the checks of extra run, so "uses" would fail for want of the file and read as a kill of a leaf
        # it never calls. The new module stands in a directory the export had: the batch is not assessed.
        python = [sys.executable, "-B", "-c"]
        self.manifest["checks"] += [
            {"name": "makes", "capabilities": ["core"], "argv": [
                *python, "from pathlib import Path\nfrom core import run\nassert run(1) == 2\n"
                         "Path('_generated.py').write_text('VALUE = 1\\n')\n"]},
            {"name": "uses", "capabilities": ["extra"], "argv": [*python, "import _generated\nassert _generated.VALUE == 1\n"]},
        ]
        (self.root / ".gitignore").write_text("_generated.py\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        self.commit("ignore the generated module")
        found = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertNotEqual(found["matrix"].get("uses", {}).get("extra", {}).get("outcome"), "killed", found["matrix"].get("uses"))

    def test_an_export_is_a_repository_of_its_own_holding_every_committed_byte(self):
        (self.root / ".gitignore").write_text("*.dat\n")
        (self.root / "notes.txt").write_bytes(b"one\r\ntwo\r\n")  # committed as it is: no attribute applies yet
        (self.root / "ignored.dat").write_bytes(b"\x00kept\n")
        subprocess.run(["git", "add", "--force", "."], cwd=self.root, check=True, capture_output=True)
        self.commit("bytes")
        # Attributes under which adding the same file again stores other bytes (its line ends converted).
        (self.root / ".gitattributes").write_text("*.txt text\n*.dat filter=absent -text\n")
        head, export = self.commit("attributes"), self.root.parent / (self.root.name + "-export")
        export.mkdir()
        self.addCleanup(shutil.rmtree, export, True)
        git = lambda root, *argv: subprocess.check_output(["git", *argv], cwd=root, text=True).strip()
        validity.write_commit_tree(self.root, head, export)
        validity.commit_plain_tree(export)
        self.assertEqual(git(export, "ls-files"), git(self.root, "ls-files"))  # the ignored file is tracked too
        self.assertEqual(git(export, "rev-parse", "HEAD^{tree}"), git(self.root, "rev-parse", "HEAD^{tree}"))
        self.assertEqual((git(export, "status", "--porcelain"), git(export, "rev-list", "--count", "HEAD"),
                          git(export, "remote")), ("", "1", ""))  # clean, no history, nothing to fetch from

    def test_an_export_is_lent_the_native_binaries_a_build_left_in_the_checkout(self):
        # What a build leaves beside the source, ignored by Git: the original's checks ran with it.
        (self.root / ".gitignore").write_text("*.so\n")
        self.commit("ignore what a build leaves")
        (self.root / "built").mkdir()
        (self.root / "built/fast.so").write_bytes(b"\x7fELF built")
        self.manifest["checks"].append({"name": "core-built", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import subprocess\n"
            "git = lambda *argv: subprocess.check_output(['git', *argv], text=True)\n"
            "assert open('built/fast.so', 'rb').read() == b'\\x7fELF built'\n"
            "assert 'built/fast.so' not in git('ls-files'), 'the built library is tracked'\n"
            "assert git('status', '--porcelain', '--untracked-files=no') == '', 'the tree differs from its head'\n"
            "from core import run\nassert run(3) == 6\n"]})
        validity = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(validity["matrix"]["core-built"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in validity["issues"]})

    def test_only_binaries_the_commit_lacks_and_python_imports_for_no_source_are_lent(self):
        (self.root / ".gitignore").write_text("*.so*\n*.pyd\n*.dll\nenv/\n")
        (self.root / "tracked.so").write_bytes(b"committed")
        (self.root / "pkg").mkdir()
        (self.root / "pkg/__init__.py").write_text("")
        (self.root / "data").mkdir()
        (self.root / "data/keep.txt").write_text("kept\n")
        (self.root / "linked").symlink_to("data")
        subprocess.run(["git", "add", "--force", "tracked.so"], cwd=self.root, check=True, capture_output=True)
        head = self.commit("a library of the commit")
        built = {"tracked.so": b"rebuilt",  # the commit's own stays
                 "lib/deep/libfast.so.1": b"library", "core.dll": b"loaded by core.py, never imported for it",
                 "core.cpython-39-none.so": b"core.py compiled", "pkg.cpython-39-none.so": b"the package compiled",
                 "tests.pyd": b"no package: tests has no __init__",
                 "env/pyvenv.cfg": b"", "env/lib/site.so": b"an environment's"}
        for name, data in built.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(data)
        (self.root / "link.so").symlink_to("lib/deep/libfast.so.1")
        (self.root / "linked").unlink()  # a directory now, where the commit (and so the export) has a link
        (self.root / "linked").mkdir()
        (self.root / "linked/behind.so").write_bytes(b"would be written through the export's link")

        def export(name):
            tree = self.root.parent / (self.root.name + name)
            tree.mkdir()
            self.addCleanup(shutil.rmtree, tree, True)
            validity.write_commit_tree(self.root, head, tree)
            validity.commit_plain_tree(tree)
            validity._lend_built(self.root, tree)
            found = {}
            for directory, dirs, names in os.walk(tree):
                dirs[:] = [part for part in dirs if part != ".git"]
                found.update({path.relative_to(tree).as_posix(): path.read_bytes()
                              for path in (Path(directory, item) for item in names)
                              if path.suffix != ".py" and not path.is_symlink()})
            return found

        committed = {".gitignore": b"*.so*\n*.pyd\n*.dll\nenv/\n", "tracked.so": b"committed",
                     "data/keep.txt": b"kept\n"}
        lent = {"lib/deep/libfast.so.1": b"library", "core.dll": built["core.dll"], "tests.pyd": built["tests.pyd"]}
        self.assertEqual(export("-export"), {**committed, **lent})
        with patch.object(validity, "MAX_BUILT_BYTES", len(b"library")):  # too much to copy into every export
            self.assertEqual(export("-small"), committed)
        # What cannot be read or written is left out, the rest is lent, and the export is still made.
        copy = shutil.copy2
        def failing(source, target):
            if Path(target).name == "core.dll":
                Path(target).write_bytes(b"half")
                raise OSError(5, "Input/output error")
            return copy(source, target)
        with patch.object(validity.shutil, "copy2", failing):
            self.assertEqual(export("-unread"), {**committed, **{name: data for name, data in lent.items()
                                                                  if name != "core.dll"}})
        with patch("nanolize.baseline_guard._native", side_effect=PermissionError(13, "Permission denied")):
            self.assertEqual(export("-unwalked"), committed)

    def test_an_export_is_lent_the_link_a_build_made_to_a_directory_of_the_tree(self):
        # A build links a package's data directory to the directory of the checkout that holds the data, by
        # an absolute path. The original's check reads through the link; before, no export had it, the check
        # failed its control there and was a valid test of no leaf.
        (self.root / ".gitignore").write_text("linked_data\n")
        (self.root / "data").mkdir()
        (self.root / "data/values.txt").write_text("6\n")
        self.commit("data, and the name a build links it under")
        (self.root / "linked_data").symlink_to(Path(os.path.realpath(self.root), "data"))
        self.manifest["checks"].append({"name": "core-linked", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "from core import run\nassert str(run(3)) == open('linked_data/values.txt').read().strip()\n"]})
        validity = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(validity["matrix"]["core-linked"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in validity["issues"]})

    def test_only_links_to_directories_the_export_holds_itself_are_lent_and_each_leads_into_the_export(self):
        (self.root / ".gitignore").write_text("*.so\nbuilt/\n")
        for name in ("configs/base.txt", "pkg/__init__.py", "pkg/held/keep.txt"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("original\n")
        (self.root / "alias").symlink_to("pkg")
        head = self.commit("a package, its data and a link of the commit")
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(shutil.rmtree, outside, True)
        (self.root / "built/lib").mkdir(parents=True)
        (self.root / "built/lib/fast.so").write_bytes(b"library")
        (self.root / "built/empty").mkdir()
        shutil.rmtree(self.root / "pkg/held")  # a link now, where the commit (and so the export) has a directory
        (self.root / "alias").unlink()  # a directory now, where the commit (and so the export) has a link
        (self.root / "alias").mkdir()
        links = {"pkg/configs": Path(os.path.realpath(self.root), "configs"),  # as a build writes it: absolute
                 "pkg/zoo": "../configs", "pkg/whole": "..", "pkg/libraries": "../built/lib",
                 # Not lent: out of the tree, through another link, into Git's own store, to a directory the
                 # export does not hold, where the export holds something, and behind a link of the export.
                 "pkg/out": outside, "pkg/chain": "zoo", "pkg/store": "../.git", "pkg/nothing": "../built/empty",
                 "pkg/held": "../configs", "alias/data": "../configs"}
        for name, target in links.items():
            (self.root / name).symlink_to(target)

        def export(name):
            tree = self.root.parent / (self.root.name + name)
            tree.mkdir()
            self.addCleanup(shutil.rmtree, tree, True)
            validity.write_commit_tree(self.root, head, tree)
            validity.commit_plain_tree(tree)
            validity._lend_built(self.root, tree)
            found = {}
            for directory, dirs, names in os.walk(tree):  # no link is followed
                found.update({path.relative_to(tree).as_posix(): os.readlink(path)
                              for path in (Path(directory, item) for item in dirs + names) if path.is_symlink()})
                dirs[:] = [part for part in dirs if part != ".git"]
            return tree, found

        tree, found = export("-export")
        lent = {"pkg/configs": "../configs", "pkg/zoo": "../configs", "pkg/whole": "..", "pkg/libraries": "../built/lib"}
        self.assertEqual(found, {"alias": "pkg", **lent})
        self.assertTrue((tree / "pkg/held/keep.txt").is_file())
        self.assertFalse(os.path.lexists(tree / "pkg/data"))  # nothing was written through the export's own link
        self.assertFalse(validity._escapes(tree))
        self.assertEqual((tree / "pkg/libraries/fast.so").read_bytes(), b"library")
        # What a knockout writes into the export is what a check reads through the link: never the checkout's file.
        (tree / "configs/base.txt").write_text("knocked\n")
        self.assertEqual((tree / "pkg/configs/base.txt").read_text(), "knocked\n")
        self.assertEqual((self.root / "configs/base.txt").read_text(), "original\n")
        # Binaries that are too much to copy are not lent, and neither is the link to the directory only they made.
        with patch.object(validity, "MAX_BUILT_BYTES", 1):
            self.assertEqual(export("-small")[1], {"alias": "pkg", **{name: text for name, text in lent.items()
                                                                       if name != "pkg/libraries"}})

    def test_an_export_is_lent_the_module_a_preparation_generated_when_the_baseline_recorded_it(self):
        # A build writes a module beside the source that Git ignores (a version file), and the package imports
        # it. No export of the commit holds it, so every check failed its control there and was a valid test
        # of no leaf. A baseline that recorded the file lends it; one without the record lends what it did.
        from nanolize import baseline_guard
        (self.root / ".gitignore").write_text("_generated.py\n")
        (self.root / "core.py").write_text("from _generated import FACTOR\n\ndef run(value):\n    return value * FACTOR\n")
        self.commit("the source imports what a build generates")
        (self.root / "_generated.py").write_text("FACTOR = 2\n")
        self.manifest["checks"].append({"name": "core-generated", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c", "from core import run\nassert run(3) == 6\n"]})
        policy, plan = {**POLICY, "knockout_scope": "declared"}, plan_capabilities(self.root, self.manifest, excluded=[])
        capture = lambda **more: scoped.capture_capability_baseline(
            self.root, plan, allow_execution=True, check_validation=policy, **more)["validity"]
        without = capture()
        self.assertEqual(without["matrix"]["core-generated"],
                         {"core": {"outcome": "not_assessed", "reason": "export_control_not_passed"}})
        recorded, omitted = baseline_guard._prepared(self.root, ["_generated.py"])
        self.assertEqual((recorded, omitted), ([{"path": "_generated.py", "kind": "file", "bytes": 11,
                                                 "sha256": hashlib.sha256(b"FACTOR = 2\n").hexdigest()}], 0))
        lent = capture(_prepared=recorded)
        self.assertEqual(lent["matrix"]["core-generated"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in lent["issues"]})

    def compiled(self, paths):
        """A capability ``kernel`` whose code is built: its own files are ``paths`` (of kernel/values.c, the
        build script kernel/build.py and the wrapper wrap.py; the others are a capability ``glue`` with a
        check that only imports), a recipe builds the module _kernel.py from the directory kernel (Git ignores the product),
        and three checks are declared for it. Returns the record a baseline keeps of what the preparation
        left, with what it was built from."""
        from nanolize import baseline_guard
        (self.root / ".gitignore").write_text("_kernel.py\n*.so\n")
        (self.root / "kernel").mkdir()
        (self.root / "kernel/values.c").write_text("3\n")
        (self.root / "kernel/build.py").write_text(
            "def build():\n    factor = open('kernel/values.c').read().strip()\n"
            "    open('_kernel.py', 'w').write('def triple(value):\\n    return value * ' + factor + '\\n')\n")
        (self.root / "wrap.py").write_text("def triple(value):\n    import _kernel\n    return _kernel.triple(value)\n")
        self.manifest["capabilities"].append({"id": "kernel", "label": "Kernel", "parent": "app", "paths": paths})
        others = [name for name in ("kernel/values.c", "kernel/build.py", "wrap.py") if name not in paths]
        python = [sys.executable, "-B", "-c"]
        if others:
            self.manifest["capabilities"].append({"id": "glue", "label": "Glue", "parent": "app", "paths": others})
            self.manifest["checks"].append({"name": "glue-imports", "capabilities": ["glue"], "argv": [*python, "import wrap\n"]})
        self.manifest["checks"] += [
            {"name": "kernel-computes", "capabilities": ["kernel"], "argv": [*python, "import wrap\nassert wrap.triple(2) == 6\n"]},
            {"name": "kernel-imports", "capabilities": ["kernel"], "argv": [*python, "import _kernel\n"]},
            {"name": "kernel-weak", "capabilities": ["kernel"], "argv": [*python, "import wrap\n"]}]
        self.commit("a capability whose code a preparation builds")
        (self.root / "_kernel.py").write_text("def triple(value):\n    return value * 3\n")  # as the recipe leaves it
        (self.root / "fast.so").write_bytes(b"\x7fELF")
        return baseline_guard._prepared(self.root, ["_kernel.py", "fast.so"], ["kernel"])[0]

    def captured(self, record, policy=None):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        return plan, scoped.capture_capability_baseline(
            self.root, plan, allow_execution=True, check_validation=policy or {**POLICY, "knockout_scope": "declared"},
            _prepared=record)

    def test_a_check_of_compiled_code_is_knocked_out_by_withholding_what_the_preparation_built(self):
        # A knockout replaces Python functions. The code of this capability is built by a recipe and it owns no
        # Python file, so nothing of it could be knocked out: every check of it counted without any evidence,
        # the one that only imports the wrapper like the one that computes with the built code (and for a
        # capability with a function no check calls, every designed file survived: in one run all ten files
        # designed for a CUDA capability were refused so). Where the recipes say what they build from, the
        # checks of such a leaf run once more without what was built from its own files: one that fails there
        # needs the product, and the pair says that this is how it was killed.
        record = self.compiled(["kernel/values.c"])  # the build script and the wrapper are another capability's
        self.assertEqual(record, [{"path": "_kernel.py", "kind": "file", "bytes": 40, "from": ["kernel"],
                                   "sha256": hashlib.sha256(b"def triple(value):\n    return value * 3\n").hexdigest()},
                                  {"path": "fast.so", "kind": "binary", "from": ["kernel"]}])
        plan, baseline = self.captured(record)
        self.assertEqual(validity.withheld(plan, record), {"kernel": ["_kernel.py", "fast.so"]})
        said = {"withheld": ["_kernel.py", "fast.so"]}
        matrix = baseline["validity"]["matrix"]
        self.assertEqual({name: matrix[name]["kernel"] for name in ("kernel-computes", "kernel-imports", "kernel-weak")}, {
            "kernel-computes": {"outcome": "killed", "kill_kind": "built_product_withheld", **said},
            "kernel-imports": {"outcome": "killed", "kill_kind": "built_product_withheld", **said},
            # It passes without the product too, where the others fail: no test of what was built.
            "kernel-weak": {"outcome": "survived", **said}})
        # Nothing was withheld from a check of another leaf, or from the control.
        self.assertEqual((matrix["core-cases"]["core"]["kill_kind"], matrix["extra-calls"]["extra"]["kill_kind"]),
                         ("behavior", "behavior"))
        # The result says which kind of knockout validated the tests: in the issues of the validity, in the
        # leaf's coverage (a warning, and the list a job's seal and delivery read), and among the limitations.
        # No function was shown to be watched, so the pairs are none of the evidence a report attributes a check by.
        issues = {(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"] if "check" in issue}
        self.assertLessEqual({("check_validated_by_withheld_product", "kernel-computes"),
                              ("check_validated_by_withheld_product", "kernel-imports"),
                              ("check_not_discriminative", "kernel-weak")}, issues)
        weak = next(issue for issue in baseline["validity"]["issues"]
                    if issue.get("check") == "kernel-weak" and issue["code"] == "check_not_discriminative")
        self.assertIn("where another check of the leaf failed: it does not need the built code", weak["detail"])
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["valid_tests"]["kernel"], coverage["missing"]), (["kernel-computes", "kernel-imports"], ["extra", "glue"]))  # extra: the fixture's own
        self.assertIn({"code": "selected_leaf_validated_by_withheld_product", "capabilities": ["kernel"]},
                      [{key: item[key] for key in ("code", "capabilities")} for item in coverage["warnings"]])
        self.assertEqual(coverage["validated_by_withheld_product"], ["kernel"])
        self.assertEqual(len(baseline["validity"]["limitations"]), 3)
        self.assertIn("built_product_withheld", baseline["validity"]["limitations"][2])
        self.assertNotIn("kernel", validity.knockout_evidence(baseline["validity"])["kernel-computes"])
        # A record that does not say what the entries were built from (no recipe declares it, an older
        # baseline) withholds nothing: nothing of the capability can be knocked out, as before.
        from nanolize import baseline_guard
        plain = baseline_guard._prepared(self.root, ["_kernel.py", "fast.so"])[0]
        self.assertEqual(([entry["path"] for entry in plain], validity.withheld(plan, plain)), (["_kernel.py"], {}))
        _, before = self.captured(plain)
        self.assertEqual({before["validity"]["matrix"][name]["kernel"]["outcome"]
                          for name in ("kernel-computes", "kernel-imports", "kernel-weak")}, {"not_assessable"})
        self.assertEqual((before["leaf_coverage"]["missing"], len(before["validity"]["limitations"]),
                          "validated_by_withheld_product" in before["leaf_coverage"]), (["extra", "glue"], 2, False))
        # Where no check of the capability fails without what was built, nothing ties it to the product (its
        # file may lie below a path a recipe names for another reason): its checks count as they did, and
        # the pair says what was asked.
        self.manifest["checks"] = [check for check in self.manifest["checks"]
                                   if check["name"] not in ("kernel-computes", "kernel-imports")]
        _, alone = self.captured(record)
        self.assertEqual(alone["validity"]["matrix"]["kernel-weak"]["kernel"],
                         {"outcome": "not_assessable", "reason": "no_exclusive_python_source", **said})
        self.assertEqual((alone["leaf_coverage"]["valid_tests"]["kernel"], "validated_by_withheld_product" in alone["leaf_coverage"]),
                         (["kernel-weak"], False))

    def test_a_leaf_with_python_functions_is_judged_by_their_knockout_alone(self):
        # Review H-1. A leaf that owns Python functions and, beside them, a file a recipe builds from (its own
        # build script here; a stray header in a plain-Python leaf in the finding) was run without the built
        # product too. A check that had passed with every function of the leaf replaced, or had only broken
        # importing, then failed for want of any product and became a valid test of a leaf whose functions it
        # was shown not to watch. The second knockout is for a leaf with nothing to replace, and for no other.
        record = self.compiled(["kernel/values.c", "kernel/build.py", "wrap.py"])
        tree_runs, exports = validity._tree_runs, []

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            if names:  # an export is made only for checks to run
                exports.append(tree.name)
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with patch.object(validity, "_tree_runs", recording):
            plan, baseline = self.captured(record, {**POLICY, "knockout_scope": "declared", "max_workers": 1})
        # The file rule still says whose files a recipe builds from: the knockout decides whether it applies.
        self.assertEqual(validity.withheld(plan, record), {"kernel": ["_kernel.py", "fast.so"]})
        matrix = baseline["validity"]["matrix"]
        self.assertEqual({name: matrix[name]["kernel"] for name in ("kernel-computes", "kernel-imports", "kernel-weak")}, {
            "kernel-computes": {"outcome": "killed", "kill_kind": "behavior"},  # it calls the leaf's wrapper
            # It imports the built module itself and calls no function of the leaf: it would fail without the
            # product, and stays the check that the knockout of the leaf's functions refuted.
            "kernel-imports": {"outcome": "survived"},
            "kernel-weak": {"outcome": "survived"}})
        self.assertFalse([name for name in exports if "withheld" in name])
        self.assertEqual(validity.knockout_evidence(baseline["validity"])["kernel-imports"], {"kernel": "refuted"})
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["valid_tests"]["kernel"], "validated_by_withheld_product" in coverage,
                          len(baseline["validity"]["limitations"])), (["kernel-computes"], False, 2))

    def test_a_check_that_fails_because_the_project_cannot_be_imported_without_the_product_is_no_kill(self):
        # Review H-1. Where the package itself imports what a recipe built (its version module, an extension at
        # the top of a module), every check that imports the package fails without it, a weak one and one of
        # another capability alike: that shows that the project needs the product, and nothing of the leaf.
        # Such a failure is no kill. One that is the check's own import of the built module is, and so is one
        # of the leaf's own module that only passes the built names on.
        record = self.compiled(["kernel/values.c"])
        (self.root / "wrap.py").write_text("import _kernel\n\n\ndef triple(value):\n    return _kernel.triple(value)\n")
        (self.root / "kernel/more.c").write_text("4\n")
        (self.root / "fastmod.py").write_text("from _kernel import triple\n")  # no function of its own
        self.manifest["capabilities"].append({"id": "passes", "label": "Passes on", "parent": "app",
                                              "paths": ["kernel/more.c", "fastmod.py"]})
        self.manifest["checks"].append({"name": "passes-computes", "capabilities": ["passes"], "argv": [
            sys.executable, "-B", "-c", "import fastmod\nassert fastmod.triple(2) == 6\n"]})
        self.commit("the wrapper imports the built module at its top, and a module passes its names on")
        plan, baseline = self.captured(record)
        self.assertEqual(validity.withheld(plan, record), {name: ["_kernel.py", "fast.so"] for name in ("kernel", "passes")})
        said, matrix = {"withheld": ["_kernel.py", "fast.so"]}, baseline["validity"]["matrix"]
        unsure = {"outcome": "not_assessable", "reason": "no_exclusive_python_source",
                  "withheld_inconclusive": "project_import_fails_without_built_product"}
        self.assertEqual({name: matrix[name]["kernel"] for name in ("kernel-computes", "kernel-imports", "kernel-weak")}, {
            # Both import the wrapper, which is another capability's and cannot be imported without the product.
            "kernel-computes": unsure, "kernel-weak": unsure,
            # The check's own text imports the built module: its failure is of nothing else.
            "kernel-imports": {"outcome": "killed", "kill_kind": "built_product_withheld", **said}})
        # The module that cannot be imported is the leaf's own, which has no function to knock out.
        self.assertEqual(matrix["passes-computes"]["passes"], {"outcome": "killed", "kill_kind": "built_product_withheld", **said})
        # Both leaves are valid by the weaker knockout and by nothing stronger: kernel's other checks count
        # without evidence, as the checks of a leaf with nothing to knock out do.
        self.assertEqual(baseline["leaf_coverage"]["validated_by_withheld_product"], ["kernel", "passes"])
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["kernel"], ["kernel-computes", "kernel-imports", "kernel-weak"])
        # What the rule reads: a traceback through the top level of a file of the project, the leaf's own apart.
        failed = validity._project_import_failed
        trace = ('Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
                 '  File "/tmp/export/pkg/__init__.py", line 3, in <module>\n    from ._version import version\n'
                 "ModuleNotFoundError: No module named 'pkg._version'\n")
        source = {"pkg/__init__.py", "pkg/ops.py"}
        self.assertEqual((failed({"stderr": trace}, source), failed({"stderr": trace}, source, ["pkg/__init__.py"]),
                          failed({"stderr": trace.replace("pkg/__init__.py", "tests/test_ops.py")}, source),
                          failed({"stderr": "", "stdout": "AssertionError"}, source)), (True, False, False, False))

    def test_a_kill_without_the_built_product_that_is_not_found_again_changes_nothing(self):
        # A check that fails once without what was built and passes the second time is no valid test by that,
        # and nothing else is known of it either: it keeps what it had. Before this was so, the pair lost that
        # outcome for an "unconfirmed_kill".
        record = self.compiled(["kernel/values.c"])
        tree_runs = validity._tree_runs

        def once(root, commit, snapshot, tree, knocked, names, *rest, **options):
            found = tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
            return {name: {"outcome": "survived"} for name in found} if tree.name.endswith("-again-withheld") else found
        with patch.object(validity, "_tree_runs", once):
            _, baseline = self.captured(record)
        matrix, bare = baseline["validity"]["matrix"], {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}
        self.assertEqual({name: matrix[name]["kernel"] for name in ("kernel-computes", "kernel-imports", "kernel-weak")}, {
            "kernel-computes": bare, "kernel-imports": bare,
            "kernel-weak": {**bare, "withheld": ["_kernel.py", "fast.so"]}})
        self.assertEqual(("validated_by_withheld_product" in baseline["leaf_coverage"],
                          len(baseline["leaf_coverage"]["valid_tests"]["kernel"])), (False, 3))

    def test_what_a_knockout_withholds_is_what_was_built_from_files_the_leaf_alone_owns(self):
        plan = {"selection": {"kept": ["app", "one", "two", "three"]}, "capabilities": [
            {"id": "app", "parent": None, "files": []},
            {"id": "one", "parent": "app", "files": ["ext/a.cu", "ext/setup.py", "shared/x.c"]},
            {"id": "two", "parent": "app", "files": ["two.py", "shared/x.c", "docs/two.md"]},
            {"id": "three", "parent": "app", "files": ["gen/three.c"]},
            {"id": "gone", "parent": "app", "files": ["ext/b.cu"]}]}
        entry = lambda path, *sources: {"path": path, "kind": "binary", **({"from": list(sources)} if sources else {})}
        record = [entry("ext/fast.so", "ext", "gen/three.c"), entry("three_gen.py", "ext", "gen/three.c"),
                  entry("other.so", "elsewhere"), entry("old.so"), {"kind": "file"}, "no entry",
                  # A directory the preparation left empty is a place for what checks write: still lent.
                  {"path": "out", "kind": "directory", "from": ["ext", "gen/three.c"]}]
        withheld = validity.withheld
        # one: a file under a declared directory. three: a declared file itself. two: the file it shares is no
        # leaf's own, and a document is no input of a recipe. A declared path that only starts like a file's
        # directory is none (ext2), and neither is one under which the leaf owns Python alone.
        self.assertEqual(withheld(plan, record), {"one": ["ext/fast.so", "three_gen.py"], "three": ["ext/fast.so", "three_gen.py"]})
        self.assertEqual(withheld(plan, [entry("a.so", "ext2"), entry("b.so", "ext/setup.py"), entry("c.so", "two.py")]), {})
        self.assertEqual((withheld(plan, None), withheld(plan, [])), ({}, {}))
        # Nothing is lent at a withheld path, whatever would be: a native binary, an entry of the record.
        (self.root / ".gitignore").write_text("*.so\ngen.py\n")
        self.commit("what a build's products are called")
        (self.root / "fast.so").write_bytes(b"\x7fELF")
        (self.root / "slow.so").write_bytes(b"\x7fELF")
        (self.root / "gen.py").write_text("VALUE = 1\n")
        from nanolize import baseline_guard
        recorded = baseline_guard._prepared(self.root, ["fast.so", "slow.so", "gen.py"], ["kernel"])[0]
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        with tempfile.TemporaryDirectory() as directory:
            for name, without, expected in (("all", (), ["fast.so", "gen.py", "slow.so"]),
                                            ("some", ["fast.so", "gen.py"], ["slow.so"])):
                tree = Path(directory) / name
                self.assertIsNone(validity.export(self.root, head, None, tree, time.monotonic() + 60,
                                                         prepared=recorded, without=without))
                self.assertEqual(sorted(path.name for path in tree.iterdir() if path.name in ("fast.so", "slow.so", "gen.py")),
                                 expected)

    def test_only_what_the_record_names_is_lent_and_only_while_the_checkout_holds_what_was_recorded(self):
        from nanolize import baseline_guard
        (self.root / ".gitignore").write_text("generated/\n*.gen\n*.so*\nmade\nlinks/\n")
        (self.root / "data").mkdir()
        (self.root / "data/values.txt").write_text("6\n")
        (self.root / "alias").symlink_to("data")
        head = self.commit("data, a link of the commit, and what a build's output is called")
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / "secret.txt").write_text("outside\n")
        left = {"generated/version.py": b"VERSION = '1'\n", "generated/tool.gen": b"#!/bin/sh\n", "big.gen": b"x" * 64,
                "generated/fast.so": b"\x7fELF"}
        for name, data in left.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(data)
        (self.root / "generated/tool.gen").chmod(0o755)
        (self.root / "made").mkdir()
        (self.root / "links").mkdir()
        links = {"links/values": "../data/values.txt",  # to a file of the commit
                 "links/absolute": Path(os.path.realpath(self.root), "data/values.txt"),  # as a build writes it
                 "links/version": "../generated/version.py",  # to a file that is lent itself
                 # Not recorded: a native binary's name, out of the tree, through another link, into Git's store,
                 # to a directory (the fingerprint's), to nothing.
                 "links/libfast.so.1": "../generated/fast.so", "links/out": outside / "secret.txt",
                 "links/chain": "values", "links/store": "../.git/HEAD", "links/directory": "../data",
                 "links/nothing": "../absent"}
        for name, target in links.items():
            (self.root / name).symlink_to(target)
        named = [*left, "made", *links, "gone.gen", "../" + outside.name + "/secret.txt", str(outside / "secret.txt"),
                 ".git/HEAD", "links/directory/values.txt", "core.py", 7]  # the last but two: behind a link
        digest = lambda data: hashlib.sha256(data).hexdigest()
        with patch.object(baseline_guard, "MAX_PREPARED_BYTES", 48):  # big.gen is too large to record
            recorded, omitted = baseline_guard._prepared(self.root, named)
        self.assertEqual(omitted, 1)
        self.assertEqual(recorded, [
            {"path": "core.py", "kind": "file", "bytes": len((self.root / "core.py").read_bytes()),
             "sha256": digest((self.root / "core.py").read_bytes())},  # named, so recorded: its place is the commit's
            {"path": "generated/tool.gen", "kind": "file", "bytes": 10, "sha256": digest(b"#!/bin/sh\n")},
            {"path": "generated/version.py", "kind": "file", "bytes": 14, "sha256": digest(b"VERSION = '1'\n")},
            {"path": "links/absolute", "kind": "link", "target": "data/values.txt"},
            {"path": "links/values", "kind": "link", "target": "data/values.txt"},
            {"path": "links/version", "kind": "link", "target": "generated/version.py"},
            {"path": "made", "kind": "directory"}])
        with patch.object(baseline_guard, "MAX_PREPARED", 2):  # and so many entries at most
            self.assertEqual([len(part) if isinstance(part, list) else part
                              for part in baseline_guard._prepared(self.root, named)], [2, 6])

        def export(name, entries, source=None):
            tree = self.root.parent / (self.root.name + name)
            tree.mkdir()
            self.addCleanup(shutil.rmtree, tree, True)
            validity.write_commit_tree(self.root, head, tree)
            validity.commit_plain_tree(tree)
            validity._lend_built(source or self.root, tree, entries)
            found = {}
            for directory, dirs, names in os.walk(tree):  # no link is followed
                dirs[:] = [part for part in dirs if part != ".git"]
                for path in (Path(directory, item) for item in dirs + names):
                    relative = path.relative_to(tree).as_posix()
                    if path.is_symlink():
                        found[relative] = ("link", os.readlink(path))
                    elif path.is_file() and relative not in committed:
                        found[relative] = (path.read_bytes(), path.stat().st_mode & 0o777)
                    elif path.is_dir() and not any(path.iterdir()):
                        found[relative] = "empty"
            return tree, found

        committed = {".gitignore", "core.py", "extra.py", "tests/check_core.py", "tests/check_extra.py", "data/values.txt"}
        mode = lambda name: (self.root / name).stat().st_mode & 0o777
        native = {"generated/fast.so": (b"\x7fELF", mode("generated/fast.so"))}
        # With or without a record: the commit's own link, and what the fingerprint finds (the binary, the
        # link to a directory).
        built = {**native, "alias": ("link", "data"), "links/directory": ("link", "../data")}
        whole = {**built, "made": "empty",
                 "generated/version.py": (b"VERSION = '1'\n", mode("generated/version.py")),
                 "generated/tool.gen": (b"#!/bin/sh\n", 0o755),
                 "links/values": ("link", "../data/values.txt"), "links/absolute": ("link", "../data/values.txt"),
                 "links/version": ("link", "../generated/version.py")}
        tree, found = export("-export", recorded)
        self.assertEqual(found, whole)
        self.assertFalse(validity._escapes(tree))
        self.assertEqual((tree / "links/values").read_text(), "6\n")
        # A baseline without the record, or with a record of nothing: what an export was lent before.
        for name, entries in (("-none", None), ("-empty", [])):
            self.assertEqual(export(name, entries)[1], built)
        # A tree that was lent the entries lends them on (the design's tree, to the exports of its trials).
        self.assertEqual(export("-again", recorded, tree)[1], whole)
        # A record is read from a file: a name that leaves the export or lies in Git's store is not lent, nor
        # is a file the checkout holds behind a link, a place behind a link of the export, or an entry that is none.
        forged = [{"path": "../" + outside.name + "/written.gen", "kind": "file", "bytes": 10, "sha256": digest(b"#!/bin/sh\n")},
                  {"path": "links/directory/values.txt", "kind": "file", "bytes": 2, "sha256": digest(b"6\n")},
                  {"path": ".git/hooks/pre-commit", "kind": "directory"},
                  {"path": "links/escape", "kind": "link", "target": "../" + outside.name + "/secret.txt"},
                  {"path": "alias/behind", "kind": "directory"}, {"path": "made", "kind": "unknown"}, "made", {"kind": "file"}]
        tree, found = export("-forged", forged)
        self.assertEqual(found, built)
        self.assertFalse((outside / "written.gen").exists() or (tree / ".git/hooks/pre-commit").exists()
                         or (tree / "data/behind").exists())
        # A file that was written again since the baseline recorded it is not the one it recorded: not lent,
        # whether its size changed or not. Neither is a link to it, which would lead to nothing.
        (self.root / "generated/version.py").write_bytes(b"VERSION = '2'\n")
        (self.root / "generated/tool.gen").write_bytes(b"#!/bin/sh\nexit 1\n")
        changed = {key: value for key, value in whole.items()
                   if key not in {"generated/version.py", "generated/tool.gen", "links/version"}}
        self.assertEqual(export("-changed", recorded)[1], changed)
        # Files that are too much to copy with the binaries are not lent; the directory and the links cost nothing.
        with patch.object(validity, "MAX_BUILT_BYTES", 3):
            self.assertEqual(export("-small", recorded)[1], {key: value for key, value in changed.items() if key not in native})

    def test_what_a_check_writes_into_a_directory_the_export_was_lent_empty_voids_no_other_check(self):
        # The owner's recipe makes a directory for what checks write, and Git ignores it. A check writes a
        # source file there (a generated kernel). Before: the lent directory counted among those the export
        # held, the new file was a changed input, and every check of the export was void
        # (checks_modified_inputs), also one that never looks there; without the record only the writing
        # check was lost. Now what a check writes there is its output, as in a directory it made itself.
        from nanolize import baseline_guard
        (self.root / ".gitignore").write_text("gen/\n")
        self.commit("ignore what the checks generate")
        (self.root / "gen").mkdir()
        self.manifest["checks"].append({"name": "core-writes", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import pathlib\nfrom core import run\n"
            "pathlib.Path('gen/kernel.c').write_text('/* generated for %d */' % run(3))\nassert run(3) == 6\n"]})
        recorded, _ = baseline_guard._prepared(self.root, ["gen"])
        self.assertEqual(recorded, [{"path": "gen", "kind": "directory"}])
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        found = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, _prepared=recorded,
                                                   check_validation={**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertNotIn("checks_modified_inputs", {pair.get("reason") for row in found["matrix"].values()
                                                    for pair in row.values()})
        self.assertEqual(found["matrix"]["core-writes"], {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertEqual(found["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")  # it was void with the others
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in found["issues"]})
        # The rule, on an export as the lending leaves it: a directory that holds nothing, with the ones made
        # above it, is none the export holds; one that holds a file, a link or a directory that is not looked
        # into is one, and a new source file there is still a changed input.
        export = self.root.parent / (self.root.name + "-lent")
        self.addCleanup(shutil.rmtree, export, True)
        for name in ("out/gen", "kept", "linked", "cached/__pycache__"):
            (export / name).mkdir(parents=True)
        (export / "core.py").write_text("def run(value):\n    return value * 2\n")
        (export / "kept/data.txt").write_text("held\n")
        (export / "linked/core.py").symlink_to("../core.py")
        before, held = validity._signature(export), validity._directories(export)
        self.assertEqual(held, {"", "kept", "linked", "cached"})
        for name, altered in (("out/gen/kernel.c", False), ("out/table.py", False), ("kept/table.py", True),
                              ("cached/table.py", True), ("table.py", True)):
            (export / name).write_text("generated\n")
            self.assertEqual(validity._altered(export, before, held), altered, name)
            (export / name).unlink()

    def test_a_check_that_passes_only_in_the_checkout_is_reported_once_with_what_it_printed(self):
        from nanolize.verification_bundle import export_verification_bundle
        (self.root / "notes.txt").write_text("a second commit\n")
        self.commit("second")
        self.manifest["checks"].append({"name": "core-history", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import os, subprocess\n"
            "count = subprocess.check_output(['git', 'rev-list', '--count', 'HEAD'], text=True).strip()\n"
            "assert count == '2', os.getcwd() + ' has ' + count + ' commit'\n"]})
        baseline = self.baseline()  # every leaf is knocked out for every check: two pairs, one issue
        lost = {"outcome": "not_assessed", "reason": "export_control_not_passed"}
        self.assertEqual(baseline["validity"]["matrix"]["core-history"], {"core": lost, "extra": lost})
        issues = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_not_reproduced_in_export"]
        self.assertEqual([(issue["check"], issue["capabilities"]) for issue in issues], [("core-history", ["core"])])
        self.assertRegex(issues[0]["evidence"], r"^AssertionError: /.*control has 1 commit$")
        self.assertNotIn("1 commit", issues[0]["detail"])  # a fixed sentence; what the check printed is beside it
        # The other checks of the leaf still count: it keeps its valid tests.
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["core"], ["core-cases", "core-output"])
        # A portable bundle holds no captured output: not that line, whose path alone would refuse the export.
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        bundle = export_verification_bundle(self.root, baseline["baseline_path"], Path(output.name) / "bundle.json")
        exported = Path(bundle["bundle_path"]).read_text()
        self.assertIn("check_not_reproduced_in_export", exported)
        self.assertNotIn("1 commit", exported)

    def test_an_export_that_cannot_be_made_is_reported_for_every_check(self):
        def broken(tree, **_):
            raise RuntimeError("Git init failed: usage: git init\nno such option\n")
        with patch.object(validity, "commit_plain_tree", broken):
            result = self.baseline({**POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(result["matrix"]["core-cases"],
                         {"core": {"outcome": "not_assessed", "reason": "export_unavailable"}})
        issues = {issue["check"]: issue for issue in result["issues"]
                  if issue["code"] == "check_not_reproduced_in_export"}
        self.assertEqual(sorted(issues), ["core-cases", "core-output", "extra-calls", "extra-weak"])
        self.assertEqual((issues["core-cases"]["evidence"], issues["core-cases"]["detail"][:18]),
                         ("no such option", "No pristine export"))

    def test_pairs_the_budget_never_reached_await_their_knockout(self):
        baseline = self.baseline({**POLICY, "budget_seconds": 0.01, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"],
                         {"core": {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"}})
        # Not a test that failed to discriminate: a test that may still be valid, so design leaves it alone.
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["missing"], coverage["why_missing"]),
                         (["core", "extra"], {"core": ["knockout_not_assessed"], "extra": ["knockout_not_assessed"]}))

    def test_a_kill_counts_only_when_it_reproduces_alone_in_time(self):
        (self.root / "tests/check_core.py").write_text(CASES.replace(  # a case that needs a free port
            '"zero": case(lambda: run(0) == 0)',
            '"zero": case(lambda: run(0) == 0), "port": case(lambda: "CLASH" not in __import__("os").environ)'))
        self.commit("port case")
        run, flaked = legacy._run_check, []
        def flaky(root, check):
            # The parallel pass meets a clash with another check (a busy port, say): extra-weak fails
            # by it, and so does core-cases' port case. Neither failure repeats alone.
            if Path(root).name in {"declared-0", "declared-1"}:
                flaked.append(check["name"])
                check = ({**check, "argv": [sys.executable, "-B", "-c", "raise OSError('address in use')"]}
                         if check["name"] == "extra-weak" else {**check, "env": {**check.get("env", {}), "CLASH": "1"}})
            return run(root, check)
        policy = {**POLICY, "knockout_scope": "declared"}
        with patch.object(validity.core, "_run_check", flaky):
            baseline = self.baseline(policy)
        matrix = baseline["validity"]["matrix"]
        self.assertIn("core-cases", flaked)
        self.assertEqual(matrix["extra-weak"]["extra"], {"outcome": "unconfirmed_kill", "reason": "kill_not_reproduced"})
        self.assertEqual(matrix["core-output"]["core"], {"outcome": "killed", "kill_kind": "behavior"})  # confirmed
        # A confirmed kill keeps the run alone: the port case failed only beside the parallel checks.
        self.assertEqual(matrix["core-cases"]["core"], {"outcome": "killed", "kill_kind": "behavior",
                                                        "failed_cases": ["core::doubles", "core::zero"]})
        self.assertEqual(baseline["validity"]["assignment"]["core-cases"]["cases"],
                         {"core::doubles": ["core"], "core::zero": ["core"]})
        self.assertNotIn("extra", validity.knockout_evidence(baseline["validity"])["extra-weak"])
        # A kill whose confirmation cannot start before the deadline stays unconfirmed, awaiting its knockout.
        tree_runs = validity._tree_runs
        def late(root, commit, snapshot, tree, knocked, names, *rest, **options):
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest[:-1],
                             time.monotonic() - 1 if tree.name.endswith("-again") else rest[-1], **options)
        with patch.object(validity, "_tree_runs", late):
            baseline = self.baseline(policy)
        self.assertEqual(baseline["validity"]["matrix"]["core-output"]["core"],
                         {"outcome": "unconfirmed_kill", "reason": "knockout_budget_exhausted"})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"]["core"], ["knockout_not_assessed"])

    def test_a_check_whose_output_differs_with_the_tree_is_knocked_out_by_how_it_ends(self):
        # Before: the control ran such a check in an export, which lies at another path, compared what it
        # printed and found it "not reproduced": a valid test of no leaf, under a name that misled
        # (check_not_reproduced_in_export), and its leaves got designers they did not need.
        python = [sys.executable, "-B", "-c"]
        caught = "try:\n    value = run(3)\nexcept Exception:\n    value = None\nprint(value)"
        self.manifest["checks"] = [
            # It prints where it runs and what the leaf core gives; it never touches the leaf extra.
            {"name": "where", "capabilities": ["core", "extra"], "compare": "output",
             "argv": [*python, "import os; from core import run; print(os.getcwd()); print(run(3))"]},
            # Where it runs goes to the error stream; what the leaf gives, or that it gave nothing, to the output.
            {"name": "where-apart", "capabilities": ["core"], "compare": "output",
             "argv": [*python, "import os, sys\nfrom core import run\nprint(os.getcwd(), file=sys.stderr)\n" + caught]},
            # Both on one stream, and the check ends the same whatever the leaf does.
            {"name": "where-caught", "capabilities": ["core"], "compare": "output",
             "argv": [*python, "import os\nfrom core import run\nprint(os.getcwd())\n" + caught]},
            # The same with the tree's name in place of its path: more than a path differs with the tree.
            {"name": "where-named", "capabilities": ["core"], "compare": "output",
             "argv": [*python, "import os\nfrom core import run\nprint(os.path.basename(os.getcwd()))\n" + caught]}]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        policy = {**POLICY, "strict": False, "knockout_scope": "declared"}
        # Captured as a job's freeze captures it, whose candidates run in another tree: only such a capture
        # asks which outputs depend on the tree (``_elsewhere``).
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy,
                                                      _elsewhere=str(self.root.parent / "worktree"))
        self.assertEqual([(issue["code"], issue["checks"]) for issue in baseline["issues"]
                          if issue["code"] == "tree_dependent_output"],
                         [("tree_dependent_output", ["where", "where-apart", "where-caught", "where-named"])])
        results = scoped.load_frozen_baseline(Path(baseline["baseline_path"]))[2]["results"]
        self.assertEqual({item["name"]: item["tree_dependent"]["paths_alone"] for item in results},
                         {"where": True, "where-apart": True, "where-caught": True, "where-named": False})
        matrix = baseline["validity"]["matrix"]
        killed, survived = {"outcome": "killed", "kill_kind": "behavior"}, {"outcome": "survived"}
        # Reproduced in the export, by how it ends. The leaf whose knockout makes it fail has a valid test in
        # it; the leaf it never touches is survived.
        self.assertEqual(matrix["where"], {"core": killed, "extra": survived})
        # A stream that the original printed the same in both trees is still compared: what the knocked-out
        # leaf changes there kills the check, though it ends as before.
        self.assertEqual(matrix["where-apart"], {"core": killed})
        # On the stream that differs with the tree only the path is the tree's: each output is read without
        # the path of the tree it was printed in (the original's tree, the export), so an export that
        # changes nothing but that path kills nothing ("where" and the leaf extra, above), and the value the
        # knocked-out leaf changes beside the path kills the check, though it ends as before. (While the
        # whole stream was set aside it survived.)
        self.assertEqual(matrix["where-caught"], {"core": killed})
        # Where the original's own two outputs differ by more than that path, nothing the check prints on
        # that stream is held against an export: it is reproduced there by how it ends (while its output
        # was compared with paths masked it was "not reproduced", under a name that misled), and a knockout
        # that changes only what it prints there does not kill it.
        self.assertEqual(matrix["where-named"], {"core": survived})
        self.assertEqual((baseline["leaf_coverage"]["valid_tests"],
                          [issue["check"] for issue in baseline["validity"]["issues"]
                           if issue["code"] == "check_not_reproduced_in_export"]),
                         ({"core": ["where", "where-apart", "where-caught"], "extra": []}, []))
        # A baseline without the mark (one whose candidates run in this very tree: a capture by hand, a fixed
        # job; a record made before the mark existed) is read as it always was: the output in the export is
        # another one, so nothing is tried.
        unmarked = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy)
        self.assertEqual([issue for issue in unmarked["issues"] if issue["code"] == "tree_dependent_output"], [])
        lost = {"outcome": "not_assessed", "reason": "export_control_not_passed"}
        self.assertEqual(unmarked["validity"]["matrix"], {
            "where": {"core": lost, "extra": lost}, "where-apart": {"core": lost}, "where-caught": {"core": lost},
            "where-named": {"core": lost}})
        self.assertEqual(sorted(issue["check"] for issue in unmarked["validity"]["issues"]
                                if issue["code"] == "check_not_reproduced_in_export"),
                         ["where", "where-apart", "where-caught", "where-named"])

    def test_a_leaf_without_its_own_knockout_is_valid_but_marked(self):
        next(node for node in self.manifest["capabilities"] if node["id"] == "core")["paths"] = ["core.py", "extra.py"]
        baseline = self.baseline()  # extra.py is shared now: extra has no source of its own to knock out
        self.assertEqual(baseline["validity"]["matrix"]["extra-weak"]["extra"],
                         {"outcome": "not_assessable", "reason": "no_exclusive_python_source"})
        # Only a check that counts for the leaf is marked; extra-calls uses private names, so it does not.
        self.assertEqual([(issue["check"], issue["capabilities"]) for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_not_assessable"], [("extra-weak", ["extra"])])
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["valid"], coverage["missing"]), (["core", "extra"], []))
        self.assertEqual([(item["code"], item["capabilities"]) for item in coverage["warnings"]],
                         [("selected_leaf_knockout_not_assessable", ["extra"])])

    def test_the_control_runs_beside_and_what_does_not_reproduce_there_runs_once_more_alone(self):
        # Before: the control ran every check one after another in one export, before any knockout.
        run, order = legacy._run_check, []
        def clashing(root, check):
            # Beside the other checks of the control, extra-weak meets a clash; alone it passes.
            name = Path(root).name
            if name.startswith("control") and check["name"] == "extra-weak":
                order.append(name)
                if name != "control":
                    check = {**check, "argv": [sys.executable, "-B", "-c", "raise OSError('address in use')"]}
            return run(root, check)
        policy = {**POLICY, "knockout_scope": "declared"}
        with patch.object(validity.core, "_run_check", clashing):
            matrix = self.baseline(policy)["validity"]["matrix"]
        self.assertEqual((len(order), order[0].startswith("control-"), order[-1]), (2, True, "control"))
        self.assertEqual(matrix["extra-weak"], {"extra": {"outcome": "survived"}})  # its knockout ran: it reproduced alone
        self.assertEqual(matrix["core-cases"]["core"]["kill_kind"], "behavior")
        # One that fails alone too has no knockout, as before; with one worker the control is one export.
        order.clear()
        def failing(root, check):
            if Path(root).name.startswith("control") and check["name"] == "extra-weak":
                order.append(Path(root).name)
                check = {**check, "argv": [sys.executable, "-B", "-c", "raise OSError('address in use')"]}
            return run(root, check)
        with patch.object(validity.core, "_run_check", failing):
            matrix = self.baseline(policy)["validity"]["matrix"]
            self.assertEqual(matrix["extra-weak"]["extra"]["reason"], "export_control_not_passed")
            self.assertEqual(order[-1], "control")
            order.clear()
            self.baseline({**policy, "max_workers": 1})
        self.assertEqual(order, ["control"])

    def test_a_kill_of_a_check_that_is_safe_beside_others_is_confirmed_beside_others(self):
        # Before: every behavioral kill ran once more alone, one leaf after the other, however many
        # workers the job had: the longest part of a matrix whose checks mostly kill their leaf.
        from nanolize import check_executor
        from check_scenes import beside_the_tree
        beside_the_tree(self)
        job = tempfile.TemporaryDirectory()
        self.addCleanup(job.cleanup)
        config = {"job_dir": job.name, "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        policy = {**POLICY, "knockout_scope": "declared"}
        expected = self.baseline(policy)["validity"]["matrix"]  # one worker: every kill confirmed alone
        order, tree_runs = [], validity._tree_runs
        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            if names:
                order.append(tree.name)
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with check_executor.active(config), patch.object(validity, "_tree_runs", recording):
            baseline = self.baseline(policy)
        safe = {item["name"]: item.get("parallel_safe") for item in baseline["checks"]}
        self.assertEqual(safe, dict.fromkeys(("core-cases", "core-output", "extra-calls", "extra-weak"), True))
        self.assertEqual(baseline["validity"]["matrix"], expected)
        self.assertEqual(sorted(name for name in order if "beside" in name or "again" in name),
                         ["declared-0-beside", "declared-1-beside"])  # no kill ran once more alone
        # A kill that shows other failed cases beside the others than it did the first time is no
        # confirmation: it runs alone, and that run is kept.
        (self.root / "tests/check_core.py").write_text(CASES.replace(
            '"zero": case(lambda: run(0) == 0)',
            '"zero": case(lambda: run(0) == 0), "port": case(lambda: "CLASH" not in __import__("os").environ)'))
        self.commit("port case")
        run = legacy._run_check
        def clashing(root, check):
            if Path(root).name == "declared-0-beside" and check["name"] == "core-cases":
                check = {**check, "env": {**check.get("env", {}), "CLASH": "1"}}
            return run(root, check)
        order.clear()
        with check_executor.active(config), patch.object(validity, "_tree_runs", recording), \
                patch.object(validity.core, "_run_check", clashing):
            matrix = self.baseline(policy)["validity"]["matrix"]
        self.assertEqual(matrix["core-cases"]["core"], {"outcome": "killed", "kill_kind": "behavior",
                                                        "failed_cases": ["core::doubles", "core::zero"]})
        self.assertEqual(sorted(name for name in order if "again" in name), ["declared-0-again"])

    def test_a_stop_signal_during_a_knockout_run_reaches_the_caller(self):
        # A job worker turns its stop signal into JobCancelled in the main thread (which waits for the
        # control's exports, and where each kill's confirmation alone runs); it must never read as a
        # broken export.
        from nanolize.execution import JobCancelled as Stop

        def stop(signum, frame):
            raise Stop

        self.addCleanup(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, stop))
        run = legacy._run_check
        for tree in ("control-0", "declared-0-again"):
            sent = []
            def signalling(root, check):
                if Path(root).name == tree and not sent:
                    sent.append(check["name"])
                    os.kill(os.getpid(), signal.SIGTERM)
                return run(root, check)
            with self.subTest(tree), patch.object(validity.core, "_run_check", signalling):
                with self.assertRaises(Stop):
                    self.baseline({**POLICY, "knockout_scope": "declared"})
                self.assertTrue(sent)

    def test_scope_all_suggests_where_each_check_and_case_belongs(self):
        validity = self.baseline({**POLICY, "knockout_scope": "all"})["validity"]
        self.assertEqual(validity["matrix"]["extra-weak"], {"core": {"outcome": "survived"}, "extra": {"outcome": "survived"}})
        self.assertEqual(validity["assignment"]["extra-calls"],
                         {"declared": ["extra"], "imported": ["extra"], "broken_by": ["core", "extra"]})
        self.assertEqual(validity["assignment"]["core-cases"]["cases"],
                         {"core::doubles": ["core"], "core::zero": ["core"]})
        self.assertIn(("undeclared_dependency", "extra-calls", ["core"]),
                      [(i["code"], i["check"], i["capabilities"]) for i in validity["issues"]])
        plain = self.baseline(None)
        self.assertNotIn("validity", plain)
        self.assertNotIn("stability", plain["checks"][0])  # exit checks are not repeated without a policy

    def test_original_roles_need_unchanged_upstream_files_and_no_inline_program(self):
        upstream = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        (self.root / "tests/check_core.py").write_text(CASES + "# edited after upstream\n")
        self.commit("edit a retained test")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance_reasons"], checks["core-cases"]["changed_files"]),
                         (["referenced_files_changed"], ["tests/check_core.py"]))
        self.assertEqual(checks["core-output"]["provenance_reasons"], ["inline_program", "no_referenced_files"])
        self.assertEqual(checks["extra-calls"]["provenance"], "contract")
        self.assertIn("check_role_mismatch", checks["core-cases"]["mapping_warnings"])
        clean = self.baseline({**POLICY, "provenance_ref": self.commit("again")})["validity"]
        self.assertEqual(clean["checks"]["core-cases"]["provenance"], "original_verified")

    def test_every_selected_leaf_needs_a_valid_test_unless_exempted(self):
        # extra-calls assigns a target attribute: a test bound to private structure is no valid evidence.
        coverage = self.baseline()["leaf_coverage"]
        self.assertEqual((coverage["status"], coverage["valid"], coverage["missing"]), ("blocked", ["core"], ["extra"]))
        (self.root / "tests/check_extra.py").write_text("import extra\nassert extra.export(2) == '4'\n")
        self.commit("public interface only")
        coverage = self.baseline()["leaf_coverage"]
        self.assertEqual((coverage["status"], coverage["valid"], coverage["missing"]), ("ready", ["core", "extra"], []))
        self.assertEqual(coverage["valid_tests"]["core"], ["core-cases", "core-output"])
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["name"] != "extra-calls"]
        blocked = self.baseline()["leaf_coverage"]
        self.assertEqual((blocked["status"], blocked["missing"], [i["code"] for i in blocked["issues"]]),
                         ("blocked", ["extra"], ["selected_leaf_valid_checks_missing"]))
        advisory = self.baseline({**POLICY, "strict": False})["leaf_coverage"]
        self.assertEqual((advisory["status"], [i["code"] for i in advisory["warnings"]]),
                         ("ready", ["selected_leaf_valid_checks_missing"]))
        exempt = self.baseline({**POLICY, "coverage_exemptions": [{"capability": "extra", "reason": "needs a display"}]})
        self.assertEqual((exempt["leaf_coverage"]["status"], exempt["leaf_coverage"]["exempted"]), ("ready", ["extra"]))
        # Verification reports the same coverage, and the ledger names each leaf's valid tests.
        report = scoped.verify_capability_scope(self.root, exempt["baseline_path"], allow_execution=True)
        self.assertEqual(report["leaf_coverage"]["exempted"], ["extra"])
        ledger = {item["capability"]: item for item in report["obligation_ledger"]["records"]}
        self.assertEqual(ledger["core"]["valid_tests"], ["core-cases", "core-output"])

    def test_repeated_exit_checks_may_print_different_output(self):
        self.manifest["checks"].append({"name": "core-clock", "capabilities": ["core"],
                                        "argv": [sys.executable, "-B", "-c", "import time, core; print(time.time())"]})
        baseline = self.baseline()
        self.assertNotIn("unstable_baseline_output", [issue["code"] for issue in baseline["issues"]])
        self.assertEqual(baseline["validity"]["checks"]["core-clock"]["stability"], "stable")

    def test_three_runs_of_a_light_check_keep_the_middle_run_that_failed(self):
        # Field: a check ran pass, fail, pass on an original. The last run is the same as the first, so
        # only the middle run, kept with what differed, shows why the check counts as not repeated.
        with tempfile.TemporaryDirectory() as state:
            counter = Path(state) / "runs"
            script = (f"from pathlib import Path; import core; p = Path({str(counter)!r}); "
                      "n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n)); "
                      "raise SystemExit(1 if n == 2 else 0)")
            # It counts its runs beside the tree, which only a check that runs as the account can.
            self.manifest["checks"].append({"name": "core-second-run", "capabilities": ["core"], "sandbox": "none",
                                            "argv": [sys.executable, "-B", "-c", script]})
            baseline = self.baseline({**POLICY, "repetitions": 3, "knockout_scope": "declared"})
            wrapper = json.loads(Path(baseline["baseline_path"]).read_text())
            original = json.loads(Path(wrapper["original_baseline"]["path"]).read_text())
        stored = {result["name"]: result for result in original["results"]}
        stability = stored["core-second-run"]["stability"]
        self.assertEqual((stability["runs"], stability["exit_stable"]), (3, False))
        self.assertEqual([(entry["status"], entry["exit_code"], entry.get("differs")) for entry in stability["repeats"]],
                         [("failed", 1, ["status", "exit_code"]), ("passed", 0, None)])
        self.assertEqual((stability["repeat"]["status"], stored["core-second-run"]["status"]), ("passed", "passed"))
        self.assertEqual(baseline["validity"]["checks"]["core-second-run"]["stability"], "unstable")
        # A check that showed the same three times keeps both repeats, and neither says it differed.
        cases = stored["core-cases"]["stability"]
        self.assertEqual((cases["runs"], cases["exit_stable"], [entry.get("differs") for entry in cases["repeats"]]),
                         (3, True, [None, None]))
        self.assertNotIn("changed_cases", cases["repeats"][0])

    def lookup(self):
        """Leaf core's class is built by another leaf's module while that module is imported, and
        core's only check imports both, as a test of a package imports every module of it."""
        (self.root / "core.py").write_text(
            'class Lookup:\n    """A table of names."""\n\n    def __init__(self, name):\n        self.name = name\n\n'
            "    def double(self, value):\n        return value * 2\n\n\n"
            "def run(value):\n    return Lookup('run').double(value)\n")
        (self.root / "extra.py").write_text("from core import Lookup, run\n\nCODES = Lookup('codes')\n\n\n"
                                            "def export(value):\n    return str(run(value))\n")
        (self.root / "tests/collecting.py").write_text(COLLECTING)
        (self.root / "tests/test_core.py").write_text(
            "import extra\nfrom core import run\n\n\ndef test_doubles():\n    assert run(3) == 6\n")
        self.manifest["checks"] = [
            {"name": "core-tests", "capabilities": ["core"], "env": {"PYTHONPATH": ".:tests"},
             "argv": [sys.executable, "-B", "tests/collecting.py", "test_core", "{junit_path}"]},
            {"name": "extra-weak", "capabilities": ["extra"], "compare": "output",
             "argv": [sys.executable, "-B", "-c", "import extra; print('imported')"]}]
        self.commit("another module builds core's class while it is imported")

    def test_a_function_another_module_runs_while_it_is_imported_leaves_the_leaf_assessable(self):
        self.lookup()
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        # Importing extra builds a Lookup: that still works, and the test's own call of run fails by behavior.
        self.assertEqual(baseline["validity"]["matrix"]["core-tests"]["core"],
                         {"outcome": "killed", "kill_kind": "behavior", "failed_cases": ["test_core::test_doubles"]})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["core"], ["core-tests"])
        # A check that only imports a module that runs core's functions measures no behavior of core.
        validity_ = self.baseline()["validity"]
        self.assertEqual(validity_["matrix"]["extra-weak"]["core"], {"outcome": "survived"})
        self.assertEqual(validity_["assignment"]["extra-weak"]["broken_by"], [])

    def test_a_knockout_that_only_breaks_importing_is_no_evidence_and_says_so(self):
        self.lookup()
        with patch.object(validity, "_GUARD", BLIND):
            declared = self.baseline({**POLICY, "knockout_scope": "declared"})
            everything = self.baseline()
        self.assertEqual(declared["validity"]["matrix"]["core-tests"]["core"],
                         {"outcome": "not_assessable", "reason": "knockout_breaks_import"})
        coverage = declared["leaf_coverage"]
        # Not a test that is too weak, and said as what it is.
        self.assertEqual((coverage["status"], coverage["missing"], coverage["why_missing"]["core"]),
                         ("blocked", ["core", "extra"], ["knockout_breaks_import"]))
        self.assertIn(("selected_leaf_knockout_breaks_import", ["core"]),
                      [(item["code"], item["capabilities"]) for item in coverage["issues"] + coverage["warnings"]])
        self.assertEqual(validity.test_problems(declared["validity"]["checks"]["core-tests"],
                                                declared["validity"]["matrix"]["core-tests"]["core"]),
                         ["knockout_breaks_import"])
        # A program that only imports a module which runs the knocked-out leaf failed while importing too:
        # it is no behavioral kill, whichever file's top level the traceback shows.
        self.assertEqual(everything["validity"]["matrix"]["extra-weak"]["core"],
                         {"outcome": "not_assessable", "reason": "knockout_breaks_import"})
        self.assertEqual(everything["validity"]["assignment"]["extra-weak"]["broken_by"], [])
        self.assertNotIn("undeclared_dependency", [issue["code"] for issue in everything["validity"]["issues"]])

    def test_a_module_frame_somewhere_in_the_output_does_not_make_a_kill_an_import_failure(self):
        # One check for the suite: three tests call core, a fourth runs an example program in the test's
        # process, so its traceback shows that program's top level. Nothing of core runs at any import.
        (self.root / "examples").mkdir()
        (self.root / "examples/demo.py").write_text("from core import run\nprint(run(5))\n")
        next(node for node in self.manifest["capabilities"] if node["id"] == "extra")["paths"] += ["examples/demo.py"]
        (self.root / "tests/reporting.py").write_text(REPORTING)
        (self.root / "tests/test_suite.py").write_text(
            "import runpy\nfrom core import run\n\n\ndef test_doubles():\n    assert run(3) == 6\n\n\n"
            "def test_zero():\n    assert run(0) == 0\n\n\ndef test_example():\n    runpy.run_path('examples/demo.py')\n")
        self.manifest["checks"][0] = {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": ".:tests"},
                                      "argv": [sys.executable, "-B", "tests/reporting.py", "test_suite", "{junit_path}"]}
        self.commit("a suite with a test that runs a program")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"], {
            "outcome": "killed", "kill_kind": "behavior",
            "failed_cases": ["test_suite::test_doubles", "test_suite::test_example", "test_suite::test_zero"]})
        self.assertIn("core-cases", baseline["leaf_coverage"]["valid_tests"]["core"])
        # Without a case report, each traceback is read on its own: one a program logged for an optional
        # module it could not import is not the one that failed it.
        logged = ('Traceback (most recent call last):\n  File "/x/extra.py", line 9, in export\n    import fastpath\n'
                  '  File "/x/fastpath.py", line 1, in <module>\n    import _native\n'
                  "ModuleNotFoundError: No module named '_native'\n"
                  'Traceback (most recent call last):\n  File "/x/tests/check.py", line 4, in <module>\n'
                  '  File "/x/core.py", line 3, in run\nNotImplementedError: nanolize knockout\n')
        source = ["core.py", "extra.py", "fastpath.py"]
        self.assertEqual(validity._kill_kind({"status": "failed", "stderr": logged}, {}, ["core.py"], source), "behavior")
        # A test file whose top level runs the assertions is the check itself, not an import of the project.
        own = ('Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
               '  File "/x/tests/run_all.py", line 4, in <module>\n  File "/x/core.py", line 3, in run\n'
               "NotImplementedError: nanolize knockout\n")
        self.assertEqual(validity._kill_kind({"status": "failed", "stderr": own}, {}, ["core.py"], source), "behavior")

    def test_one_check_that_fails_only_while_importing_is_told_apart_from_a_weak_one(self):
        pair = {"outcome": "killed", "kill_kind": "import"}
        item = {"baseline_passed": True, "stability": "stable"}
        self.assertEqual(validity.test_problems(item, pair), ["import_only_knockout_failure"])
        self.assertEqual(validity.test_problems(item, {"outcome": "survived"}), ["no_behavioral_knockout_failure"])
        text = ('Traceback (most recent call last):\n  File "<string>", line 1, in <module>\n'
                '  File "/x/extra.py", line 3, in <module>\n  File "/x/core.py", line 5, in __init__\n'
                "NotImplementedError: nanolize knockout\n")
        self.assertEqual(validity._kill_kind({"status": "failed", "stderr": text}, {}, ["core.py"],
                                             ["core.py", "extra.py"]), "import")

    def test_functions_run_as_written_while_a_module_is_imported_and_raise_afterwards(self):
        (self.root / "core.py").write_text(
            "def register(function):\n    return function\n\n\nclass Table:\n    def __init__(self):\n"
            "        self.rows = {}\n\n\n@register\ndef run(value):\n    return value * 2\n\n\nTABLE = Table()\n"
            "TWO = globals()['run'](1)  # a call no static reading can follow\n")
        self.commit("core registers and calls its functions at import")
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")
        self.assertIn("core-cases", baseline["leaf_coverage"]["valid_tests"]["core"])
        # The rewritten file itself: imported, it is the original; afterwards every function raises,
        # the ones an import ran and the ones they made included.
        source = ('"""Module."""\nfrom __future__ import annotations\n\n\ndef adder(n):\n    """Make an adder."""\n'
                  "    def add(value):\n        return value + n\n    return add\n\n\n"
                  "def numbers():\n    yield 1\n\n\nclass Table:\n    def __init__(self):\n        self.rows = [1]\n\n\n"
                  "ADD2, TABLE, FIRST = adder(2), Table(), next(numbers())\nFIVE = ADD2(3)\n")
        module = ast.parse(source)
        knockout = validity._Knockout()
        (self.root / "knocked.py").write_text(ast.unparse(knockout.knock(module)) + "\n")
        self.assertEqual(knockout.bodies, 4)
        probe = ("import knocked as k\nout = [k.FIVE, k.FIRST, k.TABLE.rows, k.adder.__doc__, k.__doc__]\n"
                 "for call in (lambda: k.ADD2(3), lambda: k.adder(1), lambda: k.Table(), lambda: next(k.numbers())):\n"
                 "    try:\n        out.append(call())\n"
                 "    except NotImplementedError as error:\n        out.append(str(error))\n"
                 "print(out)\n")
        printed = subprocess.run([sys.executable, "-B", "-c", probe], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(printed.stdout.strip(), str([5, 1, [1], "Make an adder.", "Module."] + ["nanolize knockout"] * 4),
                         printed.stderr)

    def test_a_function_its_own_module_runs_at_import_is_still_knocked_out_for_a_test(self):
        # Read statically, run was kept whole because core calls it at import: a test of run could not fail.
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n\n\nTWO = run(1)\n")
        self.commit("core calls run at import")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"],
                         {"outcome": "killed", "kill_kind": "behavior", "failed_cases": ["core::doubles", "core::zero"]})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["core"], ["core-cases", "core-output"])

    def test_a_leaf_whose_functions_cannot_hold_the_guard_is_knocked_out_the_plain_way(self):
        # Compiled from its source while core is imported, as torch.jit.script does: a call of a
        # function the compiler does not know is refused, a raise is not.
        (self.root / "core.py").write_text(
            "import ast, inspect\n\n\ndef compiled(function):\n"
            "    calls = [node.func for node in ast.walk(ast.parse(inspect.getsource(function))) if isinstance(node, ast.Call)]\n"
            "    if any(getattr(call, 'id', '') != 'NotImplementedError' for call in calls):\n"
            "        raise TypeError('unsupported call')\n    return function\n\n\n"
            "@compiled\ndef run(value):\n    return value * 2\n")
        self.manifest["checks"] += [
            {"name": "core-import", "capabilities": ["core"], "argv": [sys.executable, "-B", "-c", "import core"]},
            # A declared check that does not import core at all: one check that passes must not hide the others.
            {"name": "core-none", "capabilities": ["core"], "argv": [sys.executable, "-B", "-c", "print(1)"]}]
        self.commit("core compiles run from its source at import")
        order, tree_runs = [], validity._tree_runs
        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            if names:  # an export is made only for checks to run
                order.append((tree.name, options.get("guarded", True)))
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with patch.object(validity, "_tree_runs", recording):
            baseline = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"]["kill_kind"], "behavior")
        # A check that passes it is recorded with what that knockout kept: it may exercise nothing else.
        self.assertEqual(baseline["validity"]["matrix"]["core-import"]["core"], {"outcome": "survived", "kept": ["compiled"]})
        from nanolize.leaf_test_design import _knockout_notes
        note = _knockout_notes("no_behavioral_knockout_failure", baseline["validity"]["matrix"]["core-import"]["core"])
        self.assertIn("left these functions of the leaf working", note[0])
        self.assertIn(": compiled. ", note[0])
        self.assertEqual(_knockout_notes("no_behavioral_knockout_failure", {"outcome": "survived"}), ())
        self.assertEqual(baseline["validity"]["matrix"]["core-none"]["core"], {"outcome": "survived"})
        # One more export for the leaf that needed it, its kills confirmed the same way; none for the other.
        self.assertEqual(order, [("control", True), ("declared-0", True), ("declared-0-plain", False),
                                 ("declared-1", True), ("declared-0-again-plain", False), ("declared-1-again", True)])
        # Pairs nobody declared are knocked out the way the declared ones settled on: no guarded export first.
        order.clear()
        with patch.object(validity, "_tree_runs", recording):
            self.baseline({**POLICY, "max_workers": 1})
        self.assertEqual([item for item in order if item[0].startswith("undeclared-0")],
                         [("undeclared-0", False), ("undeclared-0-again-plain", False)])
        # A plain knockout the budget did not let start is not assessed, never "breaks importing".
        def late(root, commit, snapshot, tree, *rest, **options):
            rest = (*rest[:-1], time.monotonic() - 1) if tree.name.endswith("-plain") else rest
            return tree_runs(root, commit, snapshot, tree, *rest, **options)
        with patch.object(validity, "_tree_runs", late):
            unfinished = self.baseline({**POLICY, "knockout_scope": "declared", "max_workers": 1})
        self.assertEqual(unfinished["validity"]["matrix"]["core-cases"]["core"],
                         {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"})
        self.assertEqual(unfinished["leaf_coverage"]["why_missing"]["core"], ["knockout_not_assessed"])
        # What the plain way keeps: the functions the knocked modules themselves run at import, and what those call.
        module = ast.parse("def a():\n    pass\ndef b():\n    a()\ndef c():\n    pass\nclass T:\n    def update(self):\n"
                           "        pass\nX = b()\nD = {}\nD.update(x=1)\nif __name__ == '__main__':\n    c()\n")
        kept = validity._runs_at_import([module])
        self.assertEqual(sorted(node.name for node in ast.walk(module)
                                if isinstance(node, ast.FunctionDef) and id(node) in kept), ["a", "b"])

    def test_a_leaf_whose_every_function_runs_at_import_and_cannot_hold_the_guard_is_only_marked(self):
        # Nothing of it can be knocked out the plain way either: it counts without that step, as it did.
        (self.root / "core.py").write_text(
            "import ast, inspect\n\n\ndef compiled(function):\n"
            "    calls = [node.func for node in ast.walk(ast.parse(inspect.getsource(function))) if isinstance(node, ast.Call)]\n"
            "    if any(getattr(call, 'id', '') != 'NotImplementedError' for call in calls):\n"
            "        raise TypeError('unsupported call')\n    return function\n\n\n"
            "@compiled\ndef run(value):\n    return value * 2\n\n\nTWO = run(1)\n")
        self.commit("core compiles run from its source and calls it at import")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"],
                         {"outcome": "not_assessable", "reason": "no_function_bodies"})
        self.assertIn("core", baseline["leaf_coverage"]["valid"])
        self.assertIn(("selected_leaf_knockout_not_assessable", ["core"]),
                      [(item["code"], item["capabilities"]) for item in baseline["leaf_coverage"]["warnings"]])

    def test_a_check_whose_own_top_level_runs_the_leaf_is_measured_the_plain_way(self):
        # The owner's check imports a test module whose top level runs the assertions: the guard lets
        # those calls through, so no check of either leaf fails under it, and the plain knockout decides.
        (self.root / "tests/run_all.py").write_text("from core import run\nimport extra\n\nassert run(3) == 6\n"
                                                    "assert extra.export(2) == '4'\nprint('ok')\n")
        self.manifest["checks"] = [{"name": "run-all", "capabilities": ["core", "extra"], "role": "contract",
                                    "compare": "output", "argv": [sys.executable, "-B", "-c", "import tests.run_all"]}]
        self.commit("a program that imports its tests")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["run-all"],
                         {leaf: {"outcome": "killed", "kill_kind": "behavior"} for leaf in ("core", "extra")})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"core": ["run-all"], "extra": ["run-all"]})

    def test_a_leaf_the_guard_knocks_out_is_never_one_nothing_can_knock_out(self):
        # Read statically, TABLE = Table() keeps every method of Table, also total, which no import runs.
        (self.root / "core.py").write_text("class Table:\n    def __init__(self):\n        self.rows = [1]\n\n"
                                           "    def total(self):\n        return sum(self.rows)\n\n\nTABLE = Table()\n")
        (self.root / "tests/load.py").write_text(
            "import importlib.util, sys\nspec = importlib.util.spec_from_file_location('loaded', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\nmodule.test_total()\nprint('ok')\n")
        (self.root / "tests/top.py").write_text("import core\n\nTOTAL = core.TABLE.total()\n\n\n"
                                                "def test_total():\n    assert TOTAL == 1\n")
        self.manifest["checks"] = [
            {"name": "core-top", "capabilities": ["core"], "compare": "output", "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "tests/load.py", "tests/top.py"]},
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "print(1)"]}]
        (self.root / "extra.py").write_text("def export(value):\n    return str(value)\n")
        self.commit("a test that reads the leaf while it is loaded")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        # The value is computed while the file is loaded, which the guard lets through, so the check
        # passes; the plain knockout's "no function can be knocked out" must not make the leaf count
        # as covered without evidence.
        self.assertEqual(baseline["validity"]["matrix"]["core-top"]["core"], {"outcome": "survived"})
        self.assertEqual((baseline["leaf_coverage"]["valid"], baseline["leaf_coverage"]["why_missing"]["core"]),
                         ([], ["no_behavioral_knockout_failure"]))

    def test_a_test_file_loaded_without_the_import_statement_may_use_the_leaf_at_its_top_level(self):
        # As pytest's importlib mode loads a test file: its parameters are computed with the leaf while it loads.
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n\n\ndef cases():\n    return [1, 2]\n")
        (self.root / "tests/load.py").write_text(
            "import importlib.util, sys\nspec = importlib.util.spec_from_file_location('loaded', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\nmodule.test_doubles()\nprint('ok')\n")
        (self.root / "tests/params.py").write_text(
            "import core\n\nCASES = core.cases()\n\n\ndef test_doubles():\n    assert [core.run(value) for value in CASES] == [2, 4]\n")
        self.manifest["checks"][0] = {"name": "core-cases", "capabilities": ["core"], "compare": "output",
                                      "env": {"PYTHONPATH": "."}, "argv": [sys.executable, "-B", "tests/load.py", "tests/params.py"]}
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["name"] != "core-output"]
        self.commit("a test file that computes its cases while it is loaded")
        baseline = self.baseline({**POLICY, "knockout_scope": "declared"})
        self.assertEqual(baseline["validity"]["matrix"]["core-cases"]["core"], {"outcome": "killed", "kill_kind": "behavior"})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["core"], ["core-cases"])

    def test_a_knocked_out_program_entry_fails_by_behavior(self):
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n\n"
                                            "if __name__ == '__main__':\n    print(export(2))\n")
        self.manifest["checks"].append({"name": "extra-cli", "capabilities": ["extra"], "compare": "output",
                                        "argv": [sys.executable, "-B", "extra.py"]})
        self.commit("extra runs as a program")
        self.assertEqual(self.baseline()["validity"]["matrix"]["extra-cli"]["extra"]["kill_kind"], "behavior")

    def test_an_exhausted_budget_or_slow_export_stops_before_any_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = lambda deadline: validity._tree_runs(self.root, "HEAD", {"files": {}}, Path(directory) / "tree", [],
                                                       ["c"], {}, {}, {}, deadline)
            with patch.object(validity, "write_commit_tree", side_effect=AssertionError("exported")):
                self.assertEqual(run(time.monotonic() - 1),
                                 {"c": {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"}})
            with patch.object(validity, "write_commit_tree", side_effect=subprocess.TimeoutExpired("git", 1)) as export:
                self.assertEqual(run(time.monotonic() + 30)["c"]["reason"], "knockout_budget_exhausted")
            self.assertLessEqual(export.call_args.kwargs["timeout"], 30)

    def test_an_export_with_a_link_out_of_it_runs_nothing(self):
        with tempfile.TemporaryDirectory() as outside:
            os.symlink(str(Path(outside) / "failure.log"), self.root / "failure.log")
            commit = self.commit("a link out of the repository")
            with tempfile.TemporaryDirectory() as directory:
                outcomes = validity._tree_runs(self.root, commit, {"files": {}}, Path(directory) / "tree", [], ["c"],
                                               {}, {}, {}, time.monotonic() + 30)
        self.assertEqual(outcomes, {"c": {"outcome": "error", "reason": "symlink_escapes_export"}})

    def test_a_requested_case_report_that_never_arrives_is_no_evidence(self):
        self.manifest["checks"].append({"name": "core-silent", "capabilities": ["core"],
                                        "argv": [sys.executable, "-B", "-c", "import core", "{junit_path}"]})
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["checks"]["core-silent"]["case_evidence"], "missing")
        self.assertIn(("check_case_report_missing", "core-silent"),
                      [(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"]])
        self.assertNotIn("core-silent", baseline["leaf_coverage"]["valid_tests"]["core"])
        (issue,) = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_case_report_missing"]
        self.assertEqual(issue["detail"], "The check asks for a {junit_path} report but wrote no readable one.")
        silent = next(result for result in baseline["checks"] if result["name"] == "core-silent")
        self.assertEqual((silent["case_evidence"], silent["case_evidence_reason"]), ("unavailable", "invalid_report"))

    def test_a_case_report_that_is_too_large_to_read_is_not_said_to_be_unwritten(self):
        # packaging: the report of 51,511 cases was refused for its size, and the owner was told that the check
        # "wrote no readable one". The issue says which bound the report exceeds and what an owner can do.
        with patch.object(validity, "MAX_CASES", 1):
            baseline = self.baseline()
        cases = next(result for result in baseline["checks"] if result["name"] == "core-cases")
        self.assertEqual((cases["status"], cases["case_evidence"], cases["case_evidence_reason"]),
                         ("passed", "unavailable", "too_many_cases"))
        self.assertNotIn("case_status", cases)
        self.assertEqual(baseline["validity"]["checks"]["core-cases"]["case_evidence"], "missing")
        (issue,) = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_case_report_missing"]
        self.assertEqual((issue["check"], issue["detail"]), ("core-cases", (
            "The check asks for a {junit_path} report, and the one it wrote holds more than 1 test cases, the most "
            "that are read from one report, so the check has no case evidence. Split it into checks that each "
            "report fewer cases (one for a test file, or for a -k expression).")))
        self.assertNotIn("core-cases", baseline["leaf_coverage"]["valid_tests"]["core"])
        # The two other bounds, in the words of the same issue.
        for name, said in (("MAX_CASE_BYTES", "and the identifiers of the test cases in the one it wrote are larger than "),
                           ("MAX_JUNIT_BYTES", "and the one it wrote is larger than ")):
            with self.subTest(bound=name), patch.object(validity, name, 10):
                (issue,) = [issue for issue in self.baseline()["validity"]["issues"]
                            if issue["code"] == "check_case_report_missing"]
                self.assertIn(said, issue["detail"])
                self.assertIn("so the check has no case evidence. Split it into checks", issue["detail"])
        self.assertEqual(validity._unread("report_too_large"), (
            "The check asks for a {junit_path} report, and the one it wrote is larger than 32 MiB, the most that is "
            "read, so the check has no case evidence. Split it into checks that each report fewer cases (one for a "
            "test file, or for a -k expression)."))
        self.assertIn("are larger than 8 MiB together, the most that are kept for one check, so the check has",
                      validity._unread("case_identities_too_large"))

    def test_a_check_whose_cases_the_baseline_cannot_hold_is_judged_by_its_run_on_both_sides(self):
        # Where a baseline could not be read again with the cases of every report, a report gives its cases up
        # when the baseline is captured, and says so; but only a report beyond what was always read (here: more
        # than two cases), never one that was read before. (A comparison, which holds each check's cases for
        # the original and for the candidate, has a bound of its own that a baseline's results do not reach.)
        (self.root / "tests/check_more.py").write_text(CASES.replace(
            'cases = {"doubles": case(lambda: run(3) == 6), "zero": case(lambda: run(0) == 0)}',
            'cases = {"four": case(lambda: run(2) == 4), "eight": case(lambda: run(4) == 8), "ten": case(lambda: run(5) == 10)}'))
        self.manifest["checks"].append({"name": "core-more", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                                        "argv": [sys.executable, "-B", "tests/check_more.py", "{junit_path}"]})
        self.commit("a second check with a case report")
        with patch.object(legacy, "_BASELINE_RESERVE", legacy.MAX_BASELINE_BYTES):  # no room is left in a baseline
            # Both reports are within what was always read: nothing is given up, however little room there is.
            kept = self.baseline()
            self.assertEqual([result.get("case_evidence_reason") for result in kept["checks"]], [None] * 5)
            self.assertEqual(kept["leaf_coverage"]["valid_tests"]["core"], ["core-cases", "core-more", "core-output"])
            with patch.object(legacy, "ALWAYS_KEPT_CASES", 2):  # core-more reports three cases
                baseline = self.baseline()
        results = {result["name"]: result for result in baseline["checks"]}
        more = results["core-more"]
        self.assertEqual((more["status"], more["exit_code"], more["case_evidence"], more["case_evidence_reason"]),
                         ("passed", 0, "unavailable", "records_too_large"))
        self.assertFalse({"case_status", "cases"} & set(more))
        self.assertEqual(results["core-cases"]["case_status"], {"core::doubles": "passed", "core::zero": "passed"})
        # Like a check whose report was not read, it is a valid test of no leaf, and the issue says why.
        self.assertEqual(baseline["validity"]["checks"]["core-more"]["case_evidence"], "missing")
        (issue,) = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_case_report_missing"]
        self.assertEqual(issue["check"], "core-more")
        self.assertIn("with the cases of this report it could not be read again", issue["detail"])
        self.assertNotIn("Split it into", issue["detail"])
        self.assertIn("(a record is read up to 32 MiB)", validity._unread("records_too_large"))
        # The leaf keeps its valid tests of before, so the coverage a strict policy asks for is what it was.
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["core"], ["core-cases", "core-output"])
        self.assertEqual((baseline["leaf_coverage"]["status"], baseline["leaf_coverage"]["missing"]),
                         (kept["leaf_coverage"]["status"], kept["leaf_coverage"]["missing"]))
        # A candidate's run keeps no cases of that check either, with nothing patched then: both sides are
        # judged by how the run ended. The other check is compared case by case as before.
        report = scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        compared = {check["name"]: check for check in report["checks"]}
        for side in ("baseline", "current"):
            self.assertEqual((compared["core-more"][side]["case_evidence_reason"], "case_status" in compared["core-more"][side]),
                             ("records_too_large", False), side)
            self.assertEqual(compared["core-cases"][side]["case_status"], {"core::doubles": "passed", "core::zero": "passed"})
        self.assertEqual((compared["core-more"]["status"], compared["core-cases"]["status"]), ("passed", "passed"))
        # A candidate that breaks a case of the check is still a regression: its run fails.
        (self.root / "core.py").write_text("def run(value):\n    return value * 2 if value != 5 else 11\n")
        broken = {check["name"]: check for check in scoped.verify_capability_scope(
            self.root, baseline["baseline_path"], allow_execution=True)["checks"]}
        self.assertEqual((broken["core-more"]["status"], broken["core-more"]["current"]["exit_code"],
                          "case_status" in broken["core-more"]["current"]), ("regressed", 1, False))

    def test_reports_that_were_read_before_keep_their_cases_and_their_comparison_is_read_back(self):
        # Second review, a regression against the code before the bounds were raised: six checks of 20,000
        # cases each (14.6 MiB of case statuses) kept all their cases there, and the comparison (29.3 MiB) was
        # read back and found the case each check lost. With a bound of 12 MiB on a batch, two of the six gave
        # their cases up at the freeze, and the candidate's lost case passed in both.
        # The capture and the comparison are the real ones; the six runs are given, not made (each would
        # write and read a report of 20,000 cases, several times).
        from nanolize import records
        empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        self.manifest["checks"] += [
            {"name": "suite-%d" % index, "capabilities": ["core" if index == 0 else "extra"],
             "argv": [sys.executable, "-B", "tests/check_core.py", str(index), "{junit_path}"]} for index in range(6)]

        def ran(cases):
            def results(root, checks, inputs, blocked, **options):
                found = []
                for check in checks:
                    result = {"name": check["name"], "status": "passed", "exit_code": 0, "duration_seconds": 0.1,
                              "stdout": "", "stderr": "", "stdout_sha256": empty, "stderr_sha256": empty}
                    if check["name"].startswith("suite-"):
                        stem = ("tests.test_suite_%s.TestParametrizedValuesyyyyyyyyy::test_value[%%05d-%s]"
                                % (check["name"][-1], "x" * 34))
                        result.update(case_evidence="available", case_status={stem % index: "passed" for index in range(cases)},
                                      cases={"passed": cases, "failed": 0, "errors": 0, "skipped": 0, "executed": cases})
                    found.append(result)
                return found
            return results

        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with patch.object(legacy, "_run_checks_here", side_effect=ran(20_000)):
            baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=False)
        suites = [result for result in baseline["checks"] if result["name"].startswith("suite-")]
        self.assertEqual([(result["case_evidence"], len(result.get("case_status", ()))) for result in suites],
                         [("available", 20_000)] * 6)
        # The candidate lost one entry of the table the cases are made from: every check runs one case fewer.
        with patch.object(legacy, "_run_checks_here", side_effect=ran(19_999)):
            report = scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        compared = [(check["status"], check.get("reason")) for check in report["checks"] if check["name"].startswith("suite-")]
        self.assertEqual(compared, [("regressed", "baseline_cases_not_executed")] * 6)
        path = self.root.parent / (self.root.name + "-verification.json")
        self.addCleanup(path.unlink, missing_ok=True)
        records.write_json(path, report)
        self.assertGreater(path.stat().st_size, 28 * 1024 * 1024)
        self.assertEqual(len(records.read_json(path)["checks"]), len(report["checks"]))

    def test_a_baseline_too_large_to_be_read_again_is_refused_when_it_is_written(self):
        # A baseline was written whatever its size and read with a bound of 32 MiB: one above it could be
        # captured and never loaded. With case reports of up to 100,000 cases such a record is in reach, so
        # it is refused where it is written, and the error names the checks that report the most cases.
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with patch.object(legacy, "MAX_BASELINE_BYTES", 4000):
            with self.assertRaisesRegex(ValueError, r"Baseline record is \d+\.\d MiB, more than the \S+ MiB a baseline "
                                                    r"is read with; it was not written\. The checks that report the "
                                                    r"most test cases: core-cases \(2\)\. Split such a check"):
                scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=POLICY,
                                                   output=self.root / "capability.json")
        # Nothing stands where the records would be: neither the original's nor the one that names it.
        self.assertFalse((self.root / "capability.json").exists())
        self.assertEqual(os.listdir(self.root / ".nanolize/baselines"), [])
        # The same capture within the bound is written and read again.
        captured = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=POLICY,
                                                      output=self.root / "capability.json")
        self.assertEqual(scoped.load_frozen_baseline(Path(captured["baseline_path"]))[2]["baseline_id"], captured["baseline_id"])

    def test_a_shared_conftest_changed_after_upstream_is_not_original(self):
        (self.root / "tests/conftest.py").write_text("def expected():\n    return 6\n")
        (self.root / "tests/check_core.py").write_text(CASES.replace(
            "from core import run", "from core import run\nfrom conftest import expected").replace("run(3) == 6", "run(3) == expected()"))
        upstream = self.commit("shared helper")
        (self.root / "tests/conftest.py").write_text("def expected():\n    return 999\n")
        self.commit("edit the shared helper")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["changed_files"]),
                         ("unknown", ["tests/conftest.py"]))

    def test_validated_pytest_checks_compare_cases_without_changing_the_frozen_command(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(FAKE_PYTEST)
        command = [sys.executable, "-B", "bin/pytest", "tests/check_core.py"]
        self.manifest["checks"].append({"name": "core-pytest", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                                        "argv": command})
        self.commit("a pytest runner")
        baseline = self.baseline()
        original = json.loads(Path(baseline["original_baseline_path"]).read_text())
        frozen = next(check for check in original["checks"] if check["name"] == "core-pytest")
        result = next(item for item in original["results"] if item["name"] == "core-pytest")
        self.assertEqual((frozen["argv"], result["case_status"]),
                         (command, {"tests.check_core::doubles": "passed", "tests.check_core::zero": "passed"}))
        (self.root / "core.py").write_text("def run(value):\n    return value + value\n")  # same behavior
        check = next(item for item in scoped.verify_capability_scope(self.root, baseline["baseline_path"],
                                                                      allow_execution=True)["checks"]
                     if item["name"] == "core-pytest")
        self.assertEqual((check["status"], check["current"]["case_status"]["tests.check_core::zero"]), ("passed", "passed"))

    def test_pytest_checks_compare_cases_without_validity(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(
            "import sys, core\nreport = next((a[11:] for a in sys.argv if a.startswith('--junitxml=')), None)\n"
            "if report:\n    open(report, 'w').write('<testsuite><testcase classname=\"t\" name=\"x\">%s</testcase>"
            "</testsuite>' % ('<skipped/>' if hasattr(core, 'SKIP') else ''))\n")
        self.manifest["checks"].append({"name": "core-pytest", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                                        "argv": [sys.executable, "-B", "bin/pytest"]})
        self.commit("a pytest runner")
        baseline = self.baseline(None)
        (self.root / "core.py").write_text("SKIP = True\n\ndef run(value):\n    return value * 2\n")
        check = next(item for item in scoped.verify_capability_scope(self.root, baseline["baseline_path"],
                                                                      allow_execution=True)["checks"]
                     if item["name"] == "core-pytest")
        self.assertEqual((check["status"], check.get("reason")), ("regressed", "baseline_cases_not_executed"))

    def test_original_tests_are_checked_against_the_upstream_commit_by_default(self):
        self.assertIsNone(validity.upstream_base(self.root))  # no upstream branch, no origin
        upstream = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        for argv in (["branch", "upstream"], ["branch", "--set-upstream-to=upstream", "main"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        (self.root / "tests/check_core.py").write_text(CASES.replace("run(0) == 0", "run(0) == run(0)"))
        self.commit("weaken a test on the branch")
        validity_record = self.baseline()["validity"]
        self.assertEqual(validity_record["policy"]["provenance_ref"], upstream)
        self.assertEqual((validity_record["checks"]["core-cases"]["provenance"],
                          validity_record["checks"]["core-cases"]["changed_files"]), ("unknown", ["tests/check_core.py"]))

    def test_a_deleted_shared_conftest_or_test_file_is_a_change(self):
        (self.root / "tests/conftest.py").write_text("import pytest\n")
        self.manifest["checks"][0]["inputs"] = ["tests"]
        upstream = self.commit("shared conftest")
        (self.root / "tests/conftest.py").unlink()
        (self.root / "tests/check_extra.py").unlink()
        self.manifest["checks"] = self.manifest["checks"][:2]
        self.manifest["checks"].append({"name": "extra-weak", "capabilities": ["extra"],
                                        "argv": [sys.executable, "-B", "-c", "import extra"]})
        self.commit("delete the conftest and a test file")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["changed_files"]),
                         ("unknown", ["tests/check_extra.py", "tests/conftest.py"]))

    def test_a_directory_input_is_compared_file_by_file(self):
        self.manifest["checks"][0]["inputs"] = ["tests"]
        upstream = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        (self.root / "tests/check_extra.py").write_text("import extra\n")
        self.commit("edit another file of the input directory")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["changed_files"]),
                         ("unknown", ["tests/check_extra.py"]))

    def test_designed_tests_in_an_input_directory_leave_an_original_check_original(self):
        self.manifest["checks"][0]["inputs"] = ["tests"]  # core-cases names the whole test directory
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["name"] != "extra-calls"]
        (self.root / "tests/check_extra.py").unlink()  # upstream, no test file imports extra
        upstream = self.commit("upstream")
        # What test design adds: a file in nanolize's own tree under that directory, with its contract check.
        designed = "tests/nanolize_contracts/extra/test_export.py"
        (self.root / designed).parent.mkdir(parents=True)
        (self.root / designed).write_text("import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n")
        self.manifest["checks"].append({
            "name": "contract-extra-1", "capabilities": ["extra"], "role": "contract", "test_nodes": [designed],
            "inputs": [designed], "argv": [sys.executable, "-B", "-c", "import runpy; runpy.run_path(%r)" % designed]})
        self.commit("designed tests")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        # The original check's files are the upstream ones, byte for byte, and it imports what they import.
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["static_capabilities"],
                          checks["core-cases"]["mapping_warnings"]), ("original_verified", ["core"], []))
        self.assertEqual(checks["contract-extra-1"]["static_capabilities"], ["extra"])  # the designed file is its own check's
        # An original check that names the designed file itself has it like any file it names: no longer original.
        self.manifest["checks"][0]["test_nodes"] = ["tests/check_core.py", designed]
        named = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]["core-cases"]
        self.assertEqual((named["provenance"], named["changed_files"]), ("unknown", [designed]))
        del self.manifest["checks"][0]["test_nodes"]
        # The performance files of a job with performance acceptance on lie in the same tree and are no
        # file of any other check (a benchmark file is no check of the manifest at all, a count file is its
        # own count check's). Before, each was a new file of every check that names the directory:
        # one accepted benchmark took the proven role from the original checks, and their leaves lost their
        # valid tests.
        from nanolize import leaf_assignment, performance
        bench, count = "tests/nanolize_contracts/extra/bench_export.py", "tests/nanolize_contracts/extra/count_export.py"
        (self.root / bench).write_text("import extra\n\n\ndef bench_export():\n    \"\"\"Exporting 2.\"\"\"\n    extra.export(2)\n")
        (self.root / count).write_text("import extra\n\n\ndef test_once():\n    \"\"\"One call.\"\"\"\n    assert extra.export(2)\n")
        self.commit("performance files")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["static_capabilities"],
                          checks["core-cases"]["mapping_warnings"]), ("original_verified", ["core"], []))
        self.assertEqual({kind: bool(leaf_assignment.PERFORMANCE_FILE.fullmatch("tests/nanolize_contracts/extra/" + prefix + "x.py"))
                          for kind, prefix in performance.PREFIXES.items()}, {"time": True, "count": True})
        # A check that names such a file itself has it, as with a designed file.
        self.manifest["checks"][0]["test_nodes"] = ["tests/check_core.py", bench]
        named = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]["core-cases"]
        self.assertEqual((named["provenance"], named["changed_files"]), ("unknown", [bench]))
        del self.manifest["checks"][0]["test_nodes"]
        # Any other new file there, and a change to an upstream test file, is still a change.
        (self.root / "tests/nanolize_contracts/extra/helper.py").write_text("VALUE = 1\n")
        (self.root / "tests/check_core.py").write_text(CASES + "# edited after upstream\n")
        self.commit("a stray file and an edited test")
        checks = self.baseline({**POLICY, "provenance_ref": upstream})["validity"]["checks"]
        self.assertEqual((checks["core-cases"]["provenance"], checks["core-cases"]["changed_files"]),
                         ("unknown", ["tests/check_core.py", "tests/nanolize_contracts/extra/helper.py"]))

    def test_a_source_leaf_without_any_check_can_be_exempted(self):
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["capabilities"] != ["extra"]]
        with self.assertRaises(ValueError):  # without an exemption the static audit blocks
            self.baseline()
        coverage = self.baseline({**POLICY, "coverage_exemptions": [{"capability": "extra", "reason": "no harness"}]})[
            "leaf_coverage"]
        self.assertEqual((coverage["status"], coverage["exempted"]), ("ready", ["extra"]))

    def test_a_parent_whose_children_are_excluded_is_not_a_leaf(self):
        self.manifest["capabilities"].append({"id": "group", "label": "Group", "parent": "app"})
        next(node for node in self.manifest["capabilities"] if node["id"] == "extra")["parent"] = "group"
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        coverage = scoped.capture_capability_baseline(self.root, plan, allow_execution=True,
                                                      check_validation=POLICY)["leaf_coverage"]
        self.assertEqual((coverage["status"], sorted(coverage["valid_tests"])), ("ready", ["core"]))

    def test_a_portable_bundle_keeps_the_known_coverage_gaps(self):
        from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle
        baseline = self.baseline()  # extra has no valid test (see above)
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        bundle = export_verification_bundle(self.root, baseline["baseline_path"], Path(output.name) / "bundle.json")
        portable = verify_verification_bundle(self.root, bundle["bundle_path"], bundle["bundle_sha256"],
                                              environment={"PYTHONPATH": "."}, allow_execution=True)
        self.assertEqual(portable["leaf_coverage"]["missing"], ["extra"])

    def test_the_verifier_report_path_never_changes_compared_output(self):
        script = self.root / "report.py"
        script.write_text("import sys\nopen(sys.argv[1], 'w').write("
                          "'<testsuite><testcase classname=\"a\" name=\"b\"/></testsuite>')\n"
                          "print('generated xml file:', sys.argv[1])\n")
        check = legacy._checks([{"name": "r", "compare": "output",
                                 "argv": [sys.executable, "-B", str(script), "{junit_path}"]}])[0]
        first, second = legacy._run_check(self.root, check), legacy._run_check(self.root, check)
        self.assertEqual(first["stdout"], "generated xml file: {junit_path}\n")
        self.assertEqual(legacy.compare_result(check, first, second), ("passed", None))

    def test_a_checkout_that_differs_from_its_commit_is_never_knocked_out(self):
        (self.root / "extra.py").write_text("def export(value):\n    return repr(value)\n")
        matrix = self.baseline()["validity"]["matrix"]
        self.assertEqual(matrix["core-cases"]["core"], {"outcome": "not_assessed", "reason": "frozen_tree_mismatch"})

    def test_failed_cases_fail_a_check_that_exits_zero(self):
        script = self.root / "zero.py"
        script.write_text("import sys\nopen(sys.argv[1], 'w').write("
                          "'<testsuite><testcase classname=\"a\" name=\"b\"><failure/></testcase></testsuite>')\n")
        check = legacy._checks([{"name": "zero", "argv": [sys.executable, "-B", str(script), "{junit_path}"]}])[0]
        result = legacy._run_check(self.root, check)
        self.assertEqual((result["status"], result["exit_code"], result["cases"]["failed"]), ("failed", 0, 1))
        self.assertFalse(any(name.startswith("nanolize-junit-") for name in os.listdir(self.root)))


class NoPythonSourceTests(unittest.TestCase):
    """A project whose production source holds no Python file, in languages no knockout rewrites (Ruby,
    Go): its leaves have nothing a knockout could rewrite, so their checks count as they pass on the
    original. The checks are Python commands that
    read the tree, so nothing but Python is needed to run this."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "web").mkdir()
        (self.root / "lib").mkdir()
        (self.root / "web/app.rb").write_text("def twice(value)\n  value * 2\nend\n")
        (self.root / "lib/util.go").write_text("package lib\n\nfunc Once(value int) int { return value }\n")
        (self.root / ".gitignore").write_text("node_modules\n")
        reads = [sys.executable, "-B", "-c"]
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Validate leaf tests",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "web", "label": "Web", "parent": "app", "required": True, "paths": ["web/app.rb"]},
                {"id": "util", "label": "Util", "parent": "app", "paths": ["lib/util.go"]},
            ],
            "checks": [
                # It passes in the checkout alone: it needs what an install left there, which no export holds.
                {"name": "web-runs", "capabilities": ["web"], "argv": [
                    *reads, "import pathlib\nassert pathlib.Path('node_modules/dep.js').is_file(), 'no install here'\n"
                            "assert 'twice' in pathlib.Path('web/app.rb').read_text()\n"]},
                {"name": "util-output", "capabilities": ["util"], "compare": "output", "argv": [
                    *reads, "import pathlib; print('Once' in pathlib.Path('lib/util.go').read_text())"]},
            ],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules/dep.js").write_text("module.exports = 1;\n")

    def baseline(self, **policy):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        return scoped.capture_capability_baseline(self.root, plan, allow_execution=True,
                                                  check_validation={**POLICY, "max_workers": 1, **policy})

    def test_a_leaf_with_nothing_to_knock_out_needs_no_export_for_its_check_to_count(self):
        # A capability without source a knockout can rewrite has no function to replace, so no export says
        # anything of its check. Before, the check still had to pass in a pristine export of the commit
        # first: one that needs what an install left beside the source never did, and its leaf had no valid
        # test (which the default policy for unverified code then keeps out of the rewrite).
        exports, tree_runs = [], validity._tree_runs

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            exports.append((tree.name, sorted(names)))
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        for scope in ("declared", "all"):
            with patch.object(validity, "_tree_runs", recording):
                baseline = self.baseline(knockout_scope=scope)
            counts = {"outcome": "not_assessable", "reason": "no_exclusive_python_source", "nothing_to_knock_out": True}
            matrix = baseline["validity"]["matrix"]
            self.assertEqual((matrix["web-runs"]["web"], matrix["util-output"]["util"]), (counts, counts))
            self.assertFalse([names for _, names in exports if names], exports)  # no check ran in any export
            self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"web": ["web-runs"], "util": ["util-output"]})
            self.assertEqual(baseline["leaf_coverage"]["missing"], [])
            # It is said that nothing dynamic stands behind such a check.
            self.assertEqual({(issue["code"], issue.get("check")) for issue in baseline["validity"]["issues"]
                              if issue["code"] in ("leaf_knockout_not_assessable", "check_not_reproduced_in_export")},
                             {("leaf_knockout_not_assessable", "web-runs"), ("leaf_knockout_not_assessable", "util-output")})

    def test_a_heavy_check_counts_for_a_leaf_with_nothing_to_knock_out(self):
        # A check that runs longer than a knockout may is not repeated and not knocked out. For a leaf no
        # knockout can say anything of, its weight says nothing either: it counts as it passed.
        baseline = self.baseline(knockout_scope="declared", light_seconds=0)
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"web": ["web-runs"], "util": ["util-output"]})
        self.assertEqual(baseline["leaf_coverage"]["missing"], [])

    def test_a_check_that_fails_on_the_original_counts_for_nothing(self):
        shutil.rmtree(self.root / "node_modules")
        baseline = self.baseline(knockout_scope="declared")
        self.assertEqual(baseline["validity"]["matrix"]["web-runs"],
                         {"web": {"outcome": "not_assessed", "reason": "baseline_not_passed"}})
        self.assertEqual(baseline["leaf_coverage"]["missing"], ["web"])


class JobValidityTests(unittest.TestCase):
    """The behavior-repair job fixture, without re-running its own tests."""

    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def test_a_job_freezes_leaf_test_validity_with_its_baseline(self):
        with self.assertRaises(ValueError):
            self.controller(check_validation={"repetitions": 0})
        self.assertNotIn("check_validation", self.controller(check_validation=False)._config)  # turned off
        controller = self.controller(check_validation={**POLICY, "strict": False})
        result = self.wait(controller, controller.submit(self.selection(controller), "validity"))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        wrapper = json.loads(self.private(result, "baseline.json").read_text())
        validity = json.loads(Path(wrapper["original_baseline"]["path"]).read_text())["validity"]
        self.assertEqual(validity["policy"]["repetitions"], 2)
        self.assertEqual(validity["matrix"]["core-contract"]["core"]["outcome"], "killed")
        # The job's baseline knocked each check out against the leaves it declares, and no other pair.
        self.assertEqual(validity["policy"]["knockout_scope"], "declared")
        declared = {check["name"]: set(check["capabilities"]) for check in wrapper["plan"]["checks"]["retained"]}
        self.assertEqual({name: set(pairs) - declared[name] for name, pairs in validity["matrix"].items()},
                         dict.fromkeys(declared, set()))

    def test_a_job_knocks_out_the_declared_pairs_unless_its_owner_names_a_scope(self):
        # Before: a job knocked every check out against every selected leaf (12,193 pairs in one job, 141 of them
        # declared), and nothing the job decides reads the others. The stand-alone capture keeps its default.
        def scope(policy):
            return self.controller(check_validation=policy)._config["check_validation"]["knockout_scope"]
        self.assertEqual(scope({}), "declared")
        self.assertEqual(scope({**POLICY, "strict": False}), "declared")
        self.assertEqual(scope({"knockout_scope": "all"}), "all")
        self.assertEqual(scope({"knockout_scope": "declared"}), "declared")
        self.assertEqual(validate_policy({})["knockout_scope"], "all")

    def test_a_job_says_when_retained_checks_pass_only_in_the_checkout(self):
        # Such a check is a valid test of no leaf. Said in an event when the baseline is captured:
        # silently, every leaf of such checks went on to test design and nobody knew why.
        (self.root / "NOTES").write_text("a second commit\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "second")
        self.manifest["checks"].append({"name": "core-history", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c",
            "import subprocess\n"
            "count = subprocess.check_output(['git', 'rev-list', '--count', 'HEAD'], text=True).strip()\n"
            "assert int(count) > 1, 'history has ' + count + ' commit'\n"]})
        controller = self.controller(check_validation={**POLICY, "strict": False})
        result = self.wait(controller, controller.submit(self.selection(controller), "export"))
        said = [event["message"] for event in result["events"]
                if event.get("codes") == ["checks_not_reproduced_in_export"]]
        self.assertEqual(len(said), 1, result["events"])
        self.assertRegex(said[0], r"^1 of \d+ retained checks pass on the original but not in a pristine export")
        self.assertNotIn("core-history", said[0])  # events name no check; the validity issues do
        wrapper = json.loads(self.private(result, "baseline.json").read_text())
        validity = json.loads(Path(wrapper["original_baseline"]["path"]).read_text())["validity"]
        self.assertEqual([(issue["check"], issue["evidence"]) for issue in validity["issues"]
                          if issue["code"] == "check_not_reproduced_in_export"],
                         [("core-history", "AssertionError: history has 1 commit")])
        self.assertEqual(validity["matrix"]["core-contract"]["core"]["outcome"], "killed")  # the others still count

    def test_a_job_says_once_what_the_original_skipped_and_the_baseline_holds_no_issue_for_it(self):
        # A check in which some cases skip passes and counts as verified. Said in one event when the
        # baseline is captured, with counts; before, nothing added the skipped cases up or read why.
        report = ('<testsuite><testcase classname="t" name="cpu"/><testcase classname="t" name="gpu">'
                  '<skipped message="CUDA is not available"/></testcase><testcase classname="t" name="gpu2">'
                  '<skipped message="CUDA is not available"/></testcase></testsuite>')
        self.manifest["checks"].append({"name": "core-devices", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c", "import sys\nopen(sys.argv[-1], 'w').write(%r)\n" % report, "{junit_path}"]})
        controller = self.controller()
        result = self.wait(controller, controller.submit(self.selection(controller), "skips"))
        said = [event["message"] for event in result["events"] if event.get("codes") == ["unverified_on_original"]]
        self.assertEqual(len(said), 1, result["events"])
        self.assertTrue(said[0].startswith("On the original, 2 cases of 1 retained check were skipped (1 reason stated, "
                                           "the most frequent for 2 cases). "), said[0])
        self.assertNotIn("CUDA", said[0])  # an event holds counts; what a test printed stays in the record
        self.assertNotIn("core-devices", said[0])
        wrapper = json.loads(self.private(result, "baseline.json").read_text())
        original = json.loads(Path(wrapper["original_baseline"]["path"]).read_text())
        observed = next(item for item in original["results"] if item["name"] == "core-devices")
        self.assertEqual((observed["status"], observed["case_skips"]),
                         ("passed", [{"reason": "CUDA is not available", "cases": 2}]))
        # A warning: an entry among the baseline's issues would make the baseline unverified, and the delivery with it.
        self.assertEqual(original["issues"], [])
        self.assertEqual(result["result"]["verification_status"], "checks_passed", result)

    def test_the_event_counts_skipped_cases_and_checks_that_failed_for_a_missing_module(self):
        from types import SimpleNamespace
        from nanolize import execution
        from nanolize.job_tools import freeze
        missing = {"type": "ModuleNotFoundError", "origin": "test", "missing": "torch"}
        results = [
            {"name": "a", "status": "passed", "cases": {"passed": 3, "skipped": 4, "executed": 3},
             "case_skips": [{"reason": "CUDA is not available", "cases": 3}]},  # one case states no reason
            {"name": "b", "status": "passed", "cases": {"passed": 1, "skipped": 2, "executed": 1},
             "case_skips": [{"reason": "CUDA is not available", "cases": 1}, {"reason": "needs a display", "cases": 1}]},
            {"name": "c", "status": "passed", "cases": {"passed": 5, "skipped": 0, "executed": 5}},
            {"name": "d", "status": "failed", "cases": {"passed": 0, "errors": 2, "skipped": 0, "executed": 2},
             "case_errors": {"t::x": missing, "t::y": {"type": "ImportError", "origin": "test", "missing": "pkg._ext.fast"},
                             "t::z": {"type": "AssertionError", "origin": "test"}}},
            {"name": "e", "status": "failed", "output_errors": [missing]},  # no case report: what its output said
            {"name": "f", "status": "failed", "output_errors": [{"type": "ValueError", "origin": "candidate"}]},
            {"name": "g", "status": "not_run", "reason": "retired_capability", "cases": {"skipped": 9}},
            None]
        said, ctx = [], SimpleNamespace(job_dir=Path("/unused"), config={})
        baseline = {"original_baseline_path": "/unused/baseline.json", "issues": []}
        with patch.object(execution.checks_api, "_load_baseline", return_value={"results": results}), \
                patch.object(execution, "_event", lambda job, phase, message, **more: said.append((phase, message, more))):
            self.assertEqual(freeze.unverified_on_original(baseline),
                             {"skipped": {"cases": 6, "checks": 2, "reasons": 2, "most": 4},
                              "missing_module": {"checks": 2, "cases": 2, "modules": 2}})
            freeze._say_unverified_on_original(ctx, baseline)
        (phase, told, more), = said
        self.assertEqual((phase, more), ("baseline", {"event_codes": ["unverified_on_original"]}))
        self.assertTrue(told.startswith(
            "On the original, 6 cases of 2 retained checks were skipped (2 different reasons stated, the most frequent "
            "for 4 cases) and 2 retained checks failed where a module could not be imported (2 cases, 2 modules named). "),
            told)
        self.assertIn("no issue of the baseline", told)
        for text in ("torch", "pkg._ext", "CUDA", "display"):  # none of what the project printed
            self.assertNotIn(text, told)
        self.assertEqual(baseline["issues"], [])  # the event adds nothing to the baseline it reads
        # One half alone is said alone; a baseline with neither, or one that cannot be read, says nothing.
        said.clear()
        with patch.object(execution, "_event", lambda job, phase, message, **more: said.append(message)):
            with patch.object(execution.checks_api, "_load_baseline", return_value={"results": results[4:5]}):
                freeze._say_unverified_on_original(ctx, baseline)
            with patch.object(execution.checks_api, "_load_baseline", return_value={"results": [
                    {"name": "a", "status": "passed", "cases": {"passed": 1, "skipped": 1, "executed": 1}}]}):
                freeze._say_unverified_on_original(ctx, baseline)
            with patch.object(execution.checks_api, "_load_baseline", return_value={"results": [results[2], results[5]]}):
                freeze._say_unverified_on_original(ctx, baseline)
            freeze._say_unverified_on_original(ctx, {})
        self.assertEqual([text.split(". ")[0] for text in said], [
            "On the original, 1 retained check failed where a module could not be imported (0 cases, 1 module named)",
            "On the original, 1 case of 1 retained check was skipped (no reason stated)"])
        # A test module skipped as a whole is one case of its report: the event says how many of the cases are such.
        said.clear()
        for modules in (1, 2):
            whole = {"name": "a", "status": "passed", "cases": {"passed": 1, "skipped": 3, "executed": 1},
                     "case_skips": [{"reason": "could not import 'torch'", "cases": 3, "modules": modules}]}
            with patch.object(execution.checks_api, "_load_baseline", return_value={"results": [whole]}), \
                    patch.object(execution, "_event", lambda job, phase, message, **more: said.append(message)):
                self.assertEqual(freeze.unverified_on_original(baseline)["skipped"],
                                 {"cases": 3, "checks": 1, "reasons": 1, "most": 3, "modules": modules})
                freeze._say_unverified_on_original(ctx, baseline)
        start = "On the original, 3 cases of 1 retained check were skipped (1 reason stated, the most frequent for 3 cases); "
        self.assertEqual([text.split(". ")[0] for text in said], [
            start + "1 of these cases is a whole test module skipped at collection, counted as one case whatever number "
            "of tests a module holds",
            start + "2 of these cases are whole test modules skipped at collection, counted as one case each whatever "
            "number of tests a module holds"])

    def test_a_strict_policy_stops_the_job_before_authoring_when_a_leaf_has_no_valid_test(self):
        self.manifest["checks"].append({"name": "extra-import", "capabilities": ["extra"],
                                        "argv": [sys.executable, "-B", "-c", "import extra"]})
        # Where an author would write the leaf with no valid test: the owner's policy rewrite. Under the
        # default the job keeps such a leaf as the original's before its seal, and a strict policy has nothing
        # to stop for (tests/test_untested_settle.py).
        self.manifest["untested_capabilities"] = "rewrite"
        controller = self.controller(check_validation=POLICY)
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "strict"))
        self.assertEqual(result["status"], "failed", result)
        self.assertIn("Selected leaves have no valid test: extra", self.private(result, "failure.json").read_text())
        self.assertFalse(self.private(result, "runner-entered").exists())
        readiness = json.loads(self.private(result, "execution-readiness.json").read_text())
        self.assertEqual(readiness["leaf_coverage"]["missing"], ["extra"])


if __name__ == "__main__":
    unittest.main()
