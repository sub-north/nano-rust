# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jest's own report of a run (``jest --json --outputFile=<path>``) read as a check's case report,
where a JUnit file is read: a Jest check has cases without a package installed for it."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from nanolize import case_reports, execution_readiness, leaf_test_validity
from nanolize.leaf_test_validity import parse_junit

# What Jest 30.2.0 wrote for a small project (tests/jest_report.json: stacks cut after three frames, the
# tree's place written {root}): one file of passing, failing, skipped and unfinished tests, a TypeScript
# file, and a file that does not load.
REPORT = (Path(__file__).parent / "jest_report.json").read_text(encoding="utf-8")
CALC = ("function add(a, b) { return a + b; }\n"
        "function div(a, b) { if (b === 0) throw new RangeError(\"division by zero\"); return a / b; }\n"
        "function broken(value) { return value.missing.deeper; }\n"
        "module.exports = { add, div, broken };\n")
TESTS = (
        "const { add, div, broken } = require('../src/calc');\n"
        "describe('calc', () => {\n"
        "  describe('add', () => {\n"
        "    it('adds two numbers', () => { expect(add(1, 2)).toBe(3); });\n"
        "    it('is wrong on purpose', () => { expect(add(1, 1)).toBe(3); });\n"
        "    it.skip('is skipped', () => { expect(1).toBe(2); });\n"
        "    it.todo('is left to do');\n"
        '  });\n'
        "  it('raises in the candidate', () => { broken({}); });\n"
        "  it('raises a range error', () => { div(1, 0); });\n"
        "  it('compares objects', () => { expect({ a: 1, b: [1, 2] }).toEqual({ a: 2, b: [1, 3] }); });\n"
        "  it.each([[1, 1, 2], [2, 2, 5]])('adds %i and %i', (a, b, sum) => { expect(add(a, b)).toBe(sum); });\n"
        '});\n'
        "test('at the top', () => { expect(true).toBe(true); });\n"
)


class JestReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "tree"
        (self.root / "src").mkdir(parents=True)
        (self.root / "test").mkdir()
        for name in ("test/absent.test.js", "test/typed.test.ts"):
            (self.root / name).write_text("// a test file of the tree\n")
        (self.root / "test/calc.test.js").write_text(TESTS)
        (self.root / "src/calc.js").write_text(CALC)     # the source the report's stacks name by line
        self.path = self.root.parent / "cases.xml"   # the name a run's report has, whatever its format

    def write(self, report, root=None, runner=None):
        text = report if isinstance(report, str) else json.dumps(report)
        self.path.write_text(text.replace("{root}", str(self.root if root is None else root)), encoding="utf-8")
        return parse_junit(self.path, root=self.root, runner=runner)

    def test_a_property_test_that_jest_names_with_its_seed_is_one_case_in_every_run(self):
        # The fast-check plug-in of Jest names a property test as the one of vitest does, and Jest's report
        # keeps the name: the same rule as for a JUnit report of vitest (case_reports.unseeded).
        def run(*titles):
            return self.write({"testResults": [{"name": "{root}/test/calc.test.js", "status": "passed", "assertionResults": [
                {"ancestorTitles": ["calc"], "title": title, "status": "passed"} for title in titles]}]})["case_status"]
        once = run("adds (with seed=193545332)", "is plain")
        self.assertEqual(once, run("adds (with seed=-1087122677)", "is plain"))
        self.assertEqual(once, {"test/calc.test.js::calc > adds": "passed", "test/calc.test.js::calc > is plain": "passed"})
        # Two cases that would fall on one name keep theirs, and a seed that is not the name's end stays.
        self.assertEqual(sorted(run("adds (with seed=1)", "adds (with seed=2)", "adds", "subtracts (with seed=4) twice")),
                         ["test/calc.test.js::calc > adds", "test/calc.test.js::calc > adds (with seed=1)",
                          "test/calc.test.js::calc > adds (with seed=2)", "test/calc.test.js::calc > subtracts (with seed=4) twice"])

    def test_the_real_report_gives_each_test_as_a_case_of_its_file(self):
        found = self.write(REPORT)
        self.assertEqual(found["case_evidence"], "available")
        self.assertEqual(found["case_status"], {
            "test/typed.test.ts::typed adds": "passed",
            "test/calc.test.js::calc > add > adds two numbers": "passed",
            "test/calc.test.js::calc > add > is wrong on purpose": "failed",
            "test/calc.test.js::calc > add > is skipped": "skipped",          # it.skip
            "test/calc.test.js::calc > add > is left to do": "skipped",       # it.todo: it did not run
            "test/calc.test.js::calc > raises in the candidate": "failed",
            "test/calc.test.js::calc > raises a range error": "failed",
            "test/calc.test.js::calc > compares objects": "failed",
            "test/calc.test.js::calc > adds 1 and 1": "passed",
            "test/calc.test.js::calc > adds 2 and 2": "failed",
            "test/calc.test.js::at the top": "passed",
            # A file that does not load has no test in the report: it is one case, and an error.
            "test/absent.test.js::test file": "errors"})
        self.assertEqual(found["cases"], {"passed": 4, "failed": 5, "errors": 1, "skipped": 2, "executed": 10})
        # What an author may see of a failure: the type, whose code raised it, the place in its own code.
        self.assertEqual(found["case_errors"], {
            "test/calc.test.js::calc > add > is wrong on purpose": {"type": "AssertionError", "origin": "verifier"},
            "test/calc.test.js::calc > raises in the candidate": {"type": "TypeError", "origin": "candidate", "where": "src/calc.js:3"},
            "test/calc.test.js::calc > raises a range error": {"type": "RangeError", "origin": "candidate", "where": "src/calc.js:2 in div"},
            "test/calc.test.js::calc > compares objects": {"type": "AssertionError", "origin": "verifier"},
            "test/calc.test.js::calc > adds 2 and 2": {"type": "AssertionError", "origin": "verifier"}})
        self.assertEqual(sorted(found), ["case_errors", "case_evidence", "case_status", "cases"])  # no message, no value
        # Where the check's own command asks for Jest's report, what a repair may be told of them is kept beside
        # that (assertion_feedback.of_jest): what Jest's own matcher compared, as its line and the two values,
        # and the message of an error with the source file of the tree that raised it. Before: neither.
        # Nothing else of a message is kept: none of Jest's headings, no line of a stack.
        found = self.write(REPORT, runner="jest")
        self.assertEqual(found["case_assertions"], {
            "test/calc.test.js::calc > add > is wrong on purpose": ["expect(received).toBe(expected)", "- 3", "+ 2"],
            "test/calc.test.js::calc > compares objects": ["expect(received).toEqual(expected)", '-   "a": 2,', '+   "a": 1,',
                                                           "-     3,", "+     2,"],
            "test/calc.test.js::calc > adds 2 and 2": ["expect(received).toBe(expected)", "- 5", "+ 4"]})
        self.assertEqual(found["case_messages"], {
            "test/calc.test.js::calc > raises in the candidate": {
                "from": "src/calc.js", "lines": ["TypeError: Cannot read properties of undefined (reading 'deeper')"]},
            "test/calc.test.js::calc > raises a range error": {"from": "src/calc.js", "lines": ["RangeError: division by zero"]}})
        # And what Jest says of the test file that does not load: the module it could not find, and who asked.
        self.assertEqual(found["case_modules"], {
            "test/absent.test.js::test file": {"module": "../src/gone", "from": "test/absent.test.js", "written": False}})
        self.assertEqual(sorted(found), ["case_assertions", "case_errors", "case_evidence", "case_messages", "case_modules",
                                         "case_status", "cases"])
        self.assertNotIn("Expected", json.dumps(found))
        kept = [line for said in (*found["case_assertions"].values(),
                                  *(record["lines"] for record in found["case_messages"].values())) for line in said]
        self.assertFalse([line for line in kept if line.lstrip().startswith("at ") or ".js:" in line])  # no frame of a stack

    def test_a_case_is_called_the_same_wherever_the_tree_stands(self):
        first = self.write(REPORT)["case_status"]
        other = self.root.parent / "candidate"
        os.rename(self.root, other)
        self.root = other
        self.assertEqual(self.write(REPORT)["case_status"], first)
        # A file the report names outside the tree, and a report read without a tree: the file's own name.
        outside = self.write(REPORT, root="/elsewhere/copy")["case_status"]
        self.assertIn("calc.test.js::at the top", outside)
        self.assertIn("calc.test.js::at the top", parse_junit(self.path)["case_status"])
        # A path the report writes from the tree already stays as it is.
        relative = self.write({"testResults": [{"name": "packages/a/x.test.js", "status": "passed", "assertionResults": [
            {"ancestorTitles": [], "title": "one", "status": "passed"}]}]})
        self.assertEqual(relative["case_status"], {"packages/a/x.test.js::one": "passed"})

    def test_a_test_named_twice_keeps_its_worst_outcome_and_an_unknown_status_is_an_error(self):
        def results(*statuses):
            return {"testResults": [{"name": "{root}/test/calc.test.js", "status": "failed", "assertionResults": [
                {"ancestorTitles": ["group"], "title": "same", "status": status, "failureMessages": []} for status in statuses]}]}
        self.assertEqual(self.write(results("passed", "failed", "passed"))["case_status"], {"test/calc.test.js::group > same": "failed"})
        self.assertEqual(self.write(results("failed", "pending"))["case_status"], {"test/calc.test.js::group > same": "failed"})
        self.assertEqual(self.write(results("no such word"))["case_status"], {"test/calc.test.js::group > same": "errors"})
        # A file whose afterAll raised (Jest 30.2.0: the file is failed, its test passed, its message is
        # "Test suite failed to run"): one case more, an error. Before, the report read as all passed.
        after = self.write({"testResults": [{"name": "{root}/test/calc.test.js", "status": "failed",
                                             "message": "\n\n  \u25cf Test suite failed to run\n\n    cleanup broke\n",
                                             "assertionResults": [{"ancestorTitles": ["g"], "title": "ok", "status": "passed",
                                                                   "failureMessages": []}]}]})
        self.assertEqual(after["case_status"], {"test/calc.test.js::g > ok": "passed", "test/calc.test.js::test file": "errors"})
        self.assertEqual(after["cases"], {"passed": 1, "failed": 0, "errors": 1, "skipped": 0, "executed": 2})
        # A file with a test that failed says so by that test: no case more (a beforeAll that raised fails its tests).
        self.assertEqual(self.write(results("failed", "passed"))["case_status"], {"test/calc.test.js::group > same": "failed"})
        # A file whose tests all ran is no case of its own, and neither is a file without tests that passed.
        empty = self.write({"testResults": [{"name": "{root}/test/calc.test.js", "status": "passed", "assertionResults": []}]})
        self.assertEqual((empty["case_evidence"], empty["case_status"]), ("available", {}))

    def test_a_file_that_is_no_such_report_or_passes_a_bound_gives_no_cases_and_says_why(self):
        for text in ('{"testResults": "none"}', '{"testResults": [{"name": "", "assertionResults": []}]}', '{"numTotalTests": 3}',
                     '{"testResults": [{"name": "a.test.js", "assertionResults": [{"title": "", "ancestorTitles": []}]}]}',
                     '{"testResults": [{"name": "a.test.js", "assertionResults": [{"title": "t", "ancestorTitles": [1]}]}]}',
                     '{"testResults": [1]}', '{"testResults": [', "{not json"):
            with self.subTest(text=text):
                self.assertEqual(self.write(text), {"case_evidence": "unavailable", "case_evidence_reason": leaf_test_validity.INVALID_REPORT})
        many = {"testResults": [{"name": "a.test.js", "status": "passed", "assertionResults": [
            {"ancestorTitles": [], "title": "t%d" % number, "status": "passed"} for number in range(5)]}]}
        with unittest.mock.patch.object(leaf_test_validity, "MAX_CASES", 4):
            self.assertEqual(self.write(many)["case_evidence_reason"], leaf_test_validity.TOO_MANY_CASES)
        with unittest.mock.patch.object(leaf_test_validity, "MAX_CASE_BYTES", 30):
            self.assertEqual(self.write(many)["case_evidence_reason"], leaf_test_validity.IDENTITIES_TOO_LARGE)
        with unittest.mock.patch.object(leaf_test_validity, "MAX_JUNIT_BYTES", 40):
            self.assertEqual(self.write(many)["case_evidence_reason"], leaf_test_validity.REPORT_TOO_LARGE)
        # Not through a link, as a JUnit file is not.
        self.write(many)
        link = self.path.with_name("link.json")
        link.symlink_to(self.path)
        self.assertIsNone(case_reports.read_file(link))
        self.assertEqual(parse_junit(link)["case_evidence"], "unavailable")

    def test_only_the_beginning_of_a_report_is_read_to_tell_its_format(self):
        asked, real = [], os.fdopen

        class Counted:
            def __init__(self, stream, fails_at=None):
                self.stream, self.fails_at = stream, fails_at

            def __enter__(self):
                return self

            def __exit__(self, *error):
                self.stream.close()

            def __getattr__(self, name):
                return getattr(self.stream, name)

            def read(self, size=-1):
                asked.append(size)
                if self.fails_at is not None and len(asked) >= self.fails_at:
                    raise OSError("the file could not be read")
                return self.stream.read(size)
        junit = "<testsuites>" + '<testcase classname="a" name="t"/>' * 20000 + "</testsuites>"   # 700 KiB
        self.path.write_text(junit)
        with unittest.mock.patch.object(case_reports.os, "fdopen", lambda descriptor, mode: Counted(real(descriptor, mode))):
            self.assertIsNone(case_reports.read_file(self.path))
        self.assertEqual(asked, [512])          # before, the whole file was read to look at its first byte
        self.assertEqual(parse_junit(self.path)["cases"]["passed"], 1)
        # A report that cannot be read is no report, as it was: at its beginning, and after it was told to be Jest's.
        for report, fails_at in ((junit, 1), ('{"testResults": []}' + " " * 2000, 1), ('{"testResults": []}' + " " * 2000, 2)):
            self.path.write_text(report)
            asked.clear()
            with unittest.mock.patch.object(case_reports.os, "fdopen",
                                            lambda descriptor, mode: Counted(real(descriptor, mode), fails_at)):
                self.assertEqual(parse_junit(self.path), {"case_evidence": "unavailable",
                                                          "case_evidence_reason": leaf_test_validity.INVALID_REPORT})

    def test_a_junit_file_is_read_as_it_was(self):
        junit = ('<testsuites><testsuite name="vitest"><testcase classname="test/a.test.ts" name="group &gt; one"/>'
                 '<testcase classname="test/a.test.ts" name="two"><failure message="expected 1 to be 2" type="AssertionError">'
                 'AssertionError: expected 1 to be 2</failure></testcase></testsuite></testsuites>')
        self.path.write_text(junit)
        self.assertIsNone(case_reports.read_file(self.path))
        self.assertEqual(parse_junit(self.path)["case_status"], {"test/a.test.ts::group > one": "passed", "test/a.test.ts::two": "failed"})
        for text in ("", "   ", "[1, 2]", "not a report"):
            self.path.write_text(text)
            self.assertIsNone(case_reports.read_file(self.path))
            self.assertEqual(parse_junit(self.path)["case_evidence_reason"], leaf_test_validity.INVALID_REPORT)
        self.assertIsNone(case_reports.read_file(self.path.with_name("absent.xml")))
        # A directory where the report should be: no report, and nothing raised (before, the reader raised
        # there, and so did parse_junit, which had called such a report invalid).
        folder = self.path.with_name("folder")
        folder.mkdir()
        self.assertIsNone(case_reports.read_file(folder))
        self.assertEqual(parse_junit(folder)["case_evidence_reason"], leaf_test_validity.INVALID_REPORT)

    def test_a_jest_check_that_names_the_report_counts_as_one_with_cases(self):
        check = {"name": "jest", "argv": ["node", "node_modules/jest/bin/jest.js", "--ci", "--json", "--outputFile={junit_path}"]}
        self.assertTrue(execution_readiness._reports_cases(check))
        self.assertFalse(execution_readiness._reports_cases({**check, "argv": check["argv"][:3]}))


if __name__ == "__main__":
    unittest.main()
