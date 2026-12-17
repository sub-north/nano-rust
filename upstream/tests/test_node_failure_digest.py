# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed Node test tells an author: the type of the error, whose it is and where in the
candidate's own code, read from a Node stack or vitest's by the rules a Python traceback is held to."""

from __future__ import annotations

import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from nanolize import failure_digest as fd

CALC = '''export function add(a: number, b: number): number { return a + b }
export function div(a: number, b: number): number {
  if (b === 0) throw new RangeError("division by zero")
  return a / b
}
export const broken = (value: any): number => value.missing.length
export class Stack {
  push(item: number) { throw new ValidationError("full") }
}
class ValidationError extends Error {}
'''
FILES = {
    "src/calc.ts": CALC, "src/load.mjs": "export function load(name) {\n  return validate(name)\n}\n",
    "src/types.d.ts": "export declare function add(a: number, b: number): number\n",
    "src/calc.spec.ts": "import { it } from 'vitest'\nit('x', () => {})\n",
    "tests/calc.test.ts": "import { expect, it } from 'vitest'\n" + "it('x', () => {})\n" * 8,
    "vitest.config.ts": "export default {}\n" * 4, "package.json": "{}\n",
}
# vitest's own report of three failed tests, as it prints them (and as its case report holds each).
ASSERTION = """AssertionError: expected 3 to be 4 // Object.is equality

- Expected
+ Received

- 4
+ 3

 ❯ tests/calc.test.ts:5:48
      3| describe("calc", () => {
      5|   it("adds wrongly", () => { expect(add(1, 2)).toBe(4) })
       |                                                ^
"""
RAISED = """RangeError: division by zero
 ❯ Module.div src/calc.ts:3:22
      2| export function div(a: number, b: number): number {
      3|   if (b === 0) throw new RangeError("division by zero")
       |                      ^
 ❯ tests/calc.test.ts:6:40
"""
MEMBER = """TypeError: Cannot read properties of undefined (reading 'length')
 ❯ Module.broken src/calc.ts:6:67
 ❯ tests/calc.test.ts:7:47
"""


class NodeFailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name).resolve() / "tree"
        for name, text in FILES.items():
            (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / name).write_text(text)
        for arguments in (["init", "-q"], ["add", "--all"],
                          ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Files"]):
            subprocess.run(["git", *arguments], cwd=cls.root, check=True, capture_output=True)
        cls.started = time.time() + 60  # the check started after the files were made

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def describe(self, message, text, declared=None, **more):
        return fd.describe(message, text, self.root, declared, started=self.started, **more)

    def test_a_failed_vitest_case_says_the_type_whose_error_it_is_and_where_in_the_candidate(self):
        # Before: {"type": "Exception", "origin": "other"} for each of them, and no place.
        self.assertEqual(self.describe("division by zero", RAISED, "RangeError"),
                         {"type": "RangeError", "origin": "candidate", "where": "src/calc.ts:3 in div"})
        self.assertEqual(self.describe("Cannot read properties of undefined (reading 'length')", MEMBER, "TypeError"),
                         {"type": "TypeError", "origin": "candidate", "where": "src/calc.ts:6 in broken"})
        # An assertion that failed in the test itself is the verifier's, and has no place to tell.
        self.assertEqual(self.describe("expected 3 to be 4 // Object.is equality", ASSERTION, "AssertionError"),
                         {"type": "AssertionError", "origin": "verifier"})

    def test_a_node_stack_is_read_from_its_raising_frame_with_the_code_after_the_name_left_out(self):
        root = str(self.root)
        text = ("TypeError [ERR_INVALID_ARG_TYPE]: The \"path\" argument must be of type string\n"
                "    at validate (node:internal/validators:162:11)\n"
                "    at load (file://%s/src/load.mjs:2:10)\n"
                "    at async TestContext.<anonymous> (file://%s/tests/calc.test.ts:5:3)\n"
                "    at Array.map (<anonymous>)\n" % (root, root))
        # Raised in the runtime's own code, which the candidate called: its own code is where to look.
        self.assertEqual(self.describe(text.splitlines()[0], text),
                         {"type": "TypeError", "origin": "library", "where": "src/load.mjs:2 in load"})
        # The Node test runner wraps what a test raised and declares a kind of its own: the cause is the type.
        wrapped = ("Error [ERR_TEST_FAILURE]: Expected values to be strictly equal:\n\n2 !== 3\n\n"
                   "    at new Promise (<anonymous>) {\n  code: 'ERR_TEST_FAILURE',\n"
                   "  cause: AssertionError [ERR_ASSERTION]: Expected values to be strictly equal:\n"
                   "      at TestContext.<anonymous> (file://%s/tests/calc.test.ts:4:54)\n"
                   "      at Test.runInAsyncScope (node:async_hooks:206:9)\n" % root)
        self.assertEqual(self.describe("Expected values to be strictly equal:2 !== 3", wrapped, "testCodeFailure"),
                         {"type": "AssertionError", "origin": "verifier"})
        # A method of a class the file declares, called with `new` in between.
        method = "ValidationError: full\n    at Stack.push (%s/src/calc.ts:8:30)\n    at new Stack (%s/src/calc.ts:7:1)\n" % (root, root)
        self.assertEqual(self.describe("ValidationError: full", method),
                         {"type": "Exception", "origin": "candidate", "where": "src/calc.ts:8 in push"})

    def test_the_type_is_one_of_a_closed_list_of_names(self):
        frame = " ❯ Module.div src/calc.ts:3:22\n"
        for stated, expected in (("RangeError", "RangeError"), ("URIError", "URIError"), ("SyntaxError", "SyntaxError"),
                                 ("ReferenceError", "ReferenceError"), ("Error", "Exception"), ("ValidationError", "Exception"),
                                 ("HttpException", "Exception"), ("my.pkg.CustomError", "Exception")):
            with self.subTest(stated=stated):
                self.assertEqual(self.describe(stated + ": anything a test or a candidate wrote", frame)["type"], expected)
        # What states no error is no error; a word a text wrote further down is no type of its own making.
        self.assertIsNone(self.describe("something went wrong", frame))
        self.assertIsNone(self.describe("Note: see below", "Note: see below\n" + frame))
        self.assertEqual(self.describe("ValidationError: x", "ValidationError: x\n  cause: SecretValue_42: y\n" + frame)["type"],
                         "Exception")

    def test_a_frame_is_the_candidates_only_under_the_rules_a_python_frame_is_held_to(self):
        def where(frames, **more):
            error = self.describe("RangeError: x", "RangeError: x\n" + frames, **more)
            return error["origin"], error.get("where")
        self.assertEqual(where(" ❯ Module.div src/calc.ts:3:22\n"), ("candidate", "src/calc.ts:3 in div"))
        for frames, expected in (
                (" ❯ Module.div src/calc.ts:999:1\n", ("other", None)),            # no line of that file
                (" ❯ Module.secret_name src/calc.ts:3:22\n", ("candidate", "src/calc.ts:3")),  # no name the file declares
                (" ❯ src/calc.ts:3:22\n", ("candidate", "src/calc.ts:3")),          # a frame without a name
                (" ❯ Module.add src/types.d.ts:1:1\n", ("other", None)),            # a declaration file: nothing of it runs
                (" ❯ src/calc.spec.ts:2:1\n", ("verifier", None)),                  # a test by its name
                (" ❯ vitest.config.ts:2:1\n", ("verifier", None)),                  # the test runner's configuration
                (" ❯ node_modules/lib/index.js:1:1\n", ("other", None)),            # an installed package
                (" ❯ ../outside/calc.ts:3:1\n", ("other", None)),
                (" ❯ src/missing.ts:1:1\n", ("other", None)),
                ("    at div (/elsewhere/src/calc.ts:3:22)\n", ("other", None)),    # another tree's file of that name
                # Raised in an installed package that the candidate called: the candidate's frame is the place.
                (" ❯ node_modules/lib/index.js:1:1\n ❯ Module.div src/calc.ts:3:22\n ❯ tests/calc.test.ts:6:40\n",
                 ("library", "src/calc.ts:3 in div"))):
            with self.subTest(frames=frames):
                self.assertEqual(where(frames), expected)
        # A file that is not as the caller listed it before the check ran is no place in the candidate.
        self.assertEqual(where(" ❯ Module.div src/calc.ts:3:22\n", tracked={"src/calc.ts": "0" * 64}), ("other", None))
        self.assertEqual(where(" ❯ Module.div src/calc.ts:3:22\n", tracked=["src/other.ts"]), ("other", None))
        (self.root / "src" / "made.ts").write_text("export function made() { throw new RangeError('x') }\n")
        try:  # a file the check made: in the tree, and no part of the commit
            self.assertEqual(where(" ❯ Module.made src/made.ts:1:1\n"), ("other", None))
        finally:
            (self.root / "src" / "made.ts").unlink()

    def test_nothing_a_test_wrote_reaches_the_record(self):
        secret = "expected 'the-fixture-password' to equal 'hunter2'"
        text = ("AssertionError: " + secret + "\n\n- Expected\n+ Received\n\n- hunter2\n+ the-fixture-password\n\n"
                " ❯ Module.div src/calc.ts:3:22\n      3|   const password = 'hunter2'\n ❯ tests/calc.test.ts:6:40\n")
        error = self.describe(secret, text, "AssertionError")
        self.assertEqual(error, {"type": "AssertionError", "origin": "candidate", "where": "src/calc.ts:3 in div"})
        self.assertEqual(set(error), {"type", "origin", "where"})
        # Python's own sentences are not read out of a Node failure, whatever its message says.
        for message in ("TypeError: object of type 'NoneType' has no len()", "ImportError: No module named 'secret_module'",
                        "AttributeError: module 'secret' has no attribute 'value'", "FileNotFoundError: [Errno 2] No such file: 'data/secret.json'"):
            with self.subTest(message=message):
                self.assertEqual(set(self.describe(message, message + "\n ❯ Module.div src/calc.ts:3:22\n")),
                                 {"type", "origin", "where"})

    def test_a_python_traceback_is_read_as_before_also_beside_a_line_that_looks_like_a_node_frame(self):
        (self.root / "pkg").mkdir(exist_ok=True)
        (self.root / "pkg" / "core.py").write_text("def run():\n    raise KeyError('x')\n")
        subprocess.run(["git", "add", "--all"], cwd=self.root, check=True, capture_output=True)
        text = ('Traceback (most recent call last):\n  File "%s/pkg/core.py", line 2, in run\n    raise KeyError("x")\n'
                " ❯ Module.div src/calc.ts:3:22\n" % self.root)
        self.assertEqual(self.describe("KeyError: 'x'", text), {"type": "KeyError", "origin": "candidate", "where": "pkg/core.py:2 in run"})
        self.assertEqual(self.describe("RangeError: x", text)["type"], "Exception")  # no Node failure: Python's words

    def test_a_case_report_of_vitest_gives_each_failed_case_its_error(self):
        from nanolize.leaf_test_validity import parse_junit
        report = self.root.parent / "report.xml"
        report.write_text(
            '<?xml version="1.0" encoding="UTF-8" ?>\n<testsuites name="vitest tests" tests="3" failures="2">\n'
            '<testsuite name="tests/calc.test.ts" tests="3" failures="2">\n'
            '<testcase classname="tests/calc.test.ts" name="calc &gt; adds" time="0.001"></testcase>\n'
            '<testcase classname="tests/calc.test.ts" name="calc &gt; adds wrongly" time="0.004">\n'
            '<failure message="expected 3 to be 4 // Object.is equality" type="AssertionError">\n'
            + ASSERTION.replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;") + '</failure>\n</testcase>\n'
            '<testcase classname="tests/calc.test.ts" name="calc &gt; divides by zero" time="0.001">\n'
            '<failure message="division by zero" type="RangeError">\n'
            + RAISED.replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;") + '</failure>\n</testcase>\n'
            '</testsuite>\n</testsuites>\n')
        read = parse_junit(report, root=self.root, started=self.started)
        errors = next(value for value in read.values() if isinstance(value, dict) and "tests/calc.test.ts::calc > divides by zero" in value
                      and isinstance(value["tests/calc.test.ts::calc > divides by zero"], dict))
        self.assertEqual(errors, {
            "tests/calc.test.ts::calc > adds wrongly": {"type": "AssertionError", "origin": "verifier"},
            "tests/calc.test.ts::calc > divides by zero": {"type": "RangeError", "origin": "candidate", "where": "src/calc.ts:3 in div"}})

    def test_the_stacks_a_node_program_printed_are_read_out_of_its_plain_output(self):
        vitest = (" FAIL  tests/calc.test.ts > calc > adds wrongly\n" + ASSERTION + "\n⎯⎯⎯⎯[2/4]⎯\n\n"
                  " FAIL  tests/calc.test.ts > calc > divides by zero\n" + RAISED + "\n⎯⎯⎯⎯[3/4]⎯\n\n"
                  " FAIL  tests/calc.test.ts > calc > reads a missing member\n" + MEMBER + "\n Test Files  1 failed (1)\n")
        self.assertEqual(fd.from_output(vitest, self.root, self.started), [
            {"type": "AssertionError", "origin": "verifier"},
            {"type": "RangeError", "origin": "candidate", "where": "src/calc.ts:3 in div"},
            {"type": "TypeError", "origin": "candidate", "where": "src/calc.ts:6 in broken"}])
        jest = ("  ● calc › divides by zero\n\n    RangeError: division by zero\n\n      1 | export function add\n"
                "    > 3 |   if (b === 0) throw new RangeError(\"division by zero\")\n        |                      ^\n\n"
                "      at div (src/calc.ts:3:22)\n      at Object.<anonymous> (tests/calc.test.ts:6:40)\n\n"
                "Tests:       1 failed, 1 total\n")
        self.assertEqual(fd.from_output(jest, self.root, self.started),
                         [{"type": "RangeError", "origin": "candidate", "where": "src/calc.ts:3 in div"}])
        # An error's line without a stack after it is no error of the output, as for Python.
        self.assertEqual(fd.from_output("RangeError: division by zero\nnothing more\n", self.root, self.started), [])
        python = 'Traceback (most recent call last):\n  File "tool.py", line 1, in <module>\nValueError: x\n'
        self.assertEqual(fd.from_output(python, self.root, self.started), [{"type": "ValueError", "origin": "other"}])


if __name__ == "__main__":
    unittest.main()
