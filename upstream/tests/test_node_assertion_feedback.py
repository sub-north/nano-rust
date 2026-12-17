# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed vitest assertion compared is told to a repair under the limits a pytest assertion's is:
vitest's own comparison line and the lines of the difference, nothing a test wrote."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nanolize import assertion_feedback as af

PLACE = "\n ❯ tests/more.test.ts:3:82\n            "


def text(message, between=""):
    """A failure's text as vitest's case report holds it."""
    return "\nAssertionError: " + message + "\n" + between + PLACE


class VitestAssertionTests(unittest.TestCase):
    def test_the_comparison_line_and_the_two_values_are_read_as_vitest_printed_them(self):
        for message, between, expected in (
                ("expected 3 to be 4 // Object.is equality", "\n- Expected\n+ Received\n\n- 4\n+ 3\n",
                 ["expected 3 to be 4", "- 4", "+ 3"]),  # without vitest's note on the kind of comparison
                ("expected 'the quick brown fox' to be 'the quick brown cat' // Object.is equality",
                 '\nExpected: "the quick brown cat"\nReceived: "the quick brown fox"\n',
                 ["expected 'the quick brown fox' to be 'the quick brown cat'",
                  '- "the quick brown cat"', '+ "the quick brown fox"']),
                # Two strokes inside a value are no note of vitest's: the words after them stay (what looks like
                # the start of a path is replaced there, as in every line an author is given).
                ("expected 'a // b' to be 'c'", '\nExpected: "c"\nReceived: "a // b"\n',
                 ["expected 'a <path> b' to be 'c'", '- "c"', '+ "a <path> b"']),
                ("expected { a: 1, b: [ 1, 2, 3 ], …(1) } to deeply equal { a: 1, b: [ 1, 2, 4 ] }",
                 '\n- Expected\n+ Received\n\n  Object {\n    "a": 1,\n    "b": Array [\n      1,\n      2,\n-     4,\n+     3,\n    ],\n'
                 '+   "secret": "candidate-text",\n  }\n',
                 ["expected { a: 1, b: [ 1, 2, 3 ], …(1) } to deeply equal { a: 1, b: [ 1, 2, 4 ] }",
                  "-     4,", "+     3,", '+   "secret": "candidate-text",']),
                ("expected [ 1, 2 ] to strictly equal [ 1, 3 ]", "\n- Expected\n+ Received\n\n  Array [\n    1,\n-   3,\n+   2,\n  ]\n",
                 ["expected [ 1, 2 ] to strictly equal [ 1, 3 ]", "-   3,", "+   2,"]),
                ("expected Map{ 'a' => 1 } to equal Map{ 'a' => 2 }", '\nExpected: Map {"a" => 2}\nReceived: Map {"a" => 1}\n',
                 ["expected Map{ 'a' => 1 } to equal Map{ 'a' => 2 }", '- Map {"a" => 2}', '+ Map {"a" => 1}']),
                # The report of vitest 0.34 holds the sentence alone, without the values below it.
                ("expected 1 to be 2 // Object.is equality", "", ["expected 1 to be 2"]),
                ("expected { a: 1, b: [ 1, 2 ] } to deeply equal { a: 2, b: [ 1, 3 ] }", "",
                 ["expected { a: 1, b: [ 1, 2 ] } to deeply equal { a: 2, b: [ 1, 3 ] }"]),
                # A label whose value stands on the next line (vitest 3) is no line of a difference.
                ("expected null to be undefined // Object.is equality", "\n- Expected: \nundefined\n\n+ Received: \nnull\n",
                 ["expected null to be undefined"])):
            with self.subTest(message=message):
                self.assertEqual(af.compared(message, text(message, between)), expected)

    def test_a_message_the_test_gave_and_anything_that_is_not_vitests_own_tell_nothing(self):
        own = "a message the test wrote: see fixtures/secret.json: expected 1 to be 2 // Object.is equality"
        block = "\n- Expected\n+ Received\n\n- 2\n+ 1\n"
        # A message the test gave that begins with vitest's own word (before, it reached the author whole), and
        # one built to look like a comparison: each has words where one value has to stand.
        token = "expected the fixture token s3cr3t to be accepted: expected 1 to be 2 // Object.is equality"
        shaped = "expected { x } to be { my secret }: expected { a: 1 } to be { a: 2 } // Object.is equality"
        quoted = "expected 'a' to be 'the secret': expected 1 to be 2 // Object.is equality"
        for message, body in (
                (own, text(own, block)),                                              # the test's words stand before vitest's
                (token, text(token, block)), (shaped, text(shaped, block)), (quoted, text(quoted, block)),
                # What a test failed with itself (expect.fail), in words.
                ("expected the service to answer", text("expected the service to answer")),
                ("expected the parser to reject 'DROP TABLE'", text("expected the parser to reject 'DROP TABLE'")),
                ("expected 'a' to be one of 'b', 'c'", text("expected 'a' to be one of 'b', 'c'")),
                # Sentences of vitest's that are not built from two values and a matcher of the closed set.
                ("expected [ 1, 2, 3 ] to include 4", text("expected [ 1, 2, 3 ] to include 4")),
                ("expected [Function] to throw error including 'bang' but got 'boom'",
                 text("expected [Function] to throw error including 'bang' but got 'boom'", '\nExpected: "bang"\nReceived: "boom"\n')),
                ("expected +0 to be truthy", text("expected +0 to be truthy", "\n- Expected: \ntrue\n\n+ Received: \n0\n")),
                ("expected 3 to be 4", "\nAssertionError: expected 3 to be 4\n"),    # no place of the failure: no vitest report
                ("expected 3 to be 4", "\nError: expected 3 to be 4" + PLACE),       # no assertion
                ("expected 3 to be 4", text("expected 5 to be 6")),                  # the text is of another message
                ("expected 3\nto be 4", text("expected 3\nto be 4")),                # a message of several lines
                ("division by zero", "\nRangeError: division by zero\n ❯ Module.div src/calc.ts:3:22\n"),
                ("", "")):
            with self.subTest(message=message):
                self.assertIsNone(af.compared(message, body))

    def test_the_lines_are_few_and_cut_and_hold_no_path_of_this_machine(self):
        message = "expected '" + "x" * 400 + "' to be '/home/someone/project/data.txt'"
        between = "\n- Expected\n+ Received\n\n" + "".join("- line %d %s\n+ other %d\n" % (index, "y" * 300, index) for index in range(8))
        found = af.compared(message, text(message, between))
        self.assertEqual(len(found), 1 + af.MAX_DETAIL)
        self.assertEqual(len(found[0]), af.MAX_LINE)
        self.assertTrue(all(len(line) <= af.MAX_DETAIL_LINE for line in found[1:]))
        self.assertEqual(af.compared("expected '/home/someone/a.txt' to be 'b'",
                                     text("expected '/home/someone/a.txt' to be 'b'", '\nExpected: "b"\nReceived: "/home/someone/a.txt"\n')),
                         ["expected '<path>' to be 'b'", '- "b"', '+ "<path>"'])

    def test_pytests_and_unittests_forms_are_read_as_before(self):
        self.assertEqual(af.compared("assert 3 == 4\n  - 4\n  + 3"), ["assert 3 == 4", "- 4", "+ 3"])
        self.assertEqual(af.compared("AssertionError: 3 != 4"), ["3 != 4"])
        self.assertIsNone(af.compared("AssertionError: expected 3 to be 4", "E   AssertionError: expected 3 to be 4"))

    def test_a_case_report_of_vitest_gives_a_failed_assertion_its_values(self):
        from nanolize.leaf_test_validity import parse_junit
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tree"
            (root / "tests").mkdir(parents=True)
            (root / "tests" / "more.test.ts").write_text("import { it } from 'vitest'\n" * 9)
            report = Path(directory) / "report.xml"
            report.write_text(
                '<?xml version="1.0" encoding="UTF-8" ?>\n<testsuites>\n<testsuite name="tests/more.test.ts">\n'
                '<testcase classname="tests/more.test.ts" name="values &gt; strings" time="0.001">\n'
                '<failure message="expected 3 to be 4 // Object.is equality" type="AssertionError">'
                + text("expected 3 to be 4 // Object.is equality", "\n- Expected\n+ Received\n\n- 4\n+ 3\n")
                + '</failure>\n</testcase>\n</testsuite>\n</testsuites>\n')
            read = parse_junit(report, root=root)
        self.assertIn({"tests/more.test.ts::values > strings": ["expected 3 to be 4", "- 4", "+ 3"]},
                      [value for value in read.values() if isinstance(value, dict)])


if __name__ == "__main__":
    unittest.main()
