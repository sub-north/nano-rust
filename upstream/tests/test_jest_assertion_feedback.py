# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed Jest test, and a vitest case that ended in an error, tell a repair: what a matcher of
Jest's own compared, and the message of an error that a file the job knows as the candidate's raised.
Nothing a test wrote, whatever its file is called."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from nanolize import assertion_feedback as af
from nanolize import case_reports, repair_policy, rewrite
from nanolize.leaf_test_validity import parse_junit

STACK = "\n    at Object.<anonymous> ({root}/test/input.test.js:170:11)\n    at new Promise (<anonymous>)"
# What react's own test helper threw for a case of a real candidate (Jest 30, the colours left out): the
# code under test had printed a warning the test did not expect.
HELPER = ("Error: asserConsoleLogsCleared(expected)\n\nconsole.error was called without assertConsoleErrorDev:\n"
          "+ Received `%s` for a non-boolean attribute `%s`.\n+\n"
          "+ If you want to write it to the DOM, pass a string instead: %s=\"%s\" or %s={value.toString()}.%s,true,readOnly,\n"
          "+     in input (at **)\n\nYou must call one of the assertConsoleDev helpers between each act call.\n"
          "    at act ({root}/src/helper.js:3:9)" + STACK)
# A helper that hides its own frames: the error is raised in the test file, and its difference is no matcher's.
HIDDEN = ("Error: assertConsoleErrorDev(expected)\n\nUnexpected error(s) recorded.\n\n- Expected errors\n+ Received errors\n\n"
          "+ Received `true` for a non-boolean attribute `readOnly`. \n+     in input (at **)" + STACK)
# A test that wraps the error of the candidate's code into its own: the first line written as a frame is the
# candidate's, and the text does not say where the message ends.
WRAPPED = ("Error: SPEC-SENTENCE the designer wrote; inner: Error: boom\n    at act ({root}/src/helper.js:3:9)" + STACK)
RLO = chr(0x202e)  # the right-to-left override


class JestFailureTests(unittest.TestCase):
    def test_a_failed_matcher_of_jests_own_is_its_line_and_the_two_values(self):
        for text, expected in (
                # As Jest writes it, with its colours.
                ("Error: \x1b[2mexpect(\x1b[22m\x1b[31mreceived\x1b[39m\x1b[2m).\x1b[22mtoBe\x1b[2m(\x1b[22m\x1b[32mexpected\x1b[39m"
                 "\x1b[2m) // Object.is equality\x1b[22m\n\nExpected: \x1b[32m5\x1b[39m\nReceived: \x1b[31m4\x1b[39m" + STACK,
                 ["expect(received).toBe(expected)", "- 5", "+ 4"]),
                ("Error: expect(received).toEqual(expected) // deep equality\n\n- Expected  - 1\n+ Received  + 1\n\n"
                 "  Object {\n-   \"a\": 1,\n+   \"a\": 2,\n  }" + STACK,
                 ["expect(received).toEqual(expected)", '-   "a": 1,', '+   "a": 2,']),
                # What a value is of stays, in Jest's own words.
                ("Error: expect(jest.fn()).toHaveBeenCalledTimes(expected)\n\nExpected number of calls: 1\n"
                 "Received number of calls: 0" + STACK,
                 ["expect(jest.fn()).toHaveBeenCalledTimes(expected)", "- number of calls: 1", "+ number of calls: 0"]),
                ("JestAssertionError: expect(received).not.toBe(expected) // Object.is equality\n\nExpected: not 3" + STACK,
                 ["expect(received).not.toBe(expected)", "- not 3"]),
                # A matcher without a value below it is its line alone.
                ("Error: expect(received).toBeNull()" + STACK, ["expect(received).toBeNull()"]),
                # A line of the difference that begins as a heading does is a line of it.
                ("Error: expect(received).toEqual(expected)\n\n- Expected  - 1\n+ Received  + 1\n\n- Expected text\n+ Received text" + STACK,
                 ["expect(received).toEqual(expected)", "- Expected text", "+ Received text"]),
                # What is not printable is written as its escape.
                ("Error: expect(received).toBe(expected)\n\nExpected: \"a" + RLO + "b\"" + STACK,
                 ["expect(received).toBe(expected)", '- "a\\u202eb"'])):
            with self.subTest(text=text[:50]):
                self.assertEqual(af.of_jest(text), expected)

    def test_nothing_that_is_not_a_value_of_such_a_matcher_is_read(self):
        sentence = "SPEC-SENTENCE the designer wrote"
        for text in (
                "Error: the fixture token is s3cr3t, see spec 4.2" + STACK,                       # a sentence of the test
                "Error: expect(the secret token).toBe(used once)\n\nExpected: 1\nReceived: 2" + STACK,  # no line of Jest's
                # A matcher a project adds writes what it likes below its line: no word of it is told.
                "Error: expect(received).toWarnDev(expected)\n\nExpected test to warn: " + sentence + "\n- " + sentence + STACK,
                "Error: expect(received).toWarnDev(expected)\n\nExpected: \"a\"\nReceived: \"b\"" + STACK,
                # A snapshot's matcher prints the snapshot, a file of the tests, under headings of its own.
                "Error: expect(received).toMatchInlineSnapshot(snapshot)\n\n- Snapshot  - 1\n+ Received  + 1\n\n- " + sentence + "\n+ x" + STACK,
                "Error: expect(received).toMatchSnapshot()\n\n- Snapshot  - 1\n+ Received  + 1\n\n- " + sentence + STACK,
                # A pattern is the test's text.
                "Error: expect(received).toMatch(expected)\n\nExpected pattern: /" + sentence + "/\nReceived string: \"x\"" + STACK,
                # A difference that is no matcher's (a helper's): nothing, whoever raised it.
                HIDDEN, "", "\n\n"):
            with self.subTest(text=text[:60]):
                self.assertIsNone(af.of_jest(text))
        # Below a matcher of Jest's own: words that are not Jest's for a value, and lines of a difference
        # without its two headings, are not read (before, both were told as values).
        self.assertEqual(af.of_jest("Error: expect(received).toBe(expected)\n\nExpected test to warn: " + sentence + "\n- " + sentence
                                    + "\n+ the designer said: " + sentence + "\nExpected: 1" + STACK),
                         ["expect(received).toBe(expected)", "- 1"])

    def test_a_report_is_a_runners_by_the_checks_own_command(self):
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run", "a.test.ts", "--reporter=junit", "--outputFile.junit={junit_path}"]
        jest = ["node", "node_modules/jest/bin/jest.js", "a.test.js", "--json", "--outputFile={junit_path}"]
        self.assertEqual((af.report_form(vitest), af.report_form(jest)), ("vitest", "jest"))
        # Before: only those two spellings. The form of a designed vitest test (the table of ecosystems), an
        # option with its value as the next word, --json=true and a command that a shell runs are read too.
        from nanolize import ecosystems
        self.assertEqual(af.report_form(ecosystems.get("node").designed_test["argv"]), "vitest")
        for argv, form in ((["node", "v.mjs", "run", "--reporter", "junit", "--outputFile", "x.xml"], "vitest"),
                           (["node", "v.mjs", "run", "--outputFile.junit", "x.xml"], "vitest"),
                           (["node", "jest.js", "--json=true", "--outputFile", "x.json"], "jest"),
                           (["sh", "-c", "cd pkg && node jest.js --json --outputFile={junit_path}"], "jest"),
                           (["bash", "-c", "node v.mjs run --reporter=junit --outputFile='{junit_path}'"], "vitest")):
            with self.subTest(argv=argv):
                self.assertEqual(af.report_form(argv), form)
        for other in (["python", "-m", "pytest", "--junitxml={junit_path}"], ["node", "x.js", "--outputFile={junit_path}"],
                      ["node", "--test", "--test-reporter=junit"], ["node", "jest.js", "--json=false", "--outputFile=x"],
                      ["node", "v.mjs", "--reporter=default", "--outputFile=x"], ["sh", "-c", "node 'unclosed"], [], None):
            with self.subTest(other=other):
                self.assertIsNone(af.report_form(other))

    def test_the_raising_frame_is_read_after_the_end_of_a_message_that_is_given_apart(self):
        text = "\nError: no handler\n ❯ attribute src/props.ts:2:9\n ❯ test/props.test.ts:5:3\n"
        self.assertEqual(af.raising_frame("no handler", text), "\n ❯ attribute src/props.ts:2:9\n ❯ test/props.test.ts:5:3\n")
        forged = "no handler\n ❯ attribute src/props.ts:2:9"
        self.assertEqual(af.raising_frame(forged, "\nError: " + forged + "\n ❯ test/props.test.ts:5:3\n"), "\n ❯ test/props.test.ts:5:3\n")
        for message, body in (("", text), ("another message", text), ("no handler", "")):
            self.assertIsNone(af.raising_frame(message, body))
        # A message of several lines: the report's attribute holds it with spaces where its lines end (reading
        # the report makes them so), the body with its lines. Before, the two did not match and nothing was told.
        body = "\nError: Transform failed with 1 error:\n\n[PARSE_ERROR] Expected a comma\n   at line 3\n ❯ attribute src/props.ts:2:9\n"
        self.assertEqual(af.apart("Transform failed with 1 error:  [PARSE_ERROR] Expected a comma    at line 3", body),
                         ("Error: Transform failed with 1 error:\n\n[PARSE_ERROR] Expected a comma\n   at line 3",
                          "\n ❯ attribute src/props.ts:2:9\n"))
        self.assertIsNone(af.apart("Transform failed with 2 errors", body))
        # A message longer than what is compared is not read at all. Before, only its first words were compared,
        # and a line written as a frame behind them, still inside the message, was taken for the frame that raised.
        long = " ".join("word%d" % index for index in range(af.MAX_APART_WORDS + 1))
        forged = long + "\n ❯ attribute src/props.ts:2:9"
        self.assertIsNone(af.apart(forged, "\nError: " + forged + "\n ❯ test/props.test.ts:5:3\n"))
        self.assertIsNone(af.raising_frame(forged, "\nError: " + forged + "\n ❯ test/props.test.ts:5:3\n"))
        within = " ".join("word%d" % index for index in range(af.MAX_APART_WORDS))
        self.assertEqual(af.apart(within, "\nError: " + within + "\n ❯ test/props.test.ts:5:3\n")[1], "\n ❯ test/props.test.ts:5:3\n")

    def test_a_message_is_bounded_and_printable(self):
        long = af.raised(["Error: " + "x" * 1000, "", "\x1b[31mat /home/someone/secret.txt\x1b[39m", "y" * 1000,
                          "a" + RLO + "b\x85"] + ["more"] * 20)
        self.assertEqual((len(long), len(long[0]), long[1], len(long[2]), long[3]),
                         (1 + af.MAX_DETAIL, af.MAX_LINE, "at <path>", af.MAX_DETAIL_LINE, "a\\u202eb\\x85"))
        self.assertTrue(all(line.isprintable() for line in long))
        self.assertIsNone(af.raised(["", "  "]))

    def test_what_is_not_printable_is_escaped_in_every_text_an_author_is_told(self):
        # Before: in a raised message, Jest's values and a defect, not in what pytest, unittest and vitest
        # compared, the line where an output differs or a scenario's line. A text without such a character
        # is what it always was, to the byte: a tab and the spacing of a value stay.
        plain = "assert  'a\tb' == 'a  b'"
        self.assertEqual(af.compared(plain + "\n  - a  b\n  + a\tb"), [plain, "- a  b", "+ a\tb"])
        self.assertEqual(af.stated([plain, "- x"]), [plain, "- x"])
        self.assertEqual(af.first_difference({"stdout": "one\ntwo\n", "stderr": ""}, {"stdout": "one\ntwo\n", "stderr": ""}), None)
        hidden = "a" + RLO + "b" + chr(0x200b) + chr(0x9b)   # a control character above 0x7f that ends no line
        self.assertEqual(af.compared("assert '" + hidden + "' == 'ab'\n  - ab\n  + " + hidden),
                         ["assert 'a\\u202eb\\u200b\\x9b' == 'ab'", "- ab", "+ a\\u202eb\\u200b\\x9b"])
        self.assertEqual(af.compared("expected '" + hidden + "' to be 'ab' // Object.is equality",
                                     "\nAssertionError: expected '" + hidden + "' to be 'ab' // Object.is equality\n ❯ t.test.ts:1:1\n"),
                         ["expected 'a\\u202eb\\u200b\\x9b' to be 'ab'"])
        self.assertEqual(af.compared("AssertionError: '" + hidden + "' != 'ab'"), ["'a\\u202eb\\u200b\\x9b' != 'ab'"])
        self.assertEqual(af.stated("recorded 'ab', observed '" + hidden + "'"), ["recorded 'ab', observed 'a\\u202eb\\u200b\\x9b'"])
        differs = af.first_difference({"stdout": "same\nab\n", "stderr": ""}, {"stdout": "same\n" + hidden + "\n", "stderr": ""})
        self.assertEqual((differs["stream"], differs["line"], sorted(differs["lines"])), ("stdout", 2, ["a\\u202eb\\u200b\\x9b", "ab"]))
        self.assertTrue(json.dumps(differs, ensure_ascii=False).isprintable())
        # Only what is hidden: a control or a format character, a line separator. A space of any kind, an
        # accent and an emoji (one this interpreter's table may not know yet) are a value's own, and stay.
        # Before, each of these came out as an escape, and a Python job's compared values had other bytes.
        spaced = "1" + chr(0xa0) + "000 10:00" + chr(0x202f) + "AM caf" + chr(0xe9) + " " + chr(0x1fae9) + " " + chr(0x3000)
        self.assertEqual(af.compared("assert '" + spaced + "' == 'x'\n  - x\n  + " + spaced),
                         ["assert '" + spaced + "' == 'x'", "- x", "+ " + spaced])
        self.assertEqual(af.printable(spaced), spaced)
        self.assertEqual(af.printable("a" + chr(0x2028) + "b" + chr(0xfeff) + "c\td\n"), "a\\u2028b\\ufeffc\\td\\n")


class ReportTests(unittest.TestCase):
    """The two case reports keep it, the comparison hands it to a repair, and nobody else is told."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "tree"
        for name in ("src", "test", "lib", "src/__mocks__", "test-utils"):
            (self.root / name).mkdir(parents=True)
        body = "function act() {\n  check();\n  throw new Error('x');\n}\n"
        for name in ("src/helper.js", "src/own.js", "src/__mocks__/fs.js", "test-utils/render.js", "lib/test.js", "src/check.js"):
            (self.root / name).write_text(body)
        (self.root / "test/input.test.js").write_text("// a test of the tree\n")
        self.path = self.root.parent / "cases.xml"

    def jest(self, *texts, runner="jest", file="test/input.test.js", details=None):
        tests = [{"ancestorTitles": ["input"], "title": "case %d" % index, "status": "failed", "failureMessages": [text],
                  **({"failureDetails": details} if details is not None else {})}
                 for index, text in enumerate(texts)]
        report = {"testResults": [{"name": "{root}/" + file, "status": "failed", "assertionResults": tests}]}
        self.path.write_text(json.dumps(report).replace("{root}", str(self.root)), encoding="utf-8")
        return parse_junit(self.path, root=self.root, runner=runner)

    def raised_in(self, name):
        return HELPER.replace("src/helper.js", name)

    def test_jests_report_keeps_the_message_with_the_file_that_raised_it(self):
        found = self.jest(HELPER, HIDDEN, "Error: the fixture token is s3cr3t" + STACK,
                          "Error: expect(received).toBe(expected)\n\nExpected: 5\nReceived: 4" + STACK)
        case = "test/input.test.js::input > case %d"
        self.assertEqual(sorted(found["case_messages"]), [case % 0])
        self.assertEqual((found["case_messages"][case % 0]["from"], found["case_messages"][case % 0]["lines"][0]),
                         ("src/helper.js", "Error: asserConsoleLogsCleared(expected)"))
        self.assertEqual(found["case_assertions"], {case % 3: ["expect(received).toBe(expected)", "- 5", "+ 4"]})
        self.assertNotIn("s3cr3t", json.dumps(found))
        self.assertNotIn("Unexpected error(s) recorded", json.dumps(found))   # a helper's difference in a test's error: nothing
        # Only where the check's own command asks for Jest's report: no line of a report says whose it is.
        for runner in (None, "vitest"):
            self.assertFalse({"case_messages", "case_assertions"} & set(self.jest(HELPER, "Error: expect(received).toBe(expected)"
                                                                                   "\n\nExpected: 5" + STACK, runner=runner)))
        # A report that is read without the tree it ran in says whose no error is: nothing is kept.
        self.jest(HELPER)
        self.assertNotIn("case_messages", case_reports.read_file(self.path, runner="jest"))

    def test_a_failed_matcher_is_no_raised_error_whatever_stack_its_text_holds(self):
        # Before: Jest writes the stack of the error a failed toThrow received below what the test expected; the
        # candidate's code threw it, so its first frame is a file the job knows, toThrow is no matcher whose
        # values are read, and the whole matcher message was told as a raised error, the test's pattern in it.
        frames = "\n\n      at act ({root}/src/helper.js:3:9)" + STACK
        for text in ("Error: expect(received).toThrow(expected)\n\nExpected pattern: /SPEC-SENTENCE the designer wrote/\n"
                     "Received message: \"boom\"" + frames,
                     "Error: expect(received).toThrow(expected)\n\nExpected substring: \"SPEC-SENTENCE the designer wrote\"\n"
                     "Received message:   \"boom\"" + frames,
                     "Error: expect(received).rejects.toThrowErrorMatchingInlineSnapshot(snapshot)\n\nSPEC-SENTENCE" + frames,
                     "Error: expect(received).toWarnDev(expected)\n\nSPEC-SENTENCE the designer wrote" + frames,
                     "expect(received).toThrow(expected)\n\nExpected pattern: /SPEC-SENTENCE/" + frames):
            with self.subTest(text=text[:60]):
                found = self.jest(text)
                self.assertFalse({"case_messages", "case_assertions"} & set(found))
                self.assertNotIn("SPEC-SENTENCE", json.dumps(found))
                # As before the rule: the type of the error and the frame.
                self.assertEqual(found["case_errors"], {"test/input.test.js::input > case 0": {
                    "type": "AssertionError", "origin": "candidate", "where": "src/helper.js:3 in act"}})
        # With the colours Jest writes where the check's command forces them: the same text, and the same answer
        # (before, the look at the text's beginning met the colour and took the matcher for a raised error).
        coloured = ("Error: \x1b[2mexpect(\x1b[22m\x1b[31mreceived\x1b[39m\x1b[2m).\x1b[22mtoThrow\x1b[2m(\x1b[22m\x1b[32mexpected\x1b[39m"
                    "\x1b[2m)\x1b[22m\n\nExpected substring: \x1b[32m\"SPEC-SENTENCE the designer wrote\"\x1b[39m\n"
                    "Received message:   \x1b[31m\"boom\"\x1b[39m" + frames)
        found = self.jest(coloured)
        self.assertFalse({"case_messages", "case_assertions"} & set(found))
        self.assertNotIn("SPEC-SENTENCE", json.dumps(found))
        self.assertEqual(found["case_errors"]["test/input.test.js::input > case 0"]["type"], "AssertionError")
        # A value matcher of Jest's own is its comparison, with a frame of the candidate's below it or not.
        self.assertEqual(self.jest("Error: expect(received).toBe(expected)\n\nExpected: 5\nReceived: 4" + frames)["case_assertions"],
                         {"test/input.test.js::input > case 0": ["expect(received).toBe(expected)", "- 5", "+ 4"]})
        # So where Jest gives the message apart from the stack.
        apart = [{"message": "expect(received).toThrow(expected)\n\nExpected pattern: /SPEC-SENTENCE/",
                  "stack": "Error: expect(received).toThrow(expected)\n\nExpected pattern: /SPEC-SENTENCE/\n    at act ("
                           + str(self.root) + "/src/helper.js:3:9)"}]
        self.assertNotIn("case_messages", self.jest("Error: expect(received).toThrow(expected)" + frames, details=apart))

    def test_the_test_file_of_a_case_raises_nothing_whatever_it_is_called(self):
        # Before: a test that Jest takes by its configuration, under a name that says source, counted as the
        # candidate's own file, and the sentence it threw was told.
        sentence = "Error: the spec (section 4.2) says halves round to even" + "\n    at Object.<anonymous> ({root}/src/check.js:3:9)"
        self.assertNotIn("case_messages", self.jest(sentence, file="src/check.js"))
        self.assertEqual(self.jest(self.raised_in("src/own.js"), file="src/check.js")["case_messages"]
                         ["src/check.js::input > case 0"]["from"], "src/own.js")

    def test_a_test_that_wraps_the_candidates_error_tells_the_lines_before_the_frame_and_no_more(self):
        # The cost of reading Jest's one text, pinned: what is told is what stands before the first line
        # written as a frame, here one line; never more than a message's bound.
        found = self.jest(WRAPPED)
        self.assertEqual(found["case_messages"], {"test/input.test.js::input > case 0": {
            "from": "src/helper.js", "lines": ["Error: SPEC-SENTENCE the designer wrote; inner: Error: boom"]}})
        long = self.jest("Error: head\n" + "\n".join("line %d" % index for index in range(30)) + "\n    at act ({root}/src/helper.js:3:9)" + STACK)
        self.assertEqual(len(long["case_messages"]["test/input.test.js::input > case 0"]["lines"]), 1 + af.MAX_DETAIL)
        # Where Jest's report gives the message apart, a frame inside it is no frame: the error is the test's.
        apart = [{"message": "SPEC-SENTENCE the designer wrote; inner: Error: boom\n    at act (" + str(self.root) + "/src/helper.js:3:9)",
                  "stack": WRAPPED.replace("{root}", str(self.root))}]
        self.assertNotIn("case_messages", self.jest(WRAPPED, details=apart))
        own = [{"message": "asserConsoleLogsCleared(expected)", "stack": "Error: asserConsoleLogsCleared(expected)\n    at act ("
                + str(self.root) + "/src/helper.js:3:9)" + STACK.replace("{root}", str(self.root))}]
        self.assertEqual(self.jest(HELPER, details=own)["case_messages"]["test/input.test.js::input > case 0"],
                         {"from": "src/helper.js", "lines": ["Error: asserConsoleLogsCleared(expected)"]})

    def vitest(self, frames, kind="Error", message="no handler for readOnly", runner="vitest", classname="test/props.test.ts"):
        self.path.write_text(
            '<testsuites><testsuite name="%s"><testcase classname="%s" name="props &gt; warns">'
            '<failure message="%s" type="%s">\n%s: %s\n%s\n</failure></testcase></testsuite></testsuites>'
            % (classname, classname, message.replace("\n", "&#10;"), kind, kind, message, frames), encoding="utf-8")
        return parse_junit(self.path, root=self.root, runner=runner)

    def test_vitests_report_keeps_it_by_the_message_it_gives_apart(self):
        (self.root / "src/props.ts").write_text("export function attribute() {\n  throw new Error('x');\n}\n")
        (self.root / "test/props.test.ts").write_text("// a test of the tree\n")
        own = self.vitest(" ❯ attribute src/props.ts:2:9\n ❯ test/props.test.ts:5:3")
        (case, error), = own["case_errors"].items()
        self.assertEqual((error["origin"], own.get("case_messages")),
                         ("candidate", {case: {"from": "src/props.ts", "lines": ["Error: no handler for readOnly"]}}))
        # A message of several lines is told with its lines, as the body of the report holds them.
        several = self.vitest(" ❯ attribute src/props.ts:2:9\n ❯ test/props.test.ts:5:3", message="no handler for readOnly\n\nsecond line")
        self.assertEqual(several["case_messages"][case], {"from": "src/props.ts", "lines": ["Error: no handler for readOnly", "second line"]})
        # Raised in the test file: nothing. So for a message that holds a line written as a frame of the
        # candidate's: the stack begins after the message, and its first frame is the test's.
        self.assertNotIn("case_messages", self.vitest(" ❯ test/props.test.ts:5:3", message="the designer's sentence"))
        self.assertNotIn("case_messages", self.vitest(" ❯ test/props.test.ts:5:3",
                                                      message="the designer's sentence\n ❯ attribute src/props.ts:2:9"))
        # A comparison of vitest's own stays a comparison, and is no message.
        compared = self.vitest(" ❯ test/props.test.ts:5:3", "AssertionError", "expected 3 to be 4 // Object.is equality")
        self.assertEqual((compared.get("case_assertions"), compared.get("case_messages")), ({case: ["expected 3 to be 4"]}, None))
        # A message past the bound of what is compared tells nothing, whatever stands behind it: here a line
        # written as a frame of the candidate's, inside the test's own message.
        long = " ".join("SPEC%d" % index for index in range(af.MAX_APART_WORDS + 5)) + "\n ❯ attribute src/props.ts:2:9"
        self.assertNotIn("case_messages", self.vitest(" ❯ test/props.test.ts:5:3", message=long))
        # The case's own file raises nothing, under any name; and no report is vitest's by what it holds.
        self.assertNotIn("case_messages", self.vitest(" ❯ attribute src/props.ts:2:9", classname="src/props.ts"))
        for runner in (None, "jest"):
            self.assertNotIn("case_messages", self.vitest(" ❯ attribute src/props.ts:2:9\n ❯ test/props.test.ts:5:3", runner=runner))

    def test_a_python_report_is_never_read_for_a_message(self):
        # Before: a line of the test's source that begins like a frame of vitest's (a prompt library's expected
        # output) turned the reading on, and the message of the candidate's Python exception was told.
        (self.root / "src/mod.py").write_text("def f():\n    raise ValueError('bad thing from candidate')\n")
        (self.root / "test/test_x.py").write_text("def test_x():\n    pass\n")
        self.path.write_text(
            '<testsuites><testsuite name="pytest"><testcase classname="test.test_x" name="test_x">'
            '<failure message="ValueError: bad thing from candidate">def test_x():\n        expected = """\n    ❯ option one\n"""\n'
            '&gt;       f()\n\ntest/test_x.py:5:\n_ _ _\n    def f():\n&gt;       raise ValueError(\'bad thing from candidate\')\n'
            'E       ValueError: bad thing from candidate\n\nsrc/mod.py:2: ValueError</failure></testcase></testsuite></testsuites>',
            encoding="utf-8")
        for runner in (None, "jest"):
            found = parse_junit(self.path, root=self.root, runner=runner)
            self.assertEqual(found["case_status"], {"test.test_x::test_x": "failed"})
            self.assertNotIn("case_messages", found)
            self.assertNotIn("bad thing", json.dumps(found))

    def plan(self, carry=("src/helper.js",), left_out=(), files=("src/own.js",), inputs=("test/input.test.js",)):
        return {"selection": {"kept": ["browser"], "carry_left_out": list(left_out)},
                "capabilities": [{"id": "browser", "files": list(files)}, {"id": "removed", "files": ["src/gone.js"]}],
                "manifest": {"carry": list(carry), "checks": [
                    {"name": "inputs", "capabilities": ["browser"], "compare": "exit", "inputs": list(inputs)}]}}

    def failed(self, current, plan=None, changes=None, **options):
        case = "test/input.test.js::input > case %d"
        before = {"status": "passed", "exit_code": 0, "case_status": {case % index: "passed" for index in range(6)}}
        record = {"name": "inputs", "scope": "retained", "status": "regressed", "baseline": before,
                  "current": {"status": "failed", "exit_code": 1, **current}}
        report = {"checks": [record], **({"changes": changes} if changes is not None else {})}
        return repair_policy.classify_verification_failures(self.plan() if plan is None else plan, report, errors=True, **options)["failed_checks"][0]

    def test_a_message_is_told_only_where_a_file_the_job_knows_as_the_candidates_raised_it(self):
        names = ("src/helper.js", "src/own.js", "src/__mocks__/fs.js", "test-utils/render.js", "lib/test.js", "src/check.js")
        current = self.jest(*(self.raised_in(name) for name in names))
        # The reading knows a file by its name alone: each of these is a source file of the tree to it.
        self.assertEqual(sorted(record["from"] for record in current["case_messages"].values()), sorted(names))
        # The job knows two of them: the one its plan carries, and the one a selected capability holds.
        told = self.failed(current, assertions=True)
        # The same message of two cases is said once, and the second case counted with those not listed.
        self.assertEqual((len(told["assertions"]), told["omitted_assertions"]), (1, 1))
        self.assertEqual(told["assertions"][0]["raised"][0], "Error: asserConsoleLogsCleared(expected)")
        self.assertEqual(sorted(repair_policy._known(self.plan())), ["src/helper.js", "src/own.js"])
        # A file the candidate's authors wrote is theirs whether the plan lists it or not: the comparison shows
        # which files differ from the original's or are new. Not one that the candidate lacks, and not one
        # that is a test by the rules that refuse a test in a candidate, whatever wrote it.
        changes = {"files": ["test-utils/render.js", "src/gone.js", "lib/x.test.js", "src/__tests__/y.js", "vitest.config.ts"],
                   "absent": ["src/gone.js"]}
        self.assertEqual(sorted(repair_policy._known(self.plan(), {"changes": changes})),
                         ["src/helper.js", "src/own.js", "test-utils/render.js"])
        # The comparison says which of the files that differ the candidate holds: a file of the original that
        # the candidate left out (a workflow, a note) was not written by its authors. Before, every such file
        # that is no data file counted as written (59 of them on a real job).
        listed = {"files": ["test-utils/render.js", ".github/workflows/ci.yml", "docs/old.md", "src/removed.js"],
                  "absent": [], "held": ["test-utils/render.js"]}
        self.assertEqual(sorted(repair_policy._known(self.plan(), {"changes": listed})),
                         ["src/helper.js", "src/own.js", "test-utils/render.js"])
        from nanolize import verification as core
        self.assertEqual(core._held_changes({"files": {"a.js": {"sha256": "1"}, "gone.js": {"sha256": "2"}, "same.js": {"sha256": "3"}}},
                                            {"files": {"a.js": {"sha256": "9"}, "new.js": {"sha256": "4"}, "same.js": {"sha256": "3"}}}),
                         ["a.js", "new.js"])
        written = self.failed(self.jest(self.raised_in("test-utils/render.js")), changes=changes, assertions=True)
        self.assertEqual(written["assertions"][0]["raised"][0], "Error: asserConsoleLogsCleared(expected)")
        self.assertNotIn("assertions", self.failed(self.jest(self.raised_in("test-utils/render.js")), assertions=True))
        # A file under no capability, one of a capability that is not selected, one the selection left out of
        # what is carried and one a check names as its input are not the candidate's to the job.
        for plan in (self.plan(carry=(), files=()), self.plan(carry=(), files=("lib/test.js",), inputs=("lib/test.js",)),
                     self.plan(files=(), left_out=("src/helper.js",))):
            self.assertNotIn("assertions", self.failed(current, plan, assertions=True))
        self.assertNotIn("src/gone.js", repair_policy._known(self.plan()))
        # Without the assertions of a repair nothing of a message is told.
        quiet = self.failed(current)
        self.assertNotIn("assertions", quiet)
        self.assertNotIn("asserConsoleLogsCleared", json.dumps(quiet))

    NOT_FOUND = "  ● Test suite failed to run\n\n    Cannot find module '%s' from '%s'\n\n    Require stack:\n      %s\n"

    def suite(self, module, asked_from, file="test/input.test.js", runner="jest"):
        """Jest's report of a test file that does not load: no test of it, and Jest's sentence as the file's message."""
        report = {"testResults": [{"name": "{root}/" + file, "status": "failed", "assertionResults": [],
                                   "message": self.NOT_FOUND % (module, asked_from, asked_from)}]}
        self.path.write_text(json.dumps(report).replace("{root}", str(self.root)), encoding="utf-8")
        return parse_junit(self.path, root=self.root, runner=runner)

    def test_a_module_a_file_of_the_candidate_asked_for_is_told_with_that_file(self):
        # Before: every check of a job ended at start-up on a file no candidate held, and its author was told
        # an exception at a line of a file it was not lent.
        (self.root / "src/helper.js").write_text("const codes = require('../error-codes/codes.json');\n")
        current = self.suite("../error-codes/codes.json", "src/helper.js")
        case = "test/input.test.js::test file"
        self.assertEqual(current["case_modules"], {case: {"module": "../error-codes/codes.json", "from": "src/helper.js", "written": True}})
        told = self.failed(current, assertions=True)
        self.assertEqual(told["assertions"], [{"missing_module": {"from": "src/helper.js", "module": "../error-codes/codes.json"}}])
        # Only a repair is told, only where the job knows the file as the candidate's, and only what the
        # file itself writes: a sentence of that form in another message names nothing the file holds.
        self.assertNotIn("assertions", self.failed(current))
        self.assertNotIn("assertions", self.failed(current, self.plan(carry=(), files=()), assertions=True))
        forged = self.suite("SPEC-SENTENCE the designer wrote", "src/helper.js")
        self.assertEqual(forged["case_modules"][case]["written"], False)
        self.assertNotIn("assertions", self.failed(forged, assertions=True))
        # The sentence has to begin the message, and the report has to be Jest's by the check's command.
        self.assertNotIn("case_modules", self.jest("Error: the designer says\nCannot find module '../error-codes/codes.json' from 'src/helper.js'" + STACK))
        self.assertNotIn("case_modules", self.suite("../error-codes/codes.json", "src/helper.js", runner=None))
        # What is not printable in what the file asked for is written as its escape, and a long one is cut.
        odd = "./a" + RLO + "b" + "x" * 400
        (self.root / "src/helper.js").write_text("require('" + odd + "');\n")
        entry = self.failed(self.suite(odd, "src/helper.js"), assertions=True)["assertions"][0]["missing_module"]
        self.assertTrue(entry["module"].startswith("./a\\u202eb") and entry["module"].endswith(" more characters]") and entry["module"].isprintable())

    def test_a_module_a_test_asked_for_is_told_only_as_a_file_of_the_original_the_authors_write(self):
        (self.root / "test/input.test.js").write_text("const own = require('../src/own');\nconst secret = require('../fixtures/SECRET');\n")
        case = "test/input.test.js::test file"
        current = self.suite("../src/own", "test/input.test.js")
        self.assertEqual(current["case_modules"][case]["from"], "test/input.test.js")
        told = self.failed(current, assertions=True)
        # The path of the original's file, never what the test wrote: here "../src/own" names src/own.js.
        self.assertEqual(told["assertions"], [{"missing_module": {"original": "src/own.js"}}])
        self.assertNotIn("../src/own", json.dumps(told))
        # What a TypeScript project writes names the file of the other ending; a directory names its index.
        for written, files, expected in (("../src/own.js", ("src/own.ts",), "src/own.ts"), ("../src/kit", ("src/kit/index.ts",), "src/kit/index.ts")):
            told = self.failed(self.suite(written, "test/input.test.js"), self.plan(files=files), assertions=True)
            self.assertEqual(told["assertions"], [{"missing_module": {"original": expected}}])
        # Nothing for a file under no selected capability, a carried file's place, a package's name, a path
        # that leaves the tree, or a file a check names: the specifier a test wrote is never told.
        for written in ("../fixtures/SECRET", "../src/gone", "left-pad", "../../outside", "./input.test.js", "../src/helper"):
            with self.subTest(written=written):
                quiet = self.failed(self.suite(written, "test/input.test.js"), assertions=True)
                self.assertNotIn("assertions", quiet)
                self.assertNotIn("SECRET", json.dumps(quiet))

    def test_the_feedback_says_how_to_read_a_missing_module(self):
        from nanolize.code_size import TOKENIZER
        (self.root / "src/helper.js").write_text("const codes = require('../error-codes/codes.json');\n")
        current = self.suite("../error-codes/codes.json", "src/helper.js")
        before = {"status": "passed", "exit_code": 0, "case_status": {"test/input.test.js::input > case 0": "passed"}}
        report = {"checks": [{"name": "inputs", "scope": "retained", "status": "regressed", "baseline": before,
                              "current": {"status": "failed", "exit_code": 1, **current}}]}
        plan = {**self.plan(), "baseline": {"total_tokens": 100},
                "source_budget": {"metric": "tokens", "baseline_tokens": 100, "target_tokens": 50, "target_percent": 50,
                                  "tokenizer": TOKENIZER, "estimate_only": True}}
        feedback = rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)
        self.assertEqual(feedback["failed_obligations"][0]["assertions"],
                         [{"missing_module": {"from": "src/helper.js", "module": "../error-codes/codes.json"}}])
        self.assertEqual(sorted(feedback["assertion_values"]), ["missing_module", "use"])
        from nanolize import prompts
        self.assertEqual(feedback["limitations"][0], prompts.text("author.limitation.entries"))
        without = rewrite.without_assertions(feedback)
        self.assertNotIn("codes.json", json.dumps(without))
        self.assertNotIn("assertion_values", without)

    def test_a_runner_that_ended_before_its_report_says_the_module_in_its_output(self):
        # The real case: a file Jest loads for every test asked for a module no candidate held, Jest ended at
        # start-up with Node's own sentence and wrote no report. Before: an exception at a line of that file.
        import sys
        from nanolize import verification as core
        (self.root / "src/helper.js").write_text("const codes = require('../error-codes/codes.json');\n")
        said = ("Error: Cannot find module '../error-codes/codes.json'\nRequire stack:\n- %s/src/helper.js\n- %s/node_modules/x/index.js\n"
                "    at Module._resolveFilename (node:internal/modules/cjs/loader:1145:15)\n" % (self.root, self.root))
        program = [sys.executable, "-c", "import sys; sys.stderr.write(%r); sys.exit(1)" % said]
        jest, = core._checks([{"name": "inputs", "argv": [*program, "--json", "--outputFile={junit_path}"], "compare": "exit"}])
        result = core._run_check(self.root, jest)
        self.assertEqual((result["status"], result.get("case_evidence"), result.get("output_module")),
                         ("failed", "unavailable", {"module": "../error-codes/codes.json", "from": "src/helper.js", "written": True}))
        told = self.failed({key: value for key, value in result.items() if key != "name"}, assertions=True)
        self.assertEqual(told["assertions"], [{"missing_module": {"from": "src/helper.js", "module": "../error-codes/codes.json"}}])
        # A run that has a case report is read from its report alone, whatever a result holds beside it.
        with_report = {"case_status": {"test/input.test.js::input > case 0": "failed"}, "output_module": result["output_module"]}
        self.assertNotIn("assertions", self.failed(with_report, assertions=True))
        # Not for a file the job does not know, not for what the file does not write, and only for a check
        # whose own command asks for Jest's or vitest's report.
        self.assertNotIn("assertions", self.failed({key: value for key, value in result.items() if key != "name"},
                                                   self.plan(carry=(), files=()), assertions=True))
        (self.root / "src/helper.js").write_text("// asks for nothing\n")
        self.assertNotIn("assertions", self.failed({**result, "output_module": core._run_check(self.root, jest)["output_module"]}, assertions=True))
        other, = core._checks([{"name": "inputs", "argv": [*program, "--report={junit_path}"], "compare": "exit"}])
        self.assertNotIn("output_module", core._run_check(self.root, other))

    # ---- what the controller reads of it -------------------------------------------------------------------

    REAL = "packages/react-reconciler/src/ReactFiberMutationTracking.js"  # the file of the real job
    TRANSFORM = "scripts/jest/preprocessor.js"                            # the project's transform, which its plan carries

    def real_plan(self):
        return {"selection": {"kept": ["browser", "components", "reconcile"], "carry_left_out": []},
                "capabilities": [{"id": "browser", "files": ["src/own.js"]}, {"id": "components", "files": ["src/check.js"]},
                                 {"id": "reconcile", "files": [self.REAL]}, {"id": "removed", "files": ["src/gone.js"]}],
                "manifest": {"carry": [self.TRANSFORM], "checks": [
                    {"name": "components-suite", "capabilities": ["components"], "compare": "exit", "inputs": ["test/input.test.js"]},
                    {"name": "reconcile-suite", "capabilities": ["browser", "reconcile"], "compare": "exit",
                     "inputs": ["test/input.test.js"]},
                    {"name": "scheduler-suite", "capabilities": ["browser"], "compare": "exit", "inputs": ["test/input.test.js"]}]}}

    def observed(self, plan, *currents):
        """What a controller's issue keeps of each check of a comparison: {alias: (status, detail)}."""
        from nanolize import controller_memory
        case = "test/input.test.js::input > case %d"
        before = {"status": "passed", "exit_code": 0, "case_status": {case % index: "passed" for index in range(6)}}
        report = {"checks": [{"name": check["name"], "scope": "retained", "baseline": before,
                              "status": "regressed" if current.get("exit_code") else "passed", "current": current}
                             for check, current in zip(plan["manifest"]["checks"], currents)]}
        return {"check-%d" % (plan["manifest"]["checks"].index(declaration) + 1): (status, detail)
                for declaration, status, detail in controller_memory._observations(plan, {}, "verification", report)}

    def test_the_controller_reads_the_kind_and_the_candidates_file_and_none_of_the_lines(self):
        # The real case (verification-28 of a real job): the report kept, for every lost case of seven checks,
        # the file the project's transform refused and Babel's sentence. The controller read one more count
        # ("assertion_cases": 1) beside the frame in the carried transform, wrote that "the available
        # observations identify line 110 but omit the transformed filename and exception message", recorded
        # an unknown and went on to deliver; the one repair before it had been called for other capabilities.
        for name in (self.REAL, self.TRANSFORM):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("// a line of the file\n" * 120)  # the frame names line 110 of the transform
        refused = self.REFUSED.replace("src/own.js", self.REAL).replace("src/helper.js:3:9", self.TRANSFORM + ":110:29")
        failing = {"status": "failed", "exit_code": 1, **self.jest(refused, refused, refused)}
        passing = {"status": "passed", "exit_code": 0,
                   "case_status": {"test/input.test.js::input > case %d" % index: "passed" for index in range(6)}}
        plan = self.real_plan()
        seen = self.observed(plan, failing, failing, passing)
        told = {"assertion_cases": 1, "kinds": {"transform_failed": 1},
                "files": [{"kind": "transform_failed", "file": self.REAL, "capabilities": ["reconcile"]}],
                "output_difference": 0}
        self.assertEqual({alias: status for alias, (status, _) in seen.items()},
                         {"check-1": "failed", "check-2": "failed", "check-3": "passed"})
        for alias, lent in (("check-1", 1), ("check-2", 2)):
            detail = seen[alias][1]
            self.assertEqual(detail["author_told"], {**told, "lent_capabilities": lent})
            # The error beside it is the frame in the carried transform, as before.
            self.assertEqual(detail["errors"], [{"cases": 3, "origin": "carried", "type": "TypeError",
                                                 "where": self.TRANSFORM + ":110"}])
            # None of the lines: not Babel's sentence, not an entry.
            text = json.dumps(detail)
            for line in ("Property operator", '"||"', '"assertions"', '"message"', "transform_failed\": {"):
                self.assertNotIn(line, text)
        self.assertEqual(seen["check-3"][1], {})
        # The repair of the same comparison is told the sentence.
        report = {"checks": [{"name": "components-suite", "scope": "retained", "status": "regressed", "current": failing,
                              "baseline": {"status": "passed", "exit_code": 0, "case_status": passing["case_status"]}}]}
        [failed] = repair_policy.classify_verification_failures(plan, report, errors=True, assertions=True)["failed_checks"]
        self.assertEqual(failed["assertions"], [{"transform_failed": {"file": self.REAL, "message": self.SENTENCE}}])
        # A file the plan lists under no selected capability (one its authors wrote beside the plan) is named
        # without an owner, and a line the transform gave is the place.
        beside = self.real_plan()
        beside["capabilities"][2]["files"] = []
        placed = {"status": "failed", "exit_code": 1, **self.jest(
            "SyntaxError: {root}/%s: Unexpected token, expected \"(\" (5:26)\n\n  3 | \n  4 | export\n> 5 | export function f<P, E: T>(\n"
            "    |                          ^\n\n      at Object.process ({root}/%s:110:29)" % (self.REAL, self.TRANSFORM))}
        changes = {"files": [self.REAL], "held": [self.REAL], "absent": []}
        from nanolize import controller_memory
        report = {"changes": changes, "checks": [{"name": "components-suite", "scope": "retained", "status": "regressed",
                                                  "current": placed, "baseline": report["checks"][0]["baseline"]}]}
        [(_, _, detail)] = [found for found in controller_memory._observations(beside, {}, "verification", report)
                            if found[0]["name"] == "components-suite"]
        self.assertEqual(detail["author_told"]["files"], [{"kind": "transform_failed", "file": self.REAL, "line": 5}])
        self.assertNotIn("Unexpected token", json.dumps(detail))
        self.assertNotIn("export function", json.dumps(detail))

    def test_the_controller_counts_the_other_kinds_and_names_only_a_file_of_the_candidate_that_asked(self):
        from nanolize import controller_memory
        plan = self.real_plan()
        failed = {"id": "check-1", "capabilities": ["components"], "failure_kind": "check_failed", "omitted_assertions": 2,
                  "assertions": [{"missing_module": {"from": "src/check.js", "module": "./codes.json"}},
                                 {"missing_module": {"from": "src/check.js", "module": "./other.json"}},
                                 {"missing_module": {"original": "src/gone.js"}},
                                 {"raised": ["Error: boom"]},
                                 {"compared": ["expect(received).toBe(expected)", "- 5", "+ 4"], "case": "adds"}]}
        kept = controller_memory._author_told(plan, failed)
        self.assertEqual(kept["author_told"], {
            "assertion_cases": 5, "kinds": {"missing_module": 3, "raised": 1, "compared": 1},
            # The file that asked, once; what it asked for is its own text and stays with the repair. A module
            # that a file of the original names was asked for by no file of the candidate: counted, not named.
            "files": [{"kind": "missing_module", "file": "src/check.js", "capabilities": ["components"]}],
            "output_difference": 0, "lent_capabilities": 1})
        for line in ("codes.json", "other.json", "src/gone.js", "boom", "toBe", "adds", "omitted_assertions"):
            self.assertNotIn(line, json.dumps(kept))
        # A capability the selection leaves out owns nothing of this edition: its file is named without an owner.
        left_out = controller_memory._author_told(plan, {"id": "check-1", "capabilities": ["components"], "assertions": [
            {"transform_failed": {"file": "src/gone.js", "message": "Unexpected token"}}]})
        self.assertEqual(left_out["author_told"]["files"], [{"kind": "transform_failed", "file": "src/gone.js"}])
        # A check of which a repair is told nothing reads as it always did.
        plain = controller_memory._author_told(plan, {"id": "check-1", "capabilities": ["components"]})
        self.assertEqual(plain["author_told"], {"assertion_cases": 0, "output_difference": 0, "lent_capabilities": 1})

    def test_the_controllers_guide_says_what_the_kinds_mean_and_that_this_is_no_unknown(self):
        from nanolize import controller_memory, prompts
        guide = prompts.text("controller.guide")
        for said in ("author_told: assertion_cases, the entries it gets on the check's failed cases; kinds, how many of them "
                     "are of each kind;",
                     "transform_failed, a file of the candidate that the project's own transform (its compiler or "
                     "preprocessor) refused; missing_module, a module that a file asked for and did not find.",
                     # Owners are named only for a file that a selected capability lists (_told_files): a carried
                     # file and one the plan does not list have none, which the sentence did not say.
                     "author_told.files names that file, the line where the transform gave one and, where a selected "
                     "capability lists the file, the capabilities that own it: the error you read beside it is only the "
                     "frame in the carried transform or in the runner, the same one for every case of every check that "
                     "loads the file, and the cause is that one file.",
                     # A file an author added, or one the edition carries, has no owner in the plan: the guide
                     # said only what to do with a file that has one.
                     "Call the repair for a capability that owns the file, or for the failed check's capabilities where "
                     "the file has no owner: it is told the transform's message and the module's name, which you are not.",
                     "Such a failure is no unknown: do not record one for what author_told says a repair will be told, and "
                     "ask for that repair before you select another candidate or deliver, while the budget has a repair "
                     "left.",
                     # The author of such a repair is told to report a module that a carried file asks for and its
                     # contract does not hold (author.feedback.missing_module): the controller is told what that
                     # report means, where it was told only to ask again.
                     "One case is an unknown all the same: where the author of that repair reports that a file the "
                     "edition carries asks for a module that is no part of its contract, the edition lacks a file that "
                     "only the job's owner can add, so record that and do not ask for the repair again."):
            self.assertIn(said, guide)
        # The kinds the guide names are the ones an issue counts and a repair's entries carry.
        self.assertEqual(controller_memory.ENTRY_KINDS, ("transform_failed", "missing_module", "raised", "compared"))
        for kind in controller_memory.ENTRY_KINDS:
            self.assertIn(kind + ", ", guide)
        self.assertEqual(sorted(controller_memory.FILE_OF_ENTRY), ["missing_module", "transform_failed"])

    # What Jest kept for every test that loads react's reconciler, in a real job's first comparison (the file's
    # place written {root}): Babel could not turn one line of one file its authors wrote into the form the
    # tests load. The code frame below the sentence is Jest's, of the project's own transform.
    REFUSED = ("TypeError: {root}/src/own.js: Property operator expected value to be one of "
               '["+","-","/","%","*","**","&","|",">>",">>>","<<","^","==","===","!=","!==","in","instanceof",">","<",">=","<=","|>"] '
               'but got "||"\n\n      108 |       let sourceAst = hermesParser.parse(src, {babel: true});\n      109 |       return {\n'
               "    > 110 |         code: babel.transformFromAstSync(\n          |                     ^\n\n"
               "      at Object.validate (node_modules/@babel/types/src/definitions/utils.ts:113:13)\n"
               "      at Object.process ({root}/src/helper.js:3:9)")
    SENTENCE = ('Property operator expected value to be one of ["+","-","/","%","*","**","&","|",">>",">>>","<<","^","==","===","!=","!==",'
                '"in","instanceof",">","<",">=","<=","|>"] but got "||"')

    def test_a_file_the_projects_transform_refused_is_told_with_the_transforms_sentence(self):
        # Before: seven checks and three hundred cases each told a TypeError of a library at a line of the
        # project's preprocessor, a carried file, and nothing of the file that could not be transformed.
        current = self.jest(self.REFUSED, self.REFUSED)
        case = "test/input.test.js::input > case %d"
        self.assertEqual(current["case_transforms"], {case % 0: {"file": "src/own.js", "message": self.SENTENCE},
                                                      case % 1: {"file": "src/own.js", "message": self.SENTENCE}})
        self.assertFalse({"case_messages", "case_assertions"} & set(current))
        told = self.failed(current, assertions=True)
        # One entry a file, first among the check's entries; no frame of another file's is taken for its line.
        self.assertEqual(told["assertions"], [{"transform_failed": {"file": "src/own.js", "message": self.SENTENCE}}])
        # And the frame the error names is the project's transform, which the plan carries: said so, though the
        # error is a library's (before, the author was sent to that file as to its own).
        self.assertEqual(told["errors"], [{"cases": 2, "origin": "carried", "type": "TypeError", "where": "src/helper.js:3"}])
        self.assertEqual(self.failed(current, self.plan(carry=()), assertions=True)["errors"],
                         [{"cases": 2, "origin": "library", "type": "TypeError", "where": "src/helper.js:3"}])
        # Only a repair, only a file the job knows as the candidate's, only by the check's own command.
        self.assertNotIn("assertions", self.failed(current))
        self.assertNotIn("assertions", self.failed(current, self.plan(files=()), assertions=True))
        self.assertNotIn("case_transforms", self.jest(self.REFUSED, runner=None))
        # A file the test names that is no file of the tree, a test's own file, and a sentence further down a
        # message tell nothing.
        for text in (self.REFUSED.replace("src/own.js", "src/absent.js"), self.REFUSED.replace("src/own.js", "test/input.test.js"),
                     "Error: the designer says\nTypeError: {root}/src/own.js: SPEC-SENTENCE" + STACK):
            self.assertNotIn("case_transforms", self.jest(text))

    def test_the_place_and_the_files_own_line_are_told_where_the_sentence_gives_them(self):
        # A test file that does not load, under Jest's own heading for a file it could not parse; and a build.
        (self.root / "src/own.js").write_text("import a from './a';\n\nexport function forwardRef<Props>(\n")
        parse = ("  ● Test suite failed to run\n\n    Jest encountered an unexpected token\n\n    Jest failed to parse a file.\n\n"
                 "    Details:\n\n    SyntaxError: {root}/src/own.js: Unexpected token, expected \"(\" (3:26)\n\n"
                 "      1 | import a from './a';\n      2 |\n    > 3 | export function forwardRef<Props>(\n        |                          ^\n")
        report = {"testResults": [{"name": "{root}/test/input.test.js", "status": "failed", "assertionResults": [], "message": parse}]}
        self.path.write_text(json.dumps(report).replace("{root}", str(self.root)), encoding="utf-8")
        current = parse_junit(self.path, root=self.root, runner="jest")
        expected = {"file": "src/own.js", "line": 3, "column": 26, "message": 'Unexpected token, expected "("',
                    "source": "export function forwardRef<Props>("}
        self.assertEqual(current["case_transforms"], {"test/input.test.js::test file": expected})
        self.assertEqual(self.failed(current, assertions=True)["assertions"], [{"transform_failed": expected}])
        # What is not printable in the sentence or the line is escaped, and a long one is cut.
        odd = repair_policy.transform_told({"file": "src/own.js", "line": 3, "message": "x" + RLO + "y" * 400, "source": "z" * 400},
                                           frozenset({"src/own.js"}))
        self.assertTrue(odd["message"].startswith("x\\u202ey") and odd["message"].endswith(" more characters]") and odd["source"].endswith(" more characters]"))
        self.assertIsNone(repair_policy.transform_told({"file": "src/other.js", "message": "x"}, frozenset({"src/own.js"})))
        # A place is a number, or it is not told; and the file's line only with its place.
        self.assertEqual(repair_policy.transform_told({"file": "src/own.js", "message": "x", "line": "SECRET", "column": -1,
                                                       "source": "SECRET"}, frozenset({"src/own.js"})),
                         {"file": "src/own.js", "message": "x"})
        # The forms of vitest's transforms: the place in a frame of its own, and esbuild's line.
        for body, told in (
                ("Error: Transform failed with 1 error:\n\n[PARSE_ERROR] Expected `,` or `>` but found `)`\n     ╭─[ src/own.js:3:27 ]\n     │\n"
                 "   3 │ export function forwardRef<Props>(\n     │       ┬\n ❯ transform node_modules/vite/x.js:1:1",
                 {"file": "src/own.js", "line": 3, "column": 27, "message": "[PARSE_ERROR] Expected `,` or `>` but found `)`",
                  "source": "export function forwardRef<Props>("}),
                ("Error: Transform failed with 1 error:\n" + str(self.root) + "/src/own.js:3:27: ERROR: Expected \";\" but found \"x\"\n ❯ a.js:1:1",
                 # esbuild's line shows no line of the file: it is read from the file all the same.
                 {"file": "src/own.js", "line": 3, "column": 27, "message": 'Expected ";" but found "x"',
                  "source": "export function forwardRef<Props>("})):
            self.path.write_text(
                '<testsuites><testsuite name="t"><testcase classname="test/props.test.ts" name="test/props.test.ts">'
                '<failure message="Transform failed" type="Error">%s</failure></testcase></testsuite></testsuites>'
                % body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), encoding="utf-8")
            (self.root / "test/props.test.ts").write_text("// a test\n")
            self.assertEqual(list(parse_junit(self.path, root=self.root, runner="vitest")["case_transforms"].values()), [told])
            self.assertNotIn("case_transforms", parse_junit(self.path, root=self.root, runner=None))

    def test_the_files_line_is_read_from_the_file_and_never_from_the_text_of_the_failure(self):
        # Before: the line was copied from the code frame below the sentence, which is the failure's text. A test
        # that threw the sentence with a frame line of its own had both lines told, the second as the author's
        # own line there; the line did not have to exist in the file; and where Babel's own frame was missing,
        # the frame a runner adds for another file at the same number was told as the file's.
        own = "export const first = 1;\nexport let second = 2;\nexport function third() {}\n"
        (self.root / "src/own.js").write_text(own)
        case = "test/input.test.js::input > case 0"

        def told(text, **options):
            found = self.jest(text, **options).get("case_transforms", {})
            return found.get(case)
        # A test's two lines: the sentence is told (the stated cost: one line), the second line is not, and the
        # line shown is the file's own.
        forged = "Error: {root}/src/own.js: SENTENCE-1 (3:1)\n\n  1 | x\n  2 | y\n> 3 | SENTENCE-2\n    | ^" + STACK
        self.assertEqual(told(forged), {"file": "src/own.js", "line": 3, "column": 1, "message": "SENTENCE-1",
                                        "source": "export function third() {}"})
        self.assertNotIn("SENTENCE-2", json.dumps(self.jest(forged)))
        # A line the file does not have is no place: the sentence stays, and nothing is shown as the file's.
        absent = forged.replace("(3:1)", "(99:1)").replace("> 3 |", "> 99 |")
        self.assertEqual(told(absent), {"file": "src/own.js", "message": "SENTENCE-1"})
        self.assertNotIn("SENTENCE-2", json.dumps(self.jest(absent)))
        # A column the line does not have is left out alone.
        self.assertEqual(told(forged.replace("(3:1)", "(3:500)")), {"file": "src/own.js", "line": 3, "message": "SENTENCE-1",
                                                                    "source": "export function third() {}"})
        # Honest text: Babel's sentence with a place and no frame of its own, and below it the frame Jest adds
        # for the project's transform, another file's line with the same number.
        honest = ("SyntaxError: {root}/src/own.js: Unexpected token (2:7)\n\n      1 | const babel = require('babel');\n"
                  "    > 2 | CARRIED-LINE of the transform\n        |       ^\n\n      at Object.process ({root}/src/helper.js:2:3)")
        self.assertEqual(told(honest), {"file": "src/own.js", "line": 2, "column": 7, "message": "Unexpected token",
                                        "source": "export let second = 2;"})
        self.assertNotIn("CARRIED-LINE", json.dumps(self.jest(honest)))
        # A line of the file that holds nothing shows nothing; its place is still one the file has.
        (self.root / "src/own.js").write_text("export const first = 1;\n\nexport function third() {}\n")
        self.assertEqual(told(honest), {"file": "src/own.js", "line": 2, "message": "Unexpected token"})
        (self.root / "src/own.js").write_text(own)
        # vitest's form, forged the same way.
        body = ("Error: Transform failed with 1 error:\n\n[CODE] SENTENCE-1\n     ╭─[ src/own.js:2:1 ]\n     │\n   2 │ SENTENCE-2\n"
                "     │       ┬\n ❯ transform node_modules/vite/x.js:1:1")
        self.path.write_text('<testsuites><testsuite name="t"><testcase classname="test/props.test.ts" name="test/props.test.ts">'
                             '<failure message="Transform failed" type="Error">%s</failure></testcase></testsuite></testsuites>' % body,
                             encoding="utf-8")
        (self.root / "test/props.test.ts").write_text("// a test\n")
        [seen] = parse_junit(self.path, root=self.root, runner="vitest")["case_transforms"].values()
        self.assertEqual(seen, {"file": "src/own.js", "line": 2, "column": 1, "message": "[CODE] SENTENCE-1",
                                "source": "export let second = 2;"})
        # A line that ends as a script's lines end (not at every character Python splits a text at).
        (self.root / "src/own.js").write_text("const a = 'x\x0cy';\r\nconst b = 2;\rconst c = 3;\n")
        self.assertEqual(case_reports._own_line(self.root / "src/own.js", 3), "const c = 3;")
        self.assertIsNone(case_reports._own_line(self.root / "src/own.js", 5))
        self.assertIsNone(case_reports._own_line(self.root / "src/absent.js", 1))
        (self.root / "src/own.js").write_text(own)

    def test_a_run_without_a_report_is_read_for_the_sentence_only_behind_an_errors_name(self):
        # Before: in a plain output every line that began with a known file's path and a colon was taken for
        # the transform's refusal, a linter's remark among them; and what a test printed below such a line was
        # told as the file's own line.
        import sys
        from nanolize import verification as core
        (self.root / "src/own.js").write_text("export const first = 1;\nexport let second = 2;\n")

        def output(said):
            program = [sys.executable, "-c", "import sys; sys.stderr.write(%r); sys.exit(1)" % said.replace("{root}", str(self.root))]
            check, = core._checks([{"name": "inputs", "argv": [*program, "--json", "--outputFile={junit_path}"], "compare": "exit"}])
            return core._run_check(self.root, check).get("output_transform")
        self.assertIsNone(output("{root}/src/own.js: line 2 is longer than the rule allows\n"))
        self.assertIsNone(output("warning: {root}/src/own.js: line 2 is longer than the rule allows\n"))
        self.assertEqual(output("lint: ok\nSyntaxError: {root}/src/own.js: SENTENCE-1 (2:1)\n> 2 | SECOND-LINE expected 2.5 -> 2\n"),
                         {"file": "src/own.js", "line": 2, "column": 1, "message": "SENTENCE-1", "source": "export let second = 2;"})
        # A bundler's sentence about a name one file does not export is no transform's refusal: not read.
        self.assertIsNone(output('RollupError: "dev" is not exported by "src/helper.js", imported by "src/own.js".\n'))
        # In a case's message the sentence begins the message, with the error's name or without.
        self.assertEqual(self.jest("{root}/src/own.js: Unexpected token (1:1)" + STACK)["case_transforms"],
                         {"test/input.test.js::input > case 0": {"file": "src/own.js", "line": 1, "column": 1, "message": "Unexpected token",
                                                                 "source": "export const first = 1;"}})

    def test_a_build_that_refuses_a_file_says_so_on_the_installation_obligation(self):
        # The project's own build, as a step of the installation: before, {"origin": "other", "type": "SyntaxError"}.
        import sys
        from nanolize import verification as core
        from nanolize.code_size import TOKENIZER
        (self.root / "src/own.js").write_text("import a from './a';\n\nexport function forwardRef<Props>(\n")
        said = ("-- PLUGIN_ERROR (babel) --\nSyntaxError: %s/src/own.js: Unexpected token, expected \"(\" (3:26)\n\n"
                "  1 | import a from './a';\n  2 |\n> 3 | export function forwardRef<Props>(\n    |                          ^\n" % self.root)
        program = [sys.executable, "-c", "import sys; sys.stderr.write(%r); sys.exit(1)" % said]
        expected = {"file": "src/own.js", "line": 3, "column": 26, "message": 'Unexpected token, expected "("',
                    "source": "export function forwardRef<Props>("}
        # A run that ended without a report: the same sentence in its output.
        jest, = core._checks([{"name": "inputs", "argv": [*program, "--json", "--outputFile={junit_path}"], "compare": "exit"}])
        result = core._run_check(self.root, jest)
        self.assertEqual(result.get("output_transform"), expected)
        self.assertEqual(self.failed({key: value for key, value in result.items() if key != "name"}, assertions=True)["assertions"],
                         [{"transform_failed": expected}])
        other, = core._checks([{"name": "inputs", "argv": [*program, "--report={junit_path}"], "compare": "exit"}])
        self.assertNotIn("output_transform", core._run_check(self.root, other))
        # A step of an installation: its result carries the record, and the obligation tells a repair.
        plan = {**self.plan(), "baseline": {"total_tokens": 100},
                "source_budget": {"metric": "tokens", "baseline_tokens": 100, "target_tokens": 50, "target_percent": 50,
                                  "tokenizer": TOKENIZER, "estimate_only": True}}
        installation = {"status": "failed", "checks": [{"name": "build", "argv": ["{node}", "build.js"]}],
                        "results": [{"name": "build", "status": "failed", "exit_code": 1, "output_transform": expected}]}
        feedback = rewrite.safe_feedback(plan, {"checks": []}, 0, True, installation, assertions=True)
        self.assertEqual(feedback["installation_obligations"][0]["transform_failed"], expected)
        self.assertEqual(sorted(feedback["assertion_values"]), ["transform_failed", "use"])
        self.assertIn("could not read as you wrote it", feedback["assertion_values"]["transform_failed"])
        # The feedback of a build that a file's transform refused holds that message and the file's own line:
        # its first limitation said "Diagnostic statuses only", and now says what is there.
        from nanolize import prompts
        self.assertEqual(feedback["limitations"][0], prompts.text("author.limitation.entries"))
        self.assertEqual(rewrite.without_assertions(feedback)["limitations"][0], rewrite.BLIND)
        # Which files are named: one entry a file among a check's cases, the first alone for a build and for
        # a run that ends before its report. The sentence said "only the first file the tooling met is named".
        self.assertIn("a build, and a run that ends before its report, name only the first file the tooling met",
                      feedback["assertion_values"]["transform_failed"])
        # Not for a call that is no repair, and not for a file the job does not know.
        self.assertNotIn("transform_failed", rewrite.safe_feedback(plan, {"checks": []}, 0, True, installation)["installation_obligations"][0])
        without = rewrite.without_assertions(feedback)
        self.assertNotIn("transform_failed", json.dumps(without))
        unknown = {**installation, "results": [{**installation["results"][0], "output_transform": {**expected, "file": "lib/x.js"}}]}
        self.assertNotIn("transform_failed", json.dumps(rewrite.safe_feedback(plan, {"checks": []}, 0, True, unknown, assertions=True)))

    def test_vitests_report_keeps_a_module_that_could_not_be_found(self):
        (self.root / "src/props.ts").write_text('import { other } from "./other.js";\n')
        (self.root / "test/props.test.ts").write_text("// a test of the tree\n")
        # A test file that does not load is one case, named after the file, with vitest's sentence as its message.
        found = self.vitest(" ❯ src/props.ts:1:1\n ❯ test/props.test.ts:2:1",
                            message="Cannot find module './other.js' imported from " + str(self.root) + "/src/props.ts")
        (case, record), = found["case_modules"].items()
        self.assertEqual(record, {"module": "./other.js", "from": "src/props.ts", "written": True})
        for runner in (None, "jest"):
            self.assertNotIn("case_modules", self.vitest(" ❯ src/props.ts:1:1", runner=runner,
                                                         message="Cannot find module './other.js' imported from " + str(self.root) + "/src/props.ts"))
        # A report whose cases were skipped for a reason has no such field (the reader counts those reasons
        # in a table of its own, which once stood under this name).
        self.path.write_text('<testsuites><testsuite name="s"><testcase classname="test/props.test.ts" name="a">'
                             '<skipped message="not on this platform"/></testcase></testsuite></testsuites>', encoding="utf-8")
        for runner in (None, "vitest"):
            self.assertNotIn("case_modules", parse_junit(self.path, root=self.root, runner=runner))

    def test_an_error_in_a_carried_file_says_so_in_every_ecosystem(self):
        current = self.jest(HELPER)
        changes = {"files": ["src/own.js"], "absent": []}
        # Before: origin candidate, "the frame of your own code", for a file the author never wrote.
        self.assertIn({"cases": 1, "origin": "carried", "type": "Exception", "where": "src/helper.js:3 in act"},
                      self.failed(current, changes=changes)["errors"])
        # The candidate's own: a file the plan does not carry (a candidate edited in place holds unchanged
        # files of its own), one the selection left out of what is carried, and one that differs from
        # the original's although the plan carried it.
        for plan, listed in ((self.plan(carry=()), changes), (self.plan(carry=("src/other.js",)), changes),
                             (self.plan(left_out=("src/helper.js",)), changes), (self.plan(), {"files": ["src/helper.js"]})):
            self.assertIn({"cases": 1, "origin": "candidate", "type": "Exception", "where": "src/helper.js:3 in act"},
                          self.failed(current, plan, listed)["errors"])
        # A Python job is told the same where its plan carries the file, and what it always was where not.
        (self.root / "src/mod.py").write_text("def f():\n    raise ValueError('bad')\n")
        (self.root / "test/test_x.py").write_text("def test_x():\n    pass\n")
        self.path.write_text(
            '<testsuites><testsuite name="pytest"><testcase classname="test.test_x" name="test_x"><failure message="ValueError: bad">'
            'test/test_x.py:5: in test_x\n    f()\nsrc/mod.py:2: in f\n    raise ValueError(\'bad\')\nE   ValueError: bad</failure>'
            '</testcase></testsuite></testsuites>', encoding="utf-8")
        python = parse_junit(self.path, root=self.root)
        before = {"status": "passed", "exit_code": 0, "case_status": {"test.test_x::test_x": "passed"}}
        report = {"checks": [{"name": "inputs", "scope": "retained", "status": "regressed", "baseline": before,
                              "current": {"status": "failed", "exit_code": 1, **python}}]}
        plain = {"selection": {"kept": ["browser"]}, "manifest": {"checks": [{"name": "inputs", "capabilities": ["browser"], "compare": "exit"}]}}
        carrying = {**plain, "manifest": {**plain["manifest"], "carry": ["src/mod.py"]}}
        as_before = repair_policy.classify_verification_failures(plain, report, errors=True, assertions=True)["failed_checks"][0]
        self.assertEqual(as_before["errors"], [{"cases": 1, "origin": "candidate", "type": "ValueError", "where": "src/mod.py:2 in f"}])
        carried = repair_policy.classify_verification_failures(carrying, report, errors=True, assertions=True)["failed_checks"][0]
        self.assertEqual(carried["errors"], [{"cases": 1, "origin": "carried", "type": "ValueError", "where": "src/mod.py:2 in f"}])
        self.assertEqual({key: value for key, value in carried.items() if key != "errors"},
                         {key: value for key, value in as_before.items() if key != "errors"})
        self.assertNotIn("assertions", carried)   # and no message of a Python error, carried or not

    def test_a_feedback_that_holds_only_a_defect_of_the_candidate_says_what_it_holds(self):
        from nanolize import prompts, verification
        from nanolize.code_size import TOKENIZER
        plan = {**self.plan(), "baseline": {"total_tokens": 100},
                "source_budget": {"metric": "tokens", "baseline_tokens": 100, "target_tokens": 50, "target_percent": 50,
                                  "tokenizer": TOKENIZER, "estimate_only": True}}

        def feedback(*issues):
            return rewrite.safe_feedback(plan, {"checks": [], "issues": list(issues)}, 0, True, {})
        # A defect of the candidate is told in the comparison's own sentences (detail). Beside it the first
        # limitation said "Diagnostic statuses only", and the second spoke of a failed obligation's errors
        # where no obligation had failed.
        errors, defects = prompts.text("author.feedback.field.errors"), prompts.text("author.limitation.defects")
        defect = feedback(verification.shadowing_issue(["json.py"]))
        self.assertIn("detail", defect["candidate_defects"][0])
        self.assertEqual(defect["failed_obligations"], [])
        self.assertEqual(defect["limitations"][0], defects)
        self.assertIn("what the comparison found of the candidate itself (candidate_defects)", defects)
        self.assertNotIn(errors, defect["limitations"])
        self.assertEqual(rewrite.without_assertions(defect)["limitations"][0], defects)
        # A defect without such sentences (a report that is not trusted holds only which checks) leaves the
        # first limitation as it was; the sentence on errors is not there either.
        untrusted, = verification.unverified_comparison_issues([{"name": "inputs", "reason": "check_report_not_trusted"}])
        bare = feedback(untrusted)
        self.assertNotIn("detail", bare["candidate_defects"][0])
        self.assertEqual(bare["limitations"][0], rewrite.BLIND)
        self.assertNotIn(errors, bare["limitations"])
        # Every other feedback is what it was: one without a defect keeps both sentences.
        self.assertEqual(feedback()["limitations"][:2], [rewrite.BLIND, errors])

    def test_the_feedback_says_how_to_read_a_message_and_a_call_that_is_no_repair_gets_none(self):
        from nanolize.code_size import TOKENIZER
        current = self.jest(HELPER)
        case = "test/input.test.js::input > case 0"
        report = {"checks": [{"name": "inputs", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0, "case_status": {case: "passed"}},
                              "current": {"status": "failed", "exit_code": 1, **current}}],
                  "changes": {"files": [], "absent": []}}
        plan = {**self.plan(), "baseline": {"total_tokens": 100},
                "source_budget": {"metric": "tokens", "baseline_tokens": 100, "target_tokens": 50, "target_percent": 50,
                                  "tokenizer": TOKENIZER, "estimate_only": True}}
        feedback = rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)
        failed, = feedback["failed_obligations"]
        self.assertEqual(failed["assertions"], [{"raised": current["case_messages"][case]["lines"]}])
        self.assertEqual(sorted(feedback["assertion_values"]), ["raised", "use"])
        self.assertIn("raised instead of compared", feedback["assertion_values"]["raised"])
        self.assertIn(rewrite.CARRIED, feedback["limitations"])
        # What the feedback says of itself is true of a feedback that holds a message. Its first limitation
        # spoke of "what was compared" alone, and the sentence on errors said that the text of a message is
        # withheld, with the message two fields away; the sentence on the entry said that nothing else of
        # any message is shown, where a refused file's entry holds the transform's.
        from nanolize import prompts
        entries, apart = prompts.text("author.limitation.entries"), prompts.text("author.feedback.field.errors.apart")
        self.assertEqual(feedback["limitations"][:3], [entries, prompts.text("author.feedback.field.errors"), apart])
        self.assertIn("what the entries state that assertion_values explains", entries)
        self.assertNotIn("nothing else of any message", feedback["assertion_values"]["raised"])
        # The error's origin carried is said once, here, with what to do about it: the two prompts name the
        # origin and no more (before, the three places said it in two wordings). And it is true of an error
        # that a library raised below the carried file, which gets the origin too (repair_policy._whose_file).
        self.assertIn("or by a library that file called: where names that file, which you did not write and must not change",
                      rewrite.CARRIED)
        self.assertNotIn("transform", rewrite.CARRIED)  # a Python author reads the sentence too: no example of one language
        for ecosystem in (None, "node"):
            prompt = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", ecosystem=ecosystem)
            self.assertIn("carried a file of the original that your edition carries unchanged, and other any other place", prompt)
            self.assertNotIn("must not change", prompt)
        # The sentence does not say that the file can be read: a carried file is lent to some calls only.
        self.assertIn("only where reference.json lists it for this call", rewrite.CARRIED)
        # A feedback without such a case is the one it was: no word about messages or carried files.
        report["checks"][0]["current"] = {key: value for key, value in report["checks"][0]["current"].items()
                                          if key not in ("case_messages", "case_errors")}
        plain = rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)
        self.assertNotIn("assertion_values", plain)
        self.assertNotIn(rewrite.CARRIED, plain["limitations"])
        self.assertEqual(plain["limitations"][0], rewrite.BLIND)
        self.assertNotIn(apart, plain["limitations"])
        # And one whose cases state comparisons alone says how to read those, and nothing about messages.
        matcher = self.jest("Error: expect(received).toBe(expected)\n\nExpected: 5\nReceived: 4" + STACK)
        report["checks"][0]["current"] = {"status": "failed", "exit_code": 1, **matcher}
        compared = rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)
        self.assertEqual(compared["failed_obligations"][0]["assertions"], [{"compared": ["expect(received).toBe(expected)", "- 5", "+ 4"]}])
        self.assertEqual(sorted(compared["assertion_values"]), ["use"])
        self.assertEqual(compared["limitations"][0], rewrite.TOLD)
        self.assertNotIn(apart, compared["limitations"])
        # What the marks are: Jest's and vitest's lines are told with a - for the runner's Expected and a + for
        # its Received (assertion_feedback._sides), which is where a value stood in the test's call and not
        # whose it is. The feedback of a job whose checks ask for such a report says so; whose value each is it
        # leaves to the author, as before, for every runner.
        marked = ("where Jest or vitest ran the check, the lines below the comparison line mark the two by where each "
                  "stood in the test's call (a line that begins with - stands on the side of the value the test gave the "
                  "matcher, one that begins with + on the side of the value it gave expect, which is what your code "
                  "returned in most tests and not in all; a line may begin with the runner's own word for what it holds, "
                  "such as not, length, precision or difference), so compare each with what your code returns; where the "
                  "comparison line itself holds the two values, the line gives them in the order the test wrote them and "
                  "nothing says which is which, so tell them apart by what your code returns.")
        self.assertNotIn("Jest or vitest", compared["assertion_values"]["use"])  # this plan's check names no runner's report
        jest_check = {**plan["manifest"]["checks"][0], "argv": ["npx", "jest", "--json", "--outputFile={junit_path}"]}
        pytest_check = {"name": "units", "capabilities": ["browser"], "compare": "exit",
                        "argv": ["python", "-m", "pytest", "--junitxml={junit_path}"]}
        for checks, told in (([jest_check], True),
                             ([{**jest_check, "argv": ["npx", "vitest", "run", "--reporter=junit", "--outputFile={junit_path}"]}], True),
                             ([{**jest_check, "argv": pytest_check["argv"]}], False),
                             ([jest_check, pytest_check], True)):   # a job with both kinds of check: said once, for both
            asked = {**plan, "manifest": {**plan["manifest"], "checks": checks}}
            use = rewrite.safe_feedback(asked, report, 0, True, {}, assertions=True)["assertion_values"]["use"]
            self.assertEqual(marked in use, told, checks)
            self.assertEqual(use.count("nothing says which is which, so tell them apart by what your code returns."), 1)
            # No side is called the original's or the implementation's: the code cannot know. And no note of
            # the same feedback says it either: the note on a raised message spoke of the same marks, in a
            # helper's report, as "what your implementation produced" and "what the original produces".
            notes = rewrite.safe_feedback(asked, report, 0, True, {}, assertions=True)["assertion_values"]
            for claim in ("which is what the original gives", "is what your implementation gave", "under any other check",
                          "lines that begin with + are what your implementation produced",
                          "lines that begin with - what the original produces"):
                self.assertNotIn(claim, " ".join(notes.values()))
                self.assertNotIn(claim, prompts.text("author.feedback.raised"))
        self.assertIn("read the marks as use says of a compared entry: they say where a value stood in a call, not whose "
                      "it is", feedback["assertion_values"]["raised"])
        # What a marked line holds, for the matchers whose lines are not a bare value: Jest's own word may stand
        # before it, and a number of Jest's own under a matcher of closeness.
        for text, lines in (("Error: expect(received).not.toBe(expected) // Object.is equality\n\nExpected: not 5", ["- not 5"]),
                            ("Error: expect(received).toHaveLength(expected)\n\nExpected length: 3\nReceived length: 2\n"
                             "Received array:  [1, 2]", ["- length: 3", "+ length: 2", "+ array: [1, 2]"])):
            shown = self.jest(text + STACK)["case_assertions"]
            self.assertEqual([entry[1:] for entry in shown.values()], [lines], text)
        # A test that hands expect the value it wants and the matcher what the code returned gets the same marks
        # the other way round: the - line is then the implementation's value. The sentence that called the - line
        # "what the original gives" sent such a repair toward its own wrong value.
        turned = self.jest("Error: expect(received).toBe(expected)\n\nExpected: 4\nReceived: 5" + STACK)
        report["checks"][0]["current"] = {"status": "failed", "exit_code": 1, **turned}
        self.assertEqual(rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)["failed_obligations"][0]["assertions"],
                         [{"compared": ["expect(received).toBe(expected)", "- 4", "+ 5"]}])
        report["checks"][0]["current"] = {"status": "failed", "exit_code": 1, **matcher}
        # What two cases compared alike, line for line, is said once, and the second case counted as not listed.
        twice = self.jest(*["Error: expect(received).toBe(expected)\n\nExpected: 5\nReceived: 4" + STACK] * 2,
                          "Error: expect(received).toBe(expected)\n\nExpected: 6\nReceived: 4" + STACK)
        report["checks"][0]["baseline"]["case_status"] = {"test/input.test.js::input > case %d" % index: "passed" for index in range(3)}
        report["checks"][0]["current"] = {"status": "failed", "exit_code": 1, **twice}
        said = rewrite.safe_feedback(plan, report, 0, True, {}, assertions=True)["failed_obligations"][0]
        self.assertEqual((said["assertions"], said["omitted_assertions"]),
                         ([{"compared": ["expect(received).toBe(expected)", "- 5", "+ 4"]},
                           {"compared": ["expect(received).toBe(expected)", "- 6", "+ 4"]}], 1))
        # A call that is no repair is told nothing of it.
        without = rewrite.without_assertions(feedback)
        self.assertNotIn("asserConsoleLogsCleared", json.dumps(without))
        self.assertNotIn("assertion_values", without)
        self.assertEqual(without["limitations"][0], rewrite.BLIND)
        self.assertNotIn(apart, without["limitations"])


if __name__ == "__main__":
    unittest.main()
