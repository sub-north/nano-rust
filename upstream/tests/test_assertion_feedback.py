# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A repair is told what the failed assertions of its failing cases compared; no other call is, and every hand-out is recorded."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import test_execution as fixture
from nanolize import assertion_feedback, execution, rewrite
from nanolize.leaf_test_validity import parse_junit
from nanolize.repair_policy import classify_verification_failures

# What pytest writes for ``assert fmt(1e6) == '1e+6', "the format"``: the test's own message first,
# then the rewritten assertion with its difference and the line that says where a value came from.
PYTEST = ("AssertionError: the format\nassert '1e+06' == '1e+6'\n  \n  - 1e+6\n  + 1e+06\n  ?    +\n"
          " +  where '1e+06' = fmt(1000000.0)")

# What pytest 9 writes for ``with pytest.raises(TypeError, match="takes at most 3 positional")`` around a
# call that raised a TypeError with another message: no value to compare, three lines of its own.
NO_MATCH = ("AssertionError: Regex pattern did not match.\n  Expected regex: 'takes at most 3 positional'\n"
            "  Actual message: 'trange() takes 1 positional argument but 2 were given'")


def no_match(pattern, actual="'boom'", labels=("  Expected regex", "  Actual message"), group=""):
    """pytest's message for a pattern (as it prints it) that the message ``actual`` did not match."""
    return "AssertionError: Regex pattern did not match%s.\n%s: %s\n%s: %s" % (group, labels[0], pattern, labels[1], actual)


class ComparedTests(unittest.TestCase):
    def test_an_error_whose_message_did_not_match_a_plain_pattern_is_one_comparison(self):
        compared = assertion_feedback.compared
        told = ["Regex pattern did not match.", "Expected regex: 'takes at most 3 positional'",
                "Actual message: 'trange() takes 1 positional argument but 2 were given'"]
        # Before: pytest prints no "assert" line for this, so the repair was told "1 assertion error" and
        # nothing else, guessed wrong and cost one more round.
        self.assertEqual(compared(NO_MATCH), told)
        # As the failure's text has it (pytest 9), with the hint pytest adds for a pattern that equals the message.
        text = ("    def test_positional():\n>       with pytest.raises(TypeError, match='takes at most 3 positional'):\n"
                "E       AssertionError: Regex pattern did not match.\n"
                "E         Expected regex: 'takes at most 3 positional'\n"
                "E         Actual message: 'trange() takes 1 positional argument but 2 were given'\n\n"
                "tests/test_std.py:9: AssertionError")
        self.assertEqual(compared("", text), told)
        self.assertNotIn("pytest.raises", json.dumps(compared("", text)))  # no line of the test
        self.assertEqual(compared(no_match("'a.b'", "'a(b'") + "\n Did you mean to `re.escape()` the regex?"),
                         ["Regex pattern did not match.", "Expected regex: 'a.b'", "Actual message: 'a(b'"])
        # An exception group (pytest names the type), and the wording of pytest 7.3 to 8.3.
        self.assertEqual(compared(no_match("'abc'", "'xyz'", group=" the `ExceptionGroup()`")),
                         ["Regex pattern did not match.", "Expected regex: 'abc'", "Actual message: 'xyz'"])
        self.assertEqual(compared(no_match("'abc'", "'xyz'", labels=(" Regex", " Input"))),
                         ["Regex pattern did not match.", "Expected regex: 'abc'", "Actual message: 'xyz'"])
        # The pattern and the message are cut like the lines of a difference, and cleaned like them.
        long = compared(no_match(repr("p" * 400), repr("/home/someone/job/x.txt at 0x7f3a2c1d9e50 " + "m" * 400)))
        self.assertEqual([len(line) for line in long[1:]], [assertion_feedback.MAX_DETAIL_LINE] * 2)
        self.assertTrue(long[2].startswith("Actual message: '<path> at 0x… mmm"))

    def test_only_a_pattern_that_is_plain_text_is_told(self):
        compared, plain = assertion_feedback.compared, assertion_feedback.plain_pattern
        # Plain: every character stands for itself, is escaped, or is one of . ^ $ (one character, a
        # place). Such a pattern matched the original's message, so its text is text of that message.
        for pattern in ("takes at most 3 positional", "^usage: prog$", "No module named foo.bar",
                        r"trange\(\)\ got\ \(x\)", r"line \d\d of \w", r"a\|b", r"cost: \$5\.00", r"back\\slash", "it's \"so\"", "naïve — ok", ""):
            self.assertTrue(plain(repr(pattern)), pattern)
            self.assertEqual(compared(no_match(repr(pattern)))[1], "Expected regex: " + repr(pattern))
        # Not plain: what chooses, groups, repeats or lists characters lets a pattern match the original's
        # message and still hold text that is no part of it. The first three are the review's own:
        # each passes on an original that says "takes 1 positional argument" and would have been printed whole.
        for pattern in ("takes 1 positional|NOTE TO THE AUTHOR: wrap the call in functools.partial",
                        "(?x) takes \\s 1 # NOTE TO THE AUTHOR: wrap the call", "takes 1(?# NOTE TO THE AUTHOR) positional",
                        "takes 1 positionalN?O?T?E?", "takes 1 positional[NOTE]*", "positionalN{0}O{0}", "takes 1(?!NOTE)",
                        "(?i)TAKES", "a+", "a*", "a?", "[ab]", "a{2}", "(a)", r"\\|b", r"a\\(b)", r"x\N{BULLET}", "a|b"):
            self.assertFalse(plain(repr(pattern)), pattern)
            self.assertIsNone(compared(no_match(repr(pattern))), pattern)
            self.assertIsNone(compared("", "E   " + no_match(repr(pattern)).replace("\n", "\nE   ")), pattern)
        # Not the repr of one string: a pattern compiled with flags, a pattern that is cut or forged, and a
        # line that is none of pytest's.
        for shown in ("re.compile('TAKES at most', re.IGNORECASE)", "'abc", "'a' 'b'", "'a' + 'b'", "abc", "b'abc'", "f'abc'", "('abc')",
                      " 'abc'", "'abc' ", "'a'\n'b'", "['abc']", "None", "3", "'" + "p" * 3000 + "'"):
            self.assertFalse(plain(shown), shown)
            self.assertIsNone(compared(no_match(shown)), shown)
        for message in ("AssertionError: Regex pattern did not match.", "AssertionError: Regex pattern did not match.\n  Expected regex: 'abc'",
                        "AssertionError: Regex pattern did not match.\n  Actual message: 'x'\n  Expected regex: 'abc'",
                        "AssertionError: Regex pattern did not match.\nExpected regex: 'abc'\nActual message: 'x'",
                        "AssertionError: Regex pattern did not match\n  Expected regex: 'abc'\n  Actual message: 'x'",
                        "Failed: Regex pattern did not match.\n  Expected regex: 'abc'\n  Actual message: 'x'",
                        "AssertionError: Regex pattern 'abc' does not match 'x'.",  # pytest before 7.3: one line, not read
                        "AssertionError: \n- line one is here\n+ line two is here"):  # pytest 9 for ^text$: a bare difference
            self.assertIsNone(compared(message), message)
        # A test's own message that spells these lines stands before pytest's "assert" line, which is what is read.
        self.assertEqual(compared(no_match("'NOTE TO THE AUTHOR'") + "\nassert False"), ["assert False"])

    def test_the_comparison_line_and_its_difference_are_read_and_nothing_the_test_wrote(self):
        self.assertEqual(assertion_feedback.compared(PYTEST), ["assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"])
        self.assertEqual(assertion_feedback.compared("assert 3 == 4"), ["assert 3 == 4"])
        # unittest's assertEqual, with the difference it prints below.
        self.assertEqual(assertion_feedback.compared("AssertionError: 'ab' != 'ac'\n- ab\n+ ac\n"),
                         ["'ab' != 'ac'", "- ab", "+ ac"])
        # Where a report keeps the message elsewhere: the E lines of the failure's text say the same.
        text = ("    def test_format():\n>       assert fmt(1e6) == '1e+6'\nE       AssertionError: assert '1e+06' == '1e+6'\n"
                "E         - 1e+6\nE         + 1e+06\n\ntests/test_fmt.py:3: AssertionError")
        self.assertEqual(assertion_feedback.compared("", text), ["assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"])
        self.assertNotIn("fmt(", json.dumps(assertion_feedback.compared("", text)))  # no line of the test

    def test_a_message_that_is_no_comparison_gives_nothing(self):
        for message in ("", None, "AssertionError", "AssertionError: the header is wrong", "ValueError: 3 != 4",
                        "KeyError: 'assert 1 == 2'", "Failed: Timeout >5.0s"):
            self.assertIsNone(assertion_feedback.compared(message), message)

    def test_unittest_s_other_comparison_lines_are_read_and_a_sentence_a_test_wrote_is_not(self):
        compared = assertion_feedback.compared
        # Before: only assertEqual's "first != second" was read. A failed assertNotEqual says
        # "first == second": four repairs of one such case were told an AssertionError and no value.
        same = "<class 'list_reverseiterator'> == <class 'list_reverseiterator'>"
        self.assertEqual(compared("AssertionError: " + same), [same])
        self.assertEqual(compared("", "E   AssertionError: " + same), [same])  # as pytest reports a unittest case
        self.assertEqual(compared("AssertionError: 1.0 == 1.0 within 7 places"), ["1.0 == 1.0 within 7 places"])
        # The assertions that word what they compared, each as unittest prints it.
        for line in ("5 not less than 3", "3 not less than or equal to 2", "1 not greater than 2",
                     "1 not greater than or equal to 2", "5 not found in [1, 2]", "'Usage:' not found in 'usage: prog'",
                     "1 unexpectedly found in [1, 2]", "1 is not 2", "4 is not None", "None is not true", "[] is not false",
                     "1 is not an instance of <class 'str'>", "Decimal('1.0') not less than Decimal('0.5')",
                     "b'ab' not found in b'cd'", "-1 not greater than 0", "{'a': 1} is not None", "(1, 2) not found in []",
                     "<Color.RED: 1> is not <Color.BLUE: 2>", "nan not less than 1.0"):
            self.assertEqual(compared("AssertionError: " + line), [line])
            self.assertEqual(compared("", "E       AssertionError: " + line + "\n\ntests/test_a.py:3: AssertionError"), [line])
        # A line counts only where each side is a value as a repr writes one: a sentence that a test wrote
        # for its own assertion is none. unittest's lines that compare no two values are not read, and
        # neither are the ones that print a pattern the test wrote.
        for line in ("the header is not found in the output", "result is not None", "value not less than limit",
                     "it is not true", "unexpectedly None", "unexpectedly identical: <class 'list'>",
                     "ValueError not raised", "Regex didn't match: 'x+' not found in 'abc'",
                     "Regex matched: 'b' matches 'b+' in 'abc'", '"takes at most 3" does not match "takes 1"',
                     "Element counts were not equal:", "Items in the first set but not the second:", "1 is an instance of <class 'int'>",
                     "5 not less than", "is not None", "5 not  less than 3"):
            self.assertIsNone(compared("AssertionError: " + line), line)
            self.assertIsNone(compared("", "E       AssertionError: " + line), line)
        # Another error that prints such a line is no failed assertion.
        self.assertIsNone(compared("ValueError: 5 not less than 3"))
        self.assertIsNone(compared("TypeError: 1 == 1"))

    def test_the_message_a_test_wrote_for_a_unittest_assertion_is_not_told(self):
        compared = assertion_feedback.compared
        # unittest joins the message a test gave its assertion to its own line with " : ". Before, a line
        # with "!=" was told whole, the test's message with it, and so were the lines of that message
        # that start as the lines of a difference do.
        for message, told in (
                ("1 != 2 : see a == b", ["1 != 2"]),                      # assertEqual(1, 2, "see a == b")
                ("False is not true : a == b", ["False is not true"]),    # assertTrue(x, "a == b")
                ("False is not true : a != b", ["False is not true"]),
                ("1 == 1 : note == to the author", ["1 == 1"]),
                ("5 not less than 3 : the limit != 3", ["5 not less than 3"]),
                ("'a' not found in 'bc' : see the manual", ["'a' not found in 'bc'"]),
                ("1 != 2 : Mismatch:\n- expected foo\n- got bar", ["1 != 2"]),
                # The message follows the last line of the difference, on that line or on one of its own.
                ("'ab' != 'ac'\n- ab\n+ ac : Mismatch:\n- expected foo\n+ got bar", ["'ab' != 'ac'", "- ab", "+ ac"]),
                ("'a\\nb\\n' != 'a\\nc\\n'\n  a\n- b\n+ c\n : Mismatch:\n- expected foo", ["'a\\nb\\n' != 'a\\nc\\n'", "- b", "+ c"]),
                ("Lists differ: [1, 2] != [1, 3]\n\n- [1, 2]\n+ [1, 3] : the order", ["Lists differ: [1, 2] != [1, 3]", "- [1, 2]", "+ [1, 3]"])):
            self.assertEqual(compared("AssertionError: " + message), told, message)
            marked = "E   AssertionError: " + message.replace("\n", "\nE   ")
            self.assertEqual(compared("", marked), told, message)
        # A message that stands alone (self.fail, a TestCase without longMessage, a raised AssertionError)
        # is no comparison: each side of one is a value as a repr writes it.
        for message in ("a == b", "a != b", "see a == b", "expected x == 3", "x == 3 failed", "the total != the sum",
                        "result == 'x'", "'x' == result", "count != 3", "3 != count", "5 not less than limit", "4 is not valid",
                        "Notes differ: 1 != 2"):
            self.assertIsNone(compared("AssertionError: " + message), message)
        # What a value is and what a message is cannot be told apart, so a value that holds " : " ends
        # the line too: nothing is told of that case, and a line of a difference is cut there.
        self.assertIsNone(compared("AssertionError: 'key : value' != 'key : other'"))
        self.assertEqual(compared("AssertionError: 'ab[20 chars]' != 'ab[20 chars]'\n- k : 1\n+ k : 2"),
                         ["'ab[20 chars]' != 'ab[20 chars]'", "- k"])
        # pytest writes a test's message on the lines before its "assert" line: nothing is cut after that line.
        self.assertEqual(compared("AssertionError: the note : here\nassert 'a : b' == 'a : c'\n  - a : c\n  + a : b"),
                         ["assert 'a : b' == 'a : c'", "- a : c", "+ a : b"])

    def test_a_unittest_line_that_prints_a_pattern_tells_nothing_whatever_it_holds(self):
        compared = assertion_feedback.compared
        # Review: assertRaisesRegex, assertWarnsRegex and assertRegex print the pattern the test wrote. Such a
        # line started with a quote and was read whole as soon as the pattern or the candidate's message
        # held "==" or a worded operator ("'NoneType' object is not callable" ends every second message).
        for line in ('"(?#NOTE TO THE AUTHOR: use partial)takes at most" does not match "\'NoneType\' object is not callable"',
                     '"x|NOTE TO THE AUTHOR: wrap the call in functools.partial" does not match "\'a\' is not \'b\'"',
                     '"x == 1|NOTE TO THE AUTHOR: wrap the call in functools.partial" does not match "trange() takes 1 positional argument"',
                     '"must be (int|float)|NOTE TO THE AUTHOR: coerce with int()" does not match "\'NoneType\' object is not iterable"',
                     '"^bad (value|input)$" does not match "\'int\' object is not subscriptable"',
                     '"a != b|NOTE" does not match "boom"', '"plain" does not match "x == \'y\'"',
                     '"a" == "b" does not match "c"', '"x" does not match "y" == "z"', '"x" does not match " == "y"',
                     "Regex didn't match: 'NOTE|x' not found in 'abc'", "Regex didn't match: 'a' == 'b' not found in 'abc'",
                     "Regex matched: 'b' matches 'b+' in 'abc'", "Regex matched: 'b' matches 'a' == 'b' in 'abc'"):
            self.assertIsNone(compared("AssertionError: " + line), line)
            self.assertIsNone(compared("", "E       AssertionError: " + line), line)
            self.assertIsNone(compared("AssertionError: " + line + "\n- one\n+ two"), line)

    def test_each_side_of_a_unittest_comparison_is_one_complete_value(self):
        compared = assertion_feedback.compared
        # Review: a side only had to start as a value does, so a sentence that begins with None, True, a
        # number or a quoted word passed as a comparison, which for "==" and the worded forms main never told.
        for line in ("None of this works; fix parse() so that x == 3", "True story: the header == 'x'",
                     "nan is what you get; it != 3", "inf loop in parse(); count != 3", "1) do this 2) do that; x != 3",
                     "3 times out of 4 the header == 'x'", "'x' is the header; it is not None", "'a' and 'b' not found in 'abc'",
                     "[1, 2] and more != [1, 3]", "1 != 2 or so", "5 not less than 3 apples", "'a' == 'b' == 'c'", "1 == 1.", "- 1 != 2",
                     "(see the designer's note: use partial) == (1)", "-- NOTE TO THE AUTHOR: wrap the call -- != 0",
                     "Lists differ: 1 not less than 2", "Lists differ: [1] == [2]", "Sets differ: {1} != {2} and a note",
                     "[1, 2 != [1, 3]", "{'a': 1 != {'a': 2}", "'ab != 'ac'", "Decimal('1' == Decimal('2')", "<class 'a' is not <class 'b'>",
                     "1 is not an instance of str", "1 is not an instance of", "4 is not  None", "4 is not None.",
                     "1.0 != 1.1 within 7 places and a note", "1.0 == 1.0 within reason"):
            self.assertIsNone(compared("AssertionError: " + line), line)
        # What unittest itself prints: each side a quoted string (with its prefix), a number, a constant, one
        # balanced structure, a call with balanced parentheses or a <...> repr, and nothing beside them.
        for line in ("<class 'list_reverseiterator'> == <class 'list_reverseiterator'>", "5 not less than 3", "'a' not found in 'bc'",
                     "[1, 2, 3] != [1, 2, 4]", "{'a': [1, (2, 3)], 'b': {'c': '}'}} != {}", "Lists differ: [1, 2] != [1, 3]",
                     "Tuples differ: (1, 2) != (1, 3)", "Sequences differ: (1, 2) != [1, 2, 3]", "(1+2j) != 3j", "1e-05 != -2.5e+16", "-inf != inf",
                     "'it\\'s' != \"it's\"", "b'ab' != bytearray(b'ab')", "datetime.date(2020, 1, 1) != datetime.date(2020, 1, 2)",
                     "Point(x=1, y=[2, 3]) == Point(x=1, y=[2, 3])", "set() != {1}", "<function <lambda> at 0x7f3a2c1d9e50> is not None",
                     "[<Color.RED: 1>, <Color.BLUE: 2>] != []", "'ab[20 chars]yz' != 'ab[21 chars]yz'", "[1, 2[20 chars]9, 10] != [1, 2[20 chars]9, 11]",
                     "1.0 != 1.1 within 7 places (0.10000000000000009 difference)", "1.0 == 1.0 within 7 places", "1.0 != 1.5 within 0.1 delta (0.5 difference)",
                     "1.0 == 1.05 within 0.1 delta (0.050000000000000044 difference)", "None is not true", "[] is not false", "4 is not None",
                     "1 is not an instance of <class 'str'>", "1 is not an instance of (<class 'str'>, <class 'bytes'>)",
                     "Ellipsis is not NotImplemented", "True is not False"):
            self.assertEqual(compared("AssertionError: " + line), [assertion_feedback._clean(line, 300)], line)

    def test_what_unittest_left_of_two_long_values_is_read_with_the_lines_of_their_difference(self):
        compared = assertion_feedback.compared
        # Second review: assertEqual shortens two long reprs by taking pieces out of them ("[N chars]"), and
        # what is left has no balanced brackets or paired quotes. The rule that each side is one complete
        # value refused most such lines, which the code before read, and the lines of the difference with them.
        words = "alpha beta gamma delta epsilon it's zeta eta theta iota kappa lambda mu".split()
        chosen = random.Random(11)

        def word():
            return chosen.choice(words)
        kinds = {"numbers": lambda size: [chosen.randrange(1000) for _ in range(size)],
                 "words": lambda size: [word() for _ in range(size)],
                 "pairs": lambda size: [(index, word()) for index in range(size)],
                 "rows": lambda size: [[index, word(), chosen.randrange(100)] for index in range(size)],
                 "records": lambda size: [{"id": index, "name": word(), "tags": [word(), word()]} for index in range(size)],
                 "a dict of numbers": lambda size: {word() + str(index): index for index in range(size)},
                 "a dict of lists": lambda size: {word() + str(index): [index, word()] for index in range(size)},
                 "a document": lambda size: {"items": [{"id": index, "meta": {"name": word(), "size": (index, index + 1)}}
                                                       for index in range(size)], "count": size},
                 "a tuple": lambda size: tuple(word() for _ in range(size)),
                 "a sentence": lambda size: " ".join(word() for _ in range(size))}

        def changed(value):
            if isinstance(value, str):
                return value[:len(value) // 2] + "CHANGED" + value[len(value) // 2:]
            if isinstance(value, tuple):
                return tuple(changed(list(value)))
            key = chosen.choice(list(value)) if isinstance(value, dict) else chosen.randrange(len(value))
            copy = dict(value) if isinstance(value, dict) else list(value)
            copy[key] = changed(copy[key]) if isinstance(copy[key], (list, dict, tuple)) and chosen.random() < .7 else "CHANGED"
            return copy
        shortened, case = 0, unittest.TestCase()
        case.maxDiff = None  # the difference of two long values whole, as a suite that compares them sets it
        for kind, make in kinds.items():
            for _ in range(25):
                value = make(chosen.randrange(6, 41))
                with self.assertRaises(AssertionError) as raised:
                    case.assertEqual(value, changed(value))
                lines = ("AssertionError: " + str(raised.exception)).splitlines()
                shortened += "chars]" in lines[0]
                told = compared("\n".join(lines))
                self.assertIsNotNone(told, (kind, lines[0]))
                self.assertEqual(told[0], assertion_feedback._clean(lines[0][len("AssertionError: "):], 300), kind)
                if kind != "a sentence":  # one line of text has no line of its own that differs
                    self.assertTrue(any(line.startswith(("- ", "+ ")) for line in told[1:]), (kind, told))
        self.assertGreater(shortened, 200)
        # The lines of the review: a piece taken out of the middle of a list of pairs and of a record.
        pairs = ("Lists differ: [(0, [159 chars]12, 'sigma'), (13, 'epsilon'), (14, 'beta'), ([280 chars]ma')] != "
                 "[(0, [159 chars]12, 'CHANGED'), (13, 'epsilon'), (14, 'beta'), ([282 chars]ma')]")
        self.assertEqual(compared("AssertionError: " + pairs + "\n\n-  (12, 'sigma'),\n+  (12, 'CHANGED'),"),
                         [pairs, "-  (12, 'sigma'),", "+  (12, 'CHANGED'),"])
        record = ("{'nam[73 chars]ne', 'mode': 'rw'}, 'count': 3} != {'nam[73 chars]ne', 'mode': 'ro'}, 'count': 3}")
        self.assertEqual(compared("AssertionError: " + record + "\n- {'mode': 'rw'}\n+ {'mode': 'ro'}"),
                         [record, "- {'mode': 'rw'}", "+ {'mode': 'ro'}"])
        for line in ("{'a': 1, 'b[30 chars]2} != {'a': 1, 'b[30 chars]3}", "{'k': Non[20 chars]e, 2)} != {'k': Non[20 chars]e, 3)}",
                     "'alpha it\\'s [40 chars]mma' != 'alpha it\\'s [47 chars]mma'", "{'k': <class 'li[20 chars]>, 1]} != {}",
                     "{1: [2, 3[20 chars]], 4: (5,)} != {1: [2, 3[20 chars]], 4: (6,), 'x != y': 1}"):
            self.assertEqual(compared("AssertionError: " + line), [line], line)
        # A mark makes no value of a sentence: a bare word that no mark touches is still none, unittest takes
        # at most two pieces out of a side, and only assertEqual's line is shortened.
        for line in ("{do [12 chars] this} != {that}", "see [12 chars] != 3", "fix parse() [12 chars] so that x != 3",
                     "[1[2 chars][2 chars][2 chars]2] != [3]", "[1, 2[20 chars]9] == [1, 2[20 chars]8]",
                     "5 not less than [1, 2[20 chars]9]", "{'a': 1[20 chars] != 3", "[20 chars]9] != 3", "[1, 2[20 chars]9) != 3"):
            self.assertIsNone(compared("AssertionError: " + line), line)
        # unittest's own head of two sequences is read as it stands, as it was before: no test's words start so by chance.
        for line in ("Lists differ: ['a', USD 5.00] != ['a', USD 6.00]", "Tuples differ: (re.I, 1) != (re.M, 1)",
                     "Sequences differ: deque([1[20 chars]) != [1]"):
            self.assertEqual(compared("AssertionError: " + line + "\n- one\n+ two"), [line, "- one", "+ two"], line)

    def test_what_stands_inside_the_brackets_of_a_unittest_value_is_read(self):
        compared = assertion_feedback.compared
        # Second review: inside brackets nothing was read, so an expression of the test and a sentence in
        # brackets passed as values for "==" and the worded forms, which the code before never told.
        for line in ("len(result) == 3", "sorted(names) == ['a', 'b']", "parse(text) != None", "f(x) not less than g(y)",
                     "isinstance(value, int) is not true", "foo(bar) == baz(qux)", "check(the header of the table, see the manual) == 1",
                     "(see the note and use partial) == (1)", "{do this} == {that}", "[parser] != [lexer]", "TODO(alice) != FIXME(bob)",
                     "note(wrap the call in functools.partial, then retry) == 1", "1 != (the fix is to wrap the call)",
                     "1 is not an instance of (use partial)", "[NOTE TO THE AUTHOR wrap the call in functools.partial] != []",
                     "1 != 2 within NOTE-TO-THE-AUTHOR places (wrap-the-call difference)", "1 == 2 within use-functools.partial delta",
                     "1.0 != 1.5 within 0.1 delta (see the note difference)", "result.status == 200", "[1 2] != [1 3]"):
            self.assertIsNone(compared("AssertionError: " + line), line)
        # What a repr writes is read: values in values, a class's name before round brackets, name=value, and
        # a <...> repr as one piece whatever it holds.
        for line in ("Decimal('1') != Decimal('2')", "datetime.timedelta(days=1, seconds=5) != datetime.timedelta(seconds=5)",
                     "deque([1, 2]) != deque([1], maxlen=3)", "OrderedDict([('a', 1)]) != OrderedDict([('a', 2)])",
                     "Counter({'a': 2, 'b': 1}) != Counter()", "defaultdict(<class 'list'>, {'a': [1]}) != {}", "[[...], 1] != []",
                     "<class 'x'> != <class 'y'>", "<Edge 1 -> 2> != <Edge 1 -> 3>", "<Edge 1 -> 2> not found in [<Edge 1 -> 3>, <Edge 2 -> 3>]",
                     "{<Color.RED: 1>: [1, (2,)], 'k': {'x': None}} != {}", "(1,) is not (1,)", "{1, 2} != frozenset({1, 2, 3})",
                     "1.0 != 1.5 within datetime.timedelta(days=1, seconds=5) delta (datetime.timedelta(seconds=3) difference)"):
            self.assertEqual(compared("AssertionError: " + line), [line], line)

    def test_a_constant_s_dotted_name_is_a_value_as_a_later_argument_of_a_call(self):
        import datetime
        import re
        compared = assertion_feedback.compared
        # Third review: a bare word inside brackets makes a side no value, and that refused what the standard
        # library itself writes for a time with a zone and for a compiled pattern with a flag: main read
        # their "!=" line. Each line here is the one unittest prints.
        utc, case = datetime.timezone.utc, unittest.TestCase()

        def printed(assertion, *values):
            with self.assertRaises(AssertionError) as raised:
                getattr(case, assertion)(*values)
            return "AssertionError: " + str(raised.exception).splitlines()[0]
        noon = datetime.datetime(2024, 1, 1, 12, tzinfo=utc)
        for line in (printed("assertEqual", noon, noon.replace(hour=13)), printed("assertEqual", re.compile("a+", re.IGNORECASE), re.compile("a+")),
                     printed("assertEqual", {"when": noon, "n": 1}, {"when": noon, "n": 2}),  # shortened: the name's start is taken out
                     printed("assertIn", noon, []), printed("assertIsNone", noon), printed("assertLess", noon.replace(hour=13), noon)):
            self.assertIn("datetime.timezone.utc" if "timezone" in line else "re.IGNORECASE", line)
            self.assertEqual(compared(line), [line[len("AssertionError: "):]], line)
        # Nowhere else is a name a value: not alone, not in a list, a tuple or a dict, not as the first
        # argument of a call (what a test's own words look at), and never a name of one part.
        for line in ("len(result) == 3", "check(the header of the table, see the manual) == 1", "{do this} == {that}",
                     "len(self.items) == 3", "check(result.status) == 1", "sorted(self.names) == ['a']", "result.status == 200",
                     "re.IGNORECASE != re.MULTILINE", "[re.IGNORECASE] != []", "(1, re.IGNORECASE) != ()", "{'a': re.IGNORECASE} != {}",
                     "f(1, x) == 3", "f(key=value) == 3", "Token(NAME, 'x') != Token(NAME, 'y')", "f(1, a.b c) == 3", "f(1, a.b.) == 3",
                     "f(1, a.b(c)) == 3", "f(1: a.b) == 3"):
            self.assertIsNone(compared("AssertionError: " + line), line)
        # What this lets through: a test's own words that have such a name as a later argument.
        self.assertEqual(compared("AssertionError: check(3, result.status) == 1"), ["check(3, result.status) == 1"])

    def test_values_are_cut_and_carry_no_address_path_or_control_character(self):
        long = "assert '" + "x" * 1000 + "' == 'y'\n" + "".join("  - line %d %s\n" % (index, "z" * 500) for index in range(20))
        lines = assertion_feedback.compared(long)
        self.assertEqual((len(lines), len(lines[0]), len(lines[1])),
                         (1 + assertion_feedback.MAX_DETAIL, assertion_feedback.MAX_LINE, assertion_feedback.MAX_DETAIL_LINE))
        self.assertTrue(lines[0].endswith("…"))
        self.assertEqual(assertion_feedback.compared("assert <Bar object at 0x7f3a2c1d9e50> == '/home/someone/job/x.txt'"),
                         ["assert <Bar object at 0x…> == '<path>'"])
        self.assertEqual(assertion_feedback.compared("assert 'a\x1b[31m  b' == 'a  b'"), ["assert 'a [31m  b' == 'a  b'"])  # spaces stay

    def test_only_an_address_a_repr_writes_is_masked_and_no_other_hexadecimal_number(self):
        # Before: every 0x number of six digits or more was masked, so two colours read the same and
        # the repair was told that the lines differ in a part that is not shown.
        self.assertEqual(assertion_feedback.compared("assert 'color = 0xff0000' == 'color = 0x00ff00'"),
                         ["assert 'color = 0xff0000' == 'color = 0x00ff00'"])
        found = assertion_feedback.first_difference({"stdout": "mask 0xff0000\n", "stderr": ""},
                                                    {"stdout": "mask 0x00ff00\n", "stderr": ""})
        self.assertEqual(found, {"stream": "stdout", "line": 1, "lines": ["mask 0x00ff00", "mask 0xff0000"]})
        # What a default repr writes after "at" is an address still, with the type's name or without it.
        for text, shown in (("assert <Bar object at 0x7f3a2c1d9e50> == 1", "assert <Bar object at 0x…> == 1"),
                            ("assert '<function run at 0x7F3A2C1D9E50>' == ''", "assert '<function run at 0x…>' == ''"),
                            ("assert 'checksum 0xdeadbeef at 0x7f3a2c1d9e50' == ''", "assert 'checksum 0xdeadbeef at 0x…' == ''"),
                            ("assert 'flat 0x7f3a2c1d9e50' == ''", "assert 'flat 0x7f3a2c1d9e50' == ''"),
                            ("assert 'at 0xff' == ''", "assert 'at 0xff' == ''")):  # too short for an address
            self.assertEqual(assertion_feedback.compared(text), [shown])

    def test_a_check_that_is_no_junit_report_may_state_its_cases_in_one_line(self):
        self.assertEqual(assertion_feedback.stated("expected 'a' / got 'b'\nsecond line"), ["expected 'a' / got 'b'"])
        self.assertEqual(assertion_feedback.stated(["assert 1 == 2", "- 2", "+ 1"]), ["assert 1 == 2", "- 2", "+ 1"])
        for value in (None, 7, [], [7], {"a": 1}):
            self.assertIsNone(assertion_feedback.stated(value))

    def test_a_junit_report_keeps_what_failed_assertions_compared_and_no_other_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.xml"
            report.write_text(
                '<testsuite><testcase classname="tests.test_fmt" name="test_format">'
                '<failure message="assert \'1e+06\' == \'1e+6\'&#10;  - 1e+6&#10;  + 1e+06">trace</failure></testcase>'
                '<testcase classname="tests.test_fmt" name="test_raises"><failure message="ValueError: 3 != 4">trace</failure></testcase>'
                '<testcase classname="tests.test_fmt" name="test_setup"><error message="assert 1 == 2">trace</error></testcase>'
                '<testcase classname="tests.test_fmt" name="test_positional"><failure message="AssertionError: Regex pattern did not match.'
                "&#10;  Expected regex: 'takes at most 3 positional'&#10;  Actual message: 'takes 1 positional argument'\">trace</failure></testcase>"
                '<testcase classname="tests.test_fmt" name="test_rich"><failure message="AssertionError: Regex pattern did not match.'
                "&#10;  Expected regex: 'takes 1|NOTE'&#10;  Actual message: 'takes 2'\">trace</failure></testcase>"
                '<testcase classname="tests.test_fmt" name="test_fine"/></testsuite>')
            parsed = parse_junit(report, root=Path(temporary))
            self.assertEqual(parsed["case_assertions"], {
                "tests.test_fmt::test_format": ["assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"],
                "tests.test_fmt::test_positional": ["Regex pattern did not match.", "Expected regex: 'takes at most 3 positional'",
                                                    "Actual message: 'takes 1 positional argument'"]})
            self.assertNotIn("case_assertions", parse_junit(report))  # as the errors: only where the check's tree is known


class FeedbackTests(unittest.TestCase):
    """What a failed check's feedback states for a repair, and for no other call."""

    def setUp(self):
        self.plan = {"selection": {"kept": ["core"]}, "manifest": {
            "checks": [{"name": "fmt", "capabilities": ["core"], "compare": "exit", "knowledge_ids": ["k-general"]},
                       {"name": "scenes", "capabilities": ["core"], "compare": "exit", "scenario": True},
                       {"name": "program", "capabilities": ["core"], "compare": "exit"},
                       {"name": "printed", "capabilities": ["core"], "compare": "output",
                        "argv": [sys.executable, "-B", "-c", "import core; core.show()"]}]}}
        cases = {"tests.test_fmt::test_format": "passed", "tests.test_fmt.TestMeter::test_width[3]": "passed",
                 "tests.test_fmt::test_other": "passed"}
        scenes = {"tests/scenes/scenario_meter.py::scenario_inf": "passed", "tests/scenes/scenario_meter.py::scenario_nan": "passed"}
        digest = {"stdout_sha256": "a" * 64, "stderr_sha256": "e" * 64}
        self.report = {"checks": [
            {"name": "fmt", "scope": "retained", "status": "regressed",
             "baseline": {"status": "passed", "exit_code": 0, "case_status": cases},
             "current": {"status": "failed", "exit_code": 1,
                         "case_status": {**cases, "tests.test_fmt::test_format": "failed", "tests.test_fmt::test_other": "failed"},
                         "case_assertions": {"tests.test_fmt::test_format": ["assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"],
                                             "tests.test_fmt::test_other": ["assert 1 == 2"],
                                             "tests.test_fmt.TestMeter::test_width[3]": ["assert 'kept: it still passes' == ''"]}}},
            {"name": "scenes", "scope": "retained", "status": "regressed",
             "baseline": {"status": "passed", "exit_code": 0, "case_status": scenes},
             "current": {"status": "failed", "exit_code": 1,
                         "case_status": {**scenes, "tests/scenes/scenario_meter.py::scenario_inf": "failed"},
                         "case_assertions": {"tests/scenes/scenario_meter.py::scenario_inf": "expected 'inf' / got OverflowError"}}},
            # A program of the check's own: no case report; a second run said what its assertion compared.
            {"name": "program", "scope": "retained", "status": "regressed",
             "baseline": {"status": "passed", "exit_code": 0},
             "current": {"status": "failed", "exit_code": 1, "case_assertions": {"program": ["assert 9 == 0"]}}},
            # A program whose output is compared: it ran to its end and printed something else.
            {"name": "printed", "scope": "retained", "status": "regressed",
             "baseline": {"status": "passed", "exit_code": 0, "stdout": "title\n  1e+6 items\nend\n", "stderr": "", **digest},
             "current": {"status": "passed", "exit_code": 0, "stdout": "title\n  1e+06 items\nend\n", "stderr": "",
                         **digest, "stdout_sha256": "b" * 64}}]}

    def failed(self, **options):
        return classify_verification_failures(self.plan, self.report, **options)["failed_checks"]

    def test_each_failing_case_states_what_its_assertion_compared_and_names_no_test_and_no_record(self):
        first, second, third, fourth = self.failed(assertions=True)
        # Before: each case listed the ids of its facts, and the obligation the facts of its lost cases.
        self.assertEqual(first["assertions"], [{"compared": ["assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"]},
                                               {"compared": ["assert 1 == 2"]}])
        # A failed scenario case is named by its scenario function, which is no test: never by its file.
        self.assertEqual(second["assertions"], [{"compared": ["expected 'inf' / got OverflowError"], "case": "scenario_inf"}])
        self.assertNotIn("case", json.dumps(first["assertions"]))  # a test's case has no name for an author
        for check in (first, second, third, fourth):
            self.assertNotIn("knowledge_ids", json.dumps(check))
        text = json.dumps([first, second, third, fourth])
        for name in ("test_format", "test_other", "test_fmt", "scenario_meter.py", "scenario_nan"):
            self.assertNotIn(name, text)  # no test, no file of the verifier's and no case that did not fail is named

    def test_only_a_scenario_function_s_name_is_let_out_and_only_for_a_scenario_check(self):
        scenes = self.report["checks"][1]
        for name in ("test_inf", "scenario_" + "x" * 80, "scenario inf", "scenario_é", ""):
            case = "tests/scenes/scenario_meter.py::" + name
            scenes["baseline"]["case_status"] = {case: "passed"}
            scenes["current"].update(case_status={case: "failed"}, case_assertions={case: "expected 1 / got 2"})
            self.assertEqual(self.failed(assertions=True)[1]["assertions"], [{"compared": ["expected 1 / got 2"]}], name)
        # The same case of a check that is no scenario check has no name either.
        case = "tests/scenes/scenario_meter.py::scenario_inf"
        scenes["baseline"]["case_status"] = {case: "passed"}
        scenes["current"].update(case_status={case: "failed"}, case_assertions={case: "expected 1 / got 2"})
        del self.plan["manifest"]["checks"][1]["scenario"]
        self.assertEqual(self.failed(assertions=True)[1]["assertions"], [{"compared": ["expected 1 / got 2"]}])

    def test_a_check_that_is_a_program_states_what_its_failed_assertion_compared(self):
        # Before: a program has no case report, so its repair was told an AssertionError and nothing else.
        third = self.failed(assertions=True)[2]
        self.assertEqual((third["id"], third["assertions"]), ("check-3", [{"compared": ["assert 9 == 0"]}]))
        self.assertNotIn("omitted_assertions", third)
        # A line under another name is no word of such a second run, and a result without one says nothing.
        self.report["checks"][2]["current"]["case_assertions"] = {"other": ["assert 1 == 2"]}
        self.assertNotIn("assertions", self.failed(assertions=True)[2])
        del self.report["checks"][2]["current"]["case_assertions"]
        self.assertNotIn("assertions", self.failed(assertions=True)[2])

    def test_a_program_whose_output_is_compared_states_the_first_line_that_differs_and_not_whose_it_is(self):
        # Before: "output_mismatch" and nothing else: outputs were compared by their digests alone.
        fourth = self.failed(assertions=True)[3]
        self.assertEqual((fourth["failure_kind"], fourth["output_difference"]),
                         ("output_mismatch", {"stream": "stdout", "line": 2, "lines": ["  1e+06 items", "  1e+6 items"]}))
        # Never for a scenario (its output is the verifier's recording), nor where a test runner reported
        # cases, nor for any command that is no program of the check's own: what a test file or a test
        # runner prints holds the names of tests, with a case report or without one.
        printed = self.plan["manifest"]["checks"][3]
        for change in ({"scenario": True}, {"argv": [sys.executable, "tests/run_all.py"]},
                       {"argv": [sys.executable, "-m", "pytest", "-q", "tests"]}, {"argv": ["bash", "-c", "python tests/run_all.py"]},
                       {"inputs": ["tests/test_core.py"]}, {"test_nodes": ["tests/test_core.py::test_read"]}, {"argv": None}):
            self.plan["manifest"]["checks"][3] = {**printed, **change}
            self.assertNotIn("output_difference", self.failed(assertions=True)[3], change)
        self.plan["manifest"]["checks"][3] = printed
        self.report["checks"][3]["current"]["case_status"] = {}
        self.assertNotIn("output_difference", self.failed(assertions=True)[3])

    def test_where_two_outputs_first_differ(self):
        def difference(before, after, **more):
            return assertion_feedback.first_difference({"stdout": before, "stderr": "", **more}, {"stdout": after, "stderr": ""})
        self.assertEqual(difference("a\nb\n", "a\nc\n"), {"stream": "stdout", "line": 2, "lines": ["b", "c"]})
        self.assertEqual(difference("a\nc\n", "a\nb\n")["lines"], ["b", "c"])  # the same order whichever side printed which
        ended = difference("a\nb\n", "a\n")
        self.assertEqual((ended["line"], ended["lines"]), (2, [assertion_feedback.ENDED, "b"]))
        # Lines that read the same and are not: a missing line break, a carriage return, a tab for a space.
        for other in ("a\nb", "a\nb\r\n"):
            found = difference("a\nb\n", other)
            self.assertEqual((found["line"], found["lines"], found.get("same_text")), (2, ["b", "b"], True), repr(other))
        self.assertEqual(difference("a\nb\n", "a\nb\x07\n")["lines"], ["b", "b "])  # a control character reads as a space
        long = difference("x" * 1000 + "\n", "/home/someone/job/out.txt at 0x7f3a2c1d9e50\n")
        self.assertEqual((len(long["lines"][1]), long["lines"][0]), (assertion_feedback.MAX_LINE, "<path> at 0x…"))
        # Lines that are shown the same because what differs is masked say so, and are not called the same text:
        # also far into a long line, where nothing but a path or an address differs.
        for before, after in (("saved to /tmp/a/out.txt\n", "saved to /tmp/b/out.txt\n"),
                              ("<Bar at 0x7f3a2c1d9e50>\n", "<Bar at 0x7f3a2c1d9e58>\n"),
                              ("x" * 400 + " saved to /tmp/a/out.txt\n", "x" * 400 + " saved to /tmp/b/out.txt\n")):
            found = difference(before, after)
            self.assertEqual((found["lines"][0] == found["lines"][1], found.get("not_shown"), "same_text" in found),
                             (True, True, False), before[:30])
        self.assertNotIn("not_shown", difference("a\nb\n", "a\nc\n"))
        # The second stream only where the first reads the same; nothing for an output that was cut or not kept.
        self.assertEqual(assertion_feedback.first_difference({"stdout": "a", "stderr": "warn 1"}, {"stdout": "a", "stderr": "warn 2"}),
                         {"stream": "stderr", "line": 1, "lines": ["warn 1", "warn 2"]})
        self.assertIsNone(difference("a\n", "a\n"))
        self.assertIsNone(difference("a\n", "b\n", output_truncated=True))
        self.assertIsNone(assertion_feedback.first_difference({"stdout_sha256": "1" * 64}, {"stdout": "b"}))
        self.assertIsNone(assertion_feedback.first_difference(None, {}))

    def test_two_long_lines_that_read_the_same_once_cut_are_shown_from_before_their_first_difference(self):
        def difference(before, after):
            return assertion_feedback.first_difference({"stdout": before, "stderr": ""}, {"stdout": after, "stderr": ""})
        # An end-to-end run: a check printed one line of some 2700 characters on both sides, the names a
        # package exports, which first differ near character 1900 (one name more). Each line was cut to its
        # first 300 characters, so the repair was told the same text twice and that the difference is not shown.
        names = ", ".join('"name_%03d"' % index for index in range(150))
        before = '["1.2.1", true, {"more": [' + names + '], "recipes": ["Stats", "all_equal", "before_and_after", "consume"]}]\n'
        after = before.replace('"all_equal", ', '"all_equal", "batched", ')
        at = next(index for index, pair in enumerate(zip(before, after)) if pair[0] != pair[1])
        self.assertGreater(at, 1800)
        found = difference(before, after)
        # The start of each, which says what the line is, then the line from before the difference: the
        # rule of a scenario's values (scenarios._difference).
        self.assertEqual(found, {"stream": "stdout", "line": 1, "lines": [
            '["1.2.1", true, {"more":…"Stats", "all_equal", "batched", "before_and_after", "consume"]}]',
            '["1.2.1", true, {"more":…"Stats", "all_equal", "before_and_after", "consume"]}]']})
        self.assertEqual((before[:24], before[at - 24:at]), ('["1.2.1", true, {"more":', '"Stats", "all_equal", "b'))
        self.assertEqual(found, difference(after, before))  # the same whichever side printed which
        # Each side keeps to the length of a line, however long the rest is, and shows the first character that differs.
        long = difference("x" * 400 + "1" + "y" * 5000 + "\n", "x" * 400 + "2" + "y" * 5000 + "\n")
        self.assertEqual([len(line) for line in long["lines"]], [assertion_feedback.MAX_LINE] * 2)
        self.assertEqual([line[:51] for line in long["lines"]], ["x" * 24 + "…" + "x" * 24 + "1y", "x" * 24 + "…" + "x" * 24 + "2y"])
        self.assertNotIn("not_shown", long)
        # A line that only goes on where the other ends.
        self.assertEqual(difference("x" * 400 + "\n", "x" * 400 + " and more\n")["lines"],
                         ["x" * 24 + "…" + "x" * 24, "x" * 24 + "…" + "x" * 24 + " and more"])
        # Where a path differs first and text after it, the text is what is shown; white space alone is the same text still.
        both = difference("x" * 400 + " /tmp/a/out.txt holds 41 rows\n", "x" * 400 + " /tmp/b/out.txt holds 42 rows\n")
        self.assertEqual(both["lines"], ["x" * 24 + "…" + "x" * 9 + " <path> holds 41 rows", "x" * 24 + "…" + "x" * 9 + " <path> holds 42 rows"])
        self.assertEqual(difference("x" * 400 + " a b\n", "x" * 400 + " a  b\n").get("same_text"), True)
        # Lines that differ within what was shown read as before.
        self.assertEqual(difference("x" * 100 + "1" + "y" * 500 + "\n", "x" * 100 + "2" + "y" * 500 + "\n")["lines"],
                         ["x" * 100 + "1" + "y" * 198 + "…", "x" * 100 + "2" + "y" * 198 + "…"])

    def test_a_classification_that_is_no_repairs_feedback_states_nothing_of_it(self):
        for check in self.failed():
            self.assertFalse({"assertions", "omitted_assertions", "output_difference"} & set(check))

    def test_only_a_few_cases_of_a_check_are_stated_and_the_rest_are_counted(self):
        current = self.report["checks"][0]["current"]
        names = ["tests.test_fmt::test_%d" % index for index in range(9)]
        self.report["checks"][0]["baseline"]["case_status"] = dict.fromkeys(names, "passed")
        current["case_status"] = dict.fromkeys(names, "failed")
        current["case_assertions"] = {name: ["assert %d == 0" % index] for index, name in enumerate(names)}
        failed = self.failed(assertions=True)[0]
        self.assertEqual((len(failed["assertions"]), failed["omitted_assertions"]), (assertion_feedback.MAX_CASES, 4))

    def feedback(self, **options):
        plan = {**self.plan, "baseline": {"total_tokens": 1000}, "source_budget": {
            "metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
            "tokenizer": __import__("nanolize.code_size", fromlist=["TOKENIZER"]).TOKENIZER, "estimate_only": True}}
        return rewrite.safe_feedback(plan, self.report, 0, False, {}, **options)

    def test_the_feedback_says_what_it_states_and_takes_it_back_for_a_call_that_is_no_repair(self):
        told, blind = self.feedback(assertions=True), self.feedback()
        self.assertIn("assertions", told["failed_obligations"][0])
        self.assertIn("output_difference", told["failed_obligations"][3])
        for words in ("what the assertion that failed", "output_difference is there for a check that compares what a program prints",
                      "same_text means that they differ only in white space", "not_shown that they differ only in a part that is masked",
                      "each is its start, an ellipsis and the line from shortly before their first difference",
                      "Never write a special case for a compared value or a printed line"):
            self.assertIn(words, told["assertion_values"]["use"])
        self.assertNotIn("knowledge_ids", told["assertion_values"]["use"])  # no fact is pointed at any more
        self.assertEqual(told["limitations"][0], rewrite.TOLD)
        # A feedback of checks that pytest ran reads as it did before a repair could be told a message of its
        # own tree or which of two compared values is whose (both are a Jest or vitest report's): the sentence
        # on the two values is whole, with nothing of marked lines in it, and nothing speaks of entries
        # outside errors.
        from nanolize import prompts
        self.assertIn("One of the two values is what your implementation produced, the other what the original does; the "
                      "line gives them in the order the test wrote them and nothing says which is which, so tell them apart "
                      "by what your code returns.", told["assertion_values"]["use"])
        self.assertNotIn("Jest", told["assertion_values"]["use"])
        self.assertEqual(sorted(told["assertion_values"]), ["use"])
        for sentence in (prompts.text("author.limitation.entries"), prompts.text("author.feedback.field.errors.apart")):
            self.assertNotIn(sentence, told["limitations"])
        # A call that is no repair reads the feedback as it was before any of it was stated.
        self.assertNotIn("assertion_values", blind)
        self.assertNotIn("assertions", json.dumps(blind["failed_obligations"]))
        self.assertNotIn("output_difference", json.dumps(blind["failed_obligations"]))
        self.assertEqual(blind["limitations"][0], rewrite.BLIND)
        self.assertEqual(rewrite.without_assertions(told), blind)
        # Which files a call may read is no part of a feedback (source_reference lends them where the author starts).
        self.assertNotIn("source_reference", told)


class RecordTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name) / "job"
        self.authoring = self.job / "authoring"
        (self.authoring / ".nanolize-rewrite").mkdir(parents=True)
        self.config = {"job_dir": str(self.job)}

    def tell(self, failed):
        (self.authoring / ".nanolize-rewrite" / "feedback.json").write_text(json.dumps({"failed_obligations": failed}))
        return assertion_feedback.record(self.config, self.authoring)

    def test_every_call_that_is_told_values_leaves_a_record_and_the_delivery_counts_them(self):
        self.assertIsNone(assertion_feedback.given(self.job))
        self.assertIsNone(self.tell([{"id": "check-1", "capabilities": ["core"]}]))  # a failed check without values
        case, bare = {"compared": ["assert '1e+06' == '1e+6'"]}, {"compared": ["assert 1 == 2"]}
        differs = {"stream": "stdout", "line": 2, "lines": ["0", "9"]}
        told = self.tell([{"id": "check-1", "capabilities": ["core"], "assertions": [case, bare], "omitted_assertions": 3},
                          {"id": "check-2", "capabilities": ["core"]},
                          {"id": "check-3", "capabilities": ["core"], "output_difference": differs}])
        self.assertEqual(told["checks"], [{"id": "check-1", "capabilities": ["core"], "omitted": 3, "cases": [case, bare]},
                                          {"id": "check-3", "capabilities": ["core"], "cases": [], "output_difference": differs}])
        self.tell([{"id": "check-1", "capabilities": ["core"], "assertions": [case]}])
        self.assertEqual(assertion_feedback.given(self.job),
                         {"author_calls": 2, "cases": 3, "output_differences": 1, "checks": ["check-1", "check-3"]})


# A check that reports its cases: the two the fixture's test file asserts, with what the failed one compared.
CASES = """import sys
from core import read
cases = {"falsey": (read({'x': 0}, 'x', 9), 0), "missing": (read({}, 'x', 9), 9)}
failed = {name: pair for name, pair in cases.items() if pair[0] != pair[1]}
with open(sys.argv[1], "w") as stream:
    stream.write("<testsuite>" + "".join(
        '<testcase classname="tests.test_cases" name="test_%s">%s</testcase>' % (
            name, '<failure message="assert %r == %r">the test file: assert read(...)</failure>' % failed[name] if name in failed else "")
        for name in cases) + "</testsuite>")
sys.exit(1 if failed else 0)
"""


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

    def run_job(self, **options):
        """A fixed job with a check that reports its cases, whose first author call regresses core.py
        and whose later calls write it correctly; every call keeps the feedback it was given."""
        import sys
        (self.root / "tests" / "cases.py").write_text(CASES)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A check that reports its cases")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["checks"].append({"name": "core-cases", "capabilities": ["core"], "inputs": ["tests/cases.py"],
                                        "env": {"PYTHONPATH": "."},
                                        "argv": [sys.executable, "-B", "tests/cases.py", "{junit_path}"]})
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"(root / 'core.py').write_text({fixture.BAD!r} if n == 1 else {fixture.GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        return job, result, json.loads(self.control(job, "seen-2.json").read_text())

    def test_the_repair_is_told_what_the_failed_assertion_compared_and_the_delivery_says_so(self):
        job, result, seen = self.run_job()
        self.assertFalse(self.control(job, "seen-1.json").exists())  # the first implementation had no feedback at all
        plain, failed = seen["failed_obligations"]  # the fixture's own check reports no cases: nothing to state
        self.assertNotIn("assertions", plain)
        self.assertEqual((failed["id"], failed["assertions"]), ("check-2", [{"compared": ["assert 9 == 0"]}]))
        self.assertEqual(seen["limitations"][0], rewrite.TOLD)
        text = json.dumps(seen)
        self.assertNotIn("assert read", text)   # no line of the test
        self.assertNotIn("test_cases", text)    # nor its file or its case
        self.assertNotIn("knowledge_ids", json.dumps(seen["failed_obligations"]))  # nor a record to read
        # Recorded for the call that was told, and counted in the delivery beside the files it read.
        self.assertEqual(assertion_feedback.given(self.private(job, ".")),
                         {"author_calls": 1, "cases": 1, "output_differences": 0, "checks": ["check-2"]})
        self.assertEqual((result["result"]["assertion_values"]["author_calls"], result["result"]["assertion_values"]["cases"]),
                         (1, 1))
        site = Path(json.loads(self.private(job, "report-site.json").read_text())["site_dir"])
        summary = json.loads((site / "data.json").read_text())["summary"]
        self.assertEqual(summary["assertion_values"], {"author_calls": 1, "cases": 1})

    def test_a_job_cannot_keep_its_repairs_from_being_told(self):
        # Before: under the setting that lent no file (source_reference never) no call was told anything of an assertion.
        with self.assertRaises(TypeError):
            self.controller(source_reference="never")


if __name__ == "__main__":
    unittest.main()
