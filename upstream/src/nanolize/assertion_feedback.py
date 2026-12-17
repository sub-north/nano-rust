# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a failed assertion compared, told to the repair of the capability whose check failed.

A failed check tells its author the type of the error and where the author's own code failed.
Where that is not enough (a test that compares a whole line of output, of which the knowledge says
that it "starts with the TH directive"), the author repairs by guessing: in one job three repairs
of the same two cases changed nothing and cost over two million tokens. So a repair is also told
what the failed assertion itself compared: the two values, as the test runner printed them.

That changes the rule that failure messages stay with the verifier, so it is held to four limits.

- Only a repair: an implementation, an optimization and a review are told nothing of it
  (rewrite.safe_feedback states the values for a job's feedback; job_tools.authoring removes them
  from the feedback of a call that is no repair).
- Only what the assertions of failing cases compared, never test source: the runner's comparison
  line (pytest's ``assert 3 == 4``, unittest's ``3 != 4`` or ``5 not less than 3``) and the lines
  of its difference, each cut to a fixed length (compared). The message a test wrote for its
  assertion, the lines in which pytest explains where a value came from (they quote the test's
  expressions) and every other kind of error are left out. At most MAX_CASES cases of a check.
  One comparison has no two values: a test that expects an error whose message matches a pattern
  (``pytest.raises(X, match=...)``) fails with the pattern and the message the candidate's error
  had. The pattern is text of the test, so it is told only where it is plain text
  (plain_pattern): such a pattern is a piece of the original's own message, where one with
  alternatives, groups, comments or flags could carry a sentence of its designer's.
- A record: every author call that was told values leaves one in the job directory (record), and
  the delivery says how many calls and cases there were (given), as it does for original files.
- No name of a test. A case is one of a few without a name, with one exception: a failed case of
  a scenario check is named by its scenario function (scenarios.case_name), which is no test and
  says which use of the capability the case exercises.

What this costs: the candidate runs inside the check and returns one of the two values, so a
candidate can put text of its choosing into the feedback, a few hundred characters a case. That
is why only assertions count, the lines are cut, the cases are few and every hand-out is recorded.
An author can also fit its code to a value instead of repairing the rule behind it; checks it has
never seen (a replay of the tests that were left out) are what shows that.

A scenario check states its failing cases itself. Its recording stays in the job's private state
and no author is given it as a whole; for a case that fails on a candidate, one bounded line of
what was recorded and what was observed reaches the feedback of a repair, recorded like every
such hand-out.

Two kinds of check have no case report to read this from, and are told the same way.

- A check that is a program of its own (``python -c "... assert f(2) == 4"``): where it failed on
  a candidate in an assertion, a second run of it, which is no evidence, says what that assertion
  compared (probe_diagnosis), and the line stands for the whole check.
- A check that compares what such a program prints: where the candidate's output differs from the
  original's, the repair is told where they first differ, the stream, the line's number and that
  line of both (first_difference): one line of each, cut like every other (from a little before
  their first difference where two long lines read the same from their start), never the output and
  never a difference with its sides marked. The original's output for an input the author does
  not see is the expected half of a verifier's test, so this line is under the same limits.

A third kind has no case report and is told nothing of this: a check that unittest itself runs
(``python -m unittest``). unittest prints what each failed test compared, under the test's
heading, and that was read for a while. It is not: the printed report is free text that the
test, the code under test and unittest all write into (the message a test gives its assertion,
what a program printed that the test ran, what a buffered run captured, the errors Python
chains), and it has to keep the rule that nothing a test's designer wrote reaches an author as
free text. Review found a new shape that broke that rule three times, each closed by one more
condition: the sign of a rule that cannot be made certain on this input. A case report is
structured, one message for one case, and is what is read. So the repair of such a check is
told the types of its errors alone. The values could reach it safely by a record of each
case that the runner itself makes (as pytest's report is one), not by a reading of what it
printed.

Nothing says which of two values is the expected one: a runner prints them in the order the test
wrote them, and the two lines of an output's difference are given in an order that says nothing.
The feedback therefore does not label its sides.

vitest's case report is read under the same limits (of_vitest). Its message for a failed
assertion is one line of its own making, ``expected 3 to be 4 // Object.is equality``, and the
failure's text holds the two values or the lines of their difference before the place of the
failure. Only the sentences count that vitest builds from the two values and a matcher (to be, to
equal, to deeply equal, to strictly equal), each side one value as vitest prints one, with the two
values printed below: a message the test gave its assertion, or one it failed with itself, has
words where a value has to stand, and tells nothing, as Python's path drops such a message. The
lines of the difference are given as ``- `` and ``+ `` lines without vitest's headings, as every
other difference is. The Node test runner's report states its comparison inside a longer text
and is not read.

Jest's own report is read under the same limits (of_jest). Jest keeps, for a failed test, the text
of the error with its stack. A failed matcher's text begins with Jest's own line for the matcher
(``expect(received).toBe(expected)``: the matcher's name and no value), and the two values or the
lines of their difference follow it; those are told as vitest's are. Only a matcher of Jest's own
that compares values counts (JEST_MATCHERS): a matcher a project adds (``expect.extend``) writes
what it likes below its line, a snapshot's matcher prints the snapshot, and a pattern is the
test's text. Below such a line a value is read where Jest's own words name it (``Expected: ``,
``Received length: ``, JEST_SIDES), and the lines of a difference only under its two headings.

One thing is told that is no comparison of a runner's own, for the two JavaScript runners whose
report is read (Jest, vitest), and it widens the rule that a message stays with the verifier: the
message of the error a failing case ended with, where **the candidate's own tree raised it**
(raised). A run on react showed why. Seven cases failed in one check, each in the project's own
test helper, which a candidate carries and its author is lent: the helper throws when the code
under test printed a warning the test did not expect, and its message is that warning ("Received
`true` for a non-boolean attribute `readOnly`"). The author was told ``Exception`` and the
helper's line: nothing of what its own program had printed, so nothing to repair by. What keeps a
test's text out:

- Whose error it is. The message is told only where the frame that raised the error is a file
  the job knows as the candidate's: one its authors wrote (a source file of a selected capability
  in the plan) or one the plan carries (repair_policy._known), that no check names as a test and
  that is not the test file of the case itself. What a file is called decides nothing: a test
  called ``test.js``, a file under ``__mocks__`` and a set-up file that the plan does not carry
  are under no capability, and an error raised there tells no message. A set-up file, a
  matchers file or a helper that the plan carries is a carried file like any other: react's
  plans carry its Jest set-up files, and what they raise is told. Nor does an error raised in
  a library tell a message, where the message a test gave its assertion stands.
- Which frame raised. The first frame of the stack the runner reports for the error, read after
  the end of its message, where the runner gives the message apart (raising_frame): vitest's
  report does, and there no line inside a message is taken for a frame. Jest's report holds one
  text for both (it writes an error as an empty object beside it), so there the frame is the
  first line of that text that is written as a frame. That has a cost, which is accepted: a test
  that puts a frame line of such a file into its own error's message has the lines before it
  told, at most 1 + MAX_DETAIL lines a case and MAX_CASES cases a check, in a repair alone. Such
  a test wraps an error of the candidate's code into its own; it is rare, nobody gains by it,
  and without the reading every error a carried helper raises is an exception at a line.
- Whose report it is. A report is read as vitest's or Jest's where the check's own command asks
  for that report (report_form), never by a line of the report: a Python traceback quotes the
  test's source, and a line of it that looks like a frame of vitest's is no such frame.
- What of it. The message as the error holds it: its first line and at most MAX_DETAIL more, each
  cut, without colours, addresses and absolute paths, and with every character that is not
  printable written as its escape (printable).
- The other limits hold: a repair alone, MAX_CASES cases of a check, no name of a test, a record
  of every hand-out.

A file the plan carries is not lent to every call (only to one whose capabilities own or import
it), so a repair may be told the message of a carried helper it cannot read: the message is the
helper's fixed words and what the candidate printed, and the feedback does not say that the file
can be read.

A module that could not be found is told under the same limits, as a rule of its own (not_found
reads the runner's sentence, case_reports.asked_module places the file that asked,
repair_policy._modules says what is told). A job met it before any test ran: every Jest check of
two candidates ended at start-up on "Cannot find module '../error-codes/codes.json' from
'scripts/jest/preprocessor.js'", and its author was told an exception at line 32 of a file it
was not lent. A test file that does not load is one case of its own in both runners' reports,
with that sentence as its failure.

- The file that asked is one the job knows as the candidate's (repair_policy._known), and what
  was asked for stands in that file as a text of its own (a string the file writes): a repair is
  told the file and what it asked for. Both are the tree's own text, and the check on the file
  is what makes them so. A test can throw or print the runner's sentence itself, and so choose
  which of a known file's quoted texts is told (and misdirect a repair by it); what comes out is
  still only a text that file holds, never a word of the test's.
- Any other file asked (a test, under whatever name): what it wrote is not told. Where what it
  asked for is, read from that file's place, a source file of a selected capability in the
  original (which a call may read only where it is lent it), a repair is told that path, as a
  module of the original that the checks load and the candidate does not hold. A package's
  name, an alias and any other path tell nothing.
- Anything else stays the type of an error and a frame.

Where the runner itself could not start (a file it loads for every test asks for a module that is
not there), it writes no report, and Node's own sentence stands in the check's output with the
files that asked below it (not_found_in_output). That is read for a check whose command asks for
Jest's or vitest's report, under the same rule: the first of those files has to be one the job
knows as the candidate's and has to write what was asked for.

A file that the project's transform refuses is told the same way, as a third rule of its kind
(transform_refused, case_reports.asked_transform, repair_policy._transforms). A job met it in its
first comparison: one line of one file its authors wrote could not be turned into the form the
tests load (a logical assignment to an exported variable), every test that loads the reconciler
failed on it, seven checks and three hundred cases, and each told its author a TypeError of a
library at a line of the project's own preprocessor. The transform's sentence names the file: it
begins with the file's path and a colon (Babel's form, which Jest prints for every such test and
a build prints once), or gives the place in a frame of its own (vitest's transforms).

- Where the file is one the job knows as the candidate's, a repair is told the file, the first
  line of what the transform says, and, where the sentence names a place that the file has (a
  line of the file, a column within it), the line, the column and the file's own line there.
  That line is read from the file itself, in the tree the check ran in, never from the text of
  the failure: so it is the candidate's own text. A place the file does not have is not told
  (a line beyond its end drops line and column, a column beyond the line the column).
- The sentence is read where a message begins, as a missing module's is, and from the output of
  a run that ended without a report or of an installation step that builds; in an output only
  behind an error's name.
- Its cost: a test that throws an error whose message starts with a candidate file's path and a
  colon (or prints such a line behind an error's name where the run then ends without a report)
  has one line told, the sentence, cut at 300 characters. The test also chooses which known
  file is named, and with a place the file has, which of its lines is shown: the controller
  then reads that file under what a repair is told, and its guide sends a repair there, so a
  test-made sentence can cost one repair. Nothing but that one line, a path the job knows and
  numbers of a place the file has comes of it.
- A file the plan carries is known too. Where the transform refuses one, or a test names one,
  the line shown is a line of a file of the original that the edition holds unchanged, also in
  a call that is not lent that file: one line of it.
- Not read: a build's failure on a file that is no transform's refusal. A bundler's sentence
  that a name "is not exported by" one file, "imported by" another, tells the type of the error
  and its place as before, and names neither file.

What this costs beyond the comparison's cost: a file of the candidate's tree that raises for a
test may put into its message what the test handed it (a value the test passed, a sentence the
test gave a helper as its explanation). And a test that catches the candidate's error, adds
words to its message and throws the same error again has those words told, in both runners: the
error still carries the stack of where the candidate raised it. Each is one bounded message a
case, and it is why the frame must be the candidate's and the lines are few. Python's reports
are not read this way: an exception's message there stays withheld, as before.
"""
from __future__ import annotations

import ast
import json
import os
import re
import time
import uuid
from pathlib import Path

MAX_CASES = 5      # failing cases of one check whose assertions one feedback states
MAX_LINE = 300     # characters of a comparison line
MAX_DETAIL = 6     # lines of the difference after it
MAX_DETAIL_LINE = 200
# Of two long texts that read the same once cut (from_difference): the characters shown of their
# start, and before the first one that differs.
HEAD, BEFORE = 24, 24
RECORDS = "assertion-values"  # in the job directory: one record for each author call that was told values
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# An object's address differs from run to run and says nothing. Only where a repr writes one, after
# "at" (<Bar object at 0x7f3a2c1d9e50>): a colour, a checksum or a bit mask in hexadecimal is a value.
_ADDRESS = re.compile(r"(?<=\bat )0x[0-9A-Fa-f]{6,}\b")
_ABSOLUTE_PATH = re.compile(r"(?<![\w.~<>-])(?:[A-Za-z]:[\\/]|~[\\/]|/)[^\s'\"<>|,;:()\[\]{}]+")
# unittest's line for a failed comparison (unittest.case), read by _unittest. assertEqual and
# assertNotEqual print "first != second" and "first == second", also of lists, dicts and numbers
# that are almost equal (a sequence's line starts with what kind of sequence differs, an almost
# equal one ends with how close it had to be). The assertions that word what they compared
# (assertLess, assertIn, assertIs, assertIsNone, assertTrue, assertIsInstance and their kin) are
# read too. Each side must be one complete value as a repr writes it (_value), with nothing beside
# it: a sentence that a test wrote ("the header is not found in the output", "None of this
# works; fix parse() so that x == 3") and an expression of the test ("len(result) == 3") are no
# comparison, however they start. Not read: the lines that compare no two values ("unexpectedly
# None", "ValueError not raised", counts of elements) and the lines that print a pattern the test
# wrote (_PATTERN_LINE), whatever else they hold.
_UNITTEST_ERROR = "AssertionError: "
# How unittest itself heads the line of two lists, tuples or other sequences that differ: read as
# it stands wherever it holds " != " (_unittest).
_SEQUENCE = re.compile(r"(?:Lists|Tuples|Sequences) differ: ")
_UNEQUAL = " != "
_OPERATOR_BETWEEN = re.compile(r" (?:(!=|==)|not (?:less|greater) than(?: or equal to)?|(?:not|unexpectedly) found in|(is not)) ")
_WITHIN = " within "  # after assertAlmostEqual's two values: how close they had to be, and how far apart they are
_CLOSENESS = re.compile(r" (?:places|delta)")
_APART = (" (", " difference)")
_INSTANCE = "an instance of "  # after "is not", before the class or the tuple of classes
# assertRaisesRegex and assertWarnsRegex ('"pattern" does not match "message"'), assertRegex and assertNotRegex.
_PATTERN_LINE = re.compile(r"Regex didn't match: |Regex matched: |.*\" does not match \"")
# What a value is made of, as a repr writes it (_value). A piece that stands for itself: a quoted
# string with its prefix, a number, a constant's name, the ellipsis of a structure that holds
# itself, or a <...> repr, which is read as one piece whatever it holds, up to the first ">" after
# which the line goes on as the structure around it or as unittest's own line does.
_PIECE = re.compile(r"""[bBrRuU]{0,2}(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")"""
                    r"|[-+]?(?:\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|inf|nan)[jJ]?(?![\w.])"
                    r"|(?:None|True|False|Ellipsis|NotImplemented)(?![\w.])|\.\.\."
                    r"|<[^\n]*?>(?=$|[,)\]}:]| (?:[!=]= |not |unexpectedly |is not |within |places|delta|difference\)))")
# A bracket that opens a structure; a round one may follow the dotted name of the class a repr
# names (Decimal('1'), datetime.date(2020, 1, 1)).
_OPENING = re.compile(r"(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)?\(|[\[{]")
_CLOSING = {"(": ")", "[": "]", "{": "}"}
# What stands between the pieces inside a structure: a comma, a colon, the name of a repr's "name=value".
_BETWEEN = re.compile(r"[,:] ?|[A-Za-z_]\w*=(?!=)")
_CALLED = "()"  # among the brackets that are open: a round one that follows a name
# A constant that a repr writes by its dotted name, of two parts or more (datetime.timezone.utc,
# re.IGNORECASE). It stands only as an argument of a call after its first, or as the value of
# "name=": there a repr writes one, where the first argument of a call in a test's own words is
# what the test looks at (len(self.items), check(result.status)).
_NAMED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+(?![\w.(])")
# unittest shortens the two reprs of a failed assertEqual that are long (unittest.util.
# _common_shorten_repr): it takes a piece out of what they have in common and one out of the rest
# of each, and writes this mark for it. What is left of a value need be no value: the piece taken
# out may hold quotes and brackets that open or close what stands around it (_shortened).
_MARK = re.compile(r"\[\d+ chars\]")
MAX_MARKS = 2   # the most pieces unittest takes out of one side
# The quote or bracket that opens a value, and what closes it: the last character of the value.
_OUTERMOST = re.compile(r"""['"(\[{<]""")
_ENDING = {"(": ")", "[": "]", "{": "}", "<": ">", "'": "'", '"': '"'}
MAX_SPLITS = 4  # the " != " of a line that are tried as the one between its two sides
# How what follows a mark may go on from inside a piece whose start was taken out: the rest of a
# word or a number (and of "name="), of a string in either kind of quote, of a <...> repr.
_RESUMED = (re.compile(r"[\w.]*=? ?"), re.compile(r"(?:[^'\\\n]|\\.)*'"), re.compile(r'(?:[^"\\\n]|\\.)*"'),
            re.compile(r"[^\n]*?>(?=$|[,)\]}:])"))
# How what stands before a mark may end inside a piece whose end was taken out: a string that is
# not closed, a <...> repr that is not, a word or a number.
_CUT_SHORT = re.compile(r"""[bBrRuU]{0,2}(?:'(?:[^'\\\n]|\\.)*\\?|"(?:[^"\\\n]|\\.)*\\?)|<[^\n>]*|[-+]?[\w.]*""")
# unittest joins the message a test gave its assertion to its own with this, on the last line of its own.
_OWN_MESSAGE = " : "
# pytest's lines for an error whose message did not match the pattern its test expected
# (pytest.raises(X, match=...), ExceptionInfo.match): one that says so, then the pattern and the
# message, each as a repr on a line of its own. pytest 8.4 and later call them "Expected regex" and
# "Actual message" after two spaces, pytest 7.3 to 8.3 "Regex" and "Input" after one.
_NO_MATCH = re.compile(r"AssertionError: Regex pattern did not match(?: the `[\w.]{1,80}\(\)`)?\.")
_NO_MATCH_PATTERN = re.compile(r" {1,2}(?:Expected regex|Regex): (.*)")
_NO_MATCH_MESSAGE = re.compile(r" {1,2}(?:Actual message|Input): (.*)")
NO_MATCH = "Regex pattern did not match."  # the line that stands for pytest's, whatever it named beside
MAX_PATTERN = 2000                         # characters of a printed pattern that is read at all
_ESCAPE = re.compile(r"\\.", re.S)         # a backslash and what it escapes
_OPERATOR = re.compile(r"[|()\[\]{}*+?]")  # what chooses, groups, lists or repeats in a pattern
STREAMS = ("stdout", "stderr")  # of a program's output, in the order in which a difference is looked for
ENDED = "<the output ends before this line>"  # in place of the line of an output that is shorter
_BLANK = re.compile(r"[\s\x00-\x1f\x7f]")      # white space and control characters: what same_text leaves out


def _clean(text, limit):
    """``text`` as an author may read it: without control characters, the addresses of objects
    (_ADDRESS) and absolute paths (a path on this machine is no behavior), cut to ``limit``. Spaces
    stay as they are: a value's exact spacing may be what the assertion is about. What is left
    that is not printable is written as its escape (_escaped): a character that turns the text
    around or cannot be seen (U+202E, a zero-width space, a control character above 0x7f) is told
    as what it is. A text without such a character is what it always was."""
    text = _escaped(_ABSOLUTE_PATH.sub("<path>", _ADDRESS.sub("0x…", _CONTROL.sub(" ", str(text)))))
    return text if limit is None or len(text) <= limit else text[:limit - 1] + "…"


# What cannot be seen or changes how a text reads: control characters, format characters (the ones
# that turn a text around, a zero-width space, a byte order mark), the line and paragraph separators
# and lone surrogates. Not a space of any kind (a no-break space is a value's spacing), not a letter,
# a mark or a symbol, and not a character this interpreter's table does not know yet (a new emoji).
_HIDDEN = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})


def hidden(character):
    """Whether ``character`` is one of those (_HIDDEN, by its Unicode category)."""
    import unicodedata
    return unicodedata.category(character) in _HIDDEN


def uncoloured(text):
    """``text`` without the colours a runner writes into it."""
    return _ANSI.sub("", str(text or ""))


def _escaped(text):
    """``text`` with every hidden character (hidden) written as its escape, but for a tab and a
    line break, which a value may hold and which _clean never changed. Everything else stays as
    it is: a space outside ASCII, an accent, an emoji."""
    return text if text.isascii() and text.isprintable() else "".join(
        character.encode("unicode_escape").decode("ascii") if hidden(character) and character not in "\t\n" else character
        for character in text)


def readable(text):
    """``text`` whole as an author may read it (_clean, without a cut): what a part of a long text
    is taken from (from_difference)."""
    return _clean(text, None)


TREE = "<tree>"  # in what an author is shown: stands for the tree a program ran in (without_tree)
# The same characters where a program itself printed them: no line an author reads lets a printed
# "<tree>" pass for a tree's path. It ends as the token does, so that what follows it is cleaned as
# after the token (_ABSOLUTE_PATH takes no path that follows ">").
TREE_AS_PRINTED = "<printed: " + TREE + ">"


def _spellings(root):
    """The spellings of the tree ``root`` that a program run in it may print: as given and as
    resolved, never the root directory itself (every path begins with it)."""
    return [path for path in dict.fromkeys((str(root), os.path.realpath(root))) if len(path) > 1]


def _replaced(text, replacements):
    """``text`` with each key of ``replacements`` replaced by its value, in one pass from left to
    right: where two keys begin at one place the longer is taken (a tree whose one spelling begins
    with the other), and nothing that was put in is read again."""
    if not replacements:
        return text
    found = re.compile("|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True)))
    return found.sub(lambda match: replacements[match.group(0)], text)


def rerooted(text, root, other):
    """``text``, what a program printed when it ran in the tree ``root``, as it reads with the tree
    ``other`` in the place of its own, and nothing else changed: each spelling of ``root`` (as
    given, as resolved) replaced by the same spelling of ``other``, and each object's address
    (_ADDRESS) as _clean replaces it. This is what a comparison of an output that names its tree
    holds against the other side's output, which is left as it was printed but for its addresses
    (unaddressed): the two then differ in what the program did and not in where it lay
    (repair_policy.differs_with_tree_alone).

    The path is the exact string, not something that reads as an absolute path. A pattern would
    miss the path where it follows a letter or a dash (``-I/work/tree/include``) or holds a space,
    and it would take every other path with it: a candidate that writes its report to another
    file, loads another configuration or asks another URL's route would read the same as the
    original. Here a change inside another path stays a difference, and so does one inside the
    tree (another file of it). And the one tree is put where the other stood, not a token where
    both stood: a token is a string a program can print, and one that printed it where the
    original printed its tree would read as the original. Control characters stay too: they are
    output like any other."""
    own, theirs = _spellings(root), _spellings(other)
    # The given spelling for the given one and the resolved for the resolved; where one tree has two
    # spellings and the other one, the resolved stands for both.
    paired = dict(zip(own, theirs)) if len(own) == len(theirs) else {path: os.path.realpath(other) for path in own}
    return unaddressed(_replaced(str(text), paired))


def unaddressed(text):
    """``text`` as it was printed, with each object's address masked (see rerooted)."""
    return _ADDRESS.sub("0x…", str(text))


def without_tree(text, root):
    """``text``, what a program printed when it ran in the tree ``root``, as an author is shown it:
    the tree's own path replaced by TREE, as it was given and as it resolves, and each object's
    address masked. Only for what is shown (repair_policy._output_difference): two outputs are
    compared with the one tree put in the place of the other (rerooted), never by this token.
    Where the program itself printed the characters of the token they are shown as
    TREE_AS_PRINTED, so that a line never reads as if the program had named its tree there."""
    return unaddressed(_replaced(str(text), {TREE: TREE_AS_PRINTED, **{path: TREE for path in _spellings(root)}}))


def from_difference(first, second, limit, dots="…"):
    """Two long texts that read the same over their first ``limit`` characters and differ further
    on, each as at most ``limit`` characters that show where they differ: its first HEAD
    characters (which say what the text is), ``dots``, then the text from BEFORE characters
    before the first character that differs, cut with ``dots`` where it is longer. One rule for
    the lines of a program's output (first_difference) and for what a scenario's case showed
    (scenarios._difference), and for both the texts are first made readable, whole: a part
    taken from the middle of a text that still held an absolute path would show the rest of
    that path, which without its start is no path to mask. So the repairs of one check may be
    shown different parts of a long text as its difference moves: each part is bounded like the
    start was, and every hand-out is recorded."""
    at = next((index for index, pair in enumerate(zip(first, second)) if pair[0] != pair[1]), min(len(first), len(second)))

    def shown(text):
        text = text[:HEAD] + dots + text[max(HEAD, at - BEFORE):]
        return text if len(text) <= limit else text[:max(0, limit - len(dots))] + dots
    return shown(first), shown(second)


def compared(message, text=""):
    """What a failed assertion compared, from the message of a failed case's report: the comparison
    line and up to MAX_DETAIL lines of its difference, or None when the message is no comparison.
    A report whose message holds none may still show it in the failure's ``text``, on the lines
    pytest marks with ``E``: the last block of them is read the same way.

    Three forms count. pytest's rewritten assertion is a line that starts with ``assert ``; a
    message the test gave stands on the lines before it and is not read. pytest's report that an
    error's message did not match the pattern its test expected has no such line and is read as
    one comparison of its own (_unmatched), where the pattern is plain text. unittest's is its own
    line for a failed comparison on the first line (_unittest: ``AssertionError: first != second``,
    ``first == second``, ``5 not less than 3``, ``'a' not found in 'bc'``, ``4 is not None``),
    each side one complete value, or what unittest left of one that it shortened (``[1, 2[20
    chars]9, 10]``). The difference is the lines that follow and start with ``- `` or ``+ ``
    (after the two spaces pytest indents its explanation by). pytest's ``+  where`` lines start
    with one space and are not among them: they quote the expressions of the test.

    unittest joins the message a test gave its assertion to its own with `` : ``
    (``1 != 2 : see the manual``), on the last line of its own. So unittest's lines are read up
    to the first `` : `` and no further: the line is cut there, and so is the line of the
    difference that holds it, with every line after it. A value that holds `` : `` itself ends
    the reading in the same way (what is a value and what is a message cannot be told apart):
    a first line that is no comparison once it is cut tells nothing."""
    lines = str(message or "").splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith("assert ")), None)
    if start is not None:
        return [_clean(lines[start], MAX_LINE), *_difference(lines[start + 1:])]
    if len(lines) > 2 and _NO_MATCH.fullmatch(lines[0]):
        return _unmatched(lines)
    found = of_unittest(lines)
    if found is None:
        marked = _marked(text)
        return compared(marked) if marked else of_vitest(lines, text)
    return found


_VITEST = "expected "  # how vitest's own message for a failed assertion begins
_VITEST_FRAME = re.compile(r"[ \t]*❯ ")  # where its report names the place of the failure
_VITEST_SIDE = re.compile(r"(Expected|Received): ")  # its two values, where it prints them one on a line each
_VITEST_HEADINGS = frozenset({"- Expected", "+ Received"})
_VITEST_NOTE = re.compile(r" // [A-Za-z][A-Za-z. ]{0,40}\Z")


# The comparisons whose sentence vitest builds from two values and a matcher, and nothing else: the forms
# that are read. Every other sentence (a test of membership, of an error's message, of a length) is not.
_VITEST_MATCHERS = (" to be ", " to equal ", " to deeply equal ", " to strictly equal ")
_VITEST_PLAIN = re.compile(r"(?:[-+]?(?:\d[\d_]*(?:\.\d+)?(?:e[-+]?\d+)?n?|Infinity)|NaN|true|false|null|undefined"
                           r"|'(?:[^'\\\n]|\\.)*'|/(?:[^/\\\n]|\\.)+/[a-z]*|\d{4}-\d\d-\d\dT[\d:.]+Z)\Z")
_VITEST_NAMED = re.compile(r"[A-Za-z_$][\w$.]{0,60} ?(?=[\[{])")  # a class before its content: Map{…}, Foo { … }


def _vitest_value(text):
    """Whether ``text`` is one value as vitest prints it in its sentence: a number, a word of the
    language, one quoted string, a regular expression, a date, or one bracketed value (an array, an
    object, an instance of a class, ``[Function f]``) whose opening bracket closes at its last
    character. Words that are no value, and two values with words between them, are neither."""
    if _VITEST_PLAIN.match(text):
        return True
    named = _VITEST_NAMED.match(text)
    rest = text[named.end():] if named else text
    if not rest or rest[0] not in "[{":
        return False
    depth, index, quote = 0, 0, None
    while index < len(rest):
        char = rest[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
            if depth == 0:
                return index == len(rest) - 1
        index += 1
    return False


def _vitest_sides(line):
    """The two values of vitest's sentence for a failed comparison (``expected A to be B`` and the
    other matchers of _VITEST_MATCHERS), or None where ``line`` is no such sentence: a matcher's
    words stand between two texts that are each one value (_vitest_value). A sentence a test wrote
    itself, with or without vitest's own after it, has words where a value has to stand."""
    rest = line[len(_VITEST):]
    for matcher in _VITEST_MATCHERS:
        start = rest.find(matcher)
        while start != -1:
            received, expected = rest[:start], rest[start + len(matcher):]
            if _vitest_value(received) and _vitest_value(expected):
                return received, expected
            start = rest.find(matcher, start + 1)
    return None


def of_vitest(lines, text):
    """What a failed vitest assertion compared, from its case's message (``lines``) and the failure's
    ``text``; None where they are not vitest's own for a failed comparison.

    The message is one line that vitest builds from the two values and a matcher of a closed set
    (_vitest_sides): ``expected 3 to be 4``, and the forms with ``to equal``, ``to deeply equal``
    and ``to strictly equal``. A message a test gave its assertion, or wrote with ``expect.fail``,
    is no such sentence even where it begins with the same word: it has words where a value has
    to stand. (One that is itself nothing but two values and such a matcher cannot be told from
    vitest's: it hands out those two values, cut, and no word of the test's.) The text repeats the
    message after ``AssertionError: `` and names the place of the failure after it (a line that
    starts with ``❯``). Between the two stand the values, where vitest's report prints them (the
    report of vitest 0.34 holds the sentence alone): one on a line each (``Expected: ``,
    ``Received: ``, told as ``- `` and ``+ `` lines, as vitest marks the two sides of a difference)
    or the lines of their difference, of which those that start with ``- `` or ``+ `` are taken,
    without the two headings. At most MAX_DETAIL lines, each cut."""
    if len(lines) != 1 or not lines[0].startswith(_VITEST) or _vitest_sides(_VITEST_NOTE.sub("", lines[0])) is None:
        return None
    body = str(text or "").splitlines()
    first = next((index for index, line in enumerate(body) if line.strip()), None)
    if first is None or body[first] != "AssertionError: " + lines[0]:
        return None
    place = next((index for index in range(first + 1, len(body)) if _VITEST_FRAME.match(body[index])), None)
    if place is None:
        return None
    detail = []
    for line in body[first + 1:place]:
        side = _VITEST_SIDE.match(line)
        if side:
            line = ("- " if side.group(1) == "Expected" else "+ ") + line[side.end():]
        elif line in _VITEST_HEADINGS or not line.startswith(("- ", "+ ")) or line.rstrip().endswith(":"):
            continue  # a heading, a line both sides share, a label whose value stands on the next line
        if len(detail) < MAX_DETAIL:
            detail.append(_clean(line, MAX_DETAIL_LINE))
    # Without the note vitest ends some lines with (" // Object.is equality"): it names the kind of comparison,
    # which the words before it already do, and its two strokes would be read as the start of a path.
    return [_clean(_VITEST_NOTE.sub("", lines[0]), MAX_LINE), *detail]


# Jest's report and a JavaScript error's text (of_jest, raised).
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")       # the colours Jest writes into what it keeps of an error
_JS_FRAME = re.compile(r"[ \t]+at \S|[ \t]*❯ ")    # where a stack begins: a frame of Node's, or of vitest's
_ERROR_NAME = re.compile(r"(?:[A-Za-z_$][\w$]*\.){0,4}[A-Za-z_$][\w$]{0,80}: ")  # "Error: ", "TypeError: ", before a message
# The matchers of Jest's own that compare values: what a failed one prints below its line is two
# values. None that a project adds, none of a snapshot (it prints the snapshot, a file of the
# tests), and none whose expected side is a pattern.
JEST_MATCHERS = frozenset({
    "toBe", "toEqual", "toStrictEqual", "toHaveLength", "toHaveProperty", "toBeCloseTo", "toBeDefined", "toBeUndefined",
    "toBeNull", "toBeTruthy", "toBeFalsy", "toBeNaN", "toBeGreaterThan", "toBeGreaterThanOrEqual", "toBeLessThan",
    "toBeLessThanOrEqual", "toBeInstanceOf", "toContain", "toContainEqual", "toMatchObject", "toHaveBeenCalled",
    "toHaveBeenCalledTimes", "toHaveBeenCalledWith", "toHaveBeenLastCalledWith", "toHaveBeenNthCalledWith",
    "toHaveReturned", "toHaveReturnedTimes", "toHaveReturnedWith", "toHaveLastReturnedWith", "toHaveNthReturnedWith"})
# Jest's own line for a failed matcher: the words of the call and no value (received, expected, a
# mock's name), with the matcher and what stands before it (not, resolves, rejects). One name in the
# first brackets and at most four in the second, each a plain name: no sentence fits into it.
_JEST_NAME = r"(?:\.\.\.)?[A-Za-z_$][\w$.]{0,40}(?:\(\))?"
_JEST_HINT = re.compile(r"expect\(%s\)(?:\.(?:not|resolves|rejects)){0,3}\.([A-Za-z]{1,40})\((?:%s(?:, %s){0,3})?\)"
                        % (_JEST_NAME, _JEST_NAME, _JEST_NAME))
# What Jest itself says a printed value is of, after Expected or Received and before the colon.
JEST_SIDES = ("", "length", "substring", "value", "constructor", "message", "number of calls", "number of returns", "path",
              "name", "array", "string", "object", "difference", "precision")
_JEST_SIDE = re.compile(r"(Expected|Received)(?: (%s))?: {0,12}" % "|".join(re.escape(word) for word in JEST_SIDES if word))
_JEST_HEADINGS = ("- Expected", "+ Received")  # how the two headings a difference is printed under begin


def printable(text):
    """``text`` with every hidden character (hidden: a control or a format character, a line or
    paragraph separator, a lone surrogate) written as its escape (a line break as a backslash and
    n, the right-to-left override U+202E as a backslash and u202e): what a candidate or a test's
    run put into a text is shown as what it is, and cannot break a line, move the cursor or turn
    the text around where its next author reads it. A space of any kind, a letter and a symbol
    stay as they are."""
    return "".join(character.encode("unicode_escape").decode("ascii") if hidden(character) else character
                   for character in str(text))


def report_form(argv):
    """The runner whose own report a check's command asks for, by the options that name the
    report: ``vitest`` for vitest's (``--outputFile.junit``, or ``--outputFile`` beside the JUnit
    reporter, ``--reporter=junit``: the form of a designed vitest test), ``jest`` for Jest's
    (``--outputFile`` beside ``--json``), None for any other command (pytest's ``--junitxml``, a
    JUnit file another runner writes). An option may carry its value behind ``=`` or as the next
    word (``--outputFile <path>``, ``--json=true``), and a command that a shell runs
    (``sh -c "..."``) is read by the words of what the shell is given. This is the check's form
    as the job froze it; what a report holds says nothing of whose it is. The options are read,
    not the program: a command that only prints these words, and another program that takes
    options of these names, read as the runner's (no plan of a real project has one)."""
    import shlex
    words = [word for word in argv or () if isinstance(word, str)]
    if len(words) >= 3 and Path(words[0]).name in ("sh", "bash", "dash", "zsh") and "-c" in words[1:3]:
        try:
            words = shlex.split(words[words.index("-c") + 1])
        except (ValueError, IndexError):
            return None

    def option(name, value=None):
        """Whether the command holds the option ``name``, with ``value`` where one is asked for."""
        for index, word in enumerate(words):
            if word == name:
                if value is None or (index + 1 < len(words) and words[index + 1] == value):
                    return True
            elif word.startswith(name + "=") and (value is None or word[len(name) + 1:] == value):
                return True
        return False
    if option("--outputFile.junit") or (option("--outputFile") and option("--reporter", "junit")):
        return "vitest"
    if option("--outputFile") and (option("--json") and not option("--json", "false")):
        return "jest"
    return None


MAX_APART_WORDS = 4000  # words of a message that is looked for at the start of an error's text; a longer one is not read


def apart(message, text):
    """``(the message as the text holds it, the stack after it)`` of an error whose runner gives the
    message apart (``message``) and the whole (``text``: the error's name, its message, then the
    stack), or None where the text does not begin with that message: then nothing says where the
    message ends, and a line inside it could be taken for the frame that raised.

    The two are matched with white space made equal: a message of several lines stands in a
    report's attribute, where reading the report turns its line breaks into spaces, and in the
    body with its lines (vitest writes both). The message is taken from the text, which has them.
    A message of more than MAX_APART_WORDS words is not matched at all, and so tells nothing: were
    only its beginning compared, the rest of it would stand where the stack is looked for."""
    words = _ANSI.sub("", str(message or "")).split()
    whole = _ANSI.sub("", str(text or "")).lstrip()
    if not words or len(words) > MAX_APART_WORDS:
        # A message longer than what is compared has no end that is known: what stands behind the part that
        # was compared is still the message, and a line of it written as a frame would be taken for the stack.
        return None
    pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
    name = _ERROR_NAME.match(whole)
    for start in ((name.end(),) if name else ()) + (0,):
        found = pattern.match(whole, start)
        if found:
            return whole[:found.end()], whole[found.end():]
    return None


def raising_frame(message, text):
    """The stack of an error as its runner reports it, after the end of its message (apart), or
    None: what the first frame is read from."""
    found = apart(message, text)
    return found[1] if found else None


def _message(text):
    """The lines of the message in what a JavaScript runner keeps of an error (its message, then
    its stack): those before the first frame, without the colours a runner writes."""
    lines = _ANSI.sub("", str(text or "")).splitlines()
    return lines[:next((index for index, line in enumerate(lines) if _JS_FRAME.match(line)), len(lines))]


def _sides(lines):
    """The two values among ``lines`` (what stands below Jest's own line for a failed matcher), as
    ``- `` and ``+ `` lines: a value Jest printed on a line of its own (_JEST_SIDE: with what it
    is the value of, in Jest's own words) and the lines of a difference under its two headings
    (``- Expected``, then ``+ Received``), without the headings and the lines both sides share. A
    line of the difference that begins as a heading does (a received text that starts with the
    word Received) is a line of it. A line that starts with ``- `` or ``+ `` without those
    headings above it is no difference of Jest's and is not read. At most MAX_DETAIL, each cut and
    printable."""
    lines = [line for line in lines if line.strip()]
    headings = next((index for index in range(len(lines) - 1) if lines[index].startswith(_JEST_HEADINGS[0])
                     and lines[index + 1].startswith(_JEST_HEADINGS[1])), None)
    detail = []
    for index, line in enumerate(lines):
        side = _JEST_SIDE.match(line)
        if side and (headings is None or index < headings):
            what = side.group(2) or ""
            line = ("- " if side.group(1) == "Expected" else "+ ") + (what + ": " if what else "") + line[side.end():]
        elif headings is None or index < headings + 2 or not line.startswith(("- ", "+ ")):
            continue
        if len(detail) < MAX_DETAIL:
            detail.append(printable(_clean(line, MAX_DETAIL_LINE)))
    return detail


def raised(lines):
    """The message of an error, as a repair is told it where a file the job knows as the
    candidate's raised the error (the module's text says when that is, and why): its first line
    and at most MAX_DETAIL of the lines after it that are not empty, each cut and printable. None
    for a message without a line."""
    said = [line for line in (_ANSI.sub("", str(line)) for line in lines) if line.strip()]
    if not said:
        return None
    return [printable(_clean(said[0], MAX_LINE)), *(printable(_clean(line, MAX_DETAIL_LINE)) for line in said[1:1 + MAX_DETAIL])]


def of_jest(text):
    """What a failed matcher of Jest's own compared, from the text Jest kept of a failed test's
    error (the message, then the stack), or None.

    The message begins with Jest's own line for the matcher (_JEST_HINT, after the error's name):
    ``expect(received).toBe(expected)``, for a matcher of JEST_MATCHERS. That line is told,
    without the note Jest ends some with, and below it the two values (_sides). Any other error
    tells nothing here: a matcher a project adds, a snapshot's, a message in words."""
    lines = _message(text)
    if not lines:
        return None
    head = _ERROR_NAME.sub("", lines[0], count=1) if _ERROR_NAME.match(lines[0]) else lines[0]
    hint = _VITEST_NOTE.sub("", head)
    matcher = _JEST_HINT.fullmatch(hint)
    if not matcher or matcher.group(1) not in JEST_MATCHERS:
        return None
    return [printable(_clean(hint, MAX_LINE)), *_sides(lines[1:])]


# The sentence of a JavaScript runner for a module that could not be found: what was asked for, and
# the file that asked (not_found). Jest's resolver ("Cannot find module './x' from 'src/y.js'"), Node's
# and vitest's ("Cannot find module './x.js' imported from /tree/src/y.ts", also of a package), and
# vite's ("Failed to resolve import "./x" from "src/y.ts". Does the file exist?").
_NOT_FOUND = (
    re.compile(r"Cannot find (?:module|package) '([^'\n]{1,2000})' (?:imported )?from '([^'\n]{1,4096})'"),
    re.compile(r"Cannot find (?:module|package) '([^'\n]{1,2000})' imported from ([^\s'\"]{1,4096})"),
    re.compile(r'Failed to resolve import "([^"\n]{1,2000})" from "([^"\n]{1,4096})"'),
)
_SUITE = re.compile(r"\s*● Test suite failed to run\s*")  # how Jest heads the text of a test file that does not load


def not_found(text):
    """``(what was asked for, the file that asked)`` where the message of a failure is a JavaScript
    runner's own sentence for a module that could not be found (_NOT_FOUND), or None. The sentence
    has to begin the message: its first line, after the error's name and, in Jest's text for a
    test file that does not load, after Jest's heading. A sentence further down is part of another
    message and is not read. Both are given as the sentence writes them: what was asked for is the
    specifier of the file that asked, and that file is a path from the tree or an absolute one.
    What of the two a repair is told is not decided here (repair_policy._modules)."""
    lines = [line for line in _ANSI.sub("", str(text or "")).splitlines() if line.strip() and not _SUITE.fullmatch(line)]
    if not lines:
        return None
    head = lines[0].strip()
    head = _ERROR_NAME.sub("", head, count=1) if _ERROR_NAME.match(head) else head
    for pattern in _NOT_FOUND:
        found = pattern.match(head)
        if found:
            return found.group(1), found.group(2)
    return None


# Node's own sentence, where a file that the runner itself loads asks for a module that is not there (a
# transform, a set-up file: the runner ends before it writes a report): the sentence, then the files
# that asked, the nearest first.
_NODE_NOT_FOUND = re.compile(r"^(?:[A-Za-z_$][\w$.]{0,80}: )?Cannot find module '([^'\n]{1,2000})'\nRequire stack:\n- ([^\n]{1,4096})$", re.M)
MAX_OUTPUT_READ = 200_000  # characters of a check's output in which that sentence is looked for


def not_found_in_output(text):
    """``(what was asked for, the file that asked)`` from the plain output of a check that ended
    without a report, where it holds Node's own sentence for a module that could not be found
    (``Cannot find module '../x'``, then ``Require stack:`` and the files that asked, of which the
    first is the one that wrote the request); None otherwise. An output has no message that
    begins it, so the sentence is taken where it stands: what makes it the tree's own text is
    the check on the file that asked (case_reports.asked_module)."""
    found = _NODE_NOT_FOUND.search(_ANSI.sub("", str(text or ""))[:MAX_OUTPUT_READ])
    return (found.group(1), found.group(2).strip()) if found else None


# A transform that refuses a file (transform_refused). Babel's sentence, as Jest prints it for every
# test that loads the file and as a build prints it: the error's name, the file, a colon and what the
# transform says, with the place in brackets where it has one ("SyntaxError: /tree/src/a.js: Unexpected
# token (5:26)"). esbuild's: "/tree/src/a.ts:5:26: ERROR: ...". And the form of vitest's own
# transform, under "Transform failed with N error(s):": a line "[CODE] ..." and the place in a frame
# ("╭─[ src/a.ts:397:72 ]").
_SCRIPT_PATH = r"(?:[A-Za-z]:)?[^\s:'\"`<>|()\[\]{}]{1,400}\.(?:[cm]?[jt]sx?|json|coffee|vue|svelte)"
_BABEL_REFUSED = re.compile(r"(?:([A-Za-z_$][\w$.]{0,80}): )?(%s): (\S[^\n]{0,2000})" % _SCRIPT_PATH)
_ESBUILD_REFUSED = re.compile(r"(%s):(\d{1,7}):(\d{1,7}): ERROR: (\S[^\n]{0,2000})" % _SCRIPT_PATH)
_REFUSED_PLACE = re.compile(r" ?\((\d{1,7}):(\d{1,7})\)\s*\Z")
_VITEST_TRANSFORM = re.compile(r"(?:[A-Za-z_$][\w$.]{0,80}: )?Transform failed with \d{1,6} errors?:?")
_CODED = re.compile(r"\[[A-Z][A-Z0-9_]{1,60}\] \S[^\n]{0,2000}")       # "[PARSE_ERROR] Expected ..."
_FRAMED_PLACE = re.compile(r"\s*[╭┌]─\[ ?(%s):(\d{1,7}):(\d{1,7}) ?\]" % _SCRIPT_PATH)
_JEST_TOKEN = "Jest encountered an unexpected token"                  # Jest's own heading for a file it could not parse
MAX_TRANSFORM_LINES = 14  # lines below the sentence in which its place is looked for (vitest's forms)


def transform_refused(text, output=False):
    """What a transform says of a file it refused, from the text a JavaScript runner kept of a
    failure: {``path``: the file as the sentence names it, ``message``: the first line of what the
    transform says, and where the sentence gives them ``line`` and ``column``}; None for any other
    text.

    The sentence has to begin the message: its first line, after Jest's heading for a test file
    that does not load, or, under Jest's own heading for a file it could not parse, the line
    after ``Details:``. With ``output`` (the plain output of a run that ended without a report,
    or of a step that builds), the first line of the output that is such a sentence is taken: an
    output has no message that begins it, so there Babel's form is read only behind an error's
    name (``SyntaxError: <file>: ...``): a line that merely begins with a file's path and a colon
    is what any tool prints of a file (a linter's remark), and no refusal.

    Nothing of the text below the sentence is taken for the file's line: a code frame is the
    failure's text, which a test can write and which a runner prints for another file (the line
    of the project's transform that called Babel). The file's own line at the place is read from
    the file (case_reports.asked_transform), and whether the file is one a repair may be told is
    not decided here (repair_policy._transforms)."""
    lines = _ANSI.sub("", str(text or ""))[:MAX_OUTPUT_READ].splitlines()
    filled = [index for index, line in enumerate(lines) if line.strip() and not _SUITE.fullmatch(line)]
    if not filled:
        return None
    if output:
        starts = filled
    elif lines[filled[0]].strip() == _JEST_TOKEN:
        details = next((index for index in filled if lines[index].strip() == "Details:"), None)
        starts = [next((index for index in filled if details is not None and index > details), filled[0])]
    else:
        starts = filled[:1]
    for start in starts:
        head, below = lines[start].strip(), [line for line in lines[start + 1:start + 1 + 4 * MAX_TRANSFORM_LINES] if line.strip()]
        below = below[:MAX_TRANSFORM_LINES]
        if _VITEST_TRANSFORM.fullmatch(head):
            direct = next((found for found in map(_ESBUILD_REFUSED.fullmatch, (line.strip() for line in below)) if found), None)
            if direct:
                return {"path": direct.group(1), "line": int(direct.group(2)), "column": int(direct.group(3)), "message": direct.group(4)}
            coded = next((line.strip() for line in below if _CODED.fullmatch(line.strip())), None)
            place = next((found for found in map(_FRAMED_PLACE.match, below) if found), None)
            if coded and place:
                return {"path": place.group(1), "line": int(place.group(2)), "column": int(place.group(3)), "message": coded}
            continue
        direct = _ESBUILD_REFUSED.fullmatch(head)
        if direct:
            return {"path": direct.group(1), "line": int(direct.group(2)), "column": int(direct.group(3)), "message": direct.group(4)}
        found = _BABEL_REFUSED.fullmatch(head)
        if not found or output and not (found.group(1) or "").endswith("Error"):
            continue
        said, message = {"path": found.group(2)}, found.group(3)
        place = _REFUSED_PLACE.search(message)
        if place:
            said.update(line=int(place.group(1)), column=int(place.group(2)))
            message = message[:place.start()]
        return {**said, "message": message}
    return None


def of_unittest(lines):
    """What a failed unittest assertion compared, from the lines of its error as unittest prints
    them, the first of them ``AssertionError: ...``: unittest's own line for a failed comparison
    (_unittest) and the lines of its difference, read up to the message the test gave
    (_OWN_MESSAGE; compared says how); None where the first line is no such comparison. The
    lines are the message of a unittest-style test's case in a case report, where pytest ran
    it: what unittest itself prints for a run of its own is not read (the module's docstring
    says why)."""
    first, ended, _ = lines[0].partition(_OWN_MESSAGE) if lines else ("", "", "")
    head = _unittest(first)
    if head is None:
        return None
    return [_clean(head, MAX_LINE), *([] if ended else _difference(_own(lines[1:])))]


def _difference(lines):
    """The lines of a difference among ``lines``, which follow a comparison line: those that start
    with ``- `` or ``+ `` (after the two spaces pytest indents its explanation by), at most
    MAX_DETAIL of them, each cut."""
    detail = []
    for line in lines:
        line = line[2:] if line.startswith("  ") else line
        if line.startswith(("- ", "+ ")) and len(detail) < MAX_DETAIL:
            detail.append(_clean(line, MAX_DETAIL_LINE))
    return detail


def _unittest(line):
    """What unittest's line for a failed comparison compared (the line without the error's name), or
    None for a line that is none: ``value != value``, ``value == value`` (before `` within 7
    places (...)``), or two values around one of the worded operators; after ``is not`` also
    ``true``, ``false`` and ``an instance of`` a class or a tuple of classes. Each value is whole
    (_value) and nothing stands beside the two. A line that prints a pattern of the test tells
    nothing whatever it holds (_PATTERN_LINE).

    Two lines are read although their sides are no whole values. One that unittest itself heads
    (_SEQUENCE: two lists, tuples or other sequences differ) is read as it stands wherever it
    holds `` != ``: unittest writes that head and no test's own words start with it by chance.
    And one of two long values, of which unittest took pieces out (_shortened).

    What this cannot keep out is a message that its test wrote in the shape of such a line on
    purpose: two quoted strings, two <...> reprs or a call with literal arguments around an
    operator, unittest's own head before it, or its marks inside it."""
    if not line.startswith(_UNITTEST_ERROR):
        return None
    said = line[len(_UNITTEST_ERROR):]
    if _PATTERN_LINE.match(said):
        return None
    if _SEQUENCE.match(said):
        return said if _UNEQUAL in said else None
    left = _value(said, 0)
    operator = _OPERATOR_BETWEEN.match(said, left) if left is not None else None
    right = None
    if operator is not None:
        at = operator.end()
        if operator.group(2):  # "is not": unittest's own "true" and "false" end the line, a class follows "an instance of"
            if said[at:] in ("true", "false"):
                return said
            at += len(_INSTANCE) if said.startswith(_INSTANCE, at) else 0
        right = _value(said, at)
        if right is not None and operator.group(1):
            right = _almost(said, right)
    return said if right == len(said) or (_MARK.search(said) and _shortened(said)) else None


def _almost(text, at):
    """Where the line of an assertAlmostEqual ends that holds its two values before ``at``: after
    `` within``, a value and ``places`` or ``delta``, then in parentheses the value of how far
    apart they are; ``at`` where no such words follow, None where they do not end so."""
    if not text.startswith(_WITHIN, at):
        return at
    at = _value(text, at + len(_WITHIN))
    closeness = _CLOSENESS.match(text, at) if at is not None else None
    if closeness is None or not text.startswith(_APART[0], closeness.end()):
        return closeness and closeness.end()
    at = _value(text, closeness.end() + len(_APART[0]))
    return at + len(_APART[1]) if at is not None and text.startswith(_APART[1], at) else None


def _value(text, start):
    """Where the one complete value ends that ``text`` holds at ``start``, as a repr writes a value,
    or None where it holds none: a piece that stands for itself (_PIECE: a quoted string, a
    number, a constant's name, a <...> repr), or a structure in round, square or curly brackets
    that are balanced, a round one also after the dotted name of a class (``Decimal('1')``,
    ``datetime.date(2020, 1, 1)``, ``Point(x=1, y=[2])``). What stands inside the brackets is
    read: it is made of such values, of commas and colons and of the names of ``name=value``.
    A bare word is none of these, so an expression of the test (``len(result)``,
    ``sorted(names)``) and a sentence in brackets are no value. One kind of name is a value in
    one place: a constant's dotted name as a later argument of a call or after ``name=``
    (_NAMED: ``re.compile('a+', re.IGNORECASE)``, ``tzinfo=datetime.timezone.utc``). One pass
    over the text."""
    at, closing = start, []
    while at < len(text):
        piece = _PIECE.match(text, at)
        if piece:
            at = piece.end()
        elif text[at] in ")]}":
            if not closing or closing.pop()[-1] != text[at]:
                return None
            at += 1
        else:
            found = _OPENING.match(text, at) or (_BETWEEN.match(text, at) if closing else None)
            if found is None:
                return None
            at = found.end()
            if found.re is _OPENING:
                closing.append(_CALLED if at - found.start() > 1 else _CLOSING[text[at - 1]])
            elif closing[-1] == _CALLED and text[found.start()] != ":":
                named = _NAMED.match(text, at)
                at = named.end() if named else at
            continue
        if not closing:
            return at
    return None


def _shortened(said):
    """Whether ``said`` is unittest's line for two values that are not equal, of which it took
    pieces out (_MARK): `` != `` between two sides, each a whole value or what is left of one
    (_left). Only assertEqual shortens, so no other operator is read this way. Which `` != ``
    stands between the sides cannot be known where a piece is missing: the first MAX_SPLITS
    are tried."""
    at = -1
    for _ in range(MAX_SPLITS):
        at = said.find(_UNEQUAL, at + 1)
        if at < 0:
            return False
        if _left(said[:at]) and _left(said[at + len(_UNEQUAL):]):
            return True
    return False


def _left(side):
    """Whether ``side`` is one whole value, or what unittest left of one: the texts around at most
    MAX_MARKS marks (unittest leaves some text on each side of a piece it takes out), each
    made of the pieces of a value as far as it can be read. A mark stands
    for text that may open or close a string, a <...> repr or brackets. So what follows one is
    read from each place it may have left the reading in (_RESUMED), a bracket that closes there
    may close one that was taken out, and what stands before one may end inside a piece
    (_CUT_SHORT). A bare word that no mark touches is no piece of a value here either, and
    the quote or bracket that opens the value before the first mark is closed by the side's
    last character."""
    texts = _MARK.split(side)
    if len(texts) == 1:
        return _value(side, 0) == len(side)
    outermost = _OUTERMOST.search(texts[0])
    return len(texts) <= MAX_MARKS + 1 and all(texts) and (not outermost or side.endswith(_ENDING[outermost.group()])) and all(
        any(_pieces(text, resumed.end(), index == 0, index == len(texts) - 1)
            for resumed in ([re.match("", text)] if index == 0 else (pattern.match(text) for pattern in _RESUMED)) if resumed)
        for index, text in enumerate(texts))


def _pieces(text, at, first, last):
    """Whether ``text`` from ``at`` on is made of the pieces of a value (_value). ``first``: it is
    the start of the side, so every bracket that closes was opened in it. ``last``: it is the
    end of the side, so what it opened is closed and it ends with a piece; else it may end
    inside one (_CUT_SHORT). A round bracket is a call's also where the end of a name stands
    before it (the name's start was taken out), and after a mark the bracket that is open may
    be one: a constant's dotted name may stand there as in a call (_NAMED)."""
    closing = []
    while at < len(text):
        found = _PIECE.match(text, at) or _OPENING.match(text, at) or _BETWEEN.match(text, at)
        if found is not None:
            start, at = found.start(), found.end()
            if found.re is _OPENING:
                called = at - start > 1 or (start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"))
                closing.append(_CALLED if called and text[at - 1] == "(" else _CLOSING[text[at - 1]])
            elif found.re is _BETWEEN and text[start] != ":" and (closing[-1] == _CALLED if closing else not first):
                named = _NAMED.match(text, at)
                at = named.end() if named else at
        elif text[at] in ")]}" and (closing or not first):
            if closing and closing.pop()[-1] != text[at]:
                return False
            at += 1
        else:
            return not last and _CUT_SHORT.fullmatch(text, at) is not None
    return not (last and closing)


def _own(lines):
    """The lines of unittest's difference without the message the test gave its assertion: unittest
    joins that to the last line of its own with " : ", so the first line that holds it is cut
    there and no line after it is read."""
    for index, line in enumerate(lines):
        if _OWN_MESSAGE in line:
            return [*lines[:index], line.partition(_OWN_MESSAGE)[0]]
    return lines


def _unmatched(lines):
    """The lines of pytest's report that an error's message did not match the pattern its test
    expected (_NO_MATCH), as one comparison: NO_MATCH, then the pattern and the message, each as
    pytest printed it under the names pytest 8.4 gives them, cut like a line of a difference. Here
    the runner says which is which: a pattern is no value. None for a pattern that is not plain
    text (plain_pattern), and where the two lines are not the ones that follow."""
    pattern, actual = _NO_MATCH_PATTERN.fullmatch(lines[1]), _NO_MATCH_MESSAGE.fullmatch(lines[2])
    if not pattern or not actual or not plain_pattern(pattern.group(1)):
        return None
    return [NO_MATCH, _clean("Expected regex: " + pattern.group(1), MAX_DETAIL_LINE),
            _clean("Actual message: " + actual.group(1), MAX_DETAIL_LINE)]


def plain_pattern(shown):
    """Whether ``shown``, a pattern as pytest printed it, is plain text: the repr of one string (a
    pattern compiled with flags is printed as ``re.compile(...)`` and is none) of at most
    MAX_PATTERN characters, in which nothing outside a backslash's escape chooses, groups, lists
    or repeats: none of ``| ( ) [ ] { } * + ?``.

    In such a pattern a character stands for itself, or is ``.``, ``^``, ``$`` or an escape, which
    stand for one character or for a place. The pattern matched the message of the original's
    error (the case passed there), so every piece of its text is text of that message, in that
    order, and none of it could be left out. A pattern with an alternative, an optional or
    repeated part, a class, a group (a comment, a flag and a lookahead are groups) can match the
    original's message and still hold a sentence that its designer wrote for the author, and a
    failed match prints the whole pattern. That one is not told, like the message a test writes
    for its assertion."""
    if not isinstance(shown, str) or len(shown) > MAX_PATTERN or shown[:1] not in ("'", '"'):
        return False
    try:
        pattern = ast.literal_eval(shown)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return False
    return isinstance(pattern, str) and repr(pattern) == shown and not _OPERATOR.search(_ESCAPE.sub("", pattern))


def _marked(text):
    """The last block of lines pytest marks with ``E`` in a failure's text, without the mark and the
    indentation of the block's first line, and without the error's name before a rewritten
    assertion; "" when the text has none."""
    block, blocks = [], []
    for line in str(text or "").splitlines():
        if line == "E" or line.startswith("E "):
            block.append(line)
        elif block:
            blocks.append(block)
            block = []
    block = block or (blocks[-1] if blocks else [])
    if not block:
        return ""
    indent = len(block[0]) - len(block[0][1:].lstrip()) if block[0][1:].strip() else 1
    lines = [line[indent:] if len(line) >= indent else "" for line in block]
    if lines[0].startswith("AssertionError: assert "):
        lines[0] = lines[0][len("AssertionError: "):]
    return "\n".join(lines)


def stated(value):
    """What a check's result holds for a case under ``case_assertions`` as the lines a feedback
    states: compared's lines, or the one line a check that is no JUnit report wrote itself.
    None for anything else."""
    lines = [value] if isinstance(value, str) else value
    if not isinstance(lines, list) or not lines or not all(isinstance(line, str) for line in lines):
        return None
    return [_clean(lines[0].splitlines()[0] if lines[0] else "", MAX_LINE),
            *(_clean(line.splitlines()[0] if line else "", MAX_DETAIL_LINE) for line in lines[1:1 + MAX_DETAIL])]


def first_difference(before, after):
    """Where what a check's program printed on a candidate (``after``: its result) first differs from
    what it printed on the original (``before``): {"stream", "line", "lines"}, the stream that
    differs (standard output before standard error), the number of the first line that differs
    and that line of both outputs, each as an author may read it (_clean) and the two in an order
    that does not say which is whose (sorted); ENDED stands for the line of an output that has no
    such line. Two long lines that read the same once cut, because they first differ beyond the
    fixed length, are shown from a little before that difference instead (from_difference): the
    same text twice tells a repair nothing. Where the two lines still read the same as they are
    shown, one more key says why: ``same_text`` when they differ in white space, in control
    characters or in how they end, else ``not_shown``: they differ only in a part that is masked
    (an absolute path, an object's address). None where nothing can be said: an output that was
    cut, one that was not kept, or streams that read the same."""
    if not isinstance(before, dict) or not isinstance(after, dict) or before.get("output_truncated") or after.get(
            "output_truncated"):
        return None
    for stream in STREAMS:
        old, new = before.get(stream), after.get(stream)
        if not isinstance(old, str) or not isinstance(new, str) or old == new:
            continue
        ours, theirs = old.splitlines(keepends=True), new.splitlines(keepends=True)
        at = next((index for index, pair in enumerate(zip(ours, theirs)) if pair[0] != pair[1]), min(len(ours), len(theirs)))
        raw = [lines[at] if at < len(lines) else None for lines in (ours, theirs)]
        shown = sorted(ENDED if line is None else _clean(line.rstrip("\r\n"), MAX_LINE) for line in raw)
        why = {}
        if shown[0] == shown[1]:
            blank = None not in raw and _BLANK.sub("", raw[0]) == _BLANK.sub("", raw[1])
            # As an author may read them, whole: what differs there differs beyond the length a line is cut to.
            whole = [] if blank or None in raw else [readable(line.rstrip("\r\n")) for line in raw]
            if whole and whole[0] != whole[1]:
                shown = sorted(from_difference(*whole, MAX_LINE))
            else:
                why = {"same_text" if blank else "not_shown": True}
        return {"stream": stream, "line": at + 1, "lines": shown, **why}
    return None


def record(config, authoring):
    """Note in the job directory what the author call that is about to start is told: the assertions
    the feedback installed in ``authoring`` states, by failed obligation, and where it says a
    program's output first differs. Returns the record, or None for a call that is told none."""
    authoring = Path(authoring)
    try:
        failed = json.loads((authoring / ".nanolize-rewrite" / "feedback.json").read_text()).get("failed_obligations")
    except (OSError, ValueError, AttributeError):
        return None
    checks = [{"id": item.get("id"), "capabilities": item.get("capabilities"), "cases": item.get("assertions") or [],
               **({"omitted": item["omitted_assertions"]} if item.get("omitted_assertions") else {}),
               **({"output_difference": item["output_difference"]} if item.get("output_difference") else {})}
              for item in failed if isinstance(item, dict) and (item.get("assertions") or item.get("output_difference"))
              ] if isinstance(failed, list) else []
    if not checks:
        return None
    told = {"schema_version": 1, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workspace": "job" if authoring == Path(config["job_dir"]) / "authoring" else authoring.parent.name,
            "checks": checks}
    records = Path(config["job_dir"]) / RECORDS
    records.mkdir(mode=0o700, exist_ok=True)
    (records / (uuid.uuid4().hex + ".json")).write_text(json.dumps(told, indent=2, sort_keys=True) + "\n")
    return told


def _records(job_dir):
    records = Path(job_dir) / RECORDS
    for path in sorted(records.glob("*.json")) if records.is_dir() else ():
        try:
            told = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(told, dict) and isinstance(told.get("checks"), list):
            yield told


def given(job_dir):
    """What a job told its repairs, for its delivery: how many author calls were told what failed
    assertions compared or where a program's output first differed, of how many cases, of how many
    outputs and of which checks (by alias); None when none was."""
    calls, cases, outputs, checks = 0, 0, 0, set()
    for told in _records(job_dir):
        calls += 1
        for check in told["checks"]:
            checks.add(check.get("id"))
            cases += len(check.get("cases") or [])
            outputs += bool(check.get("output_difference"))
    return {"author_calls": calls, "cases": cases, "output_differences": outputs,
            "checks": sorted(filter(None, checks))} if calls else None
