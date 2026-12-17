# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the designer and the reviewer of Go files are told of the Go gate, held to what the gate does.

A file of a Go leaf is refused before anything is built by three readers of names and texts: the table of
languages, which says what kind of file a name is (languages.designed), the path gate of a compiled leaf
(leaf_test_design._compiled_path) and the Go toolkit's reader of a file's text (compiled.go.check_file); the
gate of an answer joins them (leaf_test_design._compiled_reasons). What they refuse is told in one entry,
shared.test_refusals.go, which the designer of Go files reads before it writes and the reviewer of those files
reads in the same words.

Each test gives the gate its input and reads the verdict, and then reads the words that state the rule in the
two prompts as their builders assemble them. So a rule the gate applies and the entry leaves out, a word the
entry names and the gate lets pass, and a sentence that only one of the two readers gets, fail here. Nothing
is built: every reader here reads a name or a text."""

from __future__ import annotations

import inspect
import itertools
import re
import tempfile
import unittest

from nanolize import languages, leaf_test_design, prompts, scenarios
from nanolize.compiled import go

LEAF = "leaf.one"
HEAD = "//go:build nanolize\n\npackage toy_test\n\n"
TEST = HEAD + 'import "testing"\n\nfunc TestAdds(t *testing.T) {\n\tif 1+1 != 2 {\n\t\tt.Fatal("no")\n\t}\n}\n'
SCENARIO = HEAD + 'import "nanolize"\n\nfunc init() {\n\tnanolize.Scenario("one", func() string { return "a" })\n}\n'
VALID = {"test": TEST, "scenario": SCENARIO}


def importing(kind, path, under=""):
    """The valid file of ``kind`` with the package ``path`` imported beside its own import, under the name
    ``under`` where one is given."""
    own = '"testing"' if kind == "test" else '"nanolize"'
    return VALID[kind].replace("import " + own, 'import (\n\t%s"%s"\n\t%s\n)' % (under and under + " ", path, own))


def reasons(name, kind, content):
    """What the gate of an answer holds against the file ``name`` of ``kind`` with the text ``content``, listed
    for the leaf directly in the leaf's directory of a tree that is empty."""
    with tempfile.TemporaryDirectory() as tree:
        return leaf_test_design._compiled_reasons({"path": leaf_test_design._directory(LEAF) + name, "content": content},
                                                  LEAF, tree, set(), languages.GO, kind)


def allowed(name, kind):
    """Whether the path gate takes ``name``, directly in the leaf's directory, as a file of ``kind``."""
    return leaf_test_design._compiled_path(leaf_test_design._directory(LEAF) + name, LEAF, languages.GO, kind)


class Told(unittest.TestCase):
    """The two assembled prompts of Go files, and the entry both are given."""

    def setUp(self):
        self.entry = prompts.text("shared.test_refusals.go")
        self.designer = leaf_test_design._designer_prompt(60, kind=languages.GO, scenarios=True)
        self.reviewer = leaf_test_design._reviewer_prompt(True, language=languages.GO)

    def told(self, words):
        """``words`` stand in the shared entry, and so in what the designer and the reviewer read."""
        self.assertIn(words, self.entry)
        for prompt in (self.designer, self.reviewer):
            self.assertIn(self.entry, prompt)
            self.assertEqual(prompt.count(words), 1, words)  # once: no second sentence says the rule again

    def untold(self, words):
        for prompt in (self.designer, self.reviewer):
            self.assertNotIn(words, prompt)


class TheListSaysWhichFilesItSpeaksOf(Told):
    """The list of what is refused in a file's text stands in a paragraph of its own, so it names its files: a test
    file and a scenario file are held to the same list, but for what each must register."""

    def test_a_scenario_file_is_refused_for_what_a_test_file_is(self):
        for kind, valid in VALID.items():
            self.assertEqual(go.check_file(kind, valid), [], kind)
            held = {valid.replace(go.CONSTRAINT + "\n", "// a designed file\n"): "Its first line is not `%s`" % go.CONSTRAINT,
                    valid.replace("package toy_test\n", ""): "It has no package clause",
                    valid.replace("package toy_test", "package main"): "It is a package main",
                    valid + "func main() {}\n": "It defines a function main",
                    importing(kind, "os/exec"): "It starts a process",
                    valid + "func start() { syscall.Exec(\"x\", nil, nil) }\n": "It starts a process",
                    importing(kind, "net/http"): "It opens a socket (net/http)",
                    valid + "func open() { syscall.Socket(0, 0, 0) }\n": "It opens a socket",
                    valid + "func clear() { os.Clearenv() }\n": "It names the knockout's switch",
                    valid + "// " + go.ARMED + "\n": "It names the knockout's switch"}
            self.assertEqual(len(held), 10)
            for text, said in held.items():
                self.assertNotEqual(text, valid, (kind, said))
                refused = go.check_file(kind, text)
                self.assertEqual(len(refused), 1, (kind, said, refused))
                self.assertTrue(refused[0].startswith(said), (kind, said, refused))
        self.told("for a Go file of this design, a test file and a scenario file alike: a first line that is not "
                  + go.CONSTRAINT + "; no package clause, or package main; a function main;")
        self.untold("for such a file")

    def test_what_a_file_must_register_is_said_for_each_kind(self):
        self.assertEqual(go.check_file("test", SCENARIO), ["It registers no test (a top-level func TestName(t *testing.T))"])
        self.assertEqual(go.check_file("scenario", TEST), [
            'It registers no scenario (nanolize.Scenario("name", func() string { ... }) in an init function)'])
        self.assertEqual(reasons("x_test.go", "test", SCENARIO)[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertEqual(reasons("scenario_x.go", "scenario", TEST)[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        self.told("no top-level Test function in a test file")
        self.told("and no registration nanolize.Scenario(...) in a scenario file;")


class TheNamesOfFiles(Told):
    """The kind of a Go file is read from its name, a benchmark's and a scenario's form before a test file's: a test
    file's name must not begin with bench_ or scenario_, and a scenario file's must not end in _test.go."""

    # name: (what the table of languages reads it as, taken as a test file, taken as a scenario file)
    NAMES = {"bench_test.go": ("benchmark", False, False),
             "scenario_test.go": ("scenario", False, False),
             "bench_x_test.go": ("benchmark", False, False),
             "scenario_x_test.go": ("scenario", False, False),
             "scenario_test_x.go": ("scenario", False, True),
             "x_test.go": ("test", True, False),
             "scenario_x.go": ("scenario", False, True)}

    def test_the_gate_reads_each_name_as_the_sentences_say(self):
        for name, (kind, as_test, as_scenario) in self.NAMES.items():
            self.assertEqual(languages.designed(name), (languages.GO, kind), name)
            self.assertEqual((allowed(name, "test"), allowed(name, "scenario")), (as_test, as_scenario), name)
            self.assertEqual(reasons(name, "test", TEST), [] if as_test else ["invalid_or_taken_path"], name)
            self.assertEqual(reasons(name, "scenario", SCENARIO), [] if as_scenario else ["invalid_or_taken_path"], name)
        self.told("Whether a Go file is a test file, a scenario file or a benchmark file the harness reads from its name: "
                  "it reads a name that begins with bench_ as a benchmark file's and one that begins with scenario_ as a "
                  "scenario file's before it asks whether the name ends in _test.go, as a test file's does.")
        # The names the sentences give as examples are among the ones read here, with the verdict they give them.
        no_test = "bench_test.go, scenario_test.go and bench_x_test.go are no test files."
        no_scenario = "(scenario_test.go, scenario_x_test.go; scenario_test_x.go is a scenario file)"
        self.told("So a test file whose name begins with bench_ or scenario_ is refused (invalid_or_taken_path): " + no_test)
        self.told("A scenario file whose name ends in _test.go is refused under the same code " + no_scenario)
        for name in re.findall(r"[a-z_]+\.go", no_test):
            self.assertFalse(self.NAMES[name][1], name)
        refused, _, taken = no_scenario.strip("()").partition("; ")
        for name in re.findall(r"[a-z_]+\.go", refused):
            self.assertFalse(self.NAMES[name][2], name)
        self.assertTrue(self.NAMES[re.findall(r"[a-z_]+\.go", taken)[0]][2])

    def test_the_two_rules_are_the_gate_s_for_every_name_of_these_words(self):
        # Every name of up to four of these words joined by underscores: the rule as the sentences state it, a
        # beginning and an end of the whole name, is what the gate does, as test file and as scenario file.
        words = ("bench", "scenario", "test", "x", "")
        names = {"_".join(parts) + ".go" for count in range(1, 5) for parts in itertools.product(words, repeat=count)}
        for name in sorted(names):
            test_form = re.fullmatch(r"[a-z0-9_]+_test\.go", name) is not None
            scenario_form = re.fullmatch(r"scenario_[a-z0-9_]+\.go", name) is not None
            self.assertEqual(allowed(name, "test"), test_form and not name.startswith(("bench_", "scenario_")), name)
            self.assertEqual(allowed(name, "scenario"), scenario_form and not name.endswith("_test.go"), name)

    def test_the_designer_s_own_paragraph_no_longer_says_the_rule_of_a_name_another_way(self):
        # It said that a <name> must not BEGIN with scenario_ or bench_ (bench_test.go has the <name> bench) and that
        # a scenario file's <name> must not END in _test (scenario_test.go has the <name> test).
        own = prompts.text("test_designer.go")
        self.assertIn("it is named <name>_test.go in the payload's directory", own)
        self.assertIn("is named scenario_<name>.go: a package of any name but main", own)
        for words in ("must not begin with scenario_ or bench_", "does not end in _test"):
            self.assertNotIn(words, own)
            self.untold(words)


class TheNamesOfCases(Told):
    """A case's name is an identifier of at most go.MAX_NAME characters: a Test function's, and the one a scenario is
    registered under, which the common rule of scenario cases would let begin with a digit."""

    def test_a_scenario_that_begins_with_a_digit_is_refused_before_any_build(self):
        said = "The name '2_inputs' is no identifier of at most %d characters" % go.MAX_NAME
        text = SCENARIO.replace('"one"', '"2_inputs"')
        self.assertIsNotNone(scenarios.case_name("scenario_2_inputs"))  # a name by the rule of every scenario case
        self.assertEqual(go.check_file("scenario", text), [said])
        self.assertEqual(reasons("scenario_x.go", "scenario", text), [leaf_test_design.REFUSED_BEFORE_BUILD, said])
        for name in ("empty_input", "_x", "X9"):
            self.assertEqual(reasons("scenario_x.go", "scenario", SCENARIO.replace('"one"', '"%s"' % name)), [], name)
        for name in ("9", "a-b", "a b", "é"):
            self.assertEqual(len(go.check_file("scenario", SCENARIO.replace('"one"', '"%s"' % name))), 1, name)
        self.told("no identifier (an ASCII letter or an underscore first, then ASCII letters, digits and underscores: "
                  "2_inputs is refused for its first character) or longer than a Test function's name may be (a scenario's "
                  "name has a shorter limit of its own, which a designer reads where it is offered a scenario file, and a name "
                  "between the two is refused for that one);")
        # A scenario's name that is longer than a Test function's may be is the toolkit's to refuse, before any build,
        # in the words that give that number; a shorter one that is too long for a scenario is the design's.
        long = "x" * (go.MAX_NAME + 1)
        text = SCENARIO.replace('"one"', '"%s"' % long)
        self.assertEqual(reasons("scenario_x.go", "scenario", text),
                         [leaf_test_design.REFUSED_BEFORE_BUILD, "The name %r is no identifier of at most %d characters" % (long, go.MAX_NAME)])
        self.assertEqual(reasons("scenario_x.go", "scenario", SCENARIO.replace('"one"', '"%s"' % long[:-1]))[0], "invalid_scenario_function")

    def test_a_test_function_s_name_is_ascii_and_at_most_as_long_as_the_toolkit_takes(self):
        longest = "Test" + "X" * (go.MAX_NAME - len("Test"))
        self.assertEqual(go.check_file("test", TEST.replace("TestAdds", longest)), [])
        for name in (longest + "X", "TestÄx", "TestXé"):
            refused = go.check_file("test", TEST.replace("TestAdds", name))
            self.assertEqual(refused, ["The name %r is no identifier of at most %d characters" % (name, go.MAX_NAME)])
            self.assertEqual(reasons("x_test.go", "test", TEST.replace("TestAdds", name))[0],
                             leaf_test_design.REFUSED_BEFORE_BUILD)
        self.told("a Test function whose name holds anything but ASCII letters, digits and underscores or is longer than "
                  "%d characters;" % go.MAX_NAME)

    def test_the_length_of_a_scenario_s_name_is_the_one_said_of_every_scenario_case(self):
        # The toolkit's number is said of a Test function alone: a scenario's name that the toolkit takes is still
        # refused where it is longer than a case of any scenario file may be, and that number is the one its designer
        # reads where scenario files are described.
        fits = "x" * (scenarios.MAX_CASE_NAME - len("scenario_"))
        self.assertEqual(reasons("scenario_x.go", "scenario", SCENARIO.replace('"one"', '"%s"' % fits)), [])
        for name in (fits + "x", "x" * go.MAX_NAME):
            text = SCENARIO.replace('"one"', '"%s"' % name)
            self.assertEqual(go.check_file("scenario", text), [])
            code, said = reasons("scenario_x.go", "scenario", text)
            self.assertEqual(code, "invalid_scenario_function")
            self.assertIn("at most %d characters with its scenario_" % scenarios.MAX_CASE_NAME, said)
        self.assertEqual(self.designer.count("at most %d characters with its scenario_" % scenarios.MAX_CASE_NAME), 1)
        self.assertEqual(self.entry.count(str(go.MAX_NAME)), 1)
        self.assertIsNone(re.search(r"\b%d\b" % scenarios.MAX_CASE_NAME, self.entry))
        # The paragraph of refusals said that "the scenario paragraph" names that limit. The reviewer's paragraph
        # on scenario files names none, and a designer that is offered no scenario file has no such paragraph:
        # the clause says who reads the limit and where, which holds in each of the three texts.
        alone = leaf_test_design._designer_prompt(60, kind=languages.GO, scenarios=False)
        for prompt in (alone, self.reviewer):
            self.assertIn(self.entry, prompt)
            self.assertNotIn("at most %d characters with its scenario_" % scenarios.MAX_CASE_NAME, prompt)
        self.assertNotIn("the scenario paragraph", self.entry)
        for prompt in (self.designer, alone, self.reviewer):
            self.assertEqual(prompt.count("a scenario's name has a shorter limit of its own, which a designer reads where it is "
                                          "offered a scenario file"), 1)


class TheNamesTheHarnessCannotRead(Told):
    """A scenario's name is read in the file's text: one that is no plain string literal is refused, and so is a
    name that two cases of a file have."""

    def test_a_name_that_is_no_plain_string_literal_is_refused(self):
        said = ["A case is registered under a name that is no plain string literal, so its name cannot be read"]
        for written in ("name", "name()", "names[0]", '"o\\x6ee"', '"a\\tb"'):
            text = SCENARIO.replace('"one"', written)
            self.assertEqual(go.check_file("scenario", text)[:1], said, written)
            self.assertEqual(reasons("scenario_x.go", "scenario", text)[0], leaf_test_design.REFUSED_BEFORE_BUILD, written)
        self.assertEqual(go.check_file("scenario", SCENARIO.replace('"one"', "`one`")), [])  # a raw string is one
        self.told("a scenario registered under a name that is no plain string literal (a constant, a call or a string "
                  "written with a backslash, none of which the harness reads; of a name put together from a literal and more "
                  "it reads the literal alone) or no identifier (")
        # Of a name that begins with a literal the gate reads that literal and lets the file pass.
        joined = SCENARIO.replace('"one"', '"o" + "ne"')
        self.assertNotEqual(joined, SCENARIO)
        self.assertEqual(go.check_file("scenario", joined), [])
        self.assertEqual([case["name"] for case in go.cases("scenario", joined)], ["scenario_o"])

    def test_a_name_that_two_cases_have_is_refused(self):
        twice = SCENARIO + 'func init() {\n\tnanolize.Scenario("one", func() string { return "b" })\n}\n'
        self.assertEqual(go.check_file("scenario", twice), ["The name 'one' is registered twice"])
        self.assertEqual(go.check_file("test", TEST + "func TestAdds(t *testing.T) { t.Fail() }\n"),
                         ["The name 'TestAdds' is registered twice"])
        self.assertEqual(reasons("scenario_x.go", "scenario", twice)[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        self.told("a name that two cases of one file have;")


def spelled(pattern):
    """The words a pattern of the gate stands for: its alternations written out, a point for the escaped one,
    without the white space the gate lets stand around the point and without the bounds of a word."""
    plain = pattern.replace(r"\b", "").replace(r"[ \t]*", "").replace(r"\.", ".")

    def parts(text):  # the alternatives of ``text``, cut at the bars outside every group
        found, depth, start = [], 0, 0
        for at, char in enumerate(text):
            depth += {"(": 1, ")": -1}.get(char, 0)
            if char == "|" and not depth:
                found.append(text[start:at])
                start = at + 1
        return found + [text[start:]]

    def words(text):
        found, at = [""], 0
        while at < len(text):
            if text[at] == "(":
                depth, end = 1, at + 1
                while depth:
                    depth += {"(": 1, ")": -1}.get(text[end], 0)
                    end += 1
                inner = [word for part in parts(text[at + 1:end - 1]) for word in words(part)]
                found, at = [head + word for head in found for word in inner], end
            else:
                found, at = [head + text[at] for head in found], at + 1
        return found

    return sorted(word for part in parts(plain) for word in words(part))


class TheWordsOfTheLists(Told):
    """Every word the toolkit refuses for a process, a socket and the knockout's switch stands in the entry, every word
    the entry names is refused, and what the entry says passes, passes."""

    def pattern(self, word):
        """The one pattern of check_file that holds ``word``, as its source writes it."""
        found = [pattern for pattern in re.findall(r're\.search\(r"((?:[^"\\]|\\.)*)"', inspect.getsource(go.check_file))
                 if word in pattern]
        self.assertEqual(len(found), 1, word)
        return found[0]

    def clause(self, start):
        """What the entry says in brackets after ``start``."""
        found = re.search(re.escape(start) + r" \(([^()]*)\)", self.entry)
        self.assertIsNotNone(found, start)
        self.told(found.group(0))
        return found.group(1)

    def refused(self, added, said, kind="test"):
        text = VALID[kind] + added
        self.assertEqual(go.check_file(kind, text), [said], added)
        self.assertEqual(reasons("x_test.go" if kind == "test" else "scenario_x.go", kind, text),
                         [leaf_test_design.REFUSED_BEFORE_BUILD, said], added)

    def test_what_starts_a_process(self):
        said = "It starts a process (os/exec, os.StartProcess or the syscall package's)"
        clause = self.clause("what starts a process")
        calls = spelled(self.pattern("StartProcess"))
        self.assertEqual(calls, ["os.StartProcess", "syscall.Exec", "syscall.ForkExec", "syscall.StartProcess"])
        self.assertEqual(sorted(re.findall(r"\b(?:os|syscall)\.[A-Za-z]+", clause)), calls)
        self.assertIn('"os/exec" in imported', inspect.getsource(go.check_file))
        self.assertTrue(clause.startswith("an import of os/exec, "))
        for call in calls:
            self.refused("func start() { %s(\"x\", nil, nil) }\n" % call, said)
            self.assertEqual(go.check_file("test", TEST + "// %s\nvar text = \"%s\"\n" % (call, call)), [], call)
        for kind, under in (("test", ""), ("scenario", "run")):  # by its path, whatever the file calls the package
            self.assertEqual(go.check_file(kind, importing(kind, "os/exec", under)), [said], kind)

    def test_what_opens_a_socket(self):
        clause = self.clause("what opens a socket")
        refused, _, passes = clause.partition("; ")
        self.assertEqual(go._SOCKETS.pattern, r"^(net|net/http(/.*)?|net/rpc(/.*)?|net/smtp)$")
        below = {"net/http": "of net/http or a package below it", "net/rpc": "of net/rpc or one below it"}
        for path in go._SOCKETS.pattern[2:-2].split("|"):
            base = path.replace("(/.*)?", "")
            self.assertRegex(refused, r"\b%s\b" % re.escape(below.get(base, base)), path)
            self.assertEqual(base in below, path != base, path)
            for name in [base] + ([base + "/inner", base + "/inner/most"] if base in below else []):
                self.assertEqual(go.check_file("test", importing("test", name)), ["It opens a socket (%s)" % name], name)
            if base not in below and base != "net":
                self.assertEqual(go.check_file("test", importing("test", base + "/inner")), [], base)
        calls = spelled(self.pattern("Socket"))
        self.assertEqual(calls, ["syscall.Bind", "syscall.Connect", "syscall.Socket"])
        self.assertEqual(sorted(re.findall(r"\bsyscall\.[A-Za-z]+", refused)), calls)
        for call in calls:
            self.refused("func open() { %s(0, 0, 0) }\n" % call, "It opens a socket (the syscall package's)")
        # What the sentence says passes, passes, and is every package below net that the sentence lets pass.
        self.assertEqual(passes, "net/url, net/netip, net/mail and net/textproto handle text and pass")
        for path in re.findall(r"\bnet/[a-z]+", passes):
            self.assertIsNone(go._SOCKETS.match(path), path)
            self.assertEqual(go.check_file("test", importing("test", path)), [], path)
        self.assertEqual(re.findall(r"\bnet(?:/[a-z]+)?", refused), ["net", "net/http", "net/rpc", "net/smtp"])

    def test_the_knockout_s_own_switch(self):
        said = "It names the knockout's switch (%s) or clears the environment that holds it" % go.ARMED
        clause = self.clause("the knockout's own switch")
        self.assertEqual(clause, "the word %s anywhere in the file, os.Clearenv, syscall.Clearenv" % go.ARMED)
        calls = spelled(self.pattern("Clearenv"))
        self.assertEqual(calls, ["os.Clearenv", "syscall.Clearenv"])
        self.assertEqual(sorted(re.findall(r"\b(?:os|syscall)\.[A-Za-z]+", clause)), calls)
        for call in calls:
            self.refused("func clear() { %s() }\n" % call, said)
            self.assertEqual(go.check_file("test", TEST + "// %s()\n" % call), [], call)
        for anywhere in ("// %s\n", "var held = \"%s\"\n", "var x%sx = 1\n"):  # a comment, a string, a part of a name
            self.refused(anywhere % go.ARMED, said, "scenario")


class HowATestFunctionIsRead(Told):
    """The toolkit reads a Test function in the file's text, in one form: a function written another way is no case,
    and a file of such functions alone is refused as one without a Test function."""

    def test_a_test_function_written_another_way_is_no_case(self):
        said = ["It registers no test (a top-level func TestName(t *testing.T))"]
        head = "func TestAdds(t *testing.T) {"
        unread = {"the package under another name": TEST.replace('"testing"', 'tt "testing"').replace("*testing.T", "*tt.T"),
                  "a parameter without a name": TEST.replace(head, "func TestAdds(*testing.T) {"),
                  "a head on several lines": TEST.replace(head, "func TestAdds(\n\tt *testing.T,\n) {"),
                  "a head that does not begin its line": TEST.replace(head, "\t" + head)}
        for what, text in unread.items():
            self.assertNotEqual(text, TEST, what)
            self.assertEqual((go.check_file("test", text), go.cases("test", text)), (said, []), what)
            self.assertEqual(reasons("x_test.go", "test", text)[0], leaf_test_design.REFUSED_BEFORE_BUILD, what)
            # Beside a function that is read, such a function is no case of the file, and nothing is held against it.
            both = text + "func TestRead(t *testing.T) { t.Fail() }\n"
            self.assertEqual((go.check_file("test", both), [case["name"] for case in go.cases("test", both)]),
                             ([], ["TestRead"]), what)
        for read in (TEST.replace(head, "func TestAdds(_ *testing.T) {"), TEST.replace(head, "func TestAdds(/* the case's */ t *testing.T) {"),
                     TEST.replace(head, "func  TestAdds ( t  * testing . T ) {")):
            self.assertEqual((go.check_file("test", read), [case["name"] for case in go.cases("test", read)]),
                             ([], ["TestAdds"]), read)
        self.told("no top-level Test function in a test file, which the harness reads only where it is written func "
                  "TestName(t *testing.T) on one line, from the line's first character, with a name for the parameter and "
                  "the package testing under its own name (a Test function written otherwise is no case),")


if __name__ == "__main__":
    unittest.main()
