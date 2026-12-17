# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the designer and the reviewer of C++ files are told of the gate, held to the gate itself.

A C++ file of a design is refused before any build for what the toolkit reads in its text (cpp.check_file).
What it reads is told in one entry of the catalog, shared.test_refusals.cpp, which the designer of such
files reads before it writes one and their reviewer reads in the same words. A sentence that says less than
the gate does lets a file be refused by a rule nobody named, and one that says more sends a designer away
from what it may write. So each test here gives the gate a text and holds its verdict, and then holds the
sentence that states that verdict to both assembled prompts. Nothing is compiled.
"""
import importlib.machinery
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import leaf_test_design, prompts
from nanolize.compiled import cpp

HEAD = '#include "nanolize.h"\n'
CASE = "NANOLIZE_TEST(a) { NANOLIZE_CHECK(1 == 1); }\n"
GOOD = HEAD + CASE
SCENARIO = HEAD + "NANOLIZE_SCENARIO(a) { return std::string(); }\n"
NO_HEADER = 'it does not include the verifier\'s header: #include "nanolize.h"'


def _alternatives(source, at=0):
    """Every text the expression ``source`` matches from ``at`` up to the parenthesis that closes that part
    (or to its end), in the order of its alternatives, and where the part ends. It reads what the gate's
    lists of words are written with: plain characters, alternatives, a group that captures nothing, a class
    of characters, and a ``?`` behind one of them; a class of every character but some that is repeated
    without a bound (``[^>"]*``) is written as one ``*``. Any other form raises: a list that is written in a
    new way fails the test that ties a sentence to it, and does not pass unread."""
    found, texts = [], [""]
    while at < len(source) and source[at] != ")":
        character = source[at]
        if character == "|":
            found, texts, at = found + texts, [""], at + 1
            continue
        if source.startswith("(?:", at):
            options, at = _alternatives(source, at + 3)
            at += 1
        elif character == "[":
            end = source.index("]", at)
            members, at = source[at + 1:end].replace("\\", ""), end + 1
            if members.startswith("^"):
                if source[at:at + 1] != "*":
                    raise ValueError("this test does not read " + source[at:])
                options, at = ["*"], at + 1
            else:
                options = list(members)
        elif character == "\\" and not source[at + 1].isalnum():
            options, at = [source[at + 1]], at + 2
        elif character.isalnum() or character in "_/":
            options, at = [character], at + 1
        else:
            raise ValueError("this test does not read " + source[at:])
        if source[at:at + 1] == "?":
            options, at = [""] + options, at + 1
        texts = [text + option for text in texts for option in options]
    return found + texts, at


def _captured(pattern):
    """Every text the first capturing group of the gate's expression ``pattern`` matches (_alternatives)."""
    source, at = pattern.pattern, 0
    while source[source.index("(", at) + 1] == "?":
        at = source.index("(", at) + 1
    return _alternatives(source, source.index("(", at) + 1)[0]


def _launcher():
    """The verifier's compiler launcher as a module: it is a program of the package, written without a suffix."""
    loader = importlib.machinery.SourceFileLoader("nanolize_slowcc_told", str(cpp.ASSETS / cpp.LAUNCHER))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


WORD = "0" * 32  # a build directory's own word, which a unit of the verifier's is sealed with
FILE = "designed/test_a.cpp"


def _unit(directory):
    """The verifier's unit of the designed file FILE of a tree below ``directory``, as a build writes it: its
    path, its lines, and the designed file as the launcher names it in a place."""
    out, tree = Path(directory).resolve() / "out", Path(directory).resolve() / "tree"
    unit = cpp._unit(out, tree, cpp._verifier(out), FILE, WORD, str)
    return unit, unit.read_text(encoding="utf-8").split("\n"), os.path.realpath(tree / FILE)


def _sealed(before, after, alone):
    """What the launcher says of a unit before it compiles it (sealed): its line, with the designed file
    written <file>, or None for a unit it compiles. ``before`` and ``after`` are what the compiler shows the
    unit to have written down in front of the designed file and behind it, ``alone`` what it shows for the
    verifier's header alone. No compiler is started: what one would show is given."""
    slowcc = _launcher()
    with tempfile.TemporaryDirectory() as directory:
        unit, _, file = _unit(directory)
        mark = '"nanolize-seal-' + WORD + '-%s" '
        shown = {"unit": mark % "before" + before + "\n" + mark % "after" + after + "\n", "alone": mark % "before" + alone + "\n"}
        with mock.patch.object(slowcc, "_read", lambda words, source, where, name: (shown[name], [])):
            said = slowcc.sealed(["c++", "-std=c++17", "-c", str(unit), "-o", "unit.o"], str(unit), WORD, unit.read_bytes())
    return said if said is None else said.replace(file, "<file>")


class Told(unittest.TestCase):
    """The two assembled prompts of C++ files, and what both hold."""

    @classmethod
    def setUpClass(cls):
        cls.readers = {"designer": leaf_test_design._designer_prompt(60, kind="cpp", scenarios=True),
                       "reviewer": leaf_test_design._reviewer_prompt(True, language="cpp")}

    def said(self, *sentences):
        """Each of ``sentences`` stands in the entry both read, and the entry stands whole in both prompts."""
        entry = prompts.text("shared.test_refusals.cpp")
        for reader, prompt in self.readers.items():
            self.assertIn("\n\n" + entry, prompt, reader)
        for words in sentences:
            self.assertIn(words, entry)

    def unsaid(self, *sentences):
        for words in sentences:
            for reader, prompt in self.readers.items():
                self.assertNotIn(words, prompt, reader)

    def listed(self, start, end="."):
        """The names the entry lists between the words ``start``, which stand once in it, and the next ``end``."""
        entry = prompts.text("shared.test_refusals.cpp")
        self.assertEqual(entry.count(start), 1, start)
        rest = entry.partition(start)[2]
        return rest[:rest.index(end)].split(", ")


class FilesOfTheParagraphTests(Told):
    """The paragraph stands alone since it is the reviewer's too: it says which files it speaks of, and what
    is refused of a test file and of a scenario file where the two differ."""

    def test_what_is_refused_of_a_test_file_and_of_a_scenario_file_is_said_for_each(self):
        self.assertEqual((cpp.check_file("test", GOOD), cpp.check_file("scenario", SCENARIO)), ([], []))
        self.assertEqual(cpp.check_file("test", HEAD), ["it registers no case: a test file registers its cases with NANOLIZE_TEST(name)"])
        self.assertEqual(cpp.check_file("scenario", HEAD),
                         ["it registers no case: a scenario file registers its cases with NANOLIZE_SCENARIO(name)"])
        others = "NANOLIZE_SCENARIO(b) { return std::string(); }\nNANOLIZE_BENCH(c) { }\nNANOLIZE_SETUP(c) { return 0; }\n"
        self.assertEqual(cpp.check_file("test", GOOD + others),
                         ["it registers with NANOLIZE_BENCH, NANOLIZE_SCENARIO, NANOLIZE_SETUP, which is not for a test file"])
        others = "NANOLIZE_TEST(b) { }\nNANOLIZE_BENCH(c) { }\nNANOLIZE_SETUP(c) { return 0; }\n"
        self.assertEqual(cpp.check_file("scenario", SCENARIO + others),
                         ["it registers with NANOLIZE_BENCH, NANOLIZE_SETUP, NANOLIZE_TEST, which is not for a scenario file"])
        self.assertEqual(cpp.check_file("test", GOOD + CASE), ["it registers a name twice with NANOLIZE_TEST: a"])
        self.assertEqual(cpp.check_file("scenario", SCENARIO + SCENARIO.replace(HEAD, "")),
                         ["it registers a name twice with NANOLIZE_SCENARIO: a"])
        self.said("What the harness refuses of a C++ file of this design before any build",
                  "for a test file and for a scenario file alike",
                  "A test file is refused where no NANOLIZE_TEST registers a case in it and where it holds a registration of "
                  "another kind (NANOLIZE_SCENARIO, NANOLIZE_BENCH, NANOLIZE_SETUP)",
                  "a scenario file where no NANOLIZE_SCENARIO registers a case in it and where it holds a registration of "
                  "another kind (NANOLIZE_TEST, NANOLIZE_BENCH, NANOLIZE_SETUP)",
                  "A file of either kind is refused for a name registered twice")
        # The paragraph was a sentence of the designer's own paragraph and spoke of "such a file".
        self.unsaid("is, for such a file, read in its text")


class ScenarioRegistrationTests(unittest.TestCase):
    """Where the gate reads a scenario's registration, which the designer's paragraph of the language says."""

    def test_the_form_of_a_scenario_s_registration_stands_where_the_scenario_paragraph_points(self):
        # The paragraph said the form of NANOLIZE_TEST (it begins a line of its own, its name is written out) and
        # of NANOLIZE_SCENARIO only the macro. The gate reads both the same way, and a scenario file with a
        # registration it does not read beside one it reads passes it: the program then registers a case the
        # text does not show, and the file is refused after its run for a form its designer was never told.
        one = 'NANOLIZE_SCENARIO(y) { return std::string("y"); }\n'
        hidden = 'namespace { NANOLIZE_SCENARIO(x) { return std::string("x"); } }\n'

        def read(text):
            return cpp.check_file("scenario", HEAD + text), [case["name"] for case in cpp.cases("scenario", HEAD + text)]

        self.assertEqual(read(one), ([], ["scenario_y"]))
        self.assertEqual(read(hidden + one), ([], ["scenario_y"]))  # x is registered by the program and not read here
        self.assertEqual(read(hidden), (["it registers no case: a scenario file registers its cases with NANOLIZE_SCENARIO(name)"], []))
        # A registration that a macro of the file writes is not read either, alone or beside one that is.
        written = "#define CASE(n) NANOLIZE_SCENARIO(n)\nCASE(x) { return std::string(); }\n"
        self.assertEqual(read(written + one), ([], ["scenario_y"]))
        self.assertEqual(read(written), (["it registers no case: a scenario file registers its cases with NANOLIZE_SCENARIO(name)"], []))
        # (A name that a macro stands for is read as it is written, and the header registers it as written too.)
        self.assertEqual(read("#define NAME y\nNANOLIZE_SCENARIO(NAME) { return std::string(); }\n"), ([], ["scenario_NAME"]))
        # What the gate does read beside the form the paragraph names: indented, behind a semicolon or a closing brace.
        for before in ("    ", "static int held = 1; ", "static int helper() { return 1; } "):
            self.assertEqual(read(before + one), ([], ["scenario_y"]), before)
        same = "NANOLIZE_TEST(y) { NANOLIZE_CHECK(1 == 1); }\n"
        self.assertEqual([case["name"] for case in cpp.cases("test", HEAD + "namespace { %s }\n" % same.strip() + same.replace("(y)", "(z)"))],
                         ["test_z"])
        clause = ("registers each case with NANOLIZE_SCENARIO(name) { return <a std::string>; }, in the form of a test file's case: "
                  "the registration begins a line of its own and its name is an identifier written out there, and a registration "
                  "behind the brace that opens a namespace in the same line, or one that a macro of the file writes, is a case "
                  "the harness does not read in the file's text.")
        offered = leaf_test_design._designer_prompt(60, kind="cpp", scenarios=True)
        self.assertEqual(offered.count(clause), 1)
        self.assertIn(clause, prompts.text("test_designer.cpp"))
        # The scenario paragraph sends the designer to that form, and names the refusal of a case that is not read.
        pointer = "It registers cases in the form its language's paragraph names"
        refusal = "scenario_case_without_function: a case is registered in the form its language's paragraph names and in no other way"
        self.assertLess(offered.index(clause), offered.index(pointer))
        self.assertIn(refusal, offered)
        # The form of a test file's case, which the clause names, stands in the same paragraph before it.
        own = prompts.text("test_designer.cpp")
        self.assertLess(own.index("registers a case: it begins a line of its own, its name is an identifier written out there"),
                        own.index(clause))


class HowTheTextIsReadTests(Told):
    """The two rules on include lines read the text as it stands; every other rule of the gate reads it
    without its comments, without the contents of its literals and without what #if 0 leaves out. The
    sentence said of all of them that they are read without comments and strings: a designer that put an
    include of a network header into a comment was refused against it."""

    def test_an_include_line_counts_wherever_it_begins_a_line(self):
        for where, text in (("inside a comment that runs over several lines", "/*\n#include <sys/socket.h>\n*/\n"),
                            ("inside a raw string", 'const char *text = R"x(\n#include <sys/socket.h>\n)x";\n'),
                            ("between #if 0 and its #endif", "#if 0\n#include <sys/socket.h>\n#endif\n"),
                            ("after spaces and tabs", " \t#  include <sys/socket.h>\n")):
            with self.subTest(where=where):
                self.assertEqual(cpp.check_file("test", GOOD + text), ["it opens a connection (sys/socket.h)"])
                self.assertEqual(cpp.check_file("scenario", SCENARIO + text), ["it opens a connection (sys/socket.h)"])
                # The include of the verifier's header counts there in the same way: the file has no other.
                self.assertEqual(cpp.check_file("test", text.replace("<sys/socket.h>", '"nanolize.h"') + CASE), [])
        for where, text in (("on a line that begins with //", "// #include <sys/socket.h>\n"),
                            ("behind the start of a comment on its line", "/* #include <sys/socket.h> */\n")):
            with self.subTest(where=where):
                self.assertEqual(cpp.check_file("test", GOOD + text), [])
                self.assertEqual(cpp.check_file("test", text.replace("<sys/socket.h>", '"nanolize.h"') + CASE), [NO_HEADER])
        self.said("The two rules on include lines are read in the text as it stands: a line that begins with #include, with spaces "
                  "and tabs at most before the # and between the # and include, counts wherever it stands, also inside a /* */ "
                  "comment that runs over several lines, inside a raw string and between #if 0 and its #endif, and a line that "
                  "begins with // is no such line.")
        # Spaces and tabs may stand in both places, and nothing else may.
        for line, refused in (("#include <netdb.h>", True), ("\t #include <netdb.h>", True), ("#\t include <netdb.h>", True),
                              ("x #include <netdb.h>", False), ("#/**/include <netdb.h>", False)):
            with self.subTest(line=line):
                self.assertEqual(cpp.check_file("test", GOOD + line + "\n"), ["it opens a connection (netdb.h)"] if refused else [])

    def test_every_other_rule_leaves_out_comments_literals_and_what_if_0_leaves_out(self):
        for where, text in (
                ("in comments", "// fork(); main(); socket(0); __cyg_profile_func_enter\n/* fork(); main();\nsocket(0); no_instrument_function */\n"),
                ("in a string and a character", 'const char *text = "fork() main() socket(0) no_instrument_function"; char open = \'(\';\n'),
                ("in a raw string", 'const char *text = R"x(\nint main() { fork(); socket(0); }\nNANOLIZE_SCENARIO(b) { }\n)x";\n'),
                ("between #if 0 and its #endif", "#if 0\nint main() { fork(); socket(0); }\nNANOLIZE_SCENARIO(b) { }\n#endif\n"),
                ("between #if 0 and its #else", "#if 0\nint main() { fork(); socket(0); }\n#else\n#endif\n"),
                ("between #if 0 and its #elif", "#if 0\nint main() { fork(); socket(0); }\n#elif 1\n#endif\n")):
            with self.subTest(where=where):
                self.assertEqual(cpp.check_file("test", GOOD + text), [])
        no_case = ["it registers no case: a test file registers its cases with NANOLIZE_TEST(name)"]
        self.assertEqual(cpp.check_file("test", HEAD + "#if 0\n" + CASE + "#endif\n"), no_case)
        self.assertEqual(cpp.check_file("test", HEAD + "/*\n" + CASE + "*/\n"), no_case)
        # No other condition is judged: what a compiler would leave out there is read.
        for where, text in (("behind #ifdef _WIN32", "#ifdef _WIN32\nvoid f() { fork(); }\n#endif\n"),
                            ("behind #if defined(NEVER)", "#if defined(NEVER)\nvoid f() { fork(); }\n#endif\n"),
                            ("behind #if (0)", "#if (0)\nvoid f() { fork(); }\n#endif\n"),
                            ("behind the #else of #if 0", "#if 0\n#else\nvoid f() { fork(); }\n#endif\n"),
                            ("behind the #elif of #if 0", "#if 0\n#elif 1\nvoid f() { fork(); }\n#endif\n"),
                            ("behind the #else of #if 1", "#if 1\n#else\nvoid f() { fork(); }\n#endif\n")):
            with self.subTest(where=where):
                self.assertEqual(cpp.check_file("test", GOOD + text), ["it starts a process (fork)"])
        self.said("Every other rule of this paragraph is read without the comments, without the contents of string and character "
                  "literals and without the lines between #if 0 and its #else, #elif or #endif; no other condition of the "
                  "preprocessor is judged, so what stands behind #ifdef _WIN32 counts.")
        # What the sentence said of every rule, the two on include lines among them.
        self.unsaid("without its comments and the contents of its strings")


class WordsTests(Told):
    """Every word the gate refuses is named, and how far a word reaches is said. The sentence named some
    of the words (not CreateProcess, WinExec, ShellExecute, WSAStartup or the winsock headers), promised
    "one of the exec and posix_spawn functions" where the gate reads eight and two of them, and said of the
    process words alone that a name of the project is refused with them. The lists of the sentences are
    held to the gate's own expressions as they are written today: a word that is added to the first group
    of one of the three expressions fails here until it is named (a word added in another form of
    expression, or in a new rule of check_file, is not read by this test)."""

    def call(self, name, kind="test"):
        return cpp.check_file(kind, (SCENARIO if kind == "scenario" else GOOD) + "void f() { " + name + "(0); }\n")

    def test_every_name_that_starts_a_process_is_refused_and_named(self):
        names = _captured(cpp._PROCESS)
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(self.call(name), ["it starts a process (" + name + ")"])
                self.assertEqual(self.call(name, "scenario"), ["it starts a process (" + name + ")"])
        self.assertCountEqual(self.listed("one of the names that start a process stands in front of an opening parenthesis: "), names)
        self.said()
        # No other function that starts a process is promised: these pass, and the paragraph names none of them.
        self.unsaid("one of the exec and posix_spawn functions")
        for name in ("execveat", "posix_spawn_file_actions_init", "CreateProcessAsUserW"):
            self.assertEqual(self.call(name), [], name)
            self.assertNotIn(name, prompts.text("shared.test_refusals.cpp"))

    def test_every_name_that_opens_a_connection_is_refused_and_named(self):
        names = _captured(cpp._SOCKET)
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(self.call(name), ["it opens a connection (" + name + ")"])
                self.assertEqual(self.call(name, "scenario"), ["it opens a connection (" + name + ")"])
        self.assertCountEqual(self.listed("one of the names that open a connection stands in front of an opening parenthesis: "), names)
        self.said()

    def test_every_header_that_opens_a_connection_is_refused_and_named(self):
        spelled = _captured(cpp._NETWORK_HEADER)
        whole, begun = [name for name in spelled if "*" not in name], [name[:-1] for name in spelled if name.endswith("*")]
        self.assertEqual(len(whole) + len(begun), len(spelled), spelled)
        for name in whole + [start + "any.h" for start in begun]:
            with self.subTest(name=name):
                for line in ("#include <" + name + ">\n", '#include "' + name + '"\n'):
                    self.assertEqual(cpp.check_file("test", GOOD + line), ["it opens a connection (" + name + ")"])
                    self.assertEqual(cpp.check_file("scenario", SCENARIO + line), ["it opens a connection (" + name + ")"])
        start = "an include line of one of the headers that open a connection: "
        self.assertCountEqual(self.listed(start, ", and any header whose name begins with "), whole)
        self.said("and any header whose name begins with " + " or with ".join(begun) + " (a netinet header, a curl header)")
        # The name is the whole name of the header: one that only ends so, or is written otherwise, is another header.
        for name in ("x/sys/socket.h", "third_party/curl/curl.h", "netdb.hpp", "WinSock2.h", "sys/un.h"):
            self.assertEqual(cpp.check_file("test", GOOD + "#include <" + name + ">\n"), [], name)

    def test_a_name_is_refused_in_front_of_a_parenthesis_whatever_it_names(self):
        for text, said in (("lib::daemon(1);", "it starts a process (daemon)"),
                           ("endpoint.socket();", "it opens a connection (socket)"),
                           ("MockSocket socket(8080);", "it opens a connection (socket)"),
                           ("ParticleSystem system(42);", "it starts a process (system)"),
                           ("system \n\t (0);", "it starts a process (system)")):
            with self.subTest(text=text):
                self.assertEqual(cpp.check_file("test", GOOD + "void f() { " + text + " }\n"), [said])
        for text in ("my_system(0);", "socket_of(0);", "int system = 3; void *start = &fork; (void) socket;"):
            with self.subTest(text=text):
                self.assertEqual(cpp.check_file("test", GOOD + "void f() { " + text + " }\n"), [])
        self.said("A name of these two lists is refused wherever it stands in front of an opening parenthesis, with or without "
                  "white space between the two, and no letter, digit or underscore stands directly before it, whatever it names "
                  "there: a function or a method of the project that has the name (lib::daemon(1), endpoint.socket()) and a "
                  "variable that is initialised in parentheses (MockSocket socket(8080)) are refused with the calls, while a "
                  "longer name that only holds one of them (my_system, socket_of) is not.")

    def test_main_and_the_hook_of_the_knockout_are_refused_as_far_as_is_said(self):
        main = ["it defines or calls main: the verifier's runner is the program, a designed file only registers"]
        for text in ("int main(int count, char **words) { return 0; }", "void f() { main (); }", "int first = main(0);"):
            with self.subTest(text=text):
                self.assertEqual(cpp.check_file("test", GOOD + text + "\n"), main)
        for text in ("void f() { app.main(); p->main(); lib::main(); }", "void f() { domain(); _main(); main2(); }",
                     "int first = ::main(0);", "void *start = &main;"):
            with self.subTest(text=text):
                self.assertEqual(cpp.check_file("test", GOOD + text + "\n"), [])
        hook = ["it names the hook of the knockout (__cyg_profile_func_enter, no_instrument_function)"]
        for text in ("void __cyg_profile_func_enter(void *, void *) { }", "void __cyg_profile_func_exit(void *, void *) { }",
                     "int my__cyg_profile_func_count = 0;", "__attribute__((no_instrument_function)) void f() { }"):
            with self.subTest(text=text):
                self.assertEqual(cpp.check_file("test", GOOD + text + "\n"), hook)
        said = ("any name that holds __cyg_profile_func or no_instrument_function, the knockout's own hook "
                "(__cyg_profile_func_enter, __cyg_profile_func_exit, the attribute no_instrument_function)")
        self.assertIn("holds " + " or ".join(cpp._HOOK.pattern.split("|")) + ",", said)
        self.said("for a main that the file defines or calls, since the verifier's runner is the program: the name main in front "
                  "of an opening parenthesis, unless a letter, a digit, an underscore, a full stop, a > or a colon stands "
                  "directly before it (app.main(), p->main() and lib::main() are not refused)", said)


class BuildTests(Told):
    """One refusal of a C++ file is the build's and no compiler's: the verifier's unit of a designed file
    writes down, in front of the file and behind it, what the verifier's macros and the words they are made of
    expand to, and the launcher compiles the unit only where both are what the header alone gives. So a
    file is refused at its first line where one of those words is a macro when the file ends, which nothing
    told the one who writes such a file; the words are told now, and held to what a unit writes down."""

    def test_the_words_a_build_holds_a_file_to_are_the_ones_the_paragraph_names(self):
        with tempfile.TemporaryDirectory() as directory:
            _, lines, file = _unit(directory)
        # Behind the designed file the unit writes down what it wrote in front of it.
        behind = lines[lines.index('#include "' + file + '"') + 1:]
        written = [line.partition("NANOLIZE_SEAL_" + WORD + "(")[2] for line in behind if '"nanolize-seal-' + WORD + '-after"' in line]
        self.assertEqual(written, [cpp._SEAL_TEXT + ");"])
        # Each of the verifier's macros as a file uses it, and each word alone and as a call.
        names = sorted({word.partition("(")[0] for word in cpp._SEAL_TEXT.split()} - {""})
        self.assertEqual(names, sorted({*cpp._SEAL_WORDS, "NANOLIZE_TEST", "NANOLIZE_CHECK", "NANOLIZE_THROWS", "NANOLIZE_SCENARIO",
                                        "NANOLIZE_BENCH", "NANOLIZE_SETUP"}))
        for word in cpp._SEAL_WORDS:
            self.assertIn(" " + word + " (0)", cpp._SEAL_TEXT)
        self.assertCountEqual(self.listed("or the file itself: ", end=", data, and the word seal"), names)
        self.said("At its build the harness refuses a C++ file of this design as well (build_failed_on_original, with a place at "
                  "the file's first line) where, when the file ends, one of the verifier's macros is not what the verifier's "
                  "header defined or one of the words those macros are made of is a macro that stands for something else, "
                  "whether a header that the file includes made it so or the file itself: ",
                  "std, string, data, and the word seal, which the harness hands those macros when it writes them down.",
                  "What counts is what these words are when the file ends: a file changes none of the verifier's macros, and "
                  "where it defines one of these words as a macro, or includes a header of the project that does, it takes the "
                  "definition back with #undef before it ends, best directly after that include.")

    def test_every_word_the_headers_macros_are_made_of_is_named(self):
        # The unit writes down what the six macros expand to with the word seal as their argument, and the
        # launcher holds it to the header alone. So a word of a macro's own text that is a macro when the file
        # ends changes what is written down, whether the unit lists the word by itself or not: the paragraph
        # named the words the unit lists, and a parameter of a macro's text (data) and the unit's own argument
        # (seal) were refused untold. The words are read here from the header itself.
        header = (Path(cpp.__file__).parent / "assets" / "cpp" / "nanolize.h").read_text(encoding="utf-8")
        import re
        bodies = re.findall(r"^#define (NANOLIZE_[A-Z]+)\(([A-Z]+)\)((?:.*\\\n)*.*)$", header, re.M)
        self.assertEqual(sorted(name for name, _, _ in bodies), ["NANOLIZE_BENCH", "NANOLIZE_CHECK", "NANOLIZE_SCENARIO",
                                                                 "NANOLIZE_SETUP", "NANOLIZE_TEST", "NANOLIZE_THROWS"])
        words = set()
        for name, parameter, body in bodies:
            body = re.sub(r'"[^"]*"', " ", body)                         # the contents of a string are no words
            body = re.sub(r"\w*##\w*", " ", body)                       # a name that is pasted together with the parameter
            body = re.sub(r"#\s*" + parameter + r"\b", " ", body)        # the parameter made a string
            words |= set(re.findall(r"[A-Za-z_]\w*", body)) - {parameter, "__LINE__", "__FILE__"}
        self.assertIn("data", words)
        entry = prompts.text("shared.test_refusals.cpp")
        listed = entry.partition("or the file itself: ")[2].partition(". ")[0]
        named = set(re.findall(r"[A-Za-z_]\w*", listed.partition(", which the harness hands")[0])) - {"and", "the", "word"}
        self.assertEqual(words - named, set())
        self.assertIn("seal", named)
        self.assertIn("(seal)", cpp._SEAL_TEXT)  # the argument of each macro where the unit writes it down

    def test_a_unit_whose_words_changed_behind_the_file_is_refused_at_the_files_first_line(self):
        self.assertIsNone(_sealed("one two", "one two", "one two"))
        said = _sealed("one two", "one 2", "one two")
        self.assertTrue(said.startswith("<file>:1:1: error: "), said)
        self.assertIn("changes what the verifier's header defines", said)
        self.assertTrue(said.endswith(": a check of this file would check nothing"), said)

    def test_the_refusal_blames_the_file_itself_beside_a_header_of_the_tree(self):
        # What a unit writes down behind the designed file is what the file's own macros made of the words too:
        # the refusal said "a header of the tree" to a designer whose file defined the word itself.
        self.assertEqual(_sealed("one two", "one 2", "one two"),
                         "<file>:1:1: error: this file itself or a header of the tree changes what the verifier's header defines "
                         "(it defines a macro of the verifier's again, or a word such a macro uses): a check of this file would "
                         "check nothing")
        # In front of the designed file nothing of the file has been read: the words are a header's, as before.
        self.assertEqual(_sealed("1 two", "1 two", "one two"),
                         "<file>:1:1: error: a header of the tree changes what the verifier's header defines "
                         "(it stands in front of the verifier's): a check of this file would check nothing")


if __name__ == "__main__":
    unittest.main()
