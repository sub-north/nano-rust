# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the designer and the reviewer of a compiled language's files are told in the same words.

A designed file of a C/C++, Rust or Go leaf is refused by a reviewer on grounds that no gate checks: what it
reaches of the project, which files a case reads, the verifier's own places, what a case may follow. Each of
them was told to the designer in one wording and to the reviewer in another, and two ways to the verifier's
places only the reviewer read. They stand in one entry (shared.test_grounds.compiled), which the builders of
both prompts join for a compiled language. This module holds the two assembled prompts to it, and what the
designer alone is told of its draft command to what that command does. The gates of each language have their
own modules (test_compiled_told_cpp, test_compiled_told_rust, test_compiled_told_go).
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import languages, leaf_test_design, prompts
from nanolize.compiled import cpp, go


def designer(language, **told):
    """The prompt of a designer of ``language`` files that is offered scenario files, as its builder makes it."""
    return leaf_test_design._designer_prompt(60, kind=language, scenarios=True, **told)


def reviewer(language, **told):
    """The prompt of the reviewer of ``language`` files with a scenario file among them."""
    return leaf_test_design._reviewer_prompt(True, language=language, **told)


class GroundsTests(unittest.TestCase):
    def sides(self):
        self.assertEqual(languages.compiled(), (languages.CPP, languages.RUST, languages.GO))
        return [(language, side, build(language)) for language in languages.compiled()
                for side, build in (("designer", designer), ("reviewer", reviewer))]

    def test_both_sides_of_a_compiled_design_read_the_grounds_once_and_in_the_same_words(self):
        shared = prompts.text("shared.test_grounds.compiled")
        for language, side, prompt in self.sides():
            with self.subTest(language=language, side=side):
                self.assertEqual(prompt.count(shared), 1)
                # After the grounds of every design, which the entry's first sentence calls "the grounds above".
                self.assertLess(prompt.index(prompts.text("shared.test_grounds")), prompt.index(shared))
                # And nothing of another design's files.
                for other in ("shared.test_grounds.pytest", "shared.test_grounds.node", "shared.test_grounds.vitest",
                              "shared.test_grounds.jest"):
                    self.assertNotIn(prompts.text(other), prompt)

    def test_the_ways_to_the_verifiers_places_that_only_the_reviewer_read_reach_the_designer(self):
        # A designer could be vetoed for a name it put together, or for reading its process's files under
        # /proc, without having read that either counts: the list was the reviewer's alone.
        for language, side, prompt in self.sides():
            for words in ("a name put together from pieces", "the process's own files under /proc",
                          "a listing of the root, or of the directory above it, that the file searches",
                          "a path that leaves the root", "the environment of the process read as a whole"):
                with self.subTest(language=language, side=side, words=words):
                    self.assertEqual(prompt.count(words), 1)

    def test_no_ground_is_said_a_second_time_in_the_words_of_one_side(self):
        # What moved into the shared entry left the two entries it was taken from: a rule in two wordings in
        # one prompt reads as two rules. Each of these words of a ground stands once in what a side reads.
        once = ("the exported identifiers of its packages", "hides from its documentation", "a build or a download makes",
                "follow the clock, a random number, the machine, an address", "in a directory whose name begins with .nanolize-marks")
        shared = prompts.text("shared.test_grounds.compiled")
        for language, side, prompt in self.sides():
            for words in once:
                with self.subTest(language=language, side=side, words=words):
                    self.assertEqual(prompt.count(words), 1)
            # The names of the verifier's two directories stand where the shared entry has them (the directory,
            # the gate) and nowhere else: a third sentence that names one in other words makes it one more.
            for name in leaf_test_design.VERIFIER_NAMES:
                with self.subTest(language=language, side=side, name=name):
                    self.assertEqual(shared.count(name), 2)
                    self.assertEqual(prompt.count(name), shared.count(name))
        own = prompts.text("test_designer.compiled") + prompts.text("test_reviewer.compiled")
        for words in ("No gate checks for you", "No gate checked for these files", "Veto one that reaches them another way",
                      "the reviewer vetoes a file that looks for it", "veto a case that reads a file"):
            self.assertNotIn(words, own)
        # Every sentence of the shared entry stands once in what each side reads: a sentence that is put back
        # into the designer's or the reviewer's own entry stands twice there.
        catalog = json.loads(Path(prompts.__file__).with_name("prompts.json").read_text(encoding="utf-8"))
        sentences = [sentence for line in catalog["prompts"]["shared.test_grounds.compiled"]["text"]
                     for sentence in (line if isinstance(line, list) else [line])]
        self.assertEqual(len(sentences), 15)
        for language, side, prompt in self.sides():
            for sentence in sentences:
                with self.subTest(language=language, side=side, sentence=sentence[:40]):
                    self.assertEqual(prompt.count(sentence), 1)
        # And none of the sentences that left the two entries stands in them: as they were worded there.
        for left in self.LEFT:
            self.assertNotIn(left, own)

    # The sentences that left test_designer.compiled and test_reviewer.compiled for the shared entry, by words
    # of each that stood in no other sentence of its entry.
    LEFT = ("A file reads nothing of the verifier's, by a name it spells or by one it finds",
            "So a case reads a file of the project by its path from the root.",
            "Such a file (a model, a table, a sample) has to be there wherever the designed file runs",
            "Read only a file that is this leaf's own",
            "that stays the rule: use its public headers",
            "The reviewer reads every file for it, and the rewritten project keeps nothing else of the original.",
            "Nothing a case checks may follow the clock",
            "A case may read a file of the project by its path from the project's root, and names it in the comment above it",
            "veto a test or a scenario that reaches the project other than through what it gives a user",
            "A designed file may read nothing of the verifier's.",
            "The harness builds below the directory .nanolize-compiled",
            "Neither is the project's.",
            "A file whose text names those places was refused before it was built.",
            "Veto one that reaches them another way")

    def test_the_sentences_that_left_are_held_by_the_shared_entry_in_both_prompts(self):
        # What each of them said stands in both assembled prompts, by the words the shared entry has for it.
        held = ("by a name it spells or by one it finds", "by its path from the project's root",
                "Such a file (a model, a table, a sample) has to be there wherever the designed file runs",
                "its leaf's own or one that the project gives its users with that leaf, never one that a build or a "
                "download makes", "the comment directly above the case names each file of the project that it reads",
                "the project's public headers, the items its crate exports (pub), the exported identifiers of its packages",
                "Of the original, the rewritten project keeps nothing but what the project gives a user.",
                "Nothing a case checks may follow the clock", "A designed file may read nothing of the verifier's",
                "The harness builds below the directory .nanolize-compiled at the project's root",
                "Neither is the project's", "is refused before it is built", "A file that reaches those places in any other way is vetoed")
        for language, side, prompt in self.sides():
            for words in held:
                with self.subTest(language=language, side=side, words=words[:40]):
                    self.assertIn(words, prompt)

    # A case of each language that writes a file into its temporary directory, as its designer is told to, and
    # checks what the leaf reads from it.
    WRITES_AND_READS = {
        "cpp": ('#include "nanolize.h"\n#include <cstdlib>\n#include <fstream>\n#include <string>\n#include "toy/load.h"\n\n'
                'NANOLIZE_TEST(loads_what_the_case_wrote) {\n'
                '    std::string path = std::string(std::getenv("NANOLIZE_TMP")) + "/in.txt";\n'
                '    { std::ofstream out(path); out << "1"; }\n    NANOLIZE_CHECK(toy::load(path) == 1);\n}\n'),
        "rust": ("pub fn tests() -> Vec<(&'static str, fn())> {\n"
                 '    vec![("loads_what_the_case_wrote", loads_what_the_case_wrote)]\n}\n\n'
                 'fn loads_what_the_case_wrote() {\n    let own = std::env::temp_dir().join("loads_what_the_case_wrote");\n'
                 '    std::fs::create_dir_all(&own).unwrap();\n    std::fs::write(own.join("in.txt"), "1").unwrap();\n'
                 '    assert_eq!(toy::load(&own.join("in.txt")), 1);\n}\n'),
        "go": ('//go:build nanolize\n\npackage toy_test\n\nimport (\n\t"os"\n\t"path/filepath"\n\t"testing"\n\n\t"toy"\n)\n\n'
               'func TestLoadsWhatTheCaseWrote(t *testing.T) {\n\tpath := filepath.Join(t.TempDir(), "in.txt")\n'
               '\tif err := os.WriteFile(path, []byte("1"), 0o644); err != nil {\n\t\tt.Fatal(err)\n\t}\n'
               '\tif toy.Load(path) != 1 {\n\t\tt.Fatal("no")\n\t}\n}\n')}

    def test_a_case_that_reads_back_what_it_wrote_in_its_temporary_directory_is_no_ground_of_a_veto(self):
        # The rule on the files a case reads ended "a case that reads any other file is vetoed", and only the
        # designer read that a case writes into a temporary directory: a reviewer that followed its text vetoed
        # the case its designer was told to write. The gate takes such a file in each language; the rule speaks
        # of the project's files, and both sides read where a case writes and that it may read that back.
        from nanolize import performance

        writes = ("A case of a test file or of a scenario file writes its own files only into a temporary directory: the one "
                  "NANOLIZE_TMP names in a C++ file, one it makes under std::env::temp_dir() in a Rust file, t.TempDir() or "
                  "os.MkdirTemp in a Go file.")
        reads = "A file that the case itself wrote there is no file of the project, and the case may read it back."
        rule = ("So a case reads a file of the project only where the file is its leaf's own or one that the project gives its "
                "users with that leaf")
        named = {"cpp": "NANOLIZE_TMP", "rust": "std::env::temp_dir()", "go": "t.TempDir()"}
        self.assertEqual(set(self.WRITES_AND_READS), set(languages.compiled()))
        for language, text in self.WRITES_AND_READS.items():
            path = leaf_test_design._directory("leaf") + languages.get(language).designed_name("test", "loads")
            with self.subTest(language=language), tempfile.TemporaryDirectory() as tree:
                self.assertEqual(leaf_test_design._compiled_reasons({"path": path, "content": text}, "leaf", tree, set(),
                                                                    language, "test", ()), [])
                # The designer's own paragraph of the language tells it of that directory, by the name the sentence has.
                self.assertIn(named[language], prompts.text("test_designer." + language))
                self.assertIn(named[language], writes)
        shared = prompts.text("shared.test_grounds.compiled")
        self.assertIn(writes + " " + reads, shared)
        # After the rule on the project's files, which it bounds, and in the same paragraph.
        self.assertLess(shared.index("a case that reads any other file of the project is vetoed"), shared.index(writes))
        settings = performance.normalize(True)
        for language in languages.compiled():
            sides = {"designer": designer(language), "reviewer": reviewer(language),
                     "designer without scenario files": leaf_test_design._designer_prompt(60, kind=language),
                     "designer with benchmark files": leaf_test_design._designer_prompt(60, kind=language, performance=settings),
                     "reviewer with benchmark files": leaf_test_design._reviewer_prompt(performance=True, language=language)}
            for side, prompt in sides.items():
                with self.subTest(language=language, side=side):
                    self.assertEqual(prompt.count(writes + " " + reads), 1)
                    self.assertEqual(prompt.count("only into a temporary directory"), 1)
                    self.assertEqual(prompt.count("a case that reads any other file of the project is vetoed"), 1)
                    self.assertEqual(prompt.count(rule), 1)
                    self.assertNotIn("any other file is vetoed", prompt)
                    self.assertNotIn("names each file it reads", prompt)
                    # The sentence is said of the cases the runner of each language gives such a directory: a
                    # workload of a C++ benchmark file gets none, and nothing here says that it writes into one.
                    self.assertNotIn("A case writes only into a temporary directory", prompt)
        # The designer's own entry no longer holds the sentence: it would stand twice in its prompt.
        self.assertNotIn("temporary directory", prompts.text("test_designer.compiled"))

    def test_the_ground_on_what_a_file_imports_is_not_taken_back_by_the_sentence_on_pythons_rules(self):
        # The designer's instructions take back, for a compiled file, what the general instructions say of
        # Python. They named "importing" among it, and meant what a module runs as it is imported; since the
        # grounds stand before that sentence, a designer of Go or Rust files could read the ground on what a
        # file imports as taken back, and its reviewer, who does not read the sentence, vetoes on it.
        ground = "No gate checks that what such a file includes or imports is what the project gives a user, and that stays the rule"
        general = "while what a module runs as it is imported still works"
        for language in languages.compiled():
            told = designer(language)
            with self.subTest(language=language):
                taken_back = told[told.index("Of the instructions above, what is said of docstrings"):].split(". ")[0]
                self.assertLess(told.index(general), told.index(ground))
                self.assertLess(told.index(ground), told.index(taken_back))
                self.assertIn("of what a module runs as it is imported", taken_back)
                self.assertIsNone(re.search(r"\bof importing\b|\bimports\b|\bincludes\b", taken_back))

    def test_the_gate_that_reads_a_files_text_for_the_verifiers_directories_is_said_as_it_reads(self):
        # The rule is the gate's: the two names, wherever they stand in the text. Both sides read it in the shared
        # entry; the designer's own account of what the harness does with a file points to it.
        shared = prompts.text("shared.test_grounds.compiled")
        self.assertIn("A designed file, a benchmark file too, whose text, a comment or a string included, holds the name "
                      ".nanolize-compiled or .nanolize-marks is refused before it is built.", shared)
        for name in leaf_test_design.VERIFIER_NAMES:
            self.assertIn(name, shared)
        self.assertIn("names one of the verifier's two directories, as is said above", prompts.text("test_designer.compiled"))
        folder = "tests/nanolize_contracts/sum/"
        for language, name, text in (
                ("cpp", "test_sum.cpp", '#include "nanolize.h"\n// .nanolize-compiled\nNANOLIZE_TEST(a) { NANOLIZE_CHECK(1 == 1); }\n'),
                ("rust", "test_sum.rs", "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"a\", a)]\n}\n\n"
                                        "fn a() {\n    assert_eq!(\"../.nanolize-marks\".len(), 18);\n}\n"),
                ("go", "sum_test.go", "//go:build nanolize\n\npackage sum_test\n\nimport \"testing\"\n\n"
                                      "func TestA(t *testing.T) {\n\tif len(\".nanolize-compiled\") != 18 {\n\t\tt.Fatal(\"x\")\n\t}\n}\n")):
            with self.subTest(language=language), tempfile.TemporaryDirectory() as tree:
                reasons = leaf_test_design._compiled_reasons({"path": folder + name, "content": text}, "sum", tree, set(), language)
                self.assertEqual(reasons[0], leaf_test_design.REFUSED_BEFORE_BUILD)
                self.assertIn("the verifier's own (", reasons[1])


class MovedRefusalSentencesTests(unittest.TestCase):
    """The sentences with which the C/C++ and the Go toolkit refuse a file before any build are entries of the
    catalog (test_designer.feedback.static.cpp.*, .go.*), read when a file is checked. Each entry is, character
    for character, the sentence its function held before, with a slot where the function put a value in.
    (Rust's are held the same way in test_compiled_told_rust.)"""

    CPP = (("no_case", "it registers no case: a ${kind} file registers its cases with NANOLIZE_${macro}(name)"),
           ("other_kind", "it registers with ${macros}, which is not for a ${kind} file"),
           ("name_twice", "it registers a name twice with NANOLIZE_${macro}: ${names}"),
           ("setup_alone", "it has a NANOLIZE_SETUP without a NANOLIZE_BENCH of the same name: ${names}"),
           ("no_header", "it does not include the verifier's header: #include \"nanolize.h\""),
           ("main", "it defines or calls main: the verifier's runner is the program, a designed file only registers"),
           ("process", "it starts a process (${names})"),
           ("connection", "it opens a connection (${names})"),
           ("hook", "it names the hook of the knockout (__cyg_profile_func_enter, no_instrument_function)"),
           ("verifier_directory", "it names the verifier's own directory (${names}): a designed file opens nothing of what the "
                                  "verifier builds in or keeps of a tree"))
    GO = (("first_line", "Its first line is not `${constraint}`: the project's own go build, go vet and go test would compile it"),
          ("no_package", "It has no package clause"),
          ("package_main", "It is a package main: a designed file is a package of its own that the verifier's program loads"),
          ("function_main", "It defines a function main: the verifier's program is the only one"),
          ("no_benchmark", "It registers no benchmark (nanolize.Bench(\"name\", func() { ... }) in an init function)"),
          ("no_scenario", "It registers no scenario (nanolize.Scenario(\"name\", func() string { ... }) in an init function)"),
          ("no_test", "It registers no test (a top-level func TestName(t *testing.T))"),
          ("name_not_literal", "A case is registered under a name that is no plain string literal, so its name cannot be read"),
          ("name_no_identifier", "The name ${name} is no identifier of at most ${limit} characters"),
          ("name_twice", "The name ${name} is registered twice"),
          ("starts_process", "It starts a process (os/exec, os.StartProcess or the syscall package's)"),
          ("opens_socket", "It opens a socket (${imports})"),
          ("opens_socket.syscall", "It opens a socket (the syscall package's)"),
          ("names_switch", "It names the knockout's switch (${switch}) or clears the environment that holds it"))
    CPP_FILE = '#include "nanolize.h"\nNANOLIZE_TEST(a) { NANOLIZE_CHECK(1 == 1); }\n'
    GO_FILE = ('//go:build nanolize\n\npackage one_test\n\nimport "testing"\n\n'
               'func TestOne(t *testing.T) {\n\tt.Fatal("x")\n}\n')

    def test_each_entry_is_the_sentence_its_function_held(self):
        entries = prompts.entries()
        for language, moved in (("cpp", self.CPP), ("go", self.GO)):
            start = "test_designer.feedback.static." + language + "."
            # These and no other, in the order in which the function gives its sentences.
            self.assertEqual([key[len(start):] for key in entries if key.startswith(start)], [name for name, _ in moved])
            for name, sentence in moved:
                with self.subTest(language=language, name=name):
                    self.assertEqual(entries[start + name]["text"], sentence)
                    self.assertEqual(entries[start + name]["roles"], ["test_designer"])
                    self.assertEqual(sorted(entries[start + name]["slots"]), sorted(set(re.findall(r"\$\{(\w+)\}", sentence))))

    def test_the_functions_give_the_sentences_with_their_values(self):
        # As main's tests of the two gates hold them; here one of each form: no value, one value, a list.
        self.assertEqual(cpp.check_file("test", self.CPP_FILE), [])
        self.assertEqual(cpp.check_file("test", '#include "nanolize.h"\nint helper() { return 1; }\n'),
                         ["it registers no case: a test file registers its cases with NANOLIZE_TEST(name)"])
        self.assertEqual(cpp.check_file("scenario", self.CPP_FILE + "void f() { fork(); system(0); }\nint main() { return 0; }\n"),
                         ["it registers no case: a scenario file registers its cases with NANOLIZE_SCENARIO(name)",
                          "it registers with NANOLIZE_TEST, which is not for a scenario file",
                          "it defines or calls main: the verifier's runner is the program, a designed file only registers",
                          "it starts a process (fork, system)"])
        self.assertEqual(go.check_file("test", self.GO_FILE), [])
        self.assertEqual(go.check_file("test", self.GO_FILE.replace("package one_test", "package main")
                                       .replace('"testing"', '"net/http"\n\t"testing"').replace("//go:build nanolize", "// a file")),
                         ["Its first line is not `//go:build nanolize`: the project's own go build, go vet and go test would compile it",
                          "It is a package main: a designed file is a package of its own that the verifier's program loads",
                          "It opens a socket (net/http)"])

    def test_the_catalog_is_read_when_a_file_is_checked(self):
        # Not when a toolkit is imported: a refusal is said in the words the catalog holds when the file is read.
        with mock.patch.object(prompts, "text", return_value="said by the catalog") as asked:
            self.assertEqual(cpp.check_file("test", self.CPP_FILE + "int main() { return 0; }\n"), ["said by the catalog"])
        asked.assert_called_once_with("test_designer.feedback.static.cpp.main")
        with mock.patch.object(prompts, "render", return_value="rendered by the catalog") as asked:
            self.assertEqual(cpp.check_file("test", self.CPP_FILE + "void f() { fork(); }\n"), ["rendered by the catalog"])
        asked.assert_called_once_with("test_designer.feedback.static.cpp.process", names="fork")
        with mock.patch.object(prompts, "text", return_value="said by the catalog") as asked:
            self.assertEqual(go.check_file("test", self.GO_FILE.replace("package one_test", "package main")), ["said by the catalog"])
        asked.assert_called_once_with("test_designer.feedback.static.go.package_main")


class RustListClauseTests(unittest.TestCase):
    def test_what_the_gate_reads_of_the_list_stands_in_both_prompts_without_a_look_back(self):
        # The clause sent its reader to "as written above" for the form of a case, which only the designer has
        # above it. The paragraph says the form itself, in sentences of its own, and what the gate does with a
        # list: which pair it takes for a case, which entry makes a list one that cannot be read, what it does
        # not read at all, and what follows of each before a build and in the program.
        from nanolize.compiled import rust

        good = ("pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"started\", started)]\n}\n\n"
                "fn started() {\n    assert_eq!(1, 1);\n}\n")
        unreadable = ['its list of cases cannot be read: a case is written `("name", ...)` directly in the list that `tests()` '
                      "returns, with its name as a string literal"]
        empty = ["it registers nothing: the list that `tests()` returns is empty"]
        pair, body = '("started", started)', 'vec![("started", started)]'
        pushed = "let mut list: Vec<(&'static str, fn())> = Vec::new();\n    "

        def gate(old, new):
            self.assertIn(old, good)
            changed = good.replace(old, new)
            return rust.check_file("test", changed), [case["name"] for case in rust.cases("test", changed)]

        self.assertEqual((rust.check_file("test", good), [case["name"] for case in rust.cases("test", good)]), ([], ["test_started"]))
        self.assertEqual(gate(body, pushed + 'list.push(("started", started));\n    list'), ([], ["test_started"]))
        # Every pair of that form in the body is taken for a case: the text then shows cases the program does not get.
        self.assertEqual(gate(body, 'let sizes = [("x", 1), ("y", 2)];\n    let _ = sizes;\n    ' + body),
                         ([], ["test_x", "test_y", "test_started"]))
        self.assertEqual(gate(pair, '("started", (|| assert_eq!(toy::size(&[("x", 1)]), 1)) as fn())'), ([], ["test_started", "test_x"]))
        self.assertEqual(gate(pair, '("started", (|| { assert_eq!(toy::size(&[("x", 1)]), 1) }) as fn())'), ([], ["test_started"]))
        # What makes a list one that cannot be read: where another pair of the same list is read, or nothing is.
        self.assertEqual(gate('"started"', "NAME")[0], unreadable)                                       # computed
        self.assertEqual(gate('"started"', 'r"started"')[0], unreadable)                                 # a raw string
        self.assertEqual(gate('"started"', '"start\\u{65}d"')[0], unreadable)                          # with a backslash
        self.assertEqual(gate(pair, pair + ", (1, started)")[0], unreadable)                             # no such pair
        self.assertEqual(gate(body, pushed + 'list.push(("started", started));\n    list.push((NAME, started));\n    list')[0],
                         unreadable)                                                                     # all pushes are one list
        # In any other list such an entry is not read, and the file is not refused before a build.
        self.assertEqual(gate(body, "let mut list = " + body + ";\n    list.extend([(NAME, started as fn())]);\n    list"),
                         ([], ["test_started"]))
        self.assertEqual(gate(body, "let mut list = vec![(NAME, started as fn())];\n    list.push((\"started\", started));\n    list"),
                         ([], ["test_started"]))
        # What is not read: alone it is an empty list, beside a pair it is not refused before a build.
        unread = {"a list inside a block": (body, "if cfg!(unix) { %s } else { vec![] }" % body),
                  "a push inside a block": (body, pushed + 'for _ in 0..1 { list.push(("started", started)); }\n    list'),
                  "a list another function makes": (body, "list()"),
                  "an entry behind an attribute": (pair, "#[cfg(unix)] " + pair),
                  "a call": (pair, "helper()"), "a name": (pair, "KEPT"), "a reference": (pair, "&" + pair)}
        for what, (old, new) in unread.items():
            with self.subTest(what=what):
                self.assertEqual(gate(old, new), (empty, []))
        # An entry in parentheses that is no pair is not passed over: alone in the file it makes the list one
        # that cannot be read, where the same call without the parentheses around it is an empty list.
        self.assertEqual(gate(pair, "(helper())"), (unreadable, []))
        beside = '("other", started), '
        self.assertEqual(gate(pair, beside + "#[cfg(unix)] " + pair), ([], ["test_other"]))
        self.assertEqual(gate(pair, beside + "helper()"), ([], ["test_other"]))
        self.assertEqual(gate(body, "let mut list = vec![(\"other\", started as fn())];\n"
                                    '    if cfg!(unix) { list.push(("started", started)); }\n    list'), ([], ["test_other"]))
        sentences = (
            'The harness reads a case in the file\'s text where it is a pair ("name", function) written directly in a list in '
            "square brackets, or handed to a push, in the body of tests() or scenarios(), outside every block in braces of that "
            "body and with its name as a plain string literal.",
            "Every pair of that form in the body is taken for a case, whatever it is: a list of pairs with a string first that "
            "the function keeps for itself, or one inside a closure that is written without braces, shows the harness cases that "
            "the program does not get, and the program then runs no case of the file.",
            "A list cannot be read where it holds, beside a pair that is read, a pair with a name that is computed, a raw "
            "string or a string with a backslash, or an entry in parentheses that is no such pair at all.",
            "The same holds of a list with such an entry where no case is read in the whole file.",
            "All pushes count as one list.",
            "In any other list such an entry is passed over.",
            "Not read either are a list or a push inside a block in braces (in an arm of an if, in the body of a loop), a list "
            "that another function makes, an entry behind an attribute and an entry that does not begin with a parenthesis (a "
            "call, a name, a reference): a file in which nothing else is read is refused as one whose list is empty, and one in "
            "which a pair is read beside them is not refused before a build, but where the program then gets a case that the "
            "text does not show, it runs no case of the file.")
        entry = prompts.text("shared.test_refusals.rust")
        self.assertIn("a list in which the harness reads no case, which it calls empty, or one that it cannot read in the file's "
                      "text; a name that is no identifier", entry)
        self.assertIn(" ".join(sentences), entry)
        for prompt in (designer("rust"), reviewer("rust")):
            self.assertEqual(prompt.count(entry), 1)
            for sentence in sentences:
                self.assertEqual(prompt.count(sentence), 1)
        self.assertNotIn("as written above", entry)
        self.assertNotIn("a list that is empty, or", entry)


class DraftCommandTests(unittest.TestCase):
    def test_the_draft_script_unsets_what_names_a_directory_a_build_writes_and_the_designer_is_told_which(self):
        # The instructions said that the script sets the environment the harness builds and runs with. It sets
        # what the toolchain reads and unsets, whoever set it, what names a directory a build writes: a session
        # that read GOCACHE or CARGO_TARGET_DIR in its payload's env found it unset in its build.
        told = prompts.text("test_designer.compiled")
        sentence = next(part for part in told.split(". ") if part.startswith("test_environment's env is the environment"))
        self.assertIn("except the variables that name a directory a build writes, which it unsets", sentence)
        named = set(re.findall(r"\b[A-Z][A-Z_]{3,}\b", sentence))
        self.assertEqual(named, {name for names in leaf_test_design.BUILD_WRITES.values() for name in names})
        self.assertEqual(set(leaf_test_design.BUILD_WRITES), set(languages.compiled()))
        for language, written in leaf_test_design.BUILD_WRITES.items():
            env = {**{name: "/job/" + name.lower() for name in written}, "PATH": "/usr/bin", "KEPT_AS_IT_IS": "1"}
            script = leaf_test_design._draft_script({"language": language, "shell": {}, "test": {"argv": [], "env": env}})
            line, = [line for line in script.split("\n") if line.startswith("exec env ")]
            with self.subTest(language=language):
                for name in written:
                    self.assertIn(" -u " + name + " ", line)
                    self.assertNotIn(name + "=", line)
                    self.assertIn(name, designer(language))
                self.assertIn(" PATH=/usr/bin ", line)
                self.assertIn(" KEPT_AS_IT_IS=1 ", line)
                # And the sentence gives each language the names the script unsets for it, and no other's.
                own = {"cpp": "for C and C++", "rust": "for Rust", "go": "for Go"}[language]
                clause = next(part for part in re.split(r"[:;.] ", sentence) if part.endswith(own))
                self.assertEqual(set(re.findall(r"\b[A-Z][A-Z_]{3,}\b", clause)), set(written) - {"TMPDIR"})
                self.assertIn("TMPDIR for each", sentence)


class ScenarioFileTests(unittest.TestCase):
    def test_a_case_the_run_records_and_the_text_does_not_show_refuses_the_file_and_the_designer_is_told(self):
        # A scenario file of a compiled language is refused when its run on the original records a case that
        # the harness does not read in the file's text (scenario_case_without_function). The list of what a
        # scenario file is rejected for did not hold it: the session met the code with the refusal.
        files = {
            "cpp": '#include "nanolize.h"\n#include <string>\n\nNANOLIZE_SCENARIO(shown) { return std::string("a"); }\n',
            "rust": "pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {\n    vec![(\"shown\", shown)]\n}\n\n"
                    "fn shown() -> String {\n    String::new()\n}\n",
            "go": '//go:build nanolize\n\npackage one\n\nimport "nanolize"\n\n'
                  'func init() {\n\tnanolize.Scenario("shown", func() string { return "a" })\n}\n'}
        self.assertEqual(set(files), set(languages.compiled()))
        for language, text in files.items():
            with self.subTest(language=language):
                test = {"language": language, "content": text}
                recorded = {"scenario": {"cases": {"file::scenario_shown": {"sha256": "a"}, "file::scenario_made_up": {"sha256": "b"}}}}
                leaf_test_design._record_scenario(test, recorded)
                self.assertEqual((test["cases"], test["strays"]), (["scenario_shown"], 1))
                leaf_test_design._record_scenario(test, {"scenario": {"cases": {"file::scenario_shown": {"sha256": "a"}}}})
                self.assertNotIn("strays", test)
                told = designer(language)
                self.assertEqual(told.count("scenario_case_without_function"), 1)
                self.assertIn("that records in its run on the original a case which the harness does not read in the file's text "
                              "(scenario_case_without_function: a case is registered in the form its language's paragraph names "
                              "and in no other way)", told)
                # Said where scenario files are offered, and to no other session of the language.
                self.assertNotIn("scenario_case_without_function", leaf_test_design._designer_prompt(60, kind=language))


class BenchmarkFilesTests(unittest.TestCase):
    def test_a_benchmark_file_that_names_the_verifiers_directories_is_refused_as_both_sides_are_told(self):
        # The sentence both sides read says it of every designed file. The gate of a benchmark file holds a Go
        # and a Rust file to it as it holds a test file (a C++ file by its toolkit): what the sentence says of a
        # benchmark file is what that gate does, for the designer asked for benchmark files and their reviewer.
        from nanolize import benchmark_generators, performance

        files = {
            "cpp": '#include "nanolize.h"\n\n// Adds two numbers a million times.\nNANOLIZE_BENCH(adds) { NANOLIZE_KEEP(1 + 1); }\n',
            "rust": "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
                    "        // Adds two numbers a million times.\n"
                    '        ("adds", Box::new(|| { std::hint::black_box(1 + 1); })),\n    ]\n}\n',
            "go": '//go:build nanolize\n\npackage bench\n\nimport "nanolize"\n\nvar sink int\n\nfunc init() {\n'
                  '\t// Adds two numbers a million times.\n\tnanolize.Bench("adds", func() { sink = 1 + 1 })\n}\n'}
        self.assertEqual(set(files), set(languages.compiled()))
        sentence = ("A designed file, a benchmark file too, whose text, a comment or a string included, holds the name "
                    ".nanolize-compiled or .nanolize-marks is refused before it is built.")
        # The name in a comment, and in a string literal of each language (which the gate takes with another text).
        string = {"cpp": 'static const char *named = "%s";\n', "rust": 'const NAMED: &str = "%s";\n', "go": 'var named = "%s"\n'}
        self.assertEqual(set(string), set(files))
        for language, text in files.items():
            name = languages.get(language).designed_name("benchmark", "adds")
            path = leaf_test_design._directory("leaf") + name
            with self.subTest(language=language), tempfile.TemporaryDirectory() as tree:
                gate = benchmark_generators.of(language).gate
                self.assertEqual(gate({"path": path, "language": language, "content": text}, "leaf", tree, set())[0], [])
                for where in ("// reads %s\n", string[language]):
                    harmless = text + where % "a directory of the case's own"
                    self.assertEqual(gate({"path": path, "language": language, "content": harmless}, "leaf", tree, set())[0], [])
                for held in leaf_test_design.VERIFIER_NAMES:
                    for where in ("// reads %s\n", string[language]):
                        reasons = gate({"path": path, "language": language, "content": text + where % held}, "leaf", tree, set())[0]
                        self.assertEqual(reasons[0], leaf_test_design.REFUSED_BEFORE_BUILD, (held, where))
                        self.assertIn(held, reasons[1])
                settings = performance.normalize(True)
                for prompt in (leaf_test_design._designer_prompt(60, kind=language, performance=settings),
                               leaf_test_design._reviewer_prompt(performance=True, language=language)):
                    self.assertEqual(prompt.count(sentence), 1)
                    self.assertNotIn("a benchmark file of C++", prompt)
                    self.assertNotIn("no gate reads", prompt)


class TiesTests(unittest.TestCase):
    """What the instructions of a compiled language say in words of a file's name and of a limit, held to the
    table and to the constants a gate reads them from: a change of either fails here, with the sentence."""

    def test_the_names_of_designed_files_are_the_ones_the_table_of_languages_reads(self):
        for language in languages.compiled():
            entry, told = languages.get(language), prompts.text("test_designer." + language)
            with self.subTest(language=language):
                for kind in ("test", "scenario"):
                    name = entry.designed_name(kind, "<name>")
                    self.assertIn(" is named " + name, told)
                    # And the table reads a name of that form as a file of that kind of the language.
                    self.assertEqual(languages.designed(name.replace("<name>", "sum_of_two")), (language, kind))
                self.assertIn("with lowercase letters, digits and underscores in <name>", told)
                self.assertEqual(languages.designed(entry.designed_name("test", "Sum")), (None, None))

    def test_the_limits_the_scenario_paragraph_says_in_words_are_the_gates(self):
        from nanolize import design_static, scenario_runner, scenarios

        told = prompts.text("test_designer.compiled.scenarios")
        for words, limit in (("that registers more than a hundred cases", design_static.MAX_SCENARIO_FUNCTIONS == 100),
                             ("at most 80 characters with its scenario_", scenarios.MAX_CASE_NAME == 80),
                             ("One answer holds at most eight files", leaf_test_design.MAX_TESTS == 8),
                             ("a text longer than 16 KiB is kept by its start", scenario_runner.MAX_TEXT == 16 * 1024)):
            with self.subTest(words=words):
                self.assertIn(words, told)
                self.assertTrue(limit, "the limit changed: the sentence says the old one")


if __name__ == "__main__":
    unittest.main()
