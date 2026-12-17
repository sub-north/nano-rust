# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the designer and the reviewer of Rust files are told of the gate before any build, held to the gate itself.

Both read one paragraph (shared.test_refusals.rust, joined by leaf_test_design._language_refuses) that lists what
compiled/rust.py's check_file refuses of a designed Rust file. A test here gives the gate a text and reads its
verdict, then reads the same rule in the paragraph and the paragraph in the two assembled prompts: a word the gate
refuses that the paragraph lacks is a refusal nobody was told, and what the paragraph says may be named has to
pass. A list of the paragraph is held to the set of the code it says, in both directions. Nothing is compiled.
"""
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import leaf_test_design, prompts, scenarios
from nanolize.compiled import rust

GOOD = '''pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        ("alpha_sums", || assert_eq!(toy::alpha::sum_squares(3), 5)),
        ("started", || assert_eq!(toy::alpha::limit(), 1000)),
    ]
}
'''
SCENARIO = '''pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {
    vec![
        ("shout", || toy::beta::shout("a")),
    ]
}
'''
STARTS = "it starts a process (`%s`)"
OPENS = "it opens a socket (`%s`)"
NAMES = "it names what is the verifier's runner's alone (`%s`)"


def refused(text):
    """What the gate says of a test file that is refused for nothing with ``text`` after it."""
    return rust.check_file("test", GOOD + text + "\n")


class Told(unittest.TestCase):
    """The paragraph of refusals, and the two prompts that hold it."""

    @classmethod
    def setUpClass(cls):
        cls.entry = prompts.text("shared.test_refusals.rust")
        cls.readers = {"designer": leaf_test_design._designer_prompt(60, kind="rust", scenarios=True),
                       "reviewer": leaf_test_design._reviewer_prompt(True, language="rust")}

    def said(self, words):
        """``words`` stand in the paragraph of refusals, which is a paragraph of both assembled prompts."""
        self.assertIn(words, self.entry)
        for reader, prompt in self.readers.items():
            self.assertIn(self.entry, prompt.split("\n\n"), reader)
            self.assertIn(words, prompt, reader)

    def listed(self, pattern):
        """The names of the list of the paragraph that ``pattern`` finds, each once: its groups hold them, the
        names of one group separated by commas."""
        found = re.search(pattern, self.entry)
        self.assertIsNotNone(found, pattern)
        names = [name for group in found.groups() for name in group.split(", ")]
        self.assertEqual(len(names), len(set(names)), names)
        return set(names)


class ForeignItemTests(Told):
    """The gate reads the word extern, not whether an item is declared, and the paragraph says where it reads it."""

    FOREIGN = ['it declares foreign items of its own (`extern "C"`, `#[no_mangle]`): one could stand in for the knockout\'s switch']

    def test_the_word_extern_is_refused_wherever_the_paragraph_says_it_is_read(self):
        # The paragraph named "an extern block or function". The gate refuses the word in front of a string, a
        # brace or fn wherever it stands in the code: a case that only names the type of a callback the project
        # gives it declares no item and is refused all the same, which its designer had not been told.
        for text in ('extern "C" { fn getpid() -> i32; }', "extern { fn getpid() -> i32; }",
                     'extern "C" fn back(x: i32) -> i32 { x }', "extern fn back(x: i32) -> i32 { x }",
                     'fn run() { let f: extern "C" fn(i32) -> i32 = toy::alpha::callback; f(1); }'):
            with self.subTest(text=text):
                self.assertEqual(refused(text), self.FOREIGN)
        for text in ("extern crate toy;", '// extern "C" fn back(x: i32) -> i32', 'fn run() { toy::alpha::show("extern \\"C\\" fn"); }'):
            with self.subTest(text=text):
                self.assertEqual(refused(text), [])
        self.said("a foreign item of the file's own (an extern block or function, #[no_mangle], #[export_name], #[link], "
                  "#[link_name], #[link_section]), since one could stand in for that switch.")
        self.said("The word extern is read as a foreign item wherever it stands in the file's code in front of a string, a brace "
                  'or fn: the type of a foreign function, as in let f: extern "C" fn(i32) -> i32, is refused like an extern '
                  "block and an extern function, and extern crate is not refused.")


class ProcessAndSocketNamesTests(Told):
    """The gate reads names, not whose they are, and the paragraph says every name it reads."""

    def test_the_paragraph_says_which_files_it_speaks_of(self):
        # It stands in a paragraph of its own, after another paragraph in each prompt: "such a file" names none.
        self.assertTrue(self.entry.startswith("What the harness refuses of a Rust file of this design before any build is: "))
        self.said("of a Rust file of this design")
        for reader, prompt in self.readers.items():
            self.assertNotIn("for such a file", [paragraph for paragraph in prompt.split("\n\n")
                                                 if paragraph.startswith("What the harness refuses")][0], reader)

    def test_every_name_that_starts_a_process_is_refused_and_is_told(self):
        spawns = self.listed(r"and ((?:[a-z_]+, )+[a-z_]+) or an exec function \(any name that begins with exec\) directly behind libc, nix or unistd\)")
        self.assertEqual(spawns, set(rust._SPAWNS))
        for module in ("libc", "nix", "unistd"):
            for name in sorted(rust._SPAWNS) + ["execv", "execvpe", "exec"]:
                with self.subTest(module=module, name=name):
                    self.assertEqual(refused("fn f() { %s::%s(); }" % (module, name)), [STARTS % (module + "::" + name)])
        self.assertEqual(refused("fn f() { nix::unistd::fork(); }"), [STARTS % "nix::unistd::fork"])
        self.assertEqual(refused("use libc::{c_int, vfork};"), [STARTS % "libc::vfork"])
        self.said("or an exec function (any name that begins with exec) directly behind libc, nix or unistd")
        # Behind another module, and as a method or a function of the file's own, such a name starts nothing here.
        for passes in ("fn f() { rustix::runtime::fork(); }", "fn f() { toy::fork(); }", "fn f(x: toy::T) { x.system(); }",
                       "fn popen() {}", "fn f() { libc::getpid(); }", "use libc::*; fn f() { unsafe { fork(); } }"):
            with self.subTest(passes=passes):
                self.assertEqual(refused(passes), [])

    def test_the_module_process_is_read_by_what_follows_it(self):
        for path in ("std::process::Command", "std::process::Command::new", "std::os::unix::process::CommandExt", "process::Command"):
            with self.subTest(path=path):
                self.assertEqual(refused("fn f() { let _ = %s; }" % path), [STARTS % path])
        self.said("a path in which process is directly followed by a name that begins with Command or by *")
        self.assertEqual(refused("use std::process::*;"), [STARTS % "std::process::*"])
        self.said("use std::process::*")
        self.assertEqual(refused("use std::process as p;"), [STARTS % "std::process::*"])
        self.said("a path that ends in process and is followed by the word as")
        self.said("use std::process as p")
        # Whatever is called process and is followed by the word as is read so: a cast of a value is refused with it.
        self.assertEqual(refused("fn f(process: u8) -> u32 { process as u32 }"), [STARTS % "process::*"])
        self.said("a function or a value that is called process and is cast with as is read so too")
        # What the paragraph says may be named, and what it does not list.
        for passes in ("fn f() { std::process::exit(1) }", "fn f() { std::process::abort() }", "use std::process;",
                       "fn f() -> u32 { std::process::id() }", "use toy::Command;", "fn f() { Command::new(1); }"):
            with self.subTest(passes=passes):
                self.assertEqual(refused(passes), [])
        self.said("std::process::exit and std::process::abort may be named.")

    def test_every_name_that_opens_a_socket_is_refused_and_is_told(self):
        sockets = self.listed(r"((?:[A-Z][A-Za-z]+, )+[A-Z][A-Za-z]+) or ([A-Z][A-Za-z]+) wherever the name stands, alone or in a path")
        self.assertEqual(sockets, set(rust._SOCKETS))
        for name in sorted(rust._SOCKETS):
            for path in (name, "std::net::" + name, "toy::" + name, name + "::connect"):
                with self.subTest(path=path):
                    self.assertEqual(refused("fn f() { let _ = %s; }" % path), [OPENS % path])
        calls = self.listed(r"and ((?:[a-z]+, )+[a-z]+) or ([a-z]+) directly behind libc\)")
        self.assertEqual(calls, set(rust._SOCKET_CALLS))
        for name in sorted(rust._SOCKET_CALLS):
            with self.subTest(name=name):
                self.assertEqual(refused("fn f() { libc::%s(); }" % name), [OPENS % ("libc::" + name)])
                # Directly behind libc alone: the same name of another module, or of a value, opens nothing here.
                self.assertEqual(refused("fn f(x: toy::T) { nix::sys::socket::%s(); toy::net::%s(); x.%s(); }" % (name, name, name)), [])

    def test_the_names_are_read_in_the_code_whoever_owns_them(self):
        # Not in a comment and not inside a string.
        for passes in ("// std::process::Command, libc::fork, TcpStream, use std::process::*;",
                       "/* std::process::Command /* libc::vfork */ TcpListener */",
                       "/// unistd::execv and ToSocketAddrs\nfn f() {}",
                       'fn f() -> &\'static str { "std::process::Command libc::fork std::net::TcpStream" }',
                       'fn f() -> &\'static str { r#"std::process::Command UdpSocket"# }'):
            with self.subTest(passes=passes):
                self.assertEqual(refused(passes), [])
        self.said("are read as they stand in the file's code, not in a comment and not inside a string")
        # A name inside the braces of a use is read with the path before them.
        self.assertEqual(refused("use std::process::{Stdio, Command};"), [STARTS % "std::process::Command"])
        self.assertEqual(refused("use std::net::{IpAddr, TcpListener};"), [OPENS % "std::net::TcpListener"])
        self.said("A name inside the braces of a use is read behind the path before the braces")
        # The reader of the text does not know whose a name is: the project's own are refused with the same words.
        self.assertEqual(refused("fn f(_: toy::process::CommandLine) {}"), [STARTS % "toy::process::CommandLine"])
        self.assertEqual(refused("fn f() { toy::unistd::execute(); }"), [STARTS % "toy::unistd::execute"])
        self.assertEqual(refused("fn f(_: toy::TcpStream) {}"), [OPENS % "toy::TcpStream"])
        self.said("the harness does not ask whose a name is")
        self.said("a type CommandLine in a module process of the project's own")
        self.said("a type of the project's own that is called TcpStream")


class NetNamesTests(Told):
    """Of a module net the gate refuses the listed names and a glob, and nothing else."""

    def test_the_address_types_pass_and_the_paragraph_says_so(self):
        for reader, prompt in self.readers.items():
            self.assertNotIn("any name of std::net", prompt, reader)
        found = re.search(r"the address types of std::net \(((?:[A-Za-z0-9]+, )+[A-Za-z0-9]+)\) open nothing and may be named", self.entry)
        self.assertIsNotNone(found)
        addresses = found.group(1).split(", ")
        self.assertEqual(addresses, ["IpAddr", "Ipv4Addr", "Ipv6Addr", "SocketAddr", "SocketAddrV4", "SocketAddrV6"])
        for name in addresses:
            with self.subTest(name=name):
                self.assertEqual(refused("use std::net::%s;" % name), [])
                self.assertEqual(refused("fn f(_: Option<std::net::%s>) {}" % name), [])
        self.assertEqual(refused("use std::net::{%s};" % ", ".join(addresses)), [])
        self.said("open nothing and may be named")

    def test_a_module_net_taken_whole_is_refused_whoever_owns_it(self):
        self.assertEqual(refused("use std::net::*;"), [OPENS % "std::net::*"])
        self.assertEqual(refused("use toy::net::*;"), [OPENS % "toy::net::*"])
        self.said("a module net taken whole by a *, as in use std::net::*")
        self.said("a module net of the project's own taken whole")
        # Nothing else of a module net: the module itself, and a name of it that is none of the list.
        for passes in ("use std::net;", "use std::net as n;", "use std::net::Shutdown;",
                       "use std::net; fn f() -> net::SocketAddrV4 { net::SocketAddrV4::new(net::Ipv4Addr::LOCALHOST, 80) }"):
            with self.subTest(passes=passes):
                self.assertEqual(refused(passes), [])
        self.said("Of a module net nothing else is refused")
        # A listed name is refused behind net as anywhere.
        self.assertEqual(refused("use std::net; fn f() { net::TcpStream::connect(1); }"), [OPENS % "net::TcpStream::connect"])


class VerifierNamesTests(Told):
    """The three words of the verifier's runner are read otherwise than the names above: a string counts."""

    def test_each_word_is_refused_in_code_and_in_a_string_and_is_told(self):
        self.assertEqual(rust.OWN, ("nanolize_knocked", "nanolize_slow", "nanolize_runner"))
        for name in rust.OWN:
            with self.subTest(name=name):
                self.said("(%s)" % name)
                self.assertEqual(refused("fn f() { %s(); }" % name), [NAMES % name])
                self.assertEqual(refused("fn my_%s_x() {}" % name), [NAMES % name])
                self.assertEqual(refused('fn f() -> &\'static str { "a %s b" }' % name), [NAMES % name])
                self.assertEqual(refused("// %s\n/* %s */" % (name, name)), [])
        self.assertEqual(refused("fn f() { nanolize_slow_enter(); }"), [NAMES % "nanolize_slow"])
        self.said("each wherever the word stands in the file's code or inside a string, also as a part of a longer name, "
                  "though not in a comment")


class CollectorTests(Told):
    """Which function a file of each kind must have, and what of it the build holds, not the gate."""

    def test_a_file_is_asked_for_the_function_of_its_kind_at_its_top_level(self):
        tests, scenarios = "pub fn tests() -> Vec<(&'static str, fn())>", "pub fn scenarios() -> Vec<(&'static str, fn() -> String)>"
        self.assertEqual(rust.check_file("test", GOOD), [])
        self.assertEqual(rust.check_file("scenario", SCENARIO), [])
        self.assertEqual(rust.check_file("test", SCENARIO), ["it registers nothing: it does not define `%s`" % tests])
        self.assertEqual(rust.check_file("scenario", GOOD), ["it registers nothing: it does not define `%s`" % scenarios])
        inner = "mod inner {\n" + GOOD + "}\n"
        self.assertEqual(rust.check_file("test", inner), ["it registers nothing: it does not define `%s`" % tests])
        self.assertEqual(rust.check_file("test", GOOD.replace("pub fn", "fn")),
                         ["its `tests()` is not `pub`: the verifier's program cannot call it"])
        self.said("no pub fn tests() at the top level of a test file, or no pub fn scenarios() at the top level of a scenario "
                  "file, or one that is not pub")

    def test_the_type_the_function_returns_is_the_builds_to_refuse(self):
        other = GOOD.replace("Vec<(&'static str, fn())>", "Vec<(String, fn())>")
        self.assertNotEqual(other, GOOD)
        self.assertEqual(rust.check_file("test", other), [])
        self.assertEqual(rust.check_file("scenario", SCENARIO.replace("fn() -> String", "fn()")), [])
        for reader, prompt in self.readers.items():
            self.assertNotIn("of that type", [paragraph for paragraph in prompt.split("\n\n")
                                              if paragraph.startswith("What the harness refuses")][0], reader)
        self.said("the type that the function returns is not read before a build: with a type that the verifier's program does "
                  "not take the file does not build, and the build names the line of that function")
        # The build: the verifier's program takes the list under the type, and an error of the compiler on that line
        # of the program is a place in the designed file, at the line of its function. No compiler runs here: the
        # program's text is written as a build writes it, and the compiler's line is given.
        with tempfile.TemporaryDirectory() as directory:
            top, shell = Path(directory) / "tree", Path(directory) / "out" / "b" / "digest" / "shell"
            file = "tests/nanolize_contracts/leaf/test_a.rs"
            (top / file).parent.mkdir(parents=True)
            (top / file).write_text("// A line before the function.\n" + other, encoding="utf-8")
            (shell / "src").mkdir(parents=True)
            main, lines = rust._main("test", top, [file], [top], None, [["alpha_sums", "started"]], False)
            (shell / "src" / "main.rs").write_text(main, encoding="utf-8")
            taken = [line for line in lines if "designed_0::tests()" in main.split("\n")[line - 1]]
            self.assertEqual(len(taken), 1)
            self.assertIn("let cases: Vec<(&'static str, fn())> = designed_0::tests();", main.split("\n")[taken[0] - 1])
            log = "error[E0308]: mismatched types\nsrc/main.rs:%d:30: error[E0308]: mismatched types\n" % taken[0]
            self.assertEqual(rust._places(log, top, top, shell, [file], lines, "test"), [
                {"file": file, "line": 2,
                 "word": "the file must define `pub fn tests() -> Vec<(&'static str, fn())>`: mismatched types"}])


class CaseNameTests(Told):
    """What the gate takes for an identifier."""

    def test_a_name_is_an_identifier_of_ascii_and_at_most_150_characters(self):
        def named(name):
            return rust.check_file("test", GOOD.replace('"alpha_sums"', '"%s"' % name))

        no = 'the case name "%s" is not an identifier (ASCII letters, digits and underscores)'
        for name in ("a", "_", "_9", "A9_z", "a" * 150):
            with self.subTest(name=name):
                self.assertEqual(named(name), [])
        for name in ("9lives", "not a name", "a-b", "", "a" * 151):
            with self.subTest(name=name):
                self.assertEqual(named(name), [no % name])
        self.assertEqual(named("\u00e9"), [no % "\\u00e9"])
        self.assertEqual(named("started"), ["the case name started is registered twice"])
        self.said("a name that is no identifier (ASCII letters, digits and underscores, no digit first, at most 150 characters; "
                  "a scenario's name has a shorter limit of its own, which a designer reads where it is offered a scenario "
                  "file) or stands twice")

    def test_the_shorter_limit_of_a_scenario_s_name_is_said_where_the_paragraph_says_a_designer_reads_it(self):
        # The paragraph sent its reader to "the scenario paragraph" for that limit. The reviewer's paragraph on
        # scenario files names none, and a designer that is offered no scenario file has no such paragraph: the
        # clause says who reads the limit and where, which holds in each of the three texts.
        limit = "at most %d characters with its scenario_" % scenarios.MAX_CASE_NAME
        fits = "x" * (scenarios.MAX_CASE_NAME - len("scenario_"))
        path = leaf_test_design._directory("leaf") + "scenario_x.rs"
        self.assertTrue(leaf_test_design._compiled_path(path, "leaf", "rust", "scenario"))
        for name, expected in ((fits, []), (fits + "x", ["invalid_scenario_function"])):
            text = SCENARIO.replace('"shout"', '"%s"' % name)
            self.assertEqual(rust.check_file("scenario", text), [])  # the toolkit takes both: 150 is its limit
            with tempfile.TemporaryDirectory() as tree:
                reasons = leaf_test_design._compiled_reasons({"path": path, "content": text}, "leaf", tree, set(), "rust",
                                                             "scenario", ())
            self.assertEqual(reasons[:1], expected)
            if expected:
                self.assertIn(limit, reasons[1])
        offered = self.readers["designer"]
        alone = leaf_test_design._designer_prompt(60, kind="rust", scenarios=False)
        self.assertEqual(offered.count(limit), 1)
        self.assertIn(limit, prompts.text("test_designer.compiled.scenarios"))
        for prompt in (alone, self.readers["reviewer"]):
            self.assertIn(self.entry, prompt.split("\n\n"))
            self.assertNotIn(limit, prompt)
        self.assertNotIn("the scenario paragraph", self.entry)
        self.assertIsNone(re.search(r"\b%d\b" % scenarios.MAX_CASE_NAME, self.entry))


class RefusalSentencesTests(unittest.TestCase):
    """What check_file says of a refused file is the catalog's (test_designer.feedback.static.rust.*), read when
    the function runs, and each entry is, character for character, the sentence the function held itself before."""

    BENCH = '''pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    vec![
        ("alpha_sum", Box::new(|| { drop(toy::alpha::sum_squares(3)); })),
    ]
}
'''
    ODD = "${name} $name $$ %s %(x)s {0} {{}} 'x' `y`"
    # (the entry, the values of its slots, the sentence as the function held it, a kind and a text that get it)
    MOVED = (
        ("no_collector", {"collector": "tests", "returned": "Vec<(&'static str, fn())>"},
         "it registers nothing: it does not define `pub fn tests() -> Vec<(&'static str, fn())>`", "test", "fn helper() {}\n"),
        ("no_collector", {"collector": "scenarios", "returned": "Vec<(&'static str, fn() -> String)>"},
         "it registers nothing: it does not define `pub fn scenarios() -> Vec<(&'static str, fn() -> String)>`", "scenario", GOOD),
        ("no_collector", {"collector": "benches", "returned": "Vec<(&'static str, Box<dyn FnMut()>)>"},
         "it registers nothing: it does not define `pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)>`", "benchmark", GOOD),
        ("not_public", {"collector": "tests"}, "its `tests()` is not `pub`: the verifier's program cannot call it",
         "test", GOOD.replace("pub fn", "fn")),
        ("unreadable_list", {"collector": "tests"},
         'its list of cases cannot be read: a case is written `("name", ...)` directly in the list that `tests()` returns, '
         "with its name as a string literal", "test", GOOD.replace('"started"', "NAME")),
        ("empty_list", {"collector": "tests"}, "it registers nothing: the list that `tests()` returns is empty",
         "test", "pub fn tests() -> Vec<(&'static str, fn())> { vec![] }\n"),
        ("invalid_case_name", {"name": '"not a name"'},
         'the case name "not a name" is not an identifier (ASCII letters, digits and underscores)',
         "test", GOOD.replace('"started"', '"not a name"')),
        ("invalid_case_name", {"name": '"' + ODD + '"'},
         'the case name "' + ODD + '" is not an identifier (ASCII letters, digits and underscores)',
         "test", GOOD.replace('"started"', '"' + ODD + '"')),
        ("invalid_case_name", {"name": '"\\u00e9"'},
         'the case name "\\u00e9" is not an identifier (ASCII letters, digits and underscores)',
         "test", GOOD.replace('"started"', '"\u00e9"')),
        ("duplicate_case_name", {"name": "alpha_sums"}, "the case name alpha_sums is registered twice",
         "test", GOOD.replace('"started"', '"alpha_sums"')),
        ("no_black_box", {},
         "it never hands a result to `std::hint::black_box`: the compiler may leave out a workload whose result nothing uses, "
         "and the time of nothing is measured", "benchmark", BENCH),
        ("defines_main", {}, "it defines `fn main`: the verifier's runner is the program", "test", GOOD + "fn main() {}\n"),
        ("starts_process", {"path": "std::process::Command::new"}, "it starts a process (`std::process::Command::new`)",
         "test", GOOD + 'fn f() { std::process::Command::new("ls"); }\n'),
        ("opens_socket", {"path": "std::net::*"}, "it opens a socket (`std::net::*`)", "test", GOOD + "use std::net::*;\n"),
        ("verifier_name", {"name": "nanolize_knocked"}, "it names what is the verifier's runner's alone (`nanolize_knocked`)",
         "test", GOOD + "fn f() { nanolize_knocked(); }\n"),
        ("foreign_items", {},
         'it declares foreign items of its own (`extern "C"`, `#[no_mangle]`): one could stand in for the knockout\'s switch',
         "test", GOOD + "#[no_mangle] pub fn f() {}\n"),
    )

    def test_each_entry_is_the_sentence_the_function_held_and_the_function_gives_it(self):
        for name, slots, sentence, kind, text in self.MOVED:
            with self.subTest(name=name, slots=slots):
                self.assertEqual(prompts.render("test_designer.feedback.static.rust." + name, **slots), sentence)
                self.assertEqual(rust.check_file(kind, text), [sentence])
        # The entries are these and no other, in the order in which the function gives its sentences.
        written = [key.rsplit(".", 1)[1] for key in prompts.entries() if key.startswith("test_designer.feedback.static.rust.")]
        self.assertEqual(written, list(dict.fromkeys(name for name, *_ in self.MOVED)))

    def test_the_sentences_come_in_the_order_of_the_function(self):
        text = self.BENCH.replace("pub fn", "fn").replace('"alpha_sum"', "NAME") + (
            'fn main() { std::process::Command::new("ls"); }\nuse std::net::TcpStream;\n'
            'extern "C" { fn nanolize_knocked(); }\n')
        self.assertEqual(rust.check_file("benchmark", text), [
            "its `benches()` is not `pub`: the verifier's program cannot call it",
            'its list of cases cannot be read: a case is written `("name", ...)` directly in the list that `benches()` returns, '
            "with its name as a string literal",
            "it never hands a result to `std::hint::black_box`: the compiler may leave out a workload whose result nothing uses, "
            "and the time of nothing is measured",
            "it defines `fn main`: the verifier's runner is the program",
            "it starts a process (`std::process::Command::new`)",
            "it opens a socket (`std::net::TcpStream`)",
            "it names what is the verifier's runner's alone (`nanolize_knocked`)",
            'it declares foreign items of its own (`extern "C"`, `#[no_mangle]`): one could stand in for the knockout\'s switch'])

    def test_the_catalog_is_read_when_a_file_is_checked(self):
        # Not when the toolkit is imported: a refusal is said in the words the catalog holds when the file is read.
        with mock.patch.object(prompts, "text", return_value="said by the catalog") as asked:
            self.assertEqual(rust.check_file("test", GOOD + "fn main() {}\n"), ["said by the catalog"])
        asked.assert_called_once_with("test_designer.feedback.static.rust.defines_main")
        with mock.patch.object(prompts, "render", return_value="rendered by the catalog") as asked:
            self.assertEqual(rust.check_file("test", GOOD + "use std::net::*;\n"), ["rendered by the catalog"])
        asked.assert_called_once_with("test_designer.feedback.static.rust.opens_socket", path="std::net::*")


if __name__ == "__main__":
    unittest.main()
