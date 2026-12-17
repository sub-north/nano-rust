# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The C/C++ toolkit of the compiled toolkit: its build shells' rules, what it reads of a designed file's
text, and (where a C and a C++ compiler are on PATH) the ``sources`` shell on a toy project."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from nanolize import benchmark_runner, compiled, performance
from nanolize.compiled import common, cpp

COMPILERS = cpp.available()["ok"]


def _clang():
    """Whether the C++ compiler is Clang, which has no list of files a knocked unit leaves out: there the hook
    is also in what the unit compiles of a header's templates."""
    return _launcher().family(cpp._compiler("c++")[0]) == "clang"

SHELL = {"kind": "sources", "sources": ["lib/*.c", "lib/*.cpp"], "include": ["lib"], "flags": ["-O2"], "std": "c11"}

# A toy project: a C file with a kernel that takes time, a C file beside it, and two C++ files that share a
# header with a template. counter.cpp runs a function of its own while the program is loaded.
FILES = {
    "lib/kernel.h": """#ifdef __cplusplus
extern "C" {
#endif
double kernel(int n);
int other(int n);
#ifdef __cplusplus
}
#endif
""",
    "lib/kernel.c": """#include "kernel.h"
double kernel(int n) { double s = 0; for (int i = 0; i < n; i++) for (int j = 0; j < 2000; j++) s += (double)((i ^ j) & 7); return s; }
""",
    "lib/other.c": """#include "kernel.h"
int other(int n) { int s = 0; for (int i = 0; i < n; i++) for (int j = 0; j < 2000; j++) s += (i ^ j) & 3; return s; }
""",
    "lib/shared.hpp": """#pragma once
#include <vector>
template <class T> struct box {
    std::vector<T> items;
    __attribute__((noinline)) void put(T value) { items.push_back(value); }
};
extern template struct box<int>;
extern int counter_ready;
int counted(int value);
int plain(int value);
""",
    "lib/counter.cpp": """#include "shared.hpp"
#include <cstdio>
template struct box<int>;   // the one place where box<int>'s code is: written in the header, compiled here
static int prepare() { return 7; }
int counter_ready = prepare();
int counted(int value) { box<int> held; held.put(value); return (int) held.items.size() + value; }
""",
    "lib/plain.cpp": """#include "shared.hpp"
int plain(int value) { box<int> held; held.put(value); held.put(value); return (int) held.items.size() * value; }
""",
}
BENCH = """#include "nanolize.h"
#include "kernel.h"
#include <stdexcept>
#include <unistd.h>
static int rows = 150;
// The kernel on 150 rows.
// claim: kernel-speed
NANOLIZE_SETUP(kernel) { usleep(20000); return &rows; }
NANOLIZE_BENCH(kernel) { volatile double sum = kernel(*static_cast<int *>(data)); (void) sum; }
// The file beside it.
NANOLIZE_BENCH(other) { volatile int sum = other(150); (void) sum; }
NANOLIZE_BENCH(raises) { throw std::runtime_error("no"); }
"""
PYTHON_BENCH = """import time
def setup_kernel():
    time.sleep(0.02)
    return 150
def bench_kernel(data):
    sum(range(data))
def bench_other():
    sum(range(150))
def bench_raises():
    raise RuntimeError("no")
"""
TEST = """#include "nanolize.h"
#include "kernel.h"
#include "shared.hpp"
// The kernel of no rows is nothing.
NANOLIZE_TEST(kernel_of_nothing) { NANOLIZE_CHECK(kernel(0) == 0); }
NANOLIZE_TEST(other_counts) { NANOLIZE_CHECK(other(1) == 3000); }
NANOLIZE_TEST(counter_counts) { NANOLIZE_CHECK(counted(4) == 5); }
NANOLIZE_TEST(plain_counts) { NANOLIZE_CHECK(plain(4) == 8); }
NANOLIZE_TEST(counter_was_made_ready) { NANOLIZE_CHECK(counter_ready == 7); }
NANOLIZE_TEST(a_box_holds) { box<int> held; held.put(1); NANOLIZE_CHECK(held.items.size() == 1); }
NANOLIZE_TEST(wrong) { NANOLIZE_CHECK(plain(4) == 9); }
"""
SCENARIO = """#include "nanolize.h"
#include "kernel.h"
#include "shared.hpp"
#include <cstdio>
#include <cstdlib>
NANOLIZE_SCENARIO(counts) { printf("plain says %d\\n", plain(4)); return "counted " + std::to_string(counted(4)); }
NANOLIZE_SCENARIO(leaves) { fprintf(stderr, "leaving\\n"); exit(3); }
"""
# How a case can end, and what a scenario's texts can hold.
ENDS = """#include "nanolize.h"
#include "kernel.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>
#include <vector>
NANOLIZE_TEST(returns) { NANOLIZE_CHECK(NANOLIZE_THROWS(std::vector<int>().at(3))); NANOLIZE_CHECK(!NANOLIZE_THROWS(other(1))); }
NANOLIZE_TEST(leaves_early) { exit(0); }
NANOLIZE_TEST(throws) { std::vector<int> none; none.at(4); }
NANOLIZE_TEST(crashes) { abort(); }
NANOLIZE_TEST(hangs) { for (;;) { } }
NANOLIZE_TEST(has_a_directory) {
    std::string name = std::string(getenv("NANOLIZE_TMP")) + "/file";
    FILE *file = fopen(name.c_str(), "w");
    NANOLIZE_CHECK(file != 0);
    fclose(file);
}
// What the code under test may do: it leaves a process running when the case returns.
NANOLIZE_TEST(leaves_a_process) {
    pid_t left = fork();
    if (left == 0) { sleep(120); _exit(0); }
    FILE *file = fopen(getenv("LEFT_RUNNING"), "w");
    fprintf(file, "%d", (int) left);
    fclose(file);
}
"""
TEXTS = """#include "nanolize.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
NANOLIZE_SCENARIO(places) {
    char here[4096];
    return std::string(getcwd(here, sizeof here)) + "/made and " + getenv("NANOLIZE_TMP") + "/kept";
}
NANOLIZE_SCENARIO(address) { printf("<box object at 0x7f3a5c0012b0> and a register at 0x10\\n"); return ""; }
NANOLIZE_SCENARIO(bytes) { fprintf(stderr, "caf\\xc3\\xa9 \\xff \\"quoted\\" back\\\\slash\\ttab\\n"); return ""; }
NANOLIZE_SCENARIO(long_text) {
    std::string text;
    for (int index = 0; index < 20000; index++) text += index % 7 == 0 ? "\\xc3\\xa9" : "x";
    return text;
}
NANOLIZE_SCENARIO(throws) { throw std::string("no exception type"); }
"""


def _tree(directory, more=None):
    tree = Path(directory).resolve() / "tree"
    for name, text in {**FILES, **(more or {})}.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tree


def _launcher():
    loader = importlib.machinery.SourceFileLoader("nanolize_slowcc", str(cpp.ASSETS / cpp.LAUNCHER))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


class ShellTests(unittest.TestCase):
    def test_a_shell_is_normalized_and_what_is_wrong_is_said(self):
        self.assertEqual(cpp.check_shell({"kind": "sources", "sources": ["./lib//*.c"]}),
                         {"kind": "sources", "sources": ["lib/*.c"], "include": [], "flags": ["-O2"], "link": [], "std": None,
                          "cxx_std": "c++17"})
        whole = {"kind": "sources", "sources": ["src/**/*.cc"], "include": ["include"], "flags": ["-O3", "-DNDEBUG"],
                 "link": ["-lm"], "std": "gnu99", "cxx_std": "c++11"}
        self.assertEqual(cpp.check_shell(whole), whole)
        self.assertEqual(cpp.check_shell(cpp.check_shell(whole)), whole)
        self.assertEqual(cpp.check_shell({"kind": "cmake", "targets": ["llama"], "options": {"X_TOOLS": False, "X_N": 3, "X_S": "a b"}}),
                         {"kind": "cmake", "subdirectory": ".", "options": {"X_TOOLS": "OFF", "X_N": "3", "X_S": "a b"},
                          "targets": ["llama"], "generator": None, "configure": ["-DCMAKE_BUILD_TYPE=Release"]})
        for spec, said in (
                (None, "kind is one of cmake, sources"), ({"kind": "make"}, "kind is one of cmake, sources"),
                ({"kind": "sources"}, "sources must be a list of words, one at least"),
                ({"kind": "sources", "sources": ["/usr/lib/*.c"]}, "inside the tree"),
                ({"kind": "sources", "sources": ["../*.c"]}, "inside the tree"),
                ({"kind": "sources", "sources": ["a.c"], "include": ["/usr/include"]}, "inside the tree"),
                ({"kind": "sources", "sources": ["a.c"], "flags": ["O2"]}, "each starting with -"),
                ({"kind": "sources", "sources": ["a.c"], "flags": "-O2"}, "flags must be a list of words"),
                ({"kind": "sources", "sources": ["a.c"], "std": "c 11"}, "std must be a language standard"),
                ({"kind": "sources", "sources": ["a.c"], "targets": ["x"]}, "a sources shell has no field targets"),
                ({"kind": "cmake"}, "targets must be a list of words, one at least"),
                ({"kind": "cmake", "targets": ["a b"]}, "targets holds a word that is no such name"),
                ({"kind": "cmake", "targets": ["x"], "options": {"A-B": "ON"}}, "options must be an object of CMake cache options"),
                ({"kind": "cmake", "targets": ["x"], "options": {"A": ["ON"]}}, "the option A must be a word"),
                ({"kind": "cmake", "targets": ["x"], "subdirectory": "../x"}, "inside the tree"),
                ({"kind": "cmake", "targets": ["x"], "sources": ["a.c"]}, "a cmake shell has no field sources")):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, said):
                cpp.check_shell(spec)
        self.assertIsNone(cpp.default_shell("."))

    def test_the_units_of_a_leaf_are_its_source_files_that_the_shell_compiles(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"tools/gen.c": "int gen;\n", "tools/gen.py": "print(1)\n"})
            files = ["lib/kernel.c", "lib/kernel.h", "lib/counter.cpp", "lib/shared.hpp", "tools/gen.c", "tools/gen.py"]
            self.assertEqual(cpp.units(tree, SHELL, files), {
                "slow": ["lib/counter.cpp", "lib/kernel.c"], "knock": ["lib/counter.cpp", "lib/kernel.c"],
                # a header; a file the shell does not compile
                "unslowable": ["lib/kernel.h", "lib/shared.hpp", "tools/gen.c"], "known": True})
            # A leaf whose code is all in headers has nothing a slowdown or a knockout can change.
            self.assertEqual(cpp.units(tree, SHELL, ["lib/shared.hpp"]),
                             {"slow": [], "knock": [], "unslowable": ["lib/shared.hpp"], "known": True})
            # Under a cmake shell that has configured nothing of this tree yet, every source file counts, also
            # outside the directory of the build files (a build file names sources of any directory), and the
            # answer says that it is not known: the first build says which of them it compiled.
            for cmake in ({"kind": "cmake", "targets": ["x"]}, {"kind": "cmake", "targets": ["x"], "subdirectory": "tools"}):
                with self.subTest(cmake=cmake):
                    self.assertEqual(cpp.units(tree, cmake, files), {
                        "slow": ["lib/counter.cpp", "lib/kernel.c", "tools/gen.c"],
                        "knock": ["lib/counter.cpp", "lib/kernel.c", "tools/gen.c"],
                        "unslowable": ["lib/kernel.h", "lib/shared.hpp"], "known": False})
            # A CUDA source is C++ in the table of languages and is compiled by another compiler: a pattern that
            # names it gives the shell no file, and it is no unit under either shell.
            (tree / "gpu").mkdir()
            (tree / "gpu/kernel.cu").write_text("int gpu(void) { return 1; }\n")
            self.assertEqual(cpp._sources(tree, cpp.check_shell({**SHELL, "sources": [*SHELL["sources"], "gpu/*"]})),
                             cpp._sources(tree, cpp.check_shell(SHELL)))
            with self.assertRaisesRegex(ValueError, "names no C or C\\+\\+ source file"):
                cpp.check_tree(tree, cpp.check_shell({**SHELL, "sources": ["gpu/*.cu"]}))
            for shell in ({**SHELL, "sources": [*SHELL["sources"], "gpu/*"]}, {"kind": "cmake", "targets": ["x"]}):
                self.assertEqual(cpp.units(tree, shell, ["gpu/kernel.cu"]),
                                 {"slow": [], "knock": [], "unslowable": ["gpu/kernel.cu"], "known": shell["kind"] == "sources"})
            self.assertEqual(cpp.knock(tree, ["gpu/kernel.cu"])["left"], [{"file": "gpu/kernel.cu", "reason": "other_compiler"}])
            self.assertEqual(cpp.knock(tree, files), {"mode": "compile", "files": ["lib/counter.cpp", "lib/kernel.c", "tools/gen.c"],
                                                      "functions": 0, "left": [
                {"file": "lib/kernel.h", "reason": "header"}, {"file": "lib/shared.hpp", "reason": "header"},
                {"file": "tools/gen.py", "reason": "not_c_or_cpp"}]})


class SkillPageTests(unittest.TestCase):
    """The page a host reads for the shell (skills/nanolize-run/references/build-shells.md) says what the toolkit takes."""

    PAGE = Path(__file__).resolve().parents[1] / "skills" / "nanolize-run" / "references" / "build-shells.md"

    def test_the_pages_shells_are_shells_and_its_tables_name_every_field(self):
        import re
        page = self.PAGE.read_text(encoding="utf-8")
        blocks = re.findall(r"(?m)^    (\"build_shells\": .*\n(?:      .*\n)*)", page)
        shells = [json.loads("{" + block + "}")["build_shells"] for block in blocks]
        self.assertEqual((len(shells), {shell["cpp"]["kind"] for shell in shells}), (4, {"cmake", "sources"}))
        for shell in shells:
            normalized = compiled.shells(shell)["cpp"]
            self.assertEqual(cpp.check_shell(normalized), normalized)
        for kind in ("cmake", "sources"):
            with self.subTest(kind=kind):
                # Every field the toolkit knows has a row in the form's table, and the table names no other.
                section = page[page.index('`"kind": "' + kind + '"`'):]
                rows = re.findall(r"(?m)^\| ((?:`[a-z_]+`(?:, )?)+) \|", section[:section.index("\n## ", 1)])
                named = {name for row in rows for name in re.findall(r"`([a-z_]+)`", row)}
                self.assertEqual(named, cpp._FIELDS[kind] - {"kind"})
        # The shells the page writes within its sentences are shells too.
        for words in re.findall(r"`(\"targets\": [^`]*)`", page):
            compiled.shells({"cpp": json.loads('{"kind": "cmake", ' + words + "}")})
        # The trial: the command's words are this package's, its shell is one, its file is a designed file.
        trial = re.search(r"python -m nanolize\.compiled (run .*?)\n\n", page, re.S).group(1)
        words = __import__("shlex").split(trial.replace("\\\n", " "))
        parsed = compiled._parsed(compiled._parser().parse_args(words))  # a person's command: its report is a path
        self.assertEqual((parsed["language"], parsed["kind"], parsed["files"], parsed["shell"]["kind"]),
                         ("cpp", "test", ["tests/try_shell.cpp"], "cmake"))
        file = re.search(r"```cpp\n(.*?)```", page, re.S).group(1)
        self.assertEqual((cpp.check_file("test", file), [item["name"] for item in cpp.cases("test", file)]),
                         ([], ["test_the_library_links"]))
        for said in ("ends with 0 when the file was built and its cases passed, 1 when a case failed, 2 when the build failed",
                     "and 3 when a tool is missing", "`file:line: word`", "`.nanolize-compiled`", "`no_build_shell`"):
            self.assertIn(said, " ".join(page.split()))
        self.assertEqual((compiled.PASSED, compiled.FAILED, compiled.BUILD_FAILED, compiled.UNAVAILABLE), (0, 1, 2, 3))


class TextTests(unittest.TestCase):
    def test_the_cases_of_a_file_are_read_from_its_text_with_the_sentence_above_each(self):
        self.assertEqual(cpp.cases("benchmark", BENCH), [
            {"name": "bench_kernel", "sentence": "The kernel on 150 rows.\nclaim: kernel-speed", "line": 9},
            {"name": "bench_other", "sentence": "The file beside it.", "line": 11},
            {"name": "bench_raises", "sentence": "", "line": 12}])
        self.assertEqual([item["name"] for item in cpp.cases("test", TEST)],
                         ["test_kernel_of_nothing", "test_other_counts", "test_counter_counts", "test_plain_counts",
                          "test_counter_was_made_ready", "test_a_box_holds", "test_wrong"])
        self.assertEqual(cpp.cases("test", TEST)[0], {"name": "test_kernel_of_nothing", "sentence": "The kernel of no rows is nothing.", "line": 5})
        self.assertEqual(cpp.cases("scenario", SCENARIO), [{"name": "scenario_counts", "sentence": "", "line": 6},
                                                             {"name": "scenario_leaves", "sentence": "", "line": 7}])
        self.assertEqual(cpp.cases("test", BENCH), [])
        # What stands in a comment or in a string registers nothing, and a comment is a sentence only directly above.
        text = ('#include "nanolize.h"\n// NANOLIZE_TEST(in_a_comment) {}\n/* NANOLIZE_TEST(in_a_block) {}\n*/\n'
                'const char *text = "NANOLIZE_TEST(in_a_string)"; const char *raw = R"x(\nNANOLIZE_TEST(in_a_raw_string)\n)x";\n'
                "// Not this one.\n\n  NANOLIZE_TEST( real ) { }\n")
        self.assertEqual(cpp.cases("test", text), [{"name": "test_real", "sentence": "", "line": 10}])
        with self.assertRaisesRegex(ValueError, "no kind of designed file"):
            cpp.cases("lint", text)

    def test_a_file_is_refused_before_any_build_for_what_its_text_shows(self):
        for kind, text in (("benchmark", BENCH), ("test", TEST), ("scenario", SCENARIO)):
            with self.subTest(kind=kind):
                self.assertEqual(cpp.check_file(kind, text), [])
        head = '#include "nanolize.h"\n'
        case = "NANOLIZE_TEST(a) { }\n"
        for kind, text, said in (
                ("test", head + "int helper() { return 1; }\n", "it registers no case: a test file registers its cases with NANOLIZE_TEST(name)"),
                ("test", head + case + "NANOLIZE_BENCH(b) { }\n", "it registers with NANOLIZE_BENCH, which is not for a test file"),
                ("benchmark", head + "NANOLIZE_BENCH(b) { }\nNANOLIZE_TEST(a) { }\n", "it registers with NANOLIZE_TEST, which is not for a benchmark file"),
                ("benchmark", head + "NANOLIZE_SETUP(c) { return 0; }\nNANOLIZE_BENCH(b) { }\n", "it has a NANOLIZE_SETUP without a NANOLIZE_BENCH of the same name: c"),
                ("test", head + case + case, "it registers a name twice with NANOLIZE_TEST: a"),
                ("test", case, 'it does not include the verifier\'s header: #include "nanolize.h"'),
                ("test", head + case + "int main(int count, char **words) { return 0; }\n", "it defines or calls main"),
                ("test", head + 'NANOLIZE_TEST(a) { system("ls"); if (fork() == 0) execvp("ls", 0); }\n', "it starts a process (execvp, fork, system)"),
                ("test", head + "NANOLIZE_TEST(a) { std::system(0); popen(0, 0); }\n", "it starts a process (popen, system)"),
                ("test", head + "#include <sys/socket.h>\nNANOLIZE_TEST(a) { socket(0, 0, 0); }\n", "it opens a connection (socket, sys/socket.h)"),
                ("test", head + "NANOLIZE_TEST(a) { getaddrinfo(0, 0, 0, 0); }\n", "it opens a connection (getaddrinfo)"),
                ("test", head + case + 'extern "C" void __cyg_profile_func_enter(void *, void *) {}\n', "it names the hook of the knockout"),
                ("test", head + case + "__attribute__((no_instrument_function)) static void helper() {}\n", "it names the hook of the knockout")):
            with self.subTest(text=text):
                reasons = cpp.check_file(kind, text)
                self.assertEqual(len(reasons), 1, reasons)
                self.assertIn(said, reasons[0])
        # A word of a comment, of a string or of another name is no such thing.
        harmless = (head + '// main() and fork() and socket() are named here only\nNANOLIZE_TEST(a) { const char *text = "system(1) main(";'
                    " int domain(int); int filesystem(int); record.remain(); std::bind(1); (void) text; }\n")
        self.assertEqual(cpp.check_file("test", harmless), [])


class LauncherTests(unittest.TestCase):
    def test_what_is_left_out_of_a_knocked_unit_is_never_a_part_of_its_own_name(self):
        slowcc = _launcher()
        names = ["/usr/include/c++/11/vector", "/usr/include/c++/11/bits/stl_vector.h", "/usr/include/stdio.h",
                 "lib/shared.hpp", "lib/sub/deep.h", "include/api.h", "local.h", "lib/counter.cpp.inc"]
        found = slowcc.exclusions(names, "lib/counter.cpp")
        # A directory stands for its files where it is no part of the unit's name; "lib/" is one, so its files are
        # named. A part that holds a shorter one is left out by the shorter one ("include/" is in "/usr/include/").
        self.assertEqual(found, ["include/", "lib/counter.cpp.inc", "lib/shared.hpp", "lib/sub/", "local.h"])
        self.assertEqual(slowcc.exclusions(names[:3], "lib/counter.cpp"), ["/usr/include/"])
        for part in found:
            self.assertNotIn(part, "lib/counter.cpp")
        self.assertEqual(slowcc.exclusions(["/tree/src/a.h", "/tree/src/b.h"], "/tree/src/unit.cpp"), ["/tree/src/a.h", "/tree/src/b.h"])
        # A file whose name is a part of the unit's own name stays in: the unit would be left out with it.
        self.assertEqual(slowcc.exclusions(["unit.c", "it.cpp", "unit.h"], "unit.cpp"), ["unit.h"])
        self.assertEqual(slowcc.exclusions([], "unit.cpp"), [])

    def test_the_launcher_reads_a_compiler_call_and_a_make_rule(self):
        slowcc = _launcher()
        self.assertEqual(slowcc.sources(["g++", "-O2", "-Ilib", "-o", "out/x.cpp.o", "-c", "/tree/lib/x.cpp", "-include", "pre.c",
                                         "-MF", "x.c", "-DNAME=a.c", "lib/y.C"]), ["/tree/lib/x.cpp", "lib/y.C"])
        self.assertEqual(slowcc.sources(["cc", "a.o", "b.o", "-o", "program"]), [])
        rule = "x.o: lib/x.cpp \\\n lib/shared.hpp /usr/include/a\\ b.h \\\n  lib/with$$dollar.h\n"
        self.assertEqual(slowcc.dependencies(rule), ["lib/x.cpp", "lib/shared.hpp", "/usr/include/a b.h", "lib/with$dollar.h"])
        self.assertEqual(cpp._prerequisites(rule), ["lib/x.cpp", "lib/shared.hpp", "/usr/include/a b.h", "lib/with$dollar.h"])

    def test_marks_that_cannot_be_read_stop_the_compile_and_no_marks_change_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            said = Path(directory) / "said"
            compiler = Path(directory) / "compiler"
            compiler.write_text("#!/bin/sh\necho \"$@\" > " + str(said) + "\n")
            compiler.chmod(0o755)
            argv = [sys.executable, "-I", str(cpp.ASSETS / cpp.LAUNCHER), str(compiler), "-O2", "-c", "lib/x.c", "-o", "x.o"]
            environment = {key: value for key, value in os.environ.items() if key != cpp.MARKS}
            self.assertEqual(subprocess.run(argv, env=environment, cwd=directory).returncode, 0)
            self.assertEqual(said.read_text(), "-O2 -c lib/x.c -o x.o\n")
            said.unlink()
            marks = Path(directory) / "marks.json"
            marks.write_text("{")
            ran = subprocess.run(argv, env={**environment, cpp.MARKS: str(marks)}, cwd=directory, capture_output=True, text=True)
            self.assertEqual((ran.returncode, said.exists()), (2, False))
            self.assertIn("slowcc: ", ran.stderr)
            real = os.path.realpath(Path(directory) / "lib" / "x.c")
            marks.write_text(json.dumps({"slow": [real], "knock": [], "log": str(Path(directory) / "log")}))
            self.assertEqual(subprocess.run(argv, env={**environment, cpp.MARKS: str(marks)}, cwd=directory).returncode, 0)
            self.assertEqual(said.read_text(), "-O2 -c lib/x.c -o x.o -O0 -fno-lto -Wno-error\n")
            # Every compile is on record: how the file was compiled, the file, the object it was compiled to.
            target = os.path.realpath(Path(directory) / "x.o")
            self.assertEqual((Path(directory) / "log").read_text(), "slow\t" + real + "\t" + target + "\n")
            marks.write_text(json.dumps({"slow": [real + "x"], "knock": [], "log": str(Path(directory) / "log")}))
            subprocess.run(argv, env={**environment, cpp.MARKS: str(marks)}, cwd=directory, check=True)
            self.assertEqual(said.read_text(), "-O2 -c lib/x.c -o x.o\n")  # another file: as it was called
            self.assertEqual((Path(directory) / "log").read_text().splitlines()[-1], "plain\t" + real + "\t" + target)
            # A caller that makes the compiler call itself says what the call's file is compiled as.
            explicit = [*argv[:3], "--slow", *argv[3:]]
            self.assertEqual(subprocess.run(explicit, env=environment, cwd=directory).returncode, 0)
            self.assertEqual(said.read_text(), "-O2 -c lib/x.c -o x.o -O0 -fno-lto -Wno-error\n")


@unittest.skipUnless(COMPILERS, "needs a C and a C++ compiler")
class SourcesShellTests(unittest.TestCase):
    """The toy project built once for the class; each test adds what it needs."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="nanolize-compiled-cpp-")
        cls.tree = _tree(cls.directory, {"designed/bench_toy.cpp": BENCH, "designed/test_toy.cpp": TEST,
                                          "designed/scenario_toy.cpp": SCENARIO})
        cls.out = cls.tree / ".nanolize-compiled" / "cpp"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def build(self, kind, files, **more):
        started = []

        def execute(argv, **options):
            started.append(list(argv))
            return common.execute(argv, **options)

        built = cpp.build(self.tree, SHELL, kind, files, more.pop("out", self.out), execute=execute, **more)
        return built, started

    def run_program(self, built, report, **options):
        report = Path(self.directory) / report
        ran = common.execute(compiled.program_argv(built["program"], report, **options), cwd=str(self.tree), timeout=120)
        return ran, report

    def test_a_benchmark_files_report_is_the_python_runners(self):
        built, _ = self.build("benchmark", ["designed/bench_toy.cpp"])
        self.assertEqual((built["status"], built["places"], built["env"]), ("built", [], {}), built["log_tail"])
        ran, report = self.run_program(built, "bench.json", calls={"bench_kernel": 6}, sample_seconds=0.05)
        self.assertEqual((ran["status"], ran["exit_code"]), ("failed", 1))  # a benchmark raised
        read = performance.read(report)
        self.assertEqual((read["loaded"], read["complete"], read["error"], list(read["cases"])),
                         (True, True, None, ["bench_kernel", "bench_other", "bench_raises"]))
        kernel, other = read["cases"]["bench_kernel"], read["cases"]["bench_other"]
        self.assertEqual((kernel["calls"], len(kernel["seconds"]), len(kernel["processor_seconds"])), (6, 6, 6))
        # What the setup builds before every call (20 ms asleep) is in neither clock. (The median: on a machine
        # that others load, one call may be held up for longer than the setup takes.)
        self.assertLess(statistics.median(kernel["seconds"]), 0.01)
        self.assertLess(max(kernel["processor_seconds"]), 0.01)
        self.assertTrue(benchmark_runner.MIN_CALLS <= other["calls"] <= benchmark_runner.MAX_CALLS and other["calls"] > 6, other["calls"])
        self.assertEqual(read["cases"]["bench_raises"], {"name": "bench_raises", "error": {"type": "std.runtime_error", "importing": False}})
        # The same file in Python, by the Python runner: the two reports hold the same fields.
        python = Path(self.directory) / "bench_toy.py"
        python.write_text(PYTHON_BENCH)
        theirs = Path(self.directory) / "python.json"
        subprocess.run([sys.executable, "-c", Path(benchmark_runner.__file__).read_text(), str(python), str(theirs),
                        json.dumps({"calls": {"bench_kernel": 6}, "sample_seconds": 0.05})], capture_output=True, timeout=120)
        expected = performance.read(theirs)
        self.assertEqual({name: sorted(case) for name, case in read["cases"].items()},
                         {name: sorted(case) for name, case in expected["cases"].items()})
        self.assertEqual(set(json.loads(report.read_text())), set(json.loads(theirs.read_text())))
        self.assertEqual(expected["cases"]["bench_kernel"]["calls"], kernel["calls"])
        # The functions the verifier names, and a call that is too slow to be a benchmark.
        ran, report = self.run_program(built, "only.json", only=["bench_other"], calls={"bench_other": 3})
        self.assertEqual((ran["status"], {name: case["calls"] for name, case in performance.read(report)["cases"].items()}),
                         ("passed", {"bench_other": 3}))
        ran, report = self.run_program(built, "slow.json", only=["bench_kernel"], max_call_seconds=0.00001)
        slow = performance.read(report)["cases"]["bench_kernel"]
        self.assertEqual(sorted(slow), ["name", "too_slow"])
        self.assertGreater(slow["too_slow"], 0.00001)

    def test_slowing_the_leafs_file_makes_its_benchmark_slower_and_slowing_another_file_does_not(self):
        times, programs = {}, set()
        for name, slow in (("plain", []), ("own", ["lib/kernel.c"]), ("another", ["lib/other.c"]), ("none", ["lib/kernel.h", "tools/x.c"])):
            built, _ = self.build("benchmark", ["designed/bench_toy.cpp"], slow=slow)
            self.assertEqual(built["status"], "built", built["log_tail"])
            self.assertEqual(built["slowed"], [unit for unit in slow if unit.startswith("lib/") and unit.endswith(".c")])
            programs.add(built["program"])
            _, report = self.run_program(built, "slow-" + name + ".json", only=["bench_kernel"], calls={"bench_kernel": 15})
            times[name] = statistics.median(performance.read(report)["cases"]["bench_kernel"]["processor_seconds"])
        self.assertGreater(times["own"] / times["plain"], 2.0, times)
        self.assertLess(times["another"] / times["plain"], 1.5, times)
        self.assertLess(times["none"] / times["plain"], 1.5, times)  # a header and a file that is not compiled slow nothing
        self.assertEqual(len(programs), 1)  # one program for these files, whatever the marks

    def test_a_build_is_incremental_in_its_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            first, started = self.build("benchmark", ["designed/bench_toy.cpp"], out=out)
            # The four source files of the tree, the designed file, the runner, the link, and the reading of what
            # the program defines (nm, behind a reader of the verifier's).
            self.assertEqual((first["status"], len(started)), ("built", 8), first["log_tail"])
            # Compilers alone, the launcher in front of the one that compiles the designed file's unit, and the reader.
            self.assertEqual({argv[0] for argv in started}, {cpp._compiler("cc")[0], cpp._compiler("c++")[0], sys.executable})
            self.assertEqual([Path(argv[2]).name for argv in started if argv[0] == sys.executable], ["slowcc", "-c"])
            self.assertEqual((started[-1][3], Path(started[-1][4]).name), (cpp._READER, "nm"))
            again, started = self.build("benchmark", ["designed/bench_toy.cpp"], out=out)
            self.assertEqual((again["status"], again["program"], started), ("built", first["program"], []))
            other, started = self.build("test", ["designed/test_toy.cpp"], out=out)
            # Another file of another kind: its own object, the runner of that kind, the link and its reading. Nothing of the tree.
            self.assertEqual((other["status"], len(started)), ("built", 4), other["log_tail"])
            self.assertNotEqual(other["program"], first["program"])
            self.assertTrue(Path(first["program"]).is_file() and Path(other["program"]).is_file())
            # What another machine built (another compiler, another processor) is compiled again on this one.
            with mock.patch.object(cpp, "_machine", return_value="another machine"):
                elsewhere, started = self.build("benchmark", ["designed/bench_toy.cpp"], out=out)
                self.assertEqual((elsewhere["status"], len(started)), ("built", 8))
                self.assertEqual(self.build("benchmark", ["designed/bench_toy.cpp"], out=out)[1], [])
            self.assertEqual(len(self.build("benchmark", ["designed/bench_toy.cpp"], out=out)[1]), 8)
            # A header that changed: the files that include it are compiled again, and no other.
            header = self.tree / "lib" / "kernel.h"
            text = header.read_text()
            try:
                header.write_text(text + "/* changed */\n")
                changed, started = self.build("benchmark", ["designed/bench_toy.cpp"], out=out)
                compiled_again = sorted(Path(argv[argv.index("-c") + 1]).name.rpartition("-")[2] for argv in started if "-c" in argv and cpp._READER not in argv)
                self.assertEqual((changed["status"], compiled_again), ("built", ["bench_toy.cpp", "kernel.c", "other.c"]))
                self.assertEqual(len(started), 5)
            finally:
                header.write_text(text)

    def test_the_jobs_call_builds_once_and_a_tree_whose_marks_change_compiles_only_what_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"designed/test_toy.cpp": TEST})
            words = compiled.command("cpp", "test", SHELL, ["designed/test_toy.cpp"], "{junit_path}")
            started = []

            def execute(argv, **options):
                started.append(list(argv))
                return common.execute(argv, **options)

            def ask(knock):
                started.clear()
                compiled.mark(tree, "cpp", knock=knock)
                done = compiled.built(tree, words, execute=execute)
                self.assertEqual((done["status"], done["knocked"]), ("built", knock), done["log_tail"])
                self.assertEqual(done["argv"][1:], ["--report", "{junit_path}"])
                self.assertFalse(os.path.isabs(done["argv"][0]))
                report = Path(directory) / "junit.xml"
                ran = common.execute([word.replace("{junit_path}", str(report)) for word in done["argv"]], cwd=str(tree), timeout=120)
                self.assertEqual(ran["exit_code"], 1)
                failed = sorted(case.partition("::test_")[2] for case, status in compiled.read("test", report, root=tree)["case_status"].items()
                                if status == "failed")
                return len(started), failed, done["argv"][0]

            self.assertEqual(ask([])[:2], (8, ["wrong"]))  # with the link, and the reading of what was linked
            plain = ask([])
            self.assertEqual(plain[:2], (0, ["wrong"]))
            # One leaf's column after another in the one tree: each compiles its own file changed, and links.
            first = ask(["lib/kernel.c"])
            self.assertEqual(first[:2], (3, ["kernel_of_nothing", "wrong"]))
            # The next column compiles its own file changed and the file of the column before it as it is again:
            # a file has one object and the designed files one program, whatever the marks, so that nothing in
            # the build directory tells a case of the tree that a file was compiled in two ways.
            self.assertEqual(ask(["lib/counter.cpp"])[:2], (4, sorted(["counter_counts", "wrong", *(
                ("a_box_holds", "plain_counts") if _clang() else ())])))
            self.assertEqual(ask(["lib/kernel.c"]), (4, *first[1:]))
            self.assertEqual(ask([]), (3, *plain[1:]))                   # and the tree as it is
            self.assertEqual(plain[2], first[2])
            # A tree that was copied with its build directory builds nothing again and runs its own program.
            copy = Path(directory).resolve() / "copy"
            shutil.copytree(tree, copy, symlinks=True)
            started.clear()
            done = compiled.built(copy, words, execute=execute)
            self.assertEqual((done["status"], started, done["argv"][0]), ("built", [], plain[2]))
            self.assertTrue((copy / done["argv"][0]).is_file())

    def test_a_file_that_does_not_compile_gives_the_places_and_no_program(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {
                "designed/bench_bad.cpp": '#include "nanolize.h"\n#include "kernel.h"\nNANOLIZE_BENCH(bad) { kernel(1) }\n',
                "designed/bench_unlinked.cpp": '#include "nanolize.h"\nint missing(int);\nNANOLIZE_BENCH(unlinked) { missing(1); }\n'})
            bad = cpp.build(tree, SHELL, "benchmark", ["designed/bench_bad.cpp"], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual((bad["status"], bad["program"]), ("failed", None))
            self.assertEqual([(place["file"], place["line"]) for place in bad["places"]], [("designed/bench_bad.cpp", 3)])
            self.assertRegex(bad["places"][0]["word"], "expected")
            self.assertNotIn(str(tree), json.dumps(bad["places"]))
            unlinked = cpp.build(tree, SHELL, "benchmark", ["designed/bench_unlinked.cpp"], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual((unlinked["status"], unlinked["program"]), ("failed", None))
            self.assertTrue(any("undefined reference" in place["word"] or "undefined symbol" in place["word"] or "Undefined" in place["word"]
                                for place in unlinked["places"]) or unlinked["log_tail"], unlinked)
            # The command: status 2, the places on standard error and nothing else there, no report.
            error, cwd = io.StringIO(), os.getcwd()
            os.chdir(tree)
            try:
                with contextlib.redirect_stderr(error):
                    code = compiled.main(["run", "--language", "cpp", "--kind", "benchmark", "--shell", json.dumps(SHELL),
                                          "--report", "report.json", "--", "designed/bench_bad.cpp"])
            finally:
                os.chdir(cwd)
            self.assertEqual(code, compiled.BUILD_FAILED)
            self.assertRegex(error.getvalue(), r"\Adesigned/bench_bad\.cpp:3: expected [^\n]*\n\Z")
            self.assertFalse((tree / "report.json").exists())
            # A file of the tree that does not compile is named by its path from the tree.
            (tree / "lib" / "kernel.c").write_text('#include "kernel.h"\ndouble kernel(int n) { return missing_name; }\n')
            broken = cpp.build(tree, SHELL, "benchmark", [], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual([(place["file"], place["line"]) for place in broken["places"]], [("lib/kernel.c", 2)])
            with self.assertRaisesRegex(ValueError, "the designed file 'designed/none.cpp' is not in the tree"):
                cpp.build(tree, SHELL, "benchmark", ["designed/none.cpp"], tree / "out")

    def test_a_build_that_takes_longer_than_its_time_says_so_and_gives_no_program(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            given = []
            late = cpp.build(self.tree, SHELL, "benchmark", ["designed/bench_toy.cpp"], out, timeout=0,
                             execute=lambda argv, **options: given.append(argv))
            # No program is started once the time is over.
            self.assertEqual((late["status"], late["program"], late["places"], given), ("timed_out", None, [], []))

            def execute(argv, *, cwd, env, timeout):
                given.append(timeout)
                return {"status": "timed_out", "exit_code": None, "stdout": "", "stderr": "", "seconds": timeout}

            slow = cpp.build(self.tree, SHELL, "benchmark", ["designed/bench_toy.cpp"], out, timeout=30, execute=execute, jobs=1)
            self.assertEqual((slow["status"], slow["program"]), ("timed_out", None))
            self.assertTrue(given and all(0 < seconds <= 30 for seconds in given), given)
            # A program that cannot be started at all is a build that failed.
            failed = cpp.build(self.tree, SHELL, "benchmark", ["designed/bench_toy.cpp"], out, execute=lambda argv, **options: {
                "status": "execution_failed", "exit_code": None, "stdout": "", "stderr": "OSError: no such program", "seconds": 0.0})
            self.assertEqual((failed["status"], failed["program"], failed["log_tail"].splitlines()[0]),
                             ("failed", None, "OSError: no such program"))

    def test_a_build_belongs_to_the_compilers_and_the_processor_that_made_it(self):
        with tempfile.TemporaryDirectory() as directory:
            here = cpp._machine(dict(os.environ))
            self.assertEqual(here, cpp._machine(dict(os.environ)))
            other = Path(directory) / "cc"
            other.write_text("#!/bin/sh\nexec " + cpp._compiler("cc")[0] + ' "$@"\n')
            other.chmod(0o755)
            self.assertNotEqual(cpp._machine({**os.environ, "CC": str(other)}), here)
            self.assertNotEqual(cpp._machine({**os.environ, "CC": cpp._compiler("cc")[0] + " -m32"}), here)

    def test_a_changed_file_is_compiled_without_whole_program_optimisation(self):
        slowcc = _launcher()
        compiler = cpp._compiler("c++")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "unit.cpp"
            source.write_text("#include <vector>\nint size() { std::vector<int> items; items.push_back(1); return (int) items.size(); }\n")
            options = slowcc.knock_options([*compiler, "-O2", "-flto", "-c", str(source), "-o", str(Path(directory) / "unit.o")], str(source))
            if slowcc.family(compiler[0]) == "gcc":
                # Without optimisation too: a knocked file's functions never run in a case, and it compiles faster.
                self.assertEqual((options[0], options[-3:]), ("-finstrument-functions", ["-O0", "-fno-lto", "-Wno-error"]))
            else:
                self.assertEqual(options, ["-finstrument-functions-after-inlining", "-fno-lto", "-Wno-error"])
            if slowcc.family(compiler[0]) == "gcc":
                # What the unit includes is left out, by the directories of the compiler's own headers.
                self.assertTrue(any(option.startswith("-finstrument-functions-exclude-file-list=/") for option in options), options)
                self.assertFalse(any(str(source) in option for option in options))
            self.assertEqual(slowcc.SLOW[:2], ["-O0", "-fno-lto"])

    def test_without_a_compiler_the_toolkit_is_unavailable_and_the_command_says_so(self):
        with tempfile.TemporaryDirectory() as directory:
            empty = {"PATH": directory}
            # The compilers, and nm: a program is read with it after its link, and none is taken for built without.
            self.assertEqual(cpp.available(env=empty), {"ok": False, "programs": {}, "missing": ["cc", "c++", "nm"]})
            built = cpp.build(self.tree, SHELL, "benchmark", ["designed/bench_toy.cpp"], Path(directory) / "out", env=empty)
            self.assertEqual((built["status"], built["program"], built["missing"]), ("unavailable", None, ["cc", "c++", "nm"]))
            error, cwd = io.StringIO(), os.getcwd()
            os.chdir(self.tree)
            try:
                with mock.patch.dict(os.environ, {"PATH": directory, "CC": "", "CXX": ""}), contextlib.redirect_stderr(error):
                    code = compiled.main(["run", "--language", "cpp", "--kind", "benchmark", "--shell", json.dumps(SHELL),
                                          "--report", str(Path(directory) / "r.json"), "--build-dir", str(Path(directory) / "out"),
                                          "--", "designed/bench_toy.cpp"])
            finally:
                os.chdir(cwd)
            self.assertEqual((code, error.getvalue()), (compiled.UNAVAILABLE, "nanolize.compiled: the toolchain of cpp is not there: cc, c++, nm\n"))
            self.assertTrue(cpp.available()["ok"] and cpp.available({"kind": "sources"})["ok"])
            self.assertEqual(cpp.available({"kind": "cmake"}, env={"PATH": str(Path(shutil.which("cc")).parent)})["missing"],
                             [] if shutil.which("cmake", path=str(Path(shutil.which("cc")).parent)) else ["cmake"])

    def test_a_test_file_is_killed_case_by_case_when_its_leaf_is_knocked_out(self):
        statuses = {}
        for name, knock in (("plain", []), ("kernel", ["lib/kernel.c"]), ("counter", ["lib/counter.cpp"]), ("plain_file", ["lib/plain.cpp"])):
            built, started = self.build("test", ["designed/test_toy.cpp"], knock=knock)
            self.assertEqual((built["status"], built["knocked"]), ("built", knock), built["log_tail"])
            ran, report = self.run_program(built, "junit-" + name + ".xml")
            self.assertEqual(ran["exit_code"], 1)  # the case "wrong" fails in every build
            read = compiled.read("test", report, root=self.tree)
            self.assertEqual(read["case_evidence"], "available")
            statuses[name] = {case.partition("::")[2]: status for case, status in read["case_status"].items()}
            self.assertEqual({case.partition("::")[0] for case in read["case_status"]}, {"designed/test_toy.cpp"})
            if knock:
                # The objects with the hook are linked last: of a function several objects hold, the first is kept.
                link = next(argv for argv in started if "-c" not in argv)
                objects = [word for word in link if word.endswith(".o")]
                self.assertTrue(objects[-1].endswith(Path(knock[0]).name + ".o"), objects)
                self.assertIn("entered knocked-out code", report.read_text())
        passed = dict.fromkeys(("test_kernel_of_nothing", "test_other_counts", "test_counter_counts", "test_plain_counts",
                                "test_counter_was_made_ready", "test_a_box_holds"), "passed")
        self.assertEqual(statuses["plain"], {**passed, "test_wrong": "failed"})
        self.assertEqual(statuses["kernel"], {**passed, "test_wrong": "failed", "test_kernel_of_nothing": "failed"})
        # counter.cpp knocked out: the case that enters it is killed. What it ran while the program was loaded
        # ran as written (counter_ready), and the template of the header, whose only compiled copy lies in
        # counter.cpp, is not the leaf's: the cases that use it through another file, or alone, pass. (Clang
        # cannot leave it out: there those two are killed with the leaf's.)
        through_the_header = dict.fromkeys(("test_plain_counts", "test_a_box_holds"), "failed") if _clang() else {}
        self.assertEqual(statuses["counter"], {**passed, "test_wrong": "failed", "test_counter_counts": "failed", **through_the_header})
        self.assertEqual(statuses["plain_file"], {**passed, "test_wrong": "failed", "test_plain_counts": "failed"})

    def test_how_a_case_ended_is_said_in_the_junit_file_and_a_case_that_did_not_return_did_not_pass(self):
        import xml.etree.ElementTree as ElementTree
        (self.tree / "designed" / "test_ends.cpp").write_text(ENDS)
        built, _ = self.build("test", ["designed/test_ends.cpp"])
        self.assertEqual(built["status"], "built", built["log_tail"])
        left = Path(self.directory) / "left-running"
        started = time.monotonic()
        ran = common.execute(compiled.program_argv(built["program"], Path(self.directory) / "ends.xml", case_seconds=1),
                             cwd=str(self.tree), env={**os.environ, "LEFT_RUNNING": str(left)}, timeout=120)
        report = Path(self.directory) / "ends.xml"
        self.assertEqual(ran["exit_code"], 1)
        # What a case left running is ended with the case: the run does not wait for it, and it is gone.
        self.assertLess(time.monotonic() - started, 60)
        with self.assertRaises(ProcessLookupError):
            for _ in range(50):
                os.kill(int(left.read_text()), 0)
                time.sleep(0.1)
        suite = ElementTree.parse(report).getroot()
        self.assertEqual((suite.tag, suite.get("tests"), suite.get("failures")), ("testsuite", "7", "4"))
        cases = {case.get("name"): case for case in suite}
        self.assertEqual({case.get("classname") for case in suite}, {"designed/test_ends.cpp"})
        failures = {name: (case.find("failure").get("type"), case.find("failure").get("message"))
                    for name, case in cases.items() if case.find("failure") is not None}
        self.assertEqual(sorted(set(cases) - set(failures)), ["test_has_a_directory", "test_leaves_a_process", "test_returns"])
        self.assertEqual(failures["test_leaves_early"], ("exit", "status 0"))  # the case ended the process: it did not return
        self.assertEqual(failures["test_crashes"][0], "signal")
        self.assertEqual(failures["test_hangs"], ("timeout", "took longer than 1 seconds"))
        self.assertEqual(failures["test_throws"][0], "exception")
        self.assertIn("std::out_of_range", failures["test_throws"][1])
        read = compiled.read("test", report, root=self.tree)
        self.assertEqual(sorted(case.partition("::")[2] for case, status in read["case_status"].items() if status == "passed"),
                         ["test_has_a_directory", "test_leaves_a_process", "test_returns"])
        # One case alone, by its name; a name the file does not have is no run.
        ran, report = self.run_program(built, "one.xml", case="test_returns")
        self.assertEqual((ran["exit_code"], list(compiled.read("test", report, root=self.tree)["case_status"])),
                         (0, ["designed/test_ends.cpp::test_returns"]))
        ran, _ = self.run_program(built, "none.xml", case="test_nothing")
        self.assertEqual(ran["exit_code"], 1)
        listed = common.execute([built["program"], "--list"], cwd=str(self.tree))["stdout"].splitlines()
        self.assertEqual(listed[:2], ["test\tdesigned/test_ends.cpp\ttest_returns", "test\tdesigned/test_ends.cpp\ttest_leaves_early"])

    def test_a_scenarios_texts_are_recorded_as_the_python_runner_records_them(self):
        from nanolize import scenario_runner
        (self.tree / "designed" / "scenario_texts.cpp").write_text(TEXTS)
        built, _ = self.build("scenario", ["designed/scenario_texts.cpp"])
        self.assertEqual(built["status"], "built", built["log_tail"])
        ran, report = self.run_program(built, "texts.json")
        self.assertEqual(ran["exit_code"], 0)
        observed = {item["name"]: item["observed"] for item in json.loads(report.read_text(encoding="utf-8"))["cases"]}
        self.assertEqual(observed["scenario_places"]["returned"], "<root>/made and <tmp>/kept")
        self.assertEqual(observed["scenario_address"]["stdout"], "<box object at 0x...> and a register at 0x10\n")
        self.assertEqual(observed["scenario_bytes"]["stderr"], 'caf\u00e9 \\xff "quoted" back\\slash\ttab\n')
        long_text = "".join("\u00e9" if index % 7 == 0 else "x" for index in range(20000))
        self.assertEqual(observed["scenario_long_text"]["returned"], scenario_runner.bounded(long_text))
        self.assertEqual(observed["scenario_throws"]["raised"], {"type": "exception", "message": "exception"})
        self.assertNotIn(str(self.tree), report.read_text(encoding="utf-8"))
        self.assertEqual(set(compiled.read("scenario", report, file="f")["case_status"].values()), {"passed"})

    def test_a_scenario_files_report_is_read_by_the_scenarios_reader_and_compared_with_its_recording(self):
        built, _ = self.build("scenario", ["designed/scenario_toy.cpp"])
        self.assertEqual(built["status"], "built", built["log_tail"])
        ran, report = self.run_program(built, "scenario.json")
        self.assertEqual((ran["status"], ran["stdout"], ran["stderr"]), ("passed", "", ""))  # what a case prints is in the report
        file = "designed/scenario_toy.cpp"
        recorded = compiled.read("scenario", report, file=file)
        self.assertEqual(recorded["case_status"], {file + "::scenario_counts": "passed", file + "::scenario_leaves": "passed"})
        observed = {case.partition("::")[2]: item["observed"] for case, item in recorded["scenario"]["cases"].items()}
        self.assertEqual(observed, {
            "scenario_counts": {"returned": "counted 5", "stdout": "plain says 8\n", "stderr": "", "warnings": []},
            "scenario_leaves": {"raised": {"type": "exit", "message": "status 3"}, "stdout": "", "stderr": "leaving\n", "warnings": []}})
        # The same file against a tree that answers otherwise: the case that shows it differs from its recording.
        with tempfile.TemporaryDirectory() as directory:
            other = _tree(directory, {"designed/scenario_toy.cpp": SCENARIO, "lib/plain.cpp": FILES["lib/plain.cpp"].replace(
                "held.items.size() * value", "held.items.size() * value + 1")})
            changed = compiled.run_designed(other, "cpp", "scenario", SHELL, [file], Path(directory) / "changed.json")
            self.assertEqual(changed["status"], "passed", changed["build"]["log_tail"])
            compared = compiled.read("scenario", Path(directory) / "changed.json", file=file, recorded=recorded["scenario"]["cases"])
            self.assertEqual(compared["case_status"], {file + "::scenario_counts": "failed", file + "::scenario_leaves": "passed"})
            self.assertIn("plain says 9", compared["case_assertions"][file + "::scenario_counts"])


if __name__ == "__main__":
    unittest.main()
