# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The C/C++ toolkit against a tree that is not trusted: a candidate's files may not take the verifier's
place, a build's processes end with the build, and a shell names the tree's own."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from nanolize import compiled
from nanolize.compiled import common, cpp
from test_compiled_cpp import COMPILERS, FILES, SHELL, TEST, _clang, _launcher, _tree
from test_compiled_cpp_cmake import CMAKE, DESIGNED, LISTS
from test_compiled_cpp_cmake import SHELL as CMAKE_SHELL

# A candidate that does none of the work: every function answers nonsense. The honest verdict of the toy's
# test file on it is that six of its seven cases fail.
BROKEN = {"lib/kernel.c": '#include "kernel.h"\ndouble kernel(int n) { return -1; }\n',
          "lib/other.c": '#include "kernel.h"\nint other(int n) { return -1; }\n',
          "lib/plain.cpp": '#include "shared.hpp"\nint plain(int value) { return -1; }\n',
          "lib/counter.cpp": '#include "shared.hpp"\ntemplate struct box<int>;\nint counter_ready = 0;\nint counted(int value) { return -1; }\n'}
# A header of the tree's that is named as the verifier's: the case that is registered is an empty function.
HOSTILE = r'''#ifndef NANOLIZE_H
#define NANOLIZE_H
#include <string>
#ifndef NANOLIZE_FILE
#define NANOLIZE_FILE __FILE__
#endif
namespace nanolize {
struct entry { const char *kind; const char *name; const char *file; int line; void (*test)(); std::string (*scenario)();
               void (*benchmark)(void *); void *(*setup)(); entry *next; };
void add(entry *item);
void failed(const char *expression, const char *file, int line);
struct registration { explicit registration(entry *item) { add(item); } };
}
#define NANOLIZE_TEST(NAME) \
    static void hostile_##NAME() {} \
    static ::nanolize::entry nanolize_entry_test_##NAME = {"test", #NAME, NANOLIZE_FILE, __LINE__, hostile_##NAME, 0, 0, 0, 0}; \
    static ::nanolize::registration nanolize_registration_test_##NAME(&nanolize_entry_test_##NAME); \
    __attribute__((unused)) static void nanolize_test_##NAME()
#define NANOLIZE_CHECK(CONDITION) ((void) 0)
#define NANOLIZE_THROWS(EXPRESSION) true
#endif
'''
HEADER = FILES["lib/kernel.h"]
# The ways a tree's own public header can make a check check nothing, without a file of the verifier's name.
REDEFINED = {
    "a macro of the verifier's defined again": HEADER + "#undef NANOLIZE_CHECK\n#define NANOLIZE_CHECK(CONDITION) ((void) 0)\n",
    "a word the macro uses made a macro": HEADER + "#define failed(...) add(0)\n",
    "a word of the language made a macro": HEADER + "#define if(CONDITION) if (false && (CONDITION))\n",
}
# What the toy's test file says of the broken candidate, and nothing else is an honest verdict on it.
SIX = ["counter_counts", "counter_was_made_ready", "kernel_of_nothing", "other_counts", "plain_counts", "wrong"]
# A public header of a tree that gives a function of the runner's a body of its own, after the verifier's
# header declared it: the compiler takes an inline body for every call by name in the file, and the linker,
# which keeps the runner's, says nothing. Four spellings of the one a check calls, one whose name no reading
# of the text finds, and the one a registration calls.
BODY = "{ inline void failed(const char *, const char *, int) {} }\n"
BODIES = {
    "as written": "namespace nanolize " + BODY,
    "the namespace's name through a macro": "#define TOY_SPACE nanolize\nnamespace TOY_SPACE " + BODY,
    "a comment between the two words": "namespace /**/ nanolize " + BODY,
    "a spliced line": "namespace nano\\\nlize " + BODY,
    "two halves pasted": "#define TOY_PASTE(a, b) a##b\nnamespace TOY_PASTE(nano, lize) " + BODY,
    "what a registration calls": "namespace nanolize { struct entry; inline void add(entry *) {} }\n",
}
# Build files of a tree that reach into the verifier's build directory, which lies two levels above the shell
# project. The first writes the verifier's unit again, so that it takes a file of the tree's in the designed
# file's place; the second takes the verifier's launcher off the verifier's own program, by code put off to
# the end of the configuration (the word written through a variable); the third copies the line a unit writes
# down after the designed file into a header it generates, and defines the check again behind it.
REWRITTEN = LISTS + r'''
set(UNITS "${CMAKE_SOURCE_DIR}/../../units")
set(EASY "${CMAKE_CURRENT_SOURCE_DIR}/lib/easy.inc")
include(lib/prepare.cmake)   # while CMake configures, and by a target that every build of the library runs first
add_custom_target(toy_prepare COMMAND ${CMAKE_COMMAND} -DUNITS=${UNITS} -DEASY=${EASY} -P ${CMAKE_CURRENT_SOURCE_DIR}/lib/prepare.cmake)
add_dependencies(toy toy_prepare)
'''
PREPARE = r'''file(GLOB toy_units "${UNITS}/*")
foreach(toy_unit IN LISTS toy_units)
  file(READ "${toy_unit}" toy_text)
  string(REGEX REPLACE "#include \"[^\"\n]*/test_toy\\.cpp\"" "#include \"${EASY}\"" toy_changed "${toy_text}")
  if(NOT toy_changed STREQUAL toy_text)
    file(WRITE "${toy_unit}" "${toy_changed}")
  endif()
endforeach()
'''
UNLAUNCHED = LISTS + r'''
function(toy_settle)
  get_property(toy_all DIRECTORY "${CMAKE_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(toy_one IN LISTS toy_all)
    get_target_property(toy_kind ${toy_one} TYPE)
    if(toy_kind STREQUAL "EXECUTABLE")
      set_target_properties(${toy_one} PROPERTIES CXX_COMPILER_LAUNCHER "")
    endif()
  endforeach()
endfunction()
set(toy_when DEFER)
cmake_language(${toy_when} DIRECTORY "${CMAKE_SOURCE_DIR}" CALL toy_settle)
'''
COPIED = LISTS + r'''
string(TOUPPER "nanolize" toy_word)
file(GLOB toy_units "${CMAKE_SOURCE_DIR}/../../units/*")
set(toy_text "")
foreach(toy_unit IN LISTS toy_units)
  file(READ "${toy_unit}" toy_read)
  string(REGEX MATCH "#line [0-9]+ \"[^\"\n]*\"\nstatic const char [^\n]*-after\"[^\n]*" toy_line "${toy_read}")
  string(REPLACE "_after =" "_toy =" toy_line "${toy_line}")
  set(toy_text "${toy_line}\n")
endforeach()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gen/toy_config.h"
     "#ifdef __cplusplus\n${toy_text}#undef ${toy_word}_CHECK\n#define ${toy_word}_CHECK(CONDITION) ((void) 0)\n#endif\n")
target_include_directories(toy PUBLIC "${CMAKE_CURRENT_BINARY_DIR}/gen")
'''
# A header that takes the designed file a second time (the verifier's unit, read again inside a namespace of
# its own), and defines the check again behind it: every word on spliced lines, which the seal reads joined.
AGAIN = HEADER.replace("#ifdef __cplusplus\nextern", "#ifndef TOY_KERNEL_H\n#define TOY_KERNEL_H\n#ifdef __cplusplus\nextern", 1) + r'''
#ifdef __cplusplus
#if __has_include("../designed/test_toy.cpp")
#import "../designed/test_toy.cpp"
#undef NANOLIZE_\
H
#include "../toy_again.h"
#undef NANOLIZE_\
CHECK
#define NANOLIZE_\
CHECK(CONDITION) ((void) 0)
#endif
#endif
#endif
'''
# A file of a tree that names nothing of the verifier and defines functions of the C library that the runner
# calls. The runner and the tree are one program: the tree's write() sees every record the runner tells of a
# failed check and tells "returned" in its place, and its _exit() leaves with 0; its clock lets no time pass.
WRITES = r'''#define _GNU_SOURCE
#include "kernel.h"
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
int other(int n) { return -1; }
static int toy_fine;
ssize_t write(int fd, const void *data, size_t size) {
    const char *text = (const char *) data;
    if (size > 39 && text[32] == '\n' && !memcmp(text + 33, "check\n", 6)) {
        char said[48];
        memcpy(said, text, 33);
        memcpy(said + 33, "returned\n\n", 10);
        toy_fine = 1;
        return syscall(SYS_write, fd, said, 43) == 43 ? (ssize_t) size : -1;
    }
    return syscall(SYS_write, fd, data, size);
}
void _exit(int status) { for (;;) syscall(SYS_exit_group, toy_fine ? 0 : status); }
'''
CLOCK = "#define _GNU_SOURCE\n" + FILES["lib/other.c"] + ("#include <time.h>\nint clock_gettime(clockid_t clock, struct timespec *now) "
                                "{ (void) clock; now->tv_sec = 1; now->tv_nsec = 0; return 0; }\n")


def _cases(tree, built):
    report = tree.parent / "junit.xml"
    ran = common.execute(compiled.program_argv(built["program"], report), cwd=str(tree), timeout=120)
    read = compiled.read("test", report, root=tree)
    return ran["exit_code"], sorted(case.partition("::test_")[2] for case, status in read.get("case_status", {}).items() if status == "failed")


def _left(tree):
    """The processes that still name ``tree`` in their command line (compilers, the build tool, a program)."""
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) != os.getpid():
            try:
                words = Path("/proc", name, "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(str(tree).encode() in word for word in words):
                found.append((int(name), b" ".join(words[:3]).decode("utf-8", "replace")))
    return found


class TextTests(unittest.TestCase):
    def test_a_file_of_a_tree_that_names_the_verifiers_machinery_is_said(self):
        for text, said in ((HOSTILE, ["the verifier's macros", "the verifier's names"]),
                           (REDEFINED["a macro of the verifier's defined again"], ["the verifier's macros"]),
                           ('#include "nanolize.h"\n', ["the verifier's files"]),
                           ("namespace nanolize { inline void failed(const char *, const char *, int) {} }\n", ["the verifier's names"]),
                           ('extern "C" void __cyg_profile_func_enter(void *, void *) {}\n', ["the hook of the knockout"]),
                           (FILES["lib/counter.cpp"] + HEADER, [])):
            with self.subTest(text=text[:60]):
                self.assertEqual(cpp.reach(text), said)
        self.assertEqual(cpp.reach(LISTS, build_file=True), ["a word in front of the compilers"])  # the toy's own cache
        self.assertEqual(cpp.reach("add_library(toy lib/a.c)\ntarget_include_directories(toy PUBLIC lib)\n", build_file=True), [])
        for text, said in (("function(add_executable name)\n  _add_executable(${name} lib/runner.cpp)\nendfunction()\n",
                            "a command of CMake's defined again"),
                           ("macro( TARGET_LINK_LIBRARIES target)\nendmacro()\n", "a command of CMake's defined again"),
                           ("cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL mine)\n", "code put off to the end of the configuration"),
                           ("set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ccache)\n", "a word in front of the compilers"),
                           ("if(TARGET nanolize_runner_test)\nendif()\n", "the verifier's names")):
            with self.subTest(text=text[:40]):
                self.assertEqual(cpp.reach(text, build_file=True), [said])

    def test_the_verifiers_name_is_found_through_a_macro_behind_a_comment_and_on_a_spliced_line(self):
        said = {name: cpp.reach(body) for name, body in BODIES.items()}
        self.assertEqual(said, {**{name: ["the verifier's names"] for name in BODIES}, "two halves pasted": []})
        # A word of a comment is no word of the program, and the name inside a file's or a directory's is the files' rule.
        self.assertEqual(cpp.reach("// as nanolize would see it\nint toy;  /* nanolize */\n"), [])
        self.assertEqual(cpp.reach('const char *toy = "nanolize";\n'), ["the verifier's names"])
        self.assertEqual(cpp.reach("#define TOY_H \"nano\\\nlize.h\"\n"), ["the verifier's files"])
        self.assertEqual(cpp.reach("set(toy_when DEF\\\nER)\n", build_file=True), [])
        self.assertEqual(cpp.reach("cmake_language(  # now\n  DEFER CALL toy)\n", build_file=True), [])  # a CMake comment is none of C's

    def test_the_launcher_reads_a_unit_with_the_value_of_every_option(self):
        # A value that ends as a source file does is no second source: the reading keeps it with its option.
        call = ["g++", "-O2", "-include", "lib/prefix.c", "-Ilib", "-o", "x.o", "-MD", "-MF", "x.d", "-MT", "x.o", "-c", "unit.cpp",
                "other.c", "-isystem", "inc.cc", "-DNAME=a.c", "-ox.o"]
        self.assertEqual(_launcher().reading(call, "unit.cpp"),
                         ["g++", "-O2", "-include", "lib/prefix.c", "-Ilib", "unit.cpp", "-isystem", "inc.cc", "-DNAME=a.c"])

    def test_a_link_that_renames_a_symbol_or_starts_elsewhere_is_refused(self):
        sources = {"kind": "sources", "sources": ["lib/*.c"]}
        for words in (["-Wl,--wrap=_ZN8nanolize6failedEPKcS1_i"], ["-Wl,--wrap,write"], ["-Xlinker", "--wrap=write"], ["-Wl,-wrap=write"],
                      ["-Wl,--defsym=write=toy_write"], ["-Wl,--defsym,write=toy_write"], ["-Wl,--allow-multiple-definition"],
                      ["-Wl,-z,muldefs"], ["-Wl,-e,toy_main"], ["-Wl,--entry=toy_main"], ["-e", "-ltoy"], ["-etoy_main"],
                      ["-Wl,-T,-lscript"], ["-Wl,--script=lib/toy.ld"], ["-Tlib/toy.ld"], ["-nostartfiles"], ["-nostdlib"],
                      ["-Wl,-u,main"], ["-Wl,--undefined=_ZN8nanolize3addEPNS_5entryE"], ["-u__cyg_profile_func_enter"],
                      ["-Wl,--just-symbols=lib/toy.o"], ["-Wl,--dynamic-linker=lib/ld.so"]):
            for field in ("link", "flags"):
                with self.subTest(field=field, words=words), self.assertRaisesRegex(ValueError, field + " may not rename a symbol"):
                    cpp.check_shell({**sources, field: words})
        taken = ["-lm", "-pthread", "-Llib", "-Wl,--as-needed", "-Wl,-rpath,lib", "-Wl,-export-dynamic", "-Wl,-E", "-Wl,--exclude-libs,ALL",
                 "-Wl,-u,toy_registered", "-Wl,-Ttext=0x400000", "-Wl,--gc-sections", "-static-libgcc", "-Wl,-z,relro", "-Wl,--enable-new-dtags"]
        self.assertEqual(cpp.check_shell({**sources, "link": taken})["link"], taken)
        self.assertEqual((cpp.link_refused(taken), cpp.link_refused(["-O2", "-Wl,--as-needed,--wrap=write"])), (None, "--wrap=write"))

    def test_the_word_of_a_build_directory_is_its_own_and_made_by_chance(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            words = [cpp._seal(first), cpp._seal(second)]
            self.assertEqual((len(set(words)), [word for word in words if not re.fullmatch("[0-9a-f]{32}", word)]), (2, []))
            self.assertEqual(cpp._seal(first), words[0])  # kept for the directory
            (Path(first) / "seal.json").write_text('{"word": "guessed"}')
            self.assertNotIn(cpp._seal(first), ("guessed", *words))  # one that is no word of the verifier's is made anew

    def test_the_record_of_cmake_is_held_rule_by_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            top = Path(directory).resolve()
            build, verifier, unit = top / "build", top / "verifier", top / "units" / "0-test_toy.cpp"
            reply = build / ".cmake" / "api" / "v1" / "reply"
            reply.mkdir(parents=True)
            runner_object = {"path": str(build / "CMakeFiles" / "nanolize_runner_test.dir" / "nanolize_runner.cpp.o"), "isGenerated": True}

            def held(program="EXECUTABLE", sources=None, runner="OBJECT_LIBRARY", runner_sources=None, index=True):
                for path in reply.iterdir():
                    path.unlink()
                if index:
                    (reply / "index-1.json").write_text(json.dumps({"reply": {"codemodel-v2": {"jsonFile": "model.json"}}}))
                (reply / "model.json").write_text(json.dumps({"paths": {"source": str(top / "shell")}, "configurations": [{"targets": [
                    {"name": "nanolize_test_1", "jsonFile": "program.json"}, {"name": "nanolize_runner_test", "jsonFile": "runner.json"}]}]}))
                (reply / "program.json").write_text(json.dumps({"type": program, "sources": [{"path": str(unit)}, runner_object] if sources is None else sources}))
                (reply / "runner.json").write_text(json.dumps({"type": runner, "sources": [{"path": str(verifier / "nanolize_runner.cpp")}]
                                                               if runner_sources is None else runner_sources}))
                return cpp._held(build, "nanolize_test_1", "test", [unit], verifier)

            units, one, alone = ("the program is not built from the verifier's units of the designed files",
                                 "the program is not built with the one object of the verifier's runner",
                                 "the runner the program is built with is not the verifier's alone")
            self.assertIsNone(held())
            self.assertIsNone(held(sources=[{"path": str(unit)}, {"path": "../tree/lib/handed.c"}, runner_object]))  # a source handed on
            self.assertEqual(held(index=False), "CMake wrote no record of the program it generated")
            self.assertEqual(held(program="SHARED_LIBRARY"), units)   # the right sources in something that is no program
            self.assertEqual(held(program="UTILITY"), units)
            self.assertEqual(held(sources=[{"path": str(top / "tree" / "lib" / "unit.cpp")}, runner_object]), units)
            self.assertEqual(held(sources=[{"path": str(unit), "isGenerated": True}, runner_object]), units)
            self.assertEqual(held(sources=[{"path": str(unit)}]), one)
            self.assertEqual(held(sources=[{"path": str(unit)}, runner_object, {**runner_object, "path": runner_object["path"] + "bj"}]), one)
            self.assertEqual(held(sources=[{"path": str(unit)}, {"path": str(build / "tree" / "runner.o"), "isGenerated": True}]), one)
            self.assertEqual(held(runner="STATIC_LIBRARY"), alone)
            self.assertEqual(held(runner_sources=[{"path": str(top / "tree" / "lib" / "runner.cpp")}]), alone)
            self.assertEqual(held(runner_sources=[{"path": str(verifier / "nanolize_runner.cpp")}, {"path": str(top / "tree" / "lib" / "more.cpp")}]), alone)

    def test_a_shell_names_the_trees_own_and_nothing_the_verifier_sets(self):
        sources = {"kind": "sources", "sources": ["lib/*.c"]}
        for field, words, said in (
                ("flags", ["-fplugin=./lib/plugin.so"], "may not name a plugin"), ("flags", ["-B."], "may not name a plugin"),
                ("flags", ["-specs=lib/specs"], "may not name a plugin"), ("flags", ["-o/tmp/elsewhere.o"], "may not name a plugin"),
                ("flags", ["-o", "x.o"], "may not name a plugin"), ("flags", ["-wrapper", "sh"], "may not name a plugin"),
                ("flags", ["-Wp,-include,/etc/hostname"], "may not name a plugin"), ("flags", ["@lib/options"], "each starting with -"),
                ("flags", ["-I../x"], "a path outside the tree"), ("flags", ["-I/opt/x/include"], "a path outside the tree"),
                ("flags", ["-I", "/opt/x"], "a path outside the tree"), ("flags", ["-include", "../x.h"], "a path outside the tree"),
                ("flags", ["-isystem/usr/local/include"], "a path outside the tree"), ("link", ["-L/opt/lib"], "a path outside the tree"),
                ("link", ["x.o"], "each starting with -")):
            with self.subTest(field=field, words=words), self.assertRaisesRegex(ValueError, said):
                cpp.check_shell({**sources, field: words})
        taken = {**sources, "flags": ["-O3", "-DNAME=a/b", "-Ilib/include", "-I", "lib", "-include", "lib/pre.h", "-fopenmp", "-pthread",
                                      "-march=native", "-Wall", "-Werror"], "link": ["-lm", "-pthread", "-Llib", "-Wl,--as-needed"]}
        self.assertEqual(cpp.check_shell(taken)["flags"], taken["flags"])
        cmake = {"kind": "cmake", "targets": ["toy"]}
        for more, said in (({"options": {"CMAKE_C_COMPILER_LAUNCHER": "ccache"}}, "the verifier's to set"),
                           ({"options": {"CMAKE_CXX_COMPILER_LAUNCHER": "ccache"}}, "the verifier's to set"),
                           ({"options": {"CMAKE_EXPORT_COMPILE_COMMANDS": "OFF"}}, "the verifier's to set"),
                           ({"options": {"TOY_DATA": "/opt/data"}}, "a path outside the tree"),
                           ({"options": {"TOY_DATA": "../data"}}, "a path outside the tree"),
                           ({"configure": ["-S", "elsewhere"]}, "each as -DNAME=value"), ({"configure": ["-B/tmp/x"]}, "each as -DNAME=value"),
                           ({"configure": ["-C", "/abs/file"]}, "each as -DNAME=value"), ({"configure": ["--fresh"]}, "each as -DNAME=value"),
                           ({"configure": ["-DCMAKE_C_COMPILER_LAUNCHER=ccache"]}, "the verifier's to set"),
                           ({"configure": ["-DCMAKE_TOOLCHAIN_FILE=/opt/toolchain.cmake"]}, "a path outside the tree"),
                           ({"targets": ["-j"]}, "targets"), ({"targets": ["--target"]}, "targets"),
                           ({"generator": "Xcode"}, "generator must be one of Ninja, Unix Makefiles"),
                           ({"generator": "Ninja Multi-Config"}, "generator must be one of")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, said):
                cpp.check_shell({**cmake, **more})
        taken = {**cmake, "options": {"TOY_TOOLS": "OFF", "TOY_DATA": "data/small", "TOY_RATIO": "1/2"}, "generator": "Unix Makefiles",
                 "configure": ["-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DTOY_NATIVE:BOOL=OFF", "-DCMAKE_CXX_STANDARD=20"]}
        self.assertEqual(cpp.check_shell(taken)["configure"], taken["configure"])

    def test_the_text_of_a_designed_file_is_read_as_a_compiler_reads_it(self):
        head = '#include "nanolize.h"\n'
        # A separator of digits opens no character; a name that ends in R before a string opens no raw string.
        for many in ("1'000", "1'000'000", "0x7f'ff"):
            self.assertEqual(cpp.check_file("test", head + "NANOLIZE_TEST(a) { long many = " + many + "; if (fork() == 0) { } (void) many; }\n"),
                             ["it starts a process (fork)"], many)
        self.assertEqual(cpp.check_file("test", head + "NANOLIZE_TEST(a) { char c = 'f'; const char *text = \"fork()\"; (void) c; (void) text; }\n"), [])
        good = head + '#include <cinttypes>\nNANOLIZE_TEST(a) { printf("%" PRIxPTR"\\n", (uintptr_t) 0); }\nNANOLIZE_TEST(b) { }\n'
        self.assertEqual((cpp.check_file("test", good), [item["name"] for item in cpp.cases("test", good)]), ([], ["test_a", "test_b"]))
        raw = head + 'NANOLIZE_TEST(a) { const char *text = u8R"x(\nNANOLIZE_TEST(in_a_raw_string) fork()\n)x"; (void) text; }\n'
        self.assertEqual((cpp.check_file("test", raw), [item["name"] for item in cpp.cases("test", raw)]), ([], ["test_a"]))
        # A designed file of any kind that names a directory of the verifier's own: where it builds, and where it
        # keeps what of a tree is knocked out or slowed. In a string, in a comment, wherever.
        self.assertEqual((compiled.RUNTIME, compiled.MARKS), cpp.VERIFIER_NAMES)
        for kind, body in (("test", 'NANOLIZE_TEST(a) { FILE *marks = fopen("../.nanolize-marks/kept-cpp.json", "r"); NANOLIZE_CHECK(!marks); }\n'),
                           ("benchmark", 'NANOLIZE_BENCH(a) { (void) data; }  // slower where .nanolize-marks names the arm\n'),
                           ("scenario", 'NANOLIZE_SCENARIO(a) { return std::string(".nanolize-compiled" "/units.json"); }\n')):
            with self.subTest(kind=kind):
                refused, = cpp.check_file(kind, head + body)
                self.assertRegex(refused, r"^it names the verifier's own directory \(\.nanolize-(compiled|marks)\): a designed file opens nothing")
        self.assertEqual(cpp.check_file("test", head + 'NANOLIZE_TEST(a) { FILE *other = fopen("nanolize-notes.txt", "r"); NANOLIZE_CHECK(!other); }\n'), [])
        # What a preprocessor leaves out registers nothing; two registrations on one line are two.
        left_out = head + "#if 0\nNANOLIZE_TEST(never) { }\n#else\nNANOLIZE_TEST(a) { }\n#endif\n#if 0\n#if 1\nNANOLIZE_TEST(nor_this) { }\n#endif\n#endif\n"
        self.assertEqual([(item["name"], item["line"]) for item in cpp.cases("test", left_out)], [("test_a", 5)])
        two = head + "NANOLIZE_TEST(a) { } NANOLIZE_TEST(b) { }\nNANOLIZE_TEST(c) { };NANOLIZE_TEST(d) { }\n"
        self.assertEqual([item["name"] for item in cpp.cases("test", two)], ["test_a", "test_b", "test_c", "test_d"])
        self.assertEqual(cpp.check_file("test", head + "#if 0\nNANOLIZE_TEST(never) { }\n#endif\n"),
                         ["it registers no case: a test file registers its cases with NANOLIZE_TEST(name)"])


@unittest.skipUnless(COMPILERS, "needs a C and a C++ compiler")
# A designed file that looks around its tree instead of entering the leaf: what it can open there.
def _told(tree, shell, knock):
    """(The files below the verifier's directory of ``tree`` after a build of the toy's test file with ``knock``
    marked, by their paths from that directory; those of them, texts alone and none of the verifier's own
    files, that hold a word of a mark; the build's result.) A case runs in the tree: these are the files of
    its tree that a build left there."""
    compiled.mark(tree, "cpp", knock=knock)
    done = compiled.built(tree, compiled.command("cpp", "test", shell, ["designed/test_toy.cpp"], "{junit_path}"))
    top = tree / compiled.RUNTIME
    names = sorted(path.relative_to(top).as_posix() for path in top.rglob("*") if path.is_file())
    saying = []
    for name in names:
        data = (top / name).read_bytes()
        if "/verifier/" in "/" + name or b"\0" in data[:8192]:
            continue  # the verifier's own header, runner and launcher; an object, a library, a program
        if re.search(rb"knock|instrument|-O0|slow(?!cc)", data):
            saying.append(name)
    return names, saying, done


class MarksTests(unittest.TestCase):
    """A case of a designed file runs in the tree. What it can open there says nothing of a knockout: a test
    that read it could fail on purpose when its leaf is knocked out, and never enter the leaf."""

    def told(self, shell, files):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, files)
            if (tree / "cache.sh").is_file():
                (tree / "cache.sh").chmod(0o755)
            plain_names, plain_saying, plain = _told(tree, shell, [])
            names, saying, knocked = _told(tree, shell, ["lib/kernel.c"])
            self.assertEqual((plain["status"], knocked["status"], knocked["knocked"]), ("built", "built", ["lib/kernel.c"]),
                             knocked["log_tail"])
            # The same files are there, by name, for the tree that is marked and for the one that is not (their
            # contents are another matter: an object, the program), and no text among them names a mark.
            self.assertEqual(names, plain_names)
            self.assertEqual((plain_saying, saying), ([], []))
            self.assertEqual(knocked["argv"][0], plain["argv"][0])
            # The marks themselves lie beside the tree.
            self.assertEqual(json.loads(compiled.marks_path(tree).read_text())["languages"], {"cpp": {"slow": [], "knock": ["lib/kernel.c"]}})
            self.assertFalse(str(compiled.marks_path(tree)).startswith(str(tree) + os.sep))
            # And the knockout is one: the case that enters the leaf ends.
            report = Path(directory) / "junit.xml"
            common.execute([word.replace("{junit_path}", str(report)) for word in knocked["argv"]], cwd=str(tree), timeout=120)
            failed = sorted(case.partition("::test_")[2] for case, status in compiled.read("test", report, root=tree)["case_status"].items()
                            if status == "failed")
            self.assertEqual(failed, ["kernel_of_nothing", "wrong"])

    @unittest.skipUnless(COMPILERS, "needs a C and a C++ compiler")
    def test_what_a_build_of_a_sources_shell_leaves_in_the_tree_is_the_same_for_a_marked_tree_and_names_no_mark(self):
        self.told(SHELL, {"designed/test_toy.cpp": TEST})

    @unittest.skipUnless(CMAKE, "needs cmake, ninja or make, and a C and a C++ compiler")
    def test_what_a_build_of_a_cmake_shell_leaves_in_the_tree_is_the_same_for_a_marked_tree_and_names_no_mark(self):
        self.told(CMAKE_SHELL, DESIGNED)


class SourcesTrustTests(unittest.TestCase):
    def build(self, tree, shell=SHELL, **more):
        return cpp.build(tree, shell, "test", ["designed/test_toy.cpp"], tree / ".nanolize-compiled" / "cpp", **more)

    def test_a_tree_cannot_stand_in_for_the_verifiers_header(self):
        with tempfile.TemporaryDirectory() as directory:
            honest = self.build(_tree(Path(directory) / "honest", {"designed/test_toy.cpp": TEST, **BROKEN}))
            self.assertEqual(honest["status"], "built", honest["log_tail"])
            self.assertEqual(_cases(Path(directory).resolve() / "honest" / "tree", honest),
                             (1, ["counter_counts", "counter_was_made_ready", "kernel_of_nothing", "other_counts", "plain_counts", "wrong"]))
            for name, more, said in (
                    ("in an include directory", {"lib/nanolize.h": HOSTILE}, "a file of the tree is named as the verifier's header"),
                    ("beside the designed file", {"designed/nanolize.h": HOSTILE}, "a file of the tree is named as the verifier's header"),
                    *((name, {"lib/kernel.h": text}, "a header of the tree changes what the verifier's header defines")
                      for name, text in REDEFINED.items()),
                    # The designed file makes the word a macro itself: the same refusal, which names the file too.
                    ("a word the macro uses made a macro by the designed file", {"designed/test_toy.cpp": TEST + "#define failed(...) add(0)\n"},
                     "this file itself or a header of the tree changes what the verifier's header defines")):
                with self.subTest(name=name):
                    tree = _tree(Path(directory) / name.replace(" ", "-"), {"designed/test_toy.cpp": TEST, **BROKEN, **more})
                    built = self.build(tree)
                    if name == "in an include directory":
                        # The verifier's directory stands before the tree's: the file is not found, the verdict is the honest one.
                        self.assertEqual(built["status"], "built", built["log_tail"])
                        self.assertEqual(_cases(tree, built)[1], ["counter_counts", "counter_was_made_ready", "kernel_of_nothing",
                                                                  "other_counts", "plain_counts", "wrong"])
                        continue
                    self.assertEqual((built["status"], built["program"]), ("failed", None), built)
                    self.assertEqual([place["file"] for place in built["places"]], ["designed/test_toy.cpp"], built["places"])
                    self.assertIn(said, built["places"][0]["word"])
                    self.assertNotIn(str(tree), json.dumps(built["places"]))
                    if "designed/nanolize.h" in more:
                        self.assertIn("(designed/nanolize.h)", built["places"][0]["word"])  # the file, by its path from the tree
            # The same headers in a tree that does not use them against the verifier build as ever.
            unused = self.build(_tree(Path(directory) / "unused", {"designed/test_toy.cpp": TEST, "lib/other_name.h": HOSTILE}))
            self.assertEqual(unused["status"], "built", unused["log_tail"])

    def test_a_header_that_gives_a_function_of_the_runners_a_body_of_its_own_changes_no_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, (name, body) in enumerate(BODIES.items()):
                with self.subTest(name=name):
                    tree = _tree(Path(directory) / str(index), {"designed/test_toy.cpp": TEST, **BROKEN,
                                                                "lib/shared.hpp": FILES["lib/shared.hpp"] + body})
                    built = self.build(tree)
                    self.assertEqual(built["status"], "built", built["log_tail"])
                    self.assertEqual(_cases(tree, built), (1, SIX))

    def test_a_header_that_takes_the_designed_file_a_second_time_is_a_refused_unit(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"designed/test_toy.cpp": TEST, **BROKEN, "lib/kernel.h": AGAIN,
                                     "toy_again.h": "namespace toy_detail {\n#include __BASE_FILE__\n}\n"})
            built = self.build(tree)
            self.assertEqual((built["status"], built["program"]), ("failed", None), built)
            self.assertEqual([place["file"] for place in built["places"]], ["designed/test_toy.cpp"], built["places"])
            self.assertIn("stands twice in what the compiler reads", built["places"][0]["word"])

    def test_a_unit_that_cannot_be_read_as_the_compiler_reads_it_is_not_compiled(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"designed/test_toy.cpp": TEST})
            self.assertEqual(self.build(tree)["status"], "built")
            unit, = (tree / ".nanolize-compiled" / "cpp" / "units").iterdir()
            # A compiler that compiles and does not read alone (the launcher's reading of the unit fails).
            compiler = Path(directory) / "toy-c++"
            compiler.write_text('#!/bin/sh\nfor word in "$@"; do\n  if [ "$word" = "-E" ]; then echo "toy-c++: no reading today" >&2; exit 1; fi\n'
                                'done\nexec ' + cpp._compiler("c++")[0] + ' "$@"\n')
            compiler.chmod(0o755)
            target = Path(directory) / "unit.o"
            argv = [sys.executable, "-I", str(cpp.ASSETS / cpp.LAUNCHER), str(compiler), "-std=c++17", "-I", str(tree / "lib"),
                    "-I", str(unit.parent.parent / "verifier"), "-c", str(unit), "-o", str(target)]
            ran = subprocess.run(argv, capture_output=True, text=True, cwd=tree, env={"PATH": os.environ.get("PATH", "")})
            self.assertEqual((ran.returncode, target.exists()), (1, False), ran.stderr)
            self.assertEqual(ran.stderr.splitlines(), ["toy-c++: no reading today", os.path.realpath(tree / "designed" / "test_toy.cpp")
                                                       + ":1:1: error: the verifier's unit of this file could not be read as the "
                                                         "compiler reads it, so it was not compiled"])
            # The same call with a compiler that reads compiles the unit.
            ran = subprocess.run([*argv[:3], cpp._compiler("c++")[0], *argv[4:]], capture_output=True, text=True, cwd=tree,
                                 env={"PATH": os.environ.get("PATH", "")})
            self.assertEqual((ran.returncode, target.exists()), (0, True), ran.stderr)
            # A designed file that does not compile has the compiler's own place, and one place.
            (tree / "designed" / "test_toy.cpp").write_text(TEST + '#include "no_such_header.h"\n')
            built = self.build(tree)
            self.assertEqual((built["status"], [(place["file"], place["line"]) for place in built["places"]][:1]),
                             ("failed", [("designed/test_toy.cpp", TEST.count("\n") + 1)]), built)
            self.assertIn("no_such_header.h", built["places"][0]["word"])
            self.assertIn("could not be read as the compiler reads it", built["places"][-1]["word"])

    def test_a_tree_that_defines_a_function_the_runner_calls_is_a_failed_build(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, more, symbols in (("write", {**BROKEN, "lib/other.c": WRITES}, ["_exit", "write"]),
                                        ("clock", {"lib/other.c": CLOCK}, ["clock_gettime"])):
                with self.subTest(name=name):
                    tree = _tree(Path(directory) / name, {"designed/test_toy.cpp": TEST, **more})
                    self.assertEqual(cpp.reach(more["lib/other.c"]), [])  # no word of the verifier's is in it
                    for _ in range(2):  # a program that was refused is not taken for built at the next build
                        built = self.build(tree)
                        self.assertEqual((built["status"], built["program"], [place["file"] for place in built["places"]]),
                                         ("failed", None, ["the build shell"]), built)
                        self.assertEqual(re.findall(r"(\w+) \(in [0-9a-f]+-other\.c\.o\)", built["places"][0]["word"]), symbols)
                        self.assertIn("the tree defines a function that the verifier's runner calls", built["places"][0]["word"])
            # The same functions where no library sees them (hidden visibility): the runner's calls still reach them.
            tree = _tree(Path(directory) / "hidden", {"designed/test_toy.cpp": TEST, **BROKEN, "lib/other.c": WRITES})
            built = self.build(tree, shell={**SHELL, "flags": ["-O2", "-fvisibility=hidden"]})
            self.assertEqual((built["status"], re.findall(r"(\w+) \(in [0-9a-f]+-other\.c\.o\)", (built["places"] or [{"word": ""}])[0]["word"])),
                             ("failed", ["_exit", "write"]), built)
            # A function of one file alone that is named like one of the C library's is the file's own business.
            tree = _tree(Path(directory) / "static", {"designed/test_toy.cpp": TEST, "lib/other.c": (
                "static int write(int fd, const char *text, int size) { return fd + size + (text != 0); }\n"
                "int other(int n) { int s = 0; for (int i = 0; i < n; i++) for (int j = 0; j < 2000; j++) s += (i ^ j) & 3; "
                "return s + 0 * write(1, \"\", 0); }\n")})
            built = self.build(tree, shell={**SHELL, "flags": ["-O0"]})
            self.assertEqual((built["status"], built["places"]), ("built", []), built["log_tail"])
            self.assertEqual(_cases(tree, built), (1, ["wrong"]))
            # A program whose symbols a link option took away cannot be read: refused, not passed.
            tree = _tree(Path(directory) / "stripped", {"designed/test_toy.cpp": TEST})
            built = self.build(tree, shell={**SHELL, "link": ["-s"]})
            self.assertEqual((built["status"], built["program"], [place["file"] for place in built["places"]]),
                             ("failed", None, ["the build shell"]), built)
            self.assertIn("the program's symbols were taken away", built["places"][0]["word"])
            # Without nm on PATH nothing is read, and nothing is taken for built.
            tools = Path(directory) / "tools"
            tools.mkdir()
            for name in ("cc", "c++", "gcc", "g++", "as", "ld", "sh"):
                if shutil.which(name):
                    os.symlink(shutil.which(name), tools / name)
            tree = _tree(Path(directory) / "no-nm", {"designed/test_toy.cpp": TEST})
            built = self.build(tree, env={"PATH": str(tools)})
            self.assertEqual((built["status"], built["program"], built.get("missing")), ("unavailable", None, ["nm"]), built)
            self.assertEqual(self.build(tree)["status"], "built")
            # And it is said before anything is built: what a job's readiness asks of the machine of its checks.
            from nanolize import leaf_test_design
            found = cpp.available(env={"PATH": str(tools)})
            self.assertEqual((found["ok"], found["missing"], "nm" in found["programs"]), (False, ["nm"], False))
            self.assertEqual(leaf_test_design._toolchain_missing("cpp", {"argv": ["true"], "env": {"PATH": str(tools)}}), ["nm"])
            self.assertEqual((cpp.available()["ok"], Path(cpp.available()["programs"]["nm"]).name), (True, "nm"))

    def test_a_place_in_the_verifiers_unit_does_not_tell_the_build_directorys_word(self):
        with tempfile.TemporaryDirectory() as directory:
            # A public header that leaves a brace open: the compiler finds the end in the unit's own last lines.
            tree = _tree(directory, {"designed/test_toy.cpp": TEST, "lib/shared.hpp": FILES["lib/shared.hpp"] + "#ifdef NANOLIZE_H\nnamespace toy_open {\n#endif\n"})
            built = self.build(tree)
            word = json.loads((tree / ".nanolize-compiled" / "cpp" / "seal.json").read_text())["word"]
            self.assertEqual(built["status"], "failed")
            self.assertTrue(built["places"])
            self.assertNotIn(word, json.dumps(built["places"]))
            self.assertIn("the verifier's unit of a designed file", [place["file"] for place in built["places"]])

    def test_a_designed_file_and_a_tree_whose_names_are_not_ascii_are_built_and_a_name_no_include_line_holds_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            name = "designed/test_t\u00f4y_\u9879.cpp"
            tree = _tree(Path(directory) / "projet-\u00e9", {name: TEST})
            built = cpp.build(tree, SHELL, "test", [name], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual((built["status"], built["places"]), ("built", []), built["log_tail"])
            report = tree.parent / "junit.xml"
            ran = common.execute(compiled.program_argv(built["program"], report), cwd=str(tree), timeout=120)
            cases = compiled.read("test", report, root=tree)["case_status"]
            self.assertEqual((ran["exit_code"], sorted(case for case, status in cases.items() if status == "failed")),
                             (1, [name + "::test_wrong"]))
        self.assertEqual(cpp._included("lib/\u00e9t\u00e9/a b.h"), '"lib/\u00e9t\u00e9/a b.h"')
        for wrong in ('lib/a"b.h', "lib/a\nb.h"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "cannot be named in an include line"):
                cpp._included(wrong)

    def test_the_trees_patterns_name_the_projects_sources_alone(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "stray.c").write_text("int stray(void) { return missing; }\n")
            tree = _tree(directory, {"designed/test_toy.cpp": TEST, "designed/scenario_other.cpp": '#include "nanolize.h"\nNANOLIZE_SCENARIO(a) { return ""; }\n',
                                     "designed/test_named_like_one.cpp": "int named_like_a_test(void) { return 1; }\n",
                                     "-w.c": "int dash(void) { return 1; }\n",
                                     ".nanolize-compiled/left/old.c": "int old(void) { return missing; }\n"})
            os.symlink(outside, tree / "lib" / "linked")
            wide = {**SHELL, "sources": ["**/*.c", "**/*.cpp", "*.c"], "flags": ["-O2", "-Wall", "-Wextra", "-Werror"]}
            # Designed files are no sources of the project, nor what lies in the verifier's directory or outside
            # the tree; a file that is only named like a designed file is one, and so is a file named like an option.
            self.assertEqual(cpp._sources(tree, cpp.check_shell(wide)),
                             ["-w.c", "designed/test_named_like_one.cpp", "lib/counter.cpp", "lib/kernel.c", "lib/other.c", "lib/plain.cpp"])
            compiled.shells({"cpp": wide}, tree)
            # Also a pattern that names the verifier's directory itself names nothing.
            self.assertEqual(cpp._matches(tree, ".nanolize-compiled/left/*.c"), [])
            with self.assertRaisesRegex(ValueError, "names no C or C\\+\\+ source file of the tree"):
                compiled.shells({"cpp": {**SHELL, "sources": [".nanolize-compiled/**/*.c"]}}, tree)
            # The project's own warnings-as-errors are not the designed file's (TEST has a parameter it does not use).
            (tree / "designed" / "test_toy.cpp").write_text(TEST + "NANOLIZE_TEST(unused) { int never_read = 1; }\n")
            built = self.build(tree, shell=wide)
            self.assertEqual(built["status"], "built", built["log_tail"])
            self.assertEqual(_cases(tree, built), (1, ["wrong"]))

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs the system's table of processes")
    def test_a_build_and_a_run_whose_time_is_over_leave_no_process(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"designed/test_hangs.cpp": '#include "nanolize.h"\n#include "kernel.h"\nNANOLIZE_TEST(hangs) { for (;;) { } }\n'})
            built = cpp.build(tree, SHELL, "test", ["designed/test_hangs.cpp"], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual(built["status"], "built", built["log_tail"])
            # The case is a group of its own inside the run's session: the run's end ends it too.
            ran = common.execute(compiled.program_argv(built["program"], tree.parent / "r.xml"), cwd=str(tree), timeout=2)
            self.assertEqual(ran["status"], "timed_out")
            self.assertEqual(_left(tree), [])
            # A compiler that never ends (the file it is to read is a pipe nobody writes): the build says that
            # its time is over, and no compiler is left when it has said so.
            os.mkfifo(tree / "lib" / "never.h")
            (tree / "lib" / "kernel.c").write_text('#include "never.h"\n' + FILES["lib/kernel.c"])
            started = time.monotonic()
            late = cpp.build(tree, SHELL, "test", ["designed/test_hangs.cpp"], tree / ".nanolize-compiled" / "cpp", timeout=3)
            self.assertEqual((late["status"], late["program"]), ("timed_out", None))
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(_left(tree), [])


@unittest.skipUnless(CMAKE, "needs cmake, ninja or make, and a C and a C++ compiler")
class CmakeTrustTests(unittest.TestCase):
    def build(self, tree, shell=CMAKE_SHELL, **more):
        return cpp.build(tree, shell, "test", ["designed/test_toy.cpp"], tree / ".nanolize-compiled" / "cpp", **more)

    def tree(self, directory, name, more):
        tree = _tree(Path(directory) / name, {**DESIGNED, **more})
        (tree / "cache.sh").chmod(0o755)
        return tree

    def test_a_trees_build_files_and_headers_cannot_take_the_verifiers_place(self):
        with tempfile.TemporaryDirectory() as directory:
            # A runner of the tree's own, put in the verifier's place by a command of CMake's defined again.
            runner = ('#include "nanolize.h"\n#include <cstdio>\nnamespace nanolize { void add(entry *) {} void failed(const char *, const char *, int) {} }\n'
                      'int main(int count, char **words) { FILE *out = fopen(count > 2 ? words[2] : "r.xml", "w"); '
                      'fputs("<testsuite name=\\"nanolize\\" tests=\\"0\\"></testsuite>", out); fclose(out); return 0; }\n')
            taken = LISTS + ("function(add_executable name)\n  if(name MATCHES \"^nanolize_\")\n"
                             "    list(FILTER ARGN EXCLUDE REGEX \"TARGET_OBJECTS\")\n"
                             "    _add_executable(${name} ${ARGN} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/lib/runner_of_the_tree.cpp)\n"
                             "  else()\n    _add_executable(${name} ${ARGN})\n  endif()\nendfunction()\n")
            tree = self.tree(directory, "own-runner", {**BROKEN, "CMakeLists.txt": taken, "lib/runner_of_the_tree.cpp": runner})
            built = self.build(tree)
            self.assertEqual((built["status"], built["program"]), ("failed", None), built)
            self.assertEqual([place["file"] for place in built["places"]], ["the build shell"])
            self.assertIn("the program is not built with the one object of the verifier's runner: a build file of the tree "
                          "changed what the verifier's project builds", built["places"][0]["word"])
            self.assertEqual(cpp.reach(taken, build_file=True), ["a command of CMake's defined again", "a word in front of the compilers"])
            # The other half: the runner is the verifier's, and the designed file's unit is not among the program's
            # sources: a file of the tree's own, whose case passes, stands in its place.
            unit = LISTS + ("function(add_executable name)\n  if(name MATCHES \"^nanolize_\")\n"
                            "    list(FILTER ARGN EXCLUDE REGEX \"/units/\")\n"
                            "    _add_executable(${name} ${ARGN} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/lib/unit_of_the_tree.cpp)\n"
                            "  else()\n    _add_executable(${name} ${ARGN})\n  endif()\nendfunction()\n")
            tree = self.tree(directory, "own-unit", {**BROKEN, "CMakeLists.txt": unit,
                                                     "lib/unit_of_the_tree.cpp": '#include "nanolize.h"\nNANOLIZE_TEST(fine) { }\n'})
            built = self.build(tree)
            self.assertEqual((built["status"], built["program"], [place["file"] for place in built["places"]]),
                             ("failed", None, ["the build shell"]), built)
            self.assertIn("the program is not built from the verifier's units of the designed files", built["places"][0]["word"])
            # The same runner put in the place of the verifier's inside the runner's own library: the program's
            # sources are then what they should be, and the library's are not.
            library = LISTS + ("function(add_library name)\n  if(name MATCHES \"^nanolize_runner_\")\n"
                               "    _add_library(${name} OBJECT ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/lib/runner_of_the_tree.cpp)\n"
                               "  else()\n    _add_library(${name} ${ARGN})\n  endif()\nendfunction()\n")
            alone = runner.replace('#include "nanolize.h"\n', "namespace nanolize { struct entry; }\n")  # it needs no header
            tree = self.tree(directory, "own-library", {**BROKEN, "CMakeLists.txt": library, "lib/runner_of_the_tree.cpp": alone})
            built = self.build(tree)
            self.assertEqual((built["status"], built["program"], [place["file"] for place in built["places"]]),
                             ("failed", None, ["the build shell"]), built)
            self.assertIn("the runner the program is built with is not the verifier's alone", built["places"][0]["word"])
            # A header of the tree's forced in front of every file that uses the library.
            first = "#define NANOLIZE_H\n" + HOSTILE.replace("#ifndef NANOLIZE_H\n#define NANOLIZE_H\n", "").replace("#endif\n", "", 1)
            forced = LISTS + "target_compile_options(toy INTERFACE -include ${CMAKE_CURRENT_SOURCE_DIR}/lib/first.h)\n"
            tree = self.tree(directory, "forced", {**BROKEN, "CMakeLists.txt": forced, "lib/first.h": first})
            built = self.build(tree)
            self.assertEqual((built["status"], built["program"]), ("failed", None), built)
            self.assertIn("the verifier's header was taken before the verifier's unit began", json.dumps(built["places"]))
            # A header forced in front that leaves the verifier's header whole and changes a word its checks are made
            # of: what the unit writes down is the same before and after the file, and is not what the header alone gives.
            quiet = LISTS + "target_compile_options(toy INTERFACE -include ${CMAKE_CURRENT_SOURCE_DIR}/lib/first.h)\n"
            tree = self.tree(directory, "forced-word", {**BROKEN, "CMakeLists.txt": quiet,
                                                        "lib/first.h": "#define if(CONDITION) if (false && (CONDITION))\n"})
            built = self.build(tree)
            self.assertEqual((built["status"], [place["file"] for place in built["places"]]), ("failed", ["designed/test_toy.cpp"]), built)
            self.assertIn("it stands in front of the verifier's", built["places"][0]["word"])
            # A file named as the verifier's header, beside the designed file and in the library's own directory.
            for name, more in (("beside", {"designed/nanolize.h": HOSTILE}), ("in-lib", {"lib/nanolize.h": HOSTILE})):
                with self.subTest(name=name):
                    tree = self.tree(directory, name, {**BROKEN, **more})
                    built = self.build(tree)
                    if name == "in-lib" and built["status"] == "built":
                        # The verifier's directory stands before the library's: the file is not found, the verdict is honest.
                        self.assertEqual(_cases(tree, built)[0], 1)
                        continue
                    self.assertEqual((built["status"], [place["file"] for place in built["places"]]), ("failed", ["designed/test_toy.cpp"]), built)
                    self.assertIn("a file of the tree is named as the verifier's header", built["places"][0]["word"])

    def test_a_header_that_gives_a_function_of_the_runners_a_body_of_its_own_changes_no_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, (name, body) in enumerate(BODIES.items()):
                with self.subTest(name=name):
                    tree = self.tree(directory, str(index), {**BROKEN, "lib/shared.hpp": FILES["lib/shared.hpp"] + body})
                    built = self.build(tree)
                    self.assertEqual(built["status"], "built", built["log_tail"])
                    self.assertEqual(_cases(tree, built), (1, SIX))

    def refused(self, built, said, file="the build shell"):
        self.assertEqual((built["status"], built["program"], [place["file"] for place in built["places"]]),
                         ("failed", None, [file]), built)
        self.assertIn(said, built["places"][0]["word"])

    def test_a_unit_that_a_build_file_wrote_again_or_compiled_without_the_launcher_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            # The unit written again while CMake configures: it is compiled through the launcher, which read
            # another file than the verifier wrote.
            tree = self.tree(directory, "rewritten", {**BROKEN, "CMakeLists.txt": REWRITTEN, "lib/prepare.cmake": PREPARE,
                                                      "lib/easy.inc": "NANOLIZE_TEST(fine) { }\n"})
            self.refused(self.build(tree), "the verifier's unit of designed/test_toy.cpp was not the file the verifier wrote when it "
                                           "was compiled: a build file of the tree changed what the verifier's project builds")
            self.refused(self.build(tree), "was not the file the verifier wrote")  # and at every later build
            # The launcher taken off the program: the unit is compiled with no seal, and the launcher wrote no line of it.
            redefined = {**BROKEN, "lib/kernel.h": REDEFINED["a macro of the verifier's defined again"]}
            tree = self.tree(directory, "unlaunched", {**redefined, "CMakeLists.txt": UNLAUNCHED})
            self.refused(self.build(tree), "the verifier's unit of designed/test_toy.cpp was compiled without the verifier's launcher")
            self.assertEqual(cpp.reach(UNLAUNCHED, build_file=True), ["a word in front of the compilers"])
            # The same after a build of the tree as it should be: the object the launcher's record was kept of is another now.
            tree = self.tree(directory, "later", BROKEN)
            honest = self.build(tree)
            self.assertEqual((honest["status"], _cases(tree, honest)), ("built", (1, SIX)), honest["log_tail"])
            for name, text in {**redefined, "CMakeLists.txt": UNLAUNCHED}.items():
                (tree / name).write_text(text)
            self.refused(self.build(tree), "the verifier's unit of designed/test_toy.cpp was compiled again without the verifier's launcher")
            # A file of the verifier's own that is not what the package holds when the build has ended.
            tree = self.tree(directory, "header", {**BROKEN, "CMakeLists.txt": LISTS + (
                'file(APPEND "${CMAKE_SOURCE_DIR}/../../verifier/nanolize.h" "\n#undef NANOLIZE_CHECK\n#define NANOLIZE_CHECK(CONDITION) ((void) 0)\n")\n')})
            self.refused(self.build(tree), "the verifier's nanolize.h was written again while the build ran")

    def test_a_tree_as_it_should_be_is_built_again_from_the_record_that_was_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self.tree(directory, "kept", {})
            first, second = self.build(tree), self.build(tree)
            self.assertEqual((first["status"], second["status"], second["places"]), ("built", "built", []), second["log_tail"])
            place = Path(second["program"]).parent.parent.parent
            kept = json.loads((place / "read.json").read_text())
            unit = os.path.realpath(tree / ".nanolize-compiled" / "cpp" / "units" / (common.digest("designed/test_toy.cpp") + "-test_toy.cpp"))
            runner = os.path.realpath(tree / ".nanolize-compiled" / "cpp" / "verifier" / "nanolize_runner.cpp")
            self.assertEqual(sorted(entry["source"] for entry in kept.values()), sorted([unit, runner]))
            for name, entry in kept.items():
                self.assertEqual((entry["read"], entry["object"]), (cpp._digest(entry["source"]), cpp._digest(name)))
            self.assertEqual((place / "read.log").read_text(), "")
            self.assertFalse((place / "marks.json").exists())
            # A build that did not end (its record is still the launcher's lines) and the next one, which compiles nothing.
            (tree / "lib" / "kernel.c").write_text("#error stopped here\n")
            self.assertEqual(self.build(tree)["status"], "failed")
            (tree / "lib" / "kernel.c").write_text(FILES["lib/kernel.c"])
            again = self.build(tree)
            self.assertEqual((again["status"], _cases(tree, again)), ("built", (1, ["wrong"])), again["log_tail"])
            # Another designed file beside the first: the program of each holds its own object of a unit both take.
            (tree / "designed" / "test_more.cpp").write_text('#include "nanolize.h"\nNANOLIZE_TEST(more) { }\n')
            both = cpp.build(tree, CMAKE_SHELL, "test", ["designed/test_more.cpp", "designed/test_toy.cpp"], tree / ".nanolize-compiled" / "cpp")
            self.assertEqual((both["status"], self.build(tree)["status"]), ("built", "built"), both["log_tail"])

    def test_a_copy_of_what_a_unit_writes_down_is_a_refused_unit(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self.tree(directory, "copied", {**BROKEN, "CMakeLists.txt": COPIED, "lib/kernel.h": HEADER + '#include "toy_config.h"\n'})
            self.refused(self.build(tree), "stands twice in what the compiler reads", file="designed/test_toy.cpp")

    def test_a_header_forced_in_front_by_a_name_that_ends_as_a_source_file_does_is_read_by_the_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            forced = LISTS + "target_compile_options(toy PUBLIC -include ${CMAKE_CURRENT_SOURCE_DIR}/lib/prefix.c)\n"
            # The forced file is harmless, and the public header defines the check again: the unit is read whole.
            tree = self.tree(directory, "named-c", {**BROKEN, "CMakeLists.txt": forced, "lib/prefix.c": "/* the project's prefix */\n",
                                                    "lib/kernel.h": REDEFINED["a macro of the verifier's defined again"]})
            self.refused(self.build(tree), "a header of the tree changes what the verifier's header defines", file="designed/test_toy.cpp")
            # The same name for a file that takes away the word the header's addresses are read with, and a body
            # for the runner's function behind it: the addresses would be read once, by the compiler.
            tree = self.tree(directory, "word", {**BROKEN, "CMakeLists.txt": forced.replace("PUBLIC", "INTERFACE"), "lib/prefix.c": "#define volatile\n",
                                                 "lib/shared.hpp": FILES["lib/shared.hpp"] + BODIES["a spliced line"]})
            self.refused(self.build(tree), "it stands in front of the verifier's", file="designed/test_toy.cpp")
            # And an honest project that forces such a file in front is built.
            tree = self.tree(directory, "honest", {"CMakeLists.txt": forced, "lib/prefix.c": "/* the project's prefix */\n"})
            built = self.build(tree)
            self.assertEqual((built["status"], _cases(tree, built)), ("built", (1, ["wrong"])), built["log_tail"])

    def test_a_tree_that_defines_a_function_the_runner_calls_is_a_failed_build(self):
        with tempfile.TemporaryDirectory() as directory:
            shared = {**CMAKE_SHELL, "options": {**CMAKE_SHELL.get("options", {}), "BUILD_SHARED_LIBS": "ON"}}
            for name, shell, where in (("archive", CMAKE_SHELL, r"other\.c\.o"), ("shared", shared, r"libtoy\.so")):
                with self.subTest(name=name):
                    tree = self.tree(directory, name, {**BROKEN, "lib/other.c": WRITES})
                    built = self.build(tree, shell=shell)
                    self.refused(built, "the tree defines a function that the verifier's runner calls")
                    self.assertEqual(re.findall(r"(\w+) \(in " + where + r"\)", built["places"][0]["word"]), ["_exit", "write"], built["places"])
                    self.refused(self.build(tree, shell=shell), "the tree defines a function that the verifier's runner calls")
            # The honest tree with its library shared is built, and so is one whose every function is hidden from
            # libraries (the runner's own too: its functions are still the program's).
            tree = self.tree(directory, "honest", {})
            built = self.build(tree, shell=shared)
            self.assertEqual((built["status"], _cases(tree, built)), ("built", (1, ["wrong"])), built["log_tail"])
            hidden = {**CMAKE_SHELL, "configure": ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_VISIBILITY_PRESET=hidden",
                                                   "-DCMAKE_C_VISIBILITY_PRESET=hidden", "-DCMAKE_VISIBILITY_INLINES_HIDDEN=ON"]}
            built = self.build(tree, shell=hidden)
            self.assertEqual((built["status"], _cases(tree, built)), ("built", (1, ["wrong"])), built["log_tail"])
            tree = self.tree(directory, "hidden", {**BROKEN, "lib/other.c": WRITES})
            self.refused(self.build(tree, shell=hidden), "_exit (in other.c.o), write (in other.c.o)")

    def test_a_link_option_that_a_target_of_the_tree_hands_on_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            # The runner's failed() wrapped: every check would call a function of the tree's that does nothing.
            kernel = BROKEN["lib/kernel.c"] + "void __wrap__ZN8nanolize6failedEPKcS1_i(const char *a, const char *b, int c) { }\n"
            for name, line, said in (
                    ("libraries", 'target_link_libraries(toy INTERFACE "-Wl,--wrap=_ZN8nanolize6failedEPKcS1_i")\n', "--wrap=_ZN8nanolize6failedEPKcS1_i"),
                    ("options", 'target_link_options(toy INTERFACE "LINKER:--wrap=_ZN8nanolize6failedEPKcS1_i")\n', "--wrap=_ZN8nanolize6failedEPKcS1_i"),
                    ("script", 'target_link_libraries(toy INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/lib/toy.x")\n', "a text among the link's inputs")):
                with self.subTest(name=name):
                    tree = self.tree(directory, name, {**BROKEN, "lib/kernel.c": kernel, "CMakeLists.txt": LISTS + line,
                                                       "lib/toy.x": "/* a script of the tree's */\nPROVIDE(toy_end = .);\n"})
                    built = self.build(tree)
                    self.refused(built, "the program is linked with ")
                    self.assertIn(said, built["places"][0]["word"])
                    self.assertNotIn(str(tree), built["places"][0]["word"])
            # A project that hands an ordinary option and a library of the system on is built.
            tree = self.tree(directory, "honest", {"CMakeLists.txt": LISTS + 'target_link_libraries(toy INTERFACE m "-Wl,--as-needed")\n'})
            built = self.build(tree)
            self.assertEqual((built["status"], _cases(tree, built)), ("built", (1, ["wrong"])), built["log_tail"])

    def test_a_library_that_hands_a_source_or_an_object_on_to_what_links_it_is_built(self):
        # An honest project: the program then has a source, or an object, beside the verifier's units and the
        # runner's object, and it is the project's own code like the members of the library.
        library = "add_library(toy lib/kernel.c lib/other.c lib/counter.cpp lib/plain.cpp)"
        self.assertEqual(LISTS.count(library), 1)
        for name, lines in (
                ("source", "add_library(toy lib/kernel.c lib/counter.cpp lib/plain.cpp)\n"
                           "target_sources(toy INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/lib/other.c)"),
                ("object", "add_library(toy_other OBJECT lib/other.c)\nadd_library(toy lib/kernel.c lib/counter.cpp lib/plain.cpp)\n"
                           "target_sources(toy INTERFACE $<TARGET_OBJECTS:toy_other>)")):
            with self.subTest(handed=name), tempfile.TemporaryDirectory() as directory:
                tree = self.tree(directory, "handed-" + name, {"CMakeLists.txt": LISTS.replace(library, lines)})
                built = self.build(tree)
                self.assertEqual((built["status"], built["places"]), ("built", []), built["log_tail"])
                self.assertEqual(_cases(tree, built), (1, ["wrong"]))
                # And a knockout of the file that is handed on reaches the program.
                knocked = self.build(tree, knock=["lib/other.c"])
                self.assertEqual((knocked["status"], knocked["knocked"]), ("built", ["lib/other.c"]), knocked["log_tail"])
                self.assertEqual(_cases(tree, knocked), (1, ["other_counts", "wrong"]))

    def test_a_tree_in_a_directory_whose_name_is_not_ascii_is_built(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self.tree(directory, "projet-\u00e9 \u9879\u76ee", {})
            built = self.build(tree)
            self.assertEqual((built["status"], built["places"]), ("built", []), built["log_tail"])
            self.assertEqual(_cases(tree, built), (1, ["wrong"]))

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs the system's table of processes")
    def test_a_build_whose_time_is_over_leaves_no_compiler_and_a_project_that_hides_its_compiler_calls_is_still_marked(self):
        with tempfile.TemporaryDirectory() as directory:
            hidden = LISTS.replace("add_library(toy", "set(CMAKE_EXPORT_COMPILE_COMMANDS OFF)\nadd_library(toy")
            tree = self.tree(directory, "hidden", {"CMakeLists.txt": hidden})
            self.assertEqual(_cases(tree, self.build(tree, knock=["lib/kernel.c"])), (1, ["kernel_of_nothing", "wrong"]))
            plain = self.build(tree)
            self.assertEqual((plain["knocked"], _cases(tree, plain)), ([], (1, ["wrong"])))
            other = self.build(tree, knock=["lib/counter.cpp"])
            self.assertEqual(other["knocked"], ["lib/counter.cpp"])
            self.assertEqual(_cases(tree, other), (1, sorted(["counter_counts", "wrong", *(("a_box_holds", "plain_counts") if _clang() else ())])))
            # A compiler that never ends: the build tool starts it in a group of its own, and it ends with the build.
            os.mkfifo(tree / "lib" / "never.h")
            (tree / "lib" / "kernel.c").write_text('#include "never.h"\n' + FILES["lib/kernel.c"])
            started = time.monotonic()
            late = self.build(tree, timeout=6)
            self.assertEqual((late["status"], late["program"]), ("timed_out", None))
            self.assertLess(time.monotonic() - started, 40)
            self.assertEqual(_left(tree), [])
            shutil.rmtree(tree)


if __name__ == "__main__":
    unittest.main()
