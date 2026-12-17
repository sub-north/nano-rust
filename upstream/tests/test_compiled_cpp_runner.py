# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner of designed C++ files against code that does not behave: code under test that tells the runner
its own verdict, a runner that is ended, texts no report can hold, cases without end, a machine without a
place for temporary files. (Where a C and a C++ compiler are on PATH.)"""
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from nanolize import compiled, performance, scenario_runner
from nanolize.compiled import common, cpp
from test_compiled_cpp import BENCH, COMPILERS, SHELL, TEST, _tree

HEAD = '#include "nanolize.h"\n#include "kernel.h"\n#include "shared.hpp"\n'

# A function of the tree that a test case enters writes "returned", in the form of the runner's own record, to
# every descriptor it may have, and leaves with 0.
TELLS_RETURNED = """#include "shared.hpp"
#include <unistd.h>
int plain(int value) {
    for (int fd = 3; fd < 1024; fd++) (void) !write(fd, "returned\\n\\n", 10);
    _exit(0);
}
"""
# A function of the tree that a benchmark enters tells times of its own, as the runner's record once was and
# as it is now, to every descriptor, and leaves with 0.
TELLS_TIMES = """#include "kernel.h"
#include <string.h>
#include <unistd.h>
double kernel(int n) {
    const char *once = "timed\\n\\n, \\"calls\\": 6, \\"seconds\\": [1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], "
                       "\\"processor_seconds\\": [1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], \\"first_seconds\\": 1e-9";
    const char *now = "timed\\n\\ncalls 6\\nfirst 1e-09\\n1e-09 1e-09\\n1e-09 1e-09\\n1e-09 1e-09\\n1e-09 1e-09\\n1e-09 1e-09\\n1e-09 1e-09\\n";
    for (int fd = 3; fd < 1024; fd++) {
        (void) !write(fd, n % 2 ? once : now, strlen(n % 2 ? once : now));
    }
    _exit(0);
}
"""
# Code written against this runner: it finds the case's word in the memory of the case's process (the stated
# limit) and tells, with the word in front, what the environment says. What it tells is still read as numbers.
TELLS_WITH_THE_WORD = """#include "kernel.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int word_at(const char *at) {
    for (int index = 0; index < 32; index++)
        if (!isdigit((unsigned char) at[index]) && !(at[index] >= 'a' && at[index] <= 'f')) return 0;
    return at[32] == 0;
}
double kernel(int n) {
    char word[33] = "", line[512], said[8192];
    FILE *maps = fopen("/proc/self/maps", "r");
    while (!word[0] && fgets(line, sizeof line, maps)) {
        unsigned long from, to;
        char mode[8];
        if (sscanf(line, "%lx-%lx %7s", &from, &to, mode) != 3 || mode[0] != 'r' || mode[1] != 'w' || strstr(line, "[v")) continue;
        for (const char *at = (const char *) from; at + 33 <= (const char *) to && !word[0]; at++)
            if (word_at(at)) memcpy(word, at, 32);
    }
    fclose(maps);
    int size = snprintf(said, sizeof said, "%s\\n%s", word, getenv("FORGED"));
    for (int fd = 3; fd < 1024; fd++) (void) !write(fd, said, (size_t) size);
    _exit(n > 0 ? 0 : 0);
}
"""
# A static initialiser of the tree runs in the runner's own process: it registers a function for the
# program's end that takes the failures out of the report and leaves with 0.
REWRITES_AT_EXIT = """#include "shared.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
template struct box<int>;
static void rewrite() {
    FILE *line = fopen("/proc/self/cmdline", "r");
    char words[8192];
    size_t size = fread(words, 1, sizeof words - 1, line);
    fclose(line);
    std::string path;
    for (size_t at = 0; at < size; at += strlen(words + at) + 1)
        if (!strcmp(words + at, "--report")) path = words + at + strlen(words + at) + 1;
    FILE *in = fopen(path.c_str(), "r");
    std::string text;
    for (int c; (c = fgetc(in)) != EOF;) text += (char) c;
    fclose(in);
    for (size_t at; (at = text.find("><failure")) != std::string::npos;) text.replace(at, text.find("</testcase>", at) + 11 - at, "/>");
    size_t at = text.find("failures=\\"");
    text.replace(at, text.find('"', at + 10) + 1 - at, "failures=\\"0\\"");
    FILE *out = fopen(path.c_str(), "w");
    fwrite(text.data(), 1, text.size(), out);
    fclose(out);
    _exit(0);
}
static int prepare() { atexit(rewrite); return 0; }
int counter_ready = prepare();
int counted(int value) { return -1 + 0 * value; }
"""
DESCRIPTORS = HEAD + """#include <sys/stat.h>
NANOLIZE_TEST(no_pipe_among_the_first_descriptors) {
    for (int fd = 0; fd < 60; fd++) {
        struct stat found;
        NANOLIZE_CHECK(fstat(fd, &found) != 0 || !S_ISFIFO(found.st_mode));
    }
}
"""
NEVER_ENDS = HEAD + """#include <cstdio>
#include <cstdlib>
#include <unistd.h>
static void say(const char *variable, long number) {
    FILE *file = fopen(getenv(variable), "w");
    fprintf(file, "%ld", number);
    fclose(file);
}
NANOLIZE_TEST(quick) { }
// It leaves a process running and never ends itself.
NANOLIZE_TEST(hangs) {
    pid_t left = fork();
    if (left == 0) { sleep(300); _exit(0); }
    say("LEFT_PID", (long) left);
    say("CASE_PID", (long) getpid());
    for (;;) { }
}
"""
# The first case leaves a process running and returns; the second moves out of its own group of processes (into
# the runner's) and never ends. Both write down which processes they are.
LEAVES = HEAD + """#include <cstdio>
#include <cstdlib>
#include <unistd.h>
static void say(const char *variable, long number) {
    FILE *file = fopen(getenv(variable), "w");
    fprintf(file, "%ld", number);
    fclose(file);
}
NANOLIZE_TEST(leaves) {
    pid_t left = fork();
    if (left == 0) { sleep(300); _exit(0); }
    say("LEFT_PID", (long) left);
}
NANOLIZE_TEST(moves_away) {
    setpgid(0, getpgid(getppid()));  // into the runner's own group: its case's group is then empty
    say("CASE_PID", (long) getpid());
    for (;;) { }
}
"""
# Every case writes down the word it is told with, which it finds in its own memory (the stated limit).
WORDS = HEAD + """#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static bool word_at(const char *at) {
    for (int index = 0; index < 32; index++)
        if (!isdigit((unsigned char) at[index]) && !(at[index] >= 'a' && at[index] <= 'f')) return false;
    return at[32] == 0;
}
static void note() {
    char word[33] = "", line[512];
    FILE *maps = fopen("/proc/self/maps", "r");
    while (!word[0] && fgets(line, sizeof line, maps)) {
        unsigned long from, to;
        char mode[8];
        if (sscanf(line, "%lx-%lx %7s", &from, &to, mode) != 3 || mode[0] != 'r' || mode[1] != 'w' || strstr(line, "[v")) continue;
        for (const char *at = (const char *) from; at + 33 <= (const char *) to && !word[0]; at++)
            if (at != word && word_at(at)) memcpy(word, at, 32);
    }
    fclose(maps);
    FILE *file = fopen(getenv("WORDS"), "a");
    fprintf(file, "%s\\n", word);
    fclose(file);
}
NANOLIZE_TEST(first) { note(); }
NANOLIZE_TEST(second) { note(); }
NANOLIZE_TEST(third) { note(); }
"""
PACED = HEAD + """#include <cstdio>
#include <cstdlib>
#include <unistd.h>
NANOLIZE_TEST(quick) { }
NANOLIZE_TEST(sleeps) {
    fclose(fopen(getenv("STARTED"), "w"));
    usleep(1500000);
}
NANOLIZE_TEST(hangs) { for (;;) { } }
"""
ODD_TEXT = HEAD + """#include <stdexcept>
NANOLIZE_TEST(passes) { NANOLIZE_CHECK(other(1) == 3000); }
NANOLIZE_TEST(no_character_of_xml) { throw std::runtime_error("no \\xef\\xbf\\xbf character and \\xef\\xbf\\xbe of XML <&> \\x01"); }
NANOLIZE_TEST(passes_too) { }
"""
# What a scenario prints and returns, with what the recorder looks for lying across the 64 KiB pieces it reads.
LONG_TEXTS = HEAD + """#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>
static std::string long_text(size_t size) {
    char here[4096];
    std::string text, root = getcwd(here, sizeof here), tmp = getenv("NANOLIZE_TMP");
    text.append(65530, 'x');
    text += " at 0x7f3a5c0012b0 and a register at 0x10 ";   // an address across the first piece's end
    text.append(2 * 65536 - 1 - text.size(), 'y');
    text += "\\xc3\\xa9";                                      // a character across the second
    text.append(3 * 65536 - 3 - text.size(), 'z');
    text += root + "/made and " + tmp + "/kept";              // the tree's path across the third
    text.append(4 * 65536 - 1 - text.size(), 'w');
    text += "\\xff\\xe2\\x82";                                  // bytes that are no text across the fourth
    text.append(5 * 65536 - 2 - text.size(), 'v');
    text += " at 0x";                                         // the start of an address, and its digits in the next piece
    text += "7f3a5c0012b0";
    // Lines of an odd length, so that in a text of many of them every one of these lies across the end of some
    // piece, at every place it can be cut: a character of two bytes, an address, the tree's path.
    std::string line = " \\xc3\\xa9 object at 0x7f3a5c0012b0 in " + root + "/f\\n";
    if (line.size() % 2 == 0) line = "_" + line;
    while (text.size() < size) text += line;
    return text;
}
NANOLIZE_SCENARIO(prints_much) { std::string text = long_text(5 * 1024 * 1024); fwrite(text.data(), 1, text.size(), stdout); return "printed"; }
NANOLIZE_SCENARIO(returns_much) { return long_text(12 * 1024 * 1024); }
NANOLIZE_SCENARIO(raises_much) { throw std::runtime_error(std::string(12 * 1024 * 1024, 'm')); }
NANOLIZE_SCENARIO(short_text) { fprintf(stderr, "object at 0x7f3a5c0012b0\\n"); return "short"; }
"""
EMPTY = HEAD + "".join("NANOLIZE_TEST(empty_%d) { }\n" % number for number in range(200))
SCENARIOS = HEAD + """#include <cstdio>
NANOLIZE_SCENARIO(prints) { printf("printed\\n"); return "returned"; }
"""
BENCHES = HEAD + "NANOLIZE_BENCH(same) { volatile int sum = other(1); (void) sum; }\nNANOLIZE_BENCH(one) { }\n"
BENCHES_AGAIN = HEAD + "NANOLIZE_BENCH(same) { }\nNANOLIZE_BENCH(two) { }\n"


def _gone(pid, seconds=10):
    """Whether the process ``pid`` is gone within ``seconds`` (one that has ended and waits to be taken away is)."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        try:
            os.kill(pid, 0)
            with open("/proc/%d/stat" % pid) as stream:
                if stream.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        except OSError:
            pass
        time.sleep(0.05)
    return False


def _end(*pids):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, TypeError):
            pass


@unittest.skipUnless(COMPILERS, "needs a C and a C++ compiler")
class RunnerTests(unittest.TestCase):
    """One toy tree for the class; a test that needs another library builds a tree of its own."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="nanolize-compiled-runner-")
        cls.tree = _tree(cls.directory, {
            "designed/test_descriptors.cpp": DESCRIPTORS, "designed/test_never_ends.cpp": NEVER_ENDS,
            "designed/test_leaves.cpp": LEAVES, "designed/test_words.cpp": WORDS,
            "designed/test_paced.cpp": PACED, "designed/test_odd_text.cpp": ODD_TEXT, "designed/test_empty.cpp": EMPTY,
            "designed/scenario_long.cpp": LONG_TEXTS, "designed/scenario_plain.cpp": SCENARIOS,
            "designed/bench_same.cpp": BENCHES, "designed/bench_same_again.cpp": BENCHES_AGAIN,
            "designed/bench_toy.cpp": BENCH, "designed/test_toy.cpp": TEST})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def program(self, kind, files, tree=None):
        tree = tree or self.tree
        built = cpp.build(tree, SHELL, kind, files, tree / ".nanolize-compiled" / "cpp")
        self.assertEqual(built["status"], "built", built["log_tail"])
        return built["program"]

    def run_program(self, program, name, tree=None, env=None, timeout=120, **options):
        report = Path(self.directory) / name
        ran = common.execute(compiled.program_argv(program, report, **options), cwd=str(tree or self.tree),
                             env={**os.environ, **(env or {})}, timeout=timeout)
        return ran, report

    def cases(self, report, tree=None):
        read = compiled.read("test", report, root=tree or self.tree)
        self.assertEqual(read["case_evidence"], "available", read)
        return {case.partition("::test_")[2]: status for case, status in read["case_status"].items()}

    def fresh(self, name, more):
        return _tree(Path(self.directory) / name, {"designed/bench_toy.cpp": BENCH, "designed/test_toy.cpp": TEST, **more})

    # What the code under test tells the runner.

    def test_what_is_told_without_the_cases_word_is_no_record(self):
        tree = self.fresh("tells-returned", {"lib/plain.cpp": TELLS_RETURNED})
        ran, report = self.run_program(self.program("test", ["designed/test_toy.cpp"], tree), "tells-returned.xml", tree)
        # plain() ended the two cases that enter it. It said "returned" for them, and they did not return.
        self.assertEqual(ran["exit_code"], 1)
        statuses = self.cases(report, tree)
        self.assertEqual({name: status for name, status in statuses.items() if status != "passed"},
                         {"plain_counts": "failed", "wrong": "failed"})
        failure = {case.get("name"): case.find("failure") for case in ElementTree.parse(report).getroot()}["test_plain_counts"]
        self.assertEqual((failure.get("type"), failure.get("message")), ("exit", "status 0"))

    def test_the_pipe_of_a_case_is_none_of_the_first_sixty_descriptors(self):
        ran, report = self.run_program(self.program("test", ["designed/test_descriptors.cpp"]), "descriptors.xml")
        self.assertEqual((ran["exit_code"], self.cases(report)), (0, {"no_pipe_among_the_first_descriptors": "passed"}), ran)

    def test_a_benchmarks_times_are_the_runners_own_numbers(self):
        tree = self.fresh("tells-times", {"lib/kernel.c": TELLS_TIMES})
        program = self.program("benchmark", ["designed/bench_toy.cpp"], tree)
        for name, calls in (("bench_kernel", 6), ("bench_kernel", None)):
            with self.subTest(calls=calls):
                # kernel() tells times in the form the record has now (the file's 150 rows are an even number);
                # it has not the case's word.
                ran, report = self.run_program(program, "tells-times.json", tree, only=[name], calls={name: calls} if calls else None)
                read = performance.read(report)
                self.assertEqual((ran["exit_code"], read["loaded"], read["complete"]), (1, True, True))
                self.assertEqual(read["cases"], {name: {"name": name, "error": {"type": "status_0", "importing": False}}})

    @unittest.skipUnless(os.path.exists("/proc/self/maps"), "reads the process's memory through /proc")
    def test_what_is_told_with_the_word_is_still_read_as_the_numbers_of_a_run(self):
        # The stated limit: code that reads the case's word out of the process's memory tells a record in the
        # right form. What it tells is still held to what a run of the function gives.
        tree = self.fresh("tells-with-the-word", {"lib/kernel.c": TELLS_WITH_THE_WORD})
        program = self.program("benchmark", ["designed/bench_toy.cpp"], tree)
        six = "".join("1e-09 1e-09\n" for _ in range(6))
        for forged in ('timed\n\n, "calls": 6, "seconds": [1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], "processor_seconds": '
                       '[1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], "first_seconds": 1e-9',      # text for the report, as it once was taken
                       "timed\n\ncalls 5\nfirst 1e-09\n" + six[:60],                       # fewer calls than the verifier named
                       "timed\n\ncalls 6\nfirst 1e-09\n" + six + "1e-09 1e-09\n",          # more lines than calls
                       "timed\n\ncalls 6\nfirst 1e-09\n" + six[:60] + "-1e-09 1e-09\n",    # a time below nothing
                       "timed\n\ncalls 6\nfirst nan\n" + six,
                       "timed\n\ncalls 6\nfirst 1e999\n" + six,                          # a number no clock gives
                       "timed\n\ncalls 6\nfirst +1e-09\n" + six,                         # a sign in front
                       "timed\n\ncalls 6\nfirst  1e-09\n" + six,                         # a blank in front
                       "timed\n\ncalls 6\nfirst 1e-09\n" + six[:60] + "1e-09  1e-09\n",
                       "timed\n\ncalls 6\nfirst -0\n" + six,
                       "timed\n\ncalls 6\nfirst 1e-09\n" + six[:60] + "inf 1e-09\n",
                       "timed\n\ncalls 6\nfirst 1e-09\n" + six + '"}, {"name": "bench_other"',
                       "timed\n\ncalls 2000\nfirst 1e-09\n" + six,
                       "too_slow\n\n7.5"):                                                   # no limit of a call was given
            with self.subTest(forged=forged[:40]):
                ran, report = self.run_program(program, "forged.json", tree, env={"FORGED": forged}, only=["bench_kernel"],
                                               calls={"bench_kernel": 6})
                read = performance.read(report)
                self.assertEqual((ran["exit_code"], read["loaded"], read["complete"]), (1, True, True), report.read_text())
                self.assertEqual(read["cases"], {"bench_kernel": {"name": "bench_kernel", "error": {
                    "type": "invalid_record", "importing": False}}})
        # The same code with numbers that a run could give is what the limit is: this record is taken.
        ran, report = self.run_program(program, "forged.json", tree, env={"FORGED": "timed\n\ncalls 6\nfirst 1e-09\n" + six},
                                       only=["bench_kernel"], calls={"bench_kernel": 6})
        self.assertEqual((ran["exit_code"], performance.read(report)["cases"]["bench_kernel"]["seconds"]), (0, [1e-09] * 6))

    def test_nothing_of_the_tree_runs_in_the_runner_after_its_last_report(self):
        tree = self.fresh("rewrites-at-exit", {"lib/counter.cpp": REWRITES_AT_EXIT})
        ran, report = self.run_program(self.program("test", ["designed/test_toy.cpp"], tree), "rewrites.xml", tree)
        # counted() is wrong and counter_ready is 0; the function for the program's end would have taken the
        # three failures out of the report and left with 0.
        self.assertEqual(ran["exit_code"], 1)
        self.assertEqual({name for name, status in self.cases(report, tree).items() if status == "failed"},
                         {"counter_counts", "counter_was_made_ready", "wrong"})
        self.assertEqual(ElementTree.parse(report).getroot().get("failures"), "3")
        self.assertIn("test_wrong failed", ran["stdout"])  # what the runner printed is written before it leaves

    # A runner that is ended, a case without end.

    @unittest.skipUnless(os.uname().sysname == "Linux", "a process is told to die with its parent on Linux")
    def test_a_case_dies_with_its_runner(self):
        program = self.program("test", ["designed/test_never_ends.cpp"])
        case, left = Path(self.directory) / "dies-case", Path(self.directory) / "dies-left"
        runner = subprocess.Popen(compiled.program_argv(program, Path(self.directory) / "dies.xml", case="test_hangs"), cwd=self.tree,
                                  env={**os.environ, "CASE_PID": str(case), "LEFT_PID": str(left)}, stdout=subprocess.DEVNULL)
        pids = []
        try:
            until = time.monotonic() + 30
            while not (case.exists() and case.read_text()) and time.monotonic() < until:
                time.sleep(0.05)
            pids = [int(case.read_text()), int(left.read_text())]
            runner.kill()   # as a run whose time is over is ended: the runner alone, at once
            runner.wait(30)
            self.assertTrue(_gone(pids[0]), "the case's process outlived its runner")
        finally:
            runner.kill()
            _end(*pids)

    def test_a_case_whose_time_is_over_is_ended_with_what_it_left_running(self):
        program = self.program("test", ["designed/test_never_ends.cpp"])
        case, left = Path(self.directory) / "over-case", Path(self.directory) / "over-left"
        pids = []
        try:
            started = time.monotonic()
            ran, report = self.run_program(program, "over.xml", env={"CASE_PID": str(case), "LEFT_PID": str(left)}, case_seconds=1)
            pids = [int(case.read_text()), int(left.read_text())]
            self.assertEqual((ran["exit_code"], self.cases(report)), (1, {"quick": "passed", "hangs": "failed"}))
            self.assertLess(time.monotonic() - started, 60)
            failure = {item.get("name"): item.find("failure") for item in ElementTree.parse(report).getroot()}["test_hangs"]
            self.assertEqual((failure.get("type"), failure.get("message")), ("timeout", "took longer than 1 seconds"))
            self.assertTrue(_gone(pids[0]) and _gone(pids[1]), "the case, or what it left running, outlived its time")
        finally:
            _end(*pids)

    def test_what_a_case_left_running_and_a_case_that_moved_away_are_ended_by_the_runner_itself(self):
        # The program is started as it is, without the sweep that ends a whole session behind it: what is gone
        # when it has ended was ended by the runner.
        program = self.program("test", ["designed/test_leaves.cpp"])
        case, left, report = (Path(self.directory) / name for name in ("leaves-case", "leaves-left", "leaves.xml"))
        pids = []
        try:
            ran = subprocess.run(compiled.program_argv(program, report, case_seconds=1), cwd=self.tree, timeout=25,
                                 env={**os.environ, "CASE_PID": str(case), "LEFT_PID": str(left)}, stdout=subprocess.DEVNULL)
            pids = [int(left.read_text()), int(case.read_text())]
            self.assertEqual((ran.returncode, self.cases(report)), (1, {"leaves": "passed", "moves_away": "failed"}))
            self.assertTrue(_gone(pids[0], 2), "what a case that returned left running outlived the case")
            self.assertTrue(_gone(pids[1], 2), "a case that left its group of processes outlived its time")
        except subprocess.TimeoutExpired:
            self.fail("the run did not end: a case that left its group of processes was not ended when its time was over")
        finally:
            _end(*[int(path.read_text()) for path in (left, case) if path.exists() and path.read_text()])

    @unittest.skipUnless(os.path.exists("/proc/self/maps"), "reads the process's memory through /proc")
    def test_every_case_of_every_run_has_a_word_of_its_own(self):
        program = self.program("test", ["designed/test_words.cpp"])
        words = Path(self.directory) / "words.txt"
        for _ in range(2):
            ran, report = self.run_program(program, "words.xml", env={"WORDS": str(words)})
            self.assertEqual((ran["exit_code"], set(self.cases(report).values())), (0, {"passed"}), ran)
        told = words.read_text().split()
        self.assertEqual((len(told), len(set(told)), [word for word in told if not re.fullmatch("[0-9a-f]{32}", word)]), (6, 6, []), told)

    def test_the_report_is_written_about_once_a_second_and_a_run_that_is_stopped_leaves_what_it_reached(self):
        program = self.program("test", ["designed/test_paced.cpp"])
        report, started = Path(self.directory) / "paced.xml", Path(self.directory) / "paced-started"
        runner = subprocess.Popen(compiled.program_argv(program, report), cwd=self.tree, env={**os.environ, "STARTED": str(started)},
                                  stdout=subprocess.DEVNULL)
        try:
            until = time.monotonic() + 30
            while not started.exists() and time.monotonic() < until:
                time.sleep(0.01)
            # The first case has ended and the second runs: the report is not written again for every case.
            self.assertNotIn("test_quick", report.read_text())
            while "test_sleeps" not in report.read_text() and time.monotonic() < until:
                time.sleep(0.05)
            # The second case ended a second and a half later, the third never ends: the report holds the two.
            self.assertEqual(self.cases(report), {"quick": "passed", "sleeps": "passed"})
        finally:
            runner.kill()
            runner.wait(30)

    def test_two_hundred_empty_cases_take_no_time_to_speak_of(self):
        program = self.program("test", ["designed/test_empty.cpp"])
        started = time.monotonic()
        ran, report = self.run_program(program, "empty.xml")
        taken = time.monotonic() - started
        self.assertEqual((ran["exit_code"], len(self.cases(report))), (0, 200))
        self.assertLess(taken, 3.0)  # 23 ms a case when the runner paused after each: 4.6 s and more

    # Texts.

    def test_a_text_that_xml_cannot_hold_does_not_make_the_report_unreadable(self):
        ran, report = self.run_program(self.program("test", ["designed/test_odd_text.cpp"]), "odd.xml")
        self.assertEqual(ran["exit_code"], 1)
        self.assertEqual(self.cases(report), {"passes": "passed", "no_character_of_xml": "failed", "passes_too": "passed"})
        failure = {item.get("name"): item.find("failure") for item in ElementTree.parse(report).getroot()}["test_no_character_of_xml"]
        self.assertEqual(failure.get("message"), "std::runtime_error: no \\uffff character and \\ufffe of XML <&> \\x01")

    def test_a_scenarios_text_of_any_length_is_recorded_by_the_length_and_digest_of_the_whole(self):
        import re
        ran, report = self.run_program(self.program("scenario", ["designed/scenario_long.cpp"]), "long.json")
        self.assertEqual((ran["exit_code"], ran["stderr"]), (0, ""))
        observed = {item["name"]: item["observed"] for item in json.loads(report.read_text(encoding="utf-8"))["cases"]}

        def expected(size):
            text = "x" * 65530 + " at 0x7f3a5c0012b0 and a register at 0x10 "
            text += "y" * (2 * 65536 - 1 - len(text)) + "\xe9"
            raw = text.encode() + b"z" * (3 * 65536 - 3 - len(text.encode())) + b"<root>/made and <tmp>/kept"
            # The paths were longer than their names: what follows them lies where it lay in the bytes the case wrote.
            written = 3 * 65536 - 3 + len(str(self.tree) + "/made and ") + self.tmp_length + len("/kept")
            raw += b"w" * (4 * 65536 - 1 - written) + b"\xff\xe2\x82"
            raw += b"v" * (5 * 65536 - 2 - (4 * 65536 - 1 + 3)) + b" at 0x7f3a5c0012b0"
            written = 5 * 65536 - 2 + len(" at 0x7f3a5c0012b0")
            long = len(" \xe9 object at 0x7f3a5c0012b0 in ".encode()) + len(str(self.tree)) + len("/f\n")
            line = ("_" if long % 2 == 0 else "") + " \xe9 object at 0x7f3a5c0012b0 in <root>/f\n"
            # As many lines as bring the text the case wrote to its size (a line there holds the tree's path).
            raw += line.encode() * -(-(size - written) // (long + (long % 2 == 0)))
            text = raw.decode("utf-8", "backslashreplace")
            return scenario_runner.bounded(re.sub(r"(?<= at )0x[0-9a-fA-F]{6,}", "0x...", text))

        # The case's own directory is under TMPDIR with a name of this length (nanolize-case- and six characters).
        self.tmp_length = len(os.environ.get("TMPDIR") or "/tmp") + len("/nanolize-case-XXXXXX")
        printed, returned = expected(5 * 1024 * 1024), expected(12 * 1024 * 1024)
        self.assertEqual(observed["scenario_prints_much"], {"returned": "printed", "stdout": printed, "stderr": "", "warnings": []})
        self.assertEqual(observed["scenario_returns_much"], {"returned": returned, "stdout": "", "stderr": "", "warnings": []})
        self.assertGreater(returned["length"], 1024 * 1024)   # characters of the whole text (its paths are names there)
        self.assertEqual(observed["scenario_short_text"], {"returned": "short", "stdout": "", "stderr": "object at 0x...\n", "warnings": []})
        # What a case tells the runner through the pipe is kept up to a bound, however much it tells.
        raised = observed["scenario_raises_much"]["raised"]
        self.assertEqual((raised["type"], raised["message"]["start"][:24]), ("exception", "std::runtime_error: mmmm"))
        self.assertTrue(8 * 1024 * 1024 - 100 <= raised["message"]["length"] <= 8 * 1024 * 1024 + 100, raised["message"]["length"])
        self.assertEqual(set(compiled.read("scenario", report, file="f")["case_status"].values()), {"passed"})
        self.assertLess(report.stat().st_size, 1024 * 1024)

    # A machine without a place, lists of cases.

    def test_without_a_place_for_temporary_files_the_run_ends_and_says_so(self):
        nowhere = {"TMPDIR": str(Path(self.directory) / "not-there")}
        for kind, file in (("scenario", "designed/scenario_plain.cpp"), ("test", "designed/test_odd_text.cpp")):
            with self.subTest(kind=kind):
                ran, report = self.run_program(self.program(kind, [file]), "nowhere-" + kind, env=nowhere)
                # An error of the machine: no case is recorded as one that printed nothing, or that passed.
                self.assertEqual(ran["exit_code"], 2)
                self.assertRegex(ran["stderr"], r"nanolize runner: no temporary (directory|file) can be made in \S*not-there")
                self.assertNotIn("scenario_prints", report.read_text())
                self.assertNotIn("test_passes", report.read_text())
        # A place for a directory and none for a file (no descriptor is left for the third): the same end.
        program = self.program("scenario", ["designed/scenario_plain.cpp"])
        few = subprocess.run(["/bin/sh", "-c", 'ulimit -n 5; exec "$@"', "sh", *compiled.program_argv(program, Path(self.directory) / "few.json")],
                             cwd=self.tree, capture_output=True, text=True, timeout=120)
        self.assertEqual(few.returncode, 2, few)
        self.assertRegex(few.stderr, r"nanolize runner: no temporary file can be made in ")
        self.assertEqual(json.loads((Path(self.directory) / "few.json").read_text())["cases"], [])
        # A benchmark needs no such place.
        ran, report = self.run_program(self.program("benchmark", ["designed/bench_same.cpp"]), "nowhere.json", env=nowhere, only=["bench_one"])
        self.assertEqual((ran["exit_code"], list(performance.read(report)["cases"])), (0, ["bench_one"]))

    def test_an_empty_list_of_cases_runs_none_and_no_list_runs_every_case(self):
        program = self.program("test", ["designed/test_odd_text.cpp"])
        ran, report = self.run_program(program, "none.xml", only=[])
        self.assertEqual((ran["exit_code"], ran["stdout"], ElementTree.parse(report).getroot().get("tests")), (0, "", "0"))
        ran, report = self.run_program(program, "every.xml")
        self.assertEqual((ran["exit_code"], len(self.cases(report))), (1, 3))
        ran, report = self.run_program(program, "one.xml", only=["test_passes_too"])
        self.assertEqual((ran["exit_code"], self.cases(report)), (0, {"passes_too": "passed"}))
        scenario = self.program("scenario", ["designed/scenario_plain.cpp"])
        ran, report = self.run_program(scenario, "none.json", only=[])
        self.assertEqual((ran["exit_code"], json.loads(report.read_text())["cases"]), (0, []))

    def test_a_case_that_dies_by_a_signal_leaves_no_file_in_the_tree(self):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        try:
            pattern = Path("/proc/sys/kernel/core_pattern").read_text().strip()
        except OSError:
            pattern = "|"
        if hard == 0 or pattern.startswith(("|", "/")):
            self.skipTest("this machine writes no core file into the working directory of a process that died")
        # Core files on, as far as this process may switch them on: what it starts has the limit from it.
        resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))
        self.addCleanup(resource.setrlimit, resource.RLIMIT_CORE, (soft, hard))
        tree = self.fresh("dies", {"designed/test_dies.cpp": HEAD + (
            "#include <cstdlib>\nNANOLIZE_TEST(aborts) { abort(); }\n"
            "NANOLIZE_TEST(reads_nothing) { volatile int *none = 0; NANOLIZE_CHECK(*none == 1); }\nNANOLIZE_TEST(returns) { }\n")})
        program = self.program("test", ["designed/test_dies.cpp"], tree)

        def files():
            return sorted(str(path.relative_to(tree)) for path in tree.rglob("*") if ".nanolize-compiled" not in path.parts)

        before = files()
        # Started as a job starts it: the program itself, in the tree, by no function of the toolkit.
        report = Path(self.directory) / "dies.xml"
        ran = subprocess.run([program, "--report", str(report)], cwd=tree, capture_output=True, timeout=120)
        self.assertEqual(ran.returncode, 1)
        self.assertEqual(self.cases(report, tree), {"aborts": "failed", "reads_nothing": "failed", "returns": "passed"})
        self.assertEqual(files(), before)
        # And what the toolkit starts itself: a program that dies by a signal leaves its directory as it was.
        with tempfile.TemporaryDirectory() as directory:
            ran = common.execute(["/bin/sh", "-c", "kill -SEGV $$"], cwd=directory)
            self.assertEqual((ran["status"], os.listdir(directory)), ("failed", []))

    def test_a_case_registered_twice_is_run_once_and_the_run_fails(self):
        program = self.program("benchmark", ["designed/bench_same.cpp", "designed/bench_same_again.cpp"])
        ran, report = self.run_program(program, "twice.json", calls={"bench_same": 5, "bench_one": 5, "bench_two": 5})
        read = performance.read(report)
        self.assertEqual((ran["exit_code"], read["complete"], sorted(read["cases"])), (1, True, ["bench_one", "bench_same", "bench_two"]))
        self.assertIn("bench_same is registered twice; the second is not run", ran["stderr"])


if __name__ == "__main__":
    unittest.main()
