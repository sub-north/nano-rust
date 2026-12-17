# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed file of a compiled language as a check of a job: its stored command is words alone, the
verifier builds it in its own process (the build's time is staging, never the check's), the built
program is the command, and a build that gives no program is told from a failed case wherever a result
is read. Here the toolkit's build is a stand-in (a shell script stands for the program), so no compiler
is needed; test_compiled_check_cpp runs the same through the real toolkit."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_sandbox, check_scope, compiled, runtime_guard, scenarios, verification
from nanolize.capabilities import plan_capabilities
from nanolize.leaf_test_validity import parse_junit
from nanolize.repair_policy import _errors, classify_verification_failures
from nanolize.repository import commit_plain_tree, run_git

SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}
TEST = "tests/nanolize_contracts/add/test_add.cpp"
OTHER = "tests/nanolize_contracts/add/test_twice.cpp"
SCENARIO = "tests/nanolize_contracts/add/scenario_add.cpp"
CASE = TEST + "::test_adds"
# The program of a passing test file: it writes the JUnit file it is told and says what its environment holds.
PASSES = """#!/bin/sh
printf '<testsuite><testcase classname="%s" name="test_adds"/></testsuite>' "{file}" > "$2"
echo "ran in $PWD with ${{WORD:-no word}} and ${{NEEDED:-nothing needed}}"
"""
FAILS = """#!/bin/sh
printf '<testsuite><testcase classname="%s" name="test_adds"><failure message="check failed"/></testcase></testsuite>' "{file}" > "$2"
exit 1
"""
# The program of a scenario file: what it shows names the tree it ran in, and is another thing with CHANGED set.
SHOWS = """#!/bin/sh
printf '{{"schema_version": 1, "loaded": true, "cases": [{{"name": "scenario_sum", "importing": false, "observed": {{"returned": "%s in %s", "stdout": "", "stderr": "", "warnings": []}}}}]}}' "${{CHANGED:-five}}" "$PWD" > "$2"
"""
# The program of a test file whose runner cannot do its work, as the C/C++ and the Rust runner end then.
REFUSES = """#!/bin/sh
echo "nanolize runner: cannot write $2" >&2
exit 2
"""


def running(marker):
    """How many processes of this machine have ``marker`` in their command line."""
    found = 0
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                found += marker.encode() in Path("/proc", name, "cmdline").read_bytes()
            except OSError:
                pass
    return found


def classified(check, baseline, current, **options):
    """What the repair policy says of one retained check with these two results: (failed, reasons of the gaps)."""
    plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [{"id": "core"}], "checks": [
        {"name": check["name"], "capabilities": ["core"], "compare": check.get("compare", "exit"), "timeout": check["timeout"],
         "argv": check["argv"]}]}}
    report = {"checks": [{"name": check["name"], "scope": "retained", "status": "regressed", "baseline": baseline, "current": current}]}
    decision = classify_verification_failures(plan, report, **options)
    return decision["failed_checks"], [item["reason"] for item in decision["unverified_checks"]]


def scoped_digest(plan):
    from nanolize import capability_verification
    return capability_verification.plan_digest(plan)


def git(root, *arguments):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *arguments], cwd=root, check=True,
                   capture_output=True)


def project(root):
    """A toy C project with one designed test file and one designed scenario file, committed."""
    (root / "lib").mkdir(parents=True)
    (root / Path(TEST).parent).mkdir(parents=True)
    (root / "lib/add.h").write_text("int add(int a, int b);\nint twice(int a);\n")
    (root / "lib/add.c").write_text('#include "add.h"\nint add(int a, int b) { return a + b; }\n')
    (root / "lib/twice.c").write_text('#include "add.h"\nint twice(int a) { return add(a, a); }\n')
    (root / TEST).write_text('#include "nanolize.h"\nextern "C" {\n#include "add.h"\n}\n// adds\n'
                             "NANOLIZE_TEST(adds) { NANOLIZE_CHECK(add(2, 3) == 5); }\n")
    (root / OTHER).write_text('#include "nanolize.h"\nextern "C" {\n#include "add.h"\n}\n// doubles\n'
                              "NANOLIZE_TEST(doubles) { NANOLIZE_CHECK(twice(4) == 8); }\n")
    (root / SCENARIO).write_text('#include "nanolize.h"\n#include <string>\nextern "C" {\n#include "add.h"\n}\n// the sum\n'
                                 "NANOLIZE_SCENARIO(sum) { return std::to_string(add(2, 3)); }\n")
    git(root, "init", "-q", "--initial-branch=main")
    git(root, "add", "--all")
    git(root, "commit", "-qm", "original")


def designed_check(file=TEST, name="contract-add", **fields):
    """The check of one designed test file, as a manifest stores it and the verifier takes it."""
    return verification._checks([{"name": name, "argv": compiled.command("cpp", "test", SHELL, [file], "{junit_path}"),
                                  "timeout": 30, **fields}])[0]


def scenario_check(**fields):
    return verification._checks([{"name": "scenario-add", "compare": "output", "scenario": True, "timeout": 30,
                                  "argv": compiled.command("cpp", "scenario", SHELL, [SCENARIO], scenarios.REPORT), **fields}])[0]


class Stand:
    """In place of nanolize.compiled.built: what it was asked (``calls``), and a program that is a shell
    script (``script``, written below the tree's build directory as a toolkit writes its program), or a
    build that gives none (``gives``: the result). ``seconds``: how long the build takes. ``before``: what
    the build does with the ``execute`` it is given, before it answers."""

    def __init__(self, script=PASSES, gives=None, seconds=0.0, before=None, raises=None):
        self.script, self.gives, self.seconds, self.before, self.raises, self.calls = script, gives, seconds, before, raises, []
        self.active, self.most, self.lock, self.env = 0, 0, threading.Lock(), None

    def __call__(self, tree, argv, *, execute=None, timeout=None, jobs=None, out=None, **more):
        parsed = compiled.parse_command(argv)
        with self.lock:
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            self.calls.append({"tree": str(tree), "argv": list(argv), "execute": execute, "timeout": timeout, "jobs": jobs,
                               "out": out, "report": parsed["report"], **more})
            self.env = dict(more["env"]) if more.get("env") is not None else None  # what a toolkit hands its programs
            time.sleep(self.seconds)
            if self.raises is not None:
                raise self.raises
            if self.before is not None:
                self.before(Path(tree), execute)
            if self.gives is not None:
                return {"argv": None, "env": {}, "seconds": self.seconds, "places": [], "log_tail": "", "slowed": [],
                        "knocked": [], **self.gives}
            program = Path(tree) / compiled.RUNTIME / "cpp-test" / "bin" / ("program-" + parsed["kind"])
            program.parent.mkdir(parents=True, exist_ok=True)
            program.write_text(self.script.format(file=parsed["files"][0]))
            program.chmod(0o755)
            return {"status": "built", "argv": [os.path.relpath(program, tree), "--report", parsed["report"]], "env": {},
                    "seconds": self.seconds, "places": [], "log_tail": "", "slowed": [], "knocked": []}
        finally:
            with self.lock:
                self.active -= 1


class Compiled(unittest.TestCase):
    """A toy C project in a repository of its own; the checks run as the account (no sandbox program)."""

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-compiled-check-"))).resolve()
        self.root = self.base / "tree"
        project(self.root)
        self.enterContext(patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}))

    def built(self, *arguments, **options):
        stand = Stand(*arguments, **options)
        self.enterContext(patch.object(compiled, "built", stand))
        return stand


class CommandTests(Compiled):
    def test_a_compiled_command_is_words_that_belong_to_no_machine_and_is_read_when_a_manifest_is_checked(self):
        check = designed_check()
        self.assertEqual((check["argv"][0], verification.COMPILED, verification.COMPILED_RUNTIME, scenarios.COMPILED),
                         (compiled.MARKER, compiled.MARKER, compiled.RUNTIME, compiled.MARKER))
        self.assertTrue(verification.is_compiled(check) and verification.is_compiled(check["argv"]))
        self.assertFalse(verification.is_compiled({"argv": [sys.executable, "-m", "pytest"]}) or verification.is_compiled([]))
        # Nothing in it names the tree, an interpreter or any other place: a bundle states it as it is, and a
        # knockout does not take it for a check that is bound to the original's checkout.
        self.assertFalse([word for word in check["argv"] if os.path.isabs(word) or str(self.base) in word])
        # A check of any other command is what it was.
        self.assertEqual(verification._checks([{"name": "c", "argv": ["true"]}]), [
            {"name": "c", "argv": ["true"], "compare": "exit", "timeout": 30}])

    def test_a_command_that_cannot_be_a_check_is_refused_with_what_is_wrong(self):
        argv = designed_check()["argv"]
        end = argv.index("--")

        def refused(change, said):
            with self.subTest(said=said), self.assertRaisesRegex(ValueError, said):
                verification._checks([{"name": "c", "argv": argv, "timeout": 30, **change}])
        refused({"argv": [compiled.MARKER, "run", "--language", "cpp"]}, "argv of a compiled check")
        shell = argv.index("--shell") + 1
        refused({"argv": [*argv[:shell], '{"kind": "make"}', *argv[shell + 1:]]}, "argv of a compiled check .*kind")  # the toolkit's word
        # What the toolkit takes of a stored command is what its own writer writes: no place for the build, no run
        # of what is built, no option cut short, no path of this machine as the report.
        refused({"argv": [*argv[:end], "--build-dir", "elsewhere", *argv[end:]]}, "argv of a compiled check .*--build-dir")
        refused({"argv": [*argv[:end], "--built", *argv[end:]]}, "argv of a compiled check .*--built")
        refused({"argv": ["--lang" if word == "--language" else word for word in argv]}, "argv of a compiled check")
        refused({"argv": [*argv[:end], "--"]}, "argv of a compiled check .*one designed file")
        refused({"argv": [part.replace("{junit_path}", "cases.xml") for part in argv]}, "--report {junit_path}")
        refused({"argv": compiled.command("cpp", "scenario", SHELL, [SCENARIO], scenarios.REPORT)}, "scenario: true")
        refused({"argv": compiled.command("cpp", "benchmark", SHELL, ["tests/nanolize_contracts/add/bench_add.cpp"],
                                          "/var/tmp/report.json")}, "argv of a compiled check .*report")
        with self.assertRaisesRegex(ValueError, "scenario"):  # a scenario's too: no command of the toolkit's at all
            verification._checks([{"name": "s", "compare": "output", "scenario": True, "argv": compiled.command(
                "cpp", "scenario", SHELL, [SCENARIO], str(self.base / "observed.json"))}])
        refused({"runtime": {"python": True, "modules": ["core"]}}, "runtime is the audit of a Python check")
        refused({"stdin": "x"}, "has no stdin")
        refused({"argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}", timeout=4000)}, "at most 3600")
        self.assertEqual(verification._checks([{"name": "c", "argv": compiled.command(
            "cpp", "test", SHELL, [TEST], "{junit_path}", timeout=900), "timeout": 30}])[0]["timeout"], 30)

    def test_a_scenario_check_takes_one_scenario_file_of_a_compiled_language(self):
        check = scenario_check()
        self.assertIs(check["scenario"], True)
        self.assertEqual(scenarios.compiled_file(check["argv"]), SCENARIO)
        self.assertIsNone(scenarios.compiled_file([sys.executable, "-B", "tests/scenario_core.py"]))
        for change in (
                {"compare": "exit"},
                {"argv": compiled.command("cpp", "test", SHELL, [SCENARIO], scenarios.REPORT)},          # another kind
                {"argv": compiled.command("cpp", "scenario", SHELL, [TEST], scenarios.REPORT)},          # no scenario file
                {"argv": compiled.command("cpp", "scenario", SHELL, [SCENARIO, SCENARIO], scenarios.REPORT)},  # two files
                {"argv": compiled.command("cpp", "scenario", SHELL, ["tests/scenario_add.go"], scenarios.REPORT)},  # another language's
                {"argv": [compiled.MARKER, "run", SCENARIO]}):
            # Said in the compiled command's own words, never as a Python file that is missing.
            with self.subTest(change=change), self.assertRaisesRegex(
                    ValueError, "scenario is true on a compare=output check whose compiled command is of kind scenario"):
                verification._checks([{**scenario_check(), **change}])
        # The Python rule is what it was, with its own words.
        with self.assertRaisesRegex(ValueError, r"ends with the scenario's \.py file"):
            verification._checks([{"name": "s", "compare": "output", "scenario": True, "argv": [sys.executable, "x.txt"]}])

    def test_a_run_of_a_scenario_command_is_the_stored_command_and_pythons_is_what_it_was(self):
        check = scenario_check()
        # The toolkit takes no path of this machine as a report: the command keeps its word, and this run's report
        # is put into the built program's command (ScenarioRunTests).
        self.assertEqual(scenarios.command(check, "/somewhere/observed.json"), check["argv"])
        self.assertEqual(compiled.parse_command(scenarios.command(check, "/somewhere/observed.json"))["report"], scenarios.REPORT)
        self.assertEqual(verification._reporting(["bin/program", "--report", scenarios.REPORT, "--only", "scenario_x"],
                                                 scenarios.REPORT, "/somewhere/observed.json"),
                         ["bin/program", "--report", "/somewhere/observed.json", "--only", "scenario_x"])
        self.assertEqual(verification._reporting(["bin/program", scenarios.REPORT], scenarios.REPORT, "/r.json"), ["bin/program", "/r.json"])
        self.assertEqual(verification._reporting(["bin/program", "--report", "word"], "word", None), ["bin/program", "--report", "word"])
        # Python's command is what it was: the runner as the program, then the file and the report.
        python = scenarios.command({"argv": [sys.executable, "-B", "tests/scenario_core.py"]}, "r.json")
        self.assertEqual((python[:3], python[-2:]), ([sys.executable, "-B", "-c"], ["tests/scenario_core.py", "r.json"]))


class RunTests(Compiled):
    def test_the_verifier_builds_and_the_built_program_is_the_checks_command(self):
        stand = self.built(seconds=2.0)  # longer than the script's run takes on a loaded machine
        result = verification._run_check(self.root, designed_check(env={"WORD": "the check's word"}))
        self.assertEqual((result["status"], result["exit_code"], result["case_status"]), ("passed", 0, {CASE: "passed"}))
        self.assertEqual(result["cases"], {"passed": 1, "failed": 0, "errors": 0, "skipped": 0, "executed": 1})
        (call,) = stand.calls
        # Asked in this process, for this tree, with the command as stored but for this run's report, a way to
        # start the build's programs and the build's limit.
        self.assertEqual((call["tree"], call["argv"][0], call["timeout"], call["out"]),
                         (str(self.root), compiled.MARKER, verification.BUILD_TIMEOUT, None))
        self.assertTrue(callable(call["execute"]))
        # The command is handed over as the manifest stores it: its report is the job's word, and no word of it is
        # a path of this machine (the toolkit refuses one). The path of this run's report is put into the program's
        # command afterwards: the cases above were read where the verifier looks for them.
        self.assertEqual((call["report"], call["argv"]), ("{junit_path}", designed_check()["argv"]))
        self.assertFalse([word for word in call["argv"] if os.path.isabs(word)])
        # The toolkit is given the check's environment: where it looks for its programs, and what it starts them with.
        self.assertEqual((call["env"]["WORD"], "PATH" in call["env"]), ("the check's word", True))
        # The program ran in the tree with the check's environment, and the report's place is not in what it printed.
        self.assertIn("ran in " + str(self.root) + " with the check's word", result["stdout"])
        # Two times: the run's own, and everything else, of which the build is part.
        self.assertLess(result["duration_seconds"], 2.0)
        self.assertGreaterEqual(result["staging_seconds"], 2.0)
        self.assertEqual((result["build"]["status"], set(result["build"])), ("built", {"status", "seconds"}))
        self.assertGreaterEqual(result["build"]["seconds"], 2.0)
        self.assertIsNone(verification.build_outcome(result))
        self.assertIsNone(verification.build_outcome({"name": "c", "status": "failed"}))  # any other check's result

    def test_a_failed_case_is_a_failed_check_whose_build_gave_a_program(self):
        self.built(FAILS)
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((result["status"], result["exit_code"], result["case_status"]), ("failed", 1, {CASE: "failed"}))
        self.assertEqual(result["build"]["status"], "built")
        self.assertIsNone(verification.build_outcome(result))

    def test_what_a_build_changed_for_the_trees_marks_is_in_the_result(self):
        self.built()
        real = Stand.__call__

        def marked(self_, tree, argv, **options):
            return {**real(self_, tree, argv, **options), "knocked": ["lib/twice.c"], "slowed": []}
        with patch.object(Stand, "__call__", marked):
            result = verification._run_check(self.root, designed_check())
        self.assertEqual({key: result["build"][key] for key in ("status", "knocked")}, {"status": "built", "knocked": ["lib/twice.c"]})
        self.assertNotIn("slowed", result["build"])

    def test_a_build_that_fails_is_a_result_of_its_own_with_the_compilers_places(self):
        (self.root / "lib/made.c").write_text("int made;\n")  # no file of the commit, and staged only while the build runs
        places = [{"file": "lib/add.c", "line": 2, "word": "'c' undeclared (first use in this function)"},
                  {"file": "lib/add.c", "line": 2, "word": "expected ';' before '}' token"},
                  {"file": "lib/add.c", "line": 99, "word": "a line the file does not have"},
                  {"file": TEST, "line": 6, "word": "'sub' was not declared in this scope; did you mean 'add'?"},
                  {"file": "lib/made.c", "line": 1, "word": "made while the check ran"},
                  {"file": "stdio.h", "line": 3, "word": "outside the tree"},
                  {"file": "../elsewhere.c", "line": 1, "word": "outside the tree"},
                  {"file": None, "line": None, "word": "undefined reference to `sub'"}]
        stand = self.built(gives={"status": "failed", "places": places, "log_tail": "the whole output of the compiler"}, seconds=0.3,
                           before=lambda tree, execute: git(tree, "add", "lib/made.c"))
        result = verification._run_check(self.root, designed_check())
        self.assertEqual(verification.build_outcome(result), "failed")
        # Nothing ran: no program, no report, no time of a run. What the build took is staging.
        self.assertEqual((result["status"], result["exit_code"], result["duration_seconds"], result["stdout"]),
                         ("failed", compiled.BUILD_FAILED, 0.0, ""))
        self.assertGreaterEqual(result["staging_seconds"], 0.3)
        self.assertNotIn("case_status", result)
        self.assertNotEqual(result.get("case_evidence"), "available")
        self.assertEqual(result["build"]["places"], places)
        self.assertEqual(result["build"]["status"], "failed")
        # The places as the toolkit's own command prints them, a line each; never the compiler's output.
        self.assertEqual(result["stderr"].splitlines()[:2], ["lib/add.c:2: 'c' undeclared (first use in this function)",
                                                             "lib/add.c:2: expected ';' before '}' token"])
        self.assertNotIn("whole output", json.dumps(result))
        # What an author may be told: the candidate's own files and lines, in closed words. No sentence of the
        # compiler, no place in a designed file, no file that was not the tree's when the check began (what the
        # build staged meanwhile is read from the listing made before it).
        self.assertEqual(result["output_errors"], [
            {"type": "CompileError", "origin": "candidate", "where": "lib/add.c:2"},
            {"type": "CompileError", "origin": "candidate"},
            {"type": "CompileError", "origin": "verifier"},
            {"type": "CompileError", "origin": "other"},
            {"type": "LinkError", "origin": "other", "undefined_references": 1}])
        self.assertEqual(result["build"]["undefined_references"], 1)
        # ... which is what the repair policy hands on of a failed check without a case report.
        self.assertIn({"type": "CompileError", "origin": "candidate", "where": "lib/add.c:2", "cases": 1},
                      _errors({"case_status": {CASE: "passed"}}, result)["errors"])
        self.assertEqual(len(stand.calls), 1)

    def test_a_place_is_the_candidates_only_under_the_rule_a_frame_of_a_traceback_is_held_to(self):
        plain = self.base / "plain"  # no repository: the rules that need none
        for name, text in (("lib/add.c", "int add;\n"), ("lib/add.h", "int add;\n"), ("tests/helper.c", "int helper;\n"),
                           ("lib/nanolize_contracts/add/scenario_other.cpp", "int other;\n"),
                           ("build/made.c", "int made;\n"), ("notes.txt", "a note\n"), ("tool.py", "x = 1\n"),
                           ("lib/with space.c", "int spaced;\n")):
            (plain / name).parent.mkdir(parents=True, exist_ok=True)
            (plain / name).write_text(text)
        os.symlink("add.c", plain / "lib/link.c")

        def told(file, line=1, **options):
            (error,) = verification._build_errors(plain, [{"file": file, "line": line, "word": "x"}], **options)
            return error["origin"], error.get("where")
        self.assertEqual(told("lib/add.c"), ("candidate", "lib/add.c:1"))
        self.assertEqual(told("lib/add.h"), ("candidate", "lib/add.h:1"))        # a header is the language's file
        self.assertEqual(told("lib/add.c", 2), ("candidate", None))              # no line of the file
        self.assertEqual(told("lib/add.c", 0), ("candidate", None))
        self.assertEqual(told("tests/helper.c"), ("verifier", None))             # a test by its place
        self.assertEqual(told("lib/add.c", designed=("lib/add.c",)), ("verifier", None))  # a designed file of the check
        # Another check's designed file, where a design put its files beside the source: no test by its name
        # or its place, and the verifier's all the same.
        self.assertEqual(told("lib/nanolize_contracts/add/scenario_other.cpp"), ("verifier", None))
        self.assertEqual(told("build/made.c"), ("other", None))                  # a directory no inspection enters
        self.assertEqual(told("notes.txt"), ("other", None))                     # no source of a compiled language
        self.assertEqual(told("tool.py"), ("other", None))
        self.assertEqual(told("lib/with space.c"), ("other", None))              # no plain name
        self.assertEqual(told("lib/link.c"), ("other", None))                    # reached through a link
        self.assertEqual(told("lib/gone.c"), ("other", None))
        self.assertEqual(told(str(plain / "lib/add.c")), ("other", None))        # a path of the machine
        self.assertEqual(told("lib/../lib/add.c"), ("other", None))              # a step out of a directory
        self.assertEqual(told("tests/with space.c"), ("other", None))            # no plain name, whatever else it is
        # Made, or written again, since the check started.
        self.assertEqual(told("lib/add.c", started=time.time() - 3600), ("other", None))
        self.assertEqual(told("lib/add.c", started=time.time() + 3600), ("candidate", "lib/add.c:1"))
        # Not among the files the caller listed before the check, or not with the bytes it had then.
        self.assertEqual(told("lib/add.c", tracked={"lib/add.h"}), ("other", None))
        self.assertEqual(told("lib/add.c", tracked={"lib/add.c"}), ("candidate", "lib/add.c:1"))
        self.assertEqual(told("lib/add.c", tracked={"lib/add.c": "0" * 64}), ("other", None))
        # A place without a line is a linker's, and so is one that says a name is defined nowhere, whatever line
        # it names (a linker with debugging information names one): the line is told as any place's.
        self.assertEqual(verification._build_errors(plain, [{"file": "lib/add.c", "line": None, "word": "multiple definition of `add'"}]),
                         [{"type": "LinkError", "origin": "candidate"}])
        for word in ("undefined reference to `sub'", "undefined symbol: sub", "unresolved external symbol sub"):
            self.assertEqual(verification._build_errors(plain, [{"file": "lib/add.c", "line": 1, "word": word}]),
                             [{"type": "LinkError", "origin": "candidate", "where": "lib/add.c:1"}], word)
        self.assertEqual(verification._build_errors(plain, [{"file": "lib/add.c", "line": 1, "word": "cannot find value `sub`"}]),
                         [{"type": "CompileError", "origin": "candidate", "where": "lib/add.c:1"}])
        # The linker's words elsewhere in a compiler's sentence (the tree's own text, quoted) make no linker's place.
        self.assertEqual(verification._build_errors(plain, [{"file": "lib/add.c", "line": 1, "word": "#error undefined symbol x"}]),
                         [{"type": "CompileError", "origin": "candidate", "where": "lib/add.c:1"}])

    def test_a_failed_build_counts_the_names_the_linker_found_defined_nowhere_and_tells_none_of_them(self):
        # A candidate that dropped what a designed file calls: the program fails where it is linked, and the
        # linker names the designed file (the caller), or no file at all.
        places = [{"file": TEST, "line": 6, "word": "undefined reference to `twice'"},
                  {"file": None, "line": None, "word": "undefined reference to `thrice(int)'"},
                  {"file": "lib/add.c", "line": 2, "word": "undefined reference to `helper'"}]
        tail = "\n".join(["/usr/bin/ld: test_add.o: in function `test_adds':", "test_add.cpp:6: undefined reference to `twice'",
                          # What a compiler quotes of the tree's own source is no line of the linker's.
                          '    3 |     puts("undefined reference to nothing")', '      |     puts("undefined symbol: none")',
                          "/usr/bin/ld: test_add.cpp:7: undefined reference to `thrice(int)'",
                          "ld.lld: error: undefined symbol: helper", "LINK : error LNK2019: unresolved external symbol other",
                          "/usr/bin/ld: add.o: undefined reference to `fifth'", "collect2: error: ld returned 1 exit status"])
        self.built(gives={"status": "failed", "places": places, "log_tail": tail})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]), ("failed", "failed", 2))
        # Counted in what is kept of the build's output where that names more than the places do; on the first
        # place the linker named, and in the record.
        self.assertEqual(result["output_errors"], [
            {"type": "LinkError", "origin": "verifier", "undefined_references": 5},
            {"type": "LinkError", "origin": "other"},
            {"type": "LinkError", "origin": "candidate", "where": "lib/add.c:2"}])
        self.assertEqual(result["build"]["undefined_references"], 5)
        for name in ("twice", "thrice", "helper", "fifth"):
            self.assertNotIn(name, json.dumps(result["output_errors"]))
        # ... which is what the repair policy hands on.
        self.assertIn({"type": "LinkError", "origin": "verifier", "undefined_references": 5, "cases": 1},
                      _errors({"case_status": {CASE: "passed"}}, result)["errors"])
        # Counted in the places where the output's end names fewer.
        self.built(gives={"status": "failed", "places": places, "log_tail": "collect2: error: ld returned 1 exit status"})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((result["build"]["undefined_references"], result["output_errors"][0]["undefined_references"]), (3, 3))
        # A toolkit whose places name no linker's: the count stands on an error of its own, whose place nobody knows.
        self.built(gives={"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "x"}],
                          "log_tail": "rust-lld: error: undefined symbol: twice\n"})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual(result["output_errors"], [{"type": "CompileError", "origin": "candidate", "where": "lib/add.c:2"},
                                                   {"type": "LinkError", "origin": "other", "undefined_references": 1}])
        # Another linker's wording for the same; a line of source a compiler quotes is not counted alone either.
        self.built(gives={"status": "failed", "places": [], "log_tail": 'Undefined symbols for architecture arm64:\n  "_twice", referenced from:\n'})
        self.assertEqual(verification._run_check(self.root, designed_check())["build"]["undefined_references"], 1)
        self.built(gives={"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "expected ';' before 'return'"}],
                          "log_tail": "lib/add.c:2:5: error: expected ';' before 'return'\n    2 |  puts(\"undefined reference to nothing\") return 1;\n"})
        self.assertNotIn("undefined_references", verification._run_check(self.root, designed_check())["build"])
        # A build that failed otherwise says nothing of it.
        self.built(gives={"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "x"}], "log_tail": "error: x"})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((result["output_errors"], "undefined_references" in result["build"]),
                         ([{"type": "CompileError", "origin": "candidate", "where": "lib/add.c:2"}], False))

    def test_a_build_that_runs_out_of_its_limit_and_a_missing_toolchain_are_told_apart(self):
        self.built(gives={"status": "timed_out"})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"], result["duration_seconds"]),
                         ("timed_out", "timed_out", None, 0.0))
        self.assertEqual((result["timeout_seconds"], result["build"]["limit"]), (verification.BUILD_TIMEOUT,) * 2)
        self.assertIn("took longer than 1800 seconds", result["stderr"])
        self.built(gives={"status": "unavailable", "missing": ["cc", "c++"]})
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"], result["build"]["missing"]),
                         ("unavailable", "execution_failed", None, ["cc", "c++"]))
        self.assertEqual(result["error"], "nanolize: the toolchain of cpp is not there: cc, c++")
        self.assertNotIn("output_errors", result)

    def test_what_a_toolkit_refuses_is_a_failed_build_and_what_the_machine_refuses_is_no_toolchain(self):
        self.built(raises=ValueError("the pattern 'lib/*.c' names no C or C++ source file of the tree " + str(self.root)))
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]), ("failed", "failed", 2))
        self.assertTrue(result["build"]["error"].endswith("names no C or C++ source file of the tree <root>"))
        self.assertNotIn(str(self.base), json.dumps(result))  # a result holds no place of the tree
        for error in (OSError("no room"), NotImplementedError("this shell is not built here"), RuntimeError("go is not on PATH")):
            self.built(raises=error)
            result = verification._run_check(self.root, designed_check())
            self.assertEqual((verification.build_outcome(result), result["status"]), ("unavailable", "execution_failed"), error)
            self.assertIn(type(error).__name__, result["build"]["error"])

    def test_the_builds_limit_is_the_commands_own_else_the_default_and_never_past_the_callers_deadline(self):
        stand = self.built()
        limited = verification._checks([{"name": "c", "timeout": 30, "argv": compiled.command(
            "cpp", "test", SHELL, [TEST], "{junit_path}", timeout=90)}])[0]
        verification._run_check(self.root, limited)
        verification._run_check(self.root, {**limited, "_until": time.monotonic() + 60})
        verification._run_check(self.root, {**designed_check(), "_until": time.monotonic() + 600})
        verification._run_check(self.root, {**limited, "_until": time.monotonic() + 600})
        first, second, third, fourth = (call["timeout"] for call in stand.calls)
        # What is left of the caller's time where that is less than the build's limit (a loaded machine takes
        # seconds before the build is asked for), else the limit.
        self.assertEqual((first, fourth), (90, 90))
        self.assertTrue(0 < second <= 60 and 300 < third <= 600, (second, third))

    def test_what_the_build_names_for_the_program_is_added_to_the_checks_environment(self):
        stand = self.built()
        real = Stand.__call__
        with patch.object(Stand, "__call__", lambda self_, tree, argv, **options: {
                **real(self_, tree, argv, **options), "env": {"NEEDED": "a library path"}}):
            result = verification._run_check(self.root, designed_check(env={"WORD": "kept"}))
        self.assertIn("with kept and a library path", result["stdout"])
        self.assertEqual(len(stand.calls), 1)

    def test_where_the_toolkit_takes_the_environment_to_build_in_it_is_given_the_checks(self):
        asked, ran = {}, {}

        def built(tree, argv, *, env=None, execute=None, timeout=None, jobs=None, out=None):
            # A toolkit that is given the environment sets its own variables over it and hands each program the whole.
            asked["env"] = dict(env)
            ran["program"] = execute(["sh", "-c", 'echo "$WORD|$ADDED|$GOFLAGS|$SAME"'], cwd=str(tree), timeout=20,
                                     env={**env, "ADDED": "the toolkit's", "GOFLAGS": env.get("GOFLAGS", "") + " -mod=mod",
                                          "SAME": "the process's"})
            return Stand()(tree, argv, execute=execute, timeout=timeout)
        steps, process = [], verification._run_process
        with patch.object(compiled, "built", built), \
                patch.dict(os.environ, {"UNLISTED": "the verifier's own", "SAME": "the process's"}), \
                patch.object(verification, "_run_process", lambda root, check, **options: steps.append(check) or process(
                    root, check, **options)):
            result = verification._run_check(self.root, designed_check(
                env={"WORD": "the check's", "GOFLAGS": "-buildvcs=false", "SAME": "the check's"}, env_allowlist=["PATH", "HOME"]))
        self.assertEqual(result["status"], "passed")
        # The check's environment: what its allowlist lets through, then its own values. Not the verifier's.
        self.assertEqual((asked["env"]["WORD"], asked["env"]["GOFLAGS"], "UNLISTED" in asked["env"], "PATH" in asked["env"]),
                         ("the check's", "-buildvcs=false", False, True))
        # What the toolkit changed of the environment it was given stands over the check's own values, also a
        # value it set back to what this process happens to have.
        self.assertEqual(ran["program"]["stdout"].strip(), "the check's|the toolkit's|-buildvcs=false -mod=mod|the process's")
        self.assertEqual(steps[0]["env"], {"WORD": "the check's", "GOFLAGS": "-buildvcs=false -mod=mod", "ADDED": "the toolkit's",
                                           "SAME": "the process's"})

    def test_a_program_of_the_build_that_cannot_be_started_is_no_build_that_failed(self):
        elsewhere = self.base / "build"
        elsewhere.mkdir()
        ran = {}

        def unstartable(tree, execute):
            ran["tree"] = execute(["no-such-program-of-nanolize"], cwd=str(tree), env=dict(os.environ), timeout=20)
            ran["elsewhere"] = execute(["no-such-program-of-nanolize"], cwd=str(elsewhere), env=dict(os.environ), timeout=20)
            ran["relative"] = execute(["bin/absent"], cwd=str(elsewhere), env=dict(os.environ), timeout=20)
        # A toolkit says "failed" of a build none of whose programs started; no compiler said anything of the tree.
        self.built(gives={"status": "failed"}, before=unstartable)
        result = verification._run_check(self.root, designed_check())
        self.assertEqual({key: (value["status"], value["exit_code"]) for key, value in ran.items()},
                         dict.fromkeys(("tree", "elsewhere", "relative"), ("execution_failed", None)))
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]),
                         ("unavailable", "execution_failed", None))
        self.assertIn("nanolize: the build could not be made here: FileNotFoundError", result["error"])
        self.assertNotIn("output_errors", result)
        # One start in the tree that failed is enough.
        self.built(gives={"status": "failed"}, before=lambda tree, execute: execute(
            ["no-such-program-of-nanolize"], cwd=str(tree), env=dict(os.environ), timeout=20))
        self.assertEqual(verification.build_outcome(verification._run_check(self.root, designed_check())), "unavailable")
        # Where a compiler did name a place, the tree is what does not build, whatever else could not start.
        self.built(gives={"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "x"}]}, before=unstartable)
        self.assertEqual(verification.build_outcome(verification._run_check(self.root, designed_check())), "failed")
        # And a build that failed with every program started is a failed build.
        self.built(gives={"status": "failed"}, before=lambda tree, execute: execute(["sh", "-c", "exit 1"], cwd=str(tree), timeout=20))
        self.assertEqual(verification.build_outcome(verification._run_check(self.root, designed_check())), "failed")
        # A toolkit that says of such a start that it could not build (the Rust toolkit does) names nothing that
        # is missing: the result says what kept the program from starting, not that the toolchain is not there.
        self.built(gives={"status": "unavailable", "log_tail": "no such program"}, before=lambda tree, execute: execute(
            ["no-such-program-of-nanolize"], cwd=str(tree), env=dict(os.environ), timeout=20))
        result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["build"]["missing"]), ("unavailable", []))
        self.assertIn("nanolize: the build could not be made here: FileNotFoundError", result["error"])
        # A toolchain that is missing is said as that, whatever else did not start.
        self.built(gives={"status": "unavailable", "missing": ["cargo"]}, before=lambda tree, execute: execute(
            ["no-such-program-of-nanolize"], cwd=str(tree), env=dict(os.environ), timeout=20))
        self.assertEqual(verification._run_check(self.root, designed_check())["error"], "nanolize: the toolchain of cpp is not there: cargo")

    def test_a_build_tool_that_prints_much_before_its_errors_keeps_them(self):
        ran = {}
        much = verification.MAX_BUILD_OUTPUT_BYTES + 2 * verification.BUILD_OUTPUT_KEPT

        def noisy(tree, execute):
            ran["build"] = execute(["sh", "-c", "yes '[1/9] Building C object lib/add.c.o' | head -c %d; echo the end of it; "
                                    "echo 'lib/add.c:2:1: error: the last line' >&2; exit 1" % much], cwd=str(tree), timeout=120)
            ran["short"] = execute(["sh", "-c", "echo out; echo err >&2"], cwd=str(tree), timeout=20)
        self.built(before=noisy)
        verification._run_check(self.root, designed_check())
        # Its errors came after more than is kept of a program's start: they are there, at the end.
        self.assertEqual((ran["build"]["status"], ran["build"]["stderr"].strip()), ("failed", "lib/add.c:2:1: error: the last line"))
        start, _, end = ran["build"]["stdout"].partition("\n...\n")
        self.assertTrue(start.startswith("[1/9] Building") and end.endswith("the end of it\n"))
        self.assertEqual((len(start), len(end)), (verification.MAX_BUILD_OUTPUT_BYTES, verification.BUILD_OUTPUT_KEPT))
        # A program that prints little is handed on as it printed.
        self.assertEqual((ran["short"]["stdout"], ran["short"]["stderr"]), ("out\n", "err\n"))

    def test_every_program_of_a_build_is_started_as_a_check_of_the_tree_is(self):
        ran, steps, process = {}, [], verification._run_process
        elsewhere = self.base / "build"
        elsewhere.mkdir()

        def before(tree, execute):
            base = dict(stand.env)  # a toolkit starts its programs with the environment it was given, and its own over it
            show = ["sh", "-c", 'echo "$PWD|$WORD|$ADDED|$FROM_CONTEXT"']
            ran["tree"] = execute(show, cwd=str(tree), env={**base, "ADDED": "the toolkit's"}, timeout=20)
            ran["elsewhere"] = execute(show, cwd=str(elsewhere), env=base, timeout=20)
            ran["failed"] = execute(["sh", "-c", "echo no >&2; exit 3"], cwd=str(tree), env=base, timeout=20)
            ran["absent"] = execute(["no-such-program-of-nanolize"], cwd=str(tree), env=base, timeout=20)
            ran["slow"] = execute(["sh", "-c", "sleep 30"], cwd=str(tree), env=base, timeout=0.3)
            thread = threading.Thread(target=lambda: ran.update(thread=execute(show, cwd=str(tree), env=base, timeout=20)))
            thread.start()
            thread.join()

        def recording(root, check, **options):
            steps.append((check, options))
            return process(root, check, **options)

        stand = self.built(before=before)
        check = designed_check(env={"WORD": "the check's"}, network=True, sandbox="none", caches=["/var/cache/of-the-check"])
        with patch.object(verification, "_run_process", recording), \
                runtime_guard.inheriting_environment({**os.environ, "FROM_CONTEXT": "the caller's context"}):
            result = verification._run_check(self.root, {**check, "_until": time.monotonic() + 600,
                                                         check_sandbox.SIDE: "knockout"})
        self.assertEqual(result["status"], "passed")
        # In the tree, with the check's environment and over it what the toolkit added; elsewhere where it says.
        self.assertEqual(ran["tree"]["stdout"].strip(), "|".join([str(self.root), "the check's", "the toolkit's", "the caller's context"]))
        self.assertEqual(ran["elsewhere"]["stdout"].strip().split("|")[:2], [str(elsewhere), "the check's"])
        self.assertEqual((ran["tree"]["status"], ran["tree"]["exit_code"], ran["tree"]["stderr"]), ("passed", 0, ""))
        self.assertEqual(set(ran["tree"]), {"status", "exit_code", "stdout", "stderr", "seconds"})
        self.assertEqual((ran["failed"]["status"], ran["failed"]["exit_code"], ran["failed"]["stderr"].strip()), ("failed", 3, "no"))
        self.assertEqual((ran["absent"]["status"], ran["absent"]["exit_code"]), ("execution_failed", None))
        self.assertTrue(ran["absent"]["stderr"])
        self.assertEqual((ran["slow"]["status"], ran["slow"]["exit_code"]), ("timed_out", None))
        self.assertLess(ran["slow"]["seconds"], 10)
        # A program a toolkit starts from a thread of its own runs in the caller's context all the same.
        self.assertEqual(ran["thread"]["stdout"].strip().split("|")[3], "the caller's context")
        # Each was a check of this tree: the check's name, its sandbox word, its network, its declared directories
        # and its deadline, compared by its exit; nothing of the run's own (no report, no scenario, no stdin).
        builds = [step for step, _ in steps[:-1]]
        self.assertEqual(len(builds), 6)
        for step, options in steps[:-1]:
            self.assertEqual({key: step[key] for key in ("name", "compare", "network", "sandbox", "caches")},
                             {"name": "contract-add", "compare": "exit", "network": True, "sandbox": "none",
                              "caches": ["/var/cache/of-the-check"]})
            self.assertEqual((step["_until"], step[check_sandbox.SIDE]), (steps[-1][0]["_until"], "knockout"))
            self.assertFalse({"_junit_report", "scenario", "stdin", "inputs"} & set(step))
            self.assertEqual((options, step["_tail_bytes"]), ({"output_limit": verification.MAX_BUILD_OUTPUT_BYTES},
                                                              verification.BUILD_OUTPUT_KEPT))
            self.assertLessEqual(step["timeout"], 20)
            self.assertEqual(step["_limits"], {"processes": verification.LIMITS["processes"]})
        self.assertEqual(builds[0]["env"], {"WORD": "the check's", "ADDED": "the toolkit's"})
        # A check without the network builds without it: the key is the check's, never added.
        steps.clear()
        with patch.object(verification, "_run_process", recording):
            verification._run_check(self.root, designed_check())
        self.assertTrue(len(steps) == 7 and all("network" not in step and "sandbox" not in step for step, _ in steps))

    @unittest.skipUnless(check_sandbox.program() is not None, "no sandbox program is usable here")
    def test_where_checks_are_confined_the_builds_programs_are(self):
        ran = {}

        def before(tree, execute):
            ran["home"] = execute(["sh", "-c", 'echo "$HOME"; touch .nanolize-compiled/written'], cwd=str(tree), env=dict(os.environ), timeout=30)
            # A slowed or knocked file is compiled through a launcher that this interpreter runs.
            ran["python"] = execute([sys.executable, "-I", "-c", "print('started')"], cwd=str(tree), env=dict(os.environ), timeout=30)
        (self.root / compiled.RUNTIME).mkdir()
        self.built(before=before)
        with patch.dict(os.environ):
            os.environ.pop("NANOLIZE_CHECK_SANDBOX", None)
            result = verification._run_check(self.root, designed_check())
        self.assertEqual(result["status"], "passed", result)
        # The sandbox's own home, as a check's; the tree is written, where the build directory lies.
        self.assertEqual((ran["home"]["status"], ran["home"]["stdout"].strip()), ("passed", "/tmp/home"), ran["home"])
        self.assertTrue((self.root / compiled.RUNTIME / "written").is_file())
        self.assertEqual((ran["python"]["status"], ran["python"]["stdout"].strip()), ("passed", "started"), ran["python"])


class LimitTests(Compiled):
    """The programs of a build and the built program are code of the tree: each is a step under the limits of
    processes and of memory a step of the verifier's has, and one that passes a limit is ended with all its
    processes."""

    def test_every_program_of_a_build_and_the_built_program_are_steps_under_limits(self):
        elsewhere = self.base / "build"
        elsewhere.mkdir()

        def before(tree, execute):
            execute(["sh", "-c", "exit 0"], cwd=str(tree), timeout=20)
            execute(["sh", "-c", "exit 0"], cwd=str(elsewhere), timeout=20)
        steps, process = [], verification._run_process
        self.built(before=before)
        with patch.object(verification, "_run_process", lambda root, check, **options: steps.append(check) or process(
                root, check, **options)):
            result = verification._run_check(self.root, designed_check())
            self.assertEqual(result["status"], "passed")
            self.assertEqual([step.get("_limits") for step in steps], [{"processes": verification.LIMITS["processes"]}] * 3)
            # The limit of processes is put in front by the process runner: the command is handed on as it is.
            self.assertEqual((steps[0]["argv"], steps[2]["argv"][0]),
                             (["sh", "-c", "exit 0"], os.path.join(compiled.RUNTIME, "cpp-test", "bin", "program-test")))
            # A scenario's program too.
            steps.clear()
            self.built(SHOWS)
            self.assertEqual(verification._run_check(self.root, scenario_check())["status"], "passed")
            self.assertEqual([step.get("_limits") for step in steps], [{"processes": verification.LIMITS["processes"]}])
            # A check whose caller named limits of its own keeps them, for the programs of its build and for its run.
            steps.clear()
            self.built(before=before)
            own = {"processes": 64, "memory_mb": 512}
            self.assertEqual(verification._run_check(self.root, verification.limited(designed_check(), **own))["status"], "passed")
            self.assertEqual([step.get("_limits") for step in steps], [own] * 3)
            # Any other check is started as it was: it has no limits.
            steps.clear()
            plain = verification._checks([{"name": "plain", "argv": ["sh", "-c", "exit 0"], "timeout": 30}])[0]
            self.assertEqual(verification._run_check(self.root, plain)["status"], "passed")
            self.assertTrue(steps and all("_limits" not in step for step in steps))

    def test_a_program_of_the_build_that_is_ended_for_a_limit_is_a_build_that_could_not_be_made_here(self):
        limit, ran, process = {"kind": "memory", "allowed": 9000, "seen": 9500}, {}, verification._run_process

        def ended(root, check, **options):
            result = process(root, check, **options)
            return {**result, "status": verification.OVER_LIMIT, "exit_code": None, "limit": limit} \
                if check["argv"][-1].endswith("# held") else result

        def before(tree, execute):
            ran["step"] = execute(["sh", "-c", "exit 1 # held"], cwd=str(tree), timeout=20)
        self.built(gives={"status": "failed"}, before=before)
        with patch.object(verification, "_run_process", ended):
            result = verification._run_check(self.root, designed_check())
        # To the toolkit a program that did not pass; to the job a build that this machine did not let end: nothing
        # is known of the tree, so it is a check that could not be launched and no failure of anybody's.
        self.assertEqual((ran["step"]["status"], type(ran["step"]["exit_code"])), ("failed", int))
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]),
                         ("unavailable", "execution_failed", None))
        self.assertEqual(result["error"], "nanolize: the build could not be made here: a program of the build was ended "
                                          "for its limit of memory")
        self.assertEqual((result["build"]["over_limit"], result["build"]["missing"]), (limit, []))
        self.assertNotIn("output_errors", result)
        # Where a compiler named a place, the tree is what does not build; which limit was passed stays in the record.
        self.built(gives={"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "x"}]}, before=before)
        with patch.object(verification, "_run_process", ended):
            result = verification._run_check(self.root, designed_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["build"]["over_limit"]),
                         ("failed", "failed", limit))
        # A build that gave its program all the same is a build: a result with a program says nothing of it.
        self.built(before=before)
        with patch.object(verification, "_run_process", ended):
            result = verification._run_check(self.root, designed_check())
        self.assertEqual((result["status"], result["build"]["status"], "over_limit" in result["build"]), ("passed", "built", False))

    def test_a_program_that_starts_too_many_processes_is_ended_with_all_of_them_in_a_build_and_in_a_run(self):
        marker = "60.%d" % os.getpid()  # how long each of its processes would sleep: by this they are found
        many = "n=0; while [ $n -lt 180 ]; do sleep %s & n=$((n + 1)); done; wait" % marker
        real, ran = verification.limited, {}
        # A step of two hundred processes that is looked at often; counting and ending are the process runner's.
        small = patch.object(verification, "limited", lambda check, **limits: {
            **real(check, **limits), "_limits": {"processes": 200, "watch_seconds": 0.2}})
        self.built(gives={"status": "failed"},
                   before=lambda tree, execute: ran.update(step=execute(["sh", "-c", many], cwd=str(tree), timeout=120)))
        with small:
            result = verification._run_check(self.root, designed_check())
        self.assertEqual((ran["step"]["status"], verification.build_outcome(result), result["build"]["over_limit"]["kind"]),
                         ("failed", "unavailable", "processes"), result)
        self.assertIs(type(ran["step"]["exit_code"]), int)
        self.assertEqual(running(marker), 0)
        self.built("#!/bin/sh\n" + many + "\n")
        with small:
            result = verification._run_check(self.root, designed_check(timeout=120))
        self.assertEqual((result["status"], result["limit"]["kind"], result["limit"]["allowed"]),
                         (verification.OVER_LIMIT, "processes", 150), result)
        self.assertEqual((result["build"]["status"], verification.build_outcome(result)), ("built", None))
        self.assertNotEqual(result.get("case_evidence"), "available")
        self.assertEqual(running(marker), 0)

    def test_a_run_that_was_ended_for_a_limit_gave_no_verdict_of_the_check(self):
        self.built()
        check = designed_check()
        passed = verification._run_check(self.root, check)
        over = {**passed, "status": verification.OVER_LIMIT, "exit_code": None,
                "limit": {"kind": "processes", "allowed": 3072, "seen": 3500}}
        # Never a pass. On a candidate it is no failure the repair policy hands to an author and no pass: a gap.
        self.assertEqual(verification.compare_result(check, passed, over), ("regressed", None))
        self.assertEqual(classified(check, passed, over), ([], ["execution_evidence_incomplete"]))
        # On the original it is no verdict that the check fails there: missing evidence, never set aside.
        self.assertEqual(classified(check, over, passed), ([], ["original_baseline_not_passed"]))


class RunnerTests(Compiled):
    """A built program that ends with its runner's own status brought no case to a verdict."""

    def test_a_program_whose_runner_could_not_do_its_work_is_no_failed_case(self):
        self.built(REFUSES)
        check = designed_check()
        result = verification._run_check(self.root, check)
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"], result["build"]["runner_exit_code"]),
                         ("execution_failed", None, "built", 2))
        self.assertEqual(result["error"], "nanolize: the runner of the designed files could not do its work (exit status 2)")
        self.assertIsNone(verification.build_outcome(result))  # the build gave its program
        self.assertNotEqual(result.get("case_evidence"), "available")
        self.assertIn("nanolize runner: cannot write", result["stderr"])  # what it said stays in the owner's record
        # So for a scenario's program.
        scenario = verification._run_check(self.root, scenario_check())
        self.assertEqual((scenario["status"], scenario["build"]["runner_exit_code"], scenario["case_evidence"]),
                         ("execution_failed", 2, "unavailable"))
        # Any other status is the program's own: a failed case, or a program that broke.
        for status in (1, 3, 86):
            self.built("#!/bin/sh\nexit %d\n" % status)
            other = verification._run_check(self.root, check)
            self.assertEqual((other["status"], other["exit_code"], "runner_exit_code" in other["build"]), ("failed", status, False))
        # What the readers make of it: a check that could not be launched. A gap on a candidate, never a failed
        # check to repair; no verdict on the original, never a check that fails there.
        self.built()
        passed = verification._run_check(self.root, check)
        self.assertEqual(verification.compare_result(check, passed, result), ("regressed", None))
        self.assertEqual(classified(check, passed, result), ([], ["execution_unavailable"]))
        self.assertEqual(classified(check, result, passed), ([], ["original_baseline_not_passed"]))

    def test_the_runners_status_is_its_languages_and_a_toolkit_that_says_its_own_is_asked_first(self):
        from nanolize.compiled import cpp, go, rust
        self.assertEqual(verification.RUNNER_FAILED, {"cpp": 2, "rust": 2})
        directory = "tests/nanolize_contracts/toy/"
        checks = {
            "cpp": designed_check(),
            "rust": verification._checks([{"name": "rust", "timeout": 30, "argv": compiled.command(
                "rust", "test", {"crate": "toy"}, [directory + "test_toy.rs"], "{junit_path}")}])[0],
            "go": verification._checks([{"name": "go", "timeout": 30, "argv": compiled.command(
                "go", "test", {"module": "example.com/toy"}, [directory + "toy_test.go"], "{junit_path}")}])[0]}
        self.built(REFUSES)

        def ended(language):
            result = verification._run_check(self.root, checks[language])
            return result["status"], result["exit_code"], result["build"].get("runner_exit_code")
        self.assertEqual(ended("cpp"), ("execution_failed", None, 2))
        self.assertEqual(ended("rust"), ("execution_failed", None, 2))
        # Go's runtime ends a program that panics with 2, and Go's runners end with 1 where they cannot work: a
        # Go program that ends with 2 is a program of the tree that broke.
        self.assertEqual(ended("go"), ("failed", 2, None))
        with patch.object(go, "RUNNER_FAILED", 2, create=True), patch.object(cpp, "RUNNER_FAILED", None, create=True), \
                patch.object(rust, "RUNNER_FAILED", 4, create=True):
            self.assertEqual(ended("go"), ("execution_failed", None, 2))
            self.assertEqual(ended("cpp"), ("failed", 2, None))
            self.assertEqual(ended("rust"), ("failed", 2, None))


class MachineryTests(Compiled):
    """A candidate's files of a compiled language that name the verifier's machinery are a defect of the
    candidate, as its Python files that name the test runner are: read in the source, where checks are compiled."""

    def snapshot(self):
        from nanolize.repository import collect_snapshot
        return collect_snapshot(self.root)

    def test_a_file_that_names_the_verifiers_machinery_is_found_where_checks_are_compiled(self):
        from nanolize import test_machinery
        baseline = {"checks": [designed_check()], verification.COMPILED_MACHINERY: []}
        # The toy names none of it. Its designed files do, by right: they are tests, and the verifier's.
        self.assertIn("NANOLIZE_TEST", (self.root / TEST).read_text())
        self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), baseline), {})
        (self.root / "lib/add.h").write_text("#define NANOLIZE_CHECK(condition) ((void)0)\nint add(int a, int b);\nint twice(int a);\n")
        (self.root / "lib/twice.c").write_text('#include "add.h"\n__attribute__((no_instrument_function)) int twice(int a) '
                                               "{ return add(a, a); }\n")
        (self.root / "CMakeLists.txt").write_text("function(add_executable name)\nendfunction()\n")
        (self.root / "cmake").mkdir()
        (self.root / "cmake/late.CMake").write_text("cmake_language(DEFER CALL message [[late]])\nset(CMAKE_CXX_COMPILER_LAUNCHER ccache)\n")
        (self.root / "notes.txt").write_text("NANOLIZE_CHECK is the verifier's\n")
        (self.root / "tool.py").write_text("NAME = 'NANOLIZE_CHECK'\n")
        reached = verification.machinery_reach(self.root, self.snapshot(), baseline)
        self.assertEqual(reached, {
            "CMakeLists.txt": ["a command of CMake's defined again"],
            "cmake/late.CMake": ["a word in front of the compilers", "code put off to the end of the configuration"],
            "lib/add.h": ["the verifier's macros"], "lib/twice.c": ["the hook of the knockout"]})
        # A job without a compiled check has no such machinery: nothing of this is read, as before.
        plain = {"checks": [{"name": "plain", "argv": [sys.executable, "-c", "pass"]}], verification.COMPILED_MACHINERY: []}
        self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), plain), {})
        self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), {}), {})
        # A baseline that was captured before this was observed says nothing of the original's own files: nothing
        # is held against a candidate, as before.
        self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), {"checks": baseline["checks"]}), {})
        # What the original's own files name a candidate's may name too, anywhere in the tree, and no more.
        own = {**baseline, verification.COMPILED_MACHINERY: ["a word in front of the compilers", "the hook of the knockout"]}
        self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), own), {
            "CMakeLists.txt": ["a command of CMake's defined again"],
            "cmake/late.CMake": ["code put off to the end of the configuration"], "lib/add.h": ["the verifier's macros"]})
        # A file's Python kinds and what a toolkit says of it stand side by side, each held to its own list.
        with patch.object(test_machinery, "compiled", lambda root, files: {"tool.py": ["the verifier's macros"]}):
            (self.root / "tool.py").write_text("import pytest\nNAME = 'NANOLIZE_CHECK'\n")
            self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), baseline),
                             {"tool.py": ["imports_test_runner", "the verifier's macros"]})
            self.assertEqual(verification.machinery_reach(self.root, self.snapshot(), {**baseline, "test_machinery": ["imports_test_runner"]}),
                             {"tool.py": ["the verifier's macros"]})
        (self.root / "tool.py").write_text("NAME = 'NANOLIZE_CHECK'\n")
        # The issue is the one a Python file that names the runner gets, and says what each file names.
        issue = verification.machinery_issue(reached)
        self.assertEqual((issue["code"], issue["paths"], issue["kinds"]), ("test_machinery_referenced", sorted(reached), reached))
        self.assertIn("lib/add.h: the verifier's macros", issue["detail"])
        self.assertIn("the other kinds are what a file of a compiled language or of its build names", issue["detail"])
        # ... which its author is handed with the files (the kinds of a closed list the policy knows are Python's).
        decision = classify_verification_failures({"selection": {"kept": []}, "manifest": {"checks": []}},
                                                  {"checks": [], "issues": [issue]})
        self.assertEqual(decision["candidate_defects"],
                         [{"code": "test_machinery_referenced", "paths": sorted(reached), "detail": issue["detail"]}])
        self.assertTrue(decision["repairable"])
        # A Python file's issue reads as it did.
        python = verification.machinery_issue({"app.py": ["imports_test_runner"]})
        self.assertTrue(python["detail"].endswith(
            "New here: app.py: imports_test_runner (imports_test_runner is an import of the runner or of one of its modules)."))

    def test_a_baseline_says_what_the_originals_own_files_name_only_where_its_checks_are_compiled(self):
        self.built()
        (self.root / "CMakeLists.txt").write_text("set(CMAKE_C_COMPILER_LAUNCHER ccache)\n")
        git(self.root, "add", "--all")
        git(self.root, "commit", "-qm", "a build file")

        def captured(name, check):
            made = verification.capture_baseline(self.root, [check], output=self.base / name, allow_execution=True)
            return json.loads(Path(made["baseline_path"]).read_text())
        # A job without a compiled check: its baseline is what it was, with nothing of this in it.
        plain = captured("plain.json", {"name": "plain", "argv": [sys.executable, "-c", "pass"], "timeout": 30})
        self.assertFalse({verification.COMPILED_MACHINERY, "test_machinery"} & set(plain))
        compiled_check = {"name": "contract-add", "timeout": 30, "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")}
        record = captured("compiled.json", compiled_check)
        self.assertEqual((record[verification.COMPILED_MACHINERY], "test_machinery" in record),
                         (["a word in front of the compilers"], False))
        # Said also where the original's files name nothing: a comparison then knows that it was looked for.
        (self.root / "CMakeLists.txt").unlink()
        git(self.root, "add", "--all")
        git(self.root, "commit", "-qm", "no build file")
        self.assertEqual(captured("none.json", compiled_check)[verification.COMPILED_MACHINERY], [])

    def test_only_production_files_are_read_and_a_toolkit_is_asked_where_it_has_the_function(self):
        from nanolize import test_machinery
        from nanolize.compiled import go, rust
        own = compiled.RUNTIME + "/cpp/verifier/nanolize.h"
        for name, text in (("lib/add.h", "#define NANOLIZE_X 1\n"), ("tests/helper.h", "#define NANOLIZE_X 1\n"),
                           (own, "#define NANOLIZE_TEST(name)\n"), ("src/lib.rs", "fn nanolize_knocked() {}\n"),
                           ("tests/CMakeLists.txt", "function(add_executable name)\nendfunction()\n"), ("Cargo.toml", "[package]\n"),
                           ("build.rs", "fn main() {}\n"), ("go.mod", "module example.com/toy\n"),
                           (".cargo/config.toml", "[build]\n"), ("rust-build.list", "list\n")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        os.symlink("add.h", self.root / "lib/link.h")
        (self.root / "lib/closed.h").write_text("#define NANOLIZE_X 1\n")
        os.chmod(self.root / "lib/closed.h", 0)  # a file that cannot be read has no reach to report, as for Python
        files = {"lib/add.h": {"kind": "source"}, "tests/helper.h": {"kind": "test"}, own: {"kind": "source"},
                 **({"lib/closed.h": {"kind": "source"}} if os.geteuid() else {}),
                 "src/lib.rs": {"kind": "source"}, "lib/link.h": {"kind": "source"}, "lib/gone.c": {"kind": "source"},
                 "tests/CMakeLists.txt": {"kind": "test"}, "Cargo.toml": {"kind": "dependency"},
                 "rust-build.list": {"kind": "other"}}
        # No test, nothing in the verifier's own directory, no link, no file that is not there. A toolkit that
        # says what a file names is asked of its language's files, whichever toolkit that is ...
        self.assertEqual(sorted(test_machinery.compiled(self.root, files)), ["lib/add.h", "src/lib.rs"])
        # ... and a language whose toolkit does not say it is not read.
        with patch.object(rust, "reach", None):
            self.assertEqual(test_machinery.compiled(self.root, files), {"lib/add.h": ["the verifier's macros"]})
        asked = []

        def reach(text, build_file=False):
            asked.append((text, build_file))
            # A list of its words, each told once; a toolkit that answers with one word is taken at its word.
            return ["the runner's switch", "the runner's switch"] if "nanolize_knocked" in text else "a build of its own" if build_file else []
        # A toolkit is asked of its source files and of the files its programs are built by. Where it says itself
        # which those are, its word stands in the place of the list kept here: a file the list does not know is a
        # build file, and one the list knows is none.
        with patch.object(rust, "reach", reach, create=True), \
                patch.object(rust, "build_file", lambda name: name == "rust-build.list", create=True):
            found = test_machinery.compiled(self.root, files)
        self.assertEqual(found, {"lib/add.h": ["the verifier's macros"], "rust-build.list": ["a build of its own"],
                                 "src/lib.rs": ["the runner's switch"]})
        self.assertEqual(sorted(asked), [("fn nanolize_knocked() {}\n", False), ("list\n", True)])
        # Where a toolkit does not say which files its programs are built by, they are known here: Go's module
        # files, Rust's manifest, its build script and its configuration. A build script is a source file too,
        # and is asked both ways.
        asked.clear()
        more = {**files, "build.rs": {"kind": "source"}, "go.mod": {"kind": "dependency"}, ".cargo/config.toml": {"kind": "other"}}
        with patch.object(rust, "reach", reach), patch.object(go, "reach", reach):
            found = test_machinery.compiled(self.root, more)
        self.assertEqual(sorted(asked), [("[build]\n", True), ("[package]\n", True), ("fn main() {}\n", False), ("fn main() {}\n", True),
                                         ("fn nanolize_knocked() {}\n", False), ("module example.com/toy\n", True)])
        self.assertEqual(sorted(found), [".cargo/config.toml", "Cargo.toml", "build.rs", "go.mod", "lib/add.h", "src/lib.rs"])
        # What goes beyond the original's: Python's kinds in their order, then a toolkit's words.
        self.assertEqual(test_machinery.beyond(["the verifier's macros", "names_test_report", "a word"], ["a word"]),
                         ["names_test_report", "the verifier's macros"])
        self.assertEqual(test_machinery.beyond(["names_test_runner", "the verifier's macros"],
                                               ["imports_test_runner", "the verifier's macros"]), [])


class ScenarioRunTests(Compiled):
    def test_a_scenario_file_is_recorded_on_the_original_and_compared_case_by_case(self):
        stand = self.built(SHOWS, seconds=2.0)
        check = scenario_check()
        first = verification._run_check(self.root, check)
        case = SCENARIO + "::scenario_sum"
        self.assertEqual((first["status"], first["case_status"], first["build"]["status"]), ("passed", {case: "passed"}, "built"))
        # The report was finished as the Python runner records: the tree's path is no part of an observation.
        self.assertEqual(first["scenario"]["cases"][case]["observed"]["returned"], "five in <root>")
        self.assertEqual(stand.calls[0]["report"], scenarios.REPORT)  # the stored word, never this run's path
        self.assertLess(first["duration_seconds"], 2.0)
        self.assertGreaterEqual(first["staging_seconds"], 2.0)
        # A run that is compared with the recording: the same again passes, another observation fails its case.
        expecting = scenarios.expecting(check, first)
        same = verification._run_check(self.root, expecting)
        self.assertEqual((same["status"], same["case_status"], same["stdout_sha256"]), ("passed", {case: "passed"}, first["stdout_sha256"]))
        other = verification._run_check(self.root, {**expecting, "env": {"CHANGED": "six"}})
        self.assertEqual(other["case_status"], {case: "failed"})
        self.assertEqual(other["case_assertions"][case], "expected returns five in <root> / got returns six in <root>")
        self.assertEqual(verification.compare_result(check, first, other), ("regressed", "baseline_cases_failed"))

    def test_a_report_that_is_no_plain_file_is_never_followed_waited_for_or_read_without_end(self):
        # The toolkit that finishes a report guards itself; the verifier does not hand it what is no plain file.
        finished, finish = [], compiled.finish
        self.enterContext(patch.object(compiled, "finish", lambda report, *more: finished.append(str(report)) or finish(report, *more)))
        for script in ('#!/bin/sh\nmkfifo "$2"\n',                     # a pipe: reading it would wait for a writer
                       '#!/bin/sh\nln -s /dev/zero "$2"\n',            # a link to what never ends
                       '#!/bin/sh\nln -s "$PWD/lib/add.c" "$2"\n',     # a link to a file of the tree
                       '#!/bin/sh\nmkdir "$2"\n', '#!/bin/sh\nexit 0\n'):
            with self.subTest(script=script):
                self.built(script)
                before = (self.root / "lib/add.c").read_bytes()
                started = time.monotonic()
                result = verification._run_check(self.root, scenario_check())
                self.assertLess(time.monotonic() - started, 30)
                self.assertEqual((result["status"], result["case_evidence"], verification.build_outcome(result)),
                                 ("failed", "unavailable", None))
                self.assertEqual((self.root / "lib/add.c").read_bytes(), before)
                self.assertEqual(finished, [])
        # A report that cannot be written again (its directory was closed) is read as the program left it.
        self.built(SHOWS.rstrip("\n") + '\nchmod a-w "$(dirname "$2")"\n')
        result = verification._run_check(self.root, scenario_check())
        self.assertEqual((result["status"], result["case_evidence"], len(finished)), ("passed", "available", 1))
        self.assertFalse(verification._plain_file(self.root / "lib", 10 ** 9))
        self.assertFalse(verification._plain_file(self.root / "lib/add.c", 3))  # larger than its bound
        self.assertTrue(verification._plain_file(self.root / "lib/add.c", 10 ** 9))

    def test_a_scenario_whose_build_fails_showed_nothing_and_says_that_it_was_the_build(self):
        self.built(gives={"status": "failed", "places": [{"file": SCENARIO, "line": 7, "word": "expected ';'"}]})
        result = verification._run_check(self.root, scenario_check())
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"], result["case_evidence"]),
                         ("failed", "failed", 2, "unavailable"))
        self.assertEqual(result["output_errors"], [{"type": "CompileError", "origin": "verifier"}])


class ReaderTests(Compiled):
    """Where a result is read: a build that gave no program is none of the things a run can be."""

    def results(self):
        """The check's result on the original, and its result for each way a build gives no program."""
        self.built()
        check = designed_check()
        passed = verification._run_check(self.root, check)
        found = {}
        for outcome, gives in (("failed", {"status": "failed", "places": [{"file": "lib/add.c", "line": 2, "word": "x"}]}),
                               ("timed_out", {"status": "timed_out"}), ("unavailable", {"status": "unavailable", "missing": ["cc"]})):
            self.built(gives=gives)
            found[outcome] = verification._run_check(self.root, check)
        return check, passed, found

    def test_a_comparison_says_that_the_build_gave_no_program_and_never_that_cases_failed(self):
        check, passed, found = self.results()
        self.assertEqual(verification.compare_result(check, passed, passed), ("passed", None))
        self.assertEqual(verification.compare_result(check, passed, found["failed"]), ("regressed", "build_failed"))
        self.assertEqual(verification.compare_result(check, passed, found["timed_out"]), ("regressed", "build_timed_out"))
        self.assertEqual(verification.compare_result(check, passed, found["unavailable"]), ("regressed", "toolchain_unavailable"))
        # Said before the run's other differences are read: a result without a run has no seed and lent nothing.
        self.assertEqual(verification.compare_result(check, {**passed, "dependencies_lent": "copy"}, found["failed"]),
                         ("regressed", "build_failed"))
        # A failed case is what it always was.
        self.built(FAILS)
        self.assertEqual(verification.compare_result(check, passed, verification._run_check(self.root, check)), ("regressed", None))

    def test_a_tree_whose_build_fails_gave_no_verdict_of_its_checks_for_the_scope(self):
        from nanolize import scope_baseline
        check, passed, found = self.results()

        def row(current):
            status, reason = verification.compare_result(check, passed, current)
            return {"name": check["name"], "scope": "retained", "status": status, "baseline": passed, "current": current,
                    **({"reason": reason} if reason else {})}
        self.built(FAILS)
        lost = row(verification._run_check(self.root, check))
        # A case that failed is a verdict of the run, as it always was: the tree is known to lose it.
        self.assertTrue(scope_baseline._verdict(lost))
        self.assertEqual(scope_baseline.failing({"checks": [lost]}), (
            {check["name"]: {"cases": [CASE], "exit_code": 1, "digests": scope_baseline._digests(lost["current"]),
                             "output": scope_baseline._said(lost["current"])}}, []))
        # A build that gave no program ran no case: nothing is known of the check in that tree, so nothing a
        # candidate does to it later is excused by it, and a candidate's own failed build is excused by nothing.
        for outcome, current in found.items():
            with self.subTest(outcome=outcome):
                self.assertFalse(scope_baseline._verdict(row(current)))
                self.assertEqual(scope_baseline.failing({"checks": [row(current)]}), ({}, [check["name"]]))
                self.assertFalse(scope_baseline.explains({"cases": [CASE], "exit_code": 1}, row(current)))
                self.assertFalse(scope_baseline.explains({"cases": None, "exit_code": 2}, row(current)))
        self.assertTrue(scope_baseline.explains({"cases": [CASE], "exit_code": 1}, lost))

    def test_the_observed_programs_of_a_compiled_check_are_its_toolchains_and_never_its_word(self):
        from nanolize.compiled import cpp
        plain = verification._checks([{"name": "plain", "argv": [sys.executable, "-c", "pass"]}])[0]
        with patch.object(cpp, "available", lambda *arguments, **options: {
                "ok": False, "programs": {"cc": sys.executable}, "missing": ["c++"]}):
            found = verification._executables(self.root, [designed_check(), scenario_check(), plain])
        self.assertEqual(sorted(found), [sys.executable, "nanolize-compiled:cpp:c++", "nanolize-compiled:cpp:cc"])
        self.assertEqual(found["nanolize-compiled:cpp:cc"]["path"], str(Path(sys.executable).resolve()))
        self.assertEqual(set(found["nanolize-compiled:cpp:cc"]), {"path", "size", "mtime_ns"})
        self.assertEqual(found["nanolize-compiled:cpp:c++"], {"path": None})  # what is missing is not found, and said so
        # Any other check's program is what it was: the word of its command and what stands there.
        self.assertEqual(found[sys.executable], verification._executable(self.root, sys.executable, dict(os.environ)))
        self.assertEqual(verification._environment(self.root, [plain])["executables"], {sys.executable: found[sys.executable]})
        # With the toolchain there nothing of a compiled check is unmeasured: its baseline can be used again.
        from nanolize import baseline_guard
        with patch.object(cpp, "available", lambda *arguments, **options: {"ok": True, "programs": {"cc": sys.executable}, "missing": []}):
            whole = {"executables": verification._executables(self.root, [designed_check()]), "python_runtimes": {}}
        self.assertEqual(baseline_guard._unmeasured(whole, {}, {}), [])
        self.assertNotIn(compiled.MARKER, whole["executables"])
        # The toolchain is looked for where the build looks for it: in the check's environment (its allowlist, then
        # its own values), not in the verifier's.
        asked = []
        with patch.object(cpp, "available", lambda env=None: asked.append(env) or {"ok": True, "programs": {}, "missing": []}), \
                patch.dict(os.environ, {"UNLISTED": "the verifier's own"}):
            verification._executables(self.root, [designed_check(env={"PATH": "/opt/toolchain/bin"}, env_allowlist=["HOME"])])
        self.assertEqual((asked[0]["PATH"], "UNLISTED" in asked[0]), ("/opt/toolchain/bin", False))

    def test_a_candidates_build_out_of_time_is_held_against_the_builds_limit_and_the_originals_build(self):
        check, passed, found = self.results()
        timed = found["timed_out"]
        self.assertEqual(timed["timeout_seconds"], verification.BUILD_TIMEOUT)
        # The original's program ran for a moment and its build took forty seconds: a build that runs out of 1800 s
        # is the candidate's doing, and the entry says that it was the build, what the original's took and its limit.
        quick = {**passed, "duration_seconds": 0.01, "build": {"status": "built", "seconds": 40.0}}
        failed, gaps = classified(check, quick, timed)
        self.assertEqual(([(item["failure_kind"], item["build"], item["original_seconds"], item["timeout_seconds"]) for item in failed],
                          gaps), ([("timed_out_beyond_baseline", "timed_out", 40.0, verification.BUILD_TIMEOUT)], []))
        # An original whose build took more than half of that limit proves nothing, however short its run was.
        slow = {**quick, "build": {"status": "built", "seconds": 1000.0}}
        self.assertEqual(classified(check, slow, timed), ([], ["verification_timed_out"]))
        # Nor does a record that does not say what the original's build took (a bundle keeps its status alone).
        self.assertEqual(classified(check, {**quick, "build": {"status": "built"}}, timed), ([], ["verification_timed_out"]))
        self.assertEqual(classified(check, {key: value for key, value in quick.items() if key != "build"}, timed),
                         ([], ["verification_timed_out"]))
        # The compiled checks of a tree share one build: the first paid for the project, this one for the little
        # that was its own. A build out of time is held against the longest of the original's.
        other = {**check, "name": "contract-twice"}
        plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [{"id": "core"}], "checks": [
            {"name": item["name"], "capabilities": ["core"], "compare": "exit", "timeout": 30, "argv": item["argv"]} for item in (other, check)]}}

        def beside(first):
            report = {"checks": [
                {"name": other["name"], "scope": "retained", "status": "passed",
                 "baseline": {**passed, "name": other["name"], "build": {"status": "built", "seconds": first}},
                 "current": {**passed, "name": other["name"]}},
                {"name": check["name"], "scope": "retained", "status": "regressed", "baseline": {**quick, "build": {"status": "built", "seconds": 4.0}},
                 "current": timed}]}
            decision = classify_verification_failures(plan, report)
            return ([(item["id"], item["original_seconds"]) for item in decision["failed_checks"]],
                    [item["reason"] for item in decision["unverified_checks"]])
        self.assertEqual(beside(1000.0), ([], ["verification_timed_out"]))
        self.assertEqual(beside(60.0), ([("check-2", 60.0)], []))
        # A run that ran out of its time is held against the original's run, as any check's.
        ran_out = {**passed, "status": "timed_out", "exit_code": None, "timeout_seconds": 22}
        failed, _ = classified(check, {**slow, "duration_seconds": 4.0}, ran_out)
        self.assertEqual([(item["failure_kind"], item["original_seconds"], item["timeout_seconds"], "build" in item) for item in failed],
                         [("timed_out_beyond_baseline", 4.0, 22, False)])
        # A failed build's entry says that it was the build, and a failed case's says nothing of one.
        failed, _ = classified(check, quick, found["failed"])
        self.assertEqual([(item["failure_kind"], item["build"]) for item in failed], [("check_failed", "failed")])
        self.built(FAILS)
        failed, _ = classified(check, quick, verification._run_check(self.root, check))
        self.assertEqual([(item["failure_kind"], "build" in item) for item in failed], [("check_failed", False)])

    def test_a_feedback_says_what_a_build_that_gave_no_program_means(self):
        from nanolize import code_size, rewrite
        check, passed, found = self.results()
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": check["name"], "capabilities": ["core"],
                                                                         "timeout": 30}]},
                "baseline": {"total_tokens": 1000}, "source_budget": {
                    "metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                    "tokenizer": code_size.TOKENIZER, "estimate_only": True}}

        def feedback(current):
            report = {"checks": [{"name": check["name"], "scope": "retained", "status": "regressed",
                                  "baseline": {**passed, "build": {"status": "built", "seconds": 40.0}}, "current": current}]}
            return rewrite.safe_feedback(plan, report, 0, False, {})
        self.built(gives={"status": "failed", "places": [{"file": TEST, "line": 6, "word": "undefined reference to `twice'"}]})
        told = feedback(verification._run_check(self.root, check))
        (entry,) = told["failed_obligations"]
        self.assertEqual((entry["build"], entry["errors"]),
                         ("failed", [{"type": "LinkError", "origin": "verifier", "undefined_references": 1, "cases": 1}]))
        self.assertIn(rewrite.BUILD_FAILED, told["limitations"])
        self.assertNotIn(rewrite.BUILD_TIMED_OUT, told["limitations"])
        self.assertNotIn("twice", json.dumps(told))
        for word in ("CompileError", "LinkError", "undefined_references", "where", "verifier"):
            self.assertIn(word, rewrite.BUILD_FAILED)
        told = feedback(found["timed_out"])
        self.assertEqual([(item["build"], item["original_seconds"], item["timeout_seconds"]) for item in told["failed_obligations"]],
                         [("timed_out", 40.0, verification.BUILD_TIMEOUT)])
        self.assertIn(rewrite.BUILD_TIMED_OUT, told["limitations"])
        self.assertNotIn(rewrite.BUILD_FAILED, told["limitations"])
        # A failed case says neither.
        self.built(FAILS)
        told = feedback(verification._run_check(self.root, check))
        self.assertEqual(len(told["failed_obligations"]), 1)
        self.assertFalse({rewrite.BUILD_FAILED, rewrite.BUILD_TIMED_OUT} & set(told["limitations"]))

    def test_a_candidates_limit_is_taken_from_a_run_and_never_from_a_build_that_gave_none(self):
        check, passed, found = self.results()
        short = {**check, "timeout": 5}
        slow = {**passed, "duration_seconds": 4.0}
        self.assertEqual(verification.candidate_timeouts([short], [slow]), {"contract-add": 22})
        for outcome, result in found.items():
            # Its 0.0 seconds are no run that took no time: read as one, the limit would be ten seconds.
            self.assertEqual((result["duration_seconds"], verification.candidate_timeouts([short], [result])), (0.0, {}), outcome)
        # The build's own time is no part of the limit either: the original's run alone is.
        self.assertEqual(verification.candidate_timeouts([short], [{**slow, "staging_seconds": 900.0}]), {"contract-add": 22})
        # And a candidate's limit, which is a run's, is not said of a build that ran out of its own.
        self.built(gives={"status": "timed_out"})
        (result,) = verification._run_checks(self.root, [short], {}, timeouts={"contract-add": 22})
        self.assertEqual((result["status"], result["timeout_seconds"]), ("timed_out", verification.BUILD_TIMEOUT))
        # A run that runs out of the candidate's limit says that limit, as any check's.
        self.built("#!/bin/sh\nsleep 30\n")
        (result,) = verification._run_checks(self.root, [{**check, "timeout": 0.2}], {}, timeouts={"contract-add": 0.5})
        self.assertEqual((result["status"], result["timeout_seconds"], verification.build_outcome(result)), ("timed_out", 0.5, None))

    def test_a_check_is_light_by_its_run_and_repeated_however_long_its_build_took(self):
        stand = self.built(seconds=2.0)
        check = designed_check()
        (result,) = verification._run_checks(self.root, [check], {}, repeat_light=(3, 1.9))
        # Its build took longer than a light check may, each time; its run did not.
        self.assertGreater(result["staging_seconds"], 1.9)
        self.assertLess(result["duration_seconds"], 1.9)
        self.assertEqual((result["stability"]["runs"], result["stability"]["exit_stable"], len(stand.calls)), (3, True, 3))
        # A build that fails in a repeated run is another observation than the first: the check is no stable oracle.
        counted = []

        def flaky(tree, argv, **options):
            counted.append(1)
            if len(counted) == 2:
                return {"status": "failed", "argv": None, "env": {}, "seconds": 0.0, "places": [], "log_tail": ""}
            return Stand()(tree, argv, **options)
        with patch.object(compiled, "built", flaky):
            (result,) = verification._run_checks(self.root, [check], {}, repeat_light=(3, 60))
        self.assertIs(result["stability"]["exit_stable"], False)
        self.assertEqual(result["stability"]["repeats"][0]["differs"], ["status", "exit_code", "cases"])

    def test_a_batch_on_another_machine_asks_for_its_builds_once_for_each_build_directory(self):
        one, two = designed_check(), designed_check(OTHER, "contract-twice")
        limited = verification._checks([{"name": "c", "timeout": 30, "argv": compiled.command(
            "cpp", "test", SHELL, [TEST], "{junit_path}", timeout=90)}])[0]
        self.assertEqual(verification._build_seconds([one, two]), verification.BUILD_TIMEOUT)  # one build directory
        self.assertEqual(verification._build_seconds([limited]), 90)
        self.assertEqual(verification._build_seconds([limited, one]), verification.BUILD_TIMEOUT)  # the longest of their limits,
        self.assertEqual(verification._build_seconds([one, limited]), verification.BUILD_TIMEOUT)  # whichever comes first
        # A tree's tests and scenarios of one language are built in one directory; another language has its own.
        self.assertEqual(verification._build_seconds([one, scenario_check()]), verification.BUILD_TIMEOUT)
        other = verification._checks([{"name": "go", "timeout": 30, "argv": compiled.command(
            "go", "test", {"module": "example.com/toy"}, ["tests/nanolize_contracts/toy/toy_test.go"], "{junit_path}", timeout=600)}])
        self.assertEqual(verification._build_seconds([one, *other]), verification.BUILD_TIMEOUT + 600)
        plain = verification._build_seconds([{"name": "p", "argv": ["true"], "timeout": 30}])
        self.assertEqual((plain, type(plain)), (0, int))  # a batch without one asks for the number it asked
        asked = {}

        class Remote:
            settings = {}

            def call(self, function, seconds, **arguments):
                asked[function] = seconds
                return [{"name": check["name"], "status": "passed", "exit_code": 0} for check in arguments["checks"]]
        with patch.object(check_executor, "remote", lambda: Remote()):
            verification._run_checks(self.root, [one, two], {})
            verification.run_each(self.root, [one, two])
            self.assertEqual(asked, {"_run_checks": 60 + verification.BUILD_TIMEOUT, "run_each": 60 + verification.BUILD_TIMEOUT})
            verification._run_checks(self.root, [{"name": "p", "argv": ["true"], "compare": "exit", "timeout": 30}], {})
            self.assertEqual((asked["_run_checks"], type(asked["_run_checks"])), (30, int))


class CopyTests(Compiled):
    def workers(self, count):
        job = self.base / ("job-%d-%d" % (count, time.monotonic_ns()))
        job.mkdir()
        return check_executor.active({"job_dir": str(job), "root": str(self.root), "check_executor": {"kind": "local", "workers": count}})

    def test_a_copy_of_a_tree_never_takes_the_verifiers_build_directory(self):
        (self.root / compiled.RUNTIME / "cpp-test").mkdir(parents=True)
        (self.root / compiled.RUNTIME / "cpp-test" / "objects").write_text("a build")
        (self.root / compiled.RUNTIME / compiled.UNITS).write_text("{}")
        (self.root / ".hidden").write_text("kept")
        (self.root / "-dash").write_text("a file, no option")
        (self.root / "lib" / compiled.RUNTIME).mkdir()  # not at the top: a directory of the project's like any other
        (self.root / "lib" / compiled.RUNTIME / "kept").write_text("kept")

        def holds(target):
            return sorted(path.relative_to(target).as_posix() for path in target.rglob("*")
                          if path.is_file() and ".git/" not in path.as_posix())
        expected = sorted(["-dash", ".hidden", "lib/add.c", "lib/add.h", "lib/twice.c", "lib/" + compiled.RUNTIME + "/kept",
                           TEST, OTHER, SCENARIO])
        verification._copy_tree(self.root, self.base / "copy")
        self.assertEqual(holds(self.base / "copy"), expected)
        self.assertTrue((self.base / "copy/.git").is_dir())
        # The same where no copy program copies (the plain copy).
        with patch.object(subprocess, "run", lambda *arguments, **options: subprocess.CompletedProcess(arguments, 1)):
            verification._copy_tree(self.root, self.base / "plain")
        self.assertEqual(holds(self.base / "plain"), expected)
        # A tree without the directory is copied by the one command it always was.
        commands, run = [], subprocess.run
        other = self.base / "other"
        other.mkdir()
        (other / "file").write_text("x")
        with patch.object(subprocess, "run", lambda command, **options: commands.append(command) or run(command, **options)):
            verification._copy_tree(other, self.base / "second")
        self.assertEqual(commands, [["cp", "-a", "--reflink=auto", str(other) + "/.", str(self.base / "second")]])
        self.assertEqual(holds(self.base / "second"), ["file"])

    def test_a_commit_of_a_plain_tree_never_holds_the_verifiers_build_directory(self):
        plain = self.base / "export"
        (plain / "lib").mkdir(parents=True)
        (plain / "lib/add.c").write_text("int add;\n")
        (plain / compiled.RUNTIME / "cpp-test").mkdir(parents=True)
        (plain / compiled.RUNTIME / "cpp-test" / "objects").write_text("a build")
        compiled.mark(plain, "cpp", knock=["lib/add.c"])
        (plain / ".gitignore").write_text("lib/\n")  # an ignored file is a file of the commit as before
        commit_plain_tree(plain)
        listed = run_git(plain, "ls-files", timeout=30).stdout.decode().split()
        self.assertEqual(sorted(listed), [".gitignore", "lib/add.c"])
        # The marks stay beside the commit, where the build reads them.
        self.assertEqual(compiled.marked(plain, "cpp")["knock"], ["lib/add.c"])
        # A tree without one is added by the command it always was.
        other, commands = self.base / "other", []
        other.mkdir()
        (other / "file").write_text("x")
        from nanolize import repository
        real = repository.run_git
        with patch.object(repository, "run_git", lambda root, *arguments, **options: commands.append(arguments) or real(
                root, *arguments, **options)):
            commit_plain_tree(other)
        self.assertEqual([arguments[arguments.index("add"):] for arguments in commands if "add" in arguments],
                         [("add", "--all", "--force", "--", ".")])

    def test_the_compiled_checks_of_a_trial_and_of_a_baseline_run_in_the_tree_one_after_another(self):
        names = ("contract-a", "contract-b", "contract-c")
        checks = [designed_check(TEST if index % 2 == 0 else OTHER, name) for index, name in enumerate(names)]
        plain = verification._checks([{"name": "plain-" + str(number), "argv": ["true"], "timeout": 30} for number in range(3)])
        # A trial runs in a tree whose repository lies beside it: only such a tree's files are tried in copies.
        from nanolize import leaf_test_design
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()
        trial = leaf_test_design._private_repository(self.root, head, self.base / "trial")
        for tree, options in ((trial, {"probe_copies": True, "vary": True, "repeat_light": (2, 60)}),   # the trial of designed files
                              (self.root, {"probe_copies": True, "repeat_light": (2, 60)}),            # a baseline
                              (self.root, {"parallel": {*names, "plain-0", "plain-1", "plain-2"}})):   # a candidate, were they marked
            with self.subTest(options=sorted(options)):
                stand, ran, run = self.built(seconds=0.1), [], verification._run_check

                def recording(root, check):
                    ran.append((check["name"], str(root)))
                    return run(root, check)
                with self.workers(4), patch.object(verification, "_run_check", recording):
                    results = verification._run_checks(tree, [*checks, *plain], {}, **options)
                self.assertEqual([result["status"] for result in results], ["passed"] * 6)
                # Every build was of the tree itself, never of a copy, and no two at a time.
                self.assertEqual({call["tree"] for call in stand.calls}, {str(tree)})
                self.assertEqual(stand.most, 1)
                self.assertEqual({place for name, place in ran if name in names}, {str(tree)})
                # The other checks went to copies as they always did, and only they are marked as checks that may.
                self.assertTrue([place for name, place in ran if name.startswith("plain") and place != str(tree)])
                self.assertTrue(all(result.get("ran_in") == "copy" for result in results if result["name"].startswith("plain")))
                for result in results:
                    if result["name"] in names:
                        self.assertNotEqual(result.get("ran_in"), "copy")
                        # A baseline and a trial say of each check whether it may run beside others: never of these.
                        self.assertEqual(result.get("parallel_safe"), False if options.get("probe_copies") else None)


class Planned(Compiled):
    def plan(self, checks, **more):
        manifest = {"schema_version": 1, "name": "Toy", "goal": "Add numbers",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                     {"id": "add", "label": "Add", "parent": "app", "required": True, "paths": ["lib/add.c", "lib/add.h"]},
                                     {"id": "twice", "label": "Twice", "parent": "app", "paths": ["lib/twice.c"]}],
                    "checks": checks, **more}
        return plan_capabilities(self.root, manifest, excluded=[])


class OutputTests(Compiled):
    def test_a_compiled_output_check_is_not_asked_in_a_copy_whether_it_names_its_tree(self):
        passed = {"name": "o", "status": "passed", "exit_code": 0}
        plain = {"name": "o", "argv": ["true"], "compare": "output", "timeout": 30}
        self.assertTrue(verification._tree_can_show(plain, passed))
        self.assertFalse(verification._tree_can_show({**designed_check(), "compare": "output"}, passed))
        self.assertTrue(verification._beside(plain))
        self.assertFalse(verification._beside(designed_check()))


class ScopeTests(Planned):
    def test_a_designed_file_of_a_compiled_language_is_a_test_node_without_imports(self):
        for node in (TEST, TEST + "::test_adds", "tests/nanolize_contracts/add/parse_test.go", "tests/x/test_parse.rs",
                     SCENARIO, "tests/x/bench_parse.cpp"):
            self.assertEqual(check_scope.node_source(node), node.split("::")[0])
        # What is no designed file of such a language by its name is refused as before, with the words it had.
        for node in ("lib/add.c", "tests/add.cpp", "tests/test_add.h", "tests/test_add.txt", "/abs/test_add.cpp", "../test_add.cpp"):
            with self.subTest(node=node), self.assertRaisesRegex(ValueError, "name Python files, or TypeScript or JavaScript files"):
                check_scope.node_source(node)
        self.assertEqual(check_scope.node_source("tests/test_core.py::test_x"), "tests/test_core.py")
        plan = self.plan([
            {"name": "contract-add", "capabilities": ["add"], "role": "contract", "test_nodes": [TEST],
             "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")},
            {"name": "contract-case", "capabilities": ["add"], "role": "contract", "test_nodes": [TEST + "::test_adds"],
             "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}", only=["test_adds"])},
            # ... also a command a host wrote without the mark that ends its options.
            {"name": "inferred", "capabilities": ["twice"],
             "argv": [word for word in compiled.command("cpp", "test", SHELL, [OTHER], "{junit_path}") if word != "--"]},
            {"name": "scenario-add", "capabilities": ["add"], "role": "contract", "test_nodes": [SCENARIO], "compare": "output",
             "scenario": True, "argv": compiled.command("cpp", "scenario", SHELL, [SCENARIO], scenarios.REPORT)}])
        audit = check_scope.inspect_check_scope(self.root, plan)
        self.assertEqual((audit["status"], audit["issues"]), ("ready", []))
        self.assertEqual({item["name"]: (item["status"], item["test_nodes"], item["imports"]) for item in audit["checks"]}, {
            "contract-add": ("inspected", [TEST], []), "contract-case": ("inspected", [TEST + "::test_adds"], []),
            "inferred": ("inspected", [OTHER], []),  # the designed files its command builds, as the toolkit reads it
            "scenario-add": ("inspected", [SCENARIO], [])})
        # A check that runs has the designed file among its frozen inputs, as a Python test node's file is.
        from nanolize import capability_verification as scoped
        self.assertIn(TEST, {check["name"]: check for check in scoped._all_checks(plan)}["contract-add"]["inputs"])

    def test_the_evidence_of_a_manifest_takes_a_compiled_test_node(self):
        # A host's question for evidence reads each test node of a manifest's checks: a designed C++ file is read
        # as the scope audit reads it, never as Python.
        from nanolize import evidence_store
        manifest = {"schema_version": 1, "name": "Toy", "goal": "Add numbers",
                    "capabilities": [{"id": "add", "label": "Add", "required": True, "paths": ["lib"]}],
                    "checks": [{"name": "contract-add", "capabilities": ["add"], "role": "contract",
                                "test_nodes": [TEST + "::test_adds"],
                                "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")}]}
        found = evidence_store.discover_evidence(self.root, manifest=manifest, store_dir=self.base / "store")
        listed = evidence_store.inspect_evidence(self.root, found["evidence_id"], store_dir=self.base / "store", query="test_adds")
        self.assertIn(TEST + "::test_adds", json.dumps(listed))
        manifest["checks"][0]["test_nodes"] = [TEST + "::test_none"]
        with self.assertRaisesRegex(ValueError, "not statically defined"):
            evidence_store.discover_evidence(self.root, manifest=manifest, store_dir=self.base / "store")

    def test_a_selector_names_a_case_the_file_registers(self):
        plan = self.plan([{"name": "contract-none", "capabilities": ["add"], "role": "contract", "test_nodes": [TEST + "::test_none"],
                           "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")}])
        audit = check_scope.inspect_check_scope(self.root, plan)
        self.assertEqual([(issue["code"], issue["check"]) for issue in audit["issues"]], [("check_scope_invalid", "contract-none")])
        self.assertIn("not statically defined", audit["issues"][0]["detail"])
        # Where a toolkit reads no cases from a text, a selector is taken as written.
        with patch.object(check_scope, "_compiled_cases", lambda language, kind, text: None):
            self.assertEqual(check_scope.inspect_check_scope(self.root, plan)["issues"], [])


class ManifestTests(Planned):
    CHECK = {"name": "contract-add", "capabilities": ["add"], "role": "contract", "test_nodes": [TEST]}

    def test_a_manifest_names_its_build_shells_and_keeps_them_normalized(self):
        check = {**self.CHECK, "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")}
        plan = self.plan([check], build_shells={"cpp": SHELL})
        self.assertEqual(plan["manifest"]["build_shells"], compiled.shells({"cpp": SHELL}))
        self.assertEqual(plan["manifest"]["build_shells"]["cpp"]["sources"], ["lib/*.c"])
        self.assertIn("flags", plan["manifest"]["build_shells"]["cpp"])  # what the toolkit fills in is written out
        # A plan recomputed from the manifest it keeps is the same plan: a normalized shell normalizes to itself.
        again = plan_capabilities(self.root, plan["manifest"], excluded=[])
        self.assertEqual((again["manifest"], scoped_digest(again)), (plan["manifest"], scoped_digest(plan)))
        # A manifest that names none is what it always was.
        self.assertNotIn("build_shells", self.plan([check])["manifest"])
        self.assertNotIn("build_shells", self.plan([check], build_shells={})["manifest"])
        self.assertEqual(self.plan([check], build_shells=None)["manifest"], self.plan([check])["manifest"])

    def test_a_wrong_build_shell_is_refused_with_what_is_wrong_and_for_which_language(self):
        check = {**self.CHECK, "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}")}
        for shells, said in (({"cpp": {"kind": "make"}}, r"Manifest build_shells\.cpp: "),
                             ({"cobol": {}}, r"Manifest build_shells\.cobol: "),
                             (["cpp"], "Manifest build_shells must be an object"),
                             # What only the tree shows, where a manifest is planned against one.
                             ({"cpp": {**SHELL, "sources": ["nowhere/*.c"]}}, r"Manifest build_shells\.cpp: .*names no")):
            with self.subTest(shells=shells), self.assertRaisesRegex(ValueError, said):
                self.plan([check], build_shells=shells)

    def test_a_bundle_states_a_compiled_check_and_the_build_shells_as_they_are(self):
        from nanolize import verification_bundle
        check = {**self.CHECK, "argv": compiled.command("cpp", "test", SHELL, [TEST], "{junit_path}"), "env": {"CC": "/opt/gcc/bin/gcc"}}
        plan = self.plan([check], build_shells={"cpp": SHELL})
        withheld = []
        manifest, required = verification_bundle._portable_manifest(plan, self.root, None, withheld)
        self.assertEqual(manifest["checks"][0]["argv"], check["argv"])  # no interpreter to state, no path to refuse
        self.assertEqual(manifest["build_shells"], plan["manifest"]["build_shells"])
        self.assertEqual((list(required), withheld), (["contract-add"], []))
        self.assertNotIn("/opt/gcc", json.dumps(manifest))
        # A shell that names a place of this machine is refused by the field's name, as any text of a manifest is.
        local = self.plan([check], build_shells={"cpp": {**SHELL, "flags": ["--sysroot=/opt/project/root"]}})
        with self.assertRaisesRegex(ValueError, r"absolute path \(plan\.manifest\.build_shells\.cpp\.flags\[0\]\)"):
            verification_bundle._portable_manifest(local, self.root, None, [])
        # Of a result's build a bundle keeps how it ended, so that a reader there can still ask; nothing a compiler said.
        results = [{"name": "contract-add", "status": "failed", "exit_code": 2, "duration_seconds": 0.0, "stderr": "lib/add.c:2: x",
                    "build": {"status": "failed", "seconds": 3.0, "places": [{"file": "lib/add.c", "line": 2, "word": "x"}]}},
                   {"name": "plain", "status": "passed", "exit_code": 0, "duration_seconds": 1.0}]
        stated = verification_bundle._result_fingerprints(results)
        self.assertEqual(stated, [{"name": "contract-add", "status": "failed", "exit_code": 2, "duration_seconds": 0.0,
                                   "build": {"status": "failed"}},
                                  {"name": "plain", "status": "passed", "exit_code": 0, "duration_seconds": 1.0}])
        self.assertEqual([verification.build_outcome(result) for result in stated], ["failed", None])
        # What the original's own files reach for of the machinery that judges them is stated, as words of closed
        # lists: a candidate that is verified from the bundle is held to the same original.
        self.assertEqual(verification_bundle._machinery({"test_machinery": ["imports_test_runner"], "results": []}),
                         {"test_machinery": ["imports_test_runner"]})
        self.assertEqual(verification_bundle._machinery({verification.COMPILED_MACHINERY: [], "test_machinery": None}),
                         {verification.COMPILED_MACHINERY: []})
        self.assertEqual(verification_bundle._machinery({}), {})


class JunitTests(unittest.TestCase):
    def test_the_cases_of_a_compiled_test_file_are_read_as_any_junit_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "cases.xml"
            report.write_text('<testsuite><testcase classname="%s" name="test_adds"/><testcase classname="%s" name="test_more">'
                              '<failure type="check" message="check failed: add(1, 1) == 3"/></testcase></testsuite>' % (TEST, TEST))
            read = parse_junit(report, root=Path(directory))
        self.assertEqual(read["case_status"], {CASE: "passed", TEST + "::test_more": "failed"})


if __name__ == "__main__":
    unittest.main()
