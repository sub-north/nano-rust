# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed Go file as a check of a job, through the real toolkit: a toy module, a designed test file and
a scenario file, built by the verifier and run as checks; a failing case, a build that fails, a tree
that is marked as knocked out. Needs ``go`` on PATH; the tests skip where it is not there. They share
one build cache, so that the standard library is compiled once."""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import compiled, scenarios, verification
from nanolize.compiled import go

GO = shutil.which("go")
SHARED = None
SHELL = {"module": "example.com/toy", "path": "."}
DIRECTORY = "tests/nanolize_contracts/toy/"
TEST, SCENARIO = DIRECTORY + "toy_test.go", DIRECTORY + "scenario_toy.go"
SUM = "package toy\n\n// Sum adds the numbers below count.\nfunc Sum(count int) int {\n\ttotal := 0\n" \
      "\tfor index := 0; index < count; index++ {\n\t\ttotal += index\n\t}\n\treturn total\n}\n"
JOIN = 'package toy\n\nimport "strings"\n\n// Join puts the parts together.\nfunc Join(parts []string) string ' \
       '{ return strings.Join(parts, "-") }\n'
TESTS = """//go:build nanolize

package toy_test

import (
	"testing"

	"example.com/toy"
)

// The sum of the numbers below four.
func TestSum(t *testing.T) {
	if toy.Sum(4) != 6 {
		t.Fatalf("got %d", toy.Sum(4))
	}
}

// Two parts joined.
func TestJoin(t *testing.T) {
	if toy.Join([]string{"a", "b"}) != "a-b" {
		t.Fatal("not joined")
	}
}
"""
SCENARIOS = """//go:build nanolize

package scenario_toy

import (
	"nanolize"

	"example.com/toy"
)

func init() {
	// What two parts read as.
	nanolize.Scenario("joined", func() string { return toy.Join([]string{"x", "y"}) })
}
"""


def setUpModule():
    global SHARED
    if GO is not None:
        SHARED = tempfile.mkdtemp(prefix="nanolize-go-check-")


def tearDownModule():
    if SHARED is not None:
        for folder, _, names in os.walk(SHARED):  # the module cache is written read-only
            os.chmod(folder, 0o755)
        shutil.rmtree(SHARED, ignore_errors=True)


@unittest.skipUnless(GO, "no go on PATH")
class GoModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A program built from designed files runs under a limit of processes.
        cls.limit = resource.getrlimit(resource.RLIMIT_NPROC)
        wanted = 4096 if cls.limit[1] == resource.RLIM_INFINITY else min(4096, cls.limit[1])
        resource.setrlimit(resource.RLIMIT_NPROC, (wanted, cls.limit[1]))
        cls.addClassCleanup(resource.setrlimit, resource.RLIMIT_NPROC, cls.limit)

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-compiled-go-"))).resolve()
        self.root = self.base / "tree"
        for name, text in (("go.mod", "module example.com/toy\n\ngo 1.21\n"), ("sum.go", SUM), ("join.go", JOIN),
                           (TEST, TESTS), (SCENARIO, SCENARIOS)):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for arguments in (["init", "-q", "--initial-branch=main"], ["add", "--all"],
                          ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)
        # The toolchain's own caches are the environment's, shared by this module's builds; the checks run as the account.
        self.enterContext(patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none", "GOCACHE": os.path.join(SHARED, "cache"),
                                                  "GOPATH": os.path.join(SHARED, "path"), "GOFLAGS": "-buildvcs=false"}))
        self.test, self.scenario = verification._checks([
            {"name": "contract-toy", "timeout": 120, "argv": compiled.command("go", "test", SHELL, [TEST], "{junit_path}")},
            {"name": "scenario-toy", "timeout": 120, "compare": "output", "scenario": True,
             "argv": compiled.command("go", "scenario", SHELL, [SCENARIO], scenarios.REPORT)}])

    def held(self):
        """What the tree holds outside the verifier's directory: its files by name and bytes."""
        return {path.relative_to(self.root).as_posix(): path.read_bytes() for path in self.root.rglob("*")
                if path.is_file() and compiled.RUNTIME not in path.parts and ".git" not in path.parts}

    def test_a_designed_go_file_is_built_and_run_and_a_failing_case_fails_the_check(self):
        before = self.held()
        result = verification._run_check(self.root, self.test)
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"]), ("passed", 0, "built"), result)
        self.assertEqual(result["case_status"], {TEST + "::TestSum": "passed", TEST + "::TestJoin": "passed"})
        self.assertEqual(self.held(), before)  # no go.sum, no cache: nothing of the tree was written
        self.assertLess(result["duration_seconds"], result["staging_seconds"])  # the build is no part of the run's time
        (self.root / "join.go").write_text(JOIN.replace('"-"', '"+"'))
        result = verification._run_check(self.root, self.test)
        self.assertEqual((result["status"], result["case_status"], verification.build_outcome(result)),
                         ("failed", {TEST + "::TestSum": "passed", TEST + "::TestJoin": "failed"}, None))

    def test_a_build_that_fails_names_the_place_in_the_candidates_file(self):
        (self.root / "sum.go").write_text(SUM.replace("total += index", "total += missing"))
        result = verification._run_check(self.root, self.test)
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"], result["duration_seconds"]),
                         ("failed", "failed", 2, 0.0), result)
        self.assertIn(("sum.go", 7), {(place["file"], place["line"]) for place in result["build"]["places"]})
        self.assertIn({"type": "CompileError", "origin": "candidate", "where": "sum.go:7"}, result["output_errors"])
        self.assertNotIn("case_status", result)

    def test_a_tree_marked_as_knocked_out_kills_the_case_that_enters_the_file_and_is_not_written(self):
        self.assertEqual(verification._run_check(self.root, self.test)["status"], "passed")
        before = self.held()
        compiled.mark(self.root, "go", knock=["join.go"])
        killed = verification._run_check(self.root, self.test)
        self.assertEqual((killed["status"], killed["case_status"]),
                         ("failed", {TEST + "::TestSum": "passed", TEST + "::TestJoin": "failed"}), killed)
        self.assertEqual((killed["build"]["status"], killed["build"]["knocked"], verification.build_outcome(killed)),
                         ("built", ["join.go"], None))
        self.assertEqual(self.held(), before)
        compiled.mark(self.root, "go")
        self.assertEqual(verification._run_check(self.root, self.test)["status"], "passed")

    def test_a_scenario_file_is_recorded_and_compared(self):
        first = verification._run_check(self.root, self.scenario)
        case = SCENARIO + "::scenario_joined"
        self.assertEqual((first["status"], first["case_status"]), ("passed", {case: "passed"}), first)
        self.assertEqual(first["scenario"]["cases"][case]["observed"]["returned"], "x-y")
        expecting = scenarios.expecting(self.scenario, first)
        self.assertEqual(verification._run_check(self.root, expecting)["case_status"], {case: "passed"})
        (self.root / "join.go").write_text(JOIN.replace('"-"', '"+"'))
        changed = verification._run_check(self.root, expecting)
        self.assertEqual((changed["case_status"], changed["case_assertions"][case]),
                         ({case: "failed"}, "expected returns x-y / got returns x+y"))

    def test_a_toolchain_that_only_the_checks_environment_names_builds_the_check(self):
        # The process that runs the check has no go on its PATH; the check's own environment names it, as a
        # host is told to write a Go check.
        check = verification._checks([{**self.test, "env": {"PATH": os.environ["PATH"]}}])[0]
        bare = os.pathsep.join(part for part in os.environ["PATH"].split(os.pathsep) if not os.path.exists(os.path.join(part, "go")))
        with patch.dict(os.environ, {"PATH": bare}):
            self.assertFalse(go.available()["ok"])
            without = verification._run_check(self.root, self.test)
            result = verification._run_check(self.root, check)
            observed = verification._executables(self.root, [check])
        self.assertEqual((verification.build_outcome(without), without["status"], without["build"]["missing"]),
                         ("unavailable", "execution_failed", ["go"]), without)
        self.assertEqual((result["status"], result["build"]["status"]), ("passed", "built"), result)
        self.assertEqual(result["case_status"], {TEST + "::TestSum": "passed", TEST + "::TestJoin": "passed"})
        # What a baseline observes of the machine is the toolchain the check is built with.
        self.assertEqual(observed[verification.COMPILED + ":go:go"]["path"], str(Path(GO).resolve()))

    def test_a_go_program_that_ends_with_two_is_a_program_of_the_tree_that_broke(self):
        # Go's runtime ends a program that panics with 2: a scenario's program in which the tree's own code
        # panics while it is loaded brought no case to an end, and is a failed check, never a runner that could not work.
        (self.root / "sum.go").write_text(SUM + '\nfunc init() { panic("broken at load") }\n')
        result = verification._run_check(self.root, self.scenario)
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"], "runner_exit_code" in result["build"]),
                         ("failed", 2, "built", False), result)

    def test_without_the_toolchain_the_check_could_not_be_launched(self):
        with patch.object(go, "available", lambda *arguments, **options: {"ok": False, "programs": {}, "missing": ["go"]}):
            result = verification._run_check(self.root, self.test)
        self.assertEqual((verification.build_outcome(result), result["status"], result["build"]["missing"]),
                         ("unavailable", "execution_failed", ["go"]))


if __name__ == "__main__":
    unittest.main()
