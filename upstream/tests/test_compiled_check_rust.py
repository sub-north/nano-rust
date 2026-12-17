# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed Rust file as a check of a job, through the real toolkit: a toy crate, a designed test file and
a scenario file, built by the verifier and run as checks; a failing case, a build that fails, a tree
that is marked as knocked out, a toolchain that only the check's environment names. Needs ``cargo``,
``rustc`` and a linker on PATH; the tests skip where one is not there."""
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
from nanolize.compiled import rust

TOOLCHAIN = all(shutil.which(name) for name in rust.PROGRAMS)
SHELL = {"crate": "toy"}
DIRECTORY = "tests/nanolize_contracts/toy/"
TEST, SCENARIO = DIRECTORY + "test_toy.rs", DIRECTORY + "scenario_toy.rs"
SUM = "/// Adds the numbers below count.\npub fn sum(count: u64) -> u64 {\n    let mut total = 0;\n" \
      "    for index in 0..count {\n        total += index;\n    }\n    total\n}\n"
JOIN = '/// Puts the parts together.\npub fn join(parts: &[&str]) -> String {\n    parts.join("-")\n}\n'
TESTS = """pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        // The sum of the numbers below four.
        ("sum", || assert_eq!(toy::sum::sum(4), 6)),
        // Two parts joined.
        ("join", || assert_eq!(toy::join::join(&["a", "b"]), "a-b")),
    ]
}
"""
SCENARIOS = """pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {
    vec![
        // What two parts read as.
        ("joined", || toy::join::join(&["x", "y"])),
    ]
}
"""


@unittest.skipUnless(TOOLCHAIN, "cargo, rustc and a linker (cc) are not all on PATH")
class RustCrateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A program built from designed files runs under a limit of processes.
        cls.limit = resource.getrlimit(resource.RLIMIT_NPROC)
        wanted = 4096 if cls.limit[1] == resource.RLIM_INFINITY else min(4096, cls.limit[1])
        resource.setrlimit(resource.RLIMIT_NPROC, (wanted, cls.limit[1]))
        cls.addClassCleanup(resource.setrlimit, resource.RLIMIT_NPROC, cls.limit)

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-compiled-rust-"))).resolve()
        self.root = self.base / "tree"
        for name, text in (("Cargo.toml", '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n'),
                           ("src/lib.rs", "pub mod join;\npub mod sum;\n"), ("src/sum.rs", SUM), ("src/join.rs", JOIN),
                           (TEST, TESTS), (SCENARIO, SCENARIOS)):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for arguments in (["init", "-q", "--initial-branch=main"], ["add", "--all"],
                          ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)
        # The checks run as the account: cargo's own home is the environment's.
        self.enterContext(patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}))
        self.test, self.scenario = verification._checks([
            {"name": "contract-toy", "timeout": 120, "argv": compiled.command("rust", "test", SHELL, [TEST], "{junit_path}")},
            {"name": "scenario-toy", "timeout": 120, "compare": "output", "scenario": True,
             "argv": compiled.command("rust", "scenario", SHELL, [SCENARIO], scenarios.REPORT)}])

    def held(self):
        """What the tree holds outside the verifier's directory: its files by name and bytes."""
        return {path.relative_to(self.root).as_posix(): path.read_bytes() for path in self.root.rglob("*")
                if path.is_file() and compiled.RUNTIME not in path.parts and ".git" not in path.parts}

    def test_a_designed_rust_file_is_built_and_run_and_a_failing_case_fails_the_check(self):
        before = self.held()
        result = verification._run_check(self.root, self.test)
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"]), ("passed", 0, "built"), result)
        self.assertEqual(result["case_status"], {TEST + "::test_sum": "passed", TEST + "::test_join": "passed"})
        self.assertEqual(self.held(), before)  # no Cargo.lock, no target directory: nothing of the tree was written
        self.assertLess(result["duration_seconds"], result["staging_seconds"])  # the build is no part of the run's time
        (self.root / "src/join.rs").write_text(JOIN.replace('"-"', '"+"'))
        result = verification._run_check(self.root, self.test)
        self.assertEqual((result["status"], result["case_status"], verification.build_outcome(result)),
                         ("failed", {TEST + "::test_sum": "passed", TEST + "::test_join": "failed"}, None))

    def test_a_build_that_fails_names_the_place_in_the_candidates_file(self):
        (self.root / "src/sum.rs").write_text(SUM.replace("total += index", "total += missing"))
        result = verification._run_check(self.root, self.test)
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"], result["duration_seconds"]),
                         ("failed", "failed", 2, 0.0), result)
        self.assertIn(("src/sum.rs", 5), {(place["file"], place["line"]) for place in result["build"]["places"]})
        self.assertIn({"type": "CompileError", "origin": "candidate", "where": "src/sum.rs:5"}, result["output_errors"])
        self.assertNotIn("case_status", result)

    def test_a_candidate_that_dropped_what_a_designed_file_uses_fails_in_the_designed_file_and_is_told_no_place(self):
        (self.root / "src/lib.rs").write_text("pub mod sum;\n")
        result = verification._run_check(self.root, self.test)
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]), ("failed", "failed", 2), result)
        self.assertIn(TEST, {place["file"] for place in result["build"]["places"]})
        # The designed file is the verifier's: its place is not told, and no sentence of the compiler is.
        self.assertEqual(result["output_errors"], [{"type": "CompileError", "origin": "verifier"}])

    def test_a_tree_marked_as_knocked_out_kills_the_case_that_enters_the_file_and_is_not_written(self):
        self.assertEqual(verification._run_check(self.root, self.test)["status"], "passed")
        before = self.held()
        compiled.mark(self.root, "rust", knock=["src/join.rs"])
        killed = verification._run_check(self.root, self.test)
        self.assertEqual((killed["status"], killed["case_status"]),
                         ("failed", {TEST + "::test_sum": "passed", TEST + "::test_join": "failed"}), killed)
        self.assertEqual((killed["build"]["status"], killed["build"]["knocked"], verification.build_outcome(killed)),
                         ("built", ["src/join.rs"], None))
        self.assertEqual(self.held(), before)
        compiled.mark(self.root, "rust")
        self.assertEqual(verification._run_check(self.root, self.test)["status"], "passed")

    def test_a_scenario_file_is_recorded_and_compared(self):
        first = verification._run_check(self.root, self.scenario)
        case = SCENARIO + "::scenario_joined"
        self.assertEqual((first["status"], first["case_status"]), ("passed", {case: "passed"}), first)
        self.assertEqual(first["scenario"]["cases"][case]["observed"]["returned"], "x-y")
        expecting = scenarios.expecting(self.scenario, first)
        self.assertEqual(verification._run_check(self.root, expecting)["case_status"], {case: "passed"})
        (self.root / "src/join.rs").write_text(JOIN.replace('"-"', '"+"'))
        changed = verification._run_check(self.root, expecting)
        self.assertEqual((changed["case_status"], changed["case_assertions"][case]),
                         ({case: "failed"}, "expected returns x-y / got returns x+y"))

    def test_a_toolchain_that_only_the_checks_environment_names_builds_the_check(self):
        # The process that runs the check has no cargo on its PATH; the check's own environment names it.
        named = {name: os.environ[name] for name in ("PATH", "CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN") if name in os.environ}
        check = verification._checks([{**self.test, "env": named}])[0]
        bare = os.pathsep.join(part for part in os.environ["PATH"].split(os.pathsep)
                               if not any(os.path.exists(os.path.join(part, name)) for name in ("cargo", "rustc")))
        with patch.dict(os.environ, {"PATH": bare}):
            for name in ("CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN"):
                os.environ.pop(name, None)
            self.assertFalse(rust.available()["ok"])  # where the process looks, the toolchain is not
            without = verification._run_check(self.root, self.test)
            result = verification._run_check(self.root, check)
            observed = verification._executables(self.root, [check])
        self.assertEqual((verification.build_outcome(without), without["status"]), ("unavailable", "execution_failed"), without)
        self.assertIn("cargo", without["build"]["missing"])
        self.assertEqual((result["status"], result["build"]["status"]), ("passed", "built"), result)
        self.assertEqual(result["case_status"], {TEST + "::test_sum": "passed", TEST + "::test_join": "passed"})
        # What the baseline observes of the machine is the toolchain the check is built with.
        self.assertEqual({name: bool(seen.get("path")) for name, seen in observed.items() if name.startswith(verification.COMPILED)},
                         {verification.COMPILED + ":rust:" + name: True for name in rust.PROGRAMS})

    def test_a_runner_that_cannot_write_its_report_brought_no_case_to_a_verdict(self):
        self.assertEqual(verification._run_check(self.root, self.test)["status"], "passed")
        real = verification._reporting
        nowhere = str(self.base / "no-such-directory" / "cases.xml")
        with patch.object(verification, "_reporting", lambda argv, word, report: real(argv, word, nowhere)):
            result = verification._run_check(self.root, self.test)
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"], result["build"]["runner_exit_code"]),
                         ("execution_failed", None, "built", 2), result)
        self.assertIn("nanolize runner:", result["stderr"])

    def test_without_the_toolchain_the_check_could_not_be_launched(self):
        with patch.object(rust, "available", lambda *arguments, **options: {"ok": False, "programs": {}, "missing": ["cargo"]}):
            result = verification._run_check(self.root, self.test)
        self.assertEqual((verification.build_outcome(result), result["status"], result["build"]["missing"]),
                         ("unavailable", "execution_failed", ["cargo"]))


if __name__ == "__main__":
    unittest.main()
