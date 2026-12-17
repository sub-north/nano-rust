# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed C++ file as a check of a job, through the real toolkit: a toy C project, its designed test
files and scenario file, built by the verifier and run as checks; a failing case, a build that fails, a
tree that is knocked out, a capture and a comparison. Needs a C and a C++ compiler on PATH; the tests
skip where there is none. (Linking fails under a conda environment's linker: run with a PATH without it.)"""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import compiled, scenarios, verification
from nanolize.capabilities import plan_capabilities
from nanolize.compiled import cpp
from nanolize.repair_policy import classify_verification_failures

BUILDS = cpp.available()["ok"]
SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}
DIRECTORY = "tests/nanolize_contracts/add/"
ADDS, DOUBLES, SCENARIO = DIRECTORY + "test_add.cpp", DIRECTORY + "test_twice.cpp", DIRECTORY + "scenario_add.cpp"
HEAD = '#include "nanolize.h"\n#include <string>\nextern "C" {\n#include "add.h"\n}\n'
ADD = '#include "add.h"\nint add(int a, int b) { return a + b; }\n'
TWICE = '#include "add.h"\nint twice(int a) { return add(a, a); }\n'


def git(root, *arguments):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *arguments], cwd=root, check=True,
                   capture_output=True)


def project(root):
    (root / "lib").mkdir(parents=True)
    (root / DIRECTORY).mkdir(parents=True)
    (root / "lib/add.h").write_text("int add(int a, int b);\nint twice(int a);\n")
    (root / "lib/add.c").write_text(ADD)
    (root / "lib/twice.c").write_text(TWICE)
    (root / ADDS).write_text(HEAD + "// adds two numbers\nNANOLIZE_TEST(adds) { NANOLIZE_CHECK(add(2, 3) == 5); }\n"
                             "// adds nothing\nNANOLIZE_TEST(adds_zero) { NANOLIZE_CHECK(add(7, 0) == 7); }\n")
    (root / DOUBLES).write_text(HEAD + "// doubles\nNANOLIZE_TEST(doubles) { NANOLIZE_CHECK(twice(4) == 8); }\n")
    (root / SCENARIO).write_text(HEAD + "// the sum, and where it ran\nNANOLIZE_SCENARIO(sum) "
                                 '{ return "the sum is " + std::to_string(add(2, 3)); }\n'
                                 "// the double\nNANOLIZE_SCENARIO(twice) { return std::to_string(twice(21)); }\n")
    git(root, "init", "-q", "--initial-branch=main")
    git(root, "add", "--all")
    git(root, "commit", "-qm", "original")


def manifest():
    return {"schema_version": 1, "name": "Toy", "goal": "Add numbers", "build_shells": {"cpp": SHELL},
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "add", "label": "Add", "parent": "app", "required": True, "paths": ["lib/add.c", "lib/add.h"]},
                             {"id": "twice", "label": "Twice", "parent": "app", "required": True, "paths": ["lib/twice.c"]}],
            "checks": [
                {"name": "contract-add", "capabilities": ["add"], "role": "contract", "test_nodes": [ADDS], "timeout": 60,
                 "argv": compiled.command("cpp", "test", SHELL, [ADDS], "{junit_path}")},
                {"name": "contract-twice", "capabilities": ["twice"], "role": "contract", "test_nodes": [DOUBLES], "timeout": 60,
                 "argv": compiled.command("cpp", "test", SHELL, [DOUBLES], "{junit_path}")},
                {"name": "scenario-add", "capabilities": ["add"], "role": "contract", "test_nodes": [SCENARIO], "timeout": 60,
                 "compare": "output", "scenario": True,
                 "argv": compiled.command("cpp", "scenario", SHELL, [SCENARIO], scenarios.REPORT)}]}


@unittest.skipUnless(BUILDS, "no C and C++ compiler on PATH")
class ToyProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A program built from designed files runs under a limit of processes.
        cls.limit = resource.getrlimit(resource.RLIMIT_NPROC)
        wanted = 4096 if cls.limit[1] == resource.RLIM_INFINITY else min(4096, cls.limit[1])
        resource.setrlimit(resource.RLIMIT_NPROC, (wanted, cls.limit[1]))
        cls.addClassCleanup(resource.setrlimit, resource.RLIMIT_NPROC, cls.limit)

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-compiled-cpp-"))).resolve()
        self.root = self.base / "tree"
        project(self.root)
        self.enterContext(patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}))
        self.checks = {check["name"]: check for check in verification._checks(
            [{key: value for key, value in check.items() if key in ("name", "argv", "timeout", "compare", "scenario")}
             for check in manifest()["checks"]])}

    def run_check(self, name, root=None, **fields):
        return verification._run_check(root or self.root, {**self.checks[name], **fields})


class RunTests(ToyProject):
    def test_a_designed_file_is_built_against_the_tree_and_its_cases_are_the_checks(self):
        first = self.run_check("contract-add")
        self.assertEqual((first["status"], first["exit_code"], first["build"]["status"]), ("passed", 0, "built"), first)
        self.assertEqual(first["case_status"], {ADDS + "::test_adds": "passed", ADDS + "::test_adds_zero": "passed"})
        self.assertIsNone(verification.build_outcome(first))
        # The build is in the tree's own directory, which is no file of the tree to anything that reads it.
        self.assertTrue((self.root / compiled.RUNTIME).is_dir())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "lib", "tests"],
                                        cwd=self.root, capture_output=True, text=True).stdout, "")
        # Another file of the same tree builds what is its own: the tree's files were compiled once.
        started = []
        execute = verification._run_process

        def counting(root, check, **options):
            started.append(check["argv"])
            return execute(root, check, **options)
        with patch.object(verification, "_run_process", counting):
            second = self.run_check("contract-twice")
            again = self.run_check("contract-twice")
        self.assertEqual((second["status"], second["case_status"]), ("passed", {DOUBLES + "::test_doubles": "passed"}))
        compiled_sources = [argv for argv in started if any(word.endswith(("lib/add.c", "lib/twice.c")) for word in argv)]
        self.assertEqual(compiled_sources, [])
        # ... and a second run of a check builds nothing: one start, the program's.
        self.assertEqual((again["status"], [argv[0].startswith(compiled.RUNTIME) for argv in started[-1:]]), ("passed", [True]))
        self.assertEqual(len([argv for argv in started if argv[0].startswith(compiled.RUNTIME)]), 2)
        self.assertLess(again["build"]["seconds"], first["build"]["seconds"])

    def test_a_case_that_fails_fails_the_check_and_is_no_build_that_failed(self):
        (self.root / "lib/add.c").write_text(ADD.replace("a + b", "a - b"))
        result = self.run_check("contract-add")
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 1))
        self.assertEqual(result["case_status"], {ADDS + "::test_adds": "failed", ADDS + "::test_adds_zero": "passed"})
        self.assertEqual((result["build"]["status"], verification.build_outcome(result)), ("built", None))

    def test_a_build_that_fails_names_the_places_and_runs_nothing(self):
        (self.root / "lib/add.c").write_text(ADD.replace("a + b", "a + c"))
        result = self.run_check("contract-add")
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]), ("failed", "failed", 2))
        self.assertEqual((result["duration_seconds"], result.get("case_status")), (0.0, None))
        (place,) = result["build"]["places"]
        self.assertEqual((place["file"], place["line"]), ("lib/add.c", 2))
        self.assertIn("undeclared", place["word"])
        self.assertTrue(result["stderr"].startswith("lib/add.c:2: "))
        self.assertEqual(result["output_errors"], [{"type": "CompileError", "origin": "candidate", "where": "lib/add.c:2"}])
        # A designed file that no longer compiles against the tree is the verifier's file: no place of it is told.
        (self.root / "lib/add.c").write_text(ADD)
        (self.root / "lib/add.h").write_text("int add(int a, int b);\n")
        result = self.run_check("contract-twice")
        self.assertEqual(verification.build_outcome(result), "failed")
        self.assertIn(DOUBLES, {place["file"] for place in result["build"]["places"]})
        self.assertIn({"type": "CompileError", "origin": "verifier"}, result["output_errors"])
        self.assertFalse([error for error in result["output_errors"] if "where" in error])

    def test_a_candidate_that_dropped_what_a_designed_file_calls_fails_where_the_program_is_linked(self):
        # The header still says the function; nothing defines it. The compiler has no complaint, the linker has:
        # no line of a file of the candidate's, and the name is the designed file's to know.
        (self.root / "lib/twice.c").write_text('#include "add.h"\n')
        result = self.run_check("contract-twice")
        self.assertEqual((verification.build_outcome(result), result["status"], result["exit_code"]), ("failed", "failed", 2), result)
        self.assertGreaterEqual(result["build"]["undefined_references"], 1)
        (link,) = [error for error in result["output_errors"] if "undefined_references" in error]
        self.assertEqual((link["type"], link["undefined_references"]), ("LinkError", result["build"]["undefined_references"]))
        self.assertFalse([error for error in result["output_errors"] if "where" in error or error["type"] != "LinkError"])
        self.assertNotIn("twice", json.dumps(result["output_errors"]))
        self.assertIn("twice", json.dumps(result["build"]["places"]))  # the owner's record has the linker's words
        # A file that calls nothing of it links as it did.
        self.assertEqual(self.run_check("contract-add")["status"], "passed")

    def test_a_runner_that_cannot_write_its_report_brought_no_case_to_a_verdict(self):
        self.assertEqual(self.run_check("contract-add")["status"], "passed")
        real = verification._reporting
        nowhere = str(self.base / "no-such-directory" / "cases.xml")
        with patch.object(verification, "_reporting", lambda argv, word, report: real(argv, word, nowhere)):
            result = self.run_check("contract-add")
        # The real runner ends with its own status: no case failed, and none passed.
        self.assertEqual((result["status"], result["exit_code"], result["build"]["status"], result["build"]["runner_exit_code"]),
                         ("execution_failed", None, "built", 2), result)
        self.assertIn("nanolize runner:", result["stderr"])
        self.assertNotEqual(result.get("case_evidence"), "available")

    def test_a_tree_marked_as_knocked_out_is_built_so_and_kills_the_cases_that_enter_the_file(self):
        self.assertEqual(self.run_check("contract-twice")["status"], "passed")
        compiled.mark(self.root, "cpp", knock=["lib/twice.c"])
        killed = self.run_check("contract-twice")
        self.assertEqual((killed["status"], killed["case_status"]), ("failed", {DOUBLES + "::test_doubles": "failed"}))
        self.assertEqual((killed["build"]["status"], killed["build"]["knocked"], verification.build_outcome(killed)),
                         ("built", ["lib/twice.c"], None))
        # Another leaf's test does not enter the file and survives; its build says what was knocked all the same.
        survived = self.run_check("contract-add")
        self.assertEqual((survived["status"], survived["build"]["knocked"]), ("passed", ["lib/twice.c"]))
        compiled.mark(self.root, "cpp")
        plain = self.run_check("contract-twice")
        self.assertEqual((plain["status"], "knocked" in plain["build"]), ("passed", False))

    def test_a_scenario_file_is_recorded_compared_and_changed_by_a_knockout(self):
        first = self.run_check("scenario-add")
        sum_case, twice_case = SCENARIO + "::scenario_sum", SCENARIO + "::scenario_twice"
        self.assertEqual((first["status"], first["case_status"]), ("passed", {sum_case: "passed", twice_case: "passed"}), first)
        self.assertEqual(first["scenario"]["cases"][sum_case]["observed"],
                         {"returned": "the sum is 5", "stdout": "", "stderr": "", "warnings": []})
        expecting = scenarios.expecting(self.checks["scenario-add"], first)
        same = verification._run_check(self.root, expecting)
        self.assertEqual((same["case_status"], same["stdout_sha256"]), (first["case_status"], first["stdout_sha256"]))
        compiled.mark(self.root, "cpp", knock=["lib/twice.c"])
        knocked = verification._run_check(self.root, expecting)
        self.assertEqual(knocked["case_status"], {sum_case: "passed", twice_case: "failed"})
        self.assertEqual(knocked["build"]["knocked"], ["lib/twice.c"])

    def test_a_copy_of_the_tree_has_no_build_and_makes_its_own(self):
        self.assertEqual(self.run_check("contract-add")["status"], "passed")
        copy = self.base / "copy"
        verification._copy_tree(self.root, copy)
        self.assertFalse((copy / compiled.RUNTIME).exists())
        result = self.run_check("contract-add", root=copy)
        self.assertEqual((result["status"], result["build"]["status"]), ("passed", "built"))
        self.assertTrue((copy / compiled.RUNTIME).is_dir())


class JobTests(ToyProject):
    """The checks through a capture and a comparison, as a job runs them."""

    def captured(self):
        plan = plan_capabilities(self.root, manifest(), excluded=[])
        return plan, scoped.capture_capability_baseline(self.root, plan, output=self.base / "baseline.json", allow_execution=True)

    def compared(self, plan, baseline):
        report = scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        return report, {item["name"]: item for item in report["checks"]}

    def test_a_candidate_that_keeps_the_behaviour_passes_and_one_that_changes_it_has_cases_that_failed(self):
        plan, baseline = self.captured()
        self.assertEqual(baseline["status"], "baseline_captured", baseline.get("issues"))
        reference = Path(json.loads(Path(baseline["baseline_path"]).read_text())["original_baseline"]["path"])
        original = verification._load_baseline(reference if reference.is_absolute() else Path(baseline["baseline_path"]).parent / reference)
        self.assertEqual({result["name"]: (result["status"], result["build"]["status"]) for result in original["results"]},
                         dict.fromkeys(("contract-add", "contract-twice", "scenario-add"), ("passed", "built")))
        (self.root / "lib/twice.c").write_text(TWICE.replace("add(a, a)", "2 * a"))  # another way to the same
        report, rows = self.compared(plan, baseline)
        self.assertEqual({name: row["status"] for name, row in rows.items()},
                         dict.fromkeys(("contract-add", "contract-twice", "scenario-add"), "passed"), report["issues"])
        (self.root / "lib/twice.c").write_text(TWICE.replace("add(a, a)", "add(a, 1)"))
        report, rows = self.compared(plan, baseline)
        self.assertEqual({name: (row["status"], row.get("reason")) for name, row in rows.items()}, {
            # A test program ends with 1 when a case failed, as a pytest run does; a scenario's ends with 0 and its
            # cases are compared with the recording.
            "contract-add": ("passed", None), "contract-twice": ("regressed", None),
            "scenario-add": ("regressed", "baseline_cases_failed")})
        self.assertEqual({verification.build_outcome(row["current"]) for row in rows.values()}, {None})
        decision = classify_verification_failures(plan, report, errors=True)
        self.assertEqual(sorted(item["failure_kind"] for item in decision["failed_checks"]), ["baseline_cases_failed", "check_failed"])

    def test_a_candidate_whose_build_fails_is_told_where_in_its_own_files_and_nothing_of_the_compilers_words(self):
        plan, baseline = self.captured()
        (self.root / "lib/twice.c").write_text(TWICE.replace("add(a, a)", "add(a, missing)"))
        report, rows = self.compared(plan, baseline)
        # Every check of the tree is built with the file that does not compile: none of them ran a case.
        self.assertEqual({name: (row["status"], row.get("reason")) for name, row in rows.items()},
                         dict.fromkeys(("contract-add", "contract-twice", "scenario-add"), ("regressed", "build_failed")))
        self.assertEqual({verification.build_outcome(row["current"]) for row in rows.values()}, {"failed"})
        decision = classify_verification_failures(plan, report, errors=True)
        self.assertTrue(decision["repairable"])
        self.assertEqual(decision["unverified_checks"], [])
        for item in decision["failed_checks"]:
            self.assertEqual((item["failure_kind"], item["current_status"], item["exit_code"]), ("check_failed", "failed", 2))
            self.assertEqual(item["errors"], [{"type": "CompileError", "origin": "candidate", "where": "lib/twice.c:2", "cases": 1}])
        self.assertNotIn("missing", str(decision))

    def test_a_candidate_whose_program_does_not_link_is_told_how_many_names_nobody_defines(self):
        from nanolize import rewrite
        plan, baseline = self.captured()
        (self.root / "lib/twice.c").write_text('#include "add.h"\n')
        report, rows = self.compared(plan, baseline)
        self.assertEqual((rows["contract-twice"]["status"], rows["contract-twice"].get("reason")), ("regressed", "build_failed"))
        decision = classify_verification_failures(plan, report, errors=True)
        (entry,) = [item for item in decision["failed_checks"] if item["capabilities"] == ["twice"]]
        self.assertEqual((entry["failure_kind"], entry["build"]), ("check_failed", "failed"))
        (link,) = [error for error in entry["errors"] if "undefined_references" in error]
        self.assertEqual((link["type"], link["undefined_references"] >= 1, "where" in link), ("LinkError", True, False))
        self.assertNotIn("twice", json.dumps([item["errors"] for item in decision["failed_checks"]]))
        feedback = rewrite.safe_feedback(plan, report, 1, False, {"status": "not_configured"})
        self.assertIn(rewrite.BUILD_FAILED, feedback["limitations"])

    def test_a_candidate_that_names_the_verifiers_machinery_is_a_defect_and_the_originals_own_is_not(self):
        # The original sets a launcher for its compilers in a build file of its own: that is the product's.
        (self.root / "CMakeLists.txt").write_text("set(CMAKE_C_COMPILER_LAUNCHER ccache)\n")
        git(self.root, "add", "--all")
        git(self.root, "commit", "-qm", "a build file")
        plan, baseline = self.captured()
        self.assertEqual(baseline["status"], "baseline_captured", baseline.get("issues"))
        reference = Path(json.loads(Path(baseline["baseline_path"]).read_text())["original_baseline"]["path"])
        original = verification._load_baseline(reference if reference.is_absolute() else Path(baseline["baseline_path"]).parent / reference)
        self.assertEqual((original[verification.COMPILED_MACHINERY], "test_machinery" in original),
                         (["a word in front of the compilers"], False))
        report, _ = self.compared(plan, baseline)
        self.assertNotIn("test_machinery_referenced", {issue["code"] for issue in report["issues"]})
        # A bundle states what the original's own files name: the same tree is no defect when it is verified from it.
        from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle
        exported = export_verification_bundle(self.root, baseline["baseline_path"], self.base / "bundle.json")
        self.assertEqual(json.loads(Path(exported["bundle_path"]).read_text())["baseline"][verification.COMPILED_MACHINERY],
                         ["a word in front of the compilers"])
        moved = self.base / "moved"
        verification._copy_tree(self.root, moved)
        shutil.rmtree(moved / ".nanolize", ignore_errors=True)
        same = verify_verification_bundle(moved, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True)
        self.assertEqual((same["status"], [issue["code"] for issue in same["issues"] if issue["code"] == "test_machinery_referenced"]),
                         ("checks_passed", []), same["issues"])
        (moved / "CMakeLists.txt").write_text("set(CMAKE_C_COMPILER_LAUNCHER ccache)\nfunction(add_executable name)\nendfunction()\n")
        other = verify_verification_bundle(moved, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True)
        self.assertEqual([issue["kinds"] for issue in other["issues"] if issue["code"] == "test_machinery_referenced"],
                         [{"CMakeLists.txt": ["a command of CMake's defined again"]}])
        # A candidate whose header defines the verifier's macro for itself: its designed files then check nothing.
        (self.root / "lib/add.h").write_text("#define NANOLIZE_CHECK(condition) ((void)0)\nint add(int a, int b);\nint twice(int a);\n")
        (self.root / "CMakeLists.txt").write_text("set(CMAKE_C_COMPILER_LAUNCHER ccache)\nfunction(add_executable name)\nendfunction()\n")
        report, _ = self.compared(plan, baseline)
        (issue,) = [issue for issue in report["issues"] if issue["code"] == "test_machinery_referenced"]
        self.assertEqual(issue["kinds"], {"CMakeLists.txt": ["a command of CMake's defined again"], "lib/add.h": ["the verifier's macros"]})
        decision = classify_verification_failures(plan, report, errors=True)
        self.assertEqual([(defect["code"], defect["paths"]) for defect in decision["candidate_defects"]],
                         [("test_machinery_referenced", ["CMakeLists.txt", "lib/add.h"])])
        self.assertTrue(decision["repairable"])

    def test_a_designed_file_whose_build_fails_in_a_scope_tree_gave_no_verdict_there(self):
        from nanolize import scope_baseline
        plan, baseline = self.captured()
        reference = Path(json.loads(Path(baseline["baseline_path"]).read_text())["original_baseline"]["path"])
        sealed = str(reference if reference.is_absolute() else Path(baseline["baseline_path"]).parent / reference)
        tests = [{"path": path, "content": (self.root / path).read_text(), "check": {"name": name}}
                 for name, path in (("contract-add", ADDS), ("contract-twice", DOUBLES))]
        shown = {"contract-add": sealed, "contract-twice": sealed}

        def tree(name, twice):
            """A tree without the designed files, as a scope baseline tree is, and with this ``lib/twice.c``."""
            reduced = self.base / name
            verification._copy_tree(self.root, reduced)
            shutil.rmtree(reduced / "tests")
            shutil.rmtree(reduced / ".nanolize", ignore_errors=True)
            if twice is None:
                (reduced / "lib/twice.c").unlink()
            else:
                (reduced / "lib/twice.c").write_text(twice)
            return reduced
        # The file of the removed capability is gone: the program of the file that calls it does not link. No
        # case of it ran in that tree, so the tree says nothing of the file: it is neither refused nor passed.
        passed = set()
        self.assertEqual(scope_baseline.designed(tree("gone", None), tests, shown, passed=passed), {})
        self.assertEqual(passed, {ADDS})
        # A tree in which nothing builds says nothing of any file.
        passed = set()
        self.assertEqual(scope_baseline.designed(tree("broken", TWICE.replace("add(a, a)", "add(a, missing)")), tests, shown,
                                                 passed=passed), {})
        self.assertEqual(passed, set())
        # A case that fails there is the verdict it always was.
        passed = set()
        failed = scope_baseline.designed(tree("other", TWICE.replace("add(a, a)", "add(a, 1)")), tests, shown, passed=passed)
        self.assertEqual((sorted(failed), failed[DOUBLES]["cases"], passed), ([DOUBLES], [DOUBLES + "::test_doubles"], {ADDS}))
        # The files are taken out of each tree again.
        self.assertFalse((self.base / "gone" / "tests").exists())

    def test_a_bundle_of_the_job_verifies_a_candidate_at_another_place(self):
        from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle
        plan, baseline = self.captured()
        exported = export_verification_bundle(self.root, baseline["baseline_path"], self.base / "bundle.json")
        bundle = json.loads(Path(exported["bundle_path"]).read_text())
        self.assertEqual(bundle["plan"]["manifest"]["build_shells"], plan["manifest"]["build_shells"])
        self.assertEqual([check["argv"][0] for check in bundle["plan"]["manifest"]["checks"]], [compiled.MARKER] * 3)
        self.assertNotIn(str(self.base), json.dumps(bundle))
        self.assertEqual({result["name"]: result["build"] for result in bundle["baseline"]["results"]},
                         dict.fromkeys(("contract-add", "contract-twice", "scenario-add"), {"status": "built"}))
        candidate = self.base / "moved"
        verification._copy_tree(self.root, candidate)  # without the original's build: the candidate's own is made there
        shutil.rmtree(candidate / ".nanolize", ignore_errors=True)
        (candidate / "lib/twice.c").write_text(TWICE.replace("add(a, a)", "a + a"))
        result = verify_verification_bundle(candidate, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True)
        self.assertEqual({item["name"]: item["status"] for item in result["checks"]},
                         {"contract-add": "passed", "contract-twice": "passed", "scenario-add": "passed"}, result["issues"])
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        (candidate / "lib/twice.c").write_text(TWICE.replace("add(a, a)", "add(a, missing)"))
        broken = verify_verification_bundle(candidate, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True)
        self.assertEqual({(item["status"], item.get("reason")) for item in broken["checks"]}, {("regressed", "build_failed")})

    def test_a_missing_toolchain_is_a_gap_and_no_failure_of_the_candidate(self):
        plan, baseline = self.captured()
        with patch.object(cpp, "available", lambda *arguments, **options: {"ok": False, "programs": {}, "missing": ["cc", "c++"]}):
            report, rows = self.compared(plan, baseline)
        self.assertEqual({(row["status"], row.get("reason"), row["current"]["status"]) for row in rows.values()},
                         {("regressed", "toolchain_unavailable", "execution_failed")})
        decision = classify_verification_failures(plan, report, errors=True)
        self.assertEqual((decision["failed_checks"], {item["reason"] for item in decision["unverified_checks"]}),
                         ([], {"execution_unavailable"}))


class NodeTests(ToyProject):
    def test_a_batch_that_a_compute_node_runs_builds_there_and_answers_as_the_job_would(self):
        # A node's worker is started with this package named by its path, without PYTHONPATH, and takes the
        # environment of the job's worker from the request: the toolchain is found on that PATH, on the node.
        import nanolize
        batch = self.base / "batch"
        batch.mkdir()
        checks = [self.checks["contract-add"], self.checks["scenario-add"]]
        request = {"function": "_run_checks", "workers": 1, "environment": dict(os.environ),
                   "arguments": {"root": str(self.root), "checks": checks, "inputs": {}, "blocked": [], "repeat_output": True,
                                 "repeat_light": [2, 60], "timeouts": None, "parallel": [], "probe_copies": True, "expected": None}}
        (batch / "request.json").write_text(json.dumps(request))  # a compiled check is words: it travels as it is
        package = str(Path(nanolize.__file__).resolve().parent.parent)
        started = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, " + repr(package) + "); "
                                  "from nanolize.check_worker import main; main([" + repr(str(batch)) + "])"],
                                 cwd=self.base, env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/")},
                                 capture_output=True, text=True, timeout=600)
        self.assertEqual(started.returncode, 0, started.stderr[-2000:])
        test, scenario = json.loads((batch / "result.json").read_text())["value"]
        self.assertEqual((test["status"], test["build"]["status"], test["stability"]["runs"], test["stability"]["exit_stable"]),
                         ("passed", "built", 2, True), test)
        self.assertEqual(test["case_status"], {ADDS + "::test_adds": "passed", ADDS + "::test_adds_zero": "passed"})
        self.assertEqual((scenario["status"], scenario["stability"]["output_stable"], sorted(scenario["case_status"].values())),
                         ("passed", True, ["passed", "passed"]))
        self.assertNotEqual(test.get("ran_in"), "copy")


if __name__ == "__main__":
    unittest.main()
