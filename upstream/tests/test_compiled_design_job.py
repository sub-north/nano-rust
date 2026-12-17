# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test design for leaves of a compiled language, built for real: a C library without CMake (the ``sources``
build shell), a Go module and a Rust crate, with a stand-in for the designer and its reviewer. A designer's session builds
and runs its draft with the command in its workspace; the design builds a file with one case before any
session, gates, builds, runs and knocks out what the sessions wrote; an accepted file becomes a check of the
manifest whose leaf the baseline then finds valid by a knockout; and a whole job designs so before its seal.

The classes that need a compiler, ``go`` or ``cargo`` skip themselves where the program is not on PATH. Each builds a
project of two or three small files."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_validity import POLICY

from nanolize import compiled, effort_runner, execution, job_tools, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import invoke
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_coverage import leaf_coverage
from nanolize.leaf_test_validity import validate_policy

COMPILER = shutil.which("gcc") and shutil.which("g++")
GO = shutil.which("go")
CARGO = shutil.which("cargo") and shutil.which("rustc") and shutil.which("cc")
SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}
FOLDER = "tests/nanolize_contracts/"
C_FILES = {
    "lib/sum.h": "int sum(int a, int b);\n",
    "lib/sum.c": '#include "sum.h"\n\nint sum(int a, int b) {\n    return a + b;\n}\n'
                 + "".join("/* line %d of the library */\n" % number for number in range(40)),
    # A Python script beside the C source of one leaf, as in the run this work answers: the leaf stays a C leaf.
    "lib/table_gen.py": "print(1)\n",
    "lib/twice.h": "int twice(int value);\n",
    "lib/twice.c": '#include "twice.h"\n\nint twice(int value) {\n    return value * 2;\n}\n',
    "gen.py": "def make():\n    return 1\n",
    "tests/run_one.py": """import importlib.util, sys
path, report = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("designed", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cases = {}
for name in sorted(dir(module)):
    if name.startswith("test"):
        try:
            getattr(module, name)()
            cases[name] = ""
        except Exception:
            cases[name] = "<failure/>"
with open(report, "w") as stream:
    stream.write("<testsuite>" + "".join('<testcase classname="%s" name="%s">%s</testcase>' % (path, n, v)
                                         for n, v in cases.items()) + "</testsuite>")
sys.exit(1 if any(cases.values()) else 0)
"""}
HEAD = '#include "nanolize.h"\n#include <string>\n\nextern "C" {\n#include "sum.h"\n#include "twice.h"\n}\n\n'
SUM_TEST = HEAD + ("// Two small numbers, and a negative one.\nNANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(sum(2, 3) == 5); }\n\n"
                   "NANOLIZE_TEST(sum_with_a_negative) { NANOLIZE_CHECK(sum(2, -3) == -1); }\n")
SUM_SCENARIO = HEAD + "NANOLIZE_SCENARIO(sum_of_negatives) { return std::to_string(sum(-2, -3)); }\n"
# A file of the leaf sum that never enters the leaf's code: it passes with the leaf knocked out.
ELSEWHERE = HEAD + "NANOLIZE_TEST(twice_two) { NANOLIZE_CHECK(twice(2) == 4); }\n"
UNBUILT = HEAD + "NANOLIZE_TEST(sum_of_two) {\n    NANOLIZE_CHECK(total(2, 3) == 5);\n}\n"
WRONG = HEAD + "NANOLIZE_TEST(sum_is_wrong) { NANOLIZE_CHECK(sum(2, 3) == 6); }\n"
PY_TEST = "import gen\n\n\ndef test_make():\n    assert gen.make() == 1\n"
GO_FILES = {
    "go.mod": "module example.test/calc\n\ngo 1.21\n",
    "calc/add.go": "package calc\n\n// Add adds.\nfunc Add(a, b int) int {\n\treturn a + b\n}\n",
    "calc/mul.go": "package calc\n\n// Mul multiplies.\nfunc Mul(a, b int) int {\n\treturn a * b\n}\n"}
GO_TEST = ('//go:build nanolize\n\npackage calc_test\n\nimport (\n\t"testing"\n\n\t"example.test/calc/calc"\n)\n\n'
           "func TestAdd(t *testing.T) {\n\tif calc.Add(2, 3) != 5 {\n\t\tt.Fatal(\"2+3\")\n\t}\n}\n")
GO_ELSEWHERE = GO_TEST.replace("TestAdd", "TestMul").replace("calc.Add(2, 3) != 5", "calc.Mul(2, 3) != 6")
GO_UNBUILT = GO_TEST.replace("calc.Add(2, 3)", "calc.Added(2, 3)")
RUST_FILES = {
    "Cargo.toml": '[package]\nname = "calc"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": "pub mod add;\npub mod mul;\n",
    "src/add.rs": "/// Adds.\npub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n",
    "src/mul.rs": "/// Multiplies.\npub fn mul(a: i64, b: i64) -> i64 {\n    a * b\n}\n"}
RUST_TEST = ("use calc::add::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n"
             '    vec![("add_two", add_two)]\n}\n\nfn add_two() {\n    assert_eq!(add(2, 3), 5);\n}\n')
RUST_ELSEWHERE = RUST_TEST.replace("calc::add::add", "calc::mul::mul").replace("add(2, 3), 5", "mul(2, 3), 6")
RUST_UNBUILT = RUST_TEST.replace("add(2, 3), 5", "added(2, 3), 5")
RUST_SCENARIO = ("use calc::add::add;\n\npub fn scenarios() -> Vec<(&'static str, fn() -> String)> {\n"
                 '    vec![("add_negative", add_negative)]\n}\n\nfn add_negative() -> String {\n    add(-2, -3).to_string()\n}\n')
# A designer and its reviewer. The designer writes the files its leaf has in the plan the test gave (a JSON file:
# {leaf: {name: text}}), builds and runs each test file as a designer is told to (the command in its workspace),
# and lists them, a scenario file among the scenarios. What it was told and how each draft's run ended is logged.
LEAF = """import json, os, subprocess, sys
files, result, log = sys.argv[1:4]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
entry = {"payload": payload}
if "leaf" in payload:
    mine = json.load(open(files)).get(payload["leaf"]["id"], {})
    os.makedirs(payload["directory"], exist_ok=True)
    answer, entry["drafts"] = {"tests": [], "scenarios": []}, {}
    for name, text in mine.items():
        path = payload["directory"] + name
        open(path, "w").write(text)
        kind = "scenario" if name.startswith("scenario_") else "test"
        if os.path.exists(%(script)r):
            ran = subprocess.run(["sh", %(script)r, kind, path], capture_output=True, text=True)
            entry["drafts"][name] = {"exit": ran.returncode, "stdout": ran.stdout[-2000:], "stderr": ran.stderr[-2000:],
                                     "report": os.path.exists(".nanolize/report-" + kind)}
        answer[kind + "s"].append({"path": path, "features": [], "knowledge_ids": []})
    entry["built_here"] = os.path.isdir(%(runtime)r)
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]}
with open(log, "a") as stream:
    stream.write(json.dumps(entry) + "\\n")
with open(result, "w") as stream:
    json.dump(answer, stream)
""" % {"script": leaf_test_design.COMPILED_SCRIPT, "runtime": compiled.RUNTIME}


def rust_homes():
    """The two directories rustup's cargo needs to choose a toolchain, as a check's ``env``: the ones the
    environment names, else the ones rustup has below the user's home directory, where they are there (a stock
    machine names neither variable). A check runs with a home directory of its own, so a check that names
    neither finds no toolchain, and its build says nothing of the project."""
    homes = {}
    for name, default in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        found = os.environ.get(name) or (str(Path.home() / default) if (Path.home() / default).is_dir() else None)
        if found:
            homes[name] = found
    return homes


def passing(tree, plan, tests, policy, output, label, deadline, oracles=None, prepared=None, kind=None, runner=None):
    return list(tests), [], []


class Project(unittest.TestCase):
    """A repository with a manifest, the designers' stand-in and what a design of it needs."""
    FILES, CAPABILITIES, SHELLS, OWN = C_FILES, (), None, {}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = base = Path(temporary.name).resolve()
        self.root, self.state, self.log, self.files = base / "repo", base / "state", base / "leaf.log", base / "files.json"
        self.root.mkdir()
        self.write(self.FILES, "original")
        (base / "leaf.py").write_text(LEAF)
        self.raw = {"schema_version": 1, "name": "Fixture", "goal": "Design files of a compiled language",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                     *({"id": name, "label": name.title(), "parent": "app", "paths": list(paths)}
                                       for name, paths in self.CAPABILITIES)],
                    "checks": [{"name": name + "-own", "capabilities": [name], **self.OWN,
                                "argv": [sys.executable, "-B", "-c", "open(%r)" % paths[0]]}
                               for name, paths in self.CAPABILITIES],
                    **({"build_shells": self.SHELLS} if self.SHELLS else {})}
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        self.template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                         "env": {"PYTHONPATH": "."}}

    def write(self, files, message):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", message]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def wrote(self, files):
        self.files.write_text(json.dumps(files))

    def leaf_runner(self):
        return [sys.executable, "-B", str(self.base / "leaf.py"), str(self.files), "{result_path}", str(self.log)]

    def design(self, targets, template=None, reviewer=True, stubbed=False, **more):
        """design_tests for ``targets`` in a private copy of the repository, as a job runs it. ``stubbed``: the
        run before the sessions and the trial are stand-ins (what is held is the session's own build)."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.directory = directory
        self.planned = plan = plan_capabilities(tree, self.manifest, excluded=[])
        runner = effort_runner.normalize_runner_config({"runner_argv": self.leaf_runner()})
        records = leaf_test_design.compiled_designs(plan, tree)
        call = lambda: leaf_test_design.design_tests(
            tree, base, plan, list(targets), validate_policy({**POLICY, "strict": False, "budget_seconds": 1200}),
            leaf_test_design._template(template) if template else None, directory, identity, runner,
            runner if reviewer else None, 1, time.time() + 3000, compiled=records, gpu=False, **more)
        if not stubbed:
            return call()
        with patch.object(leaf_test_design, "_trial", passing), \
                patch.object(leaf_test_design, "_compiled_probe", lambda tree, record, until=None, files=(), **more: (None, None)):
            return call()

    def told(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def sessions(self):
        return {entry["payload"]["leaf"]["id"]: entry for entry in self.told() if "leaf" in entry["payload"]}

    def validity(self, accepted):
        """The baseline of the manifest with the accepted files' checks, in the design's tree: its coverage of the
        leaves and its validity, as the capture after a design finds them."""
        updated = leaf_test_design._with_tests(self.planned["manifest"], accepted, self.tree)
        plan = plan_capabilities(self.tree, updated, excluded=[])
        validity = leaf_test_design._assess(self.tree, updated, validate_policy({**POLICY, "strict": False, "budget_seconds": 1200}),
                                            self.directory / "baseline-after.json", time.time() + 1200)
        return leaf_coverage(plan, validity), validity


class CProject(Project):
    FILES = C_FILES
    CAPABILITIES = (("sum", ("lib/sum.c", "lib/sum.h", "lib/table_gen.py")), ("twice", ("lib/twice.c", "lib/twice.h")),
                    ("gen", ("gen.py",)))
    SHELLS = {"cpp": SHELL}


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class DraftTests(CProject):
    """A designer's session builds and runs its draft: the command reaches its workspace, starts the verifier's
    own command there and finds the compilers, in the closed environment a session runs in."""

    def test_a_session_builds_and_runs_its_drafts_with_the_command_in_its_workspace(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST, "test_wrong.cpp": WRONG, "test_unbuilt.cpp": UNBUILT,
                            "scenario_sum.cpp": SUM_SCENARIO}})
        self.design(["sum"], stubbed=True, reviewer=False)
        session = self.sessions()["sum"]
        drafts = session["drafts"]
        # A file that passes: built against the session's own copy of the project, run, its report written.
        self.assertEqual((drafts["test_sum.cpp"]["exit"], drafts["test_sum.cpp"]["report"]), (compiled.PASSED, True), drafts)
        self.assertEqual((drafts["scenario_sum.cpp"]["exit"], drafts["scenario_sum.cpp"]["report"]), (compiled.PASSED, True), drafts)
        # A case that fails, and a file that does not build: the compiler's place in the file, one a line.
        self.assertEqual(drafts["test_wrong.cpp"]["exit"], compiled.FAILED, drafts)
        self.assertEqual(drafts["test_unbuilt.cpp"]["exit"], compiled.BUILD_FAILED, drafts)
        self.assertRegex(drafts["test_unbuilt.cpp"]["stderr"], r"(?m)^tests/nanolize_contracts/sum/test_unbuilt\.cpp:\d+: .*total")
        # What the session built lies in its workspace, never in the tree the design tries the files in.
        self.assertTrue(session["built_here"])
        self.assertFalse((self.tree / compiled.RUNTIME).exists())

    def test_the_command_says_how_it_is_called_and_that_a_toolchain_is_not_there(self):
        record = leaf_test_design.compiled_designs(plan_capabilities(self.root, self.manifest, excluded=[]), self.root)["sum"]
        script = self.base / "run_designed.sh"
        script.write_text(leaf_test_design._draft_script(record))
        usage = subprocess.run(["sh", str(script)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual((usage.returncode, "usage: sh " + leaf_test_design.COMPILED_SCRIPT in usage.stderr), (2, True))
        # The environment of the leaf's command is the script's: a PATH without a compiler ends with the command's
        # status for a toolchain that is not there.
        empty = self.base / "empty"
        empty.mkdir()
        script.write_text(leaf_test_design._draft_script({**record, "test": {**record["test"], "env": {"PATH": str(empty)}}}))
        (self.root / FOLDER / "sum").mkdir(parents=True)
        (self.root / FOLDER / "sum/test_sum.cpp").write_text(SUM_TEST)
        (self.root / ".nanolize").mkdir()
        missing = subprocess.run(["/bin/sh", str(script), "test", FOLDER + "sum/test_sum.cpp"], cwd=self.root, capture_output=True,
                                 text=True)
        self.assertEqual(missing.returncode, compiled.UNAVAILABLE, missing.stderr)


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class CDesignTests(CProject):
    """design_tests for the leaves of a C library: nothing is a stand-in but the designer and its reviewer."""

    def test_a_designed_file_is_accepted_becomes_a_check_and_makes_its_leaf_valid_by_a_knockout(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST, "scenario_sum.cpp": SUM_SCENARIO}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual((rejected, failures), ([], []))
        by_path = {test["path"]: test for test in accepted}
        self.assertEqual(sorted(by_path), [FOLDER + "sum/scenario_sum.cpp", FOLDER + "sum/test_sum.cpp"])
        test, shown = by_path[FOLDER + "sum/test_sum.cpp"], by_path[FOLDER + "sum/scenario_sum.cpp"]
        self.assertEqual((test["names"], test["language"], test["check"]["argv"][0], test["check"]["argv"][-1]),
                         (["test_sum_of_two", "test_sum_with_a_negative"], "cpp", compiled.MARKER, FOLDER + "sum/test_sum.cpp"))
        self.assertEqual((shown["names"], shown["scenario"], shown["check"]["compare"]),
                         (["scenario_sum_of_negatives"], True, "output"))
        # The designer's own run of its draft passed too, and the reviewer was told what the knockout showed.
        self.assertEqual(self.sessions()["sum"]["drafts"]["test_sum.cpp"]["exit"], compiled.PASSED)
        review, = [entry["payload"] for entry in self.told() if "leaf" not in entry["payload"]]
        self.assertEqual({item["path"].rpartition("/")[2]: (item["knockout"], item["language"]) for item in review["tests"]},
                         {"test_sum.cpp": ("failed", "cpp"), "scenario_sum.cpp": ("failed", "cpp")})
        # As checks of the manifest: the leaf has its valid tests, each killed by behavior with the leaf knocked
        # out; the project's own check of the leaf keeps the pair it always had.
        coverage, validity = self.validity(accepted)
        self.assertEqual(sorted(coverage["valid_tests"]["sum"]), sorted(item["check"]["name"] for item in accepted) + ["sum-own"])
        for item in accepted:
            pair = validity["matrix"][item["check"]["name"]]["sum"]
            self.assertEqual((pair["outcome"], pair["kill_kind"]), ("killed", "behavior"), pair)
        self.assertEqual(validity["matrix"]["sum-own"]["sum"]["outcome"], "not_assessable")
        self.assertNotIn("sum", [leaf for finding in coverage["warnings"]
                                 if finding["code"] == "selected_leaf_knockout_not_assessable" for leaf in finding["capabilities"]])

    def test_a_file_that_never_enters_its_leaf_is_refused_in_the_words_of_a_compiled_knockout(self):
        self.wrote({"sum": {"test_elsewhere.cpp": ELSEWHERE}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual((accepted, failures), ([], []))
        self.assertEqual([(item["path"], item["reasons"]) for item in rejected],
                         [(FOLDER + "sum/test_elsewhere.cpp", ["no_behavioral_knockout_failure", *leaf_test_design.COMPILED_KNOCKOUT_NOTES[
                             "no_behavioral_knockout_failure"]])])

    def test_a_file_that_does_not_build_or_does_not_pass_on_the_original_is_refused_with_why(self):
        self.wrote({"sum": {"test_unbuilt.cpp": UNBUILT, "test_wrong.cpp": WRONG, "test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual(([test["path"] for test in accepted], failures), ([FOLDER + "sum/test_sum.cpp"], []))
        refused = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(sorted(refused), ["test_unbuilt.cpp", "test_wrong.cpp"])
        # The compiler's place in the designed file, and nothing of its other output.
        self.assertEqual(refused["test_unbuilt.cpp"][0], leaf_test_design.BUILD_FAILED)
        self.assertRegex(refused["test_unbuilt.cpp"][1], r"did not build against the original: tests/nanolize_contracts/sum/"
                         r"test_unbuilt\.cpp:\d+: [^;]*total")
        self.assertEqual(len(refused["test_unbuilt.cpp"]), 2)
        # A case that fails on the original is told by its name.
        self.assertEqual(refused["test_wrong.cpp"][0], "not_passing_on_original")
        self.assertIn("did not pass: test_sum_is_wrong", refused["test_wrong.cpp"][1])

    def test_no_designer_of_pytest_files_is_asked_for_a_c_leaf_beside_a_python_leaf(self):
        # The selection of the real run: C capabilities, one of them with a Python script, and a command for pytest
        # files. Each leaf is asked of its own language's generator in the one design.
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}, "twice": {"test_twice.cpp": ELSEWHERE}, "gen": {"test_gen.py": PY_TEST}})
        accepted, rejected, failures, _ = self.design(["sum", "twice", "gen"], template=self.template)
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual({test["capability"]: (test["path"].rpartition("/")[2], test.get("language")) for test in accepted},
                         {"sum": ("test_sum.cpp", "cpp"), "twice": ("test_twice.cpp", "cpp"), "gen": ("test_gen.py", None)})
        told = self.sessions()
        self.assertEqual({leaf: entry["payload"]["test_environment"].get("language") for leaf, entry in told.items()},
                         {"sum": "cpp", "twice": "cpp", "gen": None})

    def test_where_the_toolchain_is_not_there_no_designer_of_the_language_is_asked(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        missing = {"ok": False, "programs": {}, "missing": ["cc", "c++"]}
        with patch.object(compiled.toolkit("cpp"), "available", lambda *given, **named: missing):
            accepted, rejected, failures, _ = self.design(["sum", "twice"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures],
                         [("sum", leaf_test_design.TOOLCHAIN_MISSING), ("twice", leaf_test_design.TOOLCHAIN_MISSING)])
        self.assertRegex(failures[0]["detail"], r"^No test is designed for the capabilities of cpp source: the programs that "
                         r"build a designed file of that language are not there where the job's checks run \(missing: ")
        self.assertEqual(self.told(), [])  # no session was started

    def test_where_the_project_does_not_build_with_its_shell_no_designer_is_asked_and_the_place_is_said(self):
        self.write({"lib/broken.c": "int broken(void) {\n    return missing_name;\n}\n"}, "a file that does not compile")
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("sum", leaf_test_design.BUILD_FAILED)])
        self.assertRegex(failures[0]["detail"], r"did not build against the original with the project's build shell "
                         r"\(lib/broken\.c:2: [^)]*missing_name")
        self.assertEqual(self.told(), [])
        # The file of that run is gone again, with its directory.
        self.assertFalse((self.tree / FOLDER).exists())


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class TrialTests(CProject):
    """The trial before a job is submitted builds what the design step builds first, as a trial's item."""

    def tried(self):
        """The trial's answer about the compiled leaves of the repository as it stands."""
        from nanolize import check_trial
        design = leaf_test_design.trial_probes(plan_capabilities(self.root, self.manifest, excluded=[]), self.root)
        for probe in design["probes"]:
            (self.root / probe["path"]).parent.mkdir(parents=True, exist_ok=True)
            (self.root / probe["path"]).write_text(probe["text"])
        results = check_trial.trial_items(self.root, [probe["check"] for probe in design["probes"]], 600)
        return leaf_test_design.trial_answer(design, results)["compiled"]

    def test_a_trial_says_before_submit_that_the_c_leaves_are_designed_for_or_where_the_build_fails(self):
        entry, = self.tried()
        self.assertEqual(entry, {"language": "cpp", "leaves": ["sum", "twice"], "designed": True})
        # A library that does not compile: the leaves are not designed for, and the compiler's place is shown.
        self.write({"lib/twice.c": '#include "twice.h"\n\nint twice(int value) {\n    return missing_name;\n}\n'},
                   "a file that does not compile")
        entry, = self.tried()
        self.assertEqual((entry["leaves"], entry["designed"], entry["reason"]),
                         (["sum", "twice"], False, leaf_test_design.BUILD_FAILED), entry)
        self.assertRegex("\n".join(entry["shown"]), r"lib/twice\.c:4: .*missing_name")


class GoProject(Project):
    FILES = GO_FILES
    CAPABILITIES = (("add", ("calc/add.go",)), ("mul", ("calc/mul.go",)))


@unittest.skipUnless(GO, "no go on PATH")
class GoDesignTests(GoProject):
    """The same for a Go module, whose build shell is read from its go.mod: no word of the manifest is needed."""

    def test_a_designed_go_test_is_accepted_and_makes_its_leaf_valid_by_a_knockout(self):
        self.wrote({"add": {"add_test.go": GO_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((rejected, failures), ([], []))
        test, = accepted
        self.assertEqual((test["path"], test["names"], test["language"], test["check"]["argv"][:4]),
                         (FOLDER + "add/add_test.go", ["TestAdd"], "go", [compiled.MARKER, "run", "--language", "go"]))
        self.assertEqual(self.sessions()["add"]["drafts"]["add_test.go"]["exit"], compiled.PASSED)
        coverage, validity = self.validity(accepted)
        pair = validity["matrix"][test["check"]["name"]]["add"]
        self.assertEqual((pair["outcome"], pair["kill_kind"], "add" in coverage["valid"]), ("killed", "behavior", True), pair)

    def test_a_draft_builds_where_the_check_s_build_cache_is_a_directory_a_session_cannot_write(self):
        # The project's own check names a build cache of the job's (the skill says so: a directory of the manifest's
        # cache_directories), which no designer's session can write. The draft is built below its own directory.
        nowhere = str(self.base / "leaf.py" / "cache")  # below a file: nobody can make it
        self.raw["checks"][0]["env"] = {"GOCACHE": nowhere}
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        self.wrote({"add": {"add_test.go": GO_TEST}})
        self.design(["add"], stubbed=True, reviewer=False)
        session = self.sessions()["add"]
        self.assertEqual(session["payload"]["test_environment"]["env"], {"GOCACHE": nowhere})
        self.assertEqual(session["drafts"]["add_test.go"]["exit"], compiled.PASSED, session["drafts"])

    def test_where_the_module_does_not_build_no_designer_is_asked(self):
        # A Go build compiles only what a file imports, so the file of the run before the sessions imports the
        # asked leaf's package: a module that does not build where the checks run is found before any session.
        self.write({"calc/add.go": "package calc\n\nfunc Add(a, b int) int {\n\treturn missing_name\n}\n"},
                   "a package that does not compile")
        self.wrote({"add": {"add_test.go": GO_TEST}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((accepted, rejected), ([], []))
        self.assertEqual([(item["capability"], item["status"]) for item in failures], [("add", leaf_test_design.BUILD_FAILED)])
        self.assertRegex(failures[0]["detail"], r"calc/add\.go:4: [^)]*missing_name")
        self.assertEqual(self.told(), [])

    def test_a_go_file_of_another_leaf_s_code_and_one_that_does_not_build_are_refused(self):
        self.wrote({"add": {"mul_test.go": GO_ELSEWHERE, "unbuilt_test.go": GO_UNBUILT}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((accepted, failures), ([], []))
        refused = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(refused["mul_test.go"][0], "no_behavioral_knockout_failure")
        self.assertEqual(refused["unbuilt_test.go"][0], leaf_test_design.BUILD_FAILED)
        self.assertRegex(refused["unbuilt_test.go"][1], r"tests/nanolize_contracts/add/unbuilt_test\.go:\d+: [^;]*Added")


class RustProject(Project):
    FILES = RUST_FILES
    CAPABILITIES = (("add", ("src/add.rs",)), ("mul", ("src/mul.rs",)), ("lib", ("src/lib.rs",)))
    # Where the toolchain is one that rustup chooses, the project's own checks name its homes, as a host writes
    # them: a designed file is built with the environment of such a check, in a designer's session too.
    OWN = {"env": rust_homes()}


@unittest.skipUnless(CARGO, "no cargo, rustc and cc on PATH")
class RustDesignTests(RustProject):
    """The same for a Rust crate, whose build shell is read from its Cargo.toml."""

    def test_a_designed_rust_test_and_scenario_are_accepted_and_make_the_leaf_valid_by_a_knockout(self):
        self.wrote({"add": {"test_add.rs": RUST_TEST, "scenario_add.rs": RUST_SCENARIO}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((rejected, failures), ([], []))
        by_path = {item["path"]: item for item in accepted}
        self.assertEqual(sorted(by_path), [FOLDER + "add/scenario_add.rs", FOLDER + "add/test_add.rs"])
        test, shown = by_path[FOLDER + "add/test_add.rs"], by_path[FOLDER + "add/scenario_add.rs"]
        self.assertEqual((test["names"], test["language"], test["check"]["argv"][:4]),
                         (["test_add_two"], "rust", [compiled.MARKER, "run", "--language", "rust"]))
        self.assertEqual((shown["names"], shown["scenario"], shown["check"]["compare"]), (["scenario_add_negative"], True, "output"))
        # The session built and ran its drafts with the command in its workspace.
        drafts = self.sessions()["add"]["drafts"]
        self.assertEqual((drafts["test_add.rs"]["exit"], drafts["scenario_add.rs"]["exit"]), (compiled.PASSED, compiled.PASSED))
        coverage, validity = self.validity(accepted)
        pair = validity["matrix"][test["check"]["name"]]["add"]
        self.assertEqual((pair["outcome"], pair["kill_kind"], "add" in coverage["valid"]), ("killed", "behavior", True), pair)

    def test_a_rust_file_of_another_leaf_s_code_and_one_that_does_not_build_are_refused(self):
        self.wrote({"add": {"test_mul.rs": RUST_ELSEWHERE, "test_unbuilt.rs": RUST_UNBUILT}})
        accepted, rejected, failures, _ = self.design(["add"])
        self.assertEqual((accepted, failures), ([], []))
        refused = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(refused["test_mul.rs"][0], "no_behavioral_knockout_failure")
        self.assertEqual(refused["test_unbuilt.rs"][0], leaf_test_design.BUILD_FAILED)
        self.assertRegex(refused["test_unbuilt.rs"][1], r"tests/nanolize_contracts/add/test_unbuilt\.rs:\d+: [^;]*added")


class CJob(CProject):
    """A controller job on the C library, submitted, with the designers' stand-in as its leaf runner."""
    FILES = {name: text for name, text in C_FILES.items() if name != "gen.py"}
    CAPABILITIES = (("sum", ("lib/sum.c", "lib/sum.h", "lib/table_gen.py")), ("twice", ("lib/twice.c", "lib/twice.h")))
    EXCLUDED = []  # the capabilities the job's selection leaves out

    def setUp(self):
        from nanolize.strategies import advice  # noqa: F401
        lifted = patch("nanolize.strategies.advice.compared", return_value=True)
        lifted.start()
        self.addCleanup(lifted.stop)
        super().setUp()
        job_tools._load()
        policy = {**POLICY, "strict": False, "budget_seconds": 1200, "runner_argv": self.leaf_runner()}
        self.owner = execution.ExecutionController(
            self.root, self.manifest, self.base / "private-state", runner_argv=[sys.executable, "-c", "pass"],
            allow_execution=True, strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]},
            check_validation=policy, max_attempts=4)
        with patch.object(self.owner, "_launch"):
            # No pytest check and no command for a pytest file: the Submit is not refused for the Python script.
            self.job = self.owner.submit({"schema_version": 3, "manifest_sha256": self.owner.plan["manifest_sha256"],
                                          "retain_percent": 100, "locked": [], "excluded": list(self.EXCLUDED)}, "compiled")
        self.job_dir = self.base / "private-state" / "jobs" / self.job["job_id"]
        self.config = json.loads((self.job_dir / "config.json").read_text())

    def step(self, name, params=None):
        result = invoke(self.config, name, params)
        self.assertNotIn(result["outcome"], ("blocked", "failed"), (name, result))
        return result

    def read(self, name):
        return json.loads((self.job_dir / name).read_text())

    def events(self):
        return [event["message"] for event in self.read("public.json")["events"]]


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class CJobTests(CJob):
    """A whole freeze of a job on the C library: its Submit, its baseline, its design step, the capture with the
    designed files and its seal."""

    def test_a_job_designs_for_its_c_leaves_and_seals_with_their_knockout_evidence(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}, "twice": {"test_twice.cpp": ELSEWHERE}})
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        # The project's own checks pass, and nothing can be knocked out under them: valid without evidence. Such a
        # leaf of a compiled language is a target of the design all the same.
        baseline = self.read("baseline-result.json")
        self.assertEqual(baseline["leaf_coverage"]["missing"], [])
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", True), designed)
        record = self.read("designed-tests.json")
        self.assertEqual(sorted((item["path"], item["capability"], item["language"], tuple(item["names"])) for item in record["accepted"]),
                         [(FOLDER + "sum/test_sum.cpp", "sum", "cpp", ("test_sum_of_two", "test_sum_with_a_negative")),
                          (FOLDER + "twice/test_twice.cpp", "twice", "cpp", ("test_twice_two",))])
        self.assertEqual((record["rejected"], record["runner_failures"], record["leaves"]), ([], [], ["sum", "twice"]))
        said = [event for event in self.events() if "valid only without knockout evidence" in event]
        self.assertEqual(len(said), 1, self.events())
        self.assertIn("Designing tests for 2 selected leaves without a valid test", said[0])
        # The capture with the designed files: each leaf has a test that its knockout kills by behavior.
        self.step("capture_baseline")
        captured = self.read("baseline-result.json")
        coverage = captured["leaf_coverage"]
        self.assertEqual((coverage["missing"], [finding["code"] for finding in coverage["warnings"]]), ([], []), coverage)
        plan = self.read("plan.json")
        checks = {check["name"].split("-")[0]: check for check in plan["checks"]["retained"]}
        self.assertEqual(sorted(checks), ["contract", "sum", "twice"])
        self.assertEqual((checks["contract"]["argv"][0], checks["contract"]["role"]), (compiled.MARKER, "contract"))
        # A second design call finds nothing to design for: the leaves have their evidence.
        again = self.step("design_leaf_tests")
        self.assertEqual((again["outcome"], again.get("reason")), ("not_run", "no_target"), again)
        self.assertEqual(self.step("seal_contract")["outcome"], "done")
        # The designed files are files of the original's commit; what was built of them is the verifier's and none.
        from nanolize.job_tools import freeze
        original = self.job_dir / freeze.ORIGINAL
        tracked = subprocess.run(["git", "ls-files"], cwd=original, capture_output=True, text=True, check=True).stdout.split()
        self.assertIn(FOLDER + "sum/test_sum.cpp", tracked)
        self.assertEqual([name for name in tracked if name.startswith(compiled.RUNTIME)], [])
        # A job all of whose targets are leaves of a compiled language lacks no command for a pytest file.
        self.assertEqual([event for event in self.events() if "test_template" in event or "all the same" in event], [])


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class CScopeJobTests(CJob):
    """A job whose selection leaves a capability of the C library out."""
    EXCLUDED = ["twice"]

    def test_a_designed_file_that_needs_a_capability_the_job_leaves_out_is_refused_where_it_does_not_build(self):
        # What a compiled file needs of a removed capability shows when it is built: the header is gone. The file
        # builds and passes on the original, so its trial accepts it; in the tree without the removed capability,
        # which builds with the shell, it gives no program, and no candidate could ever build it.
        alone = '#include "nanolize.h"\n\nextern "C" {\n#include "sum.h"\n}\n\n'
        self.wrote({"sum": {"test_sum.cpp": alone + "NANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(sum(2, 3) == 5); }\n",
                            "test_needs.cpp": HEAD + "NANOLIZE_TEST(twice_the_sum) { NANOLIZE_CHECK(twice(sum(2, 3)) == 10); }\n"}})
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        self.step("design_leaf_tests")
        record = self.read("designed-tests.json")
        self.assertEqual([item["path"].rpartition("/")[2] for item in record["accepted"]], ["test_sum.cpp"], record)
        refused, = [item for item in record["rejected"] if item["path"].endswith("test_needs.cpp")][-1:]
        self.assertEqual(refused["reasons"][0], leaf_test_design.OUT_OF_SCOPE, refused)
        self.assertRegex(refused["reasons"][1], r"does not build on the original without the capabilities this job leaves "
                                                r"out.*tests/nanolize_contracts/sum/test_needs\.cpp:\d+: [^;]*twice\.h")


@unittest.skipUnless(COMPILER, "no C and C++ compiler on PATH")
class CMixedJobTests(CJob):
    """The same job with a Python leaf beside the C leaves and nothing that says how to run a pytest file."""
    FILES = C_FILES
    CAPABILITIES = (*CJob.CAPABILITIES, ("gen", ("gen.py",)))

    def test_the_c_leaves_are_designed_for_where_the_python_leaf_has_no_command(self):
        self.wrote({"sum": {"test_sum.cpp": SUM_TEST}, "twice": {"test_twice.cpp": ELSEWHERE}, "gen": {"test_gen.py": PY_TEST}})
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        self.assertEqual(self.read("baseline-result.json")["leaf_coverage"]["missing"], ["gen"])
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", True), designed)
        record = self.read("designed-tests.json")
        # The C leaves got their designers and their files; the Python leaf, which waits for a command, got none.
        self.assertEqual((sorted(item["capability"] for item in record["accepted"]), record["leaves"]),
                         (["sum", "twice"], ["sum", "twice"]))
        self.assertEqual(sorted(self.sessions()), ["sum", "twice"])
        events = self.events()
        self.assertTrue(any(event.startswith(execution._NO_TEMPLATE_BESIDE % "No retained pytest check shows how to run one test "
                                             "file") for event in events), events)
        self.assertTrue(any(event.startswith("The 2 target leaves that have a command of their own language are asked for "
                                             "files of that language all the same") and "the 1 other targets get no "
                            "designer" in event for event in events), events)
        self.step("capture_baseline")
        self.assertEqual(self.read("baseline-result.json")["leaf_coverage"]["missing"], ["gen"])


if __name__ == "__main__":
    unittest.main()
