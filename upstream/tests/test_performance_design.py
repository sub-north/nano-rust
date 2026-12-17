# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance files a test designer writes in a job that has performance acceptance on: the gates
of their form, which leaves are asked and with what, how a round's trial decides, what the reviewer
is told, and what the design hands back for the performance contract. Scripted runners; no model.
The timing itself is the measurement kernel's (tests/test_performance_measure.py): here the trial
of a round's benchmark files answers as the test says."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as execution_fixture
from test_leaf_test_validity import CASES, POLICY
from nanolize import check_executor, effort_runner, leaf_test_design, performance
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

BENCH = '''import extra


def setup_many():
    return list(range(2000))


def bench_many(data):
    """Exporting each of two thousand numbers."""
    for value in data:
        extra.export(value)


def bench_one():
    """Exporting the number 7 a thousand times."""
    for turn in range(1000):
        extra.export(7)
'''
COUNT = '''import extra


def test_one_call_for_each_number():
    """Exporting a list of ten numbers reads each number at most once."""
    seen = []

    class Number(int):
        def __mul__(self, other):
            seen.append(self)
            return int(self) * other

    for value in range(10):
        extra.export(Number(value))
    assert len(seen) <= 10
'''
FOLDER = "tests/nanolize_contracts/extra/"

# A second benchmark file: one function that is a criterion and one that is none (the trial below says so).
PARTIAL = BENCH.replace("bench_many", "bench_wide").replace("setup_many", "setup_wide").replace("bench_one", "bench_idle")
# A benchmark file whose only function is no criterion, and a test that takes its input from that file.
SHARED = BENCH.split("def bench_one")[0].replace("bench_many", "bench_idle").replace("setup_many", "setup_idle")
BORROWS = ("import extra\nfrom bench_shared import setup_idle\n\n\ndef test_export():\n"
           "    assert extra.export(len(setup_idle())) == '4000'\n")
# A count file with a second test that does not run here.
SKIPPING = ("import pytest\n" + COUNT + "\n\n@pytest.mark.skip(reason='needs a display')\ndef test_on_a_display():\n"
            "    \"\"\"Exporting to a display draws each number once.\"\"\"\n    assert extra.export(1) == '2'\n")
FILES = {"bench_export.py": BENCH, "bench_partial.py": PARTIAL, "count_export.py": COUNT, "bench_shared.py": SHARED,
         "count_skipping.py": SKIPPING,
         "bench_broken.py": BENCH.replace("def bench_one():", "def bench_one(size=3):")}
RUNNER = """import json, sys
mode, result, log = sys.argv[1:4]
text = sys.stdin.read()
payload = next(json.loads(line) for line in text.splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "offered": "bench_<name>" in text,
                             "told_performance": "marks performance" in text,
                             "borrow_rule": "may import from a benchmark file" in text}) + "\\n")
directory = payload.get("directory", "")
FILES = %(files)r
def files(*names):
    return [{"path": directory + name, "content": FILES[name], "kind": "count" if name.startswith("count") else "time"}
            for name in names]
TEST = {"path": directory + "test_export.py", "content": %(test)r, "features": [], "knowledge_ids": []}
ZERO = dict(TEST, path=directory + "test_zero.py", content=TEST["content"].replace("2) == '4'", "0) == '0'"))
answer = {
    "bench": lambda: {"tests": [], "performance": files("bench_export.py")},
    "both": lambda: {"tests": [TEST], "performance": files("bench_export.py", "count_export.py")},
    "skipping": lambda: {"tests": [], "performance": files("count_skipping.py")},
    # A test that imports from the benchmark file beside it, which the trial then refuses.
    "borrows": lambda: {"tests": [dict(TEST, content=%(borrows)r)], "performance": files("bench_shared.py")},
    # The first answer's file has a function that is no criterion; told so, the designer sends a better one.
    "improves": lambda: {"tests": [], "performance": files("bench_export.py" if payload["feedback"] else "bench_partial.py")},
    "partial": lambda: {"tests": [], "performance": files("bench_partial.py")},
    # The same file first; told that a function of it is no criterion, the designer answers with nothing.
    "once": lambda: {"tests": [], "performance": [] if payload["feedback"] else files("bench_partial.py")},
    "broken": lambda: {"tests": [], "performance": files("bench_broken.py")},
    "many": lambda: {"tests": [], "performance": [
        {"path": directory + "bench_%%d.py" %% number, "content": FILES["bench_export.py"], "kind": "time"} for number in range(5)]},
    "none": lambda: {"tests": [], "performance": [], "performance_none": "It only  passes its argument on."},
    "empty": lambda: {"tests": [], "performance": []},
    # A count file that is accepted beside a benchmark file with a function that is no criterion.
    "counted": lambda: {"tests": [], "performance": files("count_export.py", "bench_partial.py")},
    # The partial file first; told of it, the designer says that nothing of the leaf is worth measuring.
    "retreats": lambda: ({"tests": [], "performance": [], "performance_none": "Nothing takes time."} if payload["feedback"]
                         else {"tests": [], "performance": files("bench_partial.py")}),
    # A test the harness refuses and a benchmark file it accepts; asked again for the test, the test as it should be.
    "test_later": lambda: ({"tests": [TEST]} if payload["feedback"] else
                           {"tests": [dict(TEST, content=TEST["content"].replace("assert ", ""))],
                            "performance": files("bench_export.py")}),
    # The same first answer; asked again for the test, one that imports from the accepted benchmark file.
    "borrows_later": lambda: ({"tests": [dict(TEST, content=%(borrows)r.replace("bench_shared", "bench_export")
                                               .replace("setup_idle", "setup_many"))]} if payload["feedback"] else
                              {"tests": [dict(TEST, content=TEST["content"].replace("assert ", ""))],
                               "performance": files("bench_export.py")}),
    "plain": lambda: {"tests": [TEST]},
    # Two tests, with or without a benchmark file; asked to correct a vetoed file, nothing (and of performance
    # files only what the session's schema knows: nothing where it is not asked for them).
    "pair": lambda: ({"tests": [], **({"performance": []} if "performance" in payload else {})}
                     if payload.get("wanted") == "revision" else {"tests": [TEST, ZERO], "performance": []}),
    "pair_bench": lambda: ({"tests": [], **({"performance": []} if "performance" in payload else {})}
                           if payload.get("wanted") == "revision" else
                           {"tests": [TEST, ZERO], "performance": files("bench_export.py")}),
    "accept": lambda: {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]},
    "veto": lambda: {"verdicts": [{"path": test["path"], "accept": "bench" not in test["path"],
                                   "reason": "bench_one times a size nobody uses"} for test in payload["tests"]]},
    # A reviewer that vetoes test_zero.py alone, and one that accepts test_export.py alone.
    "veto_zero": lambda: {"verdicts": [{"path": test["path"], "accept": "zero" not in test["path"],
                                        "reason": "it would pass whatever the leaf did"} for test in payload["tests"]]},
    "veto_most": lambda: {"verdicts": [{"path": test["path"], "accept": "test_export" in test["path"],
                                        "reason": "not what a user does"} for test in payload["tests"]]},
}[mode]()
open(result, "w").write(json.dumps(answer))
""" % {"files": FILES, "test": "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n", "borrows": BORROWS}
SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}


def trial(tree, plan, files, settings, policy, deadline, snapshot=None):
    """The kernel's trial, scripted: every function is a criterion but one named bench_idle."""
    def case(function):
        base = {"function": function["name"], "measures": function["measures"], "calls": 12, "original_seconds": 0.01,
                "noise_percent": 2.0, "allowed_percent": 20, "widened": False}
        return ({**base, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                if function["name"] == "bench_idle" else {**base, "criterion": True, "slowed_percent": 80.0})
    return {"files": [{"path": item["path"], "capability": item["capability"], "check": item["check"], "reason": None,
                       "cases": [case(function) for function in item["functions"]]} for item in files],
            "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.5}


def explained(case, settings):
    return case["function"] + ": " + case["reason"] + ": it ran 4% slower with the leaf slowed."


class Shifted:
    """The module ``time`` as leaf_test_design sees it, with a clock that a test moves forward."""
    def __init__(self):
        self.offset = 0.0

    def time(self):
        return time.time() + self.offset

    def __getattr__(self, name):
        return getattr(time, name)


class PerformanceFormTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def reasons(self, content, kind="time", path=None, taken=(), launch=("python",), **more):
        test = {"path": path or FOLDER + ("bench_export.py" if kind == "time" else "count_export.py"), "content": content,
                "kind": kind}
        return leaf_test_design._performance_reasons(test, "extra", self.tree, set(taken), launch=launch, **more)

    def test_the_form_of_a_benchmark_file_is_checked_before_it_runs(self):
        self.assertEqual(self.reasons(BENCH), [])
        self.assertEqual(leaf_test_design._measures({"kind": "time", "content": BENCH}), [
            {"name": "bench_many", "measures": "Exporting each of two thousand numbers."},
            {"name": "bench_one", "measures": "Exporting the number 7 a thousand times."}])
        for content, code, said in (
                ("import extra\n\n\ndef helper():\n    return extra.export(1)\n", "no_benchmark_function", None),
                (BENCH + "\n\ndef test_two():\n    assert extra.export(2) == '4'\n", "test_in_benchmark_file", None),
                (BENCH.replace("def bench_one():", "def bench_one(size=3):"), "invalid_benchmark_function",
                 "bench_one has parameters other than data"),
                (BENCH.replace("def bench_one():", "async def bench_one():"), "invalid_benchmark_function", "bench_one is async"),
                (BENCH.replace("def bench_one():", "@staticmethod\ndef bench_one():"), "invalid_benchmark_function",
                 "bench_one has a decorator"),
                (BENCH.replace("        extra.export(7)", "        yield extra.export(7)"), "invalid_benchmark_function",
                 "bench_one yields"),
                # data comes from the function's own setup_, and a setup_ is there to give it.
                (BENCH.replace("def bench_one():", "def bench_one(data):"), "invalid_benchmark_function",
                 "bench_one takes data, and the file defines no setup_ function of its name"),
                (BENCH.replace("def bench_many(data):", "def bench_many():").replace("for value in data", "for value in range(9)"),
                 "invalid_benchmark_function", "bench_many has a setup_ function and does not take data"),
                (BENCH.replace("def setup_many():", "def setup_many(size):"), "invalid_benchmark_function",
                 "bench_many has a setup_ function that has parameters"),
                (BENCH.replace('    """Exporting the number 7 a thousand times."""\n', ""), "measured_without_description", "bench_one"),
                (BENCH.replace("Exporting the number 7 a thousand times.", "x" * (leaf_test_design.MAX_MEASURED_DESCRIPTION + 1)),
                 "measured_without_description", "bench_one"),
                (BENCH.replace("Exporting the number 7 a thousand times.", "What bench_many also exports."),
                 "invalid_measured_description", "bench_one"),
                (BENCH.replace("extra.export(7)", "extra._hidden(7)"), "private_name", None),
                ("import subprocess\n" + BENCH, "forbidden_import", "imports: subprocess"),
                ("import extra\n" + "".join("\n\ndef bench_%d():\n    \"\"\"Exporting the number %d.\"\"\"\n    extra.export(%d)\n"
                                             % (number, number, number) for number in range(9)),
                 "too_many_benchmark_functions", "9 bench_ functions; a file holds at most 8"),
                ("def bench_one(:\n", "does_not_parse", None)):
            found = self.reasons(content)
            self.assertIn(code, found, (content, found))
            if said:
                self.assertTrue(any(said in item for item in found), (said, found))
            self.assertNotIn("no_assertion", found)   # a benchmark asserts nothing
            self.assertNotIn("no_test_function", found)
        # The name says the kind, the file is new, and a timed file needs an interpreter to start it.
        # A loop that only counts is how a workload is repeated: the lone _ is no private name.
        self.assertEqual(self.reasons(BENCH.replace("for turn in range(1000)", "for _ in range(1000)")), [])
        self.assertEqual(self.reasons(BENCH, path=FOLDER + "test_export.py"), ["invalid_or_taken_path"])
        self.assertEqual(self.reasons(BENCH, path=FOLDER + "count_export.py"), ["invalid_or_taken_path"])
        self.assertEqual(self.reasons(BENCH, taken=[FOLDER + "bench_export.py"]), ["invalid_or_taken_path"])
        self.assertEqual(self.reasons(BENCH, launch=None), ["benchmarks_not_offered"])

    def test_a_count_file_is_a_test_file_whose_tests_say_what_work_they_count(self):
        self.assertEqual(self.reasons(COUNT, "count"), [])
        self.assertEqual(leaf_test_design._measures({"kind": "count", "content": COUNT}), [
            {"name": "test_one_call_for_each_number",
             "measures": "Exporting a list of ten numbers reads each number at most once."}])
        methods = ("import extra\n\n\nclass TestCalls:\n    def test_once(self):\n        \"\"\"Exporting one number multiplies once.\"\"\"\n"
                   "        assert extra.export(1) == '2'\n")
        self.assertEqual(self.reasons(methods, "count"), [])
        # A measured function is known by its own name, so no two tests of a count file may have one.
        self.assertEqual(leaf_test_design._measures({"kind": "count", "content": methods}),
                         [{"name": "test_once", "measures": "Exporting one number multiplies once."}])
        twice = methods + methods.replace("import extra\n", "").replace("TestCalls", "TestMore")
        self.assertEqual(self.reasons(twice, "count"), ["repeated_test_name", "test_once"])
        for content, code, said in (
                (COUNT.replace("    assert len(seen) <= 10\n", "    len(seen)\n"), "no_assertion", None),
                ("import extra\n\n\ndef helper():\n    assert extra.export(1)\n", "no_test_function", None),
                (COUNT.replace('    """Exporting a list of ten numbers reads each number at most once."""\n', ""),
                 "measured_without_description", "test_one_call_for_each_number"),
                (COUNT.replace("Exporting a list of ten numbers reads each number at most once.",
                               "What tests/test_old.py::test_a counts."), "invalid_measured_description", None),
                ("import socket\n" + COUNT, "forbidden_import", "imports: socket")):
            found = self.reasons(content, "count")
            self.assertIn(code, found, (content, found))
            if said:
                self.assertTrue(any(said in item for item in found), (said, found))
        self.assertEqual(self.reasons(COUNT, "count", path=FOLDER + "bench_export.py"), ["invalid_or_taken_path"])
        # Where the project's own pytest configuration collects files of that name, a count test would
        # run inside a behavior check that runs a directory: no count file for such a project.
        self.assertEqual(self.reasons(COUNT, "count", collected=["*.py"]), ["collected_as_test_file"])
        self.assertEqual(self.reasons(COUNT, "count", collected=["check_*.py"]), [])
        # A benchmark file holds no test: the project's file patterns count for it only where the project
        # also collects a function of it as a test, which it would call without what its setup_ builds.
        # (Held to the file patterns alone, a project that collects every Python file could have no
        # benchmark file at all, whatever its designer named it.)
        self.assertEqual(self.reasons(BENCH, collected=["*.py"]), [])
        self.assertEqual(self.reasons(BENCH, collected=["test_*.py", "bench_*.py"]), [])
        for called in (["test_*", "bench_*"], ["bench"], ["test", "setup_m*"]):  # a prefix, or a pattern with a wildcard
            self.assertEqual(self.reasons(BENCH, collected=["*.py"], called=called), ["collected_as_test_file"], called)
        self.assertEqual(self.reasons(BENCH, collected=["*.py"], called=["test", "check_*", "*_bench"]), [])
        self.assertEqual(self.reasons(BENCH, collected=["check_*.py"], called=["bench_*"]), [])
        self.assertEqual(self.reasons(COUNT, "count", collected=["*.py"], called=["test"]), ["collected_as_test_file"])
        self.assertEqual(self.reasons(BENCH, path=FOLDER + "bench_export_test.py"), ["collected_as_test_file"])
        # So would a name that pytest's own patterns take, whatever the project says.
        self.assertEqual(self.reasons(COUNT, "count", path=FOLDER + "count_calls_test.py"), ["collected_as_test_file"])
        # A count file whose tests are where no runner looks for one has nothing that could be a criterion.
        nested = "import extra\n\n\nif extra:\n    def test_hidden():\n        \"\"\"Exporting once.\"\"\"\n        assert extra.export(1)\n"
        self.assertEqual(self.reasons(nested, "count"), ["no_test_function"])
        (self.tree / "pytest.ini").write_text("[pytest]\npython_files = test_*.py *_spec.py count_*.py\n")
        self.assertEqual(leaf_test_design._project_test_patterns(self.tree), ["test_*.py", "*_spec.py", "count_*.py"])
        self.assertEqual(leaf_test_design._project_test_patterns(self.tree, "python_functions"), [])
        (self.tree / "pytest.ini").write_text("[pytest]\npython_files = *.py\npython_functions = test_* bench_*\n")
        self.assertEqual(leaf_test_design._project_test_patterns(self.tree, "python_functions"), ["test_*", "bench_*"])
        (self.tree / "pytest.ini").unlink()
        (self.tree / "pyproject.toml").write_text("[tool.pytest.ini_options]\npython_files = 3\n")
        self.assertEqual(leaf_test_design._project_test_patterns(self.tree), [])  # nothing that names a file


    def test_no_file_of_a_leaf_may_import_from_a_benchmark_file_of_it(self):
        borrowed, modules = leaf_test_design._borrowed, {"bench_shared", "bench_export"}
        refused = ["imports_benchmark_file", "imports: bench_shared"]
        self.assertEqual(borrowed(BORROWS, modules), refused)
        for line in ("import bench_shared", "import bench_shared as shared", "from . import bench_shared",
                     "from .bench_shared import setup_idle", "import tests.nanolize_contracts.extra.bench_shared",
                     "from tests.nanolize_contracts.extra import bench_shared as shared",
                     "def test_x():\n    from bench_shared import setup_idle"):
            self.assertEqual(borrowed(line + "\n", modules), refused, line)
        self.assertEqual(borrowed("import bench_export, bench_shared\nimport bench_export as again\n", modules),
                         ["imports_benchmark_file", "imports: bench_export, bench_shared"])
        # Another module, a name that is no import, a leaf without a benchmark file, a file that does not parse.
        for content, known in (("import extra\nfrom extra import export\n", modules),
                               ("import bench_other\nbench_shared = 1\n", modules),
                               (BORROWS, set()), (BORROWS, None), ("def (", modules)):
            self.assertEqual(borrowed(content, known), [], content)

    def test_the_tests_of_a_count_file_are_named_as_the_kernel_names_a_case(self):
        # A parameter may hold the separator of a case's name. Before, "test_addresses[::1]" was read as a
        # test named "1]": the test that had passed was frozen as one that did not run on the original.
        test = {}
        leaf_test_design._record_count(test, {"case_status": {
            "m.count_x::test_addresses[::1]": "passed", "m.count_x::test_addresses[fe80::2]": "passed",
            "m.count_x.TestX::test_method[a-b]": "passed", "m.count_x::test_part[1]": "passed",
            "m.count_x::test_part[2]": "skipped", "m.count_x::test_skipped[::1]": "skipped"}})
        self.assertEqual(test["ran"], ["test_addresses", "test_method"])


class PerformanceDesignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root, self.state, self.log = base / "repo", base / "state", base / "runner.log"
        self.root.mkdir()
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check_core.py").write_text(CASES)
        (base / "runner.py").write_text(RUNNER)
        python = [sys.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Design performance files",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
            ],
            "checks": [
                {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                 "test_nodes": ["tests/check_core.py"],
                 "argv": [sys.executable, "-B", "tests/check_core.py", "{junit_path}"]},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [*python, "from core import run; print(run(3))"]},
                {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "import extra"]},
            ],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(self.root, manifest)["manifest"]
        # The command of one test file starts an interpreter, which also starts a benchmark file. pytest
        # itself runs only where a test or a count file is tried.
        self.template = {"argv": [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "{test_file}",
                                  "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}}
        for name, stand_in in (("trial", trial), ("explained", explained)):
            patcher = patch.object(performance, name, stand_in)
            patcher.start()
            self.addCleanup(patcher.stop)

    def runner(self, mode):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})

    def design(self, mode, reviewer=None, rounds=1, targets=("extra",), on=True, policy=POLICY, **more):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.measured = {}
        return leaf_test_design.design_tests(
            self.tree, base, plan_capabilities(self.tree, self.manifest, excluded=[]), list(targets), validate_policy(policy),
            leaf_test_design._template(self.template), directory, identity, self.runner(mode),
            reviewer and self.runner(reviewer), rounds, time.time() + 3000,
            **({"performance": SETTINGS, "measure": ["extra"], "measured": self.measured} if on else {}), **more)

    def logged(self, mode=None):
        return [item for item in map(json.loads, self.log.read_text().splitlines()) if mode in (None, item["mode"])]

    def trials(self, usable=None):
        """The label of every trial of tests the design makes from here on (a round's number, "final"),
        as they are asked. After ``usable`` of them the place the checks run in cannot be used."""
        asked, real = [], leaf_test_design._trial

        def recorded(*arguments, **more):
            asked.append(arguments[5])
            if usable is not None and len(asked) > usable:
                raise check_executor.CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
            return real(*arguments, **more)

        patcher = patch.object(leaf_test_design, "_trial", recorded)
        patcher.start()
        self.addCleanup(patcher.stop)
        return asked

    def test_a_benchmark_file_is_timed_and_handed_back_apart_from_the_tests(self):
        accepted, rejected, failures, head = self.design("bench", covered=["extra"])
        # No test came of it: the file is no check of the manifest, and the design gives it back apart.
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        entry, = self.measured["files"]
        path = FOLDER + "bench_export.py"
        self.assertEqual((entry["path"], entry["kind"], entry["capability"], entry["content"]), (path, "time", "extra", BENCH))
        self.assertEqual(entry["check"]["argv"], [sys.executable, "-B", path])
        self.assertTrue(entry["check"]["name"].startswith("performance-extra-"))
        self.assertEqual([(case["function"], case["criterion"], case["measures"]) for case in entry["cases"]], [
            ("bench_many", True, "Exporting each of two thousand numbers."),
            ("bench_one", True, "Exporting the number 7 a thousand times.")])
        self.assertEqual((self.measured["leaves"], self.measured["declined"], self.measured["place"]["kind"],
                          self.measured["seconds"]), ({}, {}, "local", 1.5))
        # The file is committed where the designed tests are.
        self.assertEqual((self.tree / path).read_text(), BENCH)
        self.assertEqual(subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.tree, capture_output=True, text=True).stdout.strip(), head)
        # A leaf that has its valid tests is asked for performance files alone, with what a workload is held to.
        asked, = self.logged("bench")
        self.assertTrue(asked["offered"])
        self.assertEqual((asked["payload"]["wanted"], asked["payload"]["performance"]),
                         ("performance", {"tolerance_percent": 20, "min_seconds": 0.001, "max_seconds": 5.0}))

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_job_without_the_setting_asks_as_it_always_did(self):
        # The same leaf, the same designer: without the setting nothing of performance is said or read.
        accepted, rejected, failures, _ = self.design("plain", on=False)
        asked, = self.logged("plain")
        self.assertEqual((len(accepted), asked["offered"], asked["borrow_rule"]), (1, False, False))
        self.assertEqual(sorted(asked["payload"]), ["directory", "drafts", "existing_paths", "feature_ids", "feedback",
                                                    "knowledge", "leaf", "session_seconds", "test_environment", "wanted"])
        self.assertEqual(asked["payload"]["wanted"], "tests_and_scenarios")
        # A leaf with its valid tests is no target at all, and an answer that lists performance files is not one
        # the schema of such a job knows.
        self.log.unlink()
        self.assertEqual(self.design("bench", on=False, covered=["extra"])[0], [])
        self.assertFalse(self.log.exists())
        _, _, failures, _ = self.design("bench", on=False)
        self.assertEqual([item["status"] for item in failures], ["invalid_result"])
        # With the setting the same session is asked for both, and its other keys are the same.
        self.log.unlink()
        schemas, run = [], leaf_test_design._run

        def recording(role, tree, prompt, payload, schema, *more):
            schemas.append((role, schema))
            return run(role, tree, prompt, payload, schema, *more)

        with patch.object(leaf_test_design, "_run", recording):
            self.design("plain", on=False)
            self.design("plain")
        self.assertIs(schemas[0][1], leaf_test_design.DESIGN_SCHEMA)
        self.assertIs(schemas[1][1], leaf_test_design.PERFORMANCE_DESIGN_SCHEMA)
        self.log.unlink()
        self.design("plain")
        both, = self.logged("plain")
        self.assertEqual(sorted(set(both["payload"]) - set(asked["payload"])), ["performance"])
        self.assertEqual({key: both["payload"][key] for key in asked["payload"] if key != "session_seconds"},
                         {key: value for key, value in asked["payload"].items() if key != "session_seconds"})

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_tests_and_both_kinds_of_performance_file_come_from_one_session(self):
        accepted, rejected, failures, _ = self.design("both")
        self.assertEqual((rejected, failures), ([], []))
        self.assertEqual([test["path"] for test in accepted], [FOLDER + "test_export.py"])
        self.assertNotIn("performance", accepted[0])
        time_file, count_file = sorted(self.measured["files"], key=lambda item: item["kind"], reverse=True)
        self.assertEqual((time_file["path"], count_file["path"]), (FOLDER + "bench_export.py", FOLDER + "count_export.py"))
        # A count file ran like a test (it passes, repeats and fails with its leaf knocked out) and each of
        # its tests is a case; its check is the owner's command for one test file. The design returns it apart
        # from the tests: the freeze puts its check into the manifest, marked as a count check (JobPerformanceTests).
        self.assertEqual(count_file["cases"], [{"function": "test_one_call_for_each_number",
                                                "measures": "Exporting a list of ten numbers reads each number at most once."}])
        self.assertEqual(count_file["check"]["argv"], [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider",
                                                       FOLDER + "count_export.py", "--junitxml={junit_path}"])
        self.assertTrue(count_file["check"]["name"].startswith("performance-extra-"))
        manifest = leaf_test_design._with_tests(self.manifest, accepted, self.tree)
        self.assertEqual([check["name"] for check in manifest["checks"] if check["name"].startswith("performance-")], [])
        self.assertEqual(self.logged("both")[0]["payload"]["wanted"], "tests_and_scenarios")

    def test_a_test_that_imports_from_a_benchmark_file_is_refused_before_it_runs(self):
        # A benchmark file is refused alone. A test that took a helper from the one beside it passed its
        # trial beside it and was published without it; then (the first fix) every refused benchmark file
        # made all accepted files run once more. Now the test is refused in its round, with the module it
        # imports, and nothing was tried for it.
        asked = self.trials()
        accepted, rejected, _, _ = self.design("borrows")
        self.assertEqual((accepted, asked), ([], []))
        self.assertEqual([(item["round"], item["path"].rsplit("/", 1)[1], item["reasons"][:2 - index]) for index, item in enumerate(rejected)],
                         [(1, "test_export.py", ["imports_benchmark_file", "imports: bench_shared"]),
                          (1, "bench_shared.py", ["no_performance_criterion"])])
        self.assertFalse((self.tree / FOLDER / "test_export.py").exists())

    def test_every_session_whose_files_are_held_against_a_benchmark_file_is_told_so_and_no_other(self):
        from nanolize import prompts
        rule = "\n\n" + prompts.text("test_designer.benchmark_files")
        told = leaf_test_design._benchmark_files_told
        bench = {"path": FOLDER + "bench_export.py", "capability": "extra", "performance": "time"}
        other = [{"path": FOLDER + "test_export.py", "capability": "extra"},
                 {"path": "tests/nanolize_contracts/core/bench_read.py", "capability": "core", "performance": "time"},
                 {"path": FOLDER + "count_export.py", "capability": "extra", "performance": "count"}]
        # The session that is asked for performance files reads the rule in those instructions.
        self.assertEqual(told(True, "extra", {"extra"}, [bench]), "")
        # A further batch of the leaf's original tests, in a round whose first session may offer a benchmark file.
        self.assertEqual(told(False, "extra", {"extra"}, []), rule)
        # A later round: the leaf is asked for no performance file any more, and one of it is accepted.
        self.assertEqual(told(False, "extra", set(), [bench]), rule)
        # A leaf without a benchmark file that is asked for none (another leaf's file, a count file, a job without
        # the setting): nothing, so no prompt of such a session holds a word of these files.
        self.assertEqual((told(False, "extra", set(), other), told(False, "extra", {"core"}, []), told(False, "extra", set(), [])),
                         ("", "", ""))
        # A leaf whose benchmark files are ES modules: the gate knows such a file by its name and holds every test
        # file of the leaf to the rule, whether one is there or not. So each of those three sessions reads the
        # rule, and the session that is asked for performance files reads it in those instructions, as before.
        # They read it in the paragraph of such a leaf, as do the two sessions a pytest leaf's rule would reach:
        # the other paragraph says which file a pytest leaf's gate takes for a benchmark file (one of the
        # payload's directory whose name begins with bench_), which is the reverse of what this gate takes.
        named = "\n\n" + prompts.text("test_designer.benchmark_files.node")
        self.assertNotEqual(named, rule)
        self.assertEqual((told(False, "extra", set(), other, True), told(False, "extra", {"core"}, [], True),
                          told(False, "extra", set(), [], True)), (named, named, named))
        self.assertEqual((told(False, "extra", {"extra"}, [], True), told(False, "extra", set(), [bench], True)), (named, named))
        self.assertEqual((told(True, "extra", {"extra"}, [bench], True), told(True, "extra", {"extra"}, [], True)), ("", ""))
        for words in ("performance", "bench_<name>", "count"):
            self.assertNotIn(words, rule)
        self.assertIn("No test or scenario file of your answer may import from a benchmark file", rule)
        self.assertIn("(imports_benchmark_file)", rule)
        # The paragraph of a leaf of ES modules names the files by their whole name, no scenario file (such a leaf
        # is offered none), no place a benchmark file would have to lie in, and the same code.
        self.assertIn("No test file of your answer may import from a benchmark file, which in this design is any file named "
                      "bench_<name>.timed.ts or bench_<name>.timed.js, wherever it stands and whether or not it is there.", named)
        self.assertIn("(imports_benchmark_file)", named)
        for words in ("scenario", "payload's directory", "may lie in this workspace", "performance", "count"):
            self.assertNotIn(words, named)

    def test_a_test_may_not_import_from_a_benchmark_file_accepted_a_round_earlier_either(self):
        # That file can still be vetoed. Round 1: the test is refused, the benchmark file accepted; round 2:
        # a test that imports from it.
        accepted, rejected, _, _ = self.design("borrows_later", rounds=2)
        self.assertEqual((accepted, [entry["path"] for entry in self.measured["files"]]), ([], [FOLDER + "bench_export.py"]))
        self.assertTrue(self.logged("borrows_later")[1]["borrow_rule"])  # the session of round 2 had read the rule
        self.assertEqual([(item["round"], item["reasons"][-2:]) for item in rejected if item["round"] == 2],
                         [(2, ["imports_benchmark_file", "imports: bench_export"])])

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_trial_that_cannot_run_costs_the_round_its_benchmark_files_and_nothing_else(self):
        # Before: an error of the place the job's checks run in, while the benchmark files were timed,
        # ended the whole design: the test and the count file that had just passed were lost with it. And
        # then (the first fix of that): the refused benchmark files made the test and the count file run
        # once more together, at the place that had just failed, and the design stopped all the same.
        def unavailable(*arguments, **more):
            raise check_executor.CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")

        asked = self.trials(usable=1)
        with patch.object(performance, "trial", unavailable):
            accepted, rejected, failures, _ = self.design("both")
        self.assertEqual(asked, [1])
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], failures), (["test_export.py"], []))
        self.assertEqual([entry["path"].rsplit("/", 1)[1] for entry in self.measured["files"]], ["count_export.py"])
        refused, = rejected
        self.assertEqual((refused["path"].rsplit("/", 1)[1], refused["reasons"][0]), ("bench_export.py", "no_performance_criterion"))
        self.assertEqual(refused["reasons"][1], "trial_unavailable: the benchmark files of this round could not be timed "
                         "(CheckExecutorUnavailable). Nothing was found wrong with this file: send it again as it is.")
        # A job that is bound to its compute node (the main job of a pair) does not go on without the node:
        # the error goes up as it was raised, and the job waits for its owner. Any other error is a file's.
        self.log.unlink()
        with patch.object(performance, "trial", unavailable), patch.object(check_executor, "bound", return_value=True):
            with self.assertRaisesRegex(check_executor.CheckExecutorUnavailable, "did not start within 1200 s"):
                self.design("both")

        # An error that may come again with the same file is not said to be none of the file's.
        def refuses(*arguments, **more):
            raise ValueError("a check the verifier refuses")

        with patch.object(performance, "trial", refuses):
            _, (refused,), _, _ = self.design("bench")
        self.assertEqual(refused["reasons"][1],
                         "trial_unavailable: the benchmark files of this round could not be timed (ValueError).")

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_benchmark_trial_that_used_its_time_costs_no_accepted_test(self):
        # The benchmark files are timed in the design's time. A trial that used it up refuses its files;
        # the test and the count file that had passed then had to run once more with no time left, and
        # both were dropped as design_deadline. A refused benchmark file makes nothing run again.
        clock = Shifted()

        def out_of_time(tree, plan, files, settings, policy, deadline, snapshot=None):
            clock.offset = deadline - time.time() + 1  # the batch ran until its deadline
            return {"files": [{"path": item["path"], "capability": item["capability"], "check": item["check"],
                               "reason": "budget_exhausted", "cases": [
                                   {"function": function["name"], "measures": function["measures"], "criterion": False,
                                    "reason": "budget_exhausted"} for function in item["functions"]]} for item in files],
                    "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.0}

        asked = self.trials()
        with patch.object(performance, "trial", out_of_time), patch.object(leaf_test_design, "time", clock):
            accepted, rejected, failures, _ = self.design("both")
        self.assertEqual((asked, failures), ([1], []))
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted],
                          [entry["path"].rsplit("/", 1)[1] for entry in self.measured["files"]]), (["test_export.py"], ["count_export.py"]))
        self.assertEqual([(item["round"], item["path"].rsplit("/", 1)[1], item["reasons"][0]) for item in rejected],
                         [(1, "bench_export.py", "no_performance_criterion")])

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_test_of_a_count_file_that_did_not_run_on_the_original_is_no_criterion(self):
        # Before: every test found in the file's text was frozen as a criterion. One that is skipped on the
        # original can never pass a comparison, so every delivery of the job carried the performance gap.
        _, rejected, _, _ = self.design("skipping", covered=["extra"])
        entry, = self.measured["files"]
        self.assertEqual((rejected, [(case["function"], case.get("criterion", True), case.get("reason")) for case in entry["cases"]]),
                         ([], [("test_one_call_for_each_number", True, None), ("test_on_a_display", False, "not_run_on_original")]))

    def test_a_file_with_a_function_that_is_no_criterion_goes_back_while_a_round_follows(self):
        accepted, rejected, _, _ = self.design("improves", rounds=2, covered=["extra"])
        partial = FOLDER + "bench_partial.py"
        self.assertEqual([(item["round"], item["path"], item["reasons"], item["performance"]) for item in rejected], [
            (1, partial, ["benchmark_not_a_criterion", "bench_idle: slowdown_not_detected: it ran 4% slower with the leaf slowed."],
             "time")])
        first, second = self.logged("improves")
        self.assertEqual(second["payload"]["feedback"], [{"path": partial, "reasons": rejected[0]["reasons"]}])
        self.assertEqual([entry["path"] for entry in self.measured["files"]], [FOLDER + "bench_export.py"])
        # In the last round the file is kept for the functions that are criteria; the other is measured and never one.
        self.log.unlink()
        _, rejected, _, _ = self.design("partial", covered=["extra"])
        entry, = self.measured["files"]
        self.assertEqual((rejected, [(case["function"], case["criterion"], case.get("reason")) for case in entry["cases"]]),
                         ([], [("bench_wide", True, None), ("bench_idle", False, "slowdown_not_detected")]))
        # A designer that then answers with nothing better: what the first round sent back is kept after all,
        # for the function that is a criterion, and is no rejection any more.
        self.log.unlink()
        _, rejected, _, _ = self.design("once", rounds=2, covered=["extra"])
        self.assertEqual(([entry["path"] for entry in self.measured["files"]], rejected, len(self.logged("once"))),
                         ([partial], [], 2))
        self.assertEqual((self.tree / partial).read_text(), PARTIAL)

    def test_a_part_valid_file_goes_back_only_where_its_leaf_is_asked_again(self):
        # A leaf with an accepted performance file is not asked again. Sending the partial file back would
        # lose its criterion and tell nobody why: it is kept at once, as in a last round.
        _, rejected, _, _ = self.design("counted", rounds=2, covered=["extra"])
        self.assertEqual((sorted(entry["path"].rsplit("/", 1)[1] for entry in self.measured["files"]), rejected,
                          len(self.logged("counted"))), (["bench_partial.py", "count_export.py"], [], 1))
        # A designer that is told of the function that is no criterion and then says that nothing of the
        # leaf is worth measuring: the trial showed that something is, and the file is kept.
        self.log.unlink()
        _, rejected, _, _ = self.design("retreats", rounds=2, covered=["extra"])
        self.assertEqual(([entry["path"].rsplit("/", 1)[1] for entry in self.measured["files"]], rejected,
                          self.measured["leaves"], self.measured["declined"]), (["bench_partial.py"], [], {}, {}))

    def test_a_leaf_covered_for_its_performance_files_alone_is_not_asked_for_scenario_files(self):
        # Package b's review of the merge (F-1). The job's first design call writes the performance files of
        # every leaf that can have a criterion, whatever leaves the call names. With the policy's scenarios
        # "all" such a leaf, covered for its performance files alone, was asked for scenario files too: a
        # designer the controller had not asked for, whose leaf the call's record did not name, so that a later
        # call gave it a second one. The caller now says which covered leaves get scenario files.
        wide = {**POLICY, "scenarios": "all"}
        self.design("bench", covered=["extra"], policy=wide, scenario_leaves=[])
        asked, = self.logged("bench")
        self.assertEqual(asked["payload"]["wanted"], "performance")  # before: "scenarios", with the performance block
        # A leaf the call does name for scenario files is asked for them, as every covered leaf is where the
        # caller names none (a design of all targets).
        for named in (["extra"], None):
            self.log.unlink()
            self.state = self.state.with_name("state-" + str(named and len(named)))
            self.design("bench", covered=["extra"], policy=wide, scenario_leaves=named)
            self.assertEqual(self.logged("bench")[0]["payload"]["wanted"], "scenarios", named)

    def test_benchmark_files_do_not_depend_on_scenario_files_being_offered(self):
        # The owner may turn scenario files off; what starts a benchmark file is still the interpreter of
        # the command for one test file.
        _, rejected, _, _ = self.design("bench", covered=["extra"], policy={**POLICY, "scenarios": False})
        self.assertEqual(([entry["path"].rsplit("/", 1)[1] for entry in self.measured["files"]], rejected),
                         (["bench_export.py"], []))
        self.assertEqual(self.logged("bench")[0]["payload"]["wanted"], "performance")

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_session_that_is_not_asked_for_performance_files_reads_of_them_only_the_rule_its_files_are_held_to(self):
        # Round 1: the test is refused, the benchmark file accepted. Round 2 asks for the test alone, with
        # the schema of a job without the setting: its payload names no performance file either, and its
        # instructions say nothing of how such a file is written.
        accepted, _, failures, _ = self.design("test_later", rounds=2)
        first, second = self.logged("test_later")
        bench = FOLDER + "bench_export.py"
        self.assertEqual((first["offered"], second["offered"], "performance" in second["payload"]), (True, False, False))
        # One rule it does read: its test is held against the accepted benchmark file (_borrowed), and that was
        # told only to the session that is asked for performance files. (Before: False in the second session.)
        self.assertEqual((first["borrow_rule"], second["borrow_rule"]), (True, True))
        self.assertEqual((second["payload"]["existing_paths"], [item["path"] for item in second["payload"]["feedback"]]),
                         ([], [FOLDER + "test_export.py"]))
        self.assertEqual(([test["path"] for test in accepted], [entry["path"] for entry in self.measured["files"]], failures),
                         ([FOLDER + "test_export.py"], [bench], []))

    def test_a_leaf_that_has_its_tests_is_not_told_that_it_will_stay_unverified(self):
        # A leaf with its valid tests that is asked for performance files alone and answers with none: the
        # entry for an answer without a file says that what ends without one stays unverified, which is not
        # so for this leaf. It is asked again, with nothing to read that is false.
        self.design("empty", rounds=2, covered=["extra"])
        self.assertEqual([item["payload"]["feedback"] for item in self.logged("empty")], [[], []])

    def test_a_designer_may_say_that_nothing_of_the_leaf_is_worth_measuring(self):
        accepted, rejected, failures, _ = self.design("none", rounds=2, covered=["extra"])
        self.assertEqual((accepted, rejected, failures, self.measured["files"]), ([], [], [], []))
        self.assertEqual((self.measured["leaves"], self.measured["declined"]),
                         ({"extra": "designer_declined"}, {"extra": "It only passes its argument on."}))
        self.assertEqual(len(self.logged("none")), 1)  # not asked again
        # A file refused before it runs, and files beyond the three an answer may list.
        self.log.unlink()
        _, rejected, _, _ = self.design("broken", covered=["extra"])
        self.assertEqual((rejected[0]["reasons"][0], rejected[0]["performance"], self.measured["leaves"]),
                         ("invalid_benchmark_function", "time", {"extra": "no_accepted_file"}))
        self.log.unlink()
        _, rejected, _, _ = self.design("many", covered=["extra"])
        self.assertEqual(([item["reasons"][0] for item in rejected], len(self.measured["files"])),
                         (["too_many_performance_files"] * 2, 3))

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_reviewer_is_told_which_files_are_performance_files_and_may_veto_one(self):
        self.design("bench", reviewer="accept", covered=["extra"])
        review, = self.logged("accept")
        self.assertTrue(review["told_performance"])
        self.assertEqual(review["payload"]["tests"], [{
            "path": FOLDER + "bench_export.py", "capability": "extra", "label": "Extra", "performance": "time",
            "measures": [{"name": "bench_many", "measures": "Exporting each of two thousand numbers.", "criterion": True},
                         {"name": "bench_one", "measures": "Exporting the number 7 a thousand times.", "criterion": True}]}])
        # A file kept for a part of its functions: the reviewer is told which of them are no criteria.
        self.log.unlink()
        self.design("partial", reviewer="accept", covered=["extra"])
        self.assertEqual([(item["name"], item["criterion"]) for item in self.logged("accept")[0]["payload"]["tests"][0]["measures"]],
                         [("bench_wide", True), ("bench_idle", False)])
        # A veto goes back to the designer once, as for a test; its second answer is vetoed too.
        self.log.unlink()
        _, rejected, _, _ = self.design("bench", reviewer="veto", covered=["extra"])
        self.assertEqual(([item["mode"] for item in self.logged()], self.measured["files"], self.measured["leaves"]),
                         (["bench", "veto", "bench", "veto"], [], {"extra": "no_accepted_file"}))
        self.assertEqual([(item["round"], item["reasons"][0], item["performance"]) for item in rejected],
                         [("review", "reviewer_veto", "time")] * 2)
        self.assertEqual(self.logged("bench")[1]["payload"]["feedback"][0]["reasons"],
                         ["reviewer_veto", "bench_one times a size nobody uses"])
        # A leaf that keeps a test and corrects a vetoed one is asked for nothing else in that round: not for
        # performance files it still lacks, which no review took from it.
        self.log.unlink()
        self.design("pair", reviewer="veto_zero")
        first, second = (item["payload"] for item in self.logged("pair"))
        self.assertEqual(("performance" in first, first.get("revise")), (True, None))
        self.assertEqual((second["wanted"], second["revise"], "performance" in second),
                         ("revision", [FOLDER + "test_zero.py"], False))
        # Where the same review vetoed its performance file, it is asked for one again beside the correction
        # and reads both vetoes.
        self.log.unlink()
        self.design("pair_bench", reviewer="veto_most")
        second = self.logged("pair_bench")[1]["payload"]
        self.assertEqual((second["wanted"], second["revise"], "performance" in second),
                         ("revision", [FOLDER + "test_zero.py"], True))
        self.assertEqual(sorted((item["path"], item["reasons"]) for item in second["feedback"]),
                         [(FOLDER + "bench_export.py", ["reviewer_veto", "not what a user does"]),
                          (FOLDER + "test_zero.py", ["reviewer_veto", "not what a user does"])])
        # A test the same review accepts stays, and a reviewer of tests alone is told nothing of performance.
        self.log.unlink()
        accepted, _, _, _ = self.design("plain", reviewer="accept")
        self.assertEqual((len(accepted), self.logged("accept")[0]["told_performance"]), (1, False))


# In a job: one runner for the designers and the reviewers; the payload says which it is, and what is asked.
JOB_RUNNER = """import json, sys
result = sys.argv[1]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    directory, core = payload["directory"], payload["leaf"]["id"] == "core"
    answer = {"tests": [] if payload.get("wanted") == "performance" else [
        {"path": directory + "test_read.py", "content": %(read)r, "features": [], "knowledge_ids": []}]}
    if "performance" in payload and core:
        answer["performance"] = [{"path": directory + "count_reads.py", "content": %(count)r, "kind": "count"},
                                 {"path": directory + "bench_reads.py", "content": %(bench)r, "kind": "time"}]
    elif "performance" in payload:
        answer.update(performance=[], performance_none="It only turns a value into text.")
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""
READ = "import core\n\n\ndef test_read():\n    assert core.read({'x': 0}, 'x', 9) == 0\n"
COUNT_READS = '''import core


def test_one_lookup_for_each_read():
    """Reading a key that is present looks the key up at most twice."""
    class Counting(dict):
        looked = 0

        def __contains__(self, key):
            Counting.looked += 1
            return dict.__contains__(self, key)

    config = Counting(x=0)
    assert core.read(config, "x", 9) == 0
    assert Counting.looked <= 2
'''
BENCH_READS = '''import core


def setup_reads():
    return {str(number): number for number in range(200)}


def bench_reads(data):
    """Reading each of two hundred keys of a mapping, a hundred times over."""
    for turn in range(100):
        for key in data:
            core.read(data, key, None)
'''


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class JobPerformanceTests(unittest.TestCase):
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def job(self, name, **options):
        (self.base / "leaf.py").write_text(JOB_RUNNER % {"read": READ, "count": COUNT_READS, "bench": BENCH_READS})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        leaf = [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}"]
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": leaf,
                                                       "test_template": template}, **options)
        return self.wait(controller, controller.submit(self.selection(controller), name), timeout=600)

    def test_a_job_with_performance_on_freezes_what_its_designers_wrote_in_a_contract(self):
        result = self.job("performance", performance={"scope": "leaves"})  # every selected leaf is measured
        directory = Path(self.private(result, "plan.json")).parent
        contract = json.loads((directory / performance.CONTRACT).read_text())
        plan = json.loads((directory / "plan.json").read_text())
        design = json.loads((directory / "designed-tests.json").read_text())
        count = "tests/nanolize_contracts/core/count_reads.py"
        # The count file is a criterion by what it is: it passed on the original and failed with its leaf knocked out.
        counted = next(item for item in contract["files"] if item["path"] == count)
        self.assertEqual((counted["kind"], counted["capability"], [(case["function"], case["criterion"]) for case in counted["cases"]]),
                         ("count", "core", [("test_one_lookup_for_each_read", True)]))
        self.assertEqual(counted["cases"][0]["measures"], "Reading a key that is present looks the key up at most twice.")
        # The benchmark file was timed here, on a machine other tests load: it is in the contract with what
        # was measured, or was refused for what was measured. Either way the record says so.
        timed = [item for item in contract["files"] if item["kind"] == "time"]
        refused = [item for item in design["rejected"] if item.get("performance") == "time"]
        self.assertEqual(len(timed) + (1 if refused else 0), 1, (timed, refused))
        for item in refused:
            self.assertEqual(item["reasons"][0], "no_performance_criterion", item)
        for item in timed:
            self.assertEqual([case["function"] for case in item["cases"]], ["bench_reads"])
        # Every selected leaf is in the contract with its criteria (extra is not selected in this job).
        self.assertEqual(sorted(contract["leaves"]), ["core"])
        self.assertGreaterEqual(contract["leaves"]["core"]["criteria"], 1)
        self.assertEqual((contract["original_git_head"], contract["settings"]["tolerance_percent"]), (plan["git_head"], 20))
        # The files are committed with the designed tests. The count file's check is a check of the plan, marked
        # as one and in a scope of its own: it runs with the behavior checks and is none of them (it is no
        # retained check, so it covers nothing and no knockout takes it). A benchmark file is no check at all.
        self.assertEqual(self.git("show", plan["git_head"] + ":" + count), COUNT_READS.strip())
        marked = [check for check in plan["manifest"]["checks"] if check["name"].startswith("performance-")]
        self.assertEqual([(check.get("count"), check["capabilities"], check["test_nodes"], check["role"]) for check in marked],
                         [(True, ["core"], [count], "contract")])
        self.assertEqual(([check["name"] for check in plan["checks"]["count"]], marked[0]["name"]),
                         ([counted["check"]["name"]], counted["check"]["name"]))
        self.assertNotIn(marked[0]["name"], [check["name"] for check in plan["checks"]["retained"]])
        # Nothing else of the manifest changed: its other checks are the ones the job started with, in
        # their order, unmarked, and they are the retained checks; the count check stands after them.
        others = [check for check in plan["manifest"]["checks"] if check is not marked[0]]
        self.assertEqual(([check["name"] for check in others], [check for check in others if "count" in check]),
                         ([check["name"] for check in self.manifest["checks"]], []))
        self.assertEqual([check["name"] for check in plan["checks"]["retained"]], [check["name"] for check in others])
        self.assertIs(plan["manifest"]["checks"][-1], marked[0])
        # The baseline that was captured with the designed files ran it on the original, and knocked nothing out for it.
        baseline = json.loads((directory / "baseline-result.json").read_text())
        self.assertEqual({check["name"]: check["status"] for check in baseline["checks"]}[marked[0]["name"]], "passed")
        self.assertNotIn(marked[0]["name"], baseline["validity"]["matrix"])
        self.assertNotIn(marked[0]["name"], json.dumps(baseline["leaf_coverage"]))
        # core has its valid tests in this job: its designer was asked for performance files alone.
        self.assertEqual(design["accepted"], [])
        self.assertIn(count, [item["path"] for item in design["performance"]])
        self.assertEqual({(item["kind"], item["capability"], item["criteria"]) for item in design["performance"]
                          if item["path"] == count}, {("count", "core", 1)})
        events = " ".join(event["message"] for event in result["events"])
        self.assertIn("performance files with", events)
        # The events say what was designed and committed: no leaf was asked for a test, and the commit holds
        # performance files alone. Before: "Designing tests." and "Committed 0 designed files on the original".
        self.assertIn("Designing performance files for 1 selected leaves.", events)
        self.assertRegex(events, r"Committed 0 designed files and %d performance files on the original\. The original "
                                 r"baseline is captured again with them by the job's next step"
                         % len(design["performance"]))
        self.assertIn("The 1 count files run there too, as the performance criteria they are.", events)
        self.assertNotIn("count_reads", json.dumps(result))  # no public record names a performance file

    def test_a_job_without_the_setting_writes_nothing_of_performance(self):
        # The same job without the setting: its only selected leaf has its valid tests, so no designer runs
        # at all, as before, and nothing of performance is written or said.
        result = self.job("plain")
        directory = Path(self.private(result, "plan.json")).parent
        self.assertFalse((directory / performance.CONTRACT).exists())
        self.assertFalse((directory / "designed-tests.json").exists())
        self.assertFalse((directory / "design").exists())
        events = " ".join(event["message"] for event in result["events"])
        self.assertNotIn("erformance", events)
        self.assertNotIn("performance", json.loads((directory / "config.json").read_text()))  # the job has no such setting


class OffTests(unittest.TestCase):
    """A job without the setting: what a designer and a reviewer read is what it was."""

    def test_no_prompt_holds_a_word_of_performance_unless_the_session_is_asked(self):
        from nanolize import prompts
        settings = performance.normalize(True)
        said = leaf_test_design._designer_prompt(60, performance=settings)
        # (With the paragraph on the limits of a run, which the designer and the reviewer of a benchmark file of
        # every language read after their own: the number is the one the launcher of a step is started with.)
        from nanolize import verification
        limits = prompts.render("shared.test_performance.run_limits",
                                max_step_tasks=str(int(verification.WATCH_SHARE * verification.LIMITS["processes"])))
        part = prompts.render("test_designer.performance", tolerance_percent="20", min_seconds="0.001", max_seconds="5",
                              max_cases="8", max_files="3", light_seconds="60", max_tests="8") + "\n\n" + limits
        self.assertIn("\n\n" + part, said)
        for graph in (False, True):
            for scenarios in (False, True):
                for migration in (False, True):
                    plain = leaf_test_design._designer_prompt(60, graph, scenarios=scenarios, migration=migration)
                    asked = leaf_test_design._designer_prompt(60, graph, scenarios=scenarios, migration=migration,
                                                              performance=settings)
                    # The part stands between the scenario files' and the migration's; without it, the prompt as it was.
                    self.assertEqual(asked.replace("\n\n" + part, ""), plain)
                    self.assertNotIn("bench_", plain)
                    self.assertNotIn("performance", plain)
        reviewer = prompts.text("test_reviewer.performance") + "\n\n" + limits
        for scenarios in (False, True):
            for migration in (False, True):
                plain = leaf_test_design._reviewer_prompt(scenarios, migration)
                # With such a file the review has the paragraph, and the word that names a veto resting on it.
                self.assertEqual(leaf_test_design._reviewer_prompt(scenarios, migration, performance=True)
                                 .replace("\n\n" + reviewer, "").replace(", performance, other.", ", other."), plain)
                self.assertNotIn("performance", plain)
                self.assertNotIn("marks performance", plain)

    def test_the_schema_of_an_answer_knows_performance_files_only_where_they_are_asked_for(self):
        self.assertNotIn("performance", leaf_test_design.DESIGN_SCHEMA["properties"])
        self.assertNotIn("performance_none", leaf_test_design.DESIGN_SCHEMA["properties"])
        asked = leaf_test_design.PERFORMANCE_DESIGN_SCHEMA
        self.assertEqual({key: value for key, value in asked["properties"].items()
                          if key not in ("performance", "performance_none")}, leaf_test_design.DESIGN_SCHEMA["properties"])
        self.assertEqual(asked["required"], leaf_test_design.DESIGN_SCHEMA["required"])
        # Which leaves are asked: those whose own source has a generator of benchmark files (here: Python), are not exempted and are no internal capability.
        plan = {"selection": {"kept": ["app", "a", "b", "c"]}, "manifest": {},
                "capabilities": [{"id": "app", "parent": None, "files": []}, {"id": "a", "parent": "app", "files": ["a.py"]},
                                 {"id": "b", "parent": "app", "files": ["b.py", "data.json"]},
                                 {"id": "c", "parent": "app", "files": ["c.json"]}]}
        policy = {"coverage_exemptions": [{"capability": "b", "reason": "the owner's"}]}
        self.assertEqual(leaf_test_design.performance_targets(plan, policy),
                         (["a"], {"b": "exempted", "c": "no_exclusive_source"}))


if __name__ == "__main__":
    unittest.main()
