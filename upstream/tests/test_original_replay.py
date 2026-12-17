# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The replay of the original tests a conversion left out of acceptance: how a test file's imports are
made safe, which commands run, how cases become test functions, and a replay of real test files on a
copy of the original and of a rewrite."""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as nodes
import test_execution as execution_fixture
import test_graph_contract as project
import test_job_tools as tools
import test_original_checks as record_fixture
from nanolize import (capabilities, check_executor, execution, graph_contract, original_checks, original_replay,
                      recovered_tests, verification)

PYTEST = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


class GuardTests(unittest.TestCase):
    SOURCE = ('"""Tests."""\nfrom __future__ import annotations\n\nimport os\nimport pytest\n'
              "from pkg import (\n    limit,\n    read as get,\n)\nfrom pkg._util import clamp\nimport pkg.report\n"
              "import pkg.core as core\nfrom . import helpers\nfrom pkg.star import *\nimport json; import pkg.other\n\n\n"
              "def test_limit():\n    assert limit(99) == 10\n")

    def test_each_project_name_at_a_files_top_is_imported_in_a_try_of_its_own(self):
        text = original_replay.guarded(self.SOURCE, {"pkg"})
        ast.parse(text)
        # Every other line is as it was: the docstring, the __future__ import, other imports, the test.
        for line in ('"""Tests."""', "from __future__ import annotations", "import os", "import pytest",
                     "from . import helpers", "from pkg.star import *", "import json; import pkg.other",
                     "def test_limit():", "    assert limit(99) == 10"):
            self.assertIn(line + "\n", text)
        self.assertLess(text.index("from __future__"), text.index("class _NanolizeMissing:"))
        for part in ("try:\n    from pkg import limit\nexcept ImportError as _nanolize_error:\n"
                     "    limit = _NanolizeMissing('pkg.limit', repr(_nanolize_error))\n",
                     "try:\n    from pkg import read as get\nexcept ImportError as _nanolize_error:\n"
                     "    get = _NanolizeMissing('pkg.read', repr(_nanolize_error))\n",
                     "    clamp = _NanolizeMissing('pkg._util.clamp', repr(_nanolize_error))\n",
                     "try:\n    import pkg.core as core\nexcept ImportError as _nanolize_error:\n"
                     "    core = _NanolizeMissing('pkg.core', repr(_nanolize_error))\n",
                     "try:\n    import pkg.report\nexcept ImportError as _nanolize_error:\n    try:\n        import pkg\n"):
            self.assertIn(part, text)
        self.assertEqual(text.count("class _NanolizeMissing:"), 1)
        # Nothing of the project at its top, or a file that does not parse: the file as it is.
        plain = "import os\n\n\ndef test_one():\n    assert os.sep\n"
        self.assertEqual(original_replay.guarded(plain, {"pkg"}), plain)
        self.assertEqual(original_replay.guarded("def broken(:\n", {"pkg"}), "def broken(:\n")

    def test_a_missing_name_fails_the_test_that_uses_it_and_no_other(self):
        scope = {}
        text = original_replay.guarded("from nowhere_at_all import gone, also_gone\nimport nowhere_at_all.inner as inner\n"
                                       "TABLE = gone(3).rows['first']\n", {"nowhere_at_all"})
        exec(compile(text, "test_file.py", "exec"), scope)  # the file still imports
        # What the file's top made of a missing name is missing too, and the file was imported all the same.
        for use in (lambda: scope["gone"](1), lambda: scope["also_gone"].attribute, lambda: scope["inner"]["key"],
                    lambda: list(scope["gone"]), lambda: scope["TABLE"].name):
            with self.assertRaises(AttributeError) as raised:
                use()
            self.assertIn("the code under test has no nowhere_at_all.", str(raised.exception))
        # What a test runner asks of every object of a module while it collects is no use of the name.
        self.assertIsNone(getattr(scope["gone"], "_pytestfixturefunction", None))
        self.assertFalse(hasattr(scope["gone"], "__test__"))


class CommandTests(unittest.TestCase):
    def entry(self, argv, files, **check):
        return {"name": "tests", "files": files, "check": {"name": "tests", "argv": argv, "capabilities": ["core"],
                                                           "role": "original", "compare": "exit", "timeout": 30, **check}}

    def test_a_pytest_command_runs_once_for_each_test_file_with_its_own_options(self):
        runs = original_replay.commands(self.entry(
            ["python", "-m", "pytest", "-x", "-k", "not slow", "tests", "--tb=short"], ["tests/a.py", "tests/b.py"],
            env={"PYTHONPATH": "."}), 45)
        self.assertEqual([file for file, _ in runs], ["tests/a.py", "tests/b.py"])
        # Every argument where it stands: the directory gives way to the file.
        # And no limit of failures after the command's own (-x): each test the command selects is asked.
        self.assertEqual(runs[0][1]["argv"], ["python", "-m", "pytest", "-x", "-k", "not slow", "tests/a.py", "--tb=short",
                                              "--maxfail=0"])
        # The replay's time limit, the check's environment, and none of the manifest's bookkeeping.
        self.assertEqual((runs[0][1]["timeout"], runs[0][1]["env"], runs[1][1]["name"]),
                         (45, {"PYTHONPATH": "."}, "tests :: tests/b.py"))
        self.assertFalse({"capabilities", "role"} & set(runs[0][1]))
        # A command that names no target and one that names the directory run a file alike: one command, so
        # that the second of two such checks does not run the file again.
        alike = [original_replay.commands(self.entry(argv, ["tests/a.py"]), 60)[0][1]["argv"]
                 for argv in (["pytest", "-q"], ["pytest", "-q", "tests"])]
        self.assertEqual(alike, [["pytest", "-q", "tests/a.py", "--maxfail=0"]] * 2)

    def test_a_command_that_selects_tests_of_a_file_keeps_its_selection_and_another_program_runs_once(self):
        runs = original_replay.commands(self.entry(
            ["pytest", "tests/a.py::test_one", "tests/a.py::test_two", "tests/b.py"], ["tests/a.py", "tests/b.py"]), 60,
            recovered_tests.places({"tests/a.py", "tests/b.py"}))
        self.assertEqual([check["argv"] for _, check in runs],
                         [["pytest", "tests/a.py::test_one", "tests/a.py::test_two", "--maxfail=0"],
                          ["pytest", "tests/b.py", "--maxfail=0"]])
        # What follows a "--" is no option: the limit stands before it.
        (run,) = original_replay.commands(self.entry(["pytest", "--maxfail", "2", "--", "tests"], ["tests/a.py"]), 60)
        self.assertEqual(run[1]["argv"], ["pytest", "--maxfail", "2", "--maxfail=0", "--", "tests/a.py"])
        (run,) = original_replay.commands(self.entry(["python", "tests/run_all.py"], ["tests/run_all.py"]), 60)
        self.assertEqual((run[0], run[1]["argv"], run[1]["name"]), (None, ["python", "tests/run_all.py"], "tests"))

    def test_a_runs_cases_are_read_as_test_functions(self):
        found = original_replay._functions("tests/test_a.py", {
            "tests.test_a::test_one": "passed", "tests.test_a::test_many[1]": "passed", "tests.test_a::test_many[2]": "failed",
            "tests.test_a::test_skip": "skipped", "tests.test_a.TestThing::test_method": "errors",
            "test_a::test_rootless": "passed", "tests.test_b::test_other": "failed"})
        self.assertEqual(found, {"tests/test_a.py::test_one": "passed", "tests/test_a.py::test_many": "failed",
                                 "tests/test_a.py::test_skip": "skipped", "tests/test_a.py::TestThing::test_method": "failed",
                                 "tests/test_a.py::test_rootless": "passed"})

    def test_a_test_is_judged_by_the_commands_that_pass_it_on_the_original(self):
        judged = lambda *runs: tuple(original_replay._judged(list(runs)).values())
        # (outcome on the original, outcome on the delivered code, whether the run there ended with a result)
        self.assertEqual(judged(("failed", "failed", True), ("passed", "passed", True)), ("passed", "passed", "same"))
        self.assertEqual(judged(("passed", "passed", True), ("passed", "skipped", True)), ("passed", "skipped", "regressed"))
        self.assertEqual(judged(("passed", "not_run", True)), ("passed", "not_run", "regressed"))   # gone, or not collected
        self.assertEqual(judged(("passed", "not_run", False)), ("passed", "not_run", "not_run"))    # nothing was learned
        # No command passes it on the original: no criterion, and it counts as replayed where a run
        # on the original reported it, whichever command came first.
        self.assertEqual(judged(("not_run", "passed", False), ("failed", "failed", True)), ("failed", "failed", "no_criterion"))
        self.assertEqual(judged(), ("not_run", "not_run", "no_criterion"))

    def test_no_run_of_a_replay_lasts_past_the_time_the_job_has_left(self):
        # A file started a minute before the job's end could run its whole limit (ten minutes, or the
        # owner's) past it.
        import time
        sleeps = {"name": "slow", "argv": [sys.executable, "-c", "import time; time.sleep(60)"], "timeout": 600}
        with tempfile.TemporaryDirectory(prefix="nanolize-replay-time-") as tree:
            started = time.time()
            files, _ = original_replay._side(tree, [(None, sleeps), (None, {**sleeps, "name": "next"})], until=started + 7)
            spent = time.time() - started
        # The first got the seven seconds that were left, not its ten minutes; the second was not started.
        self.assertEqual([file["status"] for file in files], ["timed_out", "not_started"])
        self.assertLess(spent, 30)
        self.assertGreaterEqual(spent, 5)

    def test_the_owners_setting_switches_the_replay_off_or_sets_a_files_time(self):
        self.assertEqual(original_replay.settings({}), {"seconds": original_replay.SECONDS})
        self.assertEqual(original_replay.settings({"original_replay": True}), {"seconds": original_replay.SECONDS})
        self.assertEqual(original_replay.settings({"original_replay": {"seconds": 30}}), {"seconds": 30})
        self.assertIsNone(original_replay.settings({"original_replay": False}))
        self.assertIsNone(original_replay.settings({"original_replay": {"enabled": False, "seconds": 30}}))
        for value in ("on", {"seconds": 0}, {"seconds": True}, {"enabled": "yes"}, {"limit": 3}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                original_replay.validated(value)
        self.assertEqual(original_replay.validated({"enabled": True, "seconds": 5}), {"enabled": True, "seconds": 5})


class Scene:
    """A project whose util check holds a test file that mixes public and coupled tests, converted,
    and a rewrite of it that lost a private module and changed one public behaviour."""
    FILES = {**project.PACKAGE, "tests/test_util.py": record_fixture.MIXED}
    RECOVER = True

    def arrange(self):
        """What a scene changes of the manifest before the conversion."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-replay-test-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        manifest = json.loads(json.dumps(project.MANIFEST))
        for check in manifest["checks"]:
            check["argv"] = [*PYTEST, check["argv"][-1]]
            check["env"] = {"PYTHONPATH": "."}
        self.manifest = manifest
        self.arrange()
        self.root = project.repository(self.base, self.FILES)
        graph, _ = graph_contract.convert(self.root, manifest, recover=self.RECOVER)
        self.plan = capabilities.plan_capabilities(self.root, graph, excluded=[])
        self.graph = graph
        # The rewrite: no pkg._util any more, limit under another module, and it clamps to 9 instead of 10.
        files = {name: text for name, text in project.PACKAGE.items() if name != "pkg/_util.py"}
        files["pkg/__init__.py"] = ('from .core import read, Reader\nfrom .core import limit\n\n'
                                    '__all__ = ["read", "Reader", "limit"]\n')
        files["pkg/core.py"] = (files["pkg/core.py"].replace("from ._util import clamp\n", "")
                                .replace("return clamp(len(name))", "return limit(len(name))")
                                + "\n\ndef limit(value, low=0, high=9):\n    return max(low, min(high, value))\n")
        candidate = Path(self.base) / "candidate"
        candidate.mkdir()
        self.candidate = project.repository(candidate, files)



class ReplayTests(Scene, unittest.TestCase):
    """A replay of a real test file on a copy of the original and of the rewrite. The check left
    acceptance whole (--no-recover): every test of it left, and the replay measures every one."""
    RECOVER = False

    def test_a_project_that_stops_at_its_first_failure_has_every_test_of_the_file_run(self):
        # Before: with -x among the project's addopts the delivered code's run of the file ended at its first
        # failure, and each test after it, which no run had reached, counted as one that passes no more.
        for tree in (self.root, self.candidate):
            (tree / "pytest.ini").write_text("[pytest]\naddopts = -x\n")
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        tests = {key.split("::", 1)[1]: (value["original"], value["candidate"], value["verdict"])
                 for key, value in record["checks"][0]["tests"].items()}
        self.assertEqual((tests["test_clamp"], tests["test_read"], tests["TestReader::test_public"]),
                         (("passed", "failed", "regressed"), ("passed", "passed", "same"), ("passed", "passed", "same")))
        self.assertEqual(record["summary"]["cases"], {"original": 7, "candidate": 7})
        self.assertEqual(original_replay.differences(record), ["tests/test_util.py::test_limit"])

    def test_a_replay_counts_what_passed_on_the_original_and_passes_no_more(self):
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        self.assertEqual(record["status"], "completed")
        (check,) = record["checks"]
        tests = {key.split("::", 1)[1]: (value["public"], value["original"], value["candidate"], value["verdict"])
                 for key, value in check["tests"].items()}
        self.assertEqual(tests, {
            # A private name the rewrite does not have fails the tests that use it, and only those:
            # the file is collected on the rewrite although its import of pkg._util fails.
            "test_clamp": (False, "passed", "failed", "regressed"),
            "test_through_helper": (False, "passed", "failed", "regressed"),
            "test_constant": (False, "passed", "failed", "regressed"),
            "TestReader::test_private": (False, "passed", "passed", "same"),
            # Public behaviour: limit(99) is 9 now; the other public tests still pass.
            "test_limit": (True, "passed", "failed", "regressed"),
            "test_read": (True, "passed", "passed", "same"),
            "TestReader::test_public": (True, "passed", "passed", "same")})
        self.assertEqual(record["summary"]["public"], {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1})
        self.assertEqual(record["summary"]["coupled"], {"tests": 4, "replayed": 4, "original_passed": 4, "candidate_passed": 1, "regressed": 3})
        self.assertEqual((record["summary"]["files"], record["summary"]["files_without_result"],
                          record["summary"]["cases"]), (1, 0, {"original": 7, "candidate": 7}))
        self.assertEqual(original_replay.differences(record), ["tests/test_util.py::test_limit"])
        # What others read of it: counts by group and by capability, and no name of a check, a file or a test.
        shown = original_replay.view(record)
        self.assertEqual(shown["capabilities"], {"util": {group: record["summary"][group] for group in original_replay.GROUPS}})
        self.assertEqual(shown["capabilities"]["util"]["public"],
                         {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1})
        # Every test that uses only the public interface left acceptance with the check: none is a criterion again.
        self.assertEqual(shown["summary"]["public_interface"], {"tests": 3, "left": 3, "kept": 0, "set_aside": 0})
        self.assertFalse(any(word in json.dumps(shown) for word in ("util tests", "test_limit", "tests/test_util.py")))
        # Neither tree was touched: the replay ran in copies.
        self.assertEqual((self.root / "tests/test_util.py").read_text(), record_fixture.MIXED)
        self.assertEqual((self.candidate / "tests/test_util.py").read_text(), project.PACKAGE["tests/test_util.py"])

    def test_a_copy_is_no_checkout_also_when_the_tree_is_a_linked_worktree(self):
        # A job's worktrees are linked worktrees, whose .git is a file that names the job's repository.
        # Before: only a .git directory was taken from a copy, so a test that ran git in the copy of a
        # job's tree read and wrote the job's own repository.
        linked = self.base / "linked"
        subprocess.run(["git", "-C", str(self.candidate), "worktree", "add", "--quiet", "--detach", str(linked)],
                       check=True, capture_output=True)
        self.assertTrue((linked / ".git").is_file())
        seen, real = [], verification.run_each

        def run_each(root, checks, stop=None):
            seen.append((Path(root).name, os.path.lexists(Path(root) / ".git")))
            return real(root, checks, stop)

        with patch.object(verification, "run_each", run_each):
            record = original_replay.run(self.plan, self.root, linked, seconds=120)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(sorted(set(seen)), [("candidate", False), ("original", False)])
        self.assertEqual(record["summary"]["public"]["regressed"], 1)  # and the replay measures what it measured
        self.assertTrue((linked / ".git").is_file())  # the tree itself keeps what it is

    def test_a_test_whose_file_did_not_run_on_the_delivered_code_is_not_run_and_no_difference(self):
        # A replay that ends with the job's time leaves the second side unstarted. Every test that passed on
        # the original was then listed as a behaviour difference: "0 of 3 public tests pass on the delivered code".
        from unittest.mock import patch
        real = original_replay._side

        def out_of_time(tree, runs, until=None):
            if Path(tree).name == "candidate":
                return [{"file": file, "status": "not_started", "cases": None, "duration_seconds": 0} for file, _ in runs], {}
            return real(tree, runs, until)
        with patch.object(original_replay, "_side", out_of_time):
            record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        tests = record["checks"][0]["tests"]
        self.assertEqual({test["verdict"] for test in tests.values()}, {"not_run"})
        self.assertEqual(record["summary"]["public"], {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 0, "regressed": 0})
        self.assertEqual((original_replay.differences(record), record["summary"]["files_without_result"]), ([], 1))

        # A file that did run on the delivered code and reported nothing of a test is another matter: the test
        # passed on the original and does not pass there.
        def one_lost(tree, runs, until=None):
            files, outcomes = real(tree, runs, until)
            if Path(tree).name == "candidate":
                outcomes.pop("tests/test_util.py::test_read")
            return files, outcomes
        with patch.object(original_replay, "_side", one_lost):
            record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        lost = record["checks"][0]["tests"]["tests/test_util.py::test_read"]
        self.assertEqual((lost["candidate"], lost["verdict"]), ("not_run", "regressed"))

    def test_a_test_that_is_a_criterion_again_is_counted_apart_and_one_the_original_fails_is_no_difference(self):
        outcome = original_checks.outcome(self.plan["manifest"]["original_checks"])
        outcome["checks"][0]["tests"]["tests/test_util.py::test_limit"] = {"state": "kept", "public": True, "by": "recovered"}
        record = original_replay.run(self.plan, self.candidate, self.candidate, seconds=120, record=outcome)
        tests = record["checks"][0]["tests"]
        # Replayed on a tree that lacks pkg._util as its "original": what does not pass there is no criterion.
        self.assertEqual(tests["tests/test_util.py::test_clamp"]["verdict"], "no_criterion")
        self.assertEqual((record["summary"]["kept"]["tests"], record["summary"]["public"]["tests"]), (1, 2))
        self.assertEqual(record["summary"]["public"]["regressed"], 0)


class RecoveredReplayTests(Scene, unittest.TestCase):
    """The same project converted as it is by default: the check is taken apart by test function, its
    public tests are recovered into checks of the manifest, and a second file of it that uses the
    public interface alone stays a check as it stands. What the replay measures is what left."""
    FILES = {**Scene.FILES, "tests/test_limits.py": "from pkg import limit\n\n\ndef test_top():\n    assert limit(11) == 10\n"}

    def arrange(self):
        self.manifest["checks"][1]["argv"].append("tests/test_limits.py")

    def test_what_the_conversion_recovered_is_a_criterion_and_no_left_out_test_of_the_replay(self):
        (entry,) = self.plan["manifest"]["original_checks"]
        self.assertEqual(entry["left_out"], "split")
        went = {test["id"].split("::", 1)[1]: test["disposition"] for test in entry["tests"]}
        self.assertEqual(went, {"test_top": "kept", "test_limit": "recovered", "test_read": "recovered",
                                "TestReader::test_public": "recovered", "TestReader::test_private": "migrate",
                                "test_clamp": "internal", "test_through_helper": "internal", "test_constant": "internal"})
        # No record of a job is given: the states are those the plan starts a job from.
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        (check,) = record["checks"]
        # The file whose tests are all criteria as they stand is the job's own check: it is not run again.
        self.assertEqual((check["not_replayed"], [file["file"] for file in check["files"]]),
                         (["tests/test_limits.py"], ["tests/test_util.py"]))
        self.assertEqual((record["summary"]["files"], record["summary"]["files_not_replayed"]), (1, 1))
        tests = {key.split("::", 1)[1]: (value["state"], value["original"], value["candidate"])
                 for key, value in check["tests"].items()}
        self.assertEqual(tests["test_top"], ("kept", "not_run", "not_run"))
        # A recovered test shares its file with tests that left, so it ran with the file. It counts as the
        # criterion it is, never as a public test that left: the rewrite's limit of 9 is no difference
        # of the replay here (the recovered check is what fails a candidate for it).
        self.assertEqual(tests["test_limit"], ("kept", "passed", "failed"))
        self.assertEqual(record["summary"]["public"], {"tests": 0, "replayed": 0, "original_passed": 0, "candidate_passed": 0, "regressed": 0})
        self.assertEqual(record["summary"]["kept"], {"tests": 4, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1})
        self.assertEqual(original_replay.differences(record), [])
        self.assertEqual(original_replay.view(record)["capabilities"]["util"]["public"]["tests"], 0)
        # What left: the test marked for migration, which is coupled; the internal ones are set aside
        # (they ran with the file and count in no group, although they pass no more).
        self.assertEqual(tests["test_clamp"], ("excluded", "passed", "failed"))
        self.assertEqual(record["summary"]["coupled"], {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0})
        self.assertEqual(record["summary"]["set_aside"], 3)

    def test_what_others_read_counts_every_group_by_capability_and_says_where_the_public_tests_are(self):
        # Before: per capability the view gave the public tests that left acceptance and nothing else. The
        # default conversion recovers every such test, so each row was 0 beside totals that counted the
        # tests that ran (tqdm: 84 criteria again and 24 coupled tests in the totals, six rows of 0), and
        # the totals said "public: 0 tests" where the record of the left-out checks counts 84 public tests.
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        shown = original_replay.view(record)
        self.assertEqual(shown["capabilities"], {"util": {
            "public": {"tests": 0, "replayed": 0, "original_passed": 0, "candidate_passed": 0, "regressed": 0},
            "coupled": {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0},
            # One of the four is in the file that was not run again (test_top): the job's own check runs
            # it, the replay knows nothing of it, and the row says so instead of "3 of 4 pass on the original".
            "kept": {"tests": 4, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1}}})
        # One capability here: its row is the totals.
        self.assertEqual({group: shown["summary"][group] for group in original_replay.GROUPS}, shown["capabilities"]["util"])
        # The tests that use only the public interface, as the record of the left-out checks counts them,
        # and where the replay counts them: none left acceptance, all four are criteria again.
        kept = self.plan["selection"]["kept"]
        outcome = original_checks.outcome(self.plan["manifest"]["original_checks"], kept, self.plan["checks"])
        self.assertEqual(outcome["summary"]["public"], 4)
        self.assertEqual(shown["summary"]["public_interface"], {"tests": 4, "left": 0, "kept": 4, "set_aside": 0})
        self.assertFalse(any(word in json.dumps(shown) for word in ("util tests", "test_limit", "tests/test_util.py")))
        # A public test whose check left with the capabilities it belongs to is set aside, and counted as that.
        outcome["checks"][0]["tests"]["tests/test_limits.py::test_top"] = {
            "state": "excluded", "public": True, "reason": original_checks.OUTSIDE}
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120, record=outcome)
        self.assertEqual(record["summary"]["public_interface"], {"tests": 4, "left": 0, "kept": 3, "set_aside": 1})

    def test_a_migrated_test_is_still_asked_itself_and_a_file_with_nothing_left_is_not_run(self):
        kept = self.plan["selection"]["kept"]
        outcome = original_checks.outcome(self.plan["manifest"]["original_checks"], kept, self.plan["checks"])
        private = "tests/test_util.py::TestReader::test_private"
        # The design wrote a test that stands for it: the original test is replayed as the coupled test it is.
        outcome["checks"][0]["tests"][private] = {"state": "migrated", "public": False, "by": "contract-reader-1"}
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120, record=outcome)
        self.assertEqual(record["summary"]["coupled"], {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0})
        self.assertEqual(record["checks"][0]["tests"][private]["state"], "migrated")
        # Its designer left it out with a reason: nothing of the check is left to measure, and no file runs.
        outcome["checks"][0]["tests"][private] = {"state": "excluded", "public": False, "reason": "Reads a private method."}
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120, record=outcome)
        (check,) = record["checks"]
        self.assertEqual((check["files"], check["not_replayed"]), ([], ["tests/test_limits.py", "tests/test_util.py"]))
        self.assertEqual((record["status"], record["summary"]["files"], record["summary"]["files_not_replayed"],
                          record["summary"]["cases"]), ("completed", 0, 2, {"original": 0, "candidate": 0}))
        self.assertEqual({group: record["summary"][group]["tests"] for group in original_replay.GROUPS},
                         {"public": 0, "coupled": 0, "kept": 4})
        self.assertEqual(record["summary"]["set_aside"], 4)


class SharedFileReplayTests(Scene, unittest.TestCase):
    """Two checks that were left out name one test file: a check of that file and a check of the whole
    test directory, which also holds what pytest reads beside the tests."""
    FILES = {**Scene.FILES, "tests/conftest.py": "import pytest\n", "tests/helper.py": "VALUE = 1\n"}
    RECOVER = False

    def arrange(self):
        self.manifest["checks"].append({"name": "all tests", "argv": [*PYTEST, "tests"], "env": {"PYTHONPATH": "."},
                                        "capabilities": ["core", "util", "report"]})
        # The two checks are written as owners write them: alike in what they run, not in everything.
        self.manifest["checks"][1]["inputs"] = ["tests/test_util.py"]

    def test_a_file_that_two_checks_name_runs_once_and_its_tests_count_once(self):
        first, second = self.plan["manifest"]["original_checks"]
        self.assertEqual((first["name"], second["name"], second["files"]),
                         ("util tests", "all tests", ["tests/conftest.py", "tests/helper.py", "tests/test_core.py",
                                                      "tests/test_report.py", "tests/test_util.py"]))
        self.assertEqual(("inputs" in first["check"], "inputs" in second["check"]), (True, False))
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        one, whole = record["checks"]
        # The file of both checks ran under the first, although one entry declares inputs and the other
        # does not: the command is the same. A file that holds no test (conftest.py, a helper module) is
        # not run as a test file, and is no "test file that was not run" either.
        self.assertEqual(([file["file"] for file in one["files"]], one["replayed_before"]), (["tests/test_util.py"], []))
        self.assertEqual(([file["file"] for file in whole["files"]], whole["replayed_before"], whole["not_replayed"]),
                         (["tests/test_core.py", "tests/test_report.py"], ["tests/test_util.py"], []))
        self.assertEqual((record["summary"]["files"], record["summary"]["cases"]), (3, {"original": 9, "candidate": 9}))
        # Nine test functions, not sixteen; the shared ones have the same outcome under both checks.
        self.assertEqual((record["summary"]["public"], record["summary"]["coupled"]), (
            {"tests": 5, "replayed": 5, "original_passed": 5, "candidate_passed": 4, "regressed": 1},
            {"tests": 4, "replayed": 4, "original_passed": 4, "candidate_passed": 1, "regressed": 3}))
        self.assertEqual(one["tests"], {key: test for key, test in whole["tests"].items() if key in one["tests"]})
        self.assertEqual(original_replay.differences(record), ["tests/test_util.py::test_limit"])
        self.assertEqual({name: counts["public"]["tests"] for name, counts in original_replay.view(record)["capabilities"].items()},
                         {"core": 5, "report": 5, "util": 5})


class TwoCommandReplayTests(Scene, unittest.TestCase):
    """Two checks that were left out run one test file with two commands: the same suite under two
    settings of the environment. The rewrite keeps a public behaviour under one of them only."""
    FILE = "tests/test_util.py"
    FILES = {**Scene.FILES, FILE: (
        "import os\nfrom pkg import limit, read\nfrom pkg._util import clamp\n\n\n"
        # The original clamps to 10 and the rewrite to 9: the same under the ordinary size, not under the large one.
        "def test_limit():\n    size = 10 if os.environ.get('SIZE') == 'large' else 2\n    assert limit(size) == size\n\n\n"
        "def test_read():\n    assert read({'a': 1}, 'a') == 1\n\n\n"
        "def test_large_only():\n    assert os.environ.get('SIZE') == 'large'\n\n\n"
        "def test_clamp():\n    assert clamp(1) == 1\n")}
    RECOVER = False

    def arrange(self):
        checks = self.manifest["checks"]
        (whole,) = [check for check in checks if check["argv"][-1] == self.FILE]
        checks.remove(whole)
        checks += [{**whole, "name": name, "env": {**whole["env"], "SIZE": name}} for name in ("ordinary", "large")]

    def test_a_test_that_two_commands_run_is_judged_under_each_and_counts_once_in_either_order(self):
        # Before: a test kept the outcome of the first command that reported it on each side, so the same
        # trees gave no public difference with the ordinary check first and one with the large check first.
        entries = self.plan["manifest"]["original_checks"]
        self.assertEqual([entry["name"] for entry in entries], ["ordinary", "large"])
        records = {}
        for order in ("ordinary first", "large first"):
            record = records[order] = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
            with self.subTest(order=order):
                # Both commands ran the file: they are not the same command.
                self.assertEqual([([file["file"] for file in check["files"]], check["replayed_before"])
                                  for check in record["checks"]], [([self.FILE], []), ([self.FILE], [])])
                tests = {key.split("::", 1)[1]: (value["original"], value["candidate"], value["verdict"])
                         for key, value in record["checks"][0]["tests"].items()}
                self.assertEqual(tests, {
                    # Passes on the original under both commands and on the rewrite under one: a difference.
                    "test_limit": ("passed", "failed", "regressed"),
                    "test_read": ("passed", "passed", "same"),
                    # The original passes it under one command alone, and so does the rewrite: under the
                    # other it is no criterion, whichever of the two ran first.
                    "test_large_only": ("passed", "passed", "same"),
                    # Lost under both commands: one test that passes no more, not two.
                    "test_clamp": ("passed", "failed", "regressed")})
                self.assertEqual(record["checks"][0]["tests"], record["checks"][1]["tests"])
                self.assertEqual((record["summary"]["public"], record["summary"]["coupled"]), (
                    {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1},
                    {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 0, "regressed": 1}))
                self.assertEqual(original_replay.differences(record), [self.FILE + "::test_limit"])
            entries.reverse()
        self.assertEqual(records["ordinary first"]["summary"], records["large first"]["summary"])

    def test_a_command_whose_run_on_the_delivered_code_gave_no_result_leaves_its_tests_unanswered(self):
        # The second command's run on the delivered code is not started any more (the job's time is spent).
        real, calls = original_replay._side, []

        def second_unstarted(tree, runs, until=None):
            calls.append(Path(tree).name)
            if Path(tree).name == "candidate" and calls.count("candidate") == 2:
                return [{"file": file, "status": "not_started", "cases": None, "duration_seconds": 0} for file, _ in runs], {}
            return real(tree, runs, until)
        with patch.object(original_replay, "_side", second_unstarted):
            record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        tests = {key.split("::", 1)[1]: (value["original"], value["candidate"], value["verdict"])
                 for key, value in record["checks"][0]["tests"].items()}
        self.assertEqual(tests, {
            # Under the ordinary command it passes on both sides; under the large one nothing was learned.
            # It passes on the delivered code only where every command the original passes it under says so.
            "test_limit": ("passed", "not_run", "not_run"),
            "test_read": ("passed", "not_run", "not_run"),
            "test_large_only": ("passed", "not_run", "not_run"),
            # What one command showed stands, whatever the other could not show.
            "test_clamp": ("passed", "failed", "regressed")})
        self.assertEqual((record["summary"]["public"], record["summary"]["files_without_result"]),
                         ({"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 0, "regressed": 0}, 1))


class HelperReplayTests(Scene, unittest.TestCase):
    """A left-out check whose command names one test file. The file imports a helper module that lies
    beside it, and pytest reads the conftest.py above it before the file; each of the two imports, at
    its top, a name of the project that the rewrite does not have."""
    FILE, HELPER, SHARED = "tests/test_util.py", "tests/util_fixtures.py", "tests/conftest.py"
    FILES = {**project.PACKAGE,
             FILE: ("from pkg import limit, read\nfrom util_fixtures import LOW, bounded\n\n\n"
                    "def test_limit():\n    assert limit(3) == 3\n\n\n"
                    "def test_read():\n    assert read({'a': LOW}, 'a') == 0\n\n\n"
                    "def test_bounded():\n    assert bounded(99) == 10\n\n\n"
                    "def test_top(top):\n    assert top == 1\n"),
             HELPER: "from pkg._util import clamp\n\nLOW = 0\n\n\ndef bounded(value):\n    return clamp(value)\n",
             SHARED: "import pytest\nfrom pkg.report import helper\n\n\n@pytest.fixture\ndef top():\n    return helper()\n"}
    RECOVER = False

    def setUp(self):
        super().setUp()
        # The rewrite has no pkg._util (Scene), and no pkg.report.helper either.
        report = self.candidate / "pkg/report.py"
        report.write_text(report.read_text().replace("def helper():\n    return 1\n\n\n", ""))
        self.assertNotIn("helper", report.read_text())

    def test_the_modules_a_test_file_brings_with_it_are_the_originals_on_both_sides_with_their_imports_made_safe(self):
        # The manifest's record lists what the command names: the test file alone.
        (entry,) = self.plan["manifest"]["original_checks"]
        self.assertEqual((entry["name"], entry["files"]), ("util tests", [self.FILE]))
        # Before: only the listed file was put into the two trees. The helper module and the conftest.py
        # were whatever the delivered code held, with their imports as they stood: an import of a name
        # the rewrite does not have stopped the collection of the whole file, and every test of it
        # passed no more, the two that use no such name too.
        expected = {"test_limit": ("passed", "passed", "same"), "test_read": ("passed", "passed", "same"),
                    # A name the rewrite does not have fails the tests that use it through the helper
                    # module or through a fixture of the conftest.py, and only those.
                    "test_bounded": ("passed", "failed", "regressed"), "test_top": ("passed", "failed", "regressed")}
        held = {"as the original has them": {name: self.FILES[name] for name in (self.HELPER, self.SHARED)},
                # The delivered code's own files of these names are never what runs.
                "its own": {self.HELPER: "LOW = 5\n\n\ndef bounded(value):\n    return 10\n", self.SHARED: "import nothing_here\n"},
                "none": {}}
        for case, files in held.items():
            for name in (self.HELPER, self.SHARED):
                (self.candidate / name).unlink(missing_ok=True)
            for name, text in files.items():
                (self.candidate / name).write_text(text)
            with self.subTest(delivered_code_holds=case):
                record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
                (check,) = record["checks"]
                # Neither is a test file of the check: one run on each side, of the file its command names.
                self.assertEqual([(file["file"], file["original"]["status"], file["candidate"]["status"])
                                  for file in check["files"]], [(self.FILE, "passed", "failed")])
                self.assertEqual({key.split("::", 1)[1]: (value["original"], value["candidate"], value["verdict"])
                                  for key, value in check["tests"].items()}, expected)
                self.assertEqual(record["summary"]["cases"], {"original": 4, "candidate": 4})
                # Neither tree was touched: the replay ran in copies.
                self.assertEqual({name: (self.candidate / name).read_text() for name in files}, files)
                self.assertEqual((self.root / self.HELPER).read_text(), self.FILES[self.HELPER])

    def test_only_test_side_files_are_brought_never_a_module_of_the_project(self):
        # What a test file imports of the project is the code under test: each side keeps its own.
        staged, real = [], original_replay._stage

        def stage(tree, original, files, roots):
            staged.append((Path(tree).name, list(files)))
            return real(tree, original, files, roots)
        with patch.object(original_replay, "_stage", stage):
            original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        self.assertEqual(staged, [(side, [self.FILE, self.HELPER, self.SHARED]) for side in ("original", "candidate")])


class HelperUsedAtImportReplayTests(Scene, unittest.TestCase):
    """The limit of the import guard: a test file that uses, while it is imported, a name its helper
    module lacks. The helper's placeholder is harmless only until the helper itself is imported."""
    FILE, HELPER = "tests/test_util.py", "tests/util_fixtures.py"
    FILES = {**project.PACKAGE,
             FILE: ("import pytest\nfrom pkg import limit, read\nfrom util_fixtures import cases\n\n\n"
                    "@pytest.mark.parametrize('value', cases())\ndef test_cases(value):\n    assert value in (1, 2)\n\n\n"
                    "def test_limit():\n    assert limit(3) == 3\n\n\n"
                    "def test_read():\n    assert read({'a': 0}, 'a') == 0\n"),
             HELPER: "from pkg._util import clamp\n\n\ndef cases():\n    return [clamp(1), clamp(2)]\n"}
    RECOVER = False

    def test_a_helpers_missing_name_used_while_the_test_file_is_imported_still_stops_the_whole_file(self):
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        (check,) = record["checks"]
        (file,) = check["files"]
        self.assertEqual((file["original"]["status"], file["candidate"]["status"], file["candidate"]["cases"]["errors"]),
                         ("passed", "failed", 1))
        # The helper is imported (its own import of pkg._util is guarded), but calling it at the test
        # file's top uses the missing name once the helper is loaded: the file is not collected, and the
        # two tests that use nothing the rewrite lacks pass no more with it.
        self.assertEqual({key.split("::", 1)[1]: (value["original"], value["candidate"], value["verdict"])
                          for key, value in check["tests"].items()},
                         dict.fromkeys(("test_cases", "test_limit", "test_read"), ("passed", "not_run", "regressed")))
        # The documentation states this limit where it describes the helper modules; it said, without
        # it, that a helper's missing name fails the tests that use it.
        text = " ".join((Path(__file__).resolve().parents[1] / "docs" / "graph-rewrite.md").read_text().split())
        self.assertNotIn("a helper module that imports a name the delivered code does not have fails the tests that use it",
                         text)
        self.assertIn("a test file that uses a helper's missing name at its own top", text)


class StagingTests(unittest.TestCase):
    """What a replay puts into one of its copies (_stage) is written into that copy and nowhere else,
    whatever a test that ran there before left in the way."""
    SOURCE = "from pkg import limit\n\n\ndef test_limit():\n    assert limit(1) == 1\n"
    FILE, SHARED = "tests/test_a.py", "tests/conftest.py"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-replay-stage-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original, self.tree, self.outside = self.base / "original", self.base / "copy", self.base / "outside"
        for directory in (self.original / "tests", self.tree / "tests", self.tree / "pkg", self.outside):
            directory.mkdir(parents=True)
        for name in (self.FILE, self.SHARED):
            (self.original / name).write_text(self.SOURCE)
            (self.tree / name).write_text("as the copy held it\n")
        (self.tree / "pkg/core.py").write_text("PRODUCTION = 1\n")
        (self.outside / "kept.txt").write_text("outside\n")
        self.staged = original_replay.guarded(self.SOURCE, {"pkg"})

    def stage(self, *files):
        original_replay._stage(self.tree, self.original, files, {"pkg"})

    def elsewhere(self):
        """Everything a staged file must never reach: what lies outside the copy, and the copy's own
        production file."""
        return ({path.relative_to(self.outside).as_posix(): path.read_text() for path in self.outside.rglob("*")
                 if path.is_file()}, (self.tree / "pkg/core.py").read_text())

    def assert_own_file(self, name):
        """The copy holds the staged file itself at ``name``: a regular file, reached through no link."""
        path = self.tree / name
        self.assertEqual(path.read_text(), self.staged)
        self.assertFalse(any(part.is_symlink() for part in (path, *path.parents)), name)
        self.assertEqual(path.stat().st_nlink, 1)

    def test_a_link_where_a_staged_file_goes_is_taken_out_of_the_copy_and_never_written_through(self):
        # Before: the file was written with write_text, which follows a link. A test of an earlier check
        # (or the code under test it calls) can leave one at a path a later check stages: the conftest.py
        # and the helper modules too, since a check's files are staged with what they bring.
        untouched = self.elsewhere()
        places = {"a file outside the copy": lambda place: os.symlink(self.outside / "kept.txt", place),
                  "no file yet, outside the copy": lambda place: os.symlink(self.outside / "made.txt", place),
                  "the copy's own production file": lambda place: os.symlink("../pkg/core.py", place),
                  # Not a link to follow, but the same file under another name: written in place, it changes there too.
                  "a second name of a file outside": lambda place: os.link(self.outside / "kept.txt", place)}
        for case, plant in places.items():
            for name in (self.FILE, self.SHARED):
                (self.tree / name).unlink()
                plant(self.tree / name)
            with self.subTest(the_link_leads_to=case):
                self.stage(self.FILE, self.SHARED)
                self.assertEqual(self.elsewhere(), untouched)
                self.assert_own_file(self.FILE)
                self.assert_own_file(self.SHARED)

    def test_a_link_or_a_file_where_a_directory_of_a_staged_file_has_to_be_is_taken_out_too(self):
        untouched = self.elsewhere()
        deep = "tests/unit/test_b.py"
        (self.original / "tests/unit").mkdir()
        (self.original / deep).write_text(self.SOURCE)

        def emptied():
            for path in (self.tree / "tests", self.tree / "tests/unit"):
                if path.is_symlink() or path.is_file():
                    path.unlink()
                elif path.is_dir():
                    shutil.rmtree(path)
        places = {"a directory outside the copy": lambda: os.symlink(self.outside, self.tree / "tests"),
                  "the copy's own package": lambda: os.symlink("pkg", self.tree / "tests"),
                  "a file": lambda: (self.tree / "tests").write_text("no directory\n"),
                  "a link one directory further down": lambda: ((self.tree / "tests").mkdir(),
                                                              os.symlink(self.outside, self.tree / "tests/unit"))}
        for case, plant in places.items():
            emptied()
            plant()
            with self.subTest(in_the_way=case):
                self.stage(self.FILE, deep)
                self.assertEqual(self.elsewhere(), untouched)
                self.assertEqual(sorted(path.name for path in (self.tree / "pkg").iterdir()), ["core.py"])
                self.assert_own_file(self.FILE)
                self.assert_own_file(deep)

    def test_a_name_that_is_no_path_inside_the_copy_is_refused_and_a_staged_file_keeps_its_permissions(self):
        untouched = self.elsewhere()
        (self.original.parent / "above.py").write_text(self.SOURCE)
        for name in ("../above.py", "tests/../../above.py", str(self.original.parent / "above.py")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.stage(name)
        self.assertEqual((self.elsewhere(), sorted(path.name for path in self.base.iterdir())),
                         (untouched, ["above.py", "copy", "original", "outside"]))
        # A directory where the file has to be is refused as well: nothing of the copy is removed for it.
        (self.tree / self.SHARED).unlink()
        (self.tree / self.SHARED).mkdir()
        (self.tree / self.SHARED / "data.txt").write_text("kept\n")
        with self.assertRaises(OSError):
            self.stage(self.SHARED)
        self.assertEqual((self.tree / self.SHARED / "data.txt").read_text(), "kept\n")
        # The copy's file of that name gives the staged one its permissions: a test file that is run as a program stays one.
        (self.tree / self.FILE).chmod(0o750)
        self.stage(self.FILE)
        self.assert_own_file(self.FILE)
        self.assertEqual((self.tree / self.FILE).stat().st_mode & 0o777, 0o750)


class PlantedLink(Scene):
    """Two left-out checks run one test file, and a test of it, run for the first, replaces a file of
    the delivered code's copy with a link to a path outside both copies (PLACE): what the second check
    stages there next must not be written through it."""
    FILE = "tests/test_util.py"
    FILES = {**project.PACKAGE,
             "tests/conftest.py": "import pytest\n\n\n@pytest.fixture\ndef one():\n    return 1\n",
             FILE: ("import os\nfrom pkg import read\nfrom pkg._util import clamp\n\n\n"
                    "def test_clamp():\n    assert clamp(1) == 1\n\n\n"
                    "def test_read(one):\n    assert read({'a': one}, 'a') == 1\n\n\n"
                    # What a test, or the code under test it calls, can do in the tree it runs in.
                    "def test_plant():\n    place, target = os.environ['PLACE'], os.environ['PLANT']\n"
                    "    if os.path.basename(os.getcwd()) == 'candidate' and not os.path.islink(place):\n"
                    "        os.remove(place)\n        os.symlink(target, place)\n")}
    RECOVER = False

    def arrange(self):
        self.outside = self.base / "outside-every-tree.txt"
        checks = self.manifest["checks"]
        (whole,) = [check for check in checks if check["argv"][-1] == self.FILE]
        checks.remove(whole)
        checks += [{**whole, "name": name, "env": {**whole["env"], "SIZE": name, "PLACE": self.PLACE,
                                                    "PLANT": str(self.outside)}} for name in ("first", "second")]

    def test_what_a_later_check_stages_is_not_written_through_a_link_an_earlier_checks_test_left(self):
        # Before: the second check's staging wrote the original's file through the link, outside both
        # copies (for the conftest.py since a check's files are staged with what they bring).
        record = original_replay.run(self.plan, self.root, self.candidate, seconds=120)
        self.assertFalse(os.path.lexists(self.outside), self.outside.read_text()[:80] if self.outside.exists() else "")
        # Both checks ran the file on both sides, and the second ran the staged files, not what the link
        # led to: the test that needs the conftest.py's fixture passes under both.
        self.assertEqual([[(file["original"]["status"], file["candidate"]["status"]) for file in check["files"]]
                          for check in record["checks"]], [[("passed", "failed")]] * 2)
        tests = {key.split("::", 1)[1]: value["verdict"] for key, value in record["checks"][1]["tests"].items()}
        self.assertEqual(tests, {"test_clamp": "regressed", "test_read": "same", "test_plant": "same"})


class PlantedConftestReplayTests(PlantedLink, unittest.TestCase):
    PLACE = "tests/conftest.py"  # staged since a check's files are staged with what they bring


class PlantedTestFileReplayTests(PlantedLink, unittest.TestCase):
    PLACE = "tests/test_util.py"  # the check's own file


class ScriptReplayTests(Scene, unittest.TestCase):
    """A left-out check whose command is no pytest run of files: a script that runs its own tests. The
    delivered code has a file of that name too, with other content."""
    SCRIPT = "tests/check_limit.py"
    FILES = {**Scene.FILES, SCRIPT: "from pkg import limit\n\n\ndef test_limit():\n    assert limit(99) == 10\n\n\ntest_limit()\n"}
    RECOVER = False

    def test_a_command_that_is_no_pytest_run_runs_the_originals_test_files_on_both_sides(self):
        # The replay staged only the files that had a run of their own. A command that is one run without a
        # file had none, so the delivered code's own file of that name ran: passed, where the original's
        # test fails on the changed behaviour.
        (self.candidate / self.SCRIPT).write_text("print('nothing is tested here')\n")
        script = {"name": "limit script", "files": [self.SCRIPT], "left_out": "private_structure", "names": ["pkg._util.clamp"],
                  "check": {"name": "limit script", "argv": [sys.executable, self.SCRIPT], "env": {"PYTHONPATH": "."},
                            "capabilities": ["util"]},
                  "tests": [{"id": self.SCRIPT + "::test_limit", "coupled": False}]}
        plan = capabilities.plan_capabilities(self.root, {**self.graph, "original_checks": [script]}, excluded=[])
        record = original_replay.run(plan, self.root, self.candidate, seconds=120)
        (check,) = record["checks"]
        self.assertEqual([(file["file"], file["original"]["status"], file["candidate"]["status"]) for file in check["files"]],
                         [(None, "passed", "failed")])
        # Neither tree was touched: the delivered code still has its own file.
        self.assertEqual((self.candidate / self.SCRIPT).read_text(), "print('nothing is tested here')\n")


class Node(nodes.Scheduler):
    """The suite's scheduler, whose node is this machine, made as far from the job's process as a real
    node is: ``private``, the temporary directory of that process, is away while a batch runs.
    ``roots``: the tree each batch was told to run in (the probe names none)."""

    def __init__(self, private, **faults):
        super().__init__(**faults)
        self.private, self.roots = Path(private), []

    def __call__(self, argv):
        if argv[0] != "sbatch":
            return super().__call__(argv)
        request = json.loads((Path(argv[-1]).parent / "request.json").read_text())
        self.roots += [request["arguments"]["root"]] if "root" in request["arguments"] else []
        away = self.private.with_name(self.private.name + "-of-another-machine")
        self.private.rename(away)
        try:
            return super().__call__(argv)
        finally:
            away.rename(self.private)


class NodeReplayTests(Scene, unittest.TestCase):
    """A replay in a job whose checks run on a compute node (check_executor): its test files run there
    too. The suite's scheduler runs a batch on this machine, which sees what no node sees: the
    temporary directory of the job's process. A replay that kept its copies there would pass here
    and measure nothing on a cluster. So that directory is one of the test's own, which is away
    while a batch runs (Node), and the job's directory stands for the storage a job shares with
    its nodes."""
    RECOVER = False

    def setUp(self):
        super().setUp()
        self.job, self.private = self.base / "job", self.base / "temporary"
        self.job.mkdir()
        self.private.mkdir()
        # keep_alive 0: every batch is a scheduler job of its own, which the scheduler here runs as it is submitted.
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 0}}
        self.settle("slurm", confirmed=True, node=nodes.HERE)
        for patcher in (patch.dict(os.environ), patch.object(tempfile, "tempdir", str(self.private)),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_executor, "_command", nodes.unreachable)):  # a replay gets its scheduler in its place
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; these tests decide themselves

    def settle(self, kind, **state):
        """The job has settled where its checks run."""
        (self.job / check_executor.STATE).write_text(json.dumps({"kind": kind, "requested": "auto", "reason": "test", **state}))

    def replay(self, scheduler):
        """The replay inside a tool of the job, where a delivery makes it: its batches go to ``scheduler``."""
        with patch.object(check_executor, "_command", scheduler), check_executor.active(self.config):
            return original_replay.run(self.plan, self.root, self.candidate, seconds=120)

    def kept(self):
        """What the job's directory holds."""
        return sorted(path.name for path in self.job.iterdir())

    def test_a_replay_whose_test_files_run_on_a_node_makes_its_copies_where_the_node_sees_them(self):
        # Before: the copies were made in the temporary directory of the job's process, and the node was
        # told to run every test file there. A node has a temporary directory of its own: no run
        # could start on either side, and the replay recorded, as completed, that none of the tests
        # passes on the original.
        scheduler = Node(self.private)
        record = self.replay(scheduler)
        self.assertEqual([request["function"] for request in scheduler.requests], ["run_each", "run_each"])
        (file,) = record["checks"][0]["files"]
        self.assertEqual((file["original"]["status"], file["candidate"]["status"]), ("passed", "failed"))
        # It counts what a replay of the same trees counts on this machine (ReplayTests).
        self.assertEqual((record["summary"]["public"], record["summary"]["coupled"]), (
            {"tests": 3, "replayed": 3, "original_passed": 3, "candidate_passed": 2, "regressed": 1},
            {"tests": 4, "replayed": 4, "original_passed": 4, "candidate_passed": 1, "regressed": 3}))
        self.assertEqual((record["summary"]["files"], record["summary"]["files_without_result"], record["summary"]["cases"]),
                         (1, 0, {"original": 7, "candidate": 7}))
        # Every tree a batch was told to run in lay in the job's directory, which a job whose checks
        # run on a node shares with it (check_executor.detect), and none in a temporary directory.
        self.assertEqual([Path(root).name for root in scheduler.roots], ["original", "candidate"])
        for root in scheduler.roots:
            self.assertTrue(Path(root).is_relative_to(self.job), root)
            self.assertFalse(Path(root).is_relative_to(self.private), root)

    def test_a_test_file_whose_batch_got_no_gpu_is_not_run_and_the_other_files_are_replayed(self):
        # G4: a left-out check may declare GPUs, and its file is then a batch that asks for them. Before: a
        # scheduler that gave that batch none ended the whole replay as failed (_NotStarted), also for the
        # files that need no GPU.
        scripts = {"tests/check_limit.py": None, "tests/check_limit_on_gpu.py": 1}
        for name in scripts:
            for tree in (self.root, self.candidate):
                (tree / name).write_text("from pkg import limit\n\n\ndef test_limit():\n    assert limit(99) == 10\n\n\ntest_limit()\n")
        entries = [{"name": name, "files": [name], "left_out": "private_structure", "names": ["pkg._util.clamp"],
                    "check": {"name": name, "argv": [sys.executable, name], "env": {"PYTHONPATH": "."},
                              "capabilities": ["util"], **({"gpus": gpus} if gpus else {})},
                    "tests": [{"id": name + "::test_limit", "coupled": False}]} for name, gpus in scripts.items()]
        self.plan = capabilities.plan_capabilities(self.root, {**self.graph, "original_checks": entries}, excluded=[])
        scheduler = nodes.NoGpus(refusing=True)
        record = self.replay(scheduler)
        self.assertEqual(record["status"], "completed")
        plain, on_gpu = record["checks"]
        # The file that needs no GPU ran on both sides; the other did not run on either, and says why.
        self.assertEqual([(file["original"]["status"], file["candidate"]["status"]) for file in plain["files"]],
                         [("passed", "failed")])
        self.assertEqual([(file["original"], file["candidate"]) for file in on_gpu["files"]],
                         [({"status": "not_run", "cases": None, "reason": "no_gpu_within_wait_limit"},) * 2])
        self.assertNotIn("reason", plain["files"][0]["original"])
        # Nothing was observed of its test on the original, so it is no criterion; it is never counted as passed.
        (test,) = on_gpu["tests"].values()
        self.assertEqual((test["original"], test["candidate"], test["verdict"]), ("not_run", "not_run", "no_criterion"))
        self.assertEqual(record["summary"]["files_without_result"], 2)  # one file, on both sides
        # Each batch that asked for a GPU was refused, and every other batch ran.
        asked = [any(part.startswith("--gpus=") for part in argv) for argv in scheduler.ran("sbatch")]
        self.assertEqual((asked.count(True), [request["function"] for request in scheduler.requests]),
                         (2, ["run_each", "run_each"]))

    def test_the_copies_a_node_was_given_are_gone_when_the_replay_ends_and_when_no_node_takes_a_batch(self):
        self.replay(Node(self.private))
        self.assertEqual((self.kept(), list(self.private.iterdir())), ([check_executor.BATCHES, check_executor.STATE], []))
        # No node takes a batch. The replay a delivery makes says that it failed, which fails no
        # delivery, and the copies it had made for the node are gone as well.
        refusing = Node(self.private, refuse=True)
        with patch.object(check_executor, "_command", refusing), check_executor.active(self.config):
            failed = original_replay.replay(self.config, self.plan, self.job, self.candidate, None)
        self.assertEqual(failed, {"schema_version": 1, "status": "failed", "reason": "_NotStarted"})
        (root,) = refusing.roots
        self.assertTrue(Path(root).is_relative_to(self.job), root)
        self.assertFalse(Path(root).parent.exists())
        self.assertEqual((self.kept(), list(self.private.iterdir())), ([check_executor.BATCHES, check_executor.STATE], []))

    def unstarted(self, seen):
        """In the place of a side's runs (original_replay._side): no file is started, and ``seen`` is
        told the tree the side would have run in."""
        def side(tree, runs, until=None):
            seen(Path(tree))
            return [{"file": file, "status": "not_started", "cases": None, "duration_seconds": 0} for file, _ in runs], {}
        return patch.object(original_replay, "_side", side)

    def test_what_a_replay_whose_worker_was_killed_left_behind_is_gone_before_the_next_ones_copies_are_made(self):
        # A copy of the delivered code as it was then: nothing of it may be in a tree the next replay runs in.
        shared = self.job / original_replay.TREES
        (shared / "nanolize-replay-left" / "candidate" / "pkg").mkdir(parents=True)
        (shared / "nanolize-replay-left" / "candidate" / "pkg" / "_util.py").write_text(project.PACKAGE["pkg/_util.py"])
        held = []
        with self.unstarted(lambda tree: held.append(sorted(path.name for path in shared.glob("*/*")))):
            self.replay(nodes.unreachable)
        self.assertEqual(held, [["candidate", "original"]] * 2)  # this replay's two copies, and nothing else
        self.assertEqual(self.kept(), [check_executor.STATE])

    def test_what_a_killed_replay_left_is_gone_also_when_the_jobs_checks_have_moved_to_this_machine(self):
        # Before: the leftovers went only when the next replay's files went to a node again. A job whose
        # checks were moved to this machine after that kept two copies of the repository in its directory.
        shared = self.job / original_replay.TREES
        (shared / "nanolize-replay-left" / "candidate" / "pkg").mkdir(parents=True)
        (shared / "nanolize-replay-left" / "candidate" / "pkg" / "_util.py").write_text(project.PACKAGE["pkg/_util.py"])
        self.settle("local", confirmed=False)
        with self.unstarted(lambda tree: None):
            self.replay(nodes.unreachable)
        self.assertEqual(self.kept(), [check_executor.STATE])
        # And for a job that this process keeps here by the variable, whatever it had settled.
        (shared / "nanolize-replay-left").mkdir(parents=True)
        self.settle("slurm", confirmed=True, node=nodes.HERE)
        with self.unstarted(lambda tree: None), patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            self.replay(nodes.unreachable)
        self.assertEqual(self.kept(), [check_executor.STATE])

    def test_a_replay_whose_test_files_run_here_keeps_its_copies_in_the_temporary_directory(self):
        # As it always did: nothing of a replay is put into the directory of a job whose checks run on
        # this machine, or of one that this process keeps here (the variable).
        trees = []
        here = [("original", self.private, [check_executor.STATE]), ("candidate", self.private, [check_executor.STATE])]
        with self.unstarted(lambda tree: trees.append((tree.name, tree.parent.parent, self.kept()))):
            with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
                self.replay(nodes.unreachable)
            self.settle("local", confirmed=False)
            self.replay(nodes.unreachable)
        self.assertEqual(trees, here + here)
        self.assertEqual((self.kept(), list(self.private.iterdir())), ([check_executor.STATE], []))


class JobTests(unittest.TestCase):
    """A job that delivers: the replay it makes afterwards, what its result and report say of it, and
    that nothing of the delivery depends on it."""
    for _name in ("setUp", "git", "write_runner", "controller", "selection", "wait", "private", "assert_original_unchanged"):
        locals()[_name] = getattr(execution_fixture.ExecutionTests, _name)

    # The original reads a key from anything that answers ``in`` and ``[]``; the fixture's rewrite asks
    # for ``.get``. The job's own check never gives it a list, so only these tests see the difference.
    TESTS = ("from core import read\n\n\ndef test_reads():\n    assert read({'x': 0}, 'x', 9) == 0\n\n\n"
             "def test_a_list_has_no_keys():\n    assert read(['a', 'b'], 1, 9) == 9\n\n\n"
             "def test_shape():\n    assert read.__code__.co_argcount == 3\n")

    def left_out(self):
        (self.root / "tests/test_structure.py").write_text(self.TESTS)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Tests that a conversion would leave out")
        self.original_head = self.git("rev-parse", "HEAD")
        file = "tests/test_structure.py"
        self.manifest["original_checks"] = [{
            "name": "structure tests", "files": [file], "left_out": "private_structure", "names": ["core._cache"],
            "check": {"name": "structure tests", "capabilities": ["core"], "argv": [*PYTEST, file], "env": {"PYTHONPATH": "."}},
            "tests": [{"id": file + "::test_reads", "coupled": False}, {"id": file + "::test_a_list_has_no_keys", "coupled": False},
                      {"id": file + "::test_shape", "coupled": True}]}]

    def deliver(self, key, **settings):
        from test_execution_installation import ExecutionInstallationTests
        controller = self.controller(installation_checks=ExecutionInstallationTests.installation_checks(self), **settings)
        return self.wait(controller, controller.submit(self.selection(controller), key), timeout=180)

    def test_a_delivery_replays_the_left_out_tests_and_reports_what_passes_no_more(self):
        self.left_out()
        result = self.deliver("replayed")
        # The replay decides nothing: the status is the one the left-out checks alone give the job.
        self.assertEqual((result["status"], result["result"]["verification_status"]), ("completed_with_gaps", "checks_passed"))
        shown = result["result"]["original_replay"]
        self.assertEqual((shown["status"], shown["summary"]["public"], shown["summary"]["coupled"]), (
            "completed", {"tests": 2, "replayed": 2, "original_passed": 2, "candidate_passed": 1, "regressed": 1},
            {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0}))
        none = {"tests": 0, "replayed": 0, "original_passed": 0, "candidate_passed": 0, "regressed": 0}
        by_group = {"public": {"tests": 2, "replayed": 2, "original_passed": 2, "candidate_passed": 1, "regressed": 1},
                    "coupled": {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0}, "kept": none}
        self.assertEqual(shown["capabilities"], {"core": by_group})
        # The owner's record names the test; what others read of the job does not.
        saved = json.loads(self.private(result, original_replay.FILE).read_text())
        self.assertEqual(saved["differences"], ["tests/test_structure.py::test_a_list_has_no_keys"])
        self.assertFalse(any(word in json.dumps(result) for word in ("structure tests", "test_a_list_has_no_keys")))
        events = [event["phase"] for event in result["events"]]
        self.assertLess(events.index("original_replay"), events.index("completed"))
        # The report says it for the whole delivery and where the capability is read.
        site = json.loads(self.private(result, "report-site.json").read_text())
        data = json.loads((Path(site["site_dir"]) / "data.json").read_text())
        self.assertEqual(data["summary"]["original_replay"]["summary"]["public"]["regressed"], 1)
        core = next(node for node in data["nodes"] if node["id"] == "core")
        self.assertEqual(core["original_checks"]["replay"], by_group)
        # No author was called again and nothing was repaired for it: the measure came after the last call.
        self.assertEqual((result["result"]["attempts"], result["result"]["repair"]["completed_repairs"]), (1, 0))
        self.assert_original_unchanged()

    def test_an_owner_switches_the_replay_off_and_a_replay_that_runs_out_of_time_fails_no_delivery(self):
        self.left_out()
        off = self.deliver("off", original_replay=False)
        self.assertEqual((off["status"], off["result"]["original_replay"]), ("completed_with_gaps", {"status": "off"}))
        self.assertNotIn("original_replay", [event["phase"] for event in off["events"]])
        # A test command that does not end, and one second for it: both runs stop at the limit, nothing
        # is counted as passed, and the delivery is what it was.
        self.manifest["original_checks"][0]["check"]["argv"] = [sys.executable, "-c", "import time; time.sleep(60)"]
        self.manifest["original_checks"][0]["files"] = []
        slow = self.deliver("slow", original_replay={"seconds": 1})
        shown = slow["result"]["original_replay"]
        self.assertEqual((slow["status"], shown["status"], shown["summary"]["files_without_result"],
                          shown["summary"]["public"]["original_passed"], shown["summary"]["public"]["regressed"]),
                         ("completed_with_gaps", "completed", 2, 0, 0))
        with self.assertRaisesRegex(ValueError, "original_replay"):
            self.controller(original_replay={"seconds": 0})

    def test_a_job_without_left_out_checks_makes_no_replay(self):
        result = self.deliver("none")
        self.assertEqual(result["status"], "succeeded")
        self.assertNotIn("original_replay", result["result"])
        self.assertFalse(self.private(result, original_replay.FILE).exists())


class ControllerJobTests(unittest.TestCase):
    """A job that a controller agent drives: the replay comes after its last decision, and nothing of
    it is in what the agent is given."""
    for _name in ("setUp", "git", "write_runner", "controller", "selection", "wait", "private", "direct_job",
                  "assert_original_unchanged", "parts_contract", "body_runner", "scripted_runner", "drive", "journal"):
        locals()[_name] = getattr(tools.JobToolTests, _name)
    follow = staticmethod(tools.JobToolTests.follow)
    left_out = JobTests.left_out
    TESTS = JobTests.TESTS

    def test_the_agent_that_delivers_is_told_nothing_of_the_replay(self):
        self.left_out()
        job, result, contexts = self.drive(self.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["original_replay"]["summary"]["public"],
                         {"tests": 2, "replayed": 2, "original_passed": 2, "candidate_passed": 1, "regressed": 1})
        # What the deliver call returned to the agent, and everything the agent was shown in any round.
        delivered = next(entry for entry in self.journal(job) if entry["tool"] == "deliver")
        self.assertFalse(any(word in json.dumps([delivered.get("result"), contexts])
                             for word in ("original_replay", "regressed", "test_a_list_has_no_keys")))
        # The gap that the left-out checks are is the agent's to know; it is listed like any other.
        self.assertIn("original_checks_not_verified", delivered["result"]["gaps"])


class NodeJobTests(unittest.TestCase):
    """A whole job whose checks run on a compute node that does not see the temporary directory of the
    job's process (Node): the replay its delivery makes."""
    for _name in ("setUp", "git", "write_runner", "controller", "selection", "private", "explain", "direct_job"):
        locals()[_name] = getattr(execution_fixture.ExecutionTests, _name)
    left_out = JobTests.left_out
    TESTS = JobTests.TESTS

    def test_a_delivery_whose_checks_run_on_a_node_replays_there_and_counts_what_the_same_delivery_counts_here(self):
        self.left_out()
        temporary = self.base / "temporary"
        temporary.mkdir()
        scheduler = Node(temporary)
        self.addCleanup(scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(tempfile, "tempdir", str(temporary)),
                        patch.object(check_executor, "_command", scheduler),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this job's scheduler is the test's
        # The job runs in this process, where the test's scheduler stands in the scheduler's place, and
        # every batch is a scheduler job of its own, which that scheduler runs as it is submitted.
        controller = self.controller(check_executor={"kind": "auto", "keep_alive": 0})
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        # Before: both runs of the test file ended without a result on the node, and the delivery said that
        # none of the two public tests passes on the original. Now it counts what JobTests counts here.
        saved = json.loads(self.private(job, original_replay.FILE).read_text())
        self.assertEqual((saved["status"], saved["summary"]["public"], saved["summary"]["coupled"],
                          saved["summary"]["files_without_result"], saved["differences"]), (
            "completed", {"tests": 2, "replayed": 2, "original_passed": 2, "candidate_passed": 1, "regressed": 1},
            {"tests": 1, "replayed": 1, "original_passed": 1, "candidate_passed": 1, "regressed": 0}, 0,
            ["tests/test_structure.py::test_a_list_has_no_keys"]))
        self.assertEqual(result["result"]["original_replay"]["summary"], saved["summary"])
        # The replay's two batches came last, each for a copy in the job's directory, and of all the
        # job's batches none was told to run in a tree outside that directory.
        directory = Path(os.path.realpath(self.private(job, ".")))
        roots = [Path(os.path.realpath(root)) for root in scheduler.roots]
        self.assertEqual([request["function"] for request in scheduler.requests][-2:], ["run_each", "run_each"])
        self.assertEqual([root.name for root in roots[-2:]], ["original", "candidate"])
        self.assertEqual({root.parent.parent for root in roots[-2:]}, {directory / original_replay.TREES})
        self.assertEqual([root for root in roots if not root.is_relative_to(directory)], [])
        # The copies went with the replay.
        self.assertFalse((directory / original_replay.TREES).exists())


if __name__ == "__main__":
    unittest.main()
