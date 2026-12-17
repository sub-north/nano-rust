# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A trial also runs its sampled checks in the reduced tree, the original without what the selection removes.

One run's only test check of the selected capability failed in the job's scope baseline 75 minutes into the
job, for something no static check reads (a module that a setup file names in a string). The selection could
no longer be corrected then. The trial makes the same tree before the Submit.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_trial, scope_baseline
from nanolize.capabilities import plan_capabilities

# A check that reports its cases: one of them is skipped where the removed module is not there, and the run passes.
CASES = """import importlib.util, sys
there = importlib.util.find_spec("pkg.plugins.extra") is not None
open(sys.argv[-1], "w").write('<testsuite><testcase classname="t" name="plain"/><testcase classname="t" name="with_extra">'
                              + ("" if there else '<skipped message="extra is not there"/>') + "</testcase></testsuite>")
"""
CORE = """import importlib


def run(value):
    return value * 2


def load(name):
    return importlib.import_module("pkg.plugins." + name).NAME
"""


class TrialScopeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        for name, text in (
                ("src/pkg/__init__.py", ""), ("src/pkg/core.py", CORE), ("src/pkg/plugins/__init__.py", ""),
                ("src/pkg/plugins/extra.py", "NAME = 'extra'\n"), ("src/pkg/util.py", "def twice(value):\n    return value * 2\n"),
                # It reaches the removed module through a name in a string: no import statement names it.
                ("tests/check_core.py", "from pkg.core import load, run\nassert run(2) == 4 and load('extra') == 'extra'\nprint('core ok')\n"),
                ("tests/check_util.py", "from pkg.util import twice\nassert twice(2) == 4\nprint('util ok')\n"),
                ("src/pkg/cases.py", "VALUE = 1\n"), ("tests/check_cases.py", CASES),
                ("tests/check_extra.py", "import pkg.plugins.extra\n")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

        def check(name, script, capabilities, *more):
            return {"name": name, "argv": [sys.executable, "-B", "tests/" + script, *more], "env": {"PYTHONPATH": "src"},
                    "capabilities": capabilities, "timeout": 60}
        self.manifest = {
            "schema_version": 1, "name": "Trial scope fixture", "goal": "Keep the core",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True,
                              "paths": ["src/pkg/__init__.py", "src/pkg/core.py", "src/pkg/plugins/__init__.py"]},
                             {"id": "util", "label": "Util", "parent": "app", "paths": ["src/pkg/util.py"]},
                             {"id": "cases", "label": "Cases", "parent": "app", "paths": ["src/pkg/cases.py"]},
                             {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/pkg/plugins/extra.py"]}],
            "checks": [check("core-test", "check_core.py", ["core"]), check("util-test", "check_util.py", ["util"]),
                       check("cases-test", "check_cases.py", ["cases"], "{junit_path}"),
                       check("extra-test", "check_extra.py", ["extra"])]}
        self.whole = plan_capabilities(self.root, self.manifest, excluded=[])
        self.plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def trial(self, plan=None, **settings):
        return check_trial.run(self.root, plan or self.plan, allow_execution=True,
                               settings={"state_root": str(self.state), "run_seconds": 300, **settings})

    def test_a_check_that_passes_on_the_original_and_fails_without_what_the_selection_removes_is_named(self):
        self.assertTrue(scope_baseline.applies(self.plan))
        record = self.trial()
        scope = record["scope"]
        self.assertEqual((scope["status"], scope["sound"], scope["unread"], scope["tree"]["removed_source"]),
                         ("tried", True, [], 1))
        rows = {row["name"]: row for row in scope["checks"]}
        self.assertEqual({name: (row["on_original"], row["in_reduced_tree"], row.get("fails_for_scope")) for name, row in rows.items()},
                         {"core-test": ("passed", "failed", True), "util-test": ("passed", "passed", None),
                          # It ends as a pass there and a case that passed on the original was skipped: the freeze of a
                          # job counts that as failing for the scope (scope_baseline.lost_cases), and so does the trial.
                          "cases-test": ("passed", "lost_cases", True)})
        self.assertEqual((rows["cases-test"]["lost_cases"], rows["cases-test"]["lost_cases_count"], rows["cases-test"]["missing"]),
                         (["t::with_extra"], 1, None))
        # What its output names as missing, and whose that is: read by the job's own reader of a scope baseline.
        self.assertEqual(rows["core-test"]["missing"], {"module": "pkg.plugins.extra", "capabilities": ["extra"]})
        self.assertIn("No module named 'pkg.plugins.extra'", " ".join(rows["core-test"]["output_tail"]))
        self.assertNotIn("scope_output", str(record))  # what it printed is read, not kept
        self.assertNotIn("scope_cases", str(record))  # and so are the cases by name
        # The capabilities to keep, as a plan takes them for ``locked``; a plan with them has nothing left to say.
        self.assertEqual((sorted(scope["failing"]), scope["failing_count"], scope["capabilities"]),
                         (["cases-test", "core-test"], 2, ["extra"]))
        self.assertEqual(scope["locked"], [*(self.plan.get("locked") or []), "extra"])
        kept = plan_capabilities(self.root, self.manifest, excluded=[], locked=scope["locked"])
        self.assertFalse(scope_baseline.applies(kept))
        # The trial of the original is what it was: the runs in the reduced tree are no items of it and fail nothing.
        self.assertEqual(sorted((item["kind"], item["name"], item["outcome"]) for item in record["items"]),
                         [("check", "cases-test", "passed"), ("check", "core-test", "passed"), ("check", "util-test", "passed"),
                          ("import_probe", "trial-import-cases", "passed"), ("import_probe", "trial-import-core", "passed"),
                          ("import_probe", "trial-import-util", "passed")])
        self.assertEqual((record["status"], record["summary"]["failed"], record["summary"]["items"]), ("completed", 0, 6))
        # Nothing of the reduced tree stays, and nothing was made in the checkout.
        folder = Path(record["record_path"]).parent
        self.assertEqual(sorted(entry.name for entry in folder.iterdir() if entry.name in ("source", "reduced")), [])
        self.assertEqual(subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=self.root, capture_output=True,
                                        text=True, check=True).stdout, "")
        self.assertEqual(subprocess.run(["git", "worktree", "list"], cwd=self.root, capture_output=True, text=True,
                                        check=True).stdout.count("\n"), 1)
        # A review's receipt carries it in brief (latest), with the record's path for the rest.
        told = check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"])["scope"]
        self.assertEqual(told, {key: scope[key] for key in ("status", "sound", "failing", "failing_count", "capabilities", "locked")})

    def test_a_pass_that_prints_something_else_or_runs_fewer_tests_there_fails_for_the_scope_as_at_a_freeze(self):
        # Three checks that end as a pass in the reduced tree. One is compared by its output and prints another line
        # without the removed module: a job's freeze calls that a regression (verification.compare_result), so the
        # trial that said "passed" sent a host into a job that stops there. One prints its tree's own path and an
        # object's address, which differ between any two trees: that is no finding. One is a runner that says
        # how many tests it ran, and ran fewer.
        there = "import importlib.util\nthere = importlib.util.find_spec('pkg.plugins.extra') is not None\n"
        for name, text in (
                ("src/pkg/out.py", "V = 1\n"), ("tests/check_out.py", there + "print('plugins:', 'extra' if there else 'none')\n"),
                ("src/pkg/where.py", "V = 1\n"), ("tests/check_where.py", "import os\nprint('tree', os.getcwd(), object())\n"),
                ("src/pkg/count.py", "V = 1\n"),
                ("tests/check_count.py", there + "print('Ran %d tests in 0.01s' % (2 if there else 1))\n")):
            (self.root / name).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "more"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        check = lambda name, script, capability, **more: {
            "name": name, "argv": [sys.executable, "-B", "tests/" + script], "env": {"PYTHONPATH": "src"},
            "capabilities": [capability], "timeout": 60, **more}
        manifest = {**self.manifest,
                    "capabilities": [*self.manifest["capabilities"],
                                     *({"id": name, "label": name, "parent": "app", "paths": ["src/pkg/%s.py" % name]}
                                       for name in ("out", "where", "count"))],
                    "checks": [*self.manifest["checks"], check("out-test", "check_out.py", "out", compare="output"),
                               check("where-test", "check_where.py", "where", compare="output"),
                               check("count-test", "check_count.py", "count")]}
        record = self.trial(plan_capabilities(self.root, manifest, excluded=["extra"]))
        rows = {row["name"]: row for row in record["scope"]["checks"]}
        self.assertEqual({name: (rows[name]["on_original"], rows[name]["in_reduced_tree"], rows[name].get("fails_for_scope"))
                          for name in ("out-test", "where-test", "count-test")},
                         {"out-test": ("passed", "output_differs", True), "where-test": ("passed", "passed", None),
                          "count-test": ("passed", "fewer_tests", True)})
        self.assertEqual((rows["out-test"]["streams"], rows["out-test"]["missing"], rows["out-test"]["output_tail"]),
                         (["stdout"], None, ["plugins: none"]))
        self.assertEqual(rows["count-test"]["tests_ran"], {"on_original": 2, "in_reduced_tree": 1})
        self.assertEqual(sorted(record["scope"]["failing"]), ["cases-test", "core-test", "count-test", "out-test"])
        self.assertEqual(record["summary"]["failed"], 0)  # on the original all of them pass
        for kept in ("scope_printed", "scope_ran", "scope_steady", "_trees"):
            self.assertNotIn(kept, str(record))  # read for the comparison, not kept
        self.assertNotIn("output_not_judged", rows["out-test"])  # the original printed the same twice: it is the scope's

    def test_an_output_that_is_not_steady_on_the_original_is_no_finding_of_the_scope(self):
        # Honest output checks that print something else in any two runs: the time, the process's number, the
        # name of a directory. The selection removes nothing they use. Before, each read ``output_differs`` and
        # failed for the scope, where a job of the same plan only sets such a check aside as unstable; a host was
        # sent to make the trial again and to keep capabilities for nothing.
        # Inside a sandbox a check has a process namespace and a temporary directory of its own, where the number
        # alone repeats and a directory may not be made: each script prints beside it what no two runs share.
        scripts = {"time": "import time\nprint('built at', time.time())\n",
                   "pid": "import os, time\nprint('pid', os.getpid(), 'up', time.monotonic_ns())\n",
                   "made": "import os, tempfile\nprint('wrote', os.path.join(tempfile.gettempdir(), os.urandom(6).hex()))\n"}
        for name, text in scripts.items():
            (self.root / ("src/pkg/m_%s.py" % name)).write_text("V = 1\n")
            (self.root / ("tests/check_%s.py" % name)).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "more"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        manifest = {**self.manifest,
                    "capabilities": [*self.manifest["capabilities"],
                                     *({"id": name, "label": name, "parent": "app", "paths": ["src/pkg/m_%s.py" % name]}
                                       for name in scripts)],
                    "checks": [*self.manifest["checks"],
                               *({"name": name + "-test", "argv": [sys.executable, "-B", "tests/check_%s.py" % name],
                                  "env": {"PYTHONPATH": "src"}, "capabilities": [name], "timeout": 60, "compare": "output"}
                                 for name in scripts)]}
        plan = plan_capabilities(self.root, manifest, excluded=["extra"])
        record = self.trial(plan)
        rows = {row["name"]: row for row in record["scope"]["checks"]}
        for name in scripts:
            row = rows[name + "-test"]
            self.assertEqual((row["on_original"], row["in_reduced_tree"], row.get("fails_for_scope"), row.get("streams"),
                              row.get("output_not_judged")), ("passed", "passed", None, ["stdout"], check_trial.UNSTEADY), name)
        self.assertEqual(sorted(record["scope"]["failing"]), ["cases-test", "core-test"])  # what the scope does break
        self.assertEqual(record["scope"]["capabilities"], ["extra"])
        # Where the trial's time does not reach the second run on the original, nothing is said of whose the
        # difference is: the row says that the run was not made, and fails nothing.
        real, calls = check_trial.trial_items, []

        def once(root, checks, limit):
            calls.append((Path(root).parent.name, [each["name"] for each in checks]))
            if len(calls) > 1 and Path(root).parent.name == "source" and all(each["name"].endswith("-test") for each in checks) \
                    and any(name == "reduced" for name, _ in calls):
                return [{"name": each["name"], "status": "not_run", "exit_code": None, "reason": check_trial.TIME_ENDED}
                        for each in checks]
            return real(root, checks, limit)
        with patch.object(check_trial, "trial_items", once):
            late = {row["name"]: row for row in self.trial(plan)["scope"]["checks"]}
        self.assertEqual((late["time-test"]["in_reduced_tree"], late["time-test"].get("fails_for_scope"),
                          late["time-test"]["output_not_judged"]), ("passed", None, check_trial.NOT_REPEATED))
        # The second run is of the checks that differed and of no other, in the original's copy, after the reduced tree's.
        self.assertEqual(calls[-1], ("source", ["time-test", "pid-test", "made-test"]))

    def kept_whole(self, **check):
        """The fixture with a library that the selection keeps whole as the original's, a table beside it and
        the library's own check, which reads the table (the checks of kept code still run); nothing is removed.
        ``check``: more of that check's entry."""
        for name, text in (("src/lib/a.py", "A = 1\n"), ("src/lib/table.json", '{"v": 1}\n'),
                           ("tests/check_lib.py", "import json\nassert json.load(open('src/lib/table.json'))['v'] == 1\nprint('lib ok')\n")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "library"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        manifest = {**self.manifest,
                    "capabilities": [*self.manifest["capabilities"], {"id": "lib", "label": "Library", "parent": "app", "paths": ["src/lib"]}],
                    "checks": [*self.manifest["checks"], {"name": "lib-test", "argv": [sys.executable, "-B", "tests/check_lib.py"],
                                                          "capabilities": ["lib"], "timeout": 60, **check}],
                    "carry": ["src/lib/a.py"], "carried_capabilities": [{"capability": "lib", "reason": "needed_by_scope"}]}
        return plan_capabilities(self.root, manifest, excluded=[], locked=["lib"])

    def test_a_check_that_needs_a_file_beside_kept_code_fails_in_the_reduced_tree_and_is_told_the_file(self):
        # The library is kept whole as the original's, so it has no author and nobody is lent its table: no
        # candidate holds it. Before, the reduced tree kept the table (and with nothing removed there was no
        # reduced tree at all): the check passed in a trial and failed on every candidate.
        plan = self.kept_whole()
        self.assertEqual((plan["selection"]["removed"], scope_baseline.kept_alone(plan)), ([], {"src/lib/table.json": ["lib"]}))
        scope = self.trial(plan)["scope"]
        rows = {row["name"]: row for row in scope["checks"]}
        self.assertEqual((rows["lib-test"]["on_original"], rows["lib-test"]["in_reduced_tree"], rows["lib-test"].get("fails_for_scope")),
                         ("passed", "failed", True))
        # The file, and the capability it goes with, which is kept already: nothing to lock, the file to carry.
        self.assertEqual(rows["lib-test"]["missing"], {"file": "src/lib/table.json", "capabilities": [], "kept_with": ["lib"]})
        self.assertEqual((scope["failing"], scope["capabilities"]), (["lib-test"], []))
        # Carried with its capability it is in every candidate, and the plan has no such part.
        carried = {**plan["manifest"], "carry": ["src/lib/a.py", "src/lib/table.json"]}
        self.assertFalse(scope_baseline.applies(plan_capabilities(self.root, carried, excluded=[], locked=["lib"])))

    def test_a_file_beside_kept_code_that_is_a_check_s_input_makes_no_reduced_tree(self):
        # The table is the check's declared input: the seal keeps it in every candidate. The plan alone cannot
        # say that, so its own answer is yes; the trial asks with the seal's files and makes no tree that would
        # be the original again.
        plan = self.kept_whole(inputs=["src/lib/table.json"])
        self.assertTrue(scope_baseline.applies(plan))
        self.assertEqual(sorted(check_trial._sealed(self.root, plan) & {"src/lib/table.json", "src/lib/a.py"}),
                         ["src/lib/a.py", "src/lib/table.json"])
        with patch.object(check_trial, "_reduced", side_effect=AssertionError("no reduced tree is made")):
            record = self.trial(plan)
        self.assertNotIn("scope", record)
        self.assertEqual(record["summary"]["failed"], 0)

    def test_a_selection_that_removes_no_source_has_no_such_part(self):
        self.assertFalse(scope_baseline.applies(self.whole))
        record = self.trial(self.whole)
        self.assertNotIn("scope", record)
        self.assertNotIn("scope", check_trial.latest(self.state / "jobs", self.root, self.whole["git_head"]))
        self.assertEqual(record["summary"]["items"], 8)

    def test_everything_of_the_original_comes_first_and_no_run_in_the_reduced_tree_is_counted_with_it(self):
        # A recipe that takes most of the trial's time. The reduced tree is prepared by the same recipe: before,
        # that ran right after the original's and took the time of the original's own checks.
        recipe = {"name": "build", "argv": [sys.executable, "-c", "pass"], "timeout": 60}
        took = lambda seconds, staging: lambda root, checks, limit: [
            {"name": each["name"], "status": "passed", "exit_code": 0, "staging_seconds": staging, "output_tail": [],
             "duration_seconds": seconds if each["name"] == "build" else 1.0} for each in checks]
        with patch.object(check_trial, "trial_items", took(20.0, 0.0)):
            tight = self.trial(prepare_checks=[recipe], run_seconds=30)
        self.assertEqual({item["outcome"] for item in tight["items"]}, {"passed"})  # every item of the original was tried
        self.assertEqual((len(tight["items"]), tight["scope"]), (7, {"status": "not_tried", "reason": check_trial.TIME_ENDED}))
        # With time for both: the reduced tree's recipe and its three checks ran, after the original's seven items.
        # Their staging is staging and their commands' time is the commands', in the record's two totals.
        told = []
        with patch.object(check_trial, "trial_items", took(2.0, 3.0)):
            record = check_trial.run(self.root, self.plan, allow_execution=True,
                                     tell=lambda stage, items, **facts: told.append((stage, [item["kind"] for item in items])),
                                     settings={"state_root": str(self.state), "run_seconds": 300, "prepare_checks": [recipe]})
        self.assertEqual((record["scope"]["status"], len(record["scope"]["checks"])), ("tried", 3))
        self.assertEqual((record["run_duration_seconds"], record["staging_duration_seconds"]), (2.0 + 6 + 2.0 + 3, 3.0 * 11))
        # What a call that reads on is told never counts a run of the reduced tree among the trial's items.
        stages = [stage for stage, _ in told]
        self.assertEqual((stages[-2:], max(len(kinds) for _, kinds in told), {kind for _, kinds in told for kind in kinds}),
                         (["scope_tree", "scope_checks"], 7, {"preparation", "import_probe", "check"}))
        self.assertLess(stages.index("installation") if "installation" in stages else stages.index("checks"),
                        stages.index("scope_tree"))

    def test_a_reduced_tree_that_the_recipes_do_not_prepare_or_the_time_does_not_reach_is_said(self):
        needs = {"name": "needs-extra", "timeout": 60,
                 "argv": [sys.executable, "-c", "import pathlib, sys; sys.exit(0 if pathlib.Path('src/pkg/plugins/extra.py').exists() else 3)"]}
        record = self.trial(prepare_checks=[needs])
        self.assertEqual((record["scope"]["status"], record["scope"]["recipe"]), ("not_prepared", "needs-extra"))
        self.assertEqual(check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"])["scope"],
                         {"status": "not_prepared", "recipe": "needs-extra"})  # the receipt's short form says why
        # A recipe that writes a file Git does not ignore: a job judges nothing in such a tree, and the trial neither.
        writes = {"name": "writes", "timeout": 60, "argv": [sys.executable, "-c", "open('generated.txt', 'w').write('x')"]}
        self.assertEqual(self.trial(prepare_checks=[writes])["scope"], {"status": "not_prepared", "reason": check_trial.CHANGED_TREE})
        self.assertEqual({item["name"]: item["outcome"] for item in record["items"]}["needs-extra"], "passed")  # on the original
        self.assertEqual(record["summary"]["failed"], 0)
        # A recipe that fails on the original: nothing is tried in a tree it would not prepare either.
        breaks = {"name": "breaks", "argv": [sys.executable, "-c", "raise SystemExit(3)"], "timeout": 60}
        self.assertEqual(self.trial(prepare_checks=[breaks])["scope"], {"status": "not_tried", "reason": check_trial.EARLIER_FAILED})
        # The trial's time ends before the reduced tree's checks: they are not tried, and nothing is said to fail.
        spent = lambda root, checks, limit: [
            {"name": each["name"], "status": "not_run", "exit_code": None, "reason": check_trial.TIME_ENDED}
            if Path(root).parent.name == "reduced"
            else {"name": each["name"], "status": "passed", "exit_code": 0, "duration_seconds": 1.0, "output_tail": []}
            for each in checks]
        with patch.object(check_trial, "trial_items", spent):
            late = self.trial()["scope"]
        self.assertEqual((late["status"], late["failing_count"], late["locked"]), ("not_tried", 0, list(self.plan.get("locked") or [])))
        self.assertEqual({(row["on_original"], row["in_reduced_tree"], row["reason"]) for row in late["checks"]},
                         {("passed", "not_tried", check_trial.TIME_ENDED)})
        # The files every candidate holds cannot be said: no tree is made, and the trial of the original goes on.
        with patch("nanolize.execution_readiness._held", return_value=None):
            unmade = self.trial()
        self.assertEqual((unmade["scope"]["status"], unmade["summary"]["items"], unmade["summary"]["failed"]), ("not_made", 6, 0))
        # A plan whose contract the seal refuses (a check that compares exit codes names production source in its
        # command): the trial says so in the seal's own words, before a review is up to say it.
        frozen = plan_capabilities(self.root, {**self.manifest, "checks": [
            *self.manifest["checks"], {"name": "runs-source", "argv": [sys.executable, "-B", "src/pkg/util.py"],
                                       "env": {"PYTHONPATH": "src"}, "capabilities": ["util"], "timeout": 60}]}, excluded=["extra"])
        refused = self.trial(frozen)["scope"]
        self.assertEqual(refused["status"], "not_made")
        self.assertRegex(refused["message"], r"would not be sealed.*freeze production implementation.*src/pkg/util\.py")


class TrialScopeTextTests(unittest.TestCase):
    def test_the_page_and_the_tool_say_what_the_part_is(self):
        from nanolize import mcp_server
        root = Path(__file__).resolve().parent.parent
        read = lambda name: " ".join((root / name).read_text(encoding="utf-8").split())
        page = read("skills/nanolize-run/references/events-and-results.md")
        self.assertIn("`not_tried` with `reason` (`" + "`, `".join((check_trial.NOT_SAMPLED, check_trial.EARLIER_FAILED,
                                                                 check_trial.TIME_ENDED)) + "`)", page)
        for said in ("that passed on the original and failed or showed one of these there has `fails_for_scope`, `missing`",
                     "`output_differs` for a check that is compared by its output and printed something else",
                     "only where the original's two runs printed the same is the difference the scope's",
                     "`output_not_judged`: `" + check_trial.UNSTEADY + "`", "`" + check_trial.NOT_REPEATED + "` where",
                     "All of that comes after everything of the original",
                     "`reason` `" + check_trial.CHANGED_TREE + "`",
                     "The runs in the reduced tree are no `items` and count in no figure of the `summary`."):
            self.assertIn(said, page)
        tool = " ".join(mcp_server.capture_capability_baseline.__doc__.split())
        self.assertIn("scope.locked is the plan's pins with those capabilities: plan again with it as locked before the "
                      "review is submitted", tool)


if __name__ == "__main__":
    unittest.main()
