# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed file that breaks a retained check of the project is taken out again by the capture after the design.

A job commits the files its design accepted on the original, where every retained check runs again. A check
that reads files it is not told to leave out (a type check, a lint, a build, a run of the whole suite) reads the
designed files too. In one job (a TypeScript project with a check ``tsc --noEmit``) a designed file passed every
gate of its design under vitest, which takes the types out, and did not type-check: the capture with the designed
files called the type check a failure the original had before, it was no criterion for any candidate from then
on, every comparison was unverified, and the delivery had gaps. The job had put the cause there itself.

Here the project's check is a lint that fails on a marker in a test file and names the file and its line, as a
type check does (``bin/lint``); the designers are scripted.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_design_calls_job as calls  # by the module: its own tests are not run again here
import test_leaf_test_design as design
from nanolize import execution
from nanolize.job_tools import freeze, invoke
from nanolize.knowledge_operations import build_agent_knowledge

FOLDER = "tests/nanolize_contracts/"
# The project's lint: it fails where a file under tests/ holds one of two markers. For the first it says the file
# and the line, as a type check does; for the second it says only that something is wrong.
LINT = """import pathlib, sys
named = [path for path in sorted(pathlib.Path("tests").rglob("*.py")) if "LINT-NAMED" in path.read_text()]
silent = [path for path in sorted(pathlib.Path("tests").rglob("*.py")) if "LINT-SILENT" in path.read_text()]
for path in named:
    print("%s(3,1): error L001: a line the project's lint refuses" % path.as_posix())
if silent and not named:
    print("error L002: the tests do not pass the project's lint")
sys.exit(2 if named or silent else 0)
"""
TESTS = {"core": "import core\n\n\ndef test_stored():\n    assert core.read({'x': 0}, 'x', 9) == 0\n",
         "extra": "import extra\n\n\ndef test_export():\n    assert extra.export(5) == '5'\n"}
# The leaf runner: a designer that writes its leaf's test, with the marker the file ``mode`` names for the leaf
# (a line "<leaf> <marker>"), and a reviewer that accepts. The leaf a line "second <leaf>" names gets a second
# file, without the marker. A leaf's file stands for every original test its designer is given to migrate.
LEAF = """import json, sys
from pathlib import Path
result, log, mode = sys.argv[1], sys.argv[2], Path(sys.argv[3])
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
marks = dict(line.split() for line in mode.read_text().splitlines()) if mode.exists() else {}
if "leaf" in payload:
    leaf = payload["leaf"]["id"]
    plain = %r[leaf]
    given = [item["test"] for item in payload.get("migration", [])]
    answer = {"tests": [{"path": payload["directory"] + "test_" + leaf + ".py", "features": [], "knowledge_ids": [],
                         "content": plain + ("# " + marks[leaf] + "\\n" if leaf in marks else ""),
                         **({"migrates": given} if given else {})}]}
    if marks.get("second") == leaf:
        answer["tests"].append({"path": payload["directory"] + "test_" + leaf + "_more.py", "features": [],
                                "knowledge_ids": [], "content": plain.replace("def test_", "def test_more_")})
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % TESTS
CORE, EXTRA = FOLDER + "core/test_core.py", FOLDER + "extra/test_extra.py"


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class BreakingJob(calls.DesigningJob):
    """A job whose two leaves have no valid test and whose project has a lint over its tests."""

    def repository(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design.FAKE_PYTEST)
        (self.root / "bin/lint").write_text(LINT)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner and a lint")
        self.original_head = self.git("rev-parse", "HEAD")
        python = [sys.executable, "-B"]
        self.manifest["checks"] = [
            {"name": "core-weak", "capabilities": ["core"], "argv": [*python, "-c", "import core"]},
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "-c", "import extra"]},
            {"name": "lint", "capabilities": ["core", "extra"], "argv": [*python, "bin/lint"], "compare": "exit"}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]

    def designed(self, marks, files=(CORE, EXTRA)):
        """A job after its design committed ``files`` (one for each leaf, unless ``marks`` say more), marked as ``marks`` say."""
        self.mode = self.base / "mode"
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        config, directory = self.job(LEAF, self.mode, template=template)
        self.mode.write_text("".join("%s %s\n" % pair for pair in marks.items()))
        designed = invoke(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["committed"]["tests"]), ("done", len(files)), designed)
        self.assertEqual(sorted(item["path"] for item in self.record(directory)["accepted"]), sorted(files))
        return config, directory

    def record(self, directory):
        return json.loads((directory / "designed-tests.json").read_text())

    def said(self, directory, code=execution.BREAK_EVENT):
        return [event["message"] for event in json.loads((directory / "public.json").read_text())["events"]
                if code in (event.get("codes") or [])]

    def original(self, directory):
        root = directory / freeze.ORIGINAL
        return (execution._text_git(root, "rev-parse", "HEAD"), sorted(
            path.relative_to(root).as_posix() for path in (root / "tests").rglob("*.py") if "nanolize_contracts" in path.parts))

    def lint(self, directory):
        """How the lint ended in the baseline the job has on record, and the issues that name it."""
        baseline = json.loads((directory / "baseline-result.json").read_text())
        sealed = execution.checks_api._load_baseline(Path(baseline["original_baseline_path"]))
        result = next(result for result in sealed["results"] if result["name"] == "lint")
        return result["status"], [issue["code"] for issue in baseline["issues"] if "lint" in (issue.get("checks") or [])]


class BreakingDesignTests(BreakingJob):
    def test_the_files_of_the_leaf_that_the_failing_check_names_go_and_the_others_stay(self):
        config, directory = self.designed({"extra": "LINT-NAMED"})
        captured = self.op(config, "capture_baseline")
        # The file the lint named went with its leaf; the other leaf's file is committed anew on the commit the
        # job had before the design, and the baseline on record is the one with it, in which the lint passes.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": "breaks_retained_check"})
        head, files = self.original(directory)
        self.assertEqual(files, [CORE])
        self.assertNotEqual(head, self.original_head)
        self.assertEqual(execution._text_git(directory / freeze.ORIGINAL, "rev-parse", "HEAD~1"), self.original_head)
        self.assertEqual(execution._text_git(directory / "worktree", "rev-parse", "HEAD"), head)  # the candidate starts there
        self.assertEqual(self.lint(directory), ("passed", []))
        self.assertEqual((captured["leaves_without_valid_test"], captured["usable"]), (["extra"], False))
        record = self.record(directory)
        self.assertEqual([item["path"] for item in record["accepted"]], [CORE])
        gone, = [item for item in record["rejected"] if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["capability"], gone["reasons"][0]), (EXTRA, "extra", "breaks_retained_check"))
        self.assertEqual(gone["reasons"][1], (
            "With the designed files committed on the original, this check of the project's own, which passed there "
            "before them, fails: lint. What was said of this file: " + EXTRA + "(3,1): error L001: a line the project's "
            "lint refuses"))
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual(sorted(check["name"].split("-")[0] for check in plan["checks"]["retained"]),
                         ["contract", "core", "extra", "lint"])
        self.assertEqual([check["capabilities"] for check in plan["checks"]["retained"] if check["name"].startswith("contract")],
                         [["core"]])
        told, = self.said(directory)
        self.assertEqual(told, (
            "With the designed files the job committed, 1 retained check of the project that passed on the original "
            "before them fails there. A designed file may not break a check of the project: what the failing checks said "
            "names designed files of 1 leaf (extra), whose 1 designed files are taken out again. The 1 designed files of "
            "the other leaves stay, committed anew on the commit the job had before the design, and the baseline is "
            "captured once more with them. A leaf whose files went stands without a designed test: the owner's policy "
            "for a capability that nothing verifies decides."))
        # The capture that kept the designed file says so, as after any design; nothing waits any more, and the
        # contract is sealed on this baseline.
        self.assertEqual(len(self.said(directory, "designed_tests_baseline")), 2)  # the design's commit, and this capture
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertIn(CORE, json.loads((directory / "rewrite-state.json").read_text())["protected_files"])

    def test_the_other_designed_files_of_a_leaf_go_with_the_one_the_failing_check_names(self):
        more = FOLDER + "extra/test_extra_more.py"
        config, directory = self.designed({"extra": "LINT-NAMED", "second": "extra"}, files=(CORE, EXTRA, more))
        captured = self.op(config, "capture_baseline")
        # The lint named one of the two files of leaf extra. The other goes with it (no half of a design stays
        # behind that its reviewer read whole), and its rejection says that it is not the one that was named.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1, "reason": "breaks_retained_check"})
        self.assertEqual((self.original(directory)[1], self.lint(directory)), ([CORE], ("passed", [])))
        record = self.record(directory)
        self.assertEqual([item["path"] for item in record["accepted"]], [CORE])
        self.assertEqual(sorted((item["path"], item["reasons"][0], item["reasons"][1].split(": lint. ")[1])
                                for item in record["rejected"] if item["round"] == "baseline"),
                         [(EXTRA, "breaks_retained_check", "What was said of this file: " + EXTRA + "(3,1): error L001: a "
                           "line the project's lint refuses"),
                          (more, "breaks_retained_check", "The output names another designed file of this capability, and "
                           "a capability's designed files go together.")])
        told, = self.said(directory)
        self.assertIn("names designed files of 1 leaf (extra), whose 2 designed files are taken out again. The 1 designed "
                      "files of the other leaves stay", told)
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual([check["capabilities"] for check in plan["checks"]["retained"] if check["name"].startswith("contract")],
                         [["core"]])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_every_design_goes_where_the_failing_check_names_no_designed_file(self):
        config, directory = self.designed({"extra": "LINT-SILENT"})
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "reason": "breaks_retained_check"})
        self.assertEqual(self.original(directory), (self.original_head, []))
        self.assertEqual(execution._text_git(directory / "worktree", "rev-parse", "HEAD"), self.original_head)
        self.assertEqual(self.lint(directory), ("passed", []))
        self.assertEqual(captured["leaves_without_valid_test"], ["core", "extra"])
        record = self.record(directory)
        self.assertEqual(record["accepted"], [])
        self.assertEqual(sorted((item["path"], item["reasons"][0], item["reasons"][1].rsplit(". ", 1)[1])
                                for item in record["rejected"] if item["round"] == "baseline"),
                         [(path, "breaks_retained_check", "The output names no designed file, so none of them is kept.")
                          for path in (CORE, EXTRA)])
        told, = self.said(directory)
        self.assertIn("what the failing checks said names none of the designed files: none of the 2 accepted designed "
                      "tests is kept. The original is back at the commit the job had before them", told)
        self.assertEqual(self.said(directory, "designed_tests_dropped"), [])  # (the event of an original that changed)
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_the_rest_goes_too_where_a_check_still_fails_without_the_files_it_named(self):
        # The lint names the one file while it is there, and fails for the other all the same once it is gone.
        config, directory = self.designed({"extra": "LINT-NAMED", "core": "LINT-SILENT"})
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "reason": "breaks_retained_check"})
        self.assertEqual(self.original(directory), (self.original_head, []))
        self.assertEqual(self.lint(directory), ("passed", []))
        record = self.record(directory)
        self.assertEqual(record["accepted"], [])
        self.assertEqual(sorted(item["path"] for item in record["rejected"] if item["round"] == "baseline"), [CORE, EXTRA])
        first, second = self.said(directory)
        self.assertIn("names designed files of 1 leaf (extra)", first)
        self.assertIn("a check still fails without the files that were named: none of the 1 accepted designed tests is kept",
                      second)
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_every_design_goes_where_the_failing_check_names_files_of_every_leaf(self):
        config, directory = self.designed({"extra": "LINT-NAMED", "core": "LINT-NAMED"})
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "reason": "breaks_retained_check"})
        self.assertEqual(self.original(directory), (self.original_head, []))
        record = self.record(directory)
        self.assertEqual(sorted((item["path"], item["reasons"][1].split("What was said of this file: ")[1])
                                for item in record["rejected"] if item["round"] == "baseline"),
                         [(path, path + "(3,1): error L001: a line the project's lint refuses") for path in (CORE, EXTRA)])
        told, = self.said(directory)
        self.assertIn("what the failing checks said names files of every leaf of the design", told)

    def test_a_job_whose_designed_files_break_no_check_is_what_it_was(self):
        config, directory = self.designed({})
        with patch.object(execution, "_drop_breaking", side_effect=AssertionError("designed files were taken out")), \
                patch.object(execution, "_drop_designs", side_effect=AssertionError("designs were dropped")):
            captured = self.op(config, "capture_baseline")
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual(captured["leaves_without_valid_test"], [])
        self.assertEqual(self.original(directory)[1], [CORE, EXTRA])
        record = self.record(directory)
        self.assertEqual((sorted(item["path"] for item in record["accepted"]), record["rejected"]), ([CORE, EXTRA], []))
        self.assertEqual((self.said(directory), self.lint(directory)), ([], ("passed", [])))
        self.assertEqual(len(self.said(directory, "designed_tests_baseline")), 2)


class MigratedBreakTests(BreakingJob):
    """The job with an original test of each leaf that the conversion marked for migration: the designed file
    of a leaf stands for its leaf's."""
    OLD = {"core": "tests/test_old_core.py", "extra": "tests/test_old_extra.py"}

    def repository(self):
        entries = [calls.migrating(self, "test_private", capabilities=(leaf,), file=file, name="old tests of " + leaf)
                   for leaf, file in self.OLD.items()]
        super().repository()
        self.manifest["original_checks"] = entries

    def states(self, directory):
        return execution._migration_states(directory, json.loads((directory / "plan.json").read_text()))

    def test_the_original_test_a_file_that_went_stood_for_is_unverified_again_and_the_others_stay_migrated(self):
        core, extra = (self.OLD[leaf] + "::test_private" for leaf in ("core", "extra"))
        config, directory = self.designed({"extra": "LINT-NAMED"})
        self.assertEqual(self.states(directory), {core: "migrated", extra: "migrated"})
        self.assertEqual(self.record(directory)["migration"]["migrated"], 2)
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": "breaks_retained_check"})
        # The file of extra went: no check stands for the original test it stood for, which is unverified again.
        # The file of core stays, and so does what it stands for; the record's counts are how the tests stand now.
        self.assertEqual(self.states(directory), {core: "migrated", extra: "unverified"})
        record = self.record(directory)
        self.assertEqual({key: record["migration"][key] for key in ("total", "migrated", "excluded", "unverified")},
                         {"total": 2, "migrated": 1, "excluded": 0, "unverified": 1})
        self.assertEqual([(item["path"], item.get("migrates")) for item in record["accepted"]], [(CORE, 1)])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class BrokenChecksTests(unittest.TestCase):
    """execution._designs_break: which checks the designed files broke, by the two captures' own records."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)
        execution._save(self.job / "baseline-result.json", {"original_baseline_path": "before"})
        execution._save(self.job / execution.PENDING_BASE, {"checks": {"retained": [{"name": name} for name in (
            "types", "lint", "suite", "slow", "flaky", "was-flaky", "failed-before", "passes")]}})
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": [{"accepted": []}]})

    @staticmethod
    def results(**ended):
        return [{"name": name, "status": status, "exit_code": code, "stdout": name + " said\n", "stderr": "and this",
                 **({"stability": {"exit_stable": False}} if unstable else {})}
                for name, (status, code, unstable) in ended.items()]

    def broke(self, after, before=None, baseline="after"):
        passed = ("passed", 0, False)
        records = {"before": {"results": self.results(**{**dict.fromkeys(
            ("types", "lint", "suite", "slow", "flaky", "was-flaky", "passes", "designed"), passed),
            "failed-before": ("failed", 1, False), **(before or {})}), "issues": []},
                   "after": {"results": self.results(**after), "issues": []}}
        with patch.object(execution.checks_api, "_load_baseline", lambda path: records[Path(path).name]):
            return execution._designs_break(self.job, {"original_baseline_path": baseline})

    def test_a_retained_check_that_passed_before_the_designs_and_fails_with_them_is_broken(self):
        failed = ("failed", 2, False)
        self.assertEqual(self.broke({"types": failed, "lint": ("failed", 1, False), "passes": ("passed", 0, False)}),
                         {"types": "types said\n\nand this", "lint": "lint said\n\nand this"})
        # Not one that gave no verdict (it ran out of time, could not start), one whose runs of this capture or of
        # the one before disagreed, one that failed before the designs, and a designed file's own check.
        for name, ended, earlier in (("slow", ("timed_out", None, False), None), ("slow", ("not_run", None, False), None),
                                     ("flaky", ("failed", 1, True), None),
                                     ("was-flaky", failed, {"was-flaky": ("passed", 0, True)}),
                                     ("failed-before", failed, None), ("designed", failed, None)):
            with self.subTest(name=name, ended=ended):
                self.assertEqual(self.broke({name: ended}, earlier), {})
        self.assertEqual(self.broke({"suite": failed, "designed": failed}), {"suite": "suite said\n\nand this"})

    def test_nothing_is_said_where_the_two_captures_cannot_be_held_against_each_other(self):
        failed = {"types": ("failed", 2, False)}
        self.assertEqual(list(self.broke(failed)), ["types"])
        # The capture is the one on record (a capture that was stopped after it was kept: nothing passed and
        # failed in one record), no design waits, the record of the capture before is gone, or one of the two
        # records cannot be read.
        self.assertEqual(self.broke(failed, baseline="before"), {})
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": []})
        self.assertEqual(self.broke(failed), {})
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": [{"accepted": []}]})
        with patch.object(execution.checks_api, "_load_baseline", side_effect=ValueError("no such baseline")):
            self.assertEqual(execution._designs_break(self.job, {"original_baseline_path": "after"}), {})
        (self.job / "baseline-result.json").unlink()
        self.assertEqual(self.broke(failed), {})

    def test_all_designs_go_where_it_cannot_be_told_and_where_one_holds_performance_files(self):
        # Which way a drop goes, without a job: the designs that wait are two leaves' files.
        one, two = FOLDER + "one/a.test.ts", FOLDER + "two/b.test.ts"
        designs = [{"accepted": [{"capability": "one", "path": one}, {"capability": "two", "path": two}], "call": 0}]
        whole = []

        def went(broke, performance=None, **named):
            waiting = [{**designs[0], **({"performance": performance} if performance else {})}]
            with patch.object(execution, "_pending_designs", lambda job: waiting), \
                    patch.object(execution, "_read", lambda path: {"git_head": "base"}), \
                    patch.object(execution, "_drop_designs", lambda *given, **more: whole.append(more) or ("plan", {"tests": 2})), \
                    patch.object(execution, "_design_calls", side_effect=LookupError("some of the designs stay")):
                try:
                    execution._drop_breaking({}, self.job, self.job, {"manifest": {"checks": []}}, broke, **named)
                except LookupError:
                    return "some"
            reasons = {path: whole[-1]["why"]({"capability": leaf, "path": path})[1].split(". ", 1)[1]
                       for leaf, path in (("one", one), ("two", two))}
            return "all", reasons, whole[-1]["said"]
        names = one + "(3,1): error"
        self.assertEqual(went({"types": names}), "some")
        # Every failing check has to name a designed file: one that names none may fail for any of them.
        kind, reasons, said = went({"types": names, "lint": "error: something is wrong"})
        self.assertEqual((kind, reasons[one], reasons[two]), (
            "all", "What was said of this file: " + names,
            "The output names no designed file, so none of them is kept."))
        self.assertIn("2 retained checks of the project that passed on the original before them fail there. A designed "
                      "file may not break a check of the project, and one of the failing checks names none of the designed "
                      "files: none of the {lost} is kept.", said)
        self.assertIn("what the failing checks said names none of the designed files", went({"lint": "error: something"})[2])
        self.assertIn("names files of every leaf of the design", went({"types": names + "\n" + two + "(1,1): error"})[2])
        # A design that also committed performance files goes whole, and so does what is left after a first drop.
        self.assertIn("the design also committed performance files, which go with its commit",
                      went({"types": names}, performance={"files": 0})[2])
        self.assertIn("a check still fails without the files that were named", went({"types": names}, whole=True)[2])

    def test_a_rejection_keeps_the_lines_that_name_its_file_bounded_and_printable(self):
        path = FOLDER + "guards/guards.test.ts"
        output = "\n".join([path + "(94,25): error TS2345: Argument of type 'null' is not assignable.",
                            "src/other.ts(1,1): error TS1: another file", "\x1b[31m" + path + "(145,25): error\x07 TS2345: "
                            + "x" * 400, *("%s(%d,1): more" % (path, number) for number in range(20))])
        lines = execution._break_lines(output, path)
        self.assertEqual((len(lines), lines[0]), (execution.MAX_BREAK_LINES, path + "(94,25): error TS2345: Argument of "
                                                  "type 'null' is not assignable."))
        self.assertTrue(lines[1].startswith("[31m" + path + "(145,25): error  TS2345: xxx"))
        self.assertTrue(all(len(line) <= execution.MAX_BREAK_LINE and line.isprintable() for line in lines))
        self.assertEqual(execution._break_lines(output, FOLDER + "guards/other.test.ts"), [])


if __name__ == "__main__":
    unittest.main()
