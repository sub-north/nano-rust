# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed file that does not pass in the capture after its design is taken out again, it alone.

The trial of a design runs a file in a private tree and in copies of it. A job in parallel mode that widens
tries a round's files as their designers end and no longer runs the accepted ones once more together before it
commits them: the capture that follows the design, in the original's worktree with every designed file
committed there, is the net. That capture had an end for a check of the project's own that the designed files
break (test_designed_break) and none for a designed check that itself fails there, runs out of its time or
does not repeat: such a check stayed in the baseline as one the original does not pass, a criterion for no
candidate, and no delivery on that baseline was a success.

Here a designed file fails, or varies, only where an ignored local file exists: in the original's worktree,
and in no private tree of a trial and no export of a knockout. The designers are scripted.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_compiled_design_job as compiled_job  # by the module: its own tests are not run again here
import test_design_calls_job as calls
import test_designed_break as breaking
import test_designed_places as placed_job
from nanolize import baseline_guard, capabilities, check_executor, execution, leaf_assignment, leaf_test_design, performance
from nanolize import untested, verification
from nanolize.execution_readiness import ReadinessBlocked
from nanolize.job_tools import freeze, invoke, ledger, read_state
from nanolize.job_tools import pair as pair_tools
from nanolize.strategies import advice

FOLDER = breaking.FOLDER
CORE, EXTRA = breaking.CORE, breaking.EXTRA
MORE = FOLDER + "extra/test_extra_more.py"
REASON = "designed_tests_fail_baseline"
LIMIT, SLOW = 8, 30  # seconds: the limit of one designed file's run in the jobs that set one, and a run that passes it
# What a marked file does before it asserts anything of its leaf, where the ignored local file exists: ``fails``
# never passes there; ``varies`` passes the first time and fails the second (the local file grows by a byte a run).
MARKED = {"fails": "    assert not os.path.exists('local.cfg')\n",
          "varies": "    if os.path.exists('local.cfg'):\n        open('local.cfg', 'a').write('x')\n"
                    "        assert os.path.getsize('local.cfg') % 2\n",
          "later": "    assert not os.path.exists('second.cfg')\n",
          # Slower than the limit of a designed file's run (LIMIT) where the ignored local file exists: ``slow`` in
          # every run there, ``cold`` until a second ignored file exists (a first run on a machine that has not
          # read the project's files).
          "slow": "    import time\n    if os.path.exists('local.cfg'):\n        time.sleep(%d)\n" % SLOW,
          "cold": "    import time\n    if os.path.exists('local.cfg') and not os.path.exists('second.cfg'):\n"
                  "        time.sleep(%d)\n" % SLOW,
          # Slow in its first run there, and failing in every run after it: a file whose assertion the limit ended
          # the first run before it reached.
          "cold_fails": "    import time\n    if os.path.exists('local.cfg') and not os.path.exists('second.cfg'):\n"
                        "        time.sleep(%d)\n    assert not os.path.exists('second.cfg')\n" % SLOW,
          # Slow until the second ignored file exists, and slow again once a third one does.
          "again": "    import time\n    if os.path.exists('local.cfg') and (not os.path.exists('second.cfg') "
                   "or os.path.exists('third.cfg')):\n        time.sleep(%d)\n" % SLOW}
# The leaf runner: a designer that writes its leaf's test as the file ``mode`` marks the leaf (a line "<leaf>
# <mark>": one of MARKED, or ``lint``, the marker the project's lint refuses and names, or ``silent``, the marker
# it refuses without naming a file; a line "named <leaf>"
# gives the leaf's file that marker beside its mark), and a reviewer that accepts. The leaf a line "second
# <leaf>" names gets a second file, a valid test of the leaf, which a line "more <mark>" marks in its turn.
LEAF = """import json, sys
from pathlib import Path
result, log, mode = sys.argv[1], sys.argv[2], Path(sys.argv[3])
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
marks = dict(line.split() for line in mode.read_text().splitlines()) if mode.exists() else {}
marked = %r
if "leaf" in payload:
    leaf = payload["leaf"]["id"]
    plain = %r[leaf]
    mark = marks.get(leaf)
    head, _, tail = plain.partition("():\\n")
    content = ("import os\\n" + head + "():\\n" + marked[mark] + tail if mark in marked
               else plain + "# LINT-NAMED\\n" if mark == "lint" else plain + "# LINT-SILENT\\n" if mark == "silent" else plain)
    if marks.get("named") == leaf:
        content += "# LINT-NAMED\\n"
    answer = {"tests": [{"path": payload["directory"] + "test_" + leaf + ".py", "features": [], "knowledge_ids": [],
                         "content": content}]}
    if marks.get("second") == leaf:
        more = ("import os\\n" + head + "():\\n" + marked[marks["more"]] + tail if "more" in marks else plain)
        answer["tests"].append({"path": payload["directory"] + "test_" + leaf + "_more.py", "features": [],
                                "knowledge_ids": [], "content": more.replace("def test_", "def test_more_")})
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % (MARKED, breaking.TESTS)
OPENING = ("In the capture that followed the design, in the original's worktree with every designed file committed "
           "there, ")
SETTLED = ("read by the job's settling of what it cannot verify as a leaf whose check does not pass on the original, "
           "which it keeps as the original's code. Where the owner's policy is to rewrite what nothing verifies, or the job "
           "has settled already, the leaf stays an author's and has no valid test.")
CLOSING = ". The trial of its design had passed the file, and no round follows a capture: the file is taken out again."
AGAIN = "asked once more for time"


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class FailingJob(breaking.BreakingJob):
    """The job of test_designed_break (two leaves without a valid test, a lint over the tests) with designers
    whose files can fail or vary in the original's worktree alone."""

    def designed(self, marks, files=(CORE, EXTRA), places=None, limit=None):
        """A job after its design committed ``files``, marked as ``marks`` say, with the ignored local file in
        the original's worktree: the trials are behind it, the capture is the job's next step. ``places``: what the design is made to record of where its leaves' files stand, as
        a design of vitest files in a project that collects no file under the usual directory records it
        (test_designed_places.JobRecordTests): the files themselves stand where they stand. ``limit``: the
        seconds one designed file's run may take (the template's ``timeout``)."""
        self.mode = self.base / "mode"
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}, **({"timeout": limit} if limit else {})}
        config, directory = self.job(LEAF, self.mode, template=template)
        self.mode.write_text("".join("%s %s\n" % pair for pair in marks.items()))
        self.ignore("local.cfg", "second.cfg", "third.cfg")
        real = leaf_test_design.design_tests

        def placing(*given, placed, **named):
            answer = real(*given, placed=placed, **named)
            placed.update(places or {})
            return answer
        with patch.object(leaf_test_design, "design_tests", placing):
            designed = invoke(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["committed"]["tests"]), ("done", len(files)), designed)
        record = self.record(directory)
        self.assertEqual((sorted(item["path"] for item in record["accepted"]), record.get("places")), (sorted(files), places))
        (directory / freeze.ORIGINAL / "local.cfg").write_text("")
        return config, directory

    def settled(self, directory):
        """What the job's settling of what it cannot verify kept as the original's, each with why, and left out."""
        record = json.loads((directory / untested.RECORD).read_text())
        return ([(entry["capability"], entry.get("reason")) for entry in record.get("carried") or ()],
                [entry["capability"] for entry in record.get("dropped") or ()])

    def baselines(self, config):
        return [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"]

    def checks(self, directory):
        """How each designed check ended in the baseline the job has on record, by its file, and the codes of
        the issues that record holds."""
        baseline = json.loads((directory / "baseline-result.json").read_text())
        sealed = execution.checks_api._load_baseline(Path(baseline["original_baseline_path"]))
        files = {check["name"]: next(word for word in check["argv"] if word.startswith(FOLDER))
                 for check in sealed["checks"] if any(word.startswith(FOLDER) for word in check["argv"])}
        return ({files[result["name"]]: result["status"] for result in sealed["results"] if result["name"] in files},
                sorted({issue["code"] for issue in baseline["issues"]}))

    def gone(self, directory):
        return [(item["path"], item["capability"], item["reasons"]) for item in self.record(directory)["rejected"]
                if item["round"] == "baseline"]


class FailingDesignTests(FailingJob):
    def test_a_file_that_fails_in_the_capture_goes_alone_and_the_other_file_of_its_leaf_stays(self):
        places = {"core": "lib/nanolize_contracts/", "extra": "src/nanolize_contracts/"}
        config, directory = self.designed({"extra": "fails", "second": "extra"}, files=(CORE, EXTRA, MORE), places=places)
        captured = self.op(config, "capture_baseline")
        # The file that failed in the original's worktree went, it alone: the other file of its leaf and the
        # other leaf's file are committed anew on the commit the job had before the design, and the baseline
        # on record is the one with them, captured once more, in which every designed check passes.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        head, files = self.original(directory)
        self.assertEqual(files, [CORE, MORE])
        self.assertEqual(execution._text_git(directory / freeze.ORIGINAL, "rev-parse", "HEAD~1"), self.original_head)
        self.assertEqual(execution._text_git(directory / "worktree", "rev-parse", "HEAD"), head)  # the candidate starts there
        self.assertEqual(self.checks(directory), ({CORE: "passed", MORE: "passed"}, []))
        # The leaf stays tested by the file that stayed, and one more capture was made: the one before the
        # design, the one in which the file failed, and the one the job goes on with.
        self.assertEqual((captured["leaves_without_valid_test"], captured["missing_leaves"], captured["reused"]), ([], 0, False))
        self.assertNotIn("captured_for_time", captured)  # (no file ran out of its time: no capture was made for that)
        self.assertEqual((self.baselines(config), captured["artifact"]), (["baseline-1", "baseline-2", "baseline-3"],
                                                                         "baseline-3"))
        record = self.record(directory)
        self.assertEqual(sorted(item["path"] for item in record["accepted"]), [CORE, MORE])
        self.assertEqual(record["places"], places)  # a leaf that keeps a file keeps the place the design recorded for it
        self.assertEqual(self.gone(directory), [(EXTRA, "extra", [
            "not_passing_on_original", OPENING + "this file's check failed (exit code 1)" + CLOSING])])
        self.assertEqual([item["ended"] for item in self.record(directory)["rejected"] if item["round"] == "baseline"], ["failed"])
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual(sorted(check["capabilities"] for check in plan["checks"]["retained"]
                                if check["name"].startswith("contract")), [["core"], ["extra"]])
        told, = self.said(directory, REASON)
        self.assertEqual(told, (
            OPENING + "1 of the 3 designed files did not pass as the trial of its design had found it (1 failed). "
            "Such a check would stay in the baseline as one that the original itself does not pass: a criterion for no "
            "candidate, and a baseline that no delivery succeeds on. The job takes that file out again, it alone: "
            "the 2 other designed files stay, committed anew on the commit the job had before the design, and the "
            "baseline is captured once more with them. That is done once: a designed file that does not pass in that "
            "capture stays as the baseline finds it. A leaf that is left without a valid test is " + SETTLED))
        self.assertEqual(self.said(directory), [])  # (no check of the project was broken)
        self.assertEqual(len(self.said(directory, "designed_tests_baseline")), 2)  # the design's commit, and the capture kept
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        protected = json.loads((directory / "rewrite-state.json").read_text())["protected_files"]
        self.assertEqual([path in protected for path in (CORE, MORE, EXTRA)], [True, True, False])

    def test_the_only_file_of_a_leaf_goes_and_the_leaf_stands_without_a_valid_test(self):
        config, directory = self.designed({"extra": "fails"}, places={"core": "lib/nanolize_contracts/",
                                                                     "extra": "src/nanolize_contracts/"})
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": REASON})
        self.assertEqual(self.original(directory)[1], [CORE])
        self.assertEqual(self.record(directory)["places"], {"core": "lib/nanolize_contracts/"})  # no file of extra is left
        self.assertEqual(self.checks(directory), ({CORE: "passed"}, []))
        # The leaf is without a valid test (what the job's settling makes of it: SettledTests), and the event of
        # one file that went beside one that stays says it in the singular.
        self.assertIn("1 of the 2 designed files did not pass as the trial of its design had found it (1 failed).",
                      self.said(directory, REASON)[0])
        self.assertIn("The job takes that file out again, it alone: the 1 other designed file stays, committed anew on the "
                      "commit the job had before the design, and the baseline is captured once more with it. That is done "
                      "once", self.said(directory, REASON)[0])
        self.assertEqual((captured["leaves_without_valid_test"], captured["missing_leaves"]), (["extra"], 1))
        self.assertEqual([path for path, _, _ in self.gone(directory)], [EXTRA])
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_file_that_does_not_repeat_in_the_capture_goes_too(self):
        config, directory = self.designed({"extra": "varies", "second": "extra"}, files=(CORE, EXTRA, MORE))
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual(self.original(directory)[1], [CORE, MORE])
        self.assertEqual(self.gone(directory), [(EXTRA, "extra", [
            "not_repeated_identically", OPENING + "this file's check passed, and a repeated run of it did not end the "
            "same way" + CLOSING])])
        self.assertIn("1 of the 3 designed files did not pass as the trial of its design had found it (1 did not "
                      "repeat the same way).", self.said(directory, REASON)[0])
        self.assertEqual((self.checks(directory), captured["leaves_without_valid_test"]),
                         (({CORE: "passed", MORE: "passed"}, []), []))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_the_job_is_back_on_the_plan_before_the_design_where_no_designed_file_passes(self):
        config, directory = self.designed({"extra": "fails", "core": "varies"})
        plan = json.loads((directory / execution.PENDING_BASE).read_text())
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "reason": REASON})
        self.assertEqual(self.original(directory), (self.original_head, []))
        self.assertEqual(execution._text_git(directory / "worktree", "rev-parse", "HEAD"), self.original_head)
        self.assertEqual(json.loads((directory / "plan.json").read_text()), plan)
        # The baseline in force is the one from before the design: no check ran for it again.
        self.assertEqual((captured["reused"], captured["artifact"], captured["leaves_without_valid_test"]),
                         (True, "baseline-1", ["core", "extra"]))
        self.assertEqual(sorted((path, reasons[0]) for path, _, reasons in self.gone(directory)),
                         [(CORE, "not_repeated_identically"), (EXTRA, "not_passing_on_original")])
        told, = self.said(directory, REASON)
        self.assertEqual(told, (
            OPENING + "none of the 2 accepted designed tests passed as the trial of its design had found it (1 failed, "
            "1 did not repeat the same way). Such a check would stay in the baseline as one that the original itself "
            "does not pass: a criterion for no candidate, and a baseline that no delivery succeeds on. None is kept: "
            "the original is back at the commit the job had before them, its baseline is the one from before, and the "
            "leaves stand without a designed test. A leaf that is left without a valid test is " + SETTLED))
        self.assertEqual((self.said(directory), self.said(directory, "designed_tests_dropped")), ([], []))
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")



class AskedOnceTests(FailingJob):
    def test_it_is_asked_once_and_a_file_that_fails_in_the_capture_made_once_more_stays_as_the_baseline_finds_it(self):
        # The file of core passes in the first capture and fails in the one made once more (a second ignored file
        # is there by then). That capture is not asked again: the file stays, as a check the original does not
        # pass, which is what such a file was before this end existed.
        config, directory = self.designed({"extra": "fails", "core": "later", "second": "extra"}, files=(CORE, EXTRA, MORE))
        real, calls = execution._drop_failing, []

        def dropping(*arguments):
            calls.append(sorted(arguments[4]))
            dropped = real(*arguments)
            (directory / freeze.ORIGINAL / "second.cfg").write_text("")
            return dropped
        with patch.object(execution, "_drop_failing", side_effect=dropping):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(len(calls), 1)
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual(self.baselines(config), ["baseline-1", "baseline-2", "baseline-3"])
        self.assertEqual(self.original(directory)[1], [CORE, MORE])
        self.assertEqual(self.checks(directory), ({CORE: "failed", MORE: "passed"}, ["preexisting_failure"]))
        self.assertEqual([path for path, _, _ in self.gone(directory)], [EXTRA])
        self.assertEqual((captured["leaves_without_valid_test"], len(self.said(directory, REASON))), (["core"], 1))
        self.assertEqual(execution._pending_designs(directory), [])

    def test_it_is_not_asked_again_after_files_went_for_a_check_of_the_project_either(self):
        # The file of extra fails in the first capture and goes. In the second the lint refuses the file of
        # core, whose leaf's files go; that writes the record of the waiting designs again, which still says
        # that files went for their own checks. So the other file of extra, which fails in the third capture
        # (the second ignored file is there by then), stays as that capture finds it.
        config, directory = self.designed({"extra": "fails", "second": "extra", "more": "later", "core": "lint"},
                                          files=(CORE, EXTRA, MORE))
        real, calls = execution._drop_breaking, []

        def breaking_drop(*arguments, **named):
            dropped = real(*arguments, **named)
            calls.append(dropped[1])
            (directory / freeze.ORIGINAL / "second.cfg").write_text("")
            return dropped
        with patch.object(execution, "_drop_breaking", side_effect=breaking_drop):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(calls, [{"tests": 1, "performance": 0, "kept": 1}])
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1, "reason": REASON,
                                                              "also": ["breaks_retained_check"]})
        self.assertEqual(self.baselines(config), ["baseline-1", "baseline-2", "baseline-3", "baseline-4"])
        self.assertEqual((self.original(directory)[1], self.checks(directory)),
                         ([MORE], ({MORE: "failed"}, ["preexisting_failure"])))
        self.assertEqual(sorted(path for path, _, _ in self.gone(directory)), [CORE, EXTRA])
        self.assertEqual(execution._pending_designs(directory), [])


class OtherPathTests(FailingJob):
    def test_a_check_of_the_project_that_the_designed_files_break_still_takes_its_own_path(self):
        # Every designed file passes; the lint of the project fails for one of them and names it.
        config, directory = self.designed({"extra": "lint", "second": "extra"}, files=(CORE, EXTRA, MORE))
        with patch.object(execution, "_drop_failing", side_effect=AssertionError("a designed file was said to fail")):
            captured = self.op(config, "capture_baseline")
        # The leaf's files go together there, and the result says that cause and no other.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1,
                                                              "reason": "breaks_retained_check"})
        self.assertEqual(self.original(directory)[1], [CORE])
        self.assertEqual({reasons[0] for _, _, reasons in self.gone(directory)}, {"breaks_retained_check"})
        self.assertEqual((len(self.said(directory)), self.said(directory, REASON)), (1, []))

    def test_a_check_of_the_project_that_fails_for_the_file_that_failed_costs_the_leaf_no_other_file(self):
        # The file of extra fails, and the project's lint fails for the same file and names it (as a run of the
        # whole suite fails for a designed file that fails). The file's own failure is asked first: it goes
        # alone, the lint passes in the capture made once more, and the other file of the leaf stays. Asked the
        # other way round, the lint's output took the leaf's files together.
        config, directory = self.designed({"extra": "fails", "named": "extra", "second": "extra"}, files=(CORE, EXTRA, MORE))
        with patch.object(execution, "_drop_breaking", side_effect=AssertionError("a check of the project was said to break")):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual((self.original(directory)[1], self.lint(directory), captured["leaves_without_valid_test"]),
                         ([CORE, MORE], ("passed", []), []))
        self.assertEqual(self.baselines(config), ["baseline-1", "baseline-2", "baseline-3"])

    def test_a_file_that_fails_goes_first_and_a_check_of_the_project_that_still_fails_is_asked_after_it(self):
        # In one capture the file of extra fails and the lint refuses the file of core. The file that failed goes
        # alone; the lint fails in the capture made once more and names its file, whose leaf's files go as they
        # always did, and the third capture is the one that is kept.
        config, directory = self.designed({"extra": "fails", "second": "extra", "core": "lint"}, files=(CORE, EXTRA, MORE))
        captured = self.op(config, "capture_baseline")
        # The result says both causes, in the order in which files went for them, and the counts of both drops.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1, "reason": REASON,
                                                              "also": ["breaks_retained_check"]})
        self.assertEqual(self.original(directory)[1], [MORE])
        self.assertEqual(sorted((path, reasons[0]) for path, _, reasons in self.gone(directory)),
                         [(CORE, "breaks_retained_check"), (EXTRA, "not_passing_on_original")])
        self.assertEqual((len(self.said(directory, REASON)), len(self.said(directory))), (1, 1))
        self.assertEqual(self.baselines(config), ["baseline-1", "baseline-2", "baseline-3", "baseline-4"])
        self.assertEqual((self.checks(directory), self.lint(directory), captured["leaves_without_valid_test"]),
                         (({MORE: "passed"}, []), ("passed", []), ["core"]))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_what_went_is_said_in_the_order_it_went_where_a_broken_check_came_first(self):
        # Every designed file passes in the first capture, and the lint names the file of core, whose leaf's file
        # goes. In the capture made once more the file of extra fails (the second ignored file is there by then)
        # and goes alone; the third capture is kept. One designed test stays: the result said two, the count of
        # the first drop, and gave the causes in the other order.
        config, directory = self.designed({"core": "lint", "extra": "later", "second": "extra"}, files=(CORE, EXTRA, MORE))
        real = execution._drop_breaking

        def breaking_drop(*arguments, **named):
            dropped = real(*arguments, **named)
            (directory / freeze.ORIGINAL / "second.cfg").write_text("")
            return dropped
        with patch.object(execution, "_drop_breaking", side_effect=breaking_drop):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1,
                                                              "reason": "breaks_retained_check", "also": [REASON]})
        self.assertEqual((self.original(directory)[1], self.baselines(config)),
                         ([MORE], ["baseline-1", "baseline-2", "baseline-3", "baseline-4"]))
        self.assertEqual(sorted((path, reasons[0]) for path, _, reasons in self.gone(directory)),
                         [(CORE, "breaks_retained_check"), (EXTRA, "not_passing_on_original")])

    def test_a_job_whose_designed_files_pass_in_the_capture_is_what_it_was(self):
        config, directory = self.designed({"second": "extra"}, files=(CORE, EXTRA, MORE))
        with patch.object(execution, "_drop_failing", side_effect=AssertionError("a designed file was said to fail")), \
                patch.object(execution, "_take_out", side_effect=AssertionError("designed files were taken out")):
            captured = self.op(config, "capture_baseline")
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual((self.baselines(config), captured["leaves_without_valid_test"]), (["baseline-1", "baseline-2"], []))
        self.assertEqual(self.original(directory)[1], [CORE, EXTRA, MORE])
        self.assertEqual((self.gone(directory), self.said(directory, REASON)), ([], []))


# The designers of a job with performance acceptance on (test_design_calls_job's): leaf extra's test fails where
# the ignored local file exists, leaf core's performance file is a count file. A mode file that says "second"
# gives leaf extra a second test, which passes everywhere. That test and the count file have the line ends of a
# project that keeps carriage returns, as a designer writes them there: a file is taken in by its bytes.
FAILS = "import os\nimport extra\n\n\ndef test_export():\n    assert not os.path.exists('local.cfg')\n    assert extra.export(5) == '5'\n"
TIMED = """import json, sys
from pathlib import Path
result, log, mode = sys.argv[1], sys.argv[2], Path(sys.argv[3])
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
said = mode.read_text().strip() if mode.exists() else ""
if "leaf" in payload:
    leaf, directory, wanted = payload["leaf"]["id"], payload["directory"], payload.get("wanted")
    answer = {"tests": []}
    if leaf == "extra" and wanted in (None, "tests_and_scenarios"):
        answer["tests"] = [{"path": directory + "test_export.py", "content": %(fails)r, "features": [], "knowledge_ids": []}]
        if said == "second":
            answer["tests"].append({"path": directory + "test_export_more.py", "content": %(test)r, "features": [],
                                    "knowledge_ids": []})
    if "performance" in payload:
        if leaf == "core":
            answer["performance"] = [{"path": directory + "count_reads.py", "content": %(count)r, "kind": "count"}]
        else:
            answer.update(performance=[], performance_none="It only turns a value into text.")
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % {"fails": FAILS, "test": calls.TEST.replace("\n", "\r\n"), "count": calls.COUNT.replace("\n", "\r\n")}
EXPORT, EXPORT_MORE, COUNT = (FOLDER + name for name in ("extra/test_export.py", "extra/test_export_more.py",
                                                           "core/count_reads.py"))


class TimedFailTests(calls.TimedDesignJob):
    """The job with performance acceptance on: a design that committed a count file beside its tests."""

    def designed(self, said=""):
        with patch.object(calls, "RUNNER", TIMED):
            config, directory = self.timed()
        self.mode.write_text(said)
        self.ignore("local.cfg")
        designed = invoke(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["committed"]["performance"]), ("done", 1), designed)
        (directory / freeze.ORIGINAL / "local.cfg").write_text("")
        return config, directory, designed["committed"]["tests"]

    def held(self, directory):
        """What the original holds of the design, its commit, and the count checks of the job's plan."""
        root = directory / freeze.ORIGINAL
        return (sorted(path.relative_to(root).as_posix() for path in (root / FOLDER).rglob("*.py")),
                execution._text_git(root, "rev-parse", "HEAD"),
                [check["name"] for check in self.plan()["manifest"]["checks"] if check.get("count")])

    def test_the_performance_files_of_the_design_stay_and_the_contract_names_the_commit_that_holds_them(self):
        config, directory, tests = self.designed("second")
        self.assertEqual(tests, 2)
        before, record = self.contract(), json.loads((directory / "designed-tests.json").read_text())["performance"]
        files, designed_head, counted = self.held(directory)
        self.assertEqual((files, before["original_git_head"], len(counted)), ([COUNT, EXPORT, EXPORT_MORE], designed_head, 1))
        captured = self.op(config, "capture_baseline")
        # The test that failed in the original's worktree went. The count file was not asked about: it is
        # committed anew with the test that stays, its check is the plan's as it was, and the contract is what
        # it was but for the commit, which is the one that holds its file now.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": REASON})
        files, head, still = self.held(directory)
        self.assertEqual((files, still), ([COUNT, EXPORT_MORE], counted))
        self.assertNotEqual(head, designed_head)
        self.assertEqual(execution._text_git(directory / freeze.ORIGINAL, "rev-parse", "HEAD~1"), self.original_head)
        self.assertEqual(self.contract(), {**before, "original_git_head": head})
        # Byte for byte: the commit differs from the designed one by the file that went and by nothing else, and
        # the contract's digest of the count file is that of the file at the commit it names now. Read as text
        # and written again, both files that stay lost their carriage returns, and a measurement refuses a
        # contract whose file changed.
        root = directory / freeze.ORIGINAL
        self.assertEqual(execution._text_git(root, "diff", "--name-status", designed_head, head).split(), ["D", EXPORT])
        self.assertIn(b"\r\n", (root / COUNT).read_bytes())
        self.assertEqual([item["sha256"] for item in self.contract()["files"]], [hashlib.sha256((root / COUNT).read_bytes()).hexdigest()])
        self.assertEqual(json.loads((directory / "designed-tests.json").read_text())["performance"], record)
        # The rejection keeps what the failing run reported, as a trial's does: the kind of error and whose code raised it.
        gone, = [item for item in json.loads((directory / "designed-tests.json").read_text())["rejected"]
                 if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["reasons"][0], gone["failure"]),
                         (EXPORT, "not_passing_on_original", {"errors": [{"cases": 1, "origin": "verifier",
                                                                          "type": "AssertionError"}]}))
        self.assertIn("The job takes that file out again, it alone: the 1 other designed file and the 1 performance file "
                      "stay, committed anew",
                      next(event for event in self.events() if event.startswith("In the capture that followed")))
        self.assertEqual((captured["leaves_without_valid_test"], execution._pending_designs(directory)), ([], []))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertIn(COUNT, json.loads((directory / "rewrite-state.json").read_text())["protected_files"])

    def test_a_contract_that_cannot_be_read_stops_the_call_with_the_designs_as_they_were(self):
        config, directory, _ = self.designed("second")
        held = self.held(directory)
        records = lambda: [(directory / name).read_bytes() for name in ("designed-tests.json", execution.PENDING_DESIGNS, "plan.json")]
        before = records()
        (directory / performance.CONTRACT).write_text("{}")
        with self.assertRaisesRegex(ValueError, "The job's performance contract cannot be read"):
            invoke(config, "capture_baseline")
        # Nothing was rewound, committed or recorded: the capture is still owed, with every design waiting.
        self.assertEqual((self.held(directory), records()), (held, before))
        self.assertEqual(len(execution._pending_designs(directory)), 1)

    def test_they_stay_where_every_designed_test_went(self):
        config, directory, tests = self.designed()
        self.assertEqual(tests, 1)
        before = self.contract()
        captured = self.op(config, "capture_baseline")
        # No designed test is left, and the design is not gone: its count file waits for the capture that is
        # made once more, which is the baseline the job goes on with.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 0, "reason": REASON})
        files, head, counted = self.held(directory)
        self.assertEqual((files, len(counted), captured["reused"]), ([COUNT], 1, False))
        self.assertEqual(self.contract(), {**before, "original_git_head": head})
        self.assertEqual(execution._text_git(directory / "worktree", "rev-parse", "HEAD"), head)
        self.assertEqual((captured["leaves_without_valid_test"], execution._pending_designs(directory)), (["extra"], []))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class SettledTests(FailingJob):
    """What becomes of a leaf that is left without a valid test: the job's own next step, the settling of what it
    cannot verify. Before a capture took such a file out, its check stayed in the baseline as one that did not
    pass on the original, and the leaf was the environment's: kept as the original's code."""

    def repository(self):
        # These tests are about a leaf that the settling keeps where the job's policy would leave it out: the
        # manifest states drop (where it states nothing the policy is keep, which keeps every such leaf).
        super().repository()
        self.manifest = {**self.manifest, "untested_capabilities": "drop"}

    def test_a_leaf_that_lost_its_only_file_is_kept_as_the_originals_code_and_not_left_out(self):
        config, directory = self.designed({"extra": "fails"})
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["designed_tests_dropped"]["tests"], captured["leaves_without_valid_test"]), (1, ["extra"]))
        # The job's policy, drop, leaves out what has no valid test, and keeps what the environment is to blame for.
        self.assertEqual(capabilities.untested_policy(json.loads((directory / "plan.json").read_text())["manifest"]), "drop")
        self.assertEqual(advice.step(read_state(config)).tool, "settle_untested")
        settled = self.op(config, "settle_untested")
        self.assertEqual((settled["carried"], settled["dropped"]), (["extra"], []))
        # Why: the check of its designed file did not pass on the original. Read as a leaf that nothing was
        # designed for, it was no longer in the edition (kept here only where nothing says what the checks need).
        self.assertEqual(self.settled(directory), ([("extra", "original_check_failed")], []))
        self.assertEqual(len(self.said(directory, "untested_environment_advice")), 1)
        # And the job goes on to its seal by its own steps: the capture of the plan it settled on, then the seal.
        taken = []
        for _ in range(4):
            step = advice.step(read_state(config))
            taken.append(step.tool)
            result = self.op(config, step.tool, step.params)
            if step.tool == "seal_contract":
                break
        self.assertEqual((taken, result["outcome"]), (["capture_baseline", "seal_contract"], "done"))
        self.assertIn("extra.py", json.loads((directory / "plan.json").read_text())["manifest"]["carry"])

    def test_the_decision_that_keeps_everything_after_a_refused_plan_is_told_of_the_file_that_went_too(self):
        # The settling step decides twice where the plan of its first decision is refused: again, with nothing
        # left out. Here the first decision is made to leave the leaf out (as it did while the settling read such
        # a leaf as one that nothing was designed for), and the audit refuses that plan: the second decision is
        # told of the file that went as the first is, and keeps the leaf for what its file showed.
        config, directory = self.designed({"extra": "fails"})
        self.op(config, "capture_baseline")
        deciding, auditing, decided, audited = untested.decide, freeze._readiness, [], []

        def decide(*given, **named):
            record = deciding(*given, **named)
            decided.append((named.get("keep_all", False), named.get("failed")))
            if len(decided) == 1:
                record = {**record, "carried": [], "dropped": [
                    {"files": 1, "tokens": 0, "paths": ["extra.py"], **entry, "reason": "no_valid_test", "group": "no_valid_test"}
                    for entry in record["carried"]]}
            return record

        def audit(*given):
            audited.append(len(audited))
            if len(audited) == 1:  # the plan that leaves the leaf out is refused
                raise ReadinessBlocked([])
            return auditing(*given)
        with patch.object(untested, "decide", side_effect=decide), patch.object(freeze, "_readiness", side_effect=audit):
            settled = self.op(config, "settle_untested")
        went = {"extra": "not_passing_on_original"}
        self.assertEqual(decided, [(False, went), (True, went)])
        self.assertEqual((settled["carried"], settled["dropped"], self.settled(directory)),
                         (["extra"], [], ([("extra", "original_check_failed")], [])))

    def test_a_file_whose_run_was_stopped_twice_stays_and_its_leaf_is_settled_as_stopped(self):
        # The run of the designed file ends as a failure in the capture, and its row says that a stopping signal
        # ended both of its starts (what a job of a local pair records of such a run). Another process stopped
        # it: the file did not fail, nothing is taken out, and main's rule for such a row holds.
        config, directory = self.designed({"extra": "fails"})
        real = verification._run_check

        def stopped(tree, check):
            result = real(tree, check)
            if EXTRA in check["argv"] and result["status"] == "failed":
                result[check_executor.RERUN] = {"signal": 9, "stopped_again": True}
            return result
        with patch.object(verification, "_run_check", side_effect=stopped), \
                patch.object(execution, "_drop_failing", side_effect=AssertionError("a stopped run was taken for a failure")):
            captured = self.op(config, "capture_baseline")
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual((self.original(directory)[1], self.checks(directory), self.gone(directory)),
                         ([CORE, EXTRA], ({CORE: "passed", EXTRA: "failed"}, ["preexisting_failure"]), []))
        self.assertEqual((self.baselines(config), captured["leaves_without_valid_test"]), (["baseline-1", "baseline-2"], ["extra"]))
        self.op(config, "settle_untested")
        self.assertEqual(self.settled(directory), ([("extra", "check_stopped")], []))

    def test_a_pinned_file_that_fails_in_the_capture_goes_as_an_accepted_one_does(self):
        # A design keeps as pinned a file that passes with its leaf knocked out too, where its review accepts it
        # and the leaf has no other file; it is a check of the plan like any designed file, listed apart in the
        # record. (The designs of this fixture pin none, so the record of the design is made to list the file of
        # extra as a design that pinned it lists it: under ``pinned``, with the same entry.)
        config, directory = self.designed({"extra": "fails"})
        record = self.record(directory)
        execution._save(directory / "designed-tests.json", {
            **record, "accepted": [item for item in record["accepted"] if item["path"] != EXTRA],
            "pinned": [item for item in record["accepted"] if item["path"] == EXTRA]})
        self.assertEqual([[item["path"] for item in execution._design_calls(directory)[0][key]] for key in ("accepted", "pinned")],
                         [[CORE], [EXTRA]])
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": REASON})
        record = self.record(directory)
        self.assertEqual(([item["path"] for item in record["accepted"]], record.get("pinned"), self.original(directory)[1]),
                         ([CORE], None, [CORE]))
        self.assertEqual([(path, reasons[0]) for path, _, reasons in self.gone(directory)], [(EXTRA, "not_passing_on_original")])
        self.assertEqual((self.checks(directory), execution._pending_designs(directory)), (({CORE: "passed"}, []), []))


class TimeTests(FailingJob):
    """A designed file that runs out of its time in the capture. One run over the limit says little of a file (a
    compute node that has not read the project's files takes most of a minute longer for a first run), and a
    file that goes is gone for good: time is asked of the capture that is made once more before it counts."""

    def test_one_run_over_the_limit_takes_no_file_out(self):
        # The first run of the file of extra in the capture is slower than its limit; every later run is fast.
        config, directory = self.designed({"extra": "cold"}, limit=LIMIT)
        real, runs = verification._run_check, []

        def run(tree, check):
            result = real(tree, check)
            if EXTRA in check["argv"] and Path(tree).name == freeze.ORIGINAL:  # (not a run of a knockout, in an export)
                runs.append(result["status"])
                (directory / freeze.ORIGINAL / "second.cfg").touch()  # the machine has read the files by now
            return result
        with patch.object(verification, "_run_check", side_effect=run), \
                patch.object(execution, "_drop_failing", side_effect=AssertionError("one slow run took a file out")):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(runs[0], "timed_out")
        self.assertEqual(set(runs[1:]), {"passed"})
        # Nothing went: the capture was made once more, the file passes in it, and that is the job's baseline.
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual((self.original(directory)[1], self.checks(directory), self.gone(directory)),
                         ([CORE, EXTRA], ({CORE: "passed", EXTRA: "passed"}, []), []))
        self.assertEqual((self.baselines(config), captured["artifact"], captured["leaves_without_valid_test"]),
                         (["baseline-1", "baseline-2", "baseline-3"], "baseline-3", []))
        told, = self.said(directory, REASON)
        self.assertEqual(told, (
            OPENING + "1 designed file ran out of its time. One run over the limit takes no file out: a compute node "
            "that has not read the project's files takes longer for a first run, and a file that goes is gone for good. "
            "The baseline is captured once more with every designed file, and a file that does not pass there either is "
            "taken out then."))
        self.assertEqual(captured["captured_for_time"], 1)  # the result says that the capture was made once more for time
        self.assertEqual(execution._pending_designs(directory), [])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_file_that_runs_out_of_its_time_in_the_capture_made_once_more_too_goes(self):
        config, directory = self.designed({"extra": "slow", "second": "extra"}, files=(CORE, EXTRA, MORE), limit=LIMIT)
        captured = self.op(config, "capture_baseline")
        # Two captures saw it run out of its time, the second made for that alone; the third is the job's.
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual((self.baselines(config), self.original(directory)[1]),
                         (["baseline-1", "baseline-2", "baseline-3", "baseline-4"], [CORE, MORE]))
        gone, = [item for item in self.record(directory)["rejected"] if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["ended"], gone["reasons"]), (EXTRA, "timed_out", [
            "not_passing_on_original", OPENING + "this file's check ran out of its time" + CLOSING]))
        self.assertNotIn("failure", gone)  # (what a failing run reported is kept of a run that ended and failed)
        first, second = self.said(directory, REASON)
        self.assertIn("1 designed file ran out of its time. One run over the limit takes no file out", first)
        self.assertIn("1 of the 3 designed files did not pass as the trial of its design had found it (1 ran out of time).",
                      second)
        self.assertEqual((self.checks(directory), captured["leaves_without_valid_test"]),
                         (({CORE: "passed", MORE: "passed"}, []), []))
        # The pair's record lists it under the capture, as it listed the row while the file stayed.
        self.assertEqual(pair_tools._lost({"job_dir": str(directory)}), [
            ("capture_baseline", {"gate": "baseline", "item": "extra, round baseline", "reason": "timed_out"})])

    def test_a_file_that_ran_out_of_its_time_once_and_fails_in_the_capture_made_once_more_goes(self):
        # The file of extra fails in the original's worktree, and its first run there is slow: the limit ends that
        # run before it reaches its assertion. The first capture gave no verdict of it; the capture made once more
        # is the first the job has, and it is a failure. Asked for time alone there, the file stayed, and the job
        # sealed with a check that no capture had seen pass.
        config, directory = self.designed({"extra": "cold_fails", "second": "extra"}, files=(CORE, EXTRA, MORE), limit=LIMIT)
        waiting = execution._await_time

        def waits(job_dir, baseline, slow):
            waiting(job_dir, baseline, slow)
            (directory / freeze.ORIGINAL / "second.cfg").touch()  # the machine has read the files by now
        with patch.object(execution, "_await_time", side_effect=waits):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual((captured["captured_for_time"], self.baselines(config), self.original(directory)[1]),
                         (1, ["baseline-1", "baseline-2", "baseline-3", "baseline-4"], [CORE, MORE]))
        gone, = [item for item in self.record(directory)["rejected"] if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["ended"], gone["reasons"]), (EXTRA, "failed", [
            "not_passing_on_original", OPENING + "this file's check failed (exit code 1)" + CLOSING]))
        self.assertEqual((self.checks(directory), captured["leaves_without_valid_test"]),
                         (({CORE: "passed", MORE: "passed"}, []), []))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_drop_in_the_capture_made_once_more_ends_the_waiting_of_every_file(self):
        # Both files of extra run out of their time in the first capture. In the capture made once more one does so
        # again and goes; the other passes. Time was asked twice of it: where it runs out of its time in the
        # capture after the drop, it stays as that capture finds it, and is not asked a third time.
        config, directory = self.designed({"extra": "slow", "second": "extra", "more": "again"}, files=(CORE, EXTRA, MORE),
                                          limit=LIMIT)
        waiting, dropping, rounds = execution._await_time, execution._drop_failing, []

        def waits(job_dir, baseline, slow):
            waiting(job_dir, baseline, slow)
            rounds.append(len(slow))
            (directory / freeze.ORIGINAL / "second.cfg").touch()  # from here on the second file is fast

        def drop(*arguments):
            dropped = dropping(*arguments)
            (directory / freeze.ORIGINAL / "third.cfg").touch()  # and from here on it is slow again
            return dropped
        with patch.object(execution, "_await_time", side_effect=waits), patch.object(execution, "_drop_failing", side_effect=drop):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(rounds[0], 2)  # both waited
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual((captured["captured_for_time"], self.baselines(config)),
                         (1, ["baseline-1", "baseline-2", "baseline-3", "baseline-4"]))
        self.assertEqual((self.original(directory)[1], [(item["path"], item["ended"]) for item in self.record(directory)["rejected"]
                                                        if item["round"] == "baseline"]), ([CORE, MORE], [(EXTRA, "timed_out")]))
        self.assertEqual(self.checks(directory), ({CORE: "passed", MORE: "timed_out"}, ["preexisting_failure"]))

    def test_the_result_says_that_a_capture_was_made_for_time_also_where_every_file_went_after_it(self):
        # Both designed files run out of their time in the first capture and in the one made once more: none is
        # left, and the job is back on the plan and the baseline it had before the design.
        config, directory = self.designed({"core": "slow", "extra": "slow"}, limit=LIMIT)
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "reason": REASON})
        self.assertEqual((captured["captured_for_time"], captured["reused"], captured["artifact"], self.original(directory)),
                         (1, True, "baseline-1", (self.original_head, [])))

    def test_a_call_that_was_stopped_before_the_capture_made_once_more_makes_that_capture_when_it_is_taken_again(self):
        config, directory = self.designed({"extra": "slow", "second": "extra"}, files=(CORE, EXTRA, MORE), limit=LIMIT)
        real, asked = freeze._capture, []

        def capture(*given, **named):
            asked.append(named["force"])
            if len(asked) == 2:  # the capture that is made once more for the file that ran out of its time
                raise RuntimeError("the node went away")
            return real(*given, **named)
        with patch.object(freeze, "_capture", side_effect=capture), self.assertRaisesRegex(RuntimeError, "the node went away"):
            invoke(config, "capture_baseline")
        # The file waits, named in the record of the waiting designs with the capture it was seen in; nothing went.
        waits = execution._read(directory / execution.PENDING_DESIGNS)[execution.TIMED_OUT_ONCE]
        self.assertEqual((len(waits["checks"]), self.original(directory)[1], self.gone(directory)), (1, [CORE, EXTRA, MORE], []))
        again = []

        def recorded(*given, **named):
            again.append(named["force"])
            return real(*given, **named)
        with patch.object(freeze, "_capture", side_effect=recorded):
            captured = self.op(config, "capture_baseline")
        # The capture the call finds saved is the one the file ran out of its time in: it says nothing new of the
        # file. The capture that is asked for time is made, whatever is saved; the file runs out of its time in
        # it too and goes, and the third capture of this call is the job's.
        self.assertEqual(again, [False, True, False])
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 2, "reason": REASON})
        self.assertEqual((self.original(directory)[1], [path for path, _, _ in self.gone(directory)]), ([CORE, MORE], [EXTRA]))
        self.assertEqual(len(self.said(directory, REASON)), 2)  # that it waits is said once, and then that it went

    def test_a_file_that_failed_goes_at_once_and_one_that_ran_out_of_time_beside_it_is_asked_once_more(self):
        # In one capture the file of core fails and the file of extra runs out of its time. The first goes at
        # once and the second stays; it runs out of its time in the capture made once more too, and goes then.
        config, directory = self.designed({"core": "fails", "extra": "slow", "second": "extra"}, files=(CORE, EXTRA, MORE),
                                          limit=LIMIT)
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 2, "performance": 0, "kept": 1, "reason": REASON})
        # The capture that asked the file of extra once more is the one after the first drop, which the job makes
        # for the drop: no capture was made for time alone, and the result counts none.
        self.assertNotIn("captured_for_time", captured)
        self.assertEqual((self.original(directory)[1], self.baselines(config)),
                         ([MORE], ["baseline-1", "baseline-2", "baseline-3", "baseline-4"]))
        self.assertEqual([(item["path"], item["ended"]) for item in self.record(directory)["rejected"] if item["round"] == "baseline"],
                         [(CORE, "failed"), (EXTRA, "timed_out")])
        first, second = self.said(directory, REASON)
        self.assertIn("1 of the 3 designed files did not pass as the trial of its design had found it (1 failed).", first)
        self.assertIn("stays as the baseline finds it. But 1 designed file ran out of its time in this capture and stays: "
                      "one run over the limit takes no file out, and a file that does not pass in the capture made once "
                      "more either is taken out then. A leaf that is left", first)
        self.assertIn("1 of the 2 designed files did not pass as the trial of its design had found it (1 ran out of time).",
                      second)
        self.assertNotIn("But ", second)
        self.assertEqual((self.checks(directory), execution._pending_designs(directory)), (({MORE: "passed"}, []), []))


class RepeatTests(FailingJob):
    def test_a_repeated_run_that_was_stopped_twice_takes_no_file_out(self):
        # Both designed files pass everywhere. The first repeated run of the file of extra in the capture ends as
        # a run does that a stopping signal ended on both of its starts (the mark a job of a local pair leaves on
        # such a run, put on the result where verification._run_check returns it). The row reads "passed, not
        # the same way twice": taken for a file that varied, the file went for good.
        config, directory = self.designed({})
        real, runs = verification._run_check, []

        def stopped(tree, check):
            result = real(tree, check)
            if EXTRA in check["argv"] and Path(tree).name == freeze.ORIGINAL:
                runs.append(result["status"])
                if len(runs) == 2:
                    result = {**result, "status": "failed", "exit_code": -9,
                              check_executor.RERUN: {"signal": 9, "stopped_again": True}}
            return result
        with patch.object(verification, "_run_check", side_effect=stopped), \
                patch.object(execution, "_drop_failing", side_effect=AssertionError("a stopped run was taken for a difference")):
            captured = self.op(config, "capture_baseline")
        self.assertGreaterEqual(len(runs), 2)
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual((self.original(directory)[1], self.gone(directory), self.baselines(config)),
                         ([CORE, EXTRA], [], ["baseline-1", "baseline-2"]))
        # The row is what the capture always made of it: a check that did not repeat, with the run's mark kept.
        baseline = json.loads((directory / "baseline-result.json").read_text())
        sealed = execution.checks_api._load_baseline(Path(baseline["original_baseline_path"]))
        row = next(result for result in sealed["results"] if EXTRA in " ".join(
            next(check["argv"] for check in sealed["checks"] if check["name"] == result["name"])))
        self.assertEqual((row["status"], row["stability"]["exit_stable"]), ("passed", False))
        self.assertEqual([run.get(check_executor.RERUN) for run in row["stability"]["repeats"] if run.get("differs")],
                         [{"signal": 9, "stopped_again": True}])

    def test_a_repeated_run_that_could_not_be_started_takes_no_file_out(self):
        # The same job; the first repeated run of the file of extra in the capture could not be started (what the
        # run of a check is whose program is not there, or of a compiled file whose toolchain is not). It gave no
        # verdict, as a first run that could not be started gives none: read as a difference between runs, the
        # file went at once.
        config, directory = self.designed({})
        real, runs = verification._run_check, []

        def unstarted(tree, check):
            result = real(tree, check)
            if EXTRA in check["argv"] and Path(tree).name == freeze.ORIGINAL:
                runs.append(result["status"])
                if len(runs) == 2:
                    result = {**result, "status": "execution_failed", "exit_code": None}
            return result
        with patch.object(verification, "_run_check", side_effect=unstarted), \
                patch.object(execution, "_drop_failing", side_effect=AssertionError("a run that never started was taken for a difference")):
            captured = self.op(config, "capture_baseline")
        self.assertGreaterEqual(len(runs), 2)
        self.assertNotIn("designed_tests_dropped", captured)
        self.assertEqual((self.original(directory)[1], self.gone(directory), self.baselines(config)),
                         ([CORE, EXTRA], [], ["baseline-1", "baseline-2"]))


class WholeDropTests(FailingJob):
    """What a call dropped in all where every remaining design goes after a file went for its own failure."""

    def test_the_counts_are_those_of_both_drops_where_a_check_of_the_project_still_fails_and_names_no_file(self):
        # The file of extra fails; the lint refuses the file of core and names none. The file that failed goes
        # alone, the lint fails in the capture made once more, and nothing says for which file: the rest goes.
        config, directory = self.designed({"extra": "fails", "second": "extra", "core": "silent"}, files=(CORE, EXTRA, MORE))
        captured = self.op(config, "capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 3, "performance": 0, "reason": REASON,
                                                              "also": ["breaks_retained_check"]})
        self.assertEqual((self.original(directory), captured["reused"], captured["artifact"]),
                         ((self.original_head, []), True, "baseline-1"))
        self.assertEqual(sorted((path, reasons[0]) for path, _, reasons in self.gone(directory)),
                         [(CORE, "breaks_retained_check"), (EXTRA, "not_passing_on_original"), (MORE, "breaks_retained_check")])
        self.assertEqual(execution._pending_designs(directory), [])

    def test_the_counts_are_those_of_both_drops_where_the_original_changed_under_the_capture_made_once_more(self):
        config, directory = self.designed({"extra": "fails", "second": "extra"}, files=(CORE, EXTRA, MORE))
        unchanged, dropping, went = baseline_guard.unchanged, execution._drop_failing, []

        def drop(*arguments):
            dropped = dropping(*arguments)
            went.append("a file")
            return dropped

        def changed(*arguments, **options):
            if went == ["a file"]:  # under the capture that follows the drop, once
                went.append("the original")
                raise baseline_guard.OriginalChanged("The original's inputs or environment changed during its baseline "
                                                     "capture (tree)")
            return unchanged(*arguments, **options)
        with patch.object(execution, "_drop_failing", side_effect=drop), \
                patch.object(baseline_guard, "unchanged", side_effect=changed):
            captured = self.op(config, "capture_baseline")
        self.assertEqual(went, ["a file", "the original"])
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 3, "performance": 0, "reason": REASON,
                                                              "also": ["original_changed_in_baseline"]})
        self.assertEqual(self.original(directory), (self.original_head, []))
        self.assertEqual(sorted((path, reasons[0]) for path, _, reasons in self.gone(directory)),
                         [(CORE, "original_changed_in_baseline"), (EXTRA, "not_passing_on_original"),
                          (MORE, "original_changed_in_baseline")])
        self.assertEqual(execution._pending_designs(directory), [])


# A designed file of a compiled language (the C library of test_compiled_design_job): a C++ file of leaf twice that
# fails where the ignored local file exists, beside a file of leaf sum that passes.
CPP_FAILS = (compiled_job.HEAD.replace("#include <string>\n", "#include <string>\n#include <fstream>\n")
             + "NANOLIZE_TEST(twice_two) {\n    std::ifstream local(\"local.cfg\");\n    NANOLIZE_CHECK(!local.good());\n"
               "    NANOLIZE_CHECK(twice(2) == 4);\n}\n")


@unittest.skipUnless(compiled_job.COMPILER, "no C and C++ compiler on PATH")
class CompiledFailTests(compiled_job.CJob):
    def test_a_file_of_a_compiled_language_that_fails_in_the_capture_goes_alone(self):
        sums, twice = FOLDER + "sum/test_sum.cpp", FOLDER + "twice/test_twice.cpp"
        self.wrote({"sum": {"test_sum.cpp": compiled_job.SUM_TEST}, "twice": {"test_twice.cpp": CPP_FAILS}})
        (self.root / ".git/info/exclude").write_text("local.cfg\n")
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["committed"]["tests"]), ("done", 2), designed)
        original = self.job_dir / freeze.ORIGINAL
        before = execution._text_git(original, "rev-parse", "HEAD")
        (original / "local.cfg").write_text("")
        captured = self.step("capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": REASON})
        record = self.read("designed-tests.json")
        self.assertEqual([item["path"] for item in record["accepted"]], [sums])
        gone, = [item for item in record["rejected"] if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["capability"], gone["reasons"][0], gone["ended"]),
                         (twice, "twice", "not_passing_on_original", "failed"))
        # The commit that is made holds what the designed commit held but for the file that went.
        self.assertEqual([line.split("\t") for line in execution._text_git(original, "diff", "--name-status", before, "HEAD").splitlines()],
                         [["D", twice]])
        plan = self.read("plan.json")
        self.assertEqual(sorted(check["capabilities"][0] for check in plan["checks"]["retained"] if check["name"].startswith("contract")),
                         ["sum"])
        self.assertEqual((captured["leaves_without_valid_test"], self.step("seal_contract")["outcome"]), ([], "done"))


# A designed file of vitest in a project whose test runner collects src/ alone (the job of test_designed_places): the
# stand-in for node fails a file that says so where the ignored local file exists, and the leaf's designer writes
# two files, of which the first says so.
VITEST_NODE = placed_job.JOB_NODE.replace(
    "names = re.findall(", 'passed = passed and not ("fails beside local.cfg" in text and os.path.exists("local.cfg"))\nnames = re.findall(', 1)
VITEST_MORE = ('import { expect, test } from "vitest";\nimport { run } from "../../core.js";\n\n'
               'test("triples", () => { expect(run(3)).toBe(6); expect(6).toBe(6); });\n')
VITEST_LEAF = """import json, os, sys
result, log = sys.argv[1:3]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    os.makedirs(payload["directory"], exist_ok=True)
    files = {"doubles.test.ts": %r, "triples.test.ts": %r}
    for name, content in files.items():
        with open(payload["directory"] + name, "w") as stream:
            stream.write(content)
    answer = {"tests": [{"path": payload["directory"] + name, "features": [], "knowledge_ids": []} for name in files]}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % (placed_job.JOB_TEST + "// fails beside local.cfg\n", VITEST_MORE)
assert VITEST_NODE != placed_job.JOB_NODE


class VitestFailTests(placed_job.PlacedJobTests):
    test_a_job_designs_seals_refuses_compares_and_delivers_with_a_placed_file = None  # the fixture's own test runs in its module

    def test_a_vitest_file_at_its_leafs_place_that_fails_in_the_capture_goes_alone_and_the_place_stays(self):
        place = "src/nanolize_contracts/"
        doubles, triples = place + "core/doubles.test.ts", place + "core/triples.test.ts"
        self.node.write_text(VITEST_NODE)
        (self.base / "leaf.py").write_text(VITEST_LEAF)
        (self.root / ".git/info/exclude").write_text("local.cfg\n")
        for name in ("create_workspace", "capture_baseline"):
            self.step(name)
        designed = self.step("design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["committed"]["tests"]), ("done", 2), designed)
        self.assertEqual(self.read("designed-tests.json")["places"], {"core": place})
        original = self.directory / freeze.ORIGINAL
        (original / "local.cfg").write_text("")
        captured = self.step("capture_baseline")
        self.assertEqual(captured["designed_tests_dropped"], {"tests": 1, "performance": 0, "kept": 1, "reason": REASON})
        record = self.read("designed-tests.json")
        self.assertEqual(([item["path"] for item in record["accepted"]], record["places"]), ([triples], {"core": place}))
        gone, = [item for item in record["rejected"] if item["round"] == "baseline"]
        self.assertEqual((gone["path"], gone["reasons"][0], gone["ended"]), (doubles, "not_passing_on_original", "failed"))
        self.assertEqual(((original / doubles).exists(), (original / triples).read_text()), (False, VITEST_MORE))
        # The leaf is tested by the file that stays, at the place the plan knows as the verifier's.
        self.assertEqual((captured["leaves_without_valid_test"], leaf_assignment.designed_places(self.read("plan.json"))), ([], [place]))
        self.assertEqual(self.step("seal_contract")["outcome"], "done")
        sealed = self.read("rewrite-state.json")
        self.assertEqual(([path in sealed["protected_files"] for path in (triples, doubles)], sealed["designed_test_directories"]),
                         ([True, False], [place]))


class CommitAgainTests(unittest.TestCase):
    """execution._commit_again: the files that stay, as the designed commit holds them."""

    def test_a_path_is_a_path_and_no_pattern(self):
        # Git reads a path as a pattern unless it is told not to: a file that stays under a directory named with
        # brackets (a project's route directories) brought back a file of the same name under a path that the
        # pattern matches, which was to go.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tree = Path(temporary.name)
        git = lambda *argv: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *argv], cwd=tree,
                                           check=True, capture_output=True, text=True).stdout.strip()
        git("init", "--quiet")
        (tree / "README").write_text("the original\n")
        git("add", ".")
        git("commit", "--quiet", "-m", "The original")
        base = git("rev-parse", "HEAD")
        stays, goes = "src/routes/[ab]/x.test.ts", "src/routes/a/x.test.ts"
        for name, content in ((stays, b"stays\r\n"), (goes, b"goes\n")):
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_bytes(content)
        git("add", ".")
        git("commit", "--quiet", "-m", "The designed files")
        designed = git("rev-parse", "HEAD")
        git("reset", "--quiet", "--hard", base)
        execution._commit_again(tree, designed, [stays])
        self.assertEqual(git("ls-tree", "-r", "--name-only", "HEAD").splitlines(), ["README", stays])
        self.assertEqual(((tree / stays).read_bytes(), (tree / goes).exists(), git("status", "--porcelain")), (b"stays\r\n", False, ""))


class FailedChecksTests(unittest.TestCase):
    """execution._designs_fail: which designed checks did not pass stably, by the capture's own record."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)
        execution._save(self.job / "baseline-result.json", {"original_baseline_path": "before"})
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": [{"call": 0}, {"call": 1}]})
        execution._save(self.job / "designed-tests.json", {"calls": [
            {"accepted": [{"path": "a", "check": "contract-a"}, {"path": "s", "check": "scenario-s"}],
             "pinned": [{"path": "p", "check": "contract-p"}]},
            {"accepted": [{"path": "b", "check": "contract-b"}]}]})

    def failed(self, results, issues=(), baseline="after"):
        record = {"results": [{"name": name, **result} for name, result in results.items()], "issues": list(issues)}
        with patch.object(execution.checks_api, "_load_baseline", lambda path: record):
            found, slow = execution._designs_fail(self.job, {"original_baseline_path": baseline})
        self.assertFalse(set(found) & set(slow))
        # Each check by how it ended, where its file goes now; AGAIN where it ran out of its time and is asked once more.
        return {**{name: item["ended"] for name, item in found.items()}, **dict.fromkeys(slow, AGAIN)}

    def test_a_designed_check_that_failed_ran_out_of_time_or_varied_is_one(self):
        passed = {"status": "passed", "exit_code": 0, "stability": {"runs": 2, "exit_stable": True, "output_stable": True}}
        ended = {
            "contract-a": {"status": "failed", "exit_code": 1},
            "contract-b": {"status": "timed_out", "exit_code": None},
            "contract-p": {**passed, "stability": {"runs": 2, "exit_stable": False, "output_stable": False}},
            "scenario-s": {**passed, "stability": {"runs": 2, "exit_stable": True, "output_stable": False}},
            # A check of the project's own that fails is no designed check: it has its own end (_designs_break).
            "lint": {"status": "failed", "exit_code": 2}}
        self.assertEqual(self.failed(ended), {"contract-a": "failed", "contract-b": AGAIN, "contract-p": "varied",
                                              "scenario-s": "varied"})
        # A file of a compiled language whose build did not pass failed, and one whose build ran out of its time
        # ran out of time, whatever status the row has for a reader that knows no builds.
        build = lambda status: {"status": "failed", "exit_code": 1, verification.BUILD: {"status": status}}
        self.assertEqual(self.failed({"contract-a": build("failed"), "contract-b": build("timed_out")}),
                         {"contract-a": "failed", "contract-b": AGAIN})
        # One that passed and exited otherwise did not pass; one the record's issues alone call flaky varied
        # (a record that dropped the stability of its results keeps the issue).
        self.assertEqual(self.failed({"contract-a": {"status": "passed", "exit_code": 3}}), {"contract-a": "failed"})
        self.assertEqual(self.failed({"contract-a": {"status": "passed", "exit_code": 0}},
                                     [{"code": "flaky_baseline_check", "checks": ["contract-a"]}]),
                         {"contract-a": "varied"})
        # None of them: every designed check passed and repeated, and one that was not repeated passed.
        self.assertEqual(self.failed({name: passed for name in ("contract-a", "contract-b", "contract-p", "scenario-s")}), {})
        self.assertEqual(self.failed({"contract-a": {"status": "passed", "exit_code": 0}}), {})

    def test_a_check_that_never_ran_is_none(self):
        # Its batch got no GPU, or its owner excluded it where the job's checks run: nothing was observed of the file.
        for reason in ("no_gpu_within_wait_limit", "excluded_cannot_run_here"):
            self.assertEqual(self.failed({"contract-a": {"status": "not_run", "exit_code": None, "reason": reason}}), {})

    def test_a_run_that_gave_no_verdict_for_a_reason_that_is_not_the_files_is_none(self):
        # A file that goes is gone for good, so only what the file itself showed counts. Each of these rows was
        # taken for the file's failure: a run that a stopping signal ended on both of its starts reads "failed"
        # with the signal for its exit status (a job of a local pair starts such a run once more), and the
        # others did not pass.
        stopped = {check_executor.RERUN: {"signal": 9, "stopped_again": True}}
        for said, row in (
                ("stopped twice by another process", {"status": "failed", "exit_code": -9, **stopped}),
                ("stopped twice, as a shell reports it", {"status": "failed", "exit_code": 143, **stopped}),
                ("could not be started", {"status": "execution_failed", "exit_code": None}),
                ("broke a runtime rule", {"status": "runtime_audit_failed", "exit_code": 0}),
                ("printed more than its limit", {"status": "output_limit_exceeded", "exit_code": None}),
                ("a row without a status", {"exit_code": 1}),
                ("the toolchain is not where the capture's checks ran",
                 {"status": "failed", "exit_code": 1, verification.BUILD: {"status": "unavailable"}})):
            with self.subTest(row=said):
                self.assertEqual(self.failed({"contract-a": row, "contract-b": {"status": "failed", "exit_code": 1}}),
                                 {"contract-b": "failed"})
        # A run that was started again after a signal and then ended by itself gave its verdict.
        again = {check_executor.RERUN: {"signal": 15}}
        self.assertEqual(self.failed({"contract-a": {"status": "failed", "exit_code": 1, **again}}), {"contract-a": "failed"})

    def test_a_repeated_run_that_gave_no_verdict_is_no_difference_between_runs(self):
        # A row that passed and is flaky by a repeated run that was stopped twice, or that ran out of its time: the
        # first is no verdict (the record of the run keeps its mark), the second is a time-out and is asked as one.
        stopped = {"status": "failed", "exit_code": -9, "differs": ["status", "exit_code"],
                   check_executor.RERUN: {"signal": 9, "stopped_again": True}}
        slow = {"status": "timed_out", "exit_code": None, "differs": ["status", "exit_code"]}
        other = {"status": "failed", "exit_code": 1, "differs": ["status", "exit_code"]}
        same = {"status": "passed", "exit_code": 0}
        row = lambda *repeats: {"status": "passed", "exit_code": 0, "stability": {
            "runs": len(repeats) + 1, "exit_stable": False, "output_stable": False, "repeats": list(repeats)}}
        for said, repeats, ended in (("stopped twice", (stopped,), None), ("stopped twice, then the same", (stopped, same), None),
                                     ("ran out of its time", (same, slow), AGAIN),
                                     ("stopped twice, and ran out of its time", (stopped, slow), AGAIN),
                                     ("ended otherwise", (other,), "varied"),
                                     ("stopped twice, and ended otherwise", (stopped, other), "varied"),
                                     ("ran out of its time, and ended otherwise", (slow, other), "varied")):
            with self.subTest(repeats=said):
                self.assertEqual(self.failed({"contract-a": row(*repeats)}), {} if ended is None else {"contract-a": ended})
        # The other ends that give no verdict for a first run give none for a repeated one: it could not be
        # started (which is also how the run of a compiled file ends whose toolchain is not there), or it never ran
        # for want of its GPU. Such a run is left out of the comparison; where no run with a verdict is left the
        # file stays. Taken for a difference between runs, each of them took the file out at once.
        differs = {"exit_code": None, "differs": ["status", "exit_code"]}
        unstarted = {"status": "execution_failed", **differs}
        for said, run in (("could not be started, or its toolchain is not there", unstarted),
                          ("no GPU in time", {"status": "not_run", "reason": check_executor.NO_GPU, **differs}),
                          ("excluded where the checks run", {"status": "not_run", "reason": check_executor.EXCLUDED, **differs})):
            with self.subTest(repeat=said):
                self.assertEqual(self.failed({"contract-a": row(run), "contract-b": row(same, run)}), {})
                self.assertEqual(self.failed({"contract-a": row(run, slow), "contract-b": row(run, other)}),
                                 {"contract-a": AGAIN, "contract-b": "varied"})
        self.assertEqual(self.failed({"contract-a": row(unstarted, stopped)}), {})
        # A repeated run that broke a runtime rule, or printed more than its limit, is a verdict: the file did
        # something else that time, and the check varied.
        for status in ("runtime_audit_failed", "output_limit_exceeded"):
            with self.subTest(repeat=status):
                self.assertEqual(self.failed({"contract-a": row({"status": status, **differs})}), {"contract-a": "varied"})
        # A scenario whose repeated run printed something else varied; one whose only differing run was stopped did not.
        printed = {"status": "passed", "exit_code": 0, "stability": {"runs": 2, "exit_stable": True, "output_stable": False,
                                                                     "repeats": [{**same, "differs": ["stdout"]}]}}
        self.assertEqual(self.failed({"scenario-s": printed}), {"scenario-s": "varied"})

    def test_time_is_asked_of_the_capture_that_is_made_once_more(self):
        slow, failed = {"status": "timed_out", "exit_code": None}, {"status": "failed", "exit_code": 1}
        passed = {"status": "passed", "exit_code": 0, "stability": {"runs": 2, "exit_stable": True, "output_stable": True}}
        again = {**passed, "stability": {"runs": 2, "exit_stable": False, "output_stable": False, "repeats": [
            {"status": "timed_out", "exit_code": None, "differs": ["status", "exit_code"]}]}}
        said = self.enterContext(patch.object(execution, "_event"))
        events = lambda: [call.args[2] for call in said.call_args_list]
        # The first capture: nothing goes for time; the record of the waiting designs names the files and the capture.
        self.assertEqual(self.failed({"contract-a": slow, "contract-b": again}, baseline="first"),
                         {"contract-a": AGAIN, "contract-b": AGAIN})
        execution._await_time(self.job, {"original_baseline_path": "first"}, ["contract-b", "contract-a"])
        pending = execution._read(self.job / execution.PENDING_DESIGNS)
        self.assertEqual((pending[execution.FAILING_DROPPED], pending[execution.TIMED_OUT_ONCE]),
                         (True, {"baseline": "first", "checks": ["contract-a", "contract-b"]}))
        self.assertEqual(len(events()), 1)
        self.assertIn("2 designed files ran out of their time. One run over the limit takes no file out", events()[0])
        # The same capture again (a call that was stopped before it made another) says nothing new: they wait on.
        self.assertEqual(self.failed({"contract-a": slow, "contract-b": again}, baseline="first"),
                         {"contract-a": AGAIN, "contract-b": AGAIN})
        execution._await_time(self.job, {"original_baseline_path": "first"}, ["contract-a", "contract-b"])
        self.assertEqual(len(events()), 1)  # (said once)
        # The capture made once more is the first verdict the job has of a file that waits, so the file is asked
        # everything there: it goes where it runs out of its time again (by its first run or by a repeated one),
        # where it fails and where it varies, and stays where it passes. (Asked for time alone, a file that ran
        # out of its time once and failed in this capture stayed in the sealed contract, where no capture had
        # ever seen it pass.) Of the files that do not wait nothing is asked: they were asked by the first capture.
        self.assertEqual(self.failed({"contract-a": slow, "contract-b": passed, "contract-p": failed, "scenario-s": slow},
                                     baseline="second"), {"contract-a": "timed_out"})
        self.assertEqual(self.failed({"contract-a": passed, "contract-b": again}, baseline="second"), {"contract-b": "timed_out"})
        self.assertEqual(self.failed({"contract-a": failed, "contract-b": passed, "contract-p": failed}, baseline="second"),
                         {"contract-a": "failed"})
        varied = {**passed, "stability": {"runs": 2, "exit_stable": False, "output_stable": False}}
        self.assertEqual(self.failed({"contract-a": passed, "contract-b": varied, "scenario-s": varied}, baseline="second"),
                         {"contract-b": "varied"})
        # Once that capture has been asked, none waits and nothing is asked again.
        execution._await_time(self.job, {"original_baseline_path": "second"}, [])
        pending = execution._read(self.job / execution.PENDING_DESIGNS)
        self.assertEqual((pending[execution.FAILING_DROPPED], execution.TIMED_OUT_ONCE in pending), (True, False))
        self.assertEqual(self.failed({"contract-a": slow, "contract-b": failed}, baseline="third"), {})
        # A job whose capture found nothing has no mark: asking of nothing writes nothing.
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": [{"call": 0}, {"call": 1}]})
        execution._await_time(self.job, {"original_baseline_path": "first"}, [])
        self.assertEqual(execution._read(self.job / execution.PENDING_DESIGNS), {"schema_version": 1, "designs": [{"call": 0}, {"call": 1}]})

    def test_a_leaf_whose_file_went_is_read_by_the_settle_as_one_whose_check_did_not_pass(self):
        # The rejections of round "baseline" that say how the file ended are those of files that went for their own
        # checks; the settle reads the leaf by them as it read the failing check while that stayed in the baseline.
        rejection = lambda leaf, **more: {"round": "baseline", "capability": leaf, "path": leaf, "reasons": ["x"], **more}
        execution._save(self.job / "designed-tests.json", {"calls": [
            {"rejected": [rejection("failed", ended="failed"), rejection("slow", ended="timed_out"),
                          rejection("varied", ended="varied"), rejection("both", ended="varied"), rejection("first", ended="failed"),
                          # Not these: a file that broke a check of the project, one that went with a changed original
                          # (neither says how the file ended), and a file a trial refused.
                          rejection("broke"), {**rejection("trial", ended="failed"), "round": 1}]},
            {"rejected": [rejection("both", ended="failed"), rejection("first", ended="varied"), "not a rejection"]}]})
        failed = execution._failed_in_capture(self.job)
        # (A leaf of which one file failed and another varied is read by the one that failed, whichever went first.)
        self.assertEqual(failed, {"failed": "not_passing_on_original", "slow": "not_passing_on_original",
                                  "varied": "not_repeated_identically", "both": "not_passing_on_original",
                                  "first": "not_passing_on_original"})
        plan = {"checks": {"retained": [{"name": "weak", "capabilities": [leaf]} for leaf in (*failed, "broke")]}}
        baseline = {"checks": [{"name": "weak", "status": "passed", "exit_code": 0}], "leaf_coverage": {"why_missing": {}}}
        leaves = [*failed, "broke"]
        # Without it every one of them is a leaf that nothing was designed for, which the policy drop leaves
        # out of the edition; with it each is the environment's, which is kept, as it was while the check stayed.
        self.assertEqual(set(untested.causes(plan, baseline, leaves).values()), {"no_valid_test"})
        told = untested.causes(plan, baseline, leaves, failed)
        self.assertEqual(told, {**dict.fromkeys(failed, "original_check_failed"), "broke": "no_valid_test"})
        self.assertEqual({capabilities.reason_group(told[leaf]) for leaf in failed}, {"environment"})
        # A leaf whose own checks all need hardware that is not here (a GPU project on a machine without one, for
        # which a designer wrote a test that runs on the processor) is the hardware's, which the policy drop
        # leaves out. Its file ran here: with a file that failed, ran out of time or varied it is the
        # environment's, as it was while the row stayed (a row that passed with cases says nothing of hardware).
        for reason, row in (("needs_gpu", {"status": "not_run", "exit_code": None, "reason": check_executor.EXCLUDED}),
                            ("all_cases_skipped", {"status": "passed", "exit_code": 0, "cases": {"executed": 0, "skipped": 2},
                                                   "case_skips": [{"reason": "CUDA is not available", "cases": 2}]})):
            with self.subTest(hardware=reason):
                hardware = {"checks": [{"name": "weak", **row}], "leaf_coverage": {"why_missing": {}}}
                self.assertEqual(set(untested.causes(plan, hardware, leaves).values()), {reason})
                self.assertEqual(capabilities.reason_group(reason), "hardware")
                self.assertEqual(untested.causes(plan, hardware, leaves, failed),
                                 {**dict.fromkeys(failed, "original_check_failed"), "broke": reason})
        # A record that cannot be read names no leaf.
        (self.job / "designed-tests.json").write_text("{")
        self.assertEqual(execution._failed_in_capture(self.job), {})

    def test_a_pairs_record_lists_a_file_the_capture_lost_to_time_or_instability_under_the_capture(self):
        # While such a file stayed in the baseline its check was a row of it, listed under the capture as one
        # that ran out of time or did not repeat. The row went with the file, and the decision is the same one.
        rejection = lambda leaf, **more: {"round": "baseline", "capability": leaf, "path": leaf, **more}
        execution._save(self.job / "designed-tests.json", {"rejected": [
            rejection("slow", ended="timed_out", reasons=["not_passing_on_original", "text"]),
            rejection("varied", ended="varied", reasons=["not_repeated_identically", "text"]),
            rejection("printed", ended="varied", printed=True, reasons=["not_repeated_identically", "text"]),
            # A file that failed there is a judgement, as a file that failed in its trial is.
            rejection("failed", ended="failed", reasons=["not_passing_on_original", "text"])]})
        self.assertEqual(pair_tools._lost({"job_dir": str(self.job)}), [
            ("capture_baseline", {"gate": "baseline", "item": "slow, round baseline", "reason": "timed_out"}),
            ("capture_baseline", {"gate": "baseline", "item": "varied, round baseline", "reason": "flaky"}),
            ("capture_baseline", {"gate": "baseline", "item": "printed, round baseline", "reason": "unstable_output"})])

    def test_nothing_is_said_where_it_was_asked_before_or_cannot_be_read(self):
        failed = {"contract-a": {"status": "failed", "exit_code": 1}}
        self.assertEqual(list(self.failed(failed)), ["contract-a"])
        # The capture is the one on record: a call that was stopped after it kept this capture had asked.
        self.assertEqual(self.failed(failed, baseline="before"), {})
        # Files went for this cause since these designs began to wait: the record of the designs says so.
        pending = execution._read(self.job / execution.PENDING_DESIGNS)
        execution._save(self.job / execution.PENDING_DESIGNS, {**pending, execution.FAILING_DROPPED: True})
        self.assertEqual(self.failed(failed), {})
        execution._save(self.job / execution.PENDING_DESIGNS, pending)
        self.assertEqual(list(self.failed(failed)), ["contract-a"])
        # No design waits, or a record cannot be read.
        with patch.object(execution.checks_api, "_load_baseline", side_effect=ValueError("no such baseline")):
            self.assertEqual(execution._designs_fail(self.job, {"original_baseline_path": "after"}), ({}, []))
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": []})
        self.assertEqual(self.failed(failed), {})
        (self.job / execution.PENDING_DESIGNS).unlink()
        self.assertEqual(self.failed(failed), {})

    def test_a_design_that_begins_to_wait_afterwards_is_asked_anew(self):
        # The record of the waiting designs says that files went; a design call that commits more files writes
        # it again without that, and the capture of all of them asks once more.
        execution._save(self.job / execution.PENDING_DESIGNS, {"schema_version": 1, "designs": [], execution.FAILING_DROPPED: True,
                                                               execution.TIMED_OUT_ONCE: {"baseline": "first", "checks": ["contract-a"]}})
        with patch.object(execution, "_design_calls", return_value=[{}]), \
                patch.object(execution, "_save", wraps=execution._save):
            execution._pend_design(self.job, {"git_head": "base"}, {"accepted": []})
        self.assertEqual(sorted(execution._read(self.job / execution.PENDING_DESIGNS)), ["designs", "schema_version"])


if __name__ == "__main__":
    unittest.main()
