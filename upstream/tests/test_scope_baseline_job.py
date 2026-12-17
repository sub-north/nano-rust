# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline in a job's freeze: what a capture finds, keeps and says; what a comparison and
acceptance make of it; the limit that stops a job; and that a job whose selection removes nothing
does none of it. Real controller jobs, driven one tool call at a time (job_tools.invoke); the checks
are small programs."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import capability_verification as scoped
from nanolize import execution, repair_policy, scope_baseline
from nanolize.job_tools import Context, acceptance, invoke, read_state

PASS = [sys.executable, "-c", "pass"]


def program(text):
    return [sys.executable, "-B", "-c", text]


class ScopeJob(unittest.TestCase):
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    EXCLUDED = ["extra"]
    APP = "import extra\nfrom core import read\n"  # brings the removed module in and uses nothing of it
    EXPORTS = 1  # checks of the kept capability that need the removed one
    REACHES = True  # whether kept code reaches into the removed capability at all

    def selection(self, controller, percent=50):
        return {**fixture.ExecutionTests.selection(self, controller, percent), "excluded": list(self.EXCLUDED)}

    def setUp(self):
        fixture.ExecutionTests.setUp(self)
        # The kept capability reaches into the removed one in two ways: a module that only imports it (stripped),
        # and a function that imports it when it is called and uses it (a boundary violation, never stripped).
        (self.root / "core.py").write_text(
            (self.root / "core.py").read_text()
            + ("\n\ndef export(value):\n    from extra import export as write\n    return write(value)\n"
               if self.REACHES else ""))
        (self.root / "app.py").write_text(self.APP if self.REACHES else "from core import read\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Reach into the optional feature")
        self.manifest["capabilities"][1]["paths"] = ["core.py", "app.py"]
        check = lambda name, text: {"name": name, "argv": program(text), "capabilities": ["core"], "compare": "output",
                                    "runtime": {"python": True, "modules": ["core"]}}
        self.manifest["checks"] += [
            *(check("core-export-%d" % number, "import core, app; print(core.export(%d))" % number)
              for number in range(1, self.EXPORTS + 1)),
            check("core-machine", "import core; print(core.read({}, 'x', 1))")]

    def start(self, **options):
        """A controller job after create_workspace: (config, job directory)."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS}, **options)
        job, config = self.direct_job(controller)
        self.assertEqual(invoke(config, "create_workspace")["outcome"], "created")
        return config, self.private(job, "")

    def machine(self, names=("core-machine",)):
        """Run the freeze with the checks ``names`` regressing wherever a comparison runs them (in the scope
        baseline tree and on the unchanged original alike): what a machine does to a check, not a scope."""
        real, calls = scoped.verify_capability_scope, []

        def comparing(path, baseline, **options):
            report = real(path, baseline, **options)
            calls.append((Path(path).name, options.get("_check_names")))
            for row in report["checks"]:
                if row["name"] in names and row["status"] == "passed":
                    row["status"] = "regressed"
            return report
        return patch.object(scoped, "verify_capability_scope", comparing), calls

    def scripted(self, rule):
        """Run the freeze with comparisons whose rows ``rule(where, call, name)`` changes: "regressed" for a
        check that regresses there although it ran and passed (what a machine does to a check), "passed" for
        one that passes there. ``where`` is the folder of the tree that is compared, ``call`` counts its
        comparisons from 1. Returns (the patch, the calls made: (where, the checks named))."""
        real, calls, counted = scoped.verify_capability_scope, [], {}

        def comparing(path, baseline, **options):
            report, where = real(path, baseline, **options), Path(path).name
            counted[where] = counted.get(where, 0) + 1
            calls.append((where, options.get("_check_names")))
            for row in report["checks"]:
                row["status"] = rule(where, counted[where], row["name"]) or row["status"]
            return report
        return patch.object(scoped, "verify_capability_scope", comparing), calls

    def events(self, job_dir):
        return json.loads((job_dir / "public.json").read_text())["events"]

    def said(self, job_dir):
        return [event for event in self.events(job_dir) if any("scope" in code for code in event.get("codes", ()))]


class CaptureTests(ScopeJob):
    def test_a_capture_finds_the_checks_that_fail_for_the_scope_and_says_them_without_a_name(self):
        config, job_dir = self.start()
        comparing, calls = self.machine()
        with comparing:
            result = invoke(config, "capture_baseline")
        found = result["scope_baseline"]
        # One check fails for the scope, one passes there, one fails there and on the original alike.
        self.assertEqual((found["status"], found["checks"], found["removed_capabilities"]), ("failed", 1, ["extra"]))
        self.assertEqual((found["attributed"], found["blocking"], found["unread"], found["cases_lost"]), (1, 0, 0, 0))
        # The result says it in counts and capability ids, for every caller: it is journaled, and the controller's
        # context is made of the journal. (Before: a summary with each failing check by its alias and what it
        # misses, and each place in kept code by file, line and name.)
        self.assertEqual(sorted(found), ["attributed", "blocking", "cases_lost", "checks", "removed_capabilities", "run",
                                         "status", "tree", "unread", "violation_capabilities", "violations",
                                         "violations_at_import"])
        for names in ("core.py", "app.py", "extra.py", "write", "check-2", "core-export", "core-machine"):
            self.assertNotIn(names, json.dumps(result))
        self.assertEqual({key: found["run"][key] for key in ("batch", "status", "checks", "failed", "new_findings",
                                                             "not_the_scopes", "undecided")},
                         {"batch": "original", "status": "failed", "checks": 3, "failed": 1, "new_findings": 1,
                          "not_the_scopes": 1, "undecided": 0})
        # The boundary violation is known from the files alone: how many, and whose; where and which name is the
        # record's.
        self.assertEqual((found["violations"], found["violations_at_import"], found["violation_capabilities"]), (1, 0, ["extra"]))
        self.assertEqual(found["tree"], {"removed_source": 1, "removed_resources": 0, "files_changed": 1,
                                         "statements_removed": 1, "statements_shortened": 0})
        # Every retained check ran in the tree; only what failed there ran there a second time, and once more on
        # the unchanged original.
        self.assertEqual(calls, [("scope-baseline", None), ("scope-baseline", ["core-export-1", "core-machine"]),
                                 ("original-worktree", ["core-export-1", "core-machine"])])
        # The job's record names the check, privately; the tree is a worktree of the job until the seal.
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual(record["checks"], {"core-export-1": {"cases": None, "exit_code": 1, "attributed": True,
                                                              "batch": "original",
                                                              "missing": {"module": "extra", "capabilities": ["extra"]}}})
        self.assertEqual([{key: item[key] for key in ("path", "line", "name", "removed_module", "capabilities", "at_import")}
                          for item in record["violations"]],
                         [{"path": "core.py", "line": 8, "name": "write", "removed_module": "extra",
                           "capabilities": ["extra"], "at_import": False}])
        self.assertEqual(record["edits"], {"app.py": [{"line": 1, "end_line": 1, "kind": "statement_removed",
                                                      "names": ["extra"], "after": "pass"}]})
        self.assertEqual(scope_baseline.failures(job_dir), {"core-export-1": {"cases": None, "exit_code": 1}})
        tree = job_dir / scope_baseline.TREE
        self.assertEqual((tree / "app.py").read_text(), "pass\nfrom core import read\n")
        self.assertFalse((tree / "extra.py").exists())
        self.assertTrue((job_dir / "original-worktree" / "extra.py").is_file())
        said = [event for event in self.events(job_dir) if any("scope" in code for code in event.get("codes", ()))]
        self.assertEqual([event["codes"] for event in said], [["scope_boundary_violations"], ["scope_baseline_failed"]])
        self.assertIn("1 places in kept code use a name of a capability the selection removes (extra); 0 of them fail "
                      "when their module is imported", said[0]["message"])
        self.assertEqual({event["phase"] for event in said}, {"baseline"})
        text = json.dumps([said, result])
        self.assertNotIn("core-export", text)
        self.assertNotIn("core-machine", text)
        self.assertIn("1 of the retained checks fail on the original once what the selection removes is taken out",
                      said[1]["message"])
        self.assertIn("1 more failed there and were not confirmed by a run on the unchanged original", said[1]["message"])
        # What becomes of such a check, as a comparison decides it. (Before: "they are never sent to an author, and
        # the delivery reports them as a gap of the scope", whatever a candidate does with them.)
        self.assertIn("one that a candidate fails only as the original fails it here is never sent to an author, and a "
                      "delivery reports it as a gap of the scope; one that a candidate fails in another way stays its "
                      "author's. The job's record names each check and, where its output names something as missing, "
                      "what that is.", said[1]["message"])

    def test_a_capture_of_a_plan_that_has_its_run_makes_no_other_and_the_seal_freezes_the_record(self):
        config, job_dir = self.start()
        comparing, calls = self.machine()
        with comparing:
            invoke(config, "capture_baseline")
            del calls[:]
            again = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual(calls, [])
        self.assertIs(again["scope_baseline"]["run"]["reused"], True)
        self.assertEqual(len(json.loads((job_dir / scope_baseline.RECORD).read_text())["runs"]), 1)
        sealed = invoke(config, "seal_contract")
        self.assertEqual(sealed["outcome"], "done")
        # The tree is gone with the seal, and the record is one of the files the checkpoint freezes. The seal
        # lists no cap for it: a candidate that passes such a check has no gap, so nothing is certain yet.
        self.assertFalse((job_dir / scope_baseline.TREE).exists())
        self.assertNotIn("scope-baseline", self.git("worktree", "list"))
        checkpoint = json.loads((job_dir / "checkpoint.json").read_text())
        self.assertIn(str(job_dir / scope_baseline.RECORD), checkpoint["frozen_hashes"])
        self.assertFalse(any(cap.get("reason") == "fails_in_scope_baseline" for cap in sealed["caps"]))

    def test_a_worktree_of_the_users_whose_folder_is_away_is_still_listed_after_a_capture_and_a_seal(self):
        # The job's repository is the user's own. Before: each run of the step and the seal pruned its worktrees,
        # and one whose folder was not there at that moment (a disk that is not mounted) lost its registration.
        theirs, away = self.base / "users-worktree", self.base / "not-mounted"
        self.git("worktree", "add", "--quiet", "--detach", str(theirs))
        config, job_dir = self.start()
        theirs.rename(away)
        self.assertEqual(invoke(config, "capture_baseline")["scope_baseline"]["run"]["status"], "failed")
        self.assertIn("worktree " + str(theirs) + "\n", self.git("worktree", "list", "--porcelain") + "\n")
        self.assertEqual(invoke(config, "seal_contract")["outcome"], "done")
        listed = self.git("worktree", "list", "--porcelain") + "\n"
        self.assertIn("worktree " + str(theirs) + "\n", listed)
        self.assertNotIn("scope-baseline", listed)  # the job's own tree went with the seal, by its path
        away.rename(theirs)
        self.assertEqual(subprocess.run(["git", "-C", str(theirs), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                         self.git("rev-parse", "HEAD"))

    def test_a_check_that_fails_in_the_tree_once_and_not_twice_is_no_finding_and_nobodys_excuse(self):
        # ``core-machine`` regresses in the tree's first comparison only: the machine, or the moment. Before: one
        # run in the tree and one on the original (which passes it) made it the scope's for the whole job, a gap
        # of the delivery, a finding toward the limit, and an excuse for a candidate's own regression of it.
        config, job_dir = self.start()
        stages = []

        def once(where, call, name):
            stages.append(json.loads((job_dir / "public.json").read_text()).get("step_progress", {}).get("stage"))
            return "regressed" if (where, call, name) == ("scope-baseline", 1, "core-machine") else None
        comparing, calls = self.scripted(once)
        with comparing:
            result = invoke(config, "capture_baseline")
        self.assertEqual(calls, [("scope-baseline", None), ("scope-baseline", ["core-export-1", "core-machine"]),
                                 ("original-worktree", ["core-export-1"])])
        run = result["scope_baseline"]["run"]
        self.assertEqual({key: run[key] for key in ("status", "failed", "new_findings", "not_repeated", "not_the_scopes")},
                         {"status": "failed", "failed": 1, "new_findings": 1, "not_repeated": 1, "not_the_scopes": 0})
        self.assertEqual(sorted(json.loads((job_dir / scope_baseline.RECORD).read_text())["checks"]), ["core-export-1"])
        self.assertEqual(sorted(scope_baseline.failures(job_dir)), ["core-export-1"])
        self.assertIn("1 more failed there once and did not fail the same way in a second run there, so not for the "
                      "scope.", self.said(job_dir)[-1]["message"])
        # While the step runs, the job's record says so: neither the capture's checks nor its knockouts. (Before:
        # the last stage the capture had told, for the whole length of the recipes and the batches.)
        self.assertEqual(set(stages), {"scope_baseline"})
        self.assertNotIn("step_progress", json.loads((job_dir / "public.json").read_text()))

    def test_a_check_whose_second_run_in_the_tree_gave_no_verdict_is_neither_kept_nor_a_chance_failure(self):
        # The check that fails for the scope runs out of time the second time. Nothing is known of it then: it is
        # no finding of this run and no chance failure, the run is no clean one, and the next capture of the plan
        # makes the run again, which finds it.
        config, job_dir = self.start()
        late = lambda where, call, name: "unverified" if (where, call, name) == ("scope-baseline", 2, "core-export-1") else None
        comparing, calls = self.scripted(late)
        with comparing:
            first = invoke(config, "capture_baseline")["scope_baseline"]
            self.assertEqual(calls, [("scope-baseline", None), ("scope-baseline", ["core-export-1"])])  # no control: nothing is left
            self.assertEqual({key: first["run"][key] for key in ("status", "failed", "new_findings", "not_repeated",
                                                                 "no_second_verdict", "not_the_scopes")},
                             {"status": "undecided", "failed": 0, "new_findings": 0, "not_repeated": 0,
                              "no_second_verdict": 1, "not_the_scopes": 0})
            self.assertEqual((first["checks"], scope_baseline.failures(job_dir)), (0, {}))
            said = self.said(job_dir)[-1]
            self.assertEqual(said["codes"], ["scope_baseline_undecided"])
            self.assertIn("1 more failed there once and gave no verdict in a second run there.", said["message"])
            self.assertNotIn("did not fail the same way", said["message"])
            again = invoke(config, "capture_baseline", {"force": True})["scope_baseline"]
        self.assertEqual((again["run"]["status"], again["run"]["failed"], again["checks"], sorted(scope_baseline.failures(job_dir))),
                         ("failed", 1, 1, ["core-export-1"]))

    def test_a_tree_that_cannot_be_prepared_is_said_and_the_job_goes_on(self):
        failing = [{"name": "prepare-extra", "argv": program("import extra")}]
        config, job_dir = self.start(prepare_checks=failing)
        result = invoke(config, "capture_baseline")
        self.assertEqual((result["outcome"], result["scope_baseline"]["run"]["status"],
                          result["scope_baseline"]["run"]["recipes_not_passed"]), ("ready", "not_prepared", 1))
        self.assertEqual(scope_baseline.failures(job_dir), {})
        self.assertIn(["scope_baseline_not_prepared"], [event.get("codes") for event in self.events(job_dir)])

    def test_a_run_that_cannot_be_made_is_said_made_again_once_and_never_fails_the_freeze(self):
        config, job_dir = self.start()
        with patch.object(scope_baseline, "build", side_effect=KeyError("a plan nobody expected")) as built:
            first = invoke(config, "capture_baseline")
            again = invoke(config, "capture_baseline", {"force": True})
            third = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual([result["outcome"] for result in (first, again, third)], ["ready"] * 3)
        self.assertEqual([(result["scope_baseline"]["run"]["status"], result["scope_baseline"]["run"].get("reused"))
                          for result in (first, again, third)],
                         [("unavailable", None), ("unavailable", None), ("unavailable", True)])
        self.assertEqual(built.call_count, 2)
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual([(run["status"], run["reason"], run["batch"]) for run in record["runs"]],
                         [("unavailable", "tree_not_built", "original")] * 2)
        self.assertEqual([event["codes"] for event in self.events(job_dir) if "codes" in event].count(
            ["scope_baseline_unavailable"]), 2)
        self.assertFalse((job_dir / scope_baseline.TREE).exists())
        # A capture that comes once the cause is gone would be the third try: the job goes on without one, and seals.
        self.assertEqual(invoke(config, "seal_contract")["outcome"], "done")

    def test_what_a_run_that_raised_keeps_of_its_error_names_no_place_of_the_machine(self):
        # The record is sealed with the contract. Before: it kept the error's own text, and that of an error of the
        # system names the path it failed on, that of a command its whole command line.
        place = "/a/place/of/this/machine/jobs/0123/scope-baseline"
        raised = [OSError(13, "Permission denied", place),
                  subprocess.TimeoutExpired(["git", "-C", place, "worktree", "add", "--detach", place], 300)]
        config, job_dir = self.start()
        with patch.object(scope_baseline, "build", side_effect=raised):
            for _ in raised:
                self.assertEqual(invoke(config, "capture_baseline", {"force": True})["scope_baseline"]["run"]["status"], "unavailable")
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual([(run["reason"], run["error"]) for run in record["runs"]],
                         [("tree_not_built", "PermissionError: Permission denied"),
                          ("tree_not_built", "TimeoutExpired: git did not end within 300 seconds")])
        self.assertNotIn("/a/place", json.dumps(record))


class RecordFromDiskTests(ScopeJob):
    def test_an_event_names_a_capability_only_if_the_plan_removes_it(self):
        # A run merges what the record on disk held with what it found, and its event and the pause's words are
        # public. Before: whatever stood in the place of a capability's id in an earlier entry was said.
        hidden = "pkg/kept_of_the_owner/painter.py"
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        path = job_dir / scope_baseline.RECORD
        record = json.loads(path.read_text())
        record["runs"][0]["status"] = "unavailable"  # a run that ended without a result is made again, once
        record["checks"]["earlier"] = {"cases": None, "exit_code": 1, "attributed": True, "batch": "original",
                                       "missing": {"module": "pkg.painter", "capabilities": [hidden, "core", "extra"]}}
        path.write_text(json.dumps(record))
        with patch.object(scope_baseline, "LIMIT", -1), self.assertRaises(execution.ScopeFailures) as stopped:
            invoke(config, "capture_baseline", {"force": True})
        said = [event["message"] for event in self.events(job_dir) if event.get("codes") == ["scope_baseline_failed"]]
        self.assertEqual(len(said), 2)
        self.assertIn("2 of the retained checks fail on the original once what the selection removes is taken out "
                      "(0 cases lost, for what belongs to extra).", said[1])
        # The pause names what this run's new checks miss: none is new here, so it names no capability at all.
        self.assertIn("found 0 new scope failures in one run (0 checks of kept capabilities fail on the original once "
                      "what the selection removes is taken out), more than the -1", stopped.exception.public_text)
        public = (job_dir / "public.json").read_text() + stopped.exception.public_text
        for wrong in (hidden, "pkg.painter", "belongs to core", "extra, "):
            self.assertNotIn(wrong, public, wrong)

    def test_a_file_that_holds_no_record_is_taken_for_none(self):
        config, job_dir = self.start()
        path = job_dir / scope_baseline.RECORD
        entry = {"cases": None, "exit_code": 1, "attributed": True, "batch": "original"}
        for damaged in ('{"checks": {"a": "no entry"}, "runs": []}', '{"checks": {"a": {}, "b": ["x"]}}', '{"checks": []}',
                        "[" * 100_000, "{", "", json.dumps({"checks": {"a": {**entry, "missing": ["kept.py"]}}}),
                        json.dumps({"checks": {"a": {**entry, "missing": {"capabilities": "extra"}}}}),
                        json.dumps({"checks": {}, "violations": {"path": "kept.py"}}),
                        json.dumps({"checks": {}, "violations": [3]}), json.dumps({"checks": {}, "blocking": ["kept.py"]}),
                        json.dumps({"checks": {}, "tree": ["kept.py"]})):
            path.write_text(damaged)
            self.assertIsNone(scope_baseline.load(job_dir), damaged[:60])
            self.assertEqual(scope_baseline.failures(job_dir), {})
        # What the freeze itself writes is a record, with a check whose output named nothing among its entries.
        for whole in ({"checks": {}}, {"checks": {"a": {**entry, "missing": None}, "b": {**entry, "missing": {"module": "m"}}},
                                       "violations": [], "blocking": {}, "tree": {}, "runs": []}):
            path.write_text(json.dumps(whole))
            self.assertEqual(scope_baseline.load(job_dir), whole)
        path.write_text("{")
        # The capture then makes its record anew, as for a job that has none.
        result = invoke(config, "capture_baseline")
        self.assertEqual((result["scope_baseline"]["run"]["status"], result["scope_baseline"]["checks"]), ("failed", 1))
        self.assertEqual(len(json.loads(path.read_text())["runs"]), 1)


class NothingFoundTests(ScopeJob):
    EXPORTS = 0
    REACHES = False  # no kept file reaches into the removed capability

    def test_a_scope_baseline_in_which_every_check_passes_keeps_its_record_and_says_no_event(self):
        config, job_dir = self.start()
        result = invoke(config, "capture_baseline")
        found = result["scope_baseline"]
        self.assertEqual((found["status"], found["checks"], found["violations"], found["run"]["status"],
                          found["run"]["checks"], found["tree"]["removed_source"]), ("passed", 0, 0, "passed", 2, 1))
        self.assertEqual(json.loads((job_dir / scope_baseline.RECORD).read_text())["checks"], {})
        self.assertTrue((job_dir / scope_baseline.TREE / "core.py").is_file())
        self.assertFalse(any("scope" in code for event in self.events(job_dir) for code in event.get("codes", ())))
        sealed = invoke(config, "seal_contract")
        self.assertFalse(any(cap.get("reason") == "fails_in_scope_baseline" for cap in sealed["caps"]))
        self.assertEqual(scope_baseline.failures(job_dir), {})

    def test_a_run_in_which_nothing_that_failed_was_confirmed_is_no_clean_run_and_is_made_again_once(self):
        # Every check that fails in the tree fails on the unchanged original too. Before: the run was ``passed``,
        # read as a clean run and was never made again; only a count in it told.
        config, job_dir = self.start()
        comparing, calls = self.machine()
        with comparing:
            first = invoke(config, "capture_baseline")
            again = invoke(config, "capture_baseline", {"force": True})
            third = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual([(result["scope_baseline"]["status"], result["scope_baseline"]["run"]["status"],
                           result["scope_baseline"]["run"]["not_the_scopes"], result["scope_baseline"]["run"].get("reused"))
                          for result in (first, again, third)],
                         [("undecided", "undecided", 1, None), ("undecided", "undecided", 1, None), ("undecided", "undecided", 1, True)])
        self.assertEqual([event["codes"] for event in self.said(job_dir)], [["scope_baseline_undecided"]] * 2)
        self.assertEqual(json.loads((job_dir / scope_baseline.RECORD).read_text())["checks"], {})
        self.assertEqual(invoke(config, "seal_contract")["outcome"], "done")


class AttributionTests(ScopeJob):
    def compared(self, job_dir, **told):
        """A comparison of a candidate that is the original without the removed capability's file."""
        worktree, baseline = job_dir / "worktree", json.loads((job_dir / "baseline-result.json").read_text())
        subprocess.run(["git", "-C", str(worktree), "rm", "--quiet", "extra.py"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(worktree), "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet",
                        "-m", "candidate"], check=True, capture_output=True)
        return scoped.verify_capability_scope(worktree, baseline["baseline_path"], allow_execution=True, **told)

    def test_a_check_that_fails_as_it_fails_in_the_scope_baseline_is_no_authors_to_repair(self):
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        plan = json.loads((job_dir / "plan.json").read_text())
        told = self.compared(job_dir, _scope_failures=scope_baseline.failures(job_dir))
        row = next(item for item in told["checks"] if item["name"] == "core-export-1")
        self.assertEqual((row["status"], row["reason"], row["criterion"]), ("unverified", "fails_in_scope_baseline", False))
        self.assertEqual(told["not_criteria"], [{"name": "core-export-1", "reason": "fails_in_scope_baseline"}])
        self.assertEqual(told["status"], "checks_passed")  # the candidate is judged by the checks that are criteria
        classified = repair_policy.classify_verification_failures(plan, told)
        self.assertEqual((classified["failed_checks"], classified["repairable"], classified["unverified_checks"]),
                         ([], False, []))
        self.assertEqual(classified["not_criteria"], [{"id": "check-2", "capabilities": ["core"], "global_obligation": False,
                                                       "reason": "fails_in_scope_baseline"}])
        self.assertEqual([check["name"] for check, passed in repair_policy.criteria(plan, told, classified) if passed],
                         ["core-contract", "core-machine"])
        self.assertEqual(execution._unresolved_failures(plan, told), [])
        # Delivery names it as a gap of the scope, never as a failure, and nothing after the seal closes it.
        state = read_state(config)
        ready = {"outcome": "ready", "issues": []}
        detail = acceptance._coverage_detail(plan, ready, {"verification_status": "ready"}, [], None,
                                             [item["id"] for item in classified["not_criteria"]])
        self.assertEqual(detail["baseline_checks"], {"fails_in_scope_baseline": ["check-2"]})
        self.assertFalse(acceptance.closable(config, "original_coverage_incomplete", detail, sealed=True))
        self.assertIsNone(acceptance._coverage_detail(plan, ready, {"verification_status": "ready"}, [], None))
        # As acceptance reads the comparison: the gap is there, it is no failure, and nothing is left to repair.
        evidence = dict(binding={"candidate": "candidate-1"}, verification=told, checks=None, installation=None,
                        coverage=ready, baseline={"verification_status": "ready"}, selected="candidate-1", unstable=[])
        judged = acceptance.evaluate_acceptance(config, plan, **evidence)
        gap = judged["details"]["original_coverage_incomplete"]
        self.assertEqual((gap["failed"], gap["closable"], gap["baseline_checks"]),
                         (False, False, {"fails_in_scope_baseline": ["check-2"]}))
        self.assertNotIn(acceptance.COMPARISON, judged["gaps"])
        self.assertEqual(judged["not_criteria"], [{"check": "check-2", "reason": "fails_in_scope_baseline"}])
        self.assertIsNotNone(state)

    def test_a_comparison_that_is_not_told_holds_the_same_failure_against_the_candidate(self):
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        plan = json.loads((job_dir / "plan.json").read_text())
        plain = self.compared(job_dir)
        self.assertEqual(next(item["status"] for item in plain["checks"] if item["name"] == "core-export-1"), "regressed")
        classified = repair_policy.classify_verification_failures(plan, plain)
        self.assertEqual(([item["id"] for item in classified["failed_checks"]], classified["repairable"]), (["check-2"], True))

    def test_a_case_the_candidate_loses_beyond_the_scopes_stays_its_own(self):
        then = {"t::one": "passed", "t::two": "passed"}
        check = {"name": "cases", "compare": "exit"}
        before = {"name": "cases", "status": "passed", "exit_code": 0, "case_status": then}
        lost = lambda *cases: {"name": "cases", "status": "failed", "exit_code": 1,
                               "case_status": {**then, **{case: "failed" for case in cases}}}
        for candidate, cases, explained in ((lost("t::one"), ["t::one"], True), (lost("t::one", "t::two"), ["t::one"], False),
                                            (lost("t::two"), ["t::one"], False), (lost("t::one"), None, False)):
            row = scoped._compare(check, before, candidate)
            self.assertEqual(row["status"], "regressed")
            self.assertIs(scope_baseline.explains({"cases": cases, "exit_code": 1}, row), explained)
        # A candidate whose run of the check ran out of time is never excused, whatever the tree lost.
        late = scoped._compare(check, before, {"name": "cases", "status": "timed_out", "exit_code": None})
        self.assertEqual(late["status"], "regressed")
        self.assertFalse(scope_baseline.explains({"cases": ["t::one", "t::two"], "exit_code": 1}, late))


class LimitTests(ScopeJob):
    EXPORTS = 6

    def test_more_new_findings_than_the_limit_stop_the_job_once_and_a_resumed_capture_goes_on(self):
        config, job_dir = self.start()
        with self.assertRaises(execution.ScopeFailures) as stopped:
            invoke(config, "capture_baseline")
        self.assertIsInstance(stopped.exception, execution.JobHeld)  # a wait, never a failure of the job
        self.assertIn("found 6 new scope failures in one run", stopped.exception.public_text)
        self.assertIn("more than the 5 a job goes on with by itself", stopped.exception.public_text)
        self.assertIn("belongs to extra", stopped.exception.public_text)
        self.assertNotIn("core-export", stopped.exception.public_text)
        # What a resume does, as the code does it: only a failure the tree shows is taken from an author. (Before:
        # "it goes on, never sends these checks to an author and delivers them as gaps of the scope".)
        self.assertIn("or resume this one (nanolize job-resume): it goes on with what it found. A check that a candidate "
                      "then fails only as the scope baseline shows it failing is never sent to an author, and a delivery "
                      "carries it as a gap; one that a candidate fails in another way stays its author's to make pass.",
                      stopped.exception.public_text)
        self.assertNotIn("delivers them as gaps", stopped.exception.public_text)
        self.assertIn("scope_failures", execution.WAITS)
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual((record["runs"][0]["stopped"], record["runs"][0]["new_findings"], len(record["checks"])), (True, 6, 6))
        # What the stopped call observed stays on record: the capture a resume makes reuses the baseline and
        # the run, raises nothing, and the freeze goes on to its seal with the findings as gaps.
        again = invoke(config, "capture_baseline")
        self.assertEqual((again["reused"], again["scope_baseline"]["run"]["reused"], again["scope_baseline"]["checks"]),
                         (True, True, 6))
        self.assertEqual(invoke(config, "seal_contract")["outcome"], "done")

    def test_the_limit_itself_stops_nothing(self):
        config, job_dir = self.start()
        with patch.object(scope_baseline, "LIMIT", 6):
            result = invoke(config, "capture_baseline")
        self.assertEqual((result["scope_baseline"]["run"]["new_findings"], result["scope_baseline"]["run"].get("stopped")), (6, None))


class AtImportTests(ScopeJob):
    EXPORTS = 6
    APP = "import extra\nfrom core import read\nVALUE = extra.export(1)\n"  # uses the removed module while it is imported

    def test_a_tree_with_a_kept_file_that_cannot_be_imported_attributes_no_check_and_counts_the_checks(self):
        config, job_dir = self.start()
        with patch.object(scope_baseline, "LIMIT", 6):  # six checks fail in the tree, with one kept file: at the limit
            result = invoke(config, "capture_baseline")
        found = result["scope_baseline"]
        self.assertEqual((found["checks"], found["attributed"], found["blocking"], found["run"]["new_findings"],
                          found["run"]["attributed"], found["run"].get("stopped")), (6, 0, 1, 6, False, None))
        self.assertEqual((found["violations"], found["violations_at_import"]), (2, 1))
        held = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertIn({"path": "app.py", "line": 1, "name": "extra", "removed_module": "extra", "capabilities": ["extra"],
                       "at_import": True},
                      [{key: item[key] for key in ("path", "line", "name", "removed_module", "capabilities", "at_import")}
                       for item in held["violations"]])
        self.assertEqual({item["attributed"] for item in held["checks"].values()}, {False})
        self.assertEqual((job_dir / scope_baseline.TREE / "app.py").read_text(), self.APP)  # used: never stripped
        said = [event for event in self.events(job_dir) if any("scope" in code for code in event.get("codes", ()))]
        self.assertIn("1 of them fail when their module is imported", said[0]["message"])
        self.assertIn("no retained check is said to fail for the scope. 1 kept files still import removed code where "
                      "they are imported, so the tree cannot say what a check needs: the 6 checks that fail in it are "
                      "attributed to nothing and stay their authors' to make pass. Those of them that this run found "
                      "count toward the limit (6); the record names the files that still import removed code and those "
                      "that could not be read, each with why it was not.", said[1]["message"])
        # Such a tree says nothing check by check: no comparison is given anything, so a candidate's failure of
        # one of these checks stays its author's, and no designed file is tried in that tree.
        self.assertEqual(scope_baseline.failures(job_dir), {})
        plan = json.loads((job_dir / "plan.json").read_text())
        self.assertIsNone(execution._scope_trial(job_dir, plan, job_dir / "original-worktree"))
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual(record["blocking"], {"app.py": ["extra"]})

    def test_such_a_tree_stops_the_job_for_the_checks_that_fail_in_it_and_not_for_its_files(self):
        # One kept file that cannot be imported in the tree, and six checks that fail there and pass on the unchanged
        # original: each is a check an author would be paid for and cannot make pass. Before: the file was the one
        # finding, so the job in which most checks fail at import was the job that never stopped.
        config, job_dir = self.start()
        with self.assertRaises(execution.ScopeFailures) as stopped:
            invoke(config, "capture_baseline")
        self.assertIn("found 6 new scope failures in one run", stopped.exception.public_text)
        run = json.loads((job_dir / scope_baseline.RECORD).read_text())["runs"][0]
        self.assertEqual((run["stopped"], run["new_findings"], run["new_checks"], run["attributed"], run["blocking"]),
                         (True, 6, 6, False, 1))
        self.assertEqual(scope_baseline.failures(job_dir), {})  # and none of them is anybody's excuse

    def test_a_stop_for_files_that_cannot_be_imported_says_that_every_check_stays_its_authors(self):
        # Before: the same words as for a tree that attributes its checks ("never sends these checks to an author and
        # delivers them as gaps of the scope"), where no check is attributed and none is ever set aside.
        config, job_dir = self.start()
        with self.assertRaises(execution.ScopeFailures) as stopped:  # the six checks are the findings: over the limit
            invoke(config, "capture_baseline")
        said = stopped.exception.public_text
        self.assertIn("found 6 new scope failures in one run, more than the 5 a job goes on with by itself: 6 checks of "
                      "kept capabilities newly fail on the original once what the selection removes is taken out, and "
                      "pass on it unchanged (what their output names as missing belongs to extra). Its tree holds 1 "
                      "kept files that still import removed code where they are imported, so that none can be imported "
                      "there. Such a tree says nothing check by check: these checks are attributed to nothing. This job "
                      "called no author since.", said)
        self.assertIn("names the kept files that still import removed code, and names the places in kept code that use "
                      "a removed name and the checks.", said)
        self.assertIn("it goes on with what it found. While its tree holds such a file, the tree attributes no check to "
                      "the scope, and each check stays its author's to make pass.", said)
        for wrong in ("never sent to an author", "as a gap", "core-export", "app.py", "could not be read"):
            self.assertNotIn(wrong, said)

    def test_kept_files_that_could_not_be_read_are_no_findings_and_are_said_as_the_record_has_them(self):
        # A kept file the stripper cannot read may import anything: with one, the tree attributes nothing, like a
        # tree with a file that cannot be imported. The files are no findings (the checks that fail are), and the
        # record names them, each with why it was not read (before: it counted them, and whoever ran the job had
        # to find them). The event is public and names no file: it says where they are named.
        real = scope_baseline.build

        def unread(*arguments, **options):
            found, report, project = real(*arguments, **options)
            report.update(unread=["kept_two.py", "kept_one.py"], unread_why={"kept_one.py": "it is no Python source that parses"},
                          sound=False, totals={**report["totals"], "unread": 2})
            return found, report, project
        config, job_dir = self.start()
        with patch.object(scope_baseline, "build", unread), self.assertRaises(execution.ScopeFailures) as stopped:
            invoke(config, "capture_baseline")
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual((record["runs"][0]["new_findings"], record["tree"]["unread"], sorted(record["blocking"])),
                         (6, 2, ["app.py"]))
        self.assertEqual(record["unread"], {"kept_one.py": "it is no Python source that parses",
                                            "kept_two.py": "it could not be read"})
        said = stopped.exception.public_text
        self.assertIn("found 6 new scope failures in one run, more than the 5 a job goes on with by itself: 6 checks of "
                      "kept capabilities newly fail on the original once what the selection removes is taken out, and "
                      "pass on it unchanged (what their output names as missing belongs to extra). Its tree holds 1 "
                      "kept files that still import removed code where they are imported, so that none can be imported "
                      "there and 2 kept files that could not be read for what they import, so that none is known to be "
                      "importable there. Such a tree says nothing check by check", said)
        self.assertIn("names the kept files that still import removed code, names those that could not be read, each "
                      "with why it was not, and names the places in kept code that use a removed name and the checks.", said)
        self.assertNotIn("kept_one.py", said)
        event = next(event["message"] for event in self.events(job_dir) if event.get("codes") == ["scope_baseline_failed"])
        self.assertIn("1 kept files still import removed code where they are imported and 2 kept files could not be read "
                      "for what they import, so the tree cannot say what a check needs: the 6 checks that fail in it are "
                      "attributed to nothing and stay their authors' to make pass. Those of them that this run found "
                      "count toward the limit (6); the record names the files that still import removed code and those "
                      "that could not be read, each with why it was not.", event)
        self.assertNotIn("kept_one.py", event)
        for text in (said, event):
            self.assertNotIn("kept_one", text)


class TwoRunTests(ScopeJob):
    EXPORTS = 3

    def test_a_later_run_drops_what_it_does_not_show_again_and_counts_only_what_is_new(self):
        from nanolize.job_tools import freeze
        config, job_dir = self.start()
        first = invoke(config, "capture_baseline")["scope_baseline"]
        self.assertEqual((first["checks"], first["run"]["new_findings"], first["run"]["batch"]), (3, 3, "original"))
        # The capture that follows a design is a capture of another plan: here the same checks under another
        # plan's digest, and comparisons that show something else of them than the first run saw.
        plan = json.loads((job_dir / "plan.json").read_text())
        baseline = json.loads((job_dir / "baseline-result.json").read_text())
        later = {"baseline": {**baseline, "plan_sha256": "0" * 64}, "artifact": "the baseline with the designed tests"}

        def second(where, call, name):
            return {("scope-baseline", "core-export-1"): "passed",        # it passes in the tree now
                    ("original-worktree", "core-export-2"): "regressed",  # it fails on the unchanged original too now
                    # It fails in the tree again, and its second run there gives no verdict: nothing new is known.
                    ("scope-baseline", "core-export-3"): "unverified" if call == 2 else None,
                    ("scope-baseline", "core-machine"): "regressed"}.get((where, name))  # new: twice in the tree
        comparing, calls = self.scripted(second)
        ctx = Context(config, read_state(config), "owner")
        (job_dir / scope_baseline.TREE / "left-in-the-first-tree").write_text("x\n")
        # The limit counts what this run found new: one check, although the record holds two afterwards.
        with comparing, patch.object(scope_baseline, "LIMIT", 0), self.assertRaises(execution.ScopeFailures) as stopped:
            freeze._scope_baseline(ctx, plan, later)
        self.assertIn("found 1 new scope failures in one run", stopped.exception.public_text)
        failing = ["core-export-2", "core-export-3", "core-machine"]
        self.assertEqual(calls, [("scope-baseline", None), ("scope-baseline", failing),
                                 ("original-worktree", ["core-export-2", "core-machine"])])
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        # ``core-export-1`` passes in the tree now and ``core-export-2`` fails on the unchanged original too now
        # (before: it stayed attributed all the same); ``core-export-3`` stays what the first run found, since
        # this run says nothing against it; ``core-machine`` is this run's, with what it printed, since it ended
        # with 0.
        self.assertEqual({name: (item["batch"], item["exit_code"], "output_sha256" in item) for name, item in record["checks"].items()},
                         {"core-export-3": ("original", 1, False), "core-machine": ("designed", 0, True)})
        self.assertEqual([len(digest) for digest in record["checks"]["core-machine"]["output_sha256"]], [64, 64])
        self.assertEqual(scope_baseline.failures(job_dir)["core-machine"],
                         {"cases": None, "exit_code": 0, "output_sha256": record["checks"]["core-machine"]["output_sha256"]})
        self.assertEqual([{key: run[key] for key in ("batch", "status", "failed", "new_findings", "new_checks",
                                                     "not_the_scopes", "not_repeated", "no_second_verdict")}
                          for run in record["runs"]],
                         [{"batch": "original", "status": "failed", "failed": 3, "new_findings": 3, "new_checks": 3,
                           "not_the_scopes": 0, "not_repeated": 0, "no_second_verdict": 0},
                          {"batch": "designed", "status": "failed", "failed": 1, "new_findings": 1, "new_checks": 1,
                           "not_the_scopes": 1, "not_repeated": 0, "no_second_verdict": 1}])
        self.assertIs(record["runs"][1]["stopped"], True)
        # The tree was built again for the second run (what lay in the first run's is gone), and a capture of
        # that plan makes no third.
        self.assertTrue((job_dir / scope_baseline.TREE / "core.py").is_file())
        self.assertFalse((job_dir / scope_baseline.TREE / "left-in-the-first-tree").exists())
        del calls[:]
        with comparing:
            again = freeze._scope_baseline(ctx, plan, later)
        self.assertEqual((calls, again["scope_baseline"]["run"]["reused"], again["scope_baseline"]["checks"]), ([], True, 2))


class ByHandTests(ScopeJob):
    EXPORTS = 6

    def test_a_call_by_hand_on_a_pairs_main_job_ends_with_the_pauses_words_and_not_with_the_note_on_its_draft_job(self):
        # The main job of a pair that pauses for its scope baseline notes, after its pause, what became of its draft
        # job. Before: a call by hand said that note again as "what the wait tells the owner to do", so the record
        # ended with the note twice and no longer with the findings and the two ways on.
        from nanolize import job_debug
        config, job_dir = self.start()
        with self.assertRaises(execution.ScopeFailures) as stopped:
            invoke(config, "capture_baseline")
        said = stopped.exception.public_text
        note = ("The draft job of this pair (0123) was asked to hold after its current step: it starts no further "
                "author call while this job waits.")
        # As the worker settles it (execution._worker): the pause with its words, then the note.
        execution._update_public(job_dir, lambda record: execution._paused(record, said, waits_for="scope_failures"))
        execution.ExecutionController._note(job_dir, note, "draft_held")
        for calls in (1, 2):
            again = job_debug.call(job_dir, "capture_baseline", {}, allow_execution=True)
            self.assertEqual((again["outcome"], again["scope_baseline"]["run"]["reused"]), ("ready", True), again)
            record = json.loads((job_dir / "public.json").read_text())
            self.assertEqual((record["status"], record["waits_for"], record["resume_available"]), ("paused", "scope_failures", True))
            messages = [event["message"] for event in record["events"]]
            self.assertEqual(messages[-2:], ["Manual tool calls ended; the job still waits.", said])
            self.assertEqual((messages.count(note), messages.count(said)), (1, 1 + calls))
        # The rule: the newest event of the pause that carries no code. A note carries its code; the pause's words none.
        before = {"status": "paused", "waits_for": "scope_failures",
                  "events": [{"phase": "baseline", "message": "Capturing"}, {"phase": "paused", "message": said},
                             {"phase": "paused", "message": note, "codes": ["draft_not_reached"]}]}
        after = job_debug._still_waiting(config, {"status": "running", "events": []}, before, "Calls ended.")
        self.assertEqual(([event["message"] for event in after["events"]], after["waits_for"]), (["Calls ended.", said], "scope_failures"))


class TrialTests(ScopeJob):
    """What a design is given to try its files with (execution._scope_trial), on a real job's tree."""

    def designed(self, name, body):
        path = "checks/%s.py" % name
        return {"path": path, "content": body, "capability": "core",
                "check": {"name": "designed-" + name, "argv": [sys.executable, "-B", path], "env": {"PYTHONPATH": "."},
                          "compare": "output", "inputs": [path]}}

    def held(self, tree):
        """What Git says of a worktree's files: changed, untracked or ignored (the job's own folder is always there)."""
        return subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--ignored"], capture_output=True, text=True).stdout

    def shown(self, original, tests):
        """What the files' trial kept: a sealed baseline of their checks, made in a copy of the original (as a
        design's trial runs in a repository of its own), where a file ``only-in-trial`` stands."""
        import shutil
        from nanolize import verification
        tree = self.base / "trial"
        shutil.copytree(original, tree, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        (tree / "only-in-trial").write_text("x\n")
        for arguments in (["init", "--quiet", "--initial-branch=main"], ["add", "--all"],
                          ["-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet", "-m", "trial"]):
            subprocess.run(["git", "-C", str(tree), *arguments], check=True, capture_output=True)
        for test in tests:
            (tree / test["path"]).parent.mkdir(exist_ok=True)
            (tree / test["path"]).write_text(test["content"])
        record = verification.capture_baseline(tree, [test["check"] for test in tests], output=self.base / "trial.json",
                                               allow_execution=True)
        self.assertEqual((record["status"], record["issues"]), ("baseline_captured", []))
        return {test["check"]["name"]: str(self.base / "trial.json") for test in tests}

    def test_a_file_is_refused_only_where_it_fails_in_the_tree_and_passes_on_the_unchanged_original(self):
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        plan, original = json.loads((job_dir / "plan.json").read_text()), job_dir / "original-worktree"
        tests = [self.designed("passes", "from core import read\nprint(read({}, 'x', 1))\n"),
                 self.designed("uses_extra", "import extra\nprint(extra.export(1))\n"),
                 # It needs what the removed module's file brings, and its output names nothing of it.
                 self.designed("unnamed", "import os, sys\nprint('registered')\nsys.exit(0 if os.path.exists('extra.py') else 3)\n"),
                 # It passes where its trial ran, and neither in the tree nor on the job's original: the place, not the scope.
                 self.designed("elsewhere", "import os, sys\nprint('ready')\nsys.exit(0 if os.path.exists('only-in-trial') else 3)\n"),
                 # It needs the removed module's file too, and where that is there it leaves a file of its own beside it.
                 self.designed("writes", "import os, sys\nprint('wrote')\nif not os.path.exists('extra.py'):\n    sys.exit(3)\n"
                                         "if not os.path.exists('only-in-trial'):\n    open('left-by-the-file.txt', 'w').write('x')\n")]
        oracles = self.shown(original, tests)
        held = {tree: self.held(tree) for tree in (original, job_dir / scope_baseline.TREE)}
        trial = execution._scope_trial(job_dir, plan, original)
        refused = trial(tests[1:], oracles, tests[:1])
        # Before: every file that failed in the tree was refused, on that one run. ``elsewhere`` was refused although
        # it fails on the unchanged original as well, with a sentence that told its designer to take out a dependency.
        self.assertEqual(sorted(refused), ["checks/unnamed.py", "checks/uses_extra.py", "checks/writes.py"])
        # What a file wrote where it ran on the original is taken out again, and one event counts it.
        self.assertFalse((original / "left-by-the-file.txt").exists())
        self.assertEqual([event["message"] for event in self.events(job_dir) if event.get("codes") == ["scope_trial_left_files"]],
                         ["1 files that designed files wrote while they ran on the unchanged original were taken out of "
                          "its worktree again."])
        code, named = refused["checks/uses_extra.py"]
        self.assertEqual(code, "fails_without_removed_capabilities")
        self.assertIn("It reaches for the module extra, which belongs to extra. The job delivers without them, so no "
                      "candidate can pass it. Take out what needs a removed capability, or check the same behavior "
                      "through what the kept capabilities offer alone.", named)
        # Where the output names nothing the job leaves out, the sentence says that, and names no dependency.
        unnamed = refused["checks/unnamed.py"][1]
        self.assertIn("This file passes on the original and fails on the original without the capabilities this job "
                      "leaves out. What it printed there names no file or module of a removed capability, so nothing "
                      "here says what it needs of them", unnamed)
        self.assertNotIn("Take out what needs a removed capability", unnamed)
        self.assertNotIn("It reaches for", unnamed)
        said = [event for event in self.events(job_dir) if event.get("codes") == ["scope_trial_not_confirmed"]]
        self.assertEqual(len(said), 1)
        self.assertIn("1 designed files failed in the scope baseline tree and did not pass on the unchanged original "
                      "either", said[0]["message"])
        self.assertNotIn("elsewhere", json.dumps(self.events(job_dir)))
        # Neither tree keeps a file of the run, and nothing names one any more.
        for tree, before in held.items():
            self.assertEqual(self.held(tree), before)
            self.assertFalse((tree / "checks").exists())
        self.assertFalse((job_dir / execution.SCOPE_CONTROL).exists())

    def test_what_a_killed_control_run_left_in_the_original_is_taken_out_before_the_next_design(self):
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        plan, original = json.loads((job_dir / "plan.json").read_text()), job_dir / "original-worktree"
        before = self.held(original)
        # A worker that was killed while designed files stood in the original's worktree: the job's record of
        # that run names them. One of the names is a file of the original, which nothing here may take.
        (original / "checks" / "deep").mkdir(parents=True)
        (original / "checks" / "deep" / "left.py").write_text("print(1)\n")
        (original / "tests" / "left_beside.py").write_text("print(2)\n")
        (original / "was-there").mkdir()  # an empty folder of the original's own, which the run did not make
        (original / "was-there" / "left.py").write_text("print(3)\n")
        (job_dir / execution.SCOPE_CONTROL).write_text(json.dumps(
            {"schema_version": 1, "paths": ["checks/deep/left.py", "tests/left_beside.py", "was-there/left.py", "core.py",
                                            "../outside.py", 7],
             "folders": ["checks", "checks/deep", "tests", "..", 7]}))
        (self.base / "outside.py").write_text("kept\n")
        self.assertIsNotNone(execution._scope_trial(job_dir, plan, original))
        self.assertFalse((original / "checks").exists())          # the files, and the folders the run had made
        self.assertFalse((original / "tests" / "left_beside.py").exists())
        self.assertTrue((original / "tests" / "test_core.py").is_file())  # a folder that holds something else stays
        self.assertEqual(list((original / "was-there").iterdir()), [])    # its file is gone, the folder is not the run's
        (original / "was-there").rmdir()
        self.assertTrue((original / "core.py").is_file())          # tracked: the original's own
        self.assertEqual((self.base / "outside.py").read_text(), "kept\n")
        self.assertFalse((job_dir / execution.SCOPE_CONTROL).exists())
        self.assertEqual(self.held(original), before)

    def test_a_design_gets_no_trial_without_a_usable_tree_of_its_plan_and_a_run_that_cannot_be_made_refuses_nothing(self):
        config, job_dir = self.start()
        invoke(config, "capture_baseline")
        plan, original = json.loads((job_dir / "plan.json").read_text()), job_dir / "original-worktree"
        path = job_dir / scope_baseline.RECORD
        record = json.loads(path.read_text())
        self.assertIsNone(execution._scope_trial(job_dir, {**plan, "git_head": "0" * 40}, original))  # a tree of another commit
        for change in ({"status": "undecided", "passed": 0}, {"status": "unavailable"}, {"attributed": False}):
            path.write_text(json.dumps({**record, "runs": [{**record["runs"][-1], **change}]}))
            self.assertIsNone(execution._scope_trial(job_dir, plan, original), change)
        # A run that is undecided only for what it could not confirm (checks passed in its tree) has a usable
        # tree: the design tries its files in it. (Otherwise one chance failure took the trial from the design.)
        path.write_text(json.dumps({**record, "runs": [{**record["runs"][-1], "status": "undecided"}]}))
        self.assertGreater(record["runs"][-1]["passed"], 0)
        self.assertIsNotNone(execution._scope_trial(job_dir, plan, original))
        path.write_text(json.dumps(record))
        trial = execution._scope_trial(job_dir, plan, original)
        test = self.designed("uses_extra", "import extra\nprint(extra.export(1))\n")
        with patch.object(scope_baseline, "designed", side_effect=OSError("the tree is gone")):
            self.assertEqual(trial([test], {"designed-uses_extra": "nowhere"}), {})
        said = [event["message"] for event in self.events(job_dir) if event.get("codes") == ["scope_trial_unavailable"]]
        self.assertEqual(len(said), 1)
        self.assertIn("could not be tried in the scope baseline tree, or once more on the unchanged original (OSError): "
                      "none is refused for it here", said[0])
        scope_baseline.remove(Path(config["root"]), job_dir / scope_baseline.TREE)
        self.assertIsNone(execution._scope_trial(job_dir, plan, original))  # no tree


class NothingRemovedTests(ScopeJob):
    EXCLUDED = []

    def unchanged(self, **options):
        config, job_dir = self.start(**options)
        with patch.object(scope_baseline, "build", side_effect=AssertionError("no tree is built")), \
                patch.object(scoped, "verify_capability_scope", side_effect=AssertionError("nothing is compared")):
            result = invoke(config, "capture_baseline")
            self.assertEqual(result["outcome"], "ready")
            self.assertNotIn("scope_baseline", result)
            sealed = invoke(config, "seal_contract")
        self.assertEqual(sealed["outcome"], "done")
        self.assertFalse((job_dir / scope_baseline.RECORD).exists())
        self.assertFalse((job_dir / scope_baseline.TREE).exists())
        self.assertFalse(any("scope" in code for event in self.events(job_dir) for code in event.get("codes", ())))
        self.assertNotIn(str(job_dir / scope_baseline.RECORD), json.loads((job_dir / "checkpoint.json").read_text())["frozen_hashes"])
        self.assertFalse(any(cap.get("reason") == "fails_in_scope_baseline" for cap in sealed["caps"]))
        return config, job_dir

    def test_a_job_whose_selection_removes_nothing_takes_no_step_and_keeps_no_record(self):
        config, job_dir = self.unchanged()
        plan = json.loads((job_dir / "plan.json").read_text())
        self.assertFalse(scope_baseline.applies(plan))
        # A comparison of such a job is given nothing, and acceptance reads nothing.
        self.assertEqual(scope_baseline.failures(job_dir), {})
        self.assertNotIn("scope", acceptance.bound_evidence(Context(config, read_state(config), "owner"))[1])


class KeptWholeTests(ScopeJob):
    """A job that removes nothing and keeps a capability whole as the original's, with a table beside its source."""
    EXCLUDED = []
    EXPORTS = 0
    REACHES = False

    def setUp(self):
        super().setUp()
        (self.root / "lib").mkdir()
        (self.root / "lib" / "a.py").write_text("A = 1\n")
        (self.root / "lib" / "table.json").write_text('{"v": 1}\n')
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A library with its table")
        self.manifest["capabilities"].append({"id": "lib", "label": "Library", "parent": "app", "paths": ["lib"]})
        self.manifest.update(carry=["lib/a.py"], carried_capabilities=[{"capability": "lib", "reason": "needed_by_scope"}])

    def test_a_table_beside_kept_code_that_nobody_brings_is_out_of_the_tree_the_job_makes(self):
        config, job_dir = self.start()
        found = invoke(config, "capture_baseline")["scope_baseline"]
        self.assertEqual((found["tree"]["removed_source"], found["run"]["status"]), (0, "passed"))
        self.assertFalse((job_dir / scope_baseline.TREE / "lib" / "table.json").exists())
        self.assertTrue((job_dir / scope_baseline.TREE / "lib" / "a.py").is_file())
        # The job's own record says which file and whose; what a public place shows of the tree is as it was.
        record = json.loads((job_dir / scope_baseline.RECORD).read_text())
        self.assertEqual((record["removed"]["kept"], record["tree"]["kept_files_left_out"]), ({"lib/table.json": ["lib"]}, 1))

    def test_a_table_beside_kept_code_that_a_check_reads_is_the_seal_s_and_the_job_makes_no_tree(self):
        # The table is a check's input, so every candidate holds it. Before, the plan's own answer decided: the
        # job built a tree that was the original, prepared it and ran every retained check in it a second time.
        self.manifest["checks"][-1]["inputs"] = ["lib/table.json"]
        config, job_dir = self.start()
        plan = json.loads((job_dir / "plan.json").read_text())
        self.assertTrue(scope_baseline.applies(plan))  # the plan alone cannot say whose the table is
        with patch.object(scope_baseline, "build", side_effect=AssertionError("no tree is built")):
            result = invoke(config, "capture_baseline")
        self.assertEqual(result["outcome"], "ready")
        self.assertNotIn("scope_baseline", result)
        self.assertFalse((job_dir / scope_baseline.RECORD).exists())
        self.assertFalse((job_dir / scope_baseline.TREE).exists())


class FixedJobTests(ScopeJob):
    def test_a_fixed_job_keeps_the_pipeline_it_had(self):
        controller = self.controller()
        job, config = self.direct_job(controller)
        with patch.object(scope_baseline, "build", side_effect=AssertionError("no tree is built")):
            for name in ("create_workspace", "prepare_environment", "capture_baseline"):
                self.assertNotIn(invoke(config, name)["outcome"], {"blocked", "failed"}, name)
        job_dir = self.private(job, "")
        self.assertFalse((job_dir / scope_baseline.RECORD).exists())
        self.assertFalse(any("scope" in code for event in self.events(job_dir) for code in event.get("codes", ())))


if __name__ == "__main__":
    unittest.main()
