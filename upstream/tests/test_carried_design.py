# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A capability the manifest carries for want of a test: the freeze designs none for it, and the result says what the freeze found.

A real run (the project tomli) carried a capability before Submit with the reason not_importable: a
dependency could not be installed. The job's test design treated it as a target all the same.
Designer sessions wrote, and the job accepted, a test file and a scenario file for it (31 cases), the
capture after the design said "0 selected leaves are still without a valid test", and the delivery's
result listed the capability under ``carried_files.without_valid_test`` while it had no
``untested_capabilities`` at all. So sessions were paid for tests of code that no author writes, and
the records disagreed about whether the capability has a valid test.

Now:

- a capability carried for want of a test (``carried_capabilities`` with the reason no_valid_test,
  not_importable, needs_gpu or compiled_code) is no target of the freeze's test design: it gets no
  designer, for a test, for scenario files or for an original test to migrate. One carried by its
  owner's choice is a target as before;
- a delivery's ``carried_files.without_valid_test`` lists a carried capability only when the sealed
  baseline leaves it without a valid test, and such a capability is under
  ``untested_capabilities.carried`` too.

Whole fixed jobs on the fixture of test_leaf_test_design's job tests: the leaf ``extra`` has a check
that only imports it, and a scripted designer that would write a valid test for it.
"""
import json
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
import test_leaf_test_design as design
from nanolize import execution
from nanolize.knowledge_operations import build_agent_knowledge

DESIGNED = "tests/nanolize_contracts/extra/test_export.py"  # what the scripted designer writes for extra


class CarriedDesignTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    wait = fixture.ExecutionTests.wait

    def delivered(self, reason, extra_check="import extra", ends="completed_with_gaps", **policy):
        """A whole job that designs leaf tests, of a manifest that carries ``extra`` with ``reason``:
        (its status answer, the lines the scripted designer logged: one for each session it was
        started for). ``extra_check``: what extra's own check runs (the default only imports it,
        so no knockout fails it: no valid test; None: extra has no check at all). ``ends``: the status the job ends with; ``policy``:
        what the job's leaf test policy says beside the fixture's (strict, coverage_exemptions)."""
        (self.base / "facts.py").write_text(design.RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design.FAKE_PYTEST)
        (self.root / "tests/test_values.py").write_text("from core import read\n\n\ndef test_read():\n"
                                                        "    assert read({'x': 0}, 'x', 9) == 0\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        self.manifest["checks"] += [
            {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "bin/pytest", "tests/test_values.py"]},
            *([{"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", extra_check]}]
              if extra_check is not None else [])]
        self.manifest = {**build_agent_knowledge(self.root, self.manifest)["manifest"], "carry": ["extra.py"],
                         "carried_capabilities": [{"capability": "extra", "reason": reason}]}
        # The author writes core.py alone: extra.py is the verifier's to put into the candidate.
        self.runner.write_text("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
                               f"(root / 'core.py').write_text({fixture.GOOD!r})\n")
        log = self.base / "job.log"
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(log)]
        controller = self.controller(check_validation={**design.POLICY, "strict": False, "runner_argv": writer, **policy})
        if ends == "failed":  # in its own worker, which records why the job ended (failure.json)
            job = controller.submit({**self.selection(controller), "excluded": []}, "design")
            result = self.wait(controller, job, timeout=180)
        else:
            with patch.object(controller, "_launch"):
                job = controller.submit({**self.selection(controller), "excluded": []}, "design")
            execution._pipeline(json.loads(self.private(job, "config.json").read_text()))
            result = controller.status(job["job_id"])
        self.job = job
        self.assertEqual(result["status"], ends, self.explain(result))
        return result, [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def coverage(self):
        return json.loads(self.private(self.job, "baseline-result.json").read_text())["leaf_coverage"]

    def test_a_capability_carried_for_want_of_a_test_gets_no_designer_and_the_result_says_it_has_no_valid_test(self):
        result, sessions = self.delivered("not_importable")
        self.assertEqual(sessions, [])  # before: the designer was started for extra and its test was accepted
        self.assertFalse(self.private(self.job, "designed-tests.json").exists()
                         and json.loads(self.private(self.job, "designed-tests.json").read_text()).get("accepted"))
        self.assertFalse([event["message"] for event in result["events"] if event["message"].startswith("Accepted ")])
        self.assertEqual((self.coverage()["valid"], self.coverage()["missing"]), (["core"], ["extra"]))
        # The seal says it, and the result's two records agree.
        self.assertEqual([code for event in result["events"] for code in event.get("codes") or [] if code.startswith("untested_")],
                         ["untested_capabilities_carried"])
        delivered = result["result"]
        from nanolize.job_tools import freeze
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"environment": ["extra"]},
            "advice": freeze.ADVICE + "."})  # not importable: the test environment's, with the advice to repair it
        self.assertEqual((delivered["carried_files"]["without_valid_test"], delivered["carried_files"]["by_choice"]), (["extra"], []))
        # The candidate holds the original's file, and no designed test was committed for it.
        self.assertEqual((self.private(self.job, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        self.assertFalse((self.private(self.job, "worktree") / DESIGNED).exists())

    def test_a_capability_carried_by_its_owners_choice_is_a_design_target_as_before(self):
        # Its owner wants the file kept as it is, and did not say that nothing can test it: a test of it holds
        # the code the authors write around it to what it needs. The designer is started and its test accepted.
        result, sessions = self.delivered("owner_choice")
        self.assertTrue(sessions)
        accepted = json.loads(self.private(self.job, "designed-tests.json").read_text())["accepted"]
        self.assertEqual([(item["path"], item["capability"]) for item in accepted], [(DESIGNED, "extra")])
        self.assertEqual((self.coverage()["valid"], self.coverage()["missing"]), (["core", "extra"], []))
        delivered = result["result"]
        self.assertNotIn("untested_capabilities", delivered)
        self.assertEqual((delivered["carried_files"]["without_valid_test"], delivered["carried_files"]["by_choice"]), ([], ["extra"]))

    def test_a_capability_the_selected_scope_needs_gets_no_designer_and_is_never_said_to_want_a_test(self):
        # Its host kept it as the original's because what the scope selects needs it (needed_by_scope): no author
        # writes it and its owner's scope is not about it, so no test is designed for it. Nor is it "carried for want
        # of a valid test": the result names it for the scope, with no cause and no advice to repair anything.
        result, sessions = self.delivered("needed_by_scope")
        self.assertEqual(sessions, [])  # without the new reason in the design's targets: a designer for extra
        # Nothing could ever make it covered, so it is no leaf without a valid test: exempted, not missing (before:
        # missing, and the result listed it under untested_capabilities.carried).
        self.assertEqual((self.coverage()["valid"], self.coverage()["missing"], self.coverage()["exempted"]),
                         (["core"], [], ["extra"]))
        delivered = result["result"]
        self.assertNotIn("untested_capabilities", delivered)
        self.assertEqual({key: delivered["carried_files"][key] for key in ("capabilities", "without_valid_test", "by_choice", "for_scope")},
                         {"capabilities": [{"capability": "extra", "reason": "needed_by_scope"}], "without_valid_test": [],
                          "by_choice": [], "for_scope": ["extra"]})
        self.assertEqual((self.private(self.job, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        self.assertFalse(self.private(self.job, "untested-settled.json").exists())  # nothing for settle_untested to decide
        # A design call that names it says why it gives it no designer, apart from a want of a valid test.
        coverage = {"missing": ["extra"], "valid": ["core"], "why_missing": {"extra": ["no_check"]}}
        self.assertEqual(execution._untargeted({"extra"}, coverage, {}, set(), True, (), {"extra"}, {"extra"}),
                         {"carried_for_scope": ["extra"]})
        # A strict job that it stops is told why no test was designed for it.
        from nanolize.job_tools import freeze
        blocked = {"leaf_coverage": {"status": "blocked", "missing": ["core", "extra"]}}
        scoped = {"manifest": {"carried_capabilities": [{"capability": "extra", "reason": "needed_by_scope"}]}}
        with patch.object(execution, "_require_behavior_baseline"):
            self.assertEqual(freeze.baseline_problems(scoped, blocked), [
                "Selected leaves have no valid test: core, extra. The manifest keeps extra as the original's because the "
                "selected scope needs it (needed_by_scope): no test is designed for it, and a strict leaf test policy "
                "stops the job for it unless its owner exempts it (check_validation.coverage_exemptions)"])

    def test_a_capability_the_selected_scope_needs_and_that_no_check_maps_does_not_hold_the_job_back(self):
        # A real job on a large repository kept four capabilities as the original's with needed_by_scope, none of
        # which a check maps. Its review read readiness blocked (selected_leaf_checks_missing for those four), its
        # first baseline was no usable oracle (no_behavior_contract), and the job could at most deliver with gaps:
        # for capabilities nobody rewrites and that by their definition get no test.
        for strict in (False, True):
            with self.subTest(strict=strict):
                if strict:
                    self.setUp()
                result, sessions = self.delivered("needed_by_scope", extra_check=None, strict=strict)
                self.assertEqual(sessions, [])
                readiness = json.loads(self.private(self.job, "execution-readiness.json").read_text())
                self.assertEqual((readiness["status"], [issue["code"] for issue in readiness["issues"]]), ("ready", []))
                self.assertEqual(readiness["coverage"]["exempted_source_leaves"], ["extra"])
                coverage = self.coverage()
                self.assertEqual((coverage["status"], coverage["missing"], coverage["exempted"]), ("ready", [], ["extra"]))
                self.assertEqual(coverage["why_missing"].get("extra"), ["no_check"])  # said, and no gap
                codes = [code for event in result["events"] for code in event.get("codes") or []]
                self.assertIn("contract_sealed", codes)
                self.assertFalse([code for code in codes if code.startswith(("baseline_unusable", "untested_"))], codes)
                delivered = result["result"]
                self.assertNotIn("untested_capabilities", delivered)
                self.assertEqual((delivered["carried_files"]["for_scope"], delivered["carried_files"]["without_valid_test"],
                                  delivered["obligations_complete"]), (["extra"], [], True))
                self.assertFalse(self.private(self.job, "untested-settled.json").exists())  # settle_untested decided nothing
        # The same capability carried by its owner's choice is a leaf that wants a check, as before: refused at the
        # Submit for the leaf without one.
        self.setUp()
        from nanolize.execution_readiness import ReadinessBlocked
        with self.assertRaisesRegex(ReadinessBlocked, "selected_leaf_checks_missing"):
            self.delivered("owner_choice", extra_check=None)

    def test_a_carried_capability_whose_own_check_is_a_valid_test_is_not_listed_as_without_one(self):
        # The manifest's word before the review was "needs a GPU", and the freeze found that the capability's
        # own check fails when its functions are knocked out: a valid test. Before, the result still listed it
        # under without_valid_test (the declared reason decided), beside a baseline that listed no leaf as
        # missing and a result without untested_capabilities.
        result, sessions = self.delivered("needs_gpu", extra_check="import extra; assert extra.export(5) == '5'")
        self.assertEqual(sessions, [])  # nothing to design: every leaf has a valid test
        self.assertEqual((self.coverage()["valid"], self.coverage()["missing"]), (["core", "extra"], []))
        delivered = result["result"]
        self.assertNotIn("untested_capabilities", delivered)
        self.assertEqual(delivered["carried_files"]["without_valid_test"], [])
        self.assertEqual(delivered["carried_files"]["capabilities"], [{"capability": "extra", "reason": "needs_gpu"}])  # the reason stays

    def test_a_strict_job_that_exempts_such_a_capability_still_lists_it_and_marks_the_exemption(self):
        # A strict policy stops a job for a leaf without a valid test, and no test is designed for this one any
        # more, so its owner exempts it (coverage_exemptions), as the skill says. An exempted leaf is not among
        # the coverage's missing ones. Before, the result of such a job then listed the capability nowhere: not
        # under untested_capabilities, and no longer under carried_files.without_valid_test either. An exemption
        # settles whether the job is stopped, never what it says of the capability.
        result, sessions = self.delivered("not_importable", strict=True, coverage_exemptions=[
            {"capability": "extra", "reason": "its dependency cannot be installed here"}])
        self.assertEqual(sessions, [])
        coverage = self.coverage()
        self.assertEqual((coverage["status"], coverage["missing"], coverage["exempted"]), ("ready", [], ["extra"]))
        delivered = result["result"]
        from nanolize.job_tools import freeze
        freeze_advice = freeze.ADVICE + "."
        self.assertEqual(delivered["untested_capabilities"],
                         {"policy": "keep", "carried": ["extra"], "rewritten": [], "exempted": ["extra"],
                          "by_cause": {"environment": ["extra"]}, "advice": freeze_advice})
        self.assertEqual(delivered["carried_files"]["without_valid_test"], ["extra"])
        said = [event["message"] for event in result["events"] if event.get("codes") == ["untested_capabilities_carried"]]
        self.assertEqual(said, [
            "1 selected capability without a valid test is carried unchanged (extra): no author writes it, and the "
            "delivery lists it as carried, not verified by a valid test. 1 of them is exempted from needing a valid "
            "test (extra): that keeps a strict policy from stopping the job, and changes nothing of what is listed."])
        # An exempted leaf that an author writes is listed nowhere, as before: only what is carried is.
        from nanolize.job_tools import freeze
        plan = json.loads(self.private(self.job, "plan.json").read_text())
        self.assertIsNone(freeze.untested_capabilities({**plan, "manifest": {**plan["manifest"], "carry": []}},
                                                       {"leaf_coverage": coverage}))

    def test_a_strict_job_that_such_a_capability_stops_says_that_it_is_carried_and_what_unblocks_it(self):
        # Before the design left such a leaf out it wrote it a test and a strict job went on. Now the job stops
        # at its seal, and the stop said only "Selected leaves have no valid test: extra".
        self.delivered("not_importable", ends="failed", strict=True)
        words = ("Selected leaves have no valid test: extra. The manifest carries extra for want of a valid test "
                 "(carried_capabilities): no test is designed for a capability that is carried so, and a strict leaf "
                 "test policy stops the job for it unless its owner exempts it (check_validation.coverage_exemptions)")
        self.assertIn(words, self.private(self.job, "failure.json").read_text())  # the job's record of why it ended
        self.assertFalse(self.private(self.job, "runner-entered").exists())  # stopped before any author
        # A leaf that is not carried for want of a test stops a strict job with the words it always had.
        from nanolize.job_tools import freeze
        blocked = {"leaf_coverage": {"status": "blocked", "missing": ["core", "extra"]}}
        with patch.object(execution, "_require_behavior_baseline"):
            self.assertEqual(freeze.baseline_problems({"manifest": {}}, blocked), ["Selected leaves have no valid test: core, extra"])
            self.assertEqual(freeze.baseline_problems({}, blocked), ["Selected leaves have no valid test: core, extra"])
            carried = {"manifest": {"carried_capabilities": [{"capability": "extra", "reason": "owner_choice"}]}}
            self.assertEqual(freeze.baseline_problems(carried, blocked), ["Selected leaves have no valid test: core, extra"])

    def test_a_design_call_that_names_such_a_leaf_says_why_it_gives_it_no_designer(self):
        coverage = {"missing": ["extra"], "valid": ["core"], "why_missing": {"extra": ["no_check"]}}
        self.assertEqual(execution._untargeted({"extra"}, coverage, {}, set(), True, (), {"extra"}),
                         {"carried_without_test": ["extra"]})
        self.assertEqual(execution._untargeted({"extra"}, coverage, {}, set(), True), {"not_assessed": ["extra"]})  # as before
        from nanolize import capabilities
        entries = [{"capability": "a", "reason": reason} for reason in capabilities.CARRY_REASONS]
        for entry in entries:
            with self.subTest(reason=entry["reason"]):
                self.assertEqual(capabilities.carried_without_test({"carried_capabilities": [entry]}),
                                 set() if entry["reason"] in ("owner_choice", "kept_by_rule", "needed_by_scope") else {"a"})
        self.assertEqual(capabilities.carried_without_test({}), set())
        self.assertEqual(capabilities.carried_without_test({"carry": ["a.py"]}), set())  # carried by its files alone


if __name__ == "__main__":
    unittest.main()
