# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the freeze and contract tools return, and the gaps that cannot close (implementation plan S7, part A, C
and E; controller-tools-design 7.1 and 4.5).

- create_workspace names the readiness verdict, the leaf test policy and the freeze steps; design_leaf_tests
  counts its sessions and says leaf by leaf what it designed, and every not_run carries its reason;
  capture_baseline says whether the baseline is usable and why not.
- A delegated freeze step that returned not_run goes on only when the leaf test policy turns it off or there was
  nothing to do (decision 31).
- seal_contract lists the delivery-status caps that are certain at the seal: each is a gap that no tool can close
  (acceptance.closable), as a delivery report made later says.
- Decision 33: behavior_obligations_incomplete cannot close after the seal when its only causes are settled;
  decision 34: under the complete contract too the tools table blocks a delivery on a comparison that saw frozen
  inputs change."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_tools as tools
import test_leaf_test_design as design
import test_next_acceptance as accepted
import test_next_candidates as candidates
import test_regressions_freeze as frozen
from nanolize import check_executor, execution
from nanolize.job_tools import Context, JobState, acceptance, freeze, invoke, lookup, read_state, verify
from nanolize.strategies import Step, advice, controller

WEAK = "import extra\n\n\ndef test_export():\n    assert extra\n"  # survives extra's knockout: refused
# A retained check the original itself fails: no criterion, and a cap (B15).
STRICT = {"name": "strict-contract", "argv": [sys.executable, "-c", "raise SystemExit(1)"], "capabilities": ["core"],
          "compare": "exit"}
GPU_STEP = {"name": "gpu-smoke", "argv": ["{python}", "-I", "-c", "pass"], "gpus": 1}
STEP = {"name": "plain-smoke", "argv": ["{python}", "-I", "-c", "pass"]}


def caps_of(config):
    """The caps the job's seal_contract returned."""
    return next(op for op in read_state(config).history if op["tool"] == "seal_contract"
                and op["status"] == "ok")["result"]["caps"]


def agree(test, config, report, caps):
    """Each cap is a gap of the delivery ``report`` that cannot close."""
    for cap in caps:
        with test.subTest(cap=cap):
            test.assertIn(cap["gap"], report["gaps"])
            test.assertFalse(report["details"][cap["gap"]]["closable"])


class FreezeResultTests(frozen.DesignJob):
    """A controller job whose leaf extra has no valid test (test_regressions_freeze's), frozen tool by tool."""

    def designer(self, test):
        (self.base / "facts.py").write_text(design.RUNNER.replace(repr(design.JOB_TEST), repr(test)))

    def test_the_freeze_tools_say_what_the_controller_plans_the_freeze_from(self):
        config, directory = self.design_job()
        created = self.op(config, "create_workspace")
        self.assertEqual((created["readiness"], created["leaf_test_policy"], created["freeze_steps"]),
                         ("ready", {"design": True, "knockout_scope": "declared", "scenarios": "designed",
                                    "strict": False}, list(freeze.NEXT_ORDER)))
        self.assertEqual(created["readiness_issues"], [])
        captured = self.op(config, "capture_baseline")
        # Extra's only check passes with extra knocked out: no valid test, which strict validation would not seal on.
        self.assertEqual((captured["usable"], captured["problems"], captured["leaves_without_valid_test"]),
                         (True, [], ["extra"]))
        self.assertEqual((captured["knockouts_not_evaluated"], captured["docstring_example_cases"]), (0, 0))
        # A design whose test is refused: extra stays without a valid test, by the rejection's code.
        self.designer(WEAK)
        refused = self.op(config, "design_leaf_tests")
        self.assertEqual(refused["outcome"], "done")
        (leaf,) = refused["per_leaf"]
        self.assertEqual((leaf["leaf"], leaf["accepted"], leaf["pinned"], refused["plan_changed"], refused["recapture_owed"]),
                         ("extra", 0, 0, False, False))
        self.assertTrue(leaf["rejected"])
        self.assertTrue(all(code == "other" or freeze.CODE.fullmatch(code) for code in leaf["rejected"]))
        # Only codes: none of the text a designer or reviewer wrote after it.
        record = self.designed(directory)
        self.assertEqual(sum(leaf["rejected"].values()), len(record["rejected"]))
        self.assertEqual(set(leaf["rejected"]), {item["reasons"][0] for item in record["rejected"]})
        self.assertGreater(refused["sessions"]["started"], 0)
        # Designed again: the test is accepted, and the sessions counted are this call's alone.
        self.designer(design.JOB_TEST)
        kept = self.op(config, "design_leaf_tests")
        (leaf,) = kept["per_leaf"]
        self.assertEqual((leaf["accepted"], kept["recapture_owed"], kept["committed"]),
                         (1, True, {"tests": 1, "scenarios": 0, "performance": 0}))
        # Whether the leaf still lacks a valid test is the capture's to say: the design ends before it.
        self.assertNotIn("without_valid_test", leaf)
        self.assertEqual(self.op(config, "capture_baseline")["missing_leaves"], 0)
        calls = sorted(path for path in (directory / "design").rglob("request.json") if path.parent.name == "runner")
        self.assertEqual(refused["sessions"]["started"] + kept["sessions"]["started"], len(calls))
        # Nothing is open any more: not_run with the reason, and no session or leaf counts (S6's result, unchanged).
        self.assertEqual(self.op(config, "design_leaf_tests"),
                         {"outcome": "not_run", "reason": "no_target", "plan_changed": False})
        sealed = self.op(config, "seal_contract")
        self.assertEqual(sealed["caps"], [{"gap": "installation_not_passed", "reason": "not_configured"}])

    def test_a_policy_that_turns_the_steps_off_says_so_in_their_reasons(self):
        self.repository()
        policy = {**design.POLICY, "design": False, "runner_argv": self.writer, "budget_seconds": 1200}
        job_controller = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c",
                                                                                               "pass"]},
                                         check_validation=policy)
        with patch.object(job_controller, "_launch"):
            job = job_controller.submit({**self.selection(job_controller), "excluded": []}, "design")
        config = json.loads(self.private(job, "config.json").read_text())
        self.assertEqual(self.op(config, "create_workspace")["freeze_steps"],
                         ["create_workspace", "capture_baseline", "seal_contract"])
        self.op(config, "capture_baseline")
        self.assertEqual(self.op(config, "design_leaf_tests"),
                         {"outcome": "not_run", "reason": "design_off", "plan_changed": False})


class NotRunTests(unittest.TestCase):
    """Decision 31: advice.normal reads the reason of a not_run."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller"}}
    LATEST = {"kind": "decision", "session": 1, "outcome": "applied", "seq": 5,
              "result": {"round": 1, "outcome": "applied", "calls": [], "follow": {"until": "deliver", "max_steps": 9}}}

    def normal(self, tool, config=None, **result):
        return advice.normal(tools.state(config=config or self.CONFIG), tools.op(tool, "not_run", **result))

    def test_a_delegated_not_run_goes_on_only_for_a_policy_that_turns_the_step_off_or_nothing_to_do(self):
        on = {**self.CONFIG, "check_validation": {"design": True}}
        for tool, reason, expected in (("design_leaf_tests", "no_target", True), ("design_leaf_tests", "design_off", True)):
            self.assertIs(self.normal(tool, on, reason=reason), expected, (tool, reason))
        for reason in ("no_knowledge", "no_test_template", "no_runner", "design_stopped", "unsafe_baseline"):
            self.assertFalse(self.normal("design_leaf_tests", on, reason=reason), reason)
        # Before decision 31 a design with no target asked the controller: no reason said why it was not run.
        self.assertFalse(self.normal("design_leaf_tests", on))
        self.assertTrue(self.normal("design_leaf_tests"))  # a line without a reason: the policy (none) turns it off
        # Which step the mainline takes is unchanged; only whether a delegation goes on from it.
        ran = {**tools.op("design_leaf_tests", "not_run", reason="no_target"), "ref": {"round": 1, "follow": 1},
               "seq": 6, "caller": controller.CALLER}
        state = JobState(on, None, {"phase": "initial", "author_attempts": 0}, (ran,), (ran,), 1, (self.LATEST,))
        self.assertIsNone(controller._stopped(state, self.LATEST, Step("seal_contract"), None))
        stopped = {**ran, "result": {"outcome": "not_run", "reason": "no_runner"}}
        state = JobState(on, None, {"phase": "initial", "author_attempts": 0}, (stopped,), (stopped,), 1, (self.LATEST,))
        self.assertEqual(controller._stopped(state, self.LATEST, Step("seal_contract"), None),
                         "design_leaf_tests ended not_run")


class CapTests(candidates.NextJob, unittest.TestCase):
    """seal_contract's caps: certain at the seal, and gaps a later delivery report cannot close."""

    def test_a_check_the_original_fails_caps_the_delivery_and_its_gaps_agree(self):
        self.manifest["checks"].append(STRICT)
        self.start(max_attempts=3)
        caps = caps_of(self.config)
        self.assertEqual(caps, [
            {"gap": "installation_not_passed", "reason": "not_configured"},
            {"gap": "original_coverage_incomplete", "reason": "failed_on_original", "checks": ["check-2"]},
            {"gap": "behavior_obligations_incomplete", "reason": "no_criterion", "capabilities": ["core"]}])
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        report = self.call("evaluate_acceptance")
        agree(self, self.config, report, caps)
        # The obligations' only cause is the check the original fails (decision 33 with B15): not closable.
        obligations = report["details"]["behavior_obligations_incomplete"]
        self.assertEqual((obligations["causes"], obligations["closable"]), (["no_criterion"], False))
        # So a delivery that requires the best reachable status is made: nothing more can be closed.
        delivered = self.call("deliver", reason="Every gap left is a cap", require="best_reachable")
        self.assertEqual(delivered["outcome"], "completed_with_gaps")

    def test_a_seal_whose_caps_cannot_be_computed_stands_and_says_why(self):
        """Decision 69: the caps are computed once the checkpoint is sealed, so an error then leaves the seal made and
        says so (caps null with the reason: the error's kind, never its words), and the job goes on from the seal."""
        with patch.object(acceptance, "seal_caps", side_effect=KeyError("strict-contract")):
            self.start(max_attempts=3)  # before: seal_contract raised and its line said error, over a sealed checkpoint
        sealed = [op for op in read_state(self.config).history if op["tool"] == "seal_contract"]
        self.assertEqual([(op["status"], op["outcome"]) for op in sealed], [("ok", "done")])
        result = sealed[0]["result"]
        self.assertIsNone(result["caps"])
        self.assertIn("could not be computed (KeyError)", result["caps_reason"])
        self.assertNotIn("strict-contract", result["caps_reason"])
        self.assertTrue((self.job_dir / "checkpoint.json").is_file())
        state = read_state(self.config)
        self.assertEqual(controller._caps(state), [])  # no seal caps to show; the acceptance summary is computed live
        self.assertEqual(advice.step(state).tool, "run_agent")
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")

    def test_a_stop_while_the_seals_caps_are_computed_still_stops_the_call(self):
        """What decision 69 keeps from undoing the seal is an error of computing the caps, never a stop: a worker's
        signal raises one wherever its main thread is, and once only, so a stop taken for a missing cap would be lost."""
        original = self.call

        def sealing(name, **params):
            if name != "seal_contract":
                return original(name, **params)
            with patch.object(acceptance, "seal_caps", side_effect=execution.JobCancelled("The owner stopped it")), \
                    self.assertRaises(execution.JobCancelled):
                original(name, **params)
            return {"outcome": "stopped"}
        with patch.object(self, "call", sealing):
            self.start(max_attempts=3)
        self.assertEqual([op["status"] for op in read_state(self.config).history if op["tool"] == "seal_contract"],
                         ["stopped"])
        # The errors of computing the caps are its result; the stops a signal raises (the watchdog's own is a
        # RuntimeError) and a hold pass through.
        from nanolize import original_checks
        context = Context(self.config, read_state(self.config), "owner")
        quiet = (patch.object(acceptance, "coverage_observation", return_value={}),
                 patch.object(original_checks, "load", return_value=None))
        for error in (KeyError("x"), OSError("x"), ValueError("x"), TypeError("x"), AttributeError("x"), IndexError(),
                      ZeroDivisionError(), execution.CheckpointInvalid("x")):
            with quiet[0], quiet[1], patch.object(acceptance, "seal_caps", side_effect=error):
                found = freeze._seal_caps(context, {}, {}, {}, [])
            self.assertEqual((found["caps"], "(" + type(error).__name__ + ")" in found["caps_reason"]), (None, True),
                             error)
        for error in (execution.JobCancelled("x"), execution.JobBudgetExceeded("x"), RuntimeError("x"),
                      execution.JobHeld("x")):
            with quiet[0], quiet[1], patch.object(acceptance, "seal_caps", side_effect=error), \
                    self.assertRaises(type(error)):
                freeze._seal_caps(context, {}, {}, {}, [])

    def test_an_owner_excluded_installation_step_is_a_cap_and_its_not_run_says_why(self):
        absent = patch.object(check_executor, "gpu_here", return_value=False)
        absent.start()
        self.addCleanup(absent.stop)
        made = self.direct_job

        def excluding(job_controller):
            """The job as a resume with exclude_unrunnable saves it (test_regressions2_verify's)."""
            job, config = made(job_controller)
            config = {**config, "exclude_unrunnable_checks": True}
            execution._save(Path(config["job_dir"]) / "config.json", config)
            return job, config
        with patch.object(self, "direct_job", excluding):
            self.start(max_attempts=3, installation_checks=[GPU_STEP, STEP])
        caps = caps_of(self.config)
        self.assertEqual(caps, [{"gap": "installation_not_passed", "reason": check_executor.EXCLUDED,
                                 "steps": ["installation-1"]}])
        self.candidate()
        installed = self.call("check_installation")
        self.assertEqual((installed["outcome"], installed["reason"]), ("not_run", check_executor.EXCLUDED))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        agree(self, self.config, self.call("evaluate_acceptance"), caps)


class LeafCapTests(accepted.NextJob, unittest.TestCase):
    """Decision 33 on a job whose selected leaf has no valid test (test_next_delivery_integrity's)."""

    def test_a_leaf_without_a_valid_test_caps_the_delivery_and_its_obligations_cannot_close(self):
        # The only check of the selected leaf prints ok whatever core does: no knockout of core kills it.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core; print('ok')"]
        self.manifest["checks"][0]["inputs"] = []
        policy = {"strict": False, "design": False, "repetitions": 2, "budget_seconds": 300}
        _, config = self.job(check_validation=policy)
        caps = caps_of(config)
        self.assertEqual(caps, [{"gap": "installation_not_passed", "reason": "not_configured"},
                                {"gap": "behavior_obligations_incomplete", "reason": "no_valid_test",
                                 "capabilities": ["core"]}])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.select(config, candidate)
        before = invoke(config, "evaluate_acceptance")
        obligations = before["details"]["behavior_obligations_incomplete"]
        self.assertEqual((obligations["causes"], obligations["closable"]), (["no_valid_test"], False))
        agree(self, config, before, caps)
        self.assertEqual(sorted(name for name in before["gaps"] if not before["details"][name]["closable"]),
                         sorted(cap["gap"] for cap in caps))
        # Before the seal it would still close (a test may be designed then), and a failure keeps it closable.
        detail = {"causes": ["no_valid_test"]}
        self.assertTrue(acceptance.closable(config, "behavior_obligations_incomplete", detail, sealed=False))
        for causes in (["failed", "no_valid_test"], ["comparison_not_passed", "no_valid_test"], ["not_compared"],
                       ["unverified", "no_case_on_original"]):
            self.assertTrue(acceptance.closable(config, "behavior_obligations_incomplete", {"causes": causes}), causes)

    def test_a_capability_no_check_covers_caps_the_comparison_and_holds_no_delivery_back(self):
        # A tqdm job of 2026-11-18: a selected leaf had no check at all, so every full comparison ended unverified
        # with 64 of 64 checks passed, no issue and no check named. The comparison gap had no rule and the obligations
        # gap counted "the comparison did not pass" as a cause of its own: both read closable, a delivery that
        # requires the best reachable status was blocked, the controller compared again (the same result) and
        # delivered a round later with no_failures. No tool gives that leaf a check after the seal.
        self.notes()
        _, config = self.job()
        caps = caps_of(config)
        # The seal says it beforehand: every full comparison of this contract is unverified at best.
        self.assertEqual([cap for cap in caps if cap["gap"] in (acceptance.COMPARISON, "behavior_obligations_incomplete")],
                         [{"gap": acceptance.COMPARISON, "reason": "no_valid_test", "capabilities": ["notes"]},
                          {"gap": "behavior_obligations_incomplete", "reason": "no_valid_test", "capabilities": ["notes"]}])
        candidate = self.save(config, fixture.GOOD)
        report = self.compare(config)
        self.assertEqual((report["status"], [check["status"] for check in report["checks"]], report["issues"]),
                         ("unverified", ["passed"], []))
        self.assertTrue(acceptance.capabilities_alone(report))
        # What a controller reads in the comparison's result. Before: nothing but the outcome.
        # (app is unverified only for notes, which it holds: the result names what a check would have to cover.)
        self.assertEqual(verify.unverified_capabilities(report), {
            "unverified_capabilities": ["notes"], "unverified_capabilities_total": 1,
            "unverified_causes": ["no_valid_test"]})
        self.assertEqual(verify.unverified_capabilities(report, diagnostic=True), {})
        self.select(config, candidate)
        before = invoke(config, "evaluate_acceptance")
        for gap in (acceptance.COMPARISON, "behavior_obligations_incomplete"):
            with self.subTest(gap=gap):  # before: ["comparison_not_passed", "no_valid_test"] and closable, both
                self.assertEqual((before["details"][gap]["causes"], before["details"][gap]["closable"]),
                                 (["no_valid_test"], False))
        self.assertEqual(before["details"][acceptance.COMPARISON]["reason"], "unverified")
        agree(self, config, before, caps)
        delivered = invoke(config, "deliver", {"reason": "Nothing more can be closed", "require": "best_reachable"})
        self.assertEqual(delivered["outcome"], "completed_with_gaps")  # before: blocked
        # The comparison gap still closes where a tool can change it: before the seal, with another cause beside
        # the settled ones, with a failure, and for a comparison that is missing, a screen or regressed.
        settled = {"reason": "unverified", "causes": ["no_valid_test"], "failed": False}
        self.assertFalse(acceptance.closable(config, acceptance.COMPARISON, settled))
        for detail in ({**settled, "causes": ["no_valid_test", "unverified"]}, {**settled, "causes": []},
                       {**settled, "failed": True}, {**settled, "reason": "regressed"}, {"reason": "unverified"},
                       {"reason": "not_compared"}, {"reason": "targeted"}, {"reason": "diagnostic"}):
            self.assertTrue(acceptance.closable(config, acceptance.COMPARISON, detail), detail)
        self.assertTrue(acceptance.closable(config, acceptance.COMPARISON, settled, sealed=False))

    def notes(self, **check):
        """The fixture with a selected capability notes and, with ``check``, a check of it."""
        (self.root / "notes.py").write_text("def note(value):\n    return [value]\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Notes")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["capabilities"].append({"id": "notes", "label": "Notes", "parent": "app", "paths": ["notes.py"]})
        if check:
            self.manifest["checks"].append({"name": "notes-contract", "compare": "output", **check})

    def test_what_a_diagnostic_contract_leaves_unverified_is_not_settled(self):
        # A diagnostic contract that leaves out the only check of a selected capability: its comparison is full,
        # unverified and without an issue, as one of a capability that no check covers. The complete contract
        # verifies that capability, so nothing here may read as a gap that cannot close.
        self.notes(argv=[sys.executable, "-B", "-c", "import notes; print(notes.note(1))"], capabilities=["notes"])
        _, config = self.job()
        self.assertEqual([cap["gap"] for cap in caps_of(config)], ["installation_not_passed"])
        candidate = self.save(config, fixture.GOOD)
        self.select(config, candidate)
        saved = invoke(config, "save_contract", {"reason": "Diagnose the first check", "check_names": ["check-1"]})
        self.assertEqual(saved["outcome"], "saved")
        self.assertNotEqual(invoke(config, "capture_baseline")["outcome"], "blocked")
        report = self.compare(config)
        self.assertEqual((report["status"], acceptance.capabilities_alone(report)), ("unverified", True))
        state = read_state(config)
        self.assertEqual(verify.unverified_capabilities(report, verify._diagnostic(Context(config, state, "owner"))), {})
        details = invoke(config, "evaluate_acceptance")["details"]
        comparison, obligations = details[acceptance.COMPARISON], details["behavior_obligations_incomplete"]
        self.assertEqual((comparison["reason"], comparison.get("causes"), comparison["closable"]), ("diagnostic", None, True))
        self.assertEqual((obligations["causes"], obligations["closable"]), (["no_valid_test", "not_compared"], True))

    def test_a_capability_whose_only_check_is_mixed_makes_no_comparison_cap(self):
        # Its check also covers a capability the selection leaves out (needs adaptation): the ledger's reason is
        # the mixed check, no settled cause, so the comparison gap stays closable and the seal lists no cap for it.
        self.notes(argv=[sys.executable, "-B", "-c", "import notes, extra; print(notes.note(extra.export(1)))"],
                   capabilities=["notes", "extra"])
        _, config = self.job()
        self.assertNotIn(acceptance.COMPARISON, [cap["gap"] for cap in caps_of(config)])
        candidate = self.save(config, fixture.GOOD)
        self.select(config, candidate)
        report = self.compare(config)
        self.assertEqual((report["status"], acceptance.obligation_causes(report)), ("unverified", ["unverified"]))
        comparison = invoke(config, "evaluate_acceptance")["details"][acceptance.COMPARISON]
        self.assertEqual((comparison["reason"], comparison["closable"]), ("unverified", True))

    def test_a_strict_leaf_coverage_block_caps_the_baseline_and_the_obligations(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core; print('ok')"]
        self.manifest["checks"][0]["inputs"] = []
        policy = {"strict": True, "design": False, "repetitions": 2, "budget_seconds": 300}
        _, config = self.job(check_validation=policy)
        problem = "Selected leaves have no valid test: core"
        self.assertEqual(caps_of(config), [
            {"gap": "installation_not_passed", "reason": "not_configured"},
            {"gap": "original_coverage_incomplete", "reason": "baseline_unusable", "problems": [problem]},
            {"gap": "behavior_obligations_incomplete", "reason": "no_valid_test", "capabilities": ["core"]}])
        # The capture said so when it ended, before the seal did: whoever runs the job reads it then, not after
        # the whole freeze (a capture after the seal is reused, and says nothing again).
        events = lambda: [event for event in execution._read(Path(config["job_dir"]) / "public.json")["events"]
                          if event.get("codes") and event["codes"][0] in ("baseline_unusable", "contract_sealed")]
        said = lambda: [event["codes"][0] for event in events()]
        self.assertEqual(said(), ["baseline_unusable", "contract_sealed"])
        # Both name the kind of the problem and how many leaves it concerns, not only that there is one.
        kinds = "(1 problem, named in this step's result: leaves_without_valid_test for 1 selected leaf)"
        self.assertTrue(events()[0]["message"].startswith(
            "The original baseline as it was captured is no usable oracle " + kinds + ". The job goes on: "), events())
        self.assertTrue(events()[1]["message"].endswith(" The original baseline is no usable oracle " + kinds + "."), events())
        captured = invoke(config, "capture_baseline")
        self.assertEqual((captured["usable"], captured["problems"], captured["leaves_without_valid_test"]),
                         (False, [problem], ["core"]))
        self.assertEqual(said(), ["baseline_unusable", "contract_sealed"])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.journal_op(config, "check_installation", "installation", accepted.INSTALLED)
        self.select(config, candidate)
        report = invoke(config, "evaluate_acceptance")
        self.assertEqual(report["gaps"], ["original_coverage_incomplete", "behavior_obligations_incomplete"])
        agree(self, config, report, [cap for cap in caps_of(config) if cap["gap"] != "installation_not_passed"])
        delivered = invoke(config, "deliver", {"reason": "Nothing more can be closed", "require": "best_reachable"})
        self.assertEqual(delivered["outcome"], "completed_with_gaps")  # before decision 33: blocked

    def test_the_tools_table_blocks_a_delivery_on_a_comparison_that_saw_frozen_inputs_change(self):
        _, config = self.job()
        candidate = self.save(config, fixture.GOOD)
        self.select(config, candidate)
        report = self.compare(config)
        spec = lookup("deliver")
        self.assertIsNone(spec.requires(read_state(config)))
        self.journal_op(config, "compare_behavior", "verification", {
            **report, "issues": [*report["issues"], {"code": "original_tests_changed", "paths": []}]})
        frozen_reason = acceptance.UNDELIVERABLE["frozen_evidence_changed"]
        state = read_state(config)
        plan, evidence = acceptance.bound_evidence(Context(config, state, "owner"))
        decided = acceptance.delivery(config, acceptance.evaluate_acceptance(config, plan, "delivery", **evidence))
        shown = {item["name"]: item["blocked"] for item in controller._tools(state)}["deliver"]
        # Before decision 34 the tools table showed nothing under the complete contract; the delivery itself refused it.
        self.assertEqual((spec.requires(state), shown, decided["reason"]), (frozen_reason,) * 3)
        self.assertEqual(invoke(config, "deliver", {"reason": "Deliver"}), {"outcome": "blocked", "reason": frozen_reason})
        # A fixed job's delivery is unchanged: it delivers on the decision it adopted.
        fixed = tools.state("verified", 1, config={"job_dir": config["job_dir"], "job_id": config["job_id"]})
        self.assertIsNone(spec.requires(fixed))


class ObligationCauseTests(unittest.TestCase):
    """acceptance.obligation_causes on ledgers of comparison reports."""

    def report(self, *records, status="checks_passed", checks=(), capability_results=()):
        return {"status": status, "verification_scope": "full", "checks": list(checks),
                "capability_results": list(capability_results),
                "obligation_ledger": {"summary": {"complete": False}, "records": list(records)}}

    def record(self, capability, *obligations, status="partial", required=True):
        return {"capability": capability, "status": status, "required": required, "obligations": list(obligations)}

    def test_the_causes_tell_a_settled_gap_from_one_a_tool_can_still_close(self):
        causes = acceptance.obligation_causes
        self.assertEqual(causes(None), ["not_compared"])
        verified = {"kind": "declared_check", "check": "a", "status": "verified"}
        leaf = self.record("core", verified, {"kind": "coverage", "status": "unknown", "reason": "no_valid_leaf_test"})
        self.assertEqual(causes(self.report(leaf)), ["no_valid_test"])
        # What holds a capability counts its causes; a record that is not required counts none.
        parent = self.record("app", {"kind": "retained_child", "capability": "core", "status": "partial"})
        spare = self.record("extra", {"kind": "declared_check", "check": "b", "status": "failed"}, required=False)
        self.assertEqual(causes(self.report(leaf, parent, spare)), ["no_valid_test"])
        failed = self.record("core", {"kind": "declared_check", "check": "a", "status": "failed"}, status="failed")
        self.assertEqual(causes(self.report(failed, status="regressed")), ["comparison_not_passed", "failed"])
        # A check the original fails is no criterion; one whose run on the original executed no case shows nothing.
        checks = [{"name": "a", "status": "preexisting_failure", "criterion": False, "baseline": {"status": "failed"}},
                  {"name": "b", "status": "passed", "baseline": {"status": "passed", "cases": {"executed": 0}}},
                  {"name": "c", "status": "passed", "current": {"cases": {"executed": 0}},
                   "baseline": {"status": "passed", "cases": {"executed": 3}}}]
        unknown = [{"kind": "declared_check", "check": name, "status": "unknown"} for name in "abc"]
        self.assertEqual(causes(self.report(self.record("core", *unknown[:2]), checks=checks)),
                         ["no_case_on_original", "no_criterion"])
        self.assertEqual(causes(self.report(self.record("core", unknown[2]), checks=checks)), ["unverified"])
        # Evidence that blocks a capability: settled only when it is the original's own failure of a no-criterion check.
        blocked = self.record("core", unknown[0], {"kind": "coverage", "status": "unknown", "reason": "blocking_evidence"})
        original = [{"id": "core", "blockers": [{"code": "preexisting_failure", "checks": ["a"]}]}]
        self.assertEqual(causes(self.report(blocked, checks=checks, capability_results=original)), ["no_criterion"])
        other = [{"id": "core", "blockers": [{"code": "uncertain_evidence"}]}]
        self.assertEqual(causes(self.report(blocked, checks=checks, capability_results=other)),
                         ["no_criterion", "unverified"])
        complete = {"status": "checks_passed", "obligation_ledger": {"summary": {"complete": True}, "records": []}}
        self.assertEqual(causes(complete), [])

    def test_a_comparison_unverified_for_its_capabilities_alone_adds_no_cause_of_its_own(self):
        causes, alone = acceptance.obligation_causes, acceptance.capabilities_alone
        passed = [{"name": "a", "status": "passed", "baseline": {"status": "passed", "cases": {"executed": 3}}}]
        results = [{"id": "app", "status": "unverified"}, {"id": "core", "status": "passed"},
                   {"id": "notes", "status": "unverified"}]
        leaf = self.record("notes", {"kind": "coverage", "status": "unknown", "reason": "no_complete_declared_coverage"},
                           status="unknown")
        parent = self.record("app", {"kind": "retained_child", "capability": "notes", "status": "unknown"})
        report = self.report(leaf, parent, status="unverified", checks=passed, capability_results=results)
        # Every check passed and a capability no check covers stayed unverified: the ledger says why, and the
        # comparison's status says nothing more. Before: ["comparison_not_passed", "no_valid_test"].
        self.assertEqual((alone(report), causes(report)), (True, ["no_valid_test"]))
        # The status still counts where something else left the comparison unverified or it did not pass.
        flaky = {"code": "flaky_baseline_check", "check": "a"}  # a fact about the original: no reason by itself
        self.assertEqual((alone({**report, "issues": [flaky]}), causes({**report, "issues": [flaky]})),
                         (True, ["no_valid_test"]))
        for name, other in (("an issue of the comparison", {"issues": [{"code": "verification_output_incomplete"}]}),
                            ("a regression", {"status": "regressed"}), ("a screen", {"verification_scope": "targeted"}),
                            ("no check compared", {"checks": []}),
                            ("no capability unverified", {"capability_results": results[1:2]})):
            with self.subTest(name):
                changed = {**report, **other}
                self.assertFalse(alone(changed))
                self.assertIn("not_compared" if name == "a screen" else "comparison_not_passed", causes(changed))
        self.assertFalse(alone(None))
        self.assertFalse(alone({**report, "status": "checks_passed"}))

    def graph(self, declared, statuses, pinned=(), **more):
        """The report of a full comparison of a graph-contract plan made by the kernels that make one: core and
        notes are external, the internal helper is reached by notes alone, and ``declared`` are the manifest's
        checks ({name: capabilities}) with the status each showed (``statuses``, a check dict where more is said)."""
        from nanolize.capability_verification import _capability_results
        from nanolize.obligations import build_obligation_ledger

        def node(identity, parent, surface, files=(), depends=(), depth=1):
            return {"id": identity, "label": identity, "parent": parent, "surface": surface, "files": list(files),
                    "depends_on": list(depends), "depth": depth, "required": False}
        nodes = [node("app", None, "internal", depth=0), node("core", "app", "external", ["core.py"]),
                 node("notes", "app", "external", ["notes.py"], depends=["helper"]),
                 node("helper", "app", "internal", ["helper.py"])]
        checks = [{"name": name, "capabilities": capabilities, "role": "original",
                   **({"pinned": True} if name in pinned else {})} for name, capabilities in declared.items()]
        covered = {capability for check in checks for capability in check["capabilities"]}
        plan = {"capabilities": nodes, "selection": {"kept": ["app", "core", "notes", "helper"]},
                "unverified_capabilities": sorted({"core", "notes"} - covered), "manifest": {"checks": checks},
                "checks": {"retained": checks, "needs_adaptation": []}, **more}
        passed = {"status": "passed", "exit_code": 0}
        compared = [{"name": check["name"], "scope": "retained", "capabilities": check["capabilities"], "compare": "exit",
                     "baseline": passed, "current": passed,
                     **(statuses[check["name"]] if isinstance(statuses[check["name"]], dict)
                        else {"status": statuses[check["name"]]})} for check in checks]
        report = {"operation": "capability_verification", "plan": plan, "checks": compared, "issues": [],
                  "capability_results": _capability_results(plan, compared, []), "status": "unverified",
                  "verification_scope": "full"}
        report["obligation_ledger"] = build_obligation_ledger(report)
        return report

    def test_an_internal_capability_only_an_uncovered_one_reaches_is_settled_with_it(self):
        # The same job with a graph-contract manifest, which every job the plugin starts has: the external leaf
        # without a check alone reaches an internal capability, whose obligation is the external contract's.
        # It read "unverified", which a tool can always still close, so both gaps stayed closable.
        causes, alone = acceptance.obligation_causes, acceptance.capabilities_alone
        report = self.graph({"core-contract": ["core"]}, {"core-contract": "passed"})
        self.assertEqual({item["id"]: item["status"] for item in report["capability_results"]},
                         {"app": "unverified", "core": "passed", "notes": "unverified", "helper": "unverified"})
        self.assertEqual((alone(report), causes(report)), (True, ["no_valid_test"]))  # before: with "unverified"
        self.assertFalse(acceptance.closable({}, acceptance.COMPARISON,
                                             {"reason": "unverified", "causes": causes(report), "failed": False}))
        # What the result names: the leaf no check covers and what only it reaches, not their parent.
        self.assertEqual(verify.unverified_capabilities(report)["unverified_capabilities"], ["helper", "notes"])
        # Checks of what shows it that can be no criterion are settled too: one the original failed, a pinned one.
        failed = {"status": "preexisting_failure", "criterion": False, "baseline": {"status": "failed", "exit_code": 1}}
        both = {"core-contract": ["core"], "notes-contract": ["notes"]}
        self.assertEqual(causes(self.graph(both, {"core-contract": "passed", "notes-contract": failed})), ["no_criterion"])
        pinned = self.graph(both, {"core-contract": "passed", "notes-contract": "passed"}, pinned=("notes-contract",))
        self.assertEqual(causes(pinned), ["no_valid_test"])  # no knockout showed that the pinned check depends on notes
        # A criterion among them that did not pass can still close: a repair, another comparison.
        open_ = self.graph(both, {"core-contract": "passed", "notes-contract": "unverified"})
        self.assertIn("unverified", causes(open_))
        # A report without its plan says nothing of what shows the capability.
        self.assertIn("unverified", causes({key: value for key, value in report.items() if key != "plan"}))

    def test_the_result_names_a_capability_no_check_covers_also_where_it_holds_another(self):
        from nanolize.capability_verification import _capability_results

        def node(identity, parent, files=(), depth=1):
            return {"id": identity, "label": identity, "parent": parent, "files": list(files), "depends_on": [],
                    "depth": depth, "required": False}
        declared = [{"name": "core-contract", "capabilities": ["core"], "role": "original"}]
        plan = {"capabilities": [node("app", None, depth=0), node("core", "app", ["core.py"]),
                                 node("group", "app", ["group.py"]), node("notes", "group", ["notes.py"], depth=2)],
                "selection": {"kept": ["app", "core", "group", "notes"]}, "unverified_capabilities": ["group", "notes"],
                "manifest": {"checks": declared}, "checks": {"retained": declared, "needs_adaptation": []}}
        passed = {"status": "passed", "exit_code": 0}
        checks = [{"name": "core-contract", "scope": "retained", "status": "passed", "capabilities": ["core"],
                   "compare": "exit", "baseline": passed, "current": passed}]
        report = {"plan": plan, "checks": checks, "capability_results": _capability_results(plan, checks, []),
                  "status": "unverified", "issues": [], "verification_scope": "full",
                  "obligation_ledger": {"summary": {"complete": False}, "records": []}}
        # group has files of its own and no check: it is named with its child, as the seal's cap names both;
        # app, which is unverified only for what it holds, is not.
        found = verify.unverified_capabilities(report)
        self.assertEqual((found["unverified_capabilities"], found["unverified_capabilities_total"]), (["group", "notes"], 2))


if __name__ == "__main__":
    unittest.main()
