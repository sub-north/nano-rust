# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job does with the capabilities its freeze cannot verify here: keep, rewrite or drop.

Before, a capability that ended a freeze without a valid test was rewritten all the same, and only a
gap of the delivery said so: in one job six of eight capabilities were written again with nothing
that would notice a mistake. The owner decided (the second feedback round): the policy takes keep,
rewrite or drop; the job itself applies it once, before its seal
(job_tools.freeze.settle_untested); what the test environment is to blame for is always kept, with
the advice to repair it; what kept code needs is never left out; and a kept or a dropped capability
is no gap of the delivery. Where nothing is written the policy is keep (the owner's later decision; it
was drop before). Most tests here are about what a drop leaves out and what it must keep, so the
fixtures state drop unless a test gives another policy, and None stands for a manifest that states none.

Whole fixed jobs on the fixture of tests/test_carry.py (test_execution's repository: ``core`` with a
valid test, ``extra`` beside it), and the decision itself (untested.decide) on plans of that fixture.
"""
import json
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
from nanolize import capabilities, execution, untested
from nanolize.job_tools import freeze


class SettleUntestedTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain

    POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False}

    def add(self, **files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "More")
        self.original_head = self.git("rev-parse", "HEAD")

    def extra_check(self, body="import extra"):
        """``extra`` gets a check that is no valid test of it: it passes whatever extra's functions do."""
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", body]}]}

    def writes(self, *names):
        """An author that writes the files ``names`` of the fixture, each with what the original does."""
        bodies = {"core.py": fixture.GOOD, "extra.py": "def export(value):\n    return str(value)\n"}
        self.runner.write_text("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n" + "".join(
            f"(root / {name!r}).write_text({bodies[name]!r})\n" for name in names))

    def job(self, policy="drop", **options):
        """A whole job of the selection that keeps every capability, under ``policy`` (drop unless
        given; None: nothing written, which is keep): its status answer."""
        if policy:
            self.manifest = {**self.manifest, "untested_capabilities": policy}
        controller = self.controller(check_validation=self.POLICY, **options)
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, "settle")
        self.started = job
        execution._pipeline(json.loads(self.private(job, "config.json").read_text()))
        return controller.status(job["job_id"])

    def steps(self):
        return [(op["tool"], (op.get("params") or {}).get("force")) for op in self.history() if op["status"] == "ok"]

    def history(self):
        from nanolize.job_tools import read_state
        return read_state(json.loads(self.private(self.started, "config.json").read_text())).history

    def codes(self, result):
        return [code for event in result["events"] for code in event.get("codes") or [] if code.startswith("untested_")]

    INSTALLATION = [
        {"name": "install-local-module", "argv": ["{python}", "-I", "-c",
         "import shutil,sysconfig; from pathlib import Path; "
         "shutil.copy2(Path('{repo}')/'core.py', Path(sysconfig.get_path('purelib'))/'core.py')"]},
        {"name": "exercise-installed-module", "argv": ["{python}", "-I", "-c",
         "import core,sys; from pathlib import Path; assert Path(core.__file__).is_relative_to(Path(sys.prefix)); "
         "assert core.read({'x':False},'x',9) is False"],
         "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["{environment}"]}}]

    def delivered(self, policy="drop"):
        """A whole job with installation checks that pass, so that it can end succeeded."""
        return self.job(policy, installation_checks=self.INSTALLATION)

    def read(self, name):
        return json.loads(self.private(self.started, name).read_text())

    def test_with_drop_what_the_freeze_cannot_verify_is_not_in_the_edition_and_that_is_no_gap(self):
        # Before: extra, whose check passes whatever its functions do, was rewritten all the same and the
        # delivery ended with gaps. Now, under drop, the job leaves it out before its seal, and a dropped
        # capability is no gap, as one its user deselected is none.
        self.extra_check()
        self.writes("core.py")
        result = self.delivered("drop")
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        # The record of what the job left out is sealed with its contract (before: a file anyone could change).
        from nanolize.job_tools import read_state
        sealed = read_state(json.loads(self.private(self.started, "config.json").read_text())).checkpoint["frozen_hashes"]
        self.assertIn(untested.RECORD, [name.rsplit("/", 1)[-1] for name in sealed])
        # One settle, then the capture of the new plan (forced: the reuse guard would hand back the old one).
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])
        self.assertEqual(self.codes(result), ["untested_capabilities_dropped"])
        said = next(event["message"] for event in result["events"] if event.get("codes") == ["untested_capabilities_dropped"])
        self.assertTrue(said.startswith(
            "This edition does not hold 1 selected capability, which cannot be verified on this machine (they have no "
            "valid test: extra): 309 tokens of the original."), said)
        self.assertIn("run with untested=keep or name its paths under carry=", said)
        self.assertIn("more than half of the selected source (93% of its tokens)", said)
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "drop", "carried": [], "rewritten": [], "dropped": ["extra"], "by_cause": {"no_valid_test": ["extra"]},
            "dropped_in_freeze": ["extra"]})
        self.assertEqual(delivered["dropped_capabilities"], [
            {"capability": "extra", "reason": "no_valid_test", "group": "no_valid_test", "when": "freeze", "files": 1,
             "tokens": 309}])
        # Dropped code does not read as compression: 309 of the 316 tokens that are gone were left out.
        self.assertEqual(delivered["size_parts"], {"rewritten": {"original_tokens": 23, "delivered_tokens": 16},
                                                   "dropped": {"tokens": 309, "capabilities": 1},
                                                   "carried": {"tokens": 0, "files": 0}})
        self.assertEqual((delivered["size"]["baseline_tokens"], delivered["size"]["total_tokens"]), (332, 16))
        self.assertNotIn("carried_files", delivered)
        # What the delivery lacks against the original passes over the dropped capability's files: the result
        # names them as not in this edition, not as lost.
        from nanolize.job_tools import deliver
        self.assertEqual(deliver._dropped_paths(self.private(self.started, ""), self.read("plan.json")), ["extra.py"])
        self.assertEqual((delivered["lacks"]["files_gone"], delivered["lacks"]["compared"]["selected_files"]), ([], 1))
        # The same of a capability its host left out before the review for that reason.
        left_out = capabilities.plan_capabilities(self.root, {**self.manifest, "dropped_capabilities": [
            {"capability": "extra", "reason": "needs_gpu"}]})
        self.assertEqual(deliver._dropped_paths(self.base / "no-job", left_out), ["extra.py"])
        self.assertEqual(deliver._dropped_paths(self.base / "no-job", capabilities.plan_capabilities(self.root, self.manifest)), [])
        # A ledger without kept code has the summary it always had: the new state is counted only where there is one.
        ledger = self.read("verification.json")["obligation_ledger"]
        self.assertNotIn("carried", ledger["summary"])
        self.assertFalse([line for line in ledger["limitations"] if "Carried" in line])
        # The job's own record and its plan: the reviewed selection is as it was, the plan leaves extra out.
        record, plan = self.read(untested.RECORD), self.read("plan.json")
        self.assertEqual((record["policy"], record["carried"], [entry["paths"] for entry in record["dropped"]]),
                         ("drop", [], [["extra.py"]]))
        self.assertEqual((plan["excluded"], self.read("config.json")["selection"]["excluded"]), (["extra"], []))
        self.assertNotIn("extra", plan["selection"]["kept"])
        self.assertFalse((self.private(self.started, "worktree") / "extra.py").exists())
        # Every plan the job makes from now on holds it, whichever manifest it plans.
        config = self.read("config.json")
        again = execution._replan(config, self.root, config["manifest"])
        self.assertEqual(again["excluded"], ["extra"])
        # Not twice: the step was taken once, and with its record in place neither the mainline nor a caller
        # takes it again (what a later capture still finds is rewritten and marked).
        from nanolize.job_tools import read_state
        self.assertEqual([tool for tool, _ in steps].count("settle_untested"), 1)
        state = read_state(config)
        self.assertIsNone(freeze.settle_owed(state))
        import dataclasses
        self.assertIn("settled once", freeze._settles(dataclasses.replace(state, checkpoint=None)))

    def test_by_default_what_the_freeze_cannot_verify_is_kept_as_the_originals_and_that_is_no_gap(self):
        # The same job as under drop above, and its manifest states no policy: keep is the default (the
        # owner's decision; drop was the default before). The job keeps extra as the original's code before
        # its seal, nothing is left out of the edition, and the delivery has no gap for it.
        self.extra_check()
        self.writes("core.py")
        result = self.delivered(None)
        self.assertNotIn("untested_capabilities", self.read("config.json")["manifest"])
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])
        self.assertEqual(self.codes(result), ["untested_capabilities_carried_in_freeze", "untested_capabilities_carried"])
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"no_valid_test": ["extra"]},
            "carried_in_freeze": ["extra"]})
        self.assertNotIn("dropped_capabilities", delivered)
        self.assertTrue(delivered["obligations_complete"])
        self.assertEqual(delivered["size_parts"], {"rewritten": {"original_tokens": 23, "delivered_tokens": 16},
                                                   "dropped": {"tokens": 0, "capabilities": 0},
                                                   "carried": {"tokens": 309, "files": 1}})
        # The job's own record and its plan: extra is kept with its cause, and no capability left the selection.
        record, plan = self.read(untested.RECORD), self.read("plan.json")
        self.assertEqual((record["policy"], record["dropped"], [(entry["capability"], entry["reason"], entry["group"],
                                                                 entry["files"]) for entry in record["carried"]]),
                         ("keep", [], [("extra", "no_valid_test", "no_valid_test", ["extra.py"])]))
        self.assertEqual((plan["excluded"], "extra" in plan["selection"]["kept"]), ([], True))
        # The candidate holds the original's file, byte for byte.
        self.assertEqual((self.private(self.started, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    def until_the_settle(self, policy):
        """A job of the selection that keeps every capability under ``policy`` (None: nothing written), its
        freeze taken step by step up to the settle: its configuration. extra has a check that is no valid
        test of it."""
        from nanolize.job_tools import invoke
        self.extra_check()
        if policy:
            self.manifest = {**self.manifest, "untested_capabilities": policy}
        controller = self.controller(check_validation=self.POLICY)
        with patch.object(controller, "_launch"):
            self.started = controller.submit({**self.selection(controller), "excluded": []}, "steps")
        config = self.read("config.json")
        *before, seal = freeze.order(config)
        self.assertEqual(seal, "seal_contract")
        for tool in before:
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        return config

    def test_at_the_settle_step_a_manifest_that_states_no_policy_settles_as_keep_does_where_drop_leaves_the_capability_out(self):
        from nanolize.job_tools import invoke, read_state
        for policy, settles in (("drop", ([], ["extra"])), ("keep", (["extra"], [])), (None, (["extra"], []))):
            with self.subTest(policy=policy):
                if policy != "drop":
                    self.setUp()  # the same fixture again
                config = self.until_the_settle(policy)
                self.assertEqual("untested_capabilities" in self.read("plan.json")["manifest"], policy is not None)
                self.assertEqual(self.read("baseline-result.json")["leaf_coverage"]["missing"], ["extra"])
                owed = freeze.settle_owed(read_state(config))  # what the mainline takes before the seal
                answer = invoke(config, "settle_untested")
                self.assertEqual((owed["policy"], answer["outcome"], answer["policy"], answer["carried"], answer["dropped"]),
                                 (policy or "keep", "done", policy or "keep", *settles))
                record, plan = self.read(untested.RECORD), self.read("plan.json")
                self.assertEqual(record["policy"], policy or "keep")
                self.assertEqual((plan["manifest"].get("carry"), plan["excluded"]),
                                 (None, ["extra"]) if policy == "drop" else (["extra.py"], []))

    def test_with_keep_the_capability_stays_as_the_originals_and_that_is_no_gap(self):
        self.extra_check()
        self.writes("core.py")
        result = self.delivered("keep")
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(self.codes(result), ["untested_capabilities_carried_in_freeze", "untested_capabilities_carried"])
        said = next(event["message"] for event in result["events"]
                    if event.get("codes") == ["untested_capabilities_carried_in_freeze"])
        self.assertTrue(said.startswith(
            "1 selected capability cannot be verified on this machine and is kept as the original's code (they have no "
            "valid test: extra): 1 file that no author writes."), said)
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"no_valid_test": ["extra"]},
            "carried_in_freeze": ["extra"]})
        self.assertNotIn("dropped_capabilities", delivered)
        self.assertEqual(delivered["size_parts"], {"rewritten": {"original_tokens": 23, "delivered_tokens": 16},
                                                   "dropped": {"tokens": 0, "capabilities": 0},
                                                   "carried": {"tokens": 309, "files": 1}})
        self.assertEqual((delivered["carried_files"]["capabilities"], delivered["carried_files"]["without_valid_test"]),
                         ([{"capability": "extra", "reason": "no_valid_test"}], ["extra"]))
        self.assertEqual((self.private(self.started, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        # Kept code is no open obligation of the rewrite: the ledger says carried, and is complete without it.
        self.assertTrue(delivered["obligations_complete"])
        ledger = self.read("verification.json")["obligation_ledger"]
        states = {record["capability"]: (record["status"], record["required"]) for record in ledger["records"]}
        self.assertEqual((states["extra"], states["core"], states["app"]),
                         (("carried", False), ("verified", True), ("verified", True)))
        self.assertEqual((ledger["summary"]["carried"], ledger["summary"]["complete"]), (1, True))
        self.assertIn("Carried capabilities are the original's code, excluded and never counted as verified.",
                      ledger["limitations"])
        # No author is called for it: no scope holds a capability whose every file is kept.
        from nanolize import scopes
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(self.read("plan.json"))], [["core"]])
        declared = self.read("plan.json")["manifest"]["carried_capabilities"]
        self.assertEqual(declared, [{"capability": "extra", "reason": "no_valid_test", "note": untested.NOTE}])
        # Every reader of the kept set sees what the job kept at the end of its freeze: the plan's carried
        # paths, from which the lending and the check of names between kept and rewritten files read.
        self.assertEqual((capabilities.carried_paths(self.read("plan.json")), capabilities.wholly_carried(self.read("plan.json"))),
                         (["extra.py"], {"extra"}))
        self.assertEqual((delivered["carried_joins"]["checked_files"], delivered["carried_joins"]["status"]), (1, "passed"))

    def test_with_rewrite_the_capability_is_rewritten_with_no_test_and_the_delivery_has_its_gap(self):
        # As every job did before the policy: no settle, one capture, the seal's event, and a gap.
        self.extra_check()
        self.writes("core.py", "extra.py")
        result = self.delivered("rewrite")
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertNotIn(("settle_untested", None), self.steps())
        self.assertEqual(self.codes(result), ["untested_capabilities_rewritten"])
        self.assertEqual(result["result"]["untested_capabilities"], {"policy": "rewrite", "carried": [], "rewritten": ["extra"]})
        self.assertFalse(result["result"]["obligations_complete"])
        self.assertFalse(self.private(self.started, untested.RECORD).exists())
        for key in ("dropped_capabilities", "size_parts"):
            self.assertNotIn(key, result["result"])

    def test_what_the_test_environment_is_to_blame_for_is_kept_whatever_the_policy_with_the_advice(self):
        # extra's check fails on the original: nothing is wrong with this machine's hardware, and a second run
        # in a repaired environment can verify it. Under drop it is kept, not dropped.
        self.extra_check("raise SystemExit(3)")
        self.writes("core.py")
        result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(self.codes(result), ["untested_capabilities_carried_in_freeze", "untested_environment_advice",
                                              "untested_capabilities_carried"])
        advice = next(event["message"] for event in result["events"] if event.get("codes") == ["untested_environment_advice"])
        self.assertEqual(advice, freeze.ADVICE + " (extra)")
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "drop", "carried": ["extra"], "rewritten": [], "by_cause": {"environment": ["extra"]},
            "carried_in_freeze": ["extra"], "advice": freeze.ADVICE + "."})
        self.assertEqual(delivered["carried_files"]["capabilities"], [{"capability": "extra", "reason": "original_check_failed"}])
        # The check the original fails is a check of kept code alone: it leaves no gap, and the comparison
        # says of the capability that it is carried, not that it is unverified.
        verification = self.read("verification.json")
        self.assertEqual(verification["status"], "checks_passed")
        self.assertEqual({item["id"]: item["status"] for item in verification["capability_results"]}["extra"], "carried")
        from nanolize.job_tools import acceptance
        plan, baseline = self.read("plan.json"), self.read("baseline-result.json")
        self.assertEqual((baseline["verification_status"], acceptance.baseline_ready(plan, baseline)), ("unverified", True))
        # A check of an author's capability that the original fails still leaves the baseline unready.
        self.assertFalse(acceptance.baseline_ready({**plan, "manifest": {**plan["manifest"], "carry": []}}, baseline))

    def test_by_default_what_the_test_environment_is_to_blame_for_is_kept_with_the_advice(self):
        # The job above with a manifest that states no policy: keep, the default, keeps extra as it keeps
        # everything it cannot verify, with its cause and the advice to repair the test environment.
        self.extra_check("raise SystemExit(3)")
        self.writes("core.py")
        result = self.delivered(None)
        self.assertNotIn("untested_capabilities", self.read("config.json")["manifest"])
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(self.codes(result), ["untested_capabilities_carried_in_freeze", "untested_environment_advice",
                                              "untested_capabilities_carried"])
        advice = next(event["message"] for event in result["events"] if event.get("codes") == ["untested_environment_advice"])
        self.assertEqual(advice, freeze.ADVICE + " (extra)")
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"environment": ["extra"]},
            "carried_in_freeze": ["extra"], "advice": freeze.ADVICE + "."})
        self.assertEqual(delivered["carried_files"]["capabilities"], [{"capability": "extra", "reason": "original_check_failed"}])
        self.assertEqual((self.private(self.started, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    def test_a_capability_that_shares_a_check_with_one_that_stays_is_kept_and_the_job_goes_on(self):
        # A check mapped to core and to extra, a valid test of core and none of extra. Before, a drop
        # left extra out, which left that check with a capability on each side: the readiness audit refused the
        # plan (mixed_check_needs_adaptation) and the job failed in its freeze, where it used to go on.
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "both", "capabilities": ["core", "extra"], "compare": "output",
            "argv": [sys.executable, "-B", "-c", "import core, extra; print(core.read({'x': 1}, 'x', 9))"],
            "runtime": {"python": True, "modules": ["core"]}}]}
        self.writes("core.py")
        result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(result["result"]["untested_capabilities"], {
            "policy": "drop", "carried": ["extra"], "rewritten": [], "by_cause": {"no_valid_test": ["extra"]},
            "carried_in_freeze": ["extra"], "needed_by_kept": ["extra"]})
        self.assertNotIn("dropped_capabilities", result["result"])
        self.assertEqual(self.read("execution-readiness.json")["status"], "ready")
        self.assertEqual(self.read(untested.RECORD)["carried"], [{
            "capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test", "group": "no_valid_test",
            "files": ["extra.py"]}])
        self.assertEqual((self.private(self.started, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    def test_a_capability_that_a_test_of_staying_code_imports_is_kept_and_that_code_is_verified(self):
        # core's only test also imports extra. Before, a drop left extra out; the capture after it found
        # that test failing on the original once extra was taken out, and the one capability the job rewrote
        # was judged by nothing (three repair rounds in a fixed job, then delivered_with_failures).
        (self.root / "tests" / "test_core.py").write_text(
            "from core import read\nfrom extra import export\nfor value in [0,False,'',None,5]:\n"
            "    assert read({'x':value},'x',9)==value\nassert export(read({},'x',9))=='9'\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "The test of core imports extra")
        self.original_head = self.git("rev-parse", "HEAD")
        self.extra_check()
        self.writes("core.py")
        result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual((result["result"]["untested_capabilities"]["needed_by_kept"], result["result"]["verification_status"]),
                         (["extra"], "checks_passed"))
        said = next(event["message"] for event in result["events"]
                    if event.get("codes") == ["untested_capabilities_carried_in_freeze"])
        self.assertIn("1 of them would not be in this edition, but code or a check that stays needs it (extra).", said)

    def test_a_drop_that_would_leave_the_plan_unready_is_kept_instead(self):
        # The last net: whatever the step did not see, a plan that its drop makes unready (the audit of a
        # reviewed selection would refuse it) is not saved: what would have gone is kept, decided again.
        self.extra_check()
        self.writes("core.py")
        from nanolize.job_tools import freeze
        real = freeze._readiness
        seen = []

        def unready(config, worktree, plan):
            found = real(config, worktree, plan)
            seen.append(("extra" in plan["selection"]["kept"], found["status"]))
            return found if "extra" in plan["selection"]["kept"] else {**found, "status": "blocked"}
        with patch.object(freeze, "_readiness", unready):
            result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(seen[-2:], [(False, "ready"), (True, "ready")])  # the plan without extra, then with it kept
        self.assertEqual((result["result"]["untested_capabilities"]["carried"],
                          result["result"]["untested_capabilities"].get("dropped")), (["extra"], None))
        self.assertEqual(self.read(untested.RECORD)["dropped"], [])

    def test_every_plan_after_the_jobs_first_is_made_like_the_plan_in_force(self):
        # A plan keeps the meaning of the plan before it (what "carried" means: execution._replan's ``like``).
        # Before: the settle's plan and the shared layout's second plan were made without it, where the
        # design's and the contract tool's had it.
        self.extra_check()
        self.writes("core.py")
        real, made = execution._replan, []

        def planned(config, worktree, manifest, like=None):
            made.append(like is not None)
            return real(config, worktree, manifest, like=like)
        with patch.object(execution, "_replan", planned):
            result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual((made[0], all(made[1:]), len(made) >= 3), (False, True, True), made)

    def test_what_is_kept_because_a_check_could_not_be_read_is_said_as_not_decided(self):
        # A check of core that is a bare command: no declared Python input, no record of the modules it loaded.
        # Nothing says what it needs, so extra is kept. Before, the event said "code or a check that stays needs
        # it" and the result listed it under needed_by_kept, where nothing had been read.
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "core-bare", "capabilities": ["core"], "argv": [sys.executable, "-B", "-c", "import core"]}]}
        self.extra_check()
        self.writes("core.py")
        result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        settled = result["result"]["untested_capabilities"]
        self.assertEqual((settled["carried"], settled["undecided"], settled["undecided_checks"], settled.get("needed_by_kept")),
                         (["extra"], ["extra"], 1, None))
        said = next(event["message"] for event in result["events"]
                    if event.get("codes") == ["untested_capabilities_carried_in_freeze"])
        self.assertIn("1 of them would not be in this edition, and nothing was found that needs it, but that is not "
                      "decided: 1 check that stays says nothing of what it needs (no declared Python input, no record of "
                      "the modules it loaded), so it is kept (extra).", said)
        self.assertNotIn("needs it (extra)", said)
        self.assertNotIn("core-bare", said)  # an event is public: the check is named in the job's record alone
        record = self.read(untested.RECORD)
        self.assertEqual((record["undecided_checks"], record["carried"][0]["undecided"]), (["core-bare"], True))
        step = next(op["result"] for op in self.history() if op["tool"] == "settle_untested")
        self.assertEqual((step["needed_by_kept"], step["undecided"], step["undecided_checks"]), ([], ["extra"], 1))

    def test_a_check_that_was_stopped_twice_keeps_its_capability_with_the_advice_to_run_again(self):
        # In a job of a local pair a run that a stopping signal ended is started once more, and a second such
        # end is the result, marked (check_executor.twice_if_stopped). Here the mark is put on extra's check as
        # that function puts it. Before, the settle read the row as a check that fails on the original and
        # advised to repair the test environment.
        from nanolize import check_executor
        self.extra_check("import extra; raise SystemExit(143)")
        self.writes("core.py")
        real = check_executor.twice_if_stopped

        def stopped(check, run, gate="check"):
            result = real(check, run, gate)
            if check.get("name") == "extra-own":
                result[check_executor.RERUN] = {"signal": 15, "stopped_again": True}
            return result
        with patch.object(check_executor, "twice_if_stopped", stopped):
            result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        row = next(item for item in self.read("baseline-result.json")["checks"] if item["name"] == "extra-own")
        self.assertEqual(row[check_executor.RERUN], {"signal": 15, "stopped_again": True})  # the baseline keeps the mark
        self.assertEqual([(entry["capability"], entry["reason"], entry["group"]) for entry in self.read(untested.RECORD)["carried"]],
                         [("extra", "check_stopped", "environment")])
        advice = [event["message"] for event in result["events"] if event.get("codes") == ["untested_environment_advice"]]
        self.assertEqual(advice, [freeze.STOPPED_ADVICE + " (extra)"])
        settled = result["result"]["untested_capabilities"]
        self.assertEqual((settled["by_cause"], settled["advice"]), ({"environment": ["extra"]}, freeze.STOPPED_ADVICE + "."))
        self.assertIn("a process stopped a check of theirs twice", settled["advice"])
        self.assertNotIn("repair the test environment", settled["advice"])

    def test_a_job_of_another_tool_contract_takes_no_step(self):
        # A job that another version submitted and that stopped before its seal has no checkpoint to refuse.
        # Before, this code took it up: it settled the job by the new default (not what its owner reviewed),
        # paid its authors, compared and accepted, and refused only the delivery (RuntimeIncompatible, from the
        # checkpoint's validation). Now it is refused as a sealed one is: before it takes a step.
        self.extra_check()
        self.writes("core.py")
        controller = self.controller(check_validation=self.POLICY, installation_checks=self.INSTALLATION, runner_trial=True)
        with patch.object(controller, "_launch"):
            self.started = controller.submit({**self.selection(controller), "excluded": []}, "old")
        path = self.private(self.started, "config.json")
        config = {**json.loads(path.read_text()), "operation_contract_digest": "0" * 64}
        path.write_text(json.dumps(config))
        from nanolize import runner_trial
        with patch.object(runner_trial, "at_job_start", side_effect=AssertionError("a runner was tried")), \
                self.assertRaises(execution.RuntimeIncompatible) as refused:
            execution._pipeline(config)
        self.assertIn("another tool contract than this runtime's", str(refused.exception))
        self.assertEqual(len(self.history()), 0)
        self.assertEqual([name for name in ("worktree", "plan.json", "baseline-result.json", untested.RECORD)
                          if self.private(self.started, name).exists()], [])

    def test_a_strict_policy_has_nothing_to_stop_for_once_the_leaf_is_left_out(self):
        # A strict leaf test policy stops a job in which an author would write a leaf with no valid test. The
        # policy drop leaves such a leaf out before the seal, so nothing is written without a test and the job
        # goes on; before, the same manifest stopped at its seal.
        self.extra_check()
        self.writes("core.py")
        self.POLICY = {**self.POLICY, "strict": True}
        result = self.delivered()
        self.assertEqual(result["status"], "succeeded", self.explain(result))
        self.assertEqual(result["result"]["untested_capabilities"]["dropped"], ["extra"])
        self.assertEqual(self.read("baseline-result.json")["leaf_coverage"]["status"], "ready")

    def test_a_strict_policy_does_not_stop_a_job_for_what_the_job_itself_keeps(self):
        # Before: with keep, and with a check that fails on the original (kept whatever the policy), a strict
        # job paid the settle and the second capture and then stopped at its seal ("Selected leaves have no
        # valid test: extra") for a capability no author writes, which its owner could not have exempted in
        # advance. The leaf stays listed as missing: the result says what was kept, and why. The same where
        # nothing is written, which is keep: the job keeps the leaf by its default, and is not stopped.
        for title, body, policy in (("keep", "import extra", "keep"),
                                    ("the test environment", "import extra; raise SystemExit(3)", "drop"),
                                    ("nothing written", "import extra", None),
                                    ("the test environment, nothing written", "import extra; raise SystemExit(3)", None)):
            with self.subTest(title):
                if title != "keep":
                    self.setUp()
                self.extra_check(body)
                self.writes("core.py")
                self.POLICY = {**self.POLICY, "strict": True}
                result = self.delivered(policy)
                self.assertEqual(result["status"], "succeeded", self.explain(result))
                coverage = self.read("baseline-result.json")["leaf_coverage"]
                self.assertEqual((coverage["status"], coverage["strict"], coverage["missing"]), ("ready", True, ["extra"]))
                settled = result["result"]["untested_capabilities"]
                self.assertEqual((settled["policy"], settled["carried_in_freeze"]), (policy or "keep", ["extra"]))
        # A capability its host declared carried for want of a test still stops a strict job unless exempted.
        from nanolize import leaf_coverage
        plan = {"manifest": {"carried_capabilities": [{"capability": "extra", "reason": "no_valid_test"}]}}
        validity = {"policy": {"strict": True, "coverage_exemptions": []}, "matrix": {}}
        with patch.object(leaf_coverage, "leaf_tests", return_value={"extra": {"extra-own": ["no_behavioral_knockout_failure"]}}):
            self.assertEqual(leaf_coverage.leaf_coverage(plan, validity)["status"], "blocked")
            plan["manifest"]["carried_capabilities"][0]["note"] = untested.NOTE
            self.assertEqual(leaf_coverage.leaf_coverage(plan, validity)["status"], "ready")

    def test_a_job_stops_when_nothing_it_selected_could_be_rewritten(self):
        # core, the only selected capability with files, has a check that is no valid test of it, and no
        # selection leaves a required capability out: it would be kept, and nothing would be left to write.
        self.manifest = {**self.manifest, "untested_capabilities": "drop", "checks": [{
            "name": "core-weak", "capabilities": ["core"], "compare": "output",
            "argv": [sys.executable, "-B", "-c", "import core; print('imported')"],
            "runtime": {"python": True, "modules": ["core"]}}]}
        controller = self.controller(check_validation=self.POLICY)
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), "nothing")
        with self.assertRaisesRegex(execution.BaselineUnusable,
                                    "No selected capability can be verified on this machine: every one would be kept as "
                                    "the original's code or left out of the edition \\(core\\), and nothing is left to rewrite"):
            execution._pipeline(json.loads(self.private(job, "config.json").read_text()))
        self.assertFalse(self.private(job, untested.RECORD).exists())
        self.assertFalse(self.private(job, "runner-entered").exists())


class DecideTests(unittest.TestCase):
    """untested.decide and untested.causes on plans of the fixture: what is kept, what is left out, and why."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner

    def plan(self, policy="drop", files=None, **changes):
        """The plan of every capability under ``policy`` (drop unless given; None: a manifest that states
        none, which is keep), with ``files`` added to the original and committed first."""
        for name, body in (files or {}).items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(body)
        if files:
            self.git("add", ".")
            self.git("commit", "--quiet", "-m", "More")
        # extra has a check of its own, so that only the baseline says whether it has a valid test.
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}
        manifest = {**self.manifest, "checks": [*self.manifest["checks"], own],
                    **({"untested_capabilities": policy} if policy else {}), **changes}
        return capabilities.plan_capabilities(self.root, manifest, excluded=[])

    MISSING = {"leaf_coverage": {"missing": ["extra"], "why_missing": {"extra": ["no_behavioral_knockout_failure"]}}}

    def decide(self, plan, baseline, **more):
        """untested.decide with the original's tree, as a job's step gives it: what the checks that stay
        import is read there (the fixture's check of core names its test file as an input)."""
        return untested.decide(plan, baseline, self.root, **more)

    def brief(self, record):
        return ([(entry["capability"], entry["reason"], entry["group"]) for entry in record["carried"]],
                [(entry["capability"], entry["reason"], entry["group"]) for entry in record["dropped"]])

    def test_the_policy_decides_for_what_has_no_valid_test(self):
        # A manifest that states no policy: keep, the default.
        unstated = self.plan(None)
        self.assertNotIn("untested_capabilities", unstated["manifest"])
        self.assertEqual(self.brief(self.decide(unstated, self.MISSING)), ([("extra", "no_valid_test", "no_valid_test")], []))
        self.assertEqual(self.brief(self.decide(self.plan("drop"), self.MISSING)), ([], [("extra", "no_valid_test", "no_valid_test")]))
        self.assertEqual(self.brief(self.decide(self.plan("keep"), self.MISSING)), ([("extra", "no_valid_test", "no_valid_test")], []))
        self.assertEqual(self.brief(self.decide(self.plan("carry"), self.MISSING)),  # the earlier spelling of keep
                         ([("extra", "no_valid_test", "no_valid_test")], []))
        self.assertIsNone(self.decide(self.plan("rewrite"), self.MISSING))
        # Nothing to settle: every leaf has its valid test; the capability is carried already; or its test only
        # awaits a knockout that the baseline's time ran out before, which is no "cannot be verified here".
        self.assertIsNone(self.decide(self.plan(), {"leaf_coverage": {"missing": []}}))
        carried = self.plan(carry=["extra.py"], carried_capabilities=[{"capability": "extra", "reason": "needs_gpu"}])
        self.assertIsNone(self.decide(carried, self.MISSING))
        self.assertIsNone(self.decide(self.plan(), {"leaf_coverage": {"missing": ["extra"], "why_missing": {
            "extra": ["knockout_not_assessed"]}}}))
        # A capability no check names at all is one of them.
        unchecked = self.plan(checks=self.manifest["checks"])
        self.assertEqual(unchecked["unverified_capabilities"], ["extra"])
        self.assertEqual(self.brief(self.decide(unchecked, {})), ([], [("extra", "no_valid_test", "no_valid_test")]))

    def test_a_manifest_that_states_no_policy_decides_as_keep_for_a_cause_of_each_group(self):
        # The default is keep. No manifest, an empty one and one without the key read as keep, and the settle
        # then keeps the capability as the original's whatever the group of its cause, as under a stated keep,
        # where a stated drop leaves out what this machine's hardware cannot run and what has no valid test.
        from nanolize import check_executor
        from nanolize.leaf_test_validity import NO_GPU, test_problems
        self.assertEqual(capabilities.UNTESTED_DEFAULT, "keep")
        unstated = self.plan(None)
        self.assertNotIn("untested_capabilities", unstated["manifest"])
        for manifest in ({}, None, {"untested_capabilities": None}, unstated["manifest"]):
            self.assertEqual(capabilities.untested_policy(manifest), "keep")
        # The rows and the codes as a baseline keeps them (as in the test of the causes below): extra's check
        # asks for GPUs and the scheduler refuses the request for want of them; extra's check fails on the original.
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}

        def baseline(row, **item):
            codes = test_problems({"baseline_passed": False, "stability": "stable", **item}, {"outcome": "survived"})
            return {"leaf_coverage": {"missing": ["extra"], "why_missing": {"extra": sorted(codes)}},
                    "checks": [{"name": "extra-own", **row}]}
        for reason, found in (("no_valid_test", self.MISSING),
                              ("needs_gpu", baseline(check_executor.no_gpu(own, check_executor.REFUSED), not_run=NO_GPU)),
                              ("original_check_failed", baseline({"status": "failed", "exit_code": 1}))):
            with self.subTest(reason=reason):
                entry = ("extra", reason, capabilities.reason_group(reason))
                record = self.decide(unstated, found)
                self.assertEqual((record["policy"], self.brief(record)), ("keep", ([entry], [])))
                self.assertEqual(self.brief(self.decide(self.plan("keep"), found)), ([entry], []))
                self.assertEqual(self.brief(self.decide(self.plan("drop"), found)),
                                 ([entry], []) if entry[2] == "environment" else ([], [entry]))
                self.assertIsNone(self.decide(self.plan("rewrite"), found))

    def test_each_cause_has_its_reason_and_its_group(self):
        from nanolize import check_executor
        from nanolize.leaf_test_validity import NO_GPU, test_problems
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}
        plan = self.plan()

        def cause(row, pair=None, plan=plan, more=(), **item):
            # The codes as the baseline's validity gives them for the check's row and its knockout (test_problems),
            # and the row as the baseline keeps it: what a job's settle reads.
            codes = test_problems({"baseline_passed": row.get("status") == "passed" and row.get("exit_code") == 0,
                                   "stability": "stable", **({"cases": row["cases"]} if "cases" in row else {}),
                                   **({"not_run": NO_GPU} if row.get("reason") == NO_GPU else {}), **item},
                                  pair or {"outcome": "survived"})
            baseline = {"leaf_coverage": {"missing": ["extra"], "why_missing": {"extra": sorted({*codes, *(
                code for other in more for code in other[1])})}}, "checks": [{"name": "extra-own", **row}, *(
                    other[0] for other in more)]}
            return untested.causes(plan, baseline, ["extra"])["extra"], self.brief(self.decide(plan, baseline))
        kept = lambda reason: (reason, ([("extra", reason, "environment")], []))
        left = lambda reason: (reason, ([], [("extra", reason, capabilities.reason_group(reason))]))
        passed = {"status": "passed", "exit_code": 0}
        idle = lambda skipped, *skips: {**passed, "cases": {"executed": 0, "skipped": skipped, "failed": 0, "errors": 0},
                                        **({"case_skips": [{"reason": reason, "cases": cases} for reason, cases in skips]}
                                           if skips else {})}
        # The environment's, or the moment's: kept under drop, with the reason.
        self.assertEqual(cause({"status": "failed", "exit_code": 1}), kept("original_check_failed"))
        self.assertEqual(cause(passed, stability="unstable"), kept("original_check_failed"))
        self.assertEqual(cause(idle(0)), kept("no_case_on_original"))
        # A check that a stopping signal ended on both of its starts (a job of a local pair starts such a run once
        # more: the row is the second run's, stopped again) did not fail, and says nothing about the original.
        # Before: original_check_failed, with the advice to repair the test environment.
        stopped = {"status": "failed", "exit_code": 143, check_executor.RERUN: {"signal": 15, "stopped_again": True}}
        self.assertEqual(cause(stopped), kept("check_stopped"))
        self.assertTrue(check_executor.stopped_twice(stopped))
        # A second run that ended by itself is the result: one that passed is a passed row, one that failed failed.
        self.assertEqual(cause({**passed, check_executor.RERUN: {"signal": 15}}), left("no_valid_test"))
        self.assertEqual(cause({"status": "failed", "exit_code": 1, check_executor.RERUN: {"signal": 15}}),
                         kept("original_check_failed"))
        # And in a tree of the scope baseline such a run is without a verdict: no finding of the scope, so the
        # job keeps nothing for it ("a check that stays needs it") and excuses no candidate by it.
        from nanolize import scope_baseline
        row = {"name": "core-contract", "scope": "retained", "status": "regressed", "baseline_status": "passed",
               "current": {"status": "failed", "exit_code": 143, "stdout": "", "stderr": ""}}
        self.assertEqual(scope_baseline.failing({"checks": [row]})[1], [])
        self.assertEqual(sorted(scope_baseline.failing({"checks": [row]})[0]), ["core-contract"])
        row["current"][check_executor.RERUN] = {"signal": 15, "stopped_again": True}
        self.assertEqual(scope_baseline.failing({"checks": [row]}), ({}, ["core-contract"]))
        # Every case skipped for a package that is not installed (pytest.importorskip): installing it changes that.
        # Before: "this machine has not the hardware", and the capability left the edition under drop.
        missing = "could not import 'torchvision': No module named 'torchvision'"
        self.assertEqual(cause(idle(6, (missing, 6))), kept("skipped_for_missing_package"))
        self.assertEqual(cause(idle(6, ("CUDA is not available", 4), ("pycuda is not installed", 2))),
                         kept("skipped_for_missing_package"))
        # A reason the project gives that speaks of a package, a module, a library, an SDK or a driver is the
        # environment's, also where the same sentence names an accelerator (a whole file skipped by a
        # module-level importorskip is one case of the report). Before, "needs the accelerator vendor's package
        # tbx_accel_sdk" read as this machine's hardware, which drop leaves out; "needs an accelerator",
        # which names a device and no package, is hardware.
        whole_file = lambda reason: {**idle(1), "case_skips": [{"reason": reason, "cases": 1, "modules": 1}]}
        self.assertEqual(cause(whole_file("needs the accelerator vendor's package tbx_accel_sdk")),
                         kept("skipped_for_missing_package"))
        self.assertEqual(cause(whole_file("needs an accelerator")), left("all_cases_skipped"))
        for reason, expected in (("requires the vendor SDK for the NPU", "skipped_for_missing_package"),
                                 ("GPU driver missing", "skipped_for_missing_package"),
                                 ("torch_npu is not installed", "skipped_for_missing_package"),
                                 ("install cupy to run the CUDA tests", "skipped_for_missing_package"),
                                 ("no GPU", "all_cases_skipped"), ("CUDA is not available", "all_cases_skipped")):
            self.assertEqual(capabilities.skipped_cause({"executed": 0, "skipped": 3}, [{"reason": reason, "cases": 3}]),
                             expected, reason)
        # A skip whose cause cannot be read is kept: a case with no stated reason, a reason that names neither a
        # package nor a device, no reason at all.
        self.assertEqual(cause(idle(7, ("CUDA is not available", 5))), kept("cause_not_readable"))
        self.assertEqual(cause(idle(3, ("slow: set RUN_SLOW=1", 3))), kept("cause_not_readable"))
        self.assertEqual(cause(idle(7)), kept("cause_not_readable"))
        # A batch that asks for GPUs and only did not start in time (a busy queue) says nothing of the machine: the
        # check's own batch, and the batch of the knockouts of a check that ran and passed. Before: needs_gpu, dropped.
        waited = check_executor.no_gpu(own, check_executor.QUEUE_LIMIT)
        self.assertEqual(cause(waited), kept("gpu_not_in_time"))
        self.assertEqual(cause(check_executor.no_gpu(own)), kept("gpu_not_in_time"))  # a row that does not say which
        self.assertEqual(cause(passed, {"outcome": "not_assessed", "reason": NO_GPU}), kept("gpu_not_in_time"))
        # This machine's hardware, and nothing else: it follows the policy (drop leaves it out). Every case
        # skipped with a reason that names a device; a request the scheduler refuses for want of the GPUs; a
        # check its owner excluded because nothing here can give it its GPUs.
        self.assertEqual(cause(idle(7, ("CUDA is not available", 5), ("requires a GPU", 2))), left("all_cases_skipped"))
        self.assertEqual(cause(check_executor.no_gpu(own, check_executor.REFUSED)), left("needs_gpu"))
        self.assertEqual(cause({"status": "not_run", "exit_code": None, "reason": check_executor.EXCLUDED},
                               {"outcome": "not_assessed", "reason": "baseline_not_passed"}, stability="not_assessed"),
                         left("needs_gpu"))
        # A check that was given the GPUs it declares and still skipped every case for a device has an environment
        # that cannot use them (a library built without the device): no want of hardware.
        with_gpus = self.plan(checks=[*self.manifest["checks"], {**own, "gpus": 1}])
        self.assertEqual(cause(idle(5, ("CUDA is not available", 5)), plan=with_gpus), kept("cause_not_readable"))
        # No valid test: the check runs here and does not notice the knockout.
        self.assertEqual(cause(passed), left("no_valid_test"))
        # Hardware is said only where every check of the leaf says it. A leaf with another check that runs here
        # has code that runs here (no valid test); with another check that the environment keeps from running,
        # the environment comes first: it is what a second run can change.
        two = self.plan(checks=[*self.manifest["checks"], own, {**own, "name": "extra-more"}])
        device = idle(5, ("CUDA is not available", 5))
        ran = ({"name": "extra-more", **passed}, ["no_behavioral_knockout_failure"])
        broken = ({"name": "extra-more", **idle(2, (missing, 2))}, ["no_passing_cases"])
        both = ({"name": "extra-more", **check_executor.no_gpu(own, check_executor.REFUSED), "name": "extra-more"}, [NO_GPU])
        self.assertEqual(cause(device, plan=two, more=[ran]), left("no_valid_test"))
        self.assertEqual(cause(device, plan=two, more=[broken]), kept("skipped_for_missing_package"))
        self.assertEqual(cause(device, plan=two, more=[both]), left("needs_gpu"))
        self.assertEqual(cause(check_executor.no_gpu(own, check_executor.REFUSED), plan=two,
                               more=[({"name": "extra-more", "status": "failed", "exit_code": 1}, ["not_passing_on_original"])]),
                         kept("original_check_failed"))
        # And only rewrite overrides it.
        self.assertIsNone(self.decide(self.plan("rewrite"), {"leaf_coverage": {"missing": ["extra"], "why_missing": {
            "extra": ["not_passing_on_original"]}}}))

    def test_what_staying_code_needs_is_never_left_out(self):
        # A file that stays imports a file of the capability (the plan's table of imports): it is kept, with
        # the reason needed_by_kept and its cause, whose group it is in.
        needing = self.plan(files={"core.py": "import extra\n" + (self.root / "core.py").read_text()})
        self.assertEqual(needing["file_imports"], {"core.py": ["extra.py"]})
        record = self.decide(needing, self.MISSING)
        self.assertEqual(record["carried"], [{"capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test",
                                              "group": "no_valid_test", "files": ["extra.py"]}])
        self.assertEqual(record["dropped"], [])
        manifest, excluded = untested.apply(record, needing["manifest"], [])
        self.assertEqual((manifest["carry"], manifest["carried_capabilities"], excluded), (["extra.py"], [
            {"capability": "extra", "reason": "needed_by_kept", "note": untested.NOTE, "cause": "no_valid_test"}], []))

    def test_a_check_that_stays_and_needs_it_keeps_it(self):
        # The owner's rule for a drop: only what nothing that stays needs. A check that stays needs the
        # capability when it also names a capability that stays (the drop would leave it mixed), when its test
        # files or declared inputs import a file of it, or when it loaded one at the baseline.
        needed = ([("extra", "needed_by_kept", "no_valid_test")], [])
        both = {"name": "both", "capabilities": ["core", "extra"], "argv": [sys.executable, "-c", "pass"]}
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}
        self.assertEqual(self.brief(self.decide(self.plan(checks=[*self.manifest["checks"], own, both]), self.MISSING)), needed)
        # By the baseline's own records: the scope evidence of an inspected check, and the modules a check loaded.
        plan = self.plan()
        inspected = {**self.MISSING, "scope_evidence": {"checks": [{
            "name": "core-contract", "status": "inspected", "test_nodes": [],
            "imports": [{"module": "extra", "paths": ["extra.py"], "conditional": False}]}]}}
        self.assertEqual(self.brief(untested.decide(plan, inspected)), needed)
        loaded = {**self.MISSING, "checks": [{"name": "core-contract", "runtime": {"modules": [
            {"name": "extra", "origin": str(self.root.resolve() / "extra.py"), "paths": []}]}}]}
        self.assertEqual(self.brief(untested.decide(plan, loaded)), needed)
        elsewhere = {**self.MISSING, "checks": [{"name": "core-contract", "runtime": {"modules": [
            {"name": "core", "origin": str(self.root.resolve() / "core.py"), "paths": []}]}}]}
        self.assertEqual(self.brief(untested.decide(plan, elsewhere)), ([], [("extra", "no_valid_test", "no_valid_test")]))
        # By reading the check's own files in the original's tree: its declared input imports extra.
        (self.root / "tests" / "test_core.py").write_text("from core import read\nimport extra\n")
        self.assertEqual(self.brief(self.decide(plan, self.MISSING)), needed)
        # extra's own check stays with nothing once extra is gone: it needs nothing of what stays.
        self.assertEqual([check["name"] for check in untested.check_needs(plan, self.MISSING, self.root)
                          if "extra.py" in check["files"]], ["core-contract"])

    def test_what_the_step_cannot_decide_it_keeps(self):
        # A check that stays of which nothing says what it needs (not inspected, no declared Python input, no
        # record of what it loaded; or a file of it that cannot be read): nobody knows whether it needs what
        # would go, so that is kept, and the record names the check.
        plan = self.plan()
        record = untested.decide(plan, self.MISSING)  # without the tree, core's check is such a check
        self.assertEqual((self.brief(record), record["undecided_checks"]),
                         (([("extra", "needed_by_kept", "no_valid_test")], []), ["core-contract"]))
        # Kept, and said apart: nothing was found that needs it, and nothing could be read. What something that
        # stays does need is not marked so, whatever else could not be read.
        self.assertIs(record["carried"][0]["undecided"], True)
        both = {"name": "both", "capabilities": ["core", "extra"], "argv": [sys.executable, "-c", "pass"]}
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}
        mixed = untested.decide(self.plan(checks=[*self.manifest["checks"], own, both]), self.MISSING)
        self.assertEqual((mixed["undecided_checks"], "undecided" in mixed["carried"][0]), (["both", "core-contract"], False))
        self.assertNotIn("undecided_checks", self.decide(plan, self.MISSING))
        (self.root / "tests" / "test_core.py").write_text("def broken(:\n")
        self.assertEqual(self.decide(plan, self.MISSING)["undecided_checks"], ["core-contract"])
        # And where the caller says that nothing may go (a plan a drop made unready): everything is kept.
        (self.root / "tests" / "test_core.py").write_text("from core import read\n")
        self.assertEqual(self.brief(self.decide(plan, self.MISSING, keep_all=True)),
                         ([("extra", "needed_by_kept", "no_valid_test")], []))

    # (A package.json stands above the scripts: without one they are no source of a Node project, and none is read.)
    WEB = {"package.json": '{"name": "web"}\n',
           "web/app.mjs": "import { helper } from './helper.mjs';\nexport const run = () => helper();\n",
           "web/helper.mjs": "export const helper = () => 1;\n",
           "web/unused.mjs": "export const unused = () => 2;\n",
           "tests/web.test.mjs": "import test from 'node:test';\nimport { run } from '../web/app.mjs';\ntest('runs', () => run());\n"}

    def web(self, files=None, check=None, package=True):
        """The fixture with three capabilities of JavaScript source (web imports helper; nothing imports
        unused) and one check of web that a Node test runner runs: no test nodes, no Python input, no
        record of what it loaded. ``package``: the tree declares a Node package (a package.json at its
        top), so its JavaScript files are read for what they import; without one they are scripts of a
        Python project, which nobody reads."""
        nodes = [{"id": name, "label": name.title(), "parent": "app", "paths": ["web/%s.mjs" % file]}
                 for name, file in (("web", "app"), ("helper", "helper"), ("unused", "unused"))]
        runs = {"name": "web-test", "capabilities": ["web"], "argv": ["node", "--test", "tests/web.test.mjs"], **(check or {})}
        # extra's own check declares what it reads, so that it is no check of which nothing is known.
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"],
               "inputs": ["tests/test_core.py"]}
        wanted = {name: body for name, body in {**self.WEB, **(files or {})}.items() if package or name != "package.json"}
        changed = {name: body for name, body in wanted.items()
                   if not (self.root / name).is_file() or (self.root / name).read_text() != body}
        return self.plan(files=changed or None, capabilities=[*self.manifest["capabilities"], *nodes],
                         checks=[*self.manifest["checks"], own, runs])

    GONE = {"leaf_coverage": {"missing": ["helper", "unused"], "why_missing": {
        "helper": ["no_behavioral_knockout_failure"], "unused": ["no_behavioral_knockout_failure"]}}}

    def test_what_a_check_and_a_file_of_another_language_need_is_read_too(self):
        # A check of another ecosystem's test runner has no test nodes, no Python input and no record of
        # what it loaded: nothing said what it needs, so every capability that would have gone beside it
        # was kept, undecided. The test file its command names is read for what it imports, and so is a
        # staying file: what they need is kept as needed, and what nothing needs is left out.
        plan = self.web()
        needs = {check["name"]: check for check in untested.check_needs(plan, self.GONE, self.root)}
        self.assertEqual((needs["web-test"]["files"], needs["web-test"]["unknown"]), ({"web/app.mjs"}, False))
        self.assertTrue(untested.check_needs(plan, self.GONE)[-1]["unknown"])  # without the tree nothing is read
        record = self.decide(plan, self.GONE)
        self.assertEqual(self.brief(record), ([("helper", "needed_by_kept", "no_valid_test")],
                                              [("unused", "no_valid_test", "no_valid_test")]))
        self.assertNotIn("undecided", record["carried"][0])  # needed: the staying web/app.mjs imports it
        self.assertNotIn("undecided_checks", record)
        self.assertNotIn("undecided_files", record)
        # An input the check declares is read as the file its command names is.
        declared = self.web(check={"argv": ["node", "--test"], "inputs": ["tests/web.test.mjs"]})
        self.assertFalse({check["name"]: check for check in untested.check_needs(declared, self.GONE, self.root)}
                         ["web-test"]["unknown"])
        # A check that names no file and declares none is as it was: unknown, and what would go is kept.
        blind = self.decide(self.web(check={"argv": ["node", "--test"]}), self.GONE)
        self.assertEqual((blind["undecided_checks"], [entry["capability"] for entry in blind["carried"] if entry.get("undecided")]),
                         (["web-test"], ["unused"]))

    def test_a_check_that_names_a_script_of_no_node_package_is_unknown_as_it_was(self):
        # A Python project with JavaScript for a browser and no package.json: its scripts are read by nobody,
        # so the test file a `node --test` check names says nothing of what the check needs. The check was
        # called known with no needs, and helper, which the test imports through web/app.mjs, was left out:
        # the check then failed on every candidate. It is unknown, as before such files were read at all,
        # and what would go beside it is kept.
        plan = self.web(package=False)
        needs = {check["name"]: check for check in untested.check_needs(plan, self.GONE, self.root)}
        self.assertEqual((needs["web-test"]["files"], needs["web-test"]["unknown"]), (set(), True))
        record = self.decide(plan, self.GONE)
        self.assertEqual(self.brief(record), ([("helper", "needed_by_kept", "no_valid_test"),
                                               ("unused", "needed_by_kept", "no_valid_test")], []))
        self.assertEqual((record["undecided_checks"], [entry["capability"] for entry in record["carried"] if entry.get("undecided")]),
                         (["web-test"], ["helper", "unused"]))
        # The same for a script the check declares as an input.
        declared = self.web(package=False, check={"argv": ["node", "--test"], "inputs": ["tests/web.test.mjs"]})
        self.assertTrue({check["name"]: check for check in untested.check_needs(declared, self.GONE, self.root)}
                        ["web-test"]["unknown"])

    def test_what_a_test_runners_configuration_loads_is_among_what_its_check_needs(self):
        # A test runner loads files that no word of its check names: its configuration, and the files that
        # one runs before the tests. A capability that only a setup file imports was left out beside a
        # check that was called known, and the check then failed on every candidate.
        setup = {"vitest.config.mjs": "export default { test: { setupFiles: ['./tests/setup.mjs'] } };\n",
                 "tests/setup.mjs": "import { unused } from '../web/unused.mjs';\n"}
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run", "tests/web.test.mjs"]

        def settled(files, argv=vitest, **check):
            plan = self.web(files=files, check={"argv": argv, **check})
            needs = {item["name"]: item for item in untested.check_needs(plan, self.GONE, self.root)}["web-test"]
            return needs["unknown"], needs["files"], self.brief(self.decide(plan, self.GONE))
        kept = [("helper", "needed_by_kept", "no_valid_test"), ("unused", "needed_by_kept", "no_valid_test")]
        # The setup file the configuration names is read: what it imports is needed, and known.
        self.assertEqual(settled(setup), (False, {"web/app.mjs", "web/unused.mjs"}, (kept, [])))
        self.assertEqual(settled(setup, [*vitest, "--config", "vitest.config.mjs"])[:2],
                         (False, {"web/app.mjs", "web/unused.mjs"}))
        # What the configuration imports itself is needed too.
        imports = {**setup, "vitest.config.mjs": "import { unused } from './web/unused.mjs';\nexport default {};\n",
                   "tests/setup.mjs": "export {};\n"}
        self.assertEqual(settled(imports)[:2], (False, {"web/app.mjs", "web/unused.mjs"}))
        # What cannot be placed makes the check unknown, and what would go beside it is kept: setup files that
        # are computed, the configurations of projects, a configuration somewhere else, a loader, and a file
        # the check's environment has node load.
        for files, argv, more in (
                ({**setup, "vitest.config.mjs": "const files = ['./tests/setup.mjs'];\nexport default { test: { setupFiles: files } };\n"}, vitest, {}),
                ({**setup, "vitest.config.mjs": "export default { test: { projects: ['packages/*'] } };\n"}, vitest, {}),
                ({**setup, "config/unit.mjs": "export default {};\n"}, [*vitest, "--config", "config/unit.mjs"], {}),
                (setup, ["node", "--loader", "ts-node/esm", "--test", "tests/web.test.mjs"], {}),
                (setup, ["node", "--test", "tests/web.test.mjs"], {"env": {"NODE_OPTIONS": "--import=./tests/setup.mjs"}})):
            unknown, _, brief = settled(files, argv, **more)
            self.assertEqual((unknown, brief), (True, (kept, [])), (argv, more))
        # A tree whose root holds no such configuration is as it was: known, and what nothing needs is left out.
        plain = {"vitest.config.mjs": "export default {};\n", "tests/setup.mjs": "export {};\n"}
        self.assertEqual(settled(plain), (False, {"web/app.mjs"}, ([kept[0]], [("unused", "no_valid_test", "no_valid_test")])))

    def test_a_check_is_known_only_when_every_word_of_it_that_names_the_tree_was_read(self):
        # One named test file does not say what a check runs when its command also names a directory or
        # loads a file by an option: a capability that only those need was left out, and the check then
        # failed on every candidate. Such a check stays unknown, unless what the option names is read too.
        more = {"tests/more/u.test.mjs": "import { unused } from '../../web/unused.mjs';\n",
                "tests/setup.mjs": "import { unused } from '../web/unused.mjs';\n"}

        def settled(argv):
            plan = self.web(files=more, check={"argv": argv})
            needs = {check["name"]: check for check in untested.check_needs(plan, self.GONE, self.root)}["web-test"]
            return needs["unknown"], self.brief(self.decide(plan, self.GONE))
        kept = [("helper", "needed_by_kept", "no_valid_test"), ("unused", "needed_by_kept", "no_valid_test")]
        # A directory beside the file, and a pattern of files: not read, so nothing is left out beside the check.
        self.assertEqual(settled(["node", "--test", "tests/web.test.mjs", "tests/more/"]), (True, (kept, [])))
        self.assertEqual(settled(["node", "--test", "tests/**/*.test.mjs"]), (True, (kept, [])))
        # The directory written with a step up and down again is the same directory.
        self.assertEqual(settled(["node", "--test", "tests/web.test.mjs", "tests/../tests/more/"]), (True, (kept, [])))
        # A file an option loads is read as one the command names: what it imports is needed, and known.
        self.assertEqual(settled(["node", "--import=./tests/setup.mjs", "--test", "tests/web.test.mjs"]), (False, (kept, [])))
        # Every file named: known, and what none of them needs is left out.
        self.assertEqual(settled(["node", "--test", "tests/web.test.mjs"]),
                         (False, ([kept[0]], [("unused", "no_valid_test", "no_valid_test")])))

    def test_a_staying_file_that_may_import_more_than_was_read_keeps_what_would_go(self):
        # A staying file with an import whose target is computed: which files it needs cannot be read, so
        # "nothing that stays needs this capability" is not known. It is kept, and said as not decided.
        computed = ("import { helper } from './helper.mjs';\n"
                    "export const run = async (name) => (await import('./' + name + '.mjs')).unused();\n")
        record = self.decide(self.web(files={"web/app.mjs": computed}), self.GONE)
        self.assertEqual(self.brief(record), ([("helper", "needed_by_kept", "no_valid_test"),
                                               ("unused", "needed_by_kept", "no_valid_test")], []))
        self.assertEqual(record["undecided_files"], ["web/app.mjs"])
        self.assertEqual([entry.get("undecided") for entry in record["carried"]], [None, True])
        # What such a file could import is source of its own ecosystem. A Python capability beside it is
        # decided as it would have been without the file: left out, as before.
        both = {"leaf_coverage": {"missing": ["extra", "unused"], "why_missing": {
            "extra": ["no_behavioral_knockout_failure"], "unused": ["no_behavioral_knockout_failure"]}}}
        record = self.decide(self.web(files={"web/app.mjs": computed}), both)
        self.assertEqual(self.brief(record), ([("helper", "needed_by_kept", "no_valid_test"),
                                               ("unused", "needed_by_kept", "no_valid_test")],
                                              [("extra", "no_valid_test", "no_valid_test")]))
        self.assertEqual(record["undecided_files"], ["web/app.mjs"])
        self.assertEqual([entry.get("undecided") for entry in record["carried"]], [None, True])

    def test_a_package_file_and_a_compiled_module_that_staying_code_imports_are_needed(self):
        # Two static needs that are no row of the plan's table of imports. Before, a drop left out the C
        # source of an extension that staying code imports, and the __init__.py of a package it imports through.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "pkg/__init__.py"]
        core = (self.root / "core.py").read_text()
        for title, files, paths in (
                ("from pkg import _fast", {"core.py": "from pkg import _fast\n" + core, "pkg/__init__.py": "",
                                           "pkg/_fast.c": "int fast(void) { return 1; }\n"}, ["pkg/_fast.c"]),
                ("from pkg._quick import fast", {"core.py": "from pkg._quick import fast\n" + core,
                                                 "pkg/_quick.cpp": "int fast() { return 1; }\n"}, ["pkg/_quick.cpp"])):
            with self.subTest(imports=title):
                next(node for node in nodes if node["id"] == "extra")["paths"] = paths
                plan = self.plan(files=files, capabilities=nodes)
                self.assertNotIn(paths[0], [path for found in plan["file_imports"].values() for path in found])
                record = self.decide(plan, self.MISSING)
                self.assertEqual((self.brief(record), record["carried"][0]["files"]),
                                 (([("extra", "needed_by_kept", "no_valid_test")], []), paths))
        # The __init__.py of a package that staying code imports a staying module through.
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "lib/sub.py"]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["lib/__init__.py"]
        plan = self.plan(files={"core.py": "from lib.sub import thing\n" + core, "lib/__init__.py": "READY = 1\n",
                                "lib/sub.py": "thing = 1\n"}, capabilities=nodes)
        self.assertEqual(plan["file_imports"].get("core.py"), ["lib/sub.py"])
        self.assertEqual(self.brief(self.decide(plan, self.MISSING)), ([("extra", "needed_by_kept", "no_valid_test")], []))
        # A source of compiled code that nothing imports goes, as before.
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py"]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["native/kernel.c"]
        plan = self.plan(files={"core.py": core, "native/kernel.c": "int k(void) { return 2; }\n"}, capabilities=nodes)
        self.assertEqual(self.brief(self.decide(plan, self.MISSING)), ([], [("extra", "no_valid_test", "no_valid_test")]))

    def test_what_a_capture_measured_as_needed_is_kept_instead_of_left_out(self):
        # The record after a capture showed that a check that stays fails without what the settle left out.
        nodes = [*self.manifest["capabilities"], {"id": "more", "label": "More", "description": "More.", "paths": ["more.py"]}]
        plan = self.plan(files={"more.py": "def more():\n    return 1\n"}, capabilities=nodes)
        coverage = {"leaf_coverage": {"missing": ["extra", "more"], "why_missing": {
            "extra": ["no_behavioral_knockout_failure"], "more": ["no_behavioral_knockout_failure"]}}}
        record = self.decide(plan, coverage)
        self.assertEqual([entry["capability"] for entry in record["dropped"]], ["extra", "more"])
        kept = untested.keep_for_checks(record, {"extra"}, plan)
        self.assertEqual(self.brief(kept), ([("extra", "needed_by_kept", "no_valid_test")], [("more", "no_valid_test", "no_valid_test")]))
        self.assertEqual((kept["carried"][0]["files"], kept["carried"][0]["group"], kept["kept_for_checks"]),
                         (["extra.py"], "no_valid_test", ["extra"]))
        self.assertEqual([entry["capability"] for entry in record["dropped"]], ["extra", "more"])  # not changed
        # What it yields is a manifest and a selection the planner takes: extra carried, more left out.
        manifest, excluded = untested.apply(kept, self.manifest | {"capabilities": nodes}, [])
        self.assertEqual((manifest["carry"], excluded, [(entry["capability"], entry["reason"], entry["cause"])
                                                        for entry in manifest["carried_capabilities"]]),
                         (["extra.py"], ["more"], [("extra", "needed_by_kept", "no_valid_test")]))
        self.assertIs(untested.keep_for_checks(record, {"core"}, plan), record)  # nothing of it was left out
        # A capability whose files would pass the bound of the kept files' list stays an author's.
        with patch.object(capabilities, "MAX_CARRIED", 0):
            bound = untested.keep_for_checks(record, {"extra"}, plan)
        self.assertEqual((bound["carried"], bound["left"]), ([], [{"capability": "extra", "why": "carry_limit"}]))

    def test_what_a_capture_keeps_of_a_capability_that_shares_a_file_with_written_code_can_be_planned(self):
        # extra shares shared.py with core, which an author writes. Left out, extra takes its own file alone
        # (shared.py stays core's). Kept after all for a check that stays, its entry held that one file and no
        # ``shared``: the capability was declared carried, the manifest's validation (a declared capability is
        # kept whole) refused it, and every later plan of the job raised.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "shared.py"]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["extra.py", "shared.py"]
        plan = self.plan(files={"shared.py": "def norm(key):\n    return key\n"}, capabilities=nodes)
        record = self.decide(plan, self.MISSING)
        self.assertEqual([(entry["capability"], entry["paths"]) for entry in record["dropped"]], [("extra", ["extra.py"])])
        manifest, excluded = untested.apply(record, plan["manifest"], [])
        without = capabilities.plan_capabilities(self.root, manifest, excluded=excluded)  # the job's plan after the settle
        kept = untested.keep_for_checks(record, {"extra"}, without)
        self.assertEqual(kept["carried"], [{"capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test",
                                            "group": "no_valid_test", "files": ["extra.py"], "shared": ["shared.py"]}])
        manifest, excluded = untested.apply(kept, plan["manifest"], [])
        self.assertEqual((manifest["carry"], manifest.get("carried_capabilities"), excluded), (["extra.py"], [], []))  # not declared
        again = capabilities.plan_capabilities(self.root, manifest, excluded=excluded)  # before: ValueError
        self.assertEqual((capabilities.carried_paths(again), "extra" in again["selection"]["kept"],
                          sorted(capabilities.wholly_carried(again))), (["extra.py"], True, []))
        # As the settle itself keeps such a capability (decide): the same entry but for the reason.
        direct = self.decide(self.plan("keep", capabilities=nodes), self.MISSING)["carried"][0]
        self.assertEqual((direct["files"], direct["shared"]), (["extra.py"], ["shared.py"]))

    def audit(self, plan):
        """The readiness audit of ``plan`` in brief: its status, its issues, and the leaves by their state."""
        from nanolize.execution_readiness import audit_execution_readiness
        found = audit_execution_readiness(self.root, plan)
        return (found["status"], [(issue["code"], issue.get("capabilities")) for issue in found["issues"]],
                {key.split("_")[0]: found["coverage"][key + "_source_leaves"] for key in ("covered", "uncovered", "exempted")})

    def settled(self, plan, baseline=None, **more):
        """The plan a job makes once it has settled ``plan`` (its record applied), and that record."""
        record = self.decide(plan, baseline or {}, **more)
        manifest, excluded = untested.apply(record, plan["manifest"], [])
        return capabilities.plan_capabilities(self.root, manifest, excluded=excluded), record

    def test_what_the_job_keeps_whole_is_no_leaf_that_still_needs_a_check(self):
        # extra has no check at all, as code has that no check of this machine can enter (it is compiled for
        # another architecture). Before: the plan the job made once it had kept extra was audited as the
        # reviewed one: blocked for selected_leaf_checks_missing (extra). The baseline captured for that plan
        # was no usable oracle for it (no_behavior_contract), and the contract was sealed on that baseline.
        missing = ("blocked", [("selected_leaf_checks_missing", ["extra"])],
                   {"covered": ["core"], "uncovered": ["extra"], "exempted": []})
        unchecked = self.plan("keep", checks=self.manifest["checks"])
        self.assertEqual((self.audit(unchecked), untested.kept_whole(unchecked)), (missing, set()))
        plan, record = self.settled(unchecked)
        self.assertEqual(self.brief(record), ([("extra", "no_valid_test", "no_valid_test")], []))
        self.assertEqual(untested.kept_whole(plan), {"extra"})
        # Exempted, never covered: nobody writes it, and nothing was shown of it.
        self.assertEqual(self.audit(plan), ("ready", [], {"covered": ["core"], "uncovered": [], "exempted": ["extra"]}))
        # The same under drop where the capability is kept because no selection leaves it out
        # (as the leaf of the run that showed this was: what the required code declares it depends on).
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["required"] = True
        plan, record = self.settled(self.plan(checks=self.manifest["checks"], capabilities=nodes))
        self.assertEqual((self.brief(record), self.audit(plan)[0], untested.kept_whole(plan)),
                         (([("extra", "no_valid_test", "no_valid_test")], []), "ready", {"extra"}))
        # And where it stays because a check that stays was measured to need it (keep_for_checks).
        dropping = self.plan(checks=self.manifest["checks"])
        left_out, record = self.settled(dropping)
        self.assertEqual((self.brief(record)[0], self.audit(left_out)[0]), ([], "ready"))  # left out: no leaf of the plan
        manifest, excluded = untested.apply(untested.keep_for_checks(record, {"extra"}, left_out), dropping["manifest"], [])
        kept = capabilities.plan_capabilities(self.root, manifest, excluded=excluded)
        self.assertEqual((self.audit(kept)[0], untested.kept_whole(kept)), ("ready", {"extra"}))
        # A capability its HOST declared carried for want of a test is as it was: it was there to be reviewed,
        # and the audit of the review asks a check of it (or the reason needed_by_scope, where the scope needs it).
        hosted = self.plan(checks=self.manifest["checks"], carry=["extra.py"],
                           carried_capabilities=[{"capability": "extra", "reason": "no_valid_test"}])
        self.assertEqual((self.audit(hosted), untested.kept_whole(hosted)), (missing, set()))
        # One the job kept in part (a file of it is also a file of code an author writes) is not declared,
        # and an author still writes that file: it still needs its check.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "shared.py"]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["extra.py", "shared.py"]
        plan, record = self.settled(self.plan("keep", files={"shared.py": "def norm(key):\n    return key\n"},
                                              capabilities=nodes, checks=self.manifest["checks"]))
        self.assertEqual((record["carried"][0]["shared"], untested.kept_whole(plan), self.audit(plan)[:2]),
                         (["shared.py"], set(), missing[:2]))
        # The files and the selection decide, as for a capability kept for the scope: one a file of which an
        # author would write, or that the selection leaves out, is none, whatever the manifest declares.
        plan, _ = self.settled(unchecked)
        self.assertEqual(untested.kept_whole({**plan, "manifest": {**plan["manifest"], "carry": []}}), set())
        self.assertEqual(untested.kept_whole({**plan, "selection": {**plan["selection"], "kept": ["app", "core"]}}), set())
        # A plan of a job that settled nothing names no such capability: its audit is what it was.
        self.assertEqual(untested.kept_whole(self.plan()), set())
        # The document of the job's tools says the three cases as they were just asked.
        from pathlib import Path
        self.assertIn(
            "In the plan the job then has, a capability it keeps whole is no selected leaf that lacks a check (the "
            "readiness audit lists it under `exempted_source_leaves`, never as covered), so a kept leaf that no check maps "
            "does not leave the capture after the settle without a usable oracle; one its host declared carried, and one "
            "kept only in part, still want their check.",
            (Path(__file__).resolve().parents[1] / "docs" / "job-tools.md").read_text(encoding="utf-8"))

    def test_what_stays_an_authors_counts_as_something_to_rewrite_and_the_bound_is_the_planners(self):
        # Before: a job whose only author-written capabilities were ones the record lists under ``left`` (the
        # policy would keep them, and their files would pass the bound of the kept files' list) stopped with
        # "nothing is left to rewrite", though an author writes them.
        plan = self.plan("keep")
        both = {"leaf_coverage": {"missing": ["core", "extra"], "why_missing": {
            "core": ["no_behavioral_knockout_failure"], "extra": ["no_behavioral_knockout_failure"]}}}
        self.assertTrue(self.decide(plan, both)["nothing_left"])  # every capability kept: nothing to rewrite
        core = next(node for node in plan["capabilities"] if node["id"] == "core")["files"]
        with patch.object(capabilities, "MAX_CARRIED", len(core)):  # room for core's files and no more
            record = self.decide(plan, both)
        self.assertEqual(([entry["capability"] for entry in record["carried"]], record["left"], record["nothing_left"]),
                         (["core"], [{"capability": "extra", "why": "carry_limit"}], False))
        # The bound of the kept files' list is the planner's, which counts the manifest's whole list, also a
        # file its selection left out with its capability. Before: decide counted without it, kept one file
        # more than the planner takes, and the plan with the record was refused.
        nodes = [*self.manifest["capabilities"], {"id": "more", "label": "More", "description": "More.", "paths": ["more.py"]}]
        (self.root / "more.py").write_text("def more():\n    return 1\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "More")
        manifest = {**self.manifest, "capabilities": nodes, "carry": ["more.py"], "untested_capabilities": "keep",
                    "checks": [*self.manifest["checks"], {"name": "extra-own", "capabilities": ["extra"],
                                                          "argv": [sys.executable, "-c", "pass"]}]}
        plan = capabilities.plan_capabilities(self.root, manifest, excluded=["more"])
        self.assertEqual((capabilities.carried_paths(plan), plan["manifest"]["carry"]), ([], ["more.py"]))
        with patch.object(capabilities, "MAX_CARRIED", 1):
            # extra stays an author's (nothing kept, nothing left out: no record). Before: kept, one file too many.
            self.assertIsNone(self.decide(plan, self.MISSING))
        with patch.object(capabilities, "MAX_CARRIED", 2):
            self.assertEqual([entry["files"] for entry in self.decide(plan, self.MISSING)["carried"]], [["extra.py"]])

    def test_a_declared_dependency_of_staying_code_keeps_it_too_and_what_only_each_other_needs_goes(self):
        # A capability that stays depends on it by the manifest's own declaration: kept, as for an import.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["depends_on"] = []
        nodes.append({"id": "more", "label": "More", "parent": "app", "paths": ["more.py"], "depends_on": ["extra"]})
        checks = [*self.manifest["checks"], {"name": "more-own", "capabilities": ["more"], "argv": [sys.executable, "-c", "pass"]},
                  {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-c", "pass"]}]
        depending = self.plan(files={"more.py": "VALUE = 1\n"}, capabilities=nodes, checks=checks)
        self.assertEqual(self.brief(self.decide(depending, self.MISSING)), ([("extra", "needed_by_kept", "no_valid_test")], []))
        # Two that cannot be verified, one of which needs the other: both go, since nothing that stays needs them.
        both = {"leaf_coverage": {"missing": ["extra", "more"], "why_missing": {}}}
        self.assertEqual(self.brief(self.decide(depending, both)),
                         ([], [("extra", "no_valid_test", "no_valid_test"), ("more", "no_valid_test", "no_valid_test")]))
        # A plan without the table of imports cannot say what staying code needs: nothing is left out by it.
        self.assertEqual(self.brief(self.decide({key: value for key, value in self.plan().items() if key != "file_imports"},
                                                    self.MISSING)), ([("extra", "no_valid_test", "no_valid_test")], []))

    def test_a_required_capability_and_one_its_owner_keeps_a_file_of_are_kept_not_left_out(self):
        # No selection leaves a required capability out, and a path under the owner's carry is never dropped.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["required"] = True
        self.assertEqual(self.brief(self.decide(self.plan(capabilities=nodes), self.MISSING)),
                         ([("extra", "no_valid_test", "no_valid_test")], []))
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["extra.py", "more"]
        partly = self.plan(files={"more/part.py": "PART = 1\n"}, capabilities=nodes, carry=["more/part.py"])
        record = self.decide(partly, self.MISSING)
        self.assertEqual((self.brief(record), record["carried"][0]["files"]),
                         (([("extra", "no_valid_test", "no_valid_test")], []), ["extra.py", "more/part.py"]))

    def test_a_file_that_a_capability_an_author_writes_also_owns_stays_that_capabilitys(self):
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["extra.py", "shared.py"]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "shared.py"]
        shared = {"shared.py": "TABLE = {}\n"}
        # Kept: the file of its own is carried, the shared one stays core's to write, and the capability
        # cannot be declared in the manifest (a declared capability is carried whole): the record holds it.
        record = self.decide(self.plan("keep", files=shared, capabilities=nodes), self.MISSING)
        self.assertEqual(record["carried"], [{"capability": "extra", "reason": "no_valid_test", "group": "no_valid_test",
                                              "files": ["extra.py"], "shared": ["shared.py"]}])
        manifest, _ = untested.apply(record, self.plan("keep", capabilities=nodes)["manifest"], [])
        self.assertEqual((manifest["carry"], manifest.get("carried_capabilities")), (["extra.py"], []))
        kept = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(freeze.untested_capabilities(kept, self.MISSING, record)["carried"], ["extra"])
        # Left out: the shared file stays (core owns it), and only the file of its own is gone.
        record = self.decide(self.plan("drop", capabilities=nodes), self.MISSING)
        self.assertEqual([(entry["capability"], entry["files"], entry["paths"]) for entry in record["dropped"]],
                         [("extra", 1, ["extra.py"])])
        # A capability every file of which is shared has nothing to keep: it stays an author's, and is said so.
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["shared.py"]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "shared.py"]
        self.assertIsNone(self.decide(self.plan("keep", capabilities=nodes), self.MISSING))

    def test_the_record_says_how_much_of_the_selection_it_settles_and_whether_anything_is_left(self):
        record = self.decide(self.plan(), self.MISSING)
        self.assertEqual((record["selected_tokens"], record["unverified_tokens"], record["nothing_left"]), (332, 309, False))
        everything = {"leaf_coverage": {"missing": ["core", "extra"], "why_missing": {}}}
        record = self.decide(self.plan("keep"), everything)
        self.assertEqual((self.brief(record)[0], record["nothing_left"]),
                         ([("core", "no_valid_test", "no_valid_test"), ("extra", "no_valid_test", "no_valid_test")], True))
        # Under drop the required core is kept and extra goes: nothing is left for an author either.
        self.assertTrue(self.decide(self.plan(), everything)["nothing_left"])
        # A job without a record plans as it always did.
        self.assertEqual(untested.apply(None, self.manifest, ["extra"]), (self.manifest, ["extra"]))
        self.assertEqual(untested.applied({}, self.manifest, []), (self.manifest, []))


class PerformanceEditionTests(unittest.TestCase):
    """What a job left out after its performance contract was written leaves that contract
    (performance.for_edition). Before, the contract kept the benchmarks and claims of such a capability:
    every comparison measured them on a candidate that has not the code, a criterion failed, and an author
    was asked for a performance repair of a capability that is not in the edition."""

    def contract(self, scope=None, claims=None):
        from nanolize import performance
        import tempfile
        from pathlib import Path
        tree = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = []
        for leaf, criterion in (("core", True), ("extra", True), ("extra", False)):
            path = f"tests/nanolize_contracts/{leaf}/bench_{len(files)}.py"
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            (tree / path).write_text("def bench_it():\n    pass\n")
            check = performance.benchmark_check({"timeout": 60}, [sys.executable, "-B"], f"performance-{leaf}-{len(files)}", leaf, path)
            files.append({"path": path, "kind": "time", "capability": leaf, "check": check, "cases": [{
                "function": "bench_it", "measures": "It.", "criterion": criterion, "calls": 3, "original_seconds": 0.001,
                **({} if criterion else {"reason": "too_noisy"}), **({"claim": "claim-" + leaf} if claims else {})}]})
        return performance.build_contract(tree, {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}, "0" * 40,
                                          {"kind": "local", "node": {}}, files, {"more": "designer_declined"}, 1.5,
                                          scope=scope, claims=claims)

    def test_the_files_the_leaf_and_the_counts_of_a_capability_that_left_are_taken_out_and_said(self):
        from nanolize import performance
        contract = self.contract()
        self.assertEqual((contract["summary"]["benchmarks"], contract["summary"]["criteria"], sorted(contract["leaves"])),
                         (3, 2, ["core", "extra", "more"]))
        self.assertIs(performance.for_edition(contract, ["core", "extra", "more"]), contract)  # nothing left: as it was
        edition = performance.for_edition(contract, ["core", "more"])
        self.assertEqual([(item["capability"], [case["id"] for case in item["cases"]]) for item in edition["files"]],
                         [("core", ["perf-1"])])  # the case that stays keeps its id
        self.assertEqual(edition["not_in_edition"], {"capabilities": ["extra"], "files": 2, "benchmarks": 2, "criteria": 1})
        self.assertEqual((sorted(edition["leaves"]), edition["summary"]), (["core", "more"], {
            **contract["summary"], "benchmarks": 1, "criteria": 1, "not_criteria": {}, "leaves": 2, "leaves_without_criteria": 1}))
        self.assertEqual(performance._checked(edition), edition)
        self.assertIs(performance.for_edition(edition, ["core", "more"]), edition)  # applied twice: nothing more
        self.assertEqual(len(contract["files"]), 3)  # the argument is not changed
        # Every criterion of what is left belongs to a capability of the edition.
        self.assertEqual({item["capability"] for item in edition["files"] for case in item["cases"] if case["criterion"]}, {"core"})

    def test_a_claim_of_a_capability_that_left_reads_not_measured_as_one_its_user_deselected(self):
        from nanolize import performance
        claims = [{"id": "claim-core", "source": "README", "kind": "time", "measures": "Reads fast.", "capability": "core"},
                  {"id": "claim-extra", "source": "README", "kind": "time", "measures": "Exports fast.", "capability": "extra"}]
        contract = self.contract("declared", claims)
        self.assertEqual([(claim["id"], claim["status"], claim.get("benchmarks")) for claim in contract["claims"]],
                         [("claim-core", "measured", ["perf-1"]), ("claim-extra", "measured", ["perf-2", "perf-3"])])
        edition = performance.for_edition(contract, ["core"])
        self.assertEqual([(claim["id"], claim["status"], claim.get("reason"), claim.get("benchmarks")) for claim in edition["claims"]],
                         [("claim-core", "measured", None, ["perf-1"]),
                          ("claim-extra", "not_measured", "capability_not_selected", None)])
        self.assertEqual((edition["not_in_edition"]["claims"], edition["summary"]["claims"], edition["summary"]["claims_measured"]),
                         (["claim-extra"], 2, 1))
        self.assertEqual(performance._checked(edition), edition)
        rows = performance.claim_results(edition, [])
        self.assertEqual([(row["id"], row["status"], row.get("reason")) for row in rows],
                         [("claim-core", "measured", None), ("claim-extra", "not_measured", "capability_not_selected")])


class DraftFilesTests(unittest.TestCase):
    """A pair's main job leaves out the draft's files for what it kept or left out since the review."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.job, self.drafts = Path(directory.name) / "job", Path(directory.name) / "job" / "authoring"
        (self.drafts / "pkg").mkdir(parents=True)

    def write(self, **files):
        for name, body in files.items():
            (self.drafts / name).parent.mkdir(parents=True, exist_ok=True)
            (self.drafts / name).write_text(body)

    def settle(self, carried=(), dropped=()):
        (self.job / untested.RECORD).write_text(json.dumps({
            "schema_version": 1, "policy": "drop",
            "carried": [{"capability": name, "reason": "no_valid_test", "group": "no_valid_test", "files": files}
                        for name, files in carried],
            "dropped": [{"capability": name, "reason": "no_valid_test", "group": "no_valid_test", "files": len(paths),
                         "tokens": 1, "paths": paths} for name, paths in dropped]}))

    def test_files_at_kept_and_dropped_paths_and_those_the_author_declared_for_them_are_removed(self):
        from nanolize import rewrite
        from nanolize.job_tools import authoring
        self.write(**{"core.py": "x", "kept.py": "draft of kept", "gone.py": "draft of gone", "pkg/kept_impl.py": "moved",
                      "pkg/gone_impl.py": "moved", "pkg/shared.py": "both", "notes.txt": "n",
                      rewrite.REPORT_MAPPING: json.dumps({"schema_version": 1, "capabilities": {
                          "core": ["core.py", "pkg/shared.py"], "kept": ["kept.py", "pkg/kept_impl.py", "pkg/shared.py"],
                          "gone": ["gone.py", "pkg/gone_impl.py", "../outside.py"]}})})
        self.assertEqual(authoring.leave_out_settled(self.job, self.drafts), [])  # a job that settled nothing
        self.settle(carried=[("kept", ["kept.py"])], dropped=[("gone", ["gone.py"])])
        removed = authoring.leave_out_settled(self.job, self.drafts)
        # By path, and by the author's own declaration where the code was moved; a file it shares with a
        # capability that stays is that capability's.
        self.assertEqual(removed, ["gone.py", "kept.py", "pkg/gone_impl.py", "pkg/kept_impl.py"])
        self.assertEqual(sorted(path.relative_to(self.drafts).as_posix() for path in self.drafts.rglob("*") if path.is_file()),
                         ["core.py", rewrite.REPORT_MAPPING, "notes.txt", "pkg/shared.py"])
        # The mapping names no file the candidate has not: the kept capability is its kept files, the dropped one is gone.
        self.assertEqual(json.loads((self.drafts / rewrite.REPORT_MAPPING).read_text())["capabilities"],
                         {"core": ["core.py", "pkg/shared.py"], "kept": ["kept.py"]})

    def test_without_a_declaration_the_paths_alone_decide(self):
        from nanolize.job_tools import authoring
        self.write(**{"core.py": "x", "kept.py": "draft", "other.py": "y"})
        self.settle(carried=[("kept", ["kept.py"])], dropped=[("gone", ["gone.py"])])
        self.assertEqual(authoring.leave_out_settled(self.job, self.drafts), ["kept.py"])
        self.assertEqual(sorted(path.name for path in self.drafts.iterdir() if path.is_file()), ["core.py", "other.py"])


if __name__ == "__main__":
    unittest.main()
