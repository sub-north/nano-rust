# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence of the current code (implementation plan S1; controller-tools-design.md 5).

In a controller job ledger.current reads the newest evidence of the code the job holds: observed on
the current candidate, or on another candidate whose files, contract, revisions and check
environment are the same (ledger.same_code). Of a comparison only a full one counts, of a run of the
owner's delivery checks only one that ran every one of them: a screen, a partial run or a timing run
never stands in for them. Acceptance, delivery, the advice and the author's feedback read it. A
fixed job reads ledger.latest, as before."""
import json
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
import test_job_tools as tools
import test_next_candidates as candidates
import test_next_evidence as evidence
from nanolize import controller_memory
from nanolize.job_tools import Context, acceptance, authoring, invoke, ledger, read_state
from nanolize.strategies import advice

KINDS = ("checks", "verification", "installation")
COMPARISON = acceptance.COMPARISON
# A second retained check that every body passes and a repair of the first check does not screen, so naming the
# first one is a screen (test_next_advice's third check).
IMPORTS = {"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"], "capabilities": ["app"],
           "compare": "exit"}
GATES = [{"name": "gate-" + str(number), "argv": [sys.executable, "-c", "pass"]} for number in (1, 2)]
BINDING = {"candidate": "candidate-1", "commit": "a" * 40, "tree_sha256": "b" * 64, "contract": "initial",
           "owner_revision": "initial", "environment_revision": 0, "original_environment_revision": 0,
           "content_sha256": "c" * 64, "environment": "d" * 64}


class SameCodeTests(unittest.TestCase):
    def test_only_the_candidates_identity_may_differ_and_the_content_must_be_known(self):
        restored = {**BINDING, "candidate": "candidate-3", "commit": "e" * 40, "tree_sha256": "f" * 64}
        self.assertTrue(ledger.same_code(BINDING, BINDING))
        self.assertTrue(ledger.same_code(BINDING, restored))
        for key, value in (("contract", "contract-5"), ("owner_revision", "authorization-2"), ("environment_revision", 1),
                           ("original_environment_revision", 1), ("environment", "0" * 64), ("content_sha256", "9" * 64)):
            self.assertFalse(ledger.same_code(BINDING, {**restored, key: value}), key)
            self.assertFalse(ledger.same_code(BINDING, {**BINDING, key: value}), key)
        unknown = {**BINDING, "content_sha256": None}
        self.assertTrue(ledger.same_code(unknown, unknown))  # an equal binding is the same code
        self.assertFalse(ledger.same_code(unknown, {**restored, "content_sha256": None}))
        self.assertFalse(ledger.same_code({**BINDING, "content_sha256": ""}, {**restored, "content_sha256": ""}))
        self.assertFalse(ledger.same_code(None, restored))
        self.assertFalse(ledger.same_code(BINDING, None))
        # A fixed job binds no content: only an equal binding is the same code.
        bound = {key: BINDING[key] for key in ("candidate", "commit", "tree_sha256", "contract", "owner_revision",
                                               "environment_revision")}
        self.assertFalse(ledger.same_code(bound, {**bound, "candidate": "candidate-3", "commit": "e" * 40}))


class ControllerEvidenceTests(candidates.NextJob, unittest.TestCase):
    """A controller job whose author is test_next_candidates' offline RUNNER, one tool call at a time."""

    def newest(self, kind):
        state = self.job_state()
        return [(entry or {}).get("id") for entry, _ in (ledger.latest(state, kind), ledger.current(state, kind))]

    def test_a_restored_candidate_with_the_same_files_is_delivered_on_the_comparison_of_those_files(self):
        self.start(max_attempts=3)
        first = self.candidate()
        compared = self.call("compare_behavior")
        self.assertEqual(compared["outcome"], "checks_passed")
        self.candidate("bad util")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the passing files")
        self.assertEqual(restored["candidate_id"], "candidate-3")
        state = self.job_state()
        observed = next(op["binding"] for op in state.history if op["tool"] == "compare_behavior")
        now = ledger.binding(state)
        self.assertEqual((now["content_sha256"], now["candidate"]), (observed["content_sha256"], "candidate-3"))
        self.assertNotEqual(now["commit"], observed["commit"])
        # Nothing is bound to the new candidate; the comparison of its files is its evidence.
        self.assertEqual(ledger.latest(state, "verification"), (None, None))
        entry, report = ledger.current(state, "verification")
        self.assertEqual((entry["id"], entry["candidate"], report["status"]), (compared["artifact"], first, "checks_passed"))
        # The advice delivers it at once, without comparing the same files again.
        self.assertEqual(advice.advise(state)["next"]["action"], "deliver")
        self.assertEqual(advice.step(state).tool, "select_candidate")
        behavior = self.call("evaluate_acceptance", profile="behavior")
        self.assertEqual((behavior["outcome"], behavior["gaps"]), ("passed", []))
        self.assertEqual(self.call("select_candidate", candidate_id="candidate-3", reason="The passing files")["outcome"],
                         "selected")
        delivered = self.call("deliver", reason="Its files passed the full comparison")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("completed_with_gaps", ["installation_not_passed"]))
        self.assertEqual(delivered["reused_evidence"], {"verification": {"artifact": compared["artifact"], "candidate": first}})
        history = [op["tool"] for op in self.job_state().history]
        self.assertNotIn("compare_behavior", history[history.index("restore_candidate"):])
        # The delivery record says which candidate the comparison was observed on; the report site is made
        # for the delivered commit, and the comparison stays as it was observed.
        record = ledger.latest(self.job_state(), "delivery")[1]
        self.assertEqual(record["result"]["reused_evidence"], delivered["reused_evidence"])
        public = candidates.read(self.job_dir / "public.json")["result"]
        self.assertEqual((public["candidate"], public["report_site"]["status"], public["reused_evidence"]),
                         ("candidate-3", "generated", delivered["reused_evidence"]))
        kept = candidates.read(self.job_dir / "artifacts" / (compared["artifact"] + ".json"))
        self.assertEqual(kept["candidate_git_head"], observed["commit"])

    def test_a_screen_after_a_full_comparison_reopens_nothing_and_a_screen_alone_is_no_comparison(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=3)
        self.candidate()
        full = self.call("compare_behavior")
        screen = self.call("compare_behavior", check_names=["check-1"])
        self.assertEqual((full["scope"], full["outcome"], screen["scope"]), ("full", "checks_passed", "targeted"))
        self.assertEqual(self.newest("verification"), [screen["artifact"], full["artifact"]])
        behavior = self.call("evaluate_acceptance", profile="behavior")
        self.assertEqual((behavior["outcome"], behavior["gaps"]), ("passed", []))
        self.assertEqual(advice.advise(self.job_state())["next"]["action"], "deliver")  # no comparison again
        # A candidate whose code only a screen observed has no comparison to deliver on.
        self.candidate("good util")
        self.assertEqual(self.call("compare_behavior", check_names=["check-1"])["scope"], "targeted")
        refused = self.call("evaluate_acceptance", profile="behavior")
        self.assertEqual((refused["details"][COMPARISON]["reason"], refused["details"][COMPARISON]["failed"]),
                         ("not_compared", False))
        blocked = self.call("deliver", reason="Only screened")
        self.assertEqual((blocked["outcome"], blocked["reason"]), ("blocked", acceptance.UNDELIVERABLE["not_compared"]))
        self.assertIn("targeted comparison is a screen and never counts", blocked["reason"])
        self.assertFalse(ledger.head(self.progress())["delivered"])
        # The clear screen is followed by a full comparison, as plugin's pipeline follows one.
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual((advised["action"], advised["missing"], advised["screen"]), ("verify", ["verification"], None))

    def test_a_partial_run_and_a_timing_run_leave_the_owner_checks_evidence_alone(self):
        self.start(max_attempts=3, candidate_checks=GATES)
        self.candidate()
        # Since S7 a controller job's run_checks without check_names runs the owner's delivery checks alone: no
        # behavior check (scope targeted), every delivery check, so it is the evidence acceptance reads.
        complete = self.call("run_checks")
        partial = self.call("run_checks", check_names=["candidate-check-1"])
        timed = self.call("run_benchmark", check_names=["check-1"])
        self.assertEqual((complete["scope"], partial["scope"], timed["scope"]), ("targeted", "targeted", "targeted"))
        self.assertEqual(complete["checks"], len(GATES))
        self.assertEqual(self.newest("checks"), [timed["artifact"], complete["artifact"]])
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        behavior = self.call("evaluate_acceptance", profile="behavior")
        self.assertEqual((behavior["outcome"], behavior["gaps"]), ("passed", []))
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual(advised["action"], "deliver")  # no run of the owner's checks again

    def test_another_contract_or_environment_revision_is_no_evidence_for_the_same_files(self):
        self.start(max_attempts=3, prepare_checks=[{"name": "setup", "argv": [sys.executable, "-c", "pass"]}])
        first = self.candidate()
        compared = self.call("compare_behavior")
        self.assertEqual(self.newest("verification"), [compared["artifact"]] * 2)
        # The candidate's environment prepared again: the same files, another environment revision.
        self.assertEqual(self.call("prepare_environment", target="candidate")["outcome"], "passed")
        self.assertEqual(self.newest("verification"), [None, None])
        self.assertEqual(self.call("evaluate_acceptance", profile="behavior")["details"][COMPARISON]["reason"],
                         "not_compared")
        # The same checks saved again as another contract, and the same files restored under it.
        self.assertEqual(self.call("save_contract", reason="The same checks again")["outcome"], "saved")
        self.call("restore_candidate", candidate_id=first, reason="The same files under the new contract")
        state = self.job_state()
        self.assertEqual(ledger.binding(state)["content_sha256"],
                         next(op["binding"]["content_sha256"] for op in state.history if op["tool"] == "compare_behavior"))
        self.assertEqual(ledger.current(state, "verification"), (None, None))

    def test_the_issue_handoff_reads_the_verdicts_of_the_current_code(self):
        # Decision 75: an issue's status follows the code, as acceptance and the advice read evidence (ledger.same_code
        # while evidence_reuse is on): a candidate with compared files holds their verdicts, also one observed before
        # the check first failed. By candidate id it said awaiting_retest for every restore.
        self.start(max_attempts=5, prepare_checks=[{"name": "setup", "argv": [sys.executable, "-c", "pass"]}])
        first = self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")  # check-1 passes: no issue yet
        failing = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")  # check-1 fails: an issue

        def statuses(config=None):
            views = controller_memory.feedback(config or self.config, self.job_state(), controller=True)
            return {issue["current_obligation_id"]: issue["status"] for issue in views["handoff"]["issues"]}
        self.assertEqual(statuses(), {"check-1": "unresolved"})
        self.call("restore_candidate", candidate_id=first, reason="Back to the passing files")
        state = self.job_state()
        self.assertEqual(ledger.current(state, "verification")[0]["candidate"], first)
        self.assertEqual(advice.advise(state)["next"]["action"], "deliver")
        self.assertEqual(statuses(), {"check-1": "verified_resolved"})  # its pass came before the issue
        self.call("restore_candidate", candidate_id=failing, reason="Back to the failing files")
        self.assertEqual(ledger.current(self.job_state(), "verification")[0]["candidate"], failing)
        self.assertEqual(statuses(), {"check-1": "unresolved"})
        # Without evidence reuse only the current candidate's own observations count, as acceptance reads them.
        strict = {**self.config, "strategy": {**self.config["strategy"], "evidence_reuse": False}}
        self.assertEqual(statuses(strict), {"check-1": "awaiting_retest"})
        # Another environment revision of the same files is no observation of this code either.
        self.call("restore_candidate", candidate_id=first, reason="The passing files once more")
        self.assertEqual(statuses(), {"check-1": "verified_resolved"})
        self.assertEqual(self.call("prepare_environment", target="candidate")["outcome"], "passed")
        self.assertEqual(self.call("evaluate_acceptance", profile="behavior")["details"][COMPARISON]["reason"],
                         "not_compared")
        self.assertEqual(statuses(), {"check-1": "awaiting_retest"})

    def test_a_screen_that_found_failures_is_still_what_a_repair_is_decided_on_and_told(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=5)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.call("run_agent", role="repair", instructions="bad util")  # other files, the same failure
        self.call("save_candidate", reason="A repair that did not repair")
        advised = advice.advise(self.job_state())["next"]
        self.assertEqual((advised["action"], advised["screen"]), ("verify", ["check-1"]))
        screen = self.call("compare_behavior", check_names=advised["screen"])
        self.assertEqual((screen["scope"], screen["outcome"]), ("targeted", "regressed"))
        # No full comparison of these files exists: the screen decides the next repair, as plugin's pipeline does,
        # and is what the next author is told (no comparison again, no screen again).
        state = self.job_state()
        self.assertEqual(ledger.current(state, "verification"), (None, None))
        self.assertEqual(ledger.compared(state)[0]["id"], screen["artifact"])
        self.assertEqual(advice.advise(state)["next"]["action"], "behavior_repair")
        self.assertEqual(authoring._bound(Context(self.config, state, "owner"))["verification"]["verification_scope"],
                         "targeted")
        self.call("run_agent", role="repair")
        self.assertEqual([item["id"] for item in self.seen(3)["failed_obligations"]], ["check-1"])


class FeedbackTests(unittest.TestCase):
    """What an author is told after a screen that followed a full comparison of the same candidate."""
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    parts_contract = tools.JobToolTests.parts_contract
    setUp = evidence.EvidenceTests.setUp
    job = evidence.EvidenceTests.job

    @staticmethod
    def told(config, bound=None):
        """The author's feedback from the evidence (authoring._observed), with ``bound`` in place of
        authoring._bound when given."""
        with patch.object(authoring, "_bound", bound or authoring._bound):
            return json.dumps(authoring._observed(Context(config, read_state(config), "owner"), 0), sort_keys=True)

    @staticmethod
    def latest(ctx, base=None):
        """authoring._bound before plan S1: the newest records bound to the current binding."""
        return {kind: ledger.latest(ctx.state, kind)[1] for kind in KINDS}

    def screened(self, strategy):
        self.parts_contract()  # a second retained check, so naming the first is a screen
        _, config, _ = self.job(strategy=strategy)
        invoke(config, "test_candidate", {"body": fixture.BAD})
        full = invoke(config, "compare_behavior")
        screen = invoke(config, "compare_behavior", {"check_names": ["check-1"]})
        self.assertEqual((full["scope"], screen["scope"]), ("full", "targeted"))
        return config, full, screen

    def test_a_fixed_job_reads_the_newest_evidence_and_tells_its_author_word_for_word_what_it_did(self):
        config, _, screen = self.screened("fixed")
        state = read_state(config)
        for kind in KINDS:
            self.assertEqual(ledger.current(state, kind), ledger.latest(state, kind), kind)
        self.assertEqual(ledger.compared(state), ledger.latest(state, "verification"))
        self.assertEqual(ledger.current(state, "verification")[0]["id"], screen["artifact"])  # the screen, as before
        told = self.told(config)
        self.assertIn("failed_obligations", json.loads(told))
        self.assertEqual(told, self.told(config, self.latest))

    def test_a_controller_job_tells_its_author_the_full_comparison_a_later_screen_left_standing(self):
        config, full, _ = self.screened("controller")
        state = read_state(config)
        self.assertEqual(ledger.current(state, "verification")[0]["id"], full["artifact"])
        self.assertEqual(authoring._bound(Context(config, state, "owner"))["verification"]["verification_scope"], "full")
        self.assertNotEqual(self.told(config), self.told(config, self.latest))


if __name__ == "__main__":
    unittest.main()
