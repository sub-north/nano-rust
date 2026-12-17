# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivery and its gaps (implementation plan S5; controller-tools-design.md 7.4 and 8).

Each gap of an acceptance report says whether a tool of the job can still close it (closable;
uncertain is closable). deliver(require) checks the status the delivery acceptance report gives
before anything changes, and a controller job's delivery selects the current candidate when none is
selected. The tools table blocks a delivery the report itself would refuse, with its words. A check
the controller flags (flag_check) reaches the owner in the context, on the run page and in the
delivered result, and changes no verdict.

What the job's own agents said and no check established reaches the owner with the delivery too: the
result lists the questions nobody settled (record_unknown) and the reviewers' reports. Of these only a
question left blocked changes a status: it is the gap unresolved_unknowns, closable by settling the
question, so the delivery is completed_with_gaps at best."""
import json
import sys
import unittest

import test_job_tools as tools
import test_next_candidates as candidates
from nanolize import original_checks, run_dashboard
from nanolize.job_tools import Context, acceptance, context_providers, ledger, lookup, read_journal
from nanolize.strategies import controller

COMPARISON = acceptance.COMPARISON
RETAINED = acceptance.RETAINED
UNKNOWNS = "unresolved_unknowns"
# A second retained check that every body passes and a repair of the first does not screen, so naming the first
# one is a screen (test_next_advice's third check).
IMPORTS = {"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"], "capabilities": ["app"],
           "compare": "exit"}


class ClosableTests(unittest.TestCase):
    """The mapping of controller-tools-design.md 7.4 with the owner's decision 24 (implementation
    plan, section 2), uncertain cases closable."""

    def test_each_gap_is_closable_unless_no_tool_of_the_job_can_close_it(self):
        closable = acceptance.closable
        always = (COMPARISON, RETAINED, "owner_delivery_checks_not_passed", "code_size_not_measured",
                  "candidate_not_selected", "unstable_observations", "behavior_obligations_incomplete", UNKNOWNS)
        for name in always:
            self.assertTrue(closable({}, name, {"failed": True}), name)
        self.assertFalse(closable({}, "installation_not_passed", {"status": "not_configured"}))
        self.assertTrue(closable({"installation_checks": [{"name": "smoke"}]}, "installation_not_passed", {}))
        # A gap is judged by its own detail and the job's configuration: closable takes no task baseline.
        with self.assertRaises(TypeError):
            closable({}, "installation_not_passed", {}, task_baseline="ready")
        self.assertEqual((closable({}, original_checks.GAP, {}), closable({}, original_checks.GAP, {}, sealed=False)),
                         (False, True))
        capped = {"coverage": "ready", "baseline": "unverified",
                  "baseline_checks": {"failed_on_original": ["check-2"], "flaky_on_original": ["check-3"],
                                      "unstable_output_on_original": ["check-4"], "excluded_cannot_run_here": ["check-5"]}}
        self.assertFalse(closable({}, "original_coverage_incomplete", capped))
        # Decision 24: after the seal only what another capture may change: a check that gave no verdict, an issue of
        # another kind, a baseline that says no reason, a stale one (the original prepared since, another contract).
        for changed in ({"baseline_checks": {**capped["baseline_checks"], "original_baseline_not_passed": ["check-6"]}},
                        {"baseline_issues": ["no_output_contract"]}, {"baseline_checks": {}},
                        {"stale": "it was captured at revision 0 of the original's environment"}):
            self.assertTrue(closable({}, "original_coverage_incomplete", {**capped, **changed}), changed)
        self.assertTrue(closable({}, "original_coverage_incomplete", {"coverage": "ready", "baseline": "not_captured"}))
        # Before: closable. The coverage audit is static and no test is designed after the seal.
        for changed in ({"coverage": "incomplete"}, {"baseline_problems": ["Selected leaves have no valid test: core"]}):
            self.assertFalse(closable({}, "original_coverage_incomplete", {**capped, **changed}), changed)
        unusable = {"coverage": "ready", "baseline": "unusable", "baseline_problems": ["No stable output comparison"]}
        self.assertEqual((closable({}, "original_coverage_incomplete", unusable),
                          closable({}, "original_coverage_incomplete", unusable, sealed=False)), (False, True))
        # Decision 24: what did not run only because its owner excluded it here closes with no run here.
        excluded = {"failed_checks": [], "not_run": ["candidate-check-1"], "excluded": ["candidate-check-1"]}
        self.assertFalse(closable({}, "owner_delivery_checks_not_passed", excluded))
        self.assertTrue(closable({}, "owner_delivery_checks_not_passed", {**excluded, "not_run": ["candidate-check-1",
                                                                                                  "candidate-check-2"]}))
        self.assertTrue(closable({}, "owner_delivery_checks_not_passed", {**excluded, "failed_checks": ["candidate-check-2"]}))
        installation = {"installation_checks": [{"name": "smoke"}]}
        self.assertFalse(closable(installation, "installation_not_passed", {"status": "not_run",
                                                                            "reason": "excluded_cannot_run_here"}))
        self.assertTrue(closable(installation, "installation_not_passed", {"status": "failed"}))

    def test_a_fixed_jobs_delivery_is_blocked_only_without_a_candidate_as_before(self):
        spec = lookup("deliver")
        self.assertIsNone(spec.requires(tools.state("edited", 1)))  # a fixed job delivers on its adopted decision
        self.assertEqual(spec.requires(tools.state("frozen", 0)), "No candidate to deliver: save one and compare it first")


class DeliveryTests(candidates.NextJob, unittest.TestCase):
    """A controller job whose author is test_next_candidates' offline RUNNER, one tool call at a time."""

    def untouched(self):
        """What a refused delivery leaves as it was: the sealed checkpoint, the state head, the ledger's deliveries."""
        state = self.job_state()
        return self.sealed(), ledger.head(state.progress), ledger.latest(state, "delivery")

    def test_require_is_checked_on_the_status_before_anything_changes(self):
        self.start(max_attempts=3)
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        before = self.untouched()
        held = self.call("deliver", reason="Only a success", require="succeeded")
        self.assertEqual((held["outcome"], held["require"], held["status"]), ("blocked", "succeeded", "completed_with_gaps"))
        self.assertEqual(held["gaps"], [{"gap": "installation_not_passed", "failed": False, "closable": False}])
        self.assertIn("installation_not_passed", held["reason"])
        self.assertEqual(self.untouched(), before)
        self.assertEqual(self.job_state().history[-1]["status"], "blocked")
        # Without installation checks that gap cannot be closed: the default configuration delivers at best with it.
        delivered = self.call("deliver", reason="Nothing more can be closed", require="best_reachable")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("completed_with_gaps", ["installation_not_passed"]))
        self.assertTrue(ledger.head(self.sealed()["progress"])["delivered"])

    def test_a_failing_candidate_is_held_back_by_every_requirement_but_any(self):
        self.start(max_attempts=3)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        before = self.untouched()
        held = {require: self.call("deliver", reason="Not yet", require=require)
                for require in ("no_failures", "best_reachable", "succeeded")}
        self.assertEqual({require: (item["outcome"], item["status"]) for require, item in held.items()},
                         dict.fromkeys(held, ("blocked", "delivered_with_failures")))
        gaps = {item["gap"]: (item["failed"], item["closable"]) for item in held["succeeded"]["gaps"]}
        self.assertEqual((gaps[COMPARISON], gaps[RETAINED], gaps["installation_not_passed"]),
                         ((True, True), (False, True), (False, False)))
        # What keeps each from its requirement: the failures; for best_reachable also what can still be closed.
        self.assertIn(COMPARISON + " (failed)", held["no_failures"]["reason"])
        self.assertNotIn(RETAINED, held["no_failures"]["reason"])
        self.assertIn(RETAINED + " (closable)", held["best_reachable"]["reason"])
        self.assertNotIn("installation_not_passed", held["best_reachable"]["reason"])
        self.assertEqual(self.untouched(), before)
        delivered = self.call("deliver", reason="The fewest failures")  # require any: as before
        self.assertEqual(delivered["outcome"], "delivered_with_failures")

    def test_best_reachable_waits_for_a_gap_a_tool_can_still_close(self):
        self.start(max_attempts=3, installation_checks=[{"name": "smoke", "argv": ["{python}", "-c", "pass"]}],
                   installation_python=sys.executable)
        self.candidate()
        self.call("compare_behavior")
        held = self.call("deliver", reason="Not installed yet", require="best_reachable")
        self.assertEqual((held["outcome"], held["gaps"]),
                         ("blocked", [{"gap": "installation_not_passed", "failed": False, "closable": True}]))
        self.assertEqual(self.call("check_installation")["outcome"], "passed")
        delivered = self.call("deliver", reason="Nothing left to close", require="best_reachable")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("succeeded", []))

    def test_a_delivery_without_a_selected_candidate_selects_the_current_one(self):
        self.start(max_attempts=3)
        first = self.candidate()
        self.call("compare_behavior")
        self.assertIn("candidate_not_selected", self.call("evaluate_acceptance")["gaps"])  # evaluating selects nothing
        self.assertIsNone(ledger.head(self.progress())["selected"])
        delivered = self.call("deliver", reason="The candidate that passed")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("completed_with_gaps", ["installation_not_passed"]))
        # The selection says the delivery made it (decision 28), with the delivery's reason as its own.
        self.assertEqual(ledger.head(self.sealed()["progress"])["selected"],
                         {"id": first, "reason": "The candidate that passed", "by": "deliver"})
        record = ledger.latest(self.job_state(), "delivery")[1]
        self.assertNotIn("candidate_not_selected", record["acceptance"]["gaps"])

    def test_a_delivery_keeps_another_selected_candidate_and_its_gap(self):
        self.start(max_attempts=3)
        first = self.candidate()
        self.call("select_candidate", candidate_id=first, reason="The first one")
        self.candidate("good util")
        self.call("compare_behavior")
        delivered = self.call("deliver", reason="The newer one")
        self.assertEqual(delivered["gaps"], ["installation_not_passed", "candidate_not_selected"])
        self.assertEqual(ledger.head(self.sealed()["progress"])["selected"], {"id": first, "reason": "The first one"})

    def test_the_tools_table_blocks_a_delivery_the_report_would_refuse_with_its_words(self):
        self.manifest["checks"].append(IMPORTS)
        self.start(max_attempts=3)
        spec = lookup("deliver")
        self.assertEqual(spec.requires(self.job_state()), "No candidate to deliver: save one and compare it first")

        def judged():
            """The tools table's reason, and what the delivery acceptance report itself decides now."""
            state = self.job_state()
            plan, evidence = acceptance.bound_evidence(Context(self.config, state, "owner"))
            decided = acceptance.delivery(self.config, acceptance.evaluate_acceptance(self.config, plan, "delivery",
                                                                                      **evidence))
            shown = {item["name"]: item["blocked"] for item in controller._tools(state)}["deliver"]
            return spec.requires(state), shown, decided.get("reason")
        self.candidate()
        undelivered = acceptance.UNDELIVERABLE["not_compared"]
        self.assertEqual(judged(), (undelivered,) * 3)
        self.assertEqual(self.call("deliver", reason="Too early"), {"outcome": "blocked", "reason": undelivered})
        self.call("compare_behavior", check_names=["check-1"])  # a screen is no comparison
        self.assertEqual(judged(), (undelivered,) * 3)
        self.call("compare_behavior")
        self.assertEqual(judged()[:2], (None, None))
        # A diagnostic contract, its baseline and a comparison under it: no comparison of it is acceptance.
        self.assertEqual(self.call("save_contract", reason="Diagnose the first check", check_names=["check-1"])["outcome"],
                         "saved")
        self.assertEqual(self.call("capture_baseline")["outcome"], "ready")
        self.assertEqual(self.call("compare_behavior")["scope"], "full")
        self.assertEqual(judged(), (acceptance.UNDELIVERABLE["diagnostic"],) * 3)

    def test_a_flagged_check_reaches_the_owner_and_changes_no_verdict(self):
        self.start(max_attempts=3)
        self.candidate("bad")
        compared = self.call("compare_behavior")
        before = self.call("evaluate_acceptance")
        flagged = self.call("flag_check", check="check-1", reason="It pins the order of keys the contract leaves open",
                            evidence=[compared["artifact"]])
        self.assertEqual(flagged, {"outcome": "recorded", "check": "check-1", "flagged_checks": 1})
        again = self.call("flag_check", check="check-1", reason="  It pins the order\nof keys  ")  # a new reason
        self.assertEqual(again["flagged_checks"], 1)
        shown = [{"check": "check-1", "reason": "It pins the order of keys", "evidence": [compared["artifact"]]}]
        self.assertEqual(context_providers()["flagged_checks"](self.job_state()), shown)
        for check in ("check-2", "core-contract", "candidate-check-1", "installation-1", "check-0"):
            refused = self.call("flag_check", check=check, reason="Too strict")
            self.assertEqual(refused["outcome"], "blocked", check)
        refused = self.call("flag_check", check="check-1", reason="Too strict", evidence=["verification-99"])
        self.assertIn("not on record", refused["reason"])
        self.assertEqual(self.call("evaluate_acceptance"), before)  # no verdict, gap or check changed
        page = run_dashboard._ledger(self.job_dir, self.config, read_journal(self.job_dir), {})
        # With the evidence the controller cited, which the owner can look up (S11).
        self.assertEqual(page["flagged_checks"], shown)
        lines = [line for line in read_journal(self.job_dir) if (line.get("op") or line).get("tool") == "flag_check"]
        self.assertEqual({line["kind"] for line in lines}, {"start", "op"})  # it writes: a start line, then its op
        delivered = self.call("deliver", reason="The fewest failures")  # it selects the candidate, which closes that gap
        self.assertEqual((delivered["outcome"], delivered["gaps"], delivered["flagged_checks"]),
                         ("delivered_with_failures", [gap for gap in before["gaps"] if gap != "candidate_not_selected"],
                          ["check-1"]))
        result = candidates.read(self.job_dir / "public.json")["result"]
        self.assertEqual(result["flagged_checks"], shown)
        self.assertNotIn("core-contract", json.dumps(result["flagged_checks"]))

    def ready(self, **options):
        """A job whose current candidate a delivery would give succeeded: compared in full and installed."""
        self.start(installation_checks=[{"name": "smoke", "argv": ["{python}", "-c", "pass"]}],
                   installation_python=sys.executable, **{"max_attempts": 3, **options})
        candidate = self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("check_installation")["outcome"], "passed")
        return candidate

    def result(self):
        """The delivered result as the job's public record and its delivery artifact hold it."""
        result = candidates.read(self.job_dir / "public.json")["result"]
        self.assertEqual(ledger.latest(self.job_state(), "delivery")[1]["result"], result)
        return result

    def test_a_question_left_blocked_holds_a_delivery_below_succeeded_until_it_is_settled(self):
        # Before: the delivery acceptance report read no recorded question, so a job whose controller had recorded
        # that it could not settle something about the selection was delivered succeeded, with no gap.
        self.ready()
        asked = {"question": "Is a stored 0 kept?", "capabilities": ["core"], "blocker": "No frozen check observes it"}
        recorded = [self.call("record_unknown", status="blocked", **asked),
                    self.call("record_unknown", question="Is a stored None kept?", status="blocked")]
        # Recording a blocked question refuses nothing: the call is recorded, and a batch goes on after it.
        self.assertEqual(recorded, [{"outcome": "recorded", "unknown_id": "unknown-" + str(n), "status": "blocked"}
                                    for n in (1, 2)])
        report = self.call("evaluate_acceptance")
        self.assertEqual((report["outcome"], report["gaps"], report["failed"]),
                         ("incomplete", [UNKNOWNS, "candidate_not_selected"], False))
        self.assertEqual(report["details"][UNKNOWNS], {"failed": False, "count": 2, "unknowns": ["unknown-1", "unknown-2"],
                                                        "capabilities": ["core"], "closable": True})
        self.assertEqual(self.call("evaluate_acceptance", profile="behavior")["outcome"], "passed")  # no gap of behavior
        # What every round's context says: a delivery now would be completed_with_gaps, and best_reachable would wait.
        summary = controller._acceptance(self.job_state())
        self.assertEqual((summary["status"], summary["best_reachable"], [gap["gap"] for gap in summary["gaps"]]),
                         ("completed_with_gaps", False, [UNKNOWNS, "candidate_not_selected"]))
        before = self.untouched()
        for require in ("succeeded", "best_reachable"):
            held = self.call("deliver", reason="Complete", require=require)
            self.assertEqual((held["outcome"], held["status"]), ("blocked", "completed_with_gaps"), require)
            self.assertEqual(held["gaps"], [{"gap": UNKNOWNS, "failed": False, "closable": True}])
            self.assertIn(UNKNOWNS + " (closable)", held["reason"])
        self.assertEqual(self.untouched(), before)
        # Settling a question (dropped or resolved) is what closes the gap: one still blocked keeps it.
        dropped = self.call("record_unknown", question=asked["question"], unknown_id="unknown-1", status="dropped")
        self.assertEqual(dropped["status"], "dropped")
        left = self.call("evaluate_acceptance")["details"][UNKNOWNS]
        self.assertEqual((left["count"], left["unknowns"], left["capabilities"]), (1, ["unknown-2"], []))
        self.call("record_unknown", question="Is a stored None kept?", unknown_id="unknown-2", status="resolved")
        delivered = self.call("deliver", reason="Complete", require="succeeded")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("succeeded", []))
        self.assertFalse({"unknowns", "reviews"} & set(delivered))  # nothing unsettled and no review: nothing to list
        self.assertFalse({"unknowns", "reviews"} & set(self.result()))
        # A controller job's delivery records what it lacks against the original as a fixed job's does: here nothing,
        # which is said (a result without the record is one whose comparison was never made), and no status reads it.
        lacks = self.result()["lacks"]
        self.assertEqual((lacks["status"], set(lacks["counts"].values()), lacks["compared"]["selected_files"]), ("computed", {0}, 1))

    def test_a_delivery_with_a_question_left_blocked_is_completed_with_gaps_and_lists_the_question(self):
        self.ready()
        compared = ledger.latest(self.job_state(), "verification")[0]["id"]
        self.call("record_unknown", question="Is a stored 0\nkept?", status="blocked", capabilities=["core"],
                  blocker="No frozen check observes it", next_step="Ask for a check", evidence=[compared])
        self.call("record_unknown", question="Is the order of keys part of the contract?")  # open: a note
        self.call("record_unknown", question="Settled", status="resolved")
        delivered = self.call("deliver", reason="Nothing more can be established here", require="no_failures")
        self.assertEqual((delivered["outcome"], delivered["gaps"], delivered["failed"], delivered["unknowns"]),
                         ("completed_with_gaps", [UNKNOWNS], False, ["unknown-1", "unknown-2"]))
        self.assertEqual(delivered["publication_status"], "not_requested")
        result = self.result()
        self.assertEqual(result["summary"], "Delivered with gaps (unresolved unknowns: 1 recorded as blocked and not "
                                            "settled); no full preservation claim is made.")
        self.assertEqual(result["acceptance"]["details"][UNKNOWNS]["unknowns"], ["unknown-1"])
        # The questions nobody settled, the blocked one and the open one; a settled one is not listed.
        self.assertEqual(result["unknowns"], [
            {"id": "unknown-1", "status": "blocked", "capabilities": ["core"], "question": "Is a stored 0 kept?",
             "blocker": "No frozen check observes it", "evidence": [compared]},
            {"id": "unknown-2", "status": "open", "capabilities": [], "question": "Is the order of keys part of the contract?",
             "blocker": None, "evidence": []}])
        self.assertEqual(candidates.read(self.job_dir / "public.json")["status"], "completed_with_gaps")

    def test_an_open_question_changes_no_status_and_its_text_is_one_bounded_line_without_private_paths(self):
        self.ready()
        before = self.call("evaluate_acceptance")
        private = str(self.job_dir / "authoring" / "core.py")
        recorded = self.call("record_unknown", question="Does " + private + " keep a stored 0? " + "x" * 400,
                             blocker="See /etc/hosts\nand\x1b[31m " + private)
        self.assertEqual(recorded, {"outcome": "recorded", "unknown_id": "unknown-1", "status": "open"})
        self.assertEqual(self.call("evaluate_acceptance"), before)  # no verdict or gap changed
        delivered = self.call("deliver", reason="Complete", require="succeeded")
        self.assertEqual((delivered["outcome"], delivered["gaps"], delivered["unknowns"]), ("succeeded", [], ["unknown-1"]))
        [listed] = self.result()["unknowns"]
        self.assertEqual((listed["id"], listed["status"]), ("unknown-1", "open"))
        # As the owner's records word a text: one line, the job's directory named <private>, another absolute path <path>.
        self.assertEqual(listed["blocker"], "See <path> and <private>/authoring/core.py")
        self.assertTrue(listed["question"].startswith("Does <private>/authoring/core.py keep a stored 0? xxx"),
                        listed["question"])
        self.assertEqual(len(listed["question"]), 300)
        self.assertNotIn(str(self.job_dir), json.dumps(self.result()["unknowns"]))

    def test_a_delivery_lists_the_reviewers_reports_and_whether_each_is_about_the_delivered_code(self):
        # Before: a reviewer's report reached the owner only through job-state --artifact; the delivered result and
        # the run page said nothing of it. It is listed now, by id and count, and changes no status.
        self.start(max_attempts=8, installation_checks=[{"name": "smoke", "argv": ["{python}", "-c", "pass"]}],
                   installation_python=sys.executable)
        self.candidate("bad")

        def reviewed(instructions="report"):
            called = self.call("run_agent", role="reviewer", instructions=instructions)
            self.assertEqual(called["review"]["status"], "reported", called)
            return called["review"]["artifact"]
        first = reviewed()  # of the first candidate's drafts
        self.assertEqual(self.call("run_agent", role="repair", instructions="good")["outcome"], "completed")
        # While the job still holds the first candidate: these drafts are the ones the next candidate is saved from.
        between = reviewed()
        delivering = self.call("save_candidate", reason="The repair")["candidate_id"]
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("check_installation")["outcome"], "passed")
        after = reviewed()
        # A reviewer that changed a file is rejected and its changes are discarded: which drafts it reported on is not known.
        changed = self.call("run_agent", role="reviewer", instructions="bad report")
        self.assertEqual((changed["outcome"], changed["reason"]), ("rejected", "reviewer_changed_files"))
        delivered = self.call("deliver", reason="Complete", require="succeeded")
        self.assertEqual((delivered["outcome"], delivered["gaps"]), ("succeeded", []))  # a finding changes no status
        rejected = changed["review"]["artifact"]
        self.assertEqual(delivered["reviews"], [first, between, after, rejected])
        result = self.result()
        self.assertEqual(result["reviews"], [
            {"artifact": first, "findings": 1, "candidate": "candidate-1", "delivered_code": False},
            {"artifact": between, "findings": 1, "candidate": delivering, "delivered_code": True},
            {"artifact": after, "findings": 1, "candidate": delivering, "delivered_code": True},
            {"artifact": rejected, "findings": 1, "candidate": None, "delivered_code": None}])
        # Ids and counts only: what a reviewer wrote stays in its artifact.
        self.assertNotIn("stored", json.dumps(result["reviews"]))
        self.assertNotIn("unknowns", result)

    def test_a_workspace_reviewers_report_is_listed_by_the_drafts_of_its_workspace(self):
        delivering = self.ready(max_attempts=6)
        created = []
        for _ in range(2):  # two workspaces that start from the candidate to deliver
            made = self.call("create_implementation_workspace", reason="A second look", candidate_id=delivering)
            self.assertEqual(made["outcome"], "created", made)
            created.append(made["workspace_id"])
        wrote = self.call("run_workspace_agents", requests=[{"workspace_id": created[1], "instructions": "bad"}])
        self.assertEqual(wrote["calls"][0]["status"], "completed", wrote)
        # One operation, two reviewers: each report is matched with the receipt of its own workspace.
        batch = self.call("run_workspace_agents", requests=[
            {"workspace_id": identity, "role": "reviewer", "instructions": "report"} for identity in created])
        same, other = (call["review"]["artifact"] for call in batch["calls"])
        delivered = self.call("deliver", reason="Complete", require="succeeded")
        # The reviewers of one batch run at the same time: their reports are listed in the order they were saved in.
        self.assertEqual((delivered["outcome"], sorted(delivered["reviews"])), ("succeeded", sorted([same, other])))
        # The first workspace still held the delivered candidate's files; the second one's author had written others,
        # which no candidate was saved from.
        self.assertEqual({item["artifact"]: item for item in self.result()["reviews"]}, {
            same: {"artifact": same, "findings": 1, "candidate": delivering, "delivered_code": True},
            other: {"artifact": other, "findings": 1, "candidate": None, "delivered_code": False}})


if __name__ == "__main__":
    unittest.main()
