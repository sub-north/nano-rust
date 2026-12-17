# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance acceptance in the flexible controller flow and in parallel mode.

The two were written apart and meet in one job: a controller that delegates to the mainline, reads
which gaps can still be closed and groups its authors, in a job whose owner holds its candidates to
the original's performance.

- A delegation goes on from a comparison that passed or whose contract has no criterion, asks the
  controller after any other, and stops before a performance repair as before any repair.
- The gap performance_not_preserved can be closed while a performance repair or a measurement can
  still change it, so a delivery that requires the best reachable status waits exactly so long.
- A measurement is evidence of the candidate's code: a candidate saved again with the same files
  keeps it, as it keeps its comparison, unless the owner turned that reuse off.
- A parallel group and a workspace batch of repair calls on a candidate whose measurement failed
  are charged as performance repairs, against the owner's limit on those, and as no repair round.
- A round whose only change is a comparison that returned the measurement that stands moved
  nothing, as a round that only saved the code the job already held.
- The seal's caps name the gap performance_not_measured where no comparison can measure against
  the sealed performance contract and something was owed a measurement.
- A parallel group that starts from another candidate than the job's current one is judged by the
  evidence of the code it starts from: its mode, its charge and what its authors are told.
"""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_parallel_agents as parallel
import test_performance_evidence as records
from nanolize import execution as ex
from nanolize import performance, performance_evidence, prompts
from nanolize.job_tools import JobState, acceptance, deliver, ledger
from nanolize.strategies import advice, controller

SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
# What a repair call is refused with once the one performance repair these jobs' owner allows is spent.
REFUSED = "The owner's limit on performance repairs does not allow this request: it needs 1, 0 are left (1 of 1 used)"
ON = {"performance": SETTINGS}
GAP = performance_evidence.GAP
UNMEASURED = performance_evidence.UNMEASURED  # the gap of what was not measured: nothing ran slower
CONTRACT = {**records.CONTRACT, "original_git_head": "0" * 40}
SLOWER = records.record(records.benchmark(1, "slower", capability="core", slower_percent=43.0, allowed_percent=20),
                        records.benchmark(2, "passed", capability="core", slower_percent=3.0, allowed_percent=20))
PASSED = records.record(records.benchmark(1, capability="core", slower_percent=1.0, allowed_percent=20), status="passed")
# A contract whose designers' files gave no criterion, as performance.contract reads it from the job.
EMPTY = {"schema_version": 1, "files": [], "settings": {}, "original_git_head": "0" * 40,
         "summary": {**CONTRACT["summary"], "benchmarks": 0, "criteria": 0}}


class DelegationTests(unittest.TestCase):
    def test_a_delegation_goes_on_from_a_comparison_that_decided_nothing_for_the_controller(self):
        def normal(outcome):
            return advice.normal(None, {"tool": "compare_performance", "outcome": outcome, "result": {"outcome": outcome}})
        self.assertEqual([outcome for outcome in ("passed", "no_criteria", "failed", "inconclusive", "not_evaluated",
                                                  "disabled") if normal(outcome)], ["passed", "no_criteria"])
        # A performance repair is the controller's decision, as every repair is.
        self.assertIn("performance_repair", controller.DECISIONS)
        self.assertEqual(advice.ROLES["performance_repair"], "repair")
        said = prompts.text("controller.guide.performance")
        for words in ("A delegation (follow) goes on from a compare_performance that passed or whose contract has no "
                      "criterion (no_criteria) and asks you after any other", "advice.next.action performance_repair"):
            self.assertIn(words, said)
        # The guide every job reads names neither: only a job with the switch on reads of them.
        self.assertNotIn("performance_repair", prompts.text("controller.guide"))


class ClosableTests(unittest.TestCase):
    def closable(self, record, used=0, sealed=True, config=ON):
        return acceptance.closable(config, GAP, performance_evidence.gap_detail(config, record, used), sealed=sealed)

    def test_the_gap_can_be_closed_while_a_repair_or_a_measurement_can_still_change_it(self):
        # Benchmarks ran slower: a performance repair may close it, while the owner allows one.
        self.assertEqual([self.closable(SLOWER, used) for used in (0, 1, 2, 3)], [True, True, False, False])
        self.assertFalse(self.closable(SLOWER, config={"performance": {**SETTINGS, "max_repairs": 0}}))
        # An inconclusive comparison is made again; one that was never asked for, or asked for before the
        # candidate's behavior was accepted or its size measured, can still be made.
        self.assertTrue(self.closable(records.record(status="inconclusive")))
        self.assertEqual([self.closable(found) for found in (
            None, performance.not_evaluated("behavior_acceptance_pending"), performance.not_evaluated("size_not_measured"))],
            [True, True, True])
        # Nothing the job's tools do after the seal gives the contract a criterion or makes it readable.
        for found in ({"status": "no_criteria"}, performance.not_evaluated("no_contract"),
                      performance.not_evaluated("contract_not_readable")):
            with self.subTest(found=found):
                self.assertEqual((self.closable(found), self.closable(found, sealed=False)), (False, True))

    def test_a_delivery_that_requires_the_best_reachable_status_waits_for_the_gap_only_while_it_can_close(self):
        def report(used):
            detail = performance_evidence.gap_detail(ON, SLOWER, used)
            return {"gaps": [GAP], "details": {GAP: {"failed": False, **detail,
                                                      "closable": acceptance.closable(ON, GAP, detail)}}}
        self.assertEqual(deliver._short_of("best_reachable", "completed_with_gaps", report(1)), [GAP])
        self.assertEqual(deliver._short_of("best_reachable", "completed_with_gaps", report(2)), [])  # the repairs are spent
        self.assertEqual(deliver._short_of("succeeded", "completed_with_gaps", report(2)), [GAP])
        self.assertEqual(deliver._short_of("no_failures", "completed_with_gaps", report(0)), [])  # never a failure
        self.assertIn("can no longer be closed (closable false in the context's acceptance) once the comparison failed "
                      "and no performance repair is left", prompts.text("controller.guide.performance"))


class RepeatedTests(unittest.TestCase):
    """The branch counts a round whose only change is a save of the code the job already held as one that moved
    nothing, so that such rounds end the asking (max_failures) and do not use up every round. main's
    compare_performance returns the measurement that stands for the code (``repeated``) and measures nothing:
    a round that only asks for it again moved nothing either (found by package a's review, M-2)."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32, "performance": SETTINGS, "created_epoch": time.time(),
              "job_timeout": 36000, "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}
    SAVED = ("save_candidate", {"outcome": "done", "candidate_id": "candidate-2", "unchanged": True})
    AGAIN = ("compare_performance", {**performance_evidence.result(SLOWER, "performance-7"), "repeated": True})
    MEASURED = ("compare_performance", performance_evidence.result(SLOWER, "performance-7"))
    COMPARED = {"kind": "op", "tool": "compare_behavior", "status": "ok", "outcome": "checks_passed", "params": {},
                "result": {"outcome": "checks_passed", "scope": "full"}, "seq": 1, "session": 1}

    def state(self, *rounds):
        """A job whose rounds 1.. each ran the calls given: (tool, its result), ... Its mainline compared the
        first candidate before them (COMPARED): a controller job holds no round before that."""
        ops, decisions = [self.COMPARED], []
        for number, calls in enumerate(rounds, 1):
            calls = [calls] if isinstance(calls[0], str) else list(calls)
            decisions.append({"kind": "decision", "session": 1, "outcome": "applied", "seq": 10 * number,
                              "result": {"round": number, "outcome": "applied",
                                         "calls": [{"tool": tool, "params": {}} for tool, _ in calls]}})
            ops += [{"kind": "op", "tool": tool, "status": "ok", "outcome": result["outcome"], "result": result,
                     "params": {}, "seq": 10 * number + 1 + index, "ref": {"round": number, "index": index}, "session": 1}
                    for index, (tool, result) in enumerate(calls)]
        return JobState(self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                        tuple(ops), tuple(ops), 1, tuple(decisions))

    def judged(self, state):
        return [(controller._effect(state, entry["result"]), controller._unusable(state, entry["result"]))
                for entry in state.decisions]

    def test_a_round_that_only_asks_for_the_standing_measurement_again_moved_nothing(self):
        state = self.state(self.MEASURED, self.AGAIN, self.AGAIN, self.AGAIN)
        self.assertEqual(self.judged(state), [("moved", False), *[("unchanged", True)] * 3])
        # Three such rounds in a row end the asking for this launch, as three saves of unchanged code do.
        self.assertEqual(controller.admission(state)[0], "disabled")
        self.assertEqual(controller.admission(self.state(self.MEASURED, self.SAVED, self.SAVED, self.SAVED))[0], "disabled")
        self.assertIsNone(controller.admission(self.state(self.MEASURED, self.AGAIN, self.AGAIN))[0])
        # Mixed with a save of unchanged code it is still no step; with a measurement that ran it is one.
        self.assertEqual(self.judged(self.state((self.SAVED, self.AGAIN)))[0], ("unchanged", True))
        self.assertEqual(self.judged(self.state((self.AGAIN, self.MEASURED)))[0], ("moved", False))
        self.assertIn("a round whose only change is such a call is unusable", prompts.text("controller.guide.performance"))

    def test_a_measurement_that_ran_or_decided_nothing_is_a_step(self):
        """Only the record that stands is returned without a measurement: an inconclusive comparison is made
        again and one that waited for the candidate's behavior records why, so both count as steps."""
        unsure = records.record(records.benchmark(1, "inconclusive", capability="core", reason="too_noisy"),
                                status="inconclusive")
        waited = performance.not_evaluated("behavior_acceptance_pending")
        for record in (SLOWER, PASSED, unsure, waited):
            result = performance_evidence.result(record, "performance-7")
            self.assertEqual(controller._moved([{"tool": "compare_performance", "result": result}]), "moved", result)
        # No other tool's result is read for the field.
        self.assertEqual(controller._moved([{"tool": "compare_behavior", "result": {"repeated": True, "unchanged": True}}]),
                         "moved")


class Job(parallel.Job):
    """test_parallel_agents' controller job (its author writes what its instructions say), whose owner also
    turned performance acceptance on."""
    settings = SETTINGS

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(performance, "contract", return_value=CONTRACT))

    def direct_job(self, controller, key="direct"):
        job, config = parallel.Job.direct_job(self, controller, key)
        config["performance"] = dict(self.settings)
        ex._save(Path(config["job_dir"]) / "config.json", config)
        return job, config

    def measure(self, found=SLOWER):
        with patch.object(performance, "compare", return_value=found) as compare:
            return self.call("compare_performance"), compare

    def slower(self, **options):
        """A job whose first candidate keeps the behavior and ran slower than the original."""
        self.start(**options)
        first = self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.measure()[0]["outcome"], "failed")
        return first

    def counts(self):
        progress = self.progress()
        return tuple(progress.get(key, 0) for key in ("author_attempts", "repair_attempts", "performance_repair_attempts"))


class UnmeasurableTests(unittest.TestCase):
    """What the seal knows of the performance gap (acceptance._unmeasurable): the record every comparison of the
    job will give without measuring, read from the job's own contract file."""

    def found(self, written=None, config=ON):
        with tempfile.TemporaryDirectory() as base:
            if written is not None:
                (Path(base) / performance.CONTRACT).write_text(written)
            return acceptance._unmeasurable({**config, "job_dir": base})

    def test_a_contract_no_comparison_can_measure_against_is_known_from_its_file(self):
        none, unreadable, empty = self.found(), self.found("{ no contract"), self.found(json.dumps(EMPTY))
        self.assertEqual([(record["status"], record.get("reason")) for record in (none, unreadable, empty)],
                         [("not_evaluated", "no_contract"), ("not_evaluated", "contract_not_readable"), ("no_criteria", None)])
        # Each is the record a comparison of that job gives (performance.compare), and a gap no tool closes once sealed.
        self.assertEqual(performance.compare(ON, {}, None, original={}, candidate={}, deadline=0), none)
        compared = performance.compare(ON, {}, EMPTY, original={"commit": "0" * 40}, candidate={"commit": "1" * 40}, deadline=0)
        self.assertEqual((compared["status"], empty["status"]), ("no_criteria", "no_criteria"))
        for record in (none, unreadable, empty):
            detail = performance_evidence.gap_detail(ON, record)
            self.assertEqual((acceptance.closable(ON, GAP, detail, sealed=True), acceptance.closable(ON, GAP, detail, sealed=False)),
                             (False, True), record)

    def test_nothing_is_certain_for_a_contract_with_a_criterion_and_for_a_job_without_the_switch(self):
        self.assertIsNone(self.found(config={}))  # no file, and no performance acceptance: no gap to cap
        with patch.object(performance, "contract", return_value=CONTRACT):
            self.assertIsNone(self.found())  # its comparisons measure, and a repair may close the gap
        with patch.object(performance, "contract", side_effect=PermissionError("unreadable now")):
            self.assertIsNone(self.found())  # nothing is known of the file: no cap, and the other caps stay


class CapsTests(Job, unittest.TestCase):
    """The seal's caps (the branch): each a gap of the delivery report that no tool can close. The gap
    performance_not_preserved (main) is one from the seal on where the sealed contract has no criterion or is
    none (found by package a's review, M-1)."""

    def caps(self, contract):
        """The job sealed with ``contract`` as its performance contract: its state, the seal's caps of the
        performance gap and the context's."""
        self.enterContext(patch.object(performance, "contract", return_value=contract))
        self.start(max_attempts=4)
        state = self.job_state()
        sealed = next(op for op in state.history if op["tool"] == "seal_contract" and op["status"] == "ok")
        return state, *([cap for cap in found if cap["gap"] in performance_evidence.GAPS]
                        for found in (sealed["result"]["caps"], controller._caps(state)))

    def shown(self):
        """The performance gap in the context's acceptance: its status, why, and whether a tool can close it."""
        gap = next(item for item in controller._acceptance(self.job_state())["gaps"] if item["gap"] == UNMEASURED)
        return gap["status"], gap.get("reason"), gap["closable"]

    def test_the_caps_name_the_performance_gap_of_a_contract_without_a_criterion(self):
        state, sealed, context = self.caps(EMPTY)
        self.assertEqual((sealed, context), ([{"gap": UNMEASURED, "reason": "no_criteria"}],) * 2)
        self.assertEqual(controller._performance(state)["performance"]["criteria"], 0)
        # The other caps are the seal's as before, and the context's acceptance changes with the first comparison.
        self.assertIn("installation_not_passed", [cap["gap"] for cap in controller._caps(state)])
        self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.shown(), ("not_measured", "not_measured", True))
        none = {"schema_version": 1, "operation": "performance_comparison", "status": "no_criteria", "benchmarks": [],
                "summary": {}, "duration_seconds": 0.0}
        self.assertEqual(self.measure(none)[0]["outcome"], "no_criteria")
        self.assertEqual(self.shown(), ("no_criteria", None, False))

    def test_the_caps_name_the_performance_gap_of_a_job_that_froze_no_contract(self):
        _, sealed, context = self.caps(None)
        self.assertEqual((sealed, context), ([{"gap": UNMEASURED, "reason": "no_contract"}],) * 2)
        self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        measured = self.call("compare_performance")  # the tool's own answer: nothing to measure against
        self.assertEqual((measured["outcome"], measured["reason"], self.shown()),
                         ("not_evaluated", "no_contract", ("not_measured", "no_contract", False)))

    def test_a_contract_with_criteria_makes_no_cap(self):
        _, sealed, context = self.caps(CONTRACT)
        self.assertEqual((sealed, context), ([], []))


class EvidenceTests(Job, unittest.TestCase):
    def test_the_tool_says_repeated_when_it_returns_the_measurement_that_stands(self):
        self.slower(max_attempts=4)
        again, kernel = self.measure(PASSED)
        self.assertEqual((again["outcome"], again["repeated"], kernel.call_count), ("failed", True, 0))
        lines = [op for op in self.job_state().history if op["tool"] == "compare_performance"]
        self.assertEqual([controller._moved([op]) for op in lines], ["moved", "unchanged"])

    def test_a_candidate_saved_again_with_the_same_files_keeps_its_measurement(self):
        first = self.slower(max_attempts=5)
        self.assertEqual(advice.advise(self.job_state())["next"]["action"], "performance_repair")
        second = self.candidate("util")  # other code: nothing of the first's stands for it
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(advice.advise(self.job_state())["next"]["missing"], ["performance"])
        self.assertEqual(self.measure(PASSED)[0]["outcome"], "passed")
        # The candidate the job has left keeps the evidence of its code (ledger.of_base), which a call that
        # starts from it is judged on; for the current candidate, and for none named, it is the current one's.
        state = self.job_state()
        self.assertEqual([ledger.of_base(state, "performance", named)[1] for named in (first, second, None)],
                         [SLOWER, PASSED, PASSED])
        self.assertEqual((ledger.of_base(state, "verification", first)[0]["candidate"],
                          ledger.of_base(state, "performance", "candidate-9")), (first, (None, None)))
        # Back to the first one's files: the new candidate is that code, with its comparison and its
        # measurement. Asked again, the tool returns the record that stands and measures nothing, so
        # saving a slower candidate again is no way to a second reading.
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the first")["candidate_id"]
        entry, record = ledger.current(self.job_state(), "performance")
        self.assertEqual((entry["candidate"], record, restored == first), (first, SLOWER, False))
        self.assertNotEqual(advice.advise(self.job_state())["next"]["action"], "verify")  # nothing is missing
        again, kernel = self.measure(PASSED)
        self.assertEqual((again["outcome"], again["repeated"], kernel.call_count), ("failed", True, 0))
        row = {item["candidate"]: item["performance"] for item in advice.advise(self.job_state())["candidates"]}
        self.assertEqual((row[first], row[second], row[restored]), ("failed", "passed", "failed"))
        # A repair call on it is a performance repair, as on the first.
        self.assertEqual(self.call("run_agent", role="repair")["mode"], "performance_repair")

    def test_an_owner_who_turned_evidence_reuse_off_has_every_candidate_measured(self):
        first = self.slower(max_attempts=5, policy={"evidence_reuse": False})
        self.candidate("util")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the first")["candidate_id"]
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        # The first candidate's own measurement is still the evidence of exactly that candidate.
        self.assertEqual(ledger.of_base(self.job_state(), "performance", first)[1], SLOWER)
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        result, kernel = self.measure(PASSED)
        self.assertEqual((result["outcome"], result.get("repeated"), kernel.call_count), ("passed", None, 1))
        self.assertEqual(ledger.current(self.job_state(), "performance")[0]["candidate"], restored)


class GroupTests(Job, unittest.TestCase):
    def test_a_group_of_repair_calls_on_a_slower_candidate_is_one_performance_repair(self):
        self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        before = self.counts()
        split = self.group("split", "good", "util", role="repair")
        # One author call of the owner's limits, one performance repair, and no repair round.
        self.assertEqual((split["role"], split["mode"], self.requests(split, "mode")),
                         ("repair", "performance_repair", [("performance_repair",)] * 2))
        self.assertEqual(self.counts(), (before[0] + 1, before[1], before[2] + 1))
        # The advice counts it so too: one more is allowed, a third is not.
        self.assertEqual(advice.policy_progress(self.job_state())["performance_repair_attempts"], 1)
        step = [item for item in advice.recorded(self.job_state()) if item["authors"] == ["performance_repair"]]
        self.assertEqual(len(step), 1)

    def test_the_owners_limit_on_performance_repairs_refuses_a_group_before_any_session_starts(self):
        self.settings = {**SETTINGS, "max_repairs": 1}
        self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        # The one repair the owner allows changed nothing: its candidate is the slower code again.
        self.assertEqual(self.call("run_agent", role="repair")["mode"], "performance_repair")
        self.assertEqual(self.call("save_candidate", reason="The repair")["outcome"], "done")
        self.assertEqual(ledger.current(self.job_state(), "performance")[1], SLOWER)
        before, workspaces = self.counts(), sorted((self.job_dir / "implementation-workspaces").glob("workspace-*"))
        refused = self.group("split", "good", "util", role="repair")
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", REFUSED))
        self.assertEqual((self.counts(), sorted((self.job_dir / "implementation-workspaces").glob("workspace-*"))),
                         (before, workspaces))

    def test_each_repair_call_of_a_workspace_batch_on_a_slower_candidate_is_a_performance_repair(self):
        first = self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        made = [self.call("create_implementation_workspace", reason="A way", candidate_id=first)["workspace_id"]
                for _ in range(2)]
        before = self.counts()
        batch = self.call("run_workspace_agents", requests=[{"workspace_id": identity, "role": "repair",
                                                             "instructions": "util"} for identity in made])
        self.assertEqual([call["mode"] for call in batch["calls"]], ["performance_repair"] * 2)
        self.assertEqual(self.counts(), (before[0] + 2, before[1], before[2] + 2))
        # The owner allows two: a third in a workspace is refused, and nothing is charged for it.
        refused = self.call("run_workspace_agents", requests=[{"workspace_id": made[0], "role": "repair"}])
        self.assertEqual((refused["outcome"], self.counts()), ("blocked", (before[0] + 2, before[1], before[2] + 2)))
        self.assertIn("Repair calls in implementation workspaces on such a candidate are performance repairs too",
                      prompts.text("controller.guide.performance"))

    def told(self, group, request=0):
        """What the author of a group's request read (the stand-in author keeps its feedback)."""
        workspace = self.job_dir / "implementation-workspaces" / group["requests"][request]["workspace_id"]
        return json.loads((workspace / "authoring" / ".nanolize-rewrite" / "seen-1.json").read_text())

    def test_a_repair_group_that_starts_from_another_candidate_is_judged_by_the_candidate_it_starts_from(self):
        """Found by package a's review (M-3). An earlier candidate fails a check; the current one keeps the
        behavior and ran slower. A repair group that starts from the earlier one repairs behavior: it was
        charged as the performance repair, told the other candidate's benchmarks, and refused once the owner's
        performance repairs were spent."""
        self.settings = {**SETTINGS, "max_repairs": 1}
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=8)
        failing = self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        slower = self.candidate("good")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.measure()[0]["outcome"], "failed")
        before = self.counts()
        first = self.group("speculate", "good", "good util", role="repair", base=failing)  # changes no candidate
        self.assertEqual((first["outcome"], first["mode"], self.requests(first, "mode")),
                         ("done", "behavior_repair", [("behavior_repair",)] * 2))
        self.assertEqual(self.counts(), (before[0] + 1, before[1] + 1, before[2]))  # a repair round, no performance repair
        told = self.told(first)
        self.assertEqual((told["repair_strategy"]["phase"], "performance" in told), ("behavior_repair", False))
        # And it is told what the candidate it starts from fails. Before: nothing, since its drafts are not
        # the job's current candidate's, so its author repaired a failure nobody named.
        self.assertEqual((told["started_from"], [item["id"] for item in told["failed_obligations"]],
                          told["repair_capabilities"]), (failing, ["check-1"], ["core"]))
        self.assertFalse(told["handoff"]["current"]["draft_matches_candidate"])  # the handoff is the job's, as it was
        # Named as the base or not, the current candidate's group is the one performance repair the owner allows.
        second = self.group("speculate", "good util", "bad", role="repair", base=slower)
        self.assertEqual((second["mode"], self.counts()), ("performance_repair", (before[0] + 2, before[1] + 1, before[2] + 1)))
        told = self.told(second)
        self.assertNotIn("started_from", told)
        self.assertEqual((told["repair_strategy"]["phase"], [item["benchmark"] for item in told["performance"]["findings"]]),
                         ("performance_repair", ["perf-1"]))
        # That limit is spent now: it refuses a group from the slower candidate, and none from the failing one.
        refused = self.group("split", "good", "util", role="repair")
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", REFUSED))
        third = self.group("split", "good", "util", role="repair", base=failing)
        self.assertEqual((third["outcome"], third["mode"], self.counts()),
                         ("done", "behavior_repair", (before[0] + 3, before[1] + 2, before[2] + 1)))
        self.assertIn("A group is judged by the candidate it starts from", prompts.text("controller.guide.performance"))

    def test_a_group_from_a_slower_candidate_the_job_has_left_is_a_performance_repair(self):
        """The other way round: the job's current candidate fails a check, and the group starts from an earlier
        candidate that keeps the behavior and ran slower. Its authors work for speed, on what was measured on
        the code they start from."""
        first = self.slower(parallel={"enabled": True, "max_agents": 2}, max_attempts=8)
        self.candidate("bad")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(ledger.current(self.job_state(), "performance"), (None, None))
        before = self.counts()
        own = self.group("speculate", "good", "good util", role="repair")  # from the current candidate, which fails
        self.assertEqual((own["mode"], self.counts()), ("behavior_repair", (before[0] + 1, before[1] + 1, before[2])))
        other = self.group("speculate", "good util", "bad", role="repair", base=first)
        self.assertEqual((other["mode"], self.requests(other, "mode"), self.counts()),
                         ("performance_repair", [("performance_repair",)] * 2, (before[0] + 2, before[1] + 1, before[2] + 1)))
        told = self.told(other)
        self.assertEqual((told["repair_strategy"]["phase"], [item["benchmark"] for item in told["performance"]["findings"]]),
                         ("performance_repair", ["perf-1"]))


if __name__ == "__main__":
    unittest.main()
