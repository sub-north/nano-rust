# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A controller job that holds its candidate to the original's performance, one tool call at a time:
the comparison as evidence, the gap and the delivery, the performance repair with its counter, what
its author is told and may read, and the policy's advice.

The switch is stored in the job's configuration as the review's option stores it, right after the
job is submitted: the option itself, and what a review needs before it may be turned on (the test
designers who write the benchmarks), are test_performance_option's. The measurement kernel is
replaced by the record it would return: these tests are about what a job does with a record.
"""
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_next_contract as contracts
import test_original_overlap as overlap
import test_performance_evidence as records
from nanolize import execution as ex
from nanolize import original_overlap, performance, performance_commands, performance_evidence, prompts
from nanolize import rewrite_stages
from nanolize.job_tools import Context, acceptance, authoring, history, invoke, ledger, read_journal, read_state
from nanolize.strategies import advice

SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
# What a repair call is refused with once both performance repairs are spent.
REFUSED = "The owner's limit on performance repairs does not allow this request: it needs 1, 0 are left (2 of 2 used)"
GAP = performance_evidence.GAP
UNMEASURED = performance_evidence.UNMEASURED  # the gap of what was not measured: nothing ran slower
CONTRACT = {**records.CONTRACT, "original_git_head": "0" * 40}
SLOWER = records.record(  # one timed benchmark of the core ran 43% slower than the original
    records.benchmark(1, "slower", capability="core", slower_percent=43.0, allowed_percent=20),
    records.benchmark(2, "passed", capability="core", slower_percent=3.0, allowed_percent=20))
PASSED = records.record(records.benchmark(1, capability="core", slower_percent=1.0, allowed_percent=20),
                        records.benchmark(2, capability="core", slower_percent=3.0, allowed_percent=20), status="passed")


class Judged(contracts.NextJob):
    """A frozen controller job whose owner turned performance acceptance on (``settings`` None: off)."""
    settings = SETTINGS

    def setUp(self):
        super().setUp()
        # The job's frozen benchmarks, which the freeze side writes; a comparison is given by each test.
        self.enterContext(patch.object(performance, "contract", return_value=CONTRACT))

    def direct_job(self, controller, key="direct"):
        job, config = fixture.ExecutionTests.direct_job(self, controller, key)
        if self.settings is not None:
            config["performance"] = dict(self.settings)
            ex._save(Path(config["job_dir"]) / "config.json", config)
        return job, config

    def candidate(self, config, role="implement", mode="success", **params):
        """One author call of ``role`` and its drafts saved as the next candidate, compared in full.
        Each call writes code of its own (a line that names the call): a candidate with the files of an
        earlier one keeps that one's evidence in a controller job (ledger.current), its measurement
        too, and these tests are about what a candidate with new code needs."""
        self.write_runner(mode)
        self.authored = getattr(self, "authored", 0) + 1
        self.runner.write_text(self.runner.read_text() + "(root/'core.py').write_text((root/'core.py').read_text() + "
                               "'# author call %d\\n')\n" % self.authored)
        called = invoke(config, "run_agent", {"role": role, **params})
        self.assertEqual(called["outcome"], "completed", called)
        saved = invoke(config, "save_candidate", {"reason": "The drafts of the " + role + " call"})
        self.assertEqual(saved["outcome"], "done", saved)
        compared = invoke(config, "compare_behavior")
        return called, saved["candidate_id"], compared["outcome"]

    def measure(self, config, found=SLOWER):
        """compare_performance with the kernel's comparison returning ``found``; (result, the kernel's stand-in)."""
        with patch.object(performance, "compare", return_value=found) as compare:
            return invoke(config, "compare_performance"), compare

    def request(self):
        """The newest author request: the feedback its author read."""
        newest = max((self.job_dir / "author-calls").glob("author-request-*.json"), key=lambda path: path.stat().st_mtime)
        return json.loads(newest.read_text())

    def advised(self, config):
        return advice.advise(read_state(config))["next"]

    def events(self):
        """The job's public events, oldest first."""
        return json.loads((self.job_dir / "public.json").read_text())["events"]


class EvidenceTests(Judged):
    def test_nothing_is_measured_until_the_evidence_bound_to_the_candidate_shows_behavior_acceptance(self):
        config = self.frozen()
        before, compare = self.measure(config)  # the worktree is the unchanged original: nothing to compare with
        self.assertEqual((before["outcome"], before["reason"]), ("not_evaluated", "behavior_acceptance_pending"))
        _, candidate, compared = self.candidate(config, mode="regression")
        self.assertEqual(compared, "regressed")
        self.assertEqual(self.advised(config)["action"], "behavior_repair")  # and the advice asks for none
        failing, again = self.measure(config)
        self.assertEqual((failing["outcome"], failing["reason"]), ("not_evaluated", "behavior_acceptance_pending"))
        compare.assert_not_called()
        again.assert_not_called()
        # Why nothing ran is a record like any other: saved, bound to the candidate, and the run page's copy.
        entry, record = ledger.latest(read_state(config), "performance")
        self.assertEqual((entry["id"], entry["candidate"], record), (failing["artifact"], candidate,
                                                                      performance.not_evaluated("behavior_acceptance_pending")))
        self.assertEqual(json.loads((self.job_dir / "attempts" / "1" / "performance.json").read_text()), record)

    def test_a_job_that_froze_no_criterion_says_that_and_not_that_the_acceptance_is_pending(self):
        # Field report: a GPU project's three claims froze no criterion, a leaf without a valid test left the
        # behavior unverified, and the performance step answered "behavior acceptance pending" to the end,
        # as if a measurement waited. What no candidate changes is said first, whatever its evidence shows.
        config = self.frozen()
        none = performance.build_contract(self.root, SETTINGS, "0" * 40, None, [], {"core": "designer_declined"}, 0.0)
        with patch.object(performance, "contract", return_value=none):
            before = invoke(config, "compare_performance")  # the unchanged original, nothing accepted
            _, candidate, compared = self.candidate(config, mode="regression")
            self.assertEqual(compared, "regressed")
            failing = invoke(config, "compare_performance")
        # Before: ("not_evaluated", "behavior_acceptance_pending") for both.
        self.assertEqual([(found["outcome"], found.get("reason"), found["criteria"]) for found in (before, failing)],
                         [("no_criteria", None, 0)] * 2)
        entry, record = ledger.latest(read_state(config), "performance")
        self.assertEqual((entry["candidate"], record["status"], record["benchmarks"]), (candidate, "no_criteria", []))
        self.assertFalse(performance_evidence.waiting(record))  # it stands: no later call measures anything either
        said = [event["message"] for event in self.events() if event["phase"] == "performance"]
        self.assertEqual(said.count("No performance criterion was frozen for this job: no designed benchmark became "
                                    "one, so nothing is measured for this candidate or any other, whatever its "
                                    "behavior comparison shows."), 2)
        self.assertFalse([text for text in said if "Measuring this candidate" in text or "behavior_acceptance_pending" in text])
        # So does a job that froze no contract, or one that cannot be read: each with its own reason.
        with patch.object(performance, "contract", return_value=None):
            absent = invoke(config, "compare_performance")
        with patch.object(performance, "contract", side_effect=ValueError("changed")):
            broken = invoke(config, "compare_performance")
        self.assertEqual([(found["outcome"], found["reason"]) for found in (absent, broken)],
                         [("not_evaluated", "no_contract"), ("not_evaluated", "contract_not_readable")])
        # A contract with a criterion still waits for the acceptance, and says that it waits.
        waits, kernel = self.measure(config)
        self.assertEqual((waits["outcome"], waits["reason"], kernel.call_count), ("not_evaluated", "behavior_acceptance_pending", 0))

    def test_an_accepted_candidate_is_measured_against_the_original_and_the_record_is_bound_to_it(self):
        config = self.frozen()
        _, candidate, compared = self.candidate(config)
        self.assertEqual(compared, "checks_passed")
        result, compare = self.measure(config)
        self.assertEqual(result, performance_evidence.result(SLOWER, result["artifact"]))
        self.assertEqual((result["outcome"], result["failed"]), ("failed", [
            {"id": "perf-1", "capability": "core", "kind": "time", "slower_percent": 43.0, "allowed_percent": 20.0}]))
        # Both arms in one call: the original's own worktree at the commit that holds the benchmark
        # files, and the job's worktree at the sealed candidate's commit.
        given = compare.call_args.kwargs
        head = ex._text_git(self.job_dir / "worktree", "rev-parse", "HEAD")
        self.assertEqual(given["original"], {"root": str(self.job_dir / "original-worktree"), "commit": "0" * 40})
        self.assertEqual(given["candidate"], {"root": str(self.job_dir / "worktree"), "commit": head})
        self.assertEqual(compare.call_args.args[2], CONTRACT)
        state = read_state(config)
        entry, record = ledger.latest(state, "performance")
        self.assertEqual((entry["candidate"], record), (candidate, SLOWER))
        self.assertEqual(json.loads((self.job_dir / "attempts" / "1" / "performance.json").read_text()), SLOWER)
        # The journal, which the controller's context and the run page read, names no file, function or sentence.
        line = json.dumps([op for op in read_journal(self.job_dir) if op.get("tool") == "compare_performance"])
        self.assertFalse([word for word in (*records.PRIVATE, "Parsing") if word in line])
        self.assertIn(("performance", "Measuring this candidate against the original on the frozen performance "
                       "benchmarks, both in one batch on one machine."),
                      [(event["phase"], event["message"]) for event in self.events()])
        # Measured again, the candidate keeps its comparison: a run that would pass does not replace one that failed.
        again, kernel = self.measure(config, PASSED)
        self.assertEqual((again["outcome"], again["repeated"], again["artifact"]), ("failed", True, result["artifact"]))
        kernel.assert_not_called()
        self.assertEqual(ledger.latest(read_state(config), "performance")[1], SLOWER)
        # The next candidate has no record: it needs its own measurement.
        _, repaired, _ = self.candidate(config, "repair")
        self.assertEqual(ledger.latest(read_state(config), "performance"), (None, None))
        self.assertEqual(self.advised(config)["missing"], ["performance"])
        self.assertEqual(advice.step(read_state(config)).tool, "compare_performance")

    def test_a_decided_comparison_is_not_displaced_by_a_call_that_could_not_measure(self):
        config = self.frozen()
        self.candidate(config)
        first, _ = self.measure(config)
        self.assertEqual(first["outcome"], "failed")
        # The controller compares one check again (a screen is no acceptance) and asks for the comparison.
        self.assertNotEqual(invoke(config, "compare_behavior", {"check_names": ["check-1"]})["outcome"], "blocked")
        during, kernel = self.measure(config, PASSED)
        # Before: not_evaluated / behavior_acceptance_pending became the candidate's newest record, the advice
        # after the next full comparison asked for a second measurement, and that reading passed.
        self.assertEqual((during["outcome"], during.get("repeated"), during["artifact"], kernel.call_count),
                         ("failed", True, first["artifact"], 0))
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(ledger.latest(read_state(config), "performance")[1], SLOWER)
        self.assertEqual({key: self.advised(config).get(key) for key in ("action", "missing")},
                         {"action": "performance_repair", "missing": None})
        after, kernel = self.measure(config, PASSED)
        self.assertEqual((after["outcome"], after.get("repeated"), kernel.call_count), ("failed", True, 0))
        self.assertEqual([op.get("outcome") for op in read_journal(self.job_dir) if op.get("tool") == "compare_performance"
                          and op.get("kind") == "op"], ["failed", "failed", "failed"])

    def test_a_comparison_asked_for_too_early_does_not_stand_for_the_measurement(self):
        config = self.frozen()
        self.write_runner()
        invoke(config, "run_agent", {"role": "implement"})
        invoke(config, "save_candidate", {"reason": "The first implementation"})
        early, _ = self.measure(config)  # before the behavior comparison: nothing to measure yet
        self.assertEqual((early["outcome"], early["reason"]), ("not_evaluated", "behavior_acceptance_pending"))
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        # Before: the advice said deliver, with the gap "not measured: behavior not accepted" for an accepted candidate.
        advised = self.advised(config)
        self.assertEqual((advised["action"], advised["missing"]), ("verify", ["performance"]))
        self.assertEqual(advice.step(read_state(config)).tool, "compare_performance")
        result, kernel = self.measure(config)
        self.assertEqual((result["outcome"], kernel.call_count), ("failed", 1))
        self.assertEqual(self.advised(config)["action"], "performance_repair")

    def test_a_candidate_whose_size_was_not_measured_is_not_called_unaccepted(self):
        from nanolize.job_tools import verify
        config = self.frozen()
        self.candidate(config)
        with patch.object(verify, "size_target_allows_delivery", return_value=False):
            result, kernel = self.measure(config)
        self.assertEqual((result["outcome"], result["reason"], kernel.call_count), ("not_evaluated", "size_not_measured", 0))
        self.assertEqual(self.advised(config)["missing"], ["performance"])  # the size is there: it is asked for again

    def test_an_inconclusive_comparison_may_be_made_again(self):
        config = self.frozen()
        self.candidate(config)
        unsure = records.record(records.benchmark(1, "inconclusive", capability="core", reason="too_noisy"),
                                status="inconclusive")
        self.assertEqual(self.measure(config, unsure)[0]["outcome"], "inconclusive")
        self.assertEqual(self.advised(config)["action"], "deliver")  # nothing shows it slower: no repair is asked for
        result, kernel = self.measure(config, PASSED)
        self.assertEqual((result["outcome"], kernel.call_count), ("passed", 1))
        self.assertNotIn("repeated", result)

    def test_a_job_without_a_frozen_contract_says_so_and_measures_nothing(self):
        config = self.frozen()
        self.candidate(config)
        with patch.object(performance, "contract", return_value=None):
            result, compare = self.measure(config)
        self.assertEqual((result["outcome"], result["reason"]), ("not_evaluated", "no_contract"))
        compare.assert_not_called()


# A command claim of the manifest (the project's own benchmark command) and the contract that froze its number.
CLAIM = {"id": "text-speed", "measures": "Tokens per second of the text benchmark.", "argv": [sys.executable, "speed.py"],
         "scripts": ["speed.py"], "gpus": 0,
         "numbers": [{"name": "tokens_per_second", "regex": "speed: ([0-9.]+)", "direction": "higher", "tolerance_percent": 10}]}


def frozen_claim(figures=(100.0, 100.5, 99.5)):
    """The claim's row as its freeze leaves it when the original printed ``figures``."""
    row, = performance_commands.pending(performance_commands.listed([CLAIM]), {}, 20)
    return performance_commands.frozen(row, {"reason": None, "runs": {"original": [
        {"status": "passed", "exit_code": 0, "seconds": 1.0, "numbers": {"tokens_per_second": figure}, "missing": [],
         "output_truncated": False} for figure in figures]}})


COMMAND_CONTRACT = performance.build_contract(".", SETTINGS, "0" * 40, None, [], {}, 0.0, commands=[frozen_claim()])
COMMANDS = COMMAND_CONTRACT["commands"]


def measured_command(candidate=98.0, verified=True):
    """The record of a comparison of the command claim alone whose candidate printed ``candidate`` tokens per second
    (the original 100): performance.compare's own record, with the runs of the command given in the batch's place."""
    def runs(figure):
        return [{"status": "passed", "exit_code": 0, "seconds": 1.0, "numbers": {"tokens_per_second": figure}, "missing": [],
                 "output_truncated": False}] * 3
    found = {performance_commands.path("text-speed"): {"reason": None, "runs": {"original": runs(100.0), "candidate": runs(candidate)}}}
    place = {"kind": "slurm", "node": {"machine": "x86_64"}}
    with patch.object(performance, "_batches", return_value=(found, {"cpu": place}, None, {})):
        return performance.compare({"performance": SETTINGS}, {}, COMMAND_CONTRACT, original={"root": ".", "commit": "0" * 40},
                                   candidate={"root": ".", "commit": "1" * 40}, deadline=time.time() + 60, verified=verified)


class CommandClaimTests(Judged):
    """A job whose manifest declares the project's own benchmark command: the claim is measured also for a
    candidate whose behavior comparison left gaps, and the record is information that says what it measured."""

    def frozen(self, *arguments, **options):
        # The job's manifest names the claim (the fixture's project has no such script, so it is named once the
        # workspace stands: these tests are about what a job does with the claim's frozen number).
        config = super().frozen(*arguments, **options)
        config["manifest"] = {**config["manifest"], "performance_commands": performance_commands.listed([CLAIM])}
        ex._save(self.job_dir / "config.json", config)
        return config

    def gaps(self):
        """While it lasts, a full comparison that showed no failure is no acceptance: what a retained check
        that stayed unverified, or a leaf without a valid test, makes of it."""
        return patch.object(rewrite_stages, "checks_accepted", return_value=False)

    def test_a_candidate_whose_behavior_has_gaps_is_measured_on_the_command_claims_and_the_record_says_so(self):
        config = self.frozen()
        labelled = measured_command(verified=False)
        with patch.object(performance, "contract", return_value={**CONTRACT, "commands": COMMANDS}):
            _, candidate, compared = self.candidate(config)
            self.assertEqual(compared, "checks_passed")
            with self.gaps():
                # Before: not_evaluated / behavior_acceptance_pending, and no step asked for a comparison.
                self.assertEqual(self.advised(config)["missing"], ["performance"])
                result, compare = self.measure(config, labelled)
                self.assertIs(compare.call_args.kwargs["verified"], False)
                # Information: the number passed, and the answer is no "passed" of the candidate.
                self.assertEqual((result["outcome"], result["behavior"], result["criteria"], result["passed"]),
                                 ("inconclusive", "not_fully_verified", 1, 1))
                claimed, = result["commands"]
                self.assertEqual((claimed["id"], claimed["outcome"], "measures" in claimed), ("text-speed", "passed", False))
                self.assertEqual(claimed["numbers"], [{"name": "tokens_per_second", "direction": "higher", "criterion": True,
                                                       "id": "perf-1", "status": "passed", "slower_percent": 2.0,
                                                       "tolerance_percent": 10, "spread_percent": 0.0,
                                                       "candidate_spread_percent": 0.0, "max_spread_percent": 5.0}])
                entry, record = ledger.latest(read_state(config), "performance")
                self.assertEqual((entry["candidate"], record), (candidate, labelled))
                self.assertIn(("performance", "Measuring this candidate against the original on the project's own benchmark "
                               "commands, both in one batch on one machine. Its behavior is not fully verified, and the "
                               "record says so; the designed benchmarks wait for the behavior acceptance."),
                              [(event["phase"], event["message"]) for event in self.events()])
                # The record stands for this code while its gaps do: the project's command is not run again.
                again, kernel = self.measure(config, measured_command(80.0, verified=False))
                self.assertEqual((again["outcome"], again["repeated"], again["artifact"], kernel.call_count),
                                 ("inconclusive", True, result["artifact"], 0))
                self.assertNotIn("performance", self.advised(config).get("missing") or [])
            # Accepted after all: that record is no comparison of an accepted candidate (its designed benchmarks
            # were never measured), so the measurement is asked for and made in full.
            self.assertEqual(self.advised(config)["missing"], ["performance"])
            full, kernel = self.measure(config, PASSED)
            self.assertEqual((full["outcome"], full.get("repeated"), full.get("behavior"), kernel.call_count),
                             ("passed", None, None, 1))
            self.assertNotIn("verified", kernel.call_args.kwargs)

    def test_only_gaps_and_a_frozen_number_of_a_command_claim_make_that_measurement(self):
        config = self.frozen()
        labelled = measured_command(verified=False)
        none = performance_commands.frozen(frozen_claim(), {"reason": "no_gpu_available"})  # the claim froze no criterion
        with patch.object(performance, "contract", return_value={**CONTRACT, "commands": COMMANDS}):
            # A candidate that fails its behavior is not timed: the next repair replaces it.
            _, _, compared = self.candidate(config, mode="regression")
            self.assertEqual(compared, "regressed")
            failing, kernel = self.measure(config, labelled)
            self.assertEqual((failing["outcome"], failing["reason"], kernel.call_count),
                             ("not_evaluated", "behavior_acceptance_pending", 0))
            self.assertNotIn("performance", self.advised(config).get("missing") or [])
            self.candidate(config, "repair")
        with self.gaps():
            # Gaps alone, and a contract without a criterion of a command claim: the designed benchmarks wait, as before.
            for contract in (CONTRACT, {**CONTRACT, "commands": [none]}):
                with patch.object(performance, "contract", return_value=contract):
                    waits, kernel = self.measure(config, labelled)
                    self.assertEqual((waits["outcome"], waits["reason"], kernel.call_count),
                                     ("not_evaluated", "behavior_acceptance_pending", 0))
                    self.assertNotIn("performance", self.advised(config).get("missing") or [])

    def test_such_a_record_is_information_it_is_no_acceptance_holds_no_delivery_back_and_asks_for_no_repair(self):
        # The review's E-1 and E-6: a labelled record that passed counted as performance acceptance (no gap,
        # rewrite_progress "passed", "Performance preserved" on the delivery's pages), and one that failed left a
        # gap that read "failed, closable, 2 repairs left" where no repair can be a performance repair.
        config = self.frozen()

        def gap(worse):
            report = invoke(config, "evaluate_acceptance")
            self.assertIn(UNMEASURED, report["gaps"])  # such a record establishes nothing: nothing is said to be slower
            detail = report["details"][UNMEASURED]
            self.assertEqual({key: detail[key] for key in ("failed", "status", "behavior", "slower_total", "closable")},
                             {"failed": False, "status": "inconclusive", "behavior": "not_fully_verified",
                              "slower_total": worse, "closable": False})
            # No repair of performance is advised for it, whatever its number showed.
            self.assertNotEqual(self.advised(config).get("action"), "performance_repair")

        with patch.object(performance, "contract", return_value={**CONTRACT, "commands": COMMANDS}):
            self.candidate(config)
            with self.gaps():
                self.assertEqual(self.measure(config, measured_command(70.0, verified=False))[0]["outcome"], "inconclusive")
                gap(1)  # 42.9% worse than the original, allowed 10%: said, and no failure
            _, candidate, _ = self.candidate(config, "repair")  # other code: it has no record
            with self.gaps():
                self.assertEqual(self.measure(config, measured_command(verified=False))[0]["outcome"], "inconclusive")
                gap(0)
                # Delivered with the record whose number passed: no acceptance of performance anywhere.
                invoke(config, "select_candidate", {"candidate_id": candidate, "reason": "The newest candidate"})
                delivered = invoke(config, "deliver", {"reason": "Its behavior has gaps no tool closes"})
            self.assertEqual(delivered["failed"], False)
        result = self.owner.status(self.job["job_id"])["result"]
        measured = result["performance"]
        self.assertEqual((measured["status"], measured["behavior"], measured["passed"], measured["commands"][0]["outcome"]),
                         ("inconclusive", "not_fully_verified", 1, "passed"))  # before: status "passed"
        self.assertEqual(result["rewrite_progress"]["performance_acceptance"], "not_established")  # before: "passed"
        self.assertIn("performance not established: only the project's own benchmark commands were measured, on code whose "
                      "behavior was not fully verified (none of their numbers came out worse than allowed)", result["summary"])
        self.assertNotIn("performance not preserved", result["summary"])

    def test_what_a_gap_and_an_author_are_told_of_a_number_of_a_command_claim(self):
        slower = measured_command(80.0)  # a verified comparison: the candidate is accepted, and 25% worse
        detail = performance_evidence.gap_detail({"performance": SETTINGS}, slower)
        self.assertEqual((detail["status"], detail["slower"], detail["largest_slower_percent"], "behavior" in detail),
                         ("failed", ["perf-1"], 25.0, False))
        self.assertEqual(performance_evidence.gap_words(detail),
                         "performance not preserved: 1 of 1 benchmarks did not hold the original's performance after 0 "
                         "performance repairs (the slowest ran 25% slower, allowed 10%)")
        # What a repair's author is told of the number: which number of which claim, which way is better, how much worse.
        self.assertEqual(performance_evidence.author_feedback({"selection": {"kept": ["core"]}}, slower)["findings"], [
            {"benchmark": "perf-1", "kind": "command", "capabilities": [], "measures": "", "command": "text-speed",
             "number": "tokens_per_second", "direction": "higher", "slower_percent": 25.0, "allowed_percent": 10.0}])


class FreezeTests(Judged):
    """The first design call runs the manifest's command claims on the original (execution._frozen_commands;
    the runs are replaced by what they would return)."""

    def frozen_commands(self, config, held=None, **kernel):
        plan = json.loads((self.job_dir / "plan.json").read_text())
        with patch.object(performance, "contract", return_value=held), \
                patch.object(performance_commands, "freeze", **kernel) as freeze:
            return ex._frozen_commands(config, plan, self.job_dir, self.job_dir / "original-worktree", SETTINGS), freeze

    def test_the_claims_are_run_once_and_one_event_says_which_numbers_became_criteria(self):
        config = self.frozen()
        self.assertEqual(self.frozen_commands(config, return_value={})[0], None)  # a manifest that declares none
        config["manifest"] = {**config["manifest"], "performance_commands": performance_commands.listed([
            {**CLAIM, "numbers": [*CLAIM["numbers"], {"name": "first_token_ms", "json": "first", "direction": "lower",
                                                     "tolerance_percent": 5}]}])}
        steady, jumpy = frozen_claim()["numbers"][0], {
            "name": "first_token_ms", "json": "first", "direction": "lower", "tolerance_percent": 5, "max_spread_percent": 2.5,
            "criterion": False, "reason": "not_stable", "samples": [6.1, 6.19, 6.65], "original": 6.19, "spread_percent": 8.89}
        row = {**frozen_claim(), "numbers": [steady, jumpy]}
        place = {"kind": "local", "node": {"machine": "x86_64"}}
        found, freeze = self.frozen_commands(config, return_value={"rows": [row], "place": place, "seconds": 3.0})
        self.assertEqual((found["rows"], found["place"]), ([row], place))
        pending, = freeze.call_args.args[2]
        self.assertEqual((pending["id"], pending["status"], pending["reason"], [number["name"] for number in pending["numbers"]]),
                         ("text-speed", "not_measured", "freeze_not_run", ["tokens_per_second", "first_token_ms"]))
        said = [(event["message"], event.get("codes")) for event in self.events() if "benchmark commands" in event["message"]]
        self.assertEqual(said, [
            ("Running the project's own benchmark commands on the original to freeze their numbers as performance criteria: "
             "1 command claims, 3 runs.", ["performance_commands_freezing"]),
            ("1 of the 2 numbers of the project's 1 benchmark commands are performance criteria: their repeats on the "
             "original are steady. text-speed.first_token_ms is not stable enough to be a criterion (its repeats on the "
             "original differ by 8.89%, more than the 2.5% allowed).", ["performance_commands_frozen"])])
        # A later call, also the one that takes a design again that did not end, takes them from the contract.
        held = {**CONTRACT, "commands": [row], "commands_place": place}
        again, freeze = self.frozen_commands(config, held, side_effect=AssertionError("run a second time"))
        self.assertEqual((again, freeze.call_count), ({"rows": [row], "place": place}, 0))

    def test_a_freeze_that_cannot_run_leaves_every_claim_without_a_criterion_and_says_so(self):
        config = self.frozen()
        config["manifest"] = {**config["manifest"], "performance_commands": performance_commands.listed([CLAIM])}
        found, _ = self.frozen_commands(config, side_effect=RuntimeError("no node"))
        row, = found["rows"]
        self.assertEqual((row["status"], row["reason"], row["numbers"][0]["criterion"], row["numbers"][0]["reason"], found["place"]),
                         ("not_measured", "trial_unavailable", False, "trial_unavailable", None))
        self.assertIn(("The project's benchmark commands could not be run on the original, so none of their numbers is a "
                       "performance criterion: RuntimeError", ["performance_commands_not_frozen"]),
                      [(event["message"], event.get("codes")) for event in self.events()])
        # A stop of the worker goes up, as from a trial of designed files.
        with self.assertRaises(ex.JobStopped):
            self.frozen_commands(config, side_effect=ex.JobStopped("stopped"))


class UnreadableContractTests(Judged):
    def test_a_contract_that_cannot_be_read_measures_nothing_and_the_job_still_delivers_with_the_gap(self):
        config = self.frozen()
        _, candidate, _ = self.candidate(config)
        unreadable = patch.object(performance, "contract", side_effect=ValueError("The job's performance contract "
                                                                                  "cannot be read: not a performance contract"))
        with unreadable:
            result, compare = self.measure(config)
            self.assertEqual((result["outcome"], result["reason"]), ("not_evaluated", "contract_not_readable"))
            compare.assert_not_called()
            report = invoke(config, "evaluate_acceptance")
            self.assertEqual((report["details"][UNMEASURED]["status"], report["details"][UNMEASURED]["reason"], report["failed"]),
                             ("not_measured", "contract_not_readable", False))
            invoke(config, "select_candidate", {"candidate_id": candidate, "reason": "The only candidate"})
            delivered = invoke(config, "deliver", {"reason": "Nothing can be measured"})
        self.assertEqual(delivered["outcome"], "completed_with_gaps")
        result = self.owner.status(self.job["job_id"])["result"]
        self.assertEqual((result["performance"]["status"], result["performance"]["reason"], result["performance"]["criteria"]),
                         ("not_measured", "contract_not_readable", 0))
        self.assertIn("performance not measured: the job's performance contract cannot be read", result["summary"])


class DeliveryTests(Judged):
    def test_a_slower_candidate_has_the_gap_in_the_delivery_profile_alone_and_it_is_never_a_failure(self):
        config = self.frozen()
        _, candidate, _ = self.candidate(config)
        unmeasured = invoke(config, "evaluate_acceptance")
        self.assertEqual(unmeasured["details"][UNMEASURED]["status"], "not_measured")
        self.measure(config)
        self.assertEqual(invoke(config, "evaluate_acceptance", {"profile": "behavior"})["outcome"], "passed")
        report = invoke(config, "evaluate_acceptance")
        self.assertIn(GAP, report["gaps"])
        # closable: a performance repair is left, so a delivery that requires the best reachable status waits for it.
        self.assertEqual(report["details"][GAP], {
            "failed": False, "status": "failed", "slower": ["perf-1"], "slower_total": 1, "criteria": 2, "widened": 0,
            "largest_slower_percent": 43.0, "allowed_percent": 20.0, "repairs": {"used": 0, "max": 2}, "closable": True})
        self.assertFalse(report["failed"])
        self.assertLess(acceptance.GAPS.index("original_checks_not_verified"), acceptance.GAPS.index(GAP))
        self.assertLess(acceptance.GAPS.index(GAP), acceptance.GAPS.index("code_size_not_measured"))
        # Delivered as it is: completed with gaps, never a failure, and nothing is pushed for it.
        only = {"profile": "delivery", "outcome": "incomplete", "failed": False, "gaps": [GAP],
                "details": {GAP: report["details"][GAP]}, "binding": {"candidate": candidate}}
        self.assertEqual({key: value for key, value in acceptance.delivery({**config, "publish_remote": "origin"}, only).items()
                          if key != "acceptance"}, {"outcome": "completed_with_gaps", "publication": "blocked_performance"})
        invoke(config, "select_candidate", {"candidate_id": candidate, "reason": "The only candidate"})
        delivered = invoke(config, "deliver", {"reason": "The owner's repairs are not spent, and I deliver anyway"})
        self.assertEqual((delivered["outcome"], delivered["failed"]), ("completed_with_gaps", False))
        public = self.owner.status(self.job["job_id"])
        self.assertEqual(public["status"], "completed_with_gaps")
        result = public["result"]
        self.assertEqual(result["performance"], performance_evidence.public(config, {"selection": {"kept": ["app", "core", "extra"]}},
                                                                            SLOWER, CONTRACT, {}))
        self.assertEqual((result["performance"]["status"], result["performance"]["slower"]), ("failed", 1))
        self.assertEqual({key: result["rewrite_progress"][key] for key in (
            "performance_acceptance", "performance_repair_attempts", "max_performance_repairs")},
            {"performance_acceptance": "not_preserved", "performance_repair_attempts": 0, "max_performance_repairs": 2})
        self.assertIn("performance not preserved: 1 of 2 benchmarks", result["summary"])
        text = json.dumps(public)
        self.assertFalse([word for word in (*records.PRIVATE, "Parsing") if word in text])

    def test_a_candidate_that_holds_the_originals_performance_has_no_gap(self):
        config = self.frozen()
        _, candidate, _ = self.candidate(config)
        self.assertEqual(self.measure(config, PASSED)[0]["outcome"], "passed")
        report = invoke(config, "evaluate_acceptance")
        self.assertNotIn(GAP, report["gaps"])
        invoke(config, "select_candidate", {"candidate_id": candidate, "reason": "The only candidate"})
        invoke(config, "deliver", {"reason": "Accepted and as fast as the original"})
        result = self.owner.status(self.job["job_id"])["result"]
        self.assertEqual((result["performance"]["status"], result["rewrite_progress"]["performance_acceptance"]),
                         ("passed", "passed"))


class RepairTests(Judged):
    def test_a_repair_of_a_slower_accepted_candidate_is_a_performance_repair_counted_apart_up_to_the_owners_limit(self):
        config = self.frozen()
        self.candidate(config)
        self.measure(config)
        self.assertEqual({key: self.advised(config)[key] for key in ("action", "reason")},
                         {"action": "performance_repair", "reason": "retrying_performance"})
        step = advice.step(read_state(config))
        self.assertEqual((step.tool, step.params), ("run_agent", {"role": "repair"}))
        called, _, _ = self.candidate(config, "repair")
        self.assertEqual((called["role"], called["mode"]), ("repair", "performance_repair"))
        progress = ex._progress(config)
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"], progress["performance_repair_attempts"]),
                         (2, 0, 1))
        self.assertEqual(history.job(read_state(config))["performance_repair_attempts"], 1)
        self.assertIn("The configured agent is making its implementation as fast as the original on the measured workloads.",
                      [event["message"] for event in self.events()])
        self.measure(config)
        self.assertEqual(self.candidate(config, "repair")[0]["mode"], "performance_repair")
        self.measure(config)
        # Both repairs are spent and it is still slower: one more is refused, and the advice is the delivery.
        refused = invoke(config, "run_agent", {"role": "repair"})
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", REFUSED))
        self.assertEqual(ex._progress(config)["performance_repair_attempts"], 2)
        self.assertEqual({key: self.advised(config)[key] for key in ("action", "reason", "stop_reason")},
                         {"action": "deliver", "reason": "performance_repair_limit_reached", "stop_reason": None})
        report = invoke(config, "evaluate_acceptance")
        self.assertEqual(report["details"][GAP]["repairs"], {"used": 2, "max": 2})

    def test_a_repair_of_behavior_is_told_the_count_criteria_its_comparison_showed_failing(self):
        # The count files ran with the comparison (performance.count_benchmarks reads them from it): what they
        # showed is known while the behavior is repaired, before anything is measured.
        config = self.frozen()
        counted = [records.benchmark(3, "slower", kind="count", capability="core", reason="bound_exceeded"),
                   records.benchmark(4, "passed", kind="count", capability="core")]
        with patch.object(performance, "count_benchmarks", return_value=counted):
            self.candidate(config, mode="regression")
            called, _, compared = self.candidate(config, "repair")
            feedback = self.request()
            self.assertEqual((called["mode"], bool(feedback["failed_obligations"]), compared),
                             ("behavior_repair", True, "checks_passed"))
            self.assertEqual(feedback["performance"], {
                "status": "not_measured", "omitted_findings": 0,
                "findings": [{"benchmark": "perf-3", "kind": "count", "capabilities": ["core"],
                              "measures": "Parsing a 20,000-line text into rows, case 3.", "result": "bound_exceeded"}],
                "counted": prompts.text("author.feedback.performance.counted"),
                "scope": prompts.text("author.feedback.performance.scope")})
            # It is a repair of behavior, counted as one: no performance repair is spent on what one call repairs.
            progress = ex._progress(config)
            self.assertEqual((progress["repair_attempts"], progress.get("performance_repair_attempts", 0)), (1, 0))
            # The repaired candidate keeps the behavior and was not measured yet: a repair of it has nothing
            # of the behavior to repair and is told no finding. The count criteria that still fail are the
            # performance repair's, after the measurement, with what was timed.
            self.candidate(config, "repair")
            self.assertNotIn("performance", self.request())
            # A request for some capabilities (one scope of a split) reads the findings of those alone.
            self.candidate(config, mode="regression")
            self.candidate(config, "repair", mode="regression", capabilities=["extra"])
            self.assertNotIn("performance", self.request())
            self.candidate(config, "repair", capabilities=["core"])
            self.assertEqual([item["benchmark"] for item in self.request()["performance"]["findings"]], ["perf-3"])

    def test_the_author_of_a_performance_repair_is_told_what_was_measured_and_reads_the_failed_capabilitys_original_first(self):
        config = self.frozen()
        self.candidate(config)
        first = self.request()
        self.assertNotIn("performance", first)  # nothing was measured when the first implementation was written
        self.measure(config)
        self.candidate(config, "repair")
        feedback = self.request()
        self.assertEqual(feedback["performance"], performance_evidence.author_feedback(
            {"selection": {"kept": ["app", "core", "extra"]}}, SLOWER, 1))
        self.assertEqual(feedback["performance"]["findings"], [{
            "benchmark": "perf-1", "kind": "time", "capabilities": ["core"],
            "measures": "Parsing a 20,000-line text into rows, case 1.", "slower_percent": 43.0, "allowed_percent": 20.0}])
        strategy = feedback["repair_strategy"]
        self.assertEqual((strategy["phase"], strategy["priority"], strategy["instruction"]),
                         ("performance_repair", ["retained_behavior", "performance", "source_configuration_tokens"],
                          prompts.text("author.feedback.performance_repair")))
        # A failed benchmark is a failed check of its capability: of the original files the call is lent, that
        # capability's come first, and the index says what they are for (source_reference.asked reads the findings).
        from nanolize import source_reference
        (self.job_dir / "authoring" / ".nanolize-rewrite" / "feedback.json").write_text(json.dumps(feedback))
        asked = source_reference.asked(self.job_dir / "authoring")
        self.assertEqual((asked["capabilities"], asked["first"], asked["performance"]), (None, ["core"], True))
        self.assertEqual(source_reference.describe(ex._read(self.job_dir / "plan.json"), first=asked["first"], performance=True,
                                                   sealed=source_reference.sealed(self.job_dir))["use"],
                         prompts.text("author.source_reference.use.performance"))
        self.assertEqual([(call["mode"], call["files"]) for call in source_reference.granted(self.job_dir)["calls"]],
                         [("initial", 2), ("performance_repair", 2)])  # the whole selection: core.py and extra.py
        self.assertNotIn("source_reference", feedback)
        text = json.dumps(feedback)
        self.assertFalse([word for word in records.PRIVATE if word in text])
        prompt = (self.job_dir / "runner.log").read_text() if (self.job_dir / "runner.log").is_file() else ""
        self.assertNotIn("bench_parse", prompt)

    def test_an_optimization_of_code_whose_comparison_failed_is_told_the_failed_benchmarks(self):
        # Three optimizations, a number of the owner's: under the default one that could only be for size is
        # refused while the job has made no performance repair (advice.size_only).
        config = self.frozen(max_optimization_attempts=3)
        self.candidate(config)
        self.measure(config)
        # A call that is neither a repair nor an optimization reads the status and no finding: a reviewer's.
        ctx = Context(config, read_state(config), "owner")
        told = authoring.request_feedback(ctx, authoring.request(ctx, "reviewer", None, None, None))
        self.assertEqual(set(told["performance"]), {"status", "scope"})
        # An optimize call for some capabilities is told the failed benchmarks of those: it is lent their
        # original files and leaves the files of others alone. Before, a call for a capability whose
        # benchmarks passed read the other capability's benchmark as what the call is for, against its rule
        # to leave the files of other capabilities as they are. Such a call reads the status alone now, and
        # by its instruction is for size.
        own = authoring.request_feedback(ctx, authoring.request(ctx, "optimize", None, ["core"], None))["performance"]
        self.assertEqual(([item["benchmark"] for item in own["findings"]], own["omitted_findings"]), (["perf-1"], 0))
        other = authoring.request_feedback(ctx, authoring.request(ctx, "optimize", None, ["extra"], None))["performance"]
        self.assertEqual(other, {"status": "failed", "scope": prompts.text("author.feedback.performance.scope")})
        self.write_runner()
        self.assertEqual(invoke(config, "run_agent", {"role": "optimize"})["mode"], "task_optimization")
        feedback = self.request()
        # The stage's instruction says that the call is for the failed benchmarks its findings list, so it
        # reads them as a performance repair does. Before: the status alone, under an instruction to speed up
        # "the benchmarks that still run slower", which nothing named. It is no performance repair: none is
        # spent, so both of the owner's are still left after it.
        self.assertEqual(feedback["performance"], performance_evidence.author_feedback(
            {"selection": {"kept": ["app", "core", "extra"]}}, SLOWER, 2))
        self.assertEqual([(item["benchmark"], item["capabilities"]) for item in feedback["performance"]["findings"]],
                         [("perf-1", ["core"])])
        strategy = feedback["repair_strategy"]
        self.assertEqual((strategy["phase"], strategy["priority"], strategy["instruction"]),
                         ("task_optimization", ["retained_behavior", "performance", "source_configuration_tokens"],
                          prompts.text("author.feedback.task_optimization")))
        self.assertIn("Where this feedback's performance lists findings, the call is for those failed benchmarks",
                      strategy["instruction"])
        progress = ex._progress(config)
        self.assertEqual((progress["optimization_attempts"], progress.get("performance_repair_attempts", 0)), (1, 0))
        # Of the original files it is lent, the failed capability's come first, and the index says what for.
        from nanolize import source_reference
        (self.job_dir / "authoring" / ".nanolize-rewrite" / "feedback.json").write_text(json.dumps(feedback))
        asked = source_reference.asked(self.job_dir / "authoring")
        self.assertEqual((asked["capabilities"], asked["first"], asked["performance"]), (None, ["core"], True))
        self.assertEqual([call["mode"] for call in source_reference.granted(self.job_dir)["calls"]],
                         ["initial", "task_optimization"])
        self.assertNotIn("source_reference", feedback)
        self.assertFalse([word for word in records.PRIVATE if word in json.dumps(feedback)])
        # An optimization of code whose comparison passed has no failed benchmark to read: it is for size.
        self.candidate(config, "optimize")
        self.measure(config, PASSED)
        self.write_runner()
        self.assertEqual(invoke(config, "run_agent", {"role": "optimize"})["mode"], "task_optimization")
        self.assertEqual(self.request()["performance"],
                         {"status": "passed", "scope": prompts.text("author.feedback.performance.scope")})

    def test_what_a_performance_repair_writes_is_compared_with_the_original_like_any_other_call(self):
        # An original with enough code to judge (the overlap tests'), and a first author with code of its own.
        (self.root / "core.py").write_text(overlap.ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.original_head, self.original_source = self.git("rev-parse", "HEAD"), overlap.ORIGINAL.encode()

        def author(body):
            self.runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\n"
                                   "(Path(sys.argv[1]) / 'core.py').write_text(%r)\n" % body)
        config = self.frozen(original_overlap=overlap.REFUSING)  # a job whose owner has drafts over the limits sent back
        author(overlap.OWN)
        self.assertEqual(invoke(config, "run_agent", {"role": "implement"})["outcome"], "completed")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "Its own code"})["outcome"], "done")
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.measure(config)
        # The repair's author writes down the original, which it was lent to read how the work is done.
        author(overlap.ORIGINAL)
        self.assertEqual(invoke(config, "run_agent", {"role": "repair"})["mode"], "performance_repair")
        refused = invoke(config, "save_candidate", {"reason": "The drafts of the repair call"})
        self.assertEqual((refused["outcome"], refused["reason"]), ("rejected", original_overlap.REASON))


    def test_a_performance_repair_that_starts_from_drafts_a_save_sent_back_still_reads_what_was_measured(self):
        (self.root / "core.py").write_text(overlap.ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.original_head, self.original_source = self.git("rev-parse", "HEAD"), overlap.ORIGINAL.encode()

        def author(body):
            self.runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\n"
                                   "(Path(sys.argv[1]) / 'core.py').write_text(%r)\n" % body)
        config = self.frozen(original_overlap=overlap.REFUSING)
        author(overlap.OWN)
        invoke(config, "run_agent", {"role": "implement"})
        invoke(config, "save_candidate", {"reason": "Its own code"})
        invoke(config, "compare_behavior")
        self.measure(config)
        author(overlap.ORIGINAL)
        self.assertEqual(invoke(config, "run_agent", {"role": "repair"})["mode"], "performance_repair")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "The repair's drafts"})["outcome"], "rejected")
        # The drafts are no longer the candidate. The next repair is charged as a performance repair all the
        # same, so it reads the candidate's findings (before: none).
        author(overlap.OWN + "\n# rewritten\n")
        self.assertEqual(invoke(config, "run_agent", {"role": "repair"})["mode"], "performance_repair")
        feedback = self.request()
        self.assertEqual(([item["benchmark"] for item in feedback["performance"]["findings"]],
                          feedback["performance"]["repairs_left"]), (["perf-1"], 0))
        self.assertEqual(feedback["repair_strategy"]["phase"], "performance_repair")
        from nanolize import source_reference
        self.assertEqual([call["mode"] for call in source_reference.granted(self.job_dir)["calls"]],
                         ["initial", "performance_repair", "performance_repair"])
        self.assertEqual(ex._progress(config)["performance_repair_attempts"], 2)


class AdviceTests(Judged):
    def test_an_optimization_that_slows_a_benchmark_the_accepted_candidate_passed_is_undone_and_the_next_one_is_told(self):
        config = self.frozen(max_optimization_attempts=3)  # the owner's own number: no performance repair comes first
        _, first, _ = self.candidate(config)
        self.measure(config, PASSED)
        _, second, compared = self.candidate(config, "optimize")
        self.assertEqual(compared, "checks_passed")
        self.measure(config)
        advised = self.advised(config)
        self.assertEqual((advised["action"], advised["reason"], advised["restore"]),
                         ("restore", "restoring_accepted_candidate", first))
        rows = {row["candidate"]: row["performance"] for row in advice.advise(read_state(config))["candidates"]}
        self.assertEqual(rows, {first: "passed", second: "failed"})
        step = advice.step(read_state(config))
        self.assertEqual((step.tool, step.params["candidate_id"]), ("restore_candidate", first))
        self.assertEqual(invoke(config, step.tool, step.params)["outcome"], "done")
        policy = advice.policy_progress(read_state(config))
        self.assertEqual(policy["failed_optimizations"], [{
            "attempt": 2, "phase": "task_optimization", "reason": "performance_not_preserved", "failed_checks": [],
            "failed_benchmarks": ["perf-1"]}])
        # The restored candidate has the files of the first one, so it keeps that one's evidence, its measurement
        # too (ledger.current): nothing is missing, and asked again the tool returns the record and measures
        # nothing. Before the merge with the controller's evidence of the current code it was measured again.
        self.assertNotEqual(self.advised(config)["action"], "verify")
        with patch.object(performance, "compare", side_effect=AssertionError("measured again")):
            again = invoke(config, "compare_performance")
        self.assertEqual((again["outcome"], again["repeated"]), ("passed", True))
        # The next optimization is told which benchmarks to keep.
        self.write_runner()
        invoke(config, "run_agent", {"role": "optimize"})
        self.assertEqual(self.request()["repair_strategy"]["reverted_performance"], ["perf-1"])

    def test_a_performance_repair_that_breaks_behavior_is_undone_and_stays_counted(self):
        config = self.frozen()
        _, first, _ = self.candidate(config)
        self.measure(config)
        _, second, compared = self.candidate(config, "repair", mode="regression")
        self.assertEqual(compared, "regressed")
        advised = self.advised(config)  # decided without a measurement: a candidate that fails its behavior is not timed
        self.assertEqual((advised["action"], advised["reason"], advised["restore"]),
                         ("restore", "restoring_accepted_candidate", first))
        step = advice.step(read_state(config))
        invoke(config, step.tool, step.params)
        invoke(config, "compare_behavior")
        self.measure(config)
        # From the restored candidate the second, and last, performance repair may follow.
        self.assertEqual(self.advised(config)["action"], "performance_repair")
        self.assertEqual(ex._progress(config)["performance_repair_attempts"], 1)
        self.assertEqual(self.candidate(config, "repair")[0]["mode"], "performance_repair")
        self.assertEqual(ex._progress(config)["performance_repair_attempts"], 2)

    def test_the_evidence_tools_answer_before_the_first_candidate_as_in_a_job_without_the_switch(self):
        config = self.frozen()
        self.write_runner()
        self.assertEqual(invoke(config, "run_agent", {"role": "implement"})["outcome"], "completed")  # drafts, no candidate
        self.assertIsNone(ledger.candidate(read_state(config)))
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")  # the unchanged original
        self.assertEqual(self.measure(config)[0]["outcome"], "not_evaluated")
        # The evidence tools are these two, run_checks and check_installation: a job has no tool that assesses tasks.
        with self.assertRaisesRegex(ValueError, "Unknown job tool: compare_task_effort"):
            invoke(config, "compare_task_effort")


class ContextTests(Judged):
    def test_the_controllers_context_says_what_the_owner_allows_and_what_is_spent(self):
        from nanolize.strategies import controller
        config = self.frozen()
        state = read_state(config)
        self.assertEqual(controller._performance(state), {"performance": {
            "tolerance_percent": 20, "max_repairs": 2, "repairs_used": 0, "repairs_left": 2, "criteria": 6}})
        self.assertIn("compare_performance", [item["name"] for item in controller._tools(state)])


if __name__ == "__main__":
    unittest.main()
