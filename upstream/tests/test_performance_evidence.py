# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job makes of a finished performance comparison: who reads what of the record."""
import json
import time
import unittest
from unittest.mock import patch

from nanolize import performance, performance_evidence as evidence

ON = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
PLAN = {"selection": {"kept": ["reader", "writer"]}}
# What only the owner may read of a benchmark: its file, its function and every time of the original.
PRIVATE = ("bench_parse", "tests/nanolize_contracts", "bench_parse_large", "test_one_write_per_record", "0.0173")


def benchmark(number, status="passed", kind="time", capability="reader", criterion=True, **fields):
    return {"id": "perf-" + str(number), "kind": kind, "capability": capability, "criterion": criterion,
            "status": status, "file": "tests/nanolize_contracts/reader/bench_parse.py",
            "function": "bench_parse_large" if kind == "time" else "test_one_write_per_record",
            "measures": "Parsing a 20,000-line text into rows, case " + str(number) + ".",
            "seconds": {"original": 0.0173, "original_again": 0.0175, "candidate": 0.0247},
            "samples": {"original": [0.0173], "original_again": [0.0175], "candidate": [0.0247]}, **fields}


def record(*benchmarks, status="failed", **fields):
    """A comparison's record as the kernel writes it (contracts/performance-api.md, section 3)."""
    criteria = [item for item in benchmarks if item["criterion"]]
    slower = [item["slower_percent"] for item in criteria if item["status"] == "slower" and "slower_percent" in item]
    return {"schema_version": 1, "operation": "performance_comparison", "status": status, "tolerance_percent": 20,
            "repetitions": 5, "place": {"kind": "slurm", "node": {"machine": "x86_64"}}, "benchmarks": list(benchmarks),
            "summary": {"benchmarks": len(benchmarks), "criteria": len(criteria),
                        **{key: sum(item["status"] == key for item in criteria)
                           for key in ("passed", "slower", "error", "timed_out", "inconclusive")},
                        "not_criteria": len(benchmarks) - len(criteria),
                        "widened": sum(item.get("widened") is True for item in criteria),
                        "largest_slower_percent": max(slower) if slower else None},
            "duration_seconds": 12.5, **fields}


FAILED = record(
    benchmark(1, "slower", slower_percent=43.0, allowed_percent=20, widened=False, clock="wall"),
    benchmark(2, "measured", criterion=False, reason="slowdown_not_detected", slower_percent=2.0),
    benchmark(3, "slower", kind="count", capability="writer", reason="bound_exceeded"),
    benchmark(4, "error", error_type="RecursionError"),
    benchmark(5, "passed", slower_percent=4.0, allowed_percent=25, widened=True, clock="processor"),
    benchmark(6, "timed_out", capability="writer"),
    benchmark(7, "slower", slower_percent=88.5, allowed_percent=20, clock="processor"))
CONTRACT = {"summary": {"benchmarks": 7, "criteria": 6, "not_criteria": {"slowdown_not_detected": 1}, "widened": 0,
                        "leaves": 3, "leaves_without_criteria": 1}, "validation_seconds": 41.2}


def command_record(candidates=(80.0, 81.0, 79.0), first=(5.5, 5.4, 5.6), verified=True):
    """A contract with one command claim (the project's own benchmark command, performance_commands) and the record
    of a comparison of it: the candidate printed ``candidates`` tokens per second and ``first`` milliseconds. The
    record is performance.compare's own; only the runs of the command are given in the batch's place."""
    from nanolize import performance_commands as commands
    claim, = commands.listed([{
        "id": "text-speed", "measures": "Tokens per second of the text benchmark.", "argv": ["python", "bench/speed.py"],
        "scripts": ["bench/speed.py"],
        "numbers": [{"name": "tokens_per_second", "regex": "([0-9.]+) tok/s", "direction": "higher", "tolerance_percent": 10},
                    {"name": "first_token_ms", "json": "first", "direction": "lower", "tolerance_percent": 2}]}])

    def runs(speeds, firsts):
        return [{"status": "passed", "exit_code": 0, "seconds": 40.0, "numbers": {"tokens_per_second": speed, "first_token_ms": ms},
                 "missing": [], "output_truncated": False} for speed, ms in zip(speeds, firsts)]
    original = runs((100.0, 101.5, 100.5), (6.1, 6.19, 6.65))  # the second number repeats to 8.9%: no criterion at 1%
    row, = commands.pending([claim], {}, 20)
    contract = performance.build_contract(".", ON["performance"], "0" * 40, None, [], {}, 0.0,
                                          commands=[commands.frozen(row, {"reason": None, "runs": {"original": original}})])
    found = {commands.path("text-speed"): {"reason": None, "runs": {"original": original, "candidate": runs(candidates, first)}}}
    place = {"kind": "slurm", "node": {"machine": "x86_64", "gpu": ["Model A 80GB"]}}
    with patch.object(performance, "_batches", return_value=(found, {"gpu": place}, None, {})):
        return contract, performance.compare(ON, {}, contract, original={"root": ".", "commit": "0" * 40},
                                             candidate={"root": ".", "commit": "1" * 40}, deadline=time.time() + 60,
                                             verified=verified)


class CommandClaimTests(unittest.TestCase):
    """What the views make of the command claims of a record: every number with the figures of both sides."""

    def test_the_tools_answer_lists_each_number_with_both_sides_and_holds_nothing_that_is_the_owners(self):
        contract, slower = command_record()
        result = evidence.result(slower, "performance-3")
        self.assertEqual((result["outcome"], result["criteria"], result["slower"], result["not_criteria"]), ("failed", 1, 1, 1))
        self.assertEqual(result["failed"], [{"id": "perf-1", "capability": None, "kind": "command", "command": "text-speed",
                                             "number": "tokens_per_second", "direction": "higher", "slower_percent": 25.6,
                                             "allowed_percent": 10.0}])
        self.assertEqual(result["commands"], [{
            "id": "text-speed", "status": "measured", "compared": True, "gpus": 1, "repeats": 3, "criteria": 1,
            "outcome": "slower", "numbers": [
                {"name": "tokens_per_second", "direction": "higher", "criterion": True, "id": "perf-1", "status": "slower",
                 "slower_percent": 25.6, "tolerance_percent": 10, "spread_percent": 1.49,
                 "candidate_spread_percent": 2.5, "max_spread_percent": 5.0},
                {"name": "first_token_ms", "direction": "lower", "criterion": False, "id": "perf-2", "status": "measured",
                 "reason": "not_stable", "slower_percent": -11.1, "tolerance_percent": 2,
                 "spread_percent": 8.89, "candidate_spread_percent": 3.64, "max_spread_percent": 1.0}]}])
        self.assertNotIn("behavior", result)
        for view in (result, evidence.attempt_summary(slower)):
            self.assertFalse([word for word in ("Tokens per second", "bench/speed.py", "tok/s", "samples") if word in json.dumps(view)])
        # No figure of the original is in the answer the controller reads; the run page's summary of the attempt has both.
        self.assertFalse([word for word in ("100.5", "6.19", "80.0") if word in json.dumps(result)])
        self.assertEqual([(number["original"], number["candidate"]) for number in evidence.attempt_summary(slower)["commands"][0]["numbers"]],
                         [(100.5, 80.0), (6.19, 5.5)])
        # A criterion that failed without a difference says how: the candidate's figure is not a positive number.
        _, zero = command_record(candidates=(0.0, 0.0, 0.0))
        self.assertEqual(evidence.result(zero, "performance-4")["failed"], [
            {"id": "perf-1", "capability": None, "kind": "command", "command": "text-speed", "number": "tokens_per_second",
             "direction": "higher", "result": "not_positive"}])
        # What a remembered candidate keeps of it, and when a later one is worse: as for a timed benchmark.
        self.assertEqual(evidence.slower_by(slower), {"perf-1": 25.6})
        remembered = {"performance": "failed", "slower": {"perf-1": 25.6}}
        _, worse = command_record(candidates=(60.0, 60.0, 60.0))
        self.assertEqual([evidence.worse(ON, {"performance": found}, remembered) for found in (slower, worse)], [[], ["perf-1"]])

    def test_the_delivery_shows_the_claims_with_their_sentence_and_a_public_view_keeps_what_has_its_form(self):
        contract, slower = command_record()
        shown = evidence.public(ON, PLAN, slower, contract)
        self.assertEqual((shown["status"], shown["benchmarks"], shown["criteria"], shown["slower"], shown["gpu_models"]),
                         ("failed", 2, 1, 1, ["Model A 80GB"]))
        claimed, = shown["commands"]
        self.assertEqual((claimed["measures"], claimed["outcome"], [number["name"] for number in claimed["numbers"]]),
                         ("Tokens per second of the text benchmark.", "slower", ["tokens_per_second", "first_token_ms"]))
        self.assertEqual(evidence.public_view(shown)["commands"], shown["commands"])
        self.assertEqual(evidence.public_view(json.loads(json.dumps(shown))), evidence.public_view(shown))
        # Where no comparison ran the claims are the contract's: what the freeze showed of the original.
        for found in (None, performance.not_evaluated("behavior_acceptance_pending")):
            frozen, = evidence.public(ON, PLAN, found, contract)["commands"]
            self.assertEqual((frozen["status"], frozen["compared"], "outcome" in frozen), ("measured", False, False))
            self.assertEqual([{key: number.get(key) for key in ("name", "criterion", "original", "spread_percent", "reason", "status")}
                              for number in frozen["numbers"]],
                             [{"name": "tokens_per_second", "criterion": True, "original": 100.5, "spread_percent": 1.49,
                               "reason": None, "status": None},
                              {"name": "first_token_ms", "criterion": False, "original": 6.19, "spread_percent": 8.89,
                               "reason": "not_stable", "status": None}])
        # A row another process wrote is shown field by field, and one that names no claim not at all.
        odd = [None, {"id": "Not An Id", "status": "measured"}, {"id": "x", "status": "frozen"},
               {"id": "ok", "status": "measured", "compared": True, "gpus": 99, "repeats": "3", "outcome": "faster",
                "measures": "A\nsentence  on two lines.", "reason": "Not A Code",
                "numbers": [None, {"name": "Bad Name", "direction": "lower"}, {"name": "n", "direction": "sideways"},
                            {"name": "n", "direction": "lower", "criterion": "yes", "status": "great", "original": float("nan"),
                             "candidate": "7", "slower_percent": 3, "id": "perf-0"}]}]
        self.assertEqual(evidence.command_rows(odd), [{
            "id": "ok", "status": "measured", "compared": True, "gpus": 0, "criteria": 0, "measures": "A sentence on two lines.",
            "numbers": [{"name": "n", "direction": "lower", "criterion": False, "slower_percent": 3}]}])
        self.assertEqual(evidence.command_rows("x"), [])

    def test_a_record_of_the_command_claims_alone_says_in_every_view_that_the_behavior_was_not_fully_verified(self):
        contract, passed = command_record(candidates=(99.0, 100.0, 101.0), verified=False)
        self.assertTrue(evidence.unverified(passed))
        self.assertTrue(evidence.waiting(passed))  # no comparison of the candidate once it is accepted
        self.assertFalse(evidence.unverified(command_record()[1]))
        views = (evidence.result(passed, "a"), evidence.attempt_summary(passed), evidence.public(ON, PLAN, passed, contract),
                 evidence.public_view(evidence.public(ON, PLAN, passed, contract)))
        self.assertEqual([view["behavior"] for view in views], ["not_fully_verified"] * 4)
        self.assertEqual(evidence.public_view({"status": "passed", "behavior": "anything else"}), {"status": "passed"})
        # It is information. The number passed and is shown as that, and no view calls the comparison passed: it
        # is no acceptance of the candidate's performance, the gap stands, and nothing ranks a candidate by it.
        # (Before: status "passed", acceptance "passed", no gap, so the delivery said "performance preserved".)
        self.assertEqual([view.get("status", view.get("outcome")) for view in views], ["inconclusive"] * 4)
        self.assertEqual([(view["passed"], view["commands"][0]["outcome"]) for view in views], [(1, "passed")] * 4)
        self.assertEqual((evidence.status(passed), evidence.acceptance(passed), evidence.missed(ON, passed)),
                         ("inconclusive", "not_established", True))
        self.assertEqual((evidence.progress_fields(ON, passed, {})["performance_acceptance"], evidence.remembered(ON, {"performance": passed})),
                         ("not_established", "not_measured"))
        detail = evidence.gap_detail(ON, passed)
        self.assertEqual((detail["status"], detail["behavior"], detail["slower"]), ("inconclusive", "not_fully_verified", []))
        self.assertEqual(evidence.gap_words(detail),
                         "performance not established: only the project's own benchmark commands were measured, on code "
                         "whose behavior was not fully verified (none of their numbers came out worse than allowed)")
        # So for a record that calls itself passed or failed beside the label (a job of the first version with
        # command claims wrote such records): no reader takes it for an acceptance or a failure.
        for said in ("passed", "failed"):
            old = {**passed, "status": said}
            self.assertEqual((evidence.status(old), evidence.acceptance(old), evidence.missed(ON, old), evidence.result(old, "a")["outcome"],
                              evidence.progress_fields(ON, old, {})["performance_acceptance"], evidence.public(ON, PLAN, old, contract)["status"],
                              evidence.attempt_summary(old)["status"], evidence.verdict(ON, {"performance": old})["status"]),
                             ("inconclusive", "not_established", True, "inconclusive", "not_established", "inconclusive",
                              "inconclusive", "inconclusive"), said)
        # A number that came out worse is said, and is no failure either: no repair is asked for by such a record.
        _, slower = command_record(verified=False)
        self.assertEqual((evidence.status(slower), evidence.acceptance(slower), evidence.verdict(ON, {"performance": slower})),
                         ("inconclusive", "not_established", {"status": "inconclusive", "failed": ["perf-1"]}))
        detail = evidence.gap_detail(ON, slower)
        self.assertEqual((detail["status"], detail["behavior"], detail["slower"], detail["largest_slower_percent"]),
                         ("inconclusive", "not_fully_verified", ["perf-1"], 25.6))
        self.assertEqual(evidence.gap_words(detail),
                         "performance not established: only the project's own benchmark commands were measured, on code "
                         "whose behavior was not fully verified (1 of their numbers came out worse than allowed)")
        # No tool closes that gap while the behavior has gaps: it holds no delivery back by itself. The same
        # numbers of a verified comparison are a failure with a repair left, which can still close.
        from nanolize.job_tools import acceptance
        self.assertEqual([acceptance.closable(ON, evidence.GAP, evidence.gap_detail(ON, found)) for found in (passed, slower)],
                         [False, False])
        self.assertTrue(acceptance.closable(ON, evidence.GAP, evidence.gap_detail(ON, command_record()[1])))
        self.assertNotIn("behavior", evidence.gap_detail(ON, command_record()[1]))


class RecordTests(unittest.TestCase):
    def test_a_record_that_says_why_nothing_ran_and_no_record_are_both_not_measured(self):
        self.assertEqual(evidence.status(None), "not_measured")
        self.assertEqual(evidence.status(performance.not_evaluated("behavior_acceptance_pending")), "not_measured")
        self.assertEqual([evidence.status({"status": status}) for status in ("passed", "failed", "inconclusive", "no_criteria")],
                         ["passed", "failed", "inconclusive", "no_criteria"])
        self.assertEqual(evidence.status({"status": "anything else"}), "not_measured")
        self.assertEqual([evidence.acceptance(found) for found in (record(status="passed"), FAILED, None,
                                                                   record(status="inconclusive"))],
                         ["passed", "not_preserved", "not_established", "not_established"])

    def test_a_record_that_only_says_the_evidence_was_not_there_yet_is_no_comparison(self):
        self.assertTrue(evidence.waiting(None))
        self.assertTrue(evidence.waiting(performance.not_evaluated("behavior_acceptance_pending")))
        self.assertTrue(evidence.waiting(performance.not_evaluated("size_not_measured")))
        for found in (performance.not_evaluated("no_contract"), performance.not_evaluated("contract_not_readable"),
                      record(status="passed"), FAILED, record(status="inconclusive"), {"status": "no_criteria"}):
            self.assertFalse(evidence.waiting(found), found.get("reason") or found["status"])

    def test_the_failed_criteria_are_the_slower_the_raised_and_the_stopped_ones_the_slowest_first(self):
        self.assertEqual([item["id"] for item in evidence.failed(FAILED)], ["perf-7", "perf-1", "perf-3", "perf-4", "perf-6"])
        self.assertEqual(evidence.failed(record(benchmark(1), status="passed")), [])
        self.assertEqual(evidence.failed(None), [])

    def test_the_tools_answer_names_failed_benchmarks_by_id_and_holds_nothing_that_is_the_owners(self):
        result = evidence.result(FAILED, "performance-9")
        self.assertEqual({key: result[key] for key in ("outcome", "artifact", "criteria", "passed", "slower", "error",
                                                       "timed_out", "inconclusive", "widened", "not_criteria",
                                                       "failed_total", "place")},
                         {"outcome": "failed", "artifact": "performance-9", "criteria": 6, "passed": 1, "slower": 3,
                          "error": 1, "timed_out": 1, "inconclusive": 0, "widened": 1, "not_criteria": 1,
                          "failed_total": 5, "place": "slurm"})
        self.assertEqual(result["failed"][:3], [
            {"id": "perf-7", "capability": "reader", "kind": "time", "slower_percent": 88.5, "allowed_percent": 20.0,
             "clock": "processor"},
            {"id": "perf-1", "capability": "reader", "kind": "time", "slower_percent": 43.0, "allowed_percent": 20.0,
             "clock": "wall"},
            {"id": "perf-3", "capability": "writer", "kind": "count", "result": "bound_exceeded"}])
        self.assertEqual(result["failed"][3:], [
            {"id": "perf-4", "capability": "reader", "kind": "time", "result": "error", "error_type": "RecursionError"},
            {"id": "perf-6", "capability": "writer", "kind": "time", "result": "timed_out"}])
        text = json.dumps(result)
        self.assertFalse([word for word in (*PRIVATE, "Parsing") if word in text])
        waiting = evidence.result(performance.not_evaluated("behavior_acceptance_pending"), "performance-2")
        self.assertEqual(waiting, {"outcome": "not_evaluated", "reason": "behavior_acceptance_pending",
                                   "artifact": "performance-2"})

    def test_a_remembered_candidate_keeps_what_it_failed_and_what_its_comparison_left_undecided(self):
        found = record(benchmark(1, "slower", slower_percent=43.0, allowed_percent=20),
                       benchmark(2, "error", error_type="ValueError"),
                       benchmark(3, "inconclusive", reason="too_noisy"),
                       benchmark(4, "passed", slower_percent=3.0, allowed_percent=20),
                       benchmark(5, "inconclusive", criterion=False))
        # A number where it ran slower, None where there is none to compare a later reading with: a failure
        # that is no time, and a criterion nothing was decided about (it is not known to have held).
        self.assertEqual(evidence.slower_by(found), {"perf-1": 43.0, "perf-2": None, "perf-3": None})

    def test_a_long_list_of_failed_benchmarks_is_cut_and_counted(self):
        many = record(*[benchmark(number, "slower", slower_percent=30.0 + number, allowed_percent=20)
                        for number in range(1, 31)])
        result, told = evidence.result(many, "performance-1"), evidence.author_feedback(PLAN, many, 1)
        self.assertEqual((len(result["failed"]), result["failed_total"], result["failed"][0]["id"]), (20, 30, "perf-30"))
        self.assertEqual((len(told["findings"]), told["omitted_findings"], told["findings"][0]["benchmark"]),
                         (20, 10, "perf-30"))


class AuthorFeedbackTests(unittest.TestCase):
    def test_a_performance_repair_is_told_the_id_the_sentence_and_the_difference_and_never_the_file_or_a_time(self):
        told = evidence.author_feedback(PLAN, FAILED, 1)
        self.assertEqual(set(told), {"status", "findings", "omitted_findings", "repairs_left", "guidance", "scope"})
        self.assertEqual((told["status"], told["omitted_findings"], told["repairs_left"]), ("failed", 0, 1))
        self.assertEqual(told["findings"][0], {
            "benchmark": "perf-7", "kind": "time", "capabilities": ["reader"],
            "measures": "Parsing a 20,000-line text into rows, case 7.", "slower_percent": 88.5, "allowed_percent": 20.0,
            "clock": "processor"})  # the processor time decided: the seconds of equal code varied too much
        self.assertEqual(told["findings"][2], {
            "benchmark": "perf-3", "kind": "count", "capabilities": ["writer"],
            "measures": "Parsing a 20,000-line text into rows, case 3.", "result": "bound_exceeded"})
        self.assertEqual(told["findings"][3]["error_type"], "RecursionError")
        for finding in told["findings"]:
            self.assertLessEqual(set(finding), {"benchmark", "kind", "capabilities", "measures", "slower_percent",
                                                "allowed_percent", "clock", "result", "error_type"})
        text = json.dumps(told)
        self.assertFalse([word for word in PRIVATE if word in text])
        self.assertNotIn("perf-2", text)  # no criterion: measured, and nothing an author is sent back for
        self.assertNotIn("perf-5", text)  # a criterion that passed

    def test_the_guide_tells_a_controller_what_naming_capabilities_does_to_an_optimize_call(self):
        # The controller's guide says of the optimize call it makes on code whose benchmarks failed what its author
        # is told, so that it names the capabilities whose benchmarks failed. (Before: it read that an optimize
        # call is for benchmarks that still fail, and of the cut by the capabilities a request names only for the
        # count checks of a behavior repair.) Each clause as the author's feedback shows it.
        import inspect
        from nanolize.job_tools import authoring
        whole = evidence.author_feedback(PLAN, FAILED, 2)
        named = evidence.author_feedback(PLAN, FAILED, 2, capabilities=["writer"])
        self.assertTrue(named["findings"])  # the failed benchmarks of the capabilities its request names
        self.assertEqual(named["findings"], [item for item in whole["findings"] if item["capabilities"] == ["writer"]])
        self.assertEqual(evidence.author_feedback(PLAN, FAILED, 2, capabilities=None), whole)  # every one when it names none
        others = record(benchmark(2, "slower", slower_percent=40.0, allowed_percent=20))
        self.assertNotIn("findings", evidence.author_feedback(PLAN, others, 2, capabilities=["writer"]))  # told none: for size
        self.assertIn("The author of an optimize call on such a candidate is told the same of the failed benchmarks of "
                      "the capabilities its request names (every one when it names none); a call that is told none is for "
                      "size, so name the capabilities of the benchmarks you want made faster.",
                      evidence.prompts.text("controller.guide.performance"))
        # A failed benchmark that is of no selected capability (a number of a command claim that names none) is told
        # to every such call: the sentence after it says so, with what a number of a claim that names some counts for.
        claims = record(benchmark(1, "slower", capability=None, slower_percent=50.0, allowed_percent=20),
                        benchmark(2, "slower", slower_percent=40.0, allowed_percent=20))
        told = evidence.author_feedback(PLAN, claims, 2, capabilities=["writer"])
        self.assertEqual([(item["benchmark"], item["capabilities"]) for item in told["findings"]], [("perf-1", [])])
        self.assertIn("A failed number of the project's own benchmark command is listed with its command claim (command) "
                      "and without a capability: it counts for the capabilities that command claim names, as far as they "
                      "are selected (the result's commands list what the claim names, under capabilities), so an "
                      "optimize call is told it when its request names one of them or names none, and a number whose "
                      "command claim names no selected capability is told to every optimize call on such a candidate.",
                      evidence.prompts.text("controller.guide.performance"))
        # The call it speaks of is the one request_feedback makes for an optimize call on code whose comparison
        # failed, with the request's capabilities (a job's own call is run in test_performance_job).
        source = inspect.getsource(authoring.request_feedback)
        optimize = source[source.index('asked["role"] == "optimize"'):source.index("elif mode == SPEEDING")]
        self.assertIn("performance_evidence.author_feedback(", optimize)
        self.assertIn('capabilities=asked["capabilities"] or None)', optimize)

    def test_an_optimize_call_for_some_capabilities_is_told_their_failed_benchmarks_and_how_many_others_failed(self):
        whole = evidence.author_feedback(PLAN, FAILED, 2)
        mine = evidence.author_feedback(PLAN, FAILED, 2, capabilities=["writer"])
        self.assertTrue(mine["findings"])
        self.assertEqual(mine["findings"], [item for item in whole["findings"] if item["capabilities"] == ["writer"]])
        # The failed benchmarks of the other capabilities are another call's and are not told, as a repair of
        # behavior is told no count finding of another capability. The count beside the list is one thing for
        # every call: what the list had no room for. For a while it added the other capabilities' benchmarks
        # to that, and a call could not tell how many of its own stood unlisted.
        self.assertEqual(mine["omitted_findings"], 0)
        self.assertIn("omitted_findings counts failed benchmarks that the list has no room for", mine["guidance"])
        many = record(*[benchmark(number, "slower", capability="writer" if number > 25 else "reader",
                                  slower_percent=30.0 + number, allowed_percent=20) for number in range(1, 29)])
        self.assertEqual([(len(told["findings"]), told["omitted_findings"]) for told in (
            evidence.author_feedback(PLAN, many, 2, capabilities=["reader"]),
            evidence.author_feedback(PLAN, many, 2, capabilities=["writer"]))], [(20, 5), (3, 0)])
        rest = lambda told: {key: value for key, value in told.items() if key not in ("findings", "omitted_findings")}
        self.assertEqual(rest(mine), rest(whole))
        for none in (None, [], ()):  # a call for the whole selection reads what it read
            self.assertEqual(evidence.author_feedback(PLAN, FAILED, 2, capabilities=none), whole)
        # A criterion that names no selected capability (a number of a command claim that names none) is no single
        # call's: every call that names capabilities reads it, or no call of a split would. (A number whose claim
        # names capabilities is of those: DeclaredCapabilityTests.)
        claims = record(benchmark(1, "slower", capability=None, slower_percent=50.0, allowed_percent=20),
                        benchmark(2, "slower", slower_percent=40.0, allowed_percent=20))
        told = evidence.author_feedback(PLAN, claims, 2, capabilities=["writer"])
        self.assertEqual(([(item["benchmark"], item["capabilities"]) for item in told["findings"]], told["omitted_findings"]),
                         ([("perf-1", [])], 0))
        # A capability field that is no name is read as one that names no selected capability, in a call that
        # names capabilities and in one that names none. Before, either raised on it.
        odd = record(benchmark(1, "slower", capability=["reader"], slower_percent=50.0, allowed_percent=20),
                     benchmark(2, "slower", capability="writer", slower_percent=40.0, allowed_percent=20))
        for named, listed in ((None, [("perf-1", []), ("perf-2", ["writer"])]), (["reader"], [("perf-1", [])])):
            self.assertEqual([(item["benchmark"], item["capabilities"]) for item in
                              evidence.author_feedback(PLAN, odd, 2, capabilities=named)["findings"]], listed)
        # Where every failed benchmark is another capability's, the call reads what a call for size reads.
        readers = record(benchmark(2, "slower", slower_percent=40.0, allowed_percent=20))
        self.assertEqual(evidence.author_feedback(PLAN, readers, 2, capabilities=["writer"]),
                         evidence.author_feedback(PLAN, readers, findings=False))

    def test_a_capability_that_is_not_selected_and_a_malformed_field_never_reach_an_author(self):
        odd = record(benchmark(1, "slower", capability="dropped", slower_percent=float("inf"), allowed_percent=20),
                     benchmark(2, "error", error_type="not a type name; rm -rf"),
                     {**benchmark(3, "slower", slower_percent=30, allowed_percent=20),
                      "measures": "One line.\nAnother line with    spaces." + "x" * 400})
        told = evidence.author_feedback(PLAN, odd, 0)["findings"]
        by_id = {item["benchmark"]: item for item in told}
        self.assertEqual(by_id["perf-1"]["capabilities"], [])
        self.assertNotIn("slower_percent", by_id["perf-1"])  # no finite number: said as a failure, without one
        self.assertNotIn("error_type", by_id["perf-2"])
        self.assertTrue(by_id["perf-3"]["measures"].startswith("One line. Another line with spaces."))
        self.assertEqual(len(by_id["perf-3"]["measures"]), evidence.MAX_SENTENCE)

    def test_a_call_that_is_no_performance_repair_reads_the_status_alone(self):
        self.assertEqual(set(evidence.author_feedback(PLAN, FAILED, findings=False)), {"status", "scope"})
        self.assertEqual(evidence.author_feedback(PLAN, record(status="passed"), findings=False)["status"], "passed")


class PublicTests(unittest.TestCase):
    def test_a_job_without_the_switch_says_nothing_whatever_a_report_holds(self):
        report = {"performance": FAILED}
        self.assertIsNone(evidence.verdict({}, report))
        self.assertIsNone(evidence.remembered({}, report))
        self.assertIsNone(evidence.public({}, PLAN, FAILED, CONTRACT, {}))
        self.assertIsNone(evidence.progress_fields({}, FAILED, {}))
        self.assertIsNone(evidence.controller_context({}, {}, CONTRACT))

    def test_the_policy_reads_the_status_and_the_ids_of_the_failed_criteria(self):
        self.assertEqual(evidence.verdict(ON, {"performance": FAILED}),
                         {"status": "failed", "failed": ["perf-7", "perf-1", "perf-3", "perf-4", "perf-6"]})
        self.assertEqual(evidence.verdict(ON, {}), {"status": "not_measured", "failed": []})
        self.assertEqual([evidence.remembered(ON, {"performance": found}) for found in (
            record(status="passed"), FAILED, record(status="inconclusive"), record(status="no_criteria"), None)],
            ["passed", "failed", "not_measured", "not_measured", "not_measured"])

    def test_the_public_numbers_are_counts_and_enums_of_the_contract_the_comparison_and_the_progress(self):
        progress = {"performance_repair_attempts": 2, "failed_optimizations": [
            {"reason": "performance_not_preserved"}, {"reason": "behavior_not_accepted"}]}
        public = evidence.public(ON, PLAN, FAILED, CONTRACT, progress)
        self.assertEqual(public, {
            "status": "failed", "gap": "performance_not_preserved", "tolerance_percent": 20, "repetitions": 5,
            "benchmarks": 7, "criteria": 6,
            "passed": 1, "slower": 3, "error": 1, "timed_out": 1, "inconclusive": 0, "widened": 1,
            "largest_slower_percent": 88.5, "place": "slurm", "by_processor_time": 2,
            "capabilities": {"reader": {"criteria": 4, "passed": 1, "slower": 3, "inconclusive": 0},
                             "writer": {"criteria": 2, "passed": 0, "slower": 2, "inconclusive": 0}},
            "not_criteria": {"total": 1, "by_reason": {"slowdown_not_detected": 1}},
            "leaves": {"measured": 2, "without_criteria": 1}, "repairs": {"used": 2, "max": 2},
            "rolled_back_optimizations": 1})
        text = json.dumps(public)
        self.assertFalse([word for word in (*PRIVATE, "Parsing", "perf-") if word in text])
        self.assertEqual(evidence.public_view(json.loads(text)), public)  # what a page reads back is what was written

    def test_a_delivery_without_a_measurement_says_so_with_the_contracts_counts(self):
        public = evidence.public(ON, PLAN, performance.not_evaluated("behavior_acceptance_pending"), CONTRACT, {})
        self.assertEqual(public, {
            "status": "not_measured", "reason": "behavior_acceptance_pending", "gap": "performance_not_measured",
            "tolerance_percent": 20, "repetitions": 5, "benchmarks": 7, "criteria": 6,
            "not_criteria": {"total": 1, "by_reason": {"slowdown_not_detected": 1}},
            "leaves": {"measured": 2, "without_criteria": 1}, "repairs": {"used": 0, "max": 2},
            "rolled_back_optimizations": 0})
        self.assertEqual(evidence.public(ON, PLAN, None, None, None)["status"], "not_measured")
        self.assertEqual(evidence.public_view(public), public)

    def test_a_page_shows_only_what_has_the_public_form(self):
        self.assertIsNone(evidence.public_view(None))
        self.assertIsNone(evidence.public_view({"status": "wonderful"}))
        shown = evidence.public_view({"status": "passed", "criteria": -1, "passed": "many", "place": "/home/owner",
                                      "reason": "A sentence, not an enum.", "file": "bench_parse.py",
                                      "capabilities": {"reader": {"criteria": 1}, "x" * 300: {}},
                                      "not_criteria": {"total": 1, "by_reason": {"Not An Enum": 1, "too_noisy": 1}},
                                      "repairs": {"used": 1}})
        self.assertEqual(shown, {"status": "passed", "capabilities": {},
                                 "not_criteria": {"total": 1, "by_reason": {"too_noisy": 1}}})

    def test_the_progress_and_the_controllers_context_count_the_repairs(self):
        self.assertEqual(evidence.progress_fields(ON, FAILED, {"performance_repair_attempts": 1}),
                         {"performance_acceptance": "not_preserved", "performance_repair_attempts": 1,
                          "max_performance_repairs": 2})
        self.assertEqual(evidence.controller_context(ON, {}, CONTRACT),
                         {"tolerance_percent": 20, "max_repairs": 2, "repairs_used": 0, "repairs_left": 2, "criteria": 6})
        self.assertEqual(evidence.controller_context(ON, {}, None)["criteria"], 0)

    def test_the_run_page_reads_one_candidates_status_and_counts(self):
        self.assertEqual(evidence.attempt_summary(FAILED), {
            "status": "failed", "criteria": 6, "passed": 1, "slower": 3, "error": 1, "timed_out": 1, "inconclusive": 0,
            "widened": 1, "largest_slower_percent": 88.5, "place": "slurm", "by_processor_time": 2})
        self.assertEqual(evidence.attempt_summary(performance.not_evaluated("no_contract")),
                         {"status": "not_measured", "reason": "no_contract"})
        self.assertEqual(evidence.attempt_summary({"status": "no_criteria"}), {"status": "no_criteria"})
        self.assertIsNone(evidence.attempt_summary(["not a record"]))


class GapTests(unittest.TestCase):
    def test_the_gap_says_which_way_the_comparison_did_not_pass(self):
        detail = evidence.gap_detail(ON, FAILED, 2)
        self.assertEqual(detail, {"status": "failed", "slower": ["perf-7", "perf-1", "perf-3", "perf-4", "perf-6"],
                                  "slower_total": 5, "criteria": 6, "widened": 1, "largest_slower_percent": 88.5,
                                  "allowed_percent": 20.0, "repairs": {"used": 2, "max": 2}})
        self.assertEqual(evidence.gap_words(detail),
                         "performance not preserved: 5 of 6 benchmarks did not hold the original's performance after 2 "
                         "performance repairs (the slowest ran 88.5% slower, allowed 20%)")
        counted = evidence.gap_detail(ON, record(benchmark(1, "slower", kind="count", reason="bound_exceeded")), 1)
        self.assertEqual(evidence.gap_words(counted),
                         "performance not preserved: 1 of 1 benchmarks did not hold the original's performance after 1 "
                         "performance repair")
        self.assertEqual(evidence.gap_words(evidence.gap_detail(ON, record(status="inconclusive"))),
                         "performance not established: the measurement was inconclusive")
        self.assertEqual(evidence.gap_words(evidence.gap_detail(ON, record(status="no_criteria"))),
                         "performance not measured: no designed benchmark could be made a criterion")
        unmeasured = evidence.gap_detail(ON, None)
        self.assertEqual((unmeasured["status"], unmeasured["reason"]), ("not_measured", "not_measured"))
        self.assertIn("no comparison with the original is bound", evidence.gap_words(unmeasured))
        self.assertEqual(evidence.gap_words(evidence.gap_detail(ON, performance.not_evaluated("no_contract"))),
                         "performance not measured: the job froze no performance benchmarks")
        self.assertEqual(evidence.gap_words(evidence.gap_detail(ON, performance.not_evaluated("contract_not_readable"))),
                         "performance not measured: the job's performance contract cannot be read")
        self.assertEqual(evidence.gap_words(evidence.gap_detail(ON, performance.not_evaluated("behavior_acceptance_pending"))),
                         "performance not measured: the candidate's behavior was not accepted when the comparison "
                         "was asked for")  # true also of an accepted candidate nobody measured after an early call


class DeclaredCapabilityTests(unittest.TestCase):
    """A command claim may name the leaves that do the work it times. A number of it is then one of those
    capabilities by that declaration alone: said so wherever it is counted or told."""
    PLAN = {"selection": {"kept": ["reader", "writer"]}, "manifest": {"carry": []},
            "capabilities": [{"id": "reader", "files": ["pkg/reader.py"]}, {"id": "writer", "files": ["pkg/writer.py"]},
                             {"id": "left_out", "files": ["pkg/old.py"]}]}

    def number(self, number, status="slower", capabilities=("reader", "left_out", "reader", 7), **fields):
        return {"id": "perf-%d" % number, "kind": "command", "capability": None, "criterion": True, "status": status,
                "command": "speed", "name": "tokens_per_second", "direction": "higher",
                **({"capabilities": list(capabilities)} if capabilities is not None else {}), **fields}

    def test_a_number_is_one_of_the_capabilities_its_claim_names_and_of_those_in_the_edition_alone(self):
        known = {"reader", "writer"}
        self.assertEqual(evidence.attributed(self.number(1), known), (["reader"], True))  # once, and not the one left out
        self.assertEqual(evidence.attributed(self.number(1, capabilities=("writer", "reader")), known), (["writer", "reader"], True))
        self.assertEqual(evidence.attributed(self.number(1, capabilities=None), known), ([], False))
        self.assertEqual(evidence.attributed(self.number(1, capabilities=("left_out",)), known), ([], False))
        # A designed benchmark is its leaf's, as it was: by its trial, not by anybody's word.
        self.assertEqual(evidence.attributed(benchmark(2, "slower"), known), (["reader"], False))
        self.assertEqual(evidence.attributed(benchmark(2, "slower", capability="left_out", capabilities=["writer"]), known), ([], False))

    def test_the_author_of_a_performance_repair_is_told_a_failed_number_for_those_capabilities(self):
        found = record(self.number(1, slower_percent=42.9, allowed_percent=10.0), self.number(2, capabilities=None, slower_percent=30.0),
                       benchmark(3, "slower", capability="writer", slower_percent=25.0, allowed_percent=20))
        told = evidence.author_feedback(self.PLAN, found, 1)["findings"]
        self.assertEqual([(item["benchmark"], item["capabilities"], item.get("attribution")) for item in told], [
            ("perf-1", ["reader"], "declared_not_verified"), ("perf-2", [], None), ("perf-3", ["writer"], None)])
        # So the repair is lent the original's files of those capabilities first, as for a designed benchmark's leaf.
        from nanolize import source_reference
        slow = {name for item in told for name in source_reference._names(item.get("capabilities"))}
        self.assertEqual(slow, {"reader", "writer"})

    def test_an_optimize_call_is_told_a_failed_number_where_it_names_one_of_those_capabilities_or_none(self):
        # Where the two meet: an optimize call that names capabilities (it is told the failed benchmarks of those),
        # and a failed number of a command claim that names capabilities (it is one of those, by its claim's word).
        # Each clause of the controller's sentence as the author's feedback and the controller's result show it.
        found = record(self.number(1, slower_percent=42.9, allowed_percent=10.0),                       # the claim names reader
                       self.number(2, capabilities=None, slower_percent=30.0, allowed_percent=10.0),   # it names none
                       self.number(3, capabilities=("reader", "writer"), slower_percent=20.0, allowed_percent=10.0),
                       self.number(4, capabilities=("left_out",), slower_percent=15.0, allowed_percent=10.0),
                       benchmark(5, "slower", capability="writer", slower_percent=25.0, allowed_percent=20))

        def told(named):
            listed = evidence.author_feedback(self.PLAN, found, 2, capabilities=named)
            return [(item["benchmark"], item["capabilities"], item.get("attribution")) for item in listed.get("findings", [])]
        declared = "declared_not_verified"
        whole = [("perf-1", ["reader"], declared), ("perf-2", [], None), ("perf-5", ["writer"], None),
                 ("perf-3", ["reader", "writer"], declared), ("perf-4", [], None)]  # the slowest first
        self.assertEqual(told(None), whole)  # "or names none"
        # "when its request names one of them": the number of reader's claim goes to the call for reader and not
        # to the call for writer, the number of both to either, and a designed benchmark to its leaf's as before.
        self.assertEqual(told(["reader"]), [row for row in whole if row[0] != "perf-5"])
        self.assertEqual(told(["writer"]), [row for row in whole if row[0] != "perf-1"])
        # "a number whose claim names no selected capability is told to every optimize call": the one that names
        # none and the one that names a capability the job leaves out, in both calls above.
        for named in (["reader"], ["writer"]):
            self.assertEqual([row for row in told(named) if row[0] in ("perf-2", "perf-4")],
                             [("perf-2", [], None), ("perf-4", [], None)])
        # The author of such a call reads the same of its list in the guidance, in the terms of the list itself:
        # every finding holds one of the capabilities the request names, or names none at all.
        self.assertIn("An optimize call whose request names capabilities is told only the failed benchmarks whose "
                      "capabilities hold one of them, and those that name no capability at all, which are no single call's; "
                      "a call that names none is told every failed one.",
                      evidence.prompts.text("author.feedback.performance.guidance"))
        for named in (["reader"], ["writer"]):
            self.assertTrue(all(named[0] in row[1] or row[1] == [] for row in told(named)), named)
            self.assertEqual([row for row in whole if named[0] in row[1] or row[1] == []], told(named))
        # A call that is told a number reads how such a number is read; one all of whose failed criteria are another
        # capability's reads the status alone and is for size, as with designed benchmarks.
        self.assertIn("commands", evidence.author_feedback(self.PLAN, found, 2, capabilities=["writer"]))
        only = record(self.number(1, slower_percent=42.9, allowed_percent=10.0))
        self.assertEqual(evidence.author_feedback(self.PLAN, only, 2, capabilities=["writer"]),
                         evidence.author_feedback(self.PLAN, only, findings=False))
        self.assertIn("findings", evidence.author_feedback(self.PLAN, only, 2, capabilities=["reader"]))
        # "listed with its claim (command) and without a capability ... which the result's commands list for that
        # claim (capabilities)": what the controller has to go by.
        # ("as far as they are selected": the row lists what the claim names, also a capability the job leaves
        # out, and the number counts for the selected ones.)
        measured = {**only, "commands": [{"id": "speed", "status": "measured", "compared": True,
                                          "capabilities": ["reader", "left_out"], "numbers": []}]}
        result = evidence.result(measured, "performance/attempt-1.json")
        self.assertEqual([(row["id"], row["capability"], row.get("command")) for row in result["failed"]],
                         [("perf-1", None, "speed")])
        self.assertEqual([(row["id"], row.get("capabilities")) for row in result["commands"]],
                         [("speed", ["reader", "left_out"])])
        self.assertEqual(evidence.attributed(only["benchmarks"][0], set(self.PLAN["selection"]["kept"])), (["reader"], True))

    def test_the_guide_says_what_an_author_is_told_of_a_failed_number_which_is_no_sentence(self):
        # The guide said of every failed benchmark that its author is told "what it measures in one sentence". A
        # number of a command claim has none (performance_commands: nothing the owner wrote of a command goes to
        # an author): its finding says which number of which claim, which way is better and how much worse.
        # (A number's row holds no sentence, as performance_commands.compared writes it; main's
        # test_performance_commands_feedback holds that on a job's own record.)
        found = record(self.number(1, slower_percent=42.9, allowed_percent=10.0),
                       benchmark(2, "slower", capability="writer", slower_percent=25.0, allowed_percent=20))
        number, designed = evidence.author_feedback(self.PLAN, found, 1)["findings"]
        self.assertEqual((number["benchmark"], number["number"], number["direction"], number["slower_percent"],
                          number["measures"]), ("perf-1", "tokens_per_second", "higher", 42.9, ""))
        self.assertEqual((designed["benchmark"], designed["measures"], designed["slower_percent"]),
                         ("perf-2", "Parsing a 20,000-line text into rows, case 2.", 25.0))
        self.assertNotIn("number", designed)
        self.assertIn("its author is told each failed benchmark's id, what it measures in one sentence and how much "
                      "slower its code ran (of a number of the project's own benchmark command: its name, which way is "
                      "better and how much worse it came out, and no sentence), and like every author call it is lent "
                      "the original's source.", evidence.prompts.text("controller.guide.performance"))

    def test_the_result_counts_such_a_number_for_each_capability_and_says_how_many_are_only_declared(self):
        found = record(self.number(1, capabilities=("reader", "writer")), self.number(2, "passed"),
                       benchmark(3, "passed"), self.number(4, "passed", capabilities=None), status="failed")
        shown = evidence.public(ON, self.PLAN, found, CONTRACT, {})["capabilities"]
        self.assertEqual(shown, {"reader": {"criteria": 3, "passed": 2, "slower": 1, "inconclusive": 0, "unverified": 2},
                                 "writer": {"criteria": 1, "passed": 0, "slower": 1, "inconclusive": 0, "unverified": 1}})
        self.assertEqual(evidence.public_view({"status": "failed", "capabilities": shown})["capabilities"], shown)
        # A capability whose criteria are all its own leaf's has no such key, and a page shows none that is no count of them.
        plain = evidence.public(ON, self.PLAN, record(benchmark(3, "passed"), status="passed"), CONTRACT, {})["capabilities"]
        self.assertEqual(plain, {"reader": {"criteria": 1, "passed": 1, "slower": 0, "inconclusive": 0}})
        for odd in (0, 4, -1, "2", True):
            row = {"criteria": 3, "passed": 2, "slower": 1, "inconclusive": 0, "unverified": odd}
            self.assertNotIn("unverified", evidence.public_view({"status": "failed", "capabilities": {"reader": row}})["capabilities"]["reader"])

    def test_the_stop_rule_names_those_capabilities_for_a_number_that_is_still_failed(self):
        from nanolize.job_tools import suggest
        judged = {"repairs": {"used": 2, "max": 2}}
        found = record(self.number(1, capabilities=("reader", "writer")), self.number(2, capabilities=None))
        self.assertEqual(suggest.performance(ON, self.PLAN, found, judged), [
            {"capability": "reader", "paths": ["pkg/reader.py"], "why": "performance_still_failed", "criteria": ["perf-1"]},
            {"capability": "writer", "paths": ["pkg/writer.py"], "why": "performance_still_failed", "criteria": ["perf-1"]},
            {"capability": None, "paths": [], "why": "performance_still_failed", "criteria": ["perf-2"]}])


class StopRuleTests(unittest.TestCase):
    """The stop rule's second moment (job_tools.suggest): a criterion that is still failed in the comparison of
    the candidate a job delivers, while the owner's policy allows no further performance repair. Before, the job
    delivered with the gap and said nothing of what to do about it in a next run."""

    PLAN = {"selection": {"kept": ["reader", "writer", "kernels"]}, "manifest": {"carry": ["pkg/fast.cu", "pkg/kern/a.cu"]},
            "capabilities": [{"id": "reader", "files": ["pkg/reader.py", "pkg/fast.cu"]},
                             {"id": "writer", "files": ["pkg/writer.py", "pkg/buffer.py"]},
                             {"id": "kernels", "files": ["pkg/kern/a.cu"]}, {"id": "left_out", "files": ["pkg/old.py"]}]}

    def judged(self, used):
        """A delivery's public performance, of which the rule reads how many repairs were used (ON allows two)."""
        return {"repairs": {"used": used, "max": ON["performance"]["max_repairs"]}}

    def test_the_capabilities_of_the_failed_criteria_are_named_with_the_originals_files_an_author_rewrote(self):
        from nanolize.job_tools import suggest
        found = suggest.performance(ON, self.PLAN, FAILED, self.judged(2))
        # By capability, the slowest criterion first; a file the job keeps already is not suggested again.
        self.assertEqual(found, [
            {"capability": "reader", "paths": ["pkg/reader.py"], "why": "performance_still_failed",
             "criteria": ["perf-7", "perf-1", "perf-4"]},
            {"capability": "writer", "paths": ["pkg/buffer.py", "pkg/writer.py"], "why": "performance_still_failed",
             "criteria": ["perf-3", "perf-6"]}])
        # While a repair is left the job repairs; a comparison that passed, or none, suggests nothing; and
        # a job that does not judge performance has nothing to read.
        self.assertEqual(suggest.performance(ON, self.PLAN, FAILED, self.judged(1)), [])
        self.assertEqual(suggest.performance(ON, self.PLAN, record(benchmark(1), status="passed"), self.judged(2)), [])
        self.assertEqual(suggest.performance(ON, self.PLAN, FAILED, None), [])
        self.assertEqual(suggest.performance({}, self.PLAN, FAILED, self.judged(2)), [])

    def test_the_paths_are_what_can_be_typed_after_carry(self):
        # Review finding 8. Every file of a folder was named file by file (and cut at twelve in the event, at
        # fifty in the result), and a production file whose name reads as a test was named although the
        # conversion refuses it under carry=, where an unattended run then ends at its first stage.
        from nanolize.job_tools import suggest
        files = ["pkg/kern/a.py", "pkg/kern/b.py", "pkg/kern/deep/c.py", "pkg/reader.py", "pkg/test_time_augmentation.py"]
        plan = {"selection": {"kept": ["reader"]}, "manifest": {}, "inventory": {name: {} for name in [*files, "pkg/other.py"]},
                "capabilities": [{"id": "reader", "files": files}]}
        found, = suggest.performance(ON, plan, record(benchmark(1, "slower", slower_percent=30.0, allowed_percent=20)), self.judged(2))
        self.assertEqual((found["paths"], found["test_named_files"]), (["pkg/kern", "pkg/reader.py"], 1))
        # A folder is named only where every production file below it is meant: here pkg/kern holds another file.
        plan["inventory"]["pkg/kern/not_mine.py"] = {}
        found, = suggest.performance(ON, plan, record(benchmark(1, "slower", slower_percent=30.0, allowed_percent=20)), self.judged(2))
        self.assertEqual(found["paths"], ["pkg/kern/a.py", "pkg/kern/b.py", "pkg/kern/deep/c.py", "pkg/reader.py"])

    def test_a_criterion_that_names_no_capability_names_no_path_and_a_kept_capability_has_nothing_more_to_keep(self):
        from nanolize.job_tools import suggest
        slow = record(benchmark(1, "slower", slower_percent=30.0, allowed_percent=20, capability=None),
                      benchmark(2, "slower", slower_percent=50.0, allowed_percent=20, capability="kernels"),
                      benchmark(3, "slower", slower_percent=40.0, allowed_percent=20, capability="left_out"))
        found = suggest.performance(ON, self.PLAN, slow, self.judged(2))
        # The project's own command runs the project as a whole (no capability), and one criterion names a
        # capability the selection does not keep: nothing says which code they are slow in. The capability whose
        # every file is kept is not named at all.
        self.assertEqual(found, [{"capability": None, "paths": [], "why": "performance_still_failed",
                                  "criteria": ["perf-3", "perf-1"]}])
        said, result = [], {}
        with patch.object(suggest, "recorded", return_value=[]), \
                patch.object(suggest.ex, "_event", lambda job_dir, phase, message, **more: said.append((message, more))):
            suggest.delivered(ON, "/nowhere", self.PLAN, result, FAILED, self.judged(2), None)
        self.assertEqual([item["capability"] for item in result["carry_suggestions"]], ["reader", "writer"])
        (message, more), = said
        self.assertEqual(more, {"event_codes": ["carry_suggested"]})
        self.assertEqual(message, "5 performance criteria are still failed and the owner's policy allows no further "
                         "performance repair: the job stops repairing and delivers with the gap. The capabilities they "
                         "measure: reader, writer. To keep the original's files of them in a next run, add to the entry "
                         "line: carry=pkg/buffer.py,pkg/reader.py,pkg/writer.py.")
        with patch.object(suggest, "recorded", return_value=[]), patch.object(suggest.ex, "_event") as event:
            suggest.delivered(ON, "/nowhere", self.PLAN, result := {}, FAILED, self.judged(1), None)
        self.assertEqual((result, event.called), ({}, False))

    def test_a_build_suggestion_is_delivered_while_the_build_it_was_made_for_has_not_passed_since(self):
        # The re-review's MINOR 10. The job gave a build up on its fifth candidate and recorded what to keep. A
        # later call repaired it (every recipe passed on the sixth), and on the seventh another recipe fails.
        # Before, the newest preparation alone decided for every recorded suggestion: the delivery said "keep
        # next time" of a build that had passed, for a failure no author had been told twice.
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from nanolize.job_tools import freeze, suggest
        entry = {"capability": "extra", "paths": ["native.c"], "why": "preparation_failed_twice", "scope": "scope-2"}
        every = ["prepare-1", "prepare-2"]
        state = SimpleNamespace(config={"prepare_checks": ["build", "link"]})

        def delivered(kept, preparations, failing=True):
            with tempfile.TemporaryDirectory(prefix="nanolize-stop-rule-") as job_dir:
                (Path(job_dir) / suggest.RECORD).write_text(json.dumps({"schema_version": 1, "suggestions": kept}))
                with patch.object(freeze, "_preparations", lambda state, target="candidate": iter([(None, item) for item in preparations])), \
                        patch.object(freeze, "preparation_failed", return_value={"recipes": 2, "not_passed": 1} if failing else None):
                    suggest.delivered({}, job_dir, self.PLAN, result := {}, None, None, state)
                    return result.get("carry_suggestions"), suggest.recorded(job_dir)

        def prepared(attempt, status):
            return {"status": status, "recipes": every, "attempt": attempt}

        stopped = [{**entry, "attempt": 5}]
        # It failed ever since: delivered, and without the record's own attempt.
        self.assertEqual(delivered(stopped, [prepared(7, "failed"), prepared(6, "failed"), prepared(5, "failed")]), ([entry], [entry]))
        # Repaired on the sixth candidate, another failure on the seventh: this suggestion is not the delivery's.
        self.assertEqual(delivered(stopped, [prepared(7, "failed"), prepared(6, "passed"), prepared(5, "failed")])[0], None)
        # A preparation with some of the recipes that passed says nothing of the one that failed.
        some = {"status": "passed", "recipes": every[:1], "attempt": 6}
        self.assertEqual(delivered(stopped, [prepared(7, "failed"), some, prepared(5, "failed")])[0], [entry])
        # Stopped again after the repair: the record is of the candidate it stopped on then.
        self.assertEqual(delivered([{**entry, "attempt": 9}], [prepared(9, "failed"), prepared(6, "passed"), prepared(5, "failed")])[0], [entry])
        # The delivered candidate's preparation passes: nothing, as before. A record without an attempt goes by that alone.
        self.assertEqual(delivered(stopped, [prepared(6, "passed")], failing=False)[0], None)
        self.assertEqual(delivered([entry], [prepared(7, "failed"), prepared(6, "passed")])[0], [entry])


if __name__ == "__main__":
    unittest.main()
