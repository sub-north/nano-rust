# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command claims: performance measured by the project's own benchmark command (performance_commands).

The declaration and how a number is read from the output, the freeze by the steadiness of the
original's repeats, the comparison with the direction and the tolerance of each number, the rule
that both sides run the original's benchmark files, a number the output does not hold, and what a
contract and a record without command claims look like (as they always did). A GPU node is
faked: these tests run where there may be none.
"""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, performance, performance_commands as commands, performance_evidence

SETTINGS = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
# The project's own speed script: it prints what its library gives, as text and as a JSON line.
BENCH = ("import json, sys\nimport pkg\n"
         "print('warming up: 1.0 tokens/s')\n"
         "print('speed: %.1f tokens/s' % pkg.SPEED)\n"
         "print('note on the error stream', file=sys.stderr)\n"
         "print(json.dumps({'memory': {'peak_mib': pkg.MEMORY}, 'runs': [{'first_token_ms': pkg.FIRST}]}))\n")
LIBRARY = "SPEED = 100.0\nMEMORY = 512\nFIRST = 6.0\n"


def claim(**more):
    return {"id": "text-speed", "measures": "Tokens per second of the text benchmark.",
            "argv": [sys.executable, "-B", "bench/speed.py"], "scripts": ["bench/speed.py"], "gpus": 0, "timeout": 60,
            "numbers": [{"name": "tokens_per_second", "regex": r"speed: ([0-9.]+) tokens/s", "direction": "higher",
                         "tolerance_percent": 10},
                        {"name": "first_token_ms", "json": "runs[0].first_token_ms", "direction": "lower"}],
            "memory": {"json": "memory.peak_mib", "tolerance_percent": 5}, **more}


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *arguments],
                          check=True, capture_output=True, text=True).stdout.strip()


def run(numbers, status="passed", seconds=1.0, **more):
    """One run's record as performance_commands._run writes it."""
    return {"status": status, "exit_code": 0 if status == "passed" else 1, "seconds": seconds, "numbers": numbers,
            "missing": [name for name, figure in numbers.items() if figure is None], "output_truncated": False, **more}


def rows(tolerance=20, **more):
    return commands.pending(commands.listed([claim(**more)]), {}, tolerance)


class DeclarationTests(unittest.TestCase):
    """What a manifest may declare as a command claim, and what it keeps of it."""

    def test_a_claim_is_kept_with_its_defaults_and_its_numbers_as_they_were_written(self):
        kept, = commands.listed([{key: value for key, value in claim().items() if key not in ("gpus", "timeout")}])
        self.assertEqual((kept["repeats"], kept["gpus"], kept["timeout"]), (commands.REPEATS, commands.GPUS, commands.TIMEOUT))
        self.assertEqual((kept["repeats"], kept["gpus"]), (3, 1))  # the defaults the owner confirmed
        self.assertEqual(kept["numbers"], claim()["numbers"])
        self.assertEqual(kept["memory"], {"json": "memory.peak_mib", "tolerance_percent": 5})
        self.assertEqual(commands.listed(None), [])
        self.assertEqual(commands.declared({"performance_commands": [kept]}), [kept])
        self.assertEqual([commands.declared(value) for value in (None, {}, {"performance_commands": "x"})], [[], [], []])
        # The memory figure is a number of its own beside the others, for which lower is better.
        self.assertEqual([(spec["name"], spec["direction"]) for spec in commands.specs(kept)],
                         [("tokens_per_second", "higher"), ("first_token_ms", "lower"), ("peak_memory", "lower")])

    def test_the_check_of_a_run_carries_the_gpus_the_manifests_directories_and_hides_devices_from_a_processor_command(self):
        on_gpu, = commands.listed([claim(gpus=2, env={"HF_HUB_OFFLINE": "1"})])
        made = commands.check(on_gpu, {"asset_directories": ["/data/weights"], "cache_directories": ["/data/kernels"]})
        self.assertEqual((made["name"], made["gpus"], made["timeout"], made["compare"], made["env"], made["assets"], made["caches"]),
                         ("performance-command-text-speed", 2, 60, "exit", {"HF_HUB_OFFLINE": "1"}, ["/data/weights"],
                          ["/data/kernels"]))
        on_processor, = commands.listed([claim(env={"CUDA_VISIBLE_DEVICES": "0"})])
        made = commands.check(on_processor)
        self.assertNotIn("gpus", made)
        self.assertEqual(made["env"], performance.HIDDEN_DEVICES)  # whatever its own environment says of them

    def test_what_is_no_command_claim_is_refused_with_its_id_and_what_is_wrong(self):
        number = claim()["numbers"][0]
        for value, message in (
                ("x", "must be a list of at most 8 command claims"), ([claim()] * 9, "must be a list of at most 8"),
                ([claim(), claim()], "text-speed: the id is used twice"), ([{"measures": "x"}], "#1: it has no id"),
                ([claim(id="Text Speed")], "#1: id must be 1 to 40"), ([claim(shell=True)], "text-speed: unknown field shell"),
                ([claim(measures="")], "measures must be one sentence"), ([claim(repeats=1)], "repeats must be an integer from 2 to 10"),
                ([claim(gpus=-1)], "gpus must be an integer from 0 to 64"), ([claim(scripts=[])], "scripts must list 1 to 32"),
                ([claim(scripts=["../speed.py"])], "scripts must list 1 to 32"), ([claim(scripts=["/abs/speed.py"])], "scripts must list"),
                ([claim(numbers=[], memory=None)], "at least one number or a memory figure"),
                ([claim(numbers=[number, number])], "two numbers have the same name"),
                ([claim(numbers=[{**number, "name": "peak_memory"}])], "number #1: name must be"),
                ([claim(numbers=[{**number, "direction": "up"}])], 'direction must be "higher" or "lower"'),
                ([claim(numbers=[{**number, "json": "a.b"}])], "exactly one of regex and json"),
                ([claim(numbers=[{**number, "regex": "speed: [0-9.]+"}])], "exactly one group"),
                ([claim(numbers=[{**number, "regex": "(a)(b)"}])], "exactly one group"),
                ([claim(numbers=[{**number, "regex": "(unclosed"}])], "exactly one group"),
                ([claim(numbers=[{"name": "n", "json": "a..b", "direction": "lower"}])], "json must be a path"),
                ([claim(numbers=[{**number, "tolerance_percent": 0}])], "tolerance_percent must be a number above 0"),
                ([claim(numbers=[{**number, "max_spread_percent": True}])], "max_spread_percent must be a number"),
                ([claim(memory={"regex": "(x)", "direction": "lower"})], "memory is an object"),
                ([claim(timeout=0)], "timeout must be a finite number"), ([claim(argv=[])], "argv must be a nonempty list"),
                ([claim(env={"A B": "1"})], "env must map")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "Manifest performance_commands.*" + message):
                commands.listed(value)

    def test_a_script_is_an_ordinary_file_of_the_original_where_the_manifest_is_planned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bench").mkdir()
            (root / "bench" / "speed.py").write_text(BENCH)
            (root / "bench" / "linked.py").symlink_to(root / "bench" / "speed.py")
            self.assertEqual(commands.listed([claim()], root)[0]["scripts"], ["bench/speed.py"])
            for scripts in (["bench/missing.py"], ["bench/linked.py"], ["bench"]):
                with self.subTest(scripts=scripts), self.assertRaisesRegex(ValueError, "scripts names no ordinary file"):
                    commands.listed([claim(scripts=scripts)], root)
            self.assertEqual(len(commands.listed([claim(scripts=["bench/missing.py"])])), 1)  # a frozen manifest names no directory


class ReadingTests(unittest.TestCase):
    """How a number is found in what the command printed, and which way is worse."""

    def test_a_pattern_takes_its_last_match_in_the_output_and_the_error_stream_only_where_the_output_has_none(self):
        spec = {"regex": r"speed: ([0-9.eE+-]+) tokens/s"}
        self.assertEqual(commands.extract(spec, "speed: 3.0 tokens/s\nspeed: 101.5 tokens/s\n", "speed: 7 tokens/s"), 101.5)
        self.assertEqual(commands.extract(spec, "nothing here\n", "speed: 7 tokens/s\n"), 7.0)
        self.assertEqual(commands.extract(spec, "speed: 1e2 tokens/s"), 100.0)
        self.assertIsNone(commands.extract(spec, "speed: fast tokens/s", ""))
        self.assertIsNone(commands.extract({"regex": r"speed: (\S+)"}, "speed: 1,234", ""))  # no number as it stands
        self.assertIsNone(commands.extract({"regex": r"value: (\S+)"}, "value: nan"))
        self.assertIsNone(commands.extract({"regex": r"value: (\S+)"}, "value: inf"))

    def test_a_pattern_is_run_on_one_bounded_line_at_a_time_and_its_search_is_given_up_in_time(self):
        # Review E-8: the pattern of the documentation took 135 s on one line of 80,000 dots (the square of the
        # line's length), after the command had ended and no time limit of a run applied; at the 4 MiB that are
        # read the measurement did not return.
        spec = {"regex": r"([0-9.]+) tokens/s"}
        self.assertIsNone(commands.extract(spec, "." * 80000 + "\n", "9" * 80000))  # returns: a fraction of a second
        # A line ends at a line feed or a carriage return (a progress line written over itself), the last line
        # that holds the number gives it, and a result at the end of a long line is found.
        self.assertEqual(commands.extract(spec, "10.0 tokens/s\r20.0 tokens/s\r\nfinal: 100.0 tokens/s\n" + "." * 80000 + "\n"), 100.0)
        self.assertEqual(commands.extract(spec, "x" * 50000 + " speed: 7.5 tokens/s"), 7.5)
        self.assertIsNone(commands.extract(spec, "speed: 7.5 tokens/s" + "x" * commands.MAX_LINE))  # only a line's end is searched
        self.assertIsNone(commands.extract({"regex": r"speed:\s+([0-9.]+)"}, "speed:\n7.5\n"))  # a pattern spans no line

        class Recording:
            """In a pattern's place: what it is run on."""
            def __init__(self):
                self.lines = []

            def finditer(self, line):
                self.lines.append(line)
                return iter(())
        seen = Recording()
        self.assertEqual(commands._last_match(seen, "first\n" + "a" * 5000 + "\rlast"), (None, True))
        self.assertEqual(seen.lines, ["last", "a" * commands.MAX_LINE, "first"])  # from the last line back, each bounded
        # The search for one number in one stream ends after SEARCH_SECONDS: nothing is found, and the other
        # stream is not asked in its place.
        clock = iter([0.0, 1.0, commands.SEARCH_SECONDS + 1.5])
        with patch.object(commands.time, "monotonic", lambda: next(clock)):
            late = Recording()
            self.assertEqual(commands._last_match(late, "one\ntwo\nthree"), (None, False))
        self.assertEqual(late.lines, ["three"])
        with patch.object(commands, "_last_match", side_effect=[(None, False), ("7", True)]) as searched:
            self.assertIsNone(commands.extract(spec, "out", "err"))
        self.assertEqual(searched.call_count, 1)

    def test_a_path_reads_the_json_the_command_prints_whole_or_as_its_last_json_line(self):
        document = {"latency": {"first": [{"ms": 6.1}, {"ms": 9}]}, "count": 3, "ok": True, "text": "12"}
        for output in (json.dumps(document), json.dumps(document, indent=2), "loading\n" + json.dumps({"count": 1}) + "\n"
                       + json.dumps(document) + "\ndone\n"):
            with self.subTest(output=output[:20]):
                self.assertEqual(commands.extract({"json": "latency.first[0].ms"}, output), 6.1)
                self.assertEqual(commands.extract({"json": "latency.first[1].ms"}, output), 9.0)
                self.assertEqual(commands.extract({"json": "count"}, output), 3.0)
        self.assertEqual(commands.extract({"json": "[1].seconds"}, '[{"seconds": 1}, {"seconds": 2.5}]'), 2.5)
        for path in ("latency.first[2].ms", "latency.second", "ok", "text", "latency", "count.more"):
            self.assertIsNone(commands.extract({"json": path}, json.dumps(document)), path)  # absent, or no number
        self.assertIsNone(commands.extract({"json": "count"}, "count: 3\n"))  # no JSON was printed

    def test_worse_is_read_in_the_numbers_direction_and_a_halved_throughput_is_a_doubled_time(self):
        self.assertEqual(commands.worse_percent(100.0, 80.0, "higher"), 25.0)   # tokens/s: fewer is worse
        self.assertEqual(commands.worse_percent(100.0, 50.0, "higher"), 100.0)
        self.assertEqual(commands.worse_percent(100.0, 125.0, "higher"), -20.0)  # more is better
        self.assertEqual(commands.worse_percent(6.0, 7.5, "lower"), 25.0)       # milliseconds, memory: more is worse
        self.assertEqual(commands.worse_percent(6.0, 3.0, "lower"), -50.0)
        self.assertEqual(commands.worse_percent(6.0, 6.0, "lower"), 0.0)
        self.assertEqual(commands.spread_percent([100.0, 101.5, 99.0]), 2.5)  # (largest - smallest) / median
        self.assertIsNone(commands.spread_percent([0.0, 0.0]))


class FreezeTests(unittest.TestCase):
    """Which numbers the original's repeats make criteria (pure functions on given runs)."""

    def frozen(self, runs, **more):
        row, = rows(**more)
        return commands.frozen(row, {"reason": None, "runs": {"original": runs}})

    def test_a_number_is_a_criterion_only_when_the_originals_repeats_are_within_its_spread(self):
        # The text benchmark of the field report repeated to 1.5%; a number that jumps by 9% is no criterion.
        row = self.frozen([run({"tokens_per_second": speed, "first_token_ms": first, "peak_memory": 512.0}, seconds=took)
                           for speed, first, took in ((100.0, 6.10, 40.0), (101.5, 6.19, 43.0), (100.5, 6.65, 41.0))])
        self.assertEqual((row["status"], row["run_seconds"]), ("measured", 41.0))
        self.assertNotIn("reason", row)
        speed, first, memory = row["numbers"]
        self.assertEqual({key: speed[key] for key in ("criterion", "original", "spread_percent", "samples", "max_spread_percent")},
                         {"criterion": True, "original": 100.5, "spread_percent": 1.49, "samples": [100.0, 101.5, 100.5],
                          "max_spread_percent": 5.0})  # half its tolerance of 10%, since it names no spread
        self.assertNotIn("reason", speed)
        # Not stable enough to be a criterion, with the spread that was measured: 9% against the 10% allowed
        # is steady for the owner's tolerance of 20% (half of it), and not for a number that allows 5% (2.5%).
        self.assertEqual((first["criterion"], first["spread_percent"], first["max_spread_percent"]), (True, 8.89, 10.0))
        tight, = self.frozen([run({"tokens_per_second": 100.0, "first_token_ms": value, "peak_memory": 512.0})
                              for value in (6.10, 6.19, 6.65)], numbers=[{"name": "first_token_ms", "json": "a", "direction": "lower",
                                                                         "tolerance_percent": 5}], memory=None)["numbers"]
        self.assertEqual({key: tight.get(key) for key in ("criterion", "reason", "spread_percent", "max_spread_percent", "original")},
                         {"criterion": False, "reason": "not_stable", "spread_percent": 8.89, "max_spread_percent": 2.5,
                          "original": 6.19})
        self.assertEqual((memory["criterion"], memory["spread_percent"], memory["memory"], memory["direction"]),
                         (True, 0.0, True, "lower"))
        # A spread the claim names decides in the place of half the tolerance.
        named, = self.frozen([run({"first_token_ms": value}) for value in (6.10, 6.19, 6.65)], memory=None,
                             numbers=[{"name": "first_token_ms", "json": "a", "direction": "lower", "tolerance_percent": 5,
                                       "max_spread_percent": 9}])["numbers"]
        self.assertEqual((named["criterion"], named["max_spread_percent"]), (True, 9))

    def test_a_number_the_output_does_not_hold_says_so_and_the_claim_keeps_the_outputs_tail(self):
        tail = {"stdout": "speed: 100.0 tokens/s\n", "stderr": ""}
        row = self.frozen([run({"tokens_per_second": 100.0, "first_token_ms": None, "peak_memory": 512.0}, output_tail=tail)] * 3)
        self.assertEqual((row["status"], row["output_tail"]), ("measured", tail))
        self.assertEqual([(number["name"], number["criterion"], number.get("reason")) for number in row["numbers"]],
                         [("tokens_per_second", True, None), ("first_token_ms", False, "number_not_found"),
                          ("peak_memory", True, None)])

    def test_a_command_that_fails_or_does_not_end_on_the_original_is_not_measured_and_says_why(self):
        tail = {"stdout": "", "stderr": "Traceback ...\nRuntimeError: CUDA out of memory\n"}
        none = {"tokens_per_second": None, "first_token_ms": None, "peak_memory": None}
        for runs, reason in (([run(none, status="failed", output_tail=tail)], "fails_on_original"),
                             ([run(none, status="timed_out", output_tail=tail)], "too_slow"),
                             ([run(none, status="execution_failed", output_tail=tail)], "not_started")):
            row = self.frozen(runs)
            self.assertEqual((row["status"], row["reason"], row["output_tail"]), ("not_measured", reason, tail))
            self.assertEqual({(number["criterion"], number["reason"]) for number in row["numbers"]}, {(False, reason)})
        # A batch that ran nothing of the claim gives its reason; one this module has no word for is a trial that could not run.
        row, = rows()
        for given, reason in (("no_gpu_available", "no_gpu_available"), ("budget_exhausted", "budget_exhausted"),
                              ("contract_files_changed", "script_missing"), ("something_else", "trial_unavailable")):
            self.assertEqual(commands.frozen(row, {"reason": given})["reason"], reason)
        self.assertEqual(set(commands.REASONS) >= {"not_stable", "number_not_found", "fails_on_original", "too_slow"}, True)

    def test_a_number_that_names_no_tolerance_takes_the_owners_and_a_pending_claim_has_no_criterion(self):
        row, = rows(tolerance=30)
        self.assertEqual([(number["name"], number["tolerance_percent"], number["max_spread_percent"]) for number in row["numbers"]],
                         [("tokens_per_second", 10, 5.0), ("first_token_ms", 30, 15.0), ("peak_memory", 5, 2.5)])
        self.assertEqual((row["status"], row["reason"], commands.criteria({"commands": [row]})), ("not_measured", "freeze_not_run", 0))
        self.assertEqual(commands.criteria(None), 0)


class JudgingTests(unittest.TestCase):
    """What a comparison says of a number from the runs of both sides (pure functions)."""

    def setUp(self):
        row, = rows()
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": [
            run({"tokens_per_second": 100.0, "first_token_ms": 6.0, "peak_memory": 512.0})] * 3}})
        self.contract = performance.build_contract(".", SETTINGS, "0" * 40, None, [], {}, 0.0, commands=[frozen])
        self.row, = self.contract["commands"]

    def judged(self, original, candidate):
        found = {"reason": None, "runs": {"original": original, "candidate": candidate}}
        return {item["name"]: item for item in commands.compared(self.row, found)}

    def sides(self, speeds, others, first=6.0, memory=512.0):
        return ([run({"tokens_per_second": speed, "first_token_ms": 6.0, "peak_memory": 512.0}) for speed in speeds],
                [run({"tokens_per_second": speed, "first_token_ms": first, "peak_memory": memory}) for speed in others])

    def test_the_candidates_median_is_held_against_the_originals_in_each_numbers_direction_with_its_tolerance(self):
        found = self.judged(*self.sides([100.0, 101.0, 99.0], [92.0, 80.0, 91.0], first=6.5, memory=560.0))
        speed, first, memory = (found[name] for name in ("tokens_per_second", "first_token_ms", "peak_memory"))
        # 100 against 91 tokens/s is 9.9% worse, within 10%; one slow repeat of the candidate does not decide.
        self.assertEqual({key: speed[key] for key in ("id", "kind", "command", "criterion", "status", "original", "candidate",
                                                      "slower_percent", "allowed_percent", "spread_percent", "repeats")},
                         {"id": "perf-1", "kind": "command", "command": "text-speed", "criterion": True, "status": "passed",
                          "original": 100.0, "candidate": 91.0, "slower_percent": 9.9, "allowed_percent": 10,
                          "spread_percent": 2.0, "repeats": 3})
        self.assertEqual(speed["samples"], {"original": [100.0, 101.0, 99.0], "candidate": [92.0, 80.0, 91.0]})
        self.assertEqual((speed["capability"], "measures" in speed, "function" in speed), (None, False, False))
        # 6.0 against 6.5 ms is 8.3% worse and the owner's 20% allows it; 512 against 560 MiB is 9.4% and 5% does not.
        self.assertEqual((first["status"], first["slower_percent"], first["allowed_percent"]), ("passed", 8.3, 20))
        self.assertEqual((memory["status"], memory["slower_percent"], memory["allowed_percent"]), ("slower", 9.4, 5))
        # A candidate that is better in a number's direction has a negative difference.
        faster = self.judged(*self.sides([100.0] * 3, [125.0] * 3, first=3.0))
        self.assertEqual([faster[name]["slower_percent"] for name in ("tokens_per_second", "first_token_ms")], [-20.0, -50.0])
        self.assertEqual(self.judged(*self.sides([100.0] * 3, [89.0] * 3))["tokens_per_second"]["status"], "slower")  # 12.4%

    def test_an_original_that_is_not_steady_in_the_comparisons_batch_decides_nothing(self):
        found = self.judged(*self.sides([100.0, 110.0, 95.0], [60.0] * 3))["tokens_per_second"]
        self.assertEqual((found["status"], found["reason"], found["spread_percent"], found["slower_percent"]),
                         ("inconclusive", "too_noisy", 15.0, 66.7))  # 15% against the 5% a criterion may differ by

    def test_a_number_the_candidates_output_does_not_hold_is_a_failed_measurement_with_the_outputs_tail(self):
        tail = {"stdout": "speed: n/a\n", "stderr": "warning: empty batch\n"}
        original = [run({"tokens_per_second": 100.0, "first_token_ms": 6.0, "peak_memory": 512.0})] * 3
        candidate = [run({"tokens_per_second": None, "first_token_ms": 6.0, "peak_memory": 512.0}, output_tail=tail)] * 3
        found = self.judged(original, candidate)
        self.assertEqual({key: found["tokens_per_second"][key] for key in ("status", "reason", "output_tail", "exit_code")},
                         {"status": "error", "reason": "number_not_found", "output_tail": tail, "exit_code": 0})
        self.assertEqual([found[name]["status"] for name in ("first_token_ms", "peak_memory")], ["passed", "passed"])
        # On the original's side it says nothing against the candidate.
        self.assertEqual({key: self.judged(candidate, original)["tokens_per_second"][key] for key in ("status", "reason")},
                         {"status": "inconclusive", "reason": "original_failed"})

    def test_a_command_that_fails_or_does_not_end_on_the_candidate_fails_every_criterion_of_the_claim(self):
        tail = {"stdout": "", "stderr": "AttributeError: module 'pkg' has no attribute 'generate'\n"}
        original = [run({"tokens_per_second": 100.0, "first_token_ms": 6.0, "peak_memory": 512.0})]
        none = {"tokens_per_second": None, "first_token_ms": None, "peak_memory": None}
        failed = self.judged(original, [run(none, status="failed", output_tail=tail)])
        self.assertEqual({(item["status"], item["reason"], item["exit_code"]) for item in failed.values()},
                         {("error", "command_failed", 1)})
        self.assertEqual(failed["peak_memory"]["output_tail"], tail)
        stopped = self.judged(original, [run(none, status="timed_out", output_tail=tail)])
        self.assertEqual({item["status"] for item in stopped.values()}, {"timed_out"})
        # The original's own failure in the batch, and a batch that did not run the claim, decide nothing.
        self.assertEqual({(item["status"], item["reason"]) for item in self.judged(
            [run(none, status="failed", output_tail=tail)], []).values()}, {("inconclusive", "original_failed")})
        unreached = commands.compared(self.row, {"reason": "no_gpu_available"})
        self.assertEqual({(item["status"], item["reason"]) for item in unreached}, {("inconclusive", "no_gpu_available")})

    def test_a_figure_of_the_candidate_that_is_not_positive_is_no_measurement_in_either_direction(self):
        # Review E-9: "peak memory: 0.0 MiB" is what a candidate prints that never reached the device; where lower
        # is better it read as 100% better and passed.
        found = self.judged(*self.sides([100.0] * 3, [0.0] * 3, first=0.0, memory=0.0))
        self.assertEqual({name: (item["status"], item["reason"], item["original"], item["candidate"], "slower_percent" in item)
                          for name, item in found.items()},
                         {"tokens_per_second": ("error", "not_positive", 100.0, 0.0, False),
                          "first_token_ms": ("error", "not_positive", 6.0, 0.0, False),   # before: passed, -100.0
                          "peak_memory": ("error", "not_positive", 512.0, 0.0, False)})   # before: passed, -100.0
        self.assertEqual(self.judged(*self.sides([100.0] * 3, [100.0] * 3, first=-1.0))["first_token_ms"]["status"], "error")
        # One repeat at zero does not decide: the median does.
        self.assertEqual(self.judged(*self.sides([100.0] * 3, [0.0, 99.0, 100.0]))["tokens_per_second"]["status"], "passed")
        # The original's own figure that is not positive says nothing against the candidate, as before.
        original, candidate = self.sides([0.0] * 3, [50.0] * 3)
        self.assertEqual({key: self.judged(original, candidate)["tokens_per_second"][key] for key in ("status", "reason")},
                         {"status": "inconclusive", "reason": "not_positive"})
        # A number that is no criterion is reported with its figures and no difference.
        row = {**self.row, "numbers": [{**number, "criterion": False, "reason": "not_stable"} for number in self.row["numbers"]]}
        speed = commands.compared(row, {"reason": None, "runs": dict(zip(("original", "candidate"), self.sides([100.0] * 3, [0.0] * 3)))})[0]
        self.assertEqual((speed["status"], speed["candidate"], "slower_percent" in speed), ("measured", 0.0, False))

    def test_a_run_that_printed_more_than_is_read_gives_no_number_and_says_so(self):
        # Review E-7: of an output longer than what is read the beginning is kept, so the pattern's last match was
        # a progress line and a criterion was frozen on it (50 tokens/s where the result was 100), and nothing said so.
        tail = {"stdout": "... 50.0 tokens/s\n", "stderr": ""}
        cut = run({"tokens_per_second": None, "first_token_ms": None, "peak_memory": None}, output_tail=tail)
        cut["output_truncated"] = True
        whole = run({"tokens_per_second": 100.0, "first_token_ms": 6.0, "peak_memory": 512.0})
        row, = rows()
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": [whole, cut, whole]}})
        self.assertEqual((frozen["status"], frozen["output_truncated"], frozen["output_tail"]), ("measured", True, tail))
        self.assertEqual({(number["criterion"], number["reason"]) for number in frozen["numbers"]}, {(False, "output_truncated")})
        found = self.judged([whole] * 3, [whole, cut, whole])
        self.assertEqual({(item["status"], item["reason"], item["output_truncated"]) for item in found.values()},
                         {("error", "output_truncated", True)})
        self.assertEqual({(item["status"], item["reason"]) for item in self.judged([whole, cut], [whole] * 2).values()},
                         {("inconclusive", "original_failed")})
        self.assertIn("output_truncated", commands.REASONS)

    def test_a_number_that_is_no_criterion_is_measured_and_decides_nothing(self):
        row = {**self.row, "numbers": [{**number, "criterion": False, "reason": "not_stable"} for number in self.row["numbers"]]}
        found = {"reason": None, "runs": dict(zip(("original", "candidate"), self.sides([100.0] * 3, [10.0] * 3)))}
        speed = commands.compared(row, found)[0]
        self.assertEqual((speed["criterion"], speed["status"], speed["reason"], speed["slower_percent"]),
                         (False, "measured", "not_stable", 900.0))
        self.assertEqual({item["status"] for item in commands.compared(row, {"reason": "budget_exhausted"})}, {"not_measured"})


class Repository(unittest.TestCase):
    """A small project with its own speed script, committed, and candidates on branches of it."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name).resolve() / "tree"
        (cls.root / "pkg").mkdir(parents=True)
        (cls.root / "bench").mkdir()
        git(cls.root, "init", "-q", ".")
        (cls.root / "pkg" / "__init__.py").write_text(LIBRARY)
        (cls.root / "bench" / "speed.py").write_text(BENCH)
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.head = git(cls.root, "rev-parse", "HEAD")
        cls.manifest = {"performance_commands": commands.listed([claim(env={"PYTHONPATH": "."})], cls.root)}
        cls.config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": cls.manifest}
        cls.pending = commands.pending(cls.manifest["performance_commands"], cls.manifest, 20, cls.root)
        cls.frozen = commands.freeze(cls.root, cls.head, cls.pending, SETTINGS, time.time() + 600)
        cls.contract = performance.build_contract(cls.root, SETTINGS, cls.head, None, [], {}, 0.0, scope="declared", claims=[],
                                                  commands=cls.frozen["rows"], commands_place=cls.frozen["place"])

    @classmethod
    def commit(cls, branch, files, removed=()):
        """A commit on ``branch`` that changes ``files`` of the original, without the files ``removed``; the
        checkout is left at the original."""
        git(cls.root, "checkout", "-q", "-b", branch, cls.head)
        try:
            for name in removed:
                git(cls.root, "rm", "-q", name)
            for name, text in files.items():
                (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
                (cls.root / name).write_text(text)
            git(cls.root, "add", "-A")
            git(cls.root, "commit", "-q", "-m", branch)
            return git(cls.root, "rev-parse", "HEAD")
        finally:
            git(cls.root, "checkout", "-q", "-f", cls.head)

    def compare(self, commit, **more):
        return performance.compare(self.config, {}, self.contract, original={"root": self.root, "commit": self.head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600, **more)


class PreparedEntriesTests(unittest.TestCase):
    """The arms of a measurement are exports of the original's commit: what the original's preparation left
    beside its source (a module a build generated) is no part of that commit. The job's baseline records those
    entries, and the exports of a knockout were lent them; the arms of a measurement were not, so a benchmark that
    imports such a module passed as a check and failed in every arm."""

    ENTRIES = [{"path": "pkg/_generated.py", "kind": "file", "sha256": "0" * 64, "bytes": 12}]

    def exports(self, measure, original, **more):
        """Every export ``measure`` makes, as (the name of the tree, the commit, what it was lent)."""
        from nanolize import leaf_test_validity as validity
        made = []

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            made.append((tree.name, commit, lent))
            tree.mkdir()
            return None
        with tempfile.TemporaryDirectory() as directory, patch.object(validity, "export", export), \
                patch.object(validity, "_signature", lambda tree: {}), patch.object(validity, "_directories", lambda tree: []):
            answer = measure(Path(directory), original, {"commit": "c" * 40}, [], **more)
        self.assertIsNone(answer["reason"], answer)
        return made

    def test_the_originals_arms_are_lent_the_entries_its_preparation_left_and_the_candidates_arm_is_not(self):
        original = {"root": "/original", "commit": "a" * 40}
        lent = {"prepared": self.ENTRIES}
        timed = lambda root, arm, third, files: performance._measure_here(root, arm, third, files, {}, SETTINGS,
                                                                          time.monotonic() + 60, False, None)
        claimed = lambda root, arm, third, files: commands.measure_here(root, arm, third, files, time.monotonic() + 60,
                                                                       False, None)
        self.assertEqual(self.exports(timed, {**original, **lent}), [
            ("original", "a" * 40, lent), ("original_again", "a" * 40, lent), ("candidate", "c" * 40, {})])
        self.assertEqual(self.exports(claimed, {**original, **lent}), [("original", "a" * 40, lent), ("candidate", "c" * 40, {})])
        # A job without preparation recipes records none: its exports are asked for as they always were.
        self.assertEqual([entry[2] for entry in self.exports(timed, original)], [{}, {}, {}])
        self.assertEqual([entry[2] for entry in self.exports(claimed, original)], [{}, {}])


class MeasurementTests(Repository):
    """The freeze and the comparison on a real repository, where the checks run here."""

    def test_a_comparison_passes_what_the_originals_preparation_left_on_to_its_batches(self):
        sent = []

        def batches(root, original, *rest, **more):
            sent.append(original)
            return {}, {}, "contract_files_changed", {}
        for extra in ({"prepared": PreparedEntriesTests.ENTRIES}, {}):
            sent.clear()
            with patch.object(performance, "_batches", batches):
                performance.compare(self.config, {}, self.contract, original={"root": self.root, "commit": self.head, **extra},
                                    candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 60)
            self.assertEqual(sent, [{"root": str(self.root), "commit": self.head, **extra}])

    def test_the_freeze_runs_the_original_repeats_times_and_the_contract_counts_the_steady_numbers(self):
        row, = self.frozen["rows"]
        self.assertEqual((row["status"], self.frozen["place"]["kind"]), ("measured", "local"))
        self.assertEqual([(number["name"], number["criterion"], number["samples"], number["spread_percent"]) for number in row["numbers"]],
                         [("tokens_per_second", True, [100.0] * 3, 0.0), ("first_token_ms", True, [6.0] * 3, 0.0),
                          ("peak_memory", True, [512.0] * 3, 0.0)])
        self.assertEqual(row["scripts"][0]["path"], "bench/speed.py")
        self.assertEqual(len(row["scripts"][0]["sha256"]), 64)
        contract = self.contract
        self.assertEqual([number["id"] for number in contract["commands"][0]["numbers"]], ["perf-1", "perf-2", "perf-3"])
        self.assertEqual({key: contract["summary"][key] for key in ("benchmarks", "criteria", "commands", "commands_measured")},
                         {"benchmarks": 3, "criteria": 3, "commands": 1, "commands_measured": 1})
        self.assertEqual(contract["commands_place"]["kind"], "local")
        self.assertFalse(performance.nothing_declared(contract))  # no claim of a document, and yet something is held
        self.assertFalse(performance.undeclared(self.config))
        self.assertTrue(performance.undeclared({**self.config, "manifest": {}}))
        self.assertEqual(performance.commands({"manifest": self.manifest}), [])  # a job without performance acceptance has none
        with tempfile.TemporaryDirectory() as directory:
            performance.write_contract(directory, contract)
            self.assertEqual(performance.contract(directory), contract)
        self.assertEqual(git(self.root, "status", "--porcelain"), "")  # the checkout is as it was

    def test_the_original_against_itself_passes_and_the_record_lists_the_claim_with_both_sides(self):
        record = self.compare(self.head)
        self.assertEqual((record["status"], record["place"]["kind"], record["commands_place"]["kind"]), ("passed", "local", "local"))
        self.assertNotIn("behavior", record)
        self.assertEqual([(item["id"], item["kind"], item["status"], item["original"], item["candidate"]) for item in record["benchmarks"]],
                         [("perf-1", "command", "passed", 100.0, 100.0), ("perf-2", "command", "passed", 6.0, 6.0),
                          ("perf-3", "command", "passed", 512.0, 512.0)])
        self.assertEqual(record["summary"], {"benchmarks": 3, "criteria": 3, "passed": 3, "slower": 0, "error": 0, "timed_out": 0,
                                             "inconclusive": 0, "not_criteria": 0, "widened": 0, "largest_slower_percent": None})
        claimed, = record["commands"]
        self.assertEqual({key: claimed[key] for key in ("id", "status", "compared", "outcome", "criteria", "gpus", "repeats")},
                         {"id": "text-speed", "status": "measured", "compared": True, "outcome": "passed", "criteria": 3,
                          "gpus": 0, "repeats": 3})
        self.assertEqual(claimed["measures"], "Tokens per second of the text benchmark.")

    def test_both_sides_run_the_originals_benchmark_script_whatever_the_candidate_wrote_there(self):
        # A candidate that is slower, uses more memory and rewrote the script to print better numbers: what is
        # measured is the original's script on the candidate's library.
        commit = self.commit("rewrote-the-benchmark", {
            "pkg/__init__.py": "SPEED = 80.0\nMEMORY = 600\nFIRST = 6.0\n",
            "bench/speed.py": "print('speed: 9999.0 tokens/s')\nprint('{\"memory\": {\"peak_mib\": 1}, \"runs\": [{\"first_token_ms\": 0.1}]}')\n"})
        record = self.compare(commit)
        found = {item["name"]: item for item in record["benchmarks"]}
        self.assertEqual({name: (item["status"], item["candidate"], item["slower_percent"]) for name, item in found.items()},
                         {"tokens_per_second": ("slower", 80.0, 25.0), "first_token_ms": ("passed", 6.0, 0.0),
                          "peak_memory": ("slower", 600.0, 17.2)})
        self.assertEqual((record["status"], record["summary"]["slower"], record["summary"]["largest_slower_percent"]),
                         ("failed", 2, 25.0))
        self.assertEqual(record["commands"][0]["outcome"], "slower")
        # So where the candidate holds nothing, or a directory, at the script's path.
        for branch, files in (("no-benchmark", {"pkg/__init__.py": LIBRARY.replace("100.0", "97.0")}),
                              ("a-directory-there", {"bench/speed.py/x.txt": "x"})):
            with self.subTest(branch=branch):
                record = self.compare(self.commit(branch, files, removed=["bench/speed.py"]))
                self.assertEqual((record["status"], record["benchmarks"][0]["candidate"]),
                                 ("passed", 97.0 if branch == "no-benchmark" else 100.0))
        self.assertEqual(git(self.root, "status", "--porcelain"), "")

    def test_a_candidate_whose_output_lacks_a_number_fails_that_criterion_and_the_record_quotes_the_output(self):
        commit = self.commit("no-first-token", {"pkg/__init__.py": LIBRARY.replace("FIRST = 6.0", "FIRST = None")})
        record = self.compare(commit)
        found = {item["name"]: item for item in record["benchmarks"]}
        self.assertEqual((found["first_token_ms"]["status"], found["first_token_ms"]["reason"]), ("error", "number_not_found"))
        self.assertIn('"first_token_ms": null', found["first_token_ms"]["output_tail"]["stdout"])
        self.assertIn("note on the error stream", found["first_token_ms"]["output_tail"]["stderr"])
        self.assertEqual([found[name]["status"] for name in ("tokens_per_second", "peak_memory")], ["passed", "passed"])
        self.assertEqual((record["status"], record["summary"]["error"]), ("failed", 1))
        # A library that no longer has what the script calls: the command fails, and every criterion with it.
        broken = self.compare(self.commit("no-speed", {"pkg/__init__.py": "MEMORY = 512\nFIRST = 6.0\n"}))
        self.assertEqual({(item["status"], item["reason"]) for item in broken["benchmarks"]}, {("error", "command_failed")})
        self.assertIn("AttributeError", broken["benchmarks"][0]["output_tail"]["stderr"])
        # No view of the record quotes an output or the claim's command.
        for view in (performance_evidence.result(broken, "artifact-1"), performance_evidence.attempt_summary(broken)):
            self.assertFalse([word for word in ("AttributeError", "output_tail", "bench/speed.py", "Tokens per second")
                              if word in json.dumps(view)])

    def test_behavior_with_gaps_measures_the_command_claims_alone_and_the_record_says_so(self):
        record = self.compare(self.head, verified=False)
        # Information: every number passed, and the comparison as a whole decides nothing (before: "passed", which
        # every reader of a status took for performance that is preserved).
        self.assertEqual((record["status"], record["behavior"]), ("inconclusive", performance.UNVERIFIED))
        self.assertEqual(([item["status"] for item in record["benchmarks"]], record["commands"][0]["outcome"],
                          record["summary"]["passed"]), (["passed"] * 3, "passed", 3))
        self.assertEqual(performance.UNVERIFIED, "not_fully_verified")
        self.assertTrue(performance_evidence.unverified(record))
        self.assertEqual((performance_evidence.acceptance(record), performance_evidence.missed(self.config, record),
                          performance_evidence.verdict(self.config, {"performance": record})),
                         ("not_established", True, {"status": "inconclusive", "failed": []}))
        # So for a candidate that is worse: no failure of the record, and nothing a repair policy reads as one.
        slower = self.compare(self.commit("slower-with-gaps", {"pkg/__init__.py": LIBRARY.replace("100.0", "70.0")}), verified=False)
        self.assertEqual((slower["status"], slower["commands"][0]["outcome"], slower["summary"]["slower"],
                          performance_evidence.acceptance(slower)), ("inconclusive", "slower", 1, "not_established"))
        self.assertEqual(self.compare(self.head)["status"], "passed")  # a verified comparison is judged as it always was
        # A contract that also holds a designed benchmark leaves that one undecided: it waits for the acceptance.
        file = {"path": "bench_core.py", "sha256": "0" * 64, "kind": "time", "capability": "core",
                "check": {"name": "performance-core-1", "argv": [sys.executable, "bench_core.py"], "timeout": 60},
                "cases": [{"id": "perf-9", "function": "bench_core", "measures": "A call.", "criterion": True, "calls": 3}]}
        both = {**self.contract, "files": [file]}
        with patch.object(performance, "_time_file", side_effect=AssertionError("a designed file was measured")):
            record = performance.compare(self.config, {}, both, original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 600,
                                         verified=False)
        self.assertEqual([(item["id"], item["status"], item.get("reason")) for item in record["benchmarks"]],
                         [("perf-9", "inconclusive", "behavior_acceptance_pending"), ("perf-1", "passed", None),
                          ("perf-2", "passed", None), ("perf-3", "passed", None)])
        self.assertEqual((record["status"], record["behavior"]), ("inconclusive", "not_fully_verified"))

    def test_one_run_returns_the_numbers_the_time_and_the_memory_and_leaves_the_checkout_as_it_was(self):
        found = commands.run_once(self.root, self.manifest["performance_commands"][0], self.manifest, commit=self.head)
        self.assertEqual((found["status"], found["numbers"], found["memory"], found["missing"]),
                         ("passed", {"tokens_per_second": 100.0, "first_token_ms": 6.0}, 512.0, []))
        self.assertGreater(found["seconds"], 0)
        self.assertNotIn("output_tail", found)
        self.assertEqual(git(self.root, "status", "--porcelain", "--ignored"), "")
        # A declaration that does not find its number says which, with the output's tail; no memory figure, none returned.
        wrong, = commands.listed([claim(env={"PYTHONPATH": "."}, memory=None, numbers=[
            {"name": "tokens_per_second", "regex": r"throughput: ([0-9.]+)", "direction": "higher"}])])
        found = commands.run_once(self.root, wrong, commit=self.head)
        self.assertEqual((found["status"], found["numbers"], found["memory"], found["missing"]),
                         ("passed", {"tokens_per_second": None}, None, ["tokens_per_second"]))
        self.assertIn("speed: 100.0 tokens/s", found["output_tail"]["stdout"])
        self.assertEqual(commands.run_once(self.root, wrong, commit="0" * 40)["status"], "not_exported")

    def test_a_real_run_that_prints_more_than_is_read_has_every_number_missing(self):
        # The process's output is kept from its beginning (here: a tenth of what it prints), and the result is its last line.
        chatty, = commands.listed([claim(memory=None, numbers=[
            {"name": "tokens_per_second", "regex": r"([0-9.]+) tokens/s", "direction": "higher"}], argv=[
            sys.executable, "-B", "-c", "print('progress: 50.0 tokens/s\\n' * 4000); print('final: 100.0 tokens/s')"])])
        self.assertEqual(commands.run_once(self.root, chatty, commit=self.head)["numbers"], {"tokens_per_second": 100.0})
        with patch.object(commands, "MAX_OUTPUT_BYTES", 10000):
            found = commands.run_once(self.root, chatty, commit=self.head)
        # Before: {"tokens_per_second": 50.0}, nothing missing, and no word of the cut where anybody read it.
        self.assertEqual((found["status"], found["numbers"], found["missing"], found["output_truncated"]),
                         ("passed", {"tokens_per_second": None}, ["tokens_per_second"], True))
        self.assertIn("progress: 50.0 tokens/s", found["output_tail"]["stdout"])

    def test_a_claim_that_declares_gpus_is_measured_only_where_there_is_a_device(self):
        on_gpu = commands.pending(commands.listed([claim(gpus=2, env={"PYTHONPATH": "."})]), {}, 20, self.root)
        asked = commands.asked(on_gpu[0], True)
        self.assertEqual((asked["device"], asked["check"]["gpus"], asked["batch_seconds"]), ("gpu", 2, 3 * 60))
        self.assertNotIn("device", commands.asked(self.pending[0], True))
        with patch.object(check_executor, "gpu_here", return_value=False):
            none = commands.freeze(self.root, self.head, on_gpu, SETTINGS, time.time() + 600)
        self.assertEqual((none["rows"][0]["status"], none["rows"][0]["reason"]), ("not_measured", "no_gpu_available"))
        with patch.object(check_executor, "gpu_here", return_value=True), \
                patch.object(check_executor, "gpu_models", return_value=["Test GPU"]):
            found = commands.freeze(self.root, self.head, on_gpu, SETTINGS, time.time() + 600)
        self.assertEqual((found["rows"][0]["status"], found["place"]["node"]["gpu"]), ("measured", ["Test GPU"]))
        # Once the original was timed, a comparison asks for the original's repeats by what a run took (twice
        # that and a minute, never more than the limit) and for the candidate's by the claim's own limit.
        again = commands.asked({**found["rows"][0], "run_seconds": 10.0}, False)
        self.assertEqual(again["batch_seconds"], 3 * (60 + 60))  # 2 x 10 s + 60 s a run would be 80 s: the time limit is less
        self.assertEqual(commands.asked({**found["rows"][0], "run_seconds": 0.0, "check": {**found["rows"][0]["check"], "timeout": 600}},
                                        False)["batch_seconds"], 3 * (60 + 600))

    def test_a_candidate_several_times_slower_and_inside_its_limit_is_measured_to_its_end_in_the_time_its_batch_asks_for(self):
        # Review E-5: a batch's time was sized from the original's run alone (2 x 120 s + 60 s a run, both sides),
        # so the run of a candidate five times slower, 600 s under a limit of 900 s, was cut by the batch and the
        # claim came out undecided (budget_exhausted) in every comparison: never "not preserved", never repaired.
        row, = self.frozen["rows"]
        for took, limit, slower in ((60.0, 600, 9.9), (120.0, 900, 5.0), (300.0, 1800, 5.9)):
            timed = {**row, "run_seconds": took, "check": {**row["check"], "timeout": limit}}
            item = commands.asked(timed, False)
            self.assertEqual(item["batch_seconds"], 3 * (2 * took + 60 + limit))  # before: 2 x 3 x (2 x took + 60)
            clock = [5000.0]

            def run(tree, command, made, left, side, of="original"):
                # One run: the original's takes ``took``, the candidate's ``slower`` times that, which its limit allows.
                seconds = took if tree == "original" else slower * took
                self.assertLess(seconds, limit)
                clock[0] += min(seconds, left)
                ended = "passed" if seconds <= left else "timed_out"
                return {"status": ended, "exit_code": 0, "seconds": min(seconds, left), "missing": [], "output_truncated": False,
                        "numbers": {"tokens_per_second": 100.0 if tree == "original" else 100.0 / slower}}
            with self.subTest(took=took), patch.object(commands, "_run", run), \
                    patch.object(commands.time, "monotonic", lambda: clock[0]):
                found = commands._runs({"original": "original", "candidate": "candidate"}, item, {"original": None, "candidate": None},
                                       clock[0] + item["batch_seconds"])
            self.assertEqual((found["reason"], [len(found["runs"][side]) for side in ("original", "candidate")],
                              {run["status"] for runs in found["runs"].values() for run in runs}), (None, [3, 3], {"passed"}))
            # And the comparison calls it what it is.
            number = {**row["numbers"][0], "id": "perf-1"}
            judged, = commands.compared({**row, "numbers": [number]}, found)
            self.assertEqual((judged["status"], judged["slower_percent"]), ("slower", round(100 * (slower - 1), 1)))

    def test_a_script_that_is_not_the_one_the_contract_froze_ends_the_comparison(self):
        changed = json.loads(json.dumps(self.contract))
        changed["commands"][0]["scripts"][0]["sha256"] = "0" * 64
        self.assertEqual(performance.compare(self.config, {}, changed, original={"root": self.root, "commit": self.head},
                                             candidate={"root": self.root, "commit": self.head}, deadline=time.time() + 600),
                         performance.not_evaluated("contract_files_changed"))


class UnchangedTests(unittest.TestCase):
    """A job without command claims has nothing of them: its contract and its records are as they were."""

    def test_a_contract_and_a_record_without_command_claims_have_none_of_their_keys(self):
        contract = performance.build_contract(".", SETTINGS, "0" * 40, None, [], {"core": "designer_declined"}, 0.0)
        self.assertEqual(sorted(contract), ["files", "leaves", "original_git_head", "place", "schema_version", "settings",
                                            "summary", "validation_seconds"])
        self.assertEqual(contract["summary"], {"benchmarks": 0, "criteria": 0, "not_criteria": {}, "widened": 0, "leaves": 1,
                                               "leaves_without_criteria": 1})
        self.assertEqual(performance._checked(contract), contract)
        config = {"performance": dict(SETTINGS)}
        record = performance.compare(config, {}, contract, original={"root": ".", "commit": "0" * 40},
                                     candidate={"root": ".", "commit": "1" * 40}, deadline=time.time() + 60)
        self.assertEqual(sorted(record), ["benchmarks", "candidate_git_head", "contract_sha256", "duration_seconds", "operation",
                                          "original_git_head", "repetitions", "schema_version", "status", "summary",
                                          "tolerance_percent"])
        self.assertEqual(record["status"], "no_criteria")
        self.assertEqual(performance.commands(config), [])
        # The declared scope without a claim and without a command claim still declares nothing.
        declared = {"performance": {**SETTINGS, "scope": "declared", "claims": []}}
        self.assertTrue(performance.undeclared(declared))
        self.assertTrue(performance.nothing_declared(performance.build_contract(".", SETTINGS, "0" * 40, None, [], {}, 0.0,
                                                                                 scope="declared", claims=[])))
        for view in (performance_evidence.result(record, "a"), performance_evidence.attempt_summary(record),
                     performance_evidence.public(config, {"selection": {"kept": []}}, record, contract),
                     performance_evidence.gap_detail(config, record)):
            self.assertFalse([key for key in ("commands", "behavior") if key in view], view)

    def test_a_contract_whose_command_claims_are_not_what_a_contract_holds_is_not_read(self):
        row, = rows()
        good = performance.build_contract(".", SETTINGS, "0" * 40, None, [], {}, 0.0, commands=[row])
        self.assertEqual(performance._checked(good), good)
        for change, message in ((lambda row: row.pop("check"), "command claim of the contract lacks"),
                                (lambda row: row.update(status="frozen"), "command claim of the contract lacks"),
                                (lambda row: row["numbers"][0].pop("direction"), "number of a command claim"),
                                (lambda row: row["numbers"][0].update(id="perf-2"), "number of a command claim"),
                                (lambda row: row["check"].update(argv=[]), "argv must be")):
            broken = json.loads(json.dumps(good))
            change(broken["commands"][0])
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                performance._checked(broken)


if __name__ == "__main__":
    unittest.main()
