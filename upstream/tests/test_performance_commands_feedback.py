# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told of a command claim whose benchmark program did not build on its candidate.

The comparison's record keeps every place the compiler named and the tail of the build's output, for the owner
(performance_commands). The tool that makes the comparison knows which files the candidate's author wrote and
puts on the benchmark what an author may read (job_tools.verify._built_told); the evidence side passes that on
with each field checked (performance_evidence._build_told). A tool's answer names the reason and no file.

The same way goes what was taken out of a candidate's tree before a command claim's build (a file at a path the
original's build creates, a compiled file the original does not hold there): a criterion that did not pass keeps
the files, the tool puts on it the ones the candidate's author wrote (performance_commands.author_removed), and
the author's finding names them with why each went (performance_evidence._removed_told). Before, an author whose
build or run failed for a file that went read ``build_failed`` or ``command_failed`` alone, about a tree that
builds and runs in its own workspace.
"""
import json
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_commands_judging as judging
import test_performance_job as jobs
from nanolize import execution as ex, performance, performance_commands as commands, performance_evidence, prompts
from nanolize.job_tools import freeze, ledger, read_state, verify

PLAN = {"selection": {"kept": ["core"]}}
BUILT = {"status": "built", "seconds": 1.0, "steps": [{"status": "passed", "exit_code": 0, "seconds": 1.0}]}


def failed_build(places, verified=True, removed=None, count=None):
    """The record of a comparison in which the benchmark program of the claim did not build on the candidate,
    where the compiler named ``places``: performance.compare's own record, the batch's findings given.
    ``removed``: the files the candidate's build says were taken out of its tree before it, ``count`` in all."""
    failed = {"status": "failed", "seconds": 0.5, "steps": [{"status": "failed", "exit_code": 1, "seconds": 0.5}], "step": 1,
              "exit_code": 1, "output_tail": {"stdout": "", "stderr": "core.py:1:1: error: the words of the compiler\n"},
              "places": places,
              **({"products_removed": count or len(removed), "products_removed_kinds": {"other": count or len(removed)},
                  "products_removed_files": removed} if removed else {})}
    found = {commands.path("text-speed"): {"reason": None, "runs": {"original": [], "candidate": []},
                                           "builds": {"original": BUILT, "candidate": failed}}}
    place = {"kind": "slurm", "node": {"machine": "x86_64"}}
    with patch.object(performance, "_batches", return_value=(found, {"cpu": place}, None, {})):
        return performance.compare({"performance": jobs.SETTINGS}, {}, jobs.COMMAND_CONTRACT, original={"root": ".", "commit": "0" * 40},
                                   candidate={"root": ".", "commit": "1" * 40}, deadline=time.time() + 60, verified=verified)


class ToldTests(unittest.TestCase):
    """The record of such a comparison, the tool's answer for it and the author's feedback (no job)."""

    PLACES = [{"file": "pkg/core.c", "line": 12, "word": "error", "sha256": "a" * 64},
              {"file": "bench/bench.c", "line": 4, "word": "error", "benchmark": True}]

    def test_the_record_fails_the_criterion_as_a_build_and_the_tools_answer_names_the_reason_and_no_file(self):
        record = failed_build(self.PLACES)
        entry, = record["benchmarks"]
        self.assertEqual((record["status"], entry["status"], entry["reason"], entry["build"]["places"]),
                         ("failed", "error", "build_failed", self.PLACES))
        self.assertIn("build_failed", performance_evidence.COMMAND_ERRORS)
        answer = performance_evidence.result({**record, "benchmarks": [{**entry, "build_told": commands.author_places(
            entry["build"], {"pkg/core.c": "a" * 64})}]}, "performance-1")
        self.assertEqual(answer["failed"], [{"id": "perf-1", "capability": None, "kind": "command", "command": "text-speed",
                                             "number": "tokens_per_second", "direction": "higher", "result": "build_failed"}])
        self.assertNotIn("core.c", json.dumps(answer))  # the journal and a controller read the answer: no file is in it

    def test_an_author_is_told_the_step_the_places_in_its_own_files_and_how_many_the_benchmark_has(self):
        record = failed_build(self.PLACES)
        entry, = record["benchmarks"]
        # A record the tool did not complete says the reason alone.
        bare, = performance_evidence.author_feedback(PLAN, record, 1)["findings"]
        self.assertEqual((bare["result"], "build" in bare), ("build_failed", False))
        told = commands.author_places(entry["build"], {"pkg/core.c": "a" * 64})
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "build_told": told}]}, 1)["findings"]
        self.assertEqual(finding, {"benchmark": "perf-1", "kind": "command", "capabilities": [], "measures": "",
                                   "command": "text-speed", "number": "tokens_per_second", "direction": "higher",
                                   "result": "build_failed",
                                   "build": {"step": 1, "places": [{"where": "pkg/core.c:12", "type": "error"}], "benchmark_places": 1}})
        # Each field is checked for its form: what is no place of a file's line is not passed on.
        odd = {"step": "1", "benchmark_places": -3, "places": [
            {"where": "pkg/core.c:12", "type": "error"}, {"where": "/abs/core.c:1", "type": "error"},
            {"where": "../core.c:1", "type": "error"}, {"where": "pkg/core.c:0", "type": "error"},
            {"where": "pkg/core.c", "type": "error"}, {"where": "pkg/core.c:3", "type": "expected ';' before"},
            {"where": "pkg/core.c:3\nmore", "type": "error"}, "pkg/core.c:9", {"where": 7, "type": "error"}]}
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "build_told": odd}]}, 1)["findings"]
        self.assertEqual(finding["build"], {"places": [{"where": "pkg/core.c:12", "type": "error"}], "benchmark_places": 0})
        many = {"places": [{"where": "pkg/core.c:%d" % line, "type": "error"} for line in range(1, 60)]}
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "build_told": many}]}, 1)["findings"]
        self.assertEqual(len(finding["build"]["places"]), commands.MAX_PLACES)
        # Only a criterion that failed as a build has it: a number that is slower does not, whatever its record holds.
        slower = jobs.measured_command(60.0)
        item, = slower["benchmarks"]
        finding, = performance_evidence.author_feedback(PLAN, {**slower, "benchmarks": [{**item, "build_told": told}]}, 1)["findings"]
        self.assertNotIn("build", finding)

    def test_how_a_failed_build_is_read_is_said_only_to_an_author_whose_finding_is_of_one(self):
        # What the fields of a build that did not pass say is one text of its own (performance.build), which a
        # command's failed build and a designed benchmark's are both told with; the text on a command's numbers
        # (performance.commands) holds what is a command's alone.
        said, built = (prompts.text("author.feedback.performance." + name) for name in ("commands", "build"))
        for words in ("Where a finding has result build_failed (a number of the project's own benchmark command)",
                      "the benchmark program did not build against your implementation, so nothing was timed and nothing was "
                      "raised",
                      "build.places are the lines of your own files at which the compiler placed an error",
                      "build.benchmark_places above zero says that it placed errors in the benchmark's own source too",
                      "which you are not shown and which is compiled against your code as it is against the original's",
                      "build.undefined_references, where a finding has it, counts the lines in which the linker said that a name "
                      "is not defined", "build.step, where a finding has it, is the step of the command's build that did not pass"):
            self.assertIn(words, built)
        for words in ("A result over_limit says that the run was ended",
                      "attribution declared_not_verified beside them says that this is the owner's word"):
            self.assertIn(words, said)
        self.assertNotIn("build.", said)  # said once: in the text of a build
        record = failed_build(self.PLACES)
        feedback = performance_evidence.author_feedback(PLAN, record, 1)
        self.assertEqual((feedback["commands"], feedback["build"], list(feedback)), (
            said, built, ["status", "findings", "omitted_findings", "repairs_left", "guidance", "build", "commands", "scope"]))
        # A number of a command that is only slower has no word of a build.
        self.assertNotIn("build", performance_evidence.author_feedback(PLAN, jobs.measured_command(60.0), 1))
        # A job without command claims gives its authors what it always gave: the guidance names no result of a
        # command and no command (of a build it says only what an error's type is where a benchmark's program is
        # built), and the feedback of a designed benchmark that ran has no further key.
        guidance = prompts.text("author.feedback.performance.guidance")
        self.assertFalse([word for word in ("build_failed", "benchmark command", "over_limit") if word in guidance])
        designed = performance_evidence.author_feedback(PLAN, jobs.SLOWER, 1)
        self.assertEqual((list(designed), designed["guidance"]), (["status", "findings", "omitted_findings", "repairs_left",
                                                                    "guidance", "scope"], guidance))

    def test_the_tool_puts_on_a_benchmark_what_its_author_may_read_and_asks_for_the_authors_files_only_then(self):
        class Context:
            state = object()
        record = failed_build(self.PLACES)
        with patch.object(freeze, "_own_files", return_value={"pkg/core.c": "a" * 64}) as own:
            told = verify._built_told(Context, record)
            self.assertEqual(told["benchmarks"][0]["build_told"],
                             {"step": 1, "places": [{"where": "pkg/core.c:12", "type": "error"}], "benchmark_places": 1})
            self.assertEqual(own.call_count, 1)
            passed = jobs.measured_command()
            self.assertEqual(verify._built_told(Context, passed), jobs.measured_command())  # as it was
            self.assertEqual(own.call_count, 1)
            # Only a benchmark that failed as a build: one that keeps a build for another reason (the original's
            # did not pass in this batch) is the owner's to read, and no author is told its places.
            undecided = failed_build(self.PLACES)
            undecided["benchmarks"][0].update(status="inconclusive", reason="original_build_failed")
            self.assertNotIn("build_told", verify._built_told(Context, undecided)["benchmarks"][0])
            self.assertEqual(own.call_count, 1)


def went(*names, reason="compiled_file"):
    return [{"path": name, "reason": reason} for name in names]


class RemovedTests(unittest.TestCase):
    """The files that were taken out of a candidate's tree before a command claim's build: which criteria keep
    them, and what of them the candidate's author is told (no job)."""

    FILES = [*went("gen/config.h", reason="at_a_path_the_build_creates"), *went("assets/model.wasm", "vendor/their.o")]
    OWN = {"gen/config.h": "a" * 64, "assets/model.wasm": "b" * 64, "pkg/core.c": "c" * 64}

    def entry(self, runs, files=FILES, count=5, status="built"):
        """The criterion of a comparison whose candidate's runs were ``runs``, of a build that says ``files`` went."""
        build = {"status": status, "seconds": 1.0, "steps": [],
                 **({"products_removed": count, "products_removed_kinds": {"other": count}, "products_removed_files": files} if files else {})}
        found = {"reason": None, "runs": {"original": [judging.run(1.0)] * 3, "original_again": [judging.run(1.0)] * 3, "candidate": runs},
                 "builds": {"original": judging.BUILT, "original_again": judging.BUILT, "candidate": build}}
        made, = commands.compared(judging.row(20), found)
        return made

    def test_a_criterion_that_did_not_pass_keeps_the_files_that_went_and_how_many_and_no_other_does(self):
        failed = {**judging.run(None), "status": "failed", "exit_code": 3}
        for runs, status in (([failed], "error"), ([{**failed, "status": "timed_out"}], "timed_out"), ([judging.run(1.5)] * 3, "slower"),
                             ([judging.run(None)] * 3, "error")):
            entry = self.entry(runs)
            self.assertEqual((entry["status"], entry["removed_files"], entry["removed_count"]), (status, self.FILES, 5), status)
        build = self.entry([], status="failed")
        self.assertEqual((build["reason"], build["removed_files"], build["build"]["products_removed_files"]),
                         ("build_failed", self.FILES, self.FILES))
        # One that passed needs no word of it (the claim's row has the count for the owner), nor one that decided
        # nothing; and where nothing went, nothing is kept.
        passed = self.entry([judging.run(1.1)] * 3)
        self.assertEqual((passed["status"], {"removed_files", "removed_count"} & set(passed)), ("passed", set()))
        undecided, = commands.compared(judging.row(20), {"reason": None, "runs": {
            "original": [{**failed}], "original_again": [judging.run(1.0)] * 3, "candidate": [judging.run(1.5)] * 3},
            "builds": {"original": judging.BUILT, "original_again": judging.BUILT, "candidate": {
                **judging.BUILT, "products_removed": 1, "products_removed_files": self.FILES[:1]}}})
        self.assertEqual((undecided["status"], "removed_files" in undecided), ("inconclusive", False))
        self.assertFalse({"removed_files", "removed_count"} & set(self.entry([failed], files=None)))
        self.assertFalse({"removed_files", "removed_count"} & set(judging.judged(judging.row(20, build=False), 1.0, None, 1.5)))
        # What the criterion keeps is its own copy: the build's record is not what a later reader changes.
        entry = self.entry([failed])
        entry["removed_files"][0]["path"] = "changed"
        self.assertEqual(self.FILES[0]["path"], "gen/config.h")

    def test_an_author_is_told_its_own_files_among_them_each_with_why_and_how_many_more_went(self):
        entry = self.entry([{**judging.run(None), "status": "failed", "exit_code": 3}])
        told = commands.author_removed(entry, self.OWN)
        # vendor/their.o is no file the author wrote: it is counted with the two the record did not name.
        self.assertEqual(told, {"files": [{"file": "gen/config.h", "reason": "at_a_path_the_build_creates"},
                                          {"file": "assets/model.wasm", "reason": "compiled_file"}], "more": 3})
        self.assertEqual(commands.author_removed(entry, {}), {"files": [], "more": 5})
        self.assertEqual(commands.author_removed(entry, None), {"files": [], "more": 5})
        # A reason that is none of the two, a file named twice, and what is no file's entry are not passed on.
        odd = {"removed_count": 9, "removed_files": [
            {"path": "gen/config.h", "reason": "because"}, {"path": "pkg/core.c", "reason": "compiled_file"},
            {"path": "pkg/core.c", "reason": "compiled_file"}, "assets/model.wasm", {"path": 7, "reason": "compiled_file"},
            {"reason": "compiled_file"}, None]}
        self.assertEqual(commands.author_removed(odd, self.OWN), {"files": [{"file": "pkg/core.c", "reason": "compiled_file"}], "more": 8})
        for shapeless in ({}, {"removed_files": "gen/config.h", "removed_count": "many"}, {"removed_files": None}):
            self.assertEqual(commands.author_removed(shapeless, self.OWN), {"files": [], "more": 0})
        # No more than the bound are named, the first of the record.
        many = [name for number in range(commands.MAX_REMOVED_TOLD + 4) for name in ["objects/unit-%02d.o" % number]]
        bounded = commands.author_removed({"removed_files": went(*many), "removed_count": 40}, dict.fromkeys(many, "d" * 64))
        self.assertEqual(([item["file"] for item in bounded["files"]], bounded["more"]),
                         (many[:commands.MAX_REMOVED_TOLD], 40 - commands.MAX_REMOVED_TOLD))

    def test_the_finding_names_them_with_each_field_checked_and_the_tools_answer_names_no_file(self):
        record = failed_build([], removed=self.FILES, count=5)
        entry, = record["benchmarks"]
        self.assertEqual((entry["removed_files"], entry["removed_count"]), (self.FILES, 5))
        # A record the tool did not complete says the reason alone.
        bare, = performance_evidence.author_feedback(PLAN, record, 1)["findings"]
        self.assertFalse({"removed_before_build", "removed_more"} & set(bare))
        told = commands.author_removed(entry, self.OWN)
        completed = {**record, "benchmarks": [{**entry, "removed_told": told}]}
        finding, = performance_evidence.author_feedback(PLAN, completed, 1)["findings"]
        self.assertEqual((finding["result"], finding["removed_before_build"], finding["removed_more"]),
                         ("build_failed", [{"file": "gen/config.h", "reason": "at_a_path_the_build_creates"},
                                           {"file": "assets/model.wasm", "reason": "compiled_file"}], 3))
        # The journal and a controller read the tool's answer: no file is in it.
        answer = performance_evidence.result(completed, "performance-1")
        self.assertEqual(answer["failed"][0]["result"], "build_failed")
        for name in ("config.h", "model.wasm", "removed_files", "removed_told", "removed_before_build"):
            self.assertNotIn(name, json.dumps(answer))  # how many went stays in the claim's row, as before
        # Each field is checked for its form: what is no path of a file below the tree, or no reason of the two, is not passed on.
        odd = {"more": -2, "files": [
            {"file": "gen/config.h", "reason": "at_a_path_the_build_creates"}, {"file": "/abs/config.h", "reason": "compiled_file"},
            {"file": "../config.h", "reason": "compiled_file"}, {"file": "gen/./config.h", "reason": "compiled_file"},
            {"file": "gen/config.h\nmore", "reason": "compiled_file"}, {"file": "gen\\config.h", "reason": "compiled_file"},
            {"file": "gen/other.h", "reason": "the project's words"}, {"file": "gen/config.h", "reason": "at_a_path_the_build_creates"},
            "gen/config.h", {"file": 7, "reason": "compiled_file"}, {"file": "n" * 301, "reason": "compiled_file"}]}
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "removed_told": odd}]}, 1)["findings"]
        self.assertEqual((finding["removed_before_build"], "removed_more" in finding),
                         ([{"file": "gen/config.h", "reason": "at_a_path_the_build_creates"}], False))
        for more in (True, "3", 2.0, 0, 10 ** 10):
            finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "removed_told": {
                **told, "more": more}}]}, 1)["findings"]
            self.assertNotIn("removed_more", finding, more)
        many = {"files": [{"file": "objects/unit-%02d.o" % number, "reason": "compiled_file"} for number in range(40)], "more": 2}
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "removed_told": many}]}, 1)["findings"]
        self.assertEqual((len(finding["removed_before_build"]), finding["removed_more"]), (commands.MAX_REMOVED_TOLD, 2))
        # Files that went and of which the author wrote none: the count alone. Nothing that went: no key at all.
        finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "removed_told": {
            "files": [], "more": 5}}]}, 1)["findings"]
        self.assertEqual((finding["removed_before_build"], finding["removed_more"]), ([], 5))
        for nothing in ({"files": [], "more": 0}, {}, "gen/config.h", None):
            finding, = performance_evidence.author_feedback(PLAN, {**record, "benchmarks": [{**entry, "removed_told": nothing}]}, 1)["findings"]
            self.assertFalse({"removed_before_build", "removed_more"} & set(finding), nothing)

    def test_a_number_that_is_slower_says_it_too_and_a_designed_benchmark_never(self):
        # Unlike the places of a failed build, which only a failed build has: a candidate that is slower without
        # the compiled file it brought reads which file the measurement was made without.
        slower = jobs.measured_command(60.0)
        item, = slower["benchmarks"]
        told = {"files": [{"file": "pkg/fast.o", "reason": "compiled_file"}], "more": 0}
        finding, = performance_evidence.author_feedback(PLAN, {**slower, "benchmarks": [{**item, "removed_told": told}]}, 1)["findings"]
        self.assertEqual((finding["slower_percent"], finding["removed_before_build"]), (66.7, told["files"]))
        designed = jobs.SLOWER
        first = next(item for item in designed["benchmarks"] if item["status"] == "slower")
        marked = {**designed, "benchmarks": [{**item, "removed_told": told} if item is first else item for item in designed["benchmarks"]]}
        self.assertEqual(performance_evidence.author_feedback(PLAN, marked, 1), performance_evidence.author_feedback(PLAN, designed, 1))

    def test_the_tool_puts_on_every_criterion_that_keeps_files_what_its_author_may_read_of_them(self):
        class Context:
            state = object()
        record = failed_build([], removed=self.FILES, count=5)
        with patch.object(freeze, "_own_files", return_value=self.OWN) as own:
            told = verify._built_told(Context, record)["benchmarks"][0]
            self.assertEqual(told["removed_told"], commands.author_removed(told, self.OWN))
            self.assertEqual(told["removed_told"]["more"], 3)
            self.assertEqual(own.call_count, 1)  # the author's files are read once for the record
            # A criterion that failed in another way and keeps files is completed too; one that keeps none is not,
            # and the author's files are not asked for it.
            slower = jobs.measured_command(60.0)
            slower["benchmarks"][0].update(removed_files=self.FILES, removed_count=3)
            self.assertEqual(verify._built_told(Context, slower)["benchmarks"][0]["removed_told"]["more"], 1)
            self.assertEqual(own.call_count, 2)
            plain = verify._built_told(Context, jobs.measured_command(60.0))
            self.assertEqual((plain, own.call_count), (jobs.measured_command(60.0), 2))
            shapeless = jobs.measured_command(60.0)
            shapeless["benchmarks"][0]["removed_files"] = "gen/config.h"
            self.assertNotIn("removed_told", verify._built_told(Context, shapeless)["benchmarks"][0])
            self.assertEqual(own.call_count, 2)

    def test_how_the_files_that_went_are_read_is_said_to_an_author_whose_finding_is_a_commands(self):
        said = prompts.text("author.feedback.performance.commands")
        for words in ("Where a finding of kind command has removed_before_build, those are files of your own that were taken out of "
                      "your tree before the benchmark program was built in it",
                      "removed_more counts further files that went and are not named",
                      "Reason at_a_path_the_build_creates: the original's build creates a file at that path",
                      "let your build generate the file, or keep it at another path",
                      "Reason compiled_file: the file is a compiled product by its first bytes",
                      "bring no compiled file the original does not have at that path",
                      "Your own workspace still holds these files, so a build or a run that fails without them fails only where it is measured"):
            self.assertIn(words, said)
        for reason in commands.REMOVED_REASONS:
            self.assertIn("Reason " + reason + ":", said)
        # The texts every author gets, with or without command claims, have no word of it.
        for name in ("author.feedback.performance.guidance", "author.feedback.performance.scope"):
            self.assertNotIn("removed", prompts.text(name))

    def test_the_owners_page_and_the_document_say_what_such_a_candidates_author_is_told(self):
        root = Path(__file__).resolve().parents[1]
        page = " ".join((root / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8").split())
        for words in ("A candidate that cheats nothing can lose a file to either rule",
                      "a criterion of the claim that does not pass tells that author which of its own files went and why "
                      "(`removed_before_build` in the finding, each with `at_a_path_the_build_creates` or `compiled_file`",
                      "let the build generate the file or keep it at another path, and bring no compiled file the original does not "
                      "have at that path"):
            self.assertIn(words, page)
        document = " ".join((root / "docs" / "graph-rewrite.md").read_text(encoding="utf-8").split())
        for words in ("names up to `performance_commands.MAX_REMOVED_LISTED` of them with why each went (`products_removed_files`",
                      "a criterion of the claim that did not pass keeps the files (`removed_files`, `removed_count`: `_taken_out`)",
                      "the author's finding names them, each field checked (`removed_before_build`, `removed_more`: "
                      "`performance_evidence._removed_told`); the tool's answer names no file"):
            self.assertIn(words, document)


class ViewTests(unittest.TestCase):
    """What a view and a tool's answer show of a claim that is built (performance_evidence.command_rows)."""

    def test_a_built_claims_row_shows_its_builds_its_capabilities_its_processors_and_the_noise_and_no_path(self):
        built = {"status": "built", "seconds": 12.5, "steps": [{"status": "passed", "exit_code": 0, "seconds": 12.5}]}
        failed = {"status": "failed", "seconds": 3.0, "step": 2, "exit_code": 1, "products_removed": 2, "error": "/abs/path: gone",
                  "places": [{"file": "pkg/core.c", "line": 12, "word": "error", "sha256": "a" * 64}], "undefined_references": 3}
        number = {"id": "perf-1", "name": "tokens_per_second", "direction": "higher", "criterion": True, "status": "passed",
                  "tolerance_percent": 10, "max_spread_percent": 5.0, "original": 100.0, "candidate": 80.0, "slower_percent": 25.0,
                  "spread_percent": 1.0, "original_again": 78.0, "noise_percent": 22.0, "allowed_percent": 28, "widened": True}
        row = {"id": "text-speed", "measures": "Tokens per second.", "status": "measured", "gpus": 0, "repeats": 5, "criteria": 1,
               "compared": True, "outcome": "passed", "capabilities": ["inference", "not an id", 7], "cpus": 8,
               "builds": {"original": built, "original_again": built, "candidate": failed, "elsewhere": built}, "numbers": [number]}
        shown, = performance_evidence.command_rows([row])
        self.assertEqual({key: shown[key] for key in ("capabilities", "cpus", "builds")}, {
            "capabilities": ["inference"], "cpus": 8,
            "builds": {"original": {"status": "built", "seconds": 12.5}, "original_again": {"status": "built", "seconds": 12.5},
                       "candidate": {"status": "failed", "seconds": 3.0, "products_removed": 2}}})
        self.assertEqual({key: shown["numbers"][0].get(key) for key in ("noise_percent", "allowed_percent", "widened")},
                         {"noise_percent": 22.0, "allowed_percent": 28, "widened": True})
        for hidden in ("pkg/core.c", "/abs/path", "steps", "places", "exit_code", "undefined_references"):
            self.assertNotIn(hidden, json.dumps(shown))  # a build's steps, places and words stay in the record
        # A tool's answer has the same of it, and what has not the form is left out.
        answer, = performance_evidence.command_rows([{**row, "cpus": 0, "builds": {"candidate": {"status": "exploded"}, "original": "x"},
                                                      "numbers": [{**number, "widened": "yes", "noise_percent": "much"}]}],
                                                    sentences=False, figures=False)
        self.assertFalse({"cpus", "builds"} & set(answer))
        self.assertFalse({"noise_percent", "allowed_percent", "widened"} & set(answer["numbers"][0]))
        loose, = performance_evidence.command_rows([{**row, "numbers": [{**number, "widened": "yes"}]}])
        self.assertEqual((loose["numbers"][0]["noise_percent"], "widened" in loose["numbers"][0]), (22.0, False))  # the word true alone
        # A claim without a build, compared in two arms, reads as it always did: no key of these, also no allowance.
        plain, = performance_evidence.command_rows(jobs.measured_command()["commands"])
        self.assertFalse({"capabilities", "cpus", "builds"} & set(plain))
        self.assertFalse({"noise_percent", "allowed_percent", "widened"} & set(plain["numbers"][0]))

    def test_the_tool_and_its_page_say_what_a_failed_build_and_a_passed_limit_are(self):
        from nanolize.job_tools import TOOLS
        described = " ".join(TOOLS["compare_performance"].summary.split())
        page = " ".join((Path(__file__).resolve().parents[1] / "docs" / "job-tools.md").read_text(encoding="utf-8").split())
        for words in ("ends error with build_failed where the benchmark program did not build on the candidate",
                      "ends error with over_limit where the candidate's run was ended because its processes became too many"):
            self.assertIn(words, described)
        for words in ("A criterion ends `error` with `build_failed` where the benchmark program did not build on the candidate",
                      "It ends `error` with `over_limit` where the candidate's run was ended",
                      "`inconclusive` with `original_build_failed` where the original did not build in that batch"):
            self.assertIn(words, page)


class JobTests(jobs.Judged):
    """The comparison of a job's candidate whose benchmark program does not build (the kernel's comparison is
    given): the job's record says what the candidate's author may read, by the files that candidate holds."""

    def frozen(self, *arguments, **options):
        config = super().frozen(*arguments, **options)  # the job's manifest names the claim, as in the job tests
        config["manifest"] = {**config["manifest"], "performance_commands": commands.listed([jobs.CLAIM])}
        ex._save(self.job_dir / "config.json", config)
        return config

    def test_a_failed_build_reaches_the_candidates_author_with_the_lines_of_its_own_files(self):
        config = self.frozen()
        plan = json.loads((self.job_dir / "plan.json").read_text())
        with patch.object(performance, "contract", return_value={**jobs.CONTRACT, "commands": jobs.COMMANDS}):
            _, candidate, compared = self.candidate(config)
            self.assertEqual(compared, "checks_passed")
            own = freeze._own_files(read_state(config))
            name = next(name for name in own if name.endswith("core.py"))
            record = failed_build([{"file": name, "line": 1, "word": "error", "sha256": own[name]},
                                   {"file": name, "line": 2, "word": "error", "sha256": "0" * 64},  # not the bytes it was built from
                                   {"file": "not/the/authors.py", "line": 1, "word": "error", "sha256": "1" * 64},
                                   {"file": "speed.py", "line": 3, "word": "error", "benchmark": True}])
            result, _ = self.measure(config, record)
            self.assertEqual((result["outcome"], result["failed"][0]["result"], "build" in result["failed"][0]),
                             ("failed", "build_failed", False))
            entry, saved = ledger.latest(read_state(config), "performance")
            told = {"step": 1, "places": [{"where": name + ":1", "type": "error"}], "benchmark_places": 1}
            self.assertEqual((entry["candidate"], saved["benchmarks"][0]["build_told"]), (candidate, told))
            self.assertEqual(len(saved["benchmarks"][0]["build"]["places"]), 4)  # the owner's record keeps them all
            feedback = performance_evidence.author_feedback(plan, saved, 1)
            self.assertEqual((feedback["status"], feedback["findings"][0]["result"], feedback["findings"][0]["build"]),
                             ("failed", "build_failed", told))
            self.assertNotIn("the words of the compiler", json.dumps(feedback))  # never a message

    def test_the_files_that_went_reach_the_candidates_author_by_the_files_that_candidate_holds(self):
        config = self.frozen()
        plan = json.loads((self.job_dir / "plan.json").read_text())
        with patch.object(performance, "contract", return_value={**jobs.CONTRACT, "commands": jobs.COMMANDS}):
            _, candidate, _ = self.candidate(config)
            own = freeze._own_files(read_state(config))
            name = next(name for name in own if name.endswith("core.py"))
            record = failed_build([], removed=[*went(name, reason="at_a_path_the_build_creates"), *went("not/the/authors.o")])
            result, _ = self.measure(config, record)
            self.assertEqual(result["failed"][0]["result"], "build_failed")
            for hidden in (name, "authors.o", "removed_files", "removed_told", "removed_before_build"):
                self.assertNotIn(hidden, json.dumps(result))  # the tool's answer: the reason, and no file
            _, saved = ledger.latest(read_state(config), "performance")
            told = {"files": [{"file": name, "reason": "at_a_path_the_build_creates"}], "more": 1}
            self.assertEqual(saved["benchmarks"][0]["removed_told"], told)
            self.assertEqual(len(saved["benchmarks"][0]["removed_files"]), 2)  # the owner's record keeps them all
            finding = performance_evidence.author_feedback(plan, saved, 1)["findings"][0]
            self.assertEqual((finding["result"], finding["removed_before_build"], finding["removed_more"]),
                             ("build_failed", told["files"], 1))
            self.assertNotIn("authors.o", json.dumps(performance_evidence.author_feedback(plan, saved, 1)))

    def test_a_candidate_whose_behavior_has_gaps_is_told_the_same_of_a_build_that_failed(self):
        # The command claims are measured also for a candidate whose behavior comparison left gaps: that
        # comparison's record is completed in the same way.
        from nanolize import rewrite_stages
        config = self.frozen()
        with patch.object(performance, "contract", return_value={**jobs.CONTRACT, "commands": jobs.COMMANDS}):
            _, candidate, _ = self.candidate(config)
            own = freeze._own_files(read_state(config))
            name = next(name for name in own if name.endswith("core.py"))
            record = failed_build([{"file": name, "line": 1, "word": "error", "sha256": own[name]}], verified=False)
            with patch.object(rewrite_stages, "checks_accepted", return_value=False):
                _, compare = self.measure(config, record)
                self.assertIs(compare.call_args.kwargs["verified"], False)
            _, saved = ledger.latest(read_state(config), "performance")
            self.assertEqual(saved["benchmarks"][0]["build_told"],
                             {"step": 1, "places": [{"where": name + ":1", "type": "error"}], "benchmark_places": 0})


if __name__ == "__main__":
    unittest.main()
