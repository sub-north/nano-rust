# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The trial before a job is submitted runs the manifest's command claims (check_trial._commands).

On main nothing ran a command claim before the Submit: a pattern that finds no number, a build that does not
pass, a run of half an hour, and a benchmark target that can be configured on the original and in no candidate
all showed after the job had started. The trial runs each claim once, with its build, on the original and in
the reduced tree of the plan's selection, with the claims' own time limits, and says what one comparison of a
candidate will take.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import (check_executor, check_trial, leaf_test_validity as validity, performance,
                      performance_commands as commands, repository, scope_baseline, workflow)
from nanolize.capabilities import plan_capabilities

import test_performance_commands_build as built

COMPILER = built.COMPILER
TOOLS = built.TOOLS


# What kept a tree from being exported, as a batch says it (measure_here's ``export_error``).
WORDS = "ValueError: invalid literal for int() with base 10: b'BAD'"


def run(numbers, status="passed", seconds=2.0, **more):
    return {"status": status, "exit_code": 0 if status == "passed" else 1, "seconds": seconds, "numbers": numbers,
            "missing": [name for name, figure in numbers.items() if figure is None], "output_truncated": False, **more}


class TriedTests(unittest.TestCase):
    """What a trial says of one run of each claim (performance_commands.tried; the batch's findings are given)."""

    BUILT = {"status": "built", "seconds": 10.0, "steps": [{"status": "passed", "exit_code": 0, "seconds": 10.0}]}
    QUICK = {"status": "built", "seconds": 4.0, "steps": [{"status": "passed", "exit_code": 0, "seconds": 4.0}]}
    FAILED = {"status": "failed", "seconds": 1.0, "steps": [{"status": "failed", "exit_code": 2, "seconds": 1.0}], "step": 1,
              "exit_code": 2, "output_tail": {"stdout": "", "stderr": "cc: error: tools/extra.c: No such file or directory\n"}}

    def rows(self, **more):
        return commands.pending(commands.listed([built.claim(build=built.BUILD, repeats=5, **more)]), {}, 20)

    def said(self, found, rows=None, **more):
        rows = rows or self.rows()
        return commands.tried(rows, {commands.path(rows[0]["id"]): found} if found is not None else {}, **more)

    def test_a_claim_that_builds_and_runs_on_both_trees_says_its_numbers_and_what_the_job_will_spend_on_it(self):
        found = {"reason": None, "builds": {"original": self.BUILT, "candidate": self.QUICK},
                 "runs": {"original": [run({"rows_per_second": 500.0})], "candidate": [run({"rows_per_second": 480.0}, seconds=3.0)]}}
        said = self.said(found, reduced=True)
        claim, = said["claims"]
        self.assertEqual(claim["original"], {"outcome": "passed", "build": self.BUILT, "numbers": {"rows_per_second": 500.0},
                                             "run": {"status": "passed", "exit_code": 0, "seconds": 2.0}, "missing": []})
        self.assertEqual((claim["reduced"]["outcome"], claim["reduced"]["numbers"], claim["reduced"]["build"]["seconds"]),
                         ("passed", {"rows_per_second": 480.0}, 4.0))
        # The freeze: the original's build and its five runs. A comparison of a claim with a build has three arms:
        # the original's build and five runs twice, and the candidate's, by the reduced tree's times.
        self.assertEqual((claim["id"], claim["repeats"], claim["freeze_seconds"], claim["comparison_seconds"]),
                         ("kernel-speed", 5, 10.0 + 5 * 2.0, 2 * 10.0 + 4.0 + 5 * (2 * 2.0 + 3.0)))
        self.assertEqual({key: said[key] for key in ("passed", "failed", "not_tried", "comparison_seconds")},
                         {"passed": 2, "failed": 0, "not_tried": 0, "comparison_seconds": 59.0})
        # Without a reduced tree the original stands for a candidate, and the claim has one side.
        alone = self.said({"reason": None, "builds": {"original": self.BUILT}, "runs": {"original": [run({"rows_per_second": 500.0})]}})
        self.assertEqual((sorted(alone["claims"][0]), alone["claims"][0]["comparison_seconds"], alone["passed"]),
                         (["comparison_seconds", "freeze_seconds", "id", "original", "repeats"], 3 * 10.0 + 5 * 3 * 2.0, 1))
        # A claim without a build has none in its side, and costs its runs.
        plain = commands.pending(commands.listed([built.claim()]), {}, 20)
        bare = self.said({"reason": None, "runs": {"original": [run({"rows_per_second": 500.0})]}}, plain)["claims"][0]
        self.assertEqual(("build" in bare["original"], bare["freeze_seconds"], bare["comparison_seconds"]), (False, 6.0, 12.0))

    def test_a_target_that_builds_on_the_original_and_not_in_the_reduced_tree_is_found_before_the_submit(self):
        found = {"reason": None, "builds": {"original": self.BUILT, "candidate": self.FAILED},
                 "runs": {"original": [run({"rows_per_second": 500.0})], "candidate": []}}
        said = self.said(found, reduced=True)
        claim, = said["claims"]
        self.assertEqual((claim["original"]["outcome"], claim["original"]["numbers"]), ("passed", {"rows_per_second": 500.0}))
        self.assertEqual(claim["reduced"], {"outcome": "failed", "reason": "build_failed", "exit_code": 2,
                                            "build": {key: self.FAILED[key] for key in ("status", "seconds", "steps", "step", "exit_code")},
                                            "output_tail": self.FAILED["output_tail"]})
        self.assertEqual((said["passed"], said["failed"], said["not_tried"]), (1, 1, 0))
        # What a comparison would take is said by the original's times alone: no candidate's side was timed.
        self.assertEqual((claim["comparison_seconds"], said["comparison_seconds"]), (3 * 10.0 + 5 * 3 * 2.0,) * 2)
        # A side that built and was not run (the batch's time ended) was not tried, and nothing is said of the cost.
        unrun, = self.said({"reason": None, "builds": {"original": self.BUILT}, "runs": {"original": []}})["claims"]
        self.assertEqual((unrun["original"], "comparison_seconds" in unrun),
                         ({"outcome": "not_tried", "reason": "not_measured", "build": self.BUILT}, False))

    def test_what_did_not_pass_says_which_way_and_keeps_the_outputs_tail(self):
        tail = {"stdout": "speed: fast\n", "stderr": ""}
        for found, original, reduced in (
                ({"reason": None, "builds": {"original": self.FAILED, "candidate": self.QUICK},
                  "runs": {"original": [], "candidate": [run({"rows_per_second": 480.0})]}},
                 ("failed", "build_failed"), ("passed", None)),
                ({"reason": None, "runs": {"original": [run({"rows_per_second": None}, output_tail=tail)],
                                           "candidate": [run({"rows_per_second": 480.0})]}},
                 ("failed", "number_not_found"), ("passed", None)),
                ({"reason": None, "runs": {"original": [run({"rows_per_second": None}, output_tail=tail, output_truncated=True)],
                                           "candidate": []}}, ("failed", "output_truncated"), ("not_tried", "not_measured")),
                ({"reason": None, "runs": {"original": [run({"rows_per_second": None}, "failed", output_tail=tail)], "candidate": []}},
                 ("failed", "command_failed"), ("not_tried", "not_measured")),
                ({"reason": None, "runs": {"original": [run({"rows_per_second": None}, "timed_out", output_tail=tail)], "candidate": []}},
                 ("failed", "timed_out"), ("not_tried", "not_measured")),
                ({"reason": None, "runs": {"original": [run({"rows_per_second": None}, "execution_failed", output_tail=tail)],
                                           "candidate": []}}, ("failed", "not_started"), ("not_tried", "not_measured")),
                ({"reason": "budget_exhausted"}, ("not_tried", "budget_exhausted"), ("not_tried", "budget_exhausted")),
                (None, ("not_tried", "no_node"), ("not_tried", "no_node"))):
            with self.subTest(original=original):
                claim, = self.said(found, reduced=True, why="no_node")["claims"]
                self.assertEqual((claim["original"]["outcome"], claim["original"].get("reason")), original)
                self.assertEqual((claim["reduced"]["outcome"], claim["reduced"].get("reason")), reduced)
                if original[1] in ("number_not_found", "command_failed"):
                    self.assertEqual(claim["original"]["output_tail"], tail)
                # A claim whose original did not pass is not timed, also where its run took a time that is known.
                self.assertFalse({"freeze_seconds", "comparison_seconds"} & set(claim))
        # A claim that the job's recipes build, where the trial has none to build it with.
        unbuilt = commands.pending(commands.listed([built.claim(build="prepare")]), {}, 20)
        claim, = self.said({"reason": None, "runs": {"original": [run({"rows_per_second": 1.0})]}}, unbuilt, reduced=True)["claims"]
        self.assertEqual((claim["original"], claim["reduced"]), ({"outcome": "not_tried", "reason": "build_not_configured"},) * 2)

    def test_a_trial_asks_each_side_for_itself_and_a_comparison_ends_at_the_first_side_that_fails(self):
        ran = []

        def one(tree, item, made, limit=None, side=None):
            ran.append(tree)
            return run({"rows_per_second": None}, "failed") if tree == "o" else run({"rows_per_second": 480.0})

        def builds(tree, item, name, side, deadline, done):
            ran.append("build " + tree)
            return self.FAILED if tree == "o" else self.QUICK
        trees, sides = {"original": "o", "candidate": "c"}, {"original": None, "candidate": None}
        item = {"repeats": 1, "check": {"name": "c", "argv": ["x"], "timeout": 60}}
        with patch.object(commands, "_run", one), patch.object(commands, "_built", builds):
            # A run that fails on one side: the other side is run all the same, in a trial alone.
            found = commands._runs(trees, {**item, "apart": True}, sides, time.monotonic() + 60)
            self.assertEqual((ran, [len(found["runs"][name]) for name in ("original", "candidate")]), (["o", "c"], [1, 1]))
            ran.clear()
            found = commands._runs(trees, item, sides, time.monotonic() + 60)
            self.assertEqual((ran, [len(found["runs"][name]) for name in ("original", "candidate")]), (["o"], [1, 0]))
            # A build that fails on one side: the other is built and run all the same, in a trial alone.
            ran.clear()
            found = commands._runs(trees, {**item, "build": [{}], "apart": True}, sides, time.monotonic() + 60)
            self.assertEqual((ran, [len(found["runs"][name]) for name in ("original", "candidate")],
                              [found["builds"][name]["status"] for name in ("original", "candidate")]),
                             (["build o", "build c", "c"], [0, 1], ["failed", "built"]))
            ran.clear()
            found = commands._runs(trees, {**item, "build": [{}]}, sides, time.monotonic() + 60)
            self.assertEqual((ran, sorted(found["builds"])), (["build o"], ["original"]))

    def test_a_receipt_carries_how_each_side_ended_and_what_a_comparison_takes_and_no_output(self):
        found = {"reason": None, "builds": {"original": self.BUILT, "candidate": self.FAILED},
                 "runs": {"original": [run({"rows_per_second": 500.0})], "candidate": []}}
        record = {"status": "tried", "where": "local", "reduced": {"status": "tried"}, **self.said(found, reduced=True),
                  "duration_seconds": 12.0}
        brief = check_trial._commands_brief(record)
        self.assertEqual(brief, {"status": "tried", "where": "local", "reduced": {"status": "tried"}, "passed": 1, "failed": 1,
                                 "not_tried": 0, "comparison_seconds": 60.0,
                                 "claims": [{"id": "kernel-speed", "original": {"outcome": "passed"},
                                             "reduced": {"outcome": "failed", "reason": "build_failed"},
                                             "freeze_seconds": 20.0, "comparison_seconds": 60.0}]})
        self.assertNotIn("No such file", str(brief))


    def test_a_side_whose_tree_could_not_be_exported_says_what_kept_it(self):
        claim, = self.said(None, reduced=True, why="export_unavailable", error=WORDS)["claims"]
        self.assertEqual((claim["original"], claim["reduced"]),
                         ({"outcome": "not_tried", "reason": "export_unavailable", "error": WORDS},) * 2)
        # At most so many characters, and only of an export: another reason has no words, whatever the batch said.
        claim, = self.said(None, why="export_unavailable", error="OSError: " + "x" * 1000)["claims"]
        self.assertEqual((len(claim["original"]["error"]), commands.MAX_EXPORT_ERROR), (300, 300))
        for why, error in (("no_node", WORDS), ("export_unavailable", None), ("export_unavailable", "")):
            claim, = self.said(None, why=why, error=error)["claims"]
            self.assertEqual(claim["original"], {"outcome": "not_tried", "reason": why})
        # A receipt's brief keeps the reason alone: the words may name a place.
        record = {"status": "not_tried", "where": "local", "reduced": {"status": "tried"},
                  **self.said(None, reduced=True, why="export_unavailable", error=WORDS), "duration_seconds": 1.0}
        self.assertEqual(check_trial._commands_brief(record)["claims"][0]["original"],
                         {"outcome": "not_tried", "reason": "export_unavailable"})


class RequestTests(unittest.TestCase):
    """The batch a trial sends for its command claims (check_trial._commands; the batch's answer is given)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name).resolve() / "tree"
        (self.tree / "bench").mkdir(parents=True)
        (self.tree / "bench" / "bench.c").write_text(built.BENCH)
        self.plan = {"manifest": {"performance_commands": commands.listed([
            built.claim(build=built.BUILD), {**built.claim(gpus=2), "id": "on-gpu", "timeout": 30}])}}
        self.found = {"prepare_checks": [], "run_seconds": 30, "queue_seconds": 600}

    def commands(self, place, reduced=None, absent=None, answer=None, found=None, plan=None):
        sent = []

        def on_node(settings, found, directory, tree, checks, queue, run, heard=None, measure=None):
            sent.append({"tree": tree, "checks": [check["name"] for check in checks], "queue": queue, "run": run, "measure": measure})
            return (None, {"cause": "queue_time_limit", "message": "no node"}) if answer is None else (answer(measure), {"node": "n1"})
        with patch.object(check_trial, "_on_node", on_node), \
                patch.object(scope_baseline, "_git", return_value=subprocess.CompletedProcess([], 0, b"c" * 40 + b"\n", b"")):
            record = check_trial._commands(plan or self.plan, found or self.found, {"kind": "slurm"}, place, Path("/trial"), self.tree,
                                           "a" * 40, reduced, absent, 45)
        return record, sent

    def test_a_manifest_without_command_claims_has_nothing_of_it(self):
        self.assertIsNone(check_trial._commands({"manifest": {}}, self.found, {}, {"kind": "local"}, Path("/trial"), self.tree,
                                                "a" * 40, None, {"status": "not_needed"}, 45))

    def test_the_batch_is_a_comparisons_with_one_run_and_the_claims_own_limits_and_gpu_claims_go_apart(self):
        def answer(measure):
            return {"node": {}, "seconds": 1.0, "reason": None, "files": {item["path"]: {"reason": None, "runs": {
                "original": [run({"rows_per_second": 500.0})], "candidate": [run({"rows_per_second": 500.0})]}} for item in measure["files"]}}
        record, (first, second) = self.commands({"kind": "slurm"}, reduced=Path("/trial/reduced/tree"), answer=answer)
        # Two batches, the claims without a GPU first: each is one machine.
        self.assertEqual((first["checks"], second["checks"]), (["performance-command-kernel-speed"], ["performance-command-on-gpu"]))
        measure = first["measure"]
        self.assertEqual((measure["root"], measure["original"], measure["third"], measure["calibrate"], measure["snapshot"]),
                         ("/trial/reduced/tree", {"root": str(self.tree), "commit": "a" * 40}, {"commit": "c" * 40}, False, None))
        item, = measure["files"]
        self.assertEqual((item["repeats"], item["apart"], len(item["build"]), item["scripts"][0]["path"]), (1, True, 2, "bench/bench.c"))
        # The time is the claims' own: the limits of both builds and of one run on each side, and the margin for
        # the exports. The trial's run time, 30 seconds here, is the checks': none of it is asked of this batch.
        limits = 60 + 120
        self.assertEqual(first["run"], check_trial.COMMAND_MARGIN + 2 * limits + 1 * (60 + 60))
        self.assertEqual((second["run"], measure["budget"], first["queue"]),
                         (check_trial.COMMAND_MARGIN + 30 + 30, first["run"] - 120, 45))
        self.assertEqual((record["status"], record["where"], record["reduced"], record["passed"], record["failed"]),
                         ("tried", "slurm", {"status": "tried"}, 4, 0))
        self.assertEqual([claim["id"] for claim in record["claims"]], ["kernel-speed", "on-gpu"])

    def test_without_a_reduced_tree_the_original_is_tried_alone_and_the_record_says_why(self):
        def answer(measure):
            return {"node": {}, "seconds": 1.0, "reason": None, "files": {item["path"]: {"reason": None, "runs": {
                "original": [run({"rows_per_second": 500.0})]}} for item in measure["files"]}}
        for absent in ({"status": "not_needed"}, {"status": "not_tried", "reason": "not_prepared"}):
            record, (first, _) = self.commands({"kind": "slurm"}, absent=absent, answer=answer)
            self.assertEqual((first["measure"]["root"], first["measure"]["third"], first["measure"]["calibrate"]),
                             (str(self.tree), {}, True))
            self.assertEqual(first["run"], check_trial.COMMAND_MARGIN + (60 + 120) + 60)  # one side
            self.assertEqual((record["reduced"], "reduced" in record["claims"][0], record["passed"]), (absent, False, 2))

    def test_a_batch_that_reached_no_node_or_measured_nothing_leaves_its_claims_untried_with_the_reason(self):
        record, sent = self.commands({"kind": "slurm"})
        self.assertEqual((record["status"], record["not_tried"], [claim["original"] for claim in record["claims"]]),
                         ("not_tried", 2, [{"outcome": "not_tried", "reason": check_trial.NO_NODE}] * 2))
        record, _ = self.commands({"kind": "slurm"}, answer=lambda measure: {"node": {}, "seconds": 0.0, "reason": "no_gpu_available",
                                                                            "files": {}})
        self.assertEqual({claim["original"]["reason"] for claim in record["claims"]}, {"no_gpu_available"})
        record, sent = self.commands({"kind": "unavailable", "reason": "no scheduler"})
        self.assertEqual((sent, record["status"], record["claims"][0]["original"]),
                         ([], "not_tried", {"outcome": "not_tried", "reason": check_trial.NO_NODE}))
        # A copy that is no Git checkout has no commit to export: nothing is sent.
        with patch.object(check_trial, "_on_node", side_effect=AssertionError("a batch was sent")):
            record = check_trial._commands(self.plan, self.found, {"kind": "slurm"}, {"kind": "slurm"}, Path("/trial"), self.tree,
                                           None, None, {"status": "not_needed"}, 45)
        self.assertEqual((record["status"], record["claims"][0]["original"]),
                         ("not_tried", {"outcome": "not_tried", "reason": "export_unavailable"}))

    def test_a_batch_whose_tree_could_not_be_exported_hands_on_what_kept_it(self):
        refused = {"node": {}, "seconds": 0.0, "reason": "export_unavailable", "export_error": WORDS, "files": {}}
        untried = [{"outcome": "not_tried", "reason": "export_unavailable", "error": WORDS}] * 2
        record, sent = self.commands({"kind": "slurm"}, answer=lambda measure: refused)
        self.assertEqual((len(sent), [claim["original"] for claim in record["claims"]]), (2, untried))
        with patch.object(commands, "measure_here", return_value=refused):  # and of a batch that ran here
            record, sent = self.commands({"kind": "local"})
        self.assertEqual((sent, [claim["original"] for claim in record["claims"]]), ([], untried))
        # A batch that gives the reason without words, and one that gives another reason with them.
        for answer in ({**refused, "export_error": None}, {**refused, "reason": "no_gpu_available"}):
            record, _ = self.commands({"kind": "slurm"}, answer=lambda measure: answer)
            self.assertEqual([claim["original"] for claim in record["claims"]],
                             [{"outcome": "not_tried", "reason": answer["reason"]}] * 2)

    def test_a_claim_the_recipes_build_is_given_the_trials_recipes_unless_one_names_a_file_of_the_job(self):
        plan = {"manifest": {"performance_commands": commands.listed([built.claim(build="prepare")])}}
        recipe = {"name": "build", "argv": ["make", "-C", "{worktree}"], "compare": "exit", "timeout": 40}

        def answer(measure):
            return {"node": {}, "seconds": 1.0, "reason": None, "files": {item["path"]: {"reason": None, "runs": {
                "original": [run({"rows_per_second": 500.0})]}} for item in measure["files"]}}
        record, (sent,) = self.commands({"kind": "slurm"}, answer=answer, plan=plan, found={**self.found, "prepare_checks": [recipe]})
        item, = sent["measure"]["files"]
        self.assertEqual((item["recipes"], [step["argv"] for step in item["build"]], sent["run"]),
                         (True, [["make", "-C", "{worktree}"]], check_trial.COMMAND_MARGIN + 40 + 60))
        for recipes in ([], [{**recipe, "argv": ["make", "PLAN={plan_path}"]}]):
            record, sent = self.commands({"kind": "slurm"}, answer=answer, plan=plan, found={**self.found, "prepare_checks": recipes})
            self.assertEqual((sent, record["status"], record["claims"][0]["original"]),
                             ([], "not_tried", {"outcome": "not_tried", "reason": "build_not_configured"}))

    def test_a_batch_on_a_node_is_asked_as_a_measurement_with_the_claims_checks(self):
        calls = []

        class Executor:
            settings = {"partition": "cpu"}

            def _gpus(self, request):
                calls.append(("gpus", request["function"], [check["name"] for check in request["arguments"]["checks"]]))
                return 0

            def _apart(self, request):
                return False

            def call(self, function, seconds, **arguments):
                calls.append((function, seconds, sorted(arguments)))
                return {"reason": None, "files": {}}
        with tempfile.TemporaryDirectory() as directory, patch.object(check_trial, "_executor", lambda config: Executor()):
            checks = [{"name": "performance-command-kernel-speed", "argv": ["build/bench"], "timeout": 60}]
            value, said = check_trial._on_node({"kind": "slurm"}, {"kind": "slurm"}, Path(directory), self.tree, checks, 60, 500,
                                               measure={"root": "/r", "files": []})
            self.assertEqual((value, said["asked"], said["partition"]), ({"reason": None, "files": {}}, 0, "cpu"))
            self.assertEqual(calls, [("gpus", "measure", ["performance-command-kernel-speed"]),
                                     ("measure", 500, ["checks", "files", "root"])])
            calls.clear()
            check_trial._on_node({"kind": "slurm"}, {"kind": "slurm"}, Path(directory), self.tree, checks, 60, 500)
            self.assertEqual(calls[1], ("trial_items", 500, ["checks", "limit", "root"]))  # a batch of checks is asked as it was


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class TrialTests(unittest.TestCase):
    """A whole trial of a small C project whose selection leaves out what the project's own benchmark build needs."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        for name, text in {"lib/kernel.h": built.HEADER, "lib/kernel.c": built.KERNEL % 2000, "bench/bench.c": built.BENCH,
                           "tools/extra.c": built.EXTRA, "build.sh": built.OWN_BUILD, ".gitignore": "build/\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

        def check(name, path, capabilities):
            return {"name": name, "argv": ["sh", "-c", "test -f " + path], "env": {"PATH": TOOLS}, "capabilities": capabilities,
                    "timeout": 60}
        self.manifest = {
            "schema_version": 1, "name": "A compiled project", "goal": "Keep the library",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Kernel", "parent": "app", "required": True,
                              "paths": ["lib/kernel.c", "lib/kernel.h"]},
                             {"id": "tools", "label": "Tools", "parent": "app", "paths": ["tools/extra.c"]}],
            "checks": [check("core-test", "lib/kernel.c", ["core"]), check("tools-test", "tools/extra.c", ["tools"])],
            "performance_commands": [
                # As the project builds its benchmark: with a file of tools/, which the edition does not hold.
                {**built.claim(build=[{"argv": ["sh", "build.sh"], "timeout": 120}]), "id": "own-build"},
                # With a build shell of the verifier's own.
                {**built.claim(files=[{"path": "nanolize-bench/build.sh", "content": built.SHELL}], capabilities=["core"],
                               build=[{"argv": ["sh", "nanolize-bench/build.sh"], "timeout": 120}]), "id": "shell-build"}]}
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def trial(self, plan):
        return check_trial.run(self.root, plan, allow_execution=True, settings={"state_root": str(self.state), "run_seconds": 60})

    def test_the_trial_finds_the_build_that_no_candidate_can_make_and_times_the_one_that_all_can(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=["tools"])
        self.assertTrue(scope_baseline.applies(plan))
        began = time.monotonic()
        record = self.trial(plan)
        found = record["performance_commands"]
        self.assertEqual((found["status"], found["where"], found["reduced"]), ("tried", "local", {"status": "tried"}))
        own, shell = found["claims"]
        # The project's own build passes on the original and cannot be made in the reduced tree: said before the Submit.
        self.assertEqual((own["id"], own["original"]["outcome"], own["original"]["numbers"], own["original"]["build"]["status"]),
                         ("own-build", "passed", {"rows_per_second": 500.0}, "built"))
        self.assertEqual((own["reduced"]["outcome"], own["reduced"]["reason"], own["reduced"]["build"]["step"]),
                         ("failed", "build_failed", 1))
        self.assertIn("tools/extra.c", own["reduced"]["output_tail"]["stderr"])
        # The build shell builds in both trees, from the original's benchmark source, and the claim is timed.
        self.assertEqual((shell["id"], shell["original"]["outcome"], shell["reduced"]["outcome"], shell["reduced"]["numbers"]),
                         ("shell-build", "passed", "passed", {"rows_per_second": 500.0}))
        self.assertGreaterEqual(shell["comparison_seconds"], shell["freeze_seconds"])  # tenths of a second, of a small build
        self.assertGreater(shell["freeze_seconds"], 0)
        self.assertEqual((found["passed"], found["failed"], found["not_tried"]), (3, 1, 0))
        self.assertGreater(found["comparison_seconds"], 0)
        # No item of the trial, nothing that fails one, and none of the trial's run time.
        self.assertEqual(sorted((item["kind"], item["name"], item["outcome"]) for item in record["items"] if item["kind"] == "check"),
                         [("check", "core-test", "passed")])
        self.assertEqual((record["status"], record["summary"]["failed"]), ("completed", 0))
        self.assertLess(record["run_duration_seconds"], time.monotonic() - began)
        # Nothing was built in the checkout, and the receipt's brief names the sides and the cost.
        self.assertFalse((self.root / "build").exists() or (self.root / "nanolize-bench").exists())
        latest = check_trial.latest(self.state / "jobs", self.root, plan["git_head"], plan.get("manifest_sha256"))
        brief = latest["performance_commands"]
        self.assertEqual((brief["status"], brief["failed"], brief["claims"][0]["reduced"], brief["comparison_seconds"]),
                         ("tried", 1, {"outcome": "failed", "reason": "build_failed"}, found["comparison_seconds"]))
        self.assertNotIn("output_tail", str(brief))

    def test_a_selection_that_removes_no_source_tries_the_original_alone_and_a_manifest_without_claims_nothing(self):
        whole = plan_capabilities(self.root, self.manifest, excluded=[])
        found = self.trial(whole)["performance_commands"]
        self.assertEqual((found["reduced"], [sorted(claim) for claim in found["claims"]][0], found["passed"]),
                         ({"status": "not_needed"}, ["comparison_seconds", "freeze_seconds", "id", "original", "repeats"], 2))
        shutil.rmtree(self.state)
        plain = plan_capabilities(self.root, {key: value for key, value in self.manifest.items() if key != "performance_commands"},
                                  excluded=["tools"])
        record = self.trial(plain)
        self.assertNotIn("performance_commands", record)
        self.assertNotIn("performance_commands", check_trial.latest(self.state / "jobs", self.root, plain["git_head"],
                                                                    plain.get("manifest_sha256")))


@unittest.skipUnless(shutil.which("node"), "needs a node on PATH")
class LentInstallTests(unittest.TestCase):
    """A trial of a small Node project whose own benchmark imports a package of the project's install, which lies
    outside the repository in a prepared environment (the manifest's dependency_directories)."""

    def setUp(self):
        from nanolize import dependencies
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        installed = self.base / "installed" / "project" / "node_modules"
        (installed / "tinybench").mkdir(parents=True)
        (installed / "tinybench" / "package.json").write_text(json.dumps({"name": "tinybench", "main": "index.js"}))
        (installed / "tinybench" / "index.js").write_text("exports.rate = (run) => { run(); return 1200; };\n")
        (self.base / "installed" / dependencies.RECEIPT).write_text(json.dumps(
            {"operation": "test_environment", "status": "ready", "project_dir": str(installed.parent),
             "dependencies": [{"path": "node_modules", "directory": str(installed)}]}))
        files = {"package.json": json.dumps({"name": "fixture"}), "index.js": "exports.id = () => 'abc';\n",
                 "extra.js": "exports.more = () => 1;\n",
                 "test/benchmark.js": "const { rate } = require('tinybench');\nconst { id } = require('../index.js');\n"
                                      "console.log('ops: ' + rate(id));\n"}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        path = os.environ.get("PATH", os.defpath)

        def check(name, file, capabilities):
            return {"name": name, "argv": ["node", "-e", "require('./%s')" % file], "env": {"PATH": path}, "capabilities": capabilities,
                    "timeout": 60}
        self.manifest = {
            "schema_version": 1, "name": "A Node project", "goal": "Keep the core",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["index.js"]},
                             {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.js"]}],
            "checks": [check("core-loads", "index.js", ["core"]), check("extra-loads", "extra.js", ["extra"])],
            "dependency_directories": [{"path": "node_modules", "directory": str(installed)}],
            "performance_commands": [{"id": "benchmark-js", "measures": "Ids a second.", "argv": ["node", "test/benchmark.js"],
                                      "scripts": ["test/benchmark.js"], "gpus": 0, "timeout": 60, "env": {"PATH": path},
                                      "numbers": [{"name": "ops", "regex": r"ops: ([0-9.]+)", "direction": "higher"}]}]}
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_benchmark_that_imports_a_dependency_runs_in_the_trial_as_it_does_in_the_job(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        record = check_trial.run(self.root, plan, allow_execution=True, settings={"state_root": str(self.state), "run_seconds": 60})
        found = record["performance_commands"]
        claim, = found["claims"]
        # On the original and in the reduced tree: the install is where the benchmark looks for it, as in a job.
        self.assertEqual((found["status"], found["reduced"], claim["original"]["outcome"], claim["original"]["numbers"]),
                         ("tried", {"status": "tried"}, "passed", {"ops": 1200.0}), claim)
        self.assertEqual((claim["reduced"]["outcome"], claim["reduced"]["numbers"]), ("passed", {"ops": 1200.0}), claim)
        self.assertFalse((self.root / "node_modules").exists())  # nothing of it was put into the checkout

    def test_what_a_context_already_tells_is_left_as_it_is_and_a_manifest_without_an_install_tells_nothing(self):
        from nanolize import check_sandbox, dependencies, runtime_guard
        with check_trial._lending({"checks": []}):
            self.assertIsNone(check_sandbox._now())
        with check_trial._lending(self.manifest):
            told = check_sandbox._now()
            self.assertEqual([list(entry) for entry in told[dependencies.ON_CHECK]],
                             [["node_modules", self.manifest["dependency_directories"][0]["directory"]]])
            self.assertEqual((told["caches"], told["assets"]), ([], []))
            before = runtime_guard.inherited().get(check_sandbox.TOLD)
            with check_trial._lending(self.manifest):  # told once: a block inside it changes nothing
                self.assertEqual(runtime_guard.inherited().get(check_sandbox.TOLD), before)
        self.assertIsNone(check_sandbox._now())


def converted(base):
    """A small repository some of whose files a checkout writes otherwise than the repository keeps them
    (``text eol=crlf``: lines end CR LF in the working tree and LF in the repository), with an earlier commit
    that held a file the head no longer has: (the checkout, its head, a manifest with one command claim, the
    name of the earlier commit's file as the repository keeps it)."""
    root = base / "repo"
    files = {".gitattributes": b"*.cmd text eol=crlf\n", "lib.sh": b"echo lib\n", "extra.sh": b"echo extra\n",
             "run.cmd": b"@echo off\r\necho one\r\n", "win/build.cmd": b"@echo off\r\necho two\r\n",
             "bench.sh": b"echo 'ops: 1200'\n", "old.txt": b"what an earlier commit held\n"}
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)

    def git(*argv):
        return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=t@example.test", *argv], cwd=root, check=True,
                              capture_output=True).stdout.decode("ascii").strip()
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "init")
    old = git("rev-parse", "HEAD:old.txt")
    git("rm", "-q", "old.txt")
    git("commit", "-qm", "without the old file")
    path = os.environ.get("PATH", os.defpath)

    def check(name, file, capabilities):
        return {"name": name, "argv": ["sh", "-c", "test -f " + file], "env": {"PATH": path}, "capabilities": capabilities,
                "timeout": 60}
    manifest = {
        "schema_version": 1, "name": "A project with files for another system", "goal": "Keep the core",
        "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                         {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["lib.sh"]},
                         {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.sh"]}],
        "checks": [check("core-there", "lib.sh", ["core"]), check("extra-there", "extra.sh", ["extra"])],
        "performance_commands": [{"id": "benchmark", "measures": "Operations a second.", "argv": ["sh", "bench.sh"],
                                  "scripts": ["bench.sh"], "gpus": 0, "timeout": 60, "env": {"PATH": path},
                                  "numbers": [{"name": "ops", "regex": r"ops: ([0-9.]+)", "direction": "higher"}]}]}
    return root, git("rev-parse", "HEAD"), manifest, old


def listed(directory):
    return sorted(str(path.relative_to(directory)) for path in Path(directory).rglob("*"))


@unittest.skipUnless(shutil.which("git") and shutil.which("sh"), "needs git and a shell")
class ConvertedFilesTests(unittest.TestCase):
    """A project some of whose files a checkout converts (``text eol=crlf``). The trial's copy has the Git
    objects a check may read: of the commit's files those the copy holds byte for byte, so none of a converted
    file. The commit could not be exported from it, and no command claim of such a project was tried
    (``export_unavailable``, of 23 such files in a project of 400)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.state = self.base / "state"
        self.root, self.head, self.manifest, self.old = converted(self.base)
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def copy(self, name, own=True):
        """The trial's copy of the checkout, as a trial makes it: with the objects a check may read."""
        (self.base / name).mkdir()
        tree, _, head = workflow._installation_copy(self.root, self.base / name)
        if own:
            check_trial._own_objects(tree, head)
        return tree

    def test_the_command_claims_of_such_a_project_are_tried_on_the_original_and_in_the_reduced_tree(self):
        self.assertEqual((self.root / "run.cmd").read_bytes(), b"@echo off\r\necho one\r\n")  # as the checkout wrote it
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        before, order = listed(self.root / ".git" / "objects"), []
        items, whole = check_trial.trial_items, check_trial._whole_objects

        def ran(*arguments, **more):
            order.append("items")
            return items(*arguments, **more)

        def made(root, tree, head):
            order.append("whole")
            self.assertEqual((root, head), (self.root, self.head))
            return whole(root, tree, head)
        with patch.object(check_trial, "trial_items", ran), patch.object(check_trial, "_whole_objects", made):
            record = check_trial.run(self.root, plan, allow_execution=True, settings={"state_root": str(self.state), "run_seconds": 60})
        found = record["performance_commands"]
        claim, = found["claims"]
        self.assertEqual((found["status"], found["reduced"], claim["original"]["outcome"], claim["original"]["numbers"]),
                         ("tried", {"status": "tried"}, "passed", {"ops": 1200.0}), claim)
        self.assertEqual((claim["reduced"]["outcome"], claim["reduced"]["numbers"]), ("passed", {"ops": 1200.0}), claim)
        self.assertEqual((found["passed"], found["failed"], found["not_tried"]), (2, 0, 0))
        # The copy is made whole once, when every item of the trial has run: they ran with what a check may read.
        self.assertEqual((order.count("whole"), order[-1], "items" in order), (1, "whole", True), order)
        # Nothing was written into the checkout or its repository.
        self.assertEqual((listed(self.root / ".git" / "objects"), (self.root / "run.cmd").read_bytes()),
                         (before, b"@echo off\r\necho one\r\n"))
        self.assertEqual(subprocess.run(["git", "status", "--short"], cwd=self.root, capture_output=True, check=True).stdout, b"")

    def test_the_copy_is_given_the_commit_whole_and_nothing_of_the_history(self):
        tree = self.copy("first")
        packs = tree / ".git" / "objects" / "pack"
        before, had = listed(self.root / ".git" / "objects"), listed(packs)
        self.assertIs(check_trial._whole_objects(self.root, tree, self.head), True)
        # The commit is exported from the copy's own store, each file as the repository keeps it.
        repository.write_commit_tree(tree, self.head, self.base / "exported")
        self.assertEqual({name: (self.base / "exported" / name).read_bytes() for name in ("run.cmd", "win/build.cmd", "bench.sh")},
                         {"run.cmd": b"@echo off\necho one\n", "win/build.cmd": b"@echo off\necho two\n",
                          "bench.sh": b"echo 'ops: 1200'\n"})
        self.assertFalse((packs.parent / "info" / "alternates").exists())  # its own store, not the checkout's
        # The pack has the name Git gives one, with its index, and nothing of the making is left beside it.
        added = sorted(set(listed(packs)) - set(had))
        self.assertEqual(sorted({name.rsplit(".", 1)[1] for name in added} & {"pack", "idx"}), ["idx", "pack"], added)
        for name in added:
            self.assertRegex(name, r"^pack-[0-9a-f]{40,64}\.[a-z]+$")
        self.assertEqual((listed(self.root / ".git" / "objects"), (tree / "run.cmd").read_bytes()),
                         (before, b"@echo off\r\necho one\r\n"))
        # A file of an earlier commit that the head does not hold is not in the copy's store, as before.
        asked = subprocess.run(["git", "cat-file", "-e", self.old], cwd=tree, capture_output=True)
        self.assertNotEqual(asked.returncode, 0)
        self.assertEqual(subprocess.run(["git", "cat-file", "-e", self.old], cwd=self.root, capture_output=True).returncode, 0)
        # Once more: the same pack, and the copy whole.
        names = listed(packs)
        self.assertIs(check_trial._whole_objects(self.root, tree, self.head), True)
        self.assertEqual(listed(packs), names)

    def test_a_copy_that_cannot_be_made_whole_stays_as_it_was(self):
        tree = self.copy("first")
        packs = tree / ".git" / "objects" / "pack"
        before = listed(packs)
        # A commit the checkout does not have, no commit, a directory that is no Git checkout.
        self.assertIs(check_trial._whole_objects(self.root, tree, "f" * 40), False)
        self.assertIs(check_trial._whole_objects(self.root, tree, None), False)
        (self.base / "plain").mkdir()
        self.assertIs(check_trial._whole_objects(self.root, self.base / "plain", self.head), False)
        self.assertEqual((listed(packs), listed(self.base / "plain")), (before, []))
        # Git fails when the pack is written: what was written of it is taken away.
        run_git, asked = repository.run_git, []

        def failing(root, *arguments, **more):
            asked.append(arguments[0])
            if arguments[0] == "index-pack":
                self.assertTrue((packs / "whole.pack").stat().st_size)
                return subprocess.CompletedProcess(arguments, 1, b"", b"fatal: pack is damaged")
            return run_git(root, *arguments, **more)
        with patch.object(repository, "run_git", failing):
            self.assertIs(check_trial._whole_objects(self.root, tree, self.head), False)
        self.assertEqual((asked, listed(packs)), (["rev-list", "pack-objects", "index-pack"], before))
        # A copy that still borrows the checkout's store is whole as it is: Git is not asked.
        borrowing = self.copy("second", own=False)
        with patch.object(repository, "run_git", side_effect=AssertionError("Git was run")):
            self.assertIs(check_trial._whole_objects(self.root, borrowing, self.head), True)

    def test_a_batch_whose_tree_cannot_be_exported_says_what_kept_it(self):
        rows = commands.pending(commands.listed(self.manifest["performance_commands"]), self.manifest, 20, self.root)
        files = [commands.asked({**row, "repeats": 1}, True, apart=True) for row in rows]

        def measured(commit):
            return commands.measure_here(self.root, {"root": str(self.root), "commit": commit}, {}, files, time.monotonic() + 60,
                                         True, None)
        # A commit the repository does not hold: the error's kind and its words.
        answer = measured("f" * 40)
        self.assertEqual((answer["reason"], answer["files"]), ("export_unavailable", {}))
        self.assertRegex(answer["export_error"], r"^[A-Za-z]+Error: \S")
        # One line of at most so many characters, whatever the error says.
        with patch.object(validity, "export", side_effect=OSError(28, "No space left on device\n  while writing " + "x" * 1000)):
            answer = measured(self.head)
        self.assertEqual((answer["reason"], answer["export_error"][:60], len(answer["export_error"]), "\n" in answer["export_error"]),
                         ("export_unavailable", "OSError: [Errno 28] No space left on device while writing xx", 300, False))
        # A time that ran out is no export that could not be made, and a batch that measured says nothing of it.
        with patch.object(validity, "export", side_effect=subprocess.TimeoutExpired("git", 1)):
            answer = measured(self.head)
        self.assertEqual((answer["reason"], "export_error" in answer), ("budget_exhausted", False))
        answer = measured(self.head)
        self.assertEqual((answer["reason"], "export_error" in answer, [item["reason"] for item in answer["files"].values()]),
                         (None, False, [None]))

    def test_a_job_keeps_what_kept_a_tree_from_being_exported_at_the_freeze_and_in_a_comparison(self):
        rows = commands.pending(commands.listed(self.manifest["performance_commands"]), self.manifest, 20, self.root)
        files = [commands.asked(row, True) for row in rows]
        name = commands.path(rows[0]["id"])
        refused = {"node": {}, "seconds": 0.0, "reason": "export_unavailable", "export_error": WORDS, "files": {}}
        settings = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 0}

        def batch(answer):
            with patch.object(performance, "_measure_here", return_value=answer):
                return performance._batch(self.root, {"root": str(self.root), "commit": self.head}, {}, files, {}, settings,
                                          time.time() + 600, True, None)
        found, _, reason = batch(refused)
        self.assertEqual((found, reason), ({name: {"reason": "export_unavailable", "error": WORDS}}, "export_unavailable"))
        self.assertEqual(batch({**refused, "export_error": None})[0], {})  # without words: as it was, the reason alone
        # The freeze's row of the claim, and a comparison's.
        row = commands.frozen(rows[0], found[name])
        self.assertEqual((row["status"], row["reason"], row["error"]), ("not_measured", "export_unavailable", WORDS))
        for other in ({"reason": "export_unavailable"}, {"reason": "budget_exhausted", "error": WORDS}):
            self.assertNotIn("error", commands.frozen(rows[0], other))
        measured = commands.frozen(rows[0], {"reason": None, "runs": {"original": [run({"ops": 1200.0})] * 3}})
        compared, = commands.results({"commands": [measured]}, [], found)
        self.assertEqual((compared["compared"], compared["uncompared"], compared["error"]), (False, "export_unavailable", WORDS))
        compared, = commands.results({"commands": [measured]}, [], {name: {"reason": "budget_exhausted", "error": WORDS}})
        self.assertEqual((compared["uncompared"], "error" in compared), ("budget_exhausted", False))


class NameTests(unittest.TestCase):
    def test_the_page_states_the_form_of_a_numbers_name_and_of_a_claims_id_as_the_plan_holds_them(self):
        page = " ".join((Path(__file__).resolve().parents[1] / "skills" / "nanolize-run" / "references" / "owner-checks.md")
                        .read_text(encoding="utf-8").split())
        for words in ("A number's `name` is 1 to 40 of the characters a-z, 0-9 and `_`, starts with a letter and is not `peak_memory`",
                      "a claim's `id` is 1 to 40 of a-z, 0-9 and `-` and does not start with `-`",
                      "(`Parse` as `parse`, `UUID_String` as `uuid_string`)"):
            self.assertIn(words, page)
        # What the page says is what a plan refuses and takes.
        good = {"id": "uuid-string", "numbers": [{"name": "uuid_string", "regex": r"([0-9.]+) ns/op", "direction": "lower"}]}
        kept, = commands.listed([built.claim(**good)])
        self.assertEqual((kept["id"], kept["numbers"][0]["name"]), ("uuid-string", "uuid_string"))
        for more, said in (({"id": "UUID_String"}, "id must be 1 to 40 of the characters a-z, 0-9 and -"),
                           ({"id": "-parse"}, "id must be 1 to 40 of the characters a-z, 0-9 and -"),
                           ({"numbers": [{**good["numbers"][0], "name": "Parse"}]}, "name must be 1 to 40 of the characters a-z, 0-9 and _"),
                           ({"numbers": [{**good["numbers"][0], "name": "peak_memory"}]}, "not be peak_memory"),
                           ({"numbers": [{**good["numbers"][0], "name": "9lives"}]}, "start with a letter")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, said):
                commands.listed([built.claim(**{**good, **more})])


class SkillTests(unittest.TestCase):
    """What a host is told of the trial's command claims."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_skill_has_the_host_read_the_trials_command_claims_and_correct_them_before_the_submit(self):
        skill = " ".join((self.ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text(encoding="utf-8").split())
        for words in ("The manifest's command claims are run last and have their own time limits",
                      "`performance_commands` (beside `summary`, only where the manifest declares command claims, step 10)",
                      "A side is `passed` (it built, it ran, every number was found: `numbers`), `failed` with the `reason` "
                      "(`build_failed`, `command_failed`, `timed_out`, `not_started`, `number_not_found`, `output_truncated`)",
                      "`reduced` `build_failed` where `original` passed: the benchmark's program builds in the whole tree and "
                      "in no candidate",
                      "A side whose tree could not be exported to run the claim in (`export_unavailable`) also says what kept "
                      "it, in the error's own words (`error`)",
                      "`comparison_seconds` of the whole what one comparison of a candidate takes for all claims together",
                      "The review's receipt repeats it in brief (`trial.performance_commands`)",
                      "`reduced.status` `not_needed`: the selection removes no source"):
            self.assertIn(words, skill)
        page = " ".join((self.ROOT / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8").split())
        self.assertIn("The trial before the review (step 11 of the skill) runs every command claim once, with its build, on the "
                      "original and in the reduced tree of the selection", page)
        # The reasons the skill names are the ones a side says.
        rows = commands.pending(commands.listed([built.claim(build=built.BUILD)]), {}, 20)
        failed = {"status": "failed", "seconds": 1.0, "steps": [], "step": 1, "exit_code": 1, "output_tail": {"stdout": "", "stderr": ""}}
        said = set()
        for found in ({"reason": None, "builds": {"original": failed}, "runs": {"original": []}},
                      *({"reason": None, "runs": {"original": [run({"rows_per_second": None}, status, **more)]}}
                        for status, more in (("passed", {}), ("passed", {"output_truncated": True}), ("failed", {}),
                                             ("timed_out", {}), ("execution_failed", {})))):
            said.add(commands.tried(rows, {commands.path("kernel-speed"): found})["claims"][0]["original"]["reason"])
        self.assertEqual(said, {"build_failed", "command_failed", "timed_out", "not_started", "number_not_found", "output_truncated"})


if __name__ == "__main__":
    unittest.main()
