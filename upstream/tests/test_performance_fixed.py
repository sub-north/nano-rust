# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed jobs that hold their candidate to the original's performance, run whole with an offline
author: the step in the pipeline's order, the performance repair and its limit, the delivery with
the gap, and the undoing of a repair that broke behavior.

As in test_performance_job the switch is stored in the job's configuration right after the job is
submitted and the measurement kernel is replaced by the records it would return, one for each
candidate it is asked to measure.
"""
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
import test_job_tools as tools
import test_original_overlap as overlap
import test_performance_evidence as records
import test_performance_job as judged
from nanolize import execution, performance, performance_evidence, prompts
from nanolize.job_tools import decide, read_journal

SLOWER, PASSED, CONTRACT, SETTINGS = judged.SLOWER, judged.PASSED, judged.CONTRACT, judged.SETTINGS
# Three implementations of the fixture's function that keep its behavior, and one that does not.
FIRST = fixture.GOOD
SECOND = "def read(config, key, default):\n    return config[key] if key in config else default\n"
THIRD = "def read(config, key, default):\n    try:\n        return config[key]\n    except KeyError:\n        return default\n"
BROKEN = fixture.BAD
# A candidate's verification steps in such a job: the installation check comes before the performance comparison.
VERIFIED = ["run_checks", "compare_behavior", "check_installation", "compare_performance"]


class FixedJobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    body_runner = repair.StalledRepairTests.body_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner

    def run_job(self, bodies, measured, settings=SETTINGS, **options):
        """A fixed job whose author writes ``bodies`` call after call and whose candidates measure as
        ``measured``, one record for each measurement; (the public record, config, the kernel's stand-in)."""
        if bodies is not None:  # else the test wrote its own author
            self.body_runner(list(bodies))
        owner = self.controller(**options)
        self.job, config = self.direct_job(owner)
        config["performance"] = dict(settings)
        self.job_dir = Path(config["job_dir"])
        execution._save(self.job_dir / "config.json", config)
        with patch.object(performance, "contract", return_value=CONTRACT), \
                patch.object(performance, "compare", side_effect=list(measured)) as compare:
            execution._pipeline(config)
        return owner.status(self.job["job_id"]), config, compare

    def tools_called(self):
        return [entry["tool"] for entry in read_journal(self.job_dir) if entry["kind"] == "op"]

    def read(self, name):
        return json.loads((self.job_dir / name).read_text())

    def seen(self, call):
        """The feedback the author's ``call``-th call read."""
        return self.read("authoring/.nanolize-rewrite/seen-" + str(call) + ".json")

    def messages(self, public):
        return [event["message"] for event in public["events"]]

    def test_each_candidate_is_measured_after_the_installation_check_as_its_last_verification_step(self):
        public, config, compare = self.run_job([FIRST], [PASSED])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))  # no installation check, as ever
        made = tools.FIXED_ORDER[:tools.FIXED_ORDER.index("run_checks")]  # the freeze, the author call and its save
        self.assertEqual(self.tools_called(), [*made, *VERIFIED, "evaluate_acceptance", "deliver"])
        self.assertEqual(decide.verify_steps(config), tuple(VERIFIED))
        # One worktree: the original is the commit that holds the benchmark files, the candidate its HEAD.
        given = compare.call_args.kwargs
        head = execution._text_git(self.job_dir / "worktree", "rev-parse", "HEAD")
        self.assertEqual(given["original"], {"root": str(self.job_dir / "worktree"), "commit": "0" * 40})
        self.assertEqual(given["candidate"], {"root": str(self.job_dir / "worktree"), "commit": head})
        # The owner's records keep the comparison whole; the public record its numbers.
        self.assertEqual(self.read("attempts/1/performance.json"), PASSED)
        self.assertEqual(self.read("attempts/1/verification.json")["performance"], PASSED)
        self.assertNotIn("task_effort", self.read("attempts/1/verification.json"))  # the one record folded into it
        result = public["result"]
        self.assertEqual(result["performance"], performance_evidence.public(
            config, {"selection": {"kept": ["app", "core"]}}, PASSED, CONTRACT, {}))
        self.assertEqual({key: result["rewrite_progress"][key] for key in (
            "performance_acceptance", "performance_repair_attempts", "max_performance_repairs")},
            {"performance_acceptance": "passed", "performance_repair_attempts": 0, "max_performance_repairs": 2})
        self.assertNotIn("performance not", result["summary"])
        text = json.dumps(public)
        self.assertFalse([word for word in (*records.PRIVATE, "Parsing") if word in text])

    def test_a_slower_candidate_is_repaired_for_performance_and_the_repaired_one_is_delivered(self):
        public, config, compare = self.run_job([FIRST, SECOND], [SLOWER, PASSED])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        self.assertEqual((compare.call_count, public["result"]["attempts"]), (2, 2))
        decision = self.read("attempts/1/repair.json")
        self.assertEqual((decision["next_action"], decision["reason"], decision["retry"], decision["performance"]),
                         ("performance_repair", "retrying_performance", True, {"status": "failed", "failed": ["perf-1"]}))
        progress = self.read("rewrite-progress.json")
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"], progress["performance_repair_attempts"]),
                         (2, 0, 1))
        self.assertEqual(self.read("attempts/2/runner.json")["phase"], "performance_repair")
        # What the repair's author read: the finding, the stage and the original files of the failed capability.
        feedback = self.seen(2)
        self.assertEqual(feedback["performance"], performance_evidence.author_feedback(
            {"selection": {"kept": ["app", "core"]}}, SLOWER, 1))
        self.assertEqual((feedback["repair_strategy"]["phase"], feedback["repair_strategy"]["instruction"]),
                         ("performance_repair", prompts.text("author.feedback.performance_repair")))
        from nanolize import source_reference
        lent = source_reference.granted(self.private(self.job, "."))["calls"]
        self.assertEqual([(call["mode"], call["files"]) for call in lent], [("initial", 1), ("performance_repair", 1)])
        self.assertNotIn("source_reference", feedback)  # the files are lent where the author starts, by no feedback
        self.assertFalse([word for word in records.PRIVATE if word in json.dumps(feedback)])
        messages = self.messages(public)
        self.assertIn("Performance is not preserved on 1 benchmark; starting performance repair 1 of 2.", messages)
        self.assertIn("The configured agent is making its implementation as fast as the original on the measured workloads.",
                      messages)
        result = public["result"]
        self.assertEqual((result["performance"]["status"], result["performance"]["repairs"],
                          result["repair"]["completed_repairs"]), ("passed", {"used": 1, "max": 2}, 0))
        # The repaired candidate is the remembered one, though a repair may grow the code.
        self.assertEqual((progress["accepted"]["attempt"], progress["accepted"]["performance"]), (2, "passed"))

    def test_two_repairs_that_leave_it_slower_end_in_a_delivery_with_the_gap_and_never_in_a_failure(self):
        public, config, compare = self.run_job([FIRST, SECOND, THIRD], [SLOWER, SLOWER, SLOWER])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        self.assertEqual((compare.call_count, public["result"]["attempts"]), (3, 3))
        result = public["result"]
        self.assertEqual((result["performance"]["status"], result["performance"]["repairs"],
                          result["rewrite_progress"]["performance_acceptance"]),
                         ("failed", {"used": 2, "max": 2}, "not_preserved"))
        self.assertEqual((result["repair"]["reason"], result.get("stop_reason")), ("performance_repair_limit_reached", None))
        self.assertIn("performance not preserved: 1 of 2 benchmarks did not hold the original's performance after 2 "
                      "performance repairs (the slowest ran 43% slower, allowed 20%)", result["summary"])
        self.assertEqual(public["events"][-1]["phase"], "completed")  # never "failed"
        self.assertNotIn("unresolved_total", result)
        self.assertEqual(self.tools_called().count("run_agent"), 3)
        # The delivery's failure test does not read performance: with or without the comparison it says no.
        report, installation, _, passed = execution._verified_evidence(config, 3)
        decision = self.read("attempts/3/repair.json")
        self.assertEqual(report["performance"], SLOWER)
        self.assertFalse(execution._delivery_failed(report, passed, installation, decision))

    def test_a_delivery_that_did_not_hold_the_originals_performance_is_not_pushed_and_says_why(self):
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "nanolize", str(remote))
        # The owner allows no performance repair: the first candidate is delivered as it was measured.
        public, config, compare = self.run_job([FIRST], [SLOWER], settings={**SETTINGS, "max_repairs": 0},
                                               publish_remote="nanolize")
        self.assertEqual((public["status"], compare.call_count, public["result"]["attempts"]),
                         ("completed_with_gaps", 1, 1), self.explain(self.job))
        self.assertEqual(public["result"]["publication_status"], "blocked_performance")
        self.assertEqual(public["result"]["performance"]["repairs"], {"used": 0, "max": 0})
        self.assertEqual(subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref"], text=True), "")

    def test_the_last_allowed_repair_is_not_sent_back_for_a_rewrite_that_no_call_could_make(self):
        (self.root / "core.py").write_text(overlap.ORIGINAL)  # an original with enough code to judge a copy of it
        self.git("commit", "--quiet", "-am", "More code")
        self.original_head, self.original_source = self.git("rev-parse", "HEAD"), overlap.ORIGINAL.encode()
        # The owner allows one performance repair, and its author writes down the original it was lent.
        public, config, compare = self.run_job([overlap.OWN, overlap.ORIGINAL], [SLOWER, PASSED],
                                               settings={**SETTINGS, "max_repairs": 1})
        # Before: the save refused the drafts "for a rewrite", none could follow, and the slower first
        # candidate was delivered with the repair's work dropped. Now they are taken as they are, as the
        # gate does whenever no author call can follow, and judged like any candidate.
        self.assertEqual((public["status"], compare.call_count, public["result"]["attempts"]),
                         ("completed_with_gaps", 2, 2), self.explain(self.job))
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), overlap.ORIGINAL)
        self.assertEqual((public["result"]["performance"]["status"], public["result"]["performance"]["repairs"]),
                         ("passed", {"used": 1, "max": 1}))
        self.assertNotIn("rejected", [entry.get("outcome") for entry in read_journal(self.job_dir) if entry["kind"] == "op"])

    def test_a_refused_last_repair_says_that_the_limit_on_performance_repairs_is_spent(self):
        self.scripted_runner(["good", "nothing"])  # the one repair's author exits without writing anything
        public, config, compare = self.run_job(None, [SLOWER], settings={**SETTINGS, "max_repairs": 1})
        self.assertEqual((public["status"], compare.call_count), ("completed_with_gaps", 1), self.explain(self.job))
        self.assertEqual(public["result"]["repair"]["reason"], "performance_repair_limit_reached")
        refused, = [message for message in self.messages(public) if message.startswith("Generated output was rejected")]
        self.assertIn("the owner's limit on performance repairs is spent, so the last verified candidate is delivered.",
                      refused)  # before: "no author attempt remains", in a job whose attempts are unlimited

    def test_a_performance_repair_that_breaks_behavior_is_undone_and_the_next_one_starts_from_the_restored_candidate(self):
        public, config, compare = self.run_job([FIRST, BROKEN, THIRD], [SLOWER, SLOWER, PASSED])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        self.assertEqual(compare.call_count, 3)  # the broken candidate was not timed
        self.assertEqual(self.read("attempts/2/performance.json"), performance.not_evaluated("behavior_acceptance_pending"))
        broken = self.read("attempts/2/repair.json")
        self.assertEqual((broken["next_action"], broken["reason"], broken["behavior_accepted"]),
                         ("restore", "restoring_accepted_candidate", False))
        self.assertIn("The performance repair broke behavior; restoring the saved candidate. A fresh full verification "
                      "follows.", self.messages(public))
        self.assertEqual([entry for entry in self.tools_called() if entry in {"run_agent", "restore_candidate"}],
                         ["run_agent", "run_agent", "restore_candidate", "run_agent"])
        progress = self.read("rewrite-progress.json")
        self.assertEqual((progress["performance_repair_attempts"], progress["repair_attempts"], progress["restorations"]),
                         (2, 0, 1))
        self.assertEqual((public["result"]["attempts"], public["result"]["performance"]["status"]), (4, "passed"))
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), THIRD)

    def test_a_repair_that_breaks_behavior_is_undone_to_the_repair_before_it_whatever_that_one_traded(self):
        # The first repair keeps the behavior and brings perf-1 from 43% to 30%, and perf-2 reads 21% where 20 is
        # allowed (3% before): it does worse on one benchmark. The second repair breaks the behavior.
        traded = records.record(
            records.benchmark(1, "slower", capability="core", slower_percent=30.0, allowed_percent=20),
            records.benchmark(2, "slower", capability="core", slower_percent=21.0, allowed_percent=20))
        public, config, compare = self.run_job([FIRST, SECOND, BROKEN], [SLOWER, traded, traded])
        self.assertEqual(public["status"], "completed_with_gaps", self.explain(self.job))
        self.assertEqual(self.read("attempts/3/repair.json")["next_action"], "restore")
        # An accepted performance repair is the remembered candidate, as an accepted optimization is: nothing
        # undoes it for what it traded, so the undoing of the next repair returns to it.
        # Before: the first implementation, the candidate before both repairs, was restored and delivered.
        remembered = self.read("rewrite-progress.json")["accepted"]
        self.assertEqual((remembered["attempt"], remembered["performance"], remembered["slower"]),
                         (2, "failed", {"perf-1": 30.0, "perf-2": 21.0}))
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), SECOND)
        result = public["result"]
        self.assertEqual((result["attempts"], compare.call_count, result["performance"]["largest_slower_percent"],
                          result["performance"]["repairs"]), (4, 3, 30.0, {"used": 2, "max": 2}))


class ScheduleTests(unittest.TestCase):
    def test_an_optimization_undone_for_performance_is_kept_with_the_benchmarks_it_slowed(self):
        decision = {"next_action": "restore", "behavior_accepted": True, "failed_checks": [],
                    "performance": {"status": "failed", "failed": ["perf-4"]}}
        progress = execution._schedule_next({"phase": "task_optimization"}, decision, {}, 5)
        self.assertEqual(progress, {"phase": "restore", "screen_checks": None, "reverted_failures": [],
                                    "reverted_performance": ["perf-4"], "failed_optimizations": [{
                                        "attempt": 5, "phase": "task_optimization", "reason": "performance_not_preserved",
                                        "failed_checks": [], "failed_benchmarks": ["perf-4"]}]})

    def test_a_job_without_the_switch_keeps_an_undone_optimization_as_it_always_did(self):
        decision = {"next_action": "restore", "behavior_accepted": False, "failed_checks": [{"id": "check-1"}]}
        progress = execution._schedule_next({"phase": "task_optimization"}, decision, {}, 5)
        self.assertEqual(progress, {"phase": "restore", "screen_checks": None, "reverted_failures": [{"id": "check-1"}],
                                    "failed_optimizations": [{
                                        "attempt": 5, "phase": "task_optimization", "reason": "behavior_not_accepted",
                                        "failed_checks": ["check-1"]}]})


if __name__ == "__main__":
    unittest.main()
