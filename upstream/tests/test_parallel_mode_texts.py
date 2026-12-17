# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the skill's pages and a job's own words say of a job in parallel mode, held to the code.

- The processors a batch asks for (step 9 of stage 01 of the run skill, and the question its scheduler page
  asks): the numbers stand in the pages as the code has them, and a request made as the pages say asks for what
  they say, also beside the owner's ``cpus``, where the mode sets no workers. Before, step 9 said one processor
  and the pool's four of every job, and the question to the scheduler named no processors. (The memory a batch
  asks for is held to the code where its rule is: tests/test_parallel_switch.py and
  tests/test_check_executor_requests.py.)
- The capture a settle owes: the pages said of every job that it captures its baseline once more, and so did
  the job's own events and the description of ``settle_untested``. A job that widens and left nothing out takes
  the baseline it has where a capture would read the same of the settled plan.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, execution
from nanolize.job_tools import TOOLS, freeze
from nanolize.leaf_test_validity import DEFAULT_POLICY

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "skills" / "nanolize-run"
BASELINE = {"function": "_run_checks", "arguments": {"repeat_light": [3, 60]}}  # the baseline's checks
OTHER = {"function": "_run_checks", "arguments": {}}                           # a comparison's


def said(path):
    return " ".join(path.read_text().split())


def asks(executor, policy):
    """The processors a job with these two settings asks the scheduler for: of the batch of its baseline's
    checks, of its knockouts and of any other batch."""
    job = check_executor.SlurmExecutor({"job_dir": str(ROOT), "check_executor": {"kind": "auto", **executor},
                                        "check_validation": policy})
    knockouts = {"function": "knockouts", "arguments": {"policy": policy}}
    return [job._cpus(request) for request in (BASELINE, knockouts, OTHER)]


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.pool, self.most = execution.WIDENED["max_workers"], execution.WIDE_CHECK_WORKERS
        self.assertEqual((self.pool, self.most, DEFAULT_POLICY["max_workers"]), (16, 16, 4))

    def test_step_nine_says_the_processors_a_batch_asks_for_with_parallel_mode_and_without(self):
        page = said(RUN / "SKILL.md")
        self.assertIn("A batch asks for as many processors as its checks run at once: one, and for the baseline's checks "
                      "and the knockouts the leaf test policy's `max_workers` (%d); in parallel mode sixteen for those "
                      "two, and for every other batch the CPU quota of the machine that configures the job, sixteen at "
                      "most." % DEFAULT_POLICY["max_workers"], page)
        self.assertIn("In parallel mode a `check_executor` that names `cpus` is not widened: a node then runs as many "
                      "checks at once as it was allocated, and the knockouts N at once, sixteen at most.", page)

    def test_a_job_asks_for_the_processors_step_nine_says(self):
        # Without the mode: one processor, and the pool's four for the baseline's checks and the knockouts.
        self.assertEqual(asks({}, dict(DEFAULT_POLICY)), [4, 4, 1])
        # With it, as execution configures such a job: sixteen for those two, and the CPU quota (sixteen at most)
        # for every other batch.
        wide = {**DEFAULT_POLICY, **execution.WIDENED}
        with patch.object(check_executor, "cpu_quota", return_value=64):
            self.assertEqual(execution._wide_executor({"kind": "auto"}), {"kind": "auto", "workers": self.most})
        self.assertEqual(asks({"workers": self.most}, wide), [16, 16, 16])
        with patch.object(check_executor, "cpu_quota", return_value=6):
            self.assertEqual(execution._wide_executor({"kind": "auto"})["workers"], 6)
        self.assertEqual(asks({"workers": 6}, wide), [16, 16, 6])
        # Beside the owner's cpus the mode sets no workers: every batch asks for N processors, and the knockouts
        # run N at once and sixteen at most.
        for cpus, pool in ((4, 4), (8, 8), (12, 12), (32, 16)):
            with self.subTest(cpus=cpus):
                self.assertEqual(execution._wide_executor({"kind": "auto", "cpus": cpus}), {"kind": "auto", "cpus": cpus})
                self.assertEqual(asks({"cpus": cpus}, wide), [cpus, cpus, cpus])
                job = check_executor.SlurmExecutor({"job_dir": str(ROOT), "check_executor": {"kind": "auto", "cpus": cpus},
                                                    "check_validation": wide})
                self.assertEqual(job.matrix_pool(wide), pool)

    def test_the_question_to_the_scheduler_names_the_processors_of_such_a_batch(self):
        page = said(RUN / "references" / "scheduler.md")
        self.assertIn("Ask it with the processors a batch asks for as well: `--cpus-per-task=N` where the "
                      "`check_executor` will say `cpus`, else `--cpus-per-task=%d` for a run in parallel mode and "
                      "`--cpus-per-task=%d` otherwise (the leaf test policy's `max_workers`, which the batch of the "
                      "baseline's checks and the knockouts asks for)." % (self.pool, DEFAULT_POLICY["max_workers"]), page)


class SettleTextTests(unittest.TestCase):
    ONCE_MORE = "The job planned again and captures its baseline once more."
    TAKEN = ("The job planned again; the capture that follows takes the baseline the job has for the new plan where it "
             "would read the same of that plan, with no check run, and captures once more otherwise.")

    def events(self, record, **more):
        told = []
        with patch.object(freeze.ex, "_event", lambda job_dir, phase, message, **options: told.append(
                (options.get("event_codes"), message))):
            freeze._say_settled(Path("/nonexistent"), record, **more)
        return dict((codes[0], message) for codes, message in told)

    def test_the_event_of_what_was_kept_says_what_the_capture_after_it_does(self):
        kept = {"capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test", "group": "no_valid_test",
                "files": ["extra.py"]}
        gone = {"capability": "other", "reason": "no_valid_test", "group": "no_valid_test", "files": ["other.py"],
                "tokens": 7, "paths": ["other.py"]}
        record = {"policy": "drop", "carried": [kept], "dropped": [], "selected_tokens": 100, "unverified_tokens": 10}
        # A job that does not widen captures; one that does, and left nothing out, takes the baseline it has
        # where it can; with something left out every job captures (the mainline asks with force).
        self.assertTrue(self.events(record)["untested_capabilities_carried_in_freeze"].endswith(self.ONCE_MORE))
        self.assertTrue(self.events(record, wide=True)["untested_capabilities_carried_in_freeze"].endswith(self.TAKEN))
        both = self.events({**record, "dropped": [gone]}, wide=True)
        self.assertTrue(both["untested_capabilities_carried_in_freeze"].endswith(self.ONCE_MORE))
        self.assertIn("and captures its baseline once more.", both["untested_capabilities_dropped"])

    def test_the_tool_and_the_pages_say_the_same(self):
        self.assertIn("The job plans again, and capture_baseline (force) then captures the baseline of that plan; in "
                      "parallel mode with widen, after a settle that left nothing out, capture_baseline without force "
                      "takes the baseline the job has for that plan where a capture would read the same of it, and runs "
                      "no check for it.",
                      " ".join(TOOLS["settle_untested"].summary.split()))
        page = said(RUN / "SKILL.md")
        self.assertIn("captures its baseline once more, which takes as long as its last capture did; a job in parallel "
                      "mode whose settle left no capability out runs no check for it where a capture would read the same "
                      "of the new plan (the capture's result says `rebound`), and captures otherwise.", page)
        self.assertIn("After the first two the job plans again and captures its baseline once more (in parallel mode, "
                      "where it left nothing out, it takes the baseline it has for the new plan where a capture would "
                      "read the same of it, `rebound`, and runs no check).", page)
        events = said(RUN / "references" / "events-and-results.md")
        self.assertIn("(a job in parallel mode that left nothing out takes the baseline it has for the new plan instead, "
                      "where a capture would read the same of that plan: no check runs, and the capture's result says "
                      "`rebound`)", events)
        checks = said(RUN / "references" / "owner-checks.md")
        self.assertIn("plans again and captures once more (in parallel mode, where it left nothing out, it takes the "
                      "baseline it has for the new plan where a capture would read the same of it, and no check runs).",
                      checks)


class DocumentTests(unittest.TestCase):
    """The numbers the documents state of the mode, written from the code's constants."""

    def test_the_documents_say_the_modes_numbers_as_the_code_has_them(self):
        from nanolize import job_tools, leaf_test_design, scopes
        from nanolize.strategies import advice, controller
        tools, rewrite = said(ROOT / "docs" / "job-tools.md"), said(ROOT / "docs" / "graph-rewrite.md")
        seven = leaf_test_design.TRIAL_REPETITIONS
        self.assertEqual((seven, 2 ** (seven - 1), DEFAULT_POLICY["repetitions"]), (7, 64, 3))
        self.assertIn("(the policy's `repetitions`, %d runs by default; a round's trial in a job in parallel mode with "
                      "`widen` runs a light file seven times where the policy says fewer)" % DEFAULT_POLICY["repetitions"],
                      rewrite)
        self.assertIn("(under the six of seven runs, one time in 64)", rewrite)
        from nanolize import performance
        self.assertEqual(performance.SCOPES[0], "declared")  # "which is the default"
        self.assertIn("(each light file seven times; a round's benchmark files wait for its last designer and are timed "
                      "together then where the job measures what the project declares, which is the default, and wherever "
                      "the timing runs on this machine)", tools)
        self.assertIn("under scope `leaves` and where a compute node takes the batches, the files of the leaves whose "
                      "designers have ended are timed in a batch of their own while the others still write; where the "
                      "timing runs on the job's own machine, also from the first timing on that a node left to the job's "
                      "process, and under scope `declared` wherever it runs, the round's files wait for its last session "
                      "and are timed together", rewrite)
        # How a first implementation is written, with the mode and without.
        mode = controller.PARALLEL
        self.assertEqual((mode["max_agents"], mode["layers"], job_tools.LAYERS["max_agents"], scopes.NEAR, advice.GROUP,
                          scopes.MAX_TOKENS), (8, False, 4, 1.15, 20, 72_000))
        self.assertIn("`max_agents`, %d and from 2 to 8" % mode["max_agents"], tools)
        self.assertIn("`layers`, false: with true the mainline writes a first implementation by dependency layer, as "
                      "without the mode, and not in the one group or two that end sooner (see Advice)", tools)
        # The entry skill names the mode's settings, the one that keeps the layers among them.
        self.assertEqual(sorted(set(mode) - {"enabled"}), ["layers", "max_agents", "speculation", "widen"])
        self.assertIn("The option switches the mode on with its defaults; its other settings are the owner's, in "
                      "`controller_policy` (`max_agents`, `speculation`, `widen`, and `layers`, with which those scopes "
                      "are written layer by layer as without the mode).", said(ROOT / "skills" / "nanolize" / "SKILL.md"))
        self.assertIn("a layer of two or more scopes is one split, which runs without the mode for this alone, at most "
                      "%d sessions at a time" % job_tools.LAYERS["max_agents"], tools)
        self.assertIn("for one layer of a first implementation (`workspaces._layer_call`; four authors at a time, "
                      "`job_tools.LAYERS`)", tools)
        self.assertIn("all scopes in one group, or in two where two take at most %d%% longer by the estimate of "
                      "`scopes.ways`, taken before its minutes are rounded (the first layers, then the others; of a plan "
                      "of two layers the layers themselves;" % round(100 * (scopes.NEAR - 1)), tools)
        self.assertIn("than the mainline's groups take (one a group, or one for every %d scopes of a larger group; without "
                      "the mode, than the layers take)" % advice.GROUP, tools)
        for page in (tools, rewrite):
            self.assertIn("72,000 tokens", page)
        # The same in the READMEs, in both languages.
        self.assertIn("the advised steps write a first implementation of several scopes in one group, or in two where "
                      "that takes little longer (a controller job without the mode writes it layer by layer), and repair "
                      "failures in several scopes at once", said(ROOT / "docs/manual.md"))
        self.assertIn("建议的步骤把首次实现的各个 scope 放在一组里同时写（分成两组只多花一点时间时分两组；不开并行模式的 controller "
                      "任务按 scope 的依赖层逐层写）", said(ROOT / "docs/manual.zh-CN.md"))

    def test_the_documents_and_the_tool_say_the_third_result_of_a_capture(self):
        described = " ".join(TOOLS["capture_baseline"].summary.split())
        self.assertIn("(reused: no check runs). A saved one that is the baseline of the plan before a settle is captured "
                      "again, or, in parallel mode with widen, taken for the settled plan where a capture would read the "
                      "same of it (rebound: no check runs for it; where the selection removes source the scope "
                      "baseline of the settled plan is still made). force captures regardless.", described)
        tools = said(ROOT / "docs" / "job-tools.md")
        for sentence in (
                "a saved one of the plan before a settle is captured again or, in parallel mode with `widen`, taken for the "
                "settled plan where a capture would read the same of it (`rebound`, no check runs)",
                "(`rebound: true` beside `reused: true` and `executed_checks: 0`; a new `baseline` artifact whose record "
                "says `rebound_from`; no check runs)",
                "(result `rebound`, no check of the baseline runs; a settle that left a capability out, or after which a "
                "capture would read something else of the plan, is captured as before; where the selection removes source "
                "the scope baseline of the settled plan is made either way)",
                "and after the one that follows `settle_untested`, also where that one ran no check and took the baseline "
                "the job had (`rebound`): the retained checks then still run once in the tree of the settled plan"):
            self.assertIn(sentence, tools)
        for page, sentence in (
                ("docs/manual.md", "a job in parallel mode whose settle left no capability out takes the baseline it has for the "
                                   "new plan where a capture would read the same of it, and runs no check for it)"),
                ("docs/manual.md", "`capture_baseline` reuses a saved original baseline of the job's plan while nothing it "
                                   "observed changed (`force` captures again; one saved for the plan before a settle is "
                                   "captured again or, in parallel mode, taken for the settled plan where a capture would "
                                   "read the same of it)."),
                ("docs/manual.zh-CN.md", "并行模式的 job 如果这次处理没有去掉任何功能，而且重新采集读到的内容会和已有的基线一样，就直接沿用已有的基线，不再为此运行检查）"),
                ("docs/manual.zh-CN.md", "复用已保存的、属于任务当前计划的原始基线（`force` 则重新采集；为处理之前的计划保存的基线会重新采集，"
                                         "并行模式下如果重新采集读到的内容会一样，则直接沿用）。")):
            self.assertIn(sentence, said(ROOT / page))



class MemoryAdviceTests(unittest.TestCase):
    """What the pages tell the owner of a job that stopped for a batch's memory, held to what a next job asks for.

    The pages said "more memory for a batch, or fewer checks at once (`workers`)". A knockout matrix runs the
    policy's max_workers at once, whatever the workers; and a job that names no memory asks by the most it runs at
    once, so one that runs fewer may ask for less than the batch that was ended had."""

    def setUp(self):
        self.each, self.least, self.most = (check_executor.MEMORY_PER_CHECK_MB, check_executor.DEFAULT_MEMORY_MB,
                                            check_executor.MEMORY_PER_CHECK_MB * check_executor.MEMORY_CHECKS)
        self.assertEqual((self.each, self.least, self.most), (4096, 32768, 65536))

    def job(self, executor, policy, mode=True):
        strategy = {"name": "controller", **({"parallel": {"enabled": True, "widen": True}} if mode else {})}
        return check_executor.SlurmExecutor({"job_dir": str(ROOT), "check_executor": {"kind": "auto", **executor},
                                             "check_validation": policy, "strategy": strategy})

    def memory(self, executor, policy, mode=True):
        job = self.job(executor, policy, mode)
        asked = {job._memory(request) for request in (
            {"function": "probe"}, BASELINE, OTHER, {"function": "knockouts", "arguments": {"policy": policy}})}
        self.assertEqual(len(asked), 1, asked)  # one number for every batch of the job
        return asked.pop()

    def test_fewer_checks_at_once_ask_for_less_memory_unless_the_owner_names_it(self):
        wide = {"max_workers": 16}
        self.assertEqual(self.memory({"workers": 16}, wide), self.most)
        # The workers alone lowered: the matrix still knocks sixteen out at once, and the memory stays.
        self.assertEqual(self.memory({"workers": 4}, wide), self.most)
        self.assertEqual(self.job({"workers": 4}, wide)._checks_at_once(
            {"function": "knockouts", "arguments": {"policy": wide}}), 16)
        # Both lowered under the halved number of a batch of sixteen: half the memory, for seven at once.
        self.assertEqual(self.memory({"workers": 7}, {"max_workers": 7}), self.least)
        self.assertLess(self.least // 7, self.most // 8)
        self.assertEqual(self.memory({"workers": 7, "memory_mb": self.most}, {"max_workers": 7}), self.most)

    def test_the_owners_processors_raise_no_memory_without_the_mode(self):
        checks = [{"name": "check-%d" % number} for number in range(40)]
        for cpus in (12, 16, 32):
            job = self.job({"cpus": cpus}, dict(DEFAULT_POLICY), mode=False)
            self.assertEqual(job._checks_at_once({"function": "_run_checks",
                                                  "arguments": {"checks": checks, "probe_copies": True}}), cpus)
            self.assertEqual(self.memory({"cpus": cpus}, dict(DEFAULT_POLICY), mode=False), self.least)
        self.assertEqual(self.memory({"cpus": 12}, {"max_workers": 16}), self.each * 12)  # with the mode it follows them

    def test_the_pages_say_what_to_change_and_that_fewer_at_once_need_the_memory_named(self):
        skill = said(RUN / "SKILL.md")
        for sentence in (
                "Without parallel mode a node likewise runs as many of the project's checks at once as it was allocated "
                "where the `check_executor` names `cpus` and no `workers`, and that raises no batch's memory: every "
                "batch still asks for %d MB, whatever N is." % self.least,
                "such a run asks for %d MB for each check it runs at once, the more of its check workers and that "
                "`max_workers`, and %d MB at least.)" % (self.each, self.least),
                "(`\"workers\"` in the `check_executor` where the batch was one of checks, `\"max_workers\"` in "
                "`check_validation` where it was the knockout matrix, as the event `batch_halved_for_memory` says) and "
                "`\"memory_mb\"` at the megabytes the error names, since without it a job asks by the most it runs at "
                "once (step 9), which may then be less.",
                "Where the error says that the batch ran its checks one at a time, it names no such numbers, and only "
                "more memory helps.",
                "and is no reason to move the checks to this machine, where as many of them at once would hold as much: "
                "the job's message offers no such move, and a resume asks for the same memory."):
            self.assertIn(sentence, skill)
        # The sentence that tells an unattended host to move a job's checks here names the option once, as before.
        self.assertEqual(skill.count("checks_local"), 1)
        events = said(RUN / "references" / "events-and-results.md")
        self.assertIn("or fewer checks at once in as much memory (`\"workers\"` there for a batch of checks, "
                      "`\"max_workers\"` in its `check_validation` for the knockouts, and `\"memory_mb\"` at what the "
                      "stopped batch had asked for, since without it a job asks by the most it runs at once).", events)
        tools = said(ROOT / "docs" / "job-tools.md")
        self.assertIn("or fewer checks at once, `check_executor` `workers`, and `check_validation` `max_workers` for the "
                      "knockouts. Fewer at once help only in as much memory: a job that names no `memory_mb` asks by the "
                      "most it runs at once (%d MB a check, %d MB at least), so a next job whose batch had asked for more "
                      "than %d MB names `memory_mb` beside the lower number." % (self.each, self.least, self.least), tools)
        graph = said(ROOT / "docs" / "graph-rewrite.md")
        self.assertIn("or fewer checks at once (`workers`, and the policy's `max_workers` for the knockouts), and a job "
                      "that waits is not offered the move of its checks to this machine. Fewer at once help only in as "
                      "much memory: without `memory_mb` a job asks by the most it runs at once (`memory_mb`, below), so a "
                      "next job whose batch had asked for more than %d names `memory_mb` beside the lower number."
                      % self.least, graph)
        # The job's own words name the three settings, the memory beside the lower number (they are what the pages
        # repeat; before, they said "fewer checks at once" without it, which asks for less memory).
        advice = " ".join(execution._node_cause(check_executor.SlurmExecutor._held_too_much(self.most, None, (16, 8)))[1].split())
        for words in ("more memory for a batch (check_executor memory_mb, more than the %d MB this one had)" % self.most,
                      "a lower check_executor workers where the batch was one of checks, a lower check_validation "
                      "max_workers where it was the knockout matrix, and with either memory_mb %d" % self.most):
            self.assertIn(words, advice)



class LastLookTests(unittest.TestCase):
    """Sentences that the last slices of the code left short in the pages, held to the code they speak of."""

    def test_a_process_id_below_the_first_ones_stays_in_a_scenarios_record(self):
        # The page said it of a sandbox alone; the rule is by the number, whoever gave it.
        from nanolize import scenario_runner
        self.assertEqual(scenario_runner.FIRST_IDS, 300)
        self.assertIn("an id below %d stays as it is: where a sandbox gives the check process ids of its own, the "
                      "runner's are the same small numbers in every run, 2 and 1," % scenario_runner.FIRST_IDS,
                      said(ROOT / "docs" / "graph-rewrite.md"))
        with patch.object(scenario_runner.os, "getpid", return_value=scenario_runner.FIRST_IDS - 1), \
                patch.object(scenario_runner.os, "getppid", return_value=scenario_runner.FIRST_IDS):
            self.assertEqual(scenario_runner.varying_ids(), (str(scenario_runner.FIRST_IDS),))

    def test_a_job_whose_request_sent_once_more_ended_another_way_is_not_moved_and_the_skill_says_so(self):
        # After the scheduler ended a batch for its memory, the request that is sent once more may end another
        # way (the queue, its time). The job is still one that memory stopped: no setting moves its checks to
        # this machine, and the skill's advice for such an end named a setting that does.
        error = check_executor.CheckExecutorUnavailable("the batch ran out of its time", cause=check_executor.RAN_OUT)
        self.assertFalse(check_executor.for_memory(error))
        error.after_memory = {"memory_mb": 65536, "at_once": 16, "fewer": 8}
        self.assertTrue(check_executor.for_memory(error))
        skill = said(RUN / "SKILL.md")
        for sentence in (
                "or without `\"kind\": \"slurm\"` (which does not help where the error also says that memory had ended "
                "the batch before: no setting moves such a job to this machine), and do not ask the scheduler anything "
                "first.",
                "Where the error says that the request that was sent once more ended another way, only the first of the "
                "two numbers was seen to hold too much: fewer than that one is what the error asks for, and what ended "
                "that request has to be out of the way as well",
                "Where the event names another end first (the queue, the node, the batch's time) and says that the "
                "scheduler had ended that batch for its memory before, resume as for that end, and after its third "
                "pause do not move such a job's checks to this machine either"):
            self.assertIn(sentence, skill)
        self.assertEqual(skill.count("checks_local"), 1)  # the one sentence that moves a job's checks, as before

    def test_the_capture_tool_says_how_often_a_designed_file_is_asked_for_its_time(self):
        # "captured once more ..., once" was the number of captures; a file that waits for its time makes one more.
        described = " ".join(TOOLS["capture_baseline"].summary.split())
        self.assertIn("those files alone go and the baseline is captured once more with the others, once; a file that "
                      "only ran out of its time stays, the baseline is captured once more with it (captured_for_time "
                      "counts it), and it goes where it does not pass there either, with one capture more.", described)
        self.assertIn("that is asked once; only a file that waited for its time can still go in that capture, with one "
                      "capture more", said(RUN / "references" / "events-and-results.md"))


if __name__ == "__main__":
    unittest.main()
