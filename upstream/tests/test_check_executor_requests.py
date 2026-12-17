# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a batch asks the scheduler for, and a job that is bound to a compute node.

- Time. A batch asked for the most its checks may take, usually the four-hour cap, which waits in
  a queue where a request of half an hour starts at once. Once a baseline measured the job's
  checks, a batch asks by that measurement, and one the scheduler ends for that time is sent once
  more for its bound: an estimate never stops a job.
- CPUs. A batch asked for one CPU while the knockout matrix runs four leaves at once. A matrix,
  and the checks of the baseline it follows, ask for the pool's CPUs, and on the node the pool
  is as large as the allocation.
- Bound. The main job of a pair never goes on without its node, and never moves its checks to
  this machine: a trial of its test design that could not run there is raised, not a design
  that stopped. A single job is as it was, whatever its setting.

Every scheduler here is the fake of tests/test_check_executor.py.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as fakes
import test_regressions_freeze as frozen
from nanolize import check_executor, execution, pair, verification
from nanolize import leaf_test_validity as validity
from nanolize.check_executor import CheckExecutorUnavailable, SlurmExecutor
from nanolize.job_tools import freeze, invoke
from nanolize.leaf_test_validity import validate_policy
from nanolize.strategies import advice


def slow(name, timeout=600):
    return {**fakes.passing(name), "timeout": timeout}


class Recording(fakes.Scheduler):
    """The fake scheduler, which also keeps what each batch's request said (``sent``)."""

    def __init__(self, **faults):
        super().__init__(**faults)
        self.sent = []

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text()))
        return super().__call__(argv)

    def asked(self, option):
        return [next(part for part in argv if part.startswith(option + "=")).split("=", 1)[1] for argv in self.ran("sbatch")]


class Stays(fakes.Scheduler):
    """A scheduler in whose queue every batch stays: none starts. It keeps what each batch's request said (``sent``)."""

    def __init__(self):
        super().__init__()
        self.sent, self.states = [], {}

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.calls.append(argv)
            self.sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text()))
            self.states[str(4710 + len(self.ran("sbatch")))] = "PENDING\n"
            return str(4710 + len(self.ran("sbatch"))) + ";cluster\n"
        if argv[0] == "scancel":
            self.states.pop(argv[-1], None)
        if argv[0] == "squeue":
            return next((state for job, state in self.states.items() if "--jobs=" + job in argv), "")
        return super().__call__(argv)


class ShortOnce(Recording):
    """A scheduler that ends its first batch for its time, without a result, and runs every later one."""

    def __call__(self, argv):
        first = argv[0] == "sbatch" and not self.ran("sbatch")
        value = super().__call__(argv)
        if first:
            (Path(argv[-1]).parent / "result.json").unlink(missing_ok=True)
            self.short = value.split(";")[0]
        if argv[0] == "squeue" and "--jobs=" + getattr(self, "short", "none") in argv:
            return "TIMEOUT\n"
        return value


class TimeTests(fakes.NodeTests):
    def checks(self):
        return [slow("a"), slow("b"), slow("c"), slow("d")]

    def batch(self, scheduler, seconds=4 * 4 * 600, **more):
        return self.executor(scheduler).call("_run_checks", seconds, root=str(self.root), checks=self.checks(),
                                             inputs={}, blocked=[], parallel=[], **more)

    def test_a_batch_whose_checks_a_baseline_measured_asks_for_their_time_and_not_for_its_bound(self):
        self.resolve()
        scheduler = Recording()
        self.batch(scheduler)  # nothing measured yet: the most the four checks may take, four times each
        self.assertEqual(scheduler.asked("--time"), ["165"])
        # A baseline of the job observed them: six seconds each. Before: 165 minutes all the same.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": 6.0} for name in "abcd"])
        self.batch(scheduler)
        self.assertEqual(scheduler.asked("--time")[1:], ["14"])  # twice 96 s, and ten minutes
        # A check that took longer than it may counts with its limit. One the baseline did not measure counts
        # with what the job's own batches showed of it (c and d ran above, in a blink), and at least with ten
        # seconds. Before: with its limit, so three of the four at 600 s asked for the bound's 165 minutes.
        check_executor.remember(self.config, [{"name": "a", "duration_seconds": 6.0}, {"name": "b", "duration_seconds": 9000},
                                              {"name": "c", "duration_seconds": "long"}, {"name": 7}])
        self.batch(scheduler)
        self.assertEqual(scheduler.asked("--time")[2:], ["94"])  # four runs of 6 + 600 + 10 + 10 s: twice that and ten
        # The limits a candidate's checks run under are the ones counted.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": 60.0} for name in "abcd"])
        self.batch(scheduler, seconds=4 * 190, timeouts={name: 190 for name in "abcd"})
        self.assertEqual(scheduler.asked("--time")[3:], ["18"])  # 240 s of 760: twice that and ten, where the bound asks 18
        # An owner's time_minutes decides alone. A job whose newest baseline measured nothing still knows what its
        # batches took: ten seconds each at least, four runs of the four.
        self.config["check_executor"] = {"kind": "auto", "time_minutes": 45, "keep_alive": 0}
        self.batch(scheduler)
        check_executor.remember(self.config, [])
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0}
        self.batch(scheduler)
        self.assertEqual(scheduler.asked("--time")[4:], ["45", "16"])
        # What a job measured is its own, and a job that timed nothing asks for the most, as before.
        other = {**self.config, "job_dir": str(self.base / "other")}
        check_executor.remember(self.config, [{"name": "a", "duration_seconds": 1.0}])
        self.assertIsNone(SlurmExecutor(other)._expected("_run_checks", 600, {"checks": self.checks()}))
        self.assertIsNone(self.executor(scheduler)._expected("run_each", 600, {"checks": self.checks()}))

    def test_a_baseline_asks_for_the_time_of_copies_only_where_its_checks_can_run_in_them(self):
        # A baseline's checks may be settled in private copies before any of them runs in the tree, so its batch
        # asks for the time of both: six times its checks' limits where it asked for four, with three repetitions.
        # It asked so whatever the node: also in a job whose node runs one check at a time (the default), where
        # nothing is ever settled in a copy. (The trial of designed files asked for four too while it settled
        # nothing in a copy; its files now run in copies first, and it asks as a baseline does.)
        # The request is what waits in the queue, and what an allocation that waits must have left to take it.
        self.resolve()
        checks, asked, told, sent = [slow("a", 30), slow("b", 50)], [], [], SlurmExecutor.call

        def seconds(setting=None, node=None, **batch):
            """What verification._run_checks bounds the batch with under the job's ``setting``. With ``node`` (a
            scheduler) the batch runs there, and where each check's result was observed is returned beside it."""
            def call(executor, function, seconds, **arguments):
                asked.append(seconds)
                told.append(arguments)
                return sent(executor, function, seconds, **arguments) if node else []

            self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, **(setting or {})}
            with check_executor.active(self.config), patch.object(SlurmExecutor, "call", call), \
                    patch.object(check_executor, "_command", node or fakes.unreachable), \
                    patch.object(check_executor, "POLL_SECONDS", 0.05):
                results = verification._run_checks(self.root, checks, {}, **batch)
            return (asked[-1], [item.get("ran_in") for item in results]) if node else asked[-1]

        def before(repeat_output=False, repeat_light=None, probe_copies=False):
            """What such a batch asked for before a baseline settled anything in copies."""
            runs = max(2 if repeat_output else 1, repeat_light[0] if repeat_light else 1) + (1 if probe_copies else 0)
            return runs * (30 + 50)

        baseline = {"repeat_output": True, "repeat_light": (3, 60), "probe_copies": True}
        self.assertEqual(before(**baseline), 4 * 80)
        # One check at a time on the node: the default, an owner's one worker (whatever the CPUs), one CPU.
        for setting in ({}, {"workers": 1}, {"workers": 1, "cpus": 16}, {"cpus": 1}):
            self.assertEqual(seconds(setting, **baseline), before(**baseline), setting)  # before: 6 * 80
        # More than one: an owner's workers, the CPUs asked for where no workers are named (the node then runs
        # as many checks at once as it was given CPUs), and what parallel mode widens the workers to.
        with patch.object(check_executor, "cpu_quota", return_value=4):
            widened = execution._wide_executor(check_executor.normalize({"kind": "auto"}))
        self.assertEqual(widened["workers"], 4)
        for setting in ({"workers": 3}, {"cpus": 4}, {"workers": 2, "cpus": 1}, widened):
            self.assertEqual(seconds(setting, **baseline), (3 + 3) * 80, setting)
            # The trial of designed files asks for other seeds: each file runs in a copy with its repeats, as
            # often as in the tree, and what its copy does not settle runs in the tree. The time of both.
            self.assertEqual(seconds(setting, **baseline, vary=True), (3 + 3) * 80, setting)
        # A baseline whose candidates run in another tree asks its output checks whether they depend on the
        # tree, and one that printed something else in its copy is asked again: once more in the tree, and
        # with several workers once more in a copy, alone. The time of those runs too.
        self.assertEqual((seconds({}, **baseline, elsewhere=True), seconds({"workers": 3}, **baseline, elsewhere=True)),
                         ((4 + 1) * 80, (6 + 2) * 80))
        # Where a candidate is compared goes with the batch as text (the node makes its copies at paths as long
        # as that tree's): the same time, and no other batch names it.
        self.assertEqual((seconds({}, **baseline, elsewhere=Path("/jobs/1/worktree")), told[-1]["elsewhere"]),
                         ((4 + 1) * 80, "/jobs/1/worktree"))
        seconds({}, **baseline, elsewhere=True)
        self.assertIs(told[-1]["elsewhere"], True)
        seconds({}, **baseline)
        self.assertNotIn("elsewhere", told[-1])
        # A check runs twice in a copy at least, also where the tree repeats nothing but an output check.
        plain = {"repeat_output": True, "probe_copies": True}
        self.assertEqual((seconds({}, **plain), seconds({"workers": 3}, **plain)), (before(**plain), (2 + 2) * 80))
        # A candidate's batch is no baseline's: it asks for one run of each check under any setting.
        self.assertEqual((seconds({}), seconds({"workers": 3})), (80, 80))
        # And the node does what the time is asked for: with three workers it settles the two checks in copies.
        self.assertEqual(seconds({}, node=fakes.Scheduler(), **baseline), (4 * 80, [None, None]))
        self.assertEqual(seconds({"workers": 3}, node=fakes.Scheduler(), **baseline), (6 * 80, ["copy", "copy"]))

    def fresh(self, count=6):
        """Checks the job never ran (freshly designed tests), and the most a trial of them may take: four runs each."""
        checks = [slow("designed-" + str(number)) for number in range(count)]
        return checks, 4 * sum(check["timeout"] for check in checks)

    def trial(self, scheduler, checks, bound):
        """One batch of ``checks``: the minutes it asked the scheduler for, and what it tells an allocation that waits."""
        self.executor(scheduler).call("_run_checks", bound, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[])
        return scheduler.asked("--time")[-1], scheduler.sent[-1]["needs_seconds"]

    def test_checks_the_job_never_timed_are_expected_to_take_what_its_timed_checks_typically_took(self):
        # A trial of freshly designed tests is a batch of checks no baseline measured. Each counted with its
        # timeout: 41 of them claimed 98,400 s, the batch asked for the four-hour cap, and every allocation that
        # waited for the job's next batch refused it. The batch really ran five minutes.
        self.resolve()
        scheduler = Recording()
        checks, bound = self.fresh()
        self.assertEqual(bound, 14400)
        # The job's baseline measured its other checks at 20, 30 and 400 s: typically 30 s. Four runs of six.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": seconds}
                                              for name, seconds in (("x", 20.0), ("y", 30.0), ("z", 400.0))])
        executor = self.executor(scheduler)
        self.assertEqual(executor._expected("_run_checks", bound, {"checks": checks}), 4 * 6 * 30.0)
        # Never more than the check may take, and the limits of this run are the ones that count.
        short = [slow("designed-0"), slow("designed-1", timeout=12)]
        self.assertEqual(executor._expected("_run_checks", 4 * 612, {"checks": short}), 4 * (30.0 + 12))
        self.assertEqual(executor._expected("_run_checks", 4 * 40, {"checks": short, "timeouts": {"designed-0": 28}}),
                         4 * (28 + 12))
        # A check the baseline measured counts with its own time, as it did.
        self.assertEqual(executor._expected("_run_checks", 4 * 1200, {"checks": [slow("x"), slow("designed-0")]}),
                         4 * (20.0 + 30.0))
        # Where the job's checks are quick (2, 3 and 40 s: typically 3 s), a check never timed counts with ten
        # seconds all the same. Four runs of six checks: 240 s, and the batch asks for twice that and ten minutes.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": seconds}
                                              for name, seconds in (("x", 2.0), ("y", 3.0), ("z", 40.0))])
        self.assertEqual(self.trial(scheduler, checks, bound), ("18", 18 * 60))  # before: ("240", 14400)

    def test_a_job_without_a_baseline_expects_by_what_its_batches_took(self):
        # A job whose first design is tried has no baseline that measured anything, or one of other checks.
        # What it knows then is what its batches on nodes took: the first asks for the most, as before, and
        # the next one by the first. Before: every batch of such a job asked for the most.
        self.resolve()
        scheduler = Recording()
        self.assertEqual(self.trial(scheduler, self.checks(), 4 * 4 * 600), ("165", 9600))
        checks, bound = self.fresh()
        self.assertEqual(self.trial(scheduler, checks, bound), ("18", 18 * 60))
        # What a batch showed of a check is that check's own expectation the next time, ten seconds at least.
        # Only where it passed: a check that failed as it started says nothing of how long it takes.
        check_executor._timed(self.job, [{"name": "designed-0", "duration_seconds": 50.0, "status": "passed"}, {"name": 3},
                                         {"name": "designed-1", "duration_seconds": -1, "status": "passed"},
                                         {"name": "designed-2", "duration_seconds": 0.2, "status": "failed"},
                                         {"name": "designed-3", "duration_seconds": 600.0, "status": "timed_out"}])
        self.assertEqual(self.executor(scheduler)._expected("_run_checks", bound, {"checks": checks}), 4 * (50.0 + 5 * 10))
        # A baseline's measurement of a check stands over a batch's.
        check_executor.remember(self.config, [{"name": "designed-0", "duration_seconds": 7.0}])
        self.assertEqual(self.executor(scheduler)._expected("_run_checks", bound, {"checks": checks}), 4 * (7.0 + 5 * 10))

    def test_a_worker_that_resumes_the_job_knows_what_its_batches_took(self):
        # What the job's batches took was kept in the worker's process alone. A job that pauses and is resumed
        # has a new worker, whose first batch may be the trial of a design: it claimed the timeouts' sum again,
        # where no allocation waits any more and the request goes into the queue.
        self.resolve()
        scheduler = Recording()
        self.trial(scheduler, self.checks(), 4 * 4 * 600)  # the batch the first worker ran
        checks, bound = self.fresh()
        launch = ("import json, sys; sys.path.insert(0, sys.argv[1]); from nanolize import check_executor; "
                  "executor = check_executor.SlurmExecutor(json.loads(sys.argv[2])); "
                  "print(json.dumps(executor._expected('_run_checks', float(sys.argv[3]), {'checks': json.loads(sys.argv[4])})))")
        asked = subprocess.run([sys.executable, "-B", "-c", launch, str(Path(check_executor.__file__).parents[1]),
                                json.dumps(self.config), str(bound), json.dumps(checks)],
                               capture_output=True, text=True, check=True, env={**os.environ, check_executor.ENVIRONMENT: "local"})
        self.assertEqual(json.loads(asked.stdout), 4 * 6 * 10.0)  # before: null, and so the bound, 14400 s
        # In this process too, once it has forgotten: what is kept with the job is read when it is asked for.
        with check_executor._LOCK:
            check_executor._TIMED.pop(str(self.job))
        self.assertEqual(self.trial(scheduler, checks, bound), ("18", 18 * 60))
        # What is kept is the newest pass of each check, and what cannot be read as that counts for nothing.
        kept = json.loads((self.job / check_executor.TIMES).read_text())
        self.assertEqual(sorted(kept), ["a", "b", "c", "d"] + ["designed-" + str(number) for number in range(6)])
        (self.job / check_executor.TIMES).write_text(json.dumps({"a": 5.0, "b": "long", "c": -1, "d": True, "e": [2]}))
        with check_executor._LOCK:
            check_executor._TIMED.pop(str(self.job))
        self.assertEqual(check_executor._times(self.job), {"a": 5.0})
        (self.job / check_executor.TIMES).write_text("not a record")
        with check_executor._LOCK:
            check_executor._TIMED.pop(str(self.job))
        self.assertEqual(check_executor._times(self.job), {})

    def forgotten(self, content):
        """The job's kept times hold ``content``, and this process has not read them yet."""
        (self.job / check_executor.TIMES).write_text(content)
        with check_executor._LOCK:
            check_executor._TIMED.pop(str(self.job), None)

    def test_whatever_the_kept_times_hold_the_batch_is_sent(self):
        # What a job keeps of its batches' times is read before a batch asks for its time. Two contents raised
        # out of that reading, and so out of the batch: an integer that no float holds (OverflowError) and JSON
        # nested deeper than it can be read (RecursionError). No write that was cut short leaves either, but the
        # file is in a directory its owner may edit, and it is there to save time, not to stop a job.
        self.resolve()
        self.forgotten(json.dumps({"a": 10 ** 400, "b": 4.0}))
        scheduler = Recording()
        self.assertEqual([item["status"] for item in self.batch(scheduler)], ["passed"] * 4)  # before: OverflowError
        self.assertEqual(scheduler.asked("--time"), ["16"])  # by what can be read of it: b's four seconds
        self.forgotten("[" * 100000 + "]" * 100000)
        scheduler = Recording()
        self.assertEqual([item["status"] for item in self.batch(scheduler)], ["passed"] * 4)  # before: RecursionError
        self.assertEqual(scheduler.asked("--time"), ["165"])  # nothing is known: the most, as for a job that timed nothing
        # The batch's answer then writes a record that can be read.
        self.assertEqual(sorted(json.loads((self.job / check_executor.TIMES).read_text())), ["a", "b", "c", "d"])
        # A baseline's results and a batch's answer are read the same way.
        check_executor.remember(self.config, [{"name": "a", "duration_seconds": 10 ** 400}, {"name": "b", "duration_seconds": 2}])
        self.assertEqual(check_executor._MEASURED[str(self.job)], {"b": 2.0})

    def test_times_that_cannot_be_put_in_their_place_leave_nothing_beside_them(self):
        # The record is written whole: into a file beside it, which then takes its place. Where that last step
        # fails (here a directory has the record's name) the batch answers all the same, as it should, and every
        # answer left the file it had written: one more in the job's directory for each batch of the job.
        self.resolve()
        (self.job / check_executor.TIMES).mkdir()
        for _ in range(2):
            self.assertEqual([item["status"] for item in self.batch(Recording())], ["passed"] * 4)
        self.assertEqual([path.name for path in self.job.iterdir() if path.name.startswith(check_executor.TIMES)],
                         [check_executor.TIMES])  # before: and two check-times.json.<hex>.tmp

    def test_what_a_run_spends_outside_its_command_counts_in_the_time_a_batch_asks_for(self):
        # Field report (the issue's run of facebook/react, job c60dd8da): its nodes had no sandbox program, so
        # the install was copied into each check's tree and removed after the run, 450 to 560 s for every check.
        # The trial of one designed test, whose command may take a minute, asked for six minutes, "ran past
        # its time on the node" and was not sent again: it had asked for the most its checks may take. No
        # check's limit holds that time, so no batch's bound did.
        self.resolve()
        scheduler = Recording()
        designed = [slow("designed-0", timeout=60)]
        self.assertEqual(self.trial(scheduler, designed, 60), ("6", 60))  # nothing measured: as it was
        self.forget_staging()  # what that run itself showed (hundredths of a second) is not what this is about
        # The baseline measured the job's two checks: commands of seconds, and eight minutes around each.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": 5.0, "staging_seconds": 480.0}
                                              for name in ("x", "y")])
        executor = self.executor(scheduler)
        # A check never run costs what the job's checks typically cost: it is where they run, not what they are.
        self.assertEqual(executor._staging("_run_checks", 60, {"checks": designed}), 480.0)
        # Once for every time the batch may run the check: its bound is the checks' limits that many times.
        self.assertEqual(executor._staging("_run_checks", 4 * 60, {"checks": designed}), 4 * 480.0)
        self.assertEqual(executor._staging("_run_checks", 4 * 30, {"checks": designed, "timeouts": {"designed-0": 30}}), 4 * 480.0)
        self.assertEqual(self.trial(scheduler, designed, 60), ("14", 540))  # nine minutes and five; before: ("6", 60)
        self.forget_staging()
        # The owner's delivery checks are bounded by their limits too; a batch whose bound is a budget is not
        # touched (the matrix, a measurement), and a caller that says what its batch takes has counted it.
        self.assertEqual(executor._staging("run_each", 60, {"checks": [slow("x", 60)]}), 480.0)
        self.assertEqual([executor._staging(function, 60, {"checks": [slow("x", 60)]}) for function in ("knockouts", "measure")],
                         [0.0, 0.0])
        executor.call("run_each", 60, root=str(self.root), checks=[slow("x", 60)], stop=None)
        executor.call("run_each", 7200, measured=60, root=str(self.root), checks=[slow("x", 60)], stop=None)
        self.assertEqual(scheduler.asked("--time")[2:], ["14", "12"])  # 540 s and five minutes (before: "6"); as it was

    def test_the_newest_run_on_a_node_says_what_a_check_spends_outside_its_command_and_one_run_counts_within_bounds(self):
        self.resolve()
        executor = self.executor(Recording())
        six = [slow(name) for name in "abcdef"]
        # Review of the commit before this one: the baseline met the first lend on a cold node, twenty minutes for
        # one check, and every later run took two seconds. The baseline's value stood over the newer ones, so a
        # batch of the six checks, four runs each, asked for 176 minutes where it had asked for 14.
        check_executor.remember(self.config, [{"name": name, "duration_seconds": 5.0, "staging_seconds": 1200.0 if name == "a" else 2.0}
                                              for name in "abcdef"])
        # One run counts with fifteen minutes at most, and with nothing under ten seconds.
        self.assertEqual(executor._staging("_run_checks", 4 * 3600, {"checks": six}), 4 * 900.0)
        check_executor._timed(self.job, [{"name": "a", "duration_seconds": 5.0, "staging_seconds": 2.0, "status": "passed"}])
        self.assertEqual(executor._staging("_run_checks", 4 * 3600, {"checks": six}), 0.0)  # what the place showed last
        # Only a run that passed says anything, and a baseline's measurement holds until a node shows another.
        check_executor.remember(self.config, [{"name": "a", "duration_seconds": 5.0, "staging_seconds": 100.0},
                                              {"name": "b", "duration_seconds": 5.0, "staging_seconds": 300.0},
                                              {"name": "c", "duration_seconds": 5.0, "staging_seconds": "long"}])
        self.forget_staging()
        check_executor._timed(self.job, [{"name": "a", "duration_seconds": 1.0, "staging_seconds": 40.0, "status": "passed"},
                                         {"name": "b", "duration_seconds": 1.0, "staging_seconds": 9.0, "status": "failed"}])
        three = [slow("a", 60), slow("b", 60), slow("designed-0", 60)]
        self.assertEqual(executor._staging("_run_checks", 180, {"checks": three}), 40.0 + 300.0 + 170.0)  # the median of 40 and 300
        # What the job's batches showed is kept with the job, for the worker that resumes it.
        self.assertEqual(json.loads((self.job / check_executor.STAGING).read_text()), {"a": 40.0})
        with check_executor._LOCK:
            check_executor._STAGING.pop(str(self.job))
            check_executor._STAGED.pop(str(self.job))
        self.assertEqual(executor._staging("_run_checks", 180, {"checks": three}), 3 * 40.0)
        # Every result holds such a time, tenths of a second where nothing is lent: a job whose checks are lent
        # nothing asks for what it asked. Before, 200 checks at 0.4 s raised a batch from 37 to 48 minutes.
        many = [slow("m" + str(number), 60) for number in range(200)]
        check_executor.remember(self.config, [{"name": check["name"], "duration_seconds": 1.0, "staging_seconds": 0.4}
                                              for check in many])
        self.forget_staging()
        self.assertEqual(executor._staging("_run_checks", 4 * 200 * 60, {"checks": many}), 0.0)
        check_executor.remember(self.config, [{"name": check["name"], "duration_seconds": 1.0, "staging_seconds": 10.0}
                                              for check in many])
        self.assertEqual(executor._staging("_run_checks", 4 * 200 * 60, {"checks": many}), 4 * 200 * 10.0)
        # A record that was damaged says nothing: two values of 1e308 made a batch's time infinite and the batch
        # raised OverflowError, and 1e9 claimed a time no allocation has. What no batch can have run is no
        # measurement, and the check counts with what the others typically spent.
        check_executor.remember(self.config, [])
        for content, expected in (('{"a": 1e308, "b": 1e308}', 0.0), ('{"a": 1e9, "b": 20.0}', 3 * 20.0),
                                  ('{"a": 14401, "b": 14400}', 3 * 900.0), ("not a record", 0.0), ('{"a": -5, "b": "x"}', 0.0)):
            with self.subTest(content=content):
                (self.job / check_executor.STAGING).write_text(content)
                with check_executor._LOCK:
                    check_executor._STAGING.pop(str(self.job), None)
                self.assertEqual(executor._staging("_run_checks", 180, {"checks": three}), expected)
        (self.job / check_executor.STAGING).write_text('{"designed-0": 1e308, "a": 1e308}')
        with check_executor._LOCK:
            check_executor._STAGING.pop(str(self.job), None)
        self.assertEqual(self.trial(Recording(), [slow("designed-0", 60)], 60), ("6", 60))  # the batch is sent, as it asked

    def forget_staging(self):
        """Nothing is kept of what the job's batches spent outside their checks' commands."""
        (self.job / check_executor.STAGING).unlink(missing_ok=True)
        with check_executor._LOCK:
            check_executor._STAGING.pop(str(self.job), None)

    def test_an_expectation_that_holds_staging_and_fell_short_is_sent_once_more_for_a_most_that_holds_it_too(self):
        self.resolve()
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0, "staging_seconds": 30.0}])
        scheduler = ShortOnce()
        checks, bound = self.fresh(2)
        value = self.executor(scheduler).call("_run_checks", bound, root=str(self.root), checks=checks, inputs={},
                                              blocked=[], parallel=[])
        self.assertEqual([item["status"] for item in value], ["passed"] * 2)
        # Four runs of two checks: 80 s of commands by expectation and 240 s around them, twice that and ten
        # minutes. Then the most: 4800 s of limits and the same 240 s, and five minutes. Before: "13" and "85".
        self.assertEqual(scheduler.asked("--time"), ["21", "89"])

    def test_an_expectation_of_checks_never_timed_that_fell_short_is_sent_once_more_for_the_most(self):
        # The checks' own timeouts stay what ends each of them. A batch the scheduler ends for the time it asked
        # by this expectation is sent again for its bound, like every batch that asked by a measurement.
        self.resolve()
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0}])
        scheduler = ShortOnce()
        checks, bound = self.fresh()
        value = self.executor(scheduler).call("_run_checks", bound, root=str(self.root), checks=checks, inputs={},
                                              blocked=[], parallel=[])
        self.assertEqual([item["status"] for item in value], ["passed"] * 6)
        self.assertEqual(scheduler.asked("--time"), ["18", "240"])  # before: one request of 240, and no second

    def test_every_request_names_its_memory_the_matrix_and_a_batch_that_is_sent_again_too(self):
        # A request that names no memory is given the partition's default (184 GB where this was met) and waits
        # for it. The probe and a batch of checks were held to that; so is everything else that is submitted.
        self.resolve()
        scheduler = ShortOnce()  # its first batch ends for its time: the batch is sent again, for the most
        executor = self.executor(scheduler)
        executor.call("run_each", 7200, measured=60, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        with self.assertRaises(CheckExecutorUnavailable):  # a matrix of no plan answers nothing: its request is what counts
            executor.call("knockouts", 600, measured=30, again=False, root=str(self.root), plan={}, checks={}, results={},
                          inputs={}, snapshot={}, policy={"max_workers": 2}, budget=0)
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "memory_mb": 2048}
        self.batch(scheduler)
        self.assertEqual([request["function"] for request in scheduler.sent], ["run_each", "run_each", "knockouts", "_run_checks"])
        self.assertEqual(scheduler.asked("--mem"), ["32768M", "32768M", "32768M", "2048M"])

    def test_a_caller_that_knows_what_its_batch_takes_says_so(self):
        self.resolve()
        scheduler = Recording()
        executor = self.executor(scheduler)
        executor.call("run_each", 7200, measured=120, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        executor.call("run_each", 7200, measured=10 ** 6, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        executor.call("run_each", 7200, measured=0, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        self.assertEqual(scheduler.asked("--time"), ["14", "125", "10"])  # never more than the bound asks
        self.assertEqual((executor.batch_seconds(7200), executor.batch_seconds(7200, 120)), (125 * 60, 14 * 60))

    def test_an_estimate_that_fell_short_is_sent_once_more_for_the_most_the_batch_may_take(self):
        self.resolve()
        scheduler = ShortOnce()
        value = self.executor(scheduler).call("run_each", 7200, measured=60, root=str(self.root),
                                              checks=[fakes.passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.assertEqual(scheduler.asked("--time"), ["12", "125"])
        # A batch that had asked for its bound stops the job with that said, as before.
        with self.assertRaisesRegex(CheckExecutorUnavailable, r"ran out of the 125 minutes it asked for"):
            self.executor(ShortOnce()).call("run_each", 7200, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        # So does one whose measurement asked for no less than its bound, and one whose owner set the time.
        scheduler = ShortOnce()
        with self.assertRaisesRegex(CheckExecutorUnavailable, r"ran out of the 15 minutes"):
            self.executor(scheduler).call("run_each", 600, measured=10 ** 6, root=str(self.root),
                                          checks=[fakes.passing("a")], stop=None)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)
        self.config["check_executor"] = {"kind": "auto", "time_minutes": 30, "keep_alive": 0}
        scheduler = ShortOnce()
        with self.assertRaisesRegex(CheckExecutorUnavailable, r"ran out of the 30 minutes"):
            self.executor(scheduler).call("run_each", 7200, measured=60, root=str(self.root),
                                          checks=[fakes.passing("a")], stop=None)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)

    def test_any_other_end_of_a_measured_batch_is_not_sent_again(self):
        self.resolve()
        scheduler = Recording(lose_result=True, ended="FAILED\n")
        with self.assertRaisesRegex(CheckExecutorUnavailable, "the node wrote no result"):
            self.executor(scheduler).call("run_each", 7200, measured=60, root=str(self.root),
                                          checks=[fakes.passing("a")], stop=None)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)


class CpuTests(fakes.NodeTests):
    def setUp(self):
        super().setUp()
        self.config["check_validation"] = validate_policy({"max_workers": 4})
        self.resolve()

    def batch(self, scheduler, **more):
        return self.executor(scheduler).call("_run_checks", 60, root=str(self.root), checks=[fakes.passing("a")],
                                             inputs={}, blocked=[], parallel=[], **more)

    def test_the_checks_of_a_validated_baseline_and_its_matrix_ask_for_the_knockout_pools_cpus(self):
        scheduler = Recording()
        self.batch(scheduler)  # a comparison's checks: one CPU, as before
        self.batch(scheduler, repeat_light=[2, 60])  # a baseline with leaf test validation: its matrix follows
        with self.assertRaises(CheckExecutorUnavailable):  # the fake node cannot run a matrix of nothing: the request counts
            self.executor(scheduler).call("knockouts", 600, root=str(self.root), policy={"max_workers": 3})
        self.assertEqual(scheduler.asked("--cpus-per-task"), ["1", "4", "3"])
        # The checks still run one at a time: the CPUs are the pool's (before: one CPU, on which four leaves ran at once).
        self.assertEqual([request["workers"] for request in scheduler.sent], [1, 1, 1])
        # The owner's word decides alone: cpus for the allocation (the node then counts them for its checks), workers
        # for the checks.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "cpus": 2}
        self.batch(scheduler, repeat_light=[2, 60])
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 6}
        self.batch(scheduler, repeat_light=[2, 60])
        self.batch(scheduler)
        self.assertEqual(scheduler.asked("--cpus-per-task")[3:], ["2", "6", "6"])
        self.assertEqual([request["workers"] for request in scheduler.sent[3:]], [None, 6, 6])
        # A job that validates no leaf test has no pool.
        del self.config["check_validation"]
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0}
        self.batch(scheduler, repeat_light=[2, 60])
        self.assertEqual(scheduler.asked("--cpus-per-task")[6:], ["1"])

    def test_on_the_node_the_pool_is_as_large_as_the_allocation_and_no_larger_than_the_policy(self):
        policy = validate_policy({"max_workers": 4})
        for allocated, pool in ((1, 1), (2, 2), (4, 4), (16, 4)):
            with self.subTest(allocated=allocated), patch.object(check_executor, "cpu_quota", return_value=allocated), \
                    patch.object(validity, "_knockouts_here", return_value={}) as matrix:
                validity.knockouts(str(self.root), {}, {}, {}, {}, {}, policy, 60)
            self.assertEqual(matrix.call_args.args[6]["max_workers"], pool)
        self.assertEqual(policy["max_workers"], 4)  # the caller's policy is as it was


class ServedCpuTests(fakes.ServingTests):
    def test_an_allocation_that_stays_serves_a_batch_only_when_it_has_the_cpus_the_batch_asks_for(self):
        self.config["check_validation"] = validate_policy({"max_workers": 4})

        def batch(**more):
            return SlurmExecutor(self.config, command=self.scheduler).call(
                "_run_checks", 10, root=str(self.root), checks=[fakes.passing("a")], inputs={}, blocked=[], parallel=[],
                **more)
        batch()  # one CPU: an allocation for a comparison's checks
        batch(repeat_light=[2, 60])  # four: the first allocation does not serve it
        batch(repeat_light=[2, 60])  # the second does, and it serves a batch that needs fewer too
        batch()
        self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        self.assertEqual([json.loads((folder / "job.json").read_text())["cpus"] for folder in self.folders()].count(4), 1)


class MemoryTests(unittest.TestCase):
    """The memory a job's batches ask for follows the checks it is set to run at once. Before: 32 GB for
    every batch, which a job in parallel mode asked for sixteen checks at once as it had for eight."""
    setUp, resolve, executor = fakes.NodeTests.setUp, fakes.NodeTests.resolve, fakes.NodeTests.executor
    WIDE = {"name": "controller", "parallel": {"enabled": True, "widen": True}}

    def batch(self, scheduler, **more):
        return self.executor(scheduler).call("_run_checks", 60, root=str(self.root), checks=[fakes.passing("a")],
                                             inputs={}, blocked=[], parallel=[], **more)

    def asked(self, policy=None, matrix=None, strategy=None, **settings):
        """What a comparison's batch, a validated baseline's and (``matrix``: its policy) a knockout matrix
        ask for of memory, in megabytes, in a job of the check_executor ``settings``, the leaf test
        ``policy`` and the ``strategy``."""
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, **settings}
        for key, value in (("check_validation", validate_policy(policy) if policy else None), ("strategy", strategy)):
            self.config.pop(key, None)
            if value:
                self.config[key] = value
        scheduler = Recording()
        self.batch(scheduler)
        self.batch(scheduler, repeat_light=[2, 60])
        if matrix:
            with self.assertRaises(CheckExecutorUnavailable):  # the fake node runs no matrix of nothing: the request counts
                self.executor(scheduler).call("knockouts", 600, root=str(self.root), policy=matrix)
        return [int(value[:-1]) for value in scheduler.asked("--mem")]

    def test_a_job_asks_for_four_gigabytes_for_each_check_it_runs_at_once_for_32_at_least_and_64_at_most(self):
        self.resolve()
        self.assertEqual((check_executor.DEFAULT_MEMORY_MB, check_executor.MEMORY_PER_CHECK_MB, check_executor.MEMORY_CHECKS),
                         (32768, 4096, 16))
        # Up to eight at once: as it was, for every batch.
        self.assertEqual(self.asked(), [32768, 32768])
        self.assertEqual(self.asked(policy={"max_workers": 4}, matrix={"max_workers": 3}), [32768, 32768, 32768])
        self.assertEqual(self.asked(workers=8, policy={"max_workers": 8}, matrix={"max_workers": 8}), [32768] * 3)
        # From the ninth on, 4 GB each: what a job in parallel mode is configured with asks for 64 GB.
        self.assertEqual(self.asked(workers=9), [36864, 36864])
        wide = execution._wide_executor(check_executor.normalize({"kind": "auto", "keep_alive": 0}))
        self.assertEqual(wide["workers"], min(check_executor.cpu_quota(), 16))
        self.assertEqual(self.asked(workers=16, policy=execution.WIDENED, matrix=execution.WIDENED), [65536] * 3)
        # And no further: the default follows the checks at once up to what that mode sets. Review M1: with an
        # owner's 45 to 64 workers the request was more than a node of the partition has, and the scheduler
        # refused what it had started at once with 32 GB. Whoever sets more by hand names the memory too.
        self.assertEqual((check_executor.MEMORY_CHECKS, check_executor.MEMORY_CHECKS),
                         (execution.WIDE_CHECK_WORKERS, execution.WIDENED["max_workers"]))
        self.assertEqual(self.asked(workers=17), [65536, 65536])
        self.assertEqual(self.asked(workers=64, policy={"max_workers": 16}, matrix={"max_workers": 16}), [65536] * 3)
        self.assertEqual(self.asked(workers=64, memory_mb=131072), [131072, 131072])

    def test_every_batch_of_a_job_asks_for_what_its_widest_batch_runs_at_once(self):
        self.resolve()
        # A pool of sixteen beside checks that run one at a time: every batch, a comparison's too. Review W2:
        # a comparison had half the memory of the baseline it is held to.
        self.assertEqual(self.asked(policy={"max_workers": 16}, matrix={"max_workers": 16}), [65536, 65536, 65536])
        self.assertEqual(self.asked(workers=2, policy={"max_workers": 12}, matrix={"max_workers": 12}), [49152] * 3)
        # On the owner's four CPUs the matrix knocks out four at once (matrix_pool): nothing more is asked.
        self.assertEqual(self.asked(cpus=4, policy={"max_workers": 16}, matrix={"max_workers": 16}), [32768] * 3)
        self.assertEqual(self.asked(cpus=4, workers=16), [65536, 65536])  # sixteen at once, on four CPUs
        # The owner's cpus alone ask for what they did in a job without the mode: they are a build's processors too.
        self.assertEqual(self.asked(cpus=16), [32768, 32768])
        self.assertEqual(self.asked(cpus=16, strategy={"name": "controller"}), [32768, 32768])
        self.assertEqual(self.asked(cpus=16, strategy={"name": "controller", "parallel": {"enabled": True, "widen": False}}),
                         [32768, 32768])
        # In a job that widens they are the checks at once: its workers stay unset beside them, and a node
        # then runs as many as it was allocated.
        self.assertEqual(self.asked(cpus=16, strategy=self.WIDE), [65536, 65536])
        self.assertEqual(self.asked(cpus=12, strategy=self.WIDE), [49152, 49152])
        self.assertEqual(self.asked(cpus=8, strategy=self.WIDE, policy={"max_workers": 16}, matrix={"max_workers": 16}),
                         [32768] * 3)
        self.assertEqual(self.asked(cpus=64, strategy=self.WIDE), [65536, 65536])
        self.assertEqual(self.asked(cpus=16, workers=4, strategy=self.WIDE), [32768, 32768])  # the owner's workers decide
        # A matrix that is given a policy of its own asks by that where it is more than the job's.
        self.assertEqual(self.asked(matrix={"max_workers": 16}), [32768, 32768, 65536])

    def test_the_other_batches_of_a_job_ask_for_the_same(self):
        # Review W5: no test noticed that the owner's delivery checks, a measurement, and the items and rounds
        # of a trial follow the job's number as its checks do.
        self.resolve()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 12}
        scheduler, plain = Recording(), fakes.passing("a")
        for function, seconds, arguments in (
                ("run_each", 30, {"root": str(self.root), "checks": [plain], "stop": None}),
                ("measure", 60, {"files": [{"cpus": 2}]}),
                ("trial_items", 30, {"root": str(self.root), "checks": [plain], "limit": 30}),
                ("edition_rounds", 30, {"root": str(self.root)})):
            try:
                self.executor(scheduler).call(function, seconds, **arguments)
            except Exception:  # the fake node runs no measurement or trial of nothing: the request counts
                pass
        self.assertEqual([request["function"] for request in scheduler.sent], ["run_each", "measure", "trial_items", "edition_rounds"])
        self.assertEqual(scheduler.asked("--mem"), ["49152M"] * 4)

    def test_the_owners_memory_is_asked_for_as_it_is_whatever_the_job_runs_at_once(self):
        self.resolve()
        self.assertEqual(self.asked(workers=16, memory_mb=2048, policy={"max_workers": 16}, matrix={"max_workers": 16}),
                         [2048] * 3)
        self.assertEqual(self.asked(workers=2, memory_mb=131072), [131072, 131072])

    def test_the_probe_asks_for_what_the_jobs_largest_batch_will_ask_and_the_job_says_what_a_batch_asked_for(self):
        # Review W1: the probe asked by the workers and the baseline by the pool, so a job that knocks out
        # sixteen at once beside four check workers sent a probe of 32 GB and a baseline of 64: a site that
        # gives the one and not the other took the probe and refused the baseline.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 4}
        self.config["check_validation"] = validate_policy({"max_workers": 16})
        scheduler = Recording()
        self.batch(scheduler, repeat_light=[2, 60])
        self.assertEqual([request.get("function") for request in scheduler.sent][-1], "_run_checks")
        self.assertEqual(len(scheduler.ran("sbatch")), 2)  # the probe, which goes where the batches will go
        self.assertEqual(scheduler.asked("--mem"), ["65536M", "65536M"])
        self.assertEqual(scheduler.asked("--cpus-per-task"), ["4", "16"])
        said = []
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts))):
            self.batch(Queued(polls=5))
        self.assertEqual([(state, facts["cpus"], facts["memory_mb"]) for state, facts in said if state == "queued"],
                         [("queued", 4, 65536)])


class ServedMemoryTests(unittest.TestCase):
    setUp, folders = fakes.ServingTests.setUp, fakes.ServingTests.folders

    def test_an_allocation_that_stays_serves_a_batch_only_when_it_has_the_memory_the_batch_asks_for(self):
        # Every batch of a job asks for one memory, so this meets a batch only where a setting changed under
        # the process (here: the owner's memory) or a matrix came with a policy of its own; the rule holds all
        # the same, as it does for CPUs.
        def batch(memory):
            self.config["check_executor"] = {**self.config["check_executor"], "memory_mb": memory}
            return SlurmExecutor(self.config, command=self.scheduler).call(
                "_run_checks", 10, root=str(self.root), checks=[fakes.passing("a")], inputs={}, blocked=[], parallel=[])
        batch(32768)
        batch(65536)  # the first allocation does not serve it
        batch(65536)  # the second does, and it serves a batch that needs less too
        batch(32768)
        asked = [next(part for part in argv if part.startswith("--mem=")) for argv in self.scheduler.ran("sbatch")]
        self.assertEqual(asked, ["--mem=32768M", "--mem=65536M"])
        records = [json.loads((folder / "job.json").read_text()) for folder in self.folders()]
        self.assertEqual(sorted(record["memory_mb"] for record in records), [32768, 65536])


class MemoryAdviceTests(unittest.TestCase):
    """What a job whose batch the scheduler ended for its memory tells its owner to give the next job, held to
    what such a job then asks for. Before: "more memory for a batch (memory_mb), or fewer checks at once (workers,
    and max_workers for the knockouts)". A job that names no memory asks by the most it runs at once, so fewer at
    once alone asks for less memory than the batch that was ended had."""

    def job(self, policy, **executor):
        return SlurmExecutor({"job_dir": "/nonexistent", "check_executor": {"kind": "slurm", **executor},
                              "check_validation": policy, "strategy": {"name": "controller", "parallel": {"enabled": True, "widen": True}}},
                             command=fakes.unreachable)

    def test_fewer_at_once_is_advised_in_as_much_memory_and_the_words_name_it(self):
        # The mode's sixteen at once in 65536 MB, sent once more with eight in as much, ended both times.
        ended = SlurmExecutor._held_too_much(65536, "a" * 32, (16, 8))
        self.assertEqual(self.job({"max_workers": 16}, workers=16)._memory(), 65536)
        self.assertEqual(execution._memory_advice(ended),
                         "Give the next job more memory for a batch (check_executor memory_mb, more than the 65536 MB this "
                         "one had), or fewer checks at once than the 8 the batch ran last in as much memory: a lower "
                         "check_executor workers where the batch was one of checks, a lower check_validation max_workers "
                         "where it was the knockout matrix, and with either memory_mb 65536, since a job that names no "
                         "memory asks by the most it runs at once, which may then be less than this batch had.")
        # Why the memory is named: seven at once without it ask for half the memory, less for each check than
        # the batch of eight had; with it, for as much.
        fewer = self.job({"max_workers": 7}, workers=7)
        self.assertEqual((fewer._memory(), fewer._memory() // 7 < 65536 // 8), (32768, True))
        self.assertEqual(self.job({"max_workers": 7}, workers=7, memory_mb=65536)._memory(), 65536)
        # The two numbers are apart: the workers alone lowered leave the matrix its sixteen, and the other way round.
        only = self.job({"max_workers": 16}, workers=7, memory_mb=65536)
        self.assertEqual((only._checks_at_once({"function": "knockouts", "arguments": {"policy": {"max_workers": 16}}}),
                          only._checks_at_once({"function": "_run_checks", "arguments": {
                              "checks": [{"name": "check-%d" % number} for number in range(40)], "probe_copies": True}})), (16, 7))

    def test_a_batch_that_ran_one_at_a_time_has_no_number_to_lower_and_an_error_without_numbers_names_none(self):
        alone = SlurmExecutor._held_too_much(32768, "a" * 32, (1,))
        self.assertEqual(execution._memory_advice(alone),
                         "The batch ran its checks one at a time, so only more memory for a batch (check_executor "
                         "memory_mb, more than the 32768 MB this one had) helps a next job.")
        plain = CheckExecutorUnavailable("the scheduler ended the batch for its memory", cause=check_executor.OUT_OF_MEMORY)
        self.assertEqual(execution._memory_advice(plain),
                         "Give the next job more memory for a batch (check_executor memory_mb), or fewer checks at once in as "
                         "much memory: a lower check_executor workers where the batch was one of checks, a lower "
                         "check_validation max_workers where it was the knockout matrix, and with either memory_mb at the "
                         "megabytes this batch had, since a job that names no memory asks by the most it runs at once, which "
                         "may then be less than this batch had.")
        # Both places that tell the owner say it: a job that waits, and one that failed in its freeze.
        for error in (SlurmExecutor._held_too_much(65536, "a" * 32, (16, 8)), alone, plain):
            self.assertEqual(execution._node_cause(error)[1],
                             "A resume asks for the same memory and may end the same way. " + execution._memory_advice(error))
            error.kept = check_executor.HELD_TOO_MUCH
            self.assertTrue(execution._lost_in_freeze(error, {"check_executor": {"kind": "auto"}}, check_executor).endswith(
                "A new job with the same settings asks for the same memory and ends the same way. " + execution._memory_advice(error)))


class AfterMemoryTests(unittest.TestCase):
    """What a job says where the scheduler ended a batch for its memory and the request that was sent once more
    with half the checks at once ended another way. Before: only what became of the second request, as of any
    batch, with the advice of that end alone and, in the freeze, a move of the job's checks to this machine."""
    BEFORE = ("the scheduler had ended that batch for its memory before (its processes held more than the 65536 MB it "
              "had asked for with 16 checks at once), and this was the request the job sent once more with half of them "
              "at once (8) and the same memory")
    AGAIN = "sends the batch with 16 checks at once again, and once more with 8 where the scheduler ends it for its memory again"
    ADVICE = ("Give the next job more memory for a batch (check_executor memory_mb, more than the 65536 MB this one had), "
              "or fewer checks at once than the 16 the batch ran when the scheduler ended it, in as much memory: a lower "
              "check_executor workers where the batch was one of checks, a lower check_validation max_workers where it "
              "was the knockout matrix, and with either memory_mb 65536, since a job that names no memory asks by the "
              "most it runs at once, which may then be less than this batch had.")

    @staticmethod
    def late(error):
        error.after_memory = {"memory_mb": 65536, "at_once": 16, "fewer": 8}
        return error

    def test_a_job_that_waits_is_told_the_end_of_that_request_and_what_memory_had_done_before(self):
        error = self.late(CheckExecutorUnavailable("the batch did not start within 12000 s in the queue",
                                                   cause=check_executor.QUEUE_LIMIT))
        self.assertEqual(execution._after_memory(error), (self.BEFORE, self.AGAIN))
        # The number to lower is the one the scheduler ended: what half of them hold was not seen.
        self.assertEqual(execution._memory_advice(error), self.ADVICE)
        self.assertEqual(execution._node_cause(error), (
            "a batch of the job's checks did not start within the time it may wait in the scheduler's queue (the owner's "
            "queue_timeout for the job's first batch, ten times that for a later one); " + self.BEFORE,
            "Resume the job once the scheduler runs batches again. A resume " + self.AGAIN + ". " + self.ADVICE,
            "nothing that batch ran is kept"))  # the first request ran, though this one never started
        # An error that names no cause, and one whose megabytes this process did not know.
        plain = CheckExecutorUnavailable("the batch could not be written")
        plain.after_memory = {"memory_mb": None, "at_once": 4, "fewer": 2}
        happened, advice, became = execution._node_cause(plain)
        self.assertEqual((happened, became), (
            "a batch of the job's checks could not be run; the scheduler had ended that batch for its memory before (its "
            "processes held more than what it had asked for with 4 checks at once), and this was the request the job sent "
            "once more with half of them at once (2) and the same memory", "nothing that batch ran is kept"))
        self.assertTrue(advice.startswith(
            "Resume the job once the scheduler can run it again. A resume sends the batch with 4 checks at once again, and "
            "once more with 2 where the scheduler ends it for its memory again. Give the next job more memory for a batch "
            "(check_executor memory_mb), or fewer checks at once than the 4 the batch ran when the scheduler ended it, in "
            "as much memory: "), advice)
        # Any other error keeps no such thing, and its words are what they were.
        for other in (CheckExecutorUnavailable("the node wrote no result", cause=check_executor.NO_RESULT),
                      SlurmExecutor._held_too_much(65536, "a" * 32, (16, 8))):
            self.assertIsNone(execution._after_memory(other))
        self.assertEqual(execution._node_cause(CheckExecutorUnavailable("the node wrote no result",
                                                                        cause=check_executor.NO_RESULT))[1:],
                         ("Resume the job once the cause is gone; the batch's log in the job's check-batches folder says "
                          "more.", "nothing that batch ran is kept"))

    def test_a_job_that_failed_in_its_freeze_is_told_both_and_why_it_was_not_moved(self):
        error = self.late(CheckExecutorUnavailable("the batch did not start within 12000 s in the queue",
                                                   cause=check_executor.QUEUE_LIMIT))
        error.kept = check_executor.HELD_TOO_MUCH
        frozen_ = ("The compute node this job's checks run on could not be used while it was being frozen (%s), and nothing "
                   "continues a job from there. " + self.BEFORE[0].upper() + self.BEFORE[1:] + ". Its checks were not moved "
                   "to this machine: as many of them at once would hold as much memory here, beside the job's own worker. "
                   "%s A new job with the same settings " + self.AGAIN + ". " + self.ADVICE)
        config = {"check_executor": {"kind": "auto"}}
        self.assertEqual(execution._lost_in_freeze(error, config, check_executor), frozen_ % (
            "the batch did not start within 12000 s in the queue", "Start the next job once the scheduler can run a batch."))
        # Where that request ran out of its time, the words for such a batch are not said: they advise the
        # setting under which a job moves its checks here, and this job does not move.
        late = self.late(check_executor._RanOut("the batch ran past its time on the node", 6))
        late.kept = check_executor.HELD_TOO_MUCH
        said = execution._node_lost_in_freeze(late, config)
        self.assertEqual(said, frozen_ % (
            "the batch ran past its time on the node", "That request ran out of the time it had asked for: give the next "
            "job a longer time for a batch as well (check_executor time_minutes).") + execution.AGAIN_FROM_A_REVIEW)
        self.assertNotIn("leave its check_executor at auto", said)
        # A batch that ran out of its time and had not been ended for its memory is told what it was told.
        self.assertIn("or leave its check_executor at auto", execution._node_lost_in_freeze(
            check_executor._RanOut("the batch ran past its time on the node", 6), {"check_executor": {"kind": "slurm"}}))


class DeclaringTests(unittest.TestCase):
    """Which checks a knockout matrix runs, as the executor reads it for the GPUs the matrix asks for."""

    def test_a_matrix_counts_a_check_as_light_by_the_run_its_result_names_for_that(self):
        # The matrix knocks out the checks that passed and were light in the baseline. A result whose first run
        # in its copy was over the limit names the run that says so (verification.WEIGHED); the executor reads
        # what leaf_test_validity reads.
        check = {"name": "render", "argv": ["true"], "gpus": 2}
        executor = SlurmExecutor({"job_dir": "/nonexistent", "check_executor": {"kind": "slurm"}}, command=fakes.unreachable)

        def declaring(result):
            return executor._declaring({"function": "knockouts", "arguments": {
                "checks": {"render": check}, "results": {"render": {"status": "passed", "exit_code": 0, **result}},
                "policy": {"light_seconds": 60}}})
        self.assertEqual(declaring({"duration_seconds": 8.0}), [check])
        self.assertEqual(declaring({"duration_seconds": 70.0}), [])  # heavy: the matrix does not run it
        self.assertEqual(declaring({"duration_seconds": 70.0, "weighed": {"seconds": 8.5, "run": verification.REPEAT_IN_COPY}}), [check])
        self.assertEqual(declaring({"duration_seconds": 70.0, "weighed": {"seconds": 61.0, "run": verification.ALONE_IN_COPY}}), [])
        self.assertEqual(declaring({}), [])  # a result that names no time counts as heavy, as before


class AloneOnNodeTests(unittest.TestCase):
    """A node's worker knows no job. The process that sends it a baseline's batch tells it which checks the
    job saw take longer than the light limit alone, and keeps what its answer says each took alone."""
    setUp, resolve = fakes.NodeTests.setUp, fakes.NodeTests.resolve

    def test_the_batch_names_the_checks_known_to_be_heavy_alone_and_its_answer_is_what_the_job_keeps(self):
        fakes.beside_the_tree(self)  # the check keeps a note of where it ran beside its tree
        self.resolve()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 3}
        scheduler, count = Recording(), self.base / "runs"
        count.mkdir()
        # Over the limit wherever it runs, and it says where it ran.
        slow = fakes.passing("slow", "import pathlib, time, uuid\n"
                                     "pathlib.Path(%r, uuid.uuid4().hex).write_text(str(pathlib.Path.cwd()))\n"
                                     "time.sleep(1.5)\n" % str(count))
        checks = [fakes.passing("a"), fakes.passing("b"), slow]

        def ran():
            """How often the check ran, and how often of that in the tree."""
            where = [Path(path.read_text()) for path in count.iterdir()]
            return len(where), sum(place == self.root for place in where)

        def capture():
            with patch.object(check_executor, "_command", scheduler), patch.object(check_executor, "POLL_SECONDS", 0.05), \
                    check_executor.active(self.config):
                results = verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(2, 1.0),
                                                   probe_copies=True)
            return {item["name"]: item for item in results}
        first = capture()
        # The copy's word that it may run beside others, and the time of one run alone, in a copy with nothing
        # beside it: twice in its copy, once alone, and never in the tree.
        self.assertEqual((first["slow"]["status"], first["slow"].get("ran_in"), first["slow"]["parallel_safe"],
                          first["slow"]["weighed"]["run"], ran()), ("passed", "copy", True, verification.ALONE_IN_COPY, (3, 0)))
        self.assertNotIn("heavy_alone", scheduler.sent[0]["arguments"])  # nothing known: the batch is as it was
        kept = json.loads((self.job / check_executor.ALONE).read_text())
        self.assertEqual((sorted(kept), kept["slow"]["seconds"] > 1.0), (["slow"], True))
        self.assertEqual(kept["slow"]["seconds"], first["slow"]["weighed"]["seconds"])
        second = capture()
        self.assertEqual(scheduler.sent[1]["arguments"]["heavy_alone"], ["slow"])
        self.assertEqual((second["slow"]["status"], second["slow"].get("ran_in"), second["slow"]["parallel_safe"],
                          second["slow"].get("weighed"), ran()), ("passed", "copy", True, None, (5, 0)))  # not timed again
        self.assertEqual(json.loads((self.job / check_executor.ALONE).read_text()), kept)


class HalvedCaptureTests(unittest.TestCase):
    """A capture of a job's freeze whose batch the scheduler ended for its memory: the batch goes out once more
    with half the checks at once, and the job goes on with what that one observed. Where that one gives no answer
    (it is ended for its memory too, or ends another way) the job stops, and it never moves its checks to this
    machine for it."""
    setUp, resolve, state = fakes.NodeTests.setUp, fakes.NodeTests.resolve, fakes.NodeTests.state

    def capture(self, scheduler):
        """A baseline's four checks through the job's freeze (check_executor.in_freeze): the results, what the
        job was told of its batches, and the moves of its checks to this machine."""
        self.resolve()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 4}
        checks = [fakes.passing(name) for name in "abcd"]
        told, moved = [], []

        def observed():
            return verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(2, 60),
                                            probe_copies=True)
        with patch.object(check_executor, "_command", scheduler), patch.object(check_executor, "POLL_SECONDS", 0.05), \
                patch.object(check_executor, "GONE_SECONDS", 2.0), check_executor.active(self.config), \
                check_executor.told(self.config, lambda state, **facts: told.append((state, facts))):
            results = check_executor.in_freeze(self.config, observed, lambda *said: moved.append(said))
        return results, told, moved

    def test_the_baseline_is_what_the_halved_batch_observed_and_the_job_goes_on(self):
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY")
        results, told, moved = self.capture(scheduler)
        # The first batch left no result: what the capture returns is the second one's, every check settled in
        # a copy there, two at a time.
        self.assertEqual([(item["name"], item["status"], item.get("ran_in")) for item in results],
                         [(name, "passed", "copy") for name in "abcd"])
        self.assertEqual([request["workers"] for request in scheduler.sent], [4, 2])
        self.assertEqual(scheduler.asked("--mem"), ["32768M", "32768M"])
        self.assertEqual(told, [("halved", {"function": "_run_checks", "checks": 4, "memory_mb": 32768, "at_once": 4,
                                            "fewer": 2})])
        # The job stays where it was: nothing moved its checks to this machine.
        self.assertEqual((moved, self.state()["kind"]), ([], "slurm"))

    def test_a_batch_ended_for_its_memory_twice_ends_the_capture_and_moves_nothing(self):
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            self.capture(scheduler)
        error = raised.exception
        self.assertEqual((error.cause, error.at_once, error.kept), (check_executor.OUT_OF_MEMORY, (4, 2),
                                                                    check_executor.HELD_TOO_MUCH))
        # Two requests and no third; the job is where it was (each batch's own scheduler job was cancelled when
        # its wait ended, as any batch's is: nothing else was asked of the scheduler for a move).
        self.assertEqual((len(scheduler.ran("sbatch")), self.state()["kind"]), (2, "slurm"))
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "4711"], ["scancel", "4712"]])
        # What the job's owner reads: both numbers, and the two settings.
        said = execution._node_lost_in_freeze(error, self.config)
        for words in ("for its memory, and again when it was sent once more with half the checks at once: its processes "
                      "held more than the 32768 MB it had asked for with 4 checks at once and with 2 (see <path>)",
                      "Its checks were not moved to this machine",
                      "Give the next job more memory for a batch (check_executor memory_mb, more than the 32768 MB this "
                      "one had), or fewer checks at once than the 2 the batch ran last in as much memory: a lower "
                      "check_executor workers where the batch was one of checks, a lower check_validation max_workers "
                      "where it was the knockout matrix, and with either memory_mb 32768, since a job that names no "
                      "memory asks by the most it runs at once, which may then be less than this batch had."):
            self.assertIn(words, said)

    def test_a_batch_ended_for_its_memory_whose_second_request_ends_another_way_moves_nothing_either(self):
        # Before: the second request's own end moved a job under auto like any other, and the capture was made
        # again on this machine, with the job's four checks at once beside its worker.
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "NODE_FAIL")
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            self.capture(scheduler)
        error = raised.exception
        self.assertEqual((error.cause, error.kept, error.after_memory),
                         (check_executor.NO_RESULT, check_executor.HELD_TOO_MUCH,
                          {"memory_mb": 32768, "at_once": 4, "fewer": 2}))
        # Two requests, the job where it was, and nothing kept of a request that did not answer.
        self.assertEqual((len(scheduler.ran("sbatch")), self.state()["kind"], check_executor.FEWER in self.state()),
                         (2, "slurm", False))
        said = execution._node_lost_in_freeze(error, self.config)
        for words in ("could not be used while it was being frozen (the node wrote no result (the batch ended node_fail)",
                      "The scheduler had ended that batch for its memory before (its processes held more than the 32768 MB "
                      "it had asked for with 4 checks at once), and this was the request the job sent once more with half "
                      "of them at once (2) and the same memory. Its checks were not moved to this machine",
                      "A new job with the same settings sends the batch with 4 checks at once again, and once more with 2 "
                      "where the scheduler ends it for its memory again. Give the next job more memory for a batch "
                      "(check_executor memory_mb, more than the 32768 MB this one had), or fewer checks at once than the 4 "
                      "the batch ran when the scheduler ended it, in as much memory"):
            self.assertIn(words, said)

    def later(self, kept):
        """A capture of the freeze of a job under auto whose batch does not start within its time in the queue,
        after an earlier batch of the job left ``kept`` in its state (None: nothing): (the results, the workers
        each request named, how many checks at once each run of the checks on this machine had, the moves)."""
        self.resolve(**({check_executor.FEWER: kept} if kept else {}))
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 4, "queue_timeout": 1}
        checks = [fakes.passing(name) for name in "abcd"]
        here, moved, scheduler, real = [], [], Stays(), verification._run_checks_here

        def ran_here(root, checks, *rest, **options):
            here.append(check_executor.workers())
            return real(root, checks, *rest, **options)

        def observed():
            return verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(2, 60),
                                            probe_copies=True)
        with patch.object(check_executor, "_command", scheduler), patch.object(check_executor, "POLL_SECONDS", 0.05), \
                patch.object(check_executor, "GONE_SECONDS", 2.0), patch.object(verification, "_run_checks_here", ran_here), \
                patch.object(execution, "_event", lambda job, phase, message, **more: moved.append(message)), \
                check_executor.active(self.config):
            results = check_executor.in_freeze(self.config, observed, execution.checks_moved(self.job))
        return results, [request.get("workers") for request in scheduler.sent], here, moved

    def test_a_job_that_keeps_a_halved_number_takes_it_along_when_a_later_batch_makes_it_move(self):
        # Review conc3, W1. An earlier batch of the freeze was ended for its memory with four checks at once and
        # answered with two, and the job keeps that. Its next batch goes out with two and does not start within
        # the time a batch may wait: nothing of THIS batch was ended for memory, so the job under auto moves.
        # Before: the state written here dropped the number, and the capture was made again on this machine
        # with four at once, which the job knew to hold more than a batch's memory on a node.
        results, sent, here, moved = self.later({"checks": 2})
        self.assertEqual((sent, len(moved)), ([2], 1))
        self.assertEqual((self.state()["kind"], self.state()[check_executor.FEWER]), ("local", {"checks": 2}))
        self.assertEqual(here, [2])  # the capture made again here: two at once, and the job goes on
        # The record of the move says so, once.
        self.assertIn("check-executor.json keeps the move (moved_from). No more than 2 of its checks run at once here: a "
                      "batch of the job that the scheduler had ended for its memory answered when it was sent once more "
                      "with that number, which the same file keeps (fewer_at_once).", moved[0])
        self.assertEqual([(item["status"], item.get("ran_in")) for item in results], [("passed", "copy")] * 4)
        # A resume of the job reads the same: no more than two at once on this machine.
        with check_executor.active(self.config):
            self.assertEqual(check_executor.workers(), 2)
        # A job of which no batch was halved moves as it always did: its four at once, and no such key.
        self.setUp()
        results, sent, here, moved = self.later(None)
        self.assertEqual((sent, len(moved), here), ([4], 1, [4]))
        self.assertTrue(moved[0].endswith("check-executor.json keeps the move (moved_from)."), moved[0])  # as it always said
        self.assertEqual((self.state()["kind"], check_executor.FEWER in self.state()), ("local", False))
        self.assertEqual([item["status"] for item in results], ["passed"] * 4)

    def test_the_owners_move_takes_the_kept_numbers_along_and_they_bound_what_runs_here(self):
        # The owner's move of a waiting job lost the number the same way.
        self.resolve(**{check_executor.FEWER: {"checks": 2, "knockouts": 3}})
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 8}
        self.config["check_validation"] = {"max_workers": 16}
        with patch.object(check_executor, "_command", Recording()):
            check_executor.move_local(self.config)
        self.assertEqual((self.state()["kind"], self.state()[check_executor.FEWER]), ("local", {"checks": 2, "knockouts": 3}))
        taken = []

        def matrix(root, plan, checks, results, inputs, snapshot, policy, deadline, prepared=None):
            taken.append(policy["max_workers"])
            return {}
        with check_executor.active(self.config), patch.object(validity, "_knockouts_here", matrix):
            self.assertEqual(check_executor.workers(), 2)  # the setting says eight
            # The matrix on this machine: no more leaves at once than the halved matrix ran; a policy of fewer is as it is.
            for policy in ({"max_workers": 16}, {"max_workers": 2}):
                validity._knockouts_told(self.root, {}, [], [], {}, None, policy, 0.0, 0.0, None, None)
            self.assertEqual(taken, [3, 2])
        # Each number bounds its own kind; one that is no count bounds nothing, and none raises what the job is set to.
        for kept, expected in (({"knockouts": 3}, (8, 3)), ({"checks": 2}, (2, 16)), ({"checks": 0, "knockouts": "3"}, (8, 16)),
                               ({"checks": 12, "knockouts": 32}, (8, 16)), (None, (8, 16))):
            self.resolve(kind="local", **({check_executor.FEWER: kept} if kept else {}))
            with check_executor.active(self.config):
                self.assertEqual((check_executor.workers(), check_executor.pool_here({"max_workers": 16})["max_workers"]), expected)
        # A capture by hand is no job's: nothing is read, and nothing bounds it.
        self.assertEqual(check_executor.pool_here({"max_workers": 16}), {"max_workers": 16})
        # What a job says of its own move where it keeps both numbers.
        said = []
        with patch.object(execution, "_event", lambda job, phase, message, **more: said.append(message)):
            execution.checks_moved(self.job)({"kind": "local", check_executor.FEWER: {"checks": 2, "knockouts": 3}}, "no node")
            execution.checks_moved(self.job)({"kind": "local", check_executor.FEWER: {"checks": "2"}}, "no node")
            execution.checks_moved(self.job)({"kind": "local", check_executor.FEWER: {"checks": 1, "knockouts": 1}}, "no node")
        self.assertIn("No more than 2 of its checks run and no more than 3 leaves are knocked out at once here: a batch", said[0])
        self.assertTrue(said[1].endswith("keeps the move (moved_from)."), said[1])
        # One is one: the event said "no more than 1 leaves are knocked out".
        self.assertIn("No more than 1 of its checks runs and no more than 1 leaf is knocked out at once here: a batch", said[2])

    def test_a_batch_that_ended_for_another_reason_moves_the_job_as_before(self):
        scheduler = fakes.EndedForMemory("NODE_FAIL")
        results, told, moved = self.capture(scheduler)
        # One request, no second one; the job under auto takes this machine and makes the capture again here.
        self.assertEqual((len(scheduler.ran("sbatch")), told, len(moved), self.state()["kind"]), (1, [], 1, "local"))
        self.assertEqual([item["status"] for item in results], ["passed"] * 4)


class ServedTrialTests(unittest.TestCase):
    setUp, folders = fakes.ServingTests.setUp, fakes.ServingTests.folders

    def test_an_allocation_that_waits_takes_a_batch_of_checks_the_job_never_timed(self):
        # The allocation of the job's first batch stays for the next one. The next one held freshly designed
        # tests, each counted with its 600 s: it asked for longer than the allocation lives, was refused, and the
        # job queued again for four hours while the refusing allocation idled on.
        executor = SlurmExecutor(self.config, command=self.scheduler)

        def batch(checks, seconds):
            return executor.call("_run_checks", seconds, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[])
        batch([fakes.passing("a"), fakes.passing("b")], 600)  # nothing timed yet: 15 minutes, 31 for the allocation
        self.assertIn("--time=31", self.scheduler.ran("sbatch")[0])
        designed = [slow("designed-" + str(number)) for number in range(6)]
        value = batch(designed, 4 * 6 * 600)
        self.assertEqual([item["status"] for item in value], ["passed"] * 6)
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)  # before: 2, the second for 240 minutes
        [allocation] = self.folders()
        self.assertEqual(self.scheduler.served(allocation), ["_run_checks", "_run_checks"])  # before: the second refused

    FAST = 300.0  # the executor's clock in these two tests: so many times real time, so that its minutes pass in seconds

    def slower(self, name="designed-0"):
        """A fresh check that takes 3.3 s, which is 16 minutes of the executor's clock: longer than the 12 minutes
        (and two) a batch of it asks for by expectation, and far from its own timeout."""
        return {**fakes.passing(name, "import time; time.sleep(3.3)"), "timeout": 3000}

    def hurried(self):
        return SlurmExecutor(self.config, command=self.scheduler, sleep=time.sleep, clock=lambda: time.monotonic() * self.FAST)

    def test_a_batch_that_asked_by_expectation_runs_on_in_the_allocation_that_took_it(self):
        # An expectation says whether an allocation that waits takes the batch. It was also the time after which
        # this machine gave the batch up: a fresh test slower than expected was ended in an allocation that had
        # hours left, the allocation was cancelled, and the batch queued again for the most it may take. With
        # its timeout as its expectation, as before, the same batch ran there to its end.
        executor = self.hurried()

        def batch(checks, seconds):
            return executor.call("_run_checks", seconds, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[])
        batch([fakes.passing("a"), fakes.passing("b")], 4 * 2 * 600)  # the job's first batch, and its allocation
        self.assertIn("--time=171", self.scheduler.ran("sbatch")[0])
        self.assertEqual([item["status"] for item in batch([self.slower()], 4 * 3000)], ["passed"])
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)  # before: 2, the second for 240 minutes
        self.assertEqual(self.scheduler.ran("scancel"), [])  # before: the allocation was cancelled under the batch
        [allocation] = self.folders()
        self.assertEqual(self.scheduler.served(allocation), ["_run_checks", "_run_checks"])

    def test_a_batch_that_asked_by_expectation_runs_for_what_its_own_allocation_has(self):
        # The same in an allocation of the batch's own: it asked the scheduler for more than the batch's
        # expectation, so that the next batches fit, and the batch may use that. Only the scheduler ends it.
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0}])
        self.config["check_executor"] = {**self.config["check_executor"], "keep_alive": 3600}
        value = self.hurried().call("_run_checks", 4 * 3000, root=str(self.root), checks=[self.slower()], inputs={},
                                    blocked=[], parallel=[])
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.assertEqual([next(part for part in argv if part.startswith("--time=")) for argv in self.scheduler.ran("sbatch")],
                         ["--time=84"])  # 12 minutes by expectation, twice that and its hour for the allocation; before: a second, 240
        self.assertEqual(self.scheduler.ran("scancel"), [])


class Queued(Recording):
    """A scheduler that keeps each batch in its queue for ``polls`` questions about it, shows it running for
    one, and only then lets its answer be seen. The clock of these tests moves a minute with every question."""

    def __init__(self, polls):
        super().__init__()
        self.polls, self.asked_about = polls, {}

    def __call__(self, argv):
        value = super().__call__(argv)
        if argv[0] == "sbatch":
            answer = Path(argv[-1]).parent / "result.json"
            answer.rename(answer.with_name("result.json.kept"))
            self.asked_about[value.split(";")[0]] = [0, answer]
        if argv[0] == "squeue":
            job = next(part.split("=", 1)[1] for part in argv if part.startswith("--jobs="))
            self.asked_about[job][0] += 1
            if self.asked_about[job][0] <= self.polls:
                return "PENDING\n"
            answer = self.asked_about[job][1]
            if answer.with_name("result.json.kept").exists():
                answer.with_name("result.json.kept").rename(answer)
            return "" if self.gone else "RUNNING\n"  # gone: it ended between two questions, and the scheduler shows it no more
        return value

    gone = False


class Idle(Recording):
    """A scheduler that takes each batch and runs none. ``says``: what it answers when it is asked about a
    job, in order and the last for good; of a job it names nothing for, that it ended for its time."""

    def __init__(self, says=None):
        super().__init__()
        self.says = {job: list(states) for job, states in (says or {}).items()}

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[0] == "sbatch":
            self.sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text()))
            return str(4710 + len(self.ran("sbatch"))) + ";cluster\n"
        if argv[0] == "squeue":
            states = self.says.get(next(part.split("=", 1)[1] for part in argv if part.startswith("--jobs=")), ["TIMEOUT"])
            return (states.pop(0) if len(states) > 1 else states[0]) + "\n"
        return ""


class QueueEventTests(unittest.TestCase):
    """What a job says of a batch in the scheduler's queue. Field report: a batch waited 42 minutes; the job's
    record said "running" in the phase of its test design, with no event for 95 minutes, and its host asked the
    scheduler itself what the job was waiting for."""
    setUp, resolve, executor = fakes.NodeTests.setUp, fakes.NodeTests.resolve, fakes.NodeTests.executor

    def told(self):
        said = []
        teller = check_executor.told(self.config, lambda state, **facts: said.append((state, facts)))
        teller.__enter__()
        self.addCleanup(teller.__exit__, None, None, None)
        return said

    def batch(self, scheduler, count=3):
        checks = [fakes.passing("check-" + str(number)) for number in range(count)]
        return self.executor(scheduler).call("_run_checks", 4 * 30 * count, root=str(self.root), checks=checks, inputs={},
                                             blocked=[], parallel=[])

    def test_a_batch_says_once_that_it_is_queued_once_that_it_waits_long_and_once_that_it_started(self):
        self.resolve()
        said, scheduler = self.told(), Queued(polls=5)
        self.assertEqual([item["status"] for item in self.batch(scheduler)], ["passed"] * 3)
        self.assertEqual([state for state, _ in said], ["queued", "waits", "started"])  # before: nothing, to anyone
        queued, waits, started = (facts for _, facts in said)
        # Which batch, how many checks, what it asked the scheduler for and how long it may wait: said at the
        # first look that finds it still in the queue after QUEUE_GRACE seconds (here the second, a minute in).
        self.assertEqual(check_executor.QUEUE_GRACE, 20)
        self.assertEqual(queued, {"job": "4711", "function": "_run_checks", "checks": 3, "minutes": 11, "cpus": 1,
                                  "memory_mb": 32768, "gpus": 0, "partition": None, "waits": 1200, "queue_timeout": 120,
                                  "waited": 60.0})
        # One notice, when it has waited longer than the owner's queue_timeout: the fourth look, three minutes in.
        self.assertEqual((waits["job"], waits["waited"], waits["waits"], waits["queue_timeout"]), ("4711", 180.0, 1200, 120))
        self.assertEqual((started["job"], started["waited"]), ("4711", 300.0))  # how long it waited
        # The owner's values are the ones said, and a batch that starts within queue_timeout gives no notice.
        del said[:]
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "queue_timeout": 600, "partition": "short",
                                         "cpus": 4, "memory_mb": 2048, "time_minutes": 30}
        self.batch(Queued(polls=5))
        self.assertEqual([state for state, _ in said], ["queued", "started"])
        self.assertEqual({key: said[0][1][key] for key in ("minutes", "cpus", "memory_mb", "partition", "waits", "queue_timeout")},
                         {"minutes": 30, "cpus": 4, "memory_mb": 2048, "partition": "short", "waits": 6000, "queue_timeout": 600})

    def test_the_probe_says_so_too_and_a_batch_that_never_started_says_only_that_it_was_queued(self):
        said, scheduler = self.told(), Queued(polls=2)
        check_executor.resolved(self.config, executor=self.executor(scheduler))
        self.assertEqual([(state, facts["function"], facts["checks"], facts["waits"]) for state, facts in said],
                         [("queued", "probe", 0, 120), ("started", "probe", 0, 120)])
        # A batch whose wait ends in the queue: what the job says then is its stop, as before.
        del said[:]
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            self.batch(Queued(polls=10 ** 6))
        self.assertEqual([state for state, _ in said], ["queued", "waits"])
        # Nothing is said for a job no one listens for, and what is said is that job's alone.
        del said[:]
        other = {**self.config, "job_dir": str(self.base / "other")}
        (self.base / "other").mkdir()
        (self.base / "other" / check_executor.STATE).write_text((self.job / check_executor.STATE).read_text())
        clock = fakes.Clock()
        SlurmExecutor(other, command=Queued(polls=2), sleep=clock.sleep, clock=clock).call(
            "run_each", 30, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        self.assertEqual(said, [])

    def test_a_batch_that_starts_at_once_says_nothing_and_one_that_waited_always_says_that_it_started(self):
        # A queue that starts batches within seconds would fill the job's record: a job whose every batch is a
        # submission of its own (keep_alive 0) wrote two events for each, and the record keeps its newest hundred.
        self.resolve()
        said = self.told()
        self.batch(Recording())  # the fake runs a batch as it is submitted: its answer is there at the first look
        self.batch(Queued(polls=1))  # in the queue at the first look, running at the second
        self.assertEqual(said, [])
        # One that was said to wait says that it started, also when it ended before it was ever seen running.
        scheduler = Queued(polls=2)
        scheduler.gone = True
        self.assertEqual([item["status"] for item in self.batch(scheduler)], ["passed"] * 3)
        self.assertEqual([state for state, _ in said], ["queued", "started"])

    def test_under_a_queue_timeout_shorter_than_the_grace_a_batch_says_at_that_time_that_it_waits(self):
        # The documentation named the grace alone. A batch after the probe may wait ten times queue_timeout, and
        # says when it has waited longer than that value: under a value below the grace it says so then, and
        # that it waits at the same look, never the second without the first.
        self.resolve()
        said, clock = self.told(), fakes.Steady()  # on this clock a look at the scheduler takes its two seconds

        def waited(scheduler, **settings):
            del said[:]
            self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, **settings}
            self.executor(scheduler, clock).call("run_each", 30, root=str(self.root), checks=[fakes.passing("a")], stop=None)
            return [(state, facts["waited"]) for state, facts in said]
        self.assertEqual(waited(Queued(polls=5), queue_timeout=5), [("queued", 6.0), ("waits", 6.0), ("started", 10.0)])
        # Under any longer value the grace decides: twenty seconds in the queue say nothing, twenty-two do.
        self.assertEqual(waited(Queued(polls=11)), [])
        self.assertEqual(waited(Queued(polls=12)), [("queued", 22.0), ("started", 24.0)])

    def test_a_batch_that_is_sent_again_says_why(self):
        # A batch the scheduler ends for the time it asked by an expectation is sent once more, for the most it
        # may take. The job's record showed a second request, for four hours, and no word of why.
        self.resolve()
        said = self.told()
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0}])
        checks = [slow("designed-" + str(number)) for number in range(6)]
        self.executor(ShortOnce()).call("_run_checks", 4 * 6 * 600, root=str(self.root), checks=checks, inputs={},
                                        blocked=[], parallel=[])
        self.assertEqual(said, [("sent_again", {"function": "_run_checks", "checks": 6, "had": 18, "most": 240})])
        # A batch that had asked for the most is not sent again, and says nothing of the kind.
        del said[:]
        with self.assertRaises(CheckExecutorUnavailable):
            self.executor(ShortOnce()).call("run_each", 7200, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        self.assertEqual(said, [])

    def designed(self, scheduler):
        """Send a batch of six designed tests, which is sent again and then ends for its time once more."""
        checks = [slow("designed-" + str(number)) for number in range(6)]
        with self.assertRaisesRegex(CheckExecutorUnavailable, "ran out of the 240 minutes it asked for"):
            self.executor(scheduler).call("_run_checks", 4 * 6 * 600, root=str(self.root), checks=checks, inputs={},
                                          blocked=[], parallel=[])
        return scheduler.asked("--time")

    def test_a_batch_that_is_sent_again_names_the_time_it_was_given_and_not_the_time_it_claimed(self):
        # The event named what the batch had claimed by its expectation. A batch that asked by a guess is not
        # ended at that claim: it runs for what its allocation has. One in an allocation of 41 minutes was said
        # to have run out of 18, and one that a 171-minute allocation had taken, of 12.
        self.resolve()
        said = self.told()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 300}
        # In an allocation of its own that stays, which asks for twice the claim and its five minutes.
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0}])
        self.assertEqual(self.designed(Idle()), ["41", "240"])
        self.assertEqual(said, [("sent_again", {"function": "_run_checks", "checks": 6, "had": 41, "most": 240})])  # before: 18
        # A batch whose checks a baseline all measured is ended at its claim, by this machine, whatever its
        # allocation asked for: that is what it was given.
        del said[:]
        check_executor.remember(self.config, [{"name": "designed-" + str(number), "duration_seconds": 3.0} for number in range(6)])
        checks = [slow("designed-" + str(number)) for number in range(6)]
        scheduler = Idle({"4711": ["RUNNING"], "4712": ["RUNNING"]})
        with self.assertRaisesRegex(CheckExecutorUnavailable, "ran past its time on the node"):
            self.executor(scheduler).call("_run_checks", 4 * 6 * 600, root=str(self.root), checks=checks, inputs={},
                                          blocked=[], parallel=[])
        self.assertEqual(scheduler.asked("--time"), ["31", "240"])
        self.assertEqual(said, [("sent_again", {"function": "_run_checks", "checks": 6, "had": 13, "most": 240})])

    def waiting(self, job="4700"):
        """An allocation of this process that waits for the job's next batch, as its record says."""
        allocation = self.job / check_executor.BATCHES / ("waiting-" + job)
        (allocation / "next").mkdir(parents=True)
        (allocation / "job.json").write_text(json.dumps({
            "name": "nanolize-checks-" + "0" * 32, "serving": True, "pid": os.getpid(), "gpus": 0, "cpus": 1,
            "host": check_executor.socket.gethostname(), "job_id": job}))

    def test_a_batch_that_an_allocation_which_waited_took_names_no_time_it_does_not_know(self):
        # The allocation had run batches before this one: what it had left when its time ended under the batch
        # is not known here, and neither the claim nor the allocation's whole time is what the batch had.
        self.resolve()
        said = self.told()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 300}
        check_executor.remember(self.config, [{"name": "x", "duration_seconds": 3.0}])
        self.waiting()
        scheduler = Idle({"4700": ["RUNNING", "TIMEOUT"]})  # it runs when the batch is handed to it, and then ends for its time
        self.assertEqual(self.designed(scheduler), ["240"])  # the first send went to the allocation that waited
        self.assertEqual(said, [("sent_again", {"function": "_run_checks", "checks": 6, "had": None, "most": 240})])  # before: 18
        # One that this machine gave up there had the most the batch may take, however much the allocation had left.
        del said[:]
        self.waiting("4800")
        self.assertEqual(self.designed(Idle({"4800": ["RUNNING"]})), ["240"])
        self.assertEqual(said, [("sent_again", {"function": "_run_checks", "checks": 6, "had": 240, "most": 240})])

    def test_the_jobs_record_gets_one_event_for_each_in_its_own_phase_and_names_no_path(self):
        record = {"status": "running", "phase": "freezing", "step_progress": {"tool": "design_leaf_tests"}, "events": []}
        execution._save(self.job / "public.json", record)
        tell = execution.batch_events(self.job)
        facts = {"job": "4711", "function": "_run_checks", "checks": 41, "minutes": 65, "cpus": 4, "memory_mb": 32768,
                 "gpus": 0, "partition": "short", "waits": 18000, "queue_timeout": 1800}
        tell("queued", **facts)
        tell("waits", waited=1803.4, **facts)
        tell("started", waited=2521.0, **facts)
        saved = execution._read(self.job / "public.json")
        self.assertEqual((saved["status"], saved["phase"], saved["step_progress"]), ("running", "freezing", record["step_progress"]))
        self.assertEqual([(event["phase"], event["codes"]) for event in saved["events"]],
                         [("freezing", ["batch_queued"]), ("freezing", ["batch_waits_long"]), ("freezing", ["batch_started"])])
        queued, waits, started = (event["message"] for event in saved["events"])
        self.assertEqual(queued, "A batch of 41 checks waits for a compute node as scheduler job 4711. It asked for "
                                 "65 minutes, 4 CPUs and 32768 MB of memory in partition short, and may wait "
                                 "18000 s in the queue.")
        self.assertEqual(waits, "Scheduler job 4711 (a batch of 41 checks) has waited about 1803 s in the queue, longer "
                                "than queue_timeout (1800 s). That is by design: queue_timeout bounds the wait of the "
                                "job's first batch, the probe, and a later batch may wait up to ten times as long; this "
                                "one may wait 18000 s. The job does nothing else meanwhile.")
        # The seconds are what the job saw by asking the scheduler every other second, not the scheduler's own
        # figure, and the event says so: one read "after 4 s in the queue" where the scheduler recorded 3.
        self.assertEqual(started, "Scheduler job 4711 (a batch of 41 checks) was seen started on a compute node about "
                                  "2521 s after it was submitted.")
        # The other batches by what they are, GPUs where the batch asks for them, and no partition where none is named.
        tell("queued", **{**facts, "function": "knockouts", "checks": 1, "gpus": 2, "partition": None})
        tell("queued", **{**facts, "function": "probe", "checks": 0, "waits": 1800})
        tell("started", waited=3.2, **{**facts, "function": "measure", "checks": 0})
        messages = [event["message"] for event in execution._read(self.job / "public.json")["events"][3:]]
        self.assertEqual(messages, [
            "The knockout matrix of 1 check waits for a compute node as scheduler job 4711. It asked for 65 minutes, "
            "4 CPUs, 32768 MB of memory and 2 GPUs, and may wait 18000 s in the queue.",
            "The probe (an empty batch that settles where the job's checks run) waits for a compute node as scheduler "
            "job 4711. It asked for 65 minutes, 4 CPUs and 32768 MB of memory in partition short, and may wait "
            "1800 s in the queue.",
            "Scheduler job 4711 (a performance measurement) was seen started on a compute node about 3 s after it was "
            "submitted."])
        # What the batch was given to run in, which is its allocation's time where it asked by a guess, and no
        # number where the job knows none. Before: the minutes of its claim, whatever it had run in.
        tell("sent_again", function="_run_checks", checks=6, had=41, most=240)
        tell("sent_again", function="_run_checks", checks=6, had=None, most=240)
        again, unknown = execution._read(self.job / "public.json")["events"][-2:]
        why = (" It had asked by what its checks were expected to take, not for the most they may take: it is sent "
               "once more, for the most (240 minutes), and waits in the queue again.")
        self.assertEqual((again["codes"], again["phase"], again["message"]), (
            ["batch_sent_again"], "freezing", "A batch of 6 checks ran out of the 41 minutes it was given to run in." + why))
        self.assertEqual((unknown["codes"], unknown["message"]), (
            ["batch_sent_again"], "A batch of 6 checks ran in a scheduler job that had run earlier batches, and was not "
                                  "done when that job's time was over." + why))
        # A batch that the scheduler ended for its memory and that goes out once more with half the checks at
        # once: an event of its own, so that whoever reads the record sees that the batch ran twice and why.
        tell("halved", function="_run_checks", checks=41, memory_mb=65536, at_once=16, fewer=8)
        tell("halved", function="knockouts", checks=7, memory_mb=None, at_once=3, fewer=1)
        halved, matrix = execution._read(self.job / "public.json")["events"][-2:]
        # What the job keeps where the second request answers is said here, the one time it is said: the later
        # batches of that kind go out with the lower number and tell nothing.
        after = (" Nothing of it is kept. It is sent once more with half of them at once (%d) and the same memory, and "
                 "waits in the queue again. Where that request answers, the job's later %s go out with no more than %d "
                 "at once from the start, and no event says so again. That is the one time for a batch: where that "
                 "request is ended for its memory too, the job stops and says both numbers and what to change (more "
                 "memory for a batch, or fewer checks at once in as much memory).")
        self.assertEqual((halved["codes"], halved["phase"], halved["message"]), (
            ["batch_halved_for_memory"], "freezing",
            "A batch of 41 checks was ended by the scheduler for its memory: its processes held more than the 65536 MB it "
            "had asked for, with 16 checks at once." + after % (8, "batches of checks", 8)))
        self.assertEqual((matrix["codes"], matrix["message"]), (
            ["batch_halved_for_memory"],
            "The knockout matrix of 7 checks was ended by the scheduler for its memory: its processes held more than what "
            "it had asked for, with 3 checks at once." + after % (1, "knockout matrices", 1)))
        # The probe is the first thing a job's worker does, before its record says that it runs: it stays queued.
        execution._save(self.job / "public.json", {"status": "queued", "phase": "queued", "events": []})
        tell("started", waited=15.0, **{**facts, "function": "probe", "checks": 0})
        saved = execution._read(self.job / "public.json")
        self.assertEqual((saved["status"], saved["phase"], [event["codes"] for event in saved["events"]]),
                         ("queued", "queued", [["batch_started"]]))
        # Any other record that does not run is left as it is (a pause, a cancel, the job's end), and one that
        # cannot be read stops no batch.
        execution._save(self.job / "public.json", {**record, "status": "paused", "phase": "paused"})
        tell("started", waited=1.0, **facts)
        self.assertEqual(execution._read(self.job / "public.json")["events"], [])
        (self.job / "public.json").unlink()
        tell("started", waited=1.0, **facts)


class MatrixTimeTests(unittest.TestCase):
    PLAN = {"selection": {"kept": ["app", "core", "extra"]},
            "capabilities": [{"id": "app", "parent": None, "files": []},
                             {"id": "core", "parent": "app", "files": ["core.py"]},
                             {"id": "extra", "parent": "app", "files": ["extra.py"]}],
            "checks": {"retained": [{"name": "one", "capabilities": ["core"]}, {"name": "both", "capabilities": ["core", "extra"]},
                                    {"name": "whole", "capabilities": []}]}}

    @staticmethod
    def took(**seconds):
        """Results of checks that passed in the baseline, each in so many seconds."""
        return {name: {"status": "passed", "exit_code": 0, "duration_seconds": value} for name, value in seconds.items()}

    def test_a_matrix_is_expected_to_take_its_control_its_knockouts_over_the_pool_and_the_confirming_runs_alone(self):
        results = self.took(one=10.0, both=40.0, whole=500.0)
        declared = {"knockout_scope": "declared", "max_workers": 4, "light_seconds": 600}
        # The control runs one and both (whole has no pair). The pairs are one x core, both x core, both x extra:
        # knocked out two leaves at a time (there are two), and each once more alone where that killed it.
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, declared), 50.0 + 90.0 / 2 + 90.0)
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, {**declared, "max_workers": 1}), 50.0 + 90.0 + 90.0)
        # A node that gives fewer CPUs than the policy's pool knocks fewer leaves out at once.
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, declared, pool=1), 50.0 + 90.0 + 90.0)
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, declared, pool=16), 50.0 + 90.0 / 2 + 90.0)
        # Every check against every leaf.
        everything = {"knockout_scope": "all", "max_workers": 2, "light_seconds": 600}
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, everything), 550.0 + 1100.0 / 2 + 1100.0)
        # What a run spends outside its command counts in the time on the node, and not in whether the check is
        # light: one's command took ten seconds and its places took a hundred to put in order.
        staged = {**results, "one": {**results["one"], "staging_seconds": 100.0},
                  "whole": {**results["whole"], "staging_seconds": 10 ** 6}}
        self.assertEqual(validity.matrix_seconds(self.PLAN, staged, {**declared, "light_seconds": 30}),
                         110.0 + 110.0 / 2 + 110.0)  # both, at forty seconds, is not light, and whole has no pair
        self.assertEqual(validity.matrix_seconds(self.PLAN, {**results, "one": {**results["one"], "staging_seconds": "long"}},
                                                 declared), 50.0 + 90.0 / 2 + 90.0)
        # Only what the matrix runs counts. It skips a check that took longer than light_seconds (before, one
        # check of 36 minutes made a matrix of minutes ask for all its bound), one that did not pass, and one
        # without a measurement.
        self.assertEqual(validity.matrix_seconds(self.PLAN, results, {**everything, "light_seconds": 60}),
                         50.0 + 100.0 / 2 + 100.0)
        failed = {**results, "one": {"status": "failed", "exit_code": 1, "duration_seconds": 10.0}}
        self.assertEqual(validity.matrix_seconds(self.PLAN, failed, declared), 40.0 + 80.0 / 2 + 80.0)
        for unmeasured in ({"both": results["both"]}, {**results, "one": {"status": "passed", "exit_code": 0}},
                           {**results, "one": {"status": "passed", "exit_code": 0, "duration_seconds": float("inf")}}):
            self.assertEqual(validity.matrix_seconds(self.PLAN, unmeasured, declared), 40.0 + 80.0 / 2 + 80.0)
        self.assertEqual(validity.matrix_seconds(self.PLAN, {}, declared), 0.0)

    def remote(self, answers, takes=0.0, pool=None):
        """A node executor that allows 1,000 s by measurement and the whole bound without, and answers ``answers``
        in turn (an exception among them is raised), each after ``takes`` seconds of the clock the matrix reads."""
        calls, clock = [], [time.monotonic()]

        class Remote:
            def batch_seconds(self, seconds, measured=None):
                return seconds + 120 if measured is None else 1120

            def call(self, function, seconds, *, measured=None, again=True, **arguments):
                # The budget is a difference of two clock readings: rounded, so that it compares as the number meant
                # whatever the clock's value is (899.9999999999999 on one machine, 900.0000000000002 on another).
                calls.append({"measured": measured, "budget": round(arguments["budget"], 6), "again": again})
                clock[0] += takes
                answer = answers[len(calls) - 1]
                if isinstance(answer, Exception):
                    raise answer
                return answer
        if pool is not None:
            Remote.matrix_pool = lambda self, policy: pool
        return calls, Remote(), clock

    def matrix(self, answers, results=None, here=AssertionError("the matrix ran here"), budget=3600, **node):
        calls, remote, clock = self.remote(answers, **node)
        results = self.took(one=10.0, both=40.0) if results is None else results
        policy = {"knockout_scope": "declared", "max_workers": 4, "budget_seconds": 3600, "light_seconds": 600}
        with patch.object(check_executor, "remote", return_value=remote), \
                patch.object(validity.time, "monotonic", lambda: clock[0]), \
                patch.object(validity, "_knockouts_here", side_effect=here):
            value = validity._knockouts(Path("/nowhere"), self.PLAN, {}, results, {}, {}, policy, clock[0] + budget)
        return calls, value

    KILLED, LEFT = {"outcome": "killed", "kill_kind": "behavior"}, {"outcome": "not_assessed", "reason": validity.EXHAUSTED}

    def test_the_matrix_asks_by_what_its_checks_took_and_runs_again_only_when_that_time_cut_it_short(self):
        done, short = {"one": {"core": self.KILLED}}, {"one": {"core": self.LEFT}}
        # It asks by the measurement, the node is told the time that request has, and the executor is told not
        # to send it again by itself (it would give the node the same short time).
        calls, value = self.matrix([done])
        self.assertEqual((value, calls), (done, [{"measured": 185.0, "budget": 1000.0, "again": False}]))
        # The pool the expectation counts with is the node's, where its owner asked for fewer CPUs.
        calls, value = self.matrix([done], pool=1)
        self.assertEqual(calls[0]["measured"], 50.0 + 90.0 + 90.0)
        # The time asked by measurement ended it before the budget did: once more, for what is left of the budget.
        calls, value = self.matrix([short, done], takes=1000.0)
        self.assertEqual(value, done)
        self.assertEqual([(call["measured"], call["budget"]) for call in calls], [(185.0, 1000.0), (None, 2600.0)])
        # Nothing the matrix would run was measured: it asks for the least, and again for what is left.
        calls, value = self.matrix([short, short], results={})
        self.assertEqual((value, [call["measured"] for call in calls]), (short, [0.0, None]))
        # A matrix the budget itself cut short is reported as it is.
        calls, value = self.matrix([short], budget=900)
        self.assertEqual((value, len(calls), calls[0]["budget"]), (short, 1, 900.0))

    def test_a_second_run_is_sent_only_with_more_time_than_the_first_had(self):
        # A matrix runs in one order: one that begins again with less time than the first had reaches no pair
        # the first did not. It was sent for any time left, three seconds too, and waited in the queue for it.
        short = {"one": {"core": self.LEFT}}
        calls, value = self.matrix([short, AssertionError("sent again")], budget=1900, takes=1000.0)
        self.assertEqual((len(calls), value), (1, short))  # 900 s are left, and the first run had 1,000
        calls, value = self.matrix([short, {"one": {"core": self.KILLED}}], budget=2100, takes=1000.0)
        self.assertEqual((len(calls), value, calls[1]["budget"]), (2, {"one": {"core": self.KILLED}}, 1100.0))

    def test_a_matrix_the_scheduler_ended_for_its_measured_time_is_sent_once_more_by_the_matrix_alone(self):
        # The executor sent such a batch again with the arguments it had, the node's short time among them, and
        # the matrix then sent it a third time. The matrix sends the second one itself, for what is left.
        ended = check_executor._RanOut("the batch ran out of the 17 minutes it asked for")
        done = {"one": {"core": self.KILLED}}
        calls, value = self.matrix([ended, done], takes=1200.0)
        self.assertEqual((value, [(call["measured"], call["budget"], call["again"]) for call in calls]),
                         (done, [(185.0, 1000.0, False), (None, 2400.0, True)]))
        # No time is left for a second one, or the second cannot run either: the job is told, as for any batch.
        with self.assertRaises(check_executor._RanOut):
            self.matrix([ended], budget=1000, takes=1200.0)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start"):
            self.matrix([ended, CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")])

    def test_a_second_run_adds_to_what_the_first_settled_and_never_takes_from_it(self):
        # The second run begins again. It replaced the first's answer: kills the first had found came back as
        # not assessed, and when the second could not run at all the capture was lost although a matrix had
        # answered.
        first = {"one": {"core": self.KILLED}, "both": {"core": self.LEFT, "extra": self.LEFT}}
        second = {"one": {"core": self.LEFT}, "both": {"core": self.KILLED, "extra": self.LEFT}}
        calls, value = self.matrix([first, second])
        self.assertEqual((len(calls), value), (2, {"one": {"core": self.KILLED},
                                                    "both": {"core": self.KILLED, "extra": self.LEFT}}))
        # A second run that cannot start, or gives no answer: the first run's answer stands.
        for lost in (CheckExecutorUnavailable("the batch did not start within 1200 s in the queue"), None):
            calls, value = self.matrix([first, lost])
            self.assertEqual((len(calls), value), (2, first))
        # A first run that the node could not make at all is still the job's to make here, or to stop for.
        with self.assertRaises(CheckExecutorUnavailable):
            self.matrix([CheckExecutorUnavailable("the node went away")])

    def test_a_kill_the_second_run_found_stands_over_a_knockout_the_first_run_never_finished(self):
        # A leaf is knocked out twice where the guarded knockout kills nothing by behavior: once more the plain
        # way, which measures a check whose own top level runs the leaf. When the first run's time ends between
        # the two, the pair keeps the guarded outcome, "survived" with no reason, and was taken for settled.
        survived, imported = {"outcome": "survived"}, {"outcome": "killed", "kill_kind": "import"}
        first = {"one": {"core": survived}, "both": {"core": imported, "extra": self.LEFT}}
        second = {"one": {"core": self.KILLED}, "both": {"core": self.KILLED, "extra": self.KILLED}}
        self.assertEqual(validity._settled(first, second), second)
        # What the first run settled by behavior is the first's, and a second run takes no kill away.
        self.assertEqual(validity._settled({"one": {"core": self.KILLED}}, {"one": {"core": survived}}),
                         {"one": {"core": self.KILLED}})
        self.assertEqual(validity._settled({"one": {"core": survived}}, {"one": {"core": survived}}),
                         {"one": {"core": survived}})
        self.assertEqual(validity._settled(first, None), first)
        self.assertEqual(validity._settled({"one": {"core": survived}}, {}), {"one": {"core": survived}})
        # The same for the knockout that follows those two for a leaf whose code a preparation builds: the run
        # without the built product. What the second run found there is taken where the first did not get to
        # ask, and never over a kill by behavior.
        names = {"withheld": ["built.py"]}
        without = {"outcome": "killed", "kill_kind": "built_product_withheld", **names}
        bare = {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}
        for before, after, kept in ((survived, without, without), (bare, without, without),
                                    (bare, {"outcome": "survived", **names}, {"outcome": "survived", **names}),
                                    (self.KILLED, without, self.KILLED), ({**survived, **names}, without, {**survived, **names}),
                                    (without, {**survived, **names}, without)):
            self.assertEqual(validity._settled({"one": {"core": before}}, {"one": {"core": after}}), {"one": {"core": kept}})

    def test_a_node_without_git_leaves_the_matrix_to_this_machine_but_never_for_a_bound_job(self):
        here = {"one": {"core": self.KILLED}}
        calls, value = self.matrix([None], here=lambda *arguments: here)
        self.assertEqual((len(calls), value), (1, here))
        # The main job of a pair runs none of its checks beside its draft job's authors: it stops for its owner.
        with check_executor.active({"job_dir": "/nonexistent", "pair": BoundTests.MAIN}), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "no git"):
            self.matrix([None])

    def test_a_matrix_on_a_node_tells_who_follows_it_where_it_runs_and_when_it_is_over(self):
        # How far a matrix is on a node is not known here: the step that follows it is told that it runs
        # there, how many leaves it has and when its time ends, and then that it is over.
        told = []
        token = validity.PROGRESS.set(lambda **fields: told.append(fields))
        try:
            calls, value = self.matrix([{"one": {"core": {"outcome": "killed", "kill_kind": "behavior"}}}])
        finally:
            validity.PROGRESS.reset(token)
        self.assertEqual(len(calls), 1)
        self.assertEqual([sorted(fields) for fields in told], [["budget_ends", "leaves", "place"], ["ended"]])
        self.assertEqual((told[0]["place"], told[0]["leaves"], told[1]), ("compute_node", 2, {"ended": True}))
        self.assertRegex(told[0]["budget_ends"], r"^\d{4}-\d\d-\d\dT")


class BoundTests(unittest.TestCase):
    MAIN = {"role": "main", "partner_job_id": "b" * 32, "partner_job_dir": "/nonexistent/b", "partner_root": "/nonexistent/r"}

    def test_the_main_job_of_a_pair_is_bound_to_its_node_and_no_other_job_is(self):
        job = {"job_dir": "/nonexistent"}
        self.assertTrue(check_executor.bound({**job, "pair": self.MAIN, "check_executor": {"kind": "auto"}}))
        self.assertFalse(check_executor.bound({**job, "pair": {**self.MAIN, "role": "draft"}}))
        for setting in ({"kind": "slurm"}, {"kind": "auto"}, {"kind": "local"}, None):  # a single job, whatever it asked for
            self.assertFalse(check_executor.bound({**job, "check_executor": setting}))
        self.assertFalse(check_executor.bound())  # no job's tool runs
        with check_executor.active({**job, "pair": self.MAIN}):
            self.assertTrue(check_executor.bound())

    def test_a_bound_job_never_moves_its_checks_to_this_machine_in_its_freeze(self):
        # Under auto a job whose node cannot be used in a capture of its freeze moves here and captures again
        # (in_freeze). A pair's main job does not: its draft job's authors work on this machine meanwhile.
        (self.base / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "auto", "node": fakes.HERE}))
        config = {"job_dir": str(self.base), "check_executor": {"kind": "auto"}, "pair": self.MAIN}
        gone, captures = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue"), []

        def capture():
            captures.append(1)
            raise gone
        with patch.object(check_executor, "_command", fakes.unreachable), self.assertRaises(CheckExecutorUnavailable) as raised:
            check_executor.in_freeze(config, capture)
        self.assertEqual((len(captures), raised.exception.kept), (1, check_executor.BOUND_TO_A_NODE))
        self.assertEqual(json.loads((self.base / check_executor.STATE).read_text())["kind"], "slurm")  # nothing moved

    def design(self, pair, error):
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        template = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        config = {"check_validation": validate_policy({"test_template": template}), "runner_argv": ["codex"],
                  "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000,
                  "job_dir": str(self.base), "check_executor": {"kind": "slurm"}, **({"pair": pair} if pair else {})}
        call = {}
        with patch.object(execution, "_event") as said, \
                patch("nanolize.leaf_test_design._private_repository"), patch("nanolize.leaf_test_validity._lend_built"), \
                patch("nanolize.leaf_test_design.design_tests", side_effect=error):
            designed = execution._freeze_designed_tests(config, plan, {"leaf_coverage": {"missing": ["core"]}},
                                                        self.base, self.base, call=call)
        return designed is plan, call.get("reason"), [item.args[2] for item in said.call_args_list]

    def setUp(self):
        import tempfile
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_a_trial_that_could_not_run_on_the_node_a_job_is_bound_to_is_raised_and_no_design_that_stopped(self):
        gone = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
        # Before: "Test design stopped; leaves without a valid test stay gaps", and the job sealed without them.
        with self.assertRaises(CheckExecutorUnavailable):
            self.design(self.MAIN, gone)
        self.assertFalse((self.base / "design-failure.json").exists())
        # A single job goes on as before (also one whose owner named slurm), and so does a bound job after any
        # other failure of its design.
        import shutil
        shutil.rmtree(self.base / "design")
        unchanged, reason, said = self.design(None, gone)
        self.assertEqual((unchanged, reason), (True, "design_stopped"))
        self.assertIn("Test design stopped; leaves without a valid test stay gaps: CheckExecutorUnavailable", said)
        shutil.rmtree(self.base / "design")
        self.assertEqual(self.design(self.MAIN, RuntimeError("Git commit failed"))[:2], (True, "design_stopped"))


class PairSettingTests(unittest.TestCase):
    """Whose kind a job's checks run under: its owner's, as the job's part in a pair has it (pair.executor)."""
    MAIN = BoundTests.MAIN

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        # A test run may keep every check of its process local by the variable (the repository's CI does):
        # what is tested here is what a process without it decides.
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def job(self, name, **config):
        (self.base / name).mkdir()
        return {"job_dir": str(self.base / name), **config}

    def test_a_pairs_main_job_reads_its_executor_as_a_node_and_its_draft_job_as_this_machine(self):
        main = {"job_dir": "/nonexistent", "pair": self.MAIN}
        for owners in (None, {"kind": "auto"}, {"kind": "local"}, {"kind": "slurm"}):  # whatever its owner said
            self.assertEqual(check_executor._settings({**main, "check_executor": owners}),
                             {"kind": "slurm", "keep_alive": pair.KEEP_ALIVE})
        owners = {"kind": "auto", "keep_alive": 60, "partition": "short", "workers": 3}
        self.assertEqual(check_executor._settings({**main, "check_executor": owners}), {**owners, "kind": "slurm"})
        draft = {"job_dir": "/nonexistent", "pair": {**self.MAIN, "role": "draft"}, "check_executor": {
            "kind": "slurm", "partition": "short", "workers": 3}}
        self.assertEqual(check_executor._settings(draft), {"kind": "local", "workers": 3})
        for owners in ({"kind": "auto"}, {"kind": "slurm", "partition": "short"}, {"kind": "local"}):  # a single job
            self.assertEqual(check_executor._settings({"job_dir": "/nonexistent", "check_executor": owners}), owners)
        self.assertEqual(check_executor._settings(None), {"kind": "local"})
        # What reads the setting reads the pair's: the checks a main job runs at once are its owner's number.
        with check_executor.active({**main, "check_executor": {"kind": "auto", "workers": 3}}):
            self.assertEqual(check_executor.workers(), 3)

    def test_a_main_job_of_a_test_run_asks_the_scheduler_nothing(self):
        # The kind a pair gives its main job is not its owner's word. An owner's slurm is taken at its word, the
        # scheduler is asked at once; a job kept under the temporary directory whose owner did not say so
        # asks it nothing, as under auto (no owner's setting makes a pair there: a test did).
        asked = []

        def which(name):
            asked.append(name)

        def command(arguments):
            asked.append(arguments)
            raise AssertionError("a scheduler command in a test run")
        for owners in (None, {"kind": "auto"}, {"kind": "local"}):
            with self.subTest(owners=owners):
                config = self.job("main-" + str((owners or {}).get("kind")), pair=self.MAIN, check_executor=owners)
                state = check_executor.resolved(config, which=which, command=command)
                self.assertEqual((state["kind"], state["requested"], state["confirmed"], asked), ("local", "slurm", False, []))
                self.assertTrue(state["reason"].startswith("kept under the temporary directory: "), state)
                self.assertEqual(json.loads((Path(config["job_dir"]) / check_executor.STATE).read_text()), state)
        # The owner named slurm: asked, and a job that cannot have a node does not quietly run here.
        named = self.job("named", pair=self.MAIN, check_executor={"kind": "slurm"})
        with self.assertRaisesRegex(CheckExecutorUnavailable, "no scheduler"):
            check_executor.resolved(named, which=which, command=command)
        self.assertTrue(asked)
        self.assertFalse((Path(named["job_dir"]) / check_executor.STATE).exists())
        # The variable that keeps a process's checks here answers for a main job too, and is never saved.
        kept = self.job("kept", pair=self.MAIN, check_executor={"kind": "slurm"})
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            state = check_executor.resolved(kept, which=which, command=command)
        self.assertEqual((state["kind"], state["reason"]), ("local", check_executor.ENVIRONMENT + "=local"))
        self.assertFalse((Path(kept["job_dir"]) / check_executor.STATE).exists())


class BoundJobTests(frozen.DesignJob):
    """A controller job whose leaf extra has no valid test, as the main job of a pair."""

    def step(self, config, name):
        """A step of the job's own mainline: before its seal nobody else changes a pair's main job (a call by
        hand is refused there)."""
        result = invoke(config, name, caller=advice.CALLER)
        self.assertNotEqual(result["outcome"], "blocked", result)
        return result

    def test_the_design_step_of_a_bound_job_raises_what_its_trial_met_and_is_taken_again(self):
        config, directory = self.design_job()
        config = {**config, "pair": BoundTests.MAIN}
        for name in freeze.NEXT_ORDER[:2]:
            self.step(config, name)
        gone = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
        with patch("nanolize.leaf_test_design.design_tests", side_effect=gone), self.assertRaises(CheckExecutorUnavailable):
            # before: not_run design_stopped, and the job sealed with the gap
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        # The step did not end: nothing was committed or recorded, and the job owes no capture.
        original = directory / freeze.ORIGINAL
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), self.original_head)
        self.assertFalse((directory / "designed-tests.json").exists())
        self.assertFalse((directory / "design-failure.json").exists())
        from nanolize.job_tools import read_state
        self.assertIsNone(freeze.capture_owed(read_state(config)))
        self.assertNotIn("step_progress", json.loads((directory / "public.json").read_text()))
        # Taken again (a resumed freeze takes the step that raised), it designs, in a directory of its own.
        designed = self.step(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"], designed["recapture_owed"]), ("done", True, True))
        self.assertTrue((directory / "design" / "call-2").is_dir())


# The fixture classes bring their tests with them; those run in their own module.
for _own, _fixture in ((TimeTests, fakes.NodeTests), (CpuTests, fakes.NodeTests), (ServedCpuTests, fakes.ServingTests)):
    for _name in [name for name in dir(_fixture) if name.startswith("test_")]:
        setattr(_own, _name, None)
del _own, _fixture, _name  # no class stays under a second name here: a loader would run its tests again


if __name__ == "__main__":
    unittest.main()
