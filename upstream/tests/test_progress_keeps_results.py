# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A comparison's results do not depend on its progress report.

The step that compares a candidate says how far its batch of checks is (verification.PROGRESS, set by
job_tools.verify._counting) from inside the functions that run the checks: the threads of the private
copies, the loop over the tree, the line before a batch goes to a compute node. What a check's run shows,
where it ran and what the comparison makes of it must be what they are for a batch nobody asked about.

The tests that compare results run the same batch on the same tree twice, once told about and once not,
and compare the results check by check, in everything but what is named here: the time a run took (TIMES) and, in a
job, the place of a private copy in its report, whose name is drawn anew for every batch (COPY), the
number of the record the tool's result names, and the time of an event.
"""
import contextlib
import copy
import itertools
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_next_candidates as candidates
from check_scenes import beside_the_tree
from nanolize import check_executor, execution, verification
from nanolize.job_tools import freeze, verify

# How long a run took: the two fields of a result that are times (the command itself, and putting its places
# in order before and after it).
TIMES = frozenset({"duration_seconds", "staging_seconds"})
COPY = re.compile(r"[^\"\s]*/nanolize-copies-[^/\"\s]+/[0-9a-f]{32}")  # where a private copy of a batch lay


def timeless(value):
    """``value`` (a result, a report) without the fields that are times."""
    if isinstance(value, dict):
        return {key: timeless(item) for key, item in value.items() if key not in TIMES}
    return [timeless(item) for item in value] if isinstance(value, list) else value


def check(name, body="pass", **fields):
    return verification._checks([{"name": name, "argv": [sys.executable, "-B", "-c", body], "timeout": 30, **fields}])[0]


class Promises:
    """What the report itself promises of one batch that ran to its end."""

    def assert_counted(self, said, total):
        self.assertTrue(said)
        self.assertEqual({item["total"] for item in said}, {total})
        done = [item["done"] for item in said]
        self.assertTrue(all(0 <= count <= total for count in done), done)  # never above the batch
        self.assertEqual(done, sorted(done))  # never going down
        # Each check is counted once: the count rises by one for it, from none to all of them.
        self.assertTrue(all(after - before in (0, 1) for before, after in zip(done, done[1:])), done)
        self.assertEqual((done[0], done[-1]), (0, total))
        self.assertTrue(all(item["at_once"] >= 1 for item in said))


class BatchTests(Promises, unittest.TestCase):
    """A candidate's batch as a comparison makes it (capability_verification.verify_capability_scope): the
    checks a baseline marked run in private copies, where only a pass that observed what the baseline did
    counts; every other check, and whatever a copy showed else, runs in the tree, in order."""

    # In the order of the batch, whose last check runs in the tree. What each stands for is said where the
    # scene is made.
    NAMES = ["steady", "shy", "blocked", "alone", "placed", "changed", "quiet", "broken"]
    MARKED = {"steady", "shy", "blocked", "placed", "changed", "broken", "quiet"}  # all but ``alone``

    def setUp(self):
        beside_the_tree(self)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.job, self.scratch = self.base / "tree", self.base / "job", self.base / "scratch"
        for directory in (self.root, self.job, self.scratch):
            directory.mkdir()
        # The copies of this test's batches lie in a directory of its own: what a batch leaves there is seen.
        placed = patch.object(tempfile, "tempdir", str(self.scratch))
        placed.start()
        self.addCleanup(placed.stop)
        (self.root / "data.txt").write_text("frozen\n")
        execution._save(self.job / "public.json", {"status": "running", "phase": "verifying", "events": []})
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        here = "pathlib.Path.cwd() == pathlib.Path(" + repr(str(self.root)) + ")"
        bodies = {
            "steady": "print('same')",                               # passes in its copy: the copy's run is its result
            "quiet": "pass",                                         # the same, compared by its exit
            "shy": "import pathlib, sys; sys.exit(0 if " + here + " else 9)",  # fails in its copy, passes in the tree
            "broken": "raise SystemExit(4)",                         # fails in its copy and in the tree
            "placed": "import os; print(os.getcwd())",               # passes in its copy, with another output
            "alone": "print('alone')",                               # not marked: the tree alone runs it
            "blocked": "raise SystemExit('never run')",              # names the original's path: not run
            "changed": "raise SystemExit('never run')",              # its frozen input changed: not run
        }
        self.checks = [check(name, bodies[name], **({"compare": "output"} if name in ("steady", "placed", "alone") else {}))
                       for name in self.NAMES]
        self.inputs = {"changed": {"data.txt": "not what the file holds"}}
        # Of one batch, in the order they came: ("ran", check, tree or copy, thread), ("told", counts, thread) and,
        # of a batch that goes to a node, ("sent", the function, its arguments).
        self.seen = []
        self.order = threading.Lock()
        # What the original showed, as a baseline holds it: the tree's own runs, one after another.
        self.config["check_executor"]["workers"] = 1
        self.expected = {item["name"]: {key: item.get(key) for key in (
            "status", "exit_code", "case_status", "stdout_sha256", "stderr_sha256")} for item in self.batch()}
        self.config["check_executor"]["workers"] = 3

    def tell(self, **counts):
        with self.order:
            self.seen.append(("told", counts, threading.get_ident()))

    def batch(self, tell=None, expected=None, **options):
        """The results of one run of the candidate's batch, told to ``tell`` (None: nobody is told)."""
        return self.run_checks(tell, self.checks, self.inputs, {"blocked"}, parallel=set(self.MARKED),
                               **({} if expected is None else {"expected": expected}), **options)

    def run_checks(self, tell, checks, inputs=None, blocked=None, **options):
        """The results of one batch; ``self.seen`` then holds each run of a check as it ended, with where it
        ran, and each report between them."""
        del self.seen[:]
        real, self.thread = verification._run_check, threading.get_ident()  # the thread that runs the batch

        def run(tree, declared):
            result = real(tree, declared)
            with self.order:
                self.seen.append(("ran", declared["name"], "tree" if Path(tree) == self.root else "copy",
                                  threading.get_ident()))
            return result
        token = verification.PROGRESS.set(tell) if tell is not None else None
        try:
            with check_executor.active(self.config), patch.object(verification, "_run_check", run):
                return verification._run_checks(self.root, checks, inputs or {}, blocked, **options)
        finally:
            if token is not None:
                verification.PROGRESS.reset(token)

    def ran(self):
        return [event[1:3] for event in self.seen if event[0] == "ran"]

    def said(self):
        return [event[1] for event in self.seen if event[0] == "told"]

    def assert_same(self, told, untold):
        self.assertEqual([item["name"] for item in told], self.NAMES)
        self.assertEqual([item["name"] for item in untold], self.NAMES)
        for one, other in zip(told, untold):
            self.assertEqual(timeless(one), timeless(other), one["name"])

    def assert_stood(self, results):
        """No report counts a check before its result stands. While the copies run (more than one at once), what
        stands is a run in a copy that became the batch's result, and a copy's thread tells of its own check's
        run alone. In the tree's loop it is those and the checks the loop has passed: every check up to the first
        whose run in the tree has not ended. A check that is not run stands when the loop reaches it, not before."""
        final = {item["name"]: item for item in results}
        kept = lambda name: final[name].get("ran_in") == "copy"  # its run in a copy is the batch's result
        copies, tree, last = set(), set(), {}  # such runs so far; the tree's runs so far; each thread's last run
        for event in self.seen:
            if event[0] == "ran":
                name, where, thread = event[1:]
                last[thread] = (name, where)
                if where == "tree" or kept(name):
                    (tree if where == "tree" else copies).add(name)
            elif event[0] == "told":
                counts, thread = event[1:]
                if thread != self.thread:
                    name, where = last.get(thread, (None, None))
                    self.assertTrue(where == "copy" and kept(name), (name, where, self.seen))
                passed = itertools.takewhile(lambda name: kept(name) or final[name]["status"] == "not_run" or name in tree, final)
                stood = copies if counts["at_once"] > 1 else copies | set(passed)
                self.assertLessEqual(counts["done"], len(stood), self.seen)

    def test_one_worker_runs_every_check_in_the_tree_in_order_told_or_not(self):
        self.config["check_executor"]["workers"] = 1
        untold = self.batch(expected=self.expected)
        quietly = self.ran()
        self.assertEqual(self.said(), [])
        told = self.batch(self.tell, expected=self.expected)
        self.assert_same(told, untold)
        runs = [(name, "tree") for name in self.NAMES if name not in ("blocked", "changed")]
        self.assertEqual((self.ran(), quietly), (runs, runs))
        self.assertEqual([(item["status"], item.get("reason"), item.get("ran_in")) for item in told], [
            ("passed", None, None), ("passed", None, None), ("not_run", "original_repository_reference", None),
            ("passed", None, None), ("passed", None, None), ("not_run", "verification_inputs_changed", None),
            ("passed", None, None), ("failed", None, None)])
        # One check at a time, and the count is how many of them the loop has passed.
        self.assertEqual([(item["done"], item["at_once"]) for item in self.said()], [(count, 1) for count in range(9)])
        self.assert_counted(self.said(), 8)
        self.assert_stood(told)

    def test_marked_checks_run_in_copies_and_the_rest_in_the_tree_told_or_not(self):
        untold = self.batch(expected=self.expected)
        quietly = self.ran()
        self.assertEqual(self.said(), [])
        told = self.batch(self.tell, expected=self.expected)
        self.assert_same(told, untold)
        by_name = {item["name"]: item for item in told}
        self.assertEqual({name: (item["status"], item.get("exit_code"), item.get("reason"), item.get("ran_in"))
                          for name, item in by_name.items()}, {
            "steady": ("passed", 0, None, "copy"), "quiet": ("passed", 0, None, "copy"),
            "shy": ("passed", 0, None, None),          # the tree's run is its result: no failure a copy showed is kept
            "broken": ("failed", 4, None, None),
            "placed": ("passed", 0, None, None),       # what it printed in its copy is not what the original printed
            "alone": ("passed", 0, None, None),
            "blocked": ("not_run", None, "original_repository_reference", None),
            "changed": ("not_run", None, "verification_inputs_changed", None)})
        self.assertEqual(by_name["placed"]["stdout"].strip(), str(self.root))
        # The same runs in the same places: five marked checks in copies, and in the tree, in the order of the
        # batch, the three of them a copy did not settle and the one that was not marked.
        copies = sorted((name, "copy") for name in ("steady", "shy", "placed", "broken", "quiet"))
        tree = [(name, "tree") for name in ("shy", "alone", "placed", "broken")]
        for runs in (self.ran(), quietly):
            self.assertEqual(sorted(run for run in runs if run[1] == "copy"), copies)
            self.assertEqual([run for run in runs if run[1] == "tree"], tree)
            self.assertLess(max(runs.index(run) for run in copies), min(runs.index(run) for run in tree))
        said = self.said()
        self.assert_counted(said, 8)
        self.assert_stood(told)
        # Three at once while the copies run, where the two passes stand; then the tree, one at a time.
        beside = [item for item in said if item["at_once"] == 3]
        self.assertEqual((said[0], max(item["done"] for item in beside)), ({"total": 8, "done": 0, "at_once": 3}, 2))
        self.assertEqual([item["at_once"] for item in said], [3] * len(beside) + [1] * (len(said) - len(beside)))
        # Nothing of a batch is left behind, told or not.
        self.assertEqual((sorted(path.name for path in self.root.iterdir()), list(self.scratch.iterdir())), (["data.txt"], []))

    def test_a_batch_no_copy_can_be_made_for_runs_in_the_tree_told_or_not(self):
        with patch.object(verification, "_copy_tree", side_effect=OSError(28, "No space left on device")):
            untold = self.batch(expected=self.expected)
            told = self.batch(self.tell, expected=self.expected)
        self.assert_same(told, untold)
        self.assertEqual(self.ran(), [(name, "tree") for name in self.NAMES if name not in ("blocked", "changed")])
        self.assertTrue(all("ran_in" not in item for item in told))
        self.assert_counted(self.said(), 8)
        self.assert_stood(told)

    def node(self, answer):
        """For a block: the job's checks go to a compute node (check_executor.remote), which answers ``answer`` to
        every batch (None: the job's checks run here after all, check_executor.SlurmExecutor.call). What it is
        sent stands in ``self.seen``, whole."""
        def call(function, seconds, **arguments):
            with self.order:
                self.seen.append(("sent", function, seconds, copy.deepcopy(arguments)))
            return copy.deepcopy(answer)
        return patch.object(check_executor, "remote", return_value=SimpleNamespace(settings={"workers": 5}, call=call))

    def sent(self):
        return [event[1:] for event in self.seen if event[0] == "sent"]

    def test_a_batch_the_node_runs_is_sent_and_taken_the_same_told_or_not(self):
        # Every job whose checks run on a scheduler: the batch is sent as it is and the node's answer is its result.
        answer = [{"name": name, "status": "passed", "exit_code": 0, "ran_in": "copy"} for name in self.NAMES]
        limits = {"steady": 60, "alone": 45}
        with self.node(answer):
            untold = self.batch(expected=self.expected, timeouts=limits)
            quietly, asked = self.ran(), self.sent()
            told = self.batch(self.tell, expected=self.expected, timeouts=limits)
        # What the node answered, as it answered it, and nothing this process ran.
        self.assertEqual((untold, told), (answer, answer))
        self.assertEqual((quietly, self.ran()), ([], []))
        # The same batch was asked of the node: its checks, inputs, marks, what the baseline observed, its limits
        # and the time it may take, and it is the batch the caller gave.
        self.assertEqual((len(asked), self.sent()), (1, asked))
        function, seconds, arguments = asked[0]
        self.assertEqual((function, seconds), ("_run_checks", 30 * 6 + 60 + 45))
        self.assertEqual(arguments, {
            "root": str(self.root), "checks": self.checks, "inputs": self.inputs, "blocked": ["blocked"],
            "repeat_output": False, "repeat_light": None, "timeouts": limits, "parallel": sorted(self.MARKED),
            "probe_copies": False, "expected": self.expected})
        self.assertEqual(self.said(), [{"total": 8, "done": 0, "at_once": 5, "place": "compute_node"}])

    def test_the_node_s_line_is_told_before_the_batch_is_sent(self):
        # The node runs the batch as one scheduler job, for as long as it takes: the record says where the checks
        # are from the moment they go there, not when they are back.
        with self.node([{"name": name, "status": "passed", "exit_code": 0} for name in self.NAMES]):
            self.batch(self.tell, expected=self.expected)
        self.assertEqual([event[0] for event in self.seen], ["told", "sent"])
        self.assertEqual(self.seen[0][1]["place"], "compute_node")

    def test_a_batch_the_node_gives_back_runs_here_told_or_not(self):
        # The job's checks run here after all: the batch is run by this process, as one that was never sent.
        with self.node(None):
            untold = self.batch(expected=self.expected)
            asked = self.sent()
            told = self.batch(self.tell, expected=self.expected)
        self.assertEqual((len(asked), self.sent()), (1, asked))
        self.assert_same(told, untold)
        self.assertEqual([item.get("ran_in") for item in told], ["copy", None, None, None, None, None, "copy", None])
        self.assert_counted(self.said(), 8)
        self.assert_stood(told)

    def test_a_candidate_s_longer_limit_decides_the_same_told_or_not(self):
        # As a comparison gives them (verification.candidate_timeouts): a check whose original run took longer
        # than a third of what it declares may run that much longer on a candidate, and its result names the limit
        # where the limit decided something. Two checks that run longer than they declare, one marked (it passes
        # in its copy) and one not, and a fast check with a limit, which decided nothing for it.
        slow = "import time; time.sleep(1.2); print('slow')"
        checks = [check("patient", slow, timeout=1, compare="output"), check("waiting", slow, timeout=1), *self.checks]
        limits = {"patient": 20, "waiting": 20, "steady": 60}
        observed = self.run_checks(None, checks[:2], timeouts=limits)
        self.assertEqual([(item["status"], item["timeout_seconds"]) for item in observed], [("passed", 20), ("passed", 20)])
        expected = {**self.expected, **{item["name"]: {key: item.get(key) for key in (
            "status", "exit_code", "case_status", "stdout_sha256", "stderr_sha256")} for item in observed}}
        options = {"parallel": self.MARKED | {"patient"}, "expected": expected, "timeouts": limits}
        untold = self.run_checks(None, checks, self.inputs, {"blocked"}, **options)
        told = self.run_checks(self.tell, checks, self.inputs, {"blocked"}, **options)
        self.assertEqual([timeless(item) for item in told], [timeless(item) for item in untold])
        self.assertEqual({item["name"]: (item["status"], item.get("timeout_seconds"), item.get("ran_in")) for item in told}, {
            "patient": ("passed", 20, "copy"), "waiting": ("passed", 20, None), "steady": ("passed", None, "copy"),
            "quiet": ("passed", None, "copy"), "shy": ("passed", None, None), "placed": ("passed", None, None),
            "alone": ("passed", None, None), "broken": ("failed", None, None),
            "blocked": ("not_run", None, None), "changed": ("not_run", None, None)})
        self.assert_counted(self.said(), 10)
        self.assert_stood(told)

    def test_a_report_that_is_slow_to_arrive_keeps_its_place(self):
        # The first count a copy's thread tells is slow (a write that waits for the record's lock). The counts of
        # the other copies come after it, not before: the batch tells one count at a time, so none overtakes
        # another and the count never goes down.
        def slowly(**counts):
            if counts["at_once"] == 3 and counts["done"] == 1:
                time.sleep(0.5)
            self.tell(**counts)
        told = self.batch(slowly, expected=self.expected)
        self.assert_counted(self.said(), 8)
        self.assert_stood(told)

    def test_a_baseline_batch_would_be_what_it_is_were_somebody_told(self):
        # No step sets the reporter around a baseline (a capture, the trial of designed files): verify._counting
        # is entered for a comparison alone. Were one to, the batches that settle checks in copies, mark them and
        # ask what an output owes to its tree would show what they show, and the count would be the tree's loop.
        here = "pathlib.Path.cwd() == pathlib.Path(" + repr(str(self.root)) + ")"
        checks = [check("steady", "print('same')", compare="output"), check("quiet"),
                  check("shy", "import pathlib, sys; sys.exit(0 if " + here + " else 9)"),
                  check("placed", "import os; print(os.getcwd())", compare="output"), check("broken", "raise SystemExit(4)")]
        baseline = {"repeat_output": True, "repeat_light": (3, 60), "probe_copies": True}
        candidate = self.base / "candidate-worktree"  # where a candidate would be compared: the copies' paths are as long
        ways = {"a capture": baseline, "a capture that asks of the tree": {**baseline, "elsewhere": str(candidate)},
                "one worker, asking of the tree": {**baseline, "elsewhere": str(candidate)}}
        for way, options in ways.items():
            self.config["check_executor"]["workers"] = 1 if way.startswith("one worker") else 3
            with self.subTest(way=way):
                untold = self.run_checks(None, checks, **options)
                told = self.run_checks(self.tell, checks, **options)
                self.assertEqual([timeless(item) for item in told], [timeless(item) for item in untold])
                self.assertEqual([item["status"] for item in told], ["passed", "passed", "passed", "passed", "failed"])
                self.assert_counted(self.said(), 5)
                self.assertEqual({item["at_once"] for item in self.said()}, {1})  # nothing is told from a baseline's copies
                self.assertEqual(list(self.scratch.iterdir()), [])
        # It is the baseline meant: with three workers the copies settled and marked what they could, and the
        # check that prints its tree's path is known as one whose output differs by that path alone.
        self.config["check_executor"]["workers"] = 3
        marked = {item["name"]: (item.get("ran_in"), item.get("parallel_safe"), (item.get("tree_dependent") or {}).get("paths_alone"))
                  for item in self.run_checks(self.tell, checks, **{**baseline, "elsewhere": str(candidate)})}
        self.assertEqual(marked, {"steady": (None, True, None), "quiet": ("copy", True, None), "shy": (None, False, None),
                                  "placed": (None, False, True), "broken": (None, None, None)})

    @contextlib.contextmanager
    def counting(self, write):
        """For a batch: the job step's own reporter (job_tools.verify._counting), every report of which is
        written at once, through ``write``."""
        with patch.object(execution, "step_progress", side_effect=write), patch.object(freeze, "PROGRESS_SECONDS", 0), \
                verify._counting(SimpleNamespace(job_dir=self.job)):
            yield

    def test_a_report_that_cannot_be_written_changes_nothing_of_the_batch(self):
        real, failed = execution.step_progress, []

        def broken(job_dir, tool, **fields):
            if "checks" in fields:
                failed.append(fields["checks"])
                raise TypeError("a record nobody expected")
            return real(job_dir, tool, **fields)
        for workers in (3, 1):
            self.config["check_executor"]["workers"] = workers
            with self.subTest(workers=workers):
                del failed[:]
                before = self.batch(expected=self.expected)
                with self.counting(broken):
                    told = self.batch(expected=self.expected)
                self.assert_same(told, before)
                self.assert_counted(failed, 8)  # every report was made, and every write of one failed
                self.assertNotIn("step_progress", json.loads((self.job / "public.json").read_text()))

    def test_a_stop_of_the_job_raised_under_a_report_ends_the_batch(self):
        # The job's worker raises its stop in the main thread wherever that thread is, also under a write of
        # the count (freeze._telling lets it through, and nothing of the batch catches it): before the copies
        # are made and in the loop over the tree. Raised in a copy's thread it ends the batch as well, as any
        # failure of a check's run there does.
        untold = self.batch(expected=self.expected)
        real = execution.step_progress
        moments = {"before the copies": lambda counts: counts == {"total": 8, "done": 0, "at_once": 3},
                   "in a copy's thread": lambda counts: counts["at_once"] == 3 and counts["done"] == 1,
                   "in the tree": lambda counts: counts["at_once"] == 1 and counts["done"] == 3}
        threads = threading.active_count()
        for stop in (execution.JobCancelled("the owner cancelled"), execution.JobHeld("held by the owner"),
                     execution.ResourceTrackingFailed("Owned resource tracking failed")):
            self.assertIsInstance(stop, execution.WORKER_STOPS)
            for moment, reached in moments.items():
                def stopped(job_dir, tool, stop=stop, reached=reached, **fields):
                    if "checks" in fields and reached(fields["checks"]):
                        raise stop
                    return real(job_dir, tool, **fields)
                with self.subTest(stop=type(stop).__name__, moment=moment):
                    with self.assertRaises(type(stop)) as raised, self.counting(stopped):
                        self.batch(expected=self.expected)
                    self.assertIs(raised.exception, stop)
                    # No thread of the batch runs on, its copies are gone, and the tree is as it was.
                    self.assertEqual((threading.active_count(), list(self.scratch.iterdir())), (threads, []))
                    self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["data.txt"])
                    self.assertNotIn("step_progress", json.loads((self.job / "public.json").read_text()))
        # And the batch after a stop is what it was before.
        self.assert_same(self.batch(expected=self.expected), untold)


class JobStepTests(Promises, candidates.NextJob, unittest.TestCase):
    """compare_behavior of a small job whose three checks its baseline marked for copies, on a candidate that
    fails one of them: that check fails in its copy and so runs again in the tree."""

    def compared(self, counting=True, write=None):
        """One call of compare_behavior, with the step's count (``counting``) or with nothing in its place:
        (the tool's result, the comparison report it saved, the events it said without their time, the counts
        that were written)."""
        before = len(json.loads((self.job_dir / "public.json").read_text())["events"])
        said, real = [], execution.step_progress

        def record(job_dir, tool, **fields):
            if tool is not None:
                said.append(json.loads(json.dumps(fields)))
            return (write or real)(job_dir, tool, **fields)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(execution, "step_progress", side_effect=record))
            stack.enter_context(patch.object(freeze, "PROGRESS_SECONDS", 0))
            if not counting:
                stack.enter_context(patch.object(verify, "_counting", lambda ctx: contextlib.nullcontext()))
            result = self.call("compare_behavior")
        record = json.loads((self.job_dir / "public.json").read_text())
        self.assertNotIn("step_progress", record)
        report = json.loads((self.job_dir / "artifacts" / (result["artifact"] + ".json")).read_text())
        events = [{key: value for key, value in event.items() if key != "time"} for event in record["events"][before:]]
        return result, report, events, said

    def readable(self, report):
        """``report`` without the times of its runs and with one word for the place of a private copy."""
        return json.loads(COPY.sub("<copy>", json.dumps(timeless(report))))

    def begin(self):
        runtime = {"runtime": {"python": True, "modules": ["core"]}}
        self.manifest["checks"] += [
            {"name": "core-default", "argv": [sys.executable, "-B", "-c", "import core; print(core.read({}, 'x', 3))"],
             "capabilities": ["core"], "compare": "output", **runtime},
            {"name": "core-stored", "argv": [sys.executable, "-B", "-c", "import core; assert core.read({'x': 5}, 'x', 3) == 5"],
             "capabilities": ["core"], **runtime}]
        self.start(max_attempts=3, check_executor={"kind": "local", "workers": 3})
        self.candidate("bad")  # loses stored false values: core-contract fails on it, the two others pass

    def assert_same(self, one, other):
        (result, report, events, _), (expected, wanted, said, _) = one, other
        self.assertEqual(self.readable(report), self.readable(wanted))
        # The tool's result names the record it saved, which every call numbers anew.
        self.assertEqual({**result, "artifact": None}, {**expected, "artifact": None})
        self.assertEqual(events, said)

    def test_a_comparison_reports_the_same_with_and_without_its_count(self):
        self.begin()
        untold = self.compared(counting=False)
        told = self.compared()
        again = self.compared(counting=False)
        self.assert_same(told, untold)
        self.assert_same(again, untold)
        # It is the comparison meant: one check regressed, in the tree, where it ran again after its copy.
        result, report, events, said = told
        self.assertEqual((result["outcome"], result["failed_checks"], len(events)), ("regressed", ["check-1"], 2))
        current = {item["name"]: item["current"] for item in report["checks"] if item["scope"] == "retained"}
        self.assertEqual({name: (run["status"], run.get("ran_in")) for name, run in current.items()},
                         {"core-contract": ("failed", None), "core-default": ("passed", "copy"), "core-stored": ("passed", "copy")})
        # A copy's place was in the report through each run's list of loaded modules, and was taken out before
        # two reports were compared. A comparison holds the count and a digest of that list now, taken of the
        # modules' names (verification.as_compared), so the report names no copy and two comparisons agree.
        self.assertIsNone(COPY.search(json.dumps(report)))
        # One of them was told about, the others were not.
        self.assertEqual((untold[3], again[3]), ([], []))
        self.assertEqual(said[0], {"stage": "checks"})
        counted = [fields["checks"] for fields in said if "checks" in fields]
        self.assert_counted(counted, 3)
        self.assertEqual(max(item["done"] for item in counted if item["at_once"] == 3), 2)  # the failed one is not done there

    def test_a_write_that_fails_changes_nothing_of_the_comparison_and_a_stop_of_the_job_goes_on(self):
        self.begin()
        untold = self.compared(counting=False)
        real, failed = execution.step_progress, []

        def broken(job_dir, tool, **fields):
            if "checks" in fields:
                failed.append(fields["checks"])
                raise TypeError("a record nobody expected")
            return real(job_dir, tool, **fields)
        told = self.compared(write=broken)
        self.assert_same(told, untold)
        self.assert_counted(failed, 3)
        # Every stop of a worker (execution.WORKER_STOPS) raised under a write of the count ends the step.
        for stop in (execution.JobCancelled("the owner cancelled"),
                     execution.ResourceTrackingFailed("Owned resource tracking failed")):
            def stopped(job_dir, tool, stop=stop, **fields):
                if "checks" in fields:
                    raise stop
                return real(job_dir, tool, **fields)
            with self.subTest(stop=type(stop).__name__), patch.object(execution, "step_progress", side_effect=stopped), \
                    patch.object(freeze, "PROGRESS_SECONDS", 0), self.assertRaises(type(stop)):
                self.call("compare_behavior")
            self.assertNotIn("step_progress", json.loads((self.job_dir / "public.json").read_text()))
        # And the comparison made after them is what it was.
        result, report, _, _ = self.compared(counting=False)
        self.assertEqual((self.readable(report), {**result, "artifact": None}),
                         (self.readable(untold[1]), {**untold[0], "artifact": None}))


if __name__ == "__main__":
    unittest.main()
