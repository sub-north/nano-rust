# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A submission the scheduler did not answer, a scheduler that falls silent, and what a resumed freeze clears.

Field report (detectron2, a pair's main job): an ``sbatch`` took longer than the 30 seconds a
scheduler command may take. The job read that as a batch that could not be submitted, cancelled the
batch by its name at once and paused; a step of 268 minutes was then taken again from nothing. The
scheduler had accepted the submission: a job of that name started as the cancel went out, served
nothing and idled for fifteen minutes.

- A submission that got no answer decides nothing. The scheduler is asked for a job of the batch's
  name for RECONCILE_SECONDS: the one it shows is the batch, which goes on as after an answer.
- Where it says that it has none, the name is cancelled and the request goes out again as another
  batch, SUBMISSIONS times in all. Where it does not answer that question, shows several jobs or
  does not take the cancel, a job of that name may be running: nothing is sent beside it.
  A refusal the scheduler states is raised at once, as it was.
- A batch closed that way is asked about by its name once more (reap), and an allocation that
  starts without its request ends at once instead of idling.
- A scheduler that does not answer is tolerated by time (UNANSWERED_SECONDS), not for five polls.
- The job says in its events that a submission got no answer and what it asks the scheduler for,
  then that the batch was found, or that it is submitted again under another name.
- A freeze that is resumed clears what its earlier launch left with the scheduler.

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
from nanolize import check_executor, check_worker, execution, job_runner, verification
from nanolize.check_executor import CheckExecutorUnavailable, SlurmExecutor


def named(argv):
    """The batch name a scheduler command carries (``--job-name=`` or ``--name=``), or None."""
    return next((part.split("=", 1)[1] for part in argv if part.startswith(("--job-name=", "--name="))), None)


class Lossy(fakes.Scheduler):
    """A scheduler whose answers to sbatch get lost: its first ``lost`` submissions end as ``said``
    says (a message raises it; None returns an answer without a job id). With ``taken`` it took
    each of them all the same: the batch runs, under an id the submitter never heard. Asked for the
    jobs of a name, it shows them from its ``late``-th answer about that name on, and none that
    was cancelled by the name before it ever showed it (``deaf``: it takes no cancel)."""

    def __init__(self, lost=1, taken=True, said="Scheduler command timed out: sbatch", late=0, deaf=False, **options):
        super().__init__(**options)
        self.lost, self.taken, self.said, self.late, self.deaf = lost, taken, said, late, deaf
        self.held, self.asked, self.cancelled = {}, {}, []  # name -> job ids; name -> questions; names cancelled
        self.alive = []  # at each submission: how many allocations of earlier submissions still ran

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.alive.append(sum(process.poll() is None for process in self.serving.values()))
            if len(self.ran("sbatch")) < self.lost:
                if not self.taken:
                    self.calls.append(argv)
                else:
                    self.held[named(argv)] = [super().__call__(argv).split(";")[0]]
                if self.said is None:
                    return "\n"
                raise RuntimeError(self.said)
            answer = super().__call__(argv)
            self.held[named(argv)] = [answer.split(";")[0]]
            return answer
        if argv[0] == "squeue" and "--states=all" in argv:
            self.calls.append(argv)
            name = named(argv)
            self.asked[name] = self.asked.get(name, 0) + 1
            shown = self.asked[name] > self.late and name not in self.cancelled
            return "".join(job + "\n" for job in self.held.get(name, []) if shown)
        if argv[0] == "scancel" and named(argv):
            self.calls.append(argv)
            if self.deaf:
                raise RuntimeError("Scheduler command failed: scancel: Unable to contact slurm controller")
            self.cancelled.append(named(argv))
            for job in self.held.get(named(argv), []):
                super().__call__(["scancel", job])
                self.calls.pop()  # the scheduler's own doing: no command of the job's
            return ""
        return super().__call__(argv)

    def names(self):
        return [named(argv) for argv in self.ran("sbatch")]

    def by_name(self, command):
        return [named(argv) for argv in self.ran(command) if named(argv)]


class Quiet(fakes.Scheduler):
    """A scheduler that takes a batch and then leaves ``silent`` questions about it unanswered (all
    of them with None) before it runs the batch and says that it ended."""

    def __init__(self, silent=None, **options):
        super().__init__(**options)
        self.quiet, self.script, self.questions = silent, None, 0

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.calls.append(argv)
            self.script = argv[-1]
            return "4711;cluster\n"
        if argv[0] == "squeue":
            self.calls.append(argv)
            self.questions += 1
            if self.quiet is None or self.questions <= self.quiet:
                raise RuntimeError("Scheduler command failed: squeue: slurm_load_jobs error: Unable to contact slurm "
                                   "controller (connect failure)")
            subprocess.run(["/bin/sh", self.script], env={"PATH": os.environ.get("PATH", "")}, check=False, capture_output=True)
            return ""
        return super().__call__(argv)


class SubmissionTests(unittest.TestCase):
    """Every batch a scheduler job of its own (keep_alive 0), on a clock that a sleep moves."""
    resolve, state, batches = fakes.NodeTests.resolve, fakes.NodeTests.state, fakes.NodeTests.batches

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.resolve()
        self.clock = fakes.Steady()

    def run_checks(self, scheduler, *checks):
        executor = SlurmExecutor(self.config, command=scheduler, sleep=self.clock.sleep, clock=self.clock)
        return executor.call("run_each", 10, root=str(self.root), checks=list(checks) or [fakes.passing("a")], stop=None)

    def records(self):
        return {folder.name: json.loads((folder / "job.json").read_text()) for folder in self.batches()}

    def test_a_submission_the_scheduler_took_without_an_answer_is_found_by_its_name_and_goes_on(self):
        for said in ("Scheduler command timed out: sbatch",
                     "Scheduler command failed: sbatch: error: Batch job submission failed: Socket timed out on "
                     "send/recv operation",
                     "Scheduler command failed: sbatch: error: Unable to contact slurm controller (connect failure)",
                     "Scheduler command failed: sbatch: ",  # it failed without a word: nothing was stated
                     None):                                  # it answered, and named no job id
            with self.subTest(said=said):
                scheduler = Lossy(said=said)
                self.assertEqual([item["status"] for item in self.run_checks(scheduler)], ["passed"])
                [name] = scheduler.names()  # one submission: before, the job paused here
                self.assertEqual(scheduler.by_name("squeue"), [name])
                self.assertEqual(scheduler.ran("scancel"), [])  # the batch that ran was not cancelled
                self.assertEqual(self.batches(), [])  # its result was read: nothing of it is needed

    def told(self):
        """What the job is told of its batches while a test runs: (state, the facts), in order."""
        said = []
        teller = check_executor.told(self.config, lambda state, **facts: said.append((state, facts)))
        teller.__enter__()
        self.addCleanup(teller.__exit__, None, None, None)
        return said

    def test_the_job_is_told_what_becomes_of_a_submission_that_got_no_answer(self):
        # Before: nothing was said while the scheduler was asked for the batch and the request was sent
        # again, which takes up to eight minutes: the job's record read "running" and nothing else.
        said = self.told()
        self.run_checks(Lossy())
        name = "nanolize-checks-" + "<batch>"
        plain = [(state, {key: (name if key == "name" else value) for key, value in facts.items()}) for state, facts in said]
        self.assertEqual(plain, [
            ("unanswered", {"function": "run_each", "checks": 1, "name": name, "said": "Scheduler command timed out: sbatch",
                            "seconds": check_executor.RECONCILE_SECONDS, "silence": check_executor.UNANSWERED_SECONDS,
                            "submission": 1, "submissions": 3}),
            ("found", {"job": "4711", "function": "run_each", "checks": 1, "name": name, "waited": 0.0})])
        self.assertRegex(said[0][1]["name"], r"\Ananolize-checks-[0-9a-f]{32}\Z")
        self.assertEqual(said[0][1]["name"], said[1][1]["name"])
        # Not taken: the name that was cancelled, and that and when the batch goes out again. The second
        # submission answered and started at once: nothing more is said of it.
        del said[:]
        scheduler = Lossy(taken=False)
        self.run_checks(scheduler)
        first, second = scheduler.names()
        self.assertEqual([(state, facts["name"], facts.get("submission"), facts.get("after")) for state, facts in said],
                         [("unanswered", first, 1, None), ("resubmitted", first, 2, check_executor.RESUBMIT_SECONDS)])
        # Three without an answer: each is said, and each time the batch goes out again. That it ends
        # there after the third is the error's to say.
        del said[:]
        scheduler = Lossy(lost=99, taken=False)
        with self.assertRaises(CheckExecutorUnavailable):
            self.run_checks(scheduler)
        names = scheduler.names()
        self.assertEqual([(state, facts["name"], facts["submission"], facts.get("after")) for state, facts in said], [
            ("unanswered", names[0], 1, None), ("resubmitted", names[0], 2, check_executor.RESUBMIT_SECONDS),
            ("unanswered", names[1], 2, None), ("resubmitted", names[1], 3, 3 * check_executor.RESUBMIT_SECONDS),
            ("unanswered", names[2], 3, None)])
        # A submission that answers says none of this, and a refusal neither.
        del said[:]
        self.run_checks(fakes.Scheduler())
        with self.assertRaises(CheckExecutorUnavailable):
            self.run_checks(fakes.Scheduler(refuse=True))
        self.assertEqual(said, [])

    def test_the_jobs_record_gets_an_event_for_each_and_names_no_path(self):
        record = {"status": "running", "phase": "freezing", "step_progress": {"tool": "design_leaf_tests"}, "events": []}
        execution._save(self.job / "public.json", record)
        tell = execution.batch_events(self.job)
        name = "nanolize-checks-" + "a" * 32
        tell("unanswered", function="_run_checks", checks=41, name=name, seconds=120.0, silence=300.0, submission=1,
             submissions=3, said="Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Socket "
                                 "timed out on send/recv operation (see /shared/site/slurm.log)")
        tell("found", job="4711", function="_run_checks", checks=41, name=name, waited=14.2)
        tell("resubmitted", function="measure", checks=3, name=name, after=30.0, submission=3, submissions=3)
        tell("unanswered", function="probe", checks=0, name=name, seconds=120.0, silence=300.0, submission=2, submissions=3,
             said="Scheduler command timed out: sbatch")
        tell("found", job=None, function="_run_checks", checks=41, name=name, waited=302.0)
        saved = execution._read(self.job / "public.json")
        self.assertEqual((saved["status"], saved["phase"], saved["step_progress"]), ("running", "freezing", record["step_progress"]))
        self.assertEqual([(event["phase"], event["codes"]) for event in saved["events"]],
                         [("freezing", ["batch_unanswered"]), ("freezing", ["batch_found"]), ("freezing", ["batch_resubmitted"]),
                          ("freezing", ["batch_unanswered"]), ("freezing", ["batch_found"])])
        unanswered, found, resubmitted, again, read = (event["message"] for event in saved["events"])
        # How long it may take is said whole: the time the scheduler is asked for, and what its silence may add.
        # What the command said ends where a path begins, and the bracket that went with the path is closed.
        self.assertEqual(unanswered, "The submission of a batch of 41 checks got no answer from the scheduler (Scheduler "
                                     "command failed: sbatch: sbatch: error: Batch job submission failed: Socket timed out on "
                                     "send/recv operation (see <path>)). The scheduler may have taken it all the same: the job "
                                     "asks it for a job named " + name + " for 120 s, and for up to 300 s longer while the "
                                     "scheduler does not answer that question, and sends nothing else meanwhile.")
        # A batch whose answer was read without the scheduler ever showing its job names no scheduler job.
        # What the scheduler showed is not said to have been nothing: it may have shown several jobs, or not answered.
        self.assertEqual(read, "A batch of 41 checks whose submission got no answer ran all the same: its answer is there, "
                               "about 302 s after the scheduler was first asked for a job named " + name + " and showed no "
                               "single job of that name. The job reads the result and cancels that name, so that nothing of "
                               "the batch stays with the scheduler.")
        # Before: a state the events did not know read as a batch that "was seen started".
        self.assertEqual(found, "Scheduler job 4711 is a batch of 41 checks whose submission got no answer: the scheduler "
                                "shows it under the batch's name, " + name + ", about 14 s after it was first asked. The job "
                                "goes on with it as after a submission that answered.")
        self.assertEqual(resubmitted, "The scheduler has no job named " + name + ": the submission of a performance "
                                      "measurement that got no answer was not taken. The job cancelled that name and submits "
                                      "the batch again under another in 30 s (submission 3 of 3).")
        self.assertEqual(again, "The submission of the probe (an empty batch that settles where the job's checks run) got no "
                                "answer from the scheduler (Scheduler command timed out: sbatch). The scheduler may have taken "
                                "it all the same: the job asks it for a job named " + name + " for 120 s, and for up to 300 s "
                                "longer while the scheduler does not answer that question, and sends nothing else meanwhile "
                                "(this was submission 2 of 3).")
        self.assertFalse(any("started" in event["message"] or "/shared" in event["message"] for event in saved["events"]))

    def test_a_job_the_scheduler_shows_late_is_still_this_batch(self):
        # The scheduler was still processing the request when it was first asked: it shows the job at its
        # twenty-first answer. (The batch waits in the queue here, so that only the scheduler can say that
        # it exists: one that has answered is read from its folder.)
        scheduler, said = Lossy(late=20, pending=True), []
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts.get("job"), facts.get("waited")))), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            self.run_checks(scheduler)
        self.assertEqual(said[:2], [("unanswered", None, None), ("found", "4711", 40.0)])
        self.assertLess(40.0, check_executor.RECONCILE_SECONDS)
        self.assertEqual((len(scheduler.names()), scheduler.ran("scancel")), (1, [["scancel", "4711"]]))  # by its id: it was taken on

    def test_the_batch_that_was_found_waits_and_is_told_of_and_cancelled_under_its_id(self):
        # It goes on exactly as after a submission that answered: the record holds the id, the wait
        # for its start is the batch's own, the events name the scheduler's job.
        scheduler, told = Lossy(pending=True), []
        with check_executor.told(self.config, lambda state, **facts: told.append((state, facts.get("job")))), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s") as raised:
            self.run_checks(scheduler)
        self.assertEqual(raised.exception.cause, check_executor.QUEUE_LIMIT)
        self.assertEqual(told, [("unanswered", None), ("found", "4711"), ("queued", "4711"), ("waits", "4711")])
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "4711"]])  # by its id, not by its name
        [record] = self.records().values()
        self.assertEqual((record["job_id"], record["ended"], record.get("unanswered")), ("4711", True, None))

    def test_a_submission_the_scheduler_did_not_take_goes_out_again_as_another_batch(self):
        scheduler = Lossy(taken=False)
        self.assertEqual([item["status"] for item in self.run_checks(scheduler)], ["passed"])
        first, second = scheduler.names()
        self.assertNotEqual(first, second)  # a new folder and a new name: never the same request twice
        # The first name was asked for until the time was over, cancelled, and only then the second went out.
        steps = [(argv[0], named(argv)) for argv in scheduler.calls if argv[0] in ("sbatch", "scancel")]
        self.assertEqual(steps, [("sbatch", first), ("scancel", first), ("sbatch", second)])
        self.assertEqual(set(scheduler.by_name("squeue")), {first})
        self.assertGreaterEqual(self.clock.now, check_executor.RECONCILE_SECONDS + check_executor.RESUBMIT_SECONDS)
        # The first batch is closed: no request (a batch the scheduler still starts runs nothing), and
        # its record says that it was closed without the scheduler's word.
        [record] = self.records().values()
        self.assertEqual((record["name"], record.get("job_id"), record["ended"], record["unanswered"]),
                         (first, None, True, True))
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])

    def test_a_batch_closed_without_an_answer_is_asked_about_by_its_name_once_more(self):
        # The cancel by the name may have come before the scheduler knew the job (as in the field
        # report): the job's next batch, or a recovery, cancels by that name again, once.
        scheduler = Lossy(taken=False)
        self.run_checks(scheduler)
        [first] = [record["name"] for record in self.records().values()]
        later = fakes.Scheduler()
        self.run_checks(later)
        self.assertEqual(later.ran("scancel"), [["scancel", "--name=" + first]])
        self.assertNotIn("unanswered", next(iter(self.records().values())))
        again = fakes.Scheduler()
        self.run_checks(again)
        self.assertEqual(again.ran("scancel"), [])
        # A cancel the scheduler does not take then is asked again the next time.
        folder = self.batches()[0]
        (folder / "job.json").write_text(json.dumps({**json.loads((folder / "job.json").read_text()), "unanswered": True}))
        with patch.object(check_executor, "_command", Lossy(deaf=True, lost=0)):
            check_executor.reap(self.config)
        self.assertTrue(json.loads((folder / "job.json").read_text())["unanswered"])
        taking = fakes.Scheduler()
        with patch.object(check_executor, "_command", taking):
            check_executor.reap(self.config)
            check_executor.reap(self.config)
        self.assertEqual(taking.ran("scancel"), [["scancel", "--name=" + first]])

    def test_submissions_without_an_answer_end_as_one_did_after_the_last(self):
        scheduler = Lossy(lost=99, taken=False)
        with self.assertRaisesRegex(CheckExecutorUnavailable,
                                    "could not be submitted: Scheduler command timed out: sbatch.*each of its 3 "
                                    "submissions") as raised:
            self.run_checks(scheduler)
        self.assertEqual(raised.exception.cause, check_executor.UNANSWERED)
        names = scheduler.names()
        self.assertEqual((len(names), len(set(names))), (check_executor.SUBMISSIONS, check_executor.SUBMISSIONS))
        steps = [(argv[0], named(argv)) for argv in scheduler.calls if argv[0] in ("sbatch", "scancel")]
        self.assertEqual(steps, [step for name in names for step in (("sbatch", name), ("scancel", name))])
        # The waits between them grow: ten seconds, then thirty.
        self.assertGreaterEqual(self.clock.now, 3 * check_executor.RECONCILE_SECONDS + 4 * check_executor.RESUBMIT_SECONDS)
        # Nothing is left in the queue or on its way there.
        records = self.records().values()
        self.assertEqual([(record["ended"], record["unanswered"]) for record in records], [(True, True)] * 3)
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])
        self.assertFalse(SlurmExecutor(self.config, command=fakes.Scheduler()).left())

    def test_a_refusal_the_scheduler_states_is_raised_at_once(self):
        for said in ("invalid account", "error: Batch job submission failed: Invalid partition name specified",
                     "error: Batch job submission failed: Requested node configuration is not available",
                     "error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's "
                     "size and/or time limits)"):
            with self.subTest(said=said):
                scheduler = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + said)
                self.clock.now = 0.0
                with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted") as raised:
                    self.run_checks(scheduler)
                self.assertEqual(raised.exception.cause, check_executor.REFUSED)
                [name] = scheduler.names()  # one submission, and no question whether it was taken after all
                self.assertEqual((scheduler.by_name("squeue"), scheduler.by_name("scancel")), ([], [name]))
                self.assertEqual(self.clock.now, 0.0)  # at once: nothing was waited for
                record = next(record for record in self.records().values() if record["name"] == name)
                self.assertEqual((record["ended"], record.get("unanswered")), (True, None))  # an answer: nothing to ask again
        # A command that never started sent nothing.
        missing = Lossy(lost=99, taken=False, said="Scheduler command could not start: sbatch")
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not start") as raised:
            self.run_checks(missing)
        self.assertEqual((len(missing.names()), missing.by_name("squeue")), (1, []))
        self.assertIsNone(raised.exception.cause)  # the scheduler refused nothing: it was never asked

    def test_a_request_is_not_sent_again_while_the_cancel_of_its_batch_is_not_taken(self):
        # The scheduler shows no job of the name and does not take the cancel: whether a job of that
        # name appears later is not in this machine's hands, so no second batch goes out beside it.
        scheduler = Lossy(lost=99, taken=False, deaf=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            self.run_checks(scheduler)
        [name] = scheduler.names()
        self.assertEqual(scheduler.by_name("scancel"), [name])
        [record] = self.records().values()
        self.assertNotIn("ended", record)  # open: asked about again when the job next sends a batch or is recovered
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])
        later = fakes.Scheduler()
        with patch.object(check_executor, "_command", later):
            check_executor.reap(self.config)
        self.assertEqual(later.ran("scancel"), [["scancel", "--name=" + name]])
        self.assertTrue(next(iter(self.records().values()))["ended"])

    def test_two_jobs_of_one_name_are_no_batch_to_go_on_with(self):
        class Twice(Lossy):
            def __call__(self, argv):
                answer = super().__call__(argv)
                if argv[0] == "squeue" and "--states=all" in argv and answer:
                    return answer + "9999\n"
                return answer
        scheduler = Twice(lost=1, pending=True)  # neither has answered
        with self.assertRaisesRegex(CheckExecutorUnavailable, "the scheduler shows 2 jobs of the batch's name") as raised:
            self.run_checks(scheduler)
        # Neither is taken for the batch, both are cancelled by the name, and nothing is sent beside
        # jobs that may be running: a cancel ends a running job over some seconds, not at once.
        [name] = scheduler.names()
        self.assertEqual(scheduler.by_name("scancel"), [name])
        self.assertEqual(raised.exception.cause, check_executor.SEVERAL_JOBS)
        self.assertEqual(self.clock.now, 0.0)
        # One of them ran the batch and its answer is in the batch's folder: that is the batch's result,
        # whichever of the two wrote it. It is read, and the name is cancelled.
        answered = Twice(lost=1)
        self.assertEqual([item["status"] for item in self.run_checks(answered)], ["passed"])
        [second] = answered.names()
        self.assertEqual(answered.by_name("scancel"), [name, second])  # the earlier batch once more (reap), then this one

    def test_an_answer_in_the_batchs_folder_is_its_result_whatever_the_scheduler_shows(self):
        # The scheduler took the batch, a node ran it and wrote its answer, and the scheduler does not show
        # the job: it does not answer (the controller that did not answer sbatch), or it has dropped a job
        # that ended. Before: the job waited five minutes and paused, or ran the batch a second time under
        # another name, while the result lay in the folder it reads.
        class Silent(Lossy):
            def __call__(self, argv):
                if argv[0] == "squeue" and "--states=all" in argv:
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: squeue")
                return super().__call__(argv)
        for scheduler in (Silent(), Lossy(late=10 ** 9)):
            with self.subTest(scheduler=type(scheduler).__name__):
                said = []
                self.clock.now = 0.0
                with check_executor.told(self.config, lambda state, **facts: said.append((state, facts.get("job")))):
                    self.assertEqual([item["status"] for item in self.run_checks(scheduler)], ["passed"])
                [name] = scheduler.names()  # one submission
                self.assertEqual(scheduler.by_name("scancel"), [name])  # what may still live of it goes
                self.assertEqual((said, self.clock.now), ([("unanswered", None), ("found", None)], 0.0))  # read at the first look
                self.assertEqual(self.batches(), [])
        # A scheduler that shows the one job is taken at its word first: the batch keeps its id.
        shown, said = Lossy(), []
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts.get("job")))):
            self.run_checks(shown)
        self.assertEqual((said, shown.ran("scancel")), ([("unanswered", None), ("found", "4711")], []))

    def test_a_failure_in_words_nobody_knows_is_raised_at_once_and_called_nothing(self):
        # Not a refusal the scheduler states and not a message that did not get through, as far as this
        # module knows: raised at once with one cancel by the name, as every failure was, and with no
        # cause, so the job's owner is told what the command said and nothing about a refusal.
        for said in ("sbatch: error: Batch job submission failed: Job is pending execution",
                     "sbatch: error: Batch job submission failed: Unspecified error",
                     "sbatch: error: Batch job submission failed: Protocol version has changed, re-link your code"):
            with self.subTest(said=said):
                scheduler = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + said)
                self.clock.now = 0.0
                with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted") as raised:
                    self.run_checks(scheduler)
                self.assertIsNone(raised.exception.cause)
                [name] = scheduler.names()
                self.assertEqual((scheduler.by_name("squeue"), scheduler.by_name("scancel"), self.clock.now), ([], [name], 0.0))

    def test_the_error_is_quoted_and_not_the_sites_warning_before_it(self):
        # Second review: where a warning line comes first, what a public record keeps of the sentence held
        # the warning and broke off inside the error ("... before access is restricted. sbatch: error: Cannot find").
        warning = ("sbatch: lua: WARNING: This Slurm account (team) is approaching the stale data limit of 90 days before "
                   "access is restricted. Contact your administrator to keep the data of this account, or it is removed.\n")
        refusal = ("sbatch: error: Cannot find GPU specification, you may not submit a job not requesting GPUs in a non-CPU "
                   "partition, partition: gpuq\nallocation failure: Unspecified error")
        scheduler = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + warning + refusal)
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            self.run_checks(scheduler)
        self.assertEqual((raised.exception.cause, len(scheduler.names())), (check_executor.REFUSED, 1))
        self.assertEqual(execution.public_reason(str(raised.exception)),
                         "the batch could not be submitted: Scheduler command failed: sbatch: sbatch: error: Cannot find GPU "
                         "specification, you may not submit a job not requesting GPUs in a non-CPU partition, partition: gpuq")
        # A failure that is known as nothing, behind the same warning: no cause, and its own words.
        unknown = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + warning
                                                   + "sbatch: error: Batch job submission failed: Job is pending execution")
        with self.assertRaisesRegex(CheckExecutorUnavailable, "sbatch: sbatch: error: Batch job submission failed: Job is "
                                                              "pending execution$") as raised:
            self.run_checks(unknown)
        self.assertIsNone(raised.exception.cause)
        # Where the one marked line only says that something failed, nothing is left out: the reason, if
        # the client printed one, is in a line it did not mark.
        generic = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + warning
                                                   + "sbatch: error: Batch job submission failed: Unspecified error")
        with self.assertRaisesRegex(CheckExecutorUnavailable, "(?s)WARNING: This Slurm account.*Unspecified error$") as raised:
            self.run_checks(generic)
        self.assertIsNone(raised.exception.cause)

    def test_the_event_of_a_job_that_moves_its_checks_closes_the_bracket_a_path_took(self):
        # What the executor said ends at the batch's folder, and a public record ends the line where a path
        # begins. Second review: the bracket behind the path went with it in this event (and in the sentence
        # of a job that ends in its freeze); third review: no test held this one.
        execution._save(self.job / "public.json", {"status": "running", "phase": "freezing", "events": []})
        error = CheckExecutorUnavailable("the node wrote no result (the batch ended node_fail) (see check-batches/"
                                         + "a" * 32 + "/batch.log)")
        execution.checks_moved(self.job)({"kind": "local"}, error)
        [event] = execution._read(self.job / "public.json")["events"]
        self.assertEqual(event["codes"], ["checks_moved_here"])
        self.assertIn("could not be used (the node wrote no result (the batch ended node_fail) (see <path>)). The job's "
                      "contract is not sealed yet", event["message"])
        self.assertEqual(event["message"].count("("), event["message"].count(")"))

    def test_an_answer_that_cannot_be_read_names_no_end_the_scheduler_did_not_say(self):
        # The answer lies in the batch's folder and is no answer (half a file). Second review: the job then
        # said "the node wrote no result (the batch ended completed)"; no scheduler had said how it ended.
        class Half(Lossy):
            def __call__(self, argv):
                try:
                    return super().__call__(argv)
                finally:
                    if argv[0] == "sbatch":
                        (Path(argv[-1]).parent / "result.json").write_text('{"value": [')
        scheduler = Half(late=10 ** 9)
        with self.assertRaisesRegex(CheckExecutorUnavailable,
                                    r"^the node wrote no result \(see check-batches/[0-9a-f]+/batch\.log\)$") as raised:
            self.run_checks(scheduler)
        self.assertEqual(raised.exception.cause, check_executor.NO_RESULT)
        [name] = scheduler.names()
        self.assertEqual(scheduler.by_name("scancel"), [name])

    def test_what_the_scheduler_said_is_cut_and_not_the_end_of_the_sentence(self):
        # A public record keeps 300 characters of a reason. Before, a long message of the scheduler's
        # pushed out what this module says after it: that the scheduler showed no job, in how many submissions.
        long = "sbatch: error: " + "the site's banner goes on " * 20 + "Socket timed out on send/recv operation"
        scheduler = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: " + long)
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            self.run_checks(scheduler)
        public = execution.public_reason(str(raised.exception))
        self.assertTrue(public.endswith("and the scheduler showed no job of the batch's name in the 120 s after (so it went "
                                        "in each of its 3 submissions, each a batch of its own)"), public)
        self.assertIn("the site's banner goes on the site's banner goes on", public)
        self.assertEqual(raised.exception.cause, check_executor.UNANSWERED)

    def test_a_batch_is_waited_for_from_before_its_record_exists(self):
        # A reap of this process (another thread that submits at that moment) takes a record without the
        # scheduler's id that nobody waits for as left behind, cancels its name and removes its request.
        saved, real = [], check_executor._save

        def save(path, value):
            if Path(path).name == "job.json":
                saved.append(Path(path).parent.name in check_executor._WAITING)
            return real(path, value)
        with patch.object(check_executor, "_save", save):
            self.run_checks(fakes.Scheduler())
        # The record before the scheduler is asked, and with the scheduler's id; then, the wait over, its closing.
        self.assertEqual(saved, [True, True, False])
        self.assertEqual(check_executor._WAITING & {folder.name for folder in self.batches()}, set())

    def test_a_record_that_is_no_record_is_skipped(self):
        # JSON, and no object: a file edited by hand. Before: AttributeError from the reap, which a
        # resumed freeze now makes as it starts, so that such a job could not be launched at all.
        for index, text in enumerate(("[]", "null", "7", '"x"')):
            folder = self.job / check_executor.BATCHES / ("odd-%d" % index)
            folder.mkdir(parents=True)
            (folder / "job.json").write_text(text)
        scheduler = fakes.Scheduler()
        with patch.object(check_executor, "_command", scheduler):
            check_executor.reap(self.config, everything=True)
            check_executor.release(self.config)
            executor = SlurmExecutor(self.config)
            self.assertEqual((executor.left(), executor._servers(0)), (False, []))
        self.assertEqual(scheduler.calls, [])
        self.assertEqual([item["status"] for item in self.run_checks(fakes.Scheduler())], ["passed"])

    def test_a_request_is_sent_again_only_when_the_scheduler_said_that_it_has_no_job_of_the_name(self):
        # The scheduler took the batch, which runs, and then does not answer when it is asked for it
        # (a controller that restarts); when the time for the question is over it takes the cancel.
        # The job of that name is being ended, which takes a scheduler some seconds: sent again now,
        # the request would run beside it in the job's trees.
        class Returning(Lossy):
            def __call__(self, argv):
                if argv[0] == "squeue" and "--states=all" in argv:
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: squeue")
                return super().__call__(argv)
        scheduler = Returning(pending=True)  # taken, and not run to its answer when the job gives the question up
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not answer for 300 s") as raised:
            self.run_checks(scheduler)
        self.assertEqual(raised.exception.cause, check_executor.SCHEDULER_SILENT)
        [name] = scheduler.names()  # one submission
        self.assertEqual(scheduler.by_name("scancel"), [name])  # taken
        [record] = self.records().values()
        self.assertEqual((record["ended"], record["unanswered"]), (True, True))

    def test_a_scheduler_that_does_not_show_the_batch_while_it_is_silent_is_given_the_time(self):
        # Asked for the batch, the scheduler does not answer for three minutes (a controller that
        # restarts) and then shows the job: silence says nothing, so the time for the question runs on.
        class Restarting(Lossy):
            def __call__(self, argv):
                if argv[0] == "squeue" and "--states=all" in argv and self.asked.get(named(argv), 0) < 90:
                    self.asked[named(argv)] = self.asked.get(named(argv), 0) + 1
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: squeue")
                return super().__call__(argv)
        scheduler = Restarting(pending=True)  # the batch waits in the queue: only the scheduler can say that it exists
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            self.run_checks(scheduler)
        # It was found, three minutes in, and waited for as a batch that answered: cancelled by its id at the queue limit.
        self.assertEqual((len(scheduler.names()), scheduler.ran("scancel")), (1, [["scancel", "4711"]]))
        self.assertGreater(self.clock.now, check_executor.RECONCILE_SECONDS)
        # One that stays silent for longer than a scheduler may is given up, as a scheduler that stopped answering.
        class Gone(Lossy):
            def __call__(self, argv):
                if argv[0] in ("squeue", "scancel"):
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: " + argv[0])
                return super().__call__(argv)
        self.clock.now, scheduler = 0.0, Gone(pending=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not answer for 300 s") as raised:
            self.run_checks(scheduler)
        self.assertEqual(raised.exception.cause, check_executor.SCHEDULER_SILENT)
        self.assertEqual(len(scheduler.names()), 1)  # the cancel was not taken: nothing goes out beside it
        self.assertGreater(self.clock.now, check_executor.UNANSWERED_SECONDS)

    def test_an_interrupt_while_the_scheduler_is_asked_leaves_a_record_that_is_asked_about_again(self):
        class Interrupted(fakes.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    self.calls.append(argv)
                    raise KeyboardInterrupt
                return super().__call__(argv)
        scheduler = Interrupted()
        with self.assertRaises(KeyboardInterrupt):
            self.run_checks(scheduler)
        [record] = self.records().values()
        self.assertEqual((record["ended"], record["unanswered"]), (True, True))
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "--name=" + record["name"]]])
        later = fakes.Scheduler()
        with patch.object(check_executor, "_command", later):
            check_executor.reap(self.config)
        self.assertEqual(later.ran("scancel"), [["scancel", "--name=" + record["name"]]])

    def test_a_submission_beside_the_jobs_own_request_is_not_sent_again(self):
        # A batch that is sent again without a node of another kind is an attempt beside the job's own
        # request: when the scheduler does not answer it, the attempts are over, as when it refuses
        # one, and the job's own request follows, which is the one that is sent again.
        self.resolve(node={**fakes.HERE, "cpu": "the probe's CPU model"}, avoid=["cpu-b07"])
        scheduler = Lossy(taken=False)
        self.assertEqual([item["status"] for item in self.run_checks(scheduler)], ["passed"])
        attempt, own = scheduler.ran("sbatch")
        self.assertIn("--exclude=cpu-b07", attempt)
        self.assertFalse(any(part.startswith("--exclude") for part in own))
        # Cancelled by its name when it was closed, and once more as the job's own request went out (reap).
        self.assertEqual(scheduler.by_name("scancel"), [named(attempt)] * 2)
        self.assertEqual(len(scheduler.by_name("squeue")), int(check_executor.RECONCILE_SECONDS / check_executor.POLL_SECONDS) + 1)

    def test_the_jobs_own_request_does_not_go_out_beside_an_attempt_that_may_be_alive(self):
        # The attempt got no answer and the scheduler did not take the cancel of its name (or did not say
        # that it has no such job): it may have been taken. Before this rule the attempts ended as after a
        # refusal and the job's own request followed: two batches of one request.
        class Gone(Lossy):  # it took the batch, and answers nothing after that
            def __call__(self, argv):
                if argv[0] in ("squeue", "scancel"):
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: " + argv[0])
                return super().__call__(argv)
        for scheduler in (Gone(pending=True), Lossy(taken=False, deaf=True)):
            with self.subTest(taken=scheduler.taken):
                self.resolve(node={**fakes.HERE, "cpu": "the probe's CPU model"}, avoid=["cpu-b07"])
                with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
                    self.run_checks(scheduler)
                [attempt] = scheduler.ran("sbatch")
                self.assertIn("--exclude=cpu-b07", attempt)
                record = next(record for record in self.records().values() if record["name"] == named(attempt))
                self.assertNotIn("ended", record)  # open: asked about again

    def test_silence_is_tolerated_by_time(self):
        # Before: five unanswered polls in a row ended the wait, ten seconds where each failed at once.
        polls = int(200 / check_executor.POLL_SECONDS)
        self.assertGreater(polls, 5)
        quiet = Quiet(silent=polls)  # 200 seconds of a scheduler that does not answer, then the batch runs
        self.assertEqual([item["status"] for item in self.run_checks(quiet)], ["passed"])
        self.assertEqual(quiet.ran("scancel"), [])
        self.clock.now, gone = 0.0, Quiet()
        with self.assertRaisesRegex(CheckExecutorUnavailable, "stopped answering while the batch waited") as raised:
            self.run_checks(gone)
        self.assertEqual(raised.exception.cause, check_executor.SCHEDULER_SILENT)
        self.assertGreater(self.clock.now, check_executor.UNANSWERED_SECONDS)
        self.assertLess(self.clock.now, check_executor.UNANSWERED_SECONDS + 3 * check_executor.POLL_SECONDS)
        self.assertEqual(gone.ran("scancel"), [["scancel", "4711"]])
        # Silence that is broken counts anew: two spells of 200 seconds are no 400.
        class Twice(Quiet):
            def __call__(self, argv):
                if argv[0] == "squeue" and self.questions == polls:
                    self.questions += 1
                    self.calls.append(argv)
                    return "PENDING\n"
                if argv[0] == "squeue" and self.questions == 2 * polls:
                    self.quiet = 0
                return super().__call__(argv)
        self.clock.now = 0.0
        self.assertEqual([item["status"] for item in self.run_checks(Twice())], ["passed"])
        self.assertGreater(self.clock.now, check_executor.UNANSWERED_SECONDS)


class ServedSubmissionTests(unittest.TestCase):
    """Allocations that stay for the job's next batch (keep_alive), which run as processes here."""
    run_checks, folders, failing = fakes.ServingTests.run_checks, fakes.ServingTests.folders, fakes.ServingTests.failing

    def setUp(self):
        fakes.ServingTests.setUp(self)
        for patcher in (patch.object(check_executor, "RECONCILE_SECONDS", 0.5),
                        patch.object(check_executor, "RESUBMIT_SECONDS", 0.01)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def use(self, scheduler):
        self.scheduler.stop()
        self.scheduler = scheduler
        patcher = patch.object(check_executor, "_command", scheduler)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(scheduler.stop)
        return scheduler

    def test_an_allocation_the_scheduler_started_without_an_answer_serves_the_batch_and_the_next(self):
        scheduler = self.use(Lossy())
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        self.assertEqual((len(scheduler.names()), scheduler.ran("scancel")), (1, []))
        [allocation] = self.folders()
        self.assertEqual(scheduler.served(allocation), ["run_each"] * 2)
        record = json.loads((allocation / "job.json").read_text())
        self.assertEqual((record["job_id"], record["serving"], record.get("unanswered")), ("4711", True, None))
        # And the launch's end ends it by that id, like any allocation it kept.
        check_executor.release(self.config)
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "4711"]])

    def test_an_allocation_that_started_unseen_is_gone_before_the_request_goes_out_again(self):
        # The scheduler took the submission and never showed the job in the time it was asked for: its
        # allocation runs. It is cancelled by the name before the second batch is submitted, so the
        # two are never alive together.
        scheduler = self.use(Lossy(late=10 ** 9))
        slow = {**fakes.passing("slow"), "argv": [sys.executable, "-B", "-c", "import time; time.sleep(2)"]}
        self.assertEqual([item["status"] for item in self.run_checks(slow)], ["passed"])  # no answer while it is looked for
        first, second = scheduler.names()
        self.assertEqual(scheduler.alive, [0, 0])  # at the second submission nothing of the first ran any more
        self.assertEqual(scheduler.by_name("scancel"), [first])
        unseen = next(folder for folder in self.folders() if json.loads((folder / "job.json").read_text())["name"] == first)
        self.assertEqual((json.loads((unseen / "job.json").read_text())["ended"], (unseen / "request.json").exists()),
                         (True, False))

    def test_an_allocation_that_answered_unseen_is_read_and_closed_by_its_name(self):
        # The scheduler took the submission, never shows the job, and the allocation ran the batch: its
        # answer is the batch's result. Its id never became known, so no next batch can be handed to it:
        # it is cancelled by the name, and the next batch gets an allocation of its own.
        scheduler = self.use(Lossy(late=10 ** 9))
        with patch.object(check_executor, "RECONCILE_SECONDS", 30.0):
            self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [name] = scheduler.names()  # one submission: nothing is sent again for a batch that answered
        self.assertEqual(scheduler.by_name("scancel"), [name])
        [process] = scheduler.serving.values()
        self.assertIsNotNone(process.poll())  # the allocation is gone
        self.assertEqual(self.folders(), [])
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        self.assertEqual(len(scheduler.names()), 2)

    def test_the_time_rule_is_for_an_answer_and_not_for_what_leaves_the_submission_open(self):
        # A message that names a QOS or a policy (a site's banner) beside a failure to get through is no
        # refusal of the time. Before: the same batch was submitted a second time for its own time, while
        # the first submission may have been taken: two allocations under one name.
        scheduler = self.use(Lossy(said="Scheduler command failed: sbatch: sbatch: info: jobs of QOS normal follow the "
                                        "usage policy\nsbatch: error: Batch job submission failed: Socket timed out on "
                                        "send/recv operation"))
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [submitted] = scheduler.ran("sbatch")
        self.assertIn("--time=13", submitted)  # the allocation's longer time, asked once
        self.assertEqual(set(scheduler.by_name("squeue")), {named(submitted)})
        self.assertEqual(scheduler.ran("scancel"), [])

    def test_a_refusal_of_the_longer_time_behind_words_that_leave_it_open_still_gets_the_batchs_own_time(self):
        # An allocation that stays asks for longer than its batch needs; a limit of the account refuses that,
        # and the batch's own time is asked for next, as always. Second review: with a word of the no-answer
        # list anywhere in what the client printed (a site's notice), the longer time went out three times and
        # the job paused, where main ran the batch at the second request. Nothing is sent beside a batch that
        # may have been taken; once the scheduler said that it has none of the name, the batch's own time is asked.
        for index, said in enumerate((
                "sbatch: NOTICE: /scratch is temporarily unavailable\nsbatch: error: Batch job submission failed: Requested "
                "time limit is invalid (missing or exceeds some limit)",
                "sbatch: error: the time limit asked is over the partition's timeout for your account")):
            with self.subTest(said=said):
                scheduler = self.failing(said)  # the account may run a job eight minutes
                patcher = patch.object(check_executor, "_command", scheduler)
                patcher.start()
                self.addCleanup(patcher.stop)
                self.addCleanup(scheduler.stop)
                self.assertEqual([item["status"] for item in self.run_checks(keep_alive=60 - index)], ["passed"])
                first, second = scheduler.ran("sbatch")
                self.assertEqual((first[-2], second[-2]), ("--time=13", "--time=6"))
                self.assertNotEqual(named(first), named(second))  # another batch: the first was looked for and cancelled
                self.assertEqual([argv for argv in scheduler.ran("scancel") if named(argv) == named(first)],
                                 [["scancel", "--name=" + named(first)]])
                self.assertIn(["squeue", "--noheader", "--name=" + named(first), "--states=all", "--format=%i"], scheduler.calls)

    def test_the_batchs_own_time_is_asked_again_too_where_the_client_fails_at_that_request(self):
        class Capped(fakes.Scheduler):
            """It refuses more than eight minutes, and its client cannot read the configuration once after that."""
            def __init__(self):
                super().__init__()
                self.failed = []

            def __call__(self, argv):
                minutes = next((int(part.split("=", 1)[1]) for part in argv if part.startswith("--time=")), 0)
                if argv[0] == "sbatch" and minutes > 8:
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: "
                                       "Requested time limit is invalid (missing or exceeds some limit)")
                if argv[0] == "sbatch" and not self.failed:
                    self.failed.append(argv)
                    raise client_failed()
                return super().__call__(argv)
        scheduler = self.use(Capped())
        with patch.object(check_executor, "CLIENT_SECONDS", 0.01):
            self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        first, second = scheduler.ran("sbatch")
        self.assertEqual((first[-2], second[-2], scheduler.failed), ("--time=13", "--time=6", [second]))
        self.assertEqual(scheduler.ran("scancel"), [])

    def test_a_client_that_never_asked_is_no_refusal_of_the_longer_time_whatever_a_notice_before_it_says(self):
        # A site's notice that names a QOS stands before the client's own lines. Before: after the four starts
        # for the allocation's longer time, the batch's own time was asked for with four more, 520 s in all,
        # and the error still spoke of four starts over 260 s.
        scheduler = self.use(Unconfigured(times=99, said="NOTICE: QOS normal changes tonight, see the usage policy\n"
                                                         + NO_CONFIGURATION))
        with patch.object(check_executor, "CLIENT_SECONDS", 0.01), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "each of the 4 times it was started"):
            self.run_checks()
        self.assertEqual([argv[-2] for argv in scheduler.failed], ["--time=13"] * check_executor.CLIENT_TRIES)

    def test_an_allocation_read_without_its_id_keeps_its_folder_and_record_while_its_cancel_is_not_taken(self):
        # The answer was read from the folder, the scheduler's id of the allocation never became known, and
        # the scheduler does not take the cancel by the name: the allocation lives. Its record stays open and
        # its folder stays, so that the job's next batch, or a recovery, asks again by the name.
        scheduler = self.use(Lossy(late=10 ** 9, deaf=True))
        with patch.object(check_executor, "RECONCILE_SECONDS", 30.0):
            self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [name] = scheduler.names()
        [left] = self.folders()
        record = json.loads((left / "job.json").read_text())
        self.assertEqual((record["name"], record.get("job_id"), record.get("ended"), (left / "request.json").exists()),
                         (name, None, None, False))
        [process] = scheduler.serving.values()
        self.assertIsNone(process.poll())  # it lives on
        self.assertEqual(SlurmExecutor(self.config, command=scheduler)._servers(0), [])  # and is handed no batch
        taking = self.use(fakes.Scheduler())
        check_executor.reap(self.config)
        self.assertEqual(taking.ran("scancel"), [["scancel", "--name=" + name]])
        self.assertTrue(json.loads((left / "job.json").read_text())["ended"])

    def test_a_batch_left_open_is_asked_about_again_by_the_process_that_left_it(self):
        # The scheduler gave no answer and did not take the cancel: the record stays open. It is the record
        # of an allocation that would have stayed (keep_alive), of this very process, and has no id of the
        # scheduler's. Before: taken for an allocation this process keeps for its next batch, it was never
        # asked about again by its own worker, neither by its next batch nor at the end of its launch.
        scheduler = self.use(Lossy(lost=99, taken=False, deaf=True))
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            self.run_checks()
        [name] = scheduler.names()
        [left] = self.folders()
        record = json.loads((left / "job.json").read_text())
        self.assertEqual((record["serving"], record.get("job_id"), record.get("ended")), (True, None, None))
        later = self.use(fakes.Scheduler())
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])  # the job's next batch asks first
        self.assertEqual(later.ran("scancel"), [["scancel", "--name=" + name]])
        self.assertTrue(json.loads((left / "job.json").read_text())["ended"])
        self.assertFalse(SlurmExecutor(self.config, command=later)._servers(0) == [])  # and its own allocation is kept

    def test_an_allocation_that_starts_without_its_request_ends_at_once(self):
        # What the scheduler starts after the job gave a batch up finds no request. Before: it answered
        # that and then waited for the job's next batch, which never comes to it, for its whole
        # keep_alive (fifteen minutes for a pair's main job).
        batch = self.base / "given-up"
        batch.mkdir()
        started = time.monotonic()
        check_worker.serve([str(batch), "600", "3600"])
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue((batch / "closed").is_file())
        self.assertEqual(json.loads((batch / "result.json").read_text()), {"failed": "the request could not be read on the node"})
        self.assertEqual((batch / "served.log").exists(), False)  # it was asked to run nothing

    def test_a_scheduler_that_is_silent_under_a_served_batch_is_tolerated_by_time(self):
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [allocation] = self.folders()
        slow = {**fakes.passing("slow"), "argv": [sys.executable, "-B", "-c", "import time; time.sleep(1.5)"]}

        class Silent:
            """The scheduler of the tests, which stops answering questions about a job."""
            def __init__(self, scheduler):
                self.scheduler, self.questions = scheduler, 0

            def __call__(self, argv):
                if argv[0] == "squeue":
                    self.questions += 1
                    raise RuntimeError("Scheduler command timed out: squeue")
                return self.scheduler(argv)
        clock = fakes.Steady()

        def sleep(seconds):  # two seconds on the executor's clock for each look, while the node gets real time to run
            clock.now += 2.0
            time.sleep(0.05)
        silent = Silent(self.scheduler)
        executor = SlurmExecutor(self.config, command=silent, sleep=sleep, clock=clock)
        # Before: the sixth unanswered poll ended the wait, and with it the allocation.
        value = executor._send((allocation, "4711"), {"function": "run_each", "arguments": {
            "root": str(self.root), "checks": [slow], "stop": None}, "environment": dict(os.environ), "workers": 1}, 600)
        self.assertEqual([item["status"] for item in value["value"]], ["passed"])
        self.assertGreater(silent.questions, 6)
        self.assertEqual(self.scheduler.ran("scancel"), [])
        # Silent for longer than UNANSWERED_SECONDS: the batch is given up and its allocation cancelled.
        long = {**fakes.passing("long"), "argv": [sys.executable, "-B", "-c", "import time; time.sleep(60)"], "timeout": 120}
        clock.now = 0.0
        with self.assertRaisesRegex(CheckExecutorUnavailable, "stopped answering while the batch ran") as raised:
            executor._send((allocation, "4711"), {"function": "run_each", "arguments": {
                "root": str(self.root), "checks": [long], "stop": None}, "environment": dict(os.environ), "workers": 1}, 600)
        self.assertEqual(raised.exception.cause, check_executor.SCHEDULER_SILENT)
        self.assertGreater(clock.now, check_executor.UNANSWERED_SECONDS)
        self.assertEqual(self.scheduler.ran("scancel"), [["scancel", "4711"]])


class LateUnderMemory(fakes.Late):
    """The suite's late scheduler, which says of a batch that has ended that memory ended it: a scheduler that
    counts the end of one process for its memory calls the whole job so, whatever the batch wrote."""

    def __call__(self, argv):
        value = super().__call__(argv)
        return "OUT_OF_MEMORY\n" if argv[0] == "squeue" and value == "" else value


class CauseTests(unittest.TestCase):
    """Each way a batch ends without its answer says which it was (CheckExecutorUnavailable.cause)."""
    resolve, batches = fakes.NodeTests.resolve, fakes.NodeTests.batches

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.resolve()

    def cause(self, scheduler, seconds=10):
        clock = fakes.Clock()
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            executor.call("run_each", seconds, root=str(self.root), checks=[fakes.passing("a")], stop=None)
        return raised.exception.cause

    def test_what_kept_a_batch_from_its_answer_is_named(self):
        self.assertEqual(self.cause(fakes.Scheduler(pending=True)), check_executor.QUEUE_LIMIT)
        self.assertEqual(self.cause(fakes.Scheduler(refuse=True)), check_executor.REFUSED)
        self.assertEqual(self.cause(fakes.Scheduler(lose_result=True)), check_executor.NO_RESULT)
        self.assertEqual(self.cause(fakes.Scheduler(pending=True, silent=True)), check_executor.SCHEDULER_SILENT)
        self.assertEqual(self.cause(Lossy(lost=99, taken=False)), check_executor.UNANSWERED)
        self.assertEqual(self.cause(fakes.Scheduler(lose_result=True, ended="TIMEOUT\n")), check_executor.RAN_OUT)
        self.assertEqual(self.cause(fakes.Scheduler(lose_result=True, ended="OUT_OF_MEMORY\n")), check_executor.OUT_OF_MEMORY)
        # Anything else names none: no scheduler, a batch that could not be written.
        self.assertIsNone(CheckExecutorUnavailable("check_executor slurm cannot be used: no partition is up").cause)
        self.assertIsNone(check_executor.NoGpuHere("this machine has none").cause)
        self.assertEqual(set(check_executor.CAUSES), {
            check_executor.UNANSWERED, check_executor.REFUSED, check_executor.QUEUE_LIMIT, check_executor.ALLOCATION_ENDED,
            check_executor.SCHEDULER_SILENT, check_executor.NO_RESULT, check_executor.RAN_OUT, check_executor.SEVERAL_JOBS,
            check_executor.NOT_SENT, check_executor.OUT_OF_MEMORY})

    def ended(self, scheduler, function="run_each", **settings):
        """The error of a batch of four checks in a job of the check_executor ``settings``; ``function``: the
        owner's checks, one after another ("run_each"), a baseline's, in copies ("baseline"), a comparison's
        that names no check for a copy ("comparison"), or a knockout matrix of sixteen leaves at once."""
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, **settings}
        clock = fakes.Clock()
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        checks = [fakes.passing(name) for name in "abcd"]
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            if function == "run_each":
                executor.call("run_each", 10, root=str(self.root), checks=checks[:1], stop=None)
            elif function == "knockouts":
                executor.call("knockouts", 600, measured=30, again=False, root=str(self.root), plan={}, checks={},
                              results={}, inputs={}, snapshot={}, policy={"max_workers": 16}, budget=0)
            else:
                executor.call("_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                              **({"repeat_light": [2, 60], "probe_copies": True} if function == "baseline" else {}))
        return raised.exception

    def test_a_batch_ended_for_its_memory_is_sent_once_more_with_half_the_checks_at_once_and_the_same_memory(self):
        # Before: "the node wrote no result (the batch ended out_of_memory)", told to the job's owner as a batch
        # that ended without a result, with a resume as the advice: nothing named memory, and nothing was tried.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        scheduler, clock, said = fakes.EndedForMemory("OUT_OF_MEMORY"), fakes.Clock(), []
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        checks = [fakes.passing(name) for name in "abcd"]
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts))):
            value = executor.call("_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                                  repeat_light=[2, 60], probe_copies=True)
        # The second batch answered, and its answer is the batch's: four checks, each settled in a copy there.
        self.assertEqual([(item["status"], item.get("ran_in")) for item in value], [("passed", "copy")] * 4)
        # Half of what the first ran at once (its four checks: the job's sixteen workers had no more to run), in
        # the memory the first had, and no third request.
        self.assertEqual([request["workers"] for request in scheduler.sent], [16, 2])
        self.assertEqual(scheduler.asked("--mem"), ["65536M", "65536M"])
        # The job says so, once: its record shows two requests for one batch.
        self.assertEqual(said, [("halved", {"function": "_run_checks", "checks": 4, "memory_mb": 65536, "at_once": 4,
                                            "fewer": 2})])
        # An odd number is halved downwards, and two become one.
        self.assertEqual([executor._fewer({"function": "_run_checks"}, first // 2)["workers"] for first in (2, 3, 5, 16)],
                         [1, 1, 2, 8])
        # What a batch runs at once is what goes into copies there: of a comparison's checks those a baseline
        # marked, never a designed file of a compiled language, and no more than the node has check workers.
        def at_once(checks, **arguments):
            return executor._checks_at_once({"function": "_run_checks", "arguments": {"checks": checks, **arguments}})
        compiled = {"name": "built", "argv": [verification.COMPILED, "check", "cpp", "tests/designed.cpp"]}
        self.assertEqual([at_once(checks, parallel=["a", "c"]), at_once(checks, parallel=[]), at_once(checks),
                          at_once([*checks, compiled], probe_copies=True), at_once([compiled, compiled], probe_copies=True),
                          at_once(checks * 6, probe_copies=True)], [2, 1, 1, 4, 1, 16])
        self.assertEqual(executor._checks_at_once({"function": "_run_checks", "workers": 3,
                                                   "arguments": {"checks": checks, "probe_copies": True}}), 3)

    def test_a_batch_ended_for_its_memory_twice_stops_the_job_with_both_numbers(self):
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        error = self.ended(scheduler, "baseline", workers=16)
        self.assertEqual((error.cause, error.at_once, error.memory), (check_executor.OUT_OF_MEMORY, (4, 2), 65536))
        self.assertRegex(str(error), r"^the scheduler ended the batch for its memory, and again when it was sent once more "
                                     r"with half the checks at once: its processes held more than the 65536 MB it had asked "
                                     r"for with 4 checks at once and with 2 \(see check-batches/[0-9a-f]+/batch\.log\)$")
        self.assertEqual(len(scheduler.ran("sbatch")), 2)  # one more request, and no ladder
        self.assertEqual(scheduler.asked("--mem"), ["65536M", "65536M"])
        # A knockout matrix is halved by its pool, and asks for the memory its first request had: by itself a
        # matrix of eight leaves at once would ask for less.
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        error = self.ended(scheduler, "knockouts")
        self.assertEqual((error.cause, error.at_once), (check_executor.OUT_OF_MEMORY, (16, 8)))
        self.assertEqual([request["arguments"]["policy"]["max_workers"] for request in scheduler.sent], [16, 8])
        self.assertEqual(scheduler.asked("--mem"), ["65536M", "65536M"])
        self.assertIn("more than the 65536 MB it had asked for with 16 checks at once and with 8", str(error))
        # The owner's memory is what both asked for, and what the error names.
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        error = self.ended(scheduler, "baseline", workers=16, memory_mb=2048)
        self.assertIn("more than the 2048 MB it had asked for with 4 checks at once and with 2", str(error))
        self.assertEqual(scheduler.asked("--mem"), ["2048M", "2048M"])

    def test_a_batch_that_runs_its_checks_one_at_a_time_is_not_sent_again(self):
        # Nothing can be halved: the cause applies at once, and what the executor says tells why no second
        # request was made.
        for function, settings in (("run_each", {"workers": 16}), ("comparison", {"workers": 16}), ("baseline", {})):
            with self.subTest(function=function):
                scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
                error = self.ended(scheduler, function, **settings)
                self.assertEqual((error.cause, error.at_once), (check_executor.OUT_OF_MEMORY, (1,)))
                self.assertRegex(str(error), r"^the scheduler ended the batch for its memory: its processes held more than "
                                             r"the (65536|32768) MB it had asked for, with its checks one at a time "
                                             r"\(see check-batches/[0-9a-f]+/batch\.log\)$")
                self.assertEqual(len(scheduler.ran("sbatch")), 1)

    def test_any_other_end_of_a_batch_is_what_it_was_also_of_the_one_that_was_sent_again(self):
        # A batch that ended for another reason is not sent again.
        scheduler = fakes.EndedForMemory("NODE_FAIL")
        self.assertEqual(self.ended(scheduler, "baseline", workers=16).cause, check_executor.NO_RESULT)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)
        # The second request's own end is raised as it is: no cause of memory, and no third request.
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "NODE_FAIL")
        error = self.ended(scheduler, "baseline", workers=16)
        self.assertEqual((error.cause, len(scheduler.ran("sbatch"))), (check_executor.NO_RESULT, 2))
        self.assertRegex(str(error), r"^the node wrote no result \(the batch ended node_fail\)")
        # A batch that answered is its answer, whatever the scheduler says of how the job ended: where one
        # process of a check was ended and the node's worker lived, that check did not pass there, and the
        # batch's answer stands.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        clock, scheduler = fakes.Clock(), fakes.Scheduler(ended="OUT_OF_MEMORY\n")
        answered = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        self.assertEqual([item["status"] for item in answered.call(
            "_run_checks", 60, root=str(self.root), checks=[fakes.passing("a"), fakes.passing("b")], inputs={}, blocked=[],
            parallel=[], repeat_light=[2, 60], probe_copies=True)], ["passed", "passed"])
        self.assertEqual(len(scheduler.ran("sbatch")), 1)

    def state(self):
        return json.loads((self.job / check_executor.STATE).read_text())

    def test_a_job_keeps_the_number_of_a_halved_batch_that_answered_and_sends_its_later_batches_with_no_more(self):
        # Before: nothing of it was kept. Each later batch of the job went out with the full number, was ended,
        # and went out once more: three batches were six requests and three events, each waited in the queue
        # twice, and what a baseline marked with half of them beside each other was then run with all of them.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        before = self.state()
        scheduler, clock, said = fakes.EndedForMemory("OUT_OF_MEMORY"), fakes.Clock(), []
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        checks = [fakes.passing(name) for name in "abcd"]

        def batch(checks, **more):
            return executor.call("_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], **more)
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts))):
            batch(checks, parallel=[], repeat_light=[2, 60], probe_copies=True)  # a baseline: ended, then two at once
            # The number is with the job, for its batches of checks, and nothing else of its state changed.
            self.assertEqual(self.state(), {**before, check_executor.FEWER: {"checks": 2}})
            values = [batch(checks, parallel=[], repeat_light=[2, 60], probe_copies=True),  # the next baseline
                      batch(checks, parallel=[], probe_copies=True),  # a trial
                      batch(checks, parallel=list("abcd")),  # a comparison of the checks a baseline marked
                      batch(checks[:2], parallel=[], probe_copies=True),  # two checks: no more than the number anyway
                      batch(checks, parallel=[])]  # a comparison in the tree: one at a time
        self.assertEqual([[item["status"] for item in value] for value in values],
                         [["passed"] * 4] * 3 + [["passed"] * 2, ["passed"] * 4])
        # One request each, with two at once from the start and without being ended first; the two batches that
        # run no more than that go out as they always did.
        self.assertEqual([request["workers"] for request in scheduler.sent], [16, 2, 2, 2, 2, 16, 16])
        self.assertEqual(scheduler.asked("--mem"), ["65536M"] * 7)  # the job's memory, whatever the number
        # Said once, by the batch that was halved.
        self.assertEqual(said, [("halved", {"function": "_run_checks", "checks": 4, "memory_mb": 65536, "at_once": 4,
                                            "fewer": 2})])
        # The matrix is another kind: its pool is not the check workers', and it goes out as it was given.
        with self.assertRaises(CheckExecutorUnavailable):  # a matrix of no plan answers nothing: its request counts
            executor.call("knockouts", 600, measured=30, again=False, root=str(self.root), plan={}, checks={}, results={},
                          inputs={}, snapshot={}, policy={"max_workers": 16}, budget=0)
        self.assertEqual(scheduler.sent[-1]["arguments"]["policy"]["max_workers"], 16)
        self.assertEqual(self.state()[check_executor.FEWER], {"checks": 2})

    def test_a_job_of_which_no_batch_was_halved_keeps_nothing_and_sends_what_it_always_sent(self):
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        before = (self.job / check_executor.STATE).read_bytes()
        scheduler, clock = fakes.EndedForMemory(), fakes.Clock()
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        with patch.object(executor, "_submit", wraps=executor._submit) as submitted, \
                patch.object(executor, "_checks_at_once", side_effect=AssertionError("nothing is to be counted")):
            for _ in range(2):
                executor.call("_run_checks", 60, root=str(self.root), checks=[fakes.passing("a"), fakes.passing("b")],
                              inputs={}, blocked=[], parallel=[], probe_copies=True)
        self.assertEqual((self.job / check_executor.STATE).read_bytes(), before)  # byte for byte what the job resolved
        # Each request is what the job sent before it could keep anything: the caller's batch as it was given,
        # no memory named for it (the submission asks for the batch's own), the job's workers for the node.
        self.assertEqual([(call.args[0], call.kwargs["memory"]) for call in submitted.call_args_list], [({
            "function": "_run_checks", "arguments": {
                "root": str(self.root), "checks": [fakes.passing("a"), fakes.passing("b")], "inputs": {}, "blocked": [],
                "parallel": [], "probe_copies": True}}, None)] * 2)
        self.assertEqual(([request["workers"] for request in scheduler.sent], scheduler.asked("--mem")),
                         ([16, 16], ["65536M"] * 2))

    def test_a_matrix_that_was_halved_and_answered_is_kept_apart_and_the_next_asks_for_the_memory_it_was_given_for(self):
        # The job's memory follows what it runs at once, and a matrix whose policy is its own counts by that
        # policy: with the kept eight in its policy the next matrix would ask for half the memory the halved
        # one answered in. It asks for what it would have asked as it was given.
        executor, sent = SlurmExecutor(self.config, command=fakes.unreachable), []

        def submit(request, seconds, probe=False, measured=None, guessed=False, memory=None):
            sent.append((request["arguments"]["policy"]["max_workers"], memory))
            if len(sent) in (1, 4):  # the first matrix as it was given, and the third as the job sent it
                raise SlurmExecutor._held_too_much(None, "a" * 32)
            return {"value": {}, "node": fakes.HERE}
        matrix = {"root": str(self.root), "plan": {}, "checks": {}, "results": {}, "inputs": {}, "snapshot": {},
                  "policy": {"max_workers": 16}, "budget": 0}
        with patch.object(executor, "_submit", submit):
            executor.call("knockouts", 600, measured=30, again=False, **matrix)
            self.assertEqual(self.state()[check_executor.FEWER], {"knockouts": 8})
            executor.call("knockouts", 600, measured=30, again=False, **matrix)
        self.assertEqual(sent, [(16, None), (8, 65536), (8, 65536)])
        self.assertEqual(executor._memory({"function": "knockouts", "arguments": {"policy": {"max_workers": 8}}}), 32768)
        # A matrix that goes out with the kept eight and is ended all the same: once more with four, in the
        # memory it had asked for (not what eight or four ask by themselves), and four is what the job keeps.
        with patch.object(executor, "_submit", submit):
            executor.call("knockouts", 600, measured=30, again=False, **matrix)
        self.assertEqual((sent[3:], self.state()[check_executor.FEWER]), ([(8, 65536), (4, 65536)], {"knockouts": 4}))
        self.resolve(**{check_executor.FEWER: {"knockouts": 8}})
        self.assertEqual(matrix["policy"], {"max_workers": 16})  # the caller's policy is its own
        # A batch of checks is another kind: the matrix's number is not its check workers'.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        copies = {"function": "_run_checks", "arguments": {"checks": [fakes.passing(name) for name in "abcdefghijkl"],
                                                             "probe_copies": True}}
        workers = SlurmExecutor(self.config, command=fakes.unreachable)
        self.assertEqual((workers._checks_at_once(copies), workers._kept_fewer(copies, self.state())), (12, None))
        self.assertEqual(workers._kept_fewer(copies, {**self.state(), check_executor.FEWER: {"checks": 5}}), 5)
        # A number that is no count of checks is none (a state another hand wrote).
        for other in (0, -2, True, "4", None, 2.0):
            self.assertIsNone(workers._kept_fewer(copies, {check_executor.FEWER: {"checks": other}}), other)
        self.assertIsNone(workers._kept_fewer(copies, {check_executor.FEWER: [4]}))
        # The lower number stays where a batch that went out before the job kept one answers with more, and a
        # lower one takes its place.
        request = {"function": "knockouts", "arguments": {"policy": {"max_workers": 16}}}
        self.assertEqual(executor._keeps_fewer(request, 12, self.state())[check_executor.FEWER], {"knockouts": 8})
        self.assertEqual(executor._keeps_fewer(request, 3, self.state())[check_executor.FEWER], {"knockouts": 3})
        self.assertEqual(executor._keeps_fewer(copies, 4, self.state())[check_executor.FEWER], {"knockouts": 3, "checks": 4})
        self.assertEqual(self.state()[check_executor.FEWER], {"knockouts": 3, "checks": 4})
        # A job that moved its checks to this machine meanwhile keeps no node's number in its state.
        self.resolve("local")
        self.assertEqual(executor._keeps_fewer(request, 2, {"kind": "slurm"})[check_executor.FEWER], {"knockouts": 2})
        self.assertNotIn(check_executor.FEWER, self.state())

    def test_a_batch_that_goes_out_with_the_kept_number_and_is_ended_all_the_same_is_halved_from_that_number_once(self):
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        checks = [fakes.passing(name) for name in "abcdefgh"]

        def trial(*ends):
            """A trial's eight checks under a scheduler that ends its first batches so: the check workers of each
            request, the numbers the job was told, the error, and what the job keeps."""
            scheduler, clock, said, error = fakes.EndedForMemory(*ends), fakes.Clock(), [], None
            executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
            with check_executor.told(self.config, lambda state, **facts: said.append((facts["at_once"], facts["fewer"]))):
                try:
                    executor.call("_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                                  probe_copies=True)
                except CheckExecutorUnavailable as raised:
                    error = raised
            return ([request["workers"] for request in scheduler.sent], scheduler.asked("--mem"), said, error,
                    self.state().get(check_executor.FEWER))
        self.resolve(**{check_executor.FEWER: {"checks": 4}})  # a batch of the job's checks was halved to four before
        # With four from the start, and ended all the same: once more with half of that, in as much memory,
        # and the lower number is what the job keeps.
        self.assertEqual(trial("OUT_OF_MEMORY"), ([4, 2], ["65536M"] * 2, [(4, 2)], None, {"checks": 2}))
        # Ended that time too: the job stops with both numbers, one retry for a batch, and keeps what it kept.
        sent, memory, said, error, kept = trial("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        self.assertEqual((sent, said, error.cause, error.at_once, error.memory, kept),
                         ([2, 1], [(2, 1)], check_executor.OUT_OF_MEMORY, (2, 1), 65536, {"checks": 2}))
        # A job that keeps one runs its checks one at a time: nothing to halve, and the error says so.
        self.resolve(**{check_executor.FEWER: {"checks": 1}})
        sent, memory, said, error, kept = trial("OUT_OF_MEMORY")
        self.assertEqual((sent, said, error.at_once, kept), ([1], [], (1,), {"checks": 1}))
        self.assertIn("more than the 65536 MB it had asked for, with its checks one at a time", str(error))

    def test_what_the_job_keeps_of_a_halving_stays_when_the_batch_names_its_node_in_the_state(self):
        # A batch writes the kind of node it ran on onto the state the job read before the batch went out
        # (_one), never onto a second read of the file: the number has to be in that state too.
        self.resolve(node=None)
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        scheduler, clock = fakes.EndedForMemory("OUT_OF_MEMORY"), fakes.Clock()
        SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock).call(
            "_run_checks", 60, root=str(self.root), checks=[fakes.passing(name) for name in "abcd"], inputs={}, blocked=[],
            parallel=[], probe_copies=True)
        state = self.state()
        self.assertEqual((state[check_executor.FEWER], isinstance(state["node"], dict)), ({"checks": 2}, True))

    def test_the_request_that_was_sent_once_more_keeps_that_memory_had_ended_the_batch_whatever_ends_it(self):
        # Before: its error was its own alone, and a job under auto in its freeze moved its checks to this
        # machine for it, where the full number ran at once.
        halved = {"memory_mb": 65536, "at_once": 4, "fewer": 2}
        for cause, scheduler in ((check_executor.NO_RESULT, fakes.EndedForMemory("OUT_OF_MEMORY", "NODE_FAIL")),
                                 (check_executor.RAN_OUT, fakes.EndedForMemory("OUT_OF_MEMORY", "TIMEOUT")),
                                 # the second request does not start within the time it may wait in the queue
                                 (check_executor.QUEUE_LIMIT, fakes.EndedForMemory("OUT_OF_MEMORY", pending=True,
                                                                                   after_probe=True))):
            with self.subTest(cause=cause):
                error = self.ended(scheduler, "baseline", workers=16)
                self.assertEqual((error.cause, error.after_memory, check_executor.for_memory(error),
                                  len(scheduler.ran("sbatch"))), (cause, halved, True, 2))
                self.assertNotIn("memory", str(error))  # its words are the second request's own
                self.assertNotIn(check_executor.FEWER, self.state())  # it did not answer: the job keeps no number
        # An error that is no batch's second request keeps no such thing; one that was ended for its memory
        # both times says so by its cause.
        other = self.ended(fakes.EndedForMemory("NODE_FAIL"), "baseline", workers=16)
        self.assertEqual((hasattr(other, "after_memory"), check_executor.for_memory(other)), (False, False))
        twice = self.ended(fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY"), "baseline", workers=16)
        self.assertEqual((hasattr(twice, "after_memory"), check_executor.for_memory(twice)), (False, True))
        self.assertFalse(check_executor.for_memory(RuntimeError("no batch's")))

    def test_a_halved_batch_that_ran_out_of_the_time_it_asked_for_is_sent_for_the_most_in_the_memory_the_first_had(self):
        # The executor sends a batch that asked by an expectation and ran out of that time once more, for the
        # most it may take. Of a halved batch that request too asks for the memory the first one had: by
        # itself a matrix of eight leaves at once, whose policy is its own, would ask for half of it.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0}
        scheduler, clock = fakes.EndedForMemory("OUT_OF_MEMORY", "TIMEOUT"), fakes.Clock()
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        with self.assertRaises(CheckExecutorUnavailable):  # a matrix of no plan answers nothing: its requests count
            executor.call("knockouts", 600, measured=30, root=str(self.root), plan={}, checks={}, results={}, inputs={},
                          snapshot={}, policy={"max_workers": 16}, budget=0)
        self.assertEqual([request["arguments"]["policy"]["max_workers"] for request in scheduler.sent], [16, 8, 8])
        self.assertEqual(scheduler.asked("--mem"), ["65536M"] * 3)
        first, second, third = (int(minutes) for minutes in scheduler.asked("--time"))
        self.assertEqual((first, first < third), (second, True))  # the third is the second again, for the most

    def test_the_owners_cpus_alone_are_the_checks_a_node_runs_at_once_and_what_is_halved(self):
        # A job whose owner set cpus and no workers: a node runs as many checks at once as it was allocated.
        # Counted as one at a time, such a batch would never be sent again and would be said to have run "with
        # its checks one at a time", of sixteen.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "cpus": 16}
        scheduler, clock = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY"), fakes.Clock()
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        checks = [fakes.passing("check-%d" % number) for number in range(16)]
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            executor.call("_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                          probe_copies=True)
        error = raised.exception
        self.assertEqual((error.cause, error.at_once), (check_executor.OUT_OF_MEMORY, (16, 8)))
        # The first request names no number (the node counts its CPUs); the one sent once more names eight.
        self.assertEqual([request["workers"] for request in scheduler.sent], [None, 8])
        self.assertEqual((scheduler.asked("--cpus-per-task"), scheduler.asked("--mem")), (["16"] * 2, ["32768M"] * 2))
        self.assertIn("more than the 32768 MB it had asked for with 16 checks at once and with 8", str(error))
        self.assertNotIn("one at a time", str(error))

    def test_a_matrix_counts_by_its_pool_on_the_node_the_least_of_its_policy_and_the_owners_cpus(self):
        # Beside the owner's four CPUs a matrix under a policy of sixteen knocks out four leaves at once: half
        # of that is two. Counted by the policy alone, "half" would be eight, and the second request would run
        # what the first ran.
        scheduler = fakes.EndedForMemory("OUT_OF_MEMORY", "OUT_OF_MEMORY")
        error = self.ended(scheduler, "knockouts", cpus=4)
        self.assertEqual((error.cause, error.at_once), (check_executor.OUT_OF_MEMORY, (4, 2)))
        self.assertEqual([request["arguments"]["policy"]["max_workers"] for request in scheduler.sent], [16, 2])
        self.assertIn("with 4 checks at once and with 2", str(error))

    def test_a_batch_whose_answer_reaches_this_machine_after_the_schedulers_word_of_memory_is_its_answer(self):
        # The scheduler says OUT_OF_MEMORY of a job in which it ended one process, whatever the batch wrote,
        # and on a shared file system the answer may reach this machine a moment after that word. The answer
        # is looked for before the word is read: the batch is not sent again, and nothing is said of memory.
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 16}
        scheduler, clock, said = LateUnderMemory(), fakes.Steady(), []
        executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
        with fakes.Remembered(clock, stale=60), check_executor.told(self.config, lambda state, **facts: said.append(state)):
            value = executor.call("_run_checks", 60, root=str(self.root), checks=[fakes.passing("a"), fakes.passing("b")],
                                  inputs={}, blocked=[], parallel=[], probe_copies=True)
        self.assertEqual([item["status"] for item in value], ["passed", "passed"])
        self.assertEqual((len(scheduler.ran("sbatch")), said), (1, []))
        self.assertGreaterEqual(clock.now, 60)  # the answer was seen only after the scheduler had said how it ended
        self.assertNotIn(check_executor.FEWER, self.state())

    def test_what_a_failed_submission_leaves_open(self):
        for said, open_ in (("Scheduler command timed out: sbatch", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Socket timed "
                             "out on send/recv operation", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Unable to contact slurm controller "
                             "(connect failure)", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Slurm temporarily unable to accept job, "
                             "sleeping and retrying", True),
                            ("Scheduler command failed: sbatch: ", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Message receive "
                             "failure", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Unexpected message "
                             "received", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Protocol "
                             "authentication error", True),
                            ('Scheduler command failed: sbatch: sbatch: error: slurm_set_addr: Unable to resolve "ctl01"\n'
                             "sbatch: error: Batch job submission failed: Can't find an address, check slurm.conf", True),
                            ("Scheduler command failed: sbatch: sbatch: error: resolve_ctls_from_dns_srv: res_nsearch error: "
                             "Unknown host\nsbatch: fatal: Could not establish a configuration source", True),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Unspecified "
                             "error", False),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Protocol version "
                             "has changed, re-link your code", False),
                            ("Scheduler command could not start: sbatch", False),
                            ("Scheduler command failed: sbatch: invalid account", False),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Invalid "
                             "account or account/partition combination specified", False),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Requested "
                             "time limit is invalid (missing or too long)", False),
                            ("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Job "
                             "violates accounting/QOS policy (job submit limit, user's size and/or time limits)", False),
                            ("Scheduler command failed: sbatch: sbatch: error: QOSMaxSubmitJobPerUserLimit", False)):
            with self.subTest(said=said):
                self.assertEqual(check_executor._unanswered(RuntimeError(said)), open_)
        # A refusal repeats the owner's own names, which are no word of the scheduler's.
        refusal = RuntimeError("Scheduler command failed: sbatch: sbatch: error: invalid partition specified: timeout-queue")
        self.assertFalse(check_executor._unanswered(refusal, ["team", "timeout-queue", None]))
        self.assertTrue(check_executor._unanswered(refusal, ["team"]))  # not this owner's word: the scheduler's
        self.config["check_executor"] = {"kind": "slurm", "partition": "timeout-queue", "keep_alive": 0}
        scheduler = Lossy(lost=99, taken=False, said=str(refusal))
        self.assertEqual(self.cause(scheduler), check_executor.REFUSED)
        self.assertEqual(len(scheduler.names()), 1)
        # A name is the owner's word only where the message quotes it whole, and only what stands inside it
        # is set aside. Review: names were cut out of the message wherever their letters stood, also out of
        # this module's own "timed out", so with a partition "med", an account "tim" or "me", or a QOS "out"
        # a submission that got no answer was read as a refusal, and the job paused as it did before.
        parts = ["t", "i", "m", "e", "d", "o", "u", "a", "ti", "im", "me", "ed", "ou", "ut", "tim", "ime", "med", "out",
                 "time", "imed", "timed", "con", "un", "able", "contact", "socket", "on", "to", "send", "recv"]
        for said in ("Scheduler command timed out: sbatch",
                     "Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Socket timed out on "
                     "send/recv operation",
                     "Scheduler command failed: sbatch: sbatch: error: Unable to contact slurm controller (connect failure)"):
            for name in parts:
                with self.subTest(said=said, name=name):
                    self.assertTrue(check_executor._unanswered(RuntimeError(said), [name]))
            self.assertTrue(check_executor._unanswered(RuntimeError(said), parts))
        # A name is quoted only where it stands as a whole word: its letters inside another word are the
        # scheduler's own.
        inside = RuntimeError("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: xtimeouts reached")
        self.assertTrue(check_executor._unanswered(inside, ["timeout"]))
        self.assertFalse(check_executor._unanswered(RuntimeError(
            "Scheduler command failed: sbatch: sbatch: error: invalid partition specified: timeout"), ["timeout"]))
        # The scheduler's own time-out beside a quoted name that holds the word still counts.
        both = RuntimeError("Scheduler command failed: sbatch: sbatch: error: partition timeout-queue: Socket timed out on "
                            "send/recv operation")
        self.assertTrue(check_executor._unanswered(both, ["timeout-queue"]))
        # The whole of what the client printed is read, not the first 500 characters the message keeps.
        banner = "sbatch: info: " + "x" * 600
        cut = RuntimeError("Scheduler command failed: sbatch: " + banner[:500])
        self.assertFalse(check_executor._unanswered(cut))
        cut.stated = banner + "\nsbatch: error: Batch job submission failed: Socket timed out on send/recv operation"
        self.assertTrue(check_executor._unanswered(cut))
        with self.assertRaises(RuntimeError) as failed:
            check_executor._REAL_COMMAND(["sh", "-c", "printf '%0600d' 0 >&2; echo ' the end' >&2; exit 3"])
        self.assertEqual((len(str(failed.exception)), failed.exception.stated.endswith("the end")), (len("Scheduler command "
                         "failed: sh: ") + 500, True))
        # The scheduler's and the system's other texts for a message that did not get through, or that the
        # controller could not take for the moment. Second review: two of them hold a word of the refusals
        # ("limit", "exceed", "expired") and were told as "the scheduler refused a batch".
        for said in ("Rate limit exceeded, please retry momentarily", "Timer expired", "Unexpected missing socket error",
                     "Incompatible versions of client and server code", "I/O stream version number error",
                     "Insane message length", "Unable to create job record, try again", "Requested nodes are busy",
                     "Cannot unpack credential", "Interrupted system call", "Input/output error", "Remote I/O error",
                     "Protocol error", "Network is down", "Network dropped connection on reset",
                     "Software caused connection abort", "Host is down", "Operation now in progress",
                     "Operation already in progress"):
            with self.subTest(said=said):
                error = RuntimeError("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: " + said)
                self.assertTrue(check_executor._unanswered(error))
        # Three of those texts are plain English: they count as the scheduler's own phrase, whole, in a line
        # the client marks as its error. Third review: as loose words anywhere, a site's notice beside a real
        # refusal ("remove files and try again") cost three submissions and 400 seconds.
        for said, open_ in (
                ("sbatch: error: Batch job submission failed: Unable to create job record, try again", True),
                ("sbatch: error: Batch job submission failed: Requested nodes are busy", True),
                ("sbatch: error: Batch job submission failed: Rate limit exceeded, please retry momentarily", True),
                # A newer scheduler's second text for the same: the one its client does not ask again for by
                # itself, and so the one sbatch prints. Final review: it read as a refusal ("limit", "exceed").
                ("sbatch: error: Batch job submission failed: Rate limit exceeded, please retry later", True),
                ("sbatch: error: Your account is over its storage quota: remove files and try again\nsbatch: error: Batch "
                 "job submission failed: Job rejected by submit plugin", False),
                ("sbatch: NOTICE: partition gpuq nodes are busy this week (expect long waits)\nsbatch: error: Batch job "
                 "submission failed: Invalid account or account/partition combination specified", False),
                ("sbatch: NOTICE: the portal is slow, please retry momentarily\nsbatch: error: Batch job submission failed: "
                 "Invalid partition name specified", False),
                # In a line the client does not mark, the phrase is a site's, not the scheduler's answer to this request.
                ("sbatch: NOTICE: Requested nodes are busy\nsbatch: error: Batch job submission failed: Invalid partition "
                 "name specified", False),
                ("sbatch: error: Batch job submission failed: Please try again later", False)):
            with self.subTest(said=said):
                self.assertEqual(check_executor._unanswered(RuntimeError("Scheduler command failed: sbatch: " + said)), open_)
        scheduler = Lossy(lost=99, taken=False, said="Scheduler command failed: sbatch: sbatch: NOTICE: partition gpuq nodes "
                                                     "are busy this week (expect long waits)\nsbatch: error: Batch job "
                                                     "submission failed: Invalid account or account/partition combination "
                                                     "specified")
        self.assertEqual((self.cause(scheduler), len(scheduler.names())), (check_executor.REFUSED, 1))  # at once, one submission
        # What is known to be a refusal is called one; a failure in other words is called nothing.
        for said, refused in (("sbatch: error: Batch job submission failed: Invalid account or account/partition combination "
                               "specified", True),
                              ("sbatch: error: Batch job submission failed: Requested node configuration is not available", True),
                              ("sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit "
                               "limit, user's size and/or time limits)", True),
                              ("sbatch: error: QOSMaxSubmitJobPerUserLimit", True),
                              ("sbatch: error: Batch job submission failed: Memory specification can not be satisfied", True),
                              ("sbatch: error: Batch job submission failed: Insane message length", False),
                              ("sbatch: error: Batch job submission failed: Unspecified error", False)):
            with self.subTest(said=said):
                self.assertEqual(check_executor._refused(RuntimeError("Scheduler command failed: sbatch: " + said)), refused)
        self.assertFalse(check_executor._refused(RuntimeError("Scheduler command could not start: sbatch")))
        # The refusal's words are read in the client's own error lines. A site's warning before them may hold
        # any word: the scheduler this was written beside prints one with "limit" before every error of a
        # submission to a partition of GPU nodes, which made every failure behind it a refusal.
        warning = ("sbatch: lua: WARNING: This Slurm account (team) is approaching the stale data limit of 90 days before "
                   "access is restricted.\n")
        for said, refused in (("sbatch: error: Batch job submission failed: Unspecified error", False),
                              ("sbatch: error: Batch job submission failed: Job is pending execution", False),
                              ("sbatch: error: Cannot find GPU specification, you may not submit a job not requesting GPUs "
                               "in a non-CPU partition, partition: gpuq\nallocation failure: Unspecified error", True),
                              ("sbatch: fatal: Invalid partition name specified", True)):
            with self.subTest(said=said):
                error = RuntimeError("Scheduler command failed: sbatch: " + warning + said)
                self.assertEqual((check_executor._unanswered(error), check_executor._refused(error)), (False, refused))
                # And what a sentence quotes of it is the error, not the warning that would fill it. Where the
                # one line the client marks only says that something failed, the reason may stand in a line it
                # did not mark: all of it is quoted, as it was before any line was left out.
                quoted = check_executor._said(error)
                self.assertTrue(quoted.startswith("Scheduler command failed: sbatch: sbatch: "), quoted)
                self.assertEqual("WARNING" in quoted, "Unspecified error" in said and "Cannot find" not in said, quoted)
        # The answer of the scheduler this was written beside, behind its own warning: two marked lines, one
        # of which only says that something failed. The one that says what failed is quoted, and no warning.
        pair = RuntimeError("Scheduler command failed: sbatch: " + warning + "sbatch: error: Cannot find GPU specification, "
                            "you may not submit a job not requesting GPUs in a non-CPU partition, partition: gpuq\nsbatch: "
                            "error: Batch job submission failed: Unspecified error")
        self.assertEqual(check_executor._said(pair),
                         "Scheduler command failed: sbatch: sbatch: error: Cannot find GPU specification, you may not submit "
                         "a job not requesting GPUs in a non-CPU partition, partition: gpuq sbatch: error: Batch job "
                         "submission failed: Unspecified error")
        self.assertTrue(check_executor._refused(pair))
        # Third review: a filter on the client's side logs why it rejects in a line of its own and the client
        # then only says that the filter failed. The reason was in no sentence and no event.
        filtered = RuntimeError("Scheduler command failed: sbatch: sbatch: info: cli_filter: jobs from this host are not "
                                "permitted on partition gpuq\nsbatch: error: cli_filter plugin terminated with error")
        self.assertEqual(check_executor._said(filtered), str(filtered))
        self.assertIn("jobs from this host are not permitted", check_executor._said(filtered))
        self.assertFalse(check_executor._refused(filtered))  # what is read for a refusal is still the marked line
        plain = RuntimeError("Scheduler command failed: sbatch: invalid account")  # no line is marked: all of it is read
        self.assertEqual((check_executor._refused(plain), check_executor._said(plain)), (True, str(plain)))
        self.assertEqual(check_executor._said(RuntimeError("Scheduler command timed out: sbatch")),
                         "Scheduler command timed out: sbatch")

    def test_an_owners_name_that_is_part_of_a_word_changes_nothing_about_a_submission_that_got_no_answer(self):
        for settings in ({"partition": "med"}, {"account": "tim"}, {"qos": "out"}, {"account": "me"},
                         {"partition": "cpu", "gpu_partition": "time"}, {"partition": "cpu", "constraint": "e"}):
            for said in ("Scheduler command timed out: sbatch",
                         "Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Socket timed out on "
                         "send/recv operation"):
                with self.subTest(settings=settings, said=said):
                    self.config["check_executor"] = {"kind": "slurm", "keep_alive": 0, **settings}
                    scheduler = Lossy(said=said)  # the scheduler took the batch
                    clock = fakes.Steady()
                    executor = SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)
                    value = executor.call("run_each", 10, root=str(self.root), checks=[fakes.passing("a")], stop=None)
                    self.assertEqual([item["status"] for item in value], ["passed"])  # found by its name and read
                    self.assertEqual((len(scheduler.names()), scheduler.ran("scancel")), (1, []))


# What the scheduler's client said in the run that this is about (job 3fef0b43 of the issue's second run), word
# for word, as the command's error holds it: the client could not read the cluster's configuration.
NO_CONFIGURATION = ("%(client)s: error: ClusterName needs to be specified\n"
                    "%(client)s: fatal: Unable to process configuration file")


def client_failed(client="sbatch", said=NO_CONFIGURATION):
    """The error of a scheduler command whose client printed ``said`` and failed (check_executor._command's)."""
    stated = said % {"client": client}
    error = RuntimeError("Scheduler command failed: " + client + ": " + stated[:500])
    error.stated = stated
    return error


class Unconfigured(fakes.Scheduler):
    """A scheduler whose client cannot read the cluster's configuration the first ``times`` times one of
    ``commands`` is started: it fails before it asks the scheduler anything, with ``said``."""

    def __init__(self, times=1, commands=("sbatch",), said=NO_CONFIGURATION, **options):
        super().__init__(**options)
        self.times, self.commands, self.said, self.failed = times, commands, said, []

    def __call__(self, argv):
        if argv[0] in self.commands and len(self.failed) < self.times:
            self.failed.append(argv)
            raise client_failed(argv[0], self.said)
        return super().__call__(argv)


class ClientFailureTests(unittest.TestCase):
    """A scheduler command whose client fails before it asks the scheduler anything is started again.

    Field report (the issue's run of facebook/react, job 3fef0b43): 154 s into the capture of its baseline
    ``sbatch`` said "error: ClusterName needs to be specified" and "fatal: Unable to process configuration
    file". The words are on neither list (what leaves a submission open, what refuses it), so the batch
    "could not be submitted" at once and the job, which was in its freeze, failed for good. Minutes later the
    same request was taken."""
    resolve, batches = fakes.NodeTests.resolve, fakes.NodeTests.batches
    told, records = SubmissionTests.told, SubmissionTests.records

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.resolve()
        self.clock = fakes.Steady()

    def run_checks(self, scheduler):
        executor = SlurmExecutor(self.config, command=scheduler, sleep=self.clock.sleep, clock=self.clock)
        return executor.call("run_each", 10, root=str(self.root), checks=[fakes.passing("a")], stop=None)

    def test_what_a_client_that_could_not_read_the_configuration_said_is_neither_an_answer_nor_an_open_question(self):
        for error in (client_failed(), client_failed("sinfo"), client_failed("squeue"), client_failed("scancel"),
                      # As a job's record quotes it, in one line, and as a test's scheduler raises it, without the whole text.
                      RuntimeError("Scheduler command failed: sbatch: sbatch: error: ClusterName needs to be specified "
                                   "sbatch: fatal: Unable to process configuration file"),
                      # The fatal line ends every failed reading of the configuration, whatever the lines before say:
                      # words of a refusal there ("No such file") are the client's about its own file.
                      client_failed(said="%(client)s: error: s_p_parse_file: unable to status file /etc/slurm/slurm.conf: "
                                         "No such file or directory, retrying in 1sec up to 60sec\n"
                                         "%(client)s: fatal: Unable to process configuration file"),
                      # A site's notice before the client's lines changes nothing.
                      client_failed(said="NOTICE: the limit of this account is reached soon\n" + NO_CONFIGURATION),
                      # What the client printed was cut before its last line.
                      client_failed(said="%(client)s: error: ClusterName needs to be specified")):
            with self.subTest(error=str(error)):
                self.assertTrue(check_executor._unsent(error))
                self.assertFalse(check_executor._unanswered(error))
        for said in ("Scheduler command timed out: sbatch", "Scheduler command could not start: sbatch",
                     "Scheduler command failed: sbatch: ",  # without a word: it stated nothing, and is looked for
                     "Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Invalid partition name specified",
                     "Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Unable to contact slurm "
                     "controller (connect failure)",
                     # A client without a configuration source is looked for by the batch's name, as it was.
                     "Scheduler command failed: sbatch: sbatch: error: fetch_config: DNS SRV lookup failed\n"
                     "sbatch: fatal: Could not establish a configuration source",
                     "Scheduler command failed: sbatch: sbatch: error: invalid partition specified: configuration"):
            with self.subTest(said=said):
                self.assertFalse(check_executor._unsent(RuntimeError(said)))
        # The words in a site's notice, and not in the client's own lines, are no failure of the client.
        notice = client_failed(said="NOTICE: we were unable to process configuration file updates last night\n"
                                    "%(client)s: error: Batch job submission failed: Invalid account or account/partition "
                                    "combination specified")
        self.assertEqual((check_executor._unsent(notice), check_executor._refused(notice)), (False, True))
        self.assertFalse(check_executor._unsent(client_failed("sinfo", "NOTICE: we were unable to process configuration "
                                                             "file updates last night\n%(client)s: error: Invalid "
                                                             "partition name specified")))
        # Where both are said, what leaves the submission open decides: the batch is looked for.
        both = client_failed(said="%(client)s: error: Unable to contact slurm controller (connect failure)\n"
                                  "%(client)s: fatal: Unable to process configuration file")
        self.assertEqual((check_executor._unsent(both), check_executor._unanswered(both)), (False, True))

    def test_a_submission_whose_client_failed_is_started_again_as_the_same_batch(self):
        said = self.told()
        scheduler = Unconfigured()
        value = self.run_checks(scheduler)
        self.assertEqual([item["status"] for item in value], ["passed"])
        # Nothing was sent, so there is nothing to look for and nothing to cancel: the same batch, under the same
        # name and in the same folder, is submitted once more after the pause.
        [failed], [sent] = scheduler.failed, scheduler.ran("sbatch")
        self.assertEqual((named(failed), failed), (named(sent), sent))
        self.assertEqual((scheduler.ran("squeue"), scheduler.ran("scancel")), ([], []))
        self.assertEqual(self.clock.now, check_executor.CLIENT_SECONDS)
        self.assertEqual(said, [("client_failed", {
            "function": "run_each", "checks": 1, "name": named(sent), "after": check_executor.CLIENT_SECONDS, "attempt": 2,
            "attempts": check_executor.CLIENT_TRIES,
            "said": "Scheduler command failed: sbatch: sbatch: error: ClusterName needs to be specified sbatch: fatal: "
                    "Unable to process configuration file"})])
        # Three such moments in a row: the pauses grow, and the fourth start is taken.
        del said[:]
        self.clock.now = 0.0
        scheduler = Unconfigured(times=3)
        self.assertEqual([item["status"] for item in self.run_checks(scheduler)], ["passed"])
        self.assertEqual([(facts["after"], facts["attempt"]) for _, facts in said], [(20.0, 2), (60.0, 3), (180.0, 4)])
        self.assertEqual((self.clock.now, len(scheduler.failed), len(scheduler.ran("sbatch"))), (260.0, 3, 1))

    def test_a_client_that_keeps_failing_ends_the_batch_and_says_that_nothing_was_ever_sent(self):
        for text in (NO_CONFIGURATION,
                     "%(client)s: error: s_p_parse_file: unable to status file /etc/slurm/slurm.conf: No such file or "
                     "directory, retrying in 1sec up to 60sec\n%(client)s: fatal: Unable to process configuration file"):
            with self.subTest(text=text):
                self.clock.now = 0.0
                scheduler = Unconfigured(times=99, said=text)
                with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted: the scheduler's client "
                                            "failed before it asked the scheduler, each of the 4 times it was started "
                                            "over 260 s \\(Scheduler command failed: sbatch: sbatch: error: ") as raised:
                    self.run_checks(scheduler)
                self.assertIsInstance(raised.exception, check_executor._NotStarted)
                # The scheduler refused nothing, whatever words the client's own lines hold: no cause, as before.
                self.assertIsNone(raised.exception.cause)
                self.assertEqual((len(scheduler.failed), len({named(argv) for argv in scheduler.failed})),
                                 (check_executor.CLIENT_TRIES, 1))
                self.assertEqual(self.clock.now, 260.0)
                # Closed as every submission that failed is: cancelled by its name, and nothing to ask again.
                self.assertEqual([named(argv) for argv in scheduler.ran("scancel")], [named(scheduler.failed[0])])
                record = next(record for record in self.records().values() if record["name"] == named(scheduler.failed[0]))
                self.assertEqual((record["ended"], record.get("unanswered")), (True, None))

    def test_the_jobs_record_says_that_nothing_was_sent_and_when_the_command_is_started_again(self):
        record = {"status": "running", "phase": "freezing", "events": []}
        execution._save(self.job / "public.json", record)
        tell = execution.batch_events(self.job)
        said = "Scheduler command failed: sbatch: sbatch: error: ClusterName needs to be specified sbatch: fatal: " \
               "Unable to process configuration file"
        tell("client_failed", function="_run_checks", checks=41, name="nanolize-checks-" + "a" * 32, said=said, after=20.0,
             attempt=2, attempts=4)
        tell("client_failed", question="sinfo", function=None, checks=0, said=said.replace("sbatch", "sinfo"), after=60.0,
             attempt=3, attempts=4)
        saved = execution._read(self.job / "public.json")
        self.assertEqual([(event["phase"], event["codes"]) for event in saved["events"]],
                         [("freezing", ["batch_client_failed"])] * 2)
        batch, question = (event["message"] for event in saved["events"])
        self.assertEqual(batch, "The submission of a batch of 41 checks was not sent: the scheduler's client on this machine "
                                "failed before it asked the scheduler anything (" + said + "). The scheduler took nothing and "
                                "refused nothing, so the same command is started again in 20 s (attempt 2 of 4), and the job "
                                "sends nothing else meanwhile.")
        self.assertTrue(question.startswith("A question to the scheduler (sinfo, as the job settles where its checks run) "
                                            "was not sent: "), question)
        self.assertIn("started again in 60 s (attempt 3 of 4)", question)


class ClientAtStartTests(unittest.TestCase):
    """The question a job asks first (which partitions are up) is started again in the same way: a moment in
    which the client cannot read the configuration moved a job under ``auto`` to this machine for good."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.job, self.root = self.base / "job", self.base / "tree"
        self.job.mkdir()
        self.root.mkdir()
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 0}}
        self.mounts = self.base / "mounts"
        here = [os.path.realpath(Path(check_executor.__file__).parent), os.path.realpath(sys.executable), str(self.base)]
        self.mounts.write_text("rootfs / overlay rw 0 0\n" + "".join("server:/x %s nfs4 rw 0 0\n" % path for path in here))
        for patcher in (patch.dict(os.environ),
                        # The job's folders lie under the temporary directory, where ``auto`` asks no scheduler.
                        patch.object(check_executor.tempfile, "gettempdir", return_value=str(self.base / "elsewhere"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        self.clock = fakes.Steady()

    def resolved(self, scheduler):
        executor = SlurmExecutor(self.config, command=scheduler, sleep=self.clock.sleep, clock=self.clock)
        return check_executor.resolved(self.config, executor=executor, which=lambda name: "/bin/" + name, command=scheduler,
                                       mounts=self.mounts)

    def test_the_first_question_is_started_again_and_the_job_keeps_its_node(self):
        said = []
        with check_executor.told(self.config, lambda state, **facts: said.append((state, facts))):
            state = self.resolved(Unconfigured(times=2, commands=("sinfo",)))
        # Before: "fell back" to this machine at the first failure, for every check of the job.
        self.assertEqual((state["kind"], state["confirmed"]), ("slurm", True))
        self.assertEqual(self.clock.now, 80.0)
        self.assertEqual([(name, facts["question"], facts["after"], facts["attempt"]) for name, facts in said],
                         [("client_failed", "sinfo", 20.0, 2), ("client_failed", "sinfo", 60.0, 3)])
        self.assertIn("sinfo: error: ClusterName needs to be specified", said[0][1]["said"])

    def test_a_client_that_keeps_failing_and_one_that_fails_otherwise_end_as_they_did(self):
        scheduler = Unconfigured(times=99, commands=("sinfo",))
        state = self.resolved(scheduler)
        self.assertEqual((state["kind"], len(scheduler.failed), self.clock.now), ("local", check_executor.CLIENT_TRIES, 260.0))
        self.assertIn("Unable to process configuration file", state["reason"])
        # A controller that cannot be reached is the scheduler's state, not a moment of the client: asked once.
        (self.job / check_executor.STATE).unlink()
        self.clock.now = 0.0
        scheduler = Unconfigured(times=99, commands=("sinfo",), said="%(client)s: error: Unable to contact slurm controller "
                                                                    "(connect failure)")
        state = self.resolved(scheduler)
        self.assertEqual((state["kind"], len(scheduler.failed), self.clock.now), ("local", 1, 0.0))


class ResumedFreezeTests(unittest.TestCase):
    """A freeze that is resumed has no checkpoint to recover: what its earlier launch left with the
    scheduler is cleared as it starts, as a recovery clears it."""

    def test_a_launch_without_a_checkpoint_clears_what_the_earlier_one_left(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            left = job / check_executor.BATCHES / ("a" * 32)
            left.mkdir(parents=True)
            gone = subprocess.Popen([sys.executable, "-c", "pass"])
            gone.wait()
            name = "nanolize-checks-" + "a" * 32
            (left / "request.json").write_text("{}")
            (left / "job.json").write_text(json.dumps({"name": name, "pid": gone.pid, "host": check_executor.socket.gethostname()}))
            config = {"job_dir": directory, "root": directory, "check_executor": {"kind": "slurm"}}
            scheduler, order = fakes.Scheduler(), []
            stop = CheckExecutorUnavailable("no node now")

            def resolved(found):
                order.append(("resolved", list(scheduler.ran("scancel"))))
                raise stop
            with patch.object(check_executor, "_command", scheduler), patch.object(check_executor, "resolved", resolved), \
                    patch.object(job_runner.ex, "_has_checkpoint", return_value=False), \
                    patch.object(job_runner.ex, "_event"), patch("nanolize.codex_boundary.at_job_start"), \
                    self.assertRaises(CheckExecutorUnavailable):
                job_runner._run(config, job)
            # Before: only a resume with a checkpoint asked the scheduler; this one left the batch where it was.
            self.assertEqual(order, [("resolved", [["scancel", "--name=" + name]])])  # cleared first, then settled
            self.assertTrue(json.loads((left / "job.json").read_text())["ended"])
            self.assertFalse((left / "request.json").exists())
            # A job's first launch has sent nothing: the scheduler is not asked.
            fresh = Path(directory) / "fresh"
            fresh.mkdir()
            untouched = fakes.Scheduler()
            with patch.object(check_executor, "_command", untouched), patch.object(check_executor, "resolved", resolved), \
                    patch.object(job_runner.ex, "_has_checkpoint", return_value=False), \
                    patch.object(job_runner.ex, "_event"), patch("nanolize.codex_boundary.at_job_start"), \
                    self.assertRaises(CheckExecutorUnavailable):
                job_runner._run({**config, "job_dir": str(fresh)}, fresh)
            self.assertEqual(untouched.calls, [])


if __name__ == "__main__":
    unittest.main()
