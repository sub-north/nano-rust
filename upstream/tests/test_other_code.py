# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job that runs on other nanolize code than the session that reads it says what it is to that session
(execution.other_code): its status, the refusal of its resume, and what the session it left can still do."""
import inspect
import os
import time
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import test_execution as fixture
import test_job_paused as paused
from nanolize import execution, execution_server, job_debug

NEWER = {"version": "9.9.9", "digest": "f" * 64}


class OtherCodeTests(unittest.TestCase):
    def test_a_job_of_this_sessions_code_or_of_no_recorded_code_says_nothing(self):
        here = execution.runtime.identity()
        for config in ({"runtime": here}, {"runtime": {**here, "history": [{**NEWER, "left": "2026-01-01T00:00:00+00:00"}]}},
                       {}, {"runtime": None}):
            with self.subTest(config=str(config)[:60]):
                self.assertIsNone(execution.other_code(config))

    def test_a_job_made_by_other_code_says_both_codes_and_what_its_owner_can_do(self):
        here = execution.runtime.identity()
        mine = {"version": here["version"], "digest": here["digest"][:12]}
        said = execution.other_code({"runtime": NEWER})
        self.assertEqual(said, {
            "job": {"version": "9.9.9", "digest": "ffffffffffff"}, "session": mine, "read": True, "resume": False,
            "note": "The job runs on nanolize 9.9.9 (ffffffffffff) and this session runs " + mine["version"] + " ("
                    + mine["digest"] + "): this session reads its status and its result and does not resume it; a "
                    "session on that code does."})
        able = execution.other_code({"runtime": NEWER}, adoptable=True)
        self.assertEqual({key: value for key, value in able.items() if key != "note"},
                         {**{key: value for key, value in said.items() if key != "note"}, "adopt_runtime_available": True})
        self.assertEqual(able["note"], said["note"] + " Its owner can take it onto this session's code where it should "
                         "go on here (nanolize job-resume --adopt-runtime): both run by one operation contract.")

    def test_a_job_its_owner_took_onto_other_code_says_since_when_and_offers_no_way_back(self):
        here = execution.runtime.identity()
        mine = {"version": here["version"], "digest": here["digest"][:12]}
        config = {"runtime": {**NEWER, "history": [{"version": "0.0.1", "digest": "a" * 64, "left": "2026-01-01T00:00:00+00:00"},
                                                   {**here, "left": "2026-01-02T03:04:05+00:00"}]}}
        for adoptable in (False, True):
            said = execution.other_code(config, adoptable)
            self.assertEqual({key: value for key, value in said.items() if key != "note"}, {
                "job": {"version": "9.9.9", "digest": "ffffffffffff"}, "session": mine, "read": True, "resume": False,
                "since": "2026-01-02T03:04:05+00:00", "by": "owner", "before": mine,
                "left_this_code": "2026-01-02T03:04:05+00:00",
                **({"adopt_runtime_available": True} if adoptable else {})})
            # The same job: no new run is offered, and no way back onto the code its owner took it from.
            self.assertEqual(said["note"],
                             "The job's owner took it onto nanolize 9.9.9 (ffffffffffff) at 2026-01-02T03:04:05+00:00, "
                             "from nanolize " + mine["version"] + " (" + mine["digest"] + "). It is the same job, under "
                             "the same operation contract: this session, which runs " + mine["version"] + " ("
                             + mine["digest"] + "), reads its status and its result as before and does not resume it. "
                             "Follow it to its end; a resume of it is its owner's, from a session on that code.")

    def test_a_job_taken_twice_says_when_it_was_taken_last_and_when_it_left_this_sessions_code(self):
        # Before: since and before were read as "since when the job is on other code than mine". They say the last
        # time the job was taken, which is another time for the session of a code the job left earlier: the host of
        # a real job read 20:05 where the job had left its code at 18:45.
        here = execution.runtime.identity()
        between = {"version": "9.9.8", "digest": "e" * 64}
        config = {"runtime": {**NEWER, "history": [{**here, "left": "2026-01-02T03:04:05+00:00"},
                                                   {**between, "left": "2026-01-02T04:25:41+00:00"}]}}
        said = execution.other_code(config)
        self.assertEqual((said["since"], said["before"], said["left_this_code"]),
                         ("2026-01-02T04:25:41+00:00", {"version": "9.9.8", "digest": "eeeeeeeeeeee"}, "2026-01-02T03:04:05+00:00"))
        self.assertIn(" at 2026-01-02T04:25:41+00:00, from nanolize 9.9.8 (eeeeeeeeeeee) (it left this session's code at "
                      "2026-01-02T03:04:05+00:00). It is the same job", said["note"])
        # A job that came back to this session's code and was taken from it again: the last time it left.
        again = {"runtime": {**NEWER, "history": [*config["runtime"]["history"], {**here, "left": "2026-01-03T00:00:00+00:00"}]}}
        self.assertEqual((execution.other_code(again)["since"], execution.other_code(again)["left_this_code"]),
                         ("2026-01-03T00:00:00+00:00", "2026-01-03T00:00:00+00:00"))
        # A session of a code the job never ran on has no such time.
        with patch.object(execution.runtime, "identity", return_value={"version": "0.0.2", "digest": "b" * 64}):
            self.assertNotIn("left_this_code", execution.other_code(config))

    def test_the_page_says_of_a_job_that_was_taken_onto_other_code_that_it_goes_on(self):
        error = execution.RuntimeMismatch("private words")
        self.assertEqual(execution_server._control_refusal(error, True),
                         "This job's owner took it onto another nanolize version, where it goes on: it is followed "
                         "from here and resumed from a session on that version")
        # A job of other code that nobody took anywhere keeps the offer it had.
        self.assertIn("or start a new run", execution_server._control_refusal(error))
        self.assertEqual(execution_server._control_refusal(error), execution_server._control_refusal(error, False))

    def test_a_refused_resume_says_the_note_only_of_a_job_that_was_taken_and_only_to_a_plain_resume(self):
        here = execution.runtime.identity()
        taken = {"runtime": {**NEWER, "history": [{**here, "left": "2026-01-02T03:04:05+00:00"}]}}
        own = "the resume's own words"

        def refused(config, **words):
            controller = Mock()
            controller.resume.side_effect = execution.RuntimeMismatch(own)
            controller._job.side_effect = config if isinstance(config, Exception) else None
            controller._job.return_value = ("job directory", config)
            with patch.object(execution_server, "_job_controller", return_value=controller):
                with self.assertRaises(execution.RuntimeMismatch) as raised:
                    execution_server.resume_execution_job("state", "a" * 32, "b" * 32, allow_execution=True, **words)
            return str(raised.exception)

        self.assertEqual(refused(taken), execution.other_code(taken)["note"])
        # The owner's word to take it onto this code is answered by the resume itself; so is the resume of a job
        # that nobody took anywhere, and of one whose configuration cannot be read.
        self.assertEqual(refused(taken, adopt_runtime=True), own)
        self.assertEqual(refused({"runtime": NEWER}), own)
        self.assertEqual(refused(ValueError("Job belongs to another owner")), own)
        # The page's route asks the same of the job before it says its sentence.
        self.assertIn("adopted = isinstance(error, RuntimeMismatch) and _taken_elsewhere(self.server.controller, action.group(1))\n"
                      "                    return 409, {\"error\": _control_refusal(error, bool(adopted))}",
                      inspect.getsource(execution_server))


class OtherCodeJobTests(unittest.TestCase):
    """With a real job: made by this code, taken onto other code by its owner, read again by the session it left."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    read = fixture.ExecutionTests.read
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged

    def test_the_session_a_job_left_reads_it_to_its_end_cannot_resume_it_and_can_cancel_it(self):
        # Before: to the session whose job its owner had taken onto newer code, the job's status said
        # resume_available false and listed cancel alone, and a resume was refused with the offer of a new run.
        # An unattended host of a real run read that as a job it had lost and ended its session; the job ran on
        # and nobody followed it to its delivery. The status says what the job is to that session.
        self.write_runner(delay=20)
        controller = self.controller(job_timeout=300, runner_timeout=60)
        job = controller.submit(self.selection(controller), "elsewhere")
        self.await_file(self.private(job, "runner-entered"))
        self.assertEqual(self.cancel(controller, job)["status"], "cancelled")
        job_id = job["job_id"]
        created = self.read(job, "config.json")["runtime"]
        mine = {"version": created["version"], "digest": created["digest"][:12]}
        self.assertNotIn("other_code", controller.status(job_id))  # a job of this session's code
        adopting = execution.ExecutionController.from_saved(self.state, job_id, allow_execution=True)
        with patch.object(execution.runtime, "identity", return_value=NEWER):
            # To the newer code it is a stopped job of other code, which its owner can take.
            waiting = adopting.status(job_id)
            self.assertEqual((waiting["resume_available"], waiting["other_code"]["job"], waiting["other_code"]["session"],
                              waiting["other_code"].get("adopt_runtime_available"), "since" in waiting["other_code"]),
                             (False, mine, {"version": "9.9.9", "digest": "ffffffffffff"}, True, False), waiting)
            self.assertIn(adopting.resume(job_id, adopt_runtime=True)["status"], ("queued", "running"))
            self.assertNotIn("other_code", adopting.status(job_id))  # its own job now
        # The session it left, as a host's server makes it for each call: the job runs, and says what it is.
        left = execution.ExecutionController.from_saved(self.state, job_id, allow_execution=True)
        record = left.status(job_id)
        said = record["other_code"]
        self.assertIn(record["status"], ("queued", "running"), record)
        self.assertEqual((record["resume_available"], record["actions"]), (False, ["cancel"]))
        self.assertNotIn("adopt_runtime_available", said)  # no job is taken while its worker runs it
        self.assertEqual({key: value for key, value in said.items() if key not in ("since", "note")},
                         {"job": {"version": "9.9.9", "digest": "ffffffffffff"}, "session": mine, "read": True,
                          "resume": False, "by": "owner", "before": mine, "left_this_code": said["since"]})
        self.assertLessEqual(abs(datetime.fromisoformat(said["since"]).timestamp() - time.time()), 120)
        self.assertTrue(said["note"].startswith("The job's owner took it onto nanolize 9.9.9 (ffffffffffff) at " + said["since"]))
        self.assertEqual(left.status(job_id)["other_code"], said)
        # (what the field needs of the configuration is read again only once the configuration was written again)
        saved = self.private(job, "config.json")
        with patch.object(execution, "_read", wraps=execution._read) as reads:
            kept = left._code(saved.parent)
            self.assertEqual((kept, reads.call_count), ({"runtime": self.read(job, "config.json")["runtime"]}, 0))
            stamp = saved.stat()
            os.utime(saved, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))  # (a file system may keep whole seconds)
            self.assertEqual((left._code(saved.parent), left._code(saved.parent), reads.call_count), (kept, kept, 1))
        self.assertEqual(left._code(saved.parent.parent / "no-such-job"), {})
        # The session it left can still cancel it: the cancel is the owner's, the worker stops, the record says so.
        stopped = self.cancel(left, job)
        self.assertEqual((stopped["status"], stopped["resume_available"], stopped["actions"]), ("cancelled", False, []), stopped)
        self.assertEqual(self.read(job, execution.OWNER_STOP)["action"], "cancel")
        # Its resume from there is refused with what the job is, in the words of its status: no new run, no way back.
        with patch.object(execution_server, "_job_controller", return_value=left):
            with self.assertRaises(execution.RuntimeMismatch) as refused:
                execution_server.resume_execution_job(str(self.state), "a" * 32, job_id, allow_execution=True)
            self.assertEqual(str(refused.exception), left.status(job_id)["other_code"]["note"])
            self.assertNotIn("new run", str(refused.exception))
            self.assertNotIn("adopt", str(refused.exception))
            self.assertTrue(execution_server._taken_elsewhere(left, job_id))
        # The owner's own word to take it back is answered as before, by the resume itself.
        self.assertTrue(left.status(job_id)["other_code"]["adopt_runtime_available"])
        # And the code the job runs on resumes what the other session cancelled.
        with patch.object(execution.runtime, "identity", return_value=NEWER):
            offered = adopting.status(job_id)
            self.assertEqual((offered["resume_available"], offered["actions"], "other_code" in offered), (True, ["resume"], False))
            self.assertIn(adopting.resume(job_id)["status"], ("queued", "running"))
            self.assertEqual(self.cancel(adopting, job)["status"], "cancelled")


class OwnersHandsTests(paused.FrozenJob):
    """A job its owner has in hand says so by the code of an event, whatever its status is: what the run skill
    tells a host to go by."""

    @staticmethod
    def in_hand(record):
        """The skill's rule: the latest event of the owner's hold or work by hand, no worker started since, and
        no result (a job that ended with one has ended)."""
        events = record["events"]
        marked = [index for index, event in enumerate(events)
                  if {execution.OWNER_HOLD_REQUESTED, execution.OWNER_BY_HAND} & set(event.get("codes") or ())]
        return (bool(marked) and not record.get("result")
                and not any(event["phase"] in ("queued", "resuming") for event in events[marked[-1] + 1:]))

    @staticmethod
    def taken(directory, **fields):
        """The record once a worker took the hold, as execution._worker settles it (HoldTakesEffectTests runs it):
        a controller job paused, a fixed job failed (``fields``), the event with the hold's code."""
        if fields:
            change = lambda record: execution._with_event(  # noqa: E731
                record, "failed", "Execution stopped; private candidate and evidence are retained for owner review.",
                "failed", error=job_debug.HELD, event_codes=[execution.OWNER_HOLD_REQUESTED], **fields)
        else:
            change = lambda record: execution._paused(  # noqa: E731
                record, job_debug.HELD, event_codes=[execution.OWNER_HOLD_REQUESTED])
        return execution._update_public(directory, change)

    def test_the_hold_of_a_job_of_the_fixed_strategy_is_a_failed_record_that_says_whose_it_is(self):
        # Before: a host knew a held job by its status, paused. The hold of a job of the fixed strategy is recorded
        # failed, with a resume offered, and so is a job whose owner's call by hand died: a host took the first
        # for a job to resume and the second, on other code, for a job that had ended.
        controller, job, config = self.frozen(strategy="fixed")
        job_id, directory = job["job_id"], self.private(job, "")
        self.assertFalse(self.in_hand(controller.status(job_id)))
        asked = controller.hold(job_id)
        self.assertEqual((asked["status"], asked["events"][-1]["codes"]), ("running", ["owner_hold_requested"]))
        self.assertTrue(self.in_hand(asked))  # while the hold waits for the step in progress
        # As the worker of a fixed job settles a hold (execution._worker: no pause for it, the error is the hold's).
        self.taken(directory, resume_available=True)
        held = controller.status(job_id)
        self.assertEqual((held["status"], held["phase"], held["error"], held["resume_available"], held["actions"]),
                         ("failed", "failed", "Held by the owner between two steps; resume the job to continue.", True, ["resume"]))
        self.assertNotIn("pause", held)
        self.assertNotIn("result", held)
        self.assertTrue(self.in_hand(held))
        # The owner's call by hand says so too, and leaves the job held as it was.
        job_debug.call(directory, "get_run_state", allow_execution=True)
        worked = controller.status(job_id)
        self.assertEqual([(event["message"], event.get("codes")) for event in worked["events"][-2:]],
                         [("The owner is running job tools by hand.", ["owner_by_hand"]),
                          ("Manual tool calls ended; the job is held.", ["owner_hold_requested"])])
        self.assertEqual((worked["status"], worked["error"]), ("failed", job_debug.HELD))
        self.assertTrue(self.in_hand(worked))
        # Once a worker is started for it (a resume's first event), it is in nobody's hands.
        execution._event(directory, "queued", "Validated checkpoint accepted; resuming only unfinished stages.",
                         status="queued", reopen=True)
        self.assertFalse(self.in_hand(controller.status(job_id)))

    def test_a_controller_job_that_is_held_is_paused_and_says_the_same(self):
        controller, job, config = self.frozen()
        job_id, directory = job["job_id"], self.private(job, "")
        self.assertEqual(controller.hold(job_id)["events"][-1]["codes"], ["owner_hold_requested"])
        self.taken(directory)
        held = controller.status(job_id)
        self.assertEqual((held["status"], held["pause"]["reason"], held["resume_available"]), ("paused", "owner_hold", True))
        self.assertTrue(self.in_hand(held))

    def test_a_job_its_owner_delivered_by_hand_has_ended_and_is_in_nobodys_hands(self):
        # Before: on the record of a real run the owner held the job, chose its candidate and delivered it by hand.
        # No worker was started after the hold, so by its events the delivered job stayed in its owner's hands
        # for ever: a host waited an hour, reported it as held and never summarized its result.
        controller, job, config = self.frozen()
        job_id, directory = job["job_id"], self.private(job, "")
        controller.hold(job_id)
        self.taken(directory)
        job_debug.call(directory, "get_run_state", allow_execution=True)
        self.assertTrue(self.in_hand(controller.status(job_id)))
        # The delivery called by hand, as job_tools.deliver records it; the calls by hand settle nothing behind it.
        result = {"status": "completed_with_gaps", "gaps": ["behavior_not_preserved"]}
        job_debug._manual(directory, True, lambda _: execution._event(
            directory, "completed", "Delivered with gaps (behavior_not_preserved); no full preservation claim is made.",
            status="completed_with_gaps", result=result, resume_available=False))
        delivered = controller.status(job_id)
        self.assertEqual((delivered["status"], delivered["result"], delivered["resume_available"]),
                         ("completed_with_gaps", result, False))
        self.assertEqual([(event["phase"], event.get("codes")) for event in delivered["events"][-2:]],
                         [("paused", ["owner_by_hand"]), ("completed", None)])  # no worker was started for it
        self.assertFalse(self.in_hand(delivered))

    def test_a_job_that_paused_by_itself_is_in_nobodys_hands(self):
        controller, job_id, _ = self.paused()  # paused, with no word of its owner
        record = controller.status(job_id)
        self.assertEqual((record["status"], record["pause"]["reason"]), ("paused", "owner_hold"))  # (the reason no wait gives)
        self.assertFalse(self.in_hand(record))


class HoldTakesEffectTests(unittest.TestCase):
    """The event with which a worker takes its owner's hold has the hold's code, as the request had: what the
    worker really writes (execution._worker on a synthetic job)."""
    setUp = paused.WorkerSettlementTests.setUp
    settle = paused.WorkerSettlementTests.settle
    in_hand = staticmethod(OwnersHandsTests.in_hand)

    def asked_while_its_worker_started(self):
        """The record of a job whose owner resumed it and asked it to hold before the worker's first event."""
        record = {"job_id": "e" * 32, "status": "paused", "phase": "paused", "events": []}
        record = execution._with_event(record, "queued", "Validated checkpoint accepted; resuming only unfinished "
                                       "stages.", "queued")  # the resume's first event
        record = execution._with_event(record, "queued", "The owner asked the job to hold after its current step.",
                                       "queued", event_codes=[execution.OWNER_HOLD_REQUESTED])  # as hold() writes it
        self.assertTrue(self.in_hand(record))
        record = execution._with_event(record, "resuming", "Resuming a validated refactoring checkpoint.", "running")
        self.assertFalse(self.in_hand(record))  # for the length of the worker's first step, a job that runs
        return record

    def test_a_hold_asked_between_a_resume_and_its_workers_start_is_still_the_owners_once_it_takes_effect(self):
        # Before: the worker's first event followed the hold's request and the pause that took the hold had no
        # code, so a host of the job's code read a job in nobody's hands, paused with a resume offered, and
        # resumed the job its owner had just held.
        held = self.settle(execution.JobHeld("held"), before=self.asked_while_its_worker_started())
        self.assertEqual((held["status"], held["resume_available"], held["events"][-1]),
                         ("paused", True, {"phase": "paused", "message": job_debug.HELD, "time": held["events"][-1]["time"],
                                           "codes": ["owner_hold_requested"]}))
        self.assertTrue(self.in_hand(held))
        # The hold of a job of the fixed strategy takes effect with a failed record: the same code on its event.
        held = self.settle(execution.JobHeld("held"), strategy="fixed", before=self.asked_while_its_worker_started())
        self.assertEqual((held["status"], held["error"], held["resume_available"], held["events"][-1].get("codes")),
                         ("failed", job_debug.HELD, True, ["owner_hold_requested"]))
        self.assertTrue(self.in_hand(held))

    def test_a_stop_that_is_no_hold_of_the_owners_says_nothing_of_it(self):
        for error, status in ((execution.AwaitingOwner("asked"), "paused"), (execution.AwaitingAuthorization("asked"), "paused"),
                              (RuntimeError("broke"), "failed")):
            with self.subTest(error=type(error).__name__):
                record = self.settle(error)
                self.assertEqual((record["status"], record["events"][-1].get("codes")), (status, None))
                self.assertFalse(self.in_hand(record))
        # A hold that a cancellation overtook is a cancelled job.
        execution._save(self.directory / "cancel.json", {"requested_at": "now"})
        record = self.settle(execution.JobHeld("held"))
        self.assertEqual((record["status"], record["error"], record["events"][-1].get("codes")),
                         ("cancelled", "Job cancelled.", None))


if __name__ == "__main__":
    unittest.main()
