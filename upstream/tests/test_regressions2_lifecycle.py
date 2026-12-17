# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the job lifecycle found by the design review's second round (B85, B86, B87, B92,
B93). Each test failed on the code before its fix.

- B85: an owner's call on a running controller job waited for its worker without limit, and a
  ticket whose owner gave up stayed queued and ran later.
- B86: a public visitor's Resume undid the owner's hold or cancel of that visitor's job.
- B87: ``nanolize stop`` said job workers were paused (resumable); they are cancelled, and one
  stopped before its first checkpoint cannot be resumed.
- B92: a stop the controller's agent may override that would end the job for good (an unusable
  baseline, frozen inputs that changed) ended it failed when the agent did not answer, though a
  resume would ask it again.
- B93: under the controller's ``total_tokens``, one round with unknown usage ended the asking in
  every later session.
"""
import dataclasses
import hashlib
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_paused as paused
import test_job_tools as tools
import test_next_loop as loop
import test_stop as stopping

from nanolize import execution, job_debug, job_runner, public_review, stop
from nanolize.execution_server import ReviewServer
from nanolize.job_tools import read_journal
from nanolize.strategies import Stop, controller

ROOT = Path(__file__).resolve().parents[1]
SECRET = "private-test-token-" + "A" * 48
ORIGIN = "https://review.example.test"


def serve(test, server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
    thread.start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return server


def post(port, path, body, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json", **headers})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


# B85 ------------------------------------------------------------------------------------------------

class UntakenCallTests(paused.FrozenJob):
    """A call no worker takes in time is withdrawn and refused, and a worker never runs it later."""

    def running(self):
        """A controller job whose record says running under a Slurm lease whose batch job is gone."""
        _, job, config = self.frozen()
        directory = self.private(job, "")
        generation = "f" * 32
        config = {**config, "launch_generation": generation, "launch_owner": config["job_id"] + "-" + generation}
        execution._save(directory / "config.json", config)
        execution._save(directory / "launches" / generation / "lease.json",
                        {"kind": "slurm", "owner": config["launch_owner"], "job_id": "999999"})
        execution._update_public(directory, lambda record: {**record, "status": "running"})
        return directory, config

    def test_a_call_no_worker_takes_is_withdrawn_and_refused(self):
        directory, config = self.running()
        self.assertTrue(job_runner.working(config))  # the lease is taken at its word: no scheduler is asked
        journal, outcome = read_journal(directory), []

        def call():
            try:
                outcome.append(job_debug.call(directory, "record_unknown", {"question": "Is zero a value?"},
                                              allow_execution=True))
            except BaseException as error:  # noqa: B036 - the test reads it
                outcome.append(error)
        with patch.object(job_runner, "TAKE_WAIT", 0.5):
            caller = threading.Thread(target=call, daemon=True)
            caller.start()
            caller.join(30)
        if caller.is_alive():  # before: it waited for as long as the record said running
            execution._update_public(directory, lambda record: {**record, "status": "failed", "resume_available": True})
            caller.join(30)
            self.fail("the owner's call waited for a worker that never took it")
        [error] = outcome
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("did not take this call within 0.5 seconds", str(error))
        self.assertIn("nothing ran", str(error))
        self.assertEqual(sorted(path.name for path in (directory / job_runner.REQUESTS).glob("*")), [])
        self.assertEqual(read_journal(directory), journal)

    def test_a_worker_never_runs_a_call_its_owner_no_longer_waits_for(self):
        directory, config = self.running()
        requests = directory / job_runner.REQUESTS
        ticket = uuid.uuid4().hex
        execution._save(requests / (ticket + ".call.json"),
                        {"request_id": "owner-gone", "tool": "record_unknown", "params": {"question": "Is zero a value?"},
                         "background": False, "caller": "owner", "time": execution._now(), "expires": time.time() - 1})
        job_runner.serve(job_runner.configured(config))
        # Before: the worker took it and ran it, long after its owner (a killed client) had given up.
        self.assertEqual(sorted(path.name for path in requests.glob("*")), [])
        self.assertFalse(any(entry.get("id") == "owner-gone" for entry in read_journal(directory)))


class UntakenRequestTests(unittest.TestCase):
    """job_runner.request around its deadline, with a worker played by the test."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = {"job_dir": temporary.name}
        self.requests = Path(temporary.name) / job_runner.REQUESTS
        self.enterContext(patch.object(job_runner, "working", return_value=True))

    def ask(self, wait):
        outcome = []

        def call():
            try:
                outcome.append(job_runner.request(self.config, "get_run_state", {}, request_id="owner-x", wait=wait))
            except BaseException as error:  # noqa: B036 - the test reads it
                outcome.append(error)
        caller = threading.Thread(target=call, daemon=True)
        caller.start()
        return caller, outcome

    def ticket(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            found = list(self.requests.glob("*.call.json"))
            if found:
                return found[0]
            time.sleep(0.01)
        self.fail("no ticket was written")

    def test_a_call_taken_before_the_deadline_is_answered_after_it(self):
        caller, outcome = self.ask(1.0)
        call = self.ticket()
        taken = call.with_name(call.name.replace(".call.", ".taken."))
        call.replace(taken)  # the worker takes it in time, and its tool runs past the deadline
        time.sleep(1.6)
        job_runner._reply(json.loads(taken.read_text()), taken, taken.with_name(taken.name.replace(".taken.", ".answer.")),
                          result={"outcome": "ok"})
        caller.join(10)
        self.assertEqual(outcome, [{"outcome": "ok"}])

    def test_a_call_the_worker_withdrew_as_expired_is_refused_not_waited_for(self):
        caller, outcome = self.ask(2.0)
        self.ticket().unlink()  # a worker whose clock is ahead withdrew it (serve)
        caller.join(10)
        self.assertFalse(caller.is_alive(), "the owner waited for an answer to a call no worker took")
        self.assertIsInstance(outcome[0], RuntimeError)
        self.assertIn("did not take this call", str(outcome[0]))


# B86 ------------------------------------------------------------------------------------------------

class OwnerStopTests(paused.FrozenJob):
    """The owner's hold or cancel stands against a public visitor's resume; the owner still resumes."""

    def held(self):
        """A frozen controller job that ran until its owner held it (the worker settled it paused)."""
        owner, job, _ = self.frozen()
        directory = self.private(job, "")
        execution._update_public(directory, lambda record: {**record, "status": "running"})
        held = owner.hold(job["job_id"])
        self.assertEqual(held["status"], "running")
        (directory / job_runner.REQUESTS / job_runner.HOLD).replace(directory / job_runner.REQUESTS / job_runner.HELD)
        execution._update_public(directory, lambda record: execution._paused(record, "Held by the owner."))
        self.enterContext(patch.object(owner, "_launch"))  # a resume starts no real worker
        return owner, job["job_id"], directory

    def test_a_visitors_resume_never_undoes_the_owners_hold_or_cancel(self):
        owner, job_id, directory = self.held()
        with self.assertRaisesRegex(execution.OwnerStopped, "only the owner can resume it"):
            owner.resume(job_id, visitor=True)
        self.assertEqual(owner.status(job_id)["status"], "paused")  # the refusal changed nothing
        self.assertEqual(owner.resume(job_id)["status"], "queued")  # the owner's resume takes the stop back
        self.assertFalse((directory / execution.OWNER_STOP).exists())
        # The visitor's own cancel is not the owner's: the visitor resumes what it alone stopped.
        self.assertEqual(owner.cancel(job_id, visitor=True)["status"], "cancelled")
        self.assertFalse((directory / execution.OWNER_STOP).exists())
        self.assertEqual(owner.resume(job_id, visitor=True)["status"], "queued")
        # The owner's cancel stands.
        self.assertEqual(owner.cancel(job_id)["status"], "cancelled")
        with self.assertRaises(execution.OwnerStopped):
            owner.resume(job_id, visitor=True)
        self.assertEqual(owner.status(job_id)["status"], "cancelled")

    def test_the_gateway_says_a_visitor_asks_and_the_service_refuses_its_resume(self):
        owner, job_id, directory = self.held()
        private = serve(self, ReviewServer(owner, auth_token=SECRET, document=b"<html>Review</html>", public=True))
        gateway = serve(self, public_review.PublicReviewServer(
            private.url, SECRET, b"<html>Review</html>", origin=ORIGIN, manifest_sha256=owner.plan["manifest_sha256"],
            operation_contract_digest=owner.operation_contract_digest, state_path=self.base / "public-jobs.json"))
        connection = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=30)
        try:
            connection.request("GET", "/", headers={"Host": "review.example.test"})
            response = connection.getresponse()
            response.read()
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        finally:
            connection.close()
        session = hashlib.sha256(cookie.split("=", 1)[1].split(".")[0].encode()).hexdigest()
        gateway.state["submissions"]["selection"] = {"owner": session, "key_sha256": "0" * 64, "job_id": job_id}
        body = {"operation_contract_digest": owner.operation_contract_digest}
        browser = {"Host": "review.example.test", "Origin": ORIGIN, "Cookie": cookie}
        code, answer = post(gateway.server_port, "/api/jobs/" + job_id + "/resume", body, **browser)
        self.assertEqual((code, answer), (409, {"error": "The owner stopped this job; only the owner can resume it"}))
        self.assertEqual(owner.status(job_id)["status"], "paused")  # before: the visitor's Resume queued it again
        # The owner's own clients (here its token, without the gateway's mark) resume it.
        code, answer = post(private.server_address[1], "/api/jobs/" + job_id + "/resume", body,
                            Authorization="Bearer " + SECRET)
        self.assertEqual((code, answer["status"]), (202, "queued"))


# B87 ------------------------------------------------------------------------------------------------

class StopWordsTests(unittest.TestCase):
    """nanolize stop says that it cancels jobs, and what a cancelled job can still do."""
    setUp = stopping.StopTests.setUp
    spawn = stopping.StopTests.spawn
    actions = stopping.StopTests.actions

    def test_stop_says_running_jobs_are_cancelled_and_which_can_be_resumed(self):
        job = self.spawn(*stopping.JOB)
        result = stop.stop_processes(dry_run=True)
        self.assertEqual(self.actions(result), {job.pid: ("job", "other", "would_cancel")})  # before: would_pause
        self.assertIn("a cancelled job with a checkpoint can be resumed (nanolize job-resume), one stopped before its "
                      "first checkpoint cannot", result["summary"])
        self.assertEqual(self.actions(stop.stop_processes()), {job.pid: ("job", "other", "cancelled")})

    def test_what_the_worker_records_is_what_stop_says(self):
        settled = paused.WorkerSettlementTests("settle")
        settled.setUp()
        self.addCleanup(settled.doCleanups)
        error = execution.JobCancelled("Worker interrupted; candidate and evidence retained")  # its SIGTERM
        record = settled.settle(error)
        self.assertEqual((record["status"], record["error"], record["resume_available"]), ("cancelled", "Job cancelled.", True))
        for name in ("checkpoint.json", "checkpoint-seal.json"):
            (settled.directory / name).unlink(missing_ok=True)
        real = execution._save
        with patch.object(execution, "_save", side_effect=lambda path, value: None if Path(path).name == "checkpoint.json"
                          else real(path, value)):
            record = settled.settle(error)  # stopped before its first checkpoint
        self.assertEqual((record["status"], record["resume_available"]), ("cancelled", False))

    def test_the_documentation_says_stop_cancels_jobs(self):
        texts = {name: (ROOT / name).read_text(encoding="utf-8")
                 for name in ("docs/manual.md", "docs/manual.zh-CN.md", "skills/nanolize-run/SKILL.md", "docs/job-tools.md",
                              "src/nanolize/mcp_server.py", "src/nanolize/cli_workflow.py",
                              # The short entry point's own section on stop still said "It pauses running jobs
                              # (they stay resumable)" and told the host to report "what it paused".
                              "skills/nanolize/SKILL.md")}
        for name, text in texts.items():
            for wrong in ("pause jobs (resumable)", "is paused and can be resumed", "is paused (it can be resumed)",
                          "cancels jobs resumably", "Paused jobs stay resumable", "Pause running", "暂停 job（可恢复）",
                          "会被暂停，之后可以恢复", "已取消、可恢复", "pauses running jobs", "what it paused",
                          "resume a paused job"):
                self.assertNotIn(wrong, " ".join(text.split()), name)
        for name in ("docs/manual.md", "docs/manual.zh-CN.md", "skills/nanolize-run/SKILL.md", "skills/nanolize/SKILL.md"):
            self.assertRegex(texts[name], r"first checkpoint|第一个检查点", name)


# B92 ------------------------------------------------------------------------------------------------

class UnansweredStopTests(unittest.TestCase):
    """Real workers: an unusable baseline the agent did not answer at pauses the job; a resume asks again."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_job_exit = fixture.ExecutionTests.await_job_exit
    launch = loop.WorkerTests.launch
    halt = staticmethod(loop.WorkerTests.halt)
    finish = loop.WorkerTests.finish

    def test_an_unusable_baseline_the_agent_did_not_answer_at_pauses_the_job_and_a_resume_asks_again(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]  # fails on the original
        # The mainline takes the job to its first full comparison: nobody could lift the stop before it, so the stop
        # waits there, and the agent's first round is asked at it. That round has no answer. (The script froze,
        # wrote and compared in two rounds of its own first, the job's first steps before the rule of the first
        # comparison; under the rule they were rounds after the comparison, and the test passed all the same.)
        owner, job, agent = self.launch(otherwise="fail")
        waiting = self.finish(owner, job, "paused")  # before: failed, and no resume was offered
        self.assertEqual((waiting["pause"], waiting["resume_available"], waiting["actions"]),
                         ({"reason": "controller_unavailable", "awaiting": []}, True, ["cancel", "resume"]), waiting)
        self.assertNotIn("error", waiting)
        self.assertIn("did not answer at a stop it may override (the original baseline is no usable behavior oracle)",
                      waiting["events"][-1]["message"])
        self.assertNotIn(self.manifest["checks"][0]["name"], json.dumps(waiting))  # the stop's own words stay private
        directory = self.private(job, "")
        failure = json.loads((directory / "failure.json").read_text())
        self.assertEqual(failure["type"], "ControllerUnanswered")
        self.assertIn(self.manifest["checks"][0]["name"], failure["message"])
        self.await_job_exit(owner, job)
        # What ran before the stop is the mainline's: the freeze, the first implementation, its save, its comparison.
        ops = lambda: [entry for entry in read_journal(directory) if entry["kind"] == "op"]  # noqa: E731
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in ops()], [(name, loop.ADVICE) for name in loop.FIRST])
        # Asked again, the agent delivers the candidate the job holds, with its gaps.
        deliver = [["select_candidate", {"candidate_id": "candidate-1", "reason": "The candidate there is"}],
                   ["deliver", {"reason": "Delivered with the baseline's gaps"}]]
        agent.set(["fail", deliver], otherwise="fail")
        self.assertEqual(owner.resume(job["job_id"])["status"], "queued")
        result = self.wait(owner, job, timeout=120)
        self.assertIn(result["status"], {"completed_with_gaps", "delivered_with_failures"}, result)
        self.await_job_exit(owner, job)  # the delivery's line is journaled after the record (loop.WorkerTests.finish)
        decisions = [entry["result"] for entry in read_journal(directory) if entry["kind"] == "decision"]
        self.assertEqual([(item["round"], item["outcome"]) for item in decisions], [(1, "unavailable"), (2, "applied")])
        self.assertEqual([(entry["tool"], entry["caller"], entry["ref"]) for entry in ops()[len(loop.FIRST):]],
                         [("select_candidate", controller.CALLER, {"round": 2, "index": 0}),
                          ("deliver", controller.CALLER, {"round": 2, "index": 1})])


class UnansweredRuleTests(unittest.TestCase):
    """Which stops the agent did not answer at pause the job, and how the worker records them."""
    # A controller job's configuration, as far as the rule reads it (controller.admission: the policy, the time left).
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000,
              "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}

    def state(self, *outcomes, session=2, compared=True):
        """A controller job whose rounds were ``outcomes`` (session, outcome), held after its first full
        comparison (tools.COMPARED), as every round is; ``compared`` false: a job that has not compared yet."""
        decisions = tuple({"kind": "decision", "session": number, "outcome": outcome,
                           "result": {"round": index, "outcome": outcome}}
                          for index, (number, outcome) in enumerate(outcomes, 1))
        state = tools.state("frozen", ops=[tools.COMPARED] if compared else (), config=self.CONFIG)
        return dataclasses.replace(state, session=session, decisions=decisions)

    def test_a_stop_that_would_end_the_job_pauses_it_where_a_resume_asks_the_agent_again(self):
        unusable = Stop(execution.BaselineUnusable("core-contract failed on the original"), overridable=True)
        changed = Stop(execution.CheckpointInvalid("frozen inputs changed"), overridable=True)
        for outcome in ("unavailable", "invalid", "disabled", "usage_unknown"):
            for stop_ in (unusable, changed):
                with self.subTest(outcome=outcome, stop=type(stop_.error).__name__):
                    taken = controller._unanswered(self.state((1, "applied"), (2, outcome)), stop_)
                    self.assertIsInstance(taken.error, execution.ControllerUnanswered)
                    self.assertIs(taken.error.stop, stop_.error)
                    self.assertIn("did not answer at a stop it may override", taken.error.public_text)
        # Out of rounds, seconds or tokens nothing asks it again; an earlier session's word is not this one's.
        for state in (self.state((1, "unavailable"), (2, "budget_exhausted")), self.state((1, "unavailable"))):
            self.assertIs(controller._unanswered(state, unusable), unusable)
        # Stops the agent may not override, or that wait for a budget anyway, stay as they are.
        kept_ = (Stop(execution.BaselineUnusable("x")), Stop(execution.budget_wait("time_exhausted"), overridable=True),
                 Stop(execution.RejectedOutputLimit("x", "rejected_output"), overridable=True))
        for kept in kept_:
            self.assertIs(controller._unanswered(self.state((2, "unavailable")), kept), kept)
        # Before the job's first full comparison no round is held by rule (controller.MAINLINE), so there was no
        # agent to answer and no resume would ask one: the stop of an unusable baseline waits for the owner as
        # well, and says that no round was held. So it does in a job whose journal holds rounds from before the
        # rule (one an earlier version started), whatever the latest of them was.
        for state in (self.state(compared=False), self.state((2, "applied"), compared=False),
                      self.state((1, "unavailable"), (2, "budget_exhausted"), compared=False)):
            taken = controller._unanswered(state, unusable)
            self.assertIsInstance(taken.error, execution.ControllerUnanswered)
            self.assertIs(taken.error.stop, unusable.error)
            self.assertIn("where no controller round is held", taken.error.public_text)
            self.assertNotIn("did not answer", taken.error.public_text + str(taken.error))
            for kept in kept_:
                self.assertIs(controller._unanswered(state, kept), kept)

    def settle(self, error, checkpoint):
        settled = paused.WorkerSettlementTests("settle")
        settled.setUp()
        self.addCleanup(settled.doCleanups)
        if checkpoint:
            return settled.settle(error)
        (settled.directory / "worktree").mkdir()  # its freeze ran: the stop of an unsafe baseline before the seal
        real = execution._save
        with patch.object(execution, "_save", side_effect=lambda path, value: None if Path(path).name == "checkpoint.json"
                          else real(path, value)):
            return settled.settle(error)

    def test_the_worker_pauses_the_job_also_before_its_first_checkpoint(self):
        error = execution.ControllerUnanswered(execution.BaselineUnusable("core-contract changed frozen inputs"))
        for checkpoint in (True, False):
            with self.subTest(checkpoint=checkpoint):
                record = self.settle(error, checkpoint)
                self.assertEqual((record["status"], record["waits_for"], record["resume_available"]),
                                 ("paused", "controller_unavailable", True))
                self.assertNotIn("error", record)
                self.assertNotIn("core-contract", json.dumps(record))
        self.assertIn("controller_unavailable", execution.WAITS)


# B93 ------------------------------------------------------------------------------------------------

class UnknownUsageTests(unittest.TestCase):
    """Unknown usage under total_tokens ends the asking for its session only; reported tokens count in all."""

    def state(self, session, decisions, total_tokens=10 ** 6):
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32,
                  "strategy": controller.normalize_policy({"runner_argv": ["agent"], "total_tokens": total_tokens})}
        # Every round came after the job's first full comparison (tools.COMPARED): none is held before it. Each has
        # its number, as the journal's decision lines do (the comparison's line belongs to no round).
        decisions = [{**entry, "result": {"round": number, **entry["result"]}} for number, entry in enumerate(decisions, 1)]
        return dataclasses.replace(tools.state("frozen", ops=[tools.COMPARED], config=config, decisions=decisions),
                                   session=session)

    @staticmethod
    def round(session, outcome, tokens, **more):
        return {"kind": "decision", "session": session, "outcome": outcome,
                "result": {"outcome": outcome, "duration_seconds": 1, "tokens": tokens, **more}}

    def test_a_round_with_unknown_usage_ends_the_asking_for_its_session_only(self):
        decisions = [self.round(1, "unavailable", None), self.round(1, "applied", 10)]
        with patch.object(controller, "_seconds_left", return_value=3600):
            self.assertEqual(controller.admission(self.state(1, decisions))[0], "usage_unknown")
            for session in (2, 5):  # before: usage_unknown in every later session
                self.assertIsNone(controller.admission(self.state(session, decisions))[0], session)
            # So does a round only one of whose two answers reported its tokens; what it reported counts.
            partial = [self.round(1, "applied", 7, usage_complete=False)]
            self.assertEqual(controller.admission(self.state(1, partial))[0], "usage_unknown")
            self.assertIsNone(controller.admission(self.state(2, partial, total_tokens=8))[0])
            self.assertEqual(controller.admission(self.state(2, partial, total_tokens=7))[0], "budget_exhausted")
            # Reported tokens count against the budget in every session.
            spent = [self.round(1, "unavailable", None), self.round(1, "applied", 10), self.round(2, "applied", 6)]
            self.assertEqual(controller.admission(self.state(3, spent, total_tokens=16))[0], "budget_exhausted")
            self.assertIsNone(controller.admission(self.state(3, spent, total_tokens=17))[0])

    def test_a_later_session_may_correct_a_refused_answer(self):
        decisions = [self.round(1, "unavailable", None), self.round(2, "applied", 10)]
        self.assertTrue(controller._correctable(self.state(2, decisions, total_tokens=100), {"tokens": 5}, 600))
        self.assertFalse(controller._correctable(self.state(2, decisions, total_tokens=15), {"tokens": 5}, 600))
        self.assertFalse(controller._correctable(self.state(1, decisions, total_tokens=100), {"tokens": 5}, 600))

    def test_the_guide_says_a_round_without_usage_ends_the_asking_until_a_resume(self):
        from nanolize import prompts
        self.assertIn("or under a token budget for your rounds after one round whose token usage was not reported, the "
                      "job follows the advice without you until it is resumed", prompts.text("controller.guide"))


if __name__ == "__main__":
    unittest.main()
