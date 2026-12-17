# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the owner's operations and their front ends (review 2026-11, area "owner").

Each class names the finding it pins. The jobs are built in this process (no worker runs unless
a test says so), the review services and the public gateway listen on loopback only, and no
model is called.
"""
import contextlib
import http.client
import io
import json
import subprocess
import sys
import threading
import time
import types
import unittest
import uuid
from unittest.mock import Mock, patch

import test_job_calls_by_hand as by_hand
import test_job_paused as paused
import test_review_submit as submitting
import test_run_watch as watching

from nanolize import (check_executor, cli, execution, execution_server, job_debug, mcp_server, public_review,
                      run_dashboard)
from nanolize.execution_backends import machine, process_identity


class VisitorTakesNoOwnersJobTests(submitting.Fixture):
    """B01. A public review with room for two jobs, whose owner submitted the review's selection
    (review-submit). A visitor sent that selection written another way: the gateway's fingerprint
    differed, so it reserved a second job for it and forwarded it; the review service matched the
    owner's job to it (_known) and answered with it, and the gateway recorded that job as the
    visitor's, who could then cancel, resume or clean up the owner's job."""

    def setUp(self):
        super().setUp()
        self.private = self.review(public=True)
        self.submit = self.accepting()
        patcher = patch.object(self.controller, "submit", side_effect=self.submit)
        patcher.start()
        self.addCleanup(patcher.stop)

    browser = submitting.PublicReviewOwnerSubmitTests.browser

    def gateway(self):
        """The review's gateway with room for two jobs, as the review service builds it (PublicReview)."""
        gateway = public_review.PublicReview(self.private, self.base, origin="https://review.example.test",
                                             manifest_sha256=self.controller.plan["manifest_sha256"],
                                             max_jobs=2).gateway
        self.private.gateway = self.serve(gateway)
        return gateway

    def visit(self, gateway, **written):
        """The owner's job, then a visitor's submission of the owner's selection with ``written`` in it
        and that visitor's Cancel, Resume and Retry cleanup of what came back; the answers."""
        self.gateway = gateway
        code, job = self.control(self.private, {})
        self.assertEqual(code, 202, job)
        self.assertEqual(self.submit.selections, [self.page])
        sent = {**self.page, **written}
        connection = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=30)
        try:
            connection.request("GET", "/", headers={"Host": "review.example.test"})
            response = connection.getresponse()
            response.read()
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        finally:
            connection.close()
        session = {"Host": "review.example.test", "Origin": "https://review.example.test", "Cookie": cookie}
        digest = self.controller.operation_contract_digest
        code, answer = self.post(gateway, "/api/jobs", {**sent, "operation_contract_digest": digest},
                                 **session, **{"Idempotency-Key": "visitor-1"})
        controls = {}
        for action in ("cancel", "resume", "cleanup"):
            with patch.object(self.controller, action, side_effect=AssertionError("a visitor reached " + action)):
                controls[action] = self.post(gateway, "/api/jobs/" + job["job_id"] + "/" + action,
                                             {"operation_contract_digest": digest}, **session)[0]
        return job, (code, answer), controls

    def test_a_selection_written_another_way_is_the_owners_selection_and_its_job_stays_the_owners(self):
        gateway = self.gateway()
        # The page's own form of the selection the owner submitted: the percentage an integer, a name twice.
        self.assertIs(type(self.page["retain_percent"]), float)
        job, (code, answer), controls = self.visit(gateway, retain_percent=50, excluded=["extra", "extra"])
        # The visitor is answered with the job of that selection, as any browser that sends it is.
        self.assertEqual((code, answer.get("job_id")), (202, job["job_id"]), answer)
        self.assertEqual(controls, {"cancel": 403, "resume": 403, "cleanup": 403})
        [record] = gateway.state["submissions"].values()  # one selection, one reservation
        self.assertEqual((record["owner"], record["job_id"]), ("owner", job["job_id"]))
        self.assertEqual(len(self.submit.calls), 1)
        # The second job of the quota is still there for another selection.
        code, other = self.browser({"retain_percent": 80}, key="visitor-2")
        self.assertEqual(code, 202, other)
        self.assertNotEqual(other["job_id"], job["job_id"])

    def test_the_gateway_never_gives_a_browser_a_job_another_submission_holds(self):
        # A review service that takes a visitor's selection, another one to the gateway, for the
        # owner's: it answers the visitor's with the owner's job, which the gateway must neither
        # record as the visitor's nor count a second time.
        gateway = self.gateway()
        with patch.object(execution_server, "_same_selection", return_value=True):
            job, (code, answer), controls = self.visit(gateway, retain_percent=80)
        self.assertEqual((code, answer.get("job_id")), (202, job["job_id"]), answer)
        self.assertEqual(controls, {"cancel": 403, "resume": 403, "cleanup": 403})
        holders = [record for record in gateway.state["submissions"].values() if record.get("job_id") == job["job_id"]]
        self.assertEqual([record["owner"] for record in holders], ["owner"])
        self.assertEqual(len(gateway.state["submissions"]), 1)
        self.assertEqual(len(self.submit.calls), 1)
        code, other = self.browser({"retain_percent": 80}, key="visitor-2")
        self.assertEqual(code, 202, other)


SPENT = ("The job's run time is spent and nothing accepted can be delivered. The job keeps its candidates and "
         "evidence: add run time (nanolize job-resume --add-seconds N, or extra_seconds), or resume with --deliver "
         "(or deliver) for the best candidate there is.")


class BudgetRefusalReachesTheOwnerTests(unittest.TestCase):
    """B31. A resume without what a job paused for its budget lacks raises JobBudgetExceeded (or
    TokenBudgetExceeded), a JobStopped and no ValueError or RuntimeError: nanolize job-resume printed
    a traceback (and no JSON with --json), and the MCP tool answered only "Error executing tool",
    so the way on in the refusal never reached the owner."""

    def command(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = cli.main(["job-resume", "a" * 32, "b" * 32, "--state-root", "state", "--allow-execution",
                             *arguments])
        return code, output.getvalue(), errors.getvalue()

    def test_the_command_reports_the_refusal_and_its_way_on(self):
        for error in (execution.JobBudgetExceeded(SPENT), execution.TokenBudgetExceeded("add tokens (--add-tokens N)")):
            with self.subTest(error=type(error).__name__), \
                    patch.object(execution_server, "resume_execution_job", side_effect=error):
                code, output, _ = self.command("--json")
                self.assertEqual(code, 2)
                self.assertEqual(json.loads(output), {"schema_version": 1, "error": type(error).__name__,
                                                      "message": str(error)})
                code, output, errors = self.command()
                self.assertEqual((code, output, errors), (2, "", "nanolize: " + str(error) + "\n"))

    def test_the_tool_raises_the_refusal_as_a_tool_error_with_its_way_on(self):
        with patch.object(execution_server, "resume_execution_job", side_effect=execution.JobBudgetExceeded(SPENT)), \
                self.assertRaises(mcp_server.ToolError) as refused:
            mcp_server.resume_execution_job("state", "a" * 32, "b" * 32, allow_execution=True)
        self.assertEqual(str(refused.exception), "JobBudgetExceeded: " + SPENT)

    def test_the_pause_names_each_way_on_as_the_tools_argument_beside_the_commands_option(self):
        # The pause's sentence is the event a host reads in the job's status and the refusal its tool raises.
        # Before, it named the ways on in the command's spelling alone (--add-seconds N, --add-tokens N,
        # --deliver), which resume_execution_job does not have.
        import inspect
        arguments = inspect.signature(mcp_server.resume_execution_job).parameters
        for waits, remaining, verified, ways in (
                ("budget_exhausted", 600.0, True, ("--add-seconds N, or extra_seconds)", "--deliver (or deliver)")),
                ("budget_exhausted", 0.0, True, ("--add-seconds N, or extra_seconds) to continue.",)),
                ("token_budget_exhausted", 600.0, False, ("--add-tokens N, or extra_tokens) to continue.",)),
                ("token_budget_exhausted", 0.0, True,
                 ("--add-tokens N --add-seconds N, or extra_tokens and extra_seconds) to continue.",))):
            with self.subTest(waits=waits, remaining=remaining), \
                    patch.object(execution, "_budget_remaining", return_value=remaining), \
                    patch.object(execution, "_verified_candidate", return_value=verified):
                told = execution._budget_pause(waits, {}, "job")
            for way in ways:
                self.assertIn(way, told)
            self.assertEqual("--deliver" in told, verified and remaining > 0, told)  # offered only where it works
        for argument in ("extra_seconds", "extra_tokens", "deliver"):
            self.assertIn(argument, arguments)
            self.assertIn(argument, inspect.getdoc(mcp_server.resume_execution_job))


class AdoptingResumeFrontEndTests(unittest.TestCase):
    """The owner's word to take a job onto the code that resumes it (ExecutionController.resume's
    adopt_runtime) reaches the job from the command and from execution_server, and not from the MCP
    tool: a parameter or a sentence there is part of the operation contract, and the code that had
    it could adopt no job made before it, which is every job the adoption is for."""

    def test_the_command_passes_the_owners_word_and_a_plain_resume_passes_none(self):
        for arguments, expected in ((["--adopt-runtime"], {"allow_execution": True, "adopt_runtime": True}),
                                    ([], {"allow_execution": True})):
            with self.subTest(arguments=arguments), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(execution_server, "resume_execution_job", return_value={"status": "queued"}) as resume:
                code = cli.main(["job-resume", "a" * 32, "b" * 32, "--state-root", "state", "--allow-execution",
                                 "--json", *arguments])
            self.assertEqual((code, resume.call_args.args, resume.call_args.kwargs),
                             (0, ("state", "a" * 32, "b" * 32), expected))

    def test_the_server_function_passes_it_to_the_jobs_controller(self):
        controller = Mock()
        with patch.object(execution_server, "_job_controller", return_value=controller):
            execution_server.resume_execution_job("state", "a" * 32, "b" * 32, allow_execution=True, adopt_runtime=True)
            execution_server.resume_execution_job("state", "a" * 32, "b" * 32, allow_execution=True)
        self.assertEqual([call.kwargs["adopt_runtime"] for call in controller.resume.call_args_list], [True, False])

    def test_the_tool_of_the_operation_contract_does_not_take_it(self):
        import inspect
        self.assertNotIn("adopt_runtime", inspect.signature(mcp_server.resume_execution_job).parameters)
        self.assertNotIn("adopt_runtime", mcp_server.resume_execution_job.__doc__)


def live_launch(test, directory):
    """Give the job the launch of a worker that still runs (a process that sleeps), as a job its
    worker runs has it; the process ends with the test."""
    config = json.loads((directory / "config.json").read_text())
    generation = uuid.uuid4().hex
    owner = config["job_id"] + "-" + generation
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    test.addCleanup(process.wait)
    test.addCleanup(process.kill)
    lease = directory / "launches" / generation / "lease.json"
    execution._save(lease, {"schema_version": 1, "kind": "local", "owner": owner, **process_identity(process.pid),
                            "children_path": str(lease.parent / "children.json"), "machine": machine()})
    execution._save(directory / "config.json", {**config, "launch_generation": generation, "launch_owner": owner})
    return process


class ChecksMovedOnlyOnceStoppedTests(paused.FrozenJob):
    """B56. nanolize job-resume --checks-local on a job that had not stopped (a worker ran it, it
    was queued or being cancelled) did nothing and exited 0: the move happens only where a resume
    starts the job, and a resume of a running job returns its status. More time, --deliver and
    --exclude-unrunnable are refused in that state."""

    def test_checks_are_moved_only_for_a_job_that_has_stopped(self):
        controller, job, _ = self.frozen()
        directory = self.private(job, "")
        state = {"kind": "slurm", "node": "node-1", "reason": "test"}  # its checks run on a compute node
        execution._save(directory / check_executor.STATE, state)
        worker = live_launch(self, directory)
        for status in ("running", "queued", "cancelling"):
            with self.subTest(status=status):
                execution._update_public(directory, lambda record: {**record, "status": status})
                with patch.object(check_executor, "move_local", side_effect=AssertionError("moved")), \
                        patch.object(controller, "_launch", side_effect=AssertionError("launched")), \
                        self.assertRaisesRegex(ValueError, "once it has stopped"):
                    controller.resume(job["job_id"], checks_local=True)
                self.assertEqual(json.loads((directory / check_executor.STATE).read_text()), state)
                self.assertEqual(controller.status(job["job_id"])["status"], status)
        self.assertIsNone(worker.poll())  # nothing was stopped either


class NoPageResumeForABudgetTests(paused.FrozenJob):
    """B35. A job paused for its run time or its token limit resumes only with what it lacks (more
    time or tokens) or with the owner's word to deliver what it has, options the pages' Resume
    cannot send: the record offered that Resume (``actions``), and every click was refused."""

    def test_a_job_that_waits_for_a_budget_offers_no_resume_the_page_cannot_make(self):
        controller, job_id, directory = self.paused()
        for waits, error in (("budget_exhausted", execution.JobBudgetExceeded),
                             ("token_budget_exhausted", execution.TokenBudgetExceeded)):
            with self.subTest(waits=waits):
                execution._update_public(directory, lambda record: execution._paused(
                    record, "Spent.", waits_for=waits))
                if waits == "token_budget_exhausted":  # a job with a token limit
                    config = json.loads((directory / "config.json").read_text())
                    execution._save(directory / "config.json", {**config, "max_total_tokens": 1000})
                record = controller.status(job_id)
                self.assertEqual((record["status"], record["pause"]["reason"], record["resume_available"]),
                                 ("paused", waits, True))  # a resume with what it lacks continues it
                self.assertEqual(record["actions"], ["cancel"])
                with self.assertRaises(error):
                    controller.resume(job_id)  # what the page's Resume sends: nothing but the job
        # Any other pause keeps the page's Resume.
        execution._update_public(directory, lambda record: execution._paused(record, "Held."))
        self.assertEqual(controller.status(job_id)["actions"], ["cancel", "resume"])


class CallsByHandKeepTheWaitTests(paused.FrozenJob):
    """B28. A call by hand, even one that only reads, left a paused job "held" without what it
    waited for (its waits_for): a fixed job paused before its first checkpoint (checks it cannot
    execute here, a compute node that cannot be used) ended failed with no resume offered, and
    any job lost the wait its pause named, after which --deliver and --exclude-unrunnable were
    refused and a fixed job paused for its budget read "Held by the owner". So did an owner's
    authorization of a paused job."""

    def fresh(self, strategy, waits):
        """A job its worker paused for ``waits`` before anything was created: (controller, job id, directory)."""
        options = {"controller_policy": {"runner_argv": [sys.executable, "-c", "pass"]}} if strategy == "controller" else {}
        controller = self.controller(strategy=strategy, **options)
        job, _ = self.direct_job(controller, key=strategy + "-" + waits)
        directory = self.private(job, "")
        execution._update_public(directory, lambda record: execution._paused(
            record, "3 of this job's checks need a GPU, and none can be used here.", waits_for=waits))
        return controller, job["job_id"], directory

    def test_no_call_by_hand_runs_on_a_job_that_waits_before_its_first_checkpoint(self):
        for strategy in ("fixed", "controller"):
            # (A job whose original changed under its first capture waits after its freeze steps, and
            # a capture by hand is a retry: test_freeze_resume pins that it stays resumable.)
            for waits in ("checks_unrunnable", "check_executor_unavailable"):
                with self.subTest(strategy=strategy, waits=waits):
                    controller, job_id, directory = self.fresh(strategy, waits)
                    before = (directory / "public.json").read_bytes()
                    calls = [lambda: job_debug.step(directory, 1, allow_execution=True)]
                    if strategy == "fixed":  # a fixed job's every call by hand writes its record
                        calls.append(lambda: job_debug.call(directory, "get_run_state", {}, allow_execution=True))
                    else:
                        calls.append(lambda: job_debug.call(directory, "create_workspace", {}, allow_execution=True))
                    for by_hand_call in calls:
                        with self.assertRaisesRegex(ValueError, "before its first checkpoint"):
                            by_hand_call()
                    if strategy == "controller":  # a query leaves the record as it is
                        self.assertNotEqual(job_debug.call(directory, "get_run_state", {}, allow_execution=True)
                                            .get("outcome"), "blocked")
                    self.assertEqual((directory / "public.json").read_bytes(), before)
                    self.assertFalse((directory / "worktree").exists())
                    record = controller.status(job_id)
                    self.assertEqual((record["status"], record["pause"]["reason"], record["actions"]),
                                     ("paused", waits, ["cancel", "resume"]))
                    with patch.object(controller, "_launch"):
                        resumed = controller.resume(job_id, exclude_unrunnable=waits == "checks_unrunnable")
                    self.assertEqual(resumed["status"], "queued")

    def test_a_call_by_hand_leaves_a_job_that_waits_for_its_budget_waiting_for_it(self):
        for strategy, tool, params in (("fixed", "get_run_state", {}), ("controller", "save_contract", {"reason": "Diagnose"})):
            with self.subTest(strategy=strategy):
                controller, job, _ = self.frozen(strategy=strategy)
                directory = self.private(job, "")
                execution._update_public(directory, lambda record: execution._paused(
                    record, "The job's run time is spent.", waits_for="budget_exhausted"))
                result = job_debug.call(directory, tool, params, allow_execution=True)
                self.assertNotEqual(result.get("outcome"), "blocked", result)
                record = controller.status(job["job_id"])
                self.assertEqual((record["status"], record.get("waits_for"), record["pause"]["reason"],
                                  record["resume_available"]), ("paused", "budget_exhausted", "budget_exhausted", True))
                self.assertNotIn("error", record)  # not "Held by the owner"
                # Its last event still says what the job can do.
                self.assertIn("add run time (nanolize job-resume --add-seconds N, or extra_seconds)", record["events"][-1]["message"])
                # --deliver is taken as an answer to that wait: refused only because nothing was verified.
                with self.assertRaisesRegex(ValueError, "No candidate of this job was verified yet"):
                    controller.resume(job["job_id"], deliver=True)

    def test_calls_by_hand_leave_a_job_that_waits_for_its_compute_node_as_its_pause_said(self):
        controller, job, _ = self.frozen()
        directory = self.private(job, "")
        said = ("The compute node this job's checks run on could not be used; no check ran. Resume the job once "
                "the scheduler can run it again, or move its checks to this machine (nanolize job-resume "
                "--checks-local), where its baseline is captured again.")
        execution._update_public(directory, lambda record: execution._paused(
            record, said, waits_for="check_executor_unavailable"))
        for _ in range(2):
            self.assertNotEqual(job_debug.call(directory, "save_contract", {"reason": "Diagnose"},
                                               allow_execution=True).get("outcome"), "blocked")
        record = controller.status(job["job_id"])
        self.assertEqual((record["status"], record["pause"]["reason"]), ("paused", "check_executor_unavailable"))
        messages = [event["message"] for event in record["events"]]
        self.assertEqual(messages[-2:], ["Manual tool calls ended; the job still waits.", said])
        self.assertEqual(messages.count(said), 3)  # its pause, and once after each call: never nested

    def test_an_authorization_leaves_a_job_that_waits_for_its_budget_waiting_for_it(self):
        controller, job_id, directory = self.paused()
        execution._update_public(directory, lambda record: execution._paused(
            record, "The job's run time is spent.", waits_for="budget_exhausted"))
        revision = by_hand.CallsByHandTests.revision(self)
        job_debug.authorize(directory, revision, expected_revision="initial", allow_execution=True)
        record = controller.status(job_id)
        self.assertEqual((record["status"], record.get("waits_for"), record["pause"]["reason"]),
                         ("paused", "budget_exhausted", "budget_exhausted"))
        messages = [event["message"] for event in record["events"]]
        self.assertIn("The owner authorized a revision", messages[-2])
        self.assertIn("add run time (nanolize job-resume --add-seconds N, or extra_seconds)", messages[-1])  # what the job can do


class CallsByHandGetTheirOwnWindowTests(paused.FrozenJob):
    """B29. A call by hand ran in the window of the job's last launch (config.json's deadline_epoch),
    which closed while the job waited for its owner: after a long hold an author call by hand was
    refused for time ("Too little job time remains for another author call") and job-step stopped
    with JobBudgetExceeded, though the job had 13,800 of its 14,400 s of run time left."""

    def held_for_hours(self):
        controller, job_id, directory = self.paused()
        config = json.loads((directory / "config.json").read_text())
        now = time.time()
        # As _launch leaves it: a launch five hours ago with the job's whole budget ahead of it, held
        # after ten minutes of run time (its worker's budget.json), then waiting for its owner.
        config.update(launch_epoch=now - 18000, consumed_before_launch=0.0,
                      deadline_epoch=now - 18000 + config["job_timeout"], launch_generation="g" * 32)
        execution._save(directory / "config.json", config)
        execution._save(directory / "budget.json", {"launch_generation": "g" * 32, "consumed_seconds": 600.0})
        return controller, job_id, directory, config

    def test_a_call_by_hand_has_the_run_time_its_job_has_left(self):
        controller, job_id, directory, config = self.held_for_hours()
        self.assertLess(execution._deadline(config), time.time())  # the launch's window closed meanwhile
        seen = []
        job_debug._manual(directory, True, seen.append)
        left = execution._budget_remaining(directory, config)
        self.assertEqual(left, config["job_timeout"] - 600)
        self.assertAlmostEqual(execution._deadline(seen[0]) - time.time(), left, delta=60)
        self.assertTrue(execution._author_time_left(seen[0]))
        result = job_debug.call(directory, "run_agent", {}, allow_execution=True)
        self.assertNotEqual(result.get("outcome"), "blocked", result)
        self.assertEqual(controller.status(job_id)["status"], "paused")
        # Only a launch moves the job's window; the call's own is not saved.
        self.assertEqual(json.loads((directory / "config.json").read_text())["deadline_epoch"], config["deadline_epoch"])

    def test_a_job_with_no_run_time_left_has_none_for_a_call_by_hand_either(self):
        controller, job_id, directory, config = self.held_for_hours()
        execution._save(directory / "budget.json", {"launch_generation": "g" * 32, "consumed_seconds": config["job_timeout"]})
        result = job_debug.call(directory, "run_agent", {}, allow_execution=True)
        self.assertEqual((result.get("outcome"), result.get("reason")),
                         ("blocked", "Too little job time remains for another author call"))


class RunTimeCountsDownOnlyWhileAWorkerRunsTests(unittest.TestCase):
    """B29, the run page: "Run time ... left" counted the closed window of the job's last launch
    down while the job was paused (a paused job's waiting is not charged), and while the owner's
    call by hand ran it."""
    setUp = watching.RunWatchTests.setUp

    def test_the_run_time_counts_down_only_while_a_worker_runs_the_job(self):
        directory = self.state / "jobs" / "jobs" / watching.JOB
        config = {**json.loads((directory / "config.json").read_text()), "job_timeout": 14400,
                  "deadline_epoch": time.time() + 3600, "job_dir": str(directory),
                  "active_lock": str(self.state / "repository.lock")}
        (directory / "config.json").write_text(json.dumps(config))
        record = json.loads((directory / "public.json").read_text())

        def counted(status):
            view = run_dashboard.run_view(self.state, watching.RUN, job_status=lambda *_: {**record, "status": status})
            self.assertEqual(view["flow"]["budgets"]["seconds"]["limit"], 14400)
            return view["flow"]["budgets"]["seconds"]["deadline_epoch"] is not None
        self.assertEqual({status: counted(status) for status in ("queued", "running", "paused", "cancelling",
                                                                 "cancelled", "failed", "completed_with_gaps")},
                         {"queued": True, "running": True, "paused": False, "cancelling": False, "cancelled": False,
                          "failed": False, "completed_with_gaps": False})
        with execution._holding(config, "owner"):  # the owner's call by hand runs it, in a window of its own
            self.assertFalse(counted("running"))
        self.assertTrue(counted("running"))


class CancelDuringACallByHandTests(paused.FrozenJob):
    """B30. While the owner's call by hand ran (the record running, Cancel offered), a cancel
    released the last launch's worker, which had exited long before, and recorded the job
    "cancelled: Owned computation stopped" at once, while the call kept the repository's lock
    and finished its tool; job-step went on with its next steps."""

    def blocked(self, target, name, result=None):
        """Patch ``target.name`` so that its first call waits for ``release``; (entered, release, calls)."""
        entered, release, calls = threading.Event(), threading.Event(), []
        original = getattr(target, name)

        def waiting(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                entered.set()
                release.wait(30)
            return original(*args, **kwargs) if result is None else result
        patcher = patch.object(target, name, side_effect=waiting)
        patcher.start()
        self.addCleanup(patcher.stop)
        return entered, release, calls

    def test_the_job_is_cancelling_until_the_call_by_hand_has_ended(self):
        from nanolize.job_tools import contract
        controller, job_id, directory = self.paused()
        by_hand.stopped_launch(directory)
        entered, release, _ = self.blocked(contract, "save_contract")
        results = []
        thread = threading.Thread(target=lambda: results.append(job_debug.call(
            directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)))
        thread.start()
        try:
            self.assertTrue(entered.wait(30))
            cancelled = controller.cancel(job_id)
            self.assertEqual((cancelled["status"], cancelled["actions"]), ("cancelling", []), cancelled)
            self.assertIn("call by hand", cancelled["events"][-1]["message"])
            self.assertNotIn("Owned computation stopped", [event["message"] for event in cancelled["events"]])
            self.assertEqual(controller.status(job_id)["status"], "cancelling")  # while the call runs
        finally:
            release.set()
            thread.join(30)
        final = controller.status(job_id)
        self.assertEqual((final["status"], final["resume_available"], final["actions"]), ("cancelled", True, ["resume"]))
        self.assertEqual(final["events"][-1]["message"], "Manual tool calls ended; the owner cancelled the job meanwhile.")

    def test_steps_by_hand_end_at_the_owners_cancellation(self):
        from nanolize import job_runner
        controller, job, config = self.frozen(strategy="fixed")
        directory = self.private(job, "")
        execution._update_public(directory, lambda record: job_debug._held(config, record, "Held."))
        by_hand.stopped_launch(directory)
        entered, release, calls = self.blocked(job_runner, "_invoke", result={"outcome": "ok"})
        results = []
        thread = threading.Thread(target=lambda: results.append(job_debug.step(directory, 3, allow_execution=True)))
        thread.start()
        try:
            self.assertTrue(entered.wait(30))
            self.assertEqual(controller.cancel(job["job_id"])["status"], "cancelling")
        finally:
            release.set()
            thread.join(30)
        self.assertEqual(len(calls), 1)  # no step after the cancellation
        [taken] = results
        self.assertEqual([("tool" in step, step.get("stop")) for step in taken], [(True, None), (False, "JobCancelled")])
        self.assertEqual(controller.status(job["job_id"])["status"], "cancelled")


class NoControlsWithoutTheReviewServiceTests(unittest.TestCase):
    """B55. The run page's Cancel, Resume and Retry cleanup go through the linked review service
    (DashboardServer.proxy). Once it stopped (review-stop, nanolize stop, the service ending itself,
    a public tunnel that died) the page still offered them, and every click was refused: "No
    serving selection page is linked to this run"."""
    setUp = watching.RunWatchTests.setUp

    def test_the_page_offers_the_jobs_controls_only_while_its_review_service_serves(self):
        receipt = self.state / "reviews" / watching.REVIEW / "receipt.json"
        record = {**json.loads((self.state / "jobs" / "jobs" / watching.JOB / "public.json").read_text()),
                  "status": "paused", "pause": {"reason": "owner_hold", "awaiting": []}, "resume_available": True,
                  "actions": ["cancel", "resume"]}
        offered = {}
        for status in ("ready", "stopped", "failed", "unavailable", "starting"):
            receipt.write_text(json.dumps({"status": status, "url": "http://127.0.0.1:9"}))
            view = run_dashboard.run_view(self.state, watching.RUN, job_status=lambda *_: record)
            offered[status] = view["job"]["actions"]
            self.assertEqual(view["job"]["resume_available"], True)  # the job itself is as it was
        self.assertEqual(offered, {"ready": ["cancel", "resume"], "stopped": [], "failed": [], "unavailable": [],
                                   "starting": []})


class OneRuleForAFinishedJobTests(unittest.TestCase):
    """B84. Two rules for a job that is over: the review service keeps serving a job that offers a
    resume or still needs its cleanup (execution_server._jobs_done), but the run page counted any
    ended status (DashboardServer.finished) and stopped an hour after it unviewed, while its owner
    could still resume the job from it."""
    setUp = watching.RunWatchTests.setUp

    def test_a_job_that_offers_a_resume_or_needs_its_cleanup_has_not_finished_for_the_page(self):
        directory = self.state / "jobs" / "jobs" / watching.JOB
        server = types.SimpleNamespace(_job_dir=lambda: directory)
        cases = (({"status": "failed", "resume_available": True}, False),
                 ({"status": "cancelled", "resume_available": True}, False),
                 ({"status": "cancelled", "resume_available": False, "cleanup_pending": True}, False),
                 ({"status": "paused", "resume_available": True}, False),
                 ({"status": "failed", "resume_available": False}, True),
                 ({"status": "cancelled"}, True),
                 ({"status": "completed_with_gaps", "result": {}}, True))
        for record, finished in cases:
            (directory / "public.json").write_text(json.dumps({"job_id": watching.JOB, "events": [], **record}))
            self.assertEqual(run_dashboard.DashboardServer.finished(server), finished, record)


class ReviewStartRefusesWhatCannotWorkTests(submitting.Fixture):
    """B88. A review started with an installation interpreter that is not there started all the
    same: its jobs found out at their first candidate's installation check, hours later (the
    runner, in contrast, is looked for before a job starts). And a review asked to be public and
    API-only at once was started API-only, without a word."""

    def start(self, **options):
        """Start a review whose service is replaced: whether the service would have been spawned."""
        spawn = Mock()
        spawn.Popen.return_value.configure_mock(pid=1, **{"poll.return_value": 1})  # it "exits" at once
        with patch.object(execution_server, "subprocess", spawn), self.assertRaisesRegex(OSError, "failed to start"):
            execution_server.start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                                    allow_execution=True, strategy="fixed", **options)
        return spawn.Popen.called

    def test_an_installation_interpreter_that_is_not_there_is_refused_before_the_review_starts(self):
        checks = [{"name": "install", "argv": ["{python}", "-I", "-c", "pass"]}]
        missing = str(self.base / "no-such-python")
        with patch.object(execution_server, "subprocess", Mock(**{"Popen.side_effect": AssertionError("spawned")})), \
                self.assertRaisesRegex(ValueError, "installation_python"):
            execution_server.start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                                    allow_execution=True, strategy="fixed", installation_checks=checks,
                                                    installation_python=missing)
        self.assertTrue(self.start(installation_checks=checks, installation_python=sys.executable))

    def test_a_review_is_not_public_and_api_only_at_once(self):
        with patch.object(execution_server, "subprocess", Mock(**{"Popen.side_effect": AssertionError("spawned")})), \
                self.assertRaisesRegex(ValueError, "api_only"):
            execution_server.start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                                    allow_execution=True, strategy="fixed", api_only=True,
                                                    auth_token=self.secret, public=True,
                                                    public_origin="https://review.example.test")
        self.assertTrue(self.start(api_only=True, auth_token=self.secret))


if __name__ == "__main__":
    unittest.main()
