# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A whole pair with offline authors: the draft job's worker writes and ends, the main job's worker
freezes, imports, compares and delivers. Each job runs as its worker runs it (execution._pipeline:
the mainline chooses every step), one after the other in this process."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_next_candidates import GOOD, read
from test_pair_jobs import PairJobs
from nanolize import check_executor, execution, pair
from nanolize.job_tools import Context, begin_session, freeze, ledger, read_journal, read_state


class RehearsalTests(PairJobs, unittest.TestCase):
    def tools(self, config):
        return [(entry["tool"], entry["outcome"]) for entry in read_journal(Path(config["job_dir"]))
                if entry["kind"] == "op" and entry["outcome"] != "not_run"]

    def test_a_pair_runs_to_a_delivery(self):
        self.submit()
        execution._pipeline(self.draft)
        self.assertEqual(self.status(self.draft)["status"], "draft_ready", self.status(self.draft))
        self.assertEqual(self.tools(self.draft),
                         [("create_workspace", "created"), ("capture_baseline", "ready"), ("seal_contract", "done"),
                          ("run_agent", "completed"), ("save_candidate", "done"), ("finish_draft", "ready")])
        # No controller round in a draft job, ever.
        self.assertEqual([entry for entry in read_journal(Path(self.draft["job_dir"])) if entry["kind"] == "decision"], [])
        execution._pipeline(self.main)
        result = self.status(self.main)
        self.assertEqual(result["status"], "completed_with_gaps", json.dumps(result)[-2000:])
        steps = self.tools(self.main)
        self.assertEqual(steps[:5], [("create_workspace", "created"), ("capture_baseline", "ready"),
                                     ("seal_contract", "done"), ("import_draft", "imported"),
                                     ("compare_behavior", "checks_passed")])
        self.assertEqual([name for name, _ in steps].count("import_draft"), 1)
        self.assertNotIn("run_agent", [name for name, _ in steps])  # no author of its own was needed
        self.assertEqual(steps[-1][0], "deliver")
        state = read_state(self.main)
        # What was delivered is the code the main job integrated from the draft and compared itself.
        delivered = ledger.head(state.progress)
        self.assertEqual((delivered["delivered"], delivered["selected"]["id"]), (True, "candidate-1"))
        self.assertEqual((Path(self.main["job_dir"]) / "worktree" / "core.py").read_text(), GOOD)
        self.assertEqual(pair.import_state(state)["outcome"], "imported")
        self.assert_original_unchanged()

    def test_a_local_pair_runs_to_a_delivery_and_its_result_says_what_it_was(self):
        # Two jobs on a machine without a scheduler: the same steps as a pair that checks on a node, with the
        # main job's checks on this machine, and a result that says so.
        self.machine()
        self.local()
        execution._pipeline(self.draft)
        self.assertEqual(self.status(self.draft)["status"], "draft_ready", self.status(self.draft))
        execution._pipeline(self.main)
        result = self.status(self.main)
        self.assertEqual(result["status"], "completed_with_gaps", json.dumps(result)[-2000:])
        steps = self.tools(self.main)
        self.assertEqual(steps[:5], [("create_workspace", "created"), ("capture_baseline", "ready"),
                                     ("seal_contract", "done"), ("import_draft", "imported"),
                                     ("compare_behavior", "checks_passed")])
        self.assertNotIn("run_agent", [name for name, _ in steps])
        self.assertEqual((Path(self.main["job_dir"]) / "worktree" / "core.py").read_text(), GOOD)
        block = result["result"]["pair"]
        self.assertEqual({key: block[key] for key in ("place", "processes", "draft_job_id", "beside_draft", "warnings")},
                         {"place": "here", "processes": "by_instruction", "draft_job_id": self.draft["job_id"],
                          "beside_draft": [], "warnings": []})
        read_commands = block["session_commands"]
        self.assertEqual((read_commands["commands"], read_commands["list"], read_commands["signal_by_name"],
                          read_commands["signal_by_id"]), (0, [], [], []))
        codes = [code for event in result["events"] for code in event.get("codes", [])]
        for code in ("pair_started", "local_pair", "processes_by_instruction", "session_commands_read"):
            self.assertIn(code, codes)
        self.assertNotIn("beside_draft_job", codes)  # nothing was lost: nothing is said
        # The list of what the gates lost was made when the main job took its draft, and is empty.
        self.assertEqual(read(Path(self.main["job_dir"]) / pair.BESIDE)["decisions"], [])
        self.assertEqual(self.status(self.draft)["pair"]["place"], "here")
        self.assertNotIn("pair", self.status(self.draft).get("result") or {})  # a draft job's result has no such block
        self.assert_original_unchanged()

    def test_a_main_job_whose_draft_job_failed_writes_the_first_implementation_itself(self):
        self.submit()
        execution._event(Path(self.draft["job_dir"]), "failed", "stopped", status="failed")
        execution._pipeline(self.main)
        result = self.status(self.main)
        self.assertEqual(result["status"], "completed_with_gaps", json.dumps(result)[-2000:])
        steps = self.tools(self.main)
        self.assertEqual(steps[3:6], [("import_draft", "unavailable"), ("run_agent", "completed"), ("save_candidate", "done")])

    def test_a_resumed_main_job_does_not_import_twice(self):
        self.submit()
        execution._pipeline(self.draft)
        # The main job's worker stops right after the import (as a hold between two steps would stop it).
        from nanolize import job_runner
        real = job_runner._advance
        seen = []

        def stopping(config, *, hold):
            if seen and seen[-1] == "import_draft":
                raise execution.JobHeld("held")
            went = real(config, hold=hold)
            ops = [entry["tool"] for entry in read_journal(Path(config["job_dir"])) if entry["kind"] == "op"]
            seen.append(ops[-1] if ops else None)
            return went

        with patch.object(job_runner, "_advance", stopping), self.assertRaises(execution.JobHeld):
            execution._pipeline(self.main)
        self.assertEqual(self.tools(self.main)[-1], ("import_draft", "imported"))
        execution._pipeline(self.main)  # the resumed job
        self.assertEqual(self.status(self.main)["status"], "completed_with_gaps")
        self.assertEqual([name for name, _ in self.tools(self.main)].count("import_draft"), 1)
        self.assertEqual([item["id"] for item in ledger.candidates(read_state(self.main))], ["candidate-1"])


class TwoWorkerTests(unittest.TestCase):
    """The draft job in a real worker while the main job runs: each holds its own repository's lock, the
    main job's import waits for the draft job's author, and the owner's cancel reaches the draft job's
    worker. The main job runs as its worker runs it, in this process, with its checks kept on this
    machine as the test suite keeps every job's (a worker of its own would ask for a compute node)."""
    import test_execution as fixture
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_job_exit = fixture.ExecutionTests.await_job_exit
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged

    def start(self, delay=0, local=False):
        """Submit a pair; only the draft job's worker is launched. Returns the owner's controller, the main
        job's record and configuration, and the draft job. ``local``: the pair is a local one, made by the
        submission itself on a machine said to have no scheduler installed: nothing says that a node can
        be used, and no variable keeps the checks here."""
        from controller_fixture import ControllerAgent
        from nanolize import check_executor
        self.write_runner(delay=delay)
        agent = ControllerAgent(self.base / "controller-agent")
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        if local:
            os.environ.pop(check_executor.ENVIRONMENT, None)
            machine = [patch.object(check_executor, "scheduler_installed", return_value=False),
                       patch.object(pair, "processes", return_value=pair.BY_INSTRUCTION),
                       patch.object(pair, "machine_warnings", return_value=[])]
        else:
            machine = [patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "a scheduler"})]
        for patcher in machine:
            patcher.start()
        try:
            owner = self.controller(strategy="controller", controller_policy=agent.policy(), pair="on")
            launch = owner._launch
            with patch.object(owner, "_launch", lambda config: launch(config) if pair.role(config) == "draft" else None):
                job = owner.submit(self.selection(owner), "pair")
        finally:
            for patcher in machine:
                patcher.stop()
        draft = {"job_id": job["pair"]["partner_job_id"]}
        self.addCleanup(self.stop, owner, job["job_id"], draft["job_id"])
        if not local:
            os.environ[check_executor.ENVIRONMENT] = "local"
        return owner, job, read(self.private(job, "config.json")), draft

    @staticmethod
    def stop(owner, *jobs):
        for job_id in jobs:  # a failed assertion must not leave a worker running past the test
            if owner.status(job_id)["status"] not in execution.TERMINAL:
                owner.cancel(job_id)

    def tools(self, job):
        return [(entry["tool"], entry["outcome"]) for entry in read_journal(self.private(job, ""))
                if entry["kind"] == "op" and entry["outcome"] != "not_run"]

    def explain(self, job):
        directory = self.private(job, "")
        failure = directory / "failure.json"
        return "\n".join([json.dumps(read(directory / "public.json"), default=str)[-3000:],
                          failure.read_text() if failure.exists() else "",
                          *(path.read_text()[-3000:] for path in sorted(directory.glob("launches/*/worker.log")))])

    def entered(self, draft):
        """Wait until the draft job's author is in its call."""
        path = self.private(draft, "runner-entered")
        deadline = execution.time.monotonic() + 120
        while not path.exists() and execution.time.monotonic() < deadline:
            execution.time.sleep(0.05)
        self.assertTrue(path.exists(), self.explain(draft))

    def test_the_main_job_freezes_while_the_draft_jobs_worker_writes_then_waits_for_it_and_delivers(self):
        # The author writes for longer than the main job's freeze takes, on a busy machine too: that freeze
        # makes a scope baseline now (the selection removes a capability), which is one more comparison.
        owner, job, config, draft = self.start(delay=25)
        self.entered(draft)  # the draft job's author is writing before the main job has done anything
        execution._pipeline(config)
        result = owner.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(job) + self.explain(draft))
        self.assertEqual(owner.status(draft["job_id"])["status"], "draft_ready", self.explain(draft))
        steps = self.tools(job)
        self.assertIn(("import_draft", "imported"), steps)
        self.assertNotIn("run_agent", [name for name, _ in steps])
        # The main job's contract was sealed while the draft job's author was still writing: the import waited.
        events = read(self.private(job, "public.json"))["events"]
        self.assertIn("draft_awaited", [code for event in events for code in event.get("codes", [])])
        imported = next(entry for entry in read_journal(self.private(job, "")) if entry.get("tool") == "import_draft"
                        and entry["kind"] == "op")
        self.assertGreater(imported["result"]["waited_seconds"], 0)
        self.assertEqual((self.private(job, "worktree") / "core.py").read_text(), GOOD)
        self.await_job_exit(owner, draft)
        self.assert_original_unchanged()

    def test_a_local_pair_made_by_the_submission_runs_its_main_job_beside_the_draft_jobs_worker(self):
        # The same rehearsal as above, as a local pair: no patched answer that a node can be used and no
        # variable that keeps the checks here. The submission makes the pair because no scheduler is
        # installed, the main job's own setting keeps its checks on this machine, and the draft job's
        # worker, a real process, lowers its own priority.
        owner, job, config, draft = self.start(delay=25, local=True)
        self.assertEqual((job["pair"]["place"], job["pair"]["processes"]), ("here", "by_instruction"))
        self.assertEqual((check_executor._settings(config)["kind"], check_executor.bound(config)), ("local", False))
        self.entered(draft)
        leases = [read(path) for path in self.private(draft, "launches").glob("*/lease.json")]
        workers = [lease["pid"] for lease in leases if isinstance(lease.get("pid"), int)]
        self.assertTrue(workers, leases)
        self.assertEqual(os.getpriority(os.PRIO_PROCESS, workers[0]),
                         min(19, os.getpriority(os.PRIO_PROCESS, 0) + pair.DRAFT_NICE))
        execution._pipeline(config)
        result = owner.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(job) + self.explain(draft))
        self.assertEqual(owner.status(draft["job_id"])["status"], "draft_ready", self.explain(draft))
        steps = self.tools(job)
        self.assertIn(("import_draft", "imported"), steps)
        self.assertNotIn("run_agent", [name for name, _ in steps])
        block = result["result"]["pair"]
        self.assertEqual((block["place"], block["processes"], block["draft_job_id"]),
                         ("here", "by_instruction", draft["job_id"]))
        self.assertIn("session_commands", block)
        # Where the main job's checks ran: on this machine, by its own setting.
        self.assertEqual(read(self.private(job, check_executor.STATE))["kind"], "local")
        self.assertEqual((self.private(job, "worktree") / "core.py").read_text(), GOOD)
        self.await_job_exit(owner, draft)
        self.assert_original_unchanged()

    def test_the_owners_cancel_of_the_main_job_stops_the_draft_jobs_worker(self):
        owner, job, config, draft = self.start(delay=60)
        self.entered(draft)
        result = self.cancel(owner, job)
        self.assertEqual(result["status"], "cancelled", self.explain(job))
        ended = self.wait(owner, draft, timeout=60)
        self.assertEqual(ended["status"], "cancelled", self.explain(draft))
        self.await_job_exit(owner, draft)


class NodeTests(PairJobs, unittest.TestCase):
    """The main job's checks on a compute node, as its worker reaches one: the scheduler's commands are
    programs on PATH (stand_in_scheduler: the node is this machine), and nothing stands in the place of
    what check_executor starts. The owner names ``slurm``, which is taken at their word wherever the
    job's state is kept."""

    def setUp(self):
        super().setUp()
        import stand_in_scheduler
        self.scheduler = stand_in_scheduler.install(self.base / "scheduler")
        self.addCleanup(stand_in_scheduler.stop, self.scheduler)
        self.batches = lambda: stand_in_scheduler.jobs(self.scheduler)

    def node(self):
        """This process as a worker beside a scheduler: its programs first on PATH, every filesystem one
        its node sees (the node is this machine), and nothing that keeps the job's checks here."""
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch.dict(os.environ, {"PATH": str(self.scheduler) + os.pathsep + os.environ["PATH"]}))
        os.environ.pop(check_executor.ENVIRONMENT, None)
        stack.enter_context(patch.object(check_executor, "filesystem", return_value="nfs"))
        stack.enter_context(patch.object(check_executor, "POLL_SECONDS", 0.2))
        # A freeze that asks for its baseline again and again would never end: it fails here instead.
        captured, capture = [], freeze._captured

        def counted(ctx, force):
            captured.append(force)
            self.assertLess(len(captured), 6, "the freeze captures the original baseline again and again")
            return capture(ctx, force)
        stack.enter_context(patch.object(freeze, "_captured", counted))
        return stack

    def tools(self, config):
        return [(entry["tool"], entry["outcome"]) for entry in read_journal(Path(config["job_dir"]))
                if entry["kind"] == "op" and entry["outcome"] != "not_run"]

    def test_the_mainline_seals_on_the_baseline_the_job_captured_on_a_node(self):
        # Before: the mainline fingerprinted the original outside a tool call, where no job is the one
        # whose checks run on a node, so its fingerprint never held the node and never was the
        # baseline's; it asked for the capture again, the capture found its saved baseline, and so on.
        from nanolize.strategies import advice
        self.submit(check_executor={"kind": "slurm"})
        with self.node():
            begin_session(Path(self.main["job_dir"]), "test")
            for name in ("create_workspace", "capture_baseline"):
                self.assertNotEqual(self.step(self.main, name)["outcome"], "blocked", name)
            state = read_state(self.main)
            self.assertEqual(json.loads((state.job_dir / check_executor.STATE).read_text())["kind"], "slurm")
            step = advice.step(state)
            self.assertEqual((step.tool, advice.taken(state, step).tool), ("seal_contract", "seal_contract"))
            # And a comparison is taken as one: the baseline the job would compare with is found.
            self.assertEqual(self.step(self.main, "seal_contract")["outcome"], "done")
            compare = advice.Step("compare_behavior", caller=advice.CALLER)
            self.assertEqual(advice.taken(read_state(self.main), compare), compare)
            # Asked outside the job, the same fingerprint holds no node: what the mainline was given before.
            state = read_state(self.main)
            root, plan = freeze.original_root(state.job_dir, state.progress), read(state.job_dir / "plan.json")
            from nanolize import baseline_guard
            outside = baseline_guard.fingerprint(root, plan, freeze._bound(state), allow_execution=True)
            inside = freeze._fingerprint(Context(self.main, state, advice.CALLER), root, plan)
            self.assertNotEqual(outside["environment"], inside["environment"])
            self.assertEqual(inside, read(state.job_dir / "baseline-result.json")["reuse_guard"])

    def test_a_pair_whose_main_job_checks_on_a_node_runs_to_a_delivery(self):
        self.submit(check_executor={"kind": "slurm"})
        execution._pipeline(self.draft)  # on this machine, whatever its owner named
        self.assertEqual(self.status(self.draft)["status"], "draft_ready", self.status(self.draft))
        self.assertEqual(self.batches(), [])
        with self.node():
            execution._pipeline(self.main)
            # Asked while the scheduler is this test's: nothing of the job is left with it.
            left = check_executor.SlurmExecutor(self.main).left()
        self.assertFalse(left)
        result = self.status(self.main)
        self.assertEqual(result["status"], "completed_with_gaps", json.dumps(result)[-2000:])
        steps = self.tools(self.main)
        self.assertEqual(steps[:5], [("create_workspace", "created"), ("capture_baseline", "ready"),
                                     ("seal_contract", "done"), ("import_draft", "imported"),
                                     ("compare_behavior", "checks_passed")])
        self.assertEqual(steps[-1][0], "deliver")
        self.assertEqual((Path(self.main["job_dir"]) / "worktree" / "core.py").read_text(), GOOD)
        # Where its checks ran: settled by a probe, then one allocation for the baseline and the comparison,
        # which waits for the job's next batch as long as a pair's does and is given back when the launch ends.
        where = json.loads((Path(self.main["job_dir"]) / check_executor.STATE).read_text())
        self.assertEqual((where["kind"], where["confirmed"], where["requested"]), ("slurm", True, "slurm"))
        probe, allocation = self.batches()
        self.assertEqual((probe["state"], allocation["state"]), ("COMPLETED", "CANCELLED"))
        self.assertRegex(Path(allocation["script"]).read_text(), r"serve\(sys\.argv\[1:\]\).* %d \d+\n\Z" % pair.KEEP_ALIVE)
        self.assert_original_unchanged()


if __name__ == "__main__":
    unittest.main()
