# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned process and fake scheduler contracts; never submit a real Slurm job."""
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import test_execution as fixture
from nanolize import execution, execution_backends, job_runner, run_reset
from nanolize.execution_backends import LocalBackend, SlurmBackend, file_lock, normalize_backend
from nanolize.execution_backends import process_identity, process_matches
from nanolize.doctor import task_doctor


class BackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.owner = "a" * 32 + "-" + "b" * 32

    def test_linux_identity_keeps_proc_start_ticks_and_uid(self):
        fields = ["S", "42"] + ["0"] * 17 + ["987654"]
        with patch("nanolize.execution_backends._PROC", True), \
             patch.object(Path, "read_text", return_value="123 (name with spaces) " + " ".join(fields)), \
             patch.object(Path, "stat", return_value=os.stat_result((0, 0, 0, 0, 501, 0, 0, 0, 0, 0))), \
             patch("nanolize.execution_backends._ps", side_effect=AssertionError("Linux must use proc")):
            identity = process_identity(123)
        self.assertEqual(identity, {"pid": 123, "start": "987654", "ppid": 42, "uid": 501, "zombie": False})

    @unittest.skipUnless(sys.platform == "darwin", "macOS ps lifecycle")
    def test_macos_identity_matches_current_process(self):
        self.assertTrue(LocalBackend().probe()["available"])
        identity = process_identity(os.getpid())
        self.assertEqual(identity["ppid"], os.getppid())
        self.assertEqual(identity["uid"], os.getuid())
        self.assertTrue(process_matches(identity))
        self.assertFalse(process_matches({**identity, "start": "stale"}))
        self.assertIn(identity, execution_backends.process_identities())
        ended = subprocess.Popen([sys.executable, "-c", ""])
        ended.wait()
        self.assertIsNone(process_identity(ended.pid))

    def test_local_duplicate_submit_and_stale_identity_never_kill_another_process(self):
        backend = LocalBackend()
        path = self.base / "lease.json"
        argv = [sys.executable, "-c", "import time; time.sleep(20)"]
        handle = backend.submit(argv, cwd=self.base, env=dict(os.environ), lease_path=path, owner=self.owner)
        process = backend.processes[self.owner]
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        self.addCleanup(process.wait)
        duplicate = backend.submit(argv, cwd=self.base, env=dict(os.environ), lease_path=path, owner=self.owner)
        self.assertEqual(handle["pid"], duplicate["pid"])
        # The lease names the machine whose process table holds the worker (ElsewhereTests).
        self.assertEqual(handle["machine"], execution_backends.machine())
        self.assertEqual(json.loads(path.read_text())["machine"], execution_backends.machine())
        self.assertIs(execution_backends.on_this_machine(handle), True)
        stale = {**handle, "start": "not-the-process-start-ticks"}
        backend.cancel(stale, owner=self.owner)
        self.assertIsNone(process.poll())
        with self.assertRaises(ValueError):
            backend.cancel(handle, owner="another-owner")
        backend.cancel(handle, owner=self.owner)
        process.wait(timeout=5)
        self.assertTrue(backend.poll(handle, owner=self.owner)["terminal"])

    def test_slurm_fixed_argv_idempotency_owner_check_and_cancel(self):
        commands = []
        state = ["PENDING"]

        def scheduler(argv):
            commands.append(argv)
            if argv[0] == "sbatch":
                return "12345;cluster\n"
            if argv[0] == "squeue":
                if state[0] == "DONE":
                    return ""
                return "12345|nanolize-" + self.owner + "|" + getpass.getuser() + "|" + state[0] + "\n"
            if argv[0] == "scancel":
                state[0] = "DONE"
                return ""
            if argv[0] == "sacct":
                return "12345|nanolize-" + self.owner + "|" + getpass.getuser() + "|CANCELLED|0:15|\n"
            raise AssertionError(argv)

        backend = SlurmBackend({"kind": "slurm", "shared_root": str(self.base), "gpus": 1,
                                "partition": "gpu", "account": "fixture"}, command=scheduler)
        path = self.base / "lease.json"
        args = dict(cwd=self.base, env={"PATH": "/usr/bin", "UNTRUSTED": "a; echo never"}, lease_path=path, owner=self.owner, timeout=600)
        with patch.dict(os.environ, {"NANOLIZE_FAKE_SECRET": "must-not-reach-batch-environment"}):
            handle = backend.submit(["/usr/bin/python3", "-m", "nanolize.execution"], **args)
        duplicate = backend.submit(["/usr/bin/python3", "-m", "nanolize.execution"], **args)
        self.assertEqual(handle, duplicate)
        self.assertEqual(len([a for a in commands if a[0] == "sbatch"]), 1)
        self.assertIn("--gpus=1", commands[0])
        self.assertIn("--export=NIL", commands[0])
        self.assertIn("--deadline=now+7800seconds", commands[0])
        self.assertFalse(any(arg.startswith("--time-min") for arg in commands[0]))
        self.assertIn("--time=120", commands[0])
        self.assertIn("srun --kill-on-bad-exit=1", (self.base / "worker.sbatch").read_text())
        self.assertIn("export SLURM_EXPORT_ENV=ALL", (self.base / "worker.sbatch").read_text())
        self.assertNotIn("must-not-reach-batch-environment", (self.base / "worker.sbatch").read_text())
        self.assertFalse(backend.poll(handle, owner=self.owner)["terminal"])
        with self.assertRaises(ValueError):
            backend.cancel({**handle, "job_name": "somebody-elses-job"}, owner=self.owner)
        result = backend.cancel(handle, owner=self.owner)
        self.assertTrue(result["terminal"])
        self.assertFalse(result["cleanup_pending"])
        self.assertEqual(result["exit_code"], 143)

    def test_lost_scheduler_acknowledgement_never_resubmits(self):
        calls = []
        def scheduler(argv):
            calls.append(argv)
            raise RuntimeError("lost acknowledgement")
        backend = SlurmBackend({"kind": "slurm", "shared_root": str(self.base)}, command=scheduler)
        args = dict(cwd=self.base, env={}, lease_path=self.base / "lease.json", owner=self.owner)
        with self.assertRaises(RuntimeError):
            backend.submit(["/usr/bin/true"], **args)
        with self.assertRaisesRegex(RuntimeError, "uncertain"):
            backend.submit(["/usr/bin/true"], **args)
        self.assertEqual(len(calls), 1)

    # What the doctor finds of a scheduler is not this test's subject, and never this machine's to say: the
    # checks are kept here, so the scheduler is not asked (test_check_executor_scheduler.ReachTests asks a fake one).
    @patch.dict(os.environ, {"NANOLIZE_CHECK_EXECUTOR": "local"})
    def test_doctor_is_task_scoped_and_never_executes_or_submits(self):
        (self.base / "core.py").write_text("def answer(): return 42\n")
        with patch("nanolize.verification._run_check", side_effect=AssertionError("executed target code")), \
             patch.object(SlurmBackend, "submit", side_effect=AssertionError("submitted a job")):
            result = task_doctor(self.base, requirements={"gpus": 0}, runner_argv=[sys.executable])
        self.assertEqual(result["status"], "ready_for_authorized_execution")
        self.assertEqual(result["executed_commands"], [])
        blocked = task_doctor(self.base, requirements={"files": ["missing-weights.bin"]}, runner_argv=[sys.executable])
        self.assertEqual(blocked["status"], "blocked")
        with self.assertRaises(ValueError):
            normalize_backend({"kind": "slurm", "shared_root": str(self.base), "partition": "gpu;pwd"})
        for argv in ([], {}, "python", [""]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                task_doctor(self.base, runner_argv=argv)
        manifest = {"schema_version": 1, "name": "Unverified", "goal": "Inspect only",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                    "checks": []}
        incomplete = task_doctor(self.base, manifest=manifest, runner_argv=[sys.executable])
        self.assertEqual(incomplete["status"], "incomplete")
        # The inventory: without a manifest no selection is known, and a file that does not parse stops only a
        # selection whose run uses it, so it is named and blocks nothing (it blocked before, although a review
        # whose selection leaves the file out starts). With a manifest it blocks where the selection a review
        # opens with uses the file, and is named where it does not.
        inventory = lambda result: next(item for item in result["items"] if item["id"] == "source_inventory")
        (self.base / "stubs").mkdir()
        (self.base / "stubs" / "blocker.py").write_text("def broken(\n")
        self.assertEqual(inventory(task_doctor(self.base, runner_argv=[sys.executable])), {
            "id": "source_inventory", "status": "ready",
            "detail": "Static source inventory is complete but for what stops only a selection whose run uses the "
                      "file (a Python file that does not parse, a link that leads nowhere): stubs/blocker.py. With "
                      "a manifest it is judged for the selection a review opens with."})
        self.assertEqual(inventory(task_doctor(self.base, manifest=manifest, runner_argv=[sys.executable])), {
            "id": "source_inventory", "status": "blocked",
            "detail": "Review inventory warnings before freezing: Python analysis unavailable for stubs/blocker.py: "
                      "SyntaxError"})
        manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "paths": ["stubs"]})
        self.assertEqual(inventory(task_doctor(self.base, manifest=manifest, runner_argv=[sys.executable])), {
            "id": "source_inventory", "status": "ready",
            "detail": "Static source inventory is complete for the default selection. Not read or not parsed when "
                      "the original was read, and no reason against this selection, which does not use it: "
                      "stubs/blocker.py."})

    def test_one_owner_private_lock_helper_bounds_waits_on_request(self):
        # execution and the backends share it; run_dashboard still imports execution._lock.
        self.assertIs(execution._lock, file_lock)
        self.assertFalse(hasattr(execution_backends, "lease_lock"))
        path = self.base / "record.lock"
        with file_lock(path):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                with file_lock(path, timeout=0.2):
                    self.fail("Two holders shared an exclusive lock")
            self.assertLess(time.monotonic() - started, 5)
        with file_lock(path, timeout=0.2):
            pass
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)


def ended_identity():
    """The identity of a process of this machine that has ended."""
    process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    identity = process_identity(process.pid)
    process.communicate(b"")
    return identity


def another(**changed):
    """This machine's identity with ``changed`` parts: another machine's, or another container's."""
    return {**execution_backends.machine(), **changed}


# Another host: another name, and another kernel, so another boot id (the name alone does not make one:
# test_the_same_process_table_under_another_host_name_is_this_machines).
NODE = another(host="node-17", boot_id="5b1c7d2e-0000-4000-8000-another-boot")

# Whose process table a lease's worker is in, where it is not this machine's: another host, another
# container of this host (the same name), this host before it restarted, and a lease that names none
# (written before leases named their machine). The last value is the host the answer names.
ELSEWHERE = (("another host", {"machine": NODE}, "node-17"),
             ("another container", {"machine": another(pid_namespace="pid:[1]")}, execution_backends.machine()["host"]),
             ("before a restart", {"machine": another(boot_id="0" * 8)}, execution_backends.machine()["host"]),
             ("a lease that names no machine", {}, None))


class ElsewhereTests(unittest.TestCase):
    """A local worker whose process this machine cannot see is not taken for stopped: its
    heartbeat tells whether it lives. Before, a status read from another machine than the worker's
    (a login node, while the job's worker ran on a compute node of the same shared directory)
    found no such process in its own table, recorded the job failed, and the worker stopped at its
    next event."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name) / "job"
        self.launch = self.job / "launches" / ("c" * 32)
        self.launch.mkdir(parents=True)
        self.owner = "a" * 32 + "-" + "c" * 32
        self.backend = LocalBackend()
        watch = patch.object(execution_backends, "HEARTBEAT_WATCH", 0.2)  # what a reader waits before it says "gone"
        watch.start()
        self.addCleanup(watch.stop)
        self.addCleanup(execution_backends._AHEAD.clear)  # what this process learned of another clock

    def lease(self, identity=None, **fields):
        """The lease of a worker (one that has ended, unless ``identity`` says which) and its handle."""
        handle = {"schema_version": 1, "kind": "local", "owner": self.owner, **(identity or ended_identity()),
                  "children_path": str(self.launch / "children.json"), **fields}
        execution_backends.save_record(self.launch / "lease.json", handle)
        return handle

    def beat(self, age=0.0):
        """The worker's heartbeat, stamped ``age`` seconds ago (the lease too)."""
        execution_backends.save_record(self.job / "budget.json", {"launch_generation": "c" * 32, "consumed_seconds": 1.0})
        for path in (self.job / "budget.json", self.launch / "lease.json"):
            os.utime(path, (time.time() - age,) * 2)

    def test_a_worker_this_machine_cannot_see_lives_while_its_heartbeat_is_new(self):
        for name, fields, host in ELSEWHERE:
            with self.subTest(worker=name):
                handle = self.lease(**fields)
                self.beat(age=12)
                with patch.object(execution_backends.time, "sleep", side_effect=AssertionError("it watched")):
                    observed = self.backend.poll(handle, owner=self.owner)
                self.assertEqual((observed["state"], observed["terminal"], observed["worker_stopped"]),
                                 ("running", False, False), observed)
                seen = observed["elsewhere"]
                self.assertEqual(seen["host"], host)
                self.assertTrue(11 <= seen["heartbeat_age_seconds"] <= 12 + execution_backends.HEARTBEAT_FRESH / 2, seen)
                self.assertIn("is not a process of this machine", seen["message"])
                self.assertIn("names " + (host or "no machine"), seen["message"])
                self.assertTrue(execution_backends.worker_lives(handle))

    def test_only_a_heartbeat_that_stopped_tells_such_a_reader_that_the_worker_is_gone(self):
        for name, fields, _ in ELSEWHERE:
            with self.subTest(worker=name):
                handle = self.lease(**fields)
                self.beat(age=3600)
                observed = self.backend.poll(handle, owner=self.owner)
                self.assertEqual((observed["state"], observed["terminal"], observed["worker_stopped"]),
                                 ("finished", True, True), observed)
                self.assertNotIn("elsewhere", observed)
                self.assertFalse(execution_backends.worker_lives(handle))
        with self.subTest(worker="one that never wrote a heartbeat, started long ago"):
            handle = self.lease(machine=NODE)
            (self.job / "budget.json").unlink()
            os.utime(self.launch / "lease.json", (time.time() - 3600,) * 2)
            self.assertTrue(self.backend.poll(handle, owner=self.owner)["terminal"])
        with self.subTest(worker="one that was started a moment ago and has not written one yet"):
            handle = self.lease(machine=NODE)  # the lease is the launch's first beat
            self.assertFalse(self.backend.poll(handle, owner=self.owner)["terminal"])

    def test_a_beat_seen_while_watching_outweighs_what_the_clocks_say(self):
        # The file's times are another machine's clock's (or the file server's). A reader whose clock is an
        # hour ahead sees a heartbeat an hour old, and one whose clock is an hour behind sees one from the
        # future: neither is trusted, and neither ends the job while the file still changes.
        for name, age in (("the reader's clock is ahead", 3600), ("the reader's clock is behind", -3600)):
            with self.subTest(clocks=name):
                handle = self.lease(machine=NODE)
                self.beat(age=age)
                beats = []

                def worker_beats(seconds):
                    self.beat(age=age - 5 * (len(beats) + 1))
                    beats.append(seconds)

                with patch.object(execution_backends.time, "sleep", side_effect=worker_beats):
                    observed = self.backend.poll(handle, owner=self.owner)
                self.assertEqual(len(beats), 1)  # the first change it saw was enough
                self.assertEqual((observed["state"], observed["terminal"]), ("running", False))
                self.assertEqual(observed["elsewhere"]["heartbeat_age_seconds"], 0.0)
                # What the two clocks differ by is known from that beat (review A-12): the next read of a
                # worker that goes on beating answers at once. Before, every read watched until the next
                # beat, 3.5 to 5 s each, for as long as the job ran.
                self.beat(age=age - 2)  # the beat it saw was stamped age - 5: this one is three seconds old
                with patch.object(execution_backends.time, "sleep", side_effect=AssertionError("it watched again")):
                    observed = self.backend.poll(handle, owner=self.owner)
                self.assertEqual((observed["state"], observed["terminal"]), ("running", False))
                self.assertTrue(2 <= observed["elsewhere"]["heartbeat_age_seconds"] <= 4, observed)
                # The same files, older than a living worker leaves them and unchanged for a whole watch:
                # the worker is gone.
                self.beat(age=age + 60)
                self.assertTrue(self.backend.poll(handle, owner=self.owner)["terminal"])
                execution_backends._AHEAD.clear()

    def test_a_watch_that_found_the_heartbeat_silent_is_not_made_again(self):
        # Review A-11. A status read settles the record after its watch; an owner's call (job_runner.working)
        # and a resume that is refused settle nothing, and watched for 20 s on every call.
        handle = self.lease(machine=NODE)
        self.beat(age=3600)
        looks = []
        with patch.object(execution_backends.time, "sleep", side_effect=looks.append):
            self.assertTrue(self.backend.poll(handle, owner=self.owner)["terminal"])
        self.assertTrue(looks)  # it watched
        self.assertTrue((self.launch / execution_backends.SILENT).is_file())
        with patch.object(execution_backends.time, "sleep", side_effect=AssertionError("it watched again")):
            self.assertTrue(self.backend.poll(handle, owner=self.owner)["terminal"])
            self.assertFalse(execution_backends.worker_lives(handle))
        # What was found silent is the files as they were: a beat since then is a beat.
        self.beat(age=3500)
        beats = []

        def worker_beats(seconds):
            self.beat(age=3400 - len(beats))
            beats.append(seconds)

        with patch.object(execution_backends.time, "sleep", side_effect=worker_beats):
            self.assertFalse(self.backend.poll(handle, owner=self.owner)["terminal"])

    def test_the_watch_ends_with_a_look_begun_after_its_length_however_slow_a_look_is(self):
        # Review A-23. On a slow file system one look can take as long as the whole watch; counted on the
        # clock alone, the watch was then that one look, made half a second after the first.
        handle = self.lease(machine=NODE)
        self.beat(age=3600)
        clock, looks, real = [1000.0], [], execution_backends._beat

        def slow(path):
            if looks and len(looks) == 1:
                clock[0] += 15  # each file of the first look of the watch takes fifteen seconds
            return real(path)

        def between(seconds):
            if looks:
                self.beat(age=3500)  # the worker beats before the second look
            looks.append(seconds)

        with patch.object(execution_backends, "HEARTBEAT_WATCH", 20.0), \
                patch.object(execution_backends.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(execution_backends, "_beat", side_effect=slow), \
                patch.object(execution_backends.time, "sleep", side_effect=between):
            observed = self.backend.poll(handle, owner=self.owner)
        self.assertEqual(len(looks), 2)
        self.assertEqual((observed["state"], observed["terminal"]), ("running", False))  # before: finished

    def test_a_worker_that_said_it_ended_is_gone_at_once_however_new_its_heartbeat_is(self):
        # Review A-10. A worker that stops by itself (at a cancellation, a hold, the end of its job) leaves a
        # heartbeat that stays new for 30 s; a reader elsewhere took it for running that long.
        for name, fields, _ in ELSEWHERE[:3]:
            with self.subTest(worker=name):
                handle = self.lease(**fields)
                self.beat()
                self.assertFalse(self.backend.poll(handle, owner=self.owner)["terminal"])
                execution_backends.save_record(self.launch / execution_backends.EXITED, {"owner": self.owner})
                with patch.object(execution_backends, "heartbeat", side_effect=AssertionError("the heartbeat was asked")), \
                        patch.object(run_reset, "heartbeat", side_effect=AssertionError("the heartbeat was asked")):
                    observed = self.backend.poll(handle, owner=self.owner)
                    self.assertEqual((observed["state"], observed["terminal"], observed["worker_stopped"]),
                                     ("finished", True, True))
                    self.assertNotIn("elsewhere", observed)
                    self.assertFalse(execution_backends.worker_lives(handle))
                    self.assertEqual(self.backend.cancel(handle, owner=self.owner)["cleanup_pending"], False)
                    self.assertFalse(run_reset._job_may_run(self.job))
                (self.launch / execution_backends.EXITED).unlink()

    @unittest.skipUnless(all(execution_backends.machine()[part] for part in ("boot_id", "pid_namespace")),
                         "a system that tells its boot id and PID namespace")
    def test_the_same_process_table_under_another_host_name_is_this_machines(self):
        # Review A-13. A host that was renamed under its job (or a container that shares the PID namespace
        # under a name of its own) reads the table the worker is in. Taken for another machine, a worker that
        # was killed was "finished" while a child it had recorded still ran: a paid session, beside which a
        # resume started a second worker, and which a cleanup called released.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        handle = self.lease(machine=another(host="renamed-" + execution_backends.machine()["host"]))
        execution_backends.save_record(self.launch / "children.json", {"owner": self.owner, "processes": [
            process_identity(child.pid)]})
        self.beat()
        self.assertIs(execution_backends.on_this_machine(handle), True)
        with patch.object(execution_backends, "heartbeat", side_effect=AssertionError("the heartbeat was asked")):
            observed = self.backend.poll(handle, owner=self.owner)
            self.assertEqual((observed["state"], observed["terminal"]), ("orphaned", False))  # before: finished, terminal
            outcome = self.backend.cancel(handle, owner=self.owner)
        self.assertEqual((outcome["terminal"], outcome["cleanup_pending"]), (True, False), outcome)
        self.assertEqual(child.wait(timeout=30), -15)  # before: it ran on
        # Another boot id or another PID namespace is another table, whatever the name: ELSEWHERE.
        for fields in (another(boot_id="0" * 8), another(pid_namespace="pid:[1]"), NODE):
            self.assertIs(execution_backends.on_this_machine({"machine": fields}), False)
        self.assertIsNone(execution_backends.on_this_machine({}))

    def test_on_the_workers_own_machine_the_process_table_decides_at_once(self):
        handle = self.lease(machine=execution_backends.machine())
        self.beat()  # as new as can be: the worker wrote it as it was killed
        with patch.object(execution_backends, "heartbeat", side_effect=AssertionError("the heartbeat was asked")):
            observed = self.backend.poll(handle, owner=self.owner)
            self.assertEqual((observed["state"], observed["terminal"], observed["worker_stopped"]),
                             ("finished", True, True))
            self.assertFalse(execution_backends.worker_lives(handle))
            self.assertFalse(self.backend.cancel(handle, owner=self.owner)["cleanup_pending"])

    def test_a_cancel_from_another_machine_signals_nothing_here_and_waits_for_the_heartbeat_to_stop(self):
        # A process of this machine that happens to have the identity the other machine's lease names.
        bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(bystander.wait)
        self.addCleanup(bystander.kill)
        handle = self.lease(identity=process_identity(bystander.pid), machine=NODE)
        execution_backends.save_record(self.launch / "children.json", {"owner": self.owner, "processes": [
            process_identity(bystander.pid)]})
        self.beat()
        outcome = self.backend.cancel(handle, owner=self.owner)
        self.assertEqual((outcome["terminal"], outcome["cleanup_pending"]), (False, True), outcome)
        self.assertEqual(outcome["elsewhere"]["host"], "node-17")
        self.beat(age=3600)  # the worker read the job's cancel.json and stopped: no beat since
        outcome = self.backend.cancel(handle, owner=self.owner)
        self.assertEqual((outcome["terminal"], outcome["cleanup_pending"]), (True, False), outcome)
        self.assertIsNone(bystander.poll())
        # A lease that names no machine and a worker this machine does see: the table is the worker's.
        legacy = self.lease(identity=process_identity(bystander.pid))
        self.beat()
        outcome = self.backend.cancel(legacy, owner=self.owner)
        self.assertEqual((outcome["terminal"], outcome["cleanup_pending"]), (True, False), outcome)
        self.assertEqual(bystander.wait(timeout=30), -15)

    def test_a_reset_does_not_take_such_a_job_for_one_that_no_longer_runs(self):
        for name, fields, _ in ELSEWHERE:
            with self.subTest(worker=name):
                self.lease(**fields)
                self.beat(age=12)
                self.assertTrue(run_reset._job_may_run(self.job))
                self.beat(age=3600)
                self.assertFalse(run_reset._job_may_run(self.job))
        self.lease(machine=execution_backends.machine())
        self.beat()
        with patch.object(run_reset, "heartbeat", side_effect=AssertionError("the heartbeat was asked")):
            self.assertFalse(run_reset._job_may_run(self.job))


class ElsewhereJobTests(unittest.TestCase):
    """The same through a controller: what a status read, a resume and an owner's call make of a job
    whose worker runs where this machine cannot see it."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def running(self, key, **fields):
        """A job whose record says running, with the lease of a launch whose worker is no process
        of this machine (``fields``: what the lease says of its machine) and a heartbeat written now."""
        controller = self.controller()
        job, config = self.direct_job(controller, key=key)
        directory = self.private(job, "")
        generation = "c" * 32
        config = {**config, "launch_generation": generation, "launch_owner": job["job_id"] + "-" + generation,
                  "launch_epoch": time.time(), "consumed_before_launch": 0.0}
        execution._save(directory / "config.json", config)
        lease = directory / "launches" / generation / "lease.json"
        execution._save(lease, {"schema_version": 1, "kind": "local", "owner": config["launch_owner"],
                                **ended_identity(), "children_path": str(lease.parent / "children.json"), **fields})
        execution._record_consumed(directory, config)  # the worker's heartbeat
        execution._update_public(directory, lambda record: {**record, "status": "running", "phase": "baseline"})
        watch = patch.object(execution_backends, "HEARTBEAT_WATCH", 0.2)
        watch.start()
        self.addCleanup(watch.stop)
        self.addCleanup(execution_backends._AHEAD.clear)
        return controller, job["job_id"], directory, config

    def stop_beating(self, directory, config):
        for path in (directory / "budget.json", directory / "launches" / config["launch_generation"] / "lease.json"):
            os.utime(path, (time.time() - 3600,) * 2)

    def test_a_status_read_from_another_machine_leaves_the_record_and_says_where_the_worker_runs(self):
        for name, fields, host in ELSEWHERE:
            with self.subTest(worker=name):
                controller, job_id, directory, config = self.running(name.replace(" ", "-"), **fields)
                before = (directory / "public.json").read_bytes()
                status = controller.status(job_id)
                self.assertEqual(status["status"], "running")  # before: failed, "Execution worker is no longer running."
                self.assertEqual((directory / "public.json").read_bytes(), before)
                self.assertEqual(status["executor"]["state"], "running")
                self.assertEqual(status["executor"]["worker"]["host"], host)
                self.assertLess(status["executor"]["worker"]["heartbeat_age_seconds"], execution_backends.HEARTBEAT_FRESH)
                self.assertIn("cancel", status["actions"])
                self.assertNotIn("resume", status["actions"])
                # An owner's call goes to that worker (job_runner.request), and is not run here beside it.
                self.assertTrue(job_runner.working(config))
                # A resume starts no second worker beside the one that runs: it answers with the status.
                with patch.object(controller, "_start", side_effect=AssertionError("a second worker was started")):
                    self.assertEqual(controller.resume(job_id)["status"], "running")
                self.assertEqual((directory / "public.json").read_bytes(), before)
                # Only a heartbeat that stopped ends the job from here.
                self.stop_beating(directory, config)
                self.assertFalse(job_runner.working(config))
                stopped = controller.status(job_id)
                self.assertEqual(stopped["status"], "failed", stopped)
                self.assertNotIn("executor", stopped)

    def test_a_cancel_from_another_machine_is_confirmed_once_the_workers_heartbeat_has_stopped(self):
        controller, job_id, directory, config = self.running("cancel", machine=NODE)
        cancelling = controller.cancel(job_id)
        # Before: cancelled and released at once, of a worker nothing here had stopped.
        self.assertEqual((cancelling["status"], cancelling["cleanup_pending"]), ("cancelling", True), cancelling)
        self.assertTrue((directory / "cancel.json").is_file())  # what the worker stops itself at
        self.assertEqual(cancelling["executor"]["worker"]["host"], "node-17")
        self.assertEqual(cancelling["actions"], ["cleanup"])
        # A cleanup that is asked again while nothing has changed says nothing again (review A-10: a reset
        # from another machine asks twice a second, and 64 of the record's events were that one sentence).
        again = controller.cleanup(job_id)
        self.assertEqual((again["status"], again["cleanup_pending"]), ("cancelling", True), again)
        self.assertEqual(len(again["events"]), len(cancelling["events"]))
        self.stop_beating(directory, config)  # the worker read the cancellation and stopped
        released = controller.cleanup(job_id)
        self.assertEqual((released["status"], released["cleanup_pending"]), ("cancelled", False), released)

    def test_a_cleanup_from_another_machine_leaves_the_record_its_worker_settled_once_the_worker_said_it_ended(self):
        # Review A-10. The worker read the cancellation, recorded itself cancelled and ended, 3 s after the
        # cancel. Its heartbeat stayed new for 30 s: every cleanup of a reset's loop wrote the record back to
        # "cancelling", and the reset gave up after its 30 s with "it may still be running".
        controller, job_id, directory, config = self.running("cancel-exit", machine=NODE)
        self.assertEqual(controller.cancel(job_id)["status"], "cancelling")
        execution._update_public(directory, lambda record: execution._with_event(  # as the worker settles it
            record, "cancelled", "Execution stopped; private candidate and evidence are retained for owner review.",
            "cancelled", error="Job cancelled.", resume_available=False, cleanup_pending=False))
        execution._save(directory / "launches" / config["launch_generation"] / execution_backends.EXITED,
                        {"owner": config["launch_owner"]})  # its last write
        for _ in range(3):
            released = controller.cleanup(job_id)
            self.assertEqual((released["status"], released["cleanup_pending"], released["error"]),
                             ("cancelled", False, "Job cancelled."), released)
        self.assertFalse(run_reset._job_may_run(directory))

    def test_a_reader_whose_clock_is_ahead_does_not_end_the_job_at_a_deadline_its_worker_has_not_reached(self):
        # Review A-3. The deadline is a time of the worker's machine's clock, and the worker's watchdog holds
        # it. A status read from a machine an hour ahead found the worker alive by its heartbeat, then compared
        # its own clock with that deadline, wrote cancel.json (budget_exhausted) and the worker obeyed: a job
        # with half an hour of its window left was stopped.
        controller, job_id, directory, config = self.running("ahead", machine=NODE)
        real = time.time
        execution._save(directory / "config.json", {**config, "deadline_epoch": real() + 1800})
        before = (directory / "public.json").read_bytes()

        def worker_beats(seconds):  # the living worker writes its heartbeat while the reader watches
            execution_backends.save_record(directory / "budget.json", {
                "launch_generation": config["launch_generation"], "consumed_seconds": 61.0})

        with patch.object(time, "time", lambda: real() + 3600), patch.object(time, "sleep", side_effect=worker_beats):
            status = controller.status(job_id)
        self.assertEqual((status["status"], status["phase"]), ("running", "baseline"))  # before: cancelling, budget_exhausted
        self.assertFalse((directory / "cancel.json").exists())
        self.assertEqual((directory / "public.json").read_bytes(), before)
        self.assertEqual(status["executor"]["worker"]["host"], "node-17")
        # The same of a deadline that has passed by both clocks (another reader, whose clock agrees): the
        # worker stops itself at it, and a reader elsewhere leaves that to it.
        execution_backends._AHEAD.clear()
        execution._save(directory / "config.json", {**config, "deadline_epoch": real() - 60})
        execution._record_consumed(directory, config)
        self.assertEqual(controller.status(job_id)["status"], "running")
        self.assertFalse((directory / "cancel.json").exists())

    def test_a_worker_on_this_machine_that_is_gone_is_settled_at_once_as_before(self):
        controller, job_id, directory, config = self.running("here", machine=execution_backends.machine())
        self.assertFalse(job_runner.working(config))
        self.assertEqual(controller.status(job_id)["status"], "failed")  # however new its last heartbeat is

    def test_a_worker_that_waits_for_its_repository_keeps_its_heartbeat_new(self):
        # The watchdog that writes the heartbeat starts with the run. A worker that waits for another job of
        # its repository runs nothing yet, for hours if that job takes hours: it writes the heartbeat itself.
        controller, job_id, directory, config = self.running("waits", machine=NODE)
        (directory / "budget.json").unlink()
        config["active_lock"] = str(directory / "repository.lock")
        waits = []

        def held(path, timeout=None):
            if str(path) != config["active_lock"]:
                return file_lock(path, timeout=timeout)  # the job's own records
            waits.append(timeout)
            if len(waits) < 3:
                raise TimeoutError("another job holds the repository")
            self.assertTrue((directory / "budget.json").is_file())  # written during the wait, before the run
            return file_lock(path, timeout=timeout)

        with patch.object(execution, "_lock", side_effect=held), execution._execution_slot(config):
            pass
        self.assertEqual(waits, [0, execution.BUDGET_HEARTBEAT_INTERVAL, execution.BUDGET_HEARTBEAT_INTERVAL])
        self.assertEqual(execution._budget_record(directory)["launch_generation"], config["launch_generation"])
        self.assertLess(execution._budget_record(directory)["consumed_seconds"], 60)  # the wait is no run time

    def test_a_worker_that_waits_for_its_repository_takes_a_cancellation_made_on_another_machine(self):
        # Review A-9. A cancel from another machine signals nothing: the worker stops itself at cancel.json,
        # which its watchdog reads, and the watchdog starts with the run. A worker that waited behind another
        # job kept waiting and beating for as long as that job ran ("cancelling", cleanup pending), then
        # took the lock and went into its run.
        controller, job_id, directory, config = self.running("waits-cancelled", machine=NODE)
        config["active_lock"] = str(directory / "repository.lock")
        self.addCleanup(execution._UNWINDING.clear)
        waits = []

        def held(path, timeout=None):
            if str(path) != config["active_lock"]:
                return file_lock(path, timeout=timeout)
            waits.append(timeout)
            if len(waits) == 2:  # after the event that says whom it waits for: no later event would look
                execution._save(directory / "cancel.json", {"requested_at": "now"})
            if len(waits) < 4:
                raise TimeoutError("another job holds the repository")
            return file_lock(path, timeout=timeout)  # the other job ended

        with patch.object(execution, "_lock", side_effect=held), self.assertRaises(execution.JobCancelled):
            with execution._execution_slot(config):
                self.fail("the cancelled job went into its run")
        self.assertEqual(len(waits), 2)  # it stopped at the wait after the cancellation, and took no lock


class SlurmJobTests(unittest.TestCase):
    """Uncertain scheduler submissions through a real controller and a fake scheduler."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    read = fixture.ExecutionTests.read

    def fake_slurm(self, *, existing):
        directory = self.base / "fake-slurm"
        directory.mkdir()
        log, state = self.base / "slurm-calls.log", self.base / "slurm-state"
        state.mkdir()
        script = (
            "#!" + sys.executable + "\n"
            "import pathlib, sys, time\n"
            "name, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]\n"
            f"state = pathlib.Path({str(state)!r})\n"
            f"with open({str(log)!r}, 'a') as stream: stream.write(name + ' ' + ' '.join(args) + '\\n')\n"
            "value = lambda key: next((a.split('=', 1)[1] for a in args if a.startswith(key + '=')), None)\n"
            "if name == 'sbatch':\n"
            "    time.sleep(40)  # Longer than the scheduler command timeout.\n"
            "    print('4242')\n"
            "elif name == 'squeue' and not (state / 'cancelled').exists():\n"
            f"    if {existing!r} and value('--name'):\n"
            "        (state / 'owned').write_text(value('--name') + '|' + value('--user'))\n"
            "    if (state / 'owned').exists():\n"
            "        print('4242|' + (state / 'owned').read_text() + '|RUNNING')\n"
            "elif name == 'sacct' and (state / 'cancelled').exists():\n"
            "    print('4242|' + (state / 'owned').read_text() + '|CANCELLED|0:15')\n"
            "elif name == 'scancel':\n"
            "    (state / 'cancelled').write_text(args[0])\n"
        )
        for command in ("sbatch", "squeue", "sacct", "scancel", "srun"):
            (directory / command).write_text(script)
            (directory / command).chmod(0o755)
        return directory, log

    def test_timed_out_slurm_submission_fails_reconcilably_and_cleanup_releases_it(self):
        base = self.base
        for existing in (False, True):
            with self.subTest(scheduler_job_exists=existing):
                self.base = base / ("slurm-" + str(existing))
                self.base.mkdir()
                self.state = self.base / "state"
                commands, log = self.fake_slurm(existing=existing)
                with patch.dict(os.environ, {"PATH": str(commands) + os.pathsep + os.environ["PATH"]}), \
                        patch.object(SlurmBackend, "COMMAND_TIMEOUT", 0.5, create=True), \
                        patch.object(SlurmBackend, "RECONCILE_GRACE", 0, create=True):
                    controller = self.controller(execution_backend={"kind": "slurm", "shared_root": "/"})
                    job = controller.submit(self.selection(controller), "slurm-timeout")
                    self.assertEqual(job["status"], "failed", job)
                    self.assertTrue(job["cleanup_pending"], job)
                    self.assertIn("uncertain", self.read(job, "failure.json")["message"])
                    config = self.read(job, "config.json")
                    lease = self.read(job, "launches/" + config["launch_generation"] + "/lease.json")
                    self.assertEqual(lease["state"], "submission_uncertain")
                    self.assertNotIn("job_id", lease)
                    released = controller.cleanup(job["job_id"])
                self.assertEqual(released["status"], "failed", released)
                self.assertFalse(released["cleanup_pending"], released)
                self.assertEqual(self.read(job, "cleanup.json")["state"], "released")
                calls = log.read_text()
                self.assertEqual(calls.count("sbatch "), 1)  # Never resubmitted.
                self.assertIn("--name=nanolize-" + config["launch_owner"], calls)
                if existing:
                    self.assertIn("scancel 4242", calls)
                    lease = self.read(job, "launches/" + config["launch_generation"] + "/lease.json")
                    self.assertEqual(lease["job_id"], "4242")
                else:
                    self.assertNotIn("scancel", calls)


if __name__ == "__main__":
    unittest.main()
