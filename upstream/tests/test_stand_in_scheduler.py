# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A scheduler's commands as programs (stand_in_scheduler), and a job's checks through them:
check_executor with nothing in the place of the commands it starts."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import stand_in_scheduler
from test_check_executor import HERE, passing
from nanolize import check_executor, verification
from nanolize.check_executor import SlurmExecutor, normalize


def gone(pid):
    """Whether the process ``pid`` runs no more (one that ended and was not collected yet counts)."""
    try:
        return Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return True


class Installed(unittest.TestCase):
    """A scheduler of the test's own, first on PATH: no command here reaches another."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.scheduler = stand_in_scheduler.install(self.base / "scheduler")
        self.addCleanup(stand_in_scheduler.stop, self.scheduler)  # before the directory goes
        patcher = patch.dict(os.environ, {"PATH": str(self.scheduler) + os.pathsep + os.environ.get("PATH", os.defpath)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; these tests decide themselves
        self.work = self.base / "work"
        self.work.mkdir()

    def command(self, *argv, **environment):
        return subprocess.run(argv, text=True, capture_output=True, timeout=30, check=False,
                              env={**os.environ, **environment})

    def submit(self, body, *options, name="batch", **environment):
        script = self.work / (name + ".sh")
        script.write_text("#!/bin/sh\n" + body + "\n")
        result = self.command("sbatch", "--parsable", "--export=NIL", "--job-name=" + name, "--chdir=" + str(self.work),
                              "--output=" + str(self.work / (name + ".log")), *options, str(script), **environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def said(self, job=None, name=None):
        return self.command("squeue", "--noheader", "--jobs=" + job if job else "--name=" + name, "--format=%T").stdout.split()

    def until(self, condition, seconds=30):
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, "waited " + str(seconds) + " s")
            time.sleep(0.05)


class ProgramTests(Installed):
    def test_the_programs_are_the_ones_a_command_finds(self):
        for name in check_executor.SLURM_COMMANDS:
            self.assertEqual(Path(shutil.which(name)), self.scheduler / name)

    def test_a_batch_starts_at_once_where_it_asked_with_nothing_of_its_submitter_but_the_path(self):
        job = self.submit("env > seen.txt; pwd > where.txt; echo said", "--cpus-per-task=3", NANOLIZE_TEST_MARK="submitter's")
        self.until(lambda: self.said(job) == ["COMPLETED"])
        seen = dict(line.split("=", 1) for line in (self.work / "seen.txt").read_text().splitlines() if "=" in line)
        self.assertNotIn("NANOLIZE_TEST_MARK", seen)
        self.assertEqual({name for name in seen if not name.startswith("SLURM")} - {"PWD", "OLDPWD", "SHLVL", "_"}, {"PATH"})
        self.assertEqual((seen["SLURM_JOB_ID"], seen["SLURM_JOB_NAME"], seen["SLURM_CPUS_PER_TASK"]), (job, "batch", "3"))
        self.assertEqual(Path((self.work / "where.txt").read_text().strip()), self.work.resolve())
        self.assertEqual((self.work / "batch.log").read_text(), "said\n")
        [record] = stand_in_scheduler.jobs(self.scheduler)
        self.assertEqual((record["id"], record["name"], record["state"], record["options"]["export"]),
                         (job, "batch", "COMPLETED", "NIL"))

    def test_squeue_tells_a_batch_that_runs_from_one_that_ended_and_from_a_job_it_never_gave(self):
        running = self.submit("sleep 300", name="long")
        self.until(lambda: self.said(running) == ["RUNNING"])
        self.assertEqual(self.said(name="long"), ["RUNNING"])
        failed = self.submit("exit 3", name="short")
        self.until(lambda: self.said(failed) == ["FAILED"])
        self.assertEqual(self.said(name="short"), [])  # asked by name: what the scheduler still has to run
        self.assertNotEqual(running, failed)
        unknown = self.command("squeue", "--noheader", "--jobs=4711", "--format=%T")
        self.assertEqual((unknown.returncode, unknown.stdout), (1, ""))
        self.assertIn("Invalid job id specified", unknown.stderr)  # what check_executor reads as: it has ended

    def test_a_cancel_ends_a_batch_with_what_it_started_by_its_id_or_by_its_name(self):
        for how in ("id", "name"):
            job = self.submit("sleep 300 &\necho $! > " + how + ".pid\nwait", name=how)
            self.until((self.work / (how + ".pid")).is_file)
            self.until(lambda: (self.work / (how + ".pid")).read_text().strip().isdigit())
            child = int((self.work / (how + ".pid")).read_text())
            self.assertFalse(gone(child))
            result = self.command("scancel", job) if how == "id" else self.command("scancel", "--name=" + how)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.said(job), ["CANCELLED"], how)
            self.until(lambda: gone(child))
        self.assertEqual(self.command("scancel", "4711").returncode, 0)  # nothing to end is no error

    def test_a_batch_that_runs_past_the_time_it_asked_for_is_ended(self):
        job = self.submit("sleep 300", "--time=0:01")
        self.until(lambda: self.said(job) == ["TIMEOUT"])
        self.assertEqual([stand_in_scheduler._seconds(text) for text in ("5", "1:30", "2:00:00", "", "soon")],
                         [300, 90, 7200, None, None])

    def test_a_batch_is_found_by_its_name_with_its_id_also_once_it_has_ended(self):
        # What a job asks when a submission of its own got no answer (check_executor's _named).
        job = self.submit("sleep 300", name="asked")
        other = self.submit("true", name="another")
        asked = ("squeue", "--noheader", "--name=asked", "--states=all", "--format=%i")
        self.assertEqual(self.command(*asked).stdout.split(), [job])
        self.command("scancel", job)
        self.until(lambda: self.said(job) == ["CANCELLED"])
        self.assertEqual(self.said(name="asked"), [])                    # it has nothing of that name left to run
        self.assertEqual(self.command(*asked).stdout.split(), [job])   # and still shows it when asked for every state
        self.assertEqual(self.command("squeue", "--noheader", "--name=nobody", "--states=all", "--format=%i").stdout, "")
        self.assertNotEqual(job, other)

    def test_stop_ends_everything_that_still_runs(self):
        jobs = [self.submit("sleep 300", name="one"), self.submit("sleep 300", name="two"), self.submit("true", name="done")]
        self.until(lambda: self.said(jobs[2]) == ["COMPLETED"])
        stand_in_scheduler.stop(self.scheduler)
        self.assertEqual([record["state"] for record in stand_in_scheduler.jobs(self.scheduler)],
                         ["CANCELLED", "CANCELLED", "COMPLETED"])


class ExecutorTests(Installed):
    """check_executor as a job's worker has it: its own _command, the programs on PATH."""

    def setUp(self):
        super().setUp()
        self.job, self.root = self.base / "job", self.base / "tree"
        self.job.mkdir()
        self.root.mkdir()
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "slurm", "keep_alive": 0}}
        # The node is this machine: it sees every filesystem this test writes to, wherever the temporary directory is.
        for patcher in (patch.object(check_executor, "filesystem", return_value="nfs"),
                        patch.object(check_executor, "POLL_SECONDS", 0.2)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.assertIs(check_executor._command, check_executor._REAL_COMMAND)

    def batches(self):
        return stand_in_scheduler.jobs(self.scheduler)

    def test_a_scheduler_that_can_be_used_is_found_with_the_time_its_partition_gives(self):
        self.assertEqual(check_executor.detect(normalize({"kind": "slurm"}), [self.job, self.root]),
                         {"kind": "slurm", "reason": "configured", "time_limit_minutes": 240})

    def test_a_job_settles_on_a_node_by_its_probe_and_its_checks_run_there_as_they_run_here(self):
        state = check_executor.resolved(self.config)
        self.assertEqual((state["kind"], state["confirmed"], state["node"]), ("slurm", True, HERE))
        checks = [passing("env", "import os, sys; sys.exit(0 if os.environ.get('NANOLIZE_TEST_MARK') == 'kept' else 3)"),
                  passing("fail", "raise SystemExit(5)"),
                  passing("node", "import os, sys; sys.exit(0 if os.environ.get('SLURM_JOB_ID', '').isdigit() else 3)")]
        with patch.dict(os.environ, {"NANOLIZE_TEST_MARK": "kept"}):
            node = SlurmExecutor(self.config).call("_run_checks", 60, root=str(self.root), checks=checks, inputs={},
                                                   blocked=[], parallel=[])
            here = verification._run_checks(self.root, checks[:2], {})
        self.assertEqual([(item["name"], item["status"], item["exit_code"]) for item in node],
                         [("env", "passed", 0), ("fail", "failed", 5), ("node", "passed", 0)])
        self.assertEqual([(item["status"], item["exit_code"]) for item in node[:2]],
                         [(item["status"], item["exit_code"]) for item in here])
        probe, batch = self.batches()
        for record in (probe, batch):
            self.assertRegex(record["name"], r"\Ananolize-checks-[0-9a-f]{32}\Z")
            self.assertEqual((record["state"], record["options"]["export"]), ("COMPLETED", "NIL"))
        # Nothing of the job stays with the scheduler or beside its state: no request, no folder of a batch that answered.
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])
        self.assertFalse(SlurmExecutor(self.config).left())

    def test_an_allocation_that_stays_takes_the_next_batch_and_is_given_back_when_the_launch_ends(self):
        self.config["check_executor"]["keep_alive"] = 60
        executor = SlurmExecutor(self.config)
        for mark in ("first", "second"):
            check = {**passing("env"), "argv": [sys.executable, "-c", "import os, sys; sys.exit(0 if os.environ.get("
                                                "'NANOLIZE_TEST_MARK') == sys.argv[1] else 3)", mark]}
            with patch.dict(os.environ, {"NANOLIZE_TEST_MARK": mark}):
                self.assertEqual([item["status"] for item in executor.call("run_each", 30, root=str(self.root),
                                                                           checks=[check], stop=None)], ["passed"], mark)
        probe, allocation = self.batches()  # one wait in the queue for both
        self.assertEqual((probe["state"], allocation["state"]), ("COMPLETED", "RUNNING"))
        check_executor.release(self.config)
        self.until(lambda: self.batches()[1]["state"] == "CANCELLED")
        self.assertFalse(executor.left())

    def losing(self, taken):
        """An ``sbatch`` in front of the scheduler's that loses one answer, once the file it returns is
        there: it hands the submission on (``taken``) or drops it, prints no job id and fails as a
        client does whose message to the controller timed out."""
        front, lose = self.base / "front", self.base / "lose-one-answer"
        front.mkdir()
        real = str(self.scheduler / "sbatch")
        (front / "sbatch").write_text(
            "#!/bin/sh\n"
            "if [ -e '%s' ]; then\n  rm -f '%s'\n%s"
            "  echo 'sbatch: error: Batch job submission failed: Socket timed out on send/recv operation' >&2\n"
            "  exit 1\nfi\nexec '%s' \"$@\"\n" % (lose, lose, ("  '%s' \"$@\" > /dev/null\n" % real) if taken else "", real))
        (front / "sbatch").chmod(0o755)
        patcher = patch.dict(os.environ, {"PATH": str(front) + os.pathsep + os.environ["PATH"]})
        patcher.start()
        self.addCleanup(patcher.stop)
        return lose

    def test_a_batch_the_scheduler_took_without_an_answer_is_found_and_runs_and_serves_the_next(self):
        # The field report's submission, through the scheduler's own commands: sbatch fails, and the
        # scheduler has the job. Before: the job cancelled by the name and paused.
        check_executor.resolved(self.config)  # the probe, which is answered
        lose = self.losing(taken=True)
        self.config["check_executor"]["keep_alive"] = 60
        executor = SlurmExecutor(self.config)
        lose.write_text("")
        for _ in range(2):
            self.assertEqual([item["status"] for item in executor.call("run_each", 30, root=str(self.root),
                                                                       checks=[passing("a")], stop=None)], ["passed"])
        self.assertFalse(lose.exists())  # the answer was lost
        probe, allocation = self.batches()  # one submission: the job the scheduler shows is the batch
        self.assertEqual((probe["state"], allocation["state"]), ("COMPLETED", "RUNNING"))
        [record] = [json.loads(path.read_text()) for path in (self.job / check_executor.BATCHES).glob("*/job.json")]
        self.assertEqual((record["job_id"], record["name"], record.get("unanswered")), (allocation["id"], allocation["name"], None))
        check_executor.release(self.config)  # and it is given back by its id like any allocation
        self.until(lambda: self.batches()[1]["state"] == "CANCELLED")
        self.assertFalse(executor.left())

    def test_a_batch_the_scheduler_never_got_is_sent_again_under_another_name(self):
        check_executor.resolved(self.config)
        lose = self.losing(taken=False)
        lose.write_text("")
        with patch.object(check_executor, "RECONCILE_SECONDS", 1.0), patch.object(check_executor, "RESUBMIT_SECONDS", 0.1):
            value = SlurmExecutor(self.config).call("run_each", 30, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.until(lambda: [record["state"] for record in self.batches()] == ["COMPLETED", "COMPLETED"])
        probe, batch = self.batches()  # the first submission never reached the scheduler
        [closed] = [json.loads(path.read_text()) for path in (self.job / check_executor.BATCHES).glob("*/job.json")]
        self.assertEqual((closed["ended"], closed["unanswered"], closed.get("job_id")), (True, True, None))
        self.assertNotEqual(closed["name"], batch["name"])
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])
        self.assertFalse(SlurmExecutor(self.config).left())


if __name__ == "__main__":
    unittest.main()
