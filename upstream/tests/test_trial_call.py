# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tool that is asked for a trial answers within a bound, and the same call reads on (check_trial.call).

One host's client gave three calls of the trial up after 300 seconds each; the trial went on in
the server, and the host could not know whether another call would send a second batch.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_trial, mcp_server, stop
from nanolize.capabilities import plan_capabilities
from nanolize.execution_backends import machine, process_identity, process_matches

# The fixture's check. With "wait" it waits for a file in its own tree, the trial's copy of the original (a check
# sees nothing of the test's other folders), so that a test decides when the trial ends (release).
WAITS = """import pathlib, sys, time
from pkg.core import run
marker, end = pathlib.Path("go"), time.monotonic() + 40
while sys.argv[1] == "wait" and not marker.exists() and time.monotonic() < end:
    time.sleep(0.05)
assert (sys.argv[1] == "now" or marker.exists()) and run(2) == 4
print('core ok')
"""


class Fixture(unittest.TestCase):
    """A small repository and two plans of it: a trial that waits for release, and one that does not."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        for name, text in (("src/pkg/__init__.py", ""), ("src/pkg/core.py", "def run(value):\n    return value * 2\n"),
                           ("tests/check_core.py", WAITS)):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

        def planned(mode):
            return plan_capabilities(self.root, {
                "schema_version": 1, "name": "Trial call fixture", "goal": "Keep everything",
                "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                 {"id": "core", "label": "Core", "parent": "app", "required": True,
                                  "paths": ["src/pkg/__init__.py", "src/pkg/core.py"]}],
                "checks": [{"name": "core-test", "argv": [sys.executable, "-B", "tests/check_core.py", mode],
                            "env": {"PYTHONPATH": "src"}, "capabilities": ["core"], "timeout": 60}]}, excluded=[])
        self.plan, self.quick = planned("wait"), planned("now")  # a trial that waits for release, and one that does not
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})  # the worker inherits it: no scheduler
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.ended)  # before the directory goes: whatever still waits ends, and every worker is gone

    def call(self, plan=None, **settings):
        return check_trial.call(self.root, plan or self.plan, allow_execution=True,
                                settings={"state_root": str(self.state), "run_seconds": 120, **settings})

    def release(self, limit=20):
        """Let the checks that wait go on: the file they wait for, in the copy of every trial that has one."""
        end = time.monotonic() + limit
        while True:
            copies = list(self.state.glob("jobs/" + check_trial.DIRECTORY + "/*/source/repo"))
            for copy in copies:
                (copy / "go").touch()
            if copies or not self.state.exists() or time.monotonic() >= end:
                return
            time.sleep(0.05)

    def ended(self, limit=60):
        """End what the test started, before its directory is removed. A trial's worker is detached and outlives
        the call that started it: one that was still copying the repository when the test ended wrote into the
        directory while it was removed, and the removal failed for a directory that was not empty. The checks
        that wait are let go where their copy stands, each worker this process started is asked to end (what
        nanolize stop sends it: it closes its trial and takes its copy away) and is waited for."""
        self.release(0)
        workers = [worker for worker in check_trial._WORKERS if worker.poll() is None]
        for worker in workers:
            worker.terminate()
        for worker in workers:
            try:
                worker.wait(limit)
            except subprocess.TimeoutExpired:  # it did not end when asked: nothing of it may stay
                worker.kill()
                worker.wait(limit)

    def folders(self):
        return sorted(folder.name for folder in (self.state / "jobs" / check_trial.DIRECTORY).iterdir() if folder.is_dir())

    def state_of(self, identifier):
        return json.loads((self.state / "jobs" / check_trial.DIRECTORY / identifier / check_trial.STATE).read_text())

    def named(self, identifier, limit=20):
        """The state of the trial once its worker has put its name on it."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            state = self.state_of(identifier)
            if state.get("worker"):
                return state
            time.sleep(0.05)
        self.fail("the worker did not start")


class TrialCallTests(Fixture):
    def test_a_call_the_trial_outlives_says_that_it_runs_and_the_same_call_with_its_id_reads_on(self):
        began = time.monotonic()
        first = self.call(wait_seconds=1)
        self.assertLess(time.monotonic() - began, 30)  # it did not wait for the check, which waits for its marker
        self.assertEqual((first["operation"], first["status"]), ("check_trial", "running"))
        identifier = first["trial_id"]
        self.assertEqual(first["record_path"],
                         str(self.state / "jobs" / check_trial.DIRECTORY / identifier / check_trial.RECORD))
        self.assertIn("trial_id", first["next_step"])
        self.assertEqual(self.folders(), [identifier])
        # A call without the id while that trial runs: nothing is claimed and nothing is sent, and it names the one that runs.
        again = self.call(wait_seconds=1)
        self.assertEqual((again["status"], again["trial_id"], again["sent"]), ("running", identifier, False))
        self.assertIn("this call sent nothing", again["next_step"])
        self.assertEqual(self.folders(), [identifier])
        # A call for another request (other settings; another selection is another plan's digest) is no second
        # call of this one: it gets a trial of its own beside it, and is not handed this one's record.
        other = self.call(wait_seconds=1, run_seconds=121)
        self.assertEqual(("sent" in other, other["trial_id"] != identifier, len(self.folders())), (False, True, 2))
        found = check_trial._settings({"state_root": str(self.state)})
        self.assertNotEqual(check_trial._request(self.root, self.plan, found),
                            check_trial._request(self.root, {**self.plan, "locked": ["core"]}, found))
        self.assertEqual(check_trial._request(self.root, self.plan, found),
                         check_trial._request(self.root, self.plan, {**found, "wait_seconds": 7, "trial_id": "0" * 32}))
        # A call that reads on answers within its bound too, and starts nothing.
        reading = self.call(trial_id=identifier, wait_seconds=1)
        self.assertEqual((reading["status"], reading["trial_id"]), ("running", identifier))
        self.assertIn(reading["stage"], ("starting", "preparation", "checks"))
        self.release()
        record = self.call(trial_id=identifier, wait_seconds=60)
        self.assertEqual((record["operation"], record["trial_id"], record["status"]), ("check_trial", identifier, "completed"))
        self.assertEqual({item["name"]: item["outcome"] for item in record["items"] if item["kind"] == "check"},
                         {"core-test": "passed"})
        self.assertEqual(json.loads(Path(record["record_path"]).read_text()), record)
        self.assertEqual(len(self.folders()), 2)  # one trial of this request was made, by four calls; one of the other
        self.assertEqual(self.call(trial_id=identifier), record)  # the record of a trial that ended, as often as it is asked
        # The review reads the trial as before: its record is where a trial's record is.
        # (The other request's trial is of the same commit and manifest: whichever ended last is the latest.)
        self.assertIn(check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"])["trial_id"],
                      {identifier, other["trial_id"]})
        # What was asked (the plan) does not stay in the trial's folder.
        self.assertFalse((self.state / "jobs" / check_trial.DIRECTORY / identifier / check_trial.REQUEST).exists())
        # Once it has ended, a call without an id makes a new trial.
        self.assertNotEqual(self.call(self.quick, wait_seconds=60)["trial_id"], identifier)
        self.assertEqual(len(self.folders()), 3)

    def test_a_trial_whose_worker_is_gone_is_interrupted_and_not_running_for_ever(self):
        identifier = self.call(wait_seconds=1)["trial_id"]
        worker = self.named(identifier)["worker"]
        os.kill(worker["pid"], signal.SIGKILL)
        end = time.monotonic() + 20
        while process_matches(worker) and time.monotonic() < end:
            time.sleep(0.05)
        answer = self.call(trial_id=identifier, wait_seconds=1)
        self.assertEqual((answer["status"], answer["trial_id"], answer["reason"]), ("interrupted", identifier, "worker_gone"))
        self.assertIn("make a new trial", answer["next_step"])
        self.assertIn("finished_at", answer)
        self.assertEqual(self.state_of(identifier)["status"], "interrupted")
        self.assertIsNone(check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"]))  # no record: no trial
        # It no longer holds the place of a trial that runs: the next call claims a new one.
        self.release()  # the check the worker left behind ends
        record = self.call(self.quick, wait_seconds=60)
        self.assertEqual(record["status"], "completed")
        self.assertNotEqual(record["trial_id"], identifier)

    def test_a_worker_that_is_asked_to_end_closes_its_trial_as_interrupted(self):
        identifier = self.call(wait_seconds=1)["trial_id"]
        worker = self.named(identifier)["worker"]
        self.assertEqual(stop._kind([sys.executable, "-P", "-m", "nanolize.check_trial", "--worker", "folder"]), "check_trial")
        os.kill(worker["pid"], signal.SIGTERM)  # what nanolize stop sends it
        answer = self.call(trial_id=identifier, wait_seconds=30)
        self.assertEqual((answer["status"], answer["reason"], self.state_of(identifier).get("reason")),
                         ("interrupted", "stopped", "stopped"))  # the answer says why, apart from a worker that was lost

    def test_a_state_that_names_no_worker_in_time_or_one_that_is_gone_is_lost(self):
        now = time.time()
        claimed = {"status": "running", "claimed_epoch": now, "limits": {"queue_seconds": 30, "run_seconds": 30}}
        self.assertFalse(check_trial._lost(claimed))  # its worker is coming up
        self.assertTrue(check_trial._lost({**claimed, "claimed_epoch": now - check_trial.LAUNCH_SECONDS - 1}))
        self.assertFalse(check_trial._lost({**claimed, "worker": process_identity(os.getpid())}))
        self.assertTrue(check_trial._lost({**claimed, "worker": {"pid": os.getpid(), "start": "0", "uid": os.getuid()}}))
        # Where its worker cannot be seen (another machine), only time says that it is lost: past its two limits.
        elsewhere = {**claimed, "machine": {"host": "another", "boot_id": None, "pid_namespace": None},
                     "worker": {"pid": 1, "start": "0", "uid": os.getuid()}}
        self.assertFalse(check_trial._lost(elsewhere))
        self.assertTrue(check_trial._lost({**elsewhere, "claimed_epoch": now - 60 - check_trial.ELSEWHERE_SECONDS - 1}))
        # This host, started again since the claim (its name, another boot id): no worker outlives that, so the
        # trial is lost at once and does not hold a new one up for its limits.
        here = machine()
        if here["boot_id"]:
            restarted = {**claimed, "machine": {**here, "boot_id": "before-the-restart"},
                         "worker": process_identity(os.getpid())}
            self.assertTrue(check_trial._lost(restarted))
            self.assertFalse(check_trial._lost({**restarted, "machine": {**here, "host": "another", "boot_id": "other"}}))

    def test_what_the_trial_refuses_is_refused_by_the_call_and_nothing_is_made(self):
        with self.assertRaisesRegex(PermissionError, "allow_execution"):
            check_trial.call(self.root, self.plan, settings={"state_root": str(self.state)})
        for settings, words in (({"wait_seconds": -1}, "wait_seconds"), ({"wait_seconds": "1"}, "wait_seconds"),
                                ({"trial_id": "../x"}, "trial_id"), ({"unknown": 1}, "trial is true or an object")):
            with self.assertRaisesRegex(ValueError, words):
                self.call(**settings)
        with self.assertRaisesRegex(ValueError, "make the plan again"):
            self.call({**self.plan, "git_head": "0" * 40})
        with self.assertRaisesRegex(ValueError, "outside the original repository"):
            self.call(state_root=str(self.root / "state"))
        self.assertFalse(self.state.exists())
        with self.assertRaisesRegex(ValueError, "No trial " + "0" * 32):
            self.call(trial_id="0" * 32)

    def test_two_calls_at_once_claim_one_trial_under_the_lock(self):
        # Both look for a running trial before either has claimed one. The lock makes the second look after the
        # first claimed: without it both find none and each sends a batch.
        real, answers = check_trial._running, []

        def slow(*arguments):
            found = real(*arguments)
            time.sleep(1)
            return found
        with patch.object(check_trial, "_running", slow):
            callers = [threading.Thread(target=lambda: answers.append(self.call(wait_seconds=1))) for _ in range(2)]
            for caller in callers:
                caller.start()
            for caller in callers:
                caller.join(120)
        self.assertEqual((len(self.folders()), sorted(answer.get("sent", True) for answer in answers),
                          len({answer["trial_id"] for answer in answers})), (1, [False, True], 1))

    def test_a_trial_that_no_worker_ran_is_read_by_its_record(self):
        # One made before trials had workers: a record and no state. Its id reads the record, as latest does.
        identifier = "a" * 32
        folder = self.state / "jobs" / check_trial.DIRECTORY / identifier
        folder.mkdir(parents=True)
        record = {"operation": "check_trial", "trial_id": identifier, "repository": str(self.root), "status": "completed"}
        (folder / check_trial.RECORD).write_text(json.dumps(record))
        self.assertEqual(self.call(trial_id=identifier), record)
        (folder / check_trial.RECORD).write_text(json.dumps({**record, "repository": str(self.base / "another")}))
        with self.assertRaisesRegex(ValueError, "No trial " + identifier):
            self.call(trial_id=identifier)

    def test_a_wait_of_zero_waits_for_the_record_and_the_tool_passes_the_call_on(self):
        record = mcp_server.capture_capability_baseline(str(self.root), self.quick, allow_execution=True,
                                                        trial={"state_root": str(self.state), "wait_seconds": 0})
        self.assertEqual((record["operation"], record["status"]), ("check_trial", "completed"))
        self.assertEqual(self.folders(), [record["trial_id"]])

    def test_a_trial_that_keeps_nothing_leaves_its_folder_with_the_answer_that_ends_it(self):
        (self.base / "tmp").mkdir()
        with patch.object(tempfile, "tempdir", str(self.base / "tmp")):
            record = check_trial.call(self.root, self.quick, allow_execution=True, settings={"wait_seconds": 0})
            home = check_trial._home(None)
            self.assertEqual((record["status"], "record_path" in record, [entry.name for entry in home.iterdir()]),
                             ("completed", False, [check_trial.CLAIM]))  # the lock stays, no trial's folder
            with self.assertRaisesRegex(ValueError, "keeps nothing"):
                check_trial.call(self.root, self.quick, settings={"trial_id": record["trial_id"]})
            os.chmod(home, 0o755)
            with self.assertRaisesRegex(OSError, "not this account's own"):  # a folder others could have put there
                check_trial.call(self.root, self.quick, allow_execution=True, settings={"wait_seconds": 0})


class TrialStagingTests(Fixture):
    """What a check's staging took (verification._run_check's ``staging_seconds``) is said beside its command's time."""

    def test_an_item_keeps_its_staging_and_the_trial_counts_it_in_its_time(self):
        check = {"name": "core-test", "timeout": 60}
        result = {"name": "core-test", "status": "passed", "exit_code": 0, "duration_seconds": 2.0}
        self.assertNotIn("staging_seconds", check_trial.brief(check, result))  # a result that states none
        self.assertEqual(check_trial.brief(check, {**result, "staging_seconds": 31.23456})["staging_seconds"], 31.235)
        items = [{"kind": "check", "name": name, "outcome": "passed", "status": "passed", "duration_seconds": took,
                  **({} if staged is None else {"staging_seconds": staged})}
                 for name, took, staged in (("a", 5.0, 1.5), ("b", 2.0, 30.0), ("c", 1.0, None))]
        summary = check_trial.summarize(items)
        self.assertEqual((summary["longest_duration_seconds"], summary["longest_item"], summary["staging_seconds"],
                          summary["longest_staging_seconds"], summary["longest_staging_item"]), (5.0, "a", 31.5, 30.0, "b"))
        self.assertNotIn("staging_seconds", check_trial.summarize([items[2]]))
        # How a lent install stood in the check's tree is the item's and the summary's too, where a result says it.
        lent = check_trial.brief(check, {**result, "dependencies_lent": "copy"})
        self.assertEqual((lent["dependencies_lent"], "dependencies_lent" in check_trial.brief(check, result)), ("copy", False))
        self.assertEqual(check_trial.summarize([{**items[0], "dependencies_lent": "namespace"},
                                                {**items[1], "dependencies_lent": "copy"}, items[2]])["dependencies_lent"],
                         ["copy", "namespace"])
        self.assertNotIn("dependencies_lent", summary)
        # In a trial: the items' commands are run_duration_seconds as before, their staging is told beside it, and
        # both go from the trial's run time. A recipe whose staging used the time up leaves the checks untried.
        ran = lambda root, checks, limit: [{"name": each["name"], "status": "passed", "exit_code": 0,
                                           "duration_seconds": 2.0, "staging_seconds": 40.0, "output_tail": []}
                                          for each in checks]
        with patch.object(check_trial, "trial_items", ran):
            record = check_trial.run(self.root, self.quick, allow_execution=True, settings={"run_seconds": 120})
            self.assertEqual((record["run_duration_seconds"], record["staging_duration_seconds"],
                              record["summary"]["staging_seconds"]), (4.0, 80.0, 80.0))
            recipe = {"name": "build", "argv": [sys.executable, "-c", "pass"], "timeout": 60}
            short = check_trial.run(self.root, self.quick, allow_execution=True,
                                    settings={"run_seconds": 40, "prepare_checks": [recipe]})
        self.assertEqual({item["name"]: (item["outcome"], item.get("reason")) for item in short["items"]},
                         {"build": ("passed", None), "trial-import-core": ("not_tried", check_trial.TIME_ENDED),
                          "core-test": ("not_tried", check_trial.TIME_ENDED)})
        self.assertEqual((short["run_duration_seconds"], short["staging_duration_seconds"]), (2.0, 40.0))


class TrialCallTextTests(unittest.TestCase):
    def test_the_skills_and_the_tool_say_how_the_trial_is_called(self):
        root = Path(__file__).resolve().parent.parent
        read = lambda name: " ".join((root / name).read_text(encoding="utf-8").split())
        self.assertEqual(check_trial.WAIT_SECONDS, 100)  # the "about 100 seconds" of the texts
        self.assertLessEqual({"wait_seconds", "trial_id"}, check_trial.SETTINGS)
        step = read("skills/nanolize-run/SKILL.md")
        for said in ("A call the trial outlives returns after about 100 seconds with `status: running`, the trial's `trial_id`",
                     'Make the same call again with `"trial_id": <that id>` added to the trial object until its `status` is '
                     "no longer `running`: such a call reads on and sends nothing again.",
                     "that call sends nothing either and answers the running trial (`sent: false`). Only a call with a "
                     "changed plan or changed settings is another request and starts a trial of its own.",
                     "`status: interrupted` means that the trial's worker ended without a record: make a new trial."):
            self.assertIn(said, step)
        self.assertIn("A call answers within about 100 seconds: `status: running` with a `trial_id` means that the trial "
                      "goes on in a worker of its own", read("skills/nanolize/SKILL.md"))
        page = read("skills/nanolize-run/references/events-and-results.md")
        for said in ("the call waits `wait_seconds` for it (a key of the trial object: 100 by default, `0` until the trial "
                     "has ended)", "answers that trial, with `sent: false`: no second batch goes out",
                     "with `reason`: `" + check_trial.STOPPED + "` (it was asked to end: `nanolize stop`) or `"
                     + check_trial.GONE + "`", "Keep `wait_seconds` below what your client waits for one tool call"):
            self.assertIn(said, page)
        # Every state the executor tells of a batch (check_executor.told) is one the page names.
        from nanolize import check_executor
        told = set(re.findall(r'"(queued|waits|started|sent_again|unanswered|found|resubmitted|gpus_not_had)"',
                              check_executor.told.__doc__))
        self.assertEqual(len(told), 8)
        for state in told:
            self.assertIn("`" + state + "`", page)
        from nanolize.operations import OPERATIONS
        self.assertIn("spawn_process", OPERATIONS["capture_capability_baseline"]["effects"])  # it starts a worker that outlives the call
        tool = " ".join(mcp_server.capture_capability_baseline.__doc__.split())
        for said in ("the call waits wait_seconds for it (default 100; 0 waits until the trial has ended)",
                     "such a call reads on, starts nothing and sends nothing"):
            self.assertIn(said, tool)


if __name__ == "__main__":
    unittest.main()
