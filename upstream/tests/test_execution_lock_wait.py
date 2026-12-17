# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jobs on one repository take turns on its execution lock (E2E run 7, finding 1).

A job worker that finds the lock held says which job holds it and waits; the wait is no run
time, so the job's time budget is charged only once it holds the lock. The worker runs here in
this process on a synthetic job, its pipeline replaced, as test_job_paused's settlement tests do.

The lock and the record that names its holder do not change in one step: a holder takes the lock
and then writes its name, and takes its name away before it lets the lock go. The last three tests
put a waiting job's look into each of the two gaps, and behind a holder that never names itself.
"""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from nanolize import execution

WAITED = 0.3  # seconds the waiting job's window must have moved before the holder lets go


class LockWaitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.lock = self.base / "repository-git" / "nanolize-execution.lock"

    def job(self, letter, timeout=600):
        directory = self.base / letter
        directory.mkdir()
        now = time.time()
        config = {"job_id": letter * 32, "job_dir": str(directory), "execution_authorized": True,
                  "launch_generation": "d" * 32, "launch_owner": letter * 32 + "-" + "d" * 32, "created_epoch": now,
                  "job_timeout": timeout, "launch_epoch": now, "consumed_before_launch": 0.0,
                  "deadline_epoch": now + timeout, "owner_profile": "fixture-owner", "active_lock": str(self.lock)}
        execution._save(directory / "config.json", config)
        execution._save(directory / "public.json", {"job_id": config["job_id"], "status": "queued", "phase": "queued",
                                                    "events": []})
        return config

    def test_a_job_waiting_for_another_jobs_lock_names_it_and_is_not_charged_for_the_wait(self):
        holder, waiting = self.job("a"), self.job("b")
        directory = Path(waiting["job_dir"])
        held, seen = threading.Event(), {}

        def moved():
            return json.loads((directory / "config.json").read_text())["launch_epoch"] - waiting["launch_epoch"]

        def hold():
            with execution._lock(self.lock), execution._holding(holder, "worker"):
                held.set()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and moved() < WAITED:  # until the waiting job moved its window
                    time.sleep(0.02)

        def pipeline(config):
            seen.update(config=dict(config), saved=json.loads((directory / "config.json").read_text()),
                        holder=execution._lock_holder(config))
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(held.wait(10))
        with patch.object(execution, "BUDGET_HEARTBEAT_INTERVAL", 0.05), \
                patch.object(execution, "_pipeline", side_effect=pipeline):
            self.assertEqual(execution._worker(directory / "config.json"), 0)
        ended = time.time()
        thread.join(10)
        events = json.loads((directory / "public.json").read_text())["events"]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["message"].startswith("Waiting for job " + "a" * 32 + " to release this "
                                                        "repository's execution lock"), events)
        run = seen["config"]
        self.assertGreaterEqual(run["launch_epoch"] - waiting["launch_epoch"], WAITED)  # the window moved on
        self.assertAlmostEqual(run["deadline_epoch"] - run["launch_epoch"], 600, places=3)  # and kept its length
        self.assertEqual({key: seen["saved"][key] for key in ("launch_epoch", "deadline_epoch")},
                         {key: run[key] for key in ("launch_epoch", "deadline_epoch")})  # what a status read sees
        self.assertEqual((seen["holder"]["job_id"], seen["holder"]["by"]), ("b" * 32, "worker"))  # its turn
        charged = json.loads((directory / "budget.json").read_text())["consumed_seconds"]
        # Charged is the time since the launch less the wait, however long this machine took for the
        # rest: with the wait charged it would be more by the wait. (It was held below WAITED once,
        # and a loaded machine needed longer than that for the rest.)
        moved = run["launch_epoch"] - waiting["launch_epoch"]
        self.assertLessEqual(charged, ended - waiting["launch_epoch"] - moved + 0.001)
        self.assertFalse(execution._holder_path(waiting).exists())  # released with the lock

    def events(self, directory):
        return json.loads((Path(directory) / "public.json").read_text())["events"]

    def run_behind(self, hold, look):
        """The waiting job "b" run to its end behind the thread ``hold``, which has the lock when it
        sets ``self.held``; ``look`` stands where the worker reads who holds the lock. Its events."""
        waiting = self.job("b")
        directory = Path(waiting["job_dir"])
        self.held, self.waiting_dir = threading.Event(), directory
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(self.held.wait(10))
        with patch.object(execution, "BUDGET_HEARTBEAT_INTERVAL", 0.05), \
                patch.object(execution, "_lock_holder", side_effect=look), \
                patch.object(execution, "_pipeline"):
            self.assertEqual(execution._worker(directory / "config.json"), 0)
        thread.join(10)
        self.assertFalse(thread.is_alive())
        return self.events(directory)

    def until_an_event(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not self.events(self.waiting_dir):
            time.sleep(0.02)

    def test_a_holder_whose_name_went_before_its_lock_is_not_taken_for_another_job(self):
        # What a loaded machine did to the first test: the holder took its name away, the waiting
        # job looked, and the lock was free by the time it tried again. Here in that order always.
        holder = self.job("a")
        looked, released = threading.Event(), threading.Event()
        real = execution._lock_holder

        def hold():
            with execution._lock(self.lock):
                with execution._holding(holder, "worker"):
                    self.held.set()
                    self.until_an_event()  # the waiting job said whom it waits for
                looked.wait(10)  # the name is gone and the lock still held: the waiting job looks now
            released.set()

        def look(config):
            found = real(config)
            if found is None:
                looked.set()
                released.wait(10)  # and the lock is let go before the job tries it again
            return found
        events = self.run_behind(hold, look)
        self.assertTrue(looked.is_set())  # the look did fall into the gap
        self.assertEqual(len(events), 1, events)
        self.assertTrue(events[0]["message"].startswith("Waiting for job " + "a" * 32 + " to release"), events)

    def test_a_holder_that_has_the_lock_and_not_yet_its_name_is_named_once_and_by_its_name(self):
        holder = self.job("a")
        looked, named, looks = threading.Event(), threading.Event(), []
        real = execution._lock_holder

        def hold():
            with execution._lock(self.lock):
                self.held.set()
                looked.wait(10)  # the waiting job looks before the holder has written its name
                with execution._holding(holder, "worker"):
                    named.set()
                    self.until_an_event()

        def look(config):
            if looks:
                named.wait(10)  # by the job's next look the holder has named itself
            looks.append(real(config))
            if looks[-1] is None:
                looked.set()
            return looks[-1]
        events = self.run_behind(hold, look)
        self.assertIsNone(looks[0])  # the first look did fall into the gap
        self.assertEqual(len(events), 1, events)
        self.assertTrue(events[0]["message"].startswith("Waiting for job " + "a" * 32 + " to release"), events)

    def test_a_holder_that_stays_without_a_name_is_another_job_from_the_second_look_on(self):
        looks = []
        real = execution._lock_holder

        def hold():
            with execution._lock(self.lock):  # a holder that writes no record: nanolize of another version
                self.held.set()
                self.until_an_event()

        def look(config):
            looks.append((real(config), len(self.events(self.waiting_dir))))
            return looks[-1][0]
        events = self.run_behind(hold, look)
        self.assertEqual(len(events), 1, events)
        self.assertTrue(events[0]["message"].startswith(
            "Waiting for another job on this repository to release this repository's execution lock"), events)
        waited = [found for found, said in looks if not said]  # the looks before the event
        self.assertEqual(waited, [None, None])  # said at the second look in a row that found no name

    def test_a_job_that_finds_the_lock_free_runs_at_once_and_keeps_its_window(self):
        config = self.job("c")
        directory = Path(config["job_dir"])
        saved = (directory / "config.json").read_bytes()
        with patch.object(execution, "_pipeline"):
            self.assertEqual(execution._worker(directory / "config.json"), 0)
        self.assertEqual((directory / "config.json").read_bytes(), saved)
        self.assertEqual(json.loads((directory / "public.json").read_text())["events"], [])


if __name__ == "__main__":
    unittest.main()
