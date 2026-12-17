# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's calls by hand on a paused controller job (E2E run 7, findings 2 and 3).

While a call by hand runs, the job has no worker: its last launch's worker has exited. A status
read (the run page polls one) must not take that exited worker for one that died under the job,
and a resume must wait for the call to end. The owner's own revision request that waits leaves
the job paused for the authorization and returns the saved request.
"""
import json
import subprocess
import sys
import threading
import unittest
import uuid
from unittest.mock import patch

import test_job_paused as paused
from nanolize import execution, job_debug
from nanolize.execution_backends import machine, process_identity
from nanolize.job_tools import contract, ledger, read_state

WAIT = 30  # seconds a step of these tests may take at most


def stopped_launch(directory):
    """Give the job the launch of a worker that has exited, as a job its worker held keeps it."""
    config = json.loads((directory / "config.json").read_text())
    generation = uuid.uuid4().hex
    owner = config["job_id"] + "-" + generation
    process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    identity = process_identity(process.pid)
    process.communicate(b"")
    lease = directory / "launches" / generation / "lease.json"
    execution._save(lease, {"schema_version": 1, "kind": "local", "owner": owner, **identity,
                            "children_path": str(lease.parent / "children.json"), "machine": machine()})
    execution._save(directory / "config.json", {**config, "launch_generation": generation, "launch_owner": owner})


class CallsByHandTests(paused.FrozenJob):
    def revision(self):
        return {"reason": "Observe the export", "checks": [{"name": "export-contract", "capabilities": ["core"],
                                                            "compare": "exit", "argv": [sys.executable, "-c", "pass"]}]}

    def test_a_status_read_during_a_slow_call_by_hand_never_takes_the_job_for_failed_nor_offers_a_resume(self):
        controller, job_id, directory = self.paused()
        stopped_launch(directory)
        self.assertEqual(controller.status(job_id)["actions"], ["cancel", "resume"])
        entered, release, results = threading.Event(), threading.Event(), []
        original = contract.save_contract

        def slow(*args, **kwargs):
            entered.set()
            release.wait(WAIT)
            return original(*args, **kwargs)

        def call():
            results.append(job_debug.call(directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True))
        with patch.object(contract, "save_contract", side_effect=slow):
            thread = threading.Thread(target=call)
            thread.start()
            try:
                self.assertTrue(entered.wait(WAIT))
                during = controller.status(job_id)
                with patch.object(controller, "_launch") as launch, self.assertRaisesRegex(RuntimeError, "by hand"):
                    controller.resume(job_id)  # a second writer
                launch.assert_not_called()
            finally:
                release.set()
                thread.join(WAIT)
        self.assertEqual((during["status"], during["actions"]), ("running", ["cancel"]), during)
        self.assertNotIn("error", during)
        self.assertEqual(results[0]["outcome"], "saved")
        after = controller.status(job_id)
        self.assertEqual((after["status"], after["actions"]), ("paused", ["cancel", "resume"]), after)
        messages = [event["message"] for event in after["events"]]
        self.assertNotIn("The execution worker stopped before final evidence was saved.", messages)
        self.assertEqual(messages[-2:], ["The owner is running job tools by hand.",
                                         "Manual tool calls ended; the job is held."])
        self.assertFalse(execution._holder_path(json.loads((directory / "config.json").read_text())).exists())

    def test_an_owners_revision_request_by_hand_that_waits_returns_the_request_and_leaves_the_job_waiting(self):
        controller, job_id, directory = self.paused()
        result = job_debug.call(directory, "request_revision", {"revision": self.revision(), "wait": True},
                                allow_execution=True)
        identity = result["request_id"]
        awaited = {"kind": "authorization", "id": identity}
        self.assertEqual(result, {"outcome": "requested", "request_id": identity, "owner_revision": "initial",
                                  "authorized": False, "awaiting": awaited})
        config = json.loads((directory / "config.json").read_text())
        state = read_state(config)
        line = state.history[-1]
        self.assertEqual((line["tool"], line["caller"], line["status"], line["outcome"]),
                         ("request_revision", "owner", "ok", "requested"))
        self.assertEqual(ledger.head(state.checkpoint["progress"])["awaiting"], awaited)  # sealed
        waiting = controller.status(job_id)
        self.assertEqual((waiting["status"], waiting["pause"], waiting["actions"]),
                         ("paused", {"reason": "awaiting_authorization", "awaiting": [identity]}, ["cancel"]), waiting)
        messages = [event["message"] for event in waiting["events"]]
        self.assertIn("The owner asked for a revision (" + identity + "); the job waits for its authorization.",
                      messages)
        self.assertFalse([message for message in messages if message.startswith("The controller asked")])
        granted = job_debug.authorize(directory, self.revision(), request_id=identity, allow_execution=True)
        self.assertIsNone(granted["awaiting"])
        self.assertEqual(controller.status(job_id)["actions"], ["cancel", "resume"])

    def test_a_call_by_hand_while_another_job_holds_the_repository_names_that_job(self):
        _, _, directory = self.paused()
        config = json.loads((directory / "config.json").read_text())
        other = {"job_id": "a" * 32, "job_dir": str(self.base / "other-job"), "active_lock": config["active_lock"]}
        with execution._lock(config["active_lock"]), execution._holding(other, "worker"), \
                patch.object(job_debug, "LOCK_WAIT", 0.1), \
                self.assertRaisesRegex(RuntimeError, "job " + "a" * 32 + "\\); hold it first or wait"):
            job_debug.call(directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)
        with execution._lock(config["active_lock"]), execution._holding(other, "owner"), \
                patch.object(job_debug, "LOCK_WAIT", 0.1), \
                self.assertRaisesRegex(RuntimeError, "The owner's call by hand on job " + "a" * 32):
            job_debug.call(directory, "save_contract", {"reason": "Diagnose"}, allow_execution=True)


if __name__ == "__main__":
    unittest.main()
