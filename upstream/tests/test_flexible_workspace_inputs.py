# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A read beside a running operation never sees an author workspace's control inputs half replaced.

contract.install_controls gives a workspace the contract in force: it removes the knowledge folder
and renames a new one into its place. An implementation workspace gets it before each of its author
calls (run_workspace_agents), which may run in the background while a controller round's context
(the workspaces section) or get_workspace_status reads the workspace's inputs, and a background
change of contract does the same to the job's own while get_knowledge reads it. Before, such a read
between the removal and the rename found the inputs changed (the workspace reported unusable) or
raised FileNotFoundError, which stopped the job. Now both sides hold the inputs lock
(contract.inputs_lock): the reader waits for the replacement and reads it whole.
"""
import json
import shutil
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_workspaces as base
from nanolize.job_tools import Context, contract, invoke, read_state, workspaces

PAUSE = 30  # seconds a paused replacement or a reader waits at most; a test never waits that long when it passes


class InputsRaceTests(base.NextJob, unittest.TestCase):
    create = base.WorkspaceTests.create
    workspace = base.WorkspaceTests.workspace

    def paused(self, authoring):
        """Start installing the contract in force into ``authoring`` in a thread that stops right after the
        knowledge folder was removed, before the new one is renamed into its place; returns the thread and
        the event that lets it go on."""
        removed, release, real = threading.Event(), threading.Event(), shutil.rmtree
        knowledge = Path(authoring) / ".nanolize-rewrite" / "knowledge"

        def rmtree(path, *args, **kwargs):
            real(path, *args, **kwargs)
            if Path(path) == knowledge:
                removed.set()
                release.wait(PAUSE)

        def install():
            ctx = Context(self.config, read_state(self.config), "owner")
            with patch.object(contract.shutil, "rmtree", rmtree):
                contract.install_controls(self.job_dir, ctx.read("plan.json"), authoring)
        thread = threading.Thread(target=install, daemon=True)
        thread.start()
        self.assertTrue(removed.wait(PAUSE))
        self.assertFalse((knowledge).exists())  # the window the readers used to fall into
        return thread, release

    def read_beside(self, read, thread, release):
        """``read()`` in a thread while the replacement is paused: it waits for the replacement, which then
        goes on; returns what it read."""
        found = {}
        reader = threading.Thread(target=lambda: found.update(value=read()), daemon=True)
        reader.start()
        reader.join(1.0)
        self.assertTrue(reader.is_alive(), "the read did not wait for the inputs being replaced: " + repr(found))
        release.set()
        thread.join(PAUSE)
        reader.join(PAUSE)
        self.assertFalse(reader.is_alive())
        return found["value"]

    def test_a_workspace_is_read_whole_while_a_call_installs_its_inputs_again(self):
        self.start(max_attempts=3)
        identity = self.create()
        authoring = self.workspace(identity) / "authoring"
        state = self.job_state()
        context = self.read_beside(lambda: workspaces.workspaces(state), *self.paused(authoring))
        self.assertEqual([(item["id"], item["usable"]) for item in context["items"]], [(identity, True)])
        status = self.read_beside(lambda: invoke(self.config, "get_workspace_status"), *self.paused(authoring))
        self.assertEqual([(item["id"], item["usable"], item["problem"]) for item in status["workspaces"]],
                         [(identity, True, None)])
        # Its inputs are those of the contract in force, as sealed: it still takes author calls.
        self.assertEqual(self.call("run_workspace_agents", requests=[{"workspace_id": identity}])["outcome"], "done")

    def test_the_jobs_own_knowledge_is_read_whole_while_a_change_of_contract_installs_it(self):
        self.start(max_attempts=3)
        found = self.read_beside(lambda: invoke(self.config, "get_knowledge", {"capability_id": "core"}),
                                 *self.paused(self.job_dir / "authoring"))
        self.assertNotEqual(found.get("outcome"), "blocked", found)
        self.assertTrue(found["matches"])
        # So does a controller round's workspace: its contract and the index of the knowledge.
        from nanolize.strategies import Step, controller
        later = self.base / "round-workspace"
        later.mkdir()
        thread, release = self.paused(self.job_dir / "authoring")
        context = self.read_beside(lambda: controller._workspace(read_state(self.config), later, Step("run_agent"), 1,
                                                                 100.0), thread, release)
        self.assertTrue((later / "contract.json").is_file())
        self.assertTrue((later / "knowledge" / "index.json").is_file())
        self.assertEqual(context["files"]["knowledge"], "knowledge/index.json")

    def unsealed_change(self):
        """A change of contract that replaced the author's contract and knowledge and was never sealed (a worker
        killed before the seal leaves it so: its folder of sealed bytes stays for reconcile). Returns the sealed
        bytes of the knowledge files."""
        control = self.job_dir / "authoring" / ".nanolize-rewrite"
        sealed = {path.name: path.read_bytes() for path in (control / "knowledge").iterdir()}
        with self.assertRaises(RuntimeError):
            with contract.changing(self.job_dir, "contract-99"):
                for name in sealed:
                    (control / "knowledge" / name).write_text("half a change\n")
                (control / "contract.json").write_text("{}\n")
                raise RuntimeError("killed before the seal")
        return sealed

    def reconciling(self):
        """Start contract.reconcile in a thread that stops right after it put back the first file of the author's
        knowledge, the others still the unsealed change's; returns the thread and the event that lets it go on."""
        restored, release, real = threading.Event(), threading.Event(), contract.records.write_bytes
        knowledge = self.job_dir / "authoring" / ".nanolize-rewrite" / "knowledge"

        def write_bytes(path, *args, **kwargs):
            real(path, *args, **kwargs)
            if Path(path).parent == knowledge and not restored.is_set():
                restored.set()
                release.wait(PAUSE)

        def undo():
            with patch.object(contract.records, "write_bytes", write_bytes):
                contract.reconcile(self.job_dir)
        thread = threading.Thread(target=undo, daemon=True)
        thread.start()
        self.assertTrue(restored.wait(PAUSE))
        return thread, release

    def test_the_inputs_a_change_of_contract_left_unsealed_are_read_whole_while_reconcile_puts_them_back(self):
        # Decision 76 (round-2 review): reconcile, which every change of contract calls first, puts the sealed bytes
        # back one file after another. Without the inputs lock a read beside it found the knowledge half restored:
        # get_knowledge refused it (a file whose digest did not match) and a round's workspace raised on it.
        self.start(max_attempts=3)
        knowledge = self.job_dir / "authoring" / ".nanolize-rewrite" / "knowledge"
        sealed = self.unsealed_change()
        found = self.read_beside(lambda: invoke(self.config, "get_knowledge", {"capability_id": "core"}),
                                 *self.reconciling())
        self.assertNotEqual(found.get("outcome"), "blocked", found)
        self.assertTrue(found["matches"])
        self.assertEqual({path.name: path.read_bytes() for path in knowledge.iterdir()}, sealed)
        from nanolize.strategies import Step, controller
        self.unsealed_change()
        later = self.base / "round-workspace"
        later.mkdir()
        context = self.read_beside(lambda: controller._workspace(read_state(self.config), later, Step("run_agent"), 1,
                                                                 100.0), *self.reconciling())
        self.assertEqual(json.loads((later / "knowledge" / "index.json").read_text())["package_index"],
                         json.loads(sealed["index.json"]))
        self.assertEqual(context["files"]["knowledge"], "knowledge/index.json")


if __name__ == "__main__":
    unittest.main()
