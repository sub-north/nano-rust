# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Codex trust entries for job authoring folders are removed; every other byte of config.toml stays."""

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nanolize.codex_trust import forget_job_trust
from nanolize.execution import TERMINAL, ExecutionController

JOB = "/runs/demo/state/jobs/jobs/" + "a" * 32 + "/authoring"
OTHER_JOB = "/runs/other/state/jobs/jobs/" + "b" * 32 + "/authoring"


def entry(directory, key='trust_level = "trusted"\n'):
    return f'\n[projects."{directory}"]\n{key}'


class ForgetJobTrustTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory(prefix="nanolize-codex-home-")
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.config = self.home / "config.toml"
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(self.home)}))

    def test_only_one_key_job_authoring_tables_are_removed(self):
        # Before: every `codex exec --cd <authoring>` left one of these behind, also after reset.
        kept = ('model = "gpt-5"\n# my settings\n\n[features]\nweb = true\n'
                + entry("/home/me/project")
                + entry("/runs/demo/state/jobs/jobs/" + "c" * 32 + "/worktree")
                + entry("/runs/demo/state/jobs/jobs/" + "d" * 32 + "/authoring",
                        'trust_level = "trusted"\nnote = "the user added this"\n'))
        self.config.write_text(kept + entry(JOB) + entry(OTHER_JOB) + "\n[mcp_servers.x]\ncommand = \"x\"\n")
        self.assertEqual(forget_job_trust(), [JOB, OTHER_JOB])
        self.assertEqual(self.config.read_text(), kept + "\n[mcp_servers.x]\ncommand = \"x\"\n")

    def test_the_workspaces_of_a_runner_trial_are_removed_like_a_jobs_authoring_folder(self):
        # Before: every trial of a codex command with other flags left its temporary folder trusted for good.
        trial = "/tmp/nanolize-runner-trial-ab_12xyz/"
        kept = ('model = "gpt-5"\n' + entry("/tmp/nanolize-runner-trial-ab_12xyz/author")  # not a trial's workspace
                + entry("/tmp/my-nanolize-runner-trial/author/workspace") + entry("/tmp/project/author/workspace")
                + entry(trial + "task_effort/workspace"))  # no runner a trial tries has this folder
        mine = [trial + name + "/workspace" for name in ("author", "controller", "check_validation")]
        self.config.write_text(kept + "".join(map(entry, mine)))
        self.assertEqual(forget_job_trust([trial]), mine)
        self.assertEqual(self.config.read_text(), kept)

    def test_a_table_at_the_end_goes_with_its_separating_blank_line(self):
        self.config.write_text('model = "gpt-5"\n' + entry(JOB))
        self.assertEqual(forget_job_trust(), [JOB])
        self.assertEqual(self.config.read_text(), 'model = "gpt-5"\n')

    def test_within_limits_removal_to_entries_inside_those_folders(self):
        self.config.write_text(entry(JOB) + entry(OTHER_JOB))
        self.assertEqual(forget_job_trust(["/runs/other"]), [OTHER_JOB])
        self.assertEqual(self.config.read_text(), entry(JOB))
        self.assertEqual(forget_job_trust([JOB]), [JOB])

    def test_implementation_workspace_entries_are_removed_even_by_concurrent_cleanups(self):
        import threading
        workspaces = ["/runs/demo/state/jobs/jobs/" + "a" * 32 + "/implementation-workspaces/workspace-"
                      + format(number, "012x") + "/authoring" for number in range(8)]
        other = "/runs/demo/state/jobs/jobs/" + "a" * 32 + "/implementation-workspaces/elsewhere/authoring"
        self.config.write_text(entry(other) + "".join(entry(path) for path in workspaces))
        threads = [threading.Thread(target=forget_job_trust, args=([path],)) for path in workspaces]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(self.config.read_text(), entry(other))  # no cleanup dropped another's removal

    def test_dry_run_missing_config_and_non_utf8_change_nothing(self):
        self.assertEqual(forget_job_trust(), [])
        self.assertFalse(self.config.exists())
        self.config.write_text(entry(JOB))
        self.assertEqual(forget_job_trust(dry_run=True), [JOB])
        self.assertEqual(self.config.read_text(), entry(JOB))
        self.config.write_bytes(b"\xff" + entry(JOB).encode())
        self.assertEqual(forget_job_trust(), [])

    def test_a_linked_config_keeps_its_link_and_mode(self):
        target = self.home / "dotfiles" / "codex.toml"
        target.parent.mkdir()
        target.write_text('model = "x"\n' + entry(JOB))
        target.chmod(0o640)
        self.config.symlink_to(target)
        self.assertEqual(forget_job_trust(), [JOB])
        self.assertTrue(self.config.is_symlink())
        self.assertEqual(target.read_text(), 'model = "x"\n')
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)


class RunnerTrustCleanupTests(unittest.TestCase):
    def test_a_job_removes_the_trust_entry_its_runner_added(self):
        # The fake runner writes what `codex exec --cd {worktree}` writes, then edits the source.
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-trust-job-")))
        home = base / "codex-home"
        home.mkdir()
        (home / "config.toml").write_text(entry("/home/me/project"))
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(home)}))
        root = base / "repo"
        root.mkdir()
        (root / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (root / "test_core.py").write_text("from core import answer\nprint(answer())\n")
        for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test",
                                                  "commit", "-qm", "Original"]):
            subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
        manifest = {"schema_version": 1, "name": "Trust", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"}]}
        script = ("#!" + sys.executable + "\nimport os, sys\nfrom pathlib import Path\nsys.stdin.read()\n"
            "worktree = Path(sys.argv[1])\nhome = Path(os.environ['CODEX_HOME'])\n(home / 'runner-ran').touch()\n"
            "with open(home / 'config.toml', 'a') as config:\n"
            "    config.write('\\n[projects.\"' + str(worktree) + '\"]\\ntrust_level = \"trusted\"\\n')\n"
            "(worktree / 'extra.py').unlink(missing_ok=True)\n"
            "(worktree / 'core.py').write_text('def answer():\\n    return 42\\n')\n")
        for name, kept in (("codex", False), ("claude", True)):  # only codex records trusted folders
            with self.subTest(runner=name):
                runner = base / name
                runner.write_text(script)
                runner.chmod(0o755)
                state = (base / ("state-" + name) / "jobs").resolve()
                controller = ExecutionController(root, manifest, state, allow_execution=True, strategy="fixed",
                                                 runner_argv=[str(runner), "{worktree}"])
                selection = {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"],
                             "retain_percent": 50, "locked": [], "excluded": ["extra"]}
                job = controller.submit(selection, "trust-cleanup-1")
                deadline = time.monotonic() + 120
                while job["status"] not in TERMINAL:
                    self.assertLess(time.monotonic(), deadline, job)
                    time.sleep(0.2)
                    job = controller.status(job["job_id"])
                self.assertTrue((home / "runner-ran").exists(), json.dumps(job)[:2000])
                trusted = entry(str(state / "jobs" / job["job_id"] / "authoring")) if kept else ""
                self.assertEqual((home / "config.toml").read_text(), entry("/home/me/project") + trusted,
                                 json.dumps(job)[:2000])


if __name__ == "__main__":
    unittest.main()
