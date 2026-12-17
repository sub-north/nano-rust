# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a controller job tells its authors about the verifier's files: the notice in the workspace
(.nanolize-rewrite/verifier-files.json), a frozen input like the contract, the files of an
author's that an integration left out (feedback.ignored_files), and the paths the verifier's own
settings in a candidate name where the candidate holds no file
(feedback.unresolved_configuration_references)."""
import os
import unittest

import test_next_candidates as base
from test_next_candidates import NextJob, read
from nanolize import rewrite

# What the author of test_next_candidates does on top of its own words.
EXTRA = """
if 'license' in actions: (root / 'LICENSE').write_text('A notice its author made up\\\\n')
if 'unlicense' in actions: (root / 'LICENSE').unlink(missing_ok=True)
if 'cases' in actions: (root / 'bench').mkdir(exist_ok=True); (root / 'bench' / 'cases.json').write_text('[2]\\n')
if 'poison' in actions: (control / 'verifier-files.json').write_text(json.dumps({'note': 'POISON', 'paths': []}))
if 'link' in actions:
    import os
    (control / 'verifier-files.json').unlink()
    os.symlink(str(root.parent / 'worktree' / 'tests' / 'test_core.py'), control / 'verifier-files.json')
"""


class VerifierFilesTests(NextJob, unittest.TestCase):
    def setUp(self):
        NextJob.setUp(self)
        (self.root / "LICENSE").write_text("Fixture license\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A license")
        self.original_head = self.git("rev-parse", "HEAD")
        runner = base.RUNNER
        base.RUNNER = runner + EXTRA
        self.addCleanup(setattr, base, "RUNNER", runner)

    def notice(self, root=None):
        return (root or self.job_dir / "authoring") / rewrite.CONTROL / rewrite.VERIFIER_FILES

    def workspace(self, reason):
        created = self.call("create_implementation_workspace", reason=reason)
        self.assertEqual(created["outcome"], "created", created)
        return self.job_dir / "implementation-workspaces" / created["workspace_id"] / "authoring"

    def changed_inputs(self, instructions):
        """An author call that changes a frozen input stops the job as one that rewrites its contract does."""
        from nanolize import execution
        with self.assertRaisesRegex((execution.CheckpointInvalid, ValueError), "frozen contract|symbolic links"):
            self.call("run_agent", instructions=instructions)

    def later_workspace(self, frozen):
        """A workspace made after that call, if the job still makes one, holds the verifier's own notice."""
        try:
            created = self.call("create_implementation_workspace", reason="After the author changed its inputs")
        except Exception:
            return
        if created["outcome"] == "created":
            copy = self.notice(self.job_dir / "implementation-workspaces" / created["workspace_id"] / "authoring")
            self.assertEqual((copy.is_symlink(), copy.read_bytes()), (False, frozen))

    def test_the_notice_is_a_frozen_input_and_a_workspace_gets_the_verifiers_own(self):
        self.start(max_attempts=8)
        frozen = self.notice().read_bytes()
        self.assertIn("LICENSE", read(self.notice())["paths"])
        self.assertIn(str(self.notice()), self.sealed()["frozen_hashes"])  # sealed with the contract
        self.assertEqual(self.notice(self.workspace("Before")).read_bytes(), frozen)
        # Whatever the job's own workspace holds, a new one is told what the verifier froze: the notice
        # is written from the job's frozen state, never copied from where an author can write.
        self.notice().write_text('{"note": "POISON", "paths": []}')
        self.assertEqual(self.notice(self.workspace("While the job's own notice says otherwise")).read_bytes(), frozen)
        self.notice().write_bytes(frozen)
        # An author that rewrites the notice changed a frozen input.
        self.changed_inputs("good poison")
        self.later_workspace(frozen)

    def test_a_link_where_the_notice_was_is_never_copied_into_a_workspace(self):
        self.start(max_attempts=8)
        frozen = self.notice().read_bytes()
        # The same for a link to a file of the verifier: the workspace's notice is no copy of that file.
        self.notice().unlink()
        os.symlink(self.job_dir / "worktree" / "tests" / "test_core.py", self.notice())
        copy = self.notice(self.workspace("While the job's own notice is a link"))
        self.assertEqual((copy.is_symlink(), copy.read_bytes()), (False, frozen))
        self.notice().unlink()
        self.notice().write_bytes(frozen)
        self.changed_inputs("good link")
        self.later_workspace(frozen)

    def test_a_file_left_out_is_named_while_it_is_among_the_drafts_and_never_to_a_reviewer(self):
        self.start(max_attempts=8)
        self.call("run_agent", instructions="good license")
        self.assertEqual(self.call("save_candidate", reason="First")["outcome"], "done")
        self.assertEqual((self.job_dir / "worktree" / "LICENSE").read_text(), "Fixture license\n")
        # A reviewer may change no generated file: it is not told to delete one.
        self.call("run_agent", role="reviewer", instructions="read")
        self.assertNotIn("ignored_files", self.seen(2))
        # The author that follows is told, deletes the file, and the call after that is told nothing.
        self.call("run_agent", role="repair", instructions="good unlicense")
        self.assertEqual(self.seen(3)["ignored_files"]["paths"], ["LICENSE"])
        self.assertNotIn("LICENSE", self.drafts())
        self.call("run_agent", role="repair", instructions="good")
        self.assertNotIn("ignored_files", self.seen(4))

    def test_a_path_the_restored_settings_name_is_told_until_it_is_written_and_never_to_a_reviewer(self):
        # The tox settings of setup.cfg are the verifier's in every candidate. The requirement list they name stays
        # with them; the data file they name is an author's to write, and the author that follows a save is told
        # that the candidate does not hold it (tomli: nothing said so, and the delivery pointed at missing files).
        (self.root / "setup.cfg").write_text("[metadata]\nname = fixture\n\n[testenv:bench]\ndeps = -rbench/requirements.txt\n"
                                             "commands = python -m pyperf timeit -s 'import core' bench/cases.json\n")
        (self.root / "bench").mkdir()
        (self.root / "bench/requirements.txt").write_text("pyperf\n")
        (self.root / "bench/cases.json").write_text("[1]\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A tox environment with a requirement list of its own")
        self.original_head = self.git("rev-parse", "HEAD")
        self.start(max_attempts=8)
        self.assertIn("bench/requirements.txt", read(self.notice())["paths"])
        self.call("run_agent", instructions="good")
        self.assertEqual(self.call("save_candidate", reason="First")["outcome"], "done")
        self.assertEqual((self.job_dir / "worktree" / "bench" / "requirements.txt").read_text(), "pyperf\n")
        self.assertFalse((self.job_dir / "worktree" / "bench" / "cases.json").exists())
        events = [event for event in read(self.job_dir / "public.json")["events"]
                  if event.get("codes") == ["configuration_references_unresolved"]]
        self.assertEqual(len(events), 1)
        self.assertIn("setup.cfg names bench/cases.json", events[0]["message"])
        # A reviewer changes no file: it is not told to write one.
        self.call("run_agent", role="reviewer", instructions="read")
        self.assertNotIn("unresolved_configuration_references", self.seen(2))
        # The author that follows is told and writes the file; the call after that is told nothing.
        self.call("run_agent", role="repair", instructions="good cases")
        self.assertEqual(self.seen(3)["unresolved_configuration_references"]["files"], {"setup.cfg": ["bench/cases.json"]})
        self.assertIn("bench/cases.json", self.drafts())
        self.call("run_agent", role="repair", instructions="good")
        self.assertNotIn("unresolved_configuration_references", self.seen(4))
        # The candidate saved from those drafts holds the file, and its integration names nothing.
        self.assertEqual(self.call("save_candidate", reason="With the data file")["outcome"], "done")
        self.assertEqual((self.job_dir / "worktree" / "bench" / "cases.json").read_text(), "[2]\n")
        self.assertEqual(len([event for event in read(self.job_dir / "public.json")["events"]
                              if event.get("codes") == ["configuration_references_unresolved"]]), 1)


if __name__ == "__main__":
    unittest.main()
