# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""With which repository nanolize runs Git on a tree (repository.run_git).

Code under test writes the tree it runs in, the tree's ``.git`` entry too, and Git reads a
repository's settings before it does anything else: a setting can name a program Git starts,
or another working tree to read and write. Each scene here lets that code make the tree's
repository its own, with such settings, and then has the verifier do what it does after a
check: read the tree's state, commit it, reset it, design tests in it, check an installation,
look at the author's repository. The program must not have run, nothing may have been written
where the settings point, and the answer must be the one an untouched tree gives.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from nanolize import (execution, failure_digest, git_view, leaf_test_design, pair, repository, rewrite, verification,
                      workflow)
from nanolize.job_tools import deliver
from nanolize.repository import git_directory, run_git


@unittest.skipUnless(shutil.which("git"), "no git on this machine")
class Scene(unittest.TestCase):
    """An owner's checkout with one commit, and a job on it: its directory with its record, and
    its worktree on its own branch, as a job makes them."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.owner = self.top / "checkout"
        self.owner.mkdir()
        self.git(self.owner, "init", "--quiet", "--initial-branch=main")
        (self.owner / "core.py").write_text("VALUE = 1\n")
        self.git(self.owner, "add", "-A")
        self.git(self.owner, "commit", "--quiet", "-m", "original")
        self.head = self.git(self.owner, "rev-parse", "HEAD")
        self.job = self.top / "state" / "jobs" / "job-1"
        self.job.mkdir(parents=True)
        self.config = {"root": str(self.owner), "job_dir": str(self.job), "branch": "nanolize/job-1"}
        (self.job / "config.json").write_text(json.dumps(self.config))
        self.tree = self.job / "worktree"
        self.git(self.owner, "worktree", "add", "--quiet", "-b", self.config["branch"], str(self.tree), self.head)
        # What a repository of the code's own would have Git do: start this program, and work elsewhere.
        self.ran, self.elsewhere = self.top / "ran-outside", self.top / "elsewhere"
        self.elsewhere.mkdir()
        self.program = self.top / "program"
        self.program.write_text("#!/bin/sh\ntouch %s\ncat\n" % self.ran)
        self.program.chmod(0o755)

    def git(self, where, *arguments):
        done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                               "-C", str(where), *arguments], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def settings(self):
        return ('[filter "own"]\n\tclean = %s\n\tsmudge = %s\n[core]\n\tworktree = %s\n[diff]\n\texternal = %s\n'
                % (self.program, self.program, self.elsewhere, self.program))

    def own_repository(self, tree):
        """What code under test can do to the tree it runs in: its ``.git`` becomes a repository of
        its own whose settings filter every file through the program and work elsewhere."""
        entry = tree / ".git"
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        self.git(tree, "init", "--quiet")
        with (tree / ".git" / "config").open("a") as stream:
            stream.write(self.settings())
        (tree / ".gitattributes").write_text("* filter=own\n")

    def untouched(self):
        self.assertFalse(self.ran.exists(), "Git ran a program the tree's own repository named")
        self.assertEqual(list(self.elsewhere.iterdir()), [], "Git worked where the tree's own repository pointed")


class JobTreeTests(Scene):
    def test_a_jobs_worktree_is_run_with_the_git_directory_its_repository_names(self):
        self.assertEqual(git_directory(self.tree), self.owner / ".git" / "worktrees" / "worktree")
        self.assertEqual(execution._text_git(self.tree, "symbolic-ref", "--short", "HEAD"), self.config["branch"])
        self.assertEqual(execution._text_git(self.tree, "rev-parse", "--show-toplevel"), str(self.tree))
        self.assertEqual(execution._text_git(self.tree, "rev-parse", "--git-path", "index.lock"),
                         str(self.owner / ".git" / "worktrees" / "worktree" / "index.lock"))

    def test_the_owners_checkout_and_a_tree_no_repository_lists_are_run_as_before(self):
        self.assertIsNone(git_directory(self.owner))
        authoring = self.job / "authoring"
        authoring.mkdir()
        self.assertIsNone(git_directory(authoring))  # of the job, but no worktree of its repository
        rewrite.init_authoring_repository(authoring)
        self.assertTrue((authoring / ".git" / "HEAD").is_file())
        self.assertEqual(run_git(self.owner, "rev-parse", "HEAD").stdout.decode().strip(), self.head)

    def test_a_directory_of_a_jobs_worktree_is_run_with_the_worktrees_git_directory(self):
        # A project that is a directory of a larger repository: Git is run in that directory of the job's
        # worktree, also where the path to it leads through a link.
        project = self.tree / "packages" / "demo"
        project.mkdir(parents=True)
        (project / "module.py").write_text("VALUE = 2\n")
        (self.top / "link").symlink_to(self.job)
        asked = (project, self.top / "link" / "worktree" / "packages" / "demo")
        named = self.owner / ".git" / "worktrees" / "worktree"
        for directory in asked:
            self.assertEqual((git_directory(directory), repository.git_worktree(directory)), (named, self.tree))
        # What the worktree's code makes inside it counts for nothing: a repository beside the directory that
        # lists the directory, and that the directory's own ``.git`` entry names.
        beside = repository.repository_beside(project)
        self.git(self.tree, "init", "--quiet", "--bare", str(beside))
        with (beside / "config").open("a") as stream:
            stream.write(self.settings())
        (beside / "worktrees" / "demo").mkdir(parents=True)
        (beside / "worktrees" / "demo" / "gitdir").write_text(str(project / ".git") + "\n")
        (beside / "worktrees" / "demo" / "commondir").write_text("../..\n")
        (project / ".git").write_text("gitdir: " + str(beside / "worktrees" / "demo") + "\n")
        (project / ".gitattributes").write_text("* filter=own\n")
        self.assertEqual(repository._shared_directory(project), beside)
        for directory in asked:
            self.assertEqual(git_directory(directory), named)
            self.assertEqual(run_git(directory, "add", "--all").returncode, 0)
        self.untouched()
        # Nor does a link in place of the directory lead to another repository.
        shutil.rmtree(project)
        project.symlink_to(self.owner)
        self.assertEqual((git_directory(project), repository.git_worktree(project)), (named, self.tree))

    def test_a_repository_among_the_files_of_a_checkout_is_never_the_one_git_finds(self):
        # What a clone can bring as plain files: a directory that is a repository itself (no ``.git``), whose
        # settings start a program. Git takes it for the repository of every directory in it, and of itself.
        for brought, tree in ((self.owner / "packages", self.owner / "packages" / "demo"),
                              (self.owner / "alone", self.owner / "alone")):
            tree.mkdir(parents=True)
            self.git(self.owner, "init", "--quiet", "--bare", str(brought))
            with (brought / "config").open("a") as stream:
                stream.write(self.settings())
            with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
                run_git(tree, "status")
        # And one that only points at such a repository, as the Git directory of a worktree does.
        (self.owner / "pointer").mkdir()
        (self.owner / "pointer" / "HEAD").write_text("ref: refs/heads/main\n")
        (self.owner / "pointer" / "commondir").write_text("../alone\n")
        with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
            run_git(self.owner / "pointer", "status")
        self.untouched()
        self.assertEqual(run_git(self.owner, "rev-parse", "HEAD").stdout.decode().strip(), self.head)
        # A directory that only has some of those names is none to Git, and Git is run in it as before.
        (self.owner / "data" / "objects").mkdir(parents=True)
        (self.owner / "data" / "HEAD").write_text("ref: refs/heads/main\n")
        self.assertEqual(run_git(self.owner / "data", "rev-parse", "--show-prefix").stdout.decode().strip(), "data/")

    def test_a_repository_the_tree_makes_of_itself_is_not_read_when_its_state_is_read_or_committed(self):
        (self.tree / "new.py").write_text("NEW = 1\n")
        before = execution._candidate_tree(self.tree)
        self.own_repository(self.tree)
        after = execution._candidate_tree(self.tree)
        self.untouched()
        self.assertEqual(after["head"], self.head)
        self.assertEqual(sorted(set(after["files"]) - set(before["files"])), [".gitattributes"])
        execution._commit(self.tree)
        self.untouched()
        # The commit is on the job's branch in the owner's repository, and holds the files as they are.
        self.assertEqual(self.git(self.owner, "rev-parse", self.config["branch"] + "~1"), self.head)
        self.assertEqual(self.git(self.owner, "show", self.config["branch"] + ":new.py"), "NEW = 1")
        self.assertEqual(self.git(self.owner, "ls-tree", "-r", "--name-only", self.config["branch"]).split(),
                         [".gitattributes", "core.py", "new.py"])

    def test_what_a_copy_of_the_tree_tracks_is_asked_of_the_tree_by_a_git_that_fetches_nothing(self):
        self.own_repository(self.tree)  # left by a check that ran in the tree: every copy of it comes with this
        told = []

        def each(copy, check):
            told.append(verification._BATCH.tracked[str(copy)])
            return {"name": check["name"], "status": "passed"}
        with mock.patch.object(repository, "run_git", wraps=run_git) as git:
            verification._in_copies(self.tree, [{"name": "one"}], 1, each=each)
        self.assertEqual(told, [{"core.py"}])
        self.assertEqual({(call.args[0], call.kwargs.get("fetches")) for call in git.call_args_list}, {(self.tree, False)})

    def test_a_reset_of_the_jobs_worktree_writes_the_tree_and_nowhere_else(self):
        self.own_repository(self.tree)
        (self.tree / "core.py").write_text("VALUE = 2\n")
        done = execution._git(self.tree, "reset", "--quiet", "--hard", self.head)
        self.assertEqual(done.returncode, 0)
        self.untouched()
        self.assertEqual((self.tree / "core.py").read_text(), "VALUE = 1\n")

    def test_a_link_or_a_pointer_in_place_of_the_trees_git_entry_is_not_followed(self):
        other = self.top / "other"
        other.mkdir()
        self.git(other, "init", "--quiet")
        with (other / ".git" / "config").open("a") as stream:
            stream.write(self.settings())
        for entry in ("link", "pointer"):
            with self.subTest(entry=entry):
                (self.tree / ".git").unlink()
                if entry == "link":
                    (self.tree / ".git").symlink_to(other / ".git")
                else:
                    (self.tree / ".git").write_text("gitdir: %s\n" % (other / ".git"))
                (self.tree / ".gitattributes").write_text("* filter=own\n")
                self.assertEqual(git_directory(self.tree), self.owner / ".git" / "worktrees" / "worktree")
                self.assertEqual(execution._candidate_tree(self.tree)["head"], self.head)
                self.untouched()

    def test_the_trees_of_a_repair_three_levels_into_the_job_are_found_the_same_way(self):
        attempt = self.job / "attempts" / "1" / "worktree"
        attempt.parent.mkdir(parents=True)
        # Added from the job's worktree, as a repair clones its candidate.
        execution._git(self.tree, "worktree", "add", "--quiet", "-b", "nanolize/job-1-1", str(attempt), self.head)
        self.assertEqual(git_directory(attempt).parent, self.owner / ".git" / "worktrees")
        self.own_repository(attempt)
        self.assertEqual(execution._candidate_tree(attempt)["head"], self.head)
        self.untouched()

    def test_a_record_that_names_another_directory_is_no_record_of_the_trees_job(self):
        elsewhere = self.top / "plain"
        (elsewhere / "worktree").mkdir(parents=True)
        (elsewhere / "config.json").write_text(json.dumps(self.config))  # the job's record, copied to another place
        self.assertIsNone(repository._job_repository(elsewhere / "worktree"))
        (elsewhere / "config.json").write_text("not a record")
        self.assertIsNone(repository._job_repository(elsewhere / "worktree"))
        self.assertEqual(repository._job_repository(self.tree), self.owner / ".git")

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "the superuser reads every file")
    def test_a_record_that_is_there_and_cannot_be_read_is_an_error_and_never_gits_own_discovery(self):
        record = self.job / "config.json"
        record.chmod(0)
        self.addCleanup(record.chmod, 0o600)
        repository._RECORDS.clear()
        with self.assertRaises(OSError):
            git_directory(self.tree)
        with self.assertRaises(OSError):
            run_git(self.tree, "rev-parse", "HEAD")
        record.chmod(0o600)
        self.assertEqual(git_directory(self.tree), self.owner / ".git" / "worktrees" / "worktree")  # and nothing was remembered

    def test_a_job_on_a_checkout_that_is_itself_a_worktree_asks_the_repository_that_holds_the_list(self):
        second = self.top / "second-checkout"
        self.git(self.owner, "worktree", "add", "--quiet", "-b", "feature", str(second), self.head)
        job = self.top / "state" / "jobs" / "job-2"
        job.mkdir()
        (job / "config.json").write_text(json.dumps({"root": str(second), "job_dir": str(job)}))
        tree = job / "worktree"
        self.git(second, "worktree", "add", "--quiet", "-b", "nanolize/job-2", str(tree), self.head)
        self.assertEqual(git_directory(tree), self.owner / ".git" / "worktrees" / "worktree1")
        self.own_repository(tree)
        self.assertEqual(execution._candidate_tree(tree)["head"], self.head)
        self.untouched()


class DesignerTreeTests(Scene):
    def test_a_tree_tests_are_designed_in_keeps_its_repository_beside_it(self):
        (self.job / "design").mkdir()
        tree = leaf_test_design._private_repository(self.tree, self.head, self.job / "design" / "tree")
        store = self.job / "design" / "tree.git"
        self.assertTrue((tree / ".git").is_file())
        self.assertEqual(git_directory(tree), store / "worktrees" / "tree")
        self.assertEqual(repository.collect_snapshot(tree)["git_head"], self.head)
        # A designed test's code makes the tree's repository its own; the next commit does not read it.
        self.own_repository(tree)
        made = leaf_test_design.commit_tests(tree, [{"path": "tests/test_designed.py", "content": "def test_it():\n    pass\n"}])
        self.untouched()
        self.assertEqual(self.git(store, "rev-parse", made + "~1"), self.head)
        self.assertEqual(self.git(store, "show", made + ":tests/test_designed.py"), "def test_it():\n    pass")
        # Back at the base for the next round, and published from the repository beside the tree.
        self.assertEqual(leaf_test_design._commit(tree, self.head, []), self.head)
        self.assertFalse((tree / "tests" / "test_designed.py").exists())
        self.untouched()
        leaf_test_design._git(tree, "update-ref", "refs/heads/result", made)
        leaf_test_design._git(self.owner, "fetch", "--quiet", "--no-tags", str(repository.repository_beside(tree)),
                              "refs/heads/result:refs/heads/nanolize/contracts-1")
        self.assertEqual(self.git(self.owner, "rev-parse", "nanolize/contracts-1"), made)

    def test_a_repository_beside_a_directory_of_a_checkout_is_asked_only_where_the_directory_names_it(self):
        # What a clone can bring: a repository committed beside a directory of the checkout, which lists the
        # directory as its worktree by a path that holds wherever the clone lies, and whose settings start a program.
        project = self.owner / "packages" / "demo"
        project.mkdir(parents=True)
        brought = repository.repository_beside(project)
        self.git(self.owner, "init", "--quiet", "--bare", str(brought))
        with (brought / "config").open("a") as stream:
            stream.write(self.settings())
        (brought / "worktrees" / "demo").mkdir(parents=True)
        (brought / "worktrees" / "demo" / "gitdir").write_text("../../../demo/.git\n")
        for started in (lambda: git_directory(project), lambda: run_git(project, "status")):
            with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
                started()
        self.untouched()
        # A tree nanolize makes inside a checkout names the repository it keeps beside it, and is run with it
        # until the tree's code makes that entry its own: then with none, and not with the one Git would find.
        tree = leaf_test_design._private_repository(self.owner, self.head, self.owner / "tree")
        self.assertEqual(git_directory(tree), self.owner / "tree.git" / "worktrees" / "tree")
        self.own_repository(tree)
        with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
            run_git(tree, "status")
        self.assertEqual(repository.git_worktree(tree), tree)  # where the tree lies is still said: a check runs there
        (tree / "out").symlink_to(self.owner)  # and as it was asked for: Git is refused past a link in it too
        with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
            run_git(repository.git_worktree(tree / "out"), "status")
        self.untouched()

    def test_a_directory_without_a_git_entry_is_never_the_repository_git_is_told_to_copy_from(self):
        # What a clone can bring beside a directory of the checkout: a repository that lists nothing. Told to fetch
        # or clone from the directory, Git would take that one (``<directory>.git``) for the directory's repository.
        project = self.owner / "packages" / "demo"
        project.mkdir(parents=True)
        (project / "module.py").write_text("VALUE = 2\n")
        self.git(self.owner, "clone", "--quiet", "--bare", str(self.owner), str(repository.repository_beside(project)))
        with self.assertRaisesRegex(RuntimeError, "has no .git entry"):
            pair.clone(project, self.head, self.top / "state")
        # A tree tests are designed in is fetched from the checkout the directory lies in.
        leaf_test_design._private_repository(project, self.head, self.top / "tree")
        self.assertTrue((self.top / "tree.git" / "FETCH_HEAD").read_text().rstrip().endswith(str(self.owner)))
        copy, _, head = workflow._installation_copy(project, self.top)  # copied as files, with no repository
        self.assertEqual((head, (copy / "module.py").read_text()), (None, "VALUE = 2\n"))
        # The owner's checkout is named by itself; a job's worktree by the Git directory its repository names,
        # also once the tree's code has made the tree's ``.git`` entry its own.
        self.assertEqual(repository.git_source(self.owner), self.owner)
        named = git_directory(self.tree)
        self.own_repository(self.tree)
        self.assertEqual(repository.git_source(self.tree), named)

    def test_a_directory_of_a_design_tree_is_run_with_the_repository_beside_the_tree(self):
        package = self.owner / "packages" / "demo"
        package.mkdir(parents=True)
        (package / "module.py").write_text("VALUE = 2\n")
        self.git(self.owner, "add", "-A")
        self.git(self.owner, "commit", "--quiet", "-m", "a package")
        head = self.git(self.owner, "rev-parse", "HEAD")
        tree = leaf_test_design._private_repository(package, head, self.top / "tree")
        self.assertEqual(tree, self.top / "tree" / "packages" / "demo")
        named = self.top / "tree.git" / "worktrees" / "tree"
        self.assertEqual((git_directory(tree), repository.git_worktree(tree)), (named, self.top / "tree"))
        self.assertTrue(repository.made_by_nanolize(tree))
        self.own_repository(self.top / "tree")
        self.assertEqual(repository.collect_snapshot(tree)["git_head"], head)
        self.untouched()
        # Under a name nanolize does not know its trees by, the directory would be run with whatever the tree's
        # code makes of the tree's ``.git`` entry: no such tree is handed out.
        with self.assertRaisesRegex(RuntimeError, "A tree named candidate"):
            leaf_test_design._private_repository(package, head, self.top / "candidate")

    def test_a_repository_a_checkout_brings_beside_a_directory_above_the_project_is_never_asked(self):
        # Under the names a design tree has had, at any branch and at the one nanolize makes its own with.
        for name, branch in (("tree", "main"), ("original", repository.OWN_BRANCH)):
            (self.owner / name / "demo").mkdir(parents=True)
            brought = repository.repository_beside(self.owner / name)
            self.git(self.owner, "init", "--quiet", "--bare", "--initial-branch=" + branch, str(brought))
            with (brought / "config").open("a") as stream:
                stream.write(self.settings())
            (brought / "worktrees" / name).mkdir(parents=True)
            (brought / "worktrees" / name / "gitdir").write_text("../../../" + name + "/.git\n")
        # One that is not of nanolize's making is passed over, and Git finds the checkout's own repository.
        project = self.owner / "tree" / "demo"
        self.assertFalse(repository.made_by_nanolize(project))
        self.assertEqual(run_git(project, "rev-parse", "--show-prefix").stdout.decode().strip(), "tree/demo/")
        # One that says it is lists a directory that does not name it: no Git is run below that directory.
        with self.assertRaisesRegex(RuntimeError, "Git is not run in"):
            run_git(self.owner / "original" / "demo", "status")
        self.untouched()

    def test_a_check_in_such_a_tree_is_shown_the_repository_beside_it_and_only_while_the_tree_says_so(self):
        (self.job / "design").mkdir()
        tree = leaf_test_design._private_repository(self.owner, self.head, self.job / "design" / "tree")
        store = self.job / "design" / "tree.git"
        hidden = [self.top / "state", self.owner]
        self.assertEqual(git_view.binds(tree, [self.owner], hidden, hidden), ([(store, store)], []))
        self.own_repository(tree)
        self.assertEqual(git_view.binds(tree, [self.owner], hidden, hidden), ([], []))


class ExportTests(Scene):
    def test_what_a_committed_export_tracks_is_read_when_it_is_committed_and_not_asked_of_git_again(self):
        export = self.top / "export"
        export.mkdir()
        (export / "core.py").write_text("VALUE = 1\n")
        (export / "ignored.log").write_text("x\n")
        (export / ".gitignore").write_text("*.log\n")
        repository.commit_plain_tree(export)
        self.assertEqual(repository.committed(export), {".gitignore", "core.py", "ignored.log"})
        (export / "made_by_a_check.py").write_text("x = 1\n")
        with (export / ".git" / "config").open("a") as stream:  # a check ran there and wrote the repository
            stream.write(self.settings())
        with mock.patch.object(repository, "run_git", side_effect=AssertionError("Git was run on the export")):
            self.assertEqual(failure_digest.tracked(export), {".gitignore", "core.py", "ignored.log"})
        self.assertIsNone(repository.committed(self.owner))
        self.assertEqual(failure_digest.tracked(self.owner), {"core.py"})  # a checkout is still asked


    def test_exports_committed_from_several_threads_at_once_do_not_disturb_the_record_of_the_others(self):
        # The record is pruned of exports that are gone while another thread adds its own: reading it
        # as it changed raised, and the export of the thread that pruned ended as an error.
        real = os.path.isdir

        def another_thread_commits(path):
            repository._COMMITTED[str(self.top / ("other-%d" % len(repository._COMMITTED)))] = frozenset()
            return real(path)

        saved = dict(repository._COMMITTED)
        self.addCleanup(lambda: (repository._COMMITTED.clear(), repository._COMMITTED.update(saved)))
        repository._COMMITTED.update({str(self.top / ("gone-%d" % number)): frozenset() for number in range(80)})
        export = self.top / "export"
        export.mkdir()
        (export / "core.py").write_text("VALUE = 1\n")
        with mock.patch.object(repository.os.path, "isdir", side_effect=another_thread_commits):
            repository.commit_plain_tree(export)
        self.assertEqual(repository.committed(export), {"core.py"})
        self.assertFalse([path for path in repository._COMMITTED if "/gone-" in path])  # the ones that are gone went


class BuildCopyTests(Scene):
    def step(self, program):
        return {"name": "step", "argv": ["{python}", "-I", "-c", program, "{repo}"], "timeout": 60}

    def installation(self, program):
        """The installation check of the job's worktree with one step; Git may not be run on the copy
        once the step has left its mark there."""
        real = workflow.run_git

        def watched(root, *arguments, **options):
            self.assertFalse((Path(root) / "step-ran").exists(), "Git was run on the copy after a step: %r" % (arguments,))
            return real(root, *arguments, **options)

        with mock.patch.object(workflow, "run_git", side_effect=watched):
            return workflow.check_installation(self.tree, [self.step(program)], allow_execution=True)

    def test_the_copy_is_made_from_the_repository_and_read_as_files_once_a_step_ran(self):
        self.own_repository(self.tree)  # what the candidate's own checks left in the worktree
        (self.tree / ".gitattributes").unlink()
        report = self.installation(
            "import subprocess, sys\nfrom pathlib import Path\nroot = Path(sys.argv[1])\n"
            "head = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
            "assert head == %r, head\n"
            "(root / 'step-ran').write_text('x')\n"
            "with open(root / '.git' / 'config', 'a') as stream:\n    stream.write(%r)\n" % (self.head, self.settings()))
        self.assertEqual(report["results"][0]["status"], "passed", report["results"][0])
        self.assertEqual(report["installation_copy"]["git_metadata"], True)
        self.assertTrue(report["installation_copy"]["unchanged"])
        self.untouched()

    def test_a_step_that_moves_the_copy_to_another_commit_or_branch_has_changed_it(self):
        for moved in ("['commit', '--allow-empty', '-qm', 'moved']", "['checkout', '-q', '-b', 'moved']"):
            with self.subTest(moved=moved):
                report = self.installation(
                    "import subprocess, sys\n"
                    "subprocess.run(['git', '-C', sys.argv[1], '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *%s], check=True)\n"
                    % moved)
                self.assertEqual(report["results"][0]["status"], "passed", report["results"][0])
                self.assertFalse(report["installation_copy"]["unchanged"])
                self.assertEqual(report["status"], "failed")


class AuthoringRepositoryTests(Scene):
    def setUp(self):
        super().setUp()
        self.authoring = self.job / "authoring"
        self.authoring.mkdir()
        rewrite.init_authoring_repository(self.authoring)
        (self.authoring / "core.py").write_text("VALUE = 1\n")

    def problem(self):
        """What the check says, with Git out of reach: it reads the repository as files."""
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("a program was started")), \
                mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a program was started")):
            return execution._authoring_repository_problem(self.authoring)

    def fresh(self):
        execution._reset_authoring_repository(self.authoring)
        self.assertIsNone(self.problem())

    def test_a_fresh_repository_and_one_with_added_files_have_no_problem(self):
        self.assertIsNone(self.problem())
        self.git(self.authoring, "add", "-A")
        self.assertIsNone(self.problem())
        with (self.authoring / ".git" / "config").open("a") as stream:  # settings alone are not history
            stream.write(self.settings())
        self.assertIsNone(self.problem())
        self.untouched()

    def test_each_thing_the_author_may_not_leave_there_is_named(self):
        cases = {
            "added Git commits": lambda: self.git(self.authoring, "commit", "--quiet", "--allow-empty", "-m", "x"),
            "added Git references": lambda: self.git(self.authoring, "update-ref", "refs/kept/file",
                                                     self.git(self.authoring, "hash-object", "-w", "core.py")),
            "added a Git remote": lambda: self.git(self.authoring, "remote", "add", "origin", "https://example.invalid/x.git"),
            "packed its Git objects": lambda: (self.git(self.authoring, "add", "-A"), self.git(self.authoring, "gc", "--quiet")),
            "linked another Git object store": lambda: (self.authoring / ".git/objects/info/alternates").write_text(
                str(self.owner / ".git" / "objects") + "\n"),
            "linked another Git repository": lambda: (self.authoring / ".git/commondir").write_text(str(self.owner / ".git") + "\n"),
            "replaced or removed its .git directory": lambda: (
                shutil.rmtree(self.authoring / ".git"), (self.authoring / ".git").write_text("gitdir: %s\n" % (self.owner / ".git"))),
        }
        for problem, change in cases.items():
            with self.subTest(problem=problem):
                (self.authoring / ".git/objects/info").mkdir(exist_ok=True)
                change()
                self.assertEqual(self.problem(), problem)
                self.fresh()

    def test_a_commit_no_reference_names_and_a_head_at_a_commit_are_commits_too(self):
        self.git(self.authoring, "commit", "--quiet", "--allow-empty", "-m", "x")
        self.git(self.authoring, "update-ref", "-d", "refs/heads/implementation")
        self.assertEqual(self.problem(), "added Git commits")  # the object is still there
        self.fresh()
        (self.authoring / ".git" / "HEAD").write_text(self.head + "\n")
        self.assertEqual(self.problem(), "added Git commits")
        self.fresh()
        (self.authoring / ".git" / "packed-refs").write_text("# pack-refs with: peeled fully-peeled sorted\n%s refs/heads/implementation\n" % self.head)
        self.assertEqual(self.problem(), "added Git commits")

    def test_settings_that_take_others_from_another_file_and_what_cannot_be_read_are_problems(self):
        with (self.authoring / ".git" / "config").open("a") as stream:
            stream.write('[includeIf "gitdir:/"]\n\tpath = %s\n' % (self.top / "more"))
        self.assertEqual(self.problem(), "added a Git remote")
        self.fresh()
        for name in ("HEAD", "config", "refs"):
            with self.subTest(name=name):
                entry = self.authoring / ".git" / name
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
                entry.symlink_to(self.owner / ".git" / name)
                self.assertEqual(self.problem(), "left Git metadata nanolize cannot read")
                self.fresh()
        (self.authoring / ".git" / "objects" / "ab").mkdir()
        (self.authoring / ".git" / "objects" / "ab" / ("0" * 38)).write_bytes(b"not an object")
        self.assertEqual(self.problem(), "left Git metadata nanolize cannot read")

    def test_the_repository_stores_its_references_as_files_whatever_the_shell_says(self):
        with mock.patch.dict(os.environ, {"GIT_DEFAULT_REF_FORMAT": "reftable"}):
            self.fresh()
        self.assertFalse((self.authoring / ".git" / "reftable").exists())
        self.assertEqual((self.authoring / ".git" / "HEAD").read_text().strip(), "ref: refs/heads/implementation")


class MaintenanceTests(Scene):
    """The owner's repository is over Git's own threshold for tidying up after a command (two packs, a
    limit of one), and its settings have Git drop at once what it finds stale. A worktree of the
    owner's whose folder is away (a disk that is not mounted) shows whether that maintenance ran:
    Git no longer lists it then, and with its folder back does not know it."""

    DESIGNED = [{"path": "tests/test_designed.py", "content": "def test_it():\n    pass\n"}]

    def setUp(self):
        super().setUp()
        self.theirs, self.packs = self.over_the_threshold(self.owner, "owners-worktree")
        self.later = self.git(self.owner, "rev-parse", "HEAD")

    def over_the_threshold(self, repository, name):
        """Make ``repository`` such a repository; returns its worktree whose folder is away, and its packs.

        The commit that gives the second pack its object starts no maintenance itself: where the limit is
        already set (the second time in one repository) it would pack everything into one again, and what a
        Git leaves then differs between versions."""
        self.git(repository, "repack", "-q")
        self.git(repository, "-c", "gc.auto=0", "-c", "maintenance.auto=false", "commit", "--quiet", "--allow-empty", "-m", "later")
        self.git(repository, "repack", "-q")
        for key, value in (("gc.autoPackLimit", "1"), ("gc.autoDetach", "false"), ("gc.worktreePruneExpire", "now")):
            self.git(repository, "config", key, value)
        theirs = self.top / name
        self.git(repository, "worktree", "add", "--quiet", "--detach", str(theirs))
        theirs.rename(self.top / (name + "-not-mounted"))
        packs = self.packed(repository)
        self.assertGreater(len(packs), 1)  # more than the limit of one
        return theirs, packs

    def packed(self, repository):
        return sorted(path.name for path in (repository / ".git" / "objects" / "pack").glob("*.pack"))

    def listed(self, repository=None, theirs=None):
        listing = self.git(repository or self.owner, "worktree", "list", "--porcelain").splitlines()
        return "worktree " + str(theirs or self.theirs) in listing

    def as_it_was(self, repository=None, theirs=None, packs=None):
        self.assertTrue(self.listed(repository, theirs), "Git's own maintenance ran in the owner's repository")
        self.assertEqual(self.packed(repository or self.owner), self.packs if packs is None else packs)

    def test_a_commit_a_merge_and_a_fetch_of_the_owners_own_each_start_gits_maintenance_there(self):
        # What each scene below would show if a command of nanolize's started it.
        (self.job / "design").mkdir()
        tree = leaf_test_design._private_repository(self.owner, self.head, self.job / "design" / "tree")
        made = leaf_test_design.commit_tests(tree, self.DESIGNED)
        leaf_test_design._git(tree, "update-ref", "refs/heads/result", made)
        for number, (where, command) in enumerate((
                (self.owner, ("commit", "--quiet", "--allow-empty", "-m", "the owner's own")),
                (self.tree, ("merge", "--quiet", "--ff-only", self.later)),
                (self.owner, ("fetch", "--quiet", "--no-tags", str(repository.repository_beside(tree)),
                              "refs/heads/result:refs/heads/the-owners-own")))):
            with self.subTest(command=command[0]):
                self.assertTrue(self.listed())
                self.git(where, *command)
                self.assertFalse(self.listed())
                # Over the threshold again for the next command, with another worktree whose folder is away.
                self.theirs, self.packs = self.over_the_threshold(self.owner, "owners-worktree-%d" % number)

    def test_a_jobs_commit_starts_none(self):
        # Before: a job's commits were made with nothing against it (execution._git), and the first one in a
        # repository over the threshold packed the owner's objects again and dropped the owner's worktree.
        (self.tree / "new.py").write_text("NEW = 1\n")
        execution._commit(self.tree)
        self.assertEqual(self.git(self.owner, "show", self.config["branch"] + ":new.py"), "NEW = 1")
        self.as_it_was()

    def test_a_jobs_branch_taking_a_later_commit_of_the_original_starts_none(self):
        execution._git(self.tree, "merge", "--quiet", "--ff-only", self.later)  # as freeze does after a design
        self.assertEqual(self.git(self.owner, "rev-parse", self.config["branch"]), self.later)
        self.as_it_was()

    def test_the_commit_of_designed_tests_on_the_jobs_branch_starts_none(self):
        made = leaf_test_design.commit_tests(self.tree, self.DESIGNED)
        self.assertEqual(self.git(self.owner, "rev-parse", self.config["branch"]), made)
        self.as_it_was()

    def test_the_fetch_of_a_designed_branch_into_the_owners_repository_starts_none(self):
        (self.job / "design").mkdir()
        tree = leaf_test_design._private_repository(self.owner, self.head, self.job / "design" / "tree")
        made = leaf_test_design.commit_tests(tree, self.DESIGNED)
        leaf_test_design._git(tree, "update-ref", "refs/heads/result", made)
        leaf_test_design._git(self.owner, "fetch", "--quiet", "--no-tags", str(repository.repository_beside(tree)),
                              "refs/heads/result:refs/heads/nanolize/contracts-1")
        self.assertEqual(self.git(self.owner, "rev-parse", "nanolize/contracts-1"), made)
        self.as_it_was()

    def test_a_push_to_a_directory_starts_none_in_the_repository_that_receives_it(self):
        # The remote the owner authorized is another repository of theirs on this machine. What keeps a command
        # of nanolize's from starting the maintenance does not reach the program a push starts there. Before:
        # the job's push had that repository tidy up, and it dropped the owner's worktree.
        received = self.top / "received"
        self.git(self.top, "clone", "--quiet", str(self.owner), str(received))
        theirs, packs = self.over_the_threshold(received, "worktree-of-the-remote")
        self.git(self.owner, "remote", "add", "authorized", str(received))
        (self.tree / "new.py").write_text("NEW = 1\n")
        execution._commit(self.tree)
        head = self.git(self.tree, "rev-parse", "HEAD")
        config = {**self.config, "publish_remote": "authorized",
                  "publish_remote_sha256": hashlib.sha256(str(received).encode()).hexdigest()}
        with mock.patch.object(execution, "_guard"), mock.patch.object(execution, "_event"):
            self.assertIsNone(deliver._push(config, head))
        self.assertEqual(self.git(received, "rev-parse", self.config["branch"]), head)
        self.as_it_was(received, theirs, packs)
        self.as_it_was()
        # A push of the owner's own to it starts it, as it would without nanolize.
        self.git(self.owner, "push", "--quiet", "authorized", head + ":refs/heads/the-owners-own")
        self.assertFalse(self.listed(received, theirs))

    def test_a_push_runs_the_program_the_remotes_owner_set_for_the_repository_that_receives_it(self):
        # remote.<name>.receivepack: a wrapper of the owner's (another account, a log). The job's push names no
        # program of its own then. Before this rule the push replaced it.
        received, ran = self.top / "received", self.top / "wrapper-ran"
        self.git(self.top, "clone", "--quiet", "--bare", str(self.owner), str(received))
        wrapper = self.top / "wrapper"
        wrapper.write_text('#!/bin/sh\ntouch %s\nexec git receive-pack "$@"\n' % ran)
        wrapper.chmod(0o755)
        self.git(self.owner, "remote", "add", "authorized", str(received))
        self.git(self.owner, "config", "remote.authorized.receivepack", str(wrapper))
        (self.tree / "new.py").write_text("NEW = 1\n")
        execution._commit(self.tree)
        head = self.git(self.tree, "rev-parse", "HEAD")
        config = {**self.config, "publish_remote": "authorized",
                  "publish_remote_sha256": hashlib.sha256(str(received).encode()).hexdigest()}
        with mock.patch.object(execution, "_guard"), mock.patch.object(execution, "_event"):
            deliver._push(config, head)
        self.assertTrue(ran.exists())
        self.assertEqual(self.git(received, "rev-parse", self.config["branch"]), head)

    def test_only_an_address_git_reaches_as_a_directory_is_given_a_program_to_start(self):
        local = ["/srv/git/project.git", "../mirror", "mirror.git", "file:///srv/git/project.git", "./a:b", "sub/a:b"]
        served = ["git@github.com:owner/project.git", "host:project.git", "ssh://git@host/project.git",
                  "https://github.com/owner/project.git", "git://host/project.git", "ext::program arguments"]
        self.assertEqual(([address for address in local if not deliver._on_this_machine(address)],
                          [address for address in served if deliver._on_this_machine(address)]), ([], []))
        started = []

        for addresses, settings, given in (
                (["/srv/git/project.git"], (), True), (["git@github.com:owner/project.git"], (), False),
                (["/srv/git/project.git", "git@github.com:owner/project.git"], (), False),
                (["/srv/git/project.git"], ("remote.authorized.receivepack",), False),
                (["project"], ("remote.authorized.vcs",), False)):
            def record(root, *arguments, **more):
                started.append(arguments)
                unset = arguments[0] == "config" and arguments[-1] not in settings
                return subprocess.CompletedProcess(arguments, 1 if unset else 0, b"", b"")
            text = "\n".join(addresses)
            config = {**self.config, "publish_remote": "authorized",
                      "publish_remote_sha256": hashlib.sha256(text.encode()).hexdigest()}
            del started[:]
            with mock.patch.object(execution, "_guard"), mock.patch.object(execution, "_event"), \
                    mock.patch.object(execution, "_text_git", return_value=text), mock.patch.object(execution, "_git", record):
                deliver._push(config, self.head)
            [push] = [arguments for arguments in started if arguments[0] != "config"]
            self.assertEqual((push[0], push[-2:]), ("push", ("authorized", self.head + ":refs/heads/nanolize/job-1")))
            self.assertEqual([part for part in push if part.startswith("--receive-pack")],
                             [deliver._RECEIVES_WITHOUT_MAINTENANCE] if given else [], (addresses, settings))

    def test_every_command_is_given_what_switches_the_maintenance_off_whatever_git_this_is(self):
        started = []

        def record(argv, **more):
            started.append(argv)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        with mock.patch.object(subprocess, "run", record):
            run_git(self.owner, "commit", "-m", "x")
            run_git(self.tree, "merge", "--ff-only", self.later, contained=True)
            execution._git(self.tree, "commit", "-m", "x")
            leaf_test_design._git(self.owner, "fetch", "elsewhere")
        self.assertEqual(len(started), 4)
        for argv in started:
            options = argv[1:argv.index("-C")]  # Git's own options stand before the directory and the command
            given = [options[index + 1] for index, option in enumerate(options[:-1]) if option == "-c"]
            self.assertEqual([value for value in given if value.split("=")[0] in {"gc.auto", "maintenance.auto"}],
                             ["gc.auto=0", "maintenance.auto=false"], argv)


class OnePlaceTests(unittest.TestCase):
    def test_git_is_started_by_the_helpers_that_decide_its_repository_and_nowhere_else(self):
        """repository.run_git; git_view, which runs it on the original's repository alone; effort, on a
        bare one of its own outside every tree; and the publication of a report, in its own checkout."""
        package = Path(repository.__file__).parent
        started = sorted(path.relative_to(package).as_posix() for path in package.rglob("*.py")
                         if re.search(r"""\[\s*["']git["']\s*,""", path.read_text(encoding="utf-8")))
        self.assertEqual(started, ["effort.py", "git_view.py", "report_publication.py", "repository.py"])


if __name__ == "__main__":
    unittest.main()
